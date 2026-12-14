#include "sim.hpp"

#include <cmath>

#include "devices.hpp"

namespace ts {

Simulator::Simulator(Circuit& c) : ckt_(c), A_(c.size()), rhs_(c.size()) {
    solver_.dense = c.opt.dense;
}

std::string Simulator::singularMessage(int column) const {
    std::string what = column >= 0 && column < ckt_.size() ? ckt_.unknownName(column) : "?";
    return "singular matrix at " + what +
           ": a node with no DC path to ground, or a loop of voltage sources and inductors?";
}

bool Simulator::newton(std::vector<double>& x, const NewtonParams& p) {
    const Options& o = ckt_.opt;
    int n = ckt_.size();
    for (int iter = 0; iter < p.maxIter; iter++) {
        A_.clear();
        std::fill(rhs_.begin(), rhs_.end(), 0.0);
        LoadCtx ctx{A_, rhs_, x, o};
        ctx.mode = p.mode;
        ctx.time = p.time;
        ctx.srcFactor = p.srcFactor;
        ctx.initJct = p.initJct && iter == 0;
        ctx.useWave = p.useWave;
        ctx.st = p.st;
        for (auto& d : ckt_.devices) d->load(ctx);
        for (int u = 0; u < n; u++) {
            if (!ckt_.isVoltage(u)) continue;
            // Keep every voltage unknown in the pattern; gshunt ties nodes to ground.
            A_.add(u, u, p.gshunt);
        }
        if (p.force) {
            const double g = 1e6;  // a stiff Norton source, like SPICE's .ic hold
            for (const auto& [u, v] : *p.force) {
                A_.add(u, u, g);
                rhs_[u] += g * v;
            }
        }
        std::vector<double> xn;
        try {
            xn = solver_.solve(A_, rhs_);
        } catch (const SingularMatrix& e) {
            throw ConvergenceError(singularMessage(e.column));
        }
        stats.factorizations++;
        stats.newtonIterations++;
        bool converged = ctx.noncon == 0 && iter > 0;
        for (int u = 0; u < n && converged; u++) {
            if (!std::isfinite(xn[u])) converged = false;
            double tol = o.reltol * std::max(std::fabs(xn[u]), std::fabs(x[u])) +
                         (ckt_.isVoltage(u) ? o.vntol : o.abstol);
            if (std::fabs(xn[u] - x[u]) > tol) converged = false;
        }
        for (int u = 0; u < n; u++)
            if (!std::isfinite(xn[u])) return false;
        x = std::move(xn);
        if (converged) return true;
    }
    return false;
}

std::vector<double> Simulator::opWith(const NewtonParams& base) {
    const Options& o = ckt_.opt;
    std::vector<double> x(ckt_.size(), 0.0);
    const std::map<int, double>* force = base.force;
    // .nodeset: a first solve with the nodes held, then let go.
    std::map<int, double> nodeset;
    for (const auto& [name, v] : ckt_.netlist.nodeset) {
        int u = ckt_.findNode(name);
        if (u >= 0) nodeset[u] = v;
    }
    NewtonParams p = base;
    p.maxIter = o.itl1;
    p.initJct = true;
    if (!nodeset.empty() && !force) {
        NewtonParams q = p;
        q.force = &nodeset;
        newton(x, q);
        p.initJct = false;
    }
    std::vector<double> start = x;
    if (newton(x, p)) {
        stats.opMethod = "newton";
        return x;
    }
    // Gmin stepping: shunt every node to ground and relax the shunt.
    x = start;
    bool ok = true;
    NewtonParams g = p;
    for (double gs = 1e-2; gs >= o.gmin * 0.99; gs /= 10) {
        g.gshunt = gs;
        if (!newton(x, g)) {
            ok = false;
            break;
        }
        g.initJct = false;
    }
    if (ok) {
        g.gshunt = 0;
        if (newton(x, g)) {
            stats.opMethod = "gmin stepping";
            return x;
        }
    }
    // Source stepping: ramp every independent source up from zero.
    x = start;
    NewtonParams s = p;
    double factor = 0, step = 0.1;
    s.srcFactor = 0;
    if (newton(x, s)) {
        s.initJct = false;
        while (factor < 1) {
            double next = std::min(1.0, factor + step);
            std::vector<double> save = x;
            s.srcFactor = next;
            if (newton(x, s)) {
                factor = next;
                step = std::min(step * 2, 0.25);
            } else {
                x = save;
                step /= 4;
                if (step < 1e-4) break;
            }
        }
        if (factor >= 1) {
            stats.opMethod = "source stepping";
            return x;
        }
    }
    throw ConvergenceError("operating point did not converge (tried Newton, gmin stepping and source stepping)");
}

std::vector<double> Simulator::op() { return opWith(NewtonParams{}); }

// One load pass without solving, to record charges at a known solution.
void Simulator::loadOnce(const std::vector<double>& x, const NewtonParams& p) {
    A_.clear();
    std::fill(rhs_.begin(), rhs_.end(), 0.0);
    LoadCtx ctx{A_, rhs_, x, ckt_.opt};
    ctx.mode = Mode::DC;
    ctx.useWave = p.useWave;
    ctx.uic = p.uic;
    ctx.st = p.st;
    for (auto& d : ckt_.devices) d->load(ctx);
}

// SPICE's local truncation error estimate: the (order+1)th divided
// difference of each charge over the last timepoints, scaled by the method's
// error constant, gives the largest step that keeps the error in each
// current within trtol times its tolerance.
double Simulator::truncation(const StateStore& st, const std::vector<double>& times, double h) const {
    const Options& o = ckt_.opt;
    int k = st.order;
    double factor = k == 1 ? 0.5 : (st.method == StateStore::TRAP ? 1.0 / 12 : 2.0 / 9);
    double best = 1e300;
    for (int s = 0; s < st.size(); s++) {
        double d[4];
        for (int j = 0; j <= k + 1; j++) d[j] = st.q[j][s];
        for (int level = 1; level <= k + 1; level++)
            for (int j = 0; j + level <= k + 1; j++) d[j] = (d[j] - d[j + 1]) / (times[j] - times[j + level]);
        double volttol = o.abstol + o.reltol * std::max(std::fabs(st.i[0][s]), std::fabs(st.i[1][s]));
        double chargetol =
            o.reltol * std::max({std::fabs(st.q[0][s]), std::fabs(st.q[1][s]), o.chgtol}) / h;
        double tol = std::max(volttol, chargetol);
        double del = o.trtol * tol / std::max(o.abstol, factor * std::fabs(d[0]));
        if (k == 2) del = std::sqrt(del);
        best = std::min(best, del);
    }
    return best;
}

Result Simulator::tran(const AnalysisCard& a) {
    const Options& o = ckt_.opt;
    Result r;
    r.kind = Result::TRAN;
    r.xname = "time";
    double tstop = a.tstop, tstep = a.tstep;
    double tmax = a.tmax > 0 ? a.tmax : std::min(tstep, (tstop - a.tstart) / 50);
    double hmin = 1e-11 * tmax;
    StateStore::Method method = o.method == "gear" ? StateStore::GEAR
                                : o.method == "euler" ? StateStore::EULER
                                                      : StateStore::TRAP;
    for (auto& d : ckt_.devices) d->prepareTran(tstep, tstop);
    std::vector<double> bps{tstop};
    if (a.tstart > 0) bps.push_back(a.tstart);
    for (auto& d : ckt_.devices) d->breakpoints(tstop, bps);
    std::sort(bps.begin(), bps.end());
    bps.erase(std::unique(bps.begin(), bps.end(), [&](double x, double y) { return y - x < hmin; }), bps.end());

    StateStore st(ckt_.numStates());
    NewtonParams base;
    base.useWave = true;
    base.st = &st;
    std::map<int, double> ics;
    for (const auto& [name, v] : ckt_.netlist.ic) ics[ckt_.findNode(name)] = v;
    std::vector<double> x(ckt_.size(), 0.0);
    if (a.uic) {
        for (const auto& [u, v] : ics) x[u] = v;
        base.uic = true;
        loadOnce(x, base);
        base.uic = false;
    } else {
        if (!ics.empty()) base.force = &ics;
        x = opWith(base);
        base.force = nullptr;
        loadOnce(x, base);
    }
    st.startFromDC();

    std::vector<double> times{0, 0, -1, -2};  // time of each StateStore slot
    int history = 0;                           // accepted steps so far
    double t = 0;
    if (a.tstart == 0) r.x.push_back(0), r.sol.push_back(x);
    double h = std::min(tstop / 100, tstep) / 10;
    double hprev = h;
    bool afterBreak = true;
    size_t nextBp = 0;
    NewtonParams p = base;
    p.mode = Mode::TRAN;
    p.maxIter = o.itl4;
    while (t < tstop * (1 - 1e-12)) {
        while (nextBp < bps.size() && bps[nextBp] <= t + hmin) nextBp++;
        double bp = nextBp < bps.size() ? bps[nextBp] : tstop;
        h = std::min(h, tmax);
        bool hitBreak = false;
        if (t + h >= bp - hmin) {
            h = bp - t;
            hitBreak = true;
        } else if (t + 2 * h > bp) {
            h = (bp - t) / 2;  // avoid a sliver of a step just before the breakpoint
        }
        int order = (afterBreak || method == StateStore::EULER || history < 1) ? 1 : 2;
        st.setStep(method, order, h, hprev);
        std::vector<double> y = x;
        p.time = t + h;
        bool ok = newton(y, p);
        if (!ok) {
            stats.rejected++;
            h /= 8;
            afterBreak = true;
            if (h < hmin) throw ConvergenceError("timestep too small at t=" + std::to_string(t));
            continue;
        }
        double hnew = 2 * h;
        if (history >= order) {
            times[0] = t + h;
            hnew = std::min(hnew, truncation(st, times, h));
            if (hnew < 0.9 * h && h > hmin * 10) {
                stats.rejected++;
                h = std::max(hnew, hmin);
                continue;
            }
        }
        // Accept.
        stats.accepted++;
        st.accept();
        times[0] = t + h;
        for (int k = 3; k > 0; k--) times[k] = times[k - 1];
        t += h;
        history++;
        x = y;
        if (t >= a.tstart - hmin) r.x.push_back(t), r.sol.push_back(x);
        hprev = h;
        afterBreak = hitBreak;
        h = hnew;
        if (hitBreak) {
            double following = nextBp + 1 < bps.size() ? bps[nextBp + 1] : tstop;
            if (following > t) h = std::min(h, 0.1 * std::max(following - t, hmin * 10));
            if (h <= 0) h = tmax;
        }
    }
    return r;
}

Result Simulator::dc(const AnalysisCard& a) {
    Result r;
    r.kind = Result::DC;
    std::vector<Device*> srcs;
    for (const auto& sw : a.sweeps) {
        Device* d = ckt_.find(sw.src);
        if (!d || (d->type() != 'v' && d->type() != 'i'))
            throw ConvergenceError(".dc: no independent source named " + sw.src);
        srcs.push_back(d);
    }
    auto values = [](const AnalysisCard::Sweep& s) {
        std::vector<double> v;
        long n = long(std::floor((s.stop - s.start) / s.step + 1e-9));
        for (long k = 0; k <= n; k++) v.push_back(s.start + double(k) * s.step);
        return v;
    };
    std::vector<double> inner = values(a.sweeps[0]);
    std::vector<double> outer = a.sweeps.size() > 1 ? values(a.sweeps[1]) : std::vector<double>{0};
    r.xname = a.sweeps[0].src;
    if (a.sweeps.size() > 1) r.x2name = a.sweeps[1].src;
    std::vector<double> x;
    bool have = false;
    try {
        for (double vo : outer) {
            if (srcs.size() > 1) setSourceOverride(srcs[1], true, vo);
            for (double vi : inner) {
                setSourceOverride(srcs[0], true, vi);
                bool ok = false;
                if (have) {
                    NewtonParams p;
                    p.maxIter = ckt_.opt.itl1;
                    std::vector<double> y = x;
                    ok = newton(y, p);
                    if (ok) x = y;
                }
                if (!ok) x = op();
                have = true;
                r.x.push_back(vi);
                r.x2.push_back(vo);
                r.sol.push_back(x);
            }
        }
    } catch (...) {
        for (Device* d : srcs) setSourceOverride(d, false, 0);
        throw;
    }
    for (Device* d : srcs) setSourceOverride(d, false, 0);
    return r;
}

std::vector<double> Simulator::acFrequencies(const AnalysisCard& a) {
    std::vector<double> f;
    if (a.scale == "lin") {
        if (a.points == 1) return {a.fstart};
        for (int k = 0; k < a.points; k++)
            f.push_back(a.fstart + (a.fstop - a.fstart) * k / (a.points - 1));
        return f;
    }
    // dec and oct: `points` per decade or octave, from fstart up to fstop.
    double ratio = std::pow(a.scale == "oct" ? 2.0 : 10.0, 1.0 / a.points);
    for (int k = 0;; k++) {
        double fk = a.fstart * std::pow(ratio, k);
        if (fk > a.fstop * (1 + 1e-9)) break;
        f.push_back(fk);
    }
    return f;
}

// Small-signal analysis around the operating point. The real part is the
// Newton Jacobian G at the converged point (every device's linearization) and
// the imaginary part is omega times C, the Jacobian of every stored charge and
// flux. So each device's transient charge model is its AC model too: no
// separate small-signal code to keep in step with the large-signal one.
Simulator::Linearization Simulator::linearize(const std::vector<double>& x) {
    int n = ckt_.size();
    Linearization lin{Assembler<double>(n), Assembler<double>(n), std::vector<double>(n, 0.0)};
    StateStore st(ckt_.numStates());
    LoadCtx ctx{lin.G, lin.rhs, x, ckt_.opt};
    ctx.st = &st;
    ctx.C = &lin.C;
    for (auto& d : ckt_.devices) d->load(ctx);
    for (int u = 0; u < n; u++)
        if (ckt_.isVoltage(u)) lin.G.add(u, u, 0.0);  // same pattern as the DC matrix
    return lin;
}

Result Simulator::ac(const AnalysisCard& a) {
    int n = ckt_.size();
    Linearization lin = linearize(op());
    const Assembler<double>&G = lin.G, &C = lin.C;
    std::vector<cplx> b(n, cplx(0));
    for (auto& d : ckt_.devices) d->acExcite(b);

    Result r;
    r.kind = Result::AC;
    r.xname = "frequency";
    Assembler<cplx> Y(n);
    LinearSolver<cplx> solver;
    solver.dense = ckt_.opt.dense;
    for (double f : acFrequencies(a)) {
        double w = 2 * M_PI * f;
        Y.clear();
        for (size_t k = 0; k < G.nnz(); k++) Y.add(G.rows()[k], G.cols()[k], G.values()[k]);
        for (size_t k = 0; k < C.nnz(); k++) Y.add(C.rows()[k], C.cols()[k], cplx(0, w * C.values()[k]));
        try {
            r.csol.push_back(solver.solve(Y, b));
        } catch (const SingularMatrix& e) {
            throw ConvergenceError(singularMessage(e.column));
        }
        stats.factorizations++;
        r.x.push_back(f);
    }
    return r;
}

Result Simulator::run(const AnalysisCard& a) {
    switch (a.kind) {
        case AnalysisCard::AC:
            return ac(a);
        case AnalysisCard::DC:
            return dc(a);
        case AnalysisCard::TRAN:
            return tran(a);
        case AnalysisCard::OP:
        default: {
            Result r;
            r.kind = Result::OP;
            r.sol.push_back(op());
            r.x.push_back(0);
            return r;
        }
    }
}

}  // namespace ts
