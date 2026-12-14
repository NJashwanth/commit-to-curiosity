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

std::vector<double> Simulator::opWith(const std::map<int, double>* force) {
    const Options& o = ckt_.opt;
    std::vector<double> x(ckt_.size(), 0.0);
    // .nodeset: a first solve with the nodes held, then let go.
    std::map<int, double> nodeset;
    for (const auto& [name, v] : ckt_.netlist.nodeset) {
        int u = ckt_.findNode(name);
        if (u >= 0) nodeset[u] = v;
    }
    NewtonParams p;
    p.maxIter = o.itl1;
    p.initJct = true;
    p.force = force;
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

std::vector<double> Simulator::op() { return opWith(nullptr); }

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

Result Simulator::run(const AnalysisCard& a) {
    switch (a.kind) {
        case AnalysisCard::DC:
            return dc(a);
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
