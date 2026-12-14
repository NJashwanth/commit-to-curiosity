// Device models and the netlist-to-circuit builder. Equations follow SPICE3 /
// ngspice (Shockley diode with SPICE's reverse and breakdown forms, Gummel-Poon
// BJT, Shichman-Hodges level 1 MOSFET) so results can be compared to ngspice.
#include <cmath>
#include <set>
#include <sstream>

#include "circuit.hpp"
#include "devices.hpp"
#include "units.hpp"

namespace ts {

// ---------------------------------------------------------------- limiting

double pnjlim(double vnew, double vold, double vt, double vcrit, bool& limited) {
    limited = false;
    if (vnew > vcrit && std::fabs(vnew - vold) > vt + vt) {
        if (vold > 0) {
            double arg = 1 + (vnew - vold) / vt;
            vnew = arg > 0 ? vold + vt * std::log(arg) : vcrit;
        } else {
            vnew = vt * std::log(vnew / vt);
        }
        limited = true;
    } else if (vnew < 0) {
        double arg = vold > 0 ? -vold - 1 : 2 * vold - 1;
        if (vnew < arg) vnew = arg, limited = true;
    }
    return vnew;
}

double fetlim(double vnew, double vold, double vto) {
    double vtsthi = std::fabs(2 * (vold - vto)) + 2;
    double vtstlo = vtsthi / 2 + 2;
    double vtox = vto + 3.5;
    double delv = vnew - vold;
    if (vold >= vto) {
        if (vold >= vtox) {
            if (delv <= 0) {
                if (vnew >= vtox) {
                    if (-delv > vtstlo) vnew = vold - vtstlo;
                } else {
                    vnew = std::max(vnew, vto + 2);
                }
            } else if (delv >= vtsthi) {
                vnew = vold + vtsthi;
            }
        } else {
            vnew = delv <= 0 ? std::max(vnew, vto - 0.5) : std::min(vnew, vto + 4);
        }
    } else {
        if (delv <= 0) {
            if (-delv > vtsthi) vnew = vold - vtsthi;
        } else {
            double vtemp = vto + 0.5;
            if (vnew <= vtemp) {
                if (delv > vtstlo) vnew = vold + vtstlo;
            } else {
                vnew = vtemp;
            }
        }
    }
    return vnew;
}

double limvds(double vnew, double vold) {
    if (vold >= 3.5) {
        if (vnew > vold) vnew = std::min(vnew, 3 * vold + 2);
        else if (vnew < 3.5) vnew = std::max(vnew, 2.0);
    } else {
        vnew = vnew > vold ? std::min(vnew, 4.0) : std::max(vnew, -0.5);
    }
    return vnew;
}

// ------------------------------------------------------------ junction math

// SPICE's junction current: exponential forward, a smooth cubic tail in
// reverse bias, and an optional exponential breakdown below -bv.
JunctionIV junctionIV(double vd, double is, double vte, double bv, double gmin) {
    JunctionIV r;
    if (vd >= -3 * vte) {
        double e = std::exp(vd / vte);
        r.i = is * (e - 1) + gmin * vd;
        r.g = is * e / vte + gmin;
    } else if (bv <= 0 || vd >= -bv) {
        double a = 3 * vte / (vd * M_E);
        a = a * a * a;
        r.i = -is * (1 + a) + gmin * vd;
        r.g = is * 3 * a / vd + gmin;
    } else {
        double e = std::exp(-(bv + vd) / vte);
        r.i = -is * e + gmin * vd;
        r.g = is * e / vte + gmin;
    }
    return r;
}

Depletion depletion(double v, double cj0, double vj, double m, double fc) {
    if (cj0 == 0) return {};
    double fcv = fc * vj;
    if (v < fcv) {
        double arg = 1 - v / vj;
        double sarg = std::exp(-m * std::log(arg));
        return {vj * cj0 * (1 - arg * sarg) / (1 - m), cj0 * sarg};
    }
    // Above fc * vj SPICE continues the capacitance linearly.
    double f1 = vj * (1 - std::pow(1 - fc, 1 - m)) / (1 - m);
    double f2 = std::pow(1 - fc, 1 + m), f3 = 1 - fc * (1 + m);
    double czof2 = cj0 / f2;
    return {cj0 * f1 + czof2 * (f3 * (v - fcv) + m / (2 * vj) * (v * v - fcv * fcv)), czof2 * (f3 + m * v / vj)};
}

// ------------------------------------------------------------- waveforms

namespace {
double arg(const SourceSpec& s, size_t k, double def) {
    return k < s.fnArgs.size() && !(k >= 2 && s.fnArgs[k] == 0 && def != 0 && s.fn != "sin") ? s.fnArgs[k] : def;
}
}  // namespace

double waveform(const SourceSpec& s, double t, double tstep, double tstop) {
    const auto& a = s.fnArgs;
    if (s.fn == "pulse") {
        double v1 = a[0], v2 = a[1];
        double td = arg(s, 2, 0), tr = arg(s, 3, tstep), tf = arg(s, 4, tstep);
        double pw = arg(s, 5, tstop), per = arg(s, 6, tstop);
        if (t < td) return v1;
        double tt = t - td;
        if (per > 0 && tt > per) tt -= per * std::floor(tt / per);
        if (tt < tr) return v1 + (v2 - v1) * tt / tr;
        if (tt <= tr + pw) return v2;
        if (tt < tr + pw + tf) return v2 + (v1 - v2) * (tt - tr - pw) / tf;
        return v1;
    }
    if (s.fn == "sin") {
        double vo = a[0], va = a[1], freq = a[2] != 0 ? a[2] : 1 / tstop;
        double td = arg(s, 3, 0), theta = arg(s, 4, 0), phase = arg(s, 5, 0) * M_PI / 180;
        if (t < td) return vo + va * std::sin(phase);
        return vo + va * std::exp(-(t - td) * theta) * std::sin(2 * M_PI * freq * (t - td) + phase);
    }
    if (s.fn == "exp") {
        double v1 = a[0], v2 = a[1];
        double td1 = arg(s, 2, 0), tau1 = arg(s, 3, tstep);
        double td2 = arg(s, 4, td1 + tstep), tau2 = arg(s, 5, tstep);
        if (t < td1) return v1;
        double v = v1 + (v2 - v1) * (1 - std::exp(-(t - td1) / tau1));
        if (t >= td2) v += (v1 - v2) * (1 - std::exp(-(t - td2) / tau2));
        return v;
    }
    if (s.fn == "pwl") {
        if (t <= a[0]) return a[1];
        for (size_t k = 2; k < a.size(); k += 2) {
            if (t <= a[k]) {
                double t0 = a[k - 2], v0 = a[k - 1], t1 = a[k], v1 = a[k + 1];
                return t1 == t0 ? v1 : v0 + (v1 - v0) * (t - t0) / (t1 - t0);
            }
        }
        return a[a.size() - 1];
    }
    return s.dc;
}

void waveformBreakpoints(const SourceSpec& s, double tstep, double tstop, std::vector<double>& out) {
    if (s.fn == "pulse") {
        double td = arg(s, 2, 0), tr = arg(s, 3, tstep), tf = arg(s, 4, tstep);
        double pw = arg(s, 5, tstop), per = arg(s, 6, tstop);
        for (double base = td; base <= tstop; base += per) {
            for (double off : {0.0, tr, tr + pw, tr + pw + tf})
                if (base + off <= tstop) out.push_back(base + off);
            if (per <= 0) break;
        }
    } else if (s.fn == "sin") {
        double td = arg(s, 3, 0);
        if (td > 0 && td <= tstop) out.push_back(td);
    } else if (s.fn == "exp") {
        double td1 = arg(s, 2, 0), td2 = arg(s, 4, td1 + tstep);
        for (double t : {td1, td2})
            if (t > 0 && t <= tstop) out.push_back(t);
    } else if (s.fn == "pwl") {
        for (size_t k = 0; k < s.fnArgs.size(); k += 2)
            if (s.fnArgs[k] <= tstop) out.push_back(s.fnArgs[k]);
    }
}

// -------------------------------------------------------------- devices

namespace {

std::string fmtOp(std::initializer_list<std::pair<const char*, double>> kv) {
    std::ostringstream os;
    bool first = true;
    for (const auto& [k, v] : kv) {
        if (!first) os << "  ";
        os << k << "=" << engFormat(v);
        first = false;
    }
    return os.str();
}

class Resistor : public Device {
public:
    int a, b;
    double g;
    char type() const override { return 'r'; }
    void load(LoadCtx& c) override { c.addG(a, b, g); }
    std::string opInfo(const std::vector<double>& x) const override {
        double v = (a < 0 ? 0 : x[a]) - (b < 0 ? 0 : x[b]);
        return fmtOp({{"i", v * g}, {"p", v * v * g}});
    }
};

class Capacitor : public Device {
public:
    int a, b, st = -1;
    double c;
    bool hasIc = false;
    double ic = 0;
    char type() const override { return 'c'; }
    void setup(Circuit& ckt) override { st = ckt.addStates(1); }
    void load(LoadCtx& x) override {
        double v = x.v(a) - x.v(b);
        if (x.uic && hasIc) v = ic;
        x.addCharge(st, a, b, c * v, {{a, b, c, v}});
    }
};

class Inductor : public Device {
public:
    int a, b, k = -1, st = -1;
    double l;
    bool hasIc = false;
    double ic = 0;
    char type() const override { return 'l'; }
    int branch() const override { return k; }
    void setup(Circuit& ckt) override {
        k = ckt.addBranch("i(" + name + ")");
        st = ckt.addStates(1);
    }
    double current(const LoadCtx& c) const { return c.uic && hasIc ? ic : c.v(k); }
    void load(LoadCtx& c) override {
        // v(a) - v(b) = d(flux)/dt, a short at DC; branch current k flows a -> b.
        c.A.add(a, k, 1);
        c.A.add(b, k, -1);
        c.A.add(k, a, 1);
        c.A.add(k, b, -1);
        fluxTerm(c, k, k, st, l, current(c));
    }
    // Adds -d(flux)/dt to branch row `row` for flux = m * (current of `col`).
    static void fluxTerm(LoadCtx& c, int row, int col, int s, double m, double i) {
        if (c.C) c.C->add(row, col, -m);
        if (!c.st) return;
        c.st->q[0][s] = m * i;
        if (c.mode != Mode::TRAN) return;
        double vf = c.st->integrate(s);
        double geq = c.st->ag0 * m;
        c.A.add(row, col, -geq);
        c.rhs[row] += vf - geq * i;
    }
};

class Mutual : public Device {
public:
    std::string r1, r2;
    double k;
    Inductor *l1 = nullptr, *l2 = nullptr;
    double m = 0;
    int st = -1;
    char type() const override { return 'k'; }
    void setup(Circuit& ckt) override {
        l1 = dynamic_cast<Inductor*>(ckt.find(r1));
        l2 = dynamic_cast<Inductor*>(ckt.find(r2));
        if (!l1 || !l2) throw ParseError(line, name + ": no inductor " + (l1 ? r2 : r1));
        m = k * std::sqrt(l1->l * l2->l);
        st = ckt.addStates(2);
    }
    void load(LoadCtx& c) override {
        // Each winding sees M times the rate of change of the other's current.
        Inductor::fluxTerm(c, l1->k, l2->k, st, m, l2->current(c));
        Inductor::fluxTerm(c, l2->k, l1->k, st + 1, m, l1->current(c));
    }
};

class VSource : public Device {
public:
    int a, b, k = -1;
    SourceSpec src;
    bool overridden = false;
    double overrideValue = 0, tstep = 0, tstop = 0;
    char type() const override { return 'v'; }
    int branch() const override { return k; }
    void setup(Circuit& ckt) override { k = ckt.addBranch("i(" + name + ")"); }
    void prepareTran(double step, double stop) override { tstep = step, tstop = stop; }
    void breakpoints(double stop, std::vector<double>& out) const override {
        waveformBreakpoints(src, tstep, stop, out);
    }
    double value(const LoadCtx& c) const {
        if (overridden) return overrideValue * c.srcFactor;
        if (c.useWave && !src.fn.empty()) return waveform(src, c.time, tstep, tstop) * c.srcFactor;
        return src.dc * c.srcFactor;
    }
    void load(LoadCtx& c) override {
        c.A.add(a, k, 1);
        c.A.add(b, k, -1);
        c.A.add(k, a, 1);
        c.A.add(k, b, -1);
        c.rhs[k] += value(c);
    }
    void acExcite(std::vector<cplx>& rhs) const override {
        if (k >= 0) rhs[k] += std::polar(src.acMag, src.acPhase * M_PI / 180);
    }
    std::string opInfo(const std::vector<double>& x) const override {
        return fmtOp({{"i", x[k]}, {"p", -x[k] * ((a < 0 ? 0 : x[a]) - (b < 0 ? 0 : x[b]))}});
    }
};

class ISource : public Device {
public:
    int a, b;
    SourceSpec src;
    bool overridden = false;
    double overrideValue = 0, tstep = 0, tstop = 0;
    char type() const override { return 'i'; }
    void prepareTran(double step, double stop) override { tstep = step, tstop = stop; }
    void breakpoints(double stop, std::vector<double>& out) const override {
        waveformBreakpoints(src, tstep, stop, out);
    }
    void load(LoadCtx& c) override {
        double v = overridden ? overrideValue : c.useWave && !src.fn.empty() ? waveform(src, c.time, tstep, tstop) : src.dc;
        c.addI(a, b, v * c.srcFactor);
    }
    void acExcite(std::vector<cplx>& rhs) const override {
        cplx i = std::polar(src.acMag, src.acPhase * M_PI / 180);
        if (a >= 0) rhs[a] -= i;
        if (b >= 0) rhs[b] += i;
    }
};

class VCVS : public Device {
public:
    int a, b, cp, cn, k = -1;
    double gain;
    char type() const override { return 'e'; }
    int branch() const override { return k; }
    void setup(Circuit& ckt) override { k = ckt.addBranch("i(" + name + ")"); }
    void load(LoadCtx& c) override {
        c.A.add(a, k, 1);
        c.A.add(b, k, -1);
        c.A.add(k, a, 1);
        c.A.add(k, b, -1);
        c.A.add(k, cp, -gain);
        c.A.add(k, cn, gain);
    }
};

class VCCS : public Device {
public:
    int a, b, cp, cn;
    double gm;
    char type() const override { return 'g'; }
    void load(LoadCtx& c) override {
        c.A.add(a, cp, gm);
        c.A.add(a, cn, -gm);
        c.A.add(b, cp, -gm);
        c.A.add(b, cn, gm);
    }
};

class CCCS : public Device {
public:
    int a, b, ctrl = -1;
    double gain;
    std::string ref;
    char type() const override { return 'f'; }
    void setup(Circuit& ckt) override {
        Device* d = ckt.find(ref);
        if (!d || d->type() != 'v') throw ParseError(line, name + ": no voltage source " + ref);
        ctrl = d->branch();
    }
    void load(LoadCtx& c) override {
        c.A.add(a, ctrl, gain);
        c.A.add(b, ctrl, -gain);
    }
};

class CCVS : public Device {
public:
    int a, b, k = -1, ctrl = -1;
    double r;
    std::string ref;
    char type() const override { return 'h'; }
    int branch() const override { return k; }
    void setup(Circuit& ckt) override {
        k = ckt.addBranch("i(" + name + ")");
        Device* d = ckt.find(ref);
        if (!d || d->type() != 'v') throw ParseError(line, name + ": no voltage source " + ref);
        ctrl = d->branch();
    }
    void load(LoadCtx& c) override {
        c.A.add(a, k, 1);
        c.A.add(b, k, -1);
        c.A.add(k, a, 1);
        c.A.add(k, b, -1);
        c.A.add(k, ctrl, -r);
    }
};

// ------------------------------------------------------------------ diode

class Diode : public Device {
public:
    int a, k, ai = -1;  // ai: internal anode when RS > 0
    double is, n, rs, bv, ibv, area, cjo, vj, m, fc, tt;
    bool off = false;
    double vte = 0, vcrit = 0, tbv = 0;
    double vdOld = 0, cd = 0, gd = 0, cap = 0;
    int st = -1;
    char type() const override { return 'd'; }

    void setup(Circuit& ckt) override {
        ai = rs > 0 ? ckt.node(name + "#a") : a;
        if (cjo > 0 || tt > 0) st = ckt.addStates(1);
        vte = n * ckt.opt.vt();
        double isa = is * area;
        vcrit = vte * std::log(vte / (M_SQRT2 * isa));
        tbv = bv;
        if (bv > 0) {
            // Shift the breakdown knee so the current at -bv is ibv, as ngspice does.
            double cbv = ibv * area, vt = ckt.opt.vt();
            if (cbv < isa * bv / vt) {
                tbv = bv;
            } else {
                double xbv = bv - vte * std::log(1 + cbv / isa);
                for (int it = 0; it < 25; it++) {
                    xbv = bv - vte * std::log(cbv / isa + 1 - xbv / vt);
                    double xcbv = isa * (std::exp((bv - xbv) / vte) - 1 + xbv / vt);
                    if (std::fabs(xcbv - cbv) <= ckt.opt.reltol * cbv) break;
                }
                tbv = xbv;
            }
        }
    }

    double limit(LoadCtx& c, double vd) {
        if (c.initJct) return off ? 0.0 : vcrit;
        if (c.uic) return vd;
        bool lim = false;
        if (bv > 0 && vd < std::min(0.0, -tbv + 10 * vte)) {
            double vt = -(vd + tbv);
            vt = pnjlim(vt, -(vdOld + tbv), vte, vcrit, lim);
            vd = -(vt + tbv);
        } else {
            vd = pnjlim(vd, vdOld, vte, vcrit, lim);
        }
        if (lim) c.noncon++;
        return vd;
    }

    void load(LoadCtx& c) override {
        if (rs > 0) c.addG(a, ai, area / rs);
        double vd = limit(c, c.v(ai) - c.v(k));
        auto j = junctionIV(vd, is * area, vte, bv > 0 ? tbv : 0, c.opt.gmin);
        cd = j.i;
        gd = j.g;
        vdOld = vd;
        c.addNonlinear(ai, k, cd, {{ai, k, gd, vd}});
        if (st >= 0) {
            auto dep = depletion(vd, cjo * area, vj, m, fc);
            cap = tt * gd + dep.c;
            c.addCharge(st, ai, k, tt * cd + dep.q, {{ai, k, cap, vd}});
        }
    }

    std::string opInfo(const std::vector<double>&) const override {
        return fmtOp({{"vd", vdOld}, {"id", cd}, {"gd", gd}});
    }
};

// -------------------------------------------------------------------- BJT

class BJT : public Device {
public:
    int c, b, e, ci, bi, ei;  // external and internal (after RC, RB, RE) nodes
    double pol;               // +1 npn, -1 pnp
    double is, bf, nf, vaf, ikf, ise, ne, br, nr, var, ikr, isc, nc, rb, rc, re, area;
    double cje, vje, mje, cjc, vjc, mjc, tf, tr, fc;
    bool off = false;
    double vt = 0, vcrit = 0;
    double vbeOld = 0, vbcOld = 0;
    // operating point
    double cc = 0, cb = 0, gm = 0, go = 0, gpi = 0, gmu = 0;
    double capbe = 0, capbc = 0, geqcb = 0;
    int st = -1;
    char type() const override { return 'q'; }

    void setup(Circuit& ckt) override {
        if (cje > 0 || cjc > 0 || tf > 0 || tr > 0) st = ckt.addStates(2);
        ci = rc > 0 ? ckt.node(name + "#c") : c;
        bi = rb > 0 ? ckt.node(name + "#b") : b;
        ei = re > 0 ? ckt.node(name + "#e") : e;
        vt = ckt.opt.vt();
        vcrit = vt * std::log(vt / (M_SQRT2 * is * area));
    }

    void load(LoadCtx& ctx) override {
        if (rc > 0) ctx.addG(c, ci, area / rc);
        if (rb > 0) ctx.addG(b, bi, area / rb);
        if (re > 0) ctx.addG(e, ei, area / re);
        double vbe = pol * (ctx.v(bi) - ctx.v(ei));
        double vbc = pol * (ctx.v(bi) - ctx.v(ci));
        if (ctx.initJct) {
            vbe = off ? 0 : vcrit;
            vbc = 0;
        } else if (!ctx.uic) {
            bool l1 = false, l2 = false;
            vbe = pnjlim(vbe, vbeOld, vt, vcrit, l1);
            vbc = pnjlim(vbc, vbcOld, vt, vcrit, l2);
            if (l1 || l2) ctx.noncon++;
        }
        vbeOld = vbe;
        vbcOld = vbc;
        evaluate(vbe, vbc, ctx.opt.gmin);
        // Collector current flows c -> e, base current b -> e.
        ctx.addNonlinear(ci, ei, pol * cc, {{bi, ei, gm + go, pol * vbe}, {bi, ci, -(go + gmu), pol * vbc}});
        ctx.addNonlinear(bi, ei, pol * cb, {{bi, ei, gpi, pol * vbe}, {bi, ci, gmu, pol * vbc}});
        if (st >= 0) {
            // Diffusion charge tf * cbe / qb (with its pull on vbc) plus depletion.
            double cbeq = cbe, gbeq = gbe;
            geqcb = 0;
            if (tf > 0 && vbe > 0) {
                cbeq = cbe / qb;
                gbeq = (gbe - cbeq * dqbdveS) / qb;
                geqcb = -tf * cbeq * dqbdvcS / qb;
            }
            auto de = depletion(vbe, cje * area, vje, mje, fc);
            auto dc = depletion(vbc, cjc * area, vjc, mjc, fc);
            capbe = tf * gbeq + de.c;
            capbc = tr * gbc + dc.c;
            ctx.addCharge(st, bi, ei, pol * (tf * cbeq + de.q), {{bi, ei, capbe, pol * vbe}, {bi, ci, geqcb, pol * vbc}});
            ctx.addCharge(st + 1, bi, ci, pol * (tr * cbc + dc.q), {{bi, ci, capbc, pol * vbc}});
        }
    }

    // Gummel-Poon DC equations (ngspice bjtload without excess phase).
    double gbe = 0, gbc = 0, cbe = 0, cbc = 0, qb = 1, dqbdveS = 0, dqbdvcS = 0;
    void evaluate(double vbe, double vbc, double gmin) {
        double csat = is * area, c2 = ise * area, c4 = isc * area;
        double vtn = vt * nf, vtnr = vt * nr;
        auto fwd = junctionIV(vbe, csat, vtn, 0, 0);
        cbe = fwd.i, gbe = fwd.g;
        double cben = 0, gben = 0;
        if (c2 > 0) {
            double ee = std::exp(vbe / (ne * vt));
            cben = c2 * (ee - 1);
            gben = c2 * ee / (ne * vt);
        }
        gben += gmin;
        cben += gmin * vbe;
        auto rev = junctionIV(vbc, csat, vtnr, 0, 0);
        cbc = rev.i, gbc = rev.g;
        double cbcn = 0, gbcn = 0;
        if (c4 > 0) {
            double ee = std::exp(vbc / (nc * vt));
            cbcn = c4 * (ee - 1);
            gbcn = c4 * ee / (nc * vt);
        }
        gbcn += gmin;
        cbcn += gmin * vbc;
        double ova = vaf > 0 ? 1 / vaf : 0, ovb = var > 0 ? 1 / var : 0;
        double oik = ikf > 0 ? 1 / (ikf * area) : 0, oikr = ikr > 0 ? 1 / (ikr * area) : 0;
        double q1 = 1 / (1 - ova * vbc - ovb * vbe);
        double dqbdve, dqbdvc;
        if (oik == 0 && oikr == 0) {
            qb = q1;
            dqbdve = q1 * qb * ovb;
            dqbdvc = q1 * qb * ova;
        } else {
            double q2 = oik * cbe + oikr * cbc;
            double arg = std::max(0.0, 1 + 4 * q2);
            double sqarg = arg != 0 ? std::sqrt(arg) : 1;
            qb = q1 * (1 + sqarg) / 2;
            dqbdve = q1 * (qb * ovb + oik * gbe / sqarg);
            dqbdvc = q1 * (qb * ova + oikr * gbc / sqarg);
        }
        dqbdveS = dqbdve, dqbdvcS = dqbdvc;
        cc = (cbe - cbc) / qb - cbc / br - cbcn;
        cb = cbe / bf + cben + cbc / br + cbcn;
        gpi = gbe / bf + gben;
        gmu = gbc / br + gbcn;
        go = (gbc + (cbe - cbc) * dqbdvc / qb) / qb;
        gm = (gbe - (cbe - cbc) * dqbdve / qb) / qb - go;
    }

    std::string opInfo(const std::vector<double>&) const override {
        return fmtOp({{"vbe", pol * vbeOld}, {"vce", pol * (vbeOld - vbcOld)}, {"ic", pol * cc}, {"ib", pol * cb},
                      {"gm", gm}, {"beta", cb != 0 ? cc / cb : 0}});
    }
};

// ----------------------------------------------------------------- MOSFET

class MOSFET : public Device {
public:
    int d, g, s, bk;
    double pol;  // +1 nmos, -1 pmos
    double vto, kp, gamma, phi, lambda, is, l, w, ld;
    double cbd0, cbs0, pb, mj, fc, cgso, cgdo, cgbo;
    int st = -1;
    double capbd = 0, capbs = 0;
    bool off = false;
    double vt = 0, beta = 0, vbi = 0;
    double vgsOld = 0, vdsOld = 0, vbsOld = 0;
    int mode = 1;
    double cdrain = 0, gmv = 0, gds = 0, gmbs = 0, cbs = 0, gbs = 0, cbd = 0, gbd = 0, von = 0, vdsat = 0;
    char type() const override { return 'm'; }

    void setup(Circuit& ckt) override {
        vt = ckt.opt.vt();
        double leff = l - 2 * ld;
        if (leff <= 0) throw ParseError(line, name + ": effective channel length is not positive");
        beta = kp * w / leff;
        vbi = vto - gamma * std::sqrt(phi);  // in polarity-adjusted terms
        if (cbd0 > 0 || cbs0 > 0 || cgso > 0 || cgdo > 0 || cgbo > 0) st = ckt.addStates(5);
    }

    void load(LoadCtx& c) override {
        double vbs = pol * (c.v(bk) - c.v(s));
        double vgs = pol * (c.v(g) - c.v(s));
        double vds = pol * (c.v(d) - c.v(s));
        if (c.initJct) {
            if (off) vbs = vgs = vds = 0;
            else vbs = -1, vgs = vto, vds = 0;
        } else if (!c.uic) {
            double vgd = vgs - vds, vgdOld = vgsOld - vdsOld;
            if (vdsOld >= 0) {
                vgs = fetlim(vgs, vgsOld, von);
                vds = vgs - vgd;
                vds = limvds(vds, vdsOld);
                vgd = vgs - vds;
            } else {
                vgd = fetlim(vgd, vgdOld, von);
                vds = vgs - vgd;
                vds = -limvds(-vds, -vdsOld);
                vgs = vgd + vds;
            }
            bool lim = false;
            if (vds >= 0) {
                vbs = pnjlim(vbs, vbsOld, vt, vcritBulk(), lim);
            } else {
                double vbd = pnjlim(vbs - vds, vbsOld - vdsOld, vt, vcritBulk(), lim);
                vbs = vbd + vds;
            }
            if (lim) c.noncon++;
        }
        vgsOld = vgs, vdsOld = vds, vbsOld = vbs;
        evaluate(vgs, vds, vbs, c.opt.gmin);
        int dp = mode == 1 ? d : s, sp = mode == 1 ? s : d;
        double vgsp = mode == 1 ? vgs : vgs - vds, vdsp = vds * mode, vbsp = mode == 1 ? vbs : vbs - vds;
        c.addNonlinear(dp, sp, pol * cdrain,
                       {{g, sp, gmv, pol * vgsp}, {dp, sp, gds, pol * vdsp}, {bk, sp, gmbs, pol * vbsp}});
        c.addNonlinear(bk, s, pol * cbs, {{bk, s, gbs, pol * vbs}});
        c.addNonlinear(bk, d, pol * cbd, {{bk, d, gbd, pol * (vbs - vds)}});
        if (st >= 0) {
            // Fixed overlap capacitances and the two bulk junctions.
            double vg = c.v(g), vdn = c.v(d), vsn = c.v(s), vb = c.v(bk);
            double cgs = cgso * w, cgd = cgdo * w, cgb = cgbo * l;
            c.addCharge(st, g, s, cgs * (vg - vsn), {{g, s, cgs, vg - vsn}});
            c.addCharge(st + 1, g, d, cgd * (vg - vdn), {{g, d, cgd, vg - vdn}});
            c.addCharge(st + 2, g, bk, cgb * (vg - vb), {{g, bk, cgb, vg - vb}});
            auto jd = depletion(vbs - vds, cbd0, pb, mj, fc);
            auto js = depletion(vbs, cbs0, pb, mj, fc);
            capbd = jd.c, capbs = js.c;
            c.addCharge(st + 3, bk, d, pol * jd.q, {{bk, d, jd.c, pol * (vbs - vds)}});
            c.addCharge(st + 4, bk, s, pol * js.q, {{bk, s, js.c, pol * vbs}});
        }
    }

    double vcritBulk() const { return vt * std::log(vt / (M_SQRT2 * is)); }

    // Shichman-Hodges, as in ngspice mos1load.
    void evaluate(double vgs, double vds, double vbs, double gmin) {
        double vbd = vbs - vds;
        auto bulk = [&](double vb, double& cur, double& gg) {
            if (vb <= -3 * vt) {
                gg = gmin;
                cur = gg * vb - is;
            } else {
                double e = std::exp(std::min(709.0, vb / vt));
                gg = is * e / vt + gmin;
                cur = is * (e - 1) + gmin * vb;
            }
        };
        bulk(vbs, cbs, gbs);
        bulk(vbd, cbd, gbd);
        mode = vds >= 0 ? 1 : -1;
        double vbx = mode == 1 ? vbs : vbd;
        double sarg;
        if (vbx <= 0) {
            sarg = std::sqrt(phi - vbx);
        } else {
            sarg = std::sqrt(phi);
            sarg = std::max(0.0, sarg - vbx / (sarg + sarg));
        }
        von = vbi + gamma * sarg;
        double vgst = (mode == 1 ? vgs : vgs - vds) - von;
        vdsat = std::max(vgst, 0.0);
        double arg = sarg <= 0 ? 0 : gamma / (sarg + sarg);
        double vdsm = vds * mode;
        if (vgst <= 0) {
            cdrain = gmv = gds = gmbs = 0;
        } else {
            double betap = beta * (1 + lambda * vdsm);
            if (vgst <= vdsm) {
                cdrain = betap * vgst * vgst * 0.5;
                gmv = betap * vgst;
                gds = lambda * beta * vgst * vgst * 0.5;
            } else {
                cdrain = betap * vdsm * (vgst - 0.5 * vdsm);
                gmv = betap * vdsm;
                gds = betap * (vgst - vdsm) + lambda * beta * vdsm * (vgst - 0.5 * vdsm);
            }
            gmbs = gmv * arg;
        }
    }

    std::string opInfo(const std::vector<double>&) const override {
        const char* region = cdrain == 0 ? "cutoff" : (vdsOld * mode >= vdsat ? "sat" : "linear");
        return fmtOp({{"vgs", pol * vgsOld}, {"vds", pol * vdsOld}, {"id", pol * mode * cdrain}, {"gm", gmv},
                      {"gds", gds}}) +
               "  " + region;
    }
};

// ---------------------------------------------------------------- builder

double param(const ModelCard* m, const char* key, double def) {
    if (!m) return def;
    auto it = m->params.find(key);
    return it == m->params.end() ? def : it->second;
}

void checkParams(Circuit& ckt, const ModelCard& m, const std::set<std::string>& known) {
    for (const auto& [k, v] : m.params)
        if (!known.count(k))
            ckt.warnings.push_back("line " + std::to_string(m.line) + ": model " + m.name + ": ignored parameter " + k);
}

const ModelCard& model(const Netlist& net, const Element& e, std::initializer_list<const char*> types) {
    auto it = net.models.find(e.model);
    if (it == net.models.end()) throw ParseError(e.line, e.name + ": unknown model " + e.model);
    for (const char* t : types)
        if (it->second.type == t) return it->second;
    throw ParseError(e.line, e.name + ": model " + e.model + " has type " + it->second.type);
}

void applyOptions(Options& o, const std::map<std::string, std::string>& opts, std::vector<std::string>& warn) {
    for (const auto& [k, v] : opts) {
        auto num = [&](const char* what) {
            auto p = parseNumber(v);
            if (!p) throw ParseError(0, std::string("option ") + what + " needs a number");
            return *p;
        };
        if (k == "reltol") o.reltol = num("reltol");
        else if (k == "abstol") o.abstol = num("abstol");
        else if (k == "vntol") o.vntol = num("vntol");
        else if (k == "chgtol") o.chgtol = num("chgtol");
        else if (k == "trtol") o.trtol = num("trtol");
        else if (k == "gmin") o.gmin = num("gmin");
        else if (k == "itl1") o.itl1 = int(num("itl1"));
        else if (k == "itl4") o.itl4 = int(num("itl4"));
        else if (k == "temp") o.temp = num("temp");
        else if (k == "method") {
            if (v != "trap" && v != "gear" && v != "euler")
                throw ParseError(0, "option method must be trap, gear or euler");
            o.method = v;
        } else if (k == "solver") {
            if (v != "dense" && v != "sparse") throw ParseError(0, "option solver must be dense or sparse");
            o.dense = v == "dense";
        } else {
            warn.push_back("ignored option " + k);
        }
    }
}

}  // namespace

int Circuit::node(const std::string& name) {
    if (name == "0") return -1;
    auto it = nodes_.find(name);
    if (it != nodes_.end()) return it->second;
    int u = int(names_.size());
    nodes_[name] = u;
    names_.push_back("v(" + name + ")");
    isVoltage_.push_back(1);
    return u;
}

int Circuit::findNode(const std::string& name) const {
    if (name == "0" || name == "gnd") return -1;
    auto it = nodes_.find(name);
    return it == nodes_.end() ? -2 : it->second;
}

int Circuit::addBranch(const std::string& label) {
    names_.push_back(label);
    isVoltage_.push_back(0);
    return int(names_.size()) - 1;
}

int Circuit::addStates(int count) {
    int s = states_;
    states_ += count;
    return s;
}

Device* Circuit::find(const std::string& name) const {
    auto it = byName_.find(name);
    return it == byName_.end() ? nullptr : it->second;
}

Circuit buildCircuit(const Netlist& net) {
    Circuit ckt;
    ckt.title = net.title;
    ckt.netlist = net;
    ckt.warnings = net.warnings;
    applyOptions(ckt.opt, net.options, ckt.warnings);
    if (ckt.opt.temp != 27) ckt.warnings.push_back("temperature effects are not modeled; using 27 C");
    ckt.opt.temp = 27;

    for (const auto& e : net.elements) {
        std::unique_ptr<Device> dev;
        auto n = [&](int i) { return ckt.node(e.nodes[i]); };
        switch (e.type) {
            case 'r': {
                auto d = std::make_unique<Resistor>();
                d->a = n(0), d->b = n(1), d->g = 1 / e.value;
                dev = std::move(d);
                break;
            }
            case 'c': {
                auto d = std::make_unique<Capacitor>();
                d->a = n(0), d->b = n(1), d->c = e.value;
                if (e.params.count("ic")) d->hasIc = true, d->ic = e.params.at("ic");
                dev = std::move(d);
                break;
            }
            case 'l': {
                auto d = std::make_unique<Inductor>();
                d->a = n(0), d->b = n(1), d->l = e.value;
                if (e.params.count("ic")) d->hasIc = true, d->ic = e.params.at("ic");
                if (e.value == 0) throw ParseError(e.line, e.name + ": zero inductance");
                dev = std::move(d);
                break;
            }
            case 'v': {
                auto d = std::make_unique<VSource>();
                d->a = n(0), d->b = n(1), d->src = e.src;
                dev = std::move(d);
                break;
            }
            case 'i': {
                auto d = std::make_unique<ISource>();
                d->a = n(0), d->b = n(1), d->src = e.src;
                dev = std::move(d);
                break;
            }
            case 'e': {
                auto d = std::make_unique<VCVS>();
                d->a = n(0), d->b = n(1), d->cp = n(2), d->cn = n(3), d->gain = e.value;
                dev = std::move(d);
                break;
            }
            case 'g': {
                auto d = std::make_unique<VCCS>();
                d->a = n(0), d->b = n(1), d->cp = n(2), d->cn = n(3), d->gm = e.value;
                dev = std::move(d);
                break;
            }
            case 'f': {
                auto d = std::make_unique<CCCS>();
                d->a = n(0), d->b = n(1), d->gain = e.value, d->ref = e.refs[0];
                dev = std::move(d);
                break;
            }
            case 'h': {
                auto d = std::make_unique<CCVS>();
                d->a = n(0), d->b = n(1), d->r = e.value, d->ref = e.refs[0];
                dev = std::move(d);
                break;
            }
            case 'd': {
                const ModelCard& m = model(net, e, {"d"});
                checkParams(ckt, m, {"is", "n", "rs", "cjo", "cj0", "vj", "m", "fc", "tt", "bv", "ibv"});
                auto d = std::make_unique<Diode>();
                d->a = n(0), d->k = n(1);
                d->is = param(&m, "is", 1e-14), d->n = param(&m, "n", 1), d->rs = param(&m, "rs", 0);
                d->bv = param(&m, "bv", 0), d->ibv = param(&m, "ibv", 1e-3);
                d->cjo = param(&m, "cjo", param(&m, "cj0", 0)), d->vj = param(&m, "vj", 1);
                d->m = param(&m, "m", 0.5), d->fc = param(&m, "fc", 0.5), d->tt = param(&m, "tt", 0);
                d->area = e.value, d->off = e.off;
                dev = std::move(d);
                break;
            }
            case 'q': {
                const ModelCard& m = model(net, e, {"npn", "pnp"});
                checkParams(ckt, m, {"is", "bf", "nf", "vaf", "va", "ikf", "ik", "ise", "ne", "br", "nr", "var", "vb",
                                     "ikr", "isc", "nc", "rb", "rc", "re", "cje", "vje", "pe", "mje", "me", "cjc",
                                     "vjc", "pc", "mjc", "mc", "tf", "tr", "fc"});
                auto d = std::make_unique<BJT>();
                d->c = n(0), d->b = n(1), d->e = n(2);
                d->pol = m.type == "npn" ? 1 : -1;
                d->is = param(&m, "is", 1e-16), d->bf = param(&m, "bf", 100), d->nf = param(&m, "nf", 1);
                d->vaf = param(&m, "vaf", param(&m, "va", 0)), d->ikf = param(&m, "ikf", param(&m, "ik", 0));
                d->ise = param(&m, "ise", 0), d->ne = param(&m, "ne", 1.5);
                d->br = param(&m, "br", 1), d->nr = param(&m, "nr", 1);
                d->var = param(&m, "var", param(&m, "vb", 0)), d->ikr = param(&m, "ikr", 0);
                d->isc = param(&m, "isc", 0), d->nc = param(&m, "nc", 2);
                d->rb = param(&m, "rb", 0), d->rc = param(&m, "rc", 0), d->re = param(&m, "re", 0);
                d->cje = param(&m, "cje", 0), d->vje = param(&m, "vje", param(&m, "pe", 0.75));
                d->mje = param(&m, "mje", param(&m, "me", 0.33));
                d->cjc = param(&m, "cjc", 0), d->vjc = param(&m, "vjc", param(&m, "pc", 0.75));
                d->mjc = param(&m, "mjc", param(&m, "mc", 0.33));
                d->tf = param(&m, "tf", 0), d->tr = param(&m, "tr", 0), d->fc = param(&m, "fc", 0.5);
                d->area = e.value, d->off = e.off;
                dev = std::move(d);
                break;
            }
            case 'm': {
                const ModelCard& m = model(net, e, {"nmos", "pmos"});
                checkParams(ckt, m, {"level", "vto", "vt0", "kp", "gamma", "phi", "lambda", "is", "ld", "cbd", "cbs",
                                     "pb", "mj", "fc", "cgso", "cgdo", "cgbo"});
                auto d = std::make_unique<MOSFET>();
                d->d = n(0), d->g = n(1), d->s = n(2), d->bk = n(3);
                d->pol = m.type == "nmos" ? 1 : -1;
                d->vto = d->pol * param(&m, "vto", param(&m, "vt0", 0));
                d->kp = param(&m, "kp", 2e-5), d->gamma = param(&m, "gamma", 0), d->phi = param(&m, "phi", 0.6);
                d->lambda = param(&m, "lambda", 0), d->is = param(&m, "is", 1e-14), d->ld = param(&m, "ld", 0);
                d->cbd0 = param(&m, "cbd", 0), d->cbs0 = param(&m, "cbs", 0), d->pb = param(&m, "pb", 0.8);
                d->mj = param(&m, "mj", 0.5), d->fc = param(&m, "fc", 0.5);
                d->cgso = param(&m, "cgso", 0), d->cgdo = param(&m, "cgdo", 0), d->cgbo = param(&m, "cgbo", 0);
                auto get = [&](const char* k) {
                    auto it = e.params.find(k);
                    return it == e.params.end() ? 100e-6 : it->second;
                };
                d->l = get("l"), d->w = get("w");
                d->off = e.off;
                dev = std::move(d);
                break;
            }
            case 'k': {
                auto d = std::make_unique<Mutual>();
                d->r1 = e.refs[0], d->r2 = e.refs[1], d->k = e.value;
                dev = std::move(d);
                break;
            }
            default:
                throw ParseError(e.line, "unsupported element " + e.name);
        }
        dev->name = e.name;
        dev->line = e.line;
        ckt.byName_[e.name] = dev.get();
        ckt.devices.push_back(std::move(dev));
    }
    for (auto& d : ckt.devices) d->setup(ckt);
    for (const auto& [node, v] : net.ic)
        if (ckt.findNode(node) == -2) throw ParseError(0, ".ic names unknown node " + node);
    for (const auto& [node, v] : net.nodeset)
        if (ckt.findNode(node) == -2) throw ParseError(0, ".nodeset names unknown node " + node);
    return ckt;
}

// Lets the simulator sweep a source's DC value.
void setSourceOverride(Device* d, bool on, double value) {
    if (auto* v = dynamic_cast<VSource*>(d)) v->overridden = on, v->overrideValue = value;
    else if (auto* i = dynamic_cast<ISource*>(d)) i->overridden = on, i->overrideValue = value;
    else throw std::runtime_error(d->name + " is not an independent source");
}

}  // namespace ts
