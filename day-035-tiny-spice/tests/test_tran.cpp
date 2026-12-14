#include "devices.hpp"
#include "helpers.hpp"
#include "test.hpp"

using namespace ts;

namespace {

Result runFirst(Bench& b) { return b.sim.run(b.ckt.netlist.analyses[0]); }

// Linear interpolation of an unknown at time t.
double sample(const Bench& b, const Result& r, const std::string& name, double t) {
    for (size_t k = 1; k < r.points(); k++) {
        if (r.x[k] >= t) {
            double t0 = r.x[k - 1], t1 = r.x[k];
            double v0 = b.at(r.sol[k - 1], name), v1 = b.at(r.sol[k], name);
            return t1 == t0 ? v1 : v0 + (v1 - v0) * (t - t0) / (t1 - t0);
        }
    }
    return b.at(r.sol.back(), name);
}

double peak(const Bench& b, const Result& r, const std::string& name, double from, double to) {
    double m = -1e300;
    for (size_t k = 0; k < r.points(); k++)
        if (r.x[k] >= from && r.x[k] <= to) m = std::max(m, b.at(r.sol[k], name));
    return m;
}

}  // namespace

TEST(tran_waveforms) {
    SourceSpec p;
    p.fn = "pulse";
    p.fnArgs = {0, 5, 1e-9, 2e-9, 4e-9, 10e-9, 30e-9};
    CHECK_NEAR(waveform(p, 0, 1e-9, 1e-6), 0, 0);
    CHECK_NEAR(waveform(p, 2e-9, 1e-9, 1e-6), 2.5, 1e-12);
    CHECK_NEAR(waveform(p, 5e-9, 1e-9, 1e-6), 5, 0);
    CHECK_NEAR(waveform(p, 15e-9, 1e-9, 1e-6), 2.5, 1e-9);
    CHECK_NEAR(waveform(p, 20e-9, 1e-9, 1e-6), 0, 0);
    CHECK_NEAR(waveform(p, 32e-9, 1e-9, 1e-6), 2.5, 1e-9);  // second period
    std::vector<double> bp;
    waveformBreakpoints(p, 1e-9, 70e-9, bp);
    CHECK_EQ(bp.size(), size_t(10));
    CHECK_NEAR(bp.back(), 63e-9, 1e-18);  // edges at 1, 3, 13, 17 ns, then every 30 ns up to 70 ns
    // Zero rise and fall fall back to tstep, width and period to tstop.
    SourceSpec q;
    q.fn = "pulse";
    q.fnArgs = {0, 1, 0, 0, 0};
    CHECK_NEAR(waveform(q, 0.5e-9, 1e-9, 1e-6), 0.5, 1e-12);
    CHECK_NEAR(waveform(q, 0.5e-6, 1e-9, 1e-6), 1, 0);

    SourceSpec s;
    s.fn = "sin";
    s.fnArgs = {1, 2, 1e3, 1e-3, 0, 90};
    CHECK_NEAR(waveform(s, 0, 1e-6, 1e-2), 3, 1e-12);  // before td: vo + va sin(phase)
    CHECK_NEAR(waveform(s, 1.25e-3, 1e-6, 1e-2), 1 + 2 * std::sin(M_PI / 2 + M_PI / 2), 1e-9);
    s.fnArgs = {0, 1, 0, 0, 1e3};
    CHECK_NEAR(waveform(s, 0.25e-2, 1e-6, 1e-2), std::exp(-2.5), 1e-9);  // freq defaults to 1/tstop
    bp.clear();
    waveformBreakpoints(s, 1e-6, 1e-2, bp);
    CHECK(bp.empty());
    s.fnArgs = {0, 1, 1e3, 2e-3};
    waveformBreakpoints(s, 1e-6, 1e-2, bp);
    CHECK_EQ(bp.size(), size_t(1));

    SourceSpec e;
    e.fn = "exp";
    e.fnArgs = {0, 1, 1e-6, 1e-6, 5e-6, 2e-6};
    CHECK_NEAR(waveform(e, 0.5e-6, 1e-7, 1e-5), 0, 0);
    CHECK_NEAR(waveform(e, 2e-6, 1e-7, 1e-5), 1 - std::exp(-1), 1e-12);
    CHECK_NEAR(waveform(e, 7e-6, 1e-7, 1e-5), (1 - std::exp(-6)) - (1 - std::exp(-1)), 1e-12);
    bp.clear();
    waveformBreakpoints(e, 1e-7, 1e-5, bp);
    CHECK_EQ(bp.size(), size_t(2));

    SourceSpec w;
    w.fn = "pwl";
    w.fnArgs = {1, 0, 2, 4, 2, 6, 3, 1};
    CHECK_NEAR(waveform(w, 0, 1, 10), 0, 0);
    CHECK_NEAR(waveform(w, 1.5, 1, 10), 2, 1e-12);
    CHECK_NEAR(waveform(w, 2, 1, 10), 4, 0);  // a jump: the earlier value at the corner
    CHECK_NEAR(waveform(w, 2.5, 1, 10), 3.5, 1e-12);
    CHECK_NEAR(waveform(w, 9, 1, 10), 1, 0);
    bp.clear();
    waveformBreakpoints(w, 1, 10, bp);
    CHECK_EQ(bp.size(), size_t(4));

    SourceSpec dc;
    dc.dc = 7;
    CHECK_NEAR(waveform(dc, 1, 1, 1), 7, 0);
}

TEST(tran_depletion_capacitance) {
    auto a = depletion(-2, 1e-12, 0.8, 0.5, 0.5);
    CHECK_REL(a.c, 1e-12 / std::sqrt(1 + 2 / 0.8), 1e-12);
    // Charge is the integral of capacitance: check by a numerical derivative.
    for (double v : {-3.0, 0.0, 0.3, 0.5, 0.9}) {
        double h = 1e-6;
        double dq = (depletion(v + h, 1e-12, 0.8, 0.5, 0.5).q - depletion(v - h, 1e-12, 0.8, 0.5, 0.5).q) / (2 * h);
        CHECK_REL(dq, depletion(v, 1e-12, 0.8, 0.5, 0.5).c, 1e-6);
    }
    CHECK_NEAR(depletion(1, 0, 0.8, 0.5, 0.5).q, 0, 0);
}

TEST(tran_rc_step_matches_exponential) {
    Bench b("rc\nV1 in 0 PULSE(0 1 0 1n 1n 1 2)\nR1 in out 1k\nC1 out 0 1u\n.tran 10u 5m\n");
    auto r = runFirst(b);
    double err = 0;
    for (size_t k = 0; k < r.points(); k++) {
        double t = r.x[k];
        double expect = t < 1e-9 ? 0 : 1 - std::exp(-(t - 0.5e-9) / 1e-3);
        err = std::max(err, std::fabs(b.at(r.sol[k], "v(out)") - expect));
    }
    CHECK(err < 1e-4);
    CHECK_NEAR(r.x.back(), 5e-3, 1e-15);
    CHECK(b.sim.stats.accepted > 50);
}

TEST(tran_lands_on_breakpoints_and_honors_tstart) {
    Bench b("bp\nV1 in 0 PWL(0 0 1u 1 3u 1 3.5u 0)\nR1 in out 1k\nC1 out 0 1n\n.tran 0.1u 10u 2u\n");
    auto r = runFirst(b);
    CHECK(r.x.front() >= 2e-6 - 1e-15);
    bool hit3 = false, hit35 = false;
    for (double t : r.x) {
        if (std::fabs(t - 3e-6) < 1e-15) hit3 = true;
        if (std::fabs(t - 3.5e-6) < 1e-15) hit35 = true;
    }
    CHECK(hit3);
    CHECK(hit35);
}

TEST(tran_lc_tank_trap_keeps_energy_euler_loses_it) {
    auto lastPeak = [](const char* method) {
        Bench b(std::string("lc\nL1 a 0 1m\nC1 a 0 1u\n.ic v(a)=1\n.options method=") + method +
                "\n.tran 1u 4m uic\n");
        auto r = runFirst(b);
        CHECK_NEAR(b.at(r.sol[0], "v(a)"), 1, 0);
        return peak(b, r, "v(a)", 3.6e-3, 4e-3);
    };
    double trap = lastPeak("trap"), gear = lastPeak("gear"), euler = lastPeak("euler");
    CHECK(trap > 0.999);
    CHECK(gear > 0.99 && gear < trap);
    CHECK(euler < 0.3);
}

TEST(tran_lc_period) {
    Bench b("lc\nL1 a 0 1m\nC1 a 0 1u IC=1\n.tran 0.5u 1m uic\n");
    auto r = runFirst(b);
    // First downward zero crossing at a quarter period.
    double tz = 0;
    for (size_t k = 1; k < r.points(); k++) {
        double v0 = b.at(r.sol[k - 1], "v(a)"), v1 = b.at(r.sol[k], "v(a)");
        if (v0 > 0 && v1 <= 0) {
            tz = r.x[k - 1] + (r.x[k] - r.x[k - 1]) * v0 / (v0 - v1);
            break;
        }
    }
    CHECK_REL(tz, 0.25 * 2 * M_PI * std::sqrt(1e-3 * 1e-6), 1e-3);
}

TEST(tran_rlc_underdamped_step) {
    Bench b("rlc\nV1 in 0 PULSE(0 1 0 1n)\nR1 in a 20\nL1 a out 1m\nC1 out 0 1u\n.tran 1u 2m\n");
    auto r = runFirst(b);
    double alpha = 20 / (2 * 1e-3), w0 = 1 / std::sqrt(1e-9), wd = std::sqrt(w0 * w0 - alpha * alpha);
    double err = 0;
    for (double t = 1e-5; t < 2e-3; t += 7.3e-5) {
        double tt = t - 0.5e-9;
        double expect = 1 - std::exp(-alpha * tt) * (std::cos(wd * tt) + alpha / wd * std::sin(wd * tt));
        err = std::max(err, std::fabs(sample(b, r, "v(out)", t) - expect));
    }
    CHECK(err < 2e-3);
}

TEST(tran_inductor_ramp_and_initial_current) {
    Bench b("ramp\nV1 a 0 PULSE(0 1 0 1n)\nL1 a 0 10m\n.tran 1u 100u uic\n");
    auto r = runFirst(b);
    CHECK_REL(b.at(r.sol.back(), "i(l1)"), 1 * (100e-6 - 0.5e-9) / 10e-3, 1e-4);
    Bench c("lr\nL1 a 0 1m IC=1m\nR1 a 0 1k\n.tran 0.01u 2u uic\n");
    auto q = runFirst(c);
    // i(t) = 1 mA exp(-t R / L), tau = 1 us
    CHECK_REL(sample(c, q, "i(l1)", 1e-6), 1e-3 * std::exp(-1), 2e-3);
}

TEST(tran_transformer_turns_ratio) {
    Bench b(
        "xfmr\nV1 p 0 SIN(0 10 1k)\nL1 p 0 10m\nL2 s 0 2.5m\nK1 L1 L2 1\nR1 s 0 1k\n.tran 5u 3m uic\n");
    auto r = runFirst(b);
    // Ideal coupling, turns ratio sqrt(L2/L1) = 0.5.
    CHECK_REL(peak(b, r, "v(s)", 1e-3, 3e-3), 5, 5e-3);
}

TEST(tran_capacitor_ic_with_uic_discharges) {
    Bench b("disch\nC1 a 0 1u IC=5\nR1 a 0 1k\n.tran 10u 3m uic\n");
    auto r = runFirst(b);
    CHECK_REL(sample(b, r, "v(a)", 1e-3), 5 * std::exp(-1), 2e-3);
    CHECK_REL(sample(b, r, "v(a)", 2e-3), 5 * std::exp(-2), 3e-3);
}

TEST(tran_ic_holds_node_during_op) {
    Bench b("ic\nV1 in 0 0\nR1 in a 1k\nC1 a 0 1u\n.ic v(a)=2\n.tran 10u 3m\n");
    auto r = runFirst(b);
    CHECK_NEAR(b.at(r.sol[0], "v(a)"), 2, 1e-5);
    CHECK_REL(sample(b, r, "v(a)", 1e-3), 2 * std::exp(-1), 2e-3);
}

TEST(tran_half_wave_rectifier) {
    Bench b(
        "rect\nV1 in 0 SIN(0 10 60)\nD1 in out dm\nC1 out 0 100u\nR1 out 0 1k\n"
        ".model dm d is=1e-14 rs=0.1 cjo=10p tt=5n\n.tran 50u 50m\n");
    auto r = runFirst(b);
    double vmax = peak(b, r, "v(out)", 30e-3, 50e-3), vmin = -peak(b, r, "-", 0, -1);
    (void)vmin;
    CHECK(vmax > 9.1 && vmax < 9.5);  // one diode drop below the peak
    double low = 1e9;
    for (size_t k = 0; k < r.points(); k++)
        if (r.x[k] > 30e-3) low = std::min(low, b.at(r.sol[k], "v(out)"));
    // Ripple about I / (f C) = 9.3 mA / (60 * 100 uF) = 1.5 V
    CHECK(vmax - low > 1.0 && vmax - low < 1.7);
}

TEST(tran_cmos_ring_oscillator_oscillates) {
    Bench b(
        "ring\nVdd vdd 0 PULSE(0 3.3 0 1n)\n"
        ".subckt inv in out vdd\nMp out in vdd vdd pm L=1u W=4u\nMn out in 0 0 nm L=1u W=2u\n.ends\n"
        "X1 a b vdd inv\nX2 b c vdd inv\nX3 c a vdd inv\n"
        "Ca a 0 20f\nCb b 0 20f\nCc c 0 20f\n"
        ".model nm nmos vto=0.6 kp=100u cgso=0.3n cgdo=0.3n cbd=5f cbs=5f\n"
        ".model pm pmos vto=-0.6 kp=50u cgso=0.3n cgdo=0.3n cbd=5f cbs=5f\n"
        ".ic v(a)=0\n.tran 0.05n 20n\n");
    auto r = runFirst(b);
    std::vector<double> rises;
    for (size_t k = 1; k < r.points(); k++) {
        double v0 = b.at(r.sol[k - 1], "v(a)"), v1 = b.at(r.sol[k], "v(a)");
        if (v0 < 1.65 && v1 >= 1.65) rises.push_back(r.x[k]);
    }
    CHECK(rises.size() >= 4);
    if (rises.size() >= 4) {
        double p1 = rises[rises.size() - 1] - rises[rises.size() - 2];
        double p2 = rises[rises.size() - 2] - rises[rises.size() - 3];
        CHECK_REL(p1, p2, 0.02);  // a steady period
    }
}

TEST(tran_bjt_switch_with_charge_storage) {
    Bench b(
        "switch\nVcc vcc 0 5\nVin in 0 PULSE(0 5 10n 1n 1n 50n 100n)\nRb in b 4.7k\nRc vcc c 1k\n"
        "Q1 c b 0 qm\n.model qm npn is=1e-15 bf=100 cje=2p cjc=1p tf=0.5n tr=10n vaf=50\n.tran 0.5n 200n\n");
    auto r = runFirst(b);
    CHECK(sample(b, r, "v(c)", 50e-9) < 0.3);  // saturated
    CHECK(sample(b, r, "v(c)", 5e-9) > 4.9);   // off
    // Storage time: the collector is still low a few ns after the base drive drops at 62 ns.
    CHECK(sample(b, r, "v(c)", 64e-9) < 1.0);
    CHECK(sample(b, r, "v(c)", 75e-9) < 0.3);
    // Then it climbs through the 1k load; ngspice 42 gives about 3.03 V at 100 ns.
    CHECK_NEAR(sample(b, r, "v(c)", 100e-9), 3.0, 0.2);
}

TEST(tran_diode_reverse_recovery) {
    const std::string net =
        "recovery\nV1 in 0 PWL(0 1 10n 1 10.1n -1)\nR1 in a 100\nD1 a 0 dm\n"
        ".model dm d is=1e-14 tt=10n\n.tran 0.1n 40n\n";
    Bench b(net);
    auto r = runFirst(b);
    // Stored charge keeps the diode on briefly: current flows backwards, about -1.7 V / 100 ohm.
    CHECK(sample(b, r, "v(a)", 11.5e-9) > 0.4);
    CHECK(-sample(b, r, "i(v1)", 11.5e-9) < -0.012);
    // After the snap, trapezoidal integration rings around -1 V, just as ngspice 42 does.
    double a = sample(b, r, "v(a)", 30e-9);
    CHECK(a < -0.5 && a > -1.5);
    // Gear (BDF2) damps that ringing and settles on the source.
    Bench g(net + ".options method=gear\n");
    auto rg = runFirst(g);
    CHECK(sample(g, rg, "v(a)", 11.5e-9) > 0.4);
    CHECK_NEAR(sample(g, rg, "v(a)", 39e-9), -1, 1e-3);
}

TEST(tran_mosfet_bulk_junction_caps_and_gate_bulk) {
    Bench b(
        "mos caps\nVd d 0 PULSE(0 2 1n 1n)\nVg g 0 0\nM1 d g 0 0 nm\nR1 g 0 1k\n"
        ".model nm nmos vto=1 kp=1m cbd=1p cbs=1p cgbo=1n pb=0.7 mj=0.4\n.tran 0.1n 5n\n");
    auto r = runFirst(b);
    // The drain edge charges the bulk-drain junction: current flows in Vd during the ramp.
    CHECK(-sample(b, r, "i(vd)", 1.5e-9) > 1e-4);
    CHECK_NEAR(-sample(b, r, "i(vd)", 4.9e-9), 0, 1e-9);
}

TEST(tran_errors) {
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nK1 L1 L2 0.5\nL1 a 0 1m\n")), "no inductor");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nL1 a 0 0\n")), "zero inductance");
}
