#include <cmath>

#include "helpers.hpp"
#include "test.hpp"

using namespace ts;

namespace {

struct Ac {
    Bench b;
    Result r;
    explicit Ac(const std::string& net) : b(net), r(b.sim.run(b.ckt.netlist.analyses[0])) {}
    cplx at(size_t k, const std::string& name) const { return r.csol[k][b.u(name)]; }
};

double deg(cplx z) { return std::arg(z) * 180 / M_PI; }

}  // namespace

TEST(ac_frequency_grids) {
    AnalysisCard a;
    a.kind = AnalysisCard::AC;
    a.scale = "dec", a.points = 10, a.fstart = 1, a.fstop = 1e3;
    auto f = Simulator::acFrequencies(a);
    CHECK_EQ(f.size(), size_t(31));
    CHECK_REL(f.back(), 1e3, 1e-12);
    CHECK_REL(f[10], 10, 1e-12);
    a.scale = "oct", a.points = 2, a.fstart = 100, a.fstop = 800;
    f = Simulator::acFrequencies(a);
    CHECK_EQ(f.size(), size_t(7));
    CHECK_REL(f[1], 100 * std::sqrt(2.0), 1e-12);
    a.scale = "lin", a.points = 5, a.fstart = 0.5, a.fstop = 2.5;
    f = Simulator::acFrequencies(a);
    CHECK_EQ(f.size(), size_t(5));
    CHECK_NEAR(f[1], 1.0, 1e-15);
    a.points = 1;
    CHECK_EQ(Simulator::acFrequencies(a).size(), size_t(1));
}

TEST(ac_rc_lowpass_corner) {
    // fc = 1 / (2 pi R C) = 159.15 Hz: -3 dB and -45 degrees there.
    double fc = 1 / (2 * M_PI * 1e3 * 1e-6);
    Ac a("rc\nV1 in 0 ac 1\nR1 in out 1k\nC1 out 0 1u\n.ac lin 1 " + std::to_string(fc) + " " +
         std::to_string(fc) + "\n");
    CHECK_REL(std::abs(a.at(0, "v(out)")), 1 / std::sqrt(2.0), 1e-5);
    CHECK_NEAR(deg(a.at(0, "v(out)")), -45, 1e-3);
    // The source current leads: i(v1) flows out of the + terminal as -i.
    cplx z = a.at(0, "v(in)") / -a.at(0, "i(v1)");
    CHECK_REL(z.real(), 1e3, 1e-9);
    CHECK_REL(-z.imag(), 1e3, 1e-5);
}

TEST(ac_series_rlc_resonance_and_q) {
    // f0 = 1 / (2 pi sqrt(L C)) = 5.033 kHz, Q = sqrt(L / C) / R = 10.
    Ac a("rlc\nV1 in 0 ac 1\nL1 in m 10m\nC1 m out 100n\nR1 out 0 31.6227766\n.ac lin 2001 4k 6k\n");
    size_t best = 0;
    for (size_t k = 0; k < a.r.points(); k++)
        if (std::abs(a.at(k, "v(out)")) > std::abs(a.at(best, "v(out)"))) best = k;
    double f0 = 1 / (2 * M_PI * std::sqrt(10e-3 * 100e-9));
    CHECK_REL(a.r.x[best], f0, 2e-4);
    CHECK_REL(std::abs(a.at(best, "v(out)")), 1, 1e-6);
    // -3 dB bandwidth f0 / Q.
    double lo = 0, hi = 0;
    for (size_t k = 0; k < a.r.points(); k++) {
        if (std::abs(a.at(k, "v(out)")) >= 1 / std::sqrt(2.0)) {
            if (lo == 0) lo = a.r.x[k];
            hi = a.r.x[k];
        }
    }
    CHECK_REL(hi - lo, f0 / 10, 1e-2);
}

TEST(ac_source_phase_and_current_source) {
    Ac a("phase\nV1 in 0 ac 2 90\nR1 in 0 1k\nI1 0 x ac 1m -30\nR2 x 0 2k\nC2 x 0 1u\n.ac lin 1 1k 1k\n");
    CHECK_REL(std::abs(a.at(0, "v(in)")), 2, 1e-12);
    CHECK_NEAR(deg(a.at(0, "v(in)")), 90, 1e-9);
    // 1 mA into 2k || 1u: the current flows from 0 through the source into x.
    cplx zc(0, -1 / (2 * M_PI * 1e3 * 1e-6));
    cplx z = 2e3 * zc / (2e3 + zc);
    cplx want = std::polar(1e-3, -30 * M_PI / 180) * z;
    CHECK_REL(std::abs(a.at(0, "v(x)")), std::abs(want), 1e-9);
    CHECK_NEAR(deg(a.at(0, "v(x)")), deg(want), 1e-6);
}

TEST(ac_coupled_inductors_turns_ratio) {
    // With k = 1 the secondary is exactly sqrt(L2 / L1) times the primary, any load.
    // A current drive, since a voltage source straight across L1 is a DC short.
    Ac a("xfmr\nI1 0 p ac 1m\nL1 p 0 10m\nL2 s 0 2.5m\nK1 L1 L2 1\nR1 s 0 50\n.ac dec 3 10 100k\n");
    for (size_t k = 0; k < a.r.points(); k++) {
        cplx ratio = a.at(k, "v(s)") / a.at(k, "v(p)");
        CHECK_REL(ratio.real(), 0.5, 1e-9);
        CHECK_NEAR(ratio.imag(), 0, 1e-9);
    }
}

TEST(ac_diode_small_signal_resistance_and_diffusion_capacitance) {
    Ac a("diode\nV1 in 0 dc 5 ac 1\nR1 in a 1k\nD1 a 0 dm\n.model dm d is=1e-14 tt=1u\n.ac dec 10 1 1meg\n");
    double vd = a.b.sim.op()[a.b.u("v(a)")];
    // Small-signal conductance from the diode equation at the operating point.
    double rd = 1 / (1e-14 / thermalVoltage() * std::exp(vd / thermalVoltage()) + 1e-12);
    // Low frequency: a divider of R1 and rd.
    CHECK_REL(std::abs(a.at(0, "v(a)")), rd / (1e3 + rd), 1e-4);
    // tt * gd of diffusion capacitance: corner at 1 / (2 pi (R1 || rd) C).
    double c = 1e-6 / rd, rp = 1e3 * rd / (1e3 + rd);
    double fc = 1 / (2 * M_PI * rp * c);
    for (size_t k = 0; k < a.r.points(); k++) {
        cplx want = rd / (1e3 + rd) / cplx(1, a.r.x[k] / fc);
        CHECK_REL(std::abs(a.at(k, "v(a)")), std::abs(want), 2e-3);
    }
}

// References from ngspice 42 (wrdata vm vp), printed to 9 digits.
TEST(ac_common_emitter_amplifier_matches_ngspice) {
    Ac a(
        "ce amp\nVcc vcc 0 12\nVin in 0 dc 0 ac 1\nC1 in b 10u\nR1 vcc b 100k\nR2 b 0 22k\n"
        "Rc vcc c 4.7k\nRe e 0 1k\nCe e 0 100u\nQ1 c b e qn\n"
        ".model qn npn is=1e-14 bf=150 vaf=80 rb=50 cje=10p cjc=4p tf=0.4n\n.ac dec 4 10 1g\n");
    CHECK_EQ(a.r.points(), size_t(33));
    struct Ref { size_t k; double mag, ph; };
    for (Ref ref : {Ref{0, 2.69650431e+01, -1.75635308}, Ref{8, 2.21980604e+02, -3.05999041},
                    Ref{20, 2.17299302e+02, 2.91693240}, Ref{28, 9.45656916e+00, 1.29152544},
                    Ref{32, 3.18599286e-01, 5.71296893e-02}}) {
        CHECK_REL(std::abs(a.at(ref.k, "v(c)")), ref.mag, 1e-7);
        CHECK_NEAR(std::arg(a.at(ref.k, "v(c)")), ref.ph, 1e-7);
    }
}

TEST(ac_common_source_with_overlap_and_junction_caps_matches_ngspice) {
    Ac a(
        "cs amp\nVdd vdd 0 5\nVg g 0 dc 1.6 ac 1\nRd vdd d 10k\nM1 d g 0 0 nm w=10u l=1u\n"
        ".model nm nmos vto=1 kp=100u lambda=0.02 cgso=2n cgdo=2n cbd=50f cbs=50f\n.ac dec 2 1k 10g\n");
    struct Ref { size_t k; double mag, ph; };
    for (Ref ref : {Ref{0, 6.14928215, 3.14158987}, Ref{10, 5.95425513, 2.86859198},
                    Ref{12, 2.25880271, 1.74472177}, Ref{14, 5.25013024e-01, 5.07815906e-01}}) {
        CHECK_REL(std::abs(a.at(ref.k, "v(d)")), ref.mag, 1e-7);
        CHECK_NEAR(std::arg(a.at(ref.k, "v(d)")), ref.ph, 1e-7);
    }
}

TEST(ac_dense_and_sparse_agree) {
    const std::string net =
        "ladder\nV1 n0 0 ac 1\nR1 n0 n1 1k\nC1 n1 0 1n\nR2 n1 n2 1k\nC2 n2 0 1n\nL3 n2 n3 1m\n"
        "C3 n3 0 1n\nR3 n3 0 1k\n.ac dec 5 1k 10meg\n";
    Ac s(net);
    Ac d(net + ".options dense\n");
    for (size_t k = 0; k < s.r.points(); k++)
        for (size_t u = 0; u < s.r.csol[k].size(); u++)
            CHECK(std::abs(s.r.csol[k][u] - d.r.csol[k][u]) <= 1e-12 * (1 + std::abs(d.r.csol[k][u])));
}
