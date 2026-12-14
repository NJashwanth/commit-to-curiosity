#include "devices.hpp"
#include "helpers.hpp"
#include "test.hpp"

using namespace ts;

TEST(dc_divider_and_source_current) {
    Bench b("divider\nV1 in 0 10\nR1 in out 3k\nR2 out 0 1k\n.op\n");
    auto x = b.sim.op();
    CHECK_NEAR(b.at(x, "v(out)"), 2.5, 1e-12);
    CHECK_NEAR(b.at(x, "i(v1)"), -2.5e-3, 1e-15);  // SPICE sign: current into + terminal
    CHECK_EQ(b.sim.stats.opMethod, std::string("newton"));
}

TEST(dc_wheatstone_bridge) {
    Bench b(
        "bridge\nV1 top 0 12\nR1 top a 1k\nR2 a 0 2k\nR3 top c 3k\nR4 c 0 1k\nR5 a c 500\n");
    auto x = b.sim.op();
    // Nodal analysis by hand: G * [va vc] = I
    double g1 = 1e-3, g2 = 0.5e-3, g3 = 1 / 3e3, g4 = 1e-3, g5 = 2e-3;
    double a11 = g1 + g2 + g5, a12 = -g5, a21 = -g5, a22 = g3 + g4 + g5;
    double b1 = 12 * g1, b2 = 12 * g3;
    double det = a11 * a22 - a12 * a21;
    CHECK_NEAR(b.at(x, "v(a)"), (b1 * a22 - a12 * b2) / det, 1e-12);
    CHECK_NEAR(b.at(x, "v(c)"), (a11 * b2 - a21 * b1) / det, 1e-12);
}

TEST(dc_current_source_direction) {
    // I1 pushes 1 mA from node 0 through the source into node a.
    Bench b("isrc\nI1 0 a 1m\nR1 a 0 2k\n");
    auto x = b.sim.op();
    CHECK_NEAR(b.at(x, "v(a)"), 2.0, 1e-12);
}

TEST(dc_controlled_sources) {
    Bench b(
        "controlled\n"
        "Vin in 0 0.5\n"
        "* ideal inverting amplifier with a VCVS op-amp\n"
        "R1 in m 1k\nR2 m out 10k\nE1 out 0 0 m 1e6\n"
        "* VCCS: 2 mS * v(in) into 1k\n"
        "G1 0 g in 0 2m\nRg g 0 1k\n"
        "* CCCS mirrors the current in Vs times 3\n"
        "Vs in s 0\nRs s 0 500\nF1 0 f Vs 3\nRf f 0 1k\n"
        "* CCVS: 100 ohm transresistance\n"
        "H1 h 0 Vs 100\nRh h 0 1k\n");
    auto x = b.sim.op();
    CHECK_NEAR(b.at(x, "v(out)"), -5.0, 1e-4);
    CHECK_NEAR(b.at(x, "v(g)"), 1.0, 1e-12);
    double is = 0.5 / 500;
    CHECK_NEAR(b.at(x, "i(vs)"), is, 1e-15);
    CHECK_NEAR(b.at(x, "v(f)"), 3 * is * 1000, 1e-12);
    CHECK_NEAR(b.at(x, "v(h)"), 100 * is, 1e-12);
}

TEST(dc_inductor_is_a_short_capacitor_is_open) {
    Bench b("lc\nV1 a 0 5\nL1 a b 1m\nR1 b 0 1k\nC1 b c 1u\nR2 c 0 1k\n");
    auto x = b.sim.op();
    CHECK_NEAR(b.at(x, "v(b)"), 5, 1e-12);
    CHECK_NEAR(b.at(x, "i(l1)"), 5e-3, 1e-15);
    CHECK_NEAR(b.at(x, "v(c)"), 0, 1e-12);
}

TEST(dc_diode_resistor_matches_shockley) {
    Bench b("diode\nV1 a 0 5\nR1 a d 1k\nD1 d 0 dm\n.model dm d is=1e-14 n=1.2\n");
    auto x = b.sim.op();
    double vt = thermalVoltage() * 1.2;
    double vd = bisect([&](double v) { return 1e-14 * (std::exp(v / vt) - 1) + 1e-12 * v - (5 - v) / 1e3; }, 0, 1);
    CHECK_NEAR(b.at(x, "v(d)"), vd, 1e-6);
}

TEST(dc_diode_series_resistance_and_area) {
    Bench b("diode rs\nV1 a 0 1\nD1 a 0 dm 2\n.model dm d is=1e-14 rs=10\n");
    auto x = b.sim.op();
    double vt = thermalVoltage();
    // Area 2: IS doubles, RS halves to 5 ohm. Solve i = 2e-14 (exp((1 - 5 i)/vt) - 1).
    double i = bisect([&](double c) { return 2e-14 * (std::exp((1 - 5 * c) / vt) - 1) - c; }, 0, 0.2);
    CHECK_NEAR(-b.at(x, "i(v1)"), i, i * 1e-5);
}

TEST(dc_zener_breakdown) {
    Bench b("zener\nV1 a 0 12\nR1 a k 1k\nD1 0 k dz\n.model dz d is=1e-14 bv=5.1 ibv=1m\n");
    auto x = b.sim.op();
    double vk = b.at(x, "v(k)");
    CHECK(vk > 5.1 && vk < 5.4);
    // Current through the zener at exactly -bv is ibv by construction.
    auto j = junctionIV(-5.1, 1e-14, thermalVoltage(), 0, 0);
    CHECK(j.i < 0);
}

TEST(dc_junction_iv_regions) {
    double vt = thermalVoltage();
    auto f = junctionIV(0.6, 1e-14, vt, 0, 0);
    CHECK_REL(f.i, 1e-14 * (std::exp(0.6 / vt) - 1), 1e-12);
    auto r = junctionIV(-1, 1e-14, vt, 0, 0);
    CHECK(r.i < 0 && r.i > -1.01e-14);
    CHECK(r.g > 0);
    auto bd = junctionIV(-6, 1e-14, vt, 5, 0);
    CHECK(bd.i < -1e-6);
    // The reverse cubic joins the exponential smoothly at -3 vt.
    auto a = junctionIV(-3 * vt + 1e-9, 1e-14, vt, 0, 0);
    auto c = junctionIV(-3 * vt - 1e-9, 1e-14, vt, 0, 0);
    CHECK_NEAR(a.i, c.i, 1e-20);
}

TEST(dc_pnjlim_limits_large_steps) {
    double vt = thermalVoltage(), vcrit = vt * std::log(vt / (M_SQRT2 * 1e-14));
    bool lim = false;
    double v = pnjlim(5.0, 0.6, vt, vcrit, lim);
    CHECK(lim);
    CHECK(v < 0.8);
    v = pnjlim(0.61, 0.6, vt, vcrit, lim);
    CHECK(!lim);
    v = pnjlim(5.0, -1.0, vt, vcrit, lim);
    CHECK(lim && v < 1);
    v = pnjlim(-10, 0.5, vt, vcrit, lim);
    CHECK(lim);
    CHECK_NEAR(v, -1.5, 1e-12);
    v = pnjlim(vcrit + 1, 0.3, vt * 1e-3, vcrit, lim);  // arg <= 0 path
    CHECK(lim);
}

TEST(dc_fet_limiters) {
    CHECK_NEAR(limvds(20, 1), 4, 0);
    CHECK_NEAR(limvds(-5, 1), -0.5, 0);
    CHECK_NEAR(limvds(30, 5), 17, 0);
    CHECK_NEAR(limvds(1, 5), 2, 0);
    CHECK_NEAR(limvds(4, 5), 4, 0);
    CHECK_NEAR(fetlim(10, 0, 1), 1.5, 1e-12);   // off, stepping far up stops just above vto
    CHECK_NEAR(fetlim(-20, 0, 1), -4, 1e-12);   // off, big step down limited
    CHECK_NEAR(fetlim(0.2, 1.2, 1), 0.5, 1e-12);  // near threshold going down
    CHECK_NEAR(fetlim(9, 1.2, 1), 5, 1e-12);    // near threshold going up
    CHECK_NEAR(fetlim(30, 6, 1), 18, 1e-12);    // well on, large step up
    CHECK_NEAR(fetlim(-10, 6, 1), 3, 1e-12);    // well on, falling below vto+3.5
    CHECK_NEAR(fetlim(-30, 20, 1), 3, 1e-12);   // well on, dropping toward cutoff stops at vto+2
    CHECK_NEAR(fetlim(0.6, 0, 1), 0.6, 1e-12);
}

TEST(dc_bjt_forward_active_gummel_poon) {
    Bench b(
        "bjt\nVbe b 0 0.65\nVce c 0 5\nQ1 c b 0 qm\n"
        ".model qm npn is=1e-15 bf=150 br=2 vaf=80\n");
    auto x = b.sim.op();
    double vt = thermalVoltage();
    double cbe = 1e-15 * (std::exp(0.65 / vt) - 1), vbc = 0.65 - 5;
    double cbc = junctionIV(vbc, 1e-15, vt, 0, 0).i;
    double qb = 1 / (1 - vbc / 80);
    double ic = (cbe - cbc) / qb - cbc / 2 - 1e-12 * vbc;
    double ib = cbe / 150 + 1e-12 * 0.65 + cbc / 2 + 1e-12 * vbc;
    CHECK_REL(-b.at(x, "i(vce)"), ic, 1e-9);
    CHECK_REL(-b.at(x, "i(vbe)"), ib, 1e-9);
}

TEST(dc_bjt_common_emitter_bias_and_pnp_mirror) {
    Bench b(
        "ce\nVcc vcc 0 12\nRb vcc b 1meg\nRc vcc c 2k\nQ1 c b 0 qn\n"
        "* pnp current mirror sourcing into 5k\n"
        "Rref ref 0 10k\nQ2 ref ref vcc qp\nQ3 out ref vcc qp\nRl out 0 5k\n"
        ".model qn npn is=1e-15 bf=100\n.model qp pnp is=1e-15 bf=200\n");
    auto x = b.sim.op();
    double vb = b.at(x, "v(b)"), vc = b.at(x, "v(c)");
    double ib = (12 - vb) / 1e6, ic = (12 - vc) / 2e3;
    CHECK(vb > 0.55 && vb < 0.75);
    CHECK_REL(ic / ib, 100, 1e-3);
    double iref = b.at(x, "v(ref)") / 10e3, iout = b.at(x, "v(out)") / 5e3;
    CHECK_REL(iout, iref, 0.02);
}

TEST(dc_bjt_resistances_and_high_injection) {
    Bench b(
        "bjt r\nVbe b 0 0.8\nVce c 0 3\nQ1 c b 0 qm\nQ2 c b 0 qk\n"
        ".model qm npn is=1e-15 bf=100 rb=100 rc=10 re=1 ise=1e-14 isc=1e-14 var=50\n"
        ".model qk npn is=1e-15 bf=100 ikf=10m ikr=1m\n");
    auto x = b.sim.op();
    double ic = -b.at(x, "i(vce)");
    CHECK(ic > 0);
    // Emitter resistance and high injection both cut the current well below the ideal value.
    double ideal = 2e-15 * std::exp(0.8 / thermalVoltage());
    CHECK(ic < 0.5 * ideal);
}

TEST(dc_nmos_saturation_linear_and_cutoff) {
    auto idAt = [](double vgs, double vds) {
        Bench b("nmos\nVg g 0 " + std::to_string(vgs) + "\nVd d 0 " + std::to_string(vds) +
                "\nM1 d g 0 0 nm L=2u W=20u\n.model nm nmos vto=0.7 kp=100u lambda=0.02\n");
        auto x = b.sim.op();
        return -b.at(x, "i(vd)");
    };
    double beta = 100e-6 * 20 / 2;
    CHECK_REL(idAt(2.0, 3.0), beta / 2 * 1.3 * 1.3 * (1 + 0.02 * 3), 1e-6);
    CHECK_REL(idAt(2.0, 0.5), beta * (1 + 0.02 * 0.5) * 0.5 * (1.3 - 0.25), 1e-6);
    CHECK_NEAR(idAt(0.5, 3.0), 0, 1e-11);  // only bulk diode leakage and gmin
}

TEST(dc_pmos_and_body_effect) {
    Bench b(
        "pmos\nVdd vdd 0 5\nVg g 0 2\nM1 d g vdd vdd pm L=1u W=10u\nRd d 0 1k\n"
        "Vs2 s2 0 1\nVg2 g2 0 3\nVd2 d2 0 5\nM2 d2 g2 s2 0 nb L=1u W=1u\n"
        ".model pm pmos vto=-1 kp=50u\n.model nb nmos vto=1 kp=100u gamma=0.5 phi=0.6\n");
    auto x = b.sim.op();
    double vd = b.at(x, "v(d)");
    // Saturation: id = beta/2 (vsg - |vt|)^2 = 250u * 2^2 = 1 mA if vsd > 2
    CHECK_REL(vd / 1e3, 0.5 * 500e-6 * 4, 1e-6);
    // Body effect: vsb = 1 raises vt to 1 + 0.5 (sqrt(1.6) - sqrt(0.6))
    double vth = 1 + 0.5 * (std::sqrt(1.6) - std::sqrt(0.6));
    CHECK_REL(-b.at(x, "i(vd2)"), 0.5 * 100e-6 * std::pow(2 - vth, 2), 1e-6);
}

TEST(dc_mos_reverse_mode) {
    // Drain below source: the device runs with source and drain swapped.
    Bench b("rev\nVg g 0 3\nVd d 0 -1\nVb b 0 -1\nM1 d g 0 b nm\n.model nm nmos vto=1 kp=100u\n");
    auto x = b.sim.op();
    double id = -b.at(x, "i(vd)");
    CHECK(id < 0);
    // Swapped: vgs' = 4, vds' = 1, linear: beta (vgs'-vt - vds'/2) vds'
    CHECK_REL(-id, 100e-6 * (3 - 0.5) * 1, 1e-3);
}

TEST(dc_cmos_inverter_sweep) {
    Bench b(
        "inverter\nVdd vdd 0 3.3\nVin in 0 0\n"
        "Mp out in vdd vdd pm L=1u W=20u\nMn out in 0 0 nm L=1u W=10u\n"
        ".model nm nmos vto=0.6 kp=100u lambda=0.01\n.model pm pmos vto=-0.6 kp=50u lambda=0.01\n"
        ".dc Vin 0 3.3 0.05\n");
    auto r = b.sim.run(b.ckt.netlist.analyses[0]);
    CHECK_EQ(r.points(), size_t(67));
    CHECK_NEAR(b.at(r.sol.front(), "v(out)"), 3.3, 1e-3);
    CHECK_NEAR(b.at(r.sol.back(), "v(out)"), 0, 1e-3);
    // Matched betas: the switching point is mid-rail.
    double vm = 0;
    for (size_t k = 1; k < r.points(); k++)
        if (b.at(r.sol[k], "v(out)") < 1.65 && b.at(r.sol[k - 1], "v(out)") >= 1.65) vm = r.x[k];
    CHECK_NEAR(vm, 1.65, 0.05);
}

TEST(dc_nested_sweep_mos_family) {
    Bench b(
        "family\nVd d 0 0\nVg g 0 0\nM1 d g 0 0 nm\n.model nm nmos vto=1 kp=100u\n"
        ".dc Vd 0 5 0.5 Vg 1 3 1\n");
    auto r = b.sim.run(b.ckt.netlist.analyses[0]);
    CHECK_EQ(r.points(), size_t(33));
    CHECK_EQ(r.x2name, std::string("vg"));
    CHECK_NEAR(r.x2.back(), 3, 1e-12);
    // At vg = 3, vd = 5: saturation, 0.5 * 100u * 2^2 = 200 uA
    CHECK_REL(-b.at(r.sol.back(), "i(vd)"), 200e-6, 1e-6);
    // Sources are restored after the sweep.
    auto x = b.sim.op();
    CHECK_NEAR(b.at(x, "v(d)"), 0, 1e-15);
}

TEST(dc_sweep_current_source_and_errors) {
    Bench b("i sweep\nI1 0 a 0\nR1 a 0 1k\n.dc I1 0 1m 0.5m\n.dc R1 0 1 1\n.dc Vx 0 1 1\n");
    auto r = b.sim.run(b.ckt.netlist.analyses[0]);
    CHECK_NEAR(b.at(r.sol.back(), "v(a)"), 1, 1e-12);
    CHECK_THROWS_WITH(b.sim.run(b.ckt.netlist.analyses[1]), "no independent source");
    CHECK_THROWS_WITH(b.sim.run(b.ckt.netlist.analyses[2]), "no independent source");
    CHECK_THROWS(setSourceOverride(b.ckt.devices[1].get(), true, 1));
}

TEST(dc_singular_floating_node) {
    Bench b("float\nV1 a 0 1\nR1 a 0 1k\nC1 a f 1u\n");
    CHECK_THROWS_WITH(b.sim.op(), "v(f)");
    Bench c("vloop\nV1 a 0 1\nV2 a 0 2\n");
    CHECK_THROWS_WITH(c.sim.op(), "singular");
}

TEST(dc_dense_solver_option_agrees) {
    std::string net =
        "opt\nVcc vcc 0 12\nRb vcc b 470k\nRc vcc c 2k\nQ1 c b e qn\nRe e 0 100\n"
        ".model qn npn is=1e-15 bf=100 vaf=50\n";
    Bench s(net), d(net + ".options solver=dense reltol=1e-6\n");
    auto xs = s.sim.op(), xd = d.sim.op();
    CHECK_NEAR(s.at(xs, "v(c)"), d.at(xd, "v(c)"), 1e-4);
    CHECK_NEAR(d.ckt.opt.reltol, 1e-6, 0);
}

TEST(dc_convergence_aids_rescue_hard_circuits) {
    // A stiff diode stack driven hard, with Newton given too few iterations
    // on its own: the stepping methods still find the answer.
    std::string body =
        "V1 a 0 100\nR1 a b 1\nD1 b c dm\nD2 c d dm\nD3 d 0 dm\n.model dm d is=1e-16\n";
    Bench easy("easy\n" + body);
    auto x0 = easy.sim.op();
    Bench hard("hard\n" + body + ".options itl1=3\n");
    auto x1 = hard.sim.op();
    CHECK(hard.sim.stats.opMethod == "gmin stepping" || hard.sim.stats.opMethod == "source stepping");
    CHECK_NEAR(hard.at(x1, "v(b)"), easy.at(x0, "v(b)"), 1e-3);
}

TEST(dc_nodeset_and_ic_names_checked) {
    Bench b("ns\nV1 a 0 1\nR1 a b 1k\nR2 b 0 1k\n.nodeset v(b)=0.4\n");
    auto x = b.sim.op();
    CHECK_NEAR(b.at(x, "v(b)"), 0.5, 1e-9);
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nR1 a 0 1\n.ic v(zz)=1\n")), "unknown node");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nR1 a 0 1\n.nodeset v(zz)=1\n")), "unknown node");
}

TEST(dc_build_errors_and_warnings) {
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nD1 a 0 nomodel\n")), "unknown model");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nD1 a 0 q\n.model q npn\n")), "has type");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nF1 a 0 v9 1\n")), "no voltage source");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nH1 a 0 v9 1\n")), "no voltage source");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\n.options method=rk4\n")), "method");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\n.options solver=magic\n")), "solver");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\n.options reltol=abc\n")), "number");
    CHECK_THROWS_WITH(buildCircuit(parseNetlist("t\nM1 d g 0 0 nm l=1u\n.model nm nmos ld=1u\n")), "channel length");
    auto c = buildCircuit(parseNetlist("t\nD1 a 0 dm\n.model dm d foo=1\n.options temp=50 bogus=1 abstol=1p "
                                       "vntol=1u chgtol=1f trtol=5 gmin=1e-13 itl4=20 method=gear\n"));
    CHECK_EQ(c.warnings.size(), size_t(3));
    CHECK_EQ(c.opt.method, std::string("gear"));
    CHECK_NEAR(c.opt.temp, 27, 0);
    CHECK_EQ(c.opt.itl4, 20);
    CHECK(c.find("d1") != nullptr);
    CHECK(c.find("nope") == nullptr);
}

TEST(dc_op_info_strings) {
    Bench b(
        "info\nVcc vcc 0 5\nR1 vcc b 100k\nQ1 c b 0 qn\nR2 vcc c 1k\nD1 vcc dd dm\nR3 dd 0 1k\n"
        "M1 m vcc 0 0 nm\nR4 vcc m 10k\n.model qn npn\n.model dm d\n.model nm nmos vto=1 kp=1m\n");
    auto x = b.sim.op();
    for (auto& d : b.ckt.devices) {
        std::string s = d->opInfo(x);
        if (d->type() == 'q') CHECK(s.find("beta=100") != std::string::npos);
        if (d->type() == 'm') CHECK(s.find("linear") != std::string::npos);
        if (d->type() == 'd') CHECK(s.find("id=") != std::string::npos);
        if (d->type() == 'r') CHECK(s.find("p=") != std::string::npos);
        if (d->type() == 'v') CHECK(s.find("i=") != std::string::npos);
    }
}
