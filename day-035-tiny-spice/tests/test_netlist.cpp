#include "netlist.hpp"
#include "test.hpp"

using namespace ts;

TEST(netlist_title_comments_and_continuations) {
    auto n = parseNetlist(
        "My Circuit Title\n"
        "* a comment\n"
        "R1 in out 1k ; inline comment\n"
        "C1 out 0\n"
        "+ 10uF $ another\n"
        "\n"
        "V1 in 0 DC 5\n"
        ".end\n"
        "R9 a b 1\n");
    CHECK_EQ(n.title, std::string("My Circuit Title"));
    CHECK_EQ(n.elements.size(), size_t(3));
    CHECK_EQ(n.elements[0].name, std::string("r1"));
    CHECK_NEAR(n.elements[0].value, 1000, 0);
    CHECK_NEAR(n.elements[1].value, 1e-5, 1e-20);
    CHECK_EQ(n.elements[1].nodes[1], std::string("0"));
    CHECK_NEAR(n.elements[2].src.dc, 5, 0);
}

TEST(netlist_sources) {
    auto n = parseNetlist(
        "t\n"
        "V1 a 0 5\n"
        "V2 b 0 DC 1 AC 2 45\n"
        "V3 c 0 PULSE(0 5 1n 2n 3n 10n 20n)\n"
        "V4 d 0 SIN(0 1 1k)\n"
        "I1 e 0 PWL(0 0 1m 1 2m 0)\n"
        "V5 f 0 EXP(0 1 1n 2n 5n 3n) AC 1\n"
        "V6 g gnd\n");
    auto& e = n.elements;
    CHECK_NEAR(e[0].src.dc, 5, 0);
    CHECK_NEAR(e[1].src.dc, 1, 0);
    CHECK_NEAR(e[1].src.acMag, 2, 0);
    CHECK_NEAR(e[1].src.acPhase, 45, 0);
    CHECK_EQ(e[2].src.fn, std::string("pulse"));
    CHECK_EQ(e[2].src.fnArgs.size(), size_t(7));
    CHECK_NEAR(e[2].src.dc, 0, 0);
    CHECK_EQ(e[3].src.fn, std::string("sin"));
    CHECK_EQ(e[4].type, 'i');
    CHECK_EQ(e[4].src.fn, std::string("pwl"));
    CHECK_NEAR(e[5].src.acMag, 1, 0);
    CHECK_EQ(e[5].src.fnArgs.size(), size_t(6));
    CHECK_EQ(e[6].nodes[1], std::string("0"));
}

TEST(netlist_devices_and_models) {
    auto n = parseNetlist(
        "t\n"
        "D1 a k dmod\n"
        "Q1 c b e qmod 2\n"
        "Q2 c b e s qmod\n"
        "M1 d g s b nmod L=1u W=10u\n"
        "E1 o 0 p n 100\n"
        "G1 o 0 p n 1m\n"
        "F1 o 0 vsense 10\n"
        "H1 o 0 vsense 1k\n"
        "L1 a b 1m IC=2m\n"
        "L2 c d 1m\n"
        "K1 L1 L2 0.9\n"
        "D2 a k dmod off\n"
        ".model dmod D(IS=1e-14 N=1.5 CJO=2p)\n"
        ".model qmod NPN IS=1f BF=100\n"
        ".model nmod NMOS (LEVEL=1 VTO=0.7 KP=100u)\n");
    auto& e = n.elements;
    CHECK_EQ(e[0].model, std::string("dmod"));
    CHECK_NEAR(e[1].value, 2, 0);
    CHECK_EQ(e[2].nodes.size(), size_t(3));
    CHECK_EQ(e[2].model, std::string("qmod"));
    CHECK_REL(e[3].params.at("l"), 1e-6, 1e-12);
    CHECK_REL(e[3].params.at("w"), 1e-5, 1e-12);
    CHECK_EQ(e[4].nodes.size(), size_t(4));
    CHECK_NEAR(e[5].value, 1e-3, 1e-18);
    CHECK_EQ(e[6].refs[0], std::string("vsense"));
    CHECK_NEAR(e[7].value, 1000, 0);
    CHECK_NEAR(e[8].params.at("ic"), 2e-3, 1e-18);
    CHECK_EQ(e[10].refs[1], std::string("l2"));
    CHECK(e[11].off);
    CHECK_NEAR(n.models.at("dmod").params.at("n"), 1.5, 0);
    CHECK_EQ(n.models.at("qmod").type, std::string("npn"));
    CHECK_NEAR(n.models.at("nmod").params.at("kp"), 1e-4, 1e-19);
}

TEST(netlist_analyses_options_and_outputs) {
    auto n = parseNetlist(
        "t\n"
        ".op\n"
        ".dc V1 0 5 0.1 V2 0 1 0.5\n"
        ".tran 1n 100n 10n 0.5n UIC\n"
        ".ac dec 10 1 1meg\n"
        ".options reltol=1e-4 method=gear keepopinfo\n"
        ".ic V(out)=1 v(in) = 2\n"
        ".nodeset v(x)=0.5\n"
        ".print tran v(out) v(a, b) i(v1)\n"
        ".plot ac vdb(out) vp(out)\n"
        ".save all\n"
        ".temp 50\n"
        ".control\nrun\nplot v(out)\n.endc\n");
    CHECK_EQ(n.analyses.size(), size_t(4));
    CHECK(n.analyses[0].kind == AnalysisCard::OP);
    CHECK_EQ(n.analyses[1].sweeps.size(), size_t(2));
    CHECK_NEAR(n.analyses[1].sweeps[0].step, 0.1, 1e-15);
    CHECK(n.analyses[2].uic);
    CHECK_NEAR(n.analyses[2].tstart, 10e-9, 1e-20);
    CHECK_NEAR(n.analyses[2].tmax, 0.5e-9, 1e-20);
    CHECK_EQ(n.analyses[3].scale, std::string("dec"));
    CHECK_EQ(n.analyses[3].points, 10);
    CHECK_EQ(n.options.at("method"), std::string("gear"));
    CHECK_EQ(n.options.at("keepopinfo"), std::string("1"));
    CHECK_NEAR(n.ic.at("out"), 1, 0);
    CHECK_NEAR(n.ic.at("in"), 2, 0);
    CHECK_NEAR(n.nodeset.at("x"), 0.5, 0);
    CHECK_EQ(n.outputs.size(), size_t(2));
    CHECK_EQ(n.outputs[0].exprs.size(), size_t(3));
    CHECK_EQ(n.outputs[0].exprs[1], std::string("v(a,b)"));
    CHECK(n.outputs[1].plot);
    CHECK_EQ(n.warnings.size(), size_t(1));  // .temp
}

TEST(netlist_subcircuits_flatten_with_prefixes) {
    auto n = parseNetlist(
        "t\n"
        ".subckt inv in out vdd\n"
        "M1 out in vdd vdd pm\n"
        "M2 out in 0 0 nm\n"
        ".model pm pmos vto=-0.7\n"
        ".ends\n"
        ".subckt buf a y vdd\n"
        "X1 a mid vdd inv\n"
        "X2 mid y vdd inv\n"
        ".ends buf\n"
        ".model nm nmos vto=0.7\n"
        "Xb in out vdd buf\n"
        "Vdd vdd 0 3.3\n");
    CHECK_EQ(n.elements.size(), size_t(5));
    CHECK_EQ(n.elements[0].name, std::string("xb.x1.m1"));
    CHECK_EQ(n.elements[0].nodes[0], std::string("xb.mid"));
    CHECK_EQ(n.elements[0].nodes[1], std::string("in"));
    CHECK_EQ(n.elements[0].nodes[2], std::string("vdd"));
    CHECK_EQ(n.elements[1].nodes[2], std::string("0"));
    CHECK_EQ(n.elements[3].nodes[0], std::string("out"));
    CHECK(n.models.count("pm"));
}

TEST(netlist_subcircuit_controlled_source_refs_are_prefixed) {
    auto n = parseNetlist(
        "t\n"
        ".subckt s a b\n"
        "Vs a m 0\n"
        "F1 b 0 vs 2\n"
        "R1 m 0 1k\n"
        ".ends\n"
        "X1 p q s\n");
    CHECK_EQ(n.elements[1].refs[0], std::string("x1.vs"));
    CHECK_EQ(n.elements[0].nodes[1], std::string("x1.m"));
}

TEST(netlist_errors) {
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b\n"), "line 2");
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b x\n"), "expected a number");
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b 0\n"), "zero resistance");
    CHECK_THROWS_WITH(parseNetlist("t\nC1 a b -1\n"), "negative");
    CHECK_THROWS_WITH(parseNetlist("t\nZ1 a b 1\n"), "unknown element");
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b 1\nR1 c d 1\n"), "duplicate element");
    CHECK_THROWS_WITH(parseNetlist("t\n+ 1\n"), "continuation");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 PULSE(1)\n"), "pulse");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 SIN(0 1)\n"), "sin");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 EXP(0)\n"), "exp");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 PWL(0 0 1)\n"), "pairs");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 PWL(1 0 0 1)\n"), "decrease");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 foo\n"), "unexpected");
    CHECK_THROWS_WITH(parseNetlist("t\nV1 a 0 dc\n"), "missing value");
    CHECK_THROWS_WITH(parseNetlist("t\n.model m q\n"), "unknown model type");
    CHECK_THROWS_WITH(parseNetlist("t\n.model m d is 1\n"), "unexpected");
    CHECK_THROWS_WITH(parseNetlist("t\n.model m nmos level=3\n"), "level 1");
    CHECK_THROWS_WITH(parseNetlist("t\n.model m\n"), "name and a type");
    CHECK_THROWS_WITH(parseNetlist("t\n.dc v1 0 1\n"), ".dc");
    CHECK_THROWS_WITH(parseNetlist("t\n.dc v1 0 1 -0.1\n"), "step");
    CHECK_THROWS_WITH(parseNetlist("t\n.tran 1n\n"), "tstep");
    CHECK_THROWS_WITH(parseNetlist("t\n.tran 1n 1n 2n\n"), "tstart");
    CHECK_THROWS_WITH(parseNetlist("t\n.ac dec 10 1\n"), ".ac");
    CHECK_THROWS_WITH(parseNetlist("t\n.ac log 10 1 10\n"), "scale");
    CHECK_THROWS_WITH(parseNetlist("t\n.ac dec 0 1 10\n"), "points");
    CHECK_THROWS_WITH(parseNetlist("t\n.print tran\n"), "at least one");
    CHECK_THROWS_WITH(parseNetlist("t\n.print noise v(1)\n"), "unknown analysis");
    CHECK_THROWS_WITH(parseNetlist("t\n.print tran v(1\n"), "unbalanced");
    CHECK_THROWS_WITH(parseNetlist("t\n.print tran v1)\n"), "unbalanced");
    CHECK_THROWS_WITH(parseNetlist("t\n.ic v(1) 2\n"), "v(node)=value");
    CHECK_THROWS_WITH(parseNetlist("t\n.options reltol=\n"), "missing value");
    CHECK_THROWS_WITH(parseNetlist("t\nX1 a b nosuch\n"), "unknown subcircuit");
    CHECK_THROWS_WITH(parseNetlist("t\n.subckt s a\nR1 a 0 1\n.ends\nX1 a b s\n"), "ports");
    CHECK_THROWS_WITH(parseNetlist("t\n.subckt s a\nX1 a s\n.ends\nX1 a s\n"), "itself");
    CHECK_THROWS_WITH(parseNetlist("t\n.subckt s a\nR1 a 0 1\n"), "without .ends");
    CHECK_THROWS_WITH(parseNetlist("t\n.subckt s a\n.ends\n.subckt s a\n.ends\n"), "duplicate subcircuit");
    CHECK_THROWS_WITH(parseNetlist("t\n.subckt s a\n.op\n.ends\nX1 a s\n"), "not allowed");
    CHECK_THROWS_WITH(parseNetlist("t\n.ends\n"), ".ends without");
    CHECK_THROWS_WITH(parseNetlist("t\n.subckt\n"), "needs a name");
    CHECK_THROWS_WITH(parseNetlist("t\n.control\nrun\n"), ".endc");
    CHECK_THROWS_WITH(parseNetlist("t\nK1 L1 C1 0.5\n"), "two inductors");
    CHECK_THROWS_WITH(parseNetlist("t\nK1 L1 L2 1.5\n"), "coupling");
    CHECK_THROWS_WITH(parseNetlist("t\nF1 a b r1 2\n"), "V source");
    CHECK_THROWS_WITH(parseNetlist("t\nD1 a b m foo\n"), "unexpected");
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b 1 tc\n"), "unexpected");
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b 1 tc=\n"), "missing value");
    CHECK_THROWS_WITH(parseNetlist("t\nR1 a b 1 = 2\n"), "stray");
    CHECK_THROWS_WITH(parseNetlist("t\nX1\n"), "subcircuit name");
}

TEST(netlist_area_and_crlf) {
    auto n = parseNetlist("t\r\nD1 a 0 dm area=3\r\n.model dm d\r\n");
    CHECK_NEAR(n.elements[0].value, 3, 0);
    CHECK_EQ(n.title, std::string("t"));
    auto m = parseNetlist("");
    CHECK_EQ(m.elements.size(), size_t(0));
}
