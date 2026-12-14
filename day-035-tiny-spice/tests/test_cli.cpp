#include <cstdio>
#include <fstream>
#include <sstream>

#include "cli.hpp"
#include "helpers.hpp"
#include "output.hpp"
#include "test.hpp"

using namespace ts;

namespace {

struct Run {
    int code;
    std::string out, err;
};

Run cli(std::vector<std::string> args) {
    std::ostringstream out, err;
    int code = runCli(args, out, err);
    return {code, out.str(), err.str()};
}

std::string tmpFile(const std::string& name, const std::string& text) {
    std::string path = "build/" + name;
    std::ofstream(path) << text;
    return path;
}

std::string slurp(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

bool contains(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

}  // namespace

TEST(cli_every_example_runs) {
    for (const char* f : {"active_filter", "ce_amplifier", "cmos_inverter", "rc_step", "rectifier",
                          "ring_oscillator", "rlc_ring", "transformer", "zener_regulator"}) {
        Run r = cli({"run", std::string("examples/") + f + ".cir"});
        CHECK_EQ(r.code, 0);
        CHECK(r.err.empty());
        CHECK(contains(r.out, "== ."));
    }
}

TEST(cli_run_prints_tables_plots_and_stats) {
    Run r = cli({"run", "examples/rc_step.cir", "--stats"});
    CHECK(contains(r.out, "index         time          v(in)         v(out)"));
    CHECK(contains(r.out, "* v(in)  + v(out)"));  // the .plot card draws an ASCII plot
    CHECK(contains(r.out, "Newton iterations"));
    // Resampled every tstep (20 us) over 10 ms: 501 rows.
    CHECK(contains(r.out, "\n500           1.000000e-02"));
    Run op = cli({"run", "examples/ce_amplifier.cir"});
    CHECK(contains(op.out, "q1: vbe="));
    CHECK(contains(op.out, "vdb(c)"));
}

TEST(cli_csv_and_svg_files) {
    Run r = cli({"run", "examples/cmos_inverter.cir", "--csv", "build/inv.csv", "--svg", "build/inv.svg", "--plot"});
    CHECK_EQ(r.code, 0);
    std::string dc = slurp("build/inv-1-dc.csv"), tr = slurp("build/inv-2-tran.csv");
    CHECK(contains(dc, "vin,\"v(out)\""));
    CHECK(contains(tr, "time,\"v(in)\",\"v(out)\""));
    std::string svg = slurp("build/inv-2-tran.svg");
    CHECK(contains(svg, "<svg") && contains(svg, "<polyline") && contains(svg, "</svg>"));
    // The inverter's transfer curve: high in, low out.
    CHECK(contains(slurp("build/inv-1-dc.svg"), "v(out)"));
    Run one = cli({"run", "examples/zener_regulator.cir", "--csv", "build/zener.csv"});
    CHECK(contains(slurp("build/zener.csv"), "vin,\"v(out)\""));
    Run ac = cli({"run", "examples/active_filter.cir", "--svg", "build/filter.svg"});
    CHECK(contains(slurp("build/filter.svg"), ">1k<"));  // decade ticks on a log axis
}

TEST(cli_op_and_mna) {
    std::string f = tmpFile("div.cir", "divider\nV1 a 0 10\nR1 a b 1k\nR2 b 0 3k\nC1 b 0 1n\n.end\n");
    Run op = cli({"op", f});
    CHECK_EQ(op.code, 0);
    CHECK(contains(op.out, "v(b) = 7.5"));
    CHECK(contains(op.out, "converged by newton"));
    Run m = cli({"mna", f});
    CHECK(contains(m.out, "3 unknowns"));
    CHECK(contains(m.out, "| 10"));        // the source row's right-hand side
    CHECK(contains(m.out, "0.001333"));    // 1/1k + 1/3k on the diagonal of v(b)
    CHECK(contains(m.out, "G + jwC"));
    Run big = cli({"mna", tmpFile("ladder.cir", ladderNetlist(20))});
    CHECK(contains(big.out, "too large to print"));
}

TEST(cli_bench_and_ladder) {
    Run r = cli({"bench", "20"});
    CHECK_EQ(r.code, 0);
    CHECK(contains(r.out, "sparse LU:") && contains(r.out, "dense LU:") && contains(r.out, "speedup"));
    CHECK(contains(ladderNetlist(2), "R2 n1 n2 10"));
    CHECK_EQ(cli({"bench", "0"}).code, 1);
}

TEST(cli_errors_and_help) {
    CHECK_EQ(cli({}).code, 1);
    CHECK(contains(cli({"help"}).out, "usage: tspice"));
    CHECK_EQ(cli({"frobnicate"}).code, 1);
    CHECK_EQ(cli({"run"}).code, 1);
    CHECK_EQ(cli({"op"}).code, 1);
    CHECK_EQ(cli({"mna"}).code, 1);
    CHECK(contains(cli({"run", "build/missing.cir"}).err, "cannot open"));
    CHECK(contains(cli({"run", "examples/rc_step.cir", "--bogus"}).err, "unknown option"));
    Run bad = cli({"run", tmpFile("bad.cir", "bad\nR1 a\n")});
    CHECK_EQ(bad.code, 1);
    CHECK(contains(bad.err, "line 2"));
    // A loop of voltage sources cannot be solved: exit code 2.
    Run sing = cli({"run", tmpFile("loop.cir", "loop\nV1 a 0 1\nV2 a 0 2\n.op\n")});
    CHECK_EQ(sing.code, 2);
    CHECK(contains(sing.err, "singular"));
    Run none = cli({"run", tmpFile("none.cir", "none\nR1 a 0 1k\n.four 1k v(a)\n")});
    CHECK(contains(none.out, "no analysis cards"));
    CHECK(contains(none.err, "warning:"));
    Run unwritable = cli({"run", "examples/rc_step.cir", "--csv", "build/no/such/dir.csv"});
    CHECK(contains(unwritable.err, "cannot write"));
}

TEST(output_expressions) {
    Bench b("t\nV1 a 0 dc 2 ac 1\nR1 a b 1k\nC1 b 0 1u\n.ac lin 2 1 159.1549\n");
    Result r = b.sim.run(b.ckt.netlist.analyses[0]);
    CHECK_NEAR(evalExpr(b.ckt, r, "vm(b)")[0], 1, 1e-4);
    CHECK_NEAR(evalExpr(b.ckt, r, "vdb(b)")[1], -3.0103, 1e-3);
    CHECK_NEAR(evalExpr(b.ckt, r, "vp(b)")[1], -45, 1e-3);
    CHECK_NEAR(evalExpr(b.ckt, r, "vr(b)")[1], 0.5, 1e-4);
    CHECK_NEAR(evalExpr(b.ckt, r, "vi(b)")[1], -0.5, 1e-4);
    CHECK_NEAR(evalExpr(b.ckt, r, "v(a,b)")[1], std::sqrt(0.5), 1e-4);
    CHECK_NEAR(evalExpr(b.ckt, r, "im(v1)")[0], 6.283e-6, 1e-8);
    CHECK_NEAR(evalExpr(b.ckt, r, "v(0)")[0], 0, 0);
    Result op = b.sim.run(AnalysisCard{});
    CHECK_NEAR(evalExpr(b.ckt, op, "v(a, b)")[0], 0, 1e-9);
    CHECK_NEAR(evalExpr(b.ckt, op, "i(v1)")[0], 0, 1e-9);
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "v(zz)"), "no node zz");
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "i(r1)"), "branch current");
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "i(q9)"), "no device");
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "x(a)"), "unknown output function");
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "vq(a)"), "unknown output function");
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "v(a,b,c)"), "wrong number");
    CHECK_THROWS_WITH(evalExpr(b.ckt, op, "va"), "bad output expression");
    auto names = defaultExprs(b.ckt, op);
    CHECK_EQ(names.size(), size_t(3));
    CHECK_EQ(names.back(), std::string("i(v1)"));
    Table t = makeTable(b.ckt, op, AnalysisCard{}, {"v(a)"});
    CHECK(contains(formatTable(t), "v(a) = 2.000000e+00"));
    CHECK(contains(toCsv(t), "point,\"v(a)\""));
}

TEST(output_nested_dc_table_and_plots) {
    Bench b("t\nV1 a 0 1\nV2 c 0 1\nR1 a b 1k\nR2 b c 1k\n.dc V1 0 2 1 V2 0 1 1\n");
    const auto& a = b.ckt.netlist.analyses[0];
    Result r = b.sim.run(a);
    Table t = makeTable(b.ckt, r, a, {"v(b)"});
    CHECK_EQ(t.names.front(), std::string("v2"));
    CHECK_EQ(t.x.size(), size_t(6));
    CHECK_NEAR(t.cols[1].back(), 1.5, 1e-9);
    Table empty;
    CHECK(contains(asciiPlot(empty), "nothing to plot"));
    Table flat;
    flat.xname = "x";
    flat.x = {0, 1};
    flat.names = {"y"};
    flat.cols = {{2, 2}};
    CHECK(contains(asciiPlot(flat, 20, 5), "2.5"));  // a flat line gets a range around it
    CHECK(contains(svgPlot(flat), "<polyline"));
}
