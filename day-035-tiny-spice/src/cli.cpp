#include "cli.hpp"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

#include "circuit.hpp"
#include "netlist.hpp"
#include "output.hpp"
#include "sim.hpp"

namespace ts {

namespace {

const char* kUsage =
    "usage: tspice <command> ...\n"
    "  run <file.cir> [--csv out.csv] [--svg out.svg] [--plot] [--dense] [--stats]\n"
    "      run every analysis in the netlist and print its .print outputs\n"
    "  op <file.cir>      operating point: node voltages, currents, device bias\n"
    "  mna <file.cir>     the linearized MNA matrix at the operating point\n"
    "  bench [sections]   dense vs sparse LU on an RC ladder transient\n";

std::string readFile(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

void writeFile(const std::string& path, const std::string& text) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f << text;
}

const char* kindName(AnalysisCard::Kind k) {
    switch (k) {
        case AnalysisCard::DC: return "dc";
        case AnalysisCard::TRAN: return "tran";
        case AnalysisCard::AC: return "ac";
        default: return "op";
    }
}

// out.csv becomes out-2-tran.csv when a netlist has several analyses.
std::string numbered(const std::string& path, size_t index, size_t count, const char* kind) {
    if (count <= 1) return path;
    size_t dot = path.rfind('.');
    std::string tag = "-" + std::to_string(index + 1) + "-" + kind;
    return dot == std::string::npos || dot < path.rfind('/') + 1 ? path + tag
                                                                 : path.substr(0, dot) + tag + path.substr(dot);
}

std::string g6(double v) {
    char buf[32];
    std::snprintf(buf, sizeof buf, "%.4g", v);
    return buf;
}

int cmdRun(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    std::string file, csv, svg;
    bool plot = false, dense = false, stats = false;
    for (size_t i = 1; i < args.size(); i++) {
        const std::string& a = args[i];
        if ((a == "--csv" || a == "--svg") && i + 1 < args.size()) (a == "--csv" ? csv : svg) = args[++i];
        else if (a == "--plot") plot = true;
        else if (a == "--dense") dense = true;
        else if (a == "--stats") stats = true;
        else if (!a.empty() && a[0] == '-') throw std::runtime_error("unknown option " + a);
        else file = a;
    }
    if (file.empty()) throw std::runtime_error("run needs a netlist file");
    Circuit ckt = buildCircuit(parseNetlist(readFile(file)));
    if (dense) ckt.opt.dense = true;
    for (const auto& w : ckt.warnings) err << "warning: " << w << "\n";
    out << ckt.title << "\n";
    const auto& analyses = ckt.netlist.analyses;
    if (analyses.empty()) out << "(no analysis cards; add .op, .dc, .tran or .ac)\n";
    Simulator sim(ckt);
    for (size_t n = 0; n < analyses.size(); n++) {
        const AnalysisCard& a = analyses[n];
        const char* kind = kindName(a.kind);
        out << "\n== ." << kind << " ==\n";
        Result r = sim.run(a);
        std::vector<std::string> exprs;
        bool wantPlot = plot;
        for (const auto& o : ckt.netlist.outputs) {
            if (o.analysis != kind) continue;
            exprs.insert(exprs.end(), o.exprs.begin(), o.exprs.end());
            wantPlot = wantPlot || o.plot;
        }
        if (exprs.empty() && a.kind == AnalysisCard::OP) {
            out << opReport(ckt, r.sol[0]);
            exprs = defaultExprs(ckt, r);
        } else {
            if (exprs.empty()) exprs = defaultExprs(ckt, r);
            Table t = makeTable(ckt, r, a, exprs);
            out << formatTable(t);
            if (wantPlot && a.kind != AnalysisCard::OP) out << "\n" << asciiPlot(t);
        }
        Table t = makeTable(ckt, r, a, exprs);
        if (!csv.empty()) writeFile(numbered(csv, n, analyses.size(), kind), toCsv(t));
        if (!svg.empty() && a.kind != AnalysisCard::OP) writeFile(numbered(svg, n, analyses.size(), kind), svgPlot(t));
    }
    if (stats) {
        const Stats& s = sim.stats;
        out << "\nstats: " << s.newtonIterations << " Newton iterations, " << s.factorizations
            << " factorizations, " << s.accepted << " steps accepted, " << s.rejected << " rejected";
        if (!s.opMethod.empty()) out << ", operating point by " << s.opMethod;
        out << "\n";
    }
    return 0;
}

int cmdOp(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    if (args.size() < 2) throw std::runtime_error("op needs a netlist file");
    Circuit ckt = buildCircuit(parseNetlist(readFile(args[1])));
    for (const auto& w : ckt.warnings) err << "warning: " << w << "\n";
    Simulator sim(ckt);
    auto x = sim.op();
    out << ckt.title << "\n" << opReport(ckt, x);
    out << "converged by " << sim.stats.opMethod << " in " << sim.stats.newtonIterations << " iterations\n";
    return 0;
}

int cmdMna(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    if (args.size() < 2) throw std::runtime_error("mna needs a netlist file");
    Circuit ckt = buildCircuit(parseNetlist(readFile(args[1])));
    for (const auto& w : ckt.warnings) err << "warning: " << w << "\n";
    Simulator sim(ckt);
    auto x = sim.op();
    auto lin = sim.linearize(x);
    int n = ckt.size();
    out << ckt.title << "\n" << n << " unknowns, " << lin.G.nnz() << " entries in G, " << lin.C.nnz()
        << " in C\n";
    SparseLU<double> lu;
    lu.factor(lin.G);
    out << "sparse LU: " << lu.lnz() + lu.unz() << " entries in L + U (fill " << g6(double(lu.lnz() + lu.unz()) / double(lin.G.nnz()))
        << "x of G)\n";
    if (n > 16) {
        out << "(matrix too large to print; first " << 16 << " unknowns shown)\n";
        n = 16;
    }
    out << "\nG x = rhs at the operating point\n";
    size_t w = 10;
    for (int u = 0; u < n; u++) w = std::max(w, ckt.unknownName(u).size() + 1);
    auto pad = [&](const std::string& s) { return s + std::string(w > s.size() ? w - s.size() : 1, ' '); };
    out << pad("");
    for (int c = 0; c < n; c++) out << pad(ckt.unknownName(c));
    out << pad("| rhs") << "\n";
    for (int r = 0; r < n; r++) {
        out << pad(ckt.unknownName(r));
        for (int c = 0; c < n; c++) {
            double v = lin.G.get(r, c);
            out << pad(v == 0 ? "." : g6(v));
        }
        out << "| " << g6(lin.rhs[r]) << "\n";
    }
    if (lin.C.nnz() > 0) {
        out << "\nC (charge and flux derivatives; AC solves G + jwC)\n";
        for (size_t k = 0; k < lin.C.nnz(); k++)
            if (lin.C.rows()[k] < n && lin.C.cols()[k] < n)
                out << "  " << pad(ckt.unknownName(lin.C.rows()[k])) << pad(ckt.unknownName(lin.C.cols()[k]))
                    << g6(lin.C.values()[k]) << "\n";
    }
    return 0;
}

int cmdBench(const std::vector<std::string>& args, std::ostream& out) {
    int sections = args.size() > 1 ? std::stoi(args[1]) : 1000;
    if (sections < 1) throw std::runtime_error("bench needs at least one section");
    out << "RC ladder, " << sections << " sections, " << sections + 2 << " unknowns, transient\n";
    double times[2] = {0, 0};
    std::vector<double> last[2];
    for (int dense = 0; dense < 2; dense++) {
        Circuit ckt = buildCircuit(parseNetlist(ladderNetlist(sections)));
        ckt.opt.dense = dense == 1;
        Simulator sim(ckt);
        auto t0 = std::chrono::steady_clock::now();
        Result r = sim.run(ckt.netlist.analyses[0]);
        times[dense] = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        last[dense] = r.sol.back();
        out << (dense ? "  dense LU:  " : "  sparse LU: ") << g6(times[dense] * 1e3) << " ms, "
            << sim.stats.factorizations << " factorizations, " << sim.stats.accepted << " steps, "
            << g6(times[dense] / double(sim.stats.factorizations) * 1e6) << " us per solve";
        if (!dense)
            out << ", L+U " << sim.sparseLU().lnz() + sim.sparseLU().unz() << " entries";
        out << "\n";
    }
    double diff = 0;
    for (size_t u = 0; u < last[0].size(); u++) diff = std::max(diff, std::fabs(last[0][u] - last[1][u]));
    out << "  speedup " << g6(times[1] / times[0]) << "x, largest difference " << g6(diff) << "\n";
    return 0;
}

}  // namespace

std::string ladderNetlist(int sections) {
    std::ostringstream os;
    os << "rc ladder " << sections << "\nV1 n0 0 PULSE(0 1 0 1n 1n 50n 100n)\n";
    for (int k = 1; k <= sections; k++)
        os << "R" << k << " n" << k - 1 << " n" << k << " 10\nC" << k << " n" << k << " 0 10p\n";
    os << "Rload n" << sections << " 0 1k\n.tran 1n 100n\n";
    return os.str();
}

int runCli(const std::vector<std::string>& args, std::ostream& out, std::ostream& err) {
    if (args.empty() || args[0] == "help" || args[0] == "--help" || args[0] == "-h") {
        (args.empty() ? err : out) << kUsage;
        return args.empty() ? 1 : 0;
    }
    try {
        const std::string& cmd = args[0];
        if (cmd == "run") return cmdRun(args, out, err);
        if (cmd == "op") return cmdOp(args, out, err);
        if (cmd == "mna") return cmdMna(args, out, err);
        if (cmd == "bench") return cmdBench(args, out);
        err << "unknown command " << cmd << "\n" << kUsage;
        return 1;
    } catch (const ParseError& e) {
        err << (args.size() > 1 ? args[1] + ": " : "") << e.what() << "\n";
        return 1;
    } catch (const ConvergenceError& e) {
        err << "error: " << e.what() << "\n";
        return 2;
    } catch (const std::exception& e) {
        err << "error: " << e.what() << "\n";
        return 1;
    }
}

}  // namespace ts
