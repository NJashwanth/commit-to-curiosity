// Turning results into what people read: output expressions (v(a), v(a,b),
// i(v1), vdb(out), vp(out) ...), tables resampled like SPICE's .print, CSV,
// ASCII plots for the terminal and SVG plots for a browser.
#pragma once

#include <string>
#include <vector>

#include "circuit.hpp"
#include "sim.hpp"

namespace ts {

struct Table {
    std::string title;
    std::string xname;  // time, frequency, a swept source, or "" for op
    bool logx = false;  // AC sweeps by decade or octave
    std::vector<double> x;
    std::vector<std::string> names;
    std::vector<std::vector<double>> cols;  // one per name, same length as x
};

// Values of one output expression at every point of a result. In AC, v()
// and i() give the magnitude; vm vp vdb vr vi (and im ip idb ir ii) pick a
// part, with phase in degrees.
std::vector<double> evalExpr(const Circuit& ckt, const Result& r, const std::string& expr);

// The default outputs when a netlist has no .print for an analysis: every
// node voltage, then every branch current.
std::vector<std::string> defaultExprs(const Circuit& ckt, const Result& r);

// Builds a table; a transient is resampled every tstep from tstart to tstop
// by linear interpolation, the way SPICE prints it.
Table makeTable(const Circuit& ckt, const Result& r, const AnalysisCard& a,
                const std::vector<std::string>& exprs);

std::string formatTable(const Table& t);
std::string toCsv(const Table& t);
std::string asciiPlot(const Table& t, int width = 72, int height = 20);
std::string svgPlot(const Table& t, int width = 760, int height = 420);

// Operating point report: node voltages, branch currents, device summaries.
std::string opReport(const Circuit& ckt, const std::vector<double>& x);

}  // namespace ts
