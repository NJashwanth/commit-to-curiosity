// A SPICE netlist reader. It turns text into plain data (elements, models,
// analyses, outputs) with subcircuits already flattened, so the simulator
// never sees an X line.
#pragma once

#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace ts {

struct ParseError : std::runtime_error {
    int line;
    ParseError(int line_, const std::string& msg)
        : std::runtime_error("line " + std::to_string(line_) + ": " + msg), line(line_) {}
};

// The independent source part of a V or I line.
struct SourceSpec {
    double dc = 0;
    double acMag = 0, acPhase = 0;  // phase in degrees
    std::string fn;                 // pulse, sin, pwl, exp or empty
    std::vector<double> fnArgs;
};

struct Element {
    char type = 0;                  // r c l k v i e g f h d q m
    std::string name;               // lowercased; x1.r2 inside subcircuit x1
    std::vector<std::string> nodes; // lowercased; ground is "0"
    double value = 0;               // R, C, L, gain, coupling or area
    std::string model;              // d, q, m
    std::vector<std::string> refs;  // f/h controlling source, k inductors
    std::map<std::string, double> params;  // ic=, l=, w=, ...
    SourceSpec src;
    bool off = false;
    int line = 0;
};

struct ModelCard {
    std::string name, type;  // type: d npn pnp nmos pmos
    std::map<std::string, double> params;
    int line = 0;
};

struct AnalysisCard {
    enum Kind { OP, DC, TRAN, AC } kind = OP;
    // dc: up to two nested sweeps (first is the inner loop, as in SPICE)
    struct Sweep { std::string src; double start = 0, stop = 0, step = 0; };
    std::vector<Sweep> sweeps;
    // tran
    double tstep = 0, tstop = 0, tstart = 0, tmax = 0;
    bool uic = false;
    // ac
    std::string scale;  // dec oct lin
    int points = 0;
    double fstart = 0, fstop = 0;
    int line = 0;
};

struct OutputCard {
    std::string analysis;            // op dc tran ac
    std::vector<std::string> exprs;  // v(out) v(a,b) i(v1) vdb(out) vp(out) ...
    bool plot = false;
    int line = 0;
};

struct Netlist {
    std::string title;
    std::vector<Element> elements;
    std::map<std::string, ModelCard> models;
    std::vector<AnalysisCard> analyses;
    std::vector<OutputCard> outputs;
    std::map<std::string, std::string> options;
    std::map<std::string, double> ic, nodeset;  // keyed by node name
    std::vector<std::string> warnings;
};

Netlist parseNetlist(const std::string& text);

}  // namespace ts
