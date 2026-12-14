#pragma once

#include <cmath>
#include <functional>
#include <string>

#include "circuit.hpp"
#include "netlist.hpp"
#include "sim.hpp"

// A circuit plus simulator built from netlist text.
struct Bench {
    ts::Circuit ckt;
    ts::Simulator sim;
    explicit Bench(const std::string& text) : ckt(ts::buildCircuit(ts::parseNetlist(text))), sim(ckt) {}
    int u(const std::string& name) const {
        for (int k = 0; k < ckt.size(); k++)
            if (ckt.unknownName(k) == name) return k;
        throw std::runtime_error("no unknown " + name);
    }
    double at(const std::vector<double>& x, const std::string& name) const {
        if (name == "v(0)") return 0;
        return x[u(name)];
    }
};

// Root of a monotonic function by bisection, for hand-solved references.
inline double bisect(const std::function<double(double)>& f, double lo, double hi) {
    for (int i = 0; i < 200; i++) {
        double mid = 0.5 * (lo + hi);
        if ((f(lo) < 0) == (f(mid) < 0)) lo = mid;
        else hi = mid;
    }
    return 0.5 * (lo + hi);
}

inline double thermalVoltage() { return 1.38064852e-23 * 300.15 / 1.6021766208e-19; }
