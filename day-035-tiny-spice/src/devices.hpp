// Shared device math exposed for tests and the simulator.
#pragma once

#include "circuit.hpp"

namespace ts {

struct JunctionIV {
    double i = 0, g = 0;
};

// Junction current and conductance at vd for saturation current is and
// emission voltage vte (n * kT/q); bv > 0 adds breakdown below -bv.
JunctionIV junctionIV(double vd, double is, double vte, double bv, double gmin);

struct Depletion {
    double q = 0, c = 0;
};

// Depletion charge and capacitance of a junction (zero-bias cj0, built-in
// potential vj, grading m), continued linearly above fc * vj as in SPICE.
Depletion depletion(double v, double cj0, double vj, double m, double fc);

// Value of a PULSE, SIN, EXP or PWL source at time t, with SPICE's defaults
// (rise and fall default to tstep, width and period to tstop).
double waveform(const SourceSpec& s, double t, double tstep, double tstop);
void waveformBreakpoints(const SourceSpec& s, double tstep, double tstop, std::vector<double>& out);

// Overrides (or restores) the DC value of an independent V or I source.
void setSourceOverride(Device* d, bool on, double value);

}  // namespace ts
