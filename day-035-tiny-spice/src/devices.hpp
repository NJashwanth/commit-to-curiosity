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

// Overrides (or restores) the DC value of an independent V or I source.
void setSourceOverride(Device* d, bool on, double value);

}  // namespace ts
