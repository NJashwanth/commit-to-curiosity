// The flattened circuit the simulator works on: unknowns (node voltages, then
// branch currents), devices, and the per-load context devices stamp into.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "linalg.hpp"
#include "netlist.hpp"

namespace ts {

// ngspice's constants, so thermal voltages agree to the last digit.
constexpr double kBoltzmann = 1.38064852e-23;
constexpr double kCharge = 1.6021766208e-19;
constexpr double kCtoK = 273.15;

struct Options {
    double reltol = 1e-3, abstol = 1e-12, vntol = 1e-6, chgtol = 1e-14;
    double trtol = 7, gmin = 1e-12;
    int itl1 = 100, itl4 = 10;
    std::string method = "trap";  // trap, gear (2nd order BDF) or euler
    bool dense = false;           // use the dense LU instead of the sparse one
    double temp = 27;
    double vt() const { return kBoltzmann * (temp + kCtoK) / kCharge; }
};

enum class Mode { DC, TRAN };

struct StateStore;  // charges and their currents over time (transient)

class Device;

// What a device sees during one Newton iteration.
struct LoadCtx {
    Assembler<double>& A;
    std::vector<double>& rhs;
    const std::vector<double>& x;
    const Options& opt;
    Mode mode = Mode::DC;
    double time = 0;
    double srcFactor = 1;  // source stepping scales independent sources
    bool initJct = false;  // first iteration: start junctions near conduction
    int noncon = 0;        // devices bump this when they limit a voltage
    StateStore* st = nullptr;

    double v(int u) const { return u < 0 ? 0.0 : x[u]; }

    void addG(int a, int b, double g) {
        A.add(a, a, g);
        A.add(b, b, g);
        A.add(a, b, -g);
        A.add(b, a, -g);
    }
    // A fixed current i flowing from a to b through the element.
    void addI(int a, int b, double i) {
        if (a >= 0) rhs[a] -= i;
        if (b >= 0) rhs[b] += i;
    }
    // A nonlinear current I flowing from a to b, linearized around the
    // controlling voltages it was evaluated at: dI/d(v(p) - v(n)) = g at
    // v(p) - v(n) = vlim.
    struct Ctrl {
        int p, n;
        double g, vlim;
    };
    void addNonlinear(int a, int b, double I, std::initializer_list<Ctrl> ctrl) {
        double ieq = I;
        for (const auto& c : ctrl) {
            A.add(a, c.p, c.g);
            A.add(a, c.n, -c.g);
            A.add(b, c.p, -c.g);
            A.add(b, c.n, c.g);
            ieq -= c.g * c.vlim;
        }
        addI(a, b, ieq);
    }
};

// Small-signal context: complex stamps at angular frequency omega.
struct ACCtx {
    Assembler<cplx>& A;
    std::vector<cplx>& rhs;
    double omega;
    void addY(int a, int b, cplx y) {
        A.add(a, a, y);
        A.add(b, b, y);
        A.add(a, b, -y);
        A.add(b, a, -y);
    }
    // Transconductance: current gm * (v(p) - v(n)) flowing from a to b.
    void addGm(int a, int b, int p, int n, cplx gm) {
        A.add(a, p, gm);
        A.add(a, n, -gm);
        A.add(b, p, -gm);
        A.add(b, n, gm);
    }
};

class Circuit;

class Device {
public:
    std::string name;
    int line = 0;
    virtual ~Device() = default;
    virtual char type() const = 0;
    // Allocates branch unknowns, internal nodes and states; resolves names.
    virtual void setup(Circuit&) {}
    virtual void load(LoadCtx&) = 0;
    virtual void loadAC(ACCtx&) const {}
    // Times where a source has a corner the timestep must land on.
    virtual void breakpoints(double /*tstop*/, std::vector<double>&) const {}
    // The branch unknown carrying this device's current, if it has one.
    virtual int branch() const { return -1; }
    // One-line operating point summary for the op report.
    virtual std::string opInfo(const std::vector<double>&) const { return ""; }
};

class Circuit {
public:
    std::string title;
    Options opt;
    Netlist netlist;
    std::vector<std::string> warnings;
    std::vector<std::unique_ptr<Device>> devices;

    // Unknown index for a node name, creating it if needed; ground is -1.
    int node(const std::string& name);
    int findNode(const std::string& name) const;  // -2 if unknown
    int addBranch(const std::string& label);
    int addStates(int count);

    int size() const { return int(names_.size()); }
    int numStates() const { return states_; }
    const std::string& unknownName(int u) const { return names_[u]; }
    bool isVoltage(int u) const { return u < int(isVoltage_.size()) && isVoltage_[u]; }
    Device* find(const std::string& name) const;

private:
    friend Circuit buildCircuit(const Netlist&);
    std::map<std::string, int> nodes_;
    std::vector<std::string> names_;
    std::vector<char> isVoltage_;
    std::map<std::string, Device*> byName_;
    int states_ = 0;
};

// Builds devices from a parsed netlist (models resolved, options applied).
Circuit buildCircuit(const Netlist& net);

double pnjlim(double vnew, double vold, double vt, double vcrit, bool& limited);
double fetlim(double vnew, double vold, double vto);
double limvds(double vnew, double vold);

}  // namespace ts
