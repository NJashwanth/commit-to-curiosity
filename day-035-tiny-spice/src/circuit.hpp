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

// Charges (and fluxes) with their currents at the point being solved (index
// 0) and the last three accepted timepoints, plus the integration formula that
// turns a charge into a current: i0 = ag0 q0 + (history).
struct StateStore {
    enum Method { EULER, TRAP, GEAR };
    std::vector<double> q[4], i[4];
    Method method = TRAP;
    int order = 1;
    double h = 0, h1 = 0;  // this step and the previous one
    double ag0 = 0;

    explicit StateStore(int n = 0) {
        for (int k = 0; k < 4; k++) q[k].assign(n, 0.0), i[k].assign(n, 0.0);
    }
    int size() const { return int(q[0].size()); }

    void setStep(Method m, int ord, double step, double prev) {
        method = m, order = ord, h = step, h1 = prev;
        if (order == 1) ag0 = 1 / h;
        else if (method == TRAP) ag0 = 2 / h;
        else ag0 = (1 + 2 * (h / h1)) / (h * (1 + h / h1));
    }
    // Current through state s given its charge q[0][s].
    double integrate(int s) {
        double cur;
        if (order == 1) {
            cur = (q[0][s] - q[1][s]) / h;
        } else if (method == TRAP) {
            cur = 2 / h * (q[0][s] - q[1][s]) - i[1][s];
        } else {
            // Variable-step BDF2.
            double r = h / h1;
            double a1 = -(1 + r) / h, a2 = r * r / (h * (1 + r));
            cur = ag0 * q[0][s] + a1 * q[1][s] + a2 * q[2][s];
        }
        i[0][s] = cur;
        return cur;
    }
    // After an accepted step: shift the history back one slot.
    void accept() {
        for (int k = 3; k > 0; k--) q[k] = q[k - 1], i[k] = i[k - 1];
    }
    // After the operating point: every past slot holds the DC charges.
    void startFromDC() {
        for (int k = 1; k < 4; k++) q[k] = q[0];
        for (int k = 0; k < 4; k++) std::fill(i[k].begin(), i[k].end(), 0.0);
    }
};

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
    bool useWave = false;  // sources follow their transient function at `time`
    bool uic = false;      // initial state from IC= values, not a solved point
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
    // A stored charge q between a and b with partials dq/d(v(p) - v(n)). At
    // DC it only records q (the element is open); in a transient it becomes
    // the current dq/dt from the integration formula, linearized the same way.
    void addCharge(int s, int a, int b, double q, std::initializer_list<Ctrl> dq) {
        if (!st) return;
        st->q[0][s] = q;
        if (mode != Mode::TRAN) return;
        double i = st->integrate(s);
        double ieq = i;
        for (const auto& c : dq) {
            double g = st->ag0 * c.g;
            A.add(a, c.p, g);
            A.add(a, c.n, -g);
            A.add(b, c.p, -g);
            A.add(b, c.n, g);
            ieq -= g * c.vlim;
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
    // Transient settings that source defaults depend on.
    virtual void prepareTran(double /*tstep*/, double /*tstop*/) {}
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
