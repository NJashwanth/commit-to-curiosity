// Analyses: operating point, DC sweep, transient and AC, built on Newton's
// method over the MNA equations.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "circuit.hpp"

namespace ts {

struct ConvergenceError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Stats {
    long newtonIterations = 0;
    long factorizations = 0;
    long accepted = 0, rejected = 0;  // transient timesteps
    std::string opMethod;             // newton, gmin stepping, source stepping
};

struct Result {
    enum Kind { OP, DC, TRAN, AC } kind = OP;
    std::string xname;             // swept source, "time" or "frequency"
    std::vector<double> x;         // sweep values
    std::string x2name;            // outer sweep of a nested .dc
    std::vector<double> x2;        // outer value at each point
    std::vector<std::vector<double>> sol;  // unknown vectors (op, dc, tran)
    std::vector<std::vector<cplx>> csol;   // unknown vectors (ac)
    size_t points() const { return x.size(); }
};

class Simulator {
public:
    explicit Simulator(Circuit& c);

    std::vector<double> op();
    Result dc(const AnalysisCard& a);
    Result tran(const AnalysisCard& a);
    Result ac(const AnalysisCard& a);
    // Frequencies of an .ac sweep (dec, oct or lin).
    static std::vector<double> acFrequencies(const AnalysisCard& a);
    Result run(const AnalysisCard& a);
    // The linearized MNA system at x: G x = rhs, and C (dq/dv of every charge).
    struct Linearization {
        Assembler<double> G, C;
        std::vector<double> rhs;
    };
    Linearization linearize(const std::vector<double>& x);
    const SparseLU<double>& sparseLU() const { return solver_.sparse(); }

    Stats stats;
    Circuit& circuit() { return ckt_; }

    struct NewtonParams {
        Mode mode = Mode::DC;
        double time = 0;
        double srcFactor = 1;
        double gshunt = 0;
        int maxIter = 100;
        bool initJct = false;
        bool useWave = false;
        bool uic = false;
        StateStore* st = nullptr;
        const std::map<int, double>* force = nullptr;  // unknown -> value, held by a stiff conductance
    };
    // Iterates to convergence from x; returns false if it ran out of
    // iterations (x then holds the last iterate).
    bool newton(std::vector<double>& x, const NewtonParams& p);

private:
    std::vector<double> solveLinear();
    std::string singularMessage(int column) const;
    std::vector<double> opWith(const NewtonParams& base);
    void loadOnce(const std::vector<double>& x, const NewtonParams& p);
    double truncation(const StateStore& st, const std::vector<double>& times, double h) const;

    Circuit& ckt_;
    Assembler<double> A_;
    std::vector<double> rhs_;
    LinearSolver<double> solver_;
};

}  // namespace ts
