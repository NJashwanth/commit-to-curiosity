// The tspice command line, kept apart from main() so tests can drive it.
#pragma once

#include <ostream>
#include <string>
#include <vector>

namespace ts {

// Runs one command (args excludes the program name) and returns the exit
// code: 0 ok, 1 bad input, 2 the simulation did not converge.
int runCli(const std::vector<std::string>& args, std::ostream& out, std::ostream& err);

// An RC ladder of n sections with a pulse at one end, for the benchmark.
std::string ladderNetlist(int sections);

}  // namespace ts
