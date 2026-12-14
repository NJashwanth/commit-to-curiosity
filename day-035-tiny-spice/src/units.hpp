// SPICE numbers: 4.7k, 10uF, 1meg, 2.2e-9, 100mil.
#pragma once

#include <optional>
#include <string>

namespace ts {

// Parses a SPICE number. Scale suffixes are case-insensitive (T G MEG K M MIL
// U N P F, and the micro sign); any letters after the suffix are a unit and are
// ignored, as in SPICE, so "10uF" is 1e-5 and "1kOhm" is 1000.
std::optional<double> parseNumber(const std::string& text);

// Formats a value with an engineering suffix, for example 4.7k or 15.92u.
std::string engFormat(double v, int digits = 4);

std::string lower(std::string s);

}  // namespace ts
