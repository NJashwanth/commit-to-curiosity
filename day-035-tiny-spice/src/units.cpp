#include "units.hpp"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ts {

std::string lower(std::string s) {
    for (auto& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::optional<double> parseNumber(const std::string& text) {
    if (text.empty()) return std::nullopt;
    const char* begin = text.c_str();
    char* end = nullptr;
    double v = std::strtod(begin, &end);
    if (end == begin) return std::nullopt;
    // strtod accepts "inf", "nan" and hex; SPICE does not.
    char first = begin[0] == '+' || begin[0] == '-' ? begin[1] : begin[0];
    if (!(std::isdigit(static_cast<unsigned char>(first)) || first == '.')) return std::nullopt;
    std::string rest = lower(end);
    std::string head = lower(text.substr(begin[0] == '+' || begin[0] == '-' ? 1 : 0, 2));
    if (head == "0x") return std::nullopt;
    double scale = 1;
    size_t used = 0;
    if (rest.rfind("meg", 0) == 0) scale = 1e6, used = 3;
    else if (rest.rfind("mil", 0) == 0) scale = 25.4e-6, used = 3;
    else if (rest.rfind("\xc2\xb5", 0) == 0) scale = 1e-6, used = 2;  // micro sign
    else if (!rest.empty()) {
        switch (rest[0]) {
            case 't': scale = 1e12; used = 1; break;
            case 'g': scale = 1e9; used = 1; break;
            case 'k': scale = 1e3; used = 1; break;
            case 'm': scale = 1e-3; used = 1; break;
            case 'u': scale = 1e-6; used = 1; break;
            case 'n': scale = 1e-9; used = 1; break;
            case 'p': scale = 1e-12; used = 1; break;
            case 'f': scale = 1e-15; used = 1; break;
            default: break;
        }
    }
    for (size_t i = used; i < rest.size(); i++)
        if (!std::isalpha(static_cast<unsigned char>(rest[i]))) return std::nullopt;
    return v * scale;
}

std::string engFormat(double v, int digits) {
    if (v == 0 || !std::isfinite(v)) {
        if (v == 0) v = 0.0;  // no "-0"
        char buf[32];
        std::snprintf(buf, sizeof buf, "%g", v);
        return buf;
    }
    static const struct { double scale; const char* suffix; } table[] = {
        {1e12, "T"}, {1e9, "G"}, {1e6, "meg"}, {1e3, "k"}, {1, ""},
        {1e-3, "m"}, {1e-6, "u"}, {1e-9, "n"}, {1e-12, "p"}, {1e-15, "f"},
    };
    double a = std::fabs(v);
    for (const auto& e : table) {
        if (a >= e.scale * 0.9995) {
            char buf[48];
            std::snprintf(buf, sizeof buf, "%.*g%s", digits, v / e.scale, e.suffix);
            return buf;
        }
    }
    char buf[48];
    std::snprintf(buf, sizeof buf, "%.*g", digits, v);
    return buf;
}

}  // namespace ts
