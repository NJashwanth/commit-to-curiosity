// A small test harness: TEST registers a function, CHECK* record failures and
// keep going, and the runner prints one line per failure plus a summary.
#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <sstream>
#include <string>

namespace tt {

using Fn = void (*)();
void registerTest(const char* name, Fn fn);
void fail(const char* file, int line, const std::string& msg);
extern long checks;

struct Reg {
    Reg(const char* name, Fn fn) { registerTest(name, fn); }
};

inline bool near(double a, double b, double tol) {
    if (std::isnan(a) || std::isnan(b)) return false;
    return std::fabs(a - b) <= tol;
}

}  // namespace tt

#define TEST(name)                                     \
    static void name();                                \
    static tt::Reg tt_reg_##name(#name, name);         \
    static void name()

#define CHECK(cond)                                                   \
    do {                                                              \
        tt::checks++;                                                 \
        if (!(cond)) tt::fail(__FILE__, __LINE__, "CHECK(" #cond ")"); \
    } while (0)

#define CHECK_EQ(a, b)                                                          \
    do {                                                                        \
        tt::checks++;                                                           \
        auto tt_a = (a);                                                        \
        auto tt_b = (b);                                                        \
        if (!(tt_a == tt_b)) {                                                  \
            std::ostringstream tt_os;                                           \
            tt_os << #a " == " #b ": " << tt_a << " vs " << tt_b;               \
            tt::fail(__FILE__, __LINE__, tt_os.str());                          \
        }                                                                       \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                   \
    do {                                                                        \
        tt::checks++;                                                           \
        double tt_a = (a), tt_b = (b);                                          \
        if (!tt::near(tt_a, tt_b, (tol))) {                                     \
            std::ostringstream tt_os;                                           \
            tt_os.precision(12);                                                \
            tt_os << #a " ~ " #b ": " << tt_a << " vs " << tt_b << " (tol "    \
                  << (tol) << ")";                                              \
            tt::fail(__FILE__, __LINE__, tt_os.str());                          \
        }                                                                       \
    } while (0)

// Relative tolerance with a small absolute floor.
#define CHECK_REL(a, b, rel) CHECK_NEAR(a, b, (rel) * std::fabs(double(b)) + 1e-15)

#define CHECK_THROWS(expr)                                                      \
    do {                                                                        \
        tt::checks++;                                                           \
        bool tt_threw = false;                                                  \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (...) {                                                         \
            tt_threw = true;                                                    \
        }                                                                       \
        if (!tt_threw) tt::fail(__FILE__, __LINE__, "expected " #expr " to throw"); \
    } while (0)

#define CHECK_THROWS_WITH(expr, text)                                           \
    do {                                                                        \
        tt::checks++;                                                           \
        std::string tt_msg;                                                     \
        try {                                                                   \
            (void)(expr);                                                       \
        } catch (const std::exception& tt_e) {                                  \
            tt_msg = tt_e.what();                                               \
        }                                                                       \
        if (tt_msg.find(text) == std::string::npos)                             \
            tt::fail(__FILE__, __LINE__, std::string("expected error containing '") + \
                                             (text) + "', got '" + tt_msg + "'"); \
    } while (0)
