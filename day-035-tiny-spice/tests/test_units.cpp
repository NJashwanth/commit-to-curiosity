#include "test.hpp"
#include "units.hpp"

using namespace ts;

TEST(units_plain_and_exponent) {
    CHECK_NEAR(*parseNumber("42"), 42, 0);
    CHECK_NEAR(*parseNumber("-1.5"), -1.5, 0);
    CHECK_NEAR(*parseNumber("2.2e-9"), 2.2e-9, 1e-24);
    CHECK_NEAR(*parseNumber(".5"), 0.5, 0);
    CHECK_NEAR(*parseNumber("+3"), 3, 0);
}

TEST(units_suffixes) {
    CHECK_REL(*parseNumber("4.7k"), 4700, 1e-15);
    CHECK_REL(*parseNumber("1meg"), 1e6, 1e-15);
    CHECK_REL(*parseNumber("1MEG"), 1e6, 1e-15);
    CHECK_REL(*parseNumber("1m"), 1e-3, 1e-15);
    CHECK_REL(*parseNumber("1M"), 1e-3, 1e-15);  // SPICE: M is milli
    CHECK_REL(*parseNumber("10u"), 1e-5, 1e-15);
    CHECK_REL(*parseNumber("10\xc2\xb5"), 1e-5, 1e-15);
    CHECK_REL(*parseNumber("3n"), 3e-9, 1e-15);
    CHECK_REL(*parseNumber("3p"), 3e-12, 1e-15);
    CHECK_REL(*parseNumber("3f"), 3e-15, 1e-15);
    CHECK_REL(*parseNumber("2g"), 2e9, 1e-15);
    CHECK_REL(*parseNumber("2t"), 2e12, 1e-15);
    CHECK_REL(*parseNumber("1mil"), 25.4e-6, 1e-15);
}

TEST(units_trailing_unit_letters_are_ignored) {
    CHECK_REL(*parseNumber("10uF"), 1e-5, 1e-15);
    CHECK_REL(*parseNumber("1kohm"), 1000, 1e-15);
    CHECK_REL(*parseNumber("5v"), 5, 1e-15);
    CHECK_REL(*parseNumber("100hz"), 100, 1e-15);
}

TEST(units_rejects_garbage) {
    CHECK(!parseNumber(""));
    CHECK(!parseNumber("abc"));
    CHECK(!parseNumber("inf"));
    CHECK(!parseNumber("nan"));
    CHECK(!parseNumber("0x10"));
    CHECK(!parseNumber("1k5"));
    CHECK(!parseNumber("1.5.5"));
}

TEST(units_eng_format) {
    CHECK_EQ(engFormat(4700), std::string("4.7k"));
    CHECK_EQ(engFormat(1.592e-5), std::string("15.92u"));
    CHECK_EQ(engFormat(-2e-9), std::string("-2n"));
    CHECK_EQ(engFormat(0), std::string("0"));
    CHECK_EQ(engFormat(-0.0), std::string("0"));
    CHECK_EQ(engFormat(2.5e6), std::string("2.5meg"));
    CHECK_EQ(engFormat(1e-18), std::string("1e-18"));
    CHECK_EQ(engFormat(3), std::string("3"));
    CHECK_EQ(lower("AbC"), std::string("abc"));
}
