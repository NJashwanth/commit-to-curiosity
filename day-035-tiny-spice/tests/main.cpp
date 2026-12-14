#include <algorithm>
#include <cstring>
#include <vector>

#include "test.hpp"

namespace tt {

long checks = 0;
static int failuresInTest = 0;

struct Entry {
    const char* name;
    Fn fn;
};

static std::vector<Entry>& registry() {
    static std::vector<Entry> r;
    return r;
}

void registerTest(const char* name, Fn fn) { registry().push_back({name, fn}); }

void fail(const char* file, int line, const std::string& msg) {
    std::fprintf(stderr, "  FAIL %s:%d: %s\n", file, line, msg.c_str());
    failuresInTest++;
}

}  // namespace tt

int main(int argc, char** argv) {
    auto& tests = tt::registry();
    std::sort(tests.begin(), tests.end(),
              [](const tt::Entry& a, const tt::Entry& b) { return std::strcmp(a.name, b.name) < 0; });
    const char* filter = argc > 1 ? argv[1] : nullptr;
    int ran = 0, failed = 0;
    for (const auto& t : tests) {
        if (filter && !std::strstr(t.name, filter)) continue;
        tt::failuresInTest = 0;
        try {
            t.fn();
        } catch (const std::exception& e) {
            tt::fail(t.name, 0, std::string("uncaught exception: ") + e.what());
        }
        ran++;
        if (tt::failuresInTest) {
            failed++;
            std::fprintf(stderr, "FAILED %s\n", t.name);
        }
    }
    std::printf("%d tests, %ld checks, %d failed\n", ran, tt::checks, failed);
    return failed ? 1 : 0;
}
