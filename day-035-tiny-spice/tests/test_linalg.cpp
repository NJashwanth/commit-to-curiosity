#include <random>

#include "linalg.hpp"
#include "test.hpp"

using namespace ts;

namespace {

template <typename T>
std::vector<T> multiply(const Assembler<T>& a, const std::vector<T>& x) {
    std::vector<T> y(a.size(), T(0));
    for (size_t k = 0; k < a.nnz(); k++) y[a.rows()[k]] += a.values()[k] * x[a.cols()[k]];
    return y;
}

// A random MNA-like matrix: a resistor network plus voltage source branches
// whose diagonal entries are zero, so pivoting is required.
Assembler<double> randomMna(int nodes, int sources, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<double> g(0.1, 10);
    std::uniform_int_distribution<int> pick(0, nodes);  // 0 is ground
    Assembler<double> a(nodes + sources);
    auto stampG = [&](int n1, int n2, double gg) {
        a.add(n1 - 1, n1 - 1, gg);
        a.add(n2 - 1, n2 - 1, gg);
        a.add(n1 - 1, n2 - 1, -gg);
        a.add(n2 - 1, n1 - 1, -gg);
    };
    for (int i = 1; i <= nodes; i++) stampG(i, i == 1 ? 0 : i - 1, g(rng));  // a chain keeps it connected
    for (int k = 0; k < 2 * nodes; k++) {
        int x = pick(rng), y = pick(rng);
        if (x != y) stampG(x, y, g(rng));
    }
    for (int s = 0; s < sources; s++) {
        int p = 1 + s, b = nodes + s;
        a.add(p - 1, b, 1);
        a.add(b, p - 1, 1);
        a.add(b, b, 0.0);  // structural zero on the diagonal
    }
    return a;
}

}  // namespace

TEST(linalg_assembler_accumulates_and_ignores_ground) {
    Assembler<double> a(2);
    a.add(0, 0, 1);
    a.add(0, 0, 2);
    a.add(-1, 0, 5);
    a.add(1, -1, 5);
    a.add(1, 0, -1);
    CHECK_EQ(a.nnz(), size_t(2));
    CHECK_NEAR(a.get(0, 0), 3, 0);
    CHECK_NEAR(a.get(1, 1), 0, 0);
    uint64_t v = a.version();
    a.clear();
    a.add(0, 0, 4);
    CHECK_EQ(a.version(), v);  // no new entry, same pattern
    a.add(1, 1, 4);
    CHECK(a.version() != v);
    auto d = a.dense();
    CHECK_NEAR(d[0][0], 4, 0);
    CHECK_NEAR(d[1][0], 0, 0);
}

TEST(linalg_dense_solves_with_pivoting) {
    Assembler<double> a(3);
    a.add(0, 1, 1);  // zero diagonal at (0,0)
    a.add(1, 0, 2);
    a.add(1, 1, 1);
    a.add(2, 2, 4);
    a.add(2, 0, 1);
    DenseLU<double> lu;
    lu.factor(a);
    auto x = lu.solve({3, 4, 9});
    auto y = multiply(a, x);
    CHECK_NEAR(y[0], 3, 1e-12);
    CHECK_NEAR(y[1], 4, 1e-12);
    CHECK_NEAR(y[2], 9, 1e-12);
}

TEST(linalg_singular_matrix_throws) {
    Assembler<double> a(2);
    a.add(0, 0, 1);
    a.add(0, 1, 1);
    a.add(1, 0, 1);
    a.add(1, 1, 1);
    DenseLU<double> d;
    CHECK_THROWS(d.factor(a));
    SparseLU<double> s;
    CHECK_THROWS(s.factor(a));
    Assembler<double> empty(2);
    empty.add(0, 0, 1);
    CHECK_THROWS(s.factor(empty));  // column 1 has no entries at all
}

TEST(linalg_sparse_matches_dense_on_random_mna) {
    for (unsigned seed = 1; seed <= 40; seed++) {
        auto a = randomMna(5 + int(seed % 30), 1 + int(seed % 4), seed);
        std::vector<double> b(a.size());
        for (int i = 0; i < a.size(); i++) b[i] = std::sin(1.0 + i * seed);
        DenseLU<double> d;
        d.factor(a);
        SparseLU<double> s;
        s.factor(a);
        auto xd = d.solve(b), xs = s.solve(b);
        auto r = multiply(a, xs);
        double err = 0, res = 0;
        for (int i = 0; i < a.size(); i++) {
            err = std::max(err, std::fabs(xd[i] - xs[i]));
            res = std::max(res, std::fabs(r[i] - b[i]));
        }
        CHECK(err < 1e-9);
        CHECK(res < 1e-9);
    }
}

TEST(linalg_sparse_refactors_with_new_values) {
    auto a = randomMna(20, 2, 7);
    SparseLU<double> s;
    s.factor(a);
    for (auto& v : a.values()) v *= 3;  // same pattern, new numbers
    s.factor(a);
    std::vector<double> b(a.size(), 1.0);
    auto x = s.solve(b);
    auto r = multiply(a, x);
    for (int i = 0; i < a.size(); i++) CHECK_NEAR(r[i], 1.0, 1e-10);
}

TEST(linalg_sparse_complex) {
    Assembler<cplx> a(2);
    a.add(0, 0, cplx(1, 1));
    a.add(0, 1, cplx(0, -1));
    a.add(1, 0, cplx(0, -1));
    a.add(1, 1, cplx(2, 0));
    LinearSolver<cplx> ls;
    auto x = ls.solve(a, {cplx(1, 0), cplx(0, 0)});
    auto r = multiply(a, x);
    CHECK_NEAR(std::abs(r[0] - cplx(1, 0)), 0, 1e-14);
    CHECK_NEAR(std::abs(r[1]), 0, 1e-14);
    ls.dense = true;
    auto xd = ls.solve(a, {cplx(1, 0), cplx(0, 0)});
    CHECK_NEAR(std::abs(xd[0] - x[0]), 0, 1e-14);
}

TEST(linalg_ladder_has_no_fill) {
    // A long RC ladder is tridiagonal; a good order keeps L and U that thin.
    int n = 2000;
    Assembler<double> a(n);
    for (int i = 0; i < n; i++) {
        a.add(i, i, 2.0 + (i == n - 1 ? 0 : 0));
        if (i > 0) a.add(i, i - 1, -1), a.add(i - 1, i, -1);
    }
    SparseLU<double> s;
    s.factor(a);
    CHECK(s.lnz() <= size_t(n));
    CHECK(s.unz() <= size_t(2 * n));
    auto x = s.solve(std::vector<double>(n, 1.0));
    auto r = multiply(a, x);
    double res = 0;
    for (int i = 0; i < n; i++) res = std::max(res, std::fabs(r[i] - 1.0));
    CHECK(res < 1e-6);
}

TEST(linalg_minimum_degree_is_a_permutation) {
    auto a = randomMna(30, 3, 3);
    auto q = minimumDegree(a.size(), a.rows(), a.cols());
    std::vector<int> seen(a.size(), 0);
    for (int v : q) seen[v]++;
    for (int c : seen) CHECK_EQ(c, 1);
    // A star graph: a leaf goes first, never the hub.
    std::vector<int> r, c;
    for (int i = 1; i < 6; i++) r.push_back(0), c.push_back(i);
    auto star = minimumDegree(6, r, c);
    CHECK(star.front() != 0);
}
