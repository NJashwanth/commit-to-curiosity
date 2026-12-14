// Linear algebra for circuit matrices: an assembler that collects stamps into a
// fixed sparsity pattern, a dense LU with partial pivoting, and a sparse LU in
// the style of KLU (a fill-reducing column order, then left-looking
// Gilbert-Peierls factorization with threshold partial pivoting that prefers
// the diagonal).
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace ts {

using cplx = std::complex<double>;

struct SingularMatrix : std::runtime_error {
    int column;
    explicit SingularMatrix(int col)
        : std::runtime_error("singular matrix"), column(col) {}
};

// Collects matrix entries. Rows and columns are unknown indices; -1 means
// ground and is ignored, so devices can stamp without checking.
template <typename T>
class Assembler {
public:
    explicit Assembler(int n = 0) : n_(n) {}

    void resize(int n) {
        n_ = n;
        slot_.clear();
        rows_.clear();
        cols_.clear();
        vals_.clear();
        version_++;
    }
    int size() const { return n_; }

    void add(int r, int c, T v) {
        if (r < 0 || c < 0) return;
        uint64_t key = (uint64_t(uint32_t(r)) << 32) | uint32_t(c);
        auto it = slot_.find(key);
        if (it == slot_.end()) {
            slot_.emplace(key, int(vals_.size()));
            rows_.push_back(r);
            cols_.push_back(c);
            vals_.push_back(v);
            version_++;
        } else {
            vals_[it->second] += v;
        }
    }
    void clear() { std::fill(vals_.begin(), vals_.end(), T(0)); }

    T get(int r, int c) const {
        uint64_t key = (uint64_t(uint32_t(r)) << 32) | uint32_t(c);
        auto it = slot_.find(key);
        return it == slot_.end() ? T(0) : vals_[it->second];
    }

    // The pattern version changes whenever a new entry appears.
    uint64_t version() const { return version_; }
    const std::vector<int>& rows() const { return rows_; }
    const std::vector<int>& cols() const { return cols_; }
    const std::vector<T>& values() const { return vals_; }
    std::vector<T>& values() { return vals_; }
    size_t nnz() const { return vals_.size(); }

    std::vector<std::vector<T>> dense() const {
        std::vector<std::vector<T>> d(n_, std::vector<T>(n_, T(0)));
        for (size_t k = 0; k < vals_.size(); k++) d[rows_[k]][cols_[k]] += vals_[k];
        return d;
    }

private:
    int n_;
    std::unordered_map<uint64_t, int> slot_;
    std::vector<int> rows_, cols_;
    std::vector<T> vals_;
    uint64_t version_ = 0;
};

// Dense LU with partial pivoting, row-major, in place.
template <typename T>
class DenseLU {
public:
    void factor(const Assembler<T>& a) { factor(a.dense()); }

    void factor(std::vector<std::vector<T>> m) {
        n_ = int(m.size());
        lu_ = std::move(m);
        piv_.resize(n_);
        for (int i = 0; i < n_; i++) piv_[i] = i;
        for (int k = 0; k < n_; k++) {
            int p = k;
            double best = std::abs(lu_[k][k]);
            for (int i = k + 1; i < n_; i++)
                if (std::abs(lu_[i][k]) > best) best = std::abs(lu_[i][k]), p = i;
            if (best == 0.0) throw SingularMatrix(k);
            if (p != k) std::swap(lu_[p], lu_[k]), std::swap(piv_[p], piv_[k]);
            T inv = T(1) / lu_[k][k];
            for (int i = k + 1; i < n_; i++) {
                T f = lu_[i][k] * inv;
                if (f == T(0)) continue;
                lu_[i][k] = f;
                T* ri = lu_[i].data();
                const T* rk = lu_[k].data();
                for (int j = k + 1; j < n_; j++) ri[j] -= f * rk[j];
            }
        }
    }

    std::vector<T> solve(const std::vector<T>& b) const {
        std::vector<T> x(n_);
        for (int i = 0; i < n_; i++) x[i] = b[piv_[i]];
        for (int i = 0; i < n_; i++)
            for (int j = 0; j < i; j++) x[i] -= lu_[i][j] * x[j];
        for (int i = n_ - 1; i >= 0; i--) {
            for (int j = i + 1; j < n_; j++) x[i] -= lu_[i][j] * x[j];
            x[i] /= lu_[i][i];
        }
        return x;
    }

private:
    int n_ = 0;
    std::vector<std::vector<T>> lu_;
    std::vector<int> piv_;
};

// Minimum degree ordering on the graph of A + A^T. The quotient graph tricks
// of AMD are skipped: eliminating a node simply joins its neighbours into a
// clique, which is fine for the few thousand unknowns a small simulator sees.
inline std::vector<int> minimumDegree(int n, const std::vector<int>& rows,
                                      const std::vector<int>& cols) {
    std::vector<std::set<int>> adj(n);
    for (size_t k = 0; k < rows.size(); k++) {
        int r = rows[k], c = cols[k];
        if (r == c) continue;
        adj[r].insert(c);
        adj[c].insert(r);
    }
    std::vector<char> done(n, 0);
    std::set<std::pair<size_t, int>> queue;  // (degree, node)
    for (int i = 0; i < n; i++) queue.insert({adj[i].size(), i});
    std::vector<int> order;
    order.reserve(n);
    while (!queue.empty()) {
        int v = queue.begin()->second;
        queue.erase(queue.begin());
        done[v] = 1;
        order.push_back(v);
        std::vector<int> nb(adj[v].begin(), adj[v].end());
        for (int a : nb) {
            queue.erase({adj[a].size(), a});
            adj[a].erase(v);
        }
        for (size_t i = 0; i < nb.size(); i++)
            for (size_t j = i + 1; j < nb.size(); j++) {
                adj[nb[i]].insert(nb[j]);
                adj[nb[j]].insert(nb[i]);
            }
        for (int a : nb) queue.insert({adj[a].size(), a});
        adj[v].clear();
    }
    return order;
}

// Sparse LU: P A Q = L U. Columns are taken in the minimum degree order Q;
// each column is computed by a sparse triangular solve against the L built so
// far (Gilbert and Peierls), and its pivot row is chosen by threshold partial
// pivoting that keeps the diagonal whenever it is within `tol` of the largest
// candidate, so the ordering's fill estimate mostly holds.
template <typename T>
class SparseLU {
public:
    double tol = 1e-3;

    void factor(const Assembler<T>& a) {
        n_ = a.size();
        if (a.version() != analyzedVersion_ || q_.size() != size_t(n_)) {
            q_ = minimumDegree(n_, a.rows(), a.cols());
            buildPattern(a);
            analyzedVersion_ = a.version();
        }
        // Scatter values into the CSC copy of A.
        std::fill(ax_.begin(), ax_.end(), T(0));
        const auto& vals = a.values();
        for (size_t k = 0; k < vals.size(); k++) ax_[slotPos_[k]] += vals[k];
        numeric();
    }

    std::vector<T> solve(const std::vector<T>& b) const {
        std::vector<T> y(n_);
        for (int i = 0; i < n_; i++) y[pinv_[i]] = b[i];
        // L y = Pb, L unit lower with rows already in pivot order.
        for (int j = 0; j < n_; j++) {
            T yj = y[j];
            if (yj == T(0)) continue;
            for (int p = lp_[j]; p < lp_[j + 1]; p++) y[li_[p]] -= lx_[p] * yj;
        }
        // U x = y, diagonal stored last in each column.
        for (int j = n_ - 1; j >= 0; j--) {
            y[j] /= ux_[up_[j + 1] - 1];
            T yj = y[j];
            if (yj == T(0)) continue;
            for (int p = up_[j]; p < up_[j + 1] - 1; p++) y[ui_[p]] -= ux_[p] * yj;
        }
        std::vector<T> x(n_);
        for (int k = 0; k < n_; k++) x[q_[k]] = y[k];
        return x;
    }

    size_t lnz() const { return li_.size(); }
    size_t unz() const { return ui_.size(); }

private:
    void buildPattern(const Assembler<T>& a) {
        const auto& r = a.rows();
        const auto& c = a.cols();
        ap_.assign(n_ + 1, 0);
        for (int col : c) ap_[col + 1]++;
        for (int j = 0; j < n_; j++) ap_[j + 1] += ap_[j];
        std::vector<int> next(ap_.begin(), ap_.end() - 1);
        ai_.assign(r.size(), 0);
        ax_.assign(r.size(), T(0));
        slotPos_.assign(r.size(), 0);
        for (size_t k = 0; k < r.size(); k++) {
            int p = next[c[k]]++;
            ai_[p] = r[k];
            slotPos_[k] = p;
        }
    }

    // Depth-first search from row i through the columns of L found so far,
    // pushing nodes in topological order onto xi[top..n).
    int dfs(int j, int top, std::vector<int>& xi, std::vector<int>& stack,
            std::vector<int>& pstack) {
        int head = 0;
        stack[0] = j;
        while (head >= 0) {
            j = stack[head];
            int jnew = pinv_[j];
            if (!mark_[j]) {
                mark_[j] = 1;
                pstack[head] = jnew < 0 ? 0 : lp_[jnew];
            }
            bool finished = true;
            int pend = jnew < 0 ? 0 : lp_[jnew + 1];
            for (int p = pstack[head]; p < pend; p++) {
                int i = li_[p];
                if (mark_[i]) continue;
                pstack[head] = p + 1;
                stack[++head] = i;
                finished = false;
                break;
            }
            if (finished) {
                head--;
                xi[--top] = j;
            }
        }
        return top;
    }

    void numeric() {
        lp_.assign(1, 0);
        up_.assign(1, 0);
        li_.clear();
        lx_.clear();
        ui_.clear();
        ux_.clear();
        li_.reserve(ai_.size() * 2);
        ui_.reserve(ai_.size() * 2);
        pinv_.assign(n_, -1);
        mark_.assign(n_, 0);
        std::vector<T> x(n_, T(0));
        std::vector<int> xi(n_), stack(n_), pstack(n_);
        for (int k = 0; k < n_; k++) {
            int col = q_[k];
            // Reach of A(:,col) in the graph of L.
            int top = n_;
            for (int p = ap_[col]; p < ap_[col + 1]; p++)
                if (!mark_[ai_[p]]) top = dfs(ai_[p], top, xi, stack, pstack);
            for (int p = top; p < n_; p++) mark_[xi[p]] = 0;
            for (int p = ap_[col]; p < ap_[col + 1]; p++) x[ai_[p]] += ax_[p];
            // Sparse triangular solve x = L \ A(:,col).
            for (int px = top; px < n_; px++) {
                int j = xi[px];
                int jp = pinv_[j];
                if (jp < 0) continue;
                T xj = x[j];
                if (xj == T(0)) continue;
                for (int p = lp_[jp]; p < lp_[jp + 1]; p++) x[li_[p]] -= lx_[p] * xj;
            }
            // Choose the pivot among rows not yet pivotal.
            int ipiv = -1;
            double best = -1;
            for (int px = top; px < n_; px++) {
                int i = xi[px];
                if (pinv_[i] < 0) {
                    double a = std::abs(x[i]);
                    if (a > best) best = a, ipiv = i;
                } else {
                    ui_.push_back(pinv_[i]);
                    ux_.push_back(x[i]);
                }
            }
            if (ipiv < 0 || best <= 0.0) {
                for (int px = top; px < n_; px++) x[xi[px]] = T(0);
                throw SingularMatrix(col);
            }
            if (pinv_[col] < 0 && std::abs(x[col]) >= best * tol) ipiv = col;
            T pivot = x[ipiv];
            ui_.push_back(k);
            ux_.push_back(pivot);
            up_.push_back(int(ui_.size()));
            pinv_[ipiv] = k;
            for (int px = top; px < n_; px++) {
                int i = xi[px];
                if (pinv_[i] < 0) {
                    li_.push_back(i);
                    lx_.push_back(x[i] / pivot);
                }
                x[i] = T(0);
            }
            lp_.push_back(int(li_.size()));
        }
        for (int& i : li_) i = pinv_[i];
    }

    int n_ = 0;
    uint64_t analyzedVersion_ = ~uint64_t(0);
    std::vector<int> q_, pinv_, mark_;
    std::vector<int> ap_, ai_, slotPos_;
    std::vector<T> ax_;
    std::vector<int> lp_, li_, up_, ui_;
    std::vector<T> lx_, ux_;
};

// One interface over both factorizations.
template <typename T>
class LinearSolver {
public:
    bool dense = false;
    std::vector<T> solve(const Assembler<T>& a, const std::vector<T>& b) {
        if (dense) {
            d_.factor(a);
            return d_.solve(b);
        }
        s_.factor(a);
        return s_.solve(b);
    }
    const SparseLU<T>& sparse() const { return s_; }

private:
    DenseLU<T> d_;
    SparseLU<T> s_;
};

}  // namespace ts
