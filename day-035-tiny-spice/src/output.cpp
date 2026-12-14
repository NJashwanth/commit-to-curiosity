#include "output.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <sstream>
#include <stdexcept>

#include "units.hpp"

namespace ts {

namespace {

std::string num(double v, const char* fmt = "%.6e") {
    char buf[64];
    std::snprintf(buf, sizeof buf, fmt, v);
    return buf;
}

int nodeIndex(const Circuit& ckt, const std::string& name, const std::string& expr) {
    if (name == "0" || name == "gnd") return -1;
    int u = ckt.findNode(name);
    if (u == -2) throw std::runtime_error(expr + ": no node " + name);
    return u;
}

}  // namespace

std::vector<double> evalExpr(const Circuit& ckt, const Result& r, const std::string& expr) {
    std::string e = lower(expr);
    size_t open = e.find('(');
    if (open == std::string::npos || e.back() != ')' || open == 0)
        throw std::runtime_error("bad output expression " + expr);
    std::string fn = e.substr(0, open), body = e.substr(open + 1, e.size() - open - 2);
    std::vector<std::string> args;
    std::stringstream ss(body);
    for (std::string a; std::getline(ss, a, ',');) {
        a.erase(0, a.find_first_not_of(' '));
        a.erase(a.find_last_not_of(' ') + 1);
        args.push_back(a);
    }
    char kind = fn[0];
    std::string part = fn.substr(1);  // "", m, p, db, r, i
    if ((kind != 'v' && kind != 'i') ||
        (part != "" && part != "m" && part != "p" && part != "db" && part != "r" && part != "i"))
        throw std::runtime_error("unknown output function " + fn + " in " + expr);
    if (args.empty() || args.size() > (kind == 'v' ? 2u : 1u) || args[0].empty())
        throw std::runtime_error("wrong number of arguments in " + expr);

    int p = -1, n = -1;
    if (kind == 'v') {
        p = nodeIndex(ckt, args[0], expr);
        if (args.size() == 2) n = nodeIndex(ckt, args[1], expr);
    } else {
        Device* d = ckt.find(args[0]);
        if (!d) throw std::runtime_error(expr + ": no device " + args[0]);
        p = d->branch();
        if (p < 0)
            throw std::runtime_error(expr + ": only V sources, inductors and E/H sources carry a branch current");
    }

    std::vector<double> out;
    for (size_t k = 0; k < r.points(); k++) {
        cplx z;
        if (r.kind == Result::AC) {
            const auto& x = r.csol[k];
            z = (p < 0 ? cplx(0) : x[p]) - (n < 0 ? cplx(0) : x[n]);
        } else {
            const auto& x = r.sol[k];
            z = (p < 0 ? 0.0 : x[p]) - (n < 0 ? 0.0 : x[n]);
        }
        double v;
        if (part == "" && r.kind != Result::AC) v = z.real();
        else if (part == "" || part == "m") v = std::abs(z);
        else if (part == "p") v = std::arg(z) * 180 / M_PI;
        else if (part == "db") v = 20 * std::log10(std::abs(z));
        else if (part == "r") v = z.real();
        else v = z.imag();
        out.push_back(v);
    }
    return out;
}

std::vector<std::string> defaultExprs(const Circuit& ckt, const Result&) {
    std::vector<std::string> v, i;
    for (int u = 0; u < ckt.size(); u++) {
        const std::string& name = ckt.unknownName(u);
        if (ckt.isVoltage(u)) {
            if (name.find('#') == std::string::npos) v.push_back(name);  // skip internal nodes
        } else {
            i.push_back(name);
        }
    }
    v.insert(v.end(), i.begin(), i.end());
    return v;
}

Table makeTable(const Circuit& ckt, const Result& r, const AnalysisCard& a,
                const std::vector<std::string>& exprs) {
    Table t;
    t.title = ckt.title;
    t.xname = r.kind == Result::OP ? "" : r.xname;
    t.logx = r.kind == Result::AC && a.scale != "lin";
    std::vector<std::vector<double>> raw;
    for (const auto& e : exprs) raw.push_back(evalExpr(ckt, r, e));
    t.names = exprs;
    if (r.kind == Result::TRAN && a.tstep > 0) {
        // Resample every tstep, as .print does, so tables line up with SPICE.
        size_t j = 1;
        int steps = int(std::floor((a.tstop - a.tstart) / a.tstep + 1e-9));
        for (int s = 0; s <= steps + 1; s++) {
            double tt = s > steps ? a.tstop : a.tstart + s * a.tstep;
            if (s > steps && tt - t.x.back() < 1e-9 * a.tstep) break;
            t.x.push_back(tt);
        }
        t.cols.assign(raw.size(), {});
        for (double tt : t.x) {
            while (j + 1 < r.points() && r.x[j] < tt) j++;
            double t0 = r.x[j - 1], t1 = r.x[j];
            double w = t1 > t0 ? std::clamp((tt - t0) / (t1 - t0), 0.0, 1.0) : 1.0;
            for (size_t c = 0; c < raw.size(); c++)
                t.cols[c].push_back(raw[c][j - 1] + w * (raw[c][j] - raw[c][j - 1]));
        }
        return t;
    }
    t.x = r.x;
    t.cols = raw;
    if (!r.x2name.empty()) {
        t.names.insert(t.names.begin(), r.x2name);
        t.cols.insert(t.cols.begin(), r.x2);
    }
    return t;
}

std::string formatTable(const Table& t) {
    std::ostringstream os;
    if (t.xname.empty()) {
        size_t w = 0;
        for (const auto& n : t.names) w = std::max(w, n.size());
        for (size_t c = 0; c < t.names.size(); c++)
            os << t.names[c] << std::string(w - t.names[c].size(), ' ') << " = " << num(t.cols[c][0]) << "\n";
        return os.str();
    }
    auto cell = [](const std::string& s) { return s + std::string(s.size() < 14 ? 14 - s.size() : 1, ' '); };
    os << cell("index") << cell(t.xname);
    for (const auto& n : t.names) os << cell(n);
    os << "\n";
    for (size_t k = 0; k < t.x.size(); k++) {
        os << cell(std::to_string(k)) << cell(num(t.x[k]));
        for (const auto& c : t.cols) os << cell(num(c[k]));
        os << "\n";
    }
    return os.str();
}

std::string toCsv(const Table& t) {
    std::ostringstream os;
    os << (t.xname.empty() ? "point" : t.xname);
    for (const auto& n : t.names) os << ",\"" << n << "\"";
    os << "\n";
    for (size_t k = 0; k < t.x.size(); k++) {
        os << num(t.x[k], "%.9e");
        for (const auto& c : t.cols) os << "," << num(c[k], "%.9e");
        os << "\n";
    }
    return os.str();
}

namespace {

struct Range {
    double lo = 1e300, hi = -1e300;
    void add(double v) {
        if (std::isfinite(v)) lo = std::min(lo, v), hi = std::max(hi, v);
    }
    void pad() {
        if (lo > hi) lo = 0, hi = 1;
        // Snap leftovers like 1e-28 (gmin currents) to a clean zero.
        double span = hi - lo;
        if (lo != 0 && std::fabs(lo) < 1e-9 * span) lo = 0;
        if (hi != 0 && std::fabs(hi) < 1e-9 * span) hi = 0;
        if (hi - lo < 1e-15 * std::max(1.0, std::fabs(hi))) lo -= 0.5, hi += 0.5;
    }
};

double xpos(const Table& t, double x) { return t.logx ? std::log10(x) : x; }

Range xRange(const Table& t) {
    Range r;
    for (double x : t.x) r.add(xpos(t, x));
    r.pad();
    return r;
}

Range yRange(const Table& t) {
    Range r;
    for (const auto& c : t.cols)
        for (double v : c) r.add(v);
    r.pad();
    return r;
}

const char kMarks[] = "*+ox#@%&";

}  // namespace

std::string asciiPlot(const Table& t, int width, int height) {
    if (t.x.empty() || t.cols.empty()) return "(nothing to plot)\n";
    Range xr = xRange(t), yr = yRange(t);
    std::vector<std::string> grid(height, std::string(width, ' '));
    for (size_t c = 0; c < t.cols.size(); c++) {
        for (size_t k = 0; k < t.x.size(); k++) {
            double v = t.cols[c][k];
            if (!std::isfinite(v)) continue;
            int col = int(std::lround((xpos(t, t.x[k]) - xr.lo) / (xr.hi - xr.lo) * (width - 1)));
            int row = int(std::lround((yr.hi - v) / (yr.hi - yr.lo) * (height - 1)));
            grid[row][col] = kMarks[c % 8];
        }
    }
    std::ostringstream os;
    std::string top = engFormat(yr.hi), bot = engFormat(yr.lo);
    size_t lw = std::max(top.size(), bot.size());
    for (int row = 0; row < height; row++) {
        std::string label = row == 0 ? top : row == height - 1 ? bot : "";
        os << std::string(lw - label.size(), ' ') << label << " |" << grid[row] << "\n";
    }
    os << std::string(lw, ' ') << " +" << std::string(width, '-') << "\n";
    std::string left = engFormat(t.x.front()), right = engFormat(t.x.back());
    int gap = std::max(1, width - int(left.size()) - int(right.size()));
    os << std::string(lw + 2, ' ') << left << std::string(gap, ' ') << right << "\n";
    os << std::string(lw + 2, ' ') << t.xname << (t.logx ? " (log)" : "") << ":";
    for (size_t c = 0; c < t.names.size(); c++) os << "  " << kMarks[c % 8] << " " << t.names[c];
    os << "\n";
    return os.str();
}

std::string svgPlot(const Table& t, int width, int height) {
    static const char* colors[] = {"#2563eb", "#dc2626", "#059669", "#d97706",
                                   "#7c3aed", "#0891b2", "#db2777", "#4b5563"};
    const double ml = 70, mr = 20, mt = 40, mb = 50;
    double pw = width - ml - mr, ph = height - mt - mb;
    Range xr = xRange(t), yr = yRange(t);
    auto X = [&](double x) { return ml + (xpos(t, x) - xr.lo) / (xr.hi - xr.lo) * pw; };
    auto Y = [&](double y) { return mt + (yr.hi - y) / (yr.hi - yr.lo) * ph; };
    std::ostringstream os;
    os << "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"" << width << "\" height=\"" << height
       << "\" font-family=\"sans-serif\" font-size=\"12\">\n";
    os << "<rect width=\"100%\" height=\"100%\" fill=\"white\"/>\n";
    os << "<text x=\"" << ml << "\" y=\"24\" font-size=\"14\">" << t.title << "</text>\n";
    // Grid and tick labels.
    for (int k = 0; k <= 5; k++) {
        double yv = yr.lo + (yr.hi - yr.lo) * k / 5;
        os << "<line x1=\"" << ml << "\" x2=\"" << ml + pw << "\" y1=\"" << Y(yv) << "\" y2=\"" << Y(yv)
           << "\" stroke=\"#e5e7eb\"/>\n";
        os << "<text x=\"" << ml - 6 << "\" y=\"" << Y(yv) + 4 << "\" text-anchor=\"end\">" << engFormat(yv, 3)
           << "</text>\n";
    }
    std::vector<double> xticks;
    if (t.logx) {
        for (double d = std::ceil(xr.lo - 1e-9); d <= xr.hi + 1e-9; d++) xticks.push_back(std::pow(10.0, d));
    } else {
        for (int k = 0; k <= 5; k++) xticks.push_back(xr.lo + (xr.hi - xr.lo) * k / 5);
    }
    for (double xv : xticks) {
        os << "<line x1=\"" << X(xv) << "\" x2=\"" << X(xv) << "\" y1=\"" << mt << "\" y2=\"" << mt + ph
           << "\" stroke=\"#e5e7eb\"/>\n";
        os << "<text x=\"" << X(xv) << "\" y=\"" << mt + ph + 16 << "\" text-anchor=\"middle\">"
           << engFormat(xv, 3) << "</text>\n";
    }
    os << "<rect x=\"" << ml << "\" y=\"" << mt << "\" width=\"" << pw << "\" height=\"" << ph
       << "\" fill=\"none\" stroke=\"#9ca3af\"/>\n";
    os << "<text x=\"" << ml + pw / 2 << "\" y=\"" << height - 12 << "\" text-anchor=\"middle\">" << t.xname
       << "</text>\n";
    for (size_t c = 0; c < t.cols.size(); c++) {
        os << "<polyline fill=\"none\" stroke-width=\"1.5\" stroke=\"" << colors[c % 8] << "\" points=\"";
        for (size_t k = 0; k < t.x.size(); k++)
            if (std::isfinite(t.cols[c][k])) os << num(X(t.x[k]), "%.2f") << "," << num(Y(t.cols[c][k]), "%.2f") << " ";
        os << "\"/>\n";
        double ly = mt + 14 + 16 * double(c);
        os << "<text x=\"" << ml + pw - 8 << "\" y=\"" << ly << "\" text-anchor=\"end\" fill=\"" << colors[c % 8]
           << "\">" << t.names[c] << "</text>\n";
    }
    os << "</svg>\n";
    return os.str();
}

std::string opReport(const Circuit& ckt, const std::vector<double>& x) {
    std::ostringstream os;
    os << "Node voltages\n";
    for (int u = 0; u < ckt.size(); u++)
        if (ckt.isVoltage(u)) os << "  " << ckt.unknownName(u) << " = " << num(x[u], "%.6g") << "\n";
    bool any = false;
    for (int u = 0; u < ckt.size(); u++) {
        if (ckt.isVoltage(u)) continue;
        if (!any) os << "Branch currents\n", any = true;
        os << "  " << ckt.unknownName(u) << " = " << num(x[u], "%.6g") << "\n";
    }
    any = false;
    for (const auto& d : ckt.devices) {
        std::string info = d->opInfo(x);
        if (info.empty()) continue;
        if (!any) os << "Devices\n", any = true;
        os << "  " << d->name << ": " << info << "\n";
    }
    return os.str();
}

}  // namespace ts
