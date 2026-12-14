#include "netlist.hpp"

#include <cctype>
#include <functional>
#include <set>

#include "units.hpp"

namespace ts {
namespace {

struct Line {
    std::string text;  // lowercased, comments removed, continuations joined
    int number;
};

struct Subckt {
    std::string name;
    std::vector<std::string> ports;
    std::vector<Line> body;
    int line;
};

std::string stripComment(const std::string& s) {
    std::string out;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == ';') break;
        if (s[i] == '$' && (i == 0 || std::isspace(static_cast<unsigned char>(s[i - 1])))) break;
        out += s[i];
    }
    return out;
}

// Splits an element or card line. Parentheses and commas separate tokens, and
// "=" becomes a token of its own so "is=1e-14" and "is = 1e-14" read alike.
std::vector<std::string> tokenize(const std::string& s) {
    std::vector<std::string> out;
    std::string cur;
    auto flush = [&] {
        if (!cur.empty()) out.push_back(cur), cur.clear();
    };
    for (char c : s) {
        if (std::isspace(static_cast<unsigned char>(c)) || c == '(' || c == ')' || c == ',') {
            flush();
        } else if (c == '=') {
            flush();
            out.push_back("=");
        } else {
            cur += c;
        }
    }
    flush();
    return out;
}

double number(const std::string& tok, int line, const std::string& what) {
    auto v = parseNumber(tok);
    if (!v) throw ParseError(line, "expected a number for " + what + ", got '" + tok + "'");
    return *v;
}

bool isNumber(const std::string& tok) { return parseNumber(tok).has_value(); }

// Pulls key=value pairs out of a token list and returns the rest.
std::vector<std::string> takeParams(const std::vector<std::string>& toks, size_t from,
                                    std::map<std::string, double>& params, int line) {
    std::vector<std::string> rest;
    for (size_t i = from; i < toks.size(); i++) {
        if (i + 1 < toks.size() && toks[i + 1] == "=") {
            if (i + 2 >= toks.size()) throw ParseError(line, "missing value after '" + toks[i] + "='");
            params[toks[i]] = number(toks[i + 2], line, toks[i]);
            i += 2;
        } else if (toks[i] == "=") {
            throw ParseError(line, "stray '='");
        } else {
            rest.push_back(toks[i]);
        }
    }
    return rest;
}

const std::set<std::string> kSourceFns = {"pulse", "sin", "pwl", "exp"};

SourceSpec parseSource(const std::vector<std::string>& toks, size_t from, int line) {
    SourceSpec s;
    size_t i = from;
    bool sawValue = false;
    while (i < toks.size()) {
        const std::string& t = toks[i];
        if (t == "dc") {
            if (i + 1 >= toks.size()) throw ParseError(line, "missing value after dc");
            s.dc = number(toks[i + 1], line, "dc");
            sawValue = true;
            i += 2;
        } else if (t == "ac") {
            s.acMag = 1;
            i++;
            if (i < toks.size() && isNumber(toks[i])) s.acMag = *parseNumber(toks[i++]);
            if (i < toks.size() && isNumber(toks[i])) s.acPhase = *parseNumber(toks[i++]);
        } else if (kSourceFns.count(t)) {
            s.fn = t;
            i++;
            while (i < toks.size() && isNumber(toks[i])) s.fnArgs.push_back(*parseNumber(toks[i++]));
        } else if (isNumber(t) && !sawValue) {
            s.dc = *parseNumber(t);
            sawValue = true;
            i++;
        } else {
            throw ParseError(line, "unexpected '" + t + "' in source");
        }
    }
    if (s.fn == "pulse" && s.fnArgs.size() < 2) throw ParseError(line, "pulse needs at least v1 and v2");
    if (s.fn == "sin" && s.fnArgs.size() < 3) throw ParseError(line, "sin needs vo, va and freq");
    if (s.fn == "exp" && s.fnArgs.size() < 2) throw ParseError(line, "exp needs v1 and v2");
    if (s.fn == "pwl") {
        if (s.fnArgs.size() < 2 || s.fnArgs.size() % 2) throw ParseError(line, "pwl needs time/value pairs");
        for (size_t k = 2; k < s.fnArgs.size(); k += 2)
            if (s.fnArgs[k] < s.fnArgs[k - 2]) throw ParseError(line, "pwl times must not decrease");
    }
    // A source with only a transient function starts at its value at t=0.
    if (!sawValue && !s.fn.empty()) {
        if (s.fn == "pwl") s.dc = s.fnArgs[1];
        else s.dc = s.fnArgs[0];
    }
    return s;
}

// Output expressions keep their parentheses: v(out), v(a,b), i(v1), vdb(x).
std::vector<std::string> outputExprs(const std::string& text, int line) {
    std::vector<std::string> out;
    std::string cur;
    int depth = 0;
    for (char c : text) {
        if (c == '(') depth++;
        if (c == ')') depth--;
        if (depth < 0) throw ParseError(line, "unbalanced ')'");
        if (std::isspace(static_cast<unsigned char>(c)) && depth == 0) {
            if (!cur.empty()) out.push_back(cur), cur.clear();
        } else if (!std::isspace(static_cast<unsigned char>(c))) {
            cur += c;
        }
    }
    if (depth != 0) throw ParseError(line, "unbalanced '('");
    if (!cur.empty()) out.push_back(cur);
    return out;
}

class Parser {
public:
    Netlist parse(const std::string& text) {
        std::vector<Line> lines = logicalLines(text);
        // Top level: collect models and subcircuits first, so a Q line can tell
        // a substrate node from a model name wherever the model is defined.
        std::vector<Line> top;
        for (size_t i = 0; i < lines.size(); i++) {
            const Line& l = lines[i];
            auto toks = tokenize(l.text);
            if (toks.empty()) continue;
            if (toks[0] == ".end") break;
            if (toks[0] == ".control") {
                while (i < lines.size() && tokenize(lines[i].text) != std::vector<std::string>{".endc"}) i++;
                if (i == lines.size()) throw ParseError(l.number, ".control without .endc");
                continue;
            }
            if (toks[0] == ".subckt") {
                if (toks.size() < 2) throw ParseError(l.number, ".subckt needs a name");
                Subckt s{toks[1], {toks.begin() + 2, toks.end()}, {}, l.number};
                int depth = 1;
                for (i++; i < lines.size(); i++) {
                    auto t = tokenize(lines[i].text);
                    if (t.empty()) continue;
                    if (t[0] == ".subckt") depth++;
                    if (t[0] == ".ends" && --depth == 0) break;
                    s.body.push_back(lines[i]);
                }
                if (depth != 0) throw ParseError(l.number, ".subckt " + s.name + " without .ends");
                if (subckts_.count(s.name)) throw ParseError(l.number, "duplicate subcircuit " + s.name);
                subckts_[s.name] = s;
                continue;
            }
            if (toks[0] == ".model") {
                addModel(toks, l.number);
                continue;
            }
            top.push_back(l);
        }
        for (const auto& [name, s] : subckts_)
            for (const auto& l : s.body) {
                auto toks = tokenize(l.text);
                if (!toks.empty() && toks[0] == ".model") addModel(toks, l.number);
            }
        std::set<std::string> stack;
        emit(top, "", {}, stack);
        std::set<std::string> names;
        for (const auto& e : net_.elements)
            if (!names.insert(e.name).second) throw ParseError(e.line, "duplicate element " + e.name);
        return net_;
    }

private:
    std::vector<Line> logicalLines(const std::string& text) {
        std::vector<Line> out;
        std::string raw;
        int number = 0;
        size_t pos = 0;
        bool first = true;
        while (pos <= text.size()) {
            size_t nl = text.find('\n', pos);
            if (nl == std::string::npos) nl = text.size();
            raw = text.substr(pos, nl - pos);
            pos = nl + 1;
            number++;
            if (!raw.empty() && raw.back() == '\r') raw.pop_back();
            if (first) {
                // SPICE always treats the first line as the title.
                size_t a = raw.find_first_not_of(" \t");
                net_.title = a == std::string::npos ? "" : raw.substr(a);
                first = false;
                continue;
            }
            std::string t = stripComment(raw);
            size_t a = t.find_first_not_of(" \t");
            if (a == std::string::npos || t[a] == '*') continue;
            t = lower(t.substr(a));
            if (t[0] == '+') {
                if (out.empty()) throw ParseError(number, "continuation line with nothing to continue");
                out.back().text += " " + t.substr(1);
                continue;
            }
            out.push_back({t, number});
            if (nl == text.size()) break;
        }
        return out;
    }

    void addModel(const std::vector<std::string>& toks, int line) {
        if (toks.size() < 3) throw ParseError(line, ".model needs a name and a type");
        ModelCard m;
        m.name = toks[1];
        m.type = toks[2];
        m.line = line;
        static const std::set<std::string> types = {"d", "npn", "pnp", "nmos", "pmos"};
        if (!types.count(m.type)) throw ParseError(line, "unknown model type " + m.type);
        auto rest = takeParams(toks, 3, m.params, line);
        if (!rest.empty()) {
            // "level=1" arrives as a param; anything else positional is an error.
            throw ParseError(line, "unexpected '" + rest[0] + "' in .model");
        }
        if (m.params.count("level") && m.params["level"] != 1)
            throw ParseError(line, "only level 1 MOSFET models are supported");
        net_.models[m.name] = m;
    }

    std::string mapNode(const std::string& n, const std::string& prefix,
                        const std::map<std::string, std::string>& ports) {
        if (n == "0" || n == "gnd") return "0";
        auto it = ports.find(n);
        if (it != ports.end()) return it->second;
        return prefix.empty() ? n : prefix + n;
    }

    void emit(const std::vector<Line>& lines, const std::string& prefix,
              const std::map<std::string, std::string>& ports, std::set<std::string>& stack) {
        for (const auto& l : lines) {
            auto toks = tokenize(l.text);
            if (toks.empty()) continue;
            if (toks[0][0] == '.') {
                if (!prefix.empty()) {
                    if (toks[0] == ".model") continue;
                    throw ParseError(l.number, toks[0] + " is not allowed inside a subcircuit");
                }
                card(toks, l);
                continue;
            }
            char type = toks[0][0];
            if (type == 'x') {
                instance(toks, l, prefix, ports, stack);
                continue;
            }
            Element e = element(toks, l.number);
            e.name = prefix + e.name;
            for (auto& n : e.nodes) n = mapNode(n, prefix, ports);
            for (auto& r : e.refs) r = prefix + r;
            net_.elements.push_back(std::move(e));
        }
    }

    void instance(const std::vector<std::string>& toks, const Line& l, const std::string& prefix,
                  const std::map<std::string, std::string>& ports, std::set<std::string>& stack) {
        // xname n1 n2 ... subname: the last token naming a subcircuit wins.
        if (toks.size() < 2) throw ParseError(l.number, "subcircuit instance needs a subcircuit name");
        const std::string& sub = toks.back();
        auto it = subckts_.find(sub);
        if (it == subckts_.end()) throw ParseError(l.number, "unknown subcircuit " + sub);
        const Subckt& s = it->second;
        std::vector<std::string> nodes(toks.begin() + 1, toks.end() - 1);
        if (nodes.size() != s.ports.size())
            throw ParseError(l.number, toks[0] + " connects " + std::to_string(nodes.size()) + " nodes but " +
                                           sub + " has " + std::to_string(s.ports.size()) + " ports");
        if (stack.count(sub)) throw ParseError(l.number, "subcircuit " + sub + " instantiates itself");
        std::map<std::string, std::string> inner;
        for (size_t k = 0; k < nodes.size(); k++) inner[s.ports[k]] = mapNode(nodes[k], prefix, ports);
        stack.insert(sub);
        emit(s.body, prefix + toks[0] + ".", inner, stack);
        stack.erase(sub);
    }

    Element element(const std::vector<std::string>& toks, int line) {
        Element e;
        e.type = toks[0][0];
        e.name = toks[0];
        e.line = line;
        auto need = [&](size_t n, const char* what) {
            if (toks.size() < n) throw ParseError(line, e.name + ": " + what);
        };
        switch (e.type) {
            case 'r':
            case 'c':
            case 'l': {
                need(4, "expected two nodes and a value");
                e.nodes = {toks[1], toks[2]};
                e.value = number(toks[3], line, e.name);
                auto rest = takeParams(toks, 4, e.params, line);
                if (!rest.empty()) throw ParseError(line, "unexpected '" + rest[0] + "'");
                if (e.type != 'r' && e.value < 0) throw ParseError(line, e.name + ": negative value");
                if (e.type == 'r' && e.value == 0) throw ParseError(line, e.name + ": zero resistance");
                break;
            }
            case 'k':
                need(4, "expected two inductors and a coupling");
                e.refs = {toks[1], toks[2]};
                e.value = number(toks[3], line, e.name);
                if (e.refs[0][0] != 'l' || e.refs[1][0] != 'l')
                    throw ParseError(line, e.name + ": K couples two inductors");
                if (e.value <= 0 || e.value > 1) throw ParseError(line, e.name + ": coupling must be in (0, 1]");
                break;
            case 'v':
            case 'i':
                need(3, "expected two nodes");
                e.nodes = {toks[1], toks[2]};
                e.src = parseSource(toks, 3, line);
                break;
            case 'e':
            case 'g':
                need(6, "expected four nodes and a gain");
                e.nodes = {toks[1], toks[2], toks[3], toks[4]};
                e.value = number(toks[5], line, e.name);
                break;
            case 'f':
            case 'h':
                need(5, "expected two nodes, a voltage source and a gain");
                e.nodes = {toks[1], toks[2]};
                e.refs = {toks[3]};
                e.value = number(toks[4], line, e.name);
                if (toks[3][0] != 'v') throw ParseError(line, e.name + ": controlling element must be a V source");
                break;
            case 'd':
            case 'q':
            case 'm': {
                size_t nn = e.type == 'd' ? 2 : e.type == 'm' ? 4 : 3;
                need(nn + 2, "expected nodes and a model");
                if (e.type == 'q' && toks.size() > 5 && !net_.models.count(toks[4]) && net_.models.count(toks[5]))
                    nn = 4;  // substrate node given
                e.nodes.assign(toks.begin() + 1, toks.begin() + 1 + nn);
                if (e.type == 'q' && nn == 4) e.nodes.pop_back();  // substrate is ignored
                e.model = toks[1 + nn];
                e.value = 1;
                std::vector<std::string> rest = takeParams(toks, 2 + nn, e.params, line);
                for (const auto& t : rest) {
                    if (t == "off") e.off = true;
                    else if (isNumber(t)) e.value = *parseNumber(t);
                    else throw ParseError(line, "unexpected '" + t + "'");
                }
                if (e.params.count("area")) e.value = e.params["area"];
                break;
            }
            default:
                throw ParseError(line, "unknown element type '" + std::string(1, e.type) + "'");
        }
        return e;
    }

    void card(const std::vector<std::string>& toks, const Line& l) {
        const std::string& c = toks[0];
        int line = l.number;
        AnalysisCard a;
        a.line = line;
        if (c == ".op") {
            a.kind = AnalysisCard::OP;
            net_.analyses.push_back(a);
        } else if (c == ".dc") {
            a.kind = AnalysisCard::DC;
            if (toks.size() != 5 && toks.size() != 9) throw ParseError(line, ".dc needs src start stop step");
            for (size_t k = 1; k < toks.size(); k += 4) {
                AnalysisCard::Sweep s{toks[k], number(toks[k + 1], line, "start"),
                                      number(toks[k + 2], line, "stop"), number(toks[k + 3], line, "step")};
                if (s.step == 0 || (s.stop - s.start) / s.step < 0)
                    throw ParseError(line, ".dc step must move from start toward stop");
                a.sweeps.push_back(s);
            }
            net_.analyses.push_back(a);
        } else if (c == ".tran") {
            a.kind = AnalysisCard::TRAN;
            std::vector<std::string> nums;
            for (size_t k = 1; k < toks.size(); k++) {
                if (toks[k] == "uic") a.uic = true;
                else nums.push_back(toks[k]);
            }
            if (nums.size() < 2 || nums.size() > 4) throw ParseError(line, ".tran needs tstep and tstop");
            a.tstep = number(nums[0], line, "tstep");
            a.tstop = number(nums[1], line, "tstop");
            if (nums.size() > 2) a.tstart = number(nums[2], line, "tstart");
            if (nums.size() > 3) a.tmax = number(nums[3], line, "tmax");
            if (a.tstep <= 0 || a.tstop <= 0 || a.tstart < 0 || a.tstart >= a.tstop)
                throw ParseError(line, ".tran needs 0 < tstep, 0 <= tstart < tstop");
            net_.analyses.push_back(a);
        } else if (c == ".ac") {
            a.kind = AnalysisCard::AC;
            if (toks.size() != 5) throw ParseError(line, ".ac needs dec|oct|lin points fstart fstop");
            a.scale = toks[1];
            if (a.scale != "dec" && a.scale != "oct" && a.scale != "lin")
                throw ParseError(line, ".ac scale must be dec, oct or lin");
            a.points = int(number(toks[2], line, "points"));
            a.fstart = number(toks[3], line, "fstart");
            a.fstop = number(toks[4], line, "fstop");
            if (a.points < 1 || a.fstart <= 0 || a.fstop < a.fstart)
                throw ParseError(line, ".ac needs points >= 1 and 0 < fstart <= fstop");
            net_.analyses.push_back(a);
        } else if (c == ".options" || c == ".option" || c == ".opt") {
            for (size_t k = 1; k < toks.size(); k++) {
                if (k + 1 < toks.size() && toks[k + 1] == "=") {
                    if (k + 2 >= toks.size()) throw ParseError(line, "missing value for option " + toks[k]);
                    net_.options[toks[k]] = toks[k + 2];
                    k += 2;
                } else {
                    net_.options[toks[k]] = "1";
                }
            }
        } else if (c == ".ic" || c == ".nodeset") {
            auto& target = c == ".ic" ? net_.ic : net_.nodeset;
            // tokens: v node = value ...
            for (size_t k = 1; k < toks.size(); k += 4) {
                if (k + 3 >= toks.size() || toks[k] != "v" || toks[k + 2] != "=")
                    throw ParseError(line, c + " expects v(node)=value");
                target[toks[k + 1] == "gnd" ? "0" : toks[k + 1]] = number(toks[k + 3], line, "initial value");
            }
        } else if (c == ".print" || c == ".plot") {
            OutputCard o;
            o.plot = c == ".plot";
            o.line = line;
            std::string rest = l.text.substr(l.text.find(c) + c.size());
            auto parts = outputExprs(rest, line);
            if (parts.size() < 2) throw ParseError(line, c + " needs an analysis and at least one output");
            o.analysis = parts[0];
            if (o.analysis != "op" && o.analysis != "dc" && o.analysis != "tran" && o.analysis != "ac")
                throw ParseError(line, c + ": unknown analysis " + o.analysis);
            o.exprs.assign(parts.begin() + 1, parts.end());
            net_.outputs.push_back(o);
        } else if (c == ".save" || c == ".probe" || c == ".width" || c == ".title") {
            // accepted and ignored
        } else if (c == ".ends") {
            throw ParseError(line, ".ends without .subckt");
        } else {
            net_.warnings.push_back("line " + std::to_string(line) + ": ignored " + c);
        }
    }

    Netlist net_;
    std::map<std::string, Subckt> subckts_;
};

}  // namespace

Netlist parseNetlist(const std::string& text) { return Parser().parse(text); }

}  // namespace ts
