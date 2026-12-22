// Text to Program: tokens, expressions, statements and line patches.
#include "ModelGenInternal.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <set>
#include <sstream>

namespace ModelGen {
namespace {

constexpr size_t kMaxSource = 64 * 1024;
constexpr size_t kMaxStatements = 2000;

bool isIdentifier(const std::string& s) {
    if (s.empty() || !(std::isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
    return std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isalnum(c) || c == '_'; });
}

class Expression {
public:
    Expression(const std::string& text, const std::map<std::string, double>& variables)
        : text_(text), variables_(variables) {}

    bool run(double& out, std::string& why) {
        const bool ok = sum(out) && pos_ == text_.size();
        if (!ok) why = why_.empty() ? "cannot read \"" + text_ + "\"" : why_;
        if (ok && !std::isfinite(out)) {
            why = "\"" + text_ + "\" is not a finite number";
            return false;
        }
        return ok;
    }

private:
    bool eat(char c) {
        if (pos_ < text_.size() && text_[pos_] == c) return ++pos_, true;
        return false;
    }
    bool sum(double& v) {
        if (!product(v)) return false;
        for (;;) {
            double r = 0;
            if (eat('+')) {
                if (!product(r)) return false;
                v += r;
            } else if (eat('-')) {
                if (!product(r)) return false;
                v -= r;
            } else {
                return true;
            }
        }
    }
    bool product(double& v) {
        if (!unary(v)) return false;
        for (;;) {
            double r = 0;
            if (eat('*')) {
                if (!unary(r)) return false;
                v *= r;
            } else if (eat('/')) {
                if (!unary(r)) return false;
                v /= r;
            } else {
                return true;
            }
        }
    }
    bool unary(double& v) {
        if (++depth_ > 64) return false;
        bool ok = false;
        if (eat('-')) {
            ok = unary(v);
            v = -v;
        } else if (eat('+')) {
            ok = unary(v);
        } else {
            ok = atom(v);
        }
        --depth_;
        return ok;
    }
    bool atom(double& v) {
        if (eat('(')) return sum(v) && eat(')');
        if (pos_ >= text_.size()) return false;
        const char c = text_[pos_];
        if (std::isdigit((unsigned char)c) || c == '.') {
            // from_chars: strtod would follow the user's locale and stop at the decimal point.
            const auto r = std::from_chars(text_.data() + pos_, text_.data() + text_.size(), v);
            if (r.ec != std::errc()) return false;
            pos_ = size_t(r.ptr - text_.data());
            return true;
        }
        const size_t start = pos_;
        while (pos_ < text_.size() && (std::isalnum((unsigned char)text_[pos_]) || text_[pos_] == '_')) ++pos_;
        const std::string name = text_.substr(start, pos_ - start);
        if (name.empty()) return false;
        if (eat('(')) return call(name, v);
        if (name == "pi") return v = kPi, true;
        const auto it = variables_.find(name);
        if (it == variables_.end()) {
            why_ = "unknown variable \"" + name + "\"";
            return false;
        }
        v = it->second;
        return true;
    }
    bool call(const std::string& name, double& v) {
        double a = 0, b = 0;
        if (!sum(a)) return false;
        const bool two = eat(',');
        if (two && !sum(b)) return false;
        if (!eat(')')) return false;
        if (name == "min" && two) v = std::min(a, b);
        else if (name == "max" && two) v = std::max(a, b);
        else if (name == "sin" && !two) v = std::sin(a * kPi / 180);
        else if (name == "cos" && !two) v = std::cos(a * kPi / 180);
        else if (name == "tan" && !two) v = std::tan(a * kPi / 180);
        else if (name == "sqrt" && !two) v = std::sqrt(a);
        else if (name == "floor" && !two) v = std::floor(a + 1e-9);
        else if (name == "ceil" && !two) v = std::ceil(a - 1e-9);
        else if (name == "abs" && !two) v = std::fabs(a);
        else {
            why_ = "unknown function \"" + name + "\"";
            return false;
        }
        return true;
    }

    const std::string& text_;
    const std::map<std::string, double>& variables_;
    std::string why_;
    size_t pos_ = 0;
    int depth_ = 0;
};

struct Line {
    int number;
    std::string raw;
    std::vector<std::string> words;
};

std::vector<Line> readLines(const std::string& source) {
    std::vector<Line> out;
    std::istringstream in(source);
    std::string text;
    for (int number = 1; std::getline(in, text); ++number) {
        if (!text.empty() && text.back() == '\r') text.pop_back();
        Line line{number, text, {}};
        std::istringstream words(text.substr(0, text.find('#')));
        for (std::string w; words >> w;) line.words.push_back(w);
        out.push_back(std::move(line));
    }
    return out;
}

// The text after "#:" on a let line; empty when the line offers no parameter.
std::string annotation(const std::string& raw) {
    const size_t at = raw.find('#');
    return at != std::string::npos && raw.compare(at, 2, "#:") == 0 ? raw.substr(at + 2) : std::string();
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t"), b = s.find_last_not_of(" \t");
    return a == std::string::npos ? std::string() : s.substr(a, b - a + 1);
}

// Fills label, range and whole of p from "Label | min..max [int]".
bool readAnnotation(const std::string& text, const std::map<std::string, double>& variables, Parameter& p, std::string& why) {
    const size_t bar = text.find('|');
    p.label = trim(text.substr(0, bar));
    std::istringstream words(bar == std::string::npos ? std::string() : text.substr(bar + 1));
    std::string range, kind, extra;
    words >> range >> kind >> extra;
    const size_t dots = range.find("..");
    if (p.label.empty() || dots == std::string::npos || !(kind.empty() || kind == "int") || !extra.empty()) {
        why = "a parameter needs a label and a range";
        return false;
    }
    p.whole = kind == "int";
    if (!evaluate(range.substr(0, dots), variables, p.min, why) || !evaluate(range.substr(dots + 2), variables, p.max, why)) return false;
    if (p.whole) p.min = std::ceil(p.min - 1e-9), p.max = std::floor(p.max + 1e-9);
    if (p.min > p.max) {
        why = p.name + " has no valid value: the range " + range + " is empty here";
        return false;
    }
    return true;
}
constexpr const char* kAnnotationHint = "let d=80  #: Outer diameter | 20..500";

bool inside(const Parameter& p, double v) {
    const double slack = 1e-8 * std::max({1.0, std::fabs(p.min), std::fabs(p.max)});
    return v >= p.min - slack && v <= p.max + slack && (!p.whole || std::fabs(v - std::round(v)) < 1e-9);
}

Error outside(int line, const Parameter& p, double v) {
    return {line, p.name + "=" + format(v) + " (" + p.label + ") is outside its range",
            format(p.min) + " to " + format(p.max) + (p.whole ? ", whole numbers" : "")};
}

std::string exact(double value) {
    char buffer[64];
    const auto r = std::to_chars(buffer, buffer + sizeof buffer, std::fabs(value) < 1e-12 ? 0.0 : value, std::chars_format::general, 9);
    // Expressions have no exponents.
    if (std::find(buffer, r.ptr, 'e') == r.ptr) return std::string(buffer, r.ptr);
    const auto f = std::to_chars(buffer, buffer + sizeof buffer, value, std::chars_format::fixed, 9);
    return f.ec == std::errc() ? std::string(buffer, f.ptr) : std::string("0");
}

// What a line defines, for patching: a part name, "let A", "mat a,b", "model"; empty for the rest.
std::string lineKey(const std::vector<std::string>& w) {
    if (w.empty()) return {};
    if (w[0] == "model") return "model";
    if (w[0] == "mat" && w.size() > 1) return "mat " + w[1];
    if (w[0] == "cut" && w.size() > 2 && w[2] == "=") return w[1];
    if (w.size() > 1 && w[1] == "=") return w[0];
    return {};
}

bool parseOperator(const Line& line, size_t at, Statement& s, Error& error) {
    if (at >= line.words.size()) {
        error = {line.number, "missing operator", {}};
        return false;
    }
    s.line = line.number;
    s.op = line.words[at];
    for (size_t i = at + 1; i < line.words.size(); ++i) {
        const std::string& w = line.words[i];
        const size_t eq = w.find('=');
        if (eq == std::string::npos) {
            s.args.push_back(w);
            continue;
        }
        const std::string key = w.substr(0, eq), value = w.substr(eq + 1);
        if (key.empty() || value.empty()) {
            error = {line.number, "\"" + w + "\" needs key=value without spaces", {}};
            return false;
        }
        if (!s.keys.emplace(key, value).second) {
            error = {line.number, "key \"" + key + "\" is given twice", {}};
            return false;
        }
    }
    return true;
}

bool parseMaterial(const Line& line, const Program& program, MaterialLine& out, Error& error) {
    if (line.words.size() < 3) {
        error = {line.number, "a material line names parts and properties",
                 "mat body,cap color=.2,.3,.4 rough=.4 metal=1 | mat * use=ExistingMaterial"};
        return false;
    }
    out.line = line.number;
    out.parts = splitTop(line.words[1]);
    for (size_t i = 2; i < line.words.size(); ++i) {
        const std::string& w = line.words[i];
        const size_t eq = w.find('=');
        const std::string key = w.substr(0, eq);
        const std::string value = eq == std::string::npos ? std::string() : w.substr(eq + 1);
        std::string why;
        double v = 0;
        if (key == "use" && !value.empty()) {
            out.material.existing = value;
        } else if (key == "color") {
            const auto c = splitTop(value);
            if (c.size() != 3) {
                error = {line.number, "color needs three values", "color=.8,.2,.1"};
                return false;
            }
            for (int k = 0; k < 3; ++k) {
                if (!evaluate(c[k], program.variables, v, why)) return error = {line.number, why, {}}, false;
                out.material.color[k] = float(std::clamp(v, 0.0, 1.0));
            }
        } else if (key == "rough" || key == "metal" || key == "glass") {
            if (!evaluate(value, program.variables, v, why)) return error = {line.number, why, {}}, false;
            (key == "rough" ? out.material.roughness : key == "metal" ? out.material.metallic : out.material.glass) = float(std::clamp(v, 0.0, 1.0));
        } else {
            error = {line.number, "unknown material property \"" + w + "\"", "color, rough, metal, glass, use"};
            return false;
        }
    }
    return true;
}

} // namespace

std::vector<std::string> splitTop(const std::string& text) {
    std::vector<std::string> out(1);
    int depth = 0;
    for (const char c : text) {
        depth += c == '(' ? 1 : c == ')' ? -1 : 0;
        if (c == ',' && depth == 0) out.emplace_back();
        else out.back() += c;
    }
    return out;
}

bool evaluate(const std::string& expression, const std::map<std::string, double>& variables, double& out,
              std::string& why) {
    return Expression(expression, variables).run(out, why);
}

bool parse(const std::string& source, Program& out, Error& error) {
    if (source.size() > kMaxSource) return error = {0, "source is larger than 64 KB", {}}, false;
    std::set<std::string> names;
    size_t statements = 0;
    for (const Line& line : readLines(source)) {
        const auto& w = line.words;
        if (w.empty()) continue;
        if (++statements > kMaxStatements) return error = {line.number, "too many lines", {}}, false;
        const auto bad = [&](const std::string& message, const std::string& hint = {}) {
            error = {line.number, message, hint};
            return false;
        };

        if (w[0] == "model") {
            if (w.size() < 2 || !isIdentifier(w[1])) return bad("model needs a name", "model bracket mm");
            if (!out.name.empty()) return bad("model is given twice");
            out.name = w[1];
            if (w.size() > 3) return bad("model takes a name and a unit", "model bracket mm");
            if (w.size() == 3) {
                out.unit = w[2].rfind("units=", 0) == 0 ? w[2].substr(6) : w[2];
                if (out.unit == "mm") out.metresPerUnit = 0.001;
                else if (out.unit == "cm") out.metresPerUnit = 0.01;
                else if (out.unit != "m") return bad("unknown unit \"" + out.unit + "\"", "mm, cm, m");
            }
            continue;
        }
        if (w[0] == "let") {
            const std::string note = annotation(line.raw);
            if (!note.empty() && w.size() != 2) return bad("a parameter needs its own let line", kAnnotationHint);
            for (size_t i = 1; i < w.size(); ++i) {
                const size_t eq = w[i].find('=');
                const std::string name = w[i].substr(0, eq);
                double v = 0;
                std::string why;
                if (eq == std::string::npos || !isIdentifier(name)) return bad("let needs NAME=value", "let R=20 H=R*2");
                if (name == "pi" || out.variables.count(name)) return bad("variable \"" + name + "\" already exists");
                if (!evaluate(w[i].substr(eq + 1), out.variables, v, why)) return bad(why);
                if (!note.empty()) {
                    Parameter p;
                    p.name = name;
                    p.value = v;
                    if (!readAnnotation(note, out.variables, p, why)) return bad(why, kAnnotationHint);
                    if (!inside(p, v)) return error = outside(line.number, p, v), false;
                    out.parameters.push_back(std::move(p));
                }
                out.variables[name] = v;
            }
            continue;
        }
        if (w[0] == "mat") {
            MaterialLine m;
            if (!parseMaterial(line, out, m, error)) return false;
            out.materials.push_back(std::move(m));
            continue;
        }
        if (w[0] == "-" || w[0] == "&") {
            if (out.parts.empty()) return bad("\"" + w[0] + "\" cuts the part above it, and there is none");
            Statement s;
            s.keep = w[0] == "&";
            if (!parseOperator(line, 1, s, error)) return false;
            s.name = out.parts.back().name;
            out.parts.back().cuts.push_back(std::move(s));
            continue;
        }
        const bool cut = w[0] == "cut";
        const size_t at = cut ? 1 : 0;
        if (w.size() < at + 3 || w[at + 1] != "=")
            return bad("cannot read this line", "name = operator values key=value   (spaces around the first =)");
        Statement s;
        s.cut = cut;
        s.name = w[at];
        if (!isIdentifier(s.name)) return bad("\"" + s.name + "\" is not a valid name");
        if (!names.insert(s.name).second) return bad("part \"" + s.name + "\" already exists");
        if (!parseOperator(line, at + 2, s, error)) return false;
        out.parts.push_back(std::move(s));
    }
    if (out.name.empty()) return error = {1, "the first line must name the model", "model bracket mm"}, false;
    if (out.parts.empty()) return error = {0, "the model has no parts", {}}, false;
    return true;
}

bool readHeader(const std::string& source, Header& out, Error& error) {
    out = Header{};
    Program program;
    if (!parse(source, program, error)) return false;
    out.name = program.name;
    out.unit = program.unit;
    out.parameters = std::move(program.parameters);
    for (const Line& line : readLines(source)) {
        const std::string text = trim(line.raw);
        for (const auto& [key, field] : {std::pair<const char*, std::string*>{"# title:", &out.title}, {"# about:", &out.about}, {"# tags:", &out.tags}})
            if (text.rfind(key, 0) == 0) *field = trim(text.substr(std::string(key).size()));
    }
    return true;
}

bool setParameters(const std::string& source, const std::map<std::string, double>& values, bool clamp, std::string& out,
                   std::vector<std::string>& adjusted, Error& error) {
    std::map<std::string, double> variables;
    std::set<std::string> known;
    std::string text;
    adjusted.clear();
    for (const Line& line : readLines(source)) {
        std::string raw = line.raw;
        const auto& w = line.words;
        const std::string note = w.empty() || w[0] != "let" ? std::string() : annotation(line.raw);
        for (size_t i = 1; !w.empty() && w[0] == "let" && i < w.size(); ++i) {
            const size_t eq = w[i].find('=');
            if (eq == std::string::npos) return error = {line.number, "let needs NAME=value", {}}, false;
            const std::string name = w[i].substr(0, eq);
            double v = 0;
            std::string why;
            if (!evaluate(w[i].substr(eq + 1), variables, v, why)) return error = {line.number, why, {}}, false;
            if (!note.empty()) {
                Parameter p;
                p.name = name;
                if (!readAnnotation(note, variables, p, why)) return error = {line.number, why, {}}, false;
                known.insert(name);
                const auto it = values.find(name);
                const bool asked = it != values.end();
                double next = asked ? it->second : v;
                if (!std::isfinite(next)) return error = outside(line.number, p, next), false;
                if (!inside(p, next)) {
                    if (asked && !clamp) return error = outside(0, p, next), false;
                    next = std::clamp(p.whole ? std::round(next) : next, p.min, p.max);
                    adjusted.push_back(name + "=" + format(next));
                }
                // A default written as an expression keeps following the others until it is set.
                if (asked || next != v) raw = "let " + name + "=" + exact(next) + "  #:" + note;
                // Later limits must follow from the digits that were written, or a value set to such a
                // limit falls just outside it when the text is read again.
                if (asked || next != v) {
                    const std::string digits = exact(next);
                    std::from_chars(digits.data(), digits.data() + digits.size(), v);
                }
            }
            variables[name] = v;
        }
        text += raw + "\n";
    }
    for (const auto& value : values)
        if (!known.count(value.first)) {
            std::string names;
            for (const std::string& k : known) names += (names.empty() ? "" : ", ") + k;
            return error = {0, "no parameter named \"" + value.first + "\"", names.empty() ? "this text has no parameters" : names}, false;
        }
    out = std::move(text);
    return true;
}

bool renameModel(const std::string& source, const std::string& name, std::string& out, Error& error) {
    if (!isIdentifier(name)) return error = {0, "\"" + name + "\" is not a valid model name", "letters, digits and _, not starting with a digit"}, false;
    std::string text;
    bool done = false;
    for (const Line& line : readLines(source)) {
        if (!done && line.words.size() > 1 && line.words[0] == "model") {
            text += "model " + name + (line.words.size() > 2 ? " " + line.words[2] : "") + "\n";
            done = true;
        } else {
            text += line.raw + "\n";
        }
    }
    if (!done) return error = {1, "the first line must name the model", "model bracket mm"}, false;
    out = std::move(text);
    return true;
}

bool patch(const std::string& source, const std::string& lines, std::string& out, Error& error) {
    struct Block {
        std::string key;
        std::vector<std::string> text;
    };
    const auto isLet = [](const std::vector<std::string>& w) { return !w.empty() && w[0] == "let"; };
    // A part owns the "-" lines that follow it. Each let variable becomes its own block, so one
    // value can change without repeating the others.
    const auto split = [&](const std::string& text, std::vector<Block>& blocks) {
        for (const Line& line : readLines(text)) {
            if (isLet(line.words) && line.words.size() == 2) {
                blocks.push_back({"let " + line.words[1].substr(0, line.words[1].find('=')), {line.raw}});
            } else if (isLet(line.words)) {
                for (size_t i = 1; i < line.words.size(); ++i)
                    blocks.push_back({"let " + line.words[i].substr(0, line.words[i].find('=')), {"let " + line.words[i]}});
            } else if (!line.words.empty() && (line.words[0] == "-" || line.words[0] == "&")) {
                if (blocks.empty() || blocks.back().key.empty())
                    return error = {line.number, "\"" + line.words[0] + "\" must follow the part it cuts", "repeat the part line, then its - and & lines"},
                           false;
                blocks.back().text.push_back(line.raw);
            } else {
                blocks.push_back({lineKey(line.words), {line.raw}});
            }
        }
        return true;
    };

    std::vector<Block> base, change;
    if (!split(source, base) || !split(lines, change)) return false;
    size_t applied = 0;
    for (Block& block : change) {
        const std::vector<Line> first = readLines(block.text[0]);
        const auto words = first.empty() ? std::vector<std::string>() : first[0].words;
        if (words.empty()) continue;
        ++applied;
        if (words[0] == "del") {
            for (size_t i = 1; i < words.size(); ++i) {
                const auto it = std::find_if(base.begin(), base.end(), [&](const Block& b) { return b.key == words[i]; });
                if (it == base.end()) return error = {0, "del: no part named \"" + words[i] + "\"", {}}, false;
                base.erase(it);
            }
            continue;
        }
        if (block.key.empty()) return error = {0, "cannot patch with \"" + block.text[0] + "\"", "name = ..., let A=1, mat ..., del name"}, false;
        const auto it = std::find_if(base.begin(), base.end(), [&](const Block& b) { return b.key == block.key; });
        if (it == base.end()) {
            // A new variable must exist before its first use.
            const auto where = block.key.rfind("let ", 0) == 0
                                   ? std::find_if(base.begin(), base.end(),
                                                  [](const Block& b) { return !b.key.empty() && b.key != "model" && b.key.rfind("let ", 0) != 0; })
                                   : base.end();
            base.insert(where, block);
        } else {
            // Keep the part's cuts when only its own line is resent. A lone "-" clears them.
            if (block.text.size() == 1 && it->text.size() > 1)
                block.text.insert(block.text.end(), it->text.begin() + 1, it->text.end());
            std::erase_if(block.text, [](const std::string& t) {
                const auto l = readLines(t);
                return !l.empty() && l[0].words.size() == 1 && l[0].words[0] == "-";
            });
            // A new value alone keeps the parameter's label and range.
            if (isLet(words) && annotation(block.text[0]).empty() && !annotation(it->text[0]).empty())
                block.text[0] = "let " + words[1] + "  #:" + annotation(it->text[0]);
            *it = block;
        }
    }
    if (!applied) return error = {0, "the patch is empty", {}}, false;
    out.clear();
    for (const Block& block : base)
        for (const std::string& text : block.text) out += text + "\n";
    return true;
}

} // namespace ModelGen
