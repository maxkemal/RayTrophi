#include "Blueprint/BlueprintYaml.h"

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#ifdef __ANDROID__
#include <locale>
#include <sstream>
#endif

// Strict YAML subset -> nlohmann::json. This TU builds without C++ exception
// handling, and nlohmann's at()/get<T>() on a missing key or wrong type is
// abort(). Nothing here throws or uses those accessors: values are built
// directly and every failure is a returned error string with line:column.
//
// Supported: block mappings / sequences by space indentation, "- " items
// (including mappings and sequences inside items), single-line flow sequences
// and mappings (nested), integers, floats, true/false, null/~, plain, single-
// and double-quoted strings, "#" comments, an optional leading "---".
// Rejected: tabs in indentation, anchors, aliases, tags, block scalars (| >),
// multiple documents, duplicate keys, multi-line flow collections or scalars,
// "? " complex keys, directives and invalid UTF-8.
namespace Blueprint {
namespace {

using json = nlohmann::json;

constexpr std::size_t kMaxBytes = 1024u * 1024u;
constexpr int kMaxDepth = 32;
constexpr std::size_t kMaxNodes = 2000000u;

struct Line {
    int indent = 0;     // column of text[0], zero based
    int number = 0;     // one based source line
    std::string text;   // content without indentation, comment or trailing blanks
};

struct Cursor {
    const std::string& s;
    std::size_t p;
    int line;
    int indent;
    int column() const { return indent + static_cast<int>(p) + 1; }
};

bool isSpace(char c) { return c == ' ' || c == '\t'; }

std::string rtrim(std::string_view s) {
    std::size_t end = s.size();
    while (end > 0 && isSpace(s[end - 1])) {
        --end;
    }
    return std::string(s.substr(0, end));
}

void appendUtf8(std::string& out, std::uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// Returns the length of the valid UTF-8 sequence at s[i], or 0 when invalid.
std::size_t utf8Length(std::string_view s, std::size_t i) {
    const auto b0 = static_cast<unsigned char>(s[i]);
    if (b0 < 0x80u) return 1;
    std::size_t len = 0;
    std::uint32_t cp = 0;
    if (b0 >= 0xC2u && b0 <= 0xDFu) { len = 2; cp = b0 & 0x1Fu; }
    else if (b0 >= 0xE0u && b0 <= 0xEFu) { len = 3; cp = b0 & 0x0Fu; }
    else if (b0 >= 0xF0u && b0 <= 0xF4u) { len = 4; cp = b0 & 0x07u; }
    else return 0;
    if (i + len > s.size()) return 0;
    for (std::size_t k = 1; k < len; ++k) {
        const auto b = static_cast<unsigned char>(s[i + k]);
        if ((b & 0xC0u) != 0x80u) return 0;
        cp = (cp << 6) | (b & 0x3Fu);
    }
    if (len == 3 && (cp < 0x800u || (cp >= 0xD800u && cp <= 0xDFFFu))) return 0;
    if (len == 4 && (cp < 0x10000u || cp > 0x10FFFFu)) return 0;
    return len;
}

bool isSeqMarker(const std::string& text) {
    return !text.empty() && text[0] == '-' && (text.size() == 1 || text[1] == ' ');
}

// Position where a trailing comment starts (text.size() if none). A quote only
// opens a string where a scalar can begin, so "it's # x" stays a plain scalar
// whose apostrophe is ordinary text.
std::size_t commentStart(std::string_view text) {
    char quote = 0;
    char prev = ' ';
    char prevNonSpace = 0;
    for (std::size_t k = 0; k < text.size(); ++k) {
        const char c = text[k];
        if (quote != 0) {
            if (quote == '"') {
                if (c == '\\') { ++k; prev = c; continue; }
                if (c == '"') quote = 0;
            } else if (c == '\'') {
                if (k + 1 < text.size() && text[k + 1] == '\'') ++k;
                else quote = 0;
            }
            prev = c;
            if (!isSpace(c)) prevNonSpace = c;
            continue;
        }
        if (c == '#' && (k == 0 || isSpace(prev))) {
            return k;
        }
        if ((c == '"' || c == '\'') &&
            (prevNonSpace == 0 || prevNonSpace == ':' || prevNonSpace == '-' ||
             prevNonSpace == '[' || prevNonSpace == '{' || prevNonSpace == ',')) {
            quote = c;
        }
        prev = c;
        if (!isSpace(c)) prevNonSpace = c;
    }
    return text.size();
}

class Parser {
public:
    bool run(std::string_view text, json& out, std::string& error) {
        if (!splitLines(text) || !parseDocument(out)) {
            error = error_;
            return false;
        }
        return true;
    }

private:
    struct KeyInfo {
        bool found = false;
        std::string key;
        std::size_t afterColon = 0;
        std::size_t keyStart = 0;
    };

    bool failAt(int line, int column, const std::string& message) {
        error_ = "YAML line " + std::to_string(line) + ":" + std::to_string(column) + ": " + message;
        return false;
    }
    bool fail(const Cursor& c, const std::string& message) {
        return failAt(c.line, c.column(), message);
    }
    bool bump(int line, int column) {
        if (++nodes_ > kMaxNodes) {
            return failAt(line, column, "document exceeds 2000000 nodes");
        }
        return true;
    }

    // ---- line splitting -------------------------------------------------

    bool splitLines(std::string_view text) {
        if (text.size() > kMaxBytes) {
            return failAt(1, 1, "document exceeds 1 MiB");
        }
        std::size_t pos = 0;
        if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEFu &&
            static_cast<unsigned char>(text[1]) == 0xBBu &&
            static_cast<unsigned char>(text[2]) == 0xBFu) {
            pos = 3;
        }
        int number = 0;
        bool sawMarker = false;
        while (pos <= text.size()) {
            std::size_t eol = text.find('\n', pos);
            if (eol == std::string_view::npos) eol = text.size();
            std::string_view raw = text.substr(pos, eol - pos);
            pos = eol + 1;
            ++number;
            if (!raw.empty() && raw.back() == '\r') raw.remove_suffix(1);

            for (std::size_t i = 0; i < raw.size();) {
                const std::size_t len = utf8Length(raw, i);
                if (len == 0) {
                    return failAt(number, static_cast<int>(i) + 1, "invalid UTF-8");
                }
                const auto b = static_cast<unsigned char>(raw[i]);
                if ((b < 0x20u && b != '\t') || b == 0x7Fu) {
                    return failAt(number, static_cast<int>(i) + 1, "control character not allowed");
                }
                i += len;
            }

            std::size_t indent = 0;
            while (indent < raw.size() && raw[indent] == ' ') ++indent;
            if (indent < raw.size() && raw[indent] == '\t') {
                return failAt(number, static_cast<int>(indent) + 1,
                              "tab in indentation (use spaces)");
            }
            std::string_view content = raw.substr(indent);
            content = content.substr(0, commentStart(content));
            const std::string trimmed = rtrim(content);
            if (trimmed.empty()) continue;

            if (indent == 0 && (trimmed == "---" || trimmed.rfind("--- ", 0) == 0)) {
                if (lines_.empty() && !sawMarker) {
                    if (trimmed != "---") {
                        return failAt(number, 5, "content after '---' is not supported");
                    }
                    sawMarker = true;
                    continue;
                }
                return failAt(number, 1, "multiple documents are not supported");
            }
            if (indent == 0 && (trimmed == "..." || trimmed.rfind("... ", 0) == 0)) {
                return failAt(number, 1, "document end marker '...' is not supported");
            }
            lines_.push_back(Line{static_cast<int>(indent), number, trimmed});
        }
        if (lines_.empty()) {
            return failAt(1, 1, "document is empty");
        }
        return true;
    }

    // ---- scalars --------------------------------------------------------

    bool parseQuoted(Cursor& c, std::string& out) {
        const char quote = c.s[c.p];
        const int openCol = c.column();
        ++c.p;
        out.clear();
        while (c.p < c.s.size()) {
            const char ch = c.s[c.p];
            if (quote == '\'') {
                if (ch == '\'') {
                    if (c.p + 1 < c.s.size() && c.s[c.p + 1] == '\'') {
                        out.push_back('\'');
                        c.p += 2;
                        continue;
                    }
                    ++c.p;
                    return true;
                }
                out.push_back(ch);
                ++c.p;
                continue;
            }
            if (ch == '"') {
                ++c.p;
                return true;
            }
            if (ch != '\\') {
                out.push_back(ch);
                ++c.p;
                continue;
            }
            if (c.p + 1 >= c.s.size()) break;
            const char esc = c.s[c.p + 1];
            switch (esc) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'n': out.push_back('\n'); break;
            case 't': out.push_back('\t'); break;
            case 'r': out.push_back('\r'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case '0': out.push_back('\0'); break;
            case 'u': {
                std::uint32_t cp = 0;
                if (!readHex4(c, c.p + 2, cp)) return false;
                std::size_t consumed = 6;
                if (cp >= 0xD800u && cp <= 0xDBFFu) {
                    std::uint32_t low = 0;
                    if (c.p + 7 < c.s.size() && c.s[c.p + 6] == '\\' && c.s[c.p + 7] == 'u' &&
                        readHex4(c, c.p + 8, low) && low >= 0xDC00u && low <= 0xDFFFu) {
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (low - 0xDC00u);
                        consumed = 12;
                    } else {
                        error_.clear();
                        return fail(c, "unpaired surrogate in \\u escape");
                    }
                } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                    return fail(c, "unpaired surrogate in \\u escape");
                }
                appendUtf8(out, cp);
                c.p += consumed;
                continue;
            }
            default:
                c.p += 1;
                return fail(c, std::string("unsupported escape '\\") + esc + "'");
            }
            c.p += 2;
        }
        return failAt(c.line, openCol, quote == '"' ? "unterminated double-quoted string"
                                                      : "unterminated single-quoted string");
    }

    bool readHex4(Cursor& c, std::size_t at, std::uint32_t& value) {
        if (at + 4 > c.s.size()) {
            Cursor where{c.s, at, c.line, c.indent};
            return fail(where, "incomplete \\u escape");
        }
        value = 0;
        for (std::size_t k = 0; k < 4; ++k) {
            const char h = c.s[at + k];
            std::uint32_t digit = 0;
            if (h >= '0' && h <= '9') digit = static_cast<std::uint32_t>(h - '0');
            else if (h >= 'a' && h <= 'f') digit = static_cast<std::uint32_t>(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') digit = static_cast<std::uint32_t>(h - 'A' + 10);
            else {
                Cursor where{c.s, at + k, c.line, c.indent};
                return fail(where, "invalid \\u escape");
            }
            value = (value << 4) | digit;
        }
        return true;
    }

    // Plain scalar -> typed value. Numbers follow a JSON-like grammar (no
    // leading zeros); anything else that is not true/false/null is a string.
    bool resolvePlain(const std::string& s, const Cursor& where, json& out) {
        if (s.empty() || s == "~" || s == "null" || s == "Null" || s == "NULL") {
            out = nullptr;
            return true;
        }
        if (s == "true" || s == "True" || s == "TRUE") { out = true; return true; }
        if (s == "false" || s == "False" || s == "FALSE") { out = false; return true; }

        std::size_t i = 0;
        const bool negative = s[0] == '-';
        if (s[0] == '-' || s[0] == '+') ++i;
        const std::size_t intStart = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        const std::size_t intDigits = i - intStart;
        bool isFloat = false;
        std::size_t fracDigits = 0;
        if (i < s.size() && s[i] == '.') {
            isFloat = true;
            ++i;
            const std::size_t f = i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            fracDigits = i - f;
        }
        bool valid = (intDigits + fracDigits) > 0;
        if (valid && intDigits > 1 && s[intStart] == '0') valid = false;  // leading zero
        if (valid && i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            isFloat = true;
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            const std::size_t e = i;
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
            if (i == e) valid = false;
        }
        if (!valid || i != s.size()) {
            out = s;
            return true;
        }

        const char* first = s.data() + ((s[0] == '+') ? 1 : 0);
        const char* last = s.data() + s.size();
        if (!isFloat) {
            if (negative) {
                std::int64_t v = 0;
                const auto r = std::from_chars(first, last, v);
                if (r.ec == std::errc() && r.ptr == last) { out = v; return true; }
            } else {
                std::uint64_t v = 0;
                const auto r = std::from_chars(first, last, v);
                if (r.ec == std::errc() && r.ptr == last) {
                    if (v <= static_cast<std::uint64_t>(INT64_MAX)) out = static_cast<std::int64_t>(v);
                    else out = v;
                    return true;
                }
            }
        }
        double d = 0.0;
#ifdef __ANDROID__
        // The Android NDK only provides the integer overloads of from_chars.
        std::istringstream input(s);
        input.imbue(std::locale::classic());
        input >> d;
        const auto firstNonzero = s.find_first_of("123456789");
        const auto exponent = s.find_first_of("eE");
        const bool underflow = d == 0.0 && firstNonzero < exponent;
        if (input.fail() || !input.eof() || underflow || !std::isfinite(d)) {
#else
        const auto r = std::from_chars(first, last, d, std::chars_format::general);
        if (r.ec != std::errc() || r.ptr != last || !std::isfinite(d)) {
#endif
            return fail(where, "number out of range: " + s);
        }
        out = d;
        return true;
    }

    // Rejects the indicators this subset does not support at the start of a scalar.
    bool checkIndicator(const Cursor& c) {
        const char ch = c.s[c.p];
        const char* what = nullptr;
        switch (ch) {
        case '&': what = "anchors (&) are not supported"; break;
        case '*': what = "aliases (*) are not supported"; break;
        case '!': what = "tags (!) are not supported"; break;
        case '|':
        case '>': what = "block scalars (| >) are not supported"; break;
        case '%': what = "directives (%) are not supported"; break;
        case '@':
        case '`': what = "reserved indicator"; break;
        case '?':
            if (c.p + 1 >= c.s.size() || c.s[c.p + 1] == ' ') {
                what = "complex keys (?) are not supported";
            }
            break;
        default: break;
        }
        return what == nullptr ? true : fail(c, what);
    }

    static void skipSpaces(Cursor& c) {
        while (c.p < c.s.size() && isSpace(c.s[c.p])) ++c.p;
    }

    bool parseValue(Cursor& c, int depth, bool inFlow, json& out) {
        if (depth > kMaxDepth) {
            return fail(c, "nesting deeper than 32 levels");
        }
        if (!bump(c.line, c.column())) return false;
        if (c.p >= c.s.size()) {
            out = nullptr;
            return true;
        }
        const char ch = c.s[c.p];
        if (ch == '[') return parseFlowSeq(c, depth, out);
        if (ch == '{') return parseFlowMap(c, depth, out);
        if (ch == '"' || ch == '\'') {
            std::string value;
            if (!parseQuoted(c, value)) return false;
            out = std::move(value);
            return true;
        }
        if (!checkIndicator(c)) return false;
        if (ch == '-' && (c.p + 1 >= c.s.size() || c.s[c.p + 1] == ' ')) {
            return fail(c, "sequence entry is not allowed here");
        }
        // Plain scalar.
        const std::size_t start = c.p;
        std::size_t end = start;
        for (; end < c.s.size(); ++end) {
            const char x = c.s[end];
            if (inFlow && (x == ',' || x == ']' || x == '}')) break;
            if (inFlow && (x == '[' || x == '{') && end > start) {
                Cursor where{c.s, end, c.line, c.indent};
                return fail(where, "unexpected flow indicator inside plain scalar");
            }
            if (x == ':' && (end + 1 >= c.s.size() || c.s[end + 1] == ' ' ||
                             (inFlow && (c.s[end + 1] == ',' || c.s[end + 1] == '}' ||
                                         c.s[end + 1] == ']')))) {
                Cursor where{c.s, end, c.line, c.indent};
                return fail(where, "mapping values are not allowed here");
            }
        }
        std::string text = rtrim(std::string_view(c.s).substr(start, end - start));
        if (inFlow && text.empty()) {
            return fail(c, "empty flow element");
        }
        Cursor where{c.s, start, c.line, c.indent};
        c.p = end;
        return resolvePlain(text, where, out);
    }

    bool parseFlowSeq(Cursor& c, int depth, json& out) {
        const int openCol = c.column();
        ++c.p;
        out = json::array();
        while (true) {
            skipSpaces(c);
            if (c.p >= c.s.size()) {
                return failAt(c.line, openCol, "unterminated flow sequence (flow collections must fit on one line)");
            }
            if (c.s[c.p] == ']') { ++c.p; return true; }
            json item;
            if (!parseValue(c, depth + 1, true, item)) return false;
            out.push_back(std::move(item));
            skipSpaces(c);
            if (c.p >= c.s.size()) {
                return failAt(c.line, openCol, "unterminated flow sequence (flow collections must fit on one line)");
            }
            if (c.s[c.p] == ',') { ++c.p; continue; }
            if (c.s[c.p] == ']') { ++c.p; return true; }
            return fail(c, "expected ',' or ']'");
        }
    }

    bool parseFlowMap(Cursor& c, int depth, json& out) {
        const int openCol = c.column();
        ++c.p;
        out = json::object();
        while (true) {
            skipSpaces(c);
            if (c.p >= c.s.size()) {
                return failAt(c.line, openCol, "unterminated flow mapping (flow collections must fit on one line)");
            }
            if (c.s[c.p] == '}') { ++c.p; return true; }

            const int keyCol = c.column();
            std::string key;
            const char ch = c.s[c.p];
            if (ch == '"' || ch == '\'') {
                if (!parseQuoted(c, key)) return false;
                skipSpaces(c);
                if (c.p >= c.s.size() || c.s[c.p] != ':') {
                    return fail(c, "expected ':' after key");
                }
            } else {
                if (ch == '[' || ch == '{') return fail(c, "collections cannot be keys");
                if (ch == ',' ) return fail(c, "empty flow element");
                if (!checkIndicator(c)) return false;
                const std::size_t start = c.p;
                std::size_t end = start;
                while (end < c.s.size() && c.s[end] != ',' && c.s[end] != '}' && c.s[end] != ']' &&
                       !(c.s[end] == ':' && (end + 1 >= c.s.size() || c.s[end + 1] == ' ' ||
                                              c.s[end + 1] == ',' || c.s[end + 1] == '}'))) {
                    ++end;
                }
                key = rtrim(std::string_view(c.s).substr(start, end - start));
                c.p = end;
                if (c.p >= c.s.size() || c.s[c.p] != ':') {
                    return fail(c, "flow mapping entry needs 'key: value'");
                }
                if (key.empty()) return failAt(c.line, keyCol, "empty key");
            }
            ++c.p;  // ':'
            if (out.contains(key)) {
                return failAt(c.line, keyCol, "duplicate key '" + key + "'");
            }
            skipSpaces(c);
            json value;
            if (c.p < c.s.size() && (c.s[c.p] == ',' || c.s[c.p] == '}')) {
                value = nullptr;
                if (!bump(c.line, c.column())) return false;
            } else if (!parseValue(c, depth + 1, true, value)) {
                return false;
            }
            out[key] = std::move(value);
            skipSpaces(c);
            if (c.p >= c.s.size()) {
                return failAt(c.line, openCol, "unterminated flow mapping (flow collections must fit on one line)");
            }
            if (c.s[c.p] == ',') { ++c.p; continue; }
            if (c.s[c.p] == '}') { ++c.p; return true; }
            return fail(c, "expected ',' or '}'");
        }
    }

    // ---- block structure -----------------------------------------------

    bool scanKey(const std::string& text, int number, int indent, KeyInfo& info) {
        info = KeyInfo{};
        Cursor c{text, 0, number, indent};
        const char c0 = text[0];
        if (c0 == '[' || c0 == '{') return true;
        if (c0 == '"' || c0 == '\'') {
            std::string key;
            if (!parseQuoted(c, key)) return false;
            skipSpaces(c);
            if (c.p < text.size() && text[c.p] == ':' &&
                (c.p + 1 == text.size() || text[c.p + 1] == ' ')) {
                info.found = true;
                info.key = std::move(key);
                info.afterColon = c.p + 1;
            }
            return true;
        }
        if (!checkIndicator(c)) return false;
        for (std::size_t k = 0; k < text.size(); ++k) {
            if (text[k] == ':' && (k + 1 == text.size() || text[k + 1] == ' ')) {
                if (k == 0) {
                    return fail(c, "empty mapping key");
                }
                info.found = true;
                info.key = rtrim(std::string_view(text).substr(0, k));
                info.afterColon = k + 1;
                return true;
            }
        }
        return true;
    }

    bool parseInline(const Line& ln, std::size_t offset, int depth, json& out) {
        Cursor c{ln.text, offset, ln.number, ln.indent};
        skipSpaces(c);
        if (!parseValue(c, depth, false, out)) return false;
        skipSpaces(c);
        if (c.p != ln.text.size()) {
            return fail(c, "unexpected text after value");
        }
        return true;
    }

    bool parseBlock(int depth, json& out) {
        if (depth > kMaxDepth) {
            const Line& ln = lines_[at_];
            return failAt(ln.number, ln.indent + 1, "nesting deeper than 32 levels");
        }
        const Line& ln = lines_[at_];
        if (isSeqMarker(ln.text)) return parseSequence(depth, out);
        KeyInfo info;
        if (!scanKey(ln.text, ln.number, ln.indent, info)) return false;
        if (info.found) return parseMapping(depth, out);
        const std::size_t idx = at_++;
        return parseInline(lines_[idx], 0, depth, out);
    }

    // Value of "key:" or "-" with nothing after it on the line.
    bool parseNested(int parentIndent, bool allowSameIndentSeq, int depth, json& out) {
        if (at_ < lines_.size()) {
            const Line& next = lines_[at_];
            if (next.indent > parentIndent ||
                (allowSameIndentSeq && next.indent == parentIndent && isSeqMarker(next.text))) {
                return parseBlock(depth + 1, out);
            }
        }
        out = nullptr;
        return true;
    }

    bool parseMapping(int depth, json& out) {
        const int indent = lines_[at_].indent;
        out = json::object();
        while (at_ < lines_.size()) {
            const Line& ln = lines_[at_];
            if (ln.indent < indent) break;
            if (ln.indent > indent) {
                return failAt(ln.number, ln.indent + 1, "unexpected indentation");
            }
            if (isSeqMarker(ln.text)) {
                return failAt(ln.number, ln.indent + 1, "sequence entry where a mapping key was expected");
            }
            KeyInfo info;
            if (!scanKey(ln.text, ln.number, ln.indent, info)) return false;
            if (!info.found) {
                return failAt(ln.number, ln.indent + 1, "expected 'key: value'");
            }
            if (out.contains(info.key)) {
                return failAt(ln.number, ln.indent + 1, "duplicate key '" + info.key + "'");
            }
            if (!bump(ln.number, ln.indent + 1)) return false;
            std::size_t vs = info.afterColon;
            while (vs < ln.text.size() && isSpace(ln.text[vs])) ++vs;
            json value;
            const std::size_t idx = at_++;
            if (vs >= lines_[idx].text.size()) {
                if (!parseNested(indent, true, depth, value)) return false;
            } else if (!parseInline(lines_[idx], vs, depth + 1, value)) {
                return false;
            }
            out[info.key] = std::move(value);
        }
        return true;
    }

    bool parseSequence(int depth, json& out) {
        const int indent = lines_[at_].indent;
        out = json::array();
        while (at_ < lines_.size()) {
            Line& ln = lines_[at_];
            if (ln.indent < indent) break;
            if (ln.indent > indent) {
                return failAt(ln.number, ln.indent + 1, "unexpected indentation");
            }
            if (!isSeqMarker(ln.text)) break;
            if (!bump(ln.number, ln.indent + 1)) return false;
            std::size_t k = 1;
            while (k < ln.text.size() && ln.text[k] == ' ') ++k;
            json value;
            if (k >= ln.text.size()) {
                ++at_;
                if (!parseNested(indent, false, depth, value)) return false;
            } else {
                const std::string rest = ln.text.substr(k);
                KeyInfo info;
                if (!scanKey(rest, ln.number, ln.indent + static_cast<int>(k), info)) return false;
                if (isSeqMarker(rest) || info.found) {
                    // "- key: v" / "- - x": re-read the rest as a block that
                    // starts at its own column; following lines at that column
                    // continue the same mapping or sequence.
                    ln.indent += static_cast<int>(k);
                    ln.text = rest;
                    if (!parseBlock(depth + 1, value)) return false;
                } else {
                    const std::size_t idx = at_++;
                    if (!parseInline(lines_[idx], k, depth + 1, value)) return false;
                }
            }
            out.push_back(std::move(value));
        }
        return true;
    }

    bool parseDocument(json& out) {
        json result;
        if (!parseBlock(0, result)) return false;
        if (at_ < lines_.size()) {
            const Line& ln = lines_[at_];
            return failAt(ln.number, ln.indent + 1, "unexpected content or indentation");
        }
        out = std::move(result);
        return true;
    }

    std::vector<Line> lines_;
    std::size_t at_ = 0;
    std::size_t nodes_ = 0;
    std::string error_;
};

} // namespace

bool parseYamlSubset(std::string_view text, json& out, std::string& error) {
    Parser parser;
    return parser.run(text, out, error);
}

} // namespace Blueprint
