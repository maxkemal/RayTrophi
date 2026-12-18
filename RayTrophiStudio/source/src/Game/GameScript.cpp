#include "Game/GameScript.h"

#include "Game/GameBlackboard.h"
#include "Game/GameNpc.h"
#include "Game/HudCanvas.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>

namespace Game {
namespace {

constexpr int kMaxOpsPerCall = 4096;
constexpr int kMaxCallDepth = 16;
constexpr size_t kMaxLogLines = 64;

enum class TokKind {
    Eof, Ident, Number, String,
    LParen, RParen, Comma,
    Plus, Minus, Star, Slash, Concat,
    Assign, Eq, Neq, Lt, Le, Gt, Ge,
    KwLocal, KwIf, KwThen, KwElseIf, KwElse, KwEnd,
    KwWhile, KwDo, KwFunction, KwReturn,
    KwTrue, KwFalse, KwNil, KwAnd, KwOr, KwNot
};

struct Token {
    TokKind kind = TokKind::Eof;
    std::string text;
    double num = 0.0;
    int line = 1;
};

bool tokenize(const std::string& src, std::vector<Token>& out, std::string& error) {
    out.clear();
    size_t i = 0;
    int line = 1;
    const size_t n = src.size();
    while (i < n) {
        const char c = src[i];
        if (c == '\n') {
            ++line;
            ++i;
            continue;
        }
        if (std::isspace(static_cast<unsigned char>(c))) {
            ++i;
            continue;
        }
        if (c == '-' && i + 1 < n && src[i + 1] == '-') {
            while (i < n && src[i] != '\n') ++i;
            continue;
        }
        if (c == '"' || c == '\'') {
            const char q = c;
            ++i;
            std::string s;
            bool closed = false;
            while (i < n) {
                if (src[i] == '\\' && i + 1 < n) {
                    const char esc = src[i + 1];
                    if (esc == 'n') s.push_back('\n');
                    else if (esc == 't') s.push_back('\t');
                    else s.push_back(esc);
                    i += 2;
                } else if (src[i] == q) {
                    ++i;
                    closed = true;
                    break;
                } else {
                    if (src[i] == '\n') ++line;
                    s.push_back(src[i++]);
                }
            }
            if (!closed) {
                error = "unterminated string at line " + std::to_string(line);
                return false;
            }
            out.push_back(Token{TokKind::String, std::move(s), 0.0, line});
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c))) {
            // Locale-independent decimal number scanner (always uses '.' regardless of OS locale).
            const size_t start = i;
            double val = 0.0;
            while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) {
                val = val * 10.0 + static_cast<double>(src[i] - '0');
                ++i;
            }
            if (i < n && src[i] == '.' && i + 1 < n && std::isdigit(static_cast<unsigned char>(src[i + 1]))) {
                ++i;
                double frac = 0.1;
                while (i < n && std::isdigit(static_cast<unsigned char>(src[i]))) {
                    val += static_cast<double>(src[i] - '0') * frac;
                    frac *= 0.1;
                    ++i;
                }
            }
            out.push_back(Token{TokKind::Number, src.substr(start, i - start), val, line});
            continue;
        }
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            size_t start = i;
            while (i < n && (std::isalnum(static_cast<unsigned char>(src[i])) || src[i] == '_')) {
                ++i;
            }
            const std::string w = src.substr(start, i - start);
            TokKind k = TokKind::Ident;
            if (w == "local") k = TokKind::KwLocal;
            else if (w == "if") k = TokKind::KwIf;
            else if (w == "then") k = TokKind::KwThen;
            else if (w == "elseif") k = TokKind::KwElseIf;
            else if (w == "else") k = TokKind::KwElse;
            else if (w == "end") k = TokKind::KwEnd;
            else if (w == "while") k = TokKind::KwWhile;
            else if (w == "do") k = TokKind::KwDo;
            else if (w == "function") k = TokKind::KwFunction;
            else if (w == "return") k = TokKind::KwReturn;
            else if (w == "true") k = TokKind::KwTrue;
            else if (w == "false") k = TokKind::KwFalse;
            else if (w == "nil") k = TokKind::KwNil;
            else if (w == "and") k = TokKind::KwAnd;
            else if (w == "or") k = TokKind::KwOr;
            else if (w == "not") k = TokKind::KwNot;
            out.push_back(Token{k, w, 0.0, line});
            continue;
        }
        if (c == '.' && i + 1 < n && src[i + 1] == '.') {
            out.push_back(Token{TokKind::Concat, "..", 0.0, line});
            i += 2;
            continue;
        }
        if (c == '=' && i + 1 < n && src[i + 1] == '=') {
            out.push_back(Token{TokKind::Eq, "==", 0.0, line});
            i += 2;
            continue;
        }
        if ((c == '~' || c == '!') && i + 1 < n && src[i + 1] == '=') {
            out.push_back(Token{TokKind::Neq, "~=", 0.0, line});
            i += 2;
            continue;
        }
        if (c == '<' && i + 1 < n && src[i + 1] == '=') {
            out.push_back(Token{TokKind::Le, "<=", 0.0, line});
            i += 2;
            continue;
        }
        if (c == '>' && i + 1 < n && src[i + 1] == '=') {
            out.push_back(Token{TokKind::Ge, ">=", 0.0, line});
            i += 2;
            continue;
        }
        TokKind single = TokKind::Eof;
        switch (c) {
            case '(': single = TokKind::LParen; break;
            case ')': single = TokKind::RParen; break;
            case ',': single = TokKind::Comma; break;
            case '+': single = TokKind::Plus; break;
            case '-': single = TokKind::Minus; break;
            case '*': single = TokKind::Star; break;
            case '/': single = TokKind::Slash; break;
            case '=': single = TokKind::Assign; break;
            case '<': single = TokKind::Lt; break;
            case '>': single = TokKind::Gt; break;
            default:
                error = std::string("unexpected character '") + c + "' at line " + std::to_string(line);
                return false;
        }
        out.push_back(Token{single, std::string(1, c), 0.0, line});
        ++i;
    }
    out.push_back(Token{TokKind::Eof, "", 0.0, line});
    return true;
}

struct Expr {
    enum class Kind { Literal, Var, Unary, Binary, Call };
    Kind kind = Kind::Literal;
    ScriptValue lit;
    std::string name;
    TokKind op = TokKind::Eof;
    std::shared_ptr<Expr> left;
    std::shared_ptr<Expr> right;
    std::vector<std::shared_ptr<Expr>> args;
};

struct Stmt {
    enum class Kind { Assign, Local, ExprStmt, If, While, FuncDef, Return };
    Kind kind = Kind::ExprStmt;
    std::string name;
    std::shared_ptr<Expr> expr;
    std::vector<std::string> params;
    std::vector<std::shared_ptr<Stmt>> body;
    std::vector<std::pair<std::shared_ptr<Expr>, std::vector<std::shared_ptr<Stmt>>>> branches;
    std::vector<std::shared_ptr<Stmt>> else_body;
};

class Parser {
public:
    explicit Parser(const std::vector<Token>& toks) : toks_(toks) {}

    bool parseProgram(std::vector<std::shared_ptr<Stmt>>& out, std::string& error) {
        while (!check(TokKind::Eof)) {
            auto st = parseStmt(error);
            if (!st) return false;
            out.push_back(std::move(st));
        }
        return true;
    }

private:
    const Token& peek() const { return toks_[pos_]; }
    bool check(TokKind k) const { return peek().kind == k; }
    bool match(TokKind k) {
        if (check(k)) {
            ++pos_;
            return true;
        }
        return false;
    }
    bool expect(TokKind k, const char* msg, std::string& error) {
        if (match(k)) return true;
        error = std::string(msg) + " at line " + std::to_string(peek().line);
        return false;
    }

    std::shared_ptr<Stmt> parseStmt(std::string& error) {
        if (match(TokKind::KwLocal)) {
            if (!check(TokKind::Ident)) {
                error = "expected identifier after local at line " + std::to_string(peek().line);
                return nullptr;
            }
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Local;
            st->name = toks_[pos_++].text;
            if (match(TokKind::Assign)) {
                st->expr = parseExpr(error);
                if (!st->expr) return nullptr;
            }
            return st;
        }
        if (match(TokKind::KwIf)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::If;
            auto cond = parseExpr(error);
            if (!cond || !expect(TokKind::KwThen, "expected 'then'", error)) return nullptr;
            std::vector<std::shared_ptr<Stmt>> body;
            while (!check(TokKind::KwElseIf) && !check(TokKind::KwElse) &&
                   !check(TokKind::KwEnd) && !check(TokKind::Eof)) {
                auto sub = parseStmt(error);
                if (!sub) return nullptr;
                body.push_back(std::move(sub));
            }
            st->branches.emplace_back(std::move(cond), std::move(body));
            while (match(TokKind::KwElseIf)) {
                auto ec = parseExpr(error);
                if (!ec || !expect(TokKind::KwThen, "expected 'then'", error)) return nullptr;
                std::vector<std::shared_ptr<Stmt>> eb;
                while (!check(TokKind::KwElseIf) && !check(TokKind::KwElse) &&
                       !check(TokKind::KwEnd) && !check(TokKind::Eof)) {
                    auto sub = parseStmt(error);
                    if (!sub) return nullptr;
                    eb.push_back(std::move(sub));
                }
                st->branches.emplace_back(std::move(ec), std::move(eb));
            }
            if (match(TokKind::KwElse)) {
                while (!check(TokKind::KwEnd) && !check(TokKind::Eof)) {
                    auto sub = parseStmt(error);
                    if (!sub) return nullptr;
                    st->else_body.push_back(std::move(sub));
                }
            }
            if (!expect(TokKind::KwEnd, "expected 'end' for if", error)) return nullptr;
            return st;
        }
        if (match(TokKind::KwWhile)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::While;
            st->expr = parseExpr(error);
            if (!st->expr || !expect(TokKind::KwDo, "expected 'do'", error)) return nullptr;
            while (!check(TokKind::KwEnd) && !check(TokKind::Eof)) {
                auto sub = parseStmt(error);
                if (!sub) return nullptr;
                st->body.push_back(std::move(sub));
            }
            if (!expect(TokKind::KwEnd, "expected 'end' for while", error)) return nullptr;
            return st;
        }
        if (match(TokKind::KwFunction)) {
            if (!check(TokKind::Ident)) {
                error = "expected function name at line " + std::to_string(peek().line);
                return nullptr;
            }
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::FuncDef;
            st->name = toks_[pos_++].text;
            if (!expect(TokKind::LParen, "expected '('", error)) return nullptr;
            if (!check(TokKind::RParen)) {
                do {
                    if (!check(TokKind::Ident)) {
                        error = "expected parameter name at line " + std::to_string(peek().line);
                        return nullptr;
                    }
                    st->params.push_back(toks_[pos_++].text);
                } while (match(TokKind::Comma));
            }
            if (!expect(TokKind::RParen, "expected ')'", error)) return nullptr;
            while (!check(TokKind::KwEnd) && !check(TokKind::Eof)) {
                auto sub = parseStmt(error);
                if (!sub) return nullptr;
                st->body.push_back(std::move(sub));
            }
            if (!expect(TokKind::KwEnd, "expected 'end' for function", error)) return nullptr;
            return st;
        }
        if (match(TokKind::KwReturn)) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Return;
            if (!check(TokKind::KwEnd) && !check(TokKind::KwElse) &&
                !check(TokKind::KwElseIf) && !check(TokKind::Eof)) {
                st->expr = parseExpr(error);
                if (!st->expr) return nullptr;
            }
            return st;
        }
        if (check(TokKind::Ident) && pos_ + 1 < toks_.size() && toks_[pos_ + 1].kind == TokKind::Assign) {
            auto st = std::make_shared<Stmt>();
            st->kind = Stmt::Kind::Assign;
            st->name = toks_[pos_++].text;
            ++pos_; // '='
            st->expr = parseExpr(error);
            if (!st->expr) return nullptr;
            return st;
        }
        auto ex = parseExpr(error);
        if (!ex) return nullptr;
        auto st = std::make_shared<Stmt>();
        st->kind = Stmt::Kind::ExprStmt;
        st->expr = std::move(ex);
        return st;
    }

    std::shared_ptr<Expr> parseExpr(std::string& error) { return parseOr(error); }

    std::shared_ptr<Expr> parseOr(std::string& error) {
        auto lhs = parseAnd(error);
        while (lhs && match(TokKind::KwOr)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = TokKind::KwOr;
            node->left = std::move(lhs);
            node->right = parseAnd(error);
            if (!node->right) return nullptr;
            lhs = std::move(node);
        }
        return lhs;
    }

    std::shared_ptr<Expr> parseAnd(std::string& error) {
        auto lhs = parseCmp(error);
        while (lhs && match(TokKind::KwAnd)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = TokKind::KwAnd;
            node->left = std::move(lhs);
            node->right = parseCmp(error);
            if (!node->right) return nullptr;
            lhs = std::move(node);
        }
        return lhs;
    }

    std::shared_ptr<Expr> parseCmp(std::string& error) {
        auto lhs = parseConcat(error);
        while (lhs && (check(TokKind::Eq) || check(TokKind::Neq) || check(TokKind::Lt) ||
                       check(TokKind::Le) || check(TokKind::Gt) || check(TokKind::Ge))) {
            const TokKind op = toks_[pos_++].kind;
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = op;
            node->left = std::move(lhs);
            node->right = parseConcat(error);
            if (!node->right) return nullptr;
            lhs = std::move(node);
        }
        return lhs;
    }

    std::shared_ptr<Expr> parseConcat(std::string& error) {
        auto lhs = parseAdd(error);
        while (lhs && match(TokKind::Concat)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = TokKind::Concat;
            node->left = std::move(lhs);
            node->right = parseAdd(error);
            if (!node->right) return nullptr;
            lhs = std::move(node);
        }
        return lhs;
    }

    std::shared_ptr<Expr> parseAdd(std::string& error) {
        auto lhs = parseMul(error);
        while (lhs && (check(TokKind::Plus) || check(TokKind::Minus))) {
            const TokKind op = toks_[pos_++].kind;
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = op;
            node->left = std::move(lhs);
            node->right = parseMul(error);
            if (!node->right) return nullptr;
            lhs = std::move(node);
        }
        return lhs;
    }

    std::shared_ptr<Expr> parseMul(std::string& error) {
        auto lhs = parseUnary(error);
        while (lhs && (check(TokKind::Star) || check(TokKind::Slash))) {
            const TokKind op = toks_[pos_++].kind;
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Binary;
            node->op = op;
            node->left = std::move(lhs);
            node->right = parseUnary(error);
            if (!node->right) return nullptr;
            lhs = std::move(node);
        }
        return lhs;
    }

    std::shared_ptr<Expr> parseUnary(std::string& error) {
        if (check(TokKind::Minus) || check(TokKind::KwNot)) {
            const TokKind op = toks_[pos_++].kind;
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Unary;
            node->op = op;
            node->left = parseUnary(error);
            if (!node->left) return nullptr;
            return node;
        }
        return parsePrimary(error);
    }

    std::shared_ptr<Expr> parsePrimary(std::string& error) {
        if (match(TokKind::Number)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Literal;
            node->lit = ScriptValue::number(toks_[pos_ - 1].num);
            return node;
        }
        if (match(TokKind::String)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Literal;
            node->lit = ScriptValue::string(toks_[pos_ - 1].text);
            return node;
        }
        if (match(TokKind::KwTrue)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Literal;
            node->lit = ScriptValue::boolean(true);
            return node;
        }
        if (match(TokKind::KwFalse)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Literal;
            node->lit = ScriptValue::boolean(false);
            return node;
        }
        if (match(TokKind::KwNil)) {
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Literal;
            node->lit = ScriptValue::nil();
            return node;
        }
        if (match(TokKind::LParen)) {
            auto inner = parseExpr(error);
            if (!inner || !expect(TokKind::RParen, "expected ')'", error)) return nullptr;
            return inner;
        }
        if (match(TokKind::Ident)) {
            const std::string name = toks_[pos_ - 1].text;
            if (match(TokKind::LParen)) {
                auto node = std::make_shared<Expr>();
                node->kind = Expr::Kind::Call;
                node->name = name;
                if (!check(TokKind::RParen)) {
                    do {
                        auto arg = parseExpr(error);
                        if (!arg) return nullptr;
                        node->args.push_back(std::move(arg));
                    } while (match(TokKind::Comma));
                }
                if (!expect(TokKind::RParen, "expected ')'", error)) return nullptr;
                return node;
            }
            auto node = std::make_shared<Expr>();
            node->kind = Expr::Kind::Var;
            node->name = name;
            return node;
        }
        error = "unexpected token '" + peek().text + "' at line " + std::to_string(peek().line);
        return nullptr;
    }

    const std::vector<Token>& toks_;
    size_t pos_ = 0;
};

} // namespace

std::string ScriptValue::toString() const {
    if (kind == Kind::Nil) return "nil";
    if (kind == Kind::Bool) return bool_val ? "true" : "false";
    if (kind == Kind::String) return str_val;
    char buf[64];
    if (std::fabs(num_val - std::round(num_val)) < 1e-6) {
        std::snprintf(buf, sizeof(buf), "%.0f", num_val);
    } else {
        std::snprintf(buf, sizeof(buf), "%.3f", num_val);
    }
    return buf;
}

double ScriptValue::toNumber() const {
    if (kind == Kind::Number) return num_val;
    if (kind == Kind::Bool) return bool_val ? 1.0 : 0.0;
    if (kind == Kind::String) return std::strtod(str_val.c_str(), nullptr);
    return 0.0;
}

nlohmann::json ScriptValue::toJson() const {
    if (kind == Kind::Nil) return nullptr;
    if (kind == Kind::Bool) return bool_val;
    if (kind == Kind::Number) return num_val;
    return str_val;
}

ScriptValue ScriptValue::fromJson(const nlohmann::json& j) {
    if (j.is_boolean()) return boolean(j.get<bool>());
    if (j.is_number()) return number(j.get<double>());
    if (j.is_string()) return string(j.get<std::string>());
    return nil();
}

struct ScriptRuntime::Impl {
    std::unordered_map<std::string, ScriptValue> globals;
    std::unordered_map<std::string, std::shared_ptr<Stmt>> funcs;

    struct ExecCtx {
        int ops = 0;
        int depth = 0;
        double time_s = 0.0;
        bool initializing = false;
        std::vector<Event>* emitted = nullptr;
        std::deque<std::string>* log = nullptr;
        std::string error;
    };

    void pushLog(ExecCtx& ctx, const std::string& msg) {
        if (!ctx.log) return;
        ctx.log->push_back(msg);
        while (ctx.log->size() > kMaxLogLines) {
            ctx.log->pop_front();
        }
    }

    ScriptValue evalExpr(const std::shared_ptr<Expr>& e,
                         std::unordered_map<std::string, ScriptValue>& locals,
                         ExecCtx& ctx) {
        if (!e || !ctx.error.empty()) return ScriptValue::nil();
        if (++ctx.ops > kMaxOpsPerCall) {
            ctx.error = "script_instruction_budget_exceeded";
            return ScriptValue::nil();
        }
        switch (e->kind) {
            case Expr::Kind::Literal:
                return e->lit;
            case Expr::Kind::Var: {
                auto it = locals.find(e->name);
                if (it != locals.end()) return it->second;
                auto git = globals.find(e->name);
                if (git != globals.end()) return git->second;
                return ScriptValue::nil();
            }
            case Expr::Kind::Unary: {
                const ScriptValue v = evalExpr(e->left, locals, ctx);
                if (e->op == TokKind::Minus) return ScriptValue::number(-v.toNumber());
                return ScriptValue::boolean(!v.truthy());
            }
            case Expr::Kind::Binary: {
                if (e->op == TokKind::KwAnd) {
                    const ScriptValue l = evalExpr(e->left, locals, ctx);
                    return l.truthy() ? evalExpr(e->right, locals, ctx) : l;
                }
                if (e->op == TokKind::KwOr) {
                    const ScriptValue l = evalExpr(e->left, locals, ctx);
                    return l.truthy() ? l : evalExpr(e->right, locals, ctx);
                }
                const ScriptValue l = evalExpr(e->left, locals, ctx);
                const ScriptValue r = evalExpr(e->right, locals, ctx);
                switch (e->op) {
                    case TokKind::Plus: return ScriptValue::number(l.toNumber() + r.toNumber());
                    case TokKind::Minus: return ScriptValue::number(l.toNumber() - r.toNumber());
                    case TokKind::Star: return ScriptValue::number(l.toNumber() * r.toNumber());
                    case TokKind::Slash: {
                        const double d = r.toNumber();
                        return ScriptValue::number(std::fabs(d) > 1e-9 ? l.toNumber() / d : 0.0);
                    }
                    case TokKind::Concat: return ScriptValue::string(l.toString() + r.toString());
                    case TokKind::Eq:
                        if (l.kind == ScriptValue::Kind::String || r.kind == ScriptValue::Kind::String)
                            return ScriptValue::boolean(l.toString() == r.toString());
                        return ScriptValue::boolean(std::fabs(l.toNumber() - r.toNumber()) < 1e-6);
                    case TokKind::Neq:
                        if (l.kind == ScriptValue::Kind::String || r.kind == ScriptValue::Kind::String)
                            return ScriptValue::boolean(l.toString() != r.toString());
                        return ScriptValue::boolean(std::fabs(l.toNumber() - r.toNumber()) >= 1e-6);
                    case TokKind::Lt: return ScriptValue::boolean(l.toNumber() < r.toNumber());
                    case TokKind::Le: return ScriptValue::boolean(l.toNumber() <= r.toNumber());
                    case TokKind::Gt: return ScriptValue::boolean(l.toNumber() > r.toNumber());
                    case TokKind::Ge: return ScriptValue::boolean(l.toNumber() >= r.toNumber());
                    default: return ScriptValue::nil();
                }
            }
            case Expr::Kind::Call: {
                std::vector<ScriptValue> argv;
                argv.reserve(e->args.size());
                for (const auto& a : e->args) {
                    argv.push_back(evalExpr(a, locals, ctx));
                    if (!ctx.error.empty()) return ScriptValue::nil();
                }
                return callFunc(e->name, argv, ctx);
            }
        }
        return ScriptValue::nil();
    }

    ScriptValue callFunc(const std::string& name,
                         const std::vector<ScriptValue>& args,
                         ExecCtx& ctx) {
        if (ctx.initializing &&
            (name == "toast" || name == "set_var" || name == "post_event" ||
             name == "npc_set_goal" || name == "npc_set_state")) {
            ctx.error = name + " must run inside on_tick or on_event";
            return ScriptValue::nil();
        }
        // Built-in engine bindings
        if (name == "log") {
            std::string line;
            for (size_t i = 0; i < args.size(); ++i) {
                if (i > 0) line += " ";
                line += args[i].toString();
            }
            pushLog(ctx, line);
            return ScriptValue::nil();
        }
        if (name == "toast") {
            const std::string msg = args.empty() ? "" : args[0].toString();
            const double dur = args.size() >= 2 ? args[1].toNumber() : 2.5;
            hudCanvas().pushToast(msg, dur);
            return ScriptValue::nil();
        }
        if (name == "get_var") {
            if (args.empty()) return ScriptValue::number(0.0);
            const auto v = blackboard().get("scene", args[0].toString());
            if (!v) return ScriptValue::number(0.0);
            return ScriptValue::fromJson(Blackboard::valueToJson(*v));
        }
        if (name == "set_var") {
            if (args.size() >= 2) {
                std::string err;
                (void)blackboard().setJson("scene", args[0].toString(), args[1].toJson(), err);
            }
            return ScriptValue::nil();
        }
        if (name == "post_event") {
            if (!args.empty() && ctx.emitted) {
                Event ev;
                ev.type = args[0].toString();
                if (args.size() >= 2) ev.target = args[1].toString();
                if (args.size() >= 3) ev.value = static_cast<float>(args[2].toNumber());
                ev.time_s = ctx.time_s;
                ctx.emitted->push_back(std::move(ev));
            }
            return ScriptValue::nil();
        }
        if (name == "npc_set_goal") {
            if (args.size() >= 4) {
                std::string err;
                const Vec3 g(static_cast<float>(args[1].toNumber()),
                             static_cast<float>(args[2].toNumber()),
                             static_cast<float>(args[3].toNumber()));
                return ScriptValue::boolean(setNpcGoal(args[0].toString(), g, err));
            }
            return ScriptValue::boolean(false);
        }
        if (name == "npc_set_state") {
            if (args.size() >= 2) {
                std::string err;
                return ScriptValue::boolean(setNpcState(args[0].toString(), args[1].toString(), err));
            }
            return ScriptValue::boolean(false);
        }
        if (name == "abs") return ScriptValue::number(args.empty() ? 0.0 : std::fabs(args[0].toNumber()));
        if (name == "floor") return ScriptValue::number(args.empty() ? 0.0 : std::floor(args[0].toNumber()));
        if (name == "min") return ScriptValue::number(args.size() >= 2 ? (std::min)(args[0].toNumber(), args[1].toNumber()) : 0.0);
        if (name == "max") return ScriptValue::number(args.size() >= 2 ? (std::max)(args[0].toNumber(), args[1].toNumber()) : 0.0);
        if (name == "tostring") return ScriptValue::string(args.empty() ? "" : args[0].toString());
        if (name == "tonumber") return ScriptValue::number(args.empty() ? 0.0 : args[0].toNumber());

        // User-defined script function
        auto it = funcs.find(name);
        if (it == funcs.end()) {
            ctx.error = "unknown_script_function: " + name;
            return ScriptValue::nil();
        }
        if (ctx.depth >= kMaxCallDepth) {
            ctx.error = "script_call_depth_exceeded";
            return ScriptValue::nil();
        }
        ++ctx.depth;
        std::unordered_map<std::string, ScriptValue> fnLocals;
        for (size_t i = 0; i < it->second->params.size(); ++i) {
            fnLocals[it->second->params[i]] = (i < args.size()) ? args[i] : ScriptValue::nil();
        }
        bool returned = false;
        ScriptValue ret = execBlock(it->second->body, fnLocals, ctx, returned);
        --ctx.depth;
        return ret;
    }

    ScriptValue execBlock(const std::vector<std::shared_ptr<Stmt>>& stmts,
                          std::unordered_map<std::string, ScriptValue>& locals,
                          ExecCtx& ctx,
                          bool& returned) {
        ScriptValue last = ScriptValue::nil();
        for (const auto& st : stmts) {
            if (!ctx.error.empty() || returned) break;
            if (++ctx.ops > kMaxOpsPerCall) {
                ctx.error = "script_instruction_budget_exceeded";
                break;
            }
            switch (st->kind) {
                case Stmt::Kind::Local:
                    locals[st->name] = st->expr ? evalExpr(st->expr, locals, ctx) : ScriptValue::nil();
                    break;
                case Stmt::Kind::Assign: {
                    const ScriptValue val = evalExpr(st->expr, locals, ctx);
                    if (locals.find(st->name) != locals.end()) locals[st->name] = val;
                    else globals[st->name] = val;
                    break;
                }
                case Stmt::Kind::ExprStmt:
                    last = evalExpr(st->expr, locals, ctx);
                    break;
                case Stmt::Kind::If: {
                    bool matched = false;
                    for (const auto& br : st->branches) {
                        if (evalExpr(br.first, locals, ctx).truthy()) {
                            last = execBlock(br.second, locals, ctx, returned);
                            matched = true;
                            break;
                        }
                    }
                    if (!matched && !st->else_body.empty()) {
                        last = execBlock(st->else_body, locals, ctx, returned);
                    }
                    break;
                }
                case Stmt::Kind::While: {
                    while (ctx.error.empty() && !returned && evalExpr(st->expr, locals, ctx).truthy()) {
                        last = execBlock(st->body, locals, ctx, returned);
                    }
                    break;
                }
                case Stmt::Kind::FuncDef:
                    funcs[st->name] = st;
                    break;
                case Stmt::Kind::Return:
                    last = st->expr ? evalExpr(st->expr, locals, ctx) : ScriptValue::nil();
                    returned = true;
                    break;
            }
        }
        return last;
    }
};

ScriptRuntime::ScriptRuntime() : impl_(std::make_unique<Impl>()) {}
ScriptRuntime::~ScriptRuntime() = default;

bool ScriptRuntime::loadSource(const std::string& source, std::string& error) {
    if (source.size() > 64 * 1024) {
        error = "script exceeds the 64 KiB source limit";
        last_error_ = error;
        return false;
    }
    std::vector<Token> toks;
    if (!tokenize(source, toks, error)) {
        last_error_ = error;
        return false;
    }
    std::vector<std::shared_ptr<Stmt>> stmts;
    Parser parser(toks);
    if (!parser.parseProgram(stmts, error)) {
        last_error_ = error;
        return false;
    }
    auto candidate = std::make_unique<Impl>();
    std::deque<std::string> candidate_log;
    Impl::ExecCtx ctx;
    ctx.initializing = true;
    ctx.log = &candidate_log;
    std::unordered_map<std::string, ScriptValue> locals;
    bool returned = false;
    candidate->execBlock(stmts, locals, ctx, returned);
    if (!ctx.error.empty()) {
        error = ctx.error;
        last_error_ = error;
        return false;
    }
    impl_ = std::move(candidate);
    log_ = std::move(candidate_log);
    last_error_.clear();
    source_ = source;
    return true;
}

bool ScriptRuntime::runSnippet(const std::string& source, std::string& out_result, std::string& error) {
    std::vector<Token> toks;
    if (!tokenize(source, toks, error)) {
        return false;
    }
    std::vector<std::shared_ptr<Stmt>> stmts;
    Parser parser(toks);
    if (!parser.parseProgram(stmts, error)) {
        return false;
    }
    Impl::ExecCtx ctx;
    ctx.log = &log_;
    std::unordered_map<std::string, ScriptValue> locals;
    bool returned = false;
    const ScriptValue res = impl_->execBlock(stmts, locals, ctx, returned);
    if (!ctx.error.empty()) {
        error = ctx.error;
        last_error_ = error;
        return false;
    }
    out_result = res.toString();
    return true;
}

void ScriptRuntime::tick(double dt, double time_s, std::vector<Event>& emitted) {
    if (!enabled_ || impl_->funcs.find("on_tick") == impl_->funcs.end()) {
        return;
    }
    Impl::ExecCtx ctx;
    ctx.time_s = time_s;
    ctx.emitted = &emitted;
    ctx.log = &log_;
    impl_->callFunc("on_tick", {ScriptValue::number(dt)}, ctx);
    if (!ctx.error.empty()) {
        last_error_ = ctx.error;
    }
}

void ScriptRuntime::onEvent(const Event& ev, std::vector<Event>& emitted) {
    if (!enabled_ || impl_->funcs.find("on_event") == impl_->funcs.end()) {
        return;
    }
    Impl::ExecCtx ctx;
    ctx.time_s = ev.time_s;
    ctx.emitted = &emitted;
    ctx.log = &log_;
    impl_->callFunc(
        "on_event",
        {ScriptValue::string(ev.type), ScriptValue::string(ev.target), ScriptValue::number(ev.value)},
        ctx
    );
    if (!ctx.error.empty()) {
        last_error_ = ctx.error;
    }
}

bool ScriptRuntime::hasActiveScript() const {
    return enabled_ && !impl_->funcs.empty();
}

void ScriptRuntime::clear() {
    impl_->globals.clear();
    impl_->funcs.clear();
    source_.clear();
    last_error_.clear();
    log_.clear();
}

nlohmann::json ScriptRuntime::statusJson() const {
    nlohmann::json log_arr = nlohmann::json::array();
    for (const auto& l : log_) {
        log_arr.push_back(l);
    }
    return nlohmann::json{
        {"loaded", !source_.empty()},
        {"enabled", enabled_},
        {"has_on_tick", impl_->funcs.find("on_tick") != impl_->funcs.end()},
        {"has_on_event", impl_->funcs.find("on_event") != impl_->funcs.end()},
        {"last_error", last_error_},
        {"source", source_},
        {"log", std::move(log_arr)}
    };
}

ScriptRuntime& script() {
    static ScriptRuntime instance;
    return instance;
}

} // namespace Game
