// GJ-DSL v1.0 (DSL-01/DSL-02) - non-Turing-complete straight-line DSL
// Parser, type checker, and lowering to GJ-IR.
// Language subset: module declaration, bigint-only functions/lets/returns,
// decimal bigint literals, + - * unary -, builtins add/sub/mul/powmod.
// No control flow, no recursion, no non-bigint types, no loops.
// Helper function calls are statically inlined into the single-block @main
// IR entry because GJ-IR v0.3 has no call instruction.
#ifndef GJ_DSL_H
#define GJ_DSL_H

#include "../ir/gj_ir.h"
#include <cctype>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gjdsl {

// Recursion guards for untrusted source.  The parser guard bounds recursive
// descent (parentheses/unary/call nesting); the AST guard bounds the depth
// later traversed recursively by the checker, lowerer and interpreter.
inline constexpr int kMaxExprNesting = 2048;
inline constexpr int kMaxAstDepth = 1024;

enum class Stage : int {
    Parse = 2,
    Type = 3,
    Verify = 4,
    Lower = 5,
    Io = 6,
    Abi = 7,
    Run = 8,
};

struct Loc {
    int line = 0;
    int col = 0;
};

struct DslError : std::runtime_error {
    Stage stage;
    int line;
    int col;
    std::string message;
    DslError(Stage st, int l, int c, const std::string &m)
        : std::runtime_error("line " + std::to_string(l) + ", col " + std::to_string(c) + ": " + m),
          stage(st), line(l), col(c), message(m) {}
    std::string str() const {
        std::ostringstream o;
        o << "line " << line << ", col " << col << ": " << message;
        return o.str();
    }
};

// ---------------------------------------------------------------------------
// Lexer
// ---------------------------------------------------------------------------
enum class TokKind { Ident, Number, Punct, End };

struct Token {
    TokKind kind = TokKind::End;
    std::string text;
    int line = 1;
    int col = 1;
};

inline bool isReservedWord(const std::string &s) {
    static const std::set<std::string> r = {
        "module", "fn", "let", "return", "bigint",
        "if", "else", "while", "for", "loop", "match", "switch", "goto", "break", "continue"
    };
    return r.count(s) != 0;
}

inline bool isControlWord(const std::string &s) {
    return s == "if" || s == "else" || s == "while" || s == "for" || s == "loop" ||
           s == "match" || s == "switch" || s == "goto" || s == "break" || s == "continue";
}

inline bool isBuiltinName(const std::string &s) {
    return s == "add" || s == "sub" || s == "mul" || s == "powmod";
}

class Lexer {
public:
    explicit Lexer(const std::string &src) : src_(src) {}

    std::vector<Token> tokenize() {
        std::vector<Token> out;
        while (true) {
            skipTrivia();
            if (pos_ >= src_.size()) {
                out.push_back({TokKind::End, "<eof>", line_, col_});
                break;
            }
            int sl = line_, sc = col_;
            char c = src_[pos_];
            if (std::isalpha((unsigned char)c) || c == '_') {
                size_t start = pos_;
                while (pos_ < src_.size() &&
                       (std::isalnum((unsigned char)src_[pos_]) || src_[pos_] == '_')) {
                    advance();
                }
                out.push_back({TokKind::Ident, src_.substr(start, pos_ - start), sl, sc});
            } else if (std::isdigit((unsigned char)c)) {
                size_t start = pos_;
                while (pos_ < src_.size() && std::isdigit((unsigned char)src_[pos_])) advance();
                out.push_back({TokKind::Number, src_.substr(start, pos_ - start), sl, sc});
            } else if (c == '-' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '>') {
                advance(); advance();
                out.push_back({TokKind::Punct, "->", sl, sc});
            } else if (isSinglePunct(c)) {
                advance();
                out.push_back({TokKind::Punct, std::string(1, c), sl, sc});
            } else if (c == '/') {
                throw DslError(Stage::Parse, sl, sc,
                               "unexpected character '/': division is not part of GJ-DSL v1.0");
            } else {
                throw DslError(Stage::Parse, sl, sc,
                               std::string("unexpected character '") + c + "'");
            }
        }
        return out;
    }

private:
    static bool isSinglePunct(char c) {
        switch (c) {
            case '(': case ')': case '{': case '}': case ',': case ';':
            case ':': case '=': case '+': case '-': case '*':
                return true;
            default:
                return false;
        }
    }
    void advance() {
        if (pos_ < src_.size() && src_[pos_] == '\n') { line_++; col_ = 1; }
        else { col_++; }
        pos_++;
    }
    void skipTrivia() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') { advance(); continue; }
            if (c == '/' && pos_ + 1 < src_.size() && src_[pos_ + 1] == '/') {
                while (pos_ < src_.size() && src_[pos_] != '\n') advance();
                continue;
            }
            break;
        }
    }
    const std::string &src_;
    size_t pos_ = 0;
    int line_ = 1, col_ = 1;
};

// ---------------------------------------------------------------------------
// AST
// ---------------------------------------------------------------------------
struct Expr;
using ExprPtr = std::shared_ptr<Expr>;

struct Expr {
    enum Kind { Num, Var, Call, Neg, Bin } kind = Num;
    Loc loc;
    std::string text; // literal digits, variable name, or callee name
    char op = 0;
    std::vector<ExprPtr> args;
};

struct Stmt {
    enum Kind { Let, Return } kind = Let;
    Loc loc;
    Loc nameLoc; // variable name position for Let
    std::string name; // for Let
    ExprPtr expr;
};

struct Func {
    std::string name;
    Loc loc;
    std::vector<std::pair<std::string, Loc> > params;
    std::vector<Stmt> body;
};

struct Program {
    std::string module;
    Loc moduleLoc;
    std::vector<Func> funcs;
};

// ---------------------------------------------------------------------------
// Parser
// ---------------------------------------------------------------------------
class Parser {
public:
    explicit Parser(const std::vector<Token> &toks) : toks_(toks) {}

    Program parseProgram() {
        Program prog;
        const Token &kw = peek();
        if (!isIdent(kw, "module")) err(kw, "expected 'module'");
        next();
        const Token &nm = peek();
        if (nm.kind != TokKind::Ident || isReservedWord(nm.text))
            err(nm, "expected module name identifier");
        prog.module = nm.text;
        prog.moduleLoc = {nm.line, nm.col};
        next();
        expectPunct(";");
        while (peek().kind != TokKind::End) {
            if (!isIdent(peek(), "fn")) err(peek(), "expected 'fn' or end of file");
            prog.funcs.push_back(parseFunc());
        }
        if (prog.funcs.empty()) err(peek(), "program must define at least one function");
        return prog;
    }

private:
    const Token &peek(size_t off = 0) const {
        size_t i = idx_ + off;
        if (i >= toks_.size()) return toks_.back();
        return toks_[i];
    }
    const Token &next() {
        const Token &t = peek();
        if (idx_ + 1 < toks_.size()) idx_++;
        return t;
    }
    static bool isIdent(const Token &t, const char *s) {
        return t.kind == TokKind::Ident && t.text == s;
    }
    [[noreturn]] void err(const Token &t, const std::string &m) const {
        throw DslError(Stage::Parse, t.line, t.col, m);
    }
    void expectPunct(const char *s) {
        const Token &t = peek();
        if (t.kind != TokKind::Punct || t.text != s)
            err(t, std::string("expected '") + s + "', got '" + t.text + "'");
        next();
    }
    std::string expectIdent(const std::string &what) {
        const Token &t = peek();
        if (t.kind != TokKind::Ident)
            err(t, "expected " + what + ", got '" + t.text + "'");
        if (isReservedWord(t.text)) {
            if (isControlWord(t.text))
                err(t, "control flow '" + t.text + "' is not supported: GJ-DSL v1.0 is a non-Turing-complete straight-line subset");
            err(t, "reserved word '" + t.text + "' cannot be used as " + what);
        }
        std::string s = t.text;
        next();
        return s;
    }
    gjir::Type parseBigintType() {
        const Token &t = peek();
        if (t.kind != TokKind::Ident) err(t, "expected type 'bigint', got '" + t.text + "'");
        if (t.text != "bigint")
            throw DslError(Stage::Type, t.line, t.col,
                           "unsupported type '" + t.text + "' (GJ-DSL v1.0 supports only bigint)");
        next();
        return gjir::Type::BigInt;
    }
    Func parseFunc() {
        Func f;
        const Token &kw = peek();
        f.loc = {kw.line, kw.col};
        next(); // fn
        const Token &nm = peek();
        f.name = expectIdent("function name");
        (void)nm;
        expectPunct("(");
        if (!(peek().kind == TokKind::Punct && peek().text == ")")) {
            while (true) {
                const Token &pn = peek();
                std::string pname = expectIdent("parameter name");
                f.params.push_back({pname, {pn.line, pn.col}});
                expectPunct(":");
                parseBigintType();
                if (peek().kind == TokKind::Punct && peek().text == ",") { next(); continue; }
                break;
            }
        }
        expectPunct(")");
        if (!(peek().kind == TokKind::Punct && peek().text == "->"))
            err(peek(), "expected '->' and return type 'bigint'");
        next();
        parseBigintType();
        expectPunct("{");
        while (!(peek().kind == TokKind::Punct && peek().text == "}")) {
            if (peek().kind == TokKind::End) err(peek(), "missing '}' at end of function");
            if (isIdent(peek(), "let")) {
                Stmt st; st.kind = Stmt::Let; st.loc = {peek().line, peek().col};
                next();
                st.nameLoc = {peek().line, peek().col};
                st.name = expectIdent("variable name");
                expectPunct(":");
                parseBigintType();
                expectPunct("=");
                st.expr = parseExpr();
                expectPunct(";");
                f.body.push_back(st);
            } else if (isIdent(peek(), "return")) {
                Stmt st; st.kind = Stmt::Return; st.loc = {peek().line, peek().col};
                next();
                st.expr = parseExpr();
                expectPunct(";");
                f.body.push_back(st);
            } else if (peek().kind == TokKind::Ident && isControlWord(peek().text)) {
                err(peek(), "control flow '" + peek().text +
                            "' is not supported: GJ-DSL v1.0 is a non-Turing-complete straight-line subset");
            } else {
                err(peek(), "expected 'let', 'return', or '}', got '" + peek().text + "'");
            }
        }
        expectPunct("}");
        return f;
    }
    ExprPtr parseExpr() { return parseAdditive(); }
    ExprPtr parseAdditive() {
        ExprPtr lhs = parseMultiplicative();
        while (peek().kind == TokKind::Punct && (peek().text == "+" || peek().text == "-")) {
            const Token opTok = next();
            ExprPtr rhs = parseMultiplicative();
            ExprPtr e = std::make_shared<Expr>();
            e->kind = Expr::Bin; e->loc = {opTok.line, opTok.col}; e->op = opTok.text[0];
            e->args = {lhs, rhs};
            lhs = e;
        }
        return lhs;
    }
    ExprPtr parseMultiplicative() {
        ExprPtr lhs = parseUnary();
        while (peek().kind == TokKind::Punct && peek().text == "*") {
            const Token opTok = next();
            ExprPtr rhs = parseUnary();
            ExprPtr e = std::make_shared<Expr>();
            e->kind = Expr::Bin; e->loc = {opTok.line, opTok.col}; e->op = '*';
            e->args = {lhs, rhs};
            lhs = e;
        }
        return lhs;
    }
    ExprPtr parseUnary() {
        struct NestGuard {
            int &depth;
            explicit NestGuard(int &d) : depth(d) { ++depth; }
            ~NestGuard() { --depth; }
        } guard(exprNest_);
        if (exprNest_ > kMaxExprNesting)
            err(peek(), "expression nesting depth limit exceeded (max " +
                            std::to_string(kMaxExprNesting) + ")");
        if (peek().kind == TokKind::Punct && peek().text == "-") {
            const Token t = next();
            ExprPtr e = std::make_shared<Expr>();
            e->kind = Expr::Neg; e->loc = {t.line, t.col};
            e->args = {parseUnary()};
            return e;
        }
        return parsePrimary();
    }
    ExprPtr parsePrimary() {
        const Token &t = peek();
        if (t.kind == TokKind::Number) {
            ExprPtr e = std::make_shared<Expr>();
            e->kind = Expr::Num; e->loc = {t.line, t.col}; e->text = t.text;
            next();
            return e;
        }
        if (t.kind == TokKind::Ident) {
            if (isControlWord(t.text))
                err(t, "control flow '" + t.text + "' is not supported: GJ-DSL v1.0 is a non-Turing-complete straight-line subset");
            if (isReservedWord(t.text))
                err(t, "unexpected reserved word '" + t.text + "' in expression");
            std::string name = t.text;
            Loc loc{t.line, t.col};
            next();
            if (peek().kind == TokKind::Punct && peek().text == "(") {
                next();
                ExprPtr e = std::make_shared<Expr>();
                e->kind = Expr::Call; e->loc = loc; e->text = name;
                if (!(peek().kind == TokKind::Punct && peek().text == ")")) {
                    while (true) {
                        e->args.push_back(parseExpr());
                        if (peek().kind == TokKind::Punct && peek().text == ",") { next(); continue; }
                        break;
                    }
                }
                expectPunct(")");
                return e;
            }
            ExprPtr e = std::make_shared<Expr>();
            e->kind = Expr::Var; e->loc = loc; e->text = name;
            return e;
        }
        if (t.kind == TokKind::Punct && t.text == "(") {
            next();
            ExprPtr e = parseExpr();
            expectPunct(")");
            return e;
        }
        err(t, "expected expression, got '" + t.text + "'");
    }

    const std::vector<Token> &toks_;
    size_t idx_ = 0;
    int exprNest_ = 0;
};

inline Program parseProgram(const std::string &src) {
    std::vector<Token> toks = Lexer(src).tokenize();
    return Parser(toks).parseProgram();
}

// ---------------------------------------------------------------------------
// Type checker / semantic validation
// ---------------------------------------------------------------------------
class Checker {
public:
    explicit Checker(const Program &p, bool allowMainParams = false)
        : prog_(p), allowMainParams_(allowMainParams) {}

    void run() {
        if (prog_.module.empty())
            throw DslError(Stage::Type, prog_.moduleLoc.line, prog_.moduleLoc.col, "empty module name");
        for (const auto &f : prog_.funcs) {
            if (isBuiltinName(f.name))
                throw DslError(Stage::Type, f.loc.line, f.loc.col,
                               "function name '" + f.name + "' conflicts with builtin");
            auto it = funcs_.find(f.name);
            if (it != funcs_.end())
                throw DslError(Stage::Type, f.loc.line, f.loc.col,
                               "duplicate function '" + f.name + "' (first defined at line " +
                                   std::to_string(it->second->loc.line) + ")");
            funcs_[f.name] = &f;
        }
        auto mit = funcs_.find("main");
        if (mit == funcs_.end())
            throw DslError(Stage::Type, prog_.moduleLoc.line, prog_.moduleLoc.col,
                           "missing entry function 'main'");
        if (!mit->second->params.empty() && !allowMainParams_)
            throw DslError(Stage::Type, mit->second->loc.line, mit->second->loc.col,
                           "entry function 'main' must take 0 parameters");
        for (const auto &f : prog_.funcs) checkFunction(f);
        checkCycles();
    }

    const std::vector<std::pair<std::string, Loc> > &callsOf(const std::string &f) const {
        static const std::vector<std::pair<std::string, Loc> > empty;
        auto it = edges_.find(f);
        return it == edges_.end() ? empty : it->second;
    }

private:
    void checkFunction(const Func &f) {
        std::set<std::string> env;
        for (const auto &p : f.params) {
            if (isReservedWord(p.first))
                throw DslError(Stage::Type, p.second.line, p.second.col,
                               "parameter name '" + p.first + "' is reserved");
            if (!env.insert(p.first).second)
                throw DslError(Stage::Type, p.second.line, p.second.col,
                               "duplicate parameter '" + p.first + "' in function '" + f.name + "'");
        }
        bool seenReturn = false;
        for (const auto &st : f.body) {
            if (seenReturn)
                throw DslError(Stage::Type, st.loc.line, st.loc.col, "statement after return");
            if (st.kind == Stmt::Let) {
                if (!env.insert(st.name).second)
                    throw DslError(Stage::Type, st.nameLoc.line, st.nameLoc.col,
                                   "duplicate variable '" + st.name + "' in function '" + f.name + "'");
                validateAstDepth(*st.expr);
                checkExpr(*st.expr, env, f.name);
            } else {
                validateAstDepth(*st.expr);
                checkExpr(*st.expr, env, f.name);
                seenReturn = true;
            }
        }
        if (!seenReturn)
            throw DslError(Stage::Type, f.loc.line, f.loc.col,
                           "function '" + f.name + "' must end with return");
    }

    static void validateAstDepth(const Expr &root) {
        struct Node { const Expr *e; int depth; };
        std::vector<Node> st;
        st.push_back({&root, 1});
        while (!st.empty()) {
            Node cur = st.back();
            st.pop_back();
            if (cur.depth > kMaxAstDepth)
                throw DslError(Stage::Type, cur.e->loc.line, cur.e->loc.col,
                               "expression AST depth limit exceeded (max " +
                                   std::to_string(kMaxAstDepth) + ")");
            for (const auto &a : cur.e->args)
                if (a) st.push_back({a.get(), cur.depth + 1});
        }
    }

    void checkExpr(const Expr &e, const std::set<std::string> &env, const std::string &caller) {
        switch (e.kind) {
            case Expr::Num:
                return;
            case Expr::Var:
                if (!env.count(e.text))
                    throw DslError(Stage::Type, e.loc.line, e.loc.col,
                                   "undefined variable '" + e.text + "' in function '" + caller + "'");
                return;
            case Expr::Neg:
                checkExpr(*e.args[0], env, caller);
                return;
            case Expr::Bin:
                checkExpr(*e.args[0], env, caller);
                checkExpr(*e.args[1], env, caller);
                return;
            case Expr::Call: {
                if (isBuiltinName(e.text)) {
                    size_t want = (e.text == "powmod") ? 3 : 2;
                    if (e.args.size() != want) {
                        std::ostringstream m;
                        m << "builtin '" << e.text << "' expects " << want << " arguments, got " << e.args.size();
                        throw DslError(Stage::Type, e.loc.line, e.loc.col, m.str());
                    }
                    for (const auto &a : e.args) checkExpr(*a, env, caller);
                    return;
                }
                auto it = funcs_.find(e.text);
                if (it == funcs_.end())
                    throw DslError(Stage::Type, e.loc.line, e.loc.col,
                                   "undefined function '" + e.text + "'");
                if (e.args.size() != it->second->params.size()) {
                    std::ostringstream m;
                    m << "function '" << e.text << "' expects " << it->second->params.size()
                      << " arguments, got " << e.args.size();
                    throw DslError(Stage::Type, e.loc.line, e.loc.col, m.str());
                }
                edges_[caller].push_back({e.text, e.loc});
                for (const auto &a : e.args) checkExpr(*a, env, caller);
                return;
            }
        }
    }

    void checkCycles() {
        std::map<std::string, int> color; // 0 white, 1 gray, 2 black
        std::vector<std::string> stack;
        struct Frame { std::string fn; size_t edge; };
        for (const auto &f : prog_.funcs) {
            if (color[f.name] != 0) continue;
            std::vector<Frame> st;
            color[f.name] = 1; st.push_back({f.name, 0});
            while (!st.empty()) {
                Frame &fr = st.back();
                const auto &edges = callsOf(fr.fn);
                if (fr.edge >= edges.size()) {
                    color[fr.fn] = 2; st.pop_back(); continue;
                }
                const auto &ed = edges[fr.edge++];
                int &c = color[ed.first];
                if (c == 1) {
                    throw DslError(Stage::Type, ed.second.line, ed.second.col,
                                   "recursive call cycle involving function '" + ed.first +
                                       "' is not allowed in GJ-DSL v1.0");
                }
                if (c == 0) {
                    color[ed.first] = 1;
                    st.push_back({ed.first, 0});
                }
            }
        }
    }

    const Program &prog_;
    bool allowMainParams_ = false;
    std::map<std::string, const Func *> funcs_;
    std::map<std::string, std::vector<std::pair<std::string, Loc> > > edges_;
};

inline void checkProgram(const Program &p, bool allowMainParams = false) {
    Checker(p, allowMainParams).run();
}

// ---------------------------------------------------------------------------
// Lowering: GJ-DSL -> GJ-IR (single-block @main, calls inlined)
// ---------------------------------------------------------------------------
inline constexpr int kMaxIrInstructions = 20000;
inline constexpr int kMaxCallDepth = 64;

struct LoweredProgram {
    gjir::Module module;
    std::vector<std::string> notes;
    int functionCount = 0;
    int inlinedCalls = 0;
    int maxCallDepth = 0;
    size_t irInstructionCount = 0;
};

class Lowerer {
public:
    Lowerer(const Program &p, gjir::Builder &b) : prog_(p), b_(b) {
        for (const auto &f : p.funcs) funcs_[f.name] = &f;
    }

    std::string lowerMain() {
        const Func *mainFn = funcs_.at("main");
        std::map<std::string, std::string> env;
        std::string ret = lowerFuncBody(*mainFn, env, 0);
        return ret;
    }

    int inlinedCalls() const { return inlinedCalls_; }
    int maxDepth() const { return maxDepth_; }

private:
    std::string lowerFuncBody(const Func &f, const std::map<std::string, std::string> &argVals, int depth) {
        std::map<std::string, std::string> env;
        for (size_t i = 0; i < f.params.size(); i++) {
            env[f.params[i].first] = argVals.at(f.params[i].first);
        }
        for (const auto &st : f.body) {
            if (st.kind == Stmt::Let) {
                env[st.name] = lowerExpr(*st.expr, env, depth);
            } else {
                return lowerExpr(*st.expr, env, depth);
            }
        }
        // Type checker guarantees return; defensive only.
        throw DslError(Stage::Lower, f.loc.line, f.loc.col,
                       "internal lowering error: function '" + f.name + "' has no return");
    }

    void countInstr(const Loc &loc) {
        if (++instrCount_ > kMaxIrInstructions) {
            throw DslError(Stage::Lower, loc.line, loc.col,
                           "inlining expansion limit exceeded (max " +
                               std::to_string(kMaxIrInstructions) + " IR instructions)");
        }
    }

    std::string emit(const std::string &op, const std::vector<std::string> &args,
                     const gjir::Type &ty, const Loc &loc) {
        if (++instrCount_ > kMaxIrInstructions) {
            throw DslError(Stage::Lower, loc.line, loc.col,
                           "inlining expansion limit exceeded (max " +
                               std::to_string(kMaxIrInstructions) + " IR instructions)");
        }
        // Append directly with a monotonic temporary counter instead of
        // Builder::emit(), whose freshName() scans all existing instructions
        // and would be quadratic on large inlined expansions.
        gjir::Function *f = b_.cur();
        if (!f || f->blocks.empty())
            throw DslError(Stage::Lower, loc.line, loc.col, "internal error: no active IR block");
        gjir::Instr in;
        in.result = "%t" + std::to_string(nextTmp_++);
        in.type = ty;
        in.op = op;
        in.args = args;
        f->blocks[b_.curBlock].insts.push_back(in);
        return in.result;
    }

    std::string lowerExpr(const Expr &e, const std::map<std::string, std::string> &env, int depth) {
        switch (e.kind) {
            case Expr::Num:
                return emit("bigint.const", {e.text}, gjir::Type::BigInt, e.loc);
            case Expr::Var: {
                auto it = env.find(e.text);
                if (it == env.end())
                    throw DslError(Stage::Lower, e.loc.line, e.loc.col,
                                   "internal lowering error: unbound variable '" + e.text + "'");
                return it->second;
            }
            case Expr::Neg: {
                std::string a = lowerExpr(*e.args[0], env, depth);
                return emit("bigint.neg", {a}, gjir::Type::BigInt, e.loc);
            }
            case Expr::Bin: {
                std::string a = lowerExpr(*e.args[0], env, depth);
                std::string b = lowerExpr(*e.args[1], env, depth);
                const char *op = (e.op == '+') ? "bigint.add" : (e.op == '-') ? "bigint.sub" : "bigint.mul";
                return emit(op, {a, b}, gjir::Type::BigInt, e.loc);
            }
            case Expr::Call: {
                std::vector<std::string> av;
                for (const auto &arg : e.args) av.push_back(lowerExpr(*arg, env, depth));
                if (isBuiltinName(e.text)) {
                    if (e.text == "powmod")
                        return emit("bigint.powmod", {av[0], av[1], av[2]}, gjir::Type::BigInt, e.loc);
                    const char *op = (e.text == "add") ? "bigint.add" :
                                     (e.text == "sub") ? "bigint.sub" : "bigint.mul";
                    return emit(op, {av[0], av[1]}, gjir::Type::BigInt, e.loc);
                }
                const Func *callee = funcs_.at(e.text);
                if (depth + 1 > kMaxCallDepth) {
                    throw DslError(Stage::Lower, e.loc.line, e.loc.col,
                                   "call nesting depth limit exceeded (max " + std::to_string(kMaxCallDepth) + ")");
                }
                if (depth + 1 > maxDepth_) maxDepth_ = depth + 1;
                inlinedCalls_++;
                std::map<std::string, std::string> calleeEnv;
                for (size_t i = 0; i < callee->params.size(); i++)
                    calleeEnv[callee->params[i].first] = av[i];
                return lowerFuncBody(*callee, calleeEnv, depth + 1);
            }
        }
        throw DslError(Stage::Lower, e.loc.line, e.loc.col, "internal lowering error: unknown expression kind");
    }

    const Program &prog_;
    gjir::Builder &b_;
    std::map<std::string, const Func *> funcs_;
    int inlinedCalls_ = 0;
    int maxDepth_ = 0;
    int instrCount_ = 0;
    int nextTmp_ = 0;
};

struct FrontendResult {
    gjir::Module module;
    std::vector<std::string> notes;
    int functionCount = 0;
    int inlinedCalls = 0;
    int maxCallDepth = 0;
    size_t irInstructionCount = 0;
};

inline FrontendResult compileToIR(const std::string &src) {
    Program prog = parseProgram(src);
    checkProgram(prog);
    gjir::Builder b(prog.module);
    b.beginFunction("main", {}, gjir::Type::BigInt);
    b.addBlock("entry");
    Lowerer low(prog, b);
    std::string ret = low.lowerMain();
    b.emitRet(ret);
    gjir::Module mod = b.mod;
    std::vector<std::string> verrs = gjir::verifyModuleDetailed(mod);
    if (!verrs.empty()) {
        throw DslError(Stage::Verify, 1, 1,
                       "generated GJ-IR failed verification: " + verrs[0]);
    }
    FrontendResult fr;
    fr.module = mod;
    fr.functionCount = (int)prog.funcs.size();
    fr.inlinedCalls = low.inlinedCalls();
    fr.maxCallDepth = low.maxDepth();
    fr.irInstructionCount = mod.funcs.empty() || mod.funcs[0].blocks.empty()
                                ? 0 : mod.funcs[0].blocks[0].insts.size();
    std::ostringstream n;
    n << "dsl functions=" << fr.functionCount << " inlined_calls=" << fr.inlinedCalls
      << " max_call_depth=" << fr.maxCallDepth << " ir_instructions=" << fr.irInstructionCount
      << " lowering=single-block-inline";
    fr.notes.push_back(n.str());
    return fr;
}

} // namespace gjdsl

#endif // GJ_DSL_H