// GJ-IR v0.1 (v0.3 L4) - SSA textual IR, parser/printer, verifier, builder,
// analysis/optimization passes, naive lowering to GJ-ISA.
// Honest boundary: this is a prototype IR layer; multi-block functions are
// parsed/verified, but naive lowering currently accepts single-block entry
// functions only (documented in IR-05 report).
#ifndef GJ_IR_H
#define GJ_IR_H

#include "../dashu_bin.h"
#include "../isa/gj_isa.h"
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <limits>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace gjir {

using std::size_t;
using gjbin::BigInt;

// ============================================================================
// Types
// ============================================================================
enum class Type { Void, I64, Bool, BigInt, Limb, Mem };

inline const char *typeName(Type t) {
    switch (t) {
        case Type::Void: return "void";
        case Type::I64: return "i64";
        case Type::Bool: return "bool";
        case Type::BigInt: return "bigint";
        case Type::Limb: return "limb";
        case Type::Mem: return "mem";
    }
    return "void";
}
inline bool parseTypeName(const std::string &s, Type &out) {
    if (s == "void") { out = Type::Void; return true; }
    if (s == "i64") { out = Type::I64; return true; }
    if (s == "bool") { out = Type::Bool; return true; }
    if (s == "bigint") { out = Type::BigInt; return true; }
    if (s == "limb") { out = Type::Limb; return true; }
    if (s == "mem") { out = Type::Mem; return true; }
    return false;
}

// ============================================================================
// Diagnostics / AST
// ============================================================================
struct Diag {
    int line = 0;
    int col = 0;
    std::string message;
    std::string str() const {
        std::ostringstream o;
        if (line > 0) {
            o << "line " << line;
            if (col > 0) o << ", col " << col;
            o << ": ";
        }
        o << message;
        return o.str();
    }
};

struct ParseError : std::runtime_error {
    int line = 0;
    int col = 0;
    std::string message;
    ParseError(int l, int c, const std::string &m)
        : std::runtime_error("IR parse error at line " + std::to_string(l) + ", col " +
                             std::to_string(c) + ": " + m),
          line(l), col(c), message(m) {}
};

struct Param {
    std::string name;
    Type type = Type::Void;
    int line = 0;
};

struct BlockRef {
    std::string label;
    std::vector<std::string> args;
};

struct Instr {
    std::string result;          // empty for terminators / void ops
    Type type = Type::Void;
    std::string op;
    std::vector<std::string> args; // %value, @const, or literal token
    std::vector<BlockRef> targets; // br targets
    std::vector<std::string> attrs; // e.g. parallel, mont-combo
    int line = 0;
};

struct Block {
    std::string label; // includes '^'
    std::vector<Param> params;
    std::vector<Instr> insts;
    int line = 0;
};

struct Function {
    std::string name; // includes '@'
    std::vector<Param> params;
    Type ret = Type::Void;
    std::vector<Block> blocks;
    int line = 0;
};

struct ConstDecl {
    std::string name; // includes '@'
    Type type = Type::Void;
    std::string literal;
    int line = 0;
};

struct Module {
    std::string name; // includes '@'
    std::vector<ConstDecl> consts;
    std::vector<Function> funcs;
};

// ============================================================================
// Operation table
// ============================================================================
struct OpSig {
    const char *name;
    int minArgs;
    int maxArgs;
    Type ret;
    int nArgTypes;
    Type argTypes[4];
    bool literalArgs;
};
inline const std::vector<OpSig> &opTable() {
    static const std::vector<OpSig> t = {
        {"i64.const", 1, 1, Type::I64, 0, {Type::Void, Type::Void, Type::Void, Type::Void}, true},
        {"bool.const", 1, 1, Type::Bool, 0, {Type::Void, Type::Void, Type::Void, Type::Void}, true},
        {"bigint.const", 1, 1, Type::BigInt, 0, {Type::Void, Type::Void, Type::Void, Type::Void}, true},
        {"limb.const", 1, 1, Type::Limb, 0, {Type::Void, Type::Void, Type::Void, Type::Void}, true},
        {"i64.add", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.sub", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.mul", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.div", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.mod", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.and", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.or", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.xor", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.shl", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.shr", 2, 2, Type::I64, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.eq", 2, 2, Type::Bool, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"i64.lt", 2, 2, Type::Bool, 2, {Type::I64, Type::I64, Type::Void, Type::Void}, false},
        {"bool.and", 2, 2, Type::Bool, 2, {Type::Bool, Type::Bool, Type::Void, Type::Void}, false},
        {"bool.or", 2, 2, Type::Bool, 2, {Type::Bool, Type::Bool, Type::Void, Type::Void}, false},
        {"bool.xor", 2, 2, Type::Bool, 2, {Type::Bool, Type::Bool, Type::Void, Type::Void}, false},
        {"bool.not", 1, 1, Type::Bool, 1, {Type::Bool, Type::Void, Type::Void, Type::Void}, false},
        {"bigint.add", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.sub", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.mul", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.div", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.mod", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.gcd", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.neg", 1, 1, Type::BigInt, 1, {Type::BigInt, Type::Void, Type::Void, Type::Void}, false},
        {"bigint.powmod", 3, 3, Type::BigInt, 3, {Type::BigInt, Type::BigInt, Type::BigInt, Type::Void}, false},
        {"bigint.mont_powmod", 3, 3, Type::BigInt, 3, {Type::BigInt, Type::BigInt, Type::BigInt, Type::Void}, false},
        {"bigint.shl", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::I64, Type::Void, Type::Void}, false},
        {"bigint.shr", 2, 2, Type::BigInt, 2, {Type::BigInt, Type::I64, Type::Void, Type::Void}, false},
        {"bigint.cmp", 2, 2, Type::I64, 2, {Type::BigInt, Type::BigInt, Type::Void, Type::Void}, false},
        {"bigint.add_chain", 2, 64, Type::BigInt, 1, {Type::BigInt, Type::Void, Type::Void, Type::Void}, false},
        {"mem.alloc", 1, 1, Type::Mem, 1, {Type::I64, Type::Void, Type::Void, Type::Void}, false},
    };
    return t;
}
inline const OpSig *findOp(const std::string &op) {
    for (const auto &s : opTable())
        if (op == s.name) return &s;
    return nullptr;
}
inline bool isTerminator(const std::string &op) { return op == "ret" || op == "br"; }
inline bool isAllowedAttr(const std::string &a) {
    return a == "parallel" || a == "mont-combo" || a == "mont-hw" || a == "ntt";
}

// ============================================================================
// Lexer (line oriented) and parser
// ============================================================================
struct Tok {
    enum Kind { Sigil, Ident, Num, Str, Punct, Attr } kind;
    std::string text;
    int col = 1;
};

inline std::vector<Tok> lexLine(const std::string &raw, int lineNo) {
    std::vector<Tok> out;
    // Strip comments outside string literals.
    std::string s = raw;
    bool inStr = false;
    for (size_t i = 0; i < s.size(); i++) {
        if (s[i] == '"') inStr = !inStr;
        if (!inStr && (s[i] == ';' || (s[i] == '/' && i + 1 < s.size() && s[i + 1] == '/'))) {
            s = s.substr(0, i);
            break;
        }
    }
    auto isIdent = [](char c) {
        return std::isalnum((unsigned char)c) || c == '_' || c == '.';
    };
    size_t i = 0;
    while (i < s.size()) {
        unsigned char uc = (unsigned char)s[i];
        if (std::isspace(uc)) { i++; continue; }
        int col = (int)i + 1;
        char c = s[i];
        if (c == '-' && i + 1 < s.size() && s[i + 1] == '>') {
            out.push_back({Tok::Punct, "->", col});
            i += 2;
            continue;
        }
        if (c == '%' || c == '@' || c == '^') {
            size_t j = i + 1;
            if (j >= s.size() || !(std::isalpha((unsigned char)s[j]) || s[j] == '_'))
                throw ParseError(lineNo, col, std::string("expected identifier after '") + c + "'");
            while (j < s.size() && (std::isalnum((unsigned char)s[j]) || s[j] == '_')) j++;
            out.push_back({Tok::Sigil, s.substr(i, j - i), col});
            i = j;
            continue;
        }
        if (std::isalpha(uc) || c == '_') {
            size_t j = i;
            while (j < s.size() && isIdent(s[j])) j++;
            out.push_back({Tok::Ident, s.substr(i, j - i), col});
            i = j;
            continue;
        }
        if (std::isdigit(uc) || (c == '-' && i + 1 < s.size() && std::isdigit((unsigned char)s[i + 1]))) {
            size_t j = i + (c == '-' ? 1 : 0);
            if (c == '-' || c == '+') j = i + 1;
            if (j + 1 < s.size() && s[j] == '0' && (s[j + 1] == 'x' || s[j + 1] == 'X')) {
                j += 2;
                while (j < s.size() && std::isxdigit((unsigned char)s[j])) j++;
            } else {
                while (j < s.size() && std::isdigit((unsigned char)s[j])) j++;
            }
            if (j < s.size() && (std::isalpha((unsigned char)s[j]) || s[j] == '_'))
                throw ParseError(lineNo, col, "bad numeric literal");
            out.push_back({Tok::Num, s.substr(i, j - i), col});
            i = j;
            continue;
        }
        if (c == '"') {
            size_t j = i + 1;
            while (j < s.size() && s[j] != '"') j++;
            if (j >= s.size()) throw ParseError(lineNo, col, "unterminated string literal");
            out.push_back({Tok::Str, s.substr(i, j - i + 1), col});
            i = j + 1;
            continue;
        }
        if (c == '[') {
            size_t j = i + 1;
            while (j < s.size() && s[j] != ']') j++;
            if (j >= s.size()) throw ParseError(lineNo, col, "unterminated attribute '['");
            std::string a = s.substr(i + 1, j - i - 1);
            size_t a0 = 0, a1 = a.size();
            while (a0 < a1 && std::isspace((unsigned char)a[a0])) a0++;
            while (a1 > a0 && std::isspace((unsigned char)a[a1 - 1])) a1--;
            a = a.substr(a0, a1 - a0);
            if (a.empty()) throw ParseError(lineNo, col, "empty attribute");
            out.push_back({Tok::Attr, a, col});
            i = j + 1;
            continue;
        }
        if (std::string("{}():,=").find(c) != std::string::npos) {
            out.push_back({Tok::Punct, std::string(1, c), col});
            i++;
            continue;
        }
        throw ParseError(lineNo, col, std::string("unexpected character '") + c + "'");
    }
    return out;
}

struct PLine {
    int no;
    std::vector<Tok> toks;
};

inline Type parseTypeTok(const PLine &ln, const Tok &t) {
    Type ty;
    if (t.kind != Tok::Ident || !parseTypeName(t.text, ty))
        throw ParseError(ln.no, t.col, "unknown type '" + t.text + "'");
    return ty;
}

class Parser {
public:
    std::vector<PLine> lines;
    size_t idx = 0;

    static std::vector<PLine> splitLines(const std::string &src) {
        std::vector<PLine> out;
        int no = 0;
        size_t start = 0;
        while (start <= src.size()) {
            size_t nl = src.find('\n', start);
            std::string raw = (nl == std::string::npos) ? src.substr(start) : src.substr(start, nl - start);
            if (!raw.empty() && raw.back() == '\r') raw.pop_back();
            no++;
            auto toks = lexLine(raw, no);
            if (!toks.empty()) out.push_back({no, toks});
            if (nl == std::string::npos) break;
            start = nl + 1;
        }
        return out;
    }

    explicit Parser(const std::string &src) { lines = splitLines(src); }

    void err(const PLine &ln, size_t t, const std::string &m) const {
        int col = t < ln.toks.size() ? ln.toks[t].col : (ln.toks.empty() ? 1 : ln.toks.back().col + (int)ln.toks.back().text.size());
        throw ParseError(ln.no, col, m);
    }
    void expectPunct(const PLine &ln, size_t &p, const std::string &s) const {
        if (p >= ln.toks.size() || ln.toks[p].kind != Tok::Punct || ln.toks[p].text != s)
            err(ln, p, "expected '" + s + "'");
        p++;
    }
    std::vector<Param> parseParams(const PLine &ln, size_t &p, const std::string &close) const {
        std::vector<Param> ps;
        while (p < ln.toks.size() && !(ln.toks[p].kind == Tok::Punct && ln.toks[p].text == close)) {
            if (ln.toks[p].kind != Tok::Sigil || ln.toks[p].text.empty() || ln.toks[p].text[0] != '%')
                err(ln, p, "expected parameter name like %x");
            std::string name = ln.toks[p].text;
            int nameCol = ln.toks[p].col;
            p++;
            expectPunct(ln, p, ":");
            if (p >= ln.toks.size()) err(ln, p, "expected parameter type");
            Type ty = parseTypeTok(ln, ln.toks[p]);
            p++;
            ps.push_back({name, ty, ln.no});
            (void)nameCol;
            if (p < ln.toks.size() && ln.toks[p].kind == Tok::Punct && ln.toks[p].text == ",") p++;
        }
        return ps;
    }
    BlockRef parseBlockRef(const PLine &ln, size_t &p) const {
        if (p >= ln.toks.size() || ln.toks[p].kind != Tok::Sigil ||
            ln.toks[p].text.empty() || ln.toks[p].text[0] != '^')
            err(ln, p, "expected block label like ^entry");
        BlockRef br;
        br.label = ln.toks[p].text;
        p++;
        if (p < ln.toks.size() && ln.toks[p].kind == Tok::Punct && ln.toks[p].text == "(") {
            p++;
            while (p < ln.toks.size() && !(ln.toks[p].kind == Tok::Punct && ln.toks[p].text == ")")) {
                if (ln.toks[p].kind == Tok::Punct && ln.toks[p].text == ",") { p++; continue; }
                if (ln.toks[p].kind != Tok::Sigil || ln.toks[p].text[0] != '%')
                    err(ln, p, "expected value argument in block reference");
                br.args.push_back(ln.toks[p].text);
                p++;
            }
            expectPunct(ln, p, ")");
        }
        return br;
    }

    Module parse() {
        Module m;
        if (lines.empty()) throw ParseError(1, 1, "empty IR input");
        {
            const PLine &ln = lines[idx];
            size_t p = 0;
            if (ln.toks[0].kind != Tok::Ident || ln.toks[0].text != "module") err(ln, 0, "expected 'module'");
            p = 1;
            if (p >= ln.toks.size() || ln.toks[p].kind != Tok::Sigil || ln.toks[p].text[0] != '@')
                err(ln, p, "expected module name like @demo");
            m.name = ln.toks[p].text; p++;
            expectPunct(ln, p, "{");
            if (p != ln.toks.size()) err(ln, p, "unexpected tokens after '{'");
            idx++;
        }
        bool closed = false;
        while (idx < lines.size()) {
            const PLine &ln = lines[idx];
            if (ln.toks[0].kind == Tok::Punct && ln.toks[0].text == "}") {
                if (ln.toks.size() != 1) err(ln, 1, "unexpected tokens after '}'");
                idx++;
                closed = true;
                break;
            }
            if (ln.toks[0].kind == Tok::Ident && ln.toks[0].text == "const") {
                m.consts.push_back(parseConst(ln));
                idx++;
            } else if (ln.toks[0].kind == Tok::Ident && ln.toks[0].text == "func") {
                m.funcs.push_back(parseFunc());
            } else {
                err(ln, 0, "expected 'const', 'func' or '}'");
            }
        }
        if (!closed) throw ParseError(lines.back().no, 1, "missing closing '}' for module");
        if (idx != lines.size()) {
            const PLine &ln = lines[idx];
            err(ln, 0, "unexpected tokens after module closing '}'");
        }
        return m;
    }

    ConstDecl parseConst(const PLine &ln) {
        size_t p = 1;
        if (p >= ln.toks.size() || ln.toks[p].kind != Tok::Sigil || ln.toks[p].text[0] != '@')
            err(ln, p, "expected constant name like @c0");
        ConstDecl c; c.line = ln.no; c.name = ln.toks[p].text; p++;
        expectPunct(ln, p, ":");
        if (p >= ln.toks.size()) err(ln, p, "expected constant type");
        c.type = parseTypeTok(ln, ln.toks[p]); p++;
        expectPunct(ln, p, "=");
        if (p >= ln.toks.size()) err(ln, p, "expected constant literal");
        if (ln.toks[p].kind != Tok::Num && ln.toks[p].kind != Tok::Ident && ln.toks[p].kind != Tok::Str)
            err(ln, p, "expected literal");
        c.literal = ln.toks[p].text; p++;
        if (p != ln.toks.size()) err(ln, p, "unexpected tokens after constant literal");
        return c;
    }

    Function parseFunc() {
        const PLine &hdr = lines[idx];
        Function f; f.line = hdr.no;
        size_t p = 1;
        if (p >= hdr.toks.size() || hdr.toks[p].kind != Tok::Sigil || hdr.toks[p].text[0] != '@')
            err(hdr, p, "expected function name like @main");
        f.name = hdr.toks[p].text; p++;
        expectPunct(hdr, p, "(");
        f.params = parseParams(hdr, p, ")");
        expectPunct(hdr, p, ")");
        expectPunct(hdr, p, "->");
        if (p >= hdr.toks.size()) err(hdr, p, "expected return type");
        f.ret = parseTypeTok(hdr, hdr.toks[p]); p++;
        expectPunct(hdr, p, "{");
        if (p != hdr.toks.size()) err(hdr, p, "unexpected tokens after '{'");
        idx++;
        bool closed = false;
        while (idx < lines.size()) {
            const PLine &ln = lines[idx];
            if (ln.toks[0].kind == Tok::Punct && ln.toks[0].text == "}") {
                if (ln.toks.size() != 1) err(ln, 1, "unexpected tokens after '}'");
                idx++;
                closed = true;
                break;
            }
            if (ln.toks[0].kind == Tok::Sigil && ln.toks[0].text[0] == '^') {
                f.blocks.push_back(parseBlockHeader(ln));
                idx++;
                continue;
            }
            if (f.blocks.empty()) err(ln, 0, "instruction before first block header");
            f.blocks.back().insts.push_back(parseInstr(ln));
            idx++;
        }
        if (!closed) throw ParseError(hdr.no, 1, "missing closing '}' for function " + f.name);
        return f;
    }

    Block parseBlockHeader(const PLine &ln) {
        Block b; b.line = ln.no; b.label = ln.toks[0].text;
        size_t p = 1;
        if (p < ln.toks.size() && ln.toks[p].kind == Tok::Punct && ln.toks[p].text == "(") {
            p++;
            b.params = parseParams(ln, p, ")");
            expectPunct(ln, p, ")");
        }
        expectPunct(ln, p, ":");
        if (p != ln.toks.size()) err(ln, p, "unexpected tokens after block header ':'");
        return b;
    }

    Instr parseInstr(const PLine &ln) {
        Instr in; in.line = ln.no;
        std::vector<Tok> base;
        bool seenAttr = false;
        for (const auto &t : ln.toks) {
            if (t.kind == Tok::Attr) {
                seenAttr = true;
                in.attrs.push_back(t.text);
            } else {
                if (seenAttr) err(ln, (size_t)(&t - &ln.toks[0]), "attribute must be at end of instruction");
                base.push_back(t);
            }
        }
        PLine bl{ln.no, base};
        if (base.empty()) err(bl, 0, "empty instruction");
        size_t p = 0;
        int opCol = base[0].col;
        if (base[0].kind == Tok::Sigil && base[0].text[0] == '%') {
            in.result = base[0].text;
            p = 1;
            expectPunct(bl, p, ":");
            if (p >= base.size()) err(bl, p, "expected result type");
            in.type = parseTypeTok(bl, base[p]); p++;
            expectPunct(bl, p, "=");
            if (p >= base.size() || base[p].kind != Tok::Ident) err(bl, p, "expected op name");
            in.op = base[p].text; opCol = base[p].col; p++;
        } else if (base[0].kind == Tok::Ident) {
            in.op = base[0].text; p = 1;
        } else {
            err(bl, 0, "expected instruction op or result name");
        }
        if (isTerminator(in.op)) {
            if (!in.result.empty()) err(bl, 0, "terminator '" + in.op + "' cannot define a result");
            if (in.op == "ret") {
                if (p < base.size()) {
                    if (p + 1 != base.size()) err(bl, p + 1, "ret takes zero or one operand");
                    if (base[p].kind != Tok::Sigil) err(bl, p, "ret operand must be a value");
                    in.args.push_back(base[p].text); p++;
                }
            } else { // br
                if (p < base.size() && base[p].kind == Tok::Sigil && base[p].text[0] == '^') {
                    in.targets.push_back(parseBlockRef(bl, p));
                    if (p != base.size()) err(bl, p, "unexpected tokens after branch target");
                } else {
                    if (p >= base.size() || base[p].kind != Tok::Sigil)
                        err(bl, p, "conditional br expects condition value");
                    in.args.push_back(base[p].text); p++;
                    if (p < base.size() && base[p].kind == Tok::Punct && base[p].text == ",") p++;
                    if (p >= base.size()) err(bl, p, "expected true branch target");
                    in.targets.push_back(parseBlockRef(bl, p));
                    if (p < base.size() && base[p].kind == Tok::Punct && base[p].text == ",") p++;
                    if (p >= base.size()) err(bl, p, "expected false branch target");
                    in.targets.push_back(parseBlockRef(bl, p));
                    if (p != base.size()) err(bl, p, "unexpected tokens after conditional branch");
                }
            }
            return in;
        }
        if (in.result.empty()) err(bl, 0, "non-terminator op '" + in.op + "' requires a result");
        const OpSig *sig = findOp(in.op);
        if (!sig) err(bl, 0, "unknown op '" + in.op + "'");
        while (p < base.size()) {
            if (base[p].kind == Tok::Punct && base[p].text == ",") { p++; continue; }
            if (base[p].kind != Tok::Sigil && base[p].kind != Tok::Num && base[p].kind != Tok::Ident)
                err(bl, p, "bad operand token '" + base[p].text + "'");
            in.args.push_back(base[p].text);
            p++;
        }
        int n = (int)in.args.size();
        if (n < sig->minArgs || n > sig->maxArgs) {
            std::ostringstream m;
            m << "op '" << in.op << "' expects ";
            if (sig->minArgs == sig->maxArgs) m << sig->minArgs;
            else m << sig->minArgs << ".." << sig->maxArgs;
            m << " operands, got " << n;
            err(bl, 0, m.str());
        }
        (void)opCol;
        return in;
    }
};

inline Module parseModule(const std::string &src) { return Parser(src).parse(); }

// ============================================================================
// Printer
// ============================================================================
inline std::string printModule(const Module &m) {
    std::ostringstream o;
    o << "module " << m.name << " {\n";
    for (const auto &c : m.consts) {
        o << "  const " << c.name << " : " << typeName(c.type) << " = " << c.literal << "\n";
    }
    for (const auto &f : m.funcs) {
        o << "\n  func " << f.name << "(";
        for (size_t i = 0; i < f.params.size(); i++) {
            if (i) o << ", ";
            o << f.params[i].name << ": " << typeName(f.params[i].type);
        }
        o << ") -> " << typeName(f.ret) << " {\n";
        for (const auto &b : f.blocks) {
            o << "  " << b.label;
            if (!b.params.empty()) {
                o << "(";
                for (size_t i = 0; i < b.params.size(); i++) {
                    if (i) o << ", ";
                    o << b.params[i].name << ": " << typeName(b.params[i].type);
                }
                o << ")";
            }
            o << ":\n";
            for (const auto &in : b.insts) {
                o << "    ";
                if (!in.result.empty())
                    o << in.result << ": " << typeName(in.type) << " = ";
                o << in.op;
                if (in.op == "br") {
                    if (in.targets.size() == 1) {
                        auto pr = [&](const BlockRef &br) {
                            o << " " << br.label;
                            if (!br.args.empty()) {
                                o << "(";
                                for (size_t i = 0; i < br.args.size(); i++) { if (i) o << ", "; o << br.args[i]; }
                                o << ")";
                            }
                        };
                        pr(in.targets[0]);
                    } else {
                        if (!in.args.empty()) o << " " << in.args[0] << ",";
                        if (in.targets.size() > 0) {
                            auto pr = [&](const BlockRef &br) {
                                o << " " << br.label;
                                if (!br.args.empty()) {
                                    o << "(";
                                    for (size_t i = 0; i < br.args.size(); i++) { if (i) o << ", "; o << br.args[i]; }
                                    o << ")";
                                }
                            };
                            pr(in.targets[0]);
                            if (in.targets.size() > 1) { o << ","; pr(in.targets[1]); }
                        }
                    }
                } else {
                    for (size_t i = 0; i < in.args.size(); i++) {
                        if (i) o << ",";
                        o << " " << in.args[i];
                    }
                }
                for (const auto &a : in.attrs) o << " [" << a << "]";
                o << "\n";
            }
        }
        o << "  }\n";
    }
    o << "}\n";
    return o.str();
}

// ============================================================================
// Verifier
// ============================================================================
struct DefLoc {
    Type type = Type::Void;
    int block = -1;
    int pos = -1; // -1 = parameter
    int line = 0;
};

inline bool validLiteral(Type t, const std::string &lit, std::string &why) {
    if (t == Type::Bool) {
        if (lit != "true" && lit != "false") { why = "bool literal must be true or false"; return false; }
        return true;
    }
    if (t == Type::I64) {
        try {
            size_t pos = 0;
            (void)std::stoll(lit, &pos, 0);
            if (pos != lit.size()) { why = "bad i64 literal '" + lit + "'"; return false; }
            return true;
        } catch (...) { why = "bad i64 literal '" + lit + "'"; return false; }
    }
    if (t == Type::BigInt) {
        try { BigInt b(lit); (void)b; return true; }
        catch (...) { why = "bad bigint literal '" + lit + "'"; return false; }
    }
    if (t == Type::Limb) {
        if (lit.empty()) { why = "empty limb literal"; return false; }
        for (char c : lit) if (!std::isdigit((unsigned char)c)) { why = "limb literal must be decimal digits"; return false; }
        return true;
    }
    why = "type " + std::string(typeName(t)) + " cannot have a literal constant";
    return false;
}

inline std::vector<std::string> verifyModuleDetailed(const Module &m) {
    std::vector<std::string> errs;
    auto add = [&](int line, const std::string &msg) {
        errs.push_back("IR verify error at line " + std::to_string(line) + ": " + msg);
    };
    if (m.name.empty() || m.name[0] != '@') add(1, "module name must start with '@'");
    std::map<std::string, const ConstDecl *> consts;
    for (const auto &c : m.consts) {
        if (c.name.empty() || c.name[0] != '@') add(c.line, "constant name must start with '@'");
        else if (consts.count(c.name)) add(c.line, "duplicate constant definition " + c.name);
        else consts[c.name] = &c;
        std::string why;
        if (!validLiteral(c.type, c.literal, why)) add(c.line, "constant " + c.name + ": " + why);
    }
    std::set<std::string> funcNames;
    for (const auto &f : m.funcs) {
        if (f.name.empty() || f.name[0] != '@') add(f.line, "function name must start with '@'");
        else if (funcNames.count(f.name)) add(f.line, "duplicate function definition " + f.name);
        else funcNames.insert(f.name);
        if (f.blocks.empty()) { add(f.line, "function " + f.name + " has no blocks"); continue; }
        if (f.blocks[0].label != "^entry") add(f.blocks[0].line, "first block must be named ^entry");
        if (!f.blocks[0].params.empty()) add(f.blocks[0].line, "entry block must not declare block parameters");

        std::map<std::string, int> labelIdx;
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            const auto &b = f.blocks[bi];
            if (b.label.empty() || b.label[0] != '^') add(b.line, "block label must start with '^'");
            else if (labelIdx.count(b.label)) add(b.line, "duplicate block label " + b.label);
            else labelIdx[b.label] = (int)bi;
        }
        // SSA definitions (function params + block params + instruction results)
        std::map<std::string, DefLoc> defs;
        auto define = [&](const std::string &name, const DefLoc &d, int line) {
            if (name.empty() || name[0] != '%') { add(line, "SSA value name must start with '%': " + name); return; }
            if (defs.count(name)) { add(line, "duplicate SSA definition " + name + " (previous line " + std::to_string(defs[name].line) + ")"); return; }
            defs[name] = d;
        };
        for (const auto &p : f.params) define(p.name, {p.type, 0, -1, p.line}, p.line);
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            const auto &b = f.blocks[bi];
            for (const auto &p : b.params) define(p.name, {p.type, (int)bi, -1, p.line}, p.line);
            for (size_t ii = 0; ii < b.insts.size(); ii++) {
                const auto &in = b.insts[ii];
                if (!in.result.empty()) define(in.result, {in.type, (int)bi, (int)ii, in.line}, in.line);
                else if (!isTerminator(in.op)) add(in.line, "op '" + in.op + "' must define a result");
            }
        }
        // CFG
        std::vector<std::vector<int>> succ(f.blocks.size()), pred(f.blocks.size());
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            const auto &b = f.blocks[bi];
            if (b.insts.empty()) { add(b.line, "block " + b.label + " is empty (missing terminator)"); continue; }
            bool termSeen = false;
            for (size_t ii = 0; ii < b.insts.size(); ii++) {
                const auto &in = b.insts[ii];
                if (termSeen) add(in.line, "instruction after terminator in block " + b.label);
                if (!isTerminator(in.op) && findOp(in.op) == nullptr) add(in.line, "unknown op '" + in.op + "'");
                if (isTerminator(in.op)) {
                    if (!in.result.empty()) add(in.line, "terminator '" + in.op + "' cannot define result " + in.result);
                    termSeen = true;
                    if (in.op == "br") {
                        if (in.targets.size() != 1 && in.targets.size() != 2) add(in.line, "br must have 1 or 2 targets");
                        for (const auto &t : in.targets) {
                            auto it = labelIdx.find(t.label);
                            if (it == labelIdx.end()) add(in.line, "branch to undefined block " + t.label);
                            else { succ[bi].push_back(it->second); pred[it->second].push_back((int)bi); }
                        }
                    }
                }
            }
            if (!termSeen) add(b.line, "block " + b.label + " has no terminator (ret/br)");
        }
        // Reachability
        std::vector<bool> reach(f.blocks.size(), false);
        if (!f.blocks.empty()) {
            std::vector<int> stack = {0};
            reach[0] = true;
            while (!stack.empty()) {
                int u = stack.back(); stack.pop_back();
                for (int v : succ[u]) if (!reach[v]) { reach[v] = true; stack.push_back(v); }
            }
        }
        for (size_t bi = 1; bi < f.blocks.size(); bi++)
            if (!reach[bi]) add(f.blocks[bi].line, "unreachable block " + f.blocks[bi].label);
        // Dominators over reachable blocks
        std::vector<std::set<int>> dom(f.blocks.size());
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            if (!reach[bi]) continue;
            if (bi == 0) dom[bi].insert(0);
            else for (size_t k = 0; k < f.blocks.size(); k++) if (reach[k]) dom[bi].insert((int)k);
        }
        bool changed = true;
        while (changed) {
            changed = false;
            for (size_t bi = 1; bi < f.blocks.size(); bi++) {
                if (!reach[bi]) continue;
                std::set<int> nd;
                bool first = true;
                for (int p : pred[bi]) {
                    if (!reach[p]) continue;
                    if (first) { nd = dom[p]; first = false; }
                    else {
                        std::set<int> inter;
                        for (int x : nd) if (dom[p].count(x)) inter.insert(x);
                        nd.swap(inter);
                    }
                }
                nd.insert((int)bi);
                if (nd != dom[bi]) { dom[bi] = nd; changed = true; }
            }
        }
        auto lookupUse = [&](const std::string &tok, int bi, int pos, int line, const std::string &ctx, Type &outTy) -> bool {
            if (tok.empty()) return false;
            if (tok[0] == '@') {
                auto it = consts.find(tok);
                if (it == consts.end()) { add(line, "undefined constant " + tok + " in " + ctx); return false; }
                outTy = it->second->type;
                return true;
            }
            if (tok[0] == '%') {
                auto it = defs.find(tok);
                if (it == defs.end()) { add(line, "undefined value " + tok + " in " + ctx); return false; }
                const DefLoc &d = it->second;
                if (d.block == bi) {
                    if (d.pos >= pos) { add(line, "use before definition of " + tok + " in " + ctx); return false; }
                } else {
                    if (d.block < 0 || d.block >= (int)dom.size() || !dom[bi].count(d.block)) {
                        add(line, "dominance violation: " + tok + " defined in " + f.blocks[d.block].label +
                                     " does not dominate use in " + f.blocks[bi].label + " (" + ctx + ")");
                        return false;
                    }
                }
                outTy = d.type;
                return true;
            }
            add(line, "unexpected literal operand '" + tok + "' in " + ctx);
            return false;
        };
        // Type-check each instruction
        for (size_t bi = 0; bi < f.blocks.size(); bi++) {
            const auto &b = f.blocks[bi];
            for (size_t ii = 0; ii < b.insts.size(); ii++) {
                const auto &in = b.insts[ii];
                std::set<std::string> attrSeen;
                for (const auto &a : in.attrs) {
                    if (!isAllowedAttr(a)) add(in.line, "unknown attribute '" + a + "'");
                    if (!attrSeen.insert(a).second) add(in.line, "duplicate attribute '" + a + "'");
                }
                if (in.op == "ret") {
                    if (f.ret == Type::Void) {
                        if (!in.args.empty()) add(in.line, "void function must use bare 'ret'");
                    } else {
                        if (in.args.size() != 1) { add(in.line, "ret expects 1 value for return type " + std::string(typeName(f.ret))); continue; }
                        Type ty;
                        if (lookupUse(in.args[0], (int)bi, (int)ii, in.line, "ret", ty) && ty != f.ret)
                            add(in.line, std::string("ret type mismatch: expected ") + typeName(f.ret) + ", got " + typeName(ty));
                    }
                    continue;
                }
                if (in.op == "br") {
                    if (in.targets.size() == 1) {
                        if (!in.args.empty()) add(in.line, "unconditional br takes no condition operand");
                    } else if (in.targets.size() == 2) {
                        if (in.args.size() != 1) { add(in.line, "conditional br expects 1 condition operand"); }
                        else {
                            Type ty;
                            if (lookupUse(in.args[0], (int)bi, (int)ii, in.line, "br condition", ty) && ty != Type::Bool)
                                add(in.line, std::string("br condition must be bool, got ") + typeName(ty));
                        }
                    } else add(in.line, "br must have 1 or 2 targets");
                    for (const auto &t : in.targets) {
                        auto it = labelIdx.find(t.label);
                        if (it == labelIdx.end()) continue;
                        const Block &tb = f.blocks[it->second];
                        if (t.args.size() != tb.params.size()) {
                            add(in.line, "block " + t.label + " expects " + std::to_string(tb.params.size()) +
                                         " arguments, got " + std::to_string(t.args.size()));
                            continue;
                        }
                        for (size_t k = 0; k < t.args.size(); k++) {
                            Type ty;
                            if (lookupUse(t.args[k], (int)bi, (int)ii, in.line, "branch to " + t.label, ty) && ty != tb.params[k].type) {
                                add(in.line, "block argument type mismatch for " + t.label + " param " +
                                             tb.params[k].name + ": expected " + typeName(tb.params[k].type) +
                                             ", got " + typeName(ty));
                            }
                        }
                    }
                    continue;
                }
                const OpSig *sig = findOp(in.op);
                if (!sig) continue; // unknown op already reported
                if (in.type != sig->ret) add(in.line, std::string("result type mismatch for ") + in.op + " on " + in.result +
                                                       ": declared " + typeName(in.type) + ", op returns " + typeName(sig->ret));
                if (sig->literalArgs) {
                    if (in.args.size() != 1) continue;
                    const std::string &lit = in.args[0];
                    if (!lit.empty() && (lit[0] == '%' || lit[0] == '@')) {
                        add(in.line, "op '" + in.op + "' expects a literal, got operand " + lit);
                    } else {
                        std::string why;
                        if (!validLiteral(sig->ret, lit, why)) add(in.line, "op '" + in.op + "': " + why);
                    }
                    continue;
                }
                for (size_t k = 0; k < in.args.size(); k++) {
                    Type ty;
                    if (!lookupUse(in.args[k], (int)bi, (int)ii, in.line, in.op, ty)) continue;
                    Type want = sig->nArgTypes == 1 && sig->minArgs == 2 ? sig->argTypes[0]
                              : sig->argTypes[std::min<int>((int)k, sig->nArgTypes - 1)];
                    if (ty != want) {
                        add(in.line, "operand type mismatch in " + in.op + " arg " + std::to_string(k) +
                                     ": expected " + typeName(want) + ", got " + typeName(ty));
                    }
                }
            }
        }
    }
    return errs;
}

inline std::string verifyModule(const Module &m) {
    auto e = verifyModuleDetailed(m);
    return e.empty() ? std::string() : e[0];
}

// ============================================================================
// Builder API (IR-04)
// ============================================================================
inline std::string withSigil(const std::string &s, char sig) {
    if (!s.empty() && s[0] == sig) return s;
    return std::string(1, sig) + s;
}

class Builder {
public:
    Module mod;
    std::string curFunc;
    size_t curBlock = 0;
    std::map<std::string, int> funcIdx;
    int tmpCounter = 0;

    explicit Builder(const std::string &modName = "demo") { mod.name = withSigil(modName, '@'); }

    void addConst(const std::string &name, Type ty, const std::string &literal) {
        ConstDecl c; c.name = withSigil(name, '@'); c.type = ty; c.literal = literal;
        mod.consts.push_back(c);
    }
    Function *cur() {
        for (auto &f : mod.funcs) if (f.name == curFunc) return &f;
        return nullptr;
    }
    void beginFunction(const std::string &name, const std::vector<Param> &params, Type ret) {
        Function f; f.name = withSigil(name, '@'); f.params = params; f.ret = ret;
        for (auto &p : f.params) p.name = withSigil(p.name, '%');
        mod.funcs.push_back(f);
        curFunc = f.name;
        curBlock = 0;
        tmpCounter = 0;
    }
    void addBlock(const std::string &label, const std::vector<Param> &params = {}) {
        Function *f = cur();
        if (!f) throw std::runtime_error("Builder: no current function");
        Block b; b.label = withSigil(label, '^'); b.params = params;
        for (auto &p : b.params) p.name = withSigil(p.name, '%');
        f->blocks.push_back(b);
        curBlock = f->blocks.size() - 1;
    }
    void setBlock(const std::string &label) {
        Function *f = cur();
        if (!f) throw std::runtime_error("Builder: no current function");
        std::string l = withSigil(label, '^');
        for (size_t i = 0; i < f->blocks.size(); i++) if (f->blocks[i].label == l) { curBlock = i; return; }
        throw std::runtime_error("Builder: no such block " + l);
    }
    std::string freshName() {
        Function *f = cur();
        std::set<std::string> used;
        if (f) {
            for (const auto &p : f->params) used.insert(p.name);
            for (const auto &b : f->blocks) {
                for (const auto &p : b.params) used.insert(p.name);
                for (const auto &in : b.insts) if (!in.result.empty()) used.insert(in.result);
            }
        }
        while (true) {
            std::string n = "%t" + std::to_string(tmpCounter++);
            if (!used.count(n)) return n;
        }
    }
    std::string emit(const std::string &op, const std::vector<std::string> &args, Type retTy,
                     const std::vector<std::string> &attrs = {}) {
        Function *f = cur();
        if (!f || f->blocks.empty()) throw std::runtime_error("Builder: no active block");
        Instr in; in.result = freshName(); in.type = retTy; in.op = op; in.args = args; in.attrs = attrs;
        f->blocks[curBlock].insts.push_back(in);
        return in.result;
    }
    void emitRet(const std::string &val) {
        Function *f = cur();
        Instr in; in.op = "ret"; if (!val.empty()) in.args.push_back(val);
        f->blocks[curBlock].insts.push_back(in);
    }
    void emitBr(const std::string &label, const std::vector<std::string> &args = {}) {
        Function *f = cur();
        Instr in; in.op = "br"; BlockRef t; t.label = withSigil(label, '^'); t.args = args;
        in.targets.push_back(t);
        f->blocks[curBlock].insts.push_back(in);
    }
    void emitCondBr(const std::string &cond, const std::string &tl, const std::vector<std::string> &targs,
                    const std::string &fl, const std::vector<std::string> &fargs) {
        Function *f = cur();
        Instr in; in.op = "br"; in.args.push_back(cond);
        BlockRef a; a.label = withSigil(tl, '^'); a.args = targs;
        BlockRef b; b.label = withSigil(fl, '^'); b.args = fargs;
        in.targets.push_back(a); in.targets.push_back(b);
        f->blocks[curBlock].insts.push_back(in);
    }
    std::string bigintConst(const std::string &lit) { return emit("bigint.const", {lit}, Type::BigInt); }
    std::string i64Const(long long v) { return emit("i64.const", {std::to_string(v)}, Type::I64); }
    std::string bigintAdd(const std::string &a, const std::string &b) { return emit("bigint.add", {a, b}, Type::BigInt); }
    std::string bigintSub(const std::string &a, const std::string &b) { return emit("bigint.sub", {a, b}, Type::BigInt); }
    std::string bigintMul(const std::string &a, const std::string &b) { return emit("bigint.mul", {a, b}, Type::BigInt); }
    std::string bigintMod(const std::string &a, const std::string &b) { return emit("bigint.mod", {a, b}, Type::BigInt); }
    std::string bigintPowmod(const std::string &a, const std::string &b, const std::string &m) {
        return emit("bigint.powmod", {a, b, m}, Type::BigInt);
    }
    std::string bigintShl(const std::string &a, const std::string &k) { return emit("bigint.shl", {a, k}, Type::BigInt); }
    std::string bigintCmp(const std::string &a, const std::string &b) { return emit("bigint.cmp", {a, b}, Type::I64); }
    std::string dump() const { return printModule(mod); }
};

// ============================================================================
// Host evaluator (single-block straight-line functions)
// ============================================================================
struct Value {
    Type type = Type::Void;
    BigInt bi;
    long long i64 = 0;
    bool b = false;
    std::string str() const {
        if (type == Type::BigInt) return bi.toDec();
        if (type == Type::I64) return std::to_string(i64);
        if (type == Type::Bool) return b ? "true" : "false";
        return "?";
    }
};

inline long long parseI64Literal(const std::string &s) {
    size_t pos = 0;
    long long v = std::stoll(s, &pos, 0);
    if (pos != s.size()) throw std::runtime_error("bad i64 literal " + s);
    return v;
}

inline Value evalModule(const Module &m, const std::string &funcName, std::string &err) {
    const Function *fn = nullptr;
    for (const auto &f : m.funcs) if (f.name == withSigil(funcName, '@')) fn = &f;
    if (!fn) { err = "eval: function not found: " + funcName; return {}; }
    if (!fn->params.empty()) { err = "eval: function parameters are not supported (no runtime input binding)"; return {}; }
    if (fn->blocks.size() != 1) { err = "eval: only single-block functions are supported"; return {}; }
    const Block &b = fn->blocks[0];
    std::map<std::string, Value> vals;
    std::map<std::string, Value> consts;
    try {
        for (const auto &c : m.consts) {
            Value v; v.type = c.type;
            if (c.type == Type::BigInt) v.bi = BigInt(c.literal);
            else if (c.type == Type::I64) v.i64 = parseI64Literal(c.literal);
            else if (c.type == Type::Bool) v.b = (c.literal == "true");
            else { err = "eval: unsupported constant type for " + c.name; return {}; }
            consts[c.name] = v;
        }
        auto get = [&](const std::string &tok) -> Value {
            if (tok[0] == '@') {
                auto it = consts.find(tok);
                if (it == consts.end()) throw std::runtime_error("undefined constant " + tok);
                return it->second;
            }
            auto it = vals.find(tok);
            if (it == vals.end()) throw std::runtime_error("undefined value " + tok);
            return it->second;
        };
        for (const auto &in : b.insts) {
            Value r;
            if (in.op == "ret") {
                if (in.args.empty()) { r.type = Type::Void; return r; }
                return get(in.args[0]);
            }
            if (in.op == "br") { err = "eval: branches are not supported by host evaluator"; return {}; }
            if (in.op == "bigint.const") { r.type = Type::BigInt; r.bi = BigInt(in.args.at(0)); }
            else if (in.op == "i64.const") { r.type = Type::I64; r.i64 = parseI64Literal(in.args.at(0)); }
            else if (in.op == "bool.const") { r.type = Type::Bool; r.b = in.args.at(0) == "true"; }
            else if (in.op == "limb.const") { r.type = Type::Limb; r.bi = BigInt(in.args.at(0)); }
            else if (in.op == "i64.add") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = (long long)((unsigned long long)a.i64 + (unsigned long long)c.i64); }
            else if (in.op == "i64.sub") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = (long long)((unsigned long long)a.i64 - (unsigned long long)c.i64); }
            else if (in.op == "i64.mul") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = (long long)((unsigned long long)a.i64 * (unsigned long long)c.i64); }
            else if (in.op == "i64.div") { Value a = get(in.args[0]), c = get(in.args[1]); if (c.i64 == 0) throw std::runtime_error("i64 division by zero"); if (c.i64 == -1) { r.i64 = (long long)(0ULL - (unsigned long long)a.i64); } else r.i64 = a.i64 / c.i64; r.type = Type::I64; }
            else if (in.op == "i64.mod") { Value a = get(in.args[0]), c = get(in.args[1]); if (c.i64 == 0) throw std::runtime_error("i64 mod by zero"); if (c.i64 == -1) r.i64 = 0; else r.i64 = a.i64 % c.i64; r.type = Type::I64; }
            else if (in.op == "i64.and") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = a.i64 & c.i64; }
            else if (in.op == "i64.or") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = a.i64 | c.i64; }
            else if (in.op == "i64.xor") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = a.i64 ^ c.i64; }
            else if (in.op == "i64.shl") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = (long long)((unsigned long long)a.i64 << ((unsigned)c.i64 & 63)); }
            else if (in.op == "i64.shr") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = (long long)(a.i64 >> ((unsigned)c.i64 & 63)); }
            else if (in.op == "i64.eq") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::Bool; r.b = a.i64 == c.i64; }
            else if (in.op == "i64.lt") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::Bool; r.b = a.i64 < c.i64; }
            else if (in.op == "bool.and") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::Bool; r.b = a.b && c.b; }
            else if (in.op == "bool.or") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::Bool; r.b = a.b || c.b; }
            else if (in.op == "bool.xor") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::Bool; r.b = a.b != c.b; }
            else if (in.op == "bool.not") { Value a = get(in.args[0]); r.type = Type::Bool; r.b = !a.b; }
            else if (in.op == "bigint.add") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::BigInt; r.bi = gjbin::add(a.bi, c.bi); }
            else if (in.op == "bigint.sub") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::BigInt; r.bi = gjbin::sub(a.bi, c.bi); }
            else if (in.op == "bigint.mul") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::BigInt; r.bi = gjbin::mul(a.bi, c.bi); }
            else if (in.op == "bigint.div") { Value a = get(in.args[0]), c = get(in.args[1]); if (c.bi.isZero()) throw std::runtime_error("bigint division by zero"); r.type = Type::BigInt; r.bi = gjbin::div(a.bi, c.bi); }
            else if (in.op == "bigint.mod") { Value a = get(in.args[0]), c = get(in.args[1]); if (c.bi.isZero()) throw std::runtime_error("bigint mod by zero"); r.type = Type::BigInt; r.bi = gjbin::mod(a.bi, c.bi); }
            else if (in.op == "bigint.gcd") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::BigInt; r.bi = gjbin::gcd(a.bi, c.bi); }
            else if (in.op == "bigint.neg") { Value a = get(in.args[0]); r.type = Type::BigInt; r.bi = gjbin::negate(a.bi); }
            else if (in.op == "bigint.powmod" || in.op == "bigint.mont_powmod") {
                Value a = get(in.args[0]), e = get(in.args[1]), mod = get(in.args[2]);
                if (mod.bi.isZero()) throw std::runtime_error("powmod modulus is zero");
                r.type = Type::BigInt; r.bi = gjbin::powMod(a.bi, e.bi, mod.bi);
            }
            else if (in.op == "bigint.shl" || in.op == "bigint.shr") {
                Value a = get(in.args[0]), k = get(in.args[1]);
                if (k.i64 < 0) throw std::runtime_error("negative shift count");
                if (k.i64 > 1000000) throw std::runtime_error("shift count too large");
                r.type = Type::BigInt; r.bi = a.bi;
                if (in.op == "bigint.shl") r.bi.shlBitsInPlace((size_t)k.i64);
                else r.bi.shrBitsInPlace((size_t)k.i64);
            }
            else if (in.op == "bigint.cmp") { Value a = get(in.args[0]), c = get(in.args[1]); r.type = Type::I64; r.i64 = gjbin::cmp(a.bi, c.bi); }
            else if (in.op == "bigint.add_chain") {
                r.type = Type::BigInt; r.bi = BigInt(0);
                for (const auto &a : in.args) r.bi = gjbin::add(r.bi, get(a).bi);
            }
            else { err = "eval: unsupported op '" + in.op + "'"; return {}; }
            if (!in.result.empty()) vals[in.result] = r;
        }
        err = "eval: fell off end of block (missing ret)";
        return {};
    } catch (const std::exception &ex) {
        err = std::string("eval exception: ") + ex.what();
        return {};
    }
}

inline std::string evalToDec(const Module &m, const std::string &funcName, std::string &err) {
    Value v = evalModule(m, funcName, err);
    if (!err.empty()) return "";
    if (v.type != Type::BigInt) { err = "eval: return value is not bigint"; return ""; }
    return v.bi.toDec();
}

// ============================================================================
// Passes IR-06..IR-11
// ============================================================================
#ifndef GJ_IR_MUL_SCHOOL_MAX_BITS
#define GJ_IR_MUL_SCHOOL_MAX_BITS 1024
#endif
#ifndef GJ_IR_MUL_KARA_MAX_BITS
#define GJ_IR_MUL_KARA_MAX_BITS 4096
#endif
#ifndef GJ_IR_MUL_TOOM_MAX_BITS
#define GJ_IR_MUL_TOOM_MAX_BITS 16384
#endif

enum class MulStrategy { School = 0, Karatsuba = 1, Toom = 2, FFT = 3 };
inline const char *mulStrategyName(MulStrategy s) {
    switch (s) {
        case MulStrategy::School: return "school";
        case MulStrategy::Karatsuba: return "karatsuba";
        case MulStrategy::Toom: return "toom";
        case MulStrategy::FFT: return "fft";
    }
    return "school";
}
inline bool parseMulStrategy(const std::string &s, MulStrategy &out) {
    if (s == "school") { out = MulStrategy::School; return true; }
    if (s == "kara" || s == "karatsuba") { out = MulStrategy::Karatsuba; return true; }
    if (s == "toom") { out = MulStrategy::Toom; return true; }
    if (s == "fft") { out = MulStrategy::FFT; return true; }
    return false;
}

struct ThresholdConfig {
    int schoolMaxBits = GJ_IR_MUL_SCHOOL_MAX_BITS;
    int karaMaxBits = GJ_IR_MUL_KARA_MAX_BITS;
    int toomMaxBits = GJ_IR_MUL_TOOM_MAX_BITS;
    int targetBits = 64;
    int cacheKB = 512;
    int overrideStrategy = -1; // -1 auto, else MulStrategy value
    int defaultBits = 256;     // unknown (non-const) operand width assumption
};
inline MulStrategy decideMulStrategy(int width, const ThresholdConfig &cfg, std::string &reason) {
    std::ostringstream why;
    why << "width=" << width << " target=" << cfg.targetBits << " cacheKB=" << cfg.cacheKB;
    if (cfg.overrideStrategy >= 0 && cfg.overrideStrategy <= 3) {
        reason = why.str() + " override=" + mulStrategyName((MulStrategy)cfg.overrideStrategy);
        return (MulStrategy)cfg.overrideStrategy;
    }
    int school = cfg.schoolMaxBits, kara = cfg.karaMaxBits, toom = cfg.toomMaxBits;
    if (cfg.targetBits <= 32) {
        toom = std::min(toom, kara);
        why << " target<=32_cap_toom";
    }
    if (cfg.cacheKB > 0 && cfg.cacheKB < 256) {
        toom = std::min(toom, kara);
        why << " cache<256KB_disable_toom";
    }
    if (width <= school) { reason = why.str() + " <=schoolMax(" + std::to_string(school) + ")"; return MulStrategy::School; }
    if (width <= kara) { reason = why.str() + " <=karaMax(" + std::to_string(kara) + ")"; return MulStrategy::Karatsuba; }
    if (width <= toom) { reason = why.str() + " <=toomMax(" + std::to_string(toom) + ")"; return MulStrategy::Toom; }
    reason = why.str() + " >toomMax(" + std::to_string(toom) + ") -> fft";
    return MulStrategy::FFT;
}

struct MulDecision {
    std::string func;
    std::string result;
    int bits = 0;
    MulStrategy strategy = MulStrategy::School;
    std::string reason;
    int line = 0;
};
struct NttPlan {
    std::string func;
    std::string result;
    bool useNtt = false;
    size_t nttLen = 0;
    size_t twiddleEntries = 0;
    size_t constPoolAdd = 0;
    MulStrategy fallback = MulStrategy::Karatsuba;
    std::string reason;
    int line = 0;
};
struct NttConfig {
    int minBits = 2048;
    size_t maxDim = 8192;
    size_t constPoolCapacity = 65536;
};
struct LayoutConfig {
    int limbBits = 64;
    bool littleEndian = true;
    int alignBytes = 8;
    int blocking = 64;
    int cacheKB = 512;
};
struct LayoutDecision {
    int limbBits = 64;
    bool littleEndian = true;
    int alignBytes = 8;
    int blocking = 64;
    bool fallback = false;
    std::string reason;
};
struct PassOptions {
    ThresholdConfig thr;
    bool enableCarryFusion = true;
    bool enableMontgomery = true;
    bool montAvailable = false; // no dedicated OP_MONT in v0.3 L3
    bool enableNtt = true;
    NttConfig ntt;
    LayoutConfig layout;
    int parallelMinBits = 2048;
    bool enableParallel = true;
};
struct PassReport {
    std::vector<std::string> lines;
    std::vector<MulDecision> mulDecisions;
    std::vector<NttPlan> nttPlans;
    LayoutDecision layoutDecision;
    int carryChains = 0;
    int carryRemoved = 0;
    int montRecognized = 0;
    int montCombo = 0;
    int montHw = 0;
    int nttPlanned = 0;
    int nttFallback = 0;
    int parallelMarked = 0;
};

inline int bigintLiteralBits(const std::string &lit, int fallback) {
    try {
        BigInt b(lit);
        size_t bl = b.bitLength();
        return bl == 0 ? 1 : (int)bl;
    } catch (...) { return fallback; }
}
inline int valueBitLen(const std::string &tok, const Module &m, const Function &f, const ThresholdConfig &cfg) {
    if (!tok.empty() && tok[0] == '@') {
        for (const auto &c : m.consts) if (c.name == tok) return bigintLiteralBits(c.literal, cfg.defaultBits);
        return cfg.defaultBits;
    }
    if (!tok.empty() && tok[0] == '%') {
        for (const auto &b : f.blocks)
            for (const auto &in : b.insts)
                if (in.result == tok) {
                    if (in.op == "bigint.const" && !in.args.empty()) return bigintLiteralBits(in.args[0], cfg.defaultBits);
                    if (in.op == "i64.const" && !in.args.empty()) return 64;
                    return cfg.defaultBits;
                }
    }
    return bigintLiteralBits(tok, cfg.defaultBits);
}
inline const MulDecision *findMulDecision(const PassReport &rep, const std::string &func, const std::string &result) {
    for (const auto &d : rep.mulDecisions)
        if (d.func == func && d.result == result) return &d;
    return nullptr;
}
inline const NttPlan *findNttPlan(const PassReport &rep, const std::string &func, const std::string &result) {
    for (const auto &p : rep.nttPlans)
        if (p.func == func && p.result == result) return &p;
    return nullptr;
}
inline bool hasAttr(const Instr &in, const std::string &a) {
    for (const auto &x : in.attrs) if (x == a) return true;
    return false;
}

inline void passThreshold(Module &m, const PassOptions &opt, PassReport &rep) {
    rep.lines.push_back("[pass] threshold-analysis begin");
    for (const auto &f : m.funcs) {
        for (const auto &b : f.blocks) {
            for (const auto &in : b.insts) {
                if (in.op != "bigint.mul") continue;
                int wa = valueBitLen(in.args[0], m, f, opt.thr);
                int wb = valueBitLen(in.args[1], m, f, opt.thr);
                int bits = std::max(wa, wb);
                std::string reason;
                MulStrategy s = decideMulStrategy(bits, opt.thr, reason);
                rep.mulDecisions.push_back({f.name, in.result, bits, s, reason, in.line});
                std::ostringstream o;
                o << "[threshold] func=" << f.name << " inst=" << in.result << " op=bigint.mul bitsA=" << wa
                  << " bitsB=" << wb << " bits=" << bits << " strategy=" << mulStrategyName(s) << " reason=" << reason;
                rep.lines.push_back(o.str());
            }
        }
    }
    rep.lines.push_back("[pass] threshold-analysis end");
}

inline std::map<std::string, int> countUsesFunction(const Function &f) {
    std::map<std::string, int> uses;
    for (const auto &b : f.blocks) {
        for (const auto &in : b.insts) {
            for (const auto &a : in.args) if (!a.empty() && a[0] == '%') uses[a]++;
            for (const auto &t : in.targets)
                for (const auto &a : t.args) if (!a.empty() && a[0] == '%') uses[a]++;
        }
    }
    return uses;
}

inline void passCarryFusion(Module &m, const PassOptions &opt, PassReport &rep) {
    if (!opt.enableCarryFusion) return;
    rep.lines.push_back("[pass] carry-chain-fusion begin");
    for (auto &f : m.funcs) {
        if (f.blocks.size() != 1) {
            rep.lines.push_back("[carry] func=" + f.name + " skipped=multi-block (pass prototype is single-block)");
            continue;
        }
        auto uses = countUsesFunction(f);
        auto &insts = f.blocks[0].insts;
        std::vector<Instr> out;
        for (size_t i = 0; i < insts.size();) {
            if (insts[i].op == "bigint.add" && i + 1 < insts.size() && insts[i + 1].op == "bigint.add") {
                size_t j = i;
                std::string curRes = insts[i].result;
                std::vector<std::string> operands = {insts[i].args[0], insts[i].args[1]};
                while (curRes != "" && uses[curRes] == 1 && j + 1 < insts.size() && insts[j + 1].op == "bigint.add") {
                    const Instr &nx = insts[j + 1];
                    if (nx.args.size() != 2) break;
                    if (nx.args[0] == curRes) operands.push_back(nx.args[1]);
                    else if (nx.args[1] == curRes) operands.push_back(nx.args[0]);
                    else break;
                    curRes = nx.result;
                    j++;
                }
                size_t chainLen = j - i + 1;
                if (chainLen >= 3) {
                    Instr fused = insts[i];
                    fused.op = "bigint.add_chain";
                    fused.args = operands;
                    fused.result = insts[j].result;
                    fused.type = Type::BigInt;
                    fused.line = insts[i].line;
                    out.push_back(fused);
                    rep.carryChains++;
                    rep.carryRemoved += (int)(chainLen - 1);
                    std::ostringstream o;
                    o << "[carry] func=" << f.name << " chain=[" << insts[i].result << ".." << insts[j].result
                      << "] chain_len=" << chainLen << " fused_op=bigint.add_chain removed=" << (chainLen - 1)
                      << " fused_result=" << fused.result;
                    rep.lines.push_back(o.str());
                    i = j + 1;
                    continue;
                }
            }
            out.push_back(insts[i]);
            i++;
        }
        insts.swap(out);
    }
    rep.lines.push_back("[pass] carry-chain-fusion end");
}

inline void passMontgomery(Module &m, const PassOptions &opt, PassReport &rep) {
    if (!opt.enableMontgomery) return;
    rep.lines.push_back("[pass] montgomery-insertion begin");
    for (auto &f : m.funcs) {
        for (auto &b : f.blocks) {
            for (auto &in : b.insts) {
                if (in.op != "bigint.powmod") continue;
                in.op = "bigint.mont_powmod";
                std::string attr = opt.montAvailable ? "mont-hw" : "mont-combo";
                if (!hasAttr(in, attr)) in.attrs.push_back(attr);
                rep.montRecognized++;
                if (opt.montAvailable) rep.montHw++; else rep.montCombo++;
                std::ostringstream o;
                o << "[mont] func=" << f.name << " inst=" << in.result
                  << " recognized=powmod -> bigint.mont_powmod strategy="
                  << (opt.montAvailable ? "hw-marked" : "combo")
                  << (opt.montAvailable ? "" : " reason=no dedicated OP_MONT in v0.3 L3; lowering=combo(bpowmod)");
                rep.lines.push_back(o.str());
            }
        }
    }
    rep.lines.push_back("[pass] montgomery-insertion end");
}

inline void passNttPlanning(Module &m, const PassOptions &opt, PassReport &rep) {
    if (!opt.enableNtt) return;
    rep.lines.push_back("[pass] ntt-planning begin");
    size_t poolUsed = 0;
    for (const auto &f : m.funcs) {
        for (const auto &b : f.blocks) {
            for (const auto &in : b.insts) {
                if (in.op != "bigint.mul") continue;
                int wa = valueBitLen(in.args[0], m, f, opt.thr);
                int wb = valueBitLen(in.args[1], m, f, opt.thr);
                int maxOperand = std::max(wa, wb);
                NttPlan p; p.func = f.name; p.result = in.result; p.line = in.line;
                const MulDecision *md = findMulDecision(rep, f.name, in.result);
                MulStrategy thrStrat = md ? md->strategy : MulStrategy::Karatsuba;
                if (maxOperand < opt.ntt.minBits) {
                    p.useNtt = false; p.fallback = thrStrat;
                    p.reason = "below nttMinBits(" + std::to_string(opt.ntt.minBits) + ")";
                } else {
                    size_t sum = (size_t)wa + (size_t)wb;
                    size_t n = 4;
                    while (n < sum) n <<= 1;
                    if (n > opt.ntt.maxDim) {
                        p.useNtt = false; p.fallback = MulStrategy::Toom;
                        p.reason = "ntt_len=" + std::to_string(n) + " exceeds maxDim=" + std::to_string(opt.ntt.maxDim) + " -> fallback toom";
                    } else if (poolUsed + 1 > opt.ntt.constPoolCapacity) {
                        p.useNtt = false; p.fallback = MulStrategy::Toom;
                        p.reason = "const_pool_capacity=" + std::to_string(opt.ntt.constPoolCapacity) + " exceeded -> fallback toom";
                    } else {
                        p.useNtt = true; p.nttLen = n; p.twiddleEntries = n / 2; p.constPoolAdd = 1;
                        poolUsed += 1;
                        p.reason = "pattern=bigint.mul convolution; ntt_len=" + std::to_string(n) + " <= maxDim=" + std::to_string(opt.ntt.maxDim);
                    }
                }
                rep.nttPlans.push_back(p);
                if (p.useNtt) rep.nttPlanned++; else rep.nttFallback++;
                std::ostringstream o;
                o << "[ntt] func=" << f.name << " inst=" << in.result << " bitsA=" << wa << " bitsB=" << wb
                  << " decision=" << (p.useNtt ? "NTT" : "fallback") << " strategy="
                  << (p.useNtt ? "ntt" : mulStrategyName(p.fallback));
                if (p.useNtt)
                    o << " nttLen=" << p.nttLen << " twiddleTableEntries=" << p.twiddleEntries
                      << " constPoolAdd=" << p.constPoolAdd;
                else
                    o << " nttLen=0 twiddleTableEntries=0 constPoolAdd=0";
                o << " reason=" << p.reason;
                rep.lines.push_back(o.str());
            }
        }
    }
    rep.lines.push_back("[pass] ntt-planning end");
}

inline LayoutDecision resolveLayout(const LayoutConfig &cfg) {
    LayoutDecision d;
    d.littleEndian = cfg.littleEndian;
    d.reason = "default(little,align8,blocking64)";
    d.limbBits = (cfg.limbBits == 64 || cfg.limbBits == 32) ? cfg.limbBits : 64;
    if (cfg.limbBits != 64 && cfg.limbBits != 32) { d.fallback = true; d.limbBits = 64; d.reason = "invalid limbBits -> fallback 64"; }
    d.alignBytes = cfg.alignBytes;
    bool alignOk = cfg.alignBytes >= 1 && cfg.alignBytes <= 64 && (cfg.alignBytes & (cfg.alignBytes - 1)) == 0;
    if (!alignOk) { d.fallback = true; d.alignBytes = 8; d.reason = "invalid alignBytes -> fallback 8"; }
    int blk = (cfg.blocking > 0 && cfg.blocking <= 1024 && (cfg.blocking & (cfg.blocking - 1)) == 0) ? cfg.blocking : 64;
    if (blk != cfg.blocking) { d.fallback = true; d.reason = "invalid blocking -> fallback 64"; }
    if (cfg.cacheKB > 0 && cfg.cacheKB < 128 && blk > 32) {
        blk = 32; d.fallback = true;
        d.reason = "cacheKB<128 -> blocking capped to 32";
    }
    d.blocking = blk;
    if (!d.fallback) d.reason = "valid config: limb" + std::to_string(d.limbBits) + " blocked";
    return d;
}
inline void passMemoryLayout(Module &m, const PassOptions &opt, PassReport &rep) {
    rep.lines.push_back("[pass] memory-layout begin");
    LayoutDecision d = resolveLayout(opt.layout);
    rep.layoutDecision = d;
    for (const auto &f : m.funcs) {
        std::ostringstream o;
        o << "[layout] func=" << f.name << " limbBits=" << d.limbBits << " endian=" << (d.littleEndian ? "little" : "big")
          << " align=" << d.alignBytes << " blocking=" << d.blocking << " cacheKB=" << opt.layout.cacheKB
          << " fallback=" << (d.fallback ? "yes" : "no") << " reason=" << d.reason;
        rep.lines.push_back(o.str());
    }
    rep.lines.push_back("[pass] memory-layout end");
}

inline void passParallelAnnotation(Module &m, const PassOptions &opt, PassReport &rep) {
    if (!opt.enableParallel) return;
    rep.lines.push_back("[pass] parallel-annotation begin");
    for (auto &f : m.funcs) {
        for (auto &b : f.blocks) {
            for (auto &in : b.insts) {
                if (in.op != "bigint.mul") continue;
                const MulDecision *md = findMulDecision(rep, f.name, in.result);
                const NttPlan *np = findNttPlan(rep, f.name, in.result);
                if (!md) continue;
                bool parallel = (md->strategy != MulStrategy::School) || (np && np->useNtt) || md->bits >= opt.parallelMinBits;
                if (!parallel) {
                    std::ostringstream o;
                    o << "[parallel] func=" << f.name << " inst=" << in.result << " mark=none strategy="
                      << mulStrategyName(md->strategy) << " bits=" << md->bits << " reason=school-strategy/below-min";
                    rep.lines.push_back(o.str());
                    continue;
                }
                if (!hasAttr(in, "parallel")) in.attrs.push_back("parallel");
                rep.parallelMarked++;
                std::ostringstream o;
                o << "[parallel] func=" << f.name << " inst=" << in.result << " mark=parallel strategy="
                  << (np && np->useNtt ? "ntt" : mulStrategyName(md->strategy)) << " bits=" << md->bits
                  << " note=annotation only; serial lowering remains valid";
                rep.lines.push_back(o.str());
            }
        }
    }
    rep.lines.push_back("[pass] parallel-annotation end");
}

inline void runPasses(Module &m, const PassOptions &opt, PassReport &rep) {
    rep = PassReport();
    rep.lines.push_back("[gjc] passes begin");
    passThreshold(m, opt, rep);
    passCarryFusion(m, opt, rep);
    passMontgomery(m, opt, rep);
    passNttPlanning(m, opt, rep);
    passMemoryLayout(m, opt, rep);
    passParallelAnnotation(m, opt, rep);
    std::ostringstream s;
    s << "[summary] carry_chains=" << rep.carryChains << " carry_removed=" << rep.carryRemoved
      << " mont_recognized=" << rep.montRecognized << " mont_combo=" << rep.montCombo << " mont_hw=" << rep.montHw
      << " ntt_planned=" << rep.nttPlanned << " ntt_fallback=" << rep.nttFallback
      << " parallel_marked=" << rep.parallelMarked << " layout_fallback=" << (rep.layoutDecision.fallback ? "yes" : "no");
    rep.lines.push_back(s.str());
    rep.lines.push_back("[gjc] passes end");
}

// ============================================================================
// Naive lowering: GJ-IR -> GJ-ISA (IR-05)
// ============================================================================
struct LowerResult {
    bool ok = false;
    gjisa::Module mod;
    std::string asmText;
    std::vector<std::string> notes;
    std::string error;
};

inline LowerResult lowerModule(const Module &m, const std::string &entry = "main") {
    LowerResult r;
    std::string verr = verifyModule(m);
    if (!verr.empty()) { r.error = "lowering: input IR failed verification: " + verr; return r; }
    const Function *fn = nullptr;
    std::string want = withSigil(entry, '@');
    for (const auto &f : m.funcs) if (f.name == want) fn = &f;
    if (!fn) { r.error = "lowering: entry function not found: " + want; return r; }
    if (!fn->params.empty()) { r.error = "lowering: function parameters are not supported in naive lowering (no runtime arg ABI)"; return r; }
    if (fn->ret != Type::BigInt) { r.error = "lowering: entry function must return bigint"; return r; }
    if (fn->blocks.size() != 1) {
        r.error = "lowering: naive lowering supports single-block functions only (multi-block control flow not lowered in v0.3 prototype)";
        return r;
    }
    const Block &b = fn->blocks[0];
    // Last-use analysis over this block.
    std::map<std::string, int> lastUse;
    for (size_t i = 0; i < b.insts.size(); i++) {
        const auto &in = b.insts[i];
        for (const auto &a : in.args) {
            if (!a.empty() && (a[0] == '%' || a[0] == '@')) lastUse[a] = (int)i;
        }
    }
    gjisa::Module mod;
    std::vector<std::string> asmLines;
    std::map<std::string, int> bMap, sMap;
    std::vector<bool> bUsed(16, false), sUsed(16, false);
    auto allocB = [&]() -> int {
        for (int k = 0; k < 16; k++) if (!bUsed[k]) { bUsed[k] = true; return k; }
        return -1;
    };
    auto allocS = [&]() -> int {
        for (int k = 0; k < 16; k++) if (!sUsed[k]) { sUsed[k] = true; return k; }
        return -1;
    };
    auto emit = [&](gjisa::Instr in, const std::string &txt) {
        mod.code.push_back(in);
        asmLines.push_back(txt);
    };
    auto emitB = [&](gjisa::Op op, int d, int a, int c, const char *mn) {
        gjisa::Instr in; in.op = (gjisa::u8)op; in.x0 = (gjisa::u8)d; in.x1 = (gjisa::u8)a; in.x2 = (gjisa::u8)c;
        std::ostringstream t;
        t << mn << " b" << d << ", b" << a << ", b" << c;
        emit(in, t.str());
    };
    auto emitS = [&](gjisa::Op op, int d, int a, int c, const char *mn) {
        gjisa::Instr in; in.op = (gjisa::u8)op; in.x0 = (gjisa::u8)d; in.x1 = (gjisa::u8)a; in.x2 = (gjisa::u8)c;
        std::ostringstream t;
        t << mn << " s" << d << ", b" << a << ", s" << c;
        emit(in, t.str());
    };
    auto releaseDead = [&](const Instr &in, int idx) {
        for (const auto &a : in.args) {
            if (a.empty() || (a[0] != '%' && a[0] != '@')) continue;
            auto lu = lastUse.find(a);
            if (lu != lastUse.end() && lu->second == idx) {
                auto bit = bMap.find(a);
                if (bit != bMap.end()) { bUsed[bit->second] = false; bMap.erase(bit); }
                auto sit = sMap.find(a);
                if (sit != sMap.end()) { sUsed[sit->second] = false; sMap.erase(sit); }
            }
        }
    };
    // Materialize global constants (used by this function) at entry.
    std::vector<std::string> globalConsts;
    for (const auto &in : b.insts)
        for (const auto &a : in.args)
            if (!a.empty() && a[0] == '@' && std::find(globalConsts.begin(), globalConsts.end(), a) == globalConsts.end())
                globalConsts.push_back(a);
    for (const auto &cn : globalConsts) {
        const ConstDecl *cd = nullptr;
        for (const auto &c : m.consts) if (c.name == cn) cd = &c;
        if (!cd) { r.error = "lowering: missing global constant " + cn; return r; }
        int lu = lastUse.count(cn) ? lastUse[cn] : -1;
        if (cd->type == Type::BigInt) {
            int d = allocB(); if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16"; return r; }
            int idx = (int)mod.strs.size(); mod.strs.push_back(cd->literal);
            gjisa::Instr in; in.op = gjisa::OP_BLD; in.x0 = (gjisa::u8)d; in.imm = (gjisa::u16)idx;
            std::ostringstream t; t << "bld b" << d << ", \"" << cd->literal << "\"";
            emit(in, t.str());
            bMap[cn] = d;
        } else if (cd->type == Type::I64) {
            int d = allocS(); if (d < 0) { r.error = "lowering: scalar register pressure exceeds 16"; return r; }
            long long v = parseI64Literal(cd->literal);
            int idx = (int)mod.consts.size(); mod.consts.push_back((gjisa::u64)v);
            gjisa::Instr in; in.op = gjisa::OP_LDI; in.x0 = (gjisa::u8)d; in.imm = (gjisa::u16)idx;
            std::ostringstream t; t << "ldi s" << d << ", 0x" << std::hex << (gjisa::u64)v << std::dec;
            emit(in, t.str());
            sMap[cn] = d;
        } else {
            r.error = "lowering: global constant type unsupported for " + cn;
            return r;
        }
        (void)lu;
    }
    bool terminated = false;
    for (size_t i = 0; i < b.insts.size(); i++) {
        const Instr &in = b.insts[i];
        if (in.op == "ret") {
            if (in.args.empty()) { r.error = "lowering: ret missing bigint value"; return r; }
            auto it = bMap.find(in.args[0]);
            if (it == bMap.end()) { r.error = "lowering: ret value " + in.args[0] + " is not a bigint register"; return r; }
            gjisa::Instr mv; mv.op = gjisa::OP_BMOV; mv.x0 = 0; mv.x1 = (gjisa::u8)it->second;
            std::ostringstream t; t << "bmov b0, b" << it->second;
            emit(mv, t.str());
            gjisa::Instr h; h.op = gjisa::OP_HALT; emit(h, "halt");
            terminated = true;
            break;
        }
        if (in.op == "i64.const") {
            long long v = parseI64Literal(in.args[0]);
            int d = allocS(); if (d < 0) { r.error = "lowering: scalar register pressure exceeds 16"; return r; }
            int idx = (int)mod.consts.size(); mod.consts.push_back((gjisa::u64)v);
            gjisa::Instr ins; ins.op = gjisa::OP_LDI; ins.x0 = (gjisa::u8)d; ins.imm = (gjisa::u16)idx;
            std::ostringstream t; t << "ldi s" << d << ", 0x" << std::hex << (gjisa::u64)v << std::dec;
            emit(ins, t.str());
            sMap[in.result] = d;
            continue;
        }
        if (in.op == "bigint.const") {
            int d = allocB();
            if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16 (live values exceed b0..b15)"; return r; }
            int idx = (int)mod.strs.size(); mod.strs.push_back(in.args[0]);
            gjisa::Instr ins; ins.op = gjisa::OP_BLD; ins.x0 = (gjisa::u8)d; ins.imm = (gjisa::u16)idx;
            std::ostringstream t; t << "bld b" << d << ", \"" << in.args[0] << "\"";
            emit(ins, t.str());
            bMap[in.result] = d;
            continue;
        }
        if (in.op == "bigint.add_chain") {
            std::vector<int> br;
            for (const auto &a : in.args) {
                auto it = bMap.find(a);
                if (it == bMap.end()) { r.error = "lowering: add_chain operand " + a + " is not bigint"; return r; }
                br.push_back(it->second);
            }
            int d = allocB();
            if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16"; return r; }
            // Fused lowering: ternary OP_BADD3 for the first three operands, then badd.
            // For n operands (n-1 original adds) this emits n-2 instructions (n>=3),
            // so both IR and emitted bytecode instruction counts strictly decrease.
            size_t consumed = 2;
            if (br.size() >= 3) {
                gjisa::Instr ad3; ad3.op = gjisa::OP_BADD3; ad3.x0 = (gjisa::u8)d;
                ad3.x1 = (gjisa::u8)br[0]; ad3.x2 = (gjisa::u8)br[1]; ad3.x3 = (gjisa::u8)br[2];
                std::ostringstream t; t << "badd3 b" << d << ", b" << br[0] << ", b" << br[1] << ", b" << br[2];
                emit(ad3, t.str());
                consumed = 3;
            } else {
                gjisa::Instr mv; mv.op = gjisa::OP_BMOV; mv.x0 = (gjisa::u8)d; mv.x1 = (gjisa::u8)br[0];
                std::ostringstream t; t << "bmov b" << d << ", b" << br[0]; emit(mv, t.str());
                consumed = 1;
            }
            for (size_t k = consumed; k < br.size(); k++) {
                gjisa::Instr ad; ad.op = gjisa::OP_BADD; ad.x0 = (gjisa::u8)d; ad.x1 = (gjisa::u8)d; ad.x2 = (gjisa::u8)br[k];
                std::ostringstream t; t << "badd b" << d << ", b" << d << ", b" << br[k]; emit(ad, t.str());
            }
            releaseDead(in, (int)i);
            bMap[in.result] = d;
            std::ostringstream nt;
            nt << "add_chain(" << br.size() << " operands) lowered serially to "
               << (br.size() >= 3 ? "badd3" : "bmov") << " + " << (br.size() - consumed) << " badd = "
               << (1 + (br.size() - consumed)) << " code instr (IR fused from " << (br.size() - 1) << " adds)";
            r.notes.push_back(nt.str());
            continue;
        }
        if (in.op == "bigint.add" || in.op == "bigint.sub" || in.op == "bigint.mul" ||
            in.op == "bigint.div" || in.op == "bigint.mod" || in.op == "bigint.gcd") {
            auto ita = bMap.find(in.args[0]), itb = bMap.find(in.args[1]);
            if (ita == bMap.end() || itb == bMap.end()) { r.error = "lowering: operand is not bigint in " + in.op; return r; }
            int a = ita->second, c = itb->second;
            releaseDead(in, (int)i);
            int d = allocB(); if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16"; return r; }
            if (in.op == "bigint.add") emitB(gjisa::OP_BADD, d, a, c, "badd");
            else if (in.op == "bigint.sub") emitB(gjisa::OP_BSUB, d, a, c, "bsub");
            else if (in.op == "bigint.mul") {
                emitB(gjisa::OP_BMUL, d, a, c, "bmul");
                if (hasAttr(in, "parallel")) r.notes.push_back("parallel attr on " + in.result + " ignored by serial lowering (bmul)");
            }
            else if (in.op == "bigint.div") emitB(gjisa::OP_BDIV, d, a, c, "bdiv");
            else if (in.op == "bigint.mod") emitB(gjisa::OP_BMOD, d, a, c, "bmod");
            else emitB(gjisa::OP_BGCD, d, a, c, "bgcd");
            bMap[in.result] = d;
            continue;
        }
        if (in.op == "bigint.powmod" || in.op == "bigint.mont_powmod") {
            auto it1 = bMap.find(in.args[0]), it2 = bMap.find(in.args[1]), it3 = bMap.find(in.args[2]);
            if (it1 == bMap.end() || it2 == bMap.end() || it3 == bMap.end()) { r.error = "lowering: powmod operands must be bigint"; return r; }
            int a = it1->second, e = it2->second, mm = it3->second;
            releaseDead(in, (int)i);
            int d = allocB(); if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16"; return r; }
            gjisa::Instr ins; ins.op = gjisa::OP_BPOWMOD; ins.x0 = (gjisa::u8)d; ins.x1 = (gjisa::u8)a; ins.x2 = (gjisa::u8)e; ins.x3 = (gjisa::u8)mm;
            std::ostringstream t; t << "bpowmod b" << d << ", b" << a << ", b" << e << ", b" << mm;
            emit(ins, t.str());
            if (in.op == "bigint.mont_powmod") {
                std::string why = hasAttr(in, "mont-combo") ? "mont-combo" : "mont-hw-marked";
                r.notes.push_back(in.result + ": montgomery marked (" + why +
                                  "); no dedicated OP_MONT in v0.3 L3; combo lowering=bpowmod");
            }
            bMap[in.result] = d;
            continue;
        }
        if (in.op == "bigint.neg") {
            auto ita = bMap.find(in.args[0]);
            if (ita == bMap.end()) { r.error = "lowering: neg operand must be bigint"; return r; }
            int a = ita->second; releaseDead(in, (int)i);
            int d = allocB(); if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16"; return r; }
            gjisa::Instr ins; ins.op = gjisa::OP_BNEG; ins.x0 = (gjisa::u8)d; ins.x1 = (gjisa::u8)a;
            std::ostringstream t; t << "bneg b" << d << ", b" << a; emit(ins, t.str());
            bMap[in.result] = d;
            continue;
        }
        if (in.op == "bigint.shl" || in.op == "bigint.shr") {
            auto ita = bMap.find(in.args[0]), itk = sMap.find(in.args[1]);
            if (ita == bMap.end() || itk == sMap.end()) { r.error = "lowering: shl/shr expects (bigint, i64)"; return r; }
            int a = ita->second, k = itk->second;
            releaseDead(in, (int)i);
            int d = allocB(); if (d < 0) { r.error = "lowering: bigint register pressure exceeds 16"; return r; }
            emitS(in.op == "bigint.shl" ? gjisa::OP_BSHL : gjisa::OP_BSHR, d, a, k, in.op == "bigint.shl" ? "bshl" : "bshr");
            bMap[in.result] = d;
            continue;
        }
        if (in.op == "bigint.cmp") {
            auto ita = bMap.find(in.args[0]), itb = bMap.find(in.args[1]);
            if (ita == bMap.end() || itb == bMap.end()) { r.error = "lowering: cmp operands must be bigint"; return r; }
            int a = ita->second, c = itb->second;
            releaseDead(in, (int)i);
            int d = allocS(); if (d < 0) { r.error = "lowering: scalar register pressure exceeds 16"; return r; }
            emitS(gjisa::OP_BCMP, d, a, c, "bcmp");
            sMap[in.result] = d;
            continue;
        }
        r.error = "lowering: unsupported op '" + in.op + "' in naive lowering (v0.3 straight-line prototype)";
        return r;
    }
    if (!terminated) { r.error = "lowering: block has no ret terminator"; return r; }
    std::string verr2 = gjisa::verifyModule(mod);
    if (!verr2.empty()) { r.error = "lowering: emitted GJ-ISA failed verifyModule: " + verr2; return r; }
    std::ostringstream asmOut;
    for (const auto &l : asmLines) asmOut << l << "\n";
    r.asmText = asmOut.str();
    r.mod = mod;
    r.ok = true;
    return r;
}

} // namespace gjir

#endif // GJ_IR_H


