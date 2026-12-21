// GJ-ISA v0.2 template JIT (x86-64) — native templates for the three hot skeletons:
//   1) schoolbook multiply inner loop  (jschool)
//   2) limb carry/borrow chain          (jaddc)
//   3) single-limb NTT butterfly        (jntt, p < 2^64, operands reduced < p)
// Non-x86-64 hosts compile to unsupported stubs; VM falls back to its interpreter.
#ifndef GJ_JIT_H
#define GJ_JIT_H

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace gjjit {

typedef uint64_t u64;
typedef uint32_t u32;

enum class JitPolicy { Off, Auto, On };

inline JitPolicy parseJitPolicy(const std::string &s, bool *recognized = nullptr) {
    if (recognized) *recognized = true;
    if (s == "off" || s == "OFF" || s == "interp" || s == "interpreter") return JitPolicy::Off;
    if (s == "on" || s == "ON" || s == "jit" || s == "force") return JitPolicy::On;
    if (s == "auto" || s == "AUTO" || s.empty()) return JitPolicy::Auto;
    if (recognized) *recognized = false;
    return JitPolicy::Auto; // illegal value safely falls back to auto
}

struct JitStats {
    u64 jitCalls = 0;
    u64 fallbacks = 0;
    u64 compileFailures = 0;
    u64 unsupported = 0;
    u64 invalidPolicyFallbacks = 0;
    u64 spills = 0;
};

// Layer boundary contract: illegal cross-layer calls return an error code.
enum class Layer { L1_HAL = 1, L2_RUNTIME = 2, L3_VIRTUAL_ISA = 3, L4_COMPILER = 4, L5_ALGORITHM = 5 };

inline bool layerCallAllowed(Layer from, Layer to) {
    if (from == Layer::L5_ALGORITHM) return to == Layer::L4_COMPILER;
    if (from == Layer::L4_COMPILER) return to == Layer::L3_VIRTUAL_ISA || to == Layer::L2_RUNTIME || to == Layer::L1_HAL;
    if (from == Layer::L3_VIRTUAL_ISA) return to == Layer::L2_RUNTIME;
    if (from == Layer::L2_RUNTIME) return to == Layer::L3_VIRTUAL_ISA || to == Layer::L1_HAL;
    if (from == Layer::L1_HAL) return to == Layer::L1_HAL; // only internal HAL primitives
    return false;
}
inline int layerBoundaryCheck(Layer from, Layer to, const char *op = nullptr) {
    (void)op;
    return layerCallAllowed(from, to) ? 0 : 1; // 0 = allowed, 1 = illegal cross-layer call
}

// Memory policy: write while RW, then flip to RX (never simultaneous RWX).
struct ExecMem {
    void *ptr = nullptr;
    size_t size = 0;
    bool executable = false;
    ExecMem() {}
    explicit ExecMem(size_t n) { allocate(n); }
    ~ExecMem() { release(); }
    ExecMem(const ExecMem &) = delete;
    ExecMem &operator=(const ExecMem &) = delete;
    bool allocate(size_t n) {
        release();
        if (!n) return false;
#if defined(_WIN32)
        ptr = VirtualAlloc(nullptr, n, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
#else
        ptr = mmap(nullptr, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ptr == MAP_FAILED) ptr = nullptr;
#endif
        if (!ptr) return false;
        size = n; executable = false;
        return true;
    }
    bool makeExecutable() {
        if (!ptr || executable) return executable;
#if defined(_WIN32)
        DWORD oldp = 0;
        if (!VirtualProtect(ptr, size, PAGE_EXECUTE_READ, &oldp)) return false;
#else
        if (mprotect(ptr, size, PROT_READ | PROT_EXEC) != 0) return false;
#endif
        executable = true;
        return true;
    }
    void release() {
        if (!ptr) return;
#if defined(_WIN32)
        VirtualFree(ptr, 0, MEM_RELEASE);
#else
        munmap(ptr, size);
#endif
        ptr = nullptr; size = 0; executable = false;
    }
};

inline const char *memoryPolicyName() { return "write-then-execute (RW -> RX, never RWX)"; }

#if defined(__x86_64__) || defined(_M_X64)

namespace x64 {
enum Reg {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3, RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8 = 8, R9 = 9, R10 = 10, R11 = 11, R12 = 12, R13 = 13, R14 = 14, R15 = 15
};
enum Cc { JO = 0, JNO = 1, JB = 2, JAE = 3, JE = 4, JNE = 5, JBE = 6, JA = 7 };

struct Fixup { size_t pos; int label; };
struct LabelState { int pos; bool bound; LabelState() : pos(-1), bound(false) {} };

class Code {
public:
    std::vector<uint8_t> b;
    std::vector<LabelState> labels;
    std::vector<Fixup> fixups;

    int newLabel() { labels.push_back(LabelState()); return (int)labels.size() - 1; }
    void bind(int id) { labels[(size_t)id].pos = (int)b.size(); labels[(size_t)id].bound = true; }
    void emit8(uint8_t v) { b.push_back(v); }
    void emit32(uint32_t v) { for (int i = 0; i < 4; i++) b.push_back((uint8_t)(v >> (8 * i))); }
    void emit64(u64 v) { for (int i = 0; i < 8; i++) b.push_back((uint8_t)(v >> (8 * i))); }
    void rex(bool w, int r = 0, int x = 0, int bbase = 0) {
        uint8_t v = 0x40 | (w ? 8 : 0) | ((r >> 3) ? 4 : 0) | ((x >> 3) ? 2 : 0) | ((bbase >> 3) ? 1 : 0);
        if (v != 0x40) emit8(v);
    }
    void modrm(int mod, int reg, int rm) { emit8((uint8_t)(((mod & 3) << 6) | ((reg & 7) << 3) | (rm & 7))); }
    void sib(int scale, int index, int base) { emit8((uint8_t)(((scale & 3) << 6) | ((index & 7) << 3) | (base & 7))); }
    void modrmMem(int reg, int base, int disp) {
        // mod=10 with disp32; handles rsp/r12 SIB and rbp/r13 explicitly.
        modrm(2, reg, base);
        if ((base & 7) == 4) sib(0, 4, base);
        emit32((uint32_t)(int32_t)disp);
    }
    void modrmMemSib(int reg, int base, int index, int scale, int disp) {
        modrm(2, reg, 4);
        sib(scale, index, base);
        emit32((uint32_t)(int32_t)disp);
    }
    void push64(int reg) { if (reg >= 8) emit8(0x41); emit8((uint8_t)(0x50 + (reg & 7))); }
    void pop64(int reg) { if (reg >= 8) emit8(0x41); emit8((uint8_t)(0x58 + (reg & 7))); }
    void ret() { emit8(0xC3); }
    void nop() { emit8(0x90); }

    void mov_rr64(int dst, int src) { rex(true, src, 0, dst); emit8(0x89); modrm(3, src, dst); }
    void mov_rr32(int dst, int src) { rex(false, src, 0, dst); emit8(0x89); modrm(3, src, dst); }
    void mov_ri64(int dst, u64 imm) { rex(true, 0, 0, dst); emit8((uint8_t)(0xB8 + (dst & 7))); emit64(imm); }
    void mov_ri32(int dst, u32 imm) { rex(false, 0, 0, dst); emit8((uint8_t)(0xB8 + (dst & 7))); emit32(imm); }
    void xor_rr32(int dst, int src) { rex(false, src, 0, dst); emit8(0x31); modrm(3, src, dst); }
    void mov_rm64(int dst, int base, int disp) { rex(true, dst, 0, base); emit8(0x8B); modrmMem(dst, base, disp); }
    void mov_mr64(int base, int disp, int src) { rex(true, src, 0, base); emit8(0x89); modrmMem(src, base, disp); }
    void mov_rm64_sib(int dst, int base, int index, int scale, int disp) {
        rex(true, dst, index, base); emit8(0x8B); modrmMemSib(dst, base, index, scale, disp);
    }
    void mov_mr64_sib(int base, int index, int scale, int disp, int src) {
        rex(true, src, index, base); emit8(0x89); modrmMemSib(src, base, index, scale, disp);
    }
    void lea_rr64(int dst, int base, int disp) { rex(true, dst, 0, base); emit8(0x8D); modrmMem(dst, base, disp); }
    void add_rr64(int dst, int src) { rex(true, src, 0, dst); emit8(0x01); modrm(3, src, dst); }
    void add_r_imm8(int dst, int imm8) { rex(true, 0, 0, dst); emit8(0x83); modrm(3, 0, dst); emit8((uint8_t)imm8); }
    void add_r_m64(int dst, int base, int disp) { rex(true, dst, 0, base); emit8(0x03); modrmMem(dst, base, disp); }
    void adc_r_imm8(int dst, int imm8) { rex(true, 0, 0, dst); emit8(0x83); modrm(3, 2, dst); emit8((uint8_t)imm8); }
    void adc_r_m64(int dst, int base, int disp) { rex(true, dst, 0, base); emit8(0x13); modrmMem(dst, base, disp); }
    void sbb_r_m64(int dst, int base, int disp) { rex(true, dst, 0, base); emit8(0x1B); modrmMem(dst, base, disp); }
    void add_mr64(int base, int disp, int src) { rex(true, src, 0, base); emit8(0x01); modrmMem(src, base, disp); }
    void add_m_imm8(int base, int disp, int imm8) { rex(true, 0, 0, base); emit8(0x83); modrmMem(0, base, disp); emit8((uint8_t)imm8); }
    void sub_rr64(int dst, int src) { rex(true, src, 0, dst); emit8(0x29); modrm(3, src, dst); }
    void cmp_rr64(int a, int b) { rex(true, b, 0, a); emit8(0x39); modrm(3, b, a); } // flags of a - b
    void dec_rr64(int reg) { rex(true, 0, 0, reg); emit8(0xFF); modrm(3, 1, reg); }
    void inc_rr64(int reg) { rex(true, 0, 0, reg); emit8(0xFF); modrm(3, 0, reg); }
    void shr_ri8(int reg, uint8_t imm) { rex(true, 0, 0, reg); emit8(0xC1); modrm(3, 5, reg); emit8(imm); }
    void mul_rm64(int base, int disp) { rex(true, 0, 0, base); emit8(0xF7); modrmMem(4, base, disp); }
    void mul_rr64(int src) { rex(true, 0, 0, src); emit8(0xF7); modrm(3, 4, src); }
    void div_rr64(int src) { rex(true, 0, 0, src); emit8(0xF7); modrm(3, 6, src); }
    void bt_ri64(int reg, uint8_t imm) { rex(true, 0, 0, reg); emit8(0x0F); emit8(0xBA); modrm(3, 4, reg); emit8(imm); }
    void setb_al() { emit8(0x0F); emit8(0x92); emit8(0xC0); }
    void movzx_eax_al() { emit8(0x0F); emit8(0xB6); emit8(0xC0); }
    void jmp(int label) { emit8(0xE9); fixups.push_back(Fixup{ b.size(), label }); emit32(0); }
    void jcc(Cc cc, int label) { emit8(0x0F); emit8((uint8_t)(0x80 + (int)cc)); fixups.push_back(Fixup{ b.size(), label }); emit32(0); }
    bool resolve() {
        for (size_t i = 0; i < fixups.size(); i++) {
            const Fixup &f = fixups[i];
            int lp = labels[(size_t)f.label].pos;
            if (lp < 0) return false;
            int32_t rel = (int32_t)lp - (int32_t)(f.pos + 4);
            for (int k = 0; k < 4; k++) b[f.pos + (size_t)k] = (uint8_t)((uint32_t)rel >> (8 * k));
        }
        return true;
    }
};

inline int argReg(int idx) {
#if defined(_WIN32)
    static const int w[4] = { RCX, RDX, R8, R9 };
    return w[idx];
#else
    static const int s[4] = { RDI, RSI, RDX, RCX };
    return s[idx];
#endif
}
} // namespace x64

struct Kernel {
    ExecMem mem;
    void *fn = nullptr;
    bool compiled = false;
    std::string err;
    bool build(x64::Code &c) {
        if (!c.resolve()) { err = "unresolved label"; return false; }
        if (!mem.allocate(c.b.size())) { err = "exec memory alloc failed"; return false; }
        std::memcpy(mem.ptr, c.b.data(), c.b.size());
        if (!mem.makeExecutable()) { err = "mprotect/VirtualProtect failed"; return false; }
        fn = mem.ptr;
        compiled = true;
        return true;
    }
};

// Build `u64 fn(u64* r, const u64* a, const u64* b, u64 packed)`:
// packed low32 = n, bit32 = carry_in; returns carry_out.
inline void buildAddc(x64::Code &c) {
    using namespace x64;
    const int a0 = argReg(0), a1 = argReg(1), a2 = argReg(2), a3 = argReg(3);
    c.push64(RBX); c.push64(R12); c.push64(R13); c.push64(R14);
    c.mov_rr64(RBX, a0);      // r
    c.mov_rr64(R12, a1);      // a
    c.mov_rr64(R13, a2);      // b
    c.mov_rr32(R14, a3);      // counter = n (low 32)
    c.bt_ri64(a3, 32);        // CF = carry_in
    int loop = c.newLabel();
    c.bind(loop);
    c.mov_rm64(RAX, R12, 0);
    c.adc_r_m64(RAX, R13, 0); // rax += [b] + CF -> CF = new carry
    c.mov_mr64(RBX, 0, RAX);
    c.lea_rr64(R12, R12, 8);
    c.lea_rr64(R13, R13, 8);
    c.lea_rr64(RBX, RBX, 8);
    c.dec_rr64(R14);          // does not touch CF
    c.jcc(JNE, loop);         // does not touch CF
    c.setb_al();
    c.movzx_eax_al();
    c.pop64(R14); c.pop64(R13); c.pop64(R12); c.pop64(RBX);
    c.ret();
}

// Build `u64 fn(u64* r, const u64* a, const u64* b, u64 packed)`:
// packed low32 = n, bit32 = borrow_in; returns borrow_out; r[i] = (a - b - borrow) mod 2^(64n).
inline void buildSubc(x64::Code &c) {
    using namespace x64;
    const int a0 = argReg(0), a1 = argReg(1), a2 = argReg(2), a3 = argReg(3);
    c.push64(RBX); c.push64(R12); c.push64(R13); c.push64(R14);
    c.mov_rr64(RBX, a0);      // r
    c.mov_rr64(R12, a1);      // a
    c.mov_rr64(R13, a2);      // b
    c.mov_rr32(R14, a3);      // counter = n
    c.bt_ri64(a3, 32);        // CF = borrow_in
    int loop = c.newLabel();
    c.bind(loop);
    c.mov_rm64(RAX, R12, 0);
    c.sbb_r_m64(RAX, R13, 0); // rax = a[i] - b[i] - CF -> CF = new borrow
    c.mov_mr64(RBX, 0, RAX);
    c.lea_rr64(R12, R12, 8);
    c.lea_rr64(R13, R13, 8);
    c.lea_rr64(RBX, RBX, 8);
    c.dec_rr64(R14);          // does not touch CF
    c.jcc(JNE, loop);         // does not touch CF
    c.setb_al();
    c.movzx_eax_al();
    c.pop64(R14); c.pop64(R13); c.pop64(R12); c.pop64(RBX);
    c.ret();
}

// Build `void fn(u64* r, const u64* a, const u64* b, u64 packed)`:
// packed low32 = na, high32 = nb; schoolbook multiplication, r zero-filled by kernel.
inline void buildSchoolbook(x64::Code &c) {
    using namespace x64;
    const int a0 = argReg(0), a1 = argReg(1), a2 = argReg(2), a3 = argReg(3);
    c.push64(RBX); c.push64(RBP); c.push64(R12); c.push64(R13); c.push64(R14); c.push64(R15);
    c.mov_rr64(RBX, a0);       // r base
    c.mov_rr64(R12, a1);       // a pointer
    c.mov_rr64(R13, a2);       // b base
    c.mov_rr32(R14, a3);       // na
    c.mov_rr64(R15, a3);
    c.shr_ri8(R15, 32);        // nb
    c.mov_rr64(RBP, RBX);      // outer product pointer p = r + i*8

    // zero r[0..na+nb-1]
    c.mov_rr64(R9, R14);
    c.add_rr64(R9, R15);       // total = na+nb
    c.mov_rr64(R10, RBX);
    c.xor_rr32(RAX, RAX);
    int zloop = c.newLabel();
    c.bind(zloop);
    c.mov_mr64(R10, 0, RAX);
    c.lea_rr64(R10, R10, 8);
    c.dec_rr64(R9);
    c.jcc(JNE, zloop);

    int outer = c.newLabel(), inner = c.newLabel(), prop = c.newLabel(), carryDone = c.newLabel();
    c.bind(outer);
    c.mov_rm64(R8, R12, 0);    // ai = a[i]
    c.mov_rr64(R11, R15);      // inner counter = nb
    c.mov_rr64(R9, RBP);       // product pointer p = r + (i)*8
    c.mov_rr64(RCX, R13);      // b pointer
    c.xor_rr32(R10, R10);      // carry = 0
    c.bind(inner);
    c.mov_rr64(RAX, R8);       // ai
    c.mul_rm64(RCX, 0);        // RDX:RAX = ai * b[j]
    c.add_r_m64(RAX, R9, 0);   // + p[j]
    c.adc_r_imm8(RDX, 0);
    c.add_rr64(RAX, R10);      // + carry_in limb
    c.adc_r_imm8(RDX, 0);
    c.mov_mr64(R9, 0, RAX);
    c.mov_rr64(R10, RDX);      // carry = RDX
    c.lea_rr64(R9, R9, 8);
    c.lea_rr64(RCX, RCX, 8);
    c.dec_rr64(R11);
    c.jcc(JNE, inner);

    // [R9] now points to r[(i+nb)*8]; add carry limb R10 and propagate CF
    c.add_mr64(R9, 0, R10);
    c.jcc(JAE, carryDone);     // JNC: CF==0
    c.bind(prop);
    c.lea_rr64(R9, R9, 8);
    c.add_m_imm8(R9, 0, 1);
    c.jcc(JB, prop);           // JC: still overflowing
    c.bind(carryDone);

    c.lea_rr64(R12, R12, 8);   // a += 1 limb
    c.lea_rr64(RBP, RBP, 8);   // p_outer += 1 limb
    c.dec_rr64(R14);           // --na
    c.jcc(JNE, outer);
    c.pop64(R15); c.pop64(R14); c.pop64(R13); c.pop64(R12); c.pop64(RBP); c.pop64(RBX);
    c.ret();
}

// Build `void fn(u64* a, u64* b, const u64* w, u64 p)`:
// single-limb butterfly: t = v*w mod p; nu=(u+t) mod p; nv=(u-t) mod p.
// Preconditions (checked by JitEngine): p >= 2; u,v,w < p.
inline void buildNttButterfly(x64::Code &c) {
    using namespace x64;
    const int a0 = argReg(0), a1 = argReg(1), a2 = argReg(2), a3 = argReg(3);
    c.push64(RBX); c.push64(R12); c.push64(R13); c.push64(R14); c.push64(R15);
    c.mov_rr64(R12, a0);       // a ptr
    c.mov_rr64(R13, a1);       // b ptr
    c.mov_rr64(R14, a3);       // p
    c.mov_rr64(RAX, a2);       // w ptr
    c.mov_rm64(RCX, RAX, 0);   // w
    c.mov_rm64(R9, R13, 0);    // v = *b
    c.mov_rm64(RBX, R12, 0);   // u = *a
    c.mov_rr64(RAX, RCX);      // w
    c.mul_rr64(R9);            // RDX:RAX = w * v (RDX < p because v,w < p)
    c.div_rr64(R14);           // RAX = quotient, RDX = t = v*w mod p
    c.mov_rr64(R15, RDX);      // t
    // nu = (u + t) mod p
    c.mov_rr64(RAX, RBX);
    c.add_rr64(RAX, R15);
    int subU = c.newLabel(), doneU = c.newLabel();
    c.jcc(JB, subU);           // CF==1 (unsigned overflow): subtract p after wrap
    c.cmp_rr64(RAX, R14);
    c.jcc(JB, doneU);          // if sum < p, keep
    c.bind(subU);
    c.sub_rr64(RAX, R14);
    c.bind(doneU);
    c.mov_mr64(R12, 0, RAX);
    // nv = (u - t) mod p
    c.mov_rr64(RAX, RBX);
    c.sub_rr64(RAX, R15);
    int doneV = c.newLabel();
    c.jcc(JAE, doneV);         // no borrow
    c.add_rr64(RAX, R14);      // borrow: +p
    c.bind(doneV);
    c.mov_mr64(R13, 0, RAX);
    c.pop64(R15); c.pop64(R14); c.pop64(R13); c.pop64(R12); c.pop64(RBX);
    c.ret();
}

#endif // x86-64

struct State {
    JitPolicy policy = JitPolicy::Auto;
    bool forceCompileFail = false;
    int liveS = 0, liveM = 0, liveB = 0;
    JitStats stats;
#if defined(__x86_64__) || defined(_M_X64)
    Kernel mulK, addcK, subcK, nttK;
    bool mulTried = false, addcTried = false, subcTried = false, nttTried = false;
#endif
};

class Engine {
public:
    std::shared_ptr<State> st;
    Engine() : st(std::make_shared<State>()) {}

    static bool supported() {
#if defined(__x86_64__) || defined(_M_X64)
        return true;
#else
        return false;
#endif
    }
    static const char *archName() {
#if defined(__x86_64__) || defined(_M_X64)
#if defined(_WIN32)
        return "x86_64-win64";
#else
        return "x86_64-sysv";
#endif
#else
        return "unsupported-non-x86_64";
#endif
    }
    static int maxLiveS() { return 7; }
    static int maxLiveM() { return 6; }
    static int maxLiveB() { return 16; }

    JitPolicy policy() const { return st->policy; }
    void setPolicy(JitPolicy p) { st->policy = p; }
    bool setPolicyFromString(const std::string &s) {
        bool ok = true;
        JitPolicy p = parseJitPolicy(s, &ok);
        if (!ok) { st->policy = JitPolicy::Auto; st->stats.invalidPolicyFallbacks++; return false; }
        st->policy = p;
        return true;
    }
    void setPressure(int s, int m, int b) { st->liveS = s; st->liveM = m; st->liveB = b; }
    void setForceCompileFail(bool v) { st->forceCompileFail = v; }
    const JitStats &stats() const { return st->stats; }
    void resetStats() { st->stats = JitStats(); }
    void noteFallback() { st->stats.fallbacks++; }

    bool pressureOK() const {
        return st->liveS <= maxLiveS() && st->liveM <= maxLiveM() && st->liveB <= maxLiveB();
    }
    bool canExecute() const {
        if (!supported()) { return false; }
        if (st->policy == JitPolicy::Off) return false;
        if (!pressureOK()) return false;
        return true;
    }

#if defined(__x86_64__) || defined(_M_X64)
    bool ensureMul() {
        if (st->mulK.compiled) return true;
        if (st->forceCompileFail) { st->mulK.err = "forced compile failure"; st->stats.compileFailures++; return false; }
        if (st->mulTried) return false;
        st->mulTried = true;
        st->mulK.err.clear();
        x64::Code c; buildSchoolbook(c);
        if (!st->mulK.build(c)) { st->stats.compileFailures++; return false; }
        return true;
    }
    bool ensureAddc() {
        if (st->addcK.compiled) return true;
        if (st->forceCompileFail) { st->addcK.err = "forced compile failure"; st->stats.compileFailures++; return false; }
        if (st->addcTried) return false;
        st->addcTried = true;
        st->addcK.err.clear();
        x64::Code c; buildAddc(c);
        if (!st->addcK.build(c)) { st->stats.compileFailures++; return false; }
        return true;
    }
    bool ensureSubc() {
        if (st->subcK.compiled) return true;
        if (st->forceCompileFail) { st->subcK.err = "forced compile failure"; st->stats.compileFailures++; return false; }
        if (st->subcTried) return false;
        st->subcTried = true;
        st->subcK.err.clear();
        x64::Code c; buildSubc(c);
        if (!st->subcK.build(c)) { st->stats.compileFailures++; return false; }
        return true;
    }
    bool ensureNtt() {
        if (st->nttK.compiled) return true;
        if (st->forceCompileFail) { st->nttK.err = "forced compile failure"; st->stats.compileFailures++; return false; }
        if (st->nttTried) return false;
        st->nttTried = true;
        st->nttK.err.clear();
        x64::Code c; buildNttButterfly(c);
        if (!st->nttK.build(c)) { st->stats.compileFailures++; return false; }
        return true;
    }
#endif

    static void trimVec(std::vector<u64> &v) { while (!v.empty() && v.back() == 0) v.pop_back(); }

    bool executeMul(const std::vector<u64> &a, const std::vector<u64> &b, std::vector<u64> &out) {
        if (!canExecute()) {
            if (!supported()) st->stats.unsupported++;
            else if (!pressureOK()) st->stats.spills++;
            st->stats.fallbacks++;
            return false;
        }
        if (a.empty() || b.empty()) { out.clear(); st->stats.jitCalls++; return true; }
        if (a.size() > 0xFFFFFFFFULL || b.size() > 0xFFFFFFFFULL) { st->stats.fallbacks++; return false; }
#if defined(__x86_64__) || defined(_M_X64)
        if (!ensureMul()) { st->stats.fallbacks++; return false; }
        typedef void (*MulFn)(u64 *, const u64 *, const u64 *, u64);
        MulFn fn = (MulFn)st->mulK.fn;
        out.assign(a.size() + b.size(), 0);
        u64 packed = (u64)a.size() | ((u64)b.size() << 32);
        fn(out.data(), a.data(), b.data(), packed);
        trimVec(out);
        st->stats.jitCalls++;
        return true;
#else
        st->stats.unsupported++; st->stats.fallbacks++; return false;
#endif
    }

    bool executeAddc(const std::vector<u64> &a, const std::vector<u64> &b, bool cin,
                     std::vector<u64> &out, bool &cout) {
        if (!canExecute()) {
            if (!supported()) st->stats.unsupported++;
            else if (!pressureOK()) st->stats.spills++;
            st->stats.fallbacks++;
            return false;
        }
        size_t n = a.size() > b.size() ? a.size() : b.size();
        if (n == 0) {
            out.clear();
            if (cin) out.push_back(1);
            cout = false;
            st->stats.jitCalls++;
            return true;
        }
        if (n > 0xFFFFFFFFULL) { st->stats.fallbacks++; return false; }
#if defined(__x86_64__) || defined(_M_X64)
        if (!ensureAddc()) { st->stats.fallbacks++; return false; }
        typedef u64 (*AddcFn)(u64 *, const u64 *, const u64 *, u64);
        AddcFn fn = (AddcFn)st->addcK.fn;
        std::vector<u64> aa, bb;
        const u64 *ap = a.data(), *bp = b.data();
        if (a.size() != n || b.size() != n) {
            aa = a; bb = b; aa.resize(n, 0); bb.resize(n, 0);
            ap = aa.data(); bp = bb.data();
        }
        out.assign(n, 0);
        u64 packed = (u64)n | (cin ? (1ULL << 32) : 0ULL);
        u64 c = fn(out.data(), ap, bp, packed);
        cout = (c != 0);
        if (cout) out.push_back(1);
        trimVec(out);
        st->stats.jitCalls++;
        return true;
#else
        st->stats.unsupported++; st->stats.fallbacks++; return false;
#endif
    }

    bool executeSubc(const std::vector<u64> &a, const std::vector<u64> &b, bool bin,
                     std::vector<u64> &out, bool &bout) {
        if (!canExecute()) {
            if (!supported()) st->stats.unsupported++;
            else if (!pressureOK()) st->stats.spills++;
            st->stats.fallbacks++;
            return false;
        }
        size_t n = a.size() > b.size() ? a.size() : b.size();
        if (n == 0) {
            out.clear();
            bout = bin;
            st->stats.jitCalls++;
            return true;
        }
        if (n > 0xFFFFFFFFULL) { st->stats.fallbacks++; return false; }
#if defined(__x86_64__) || defined(_M_X64)
        if (!ensureSubc()) { st->stats.fallbacks++; return false; }
        typedef u64 (*SubcFn)(u64 *, const u64 *, const u64 *, u64);
        SubcFn fn = (SubcFn)st->subcK.fn;
        std::vector<u64> aa, bb;
        const u64 *ap = a.data(), *bp = b.data();
        if (a.size() != n || b.size() != n) {
            aa = a; bb = b; aa.resize(n, 0); bb.resize(n, 0);
            ap = aa.data(); bp = bb.data();
        }
        out.assign(n, 0);
        u64 packed = (u64)n | (bin ? (1ULL << 32) : 0ULL);
        u64 c = fn(out.data(), ap, bp, packed);
        bout = (c != 0);
        trimVec(out);
        st->stats.jitCalls++;
        return true;
#else
        st->stats.unsupported++; st->stats.fallbacks++; return false;
#endif
    }

    bool canExecuteNtt(u64 u, u64 v, u64 w, u64 p) const {
        return canExecute() && p >= 2 && u < p && v < p && w < p;
    }
    bool executeNtt(u64 u, u64 v, u64 w, u64 p, u64 &nu, u64 &nv) {
        if (!canExecute()) {
            if (!supported()) st->stats.unsupported++;
            else if (!pressureOK()) st->stats.spills++;
            st->stats.fallbacks++;
            return false;
        }
        if (p < 2 || u >= p || v >= p || w >= p) { st->stats.fallbacks++; return false; }
#if defined(__x86_64__) || defined(_M_X64)
        if (!ensureNtt()) { st->stats.fallbacks++; return false; }
        typedef void (*NttFn)(u64 *, u64 *, const u64 *, u64);
        NttFn fn = (NttFn)st->nttK.fn;
        u64 a = u, b = v, c = w;
        fn(&a, &b, &c, p);
        nu = a; nv = b;
        st->stats.jitCalls++;
        return true;
#else
        st->stats.unsupported++; st->stats.fallbacks++; return false;
#endif
    }

    std::string kernelErrors() const {
        std::string s;
#if defined(__x86_64__) || defined(_M_X64)
        if (!st->mulK.err.empty()) s += "mul:" + st->mulK.err + ";";
        if (!st->addcK.err.empty()) s += "addc:" + st->addcK.err + ";";
        if (!st->subcK.err.empty()) s += "subc:" + st->subcK.err + ";";
        if (!st->nttK.err.empty()) s += "ntt:" + st->nttK.err + ";";
#endif
        return s;
    }
};

} // namespace gjjit

#endif // GJ_JIT_H