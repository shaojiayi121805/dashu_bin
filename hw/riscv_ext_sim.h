// HW-03: RV32IM + GJ custom-0 extension simulator, encoder/decoder and ELF32 loader.
//
// Custom extension encoding (canonical R-type, opcode=custom-0=0x0B, funct7=0x00):
//   gj.mfma  rd, rs1, rs2 : funct3=0  {x[rd+1],x[rd]} = x[rs1]*x[rs2] + {x[rd+1],x[rd]}  (rd even)
//   gj.mulhu rd, rs1, rs2 : funct3=1  x[rd] = high32(x[rs1]*x[rs2])
//   gj.addc  rd, rs1, rs2 : funct3=2  {x[rd+1],x[rd]} = x[rs1] + x[rs2]                    (rd even)
// The same encodings are emitted by hw/gj_riscv_ext_asm.h via GNU as `.insn`, accepted by
// riscv64-linux-gnu-gcc, and decoded here.  Base RV32I + M are implemented so a baseline
// RV32IM binary can be run for a same-simulator performance comparison.
// Not implemented: compressed (RVC) instructions, CSR/privileged modes, interrupts, F/D.
#ifndef GJ_RISCV_EXT_SIM_H
#define GJ_RISCV_EXT_SIM_H

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace gjrv {

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using i32 = std::int32_t;

constexpr u32 OPCODE_CUSTOM0 = 0x0B;
constexpr int MEM_BYTES = 4 * 1024 * 1024; // 4 MiB flat byte-addressed memory

inline u32 encodeR(u32 opcode, u32 rd, u32 funct3, u32 rs1, u32 rs2, u32 funct7) {
    return ((funct7 & 0x7f) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) |
           ((funct3 & 7) << 12) | ((rd & 31) << 7) | (opcode & 0x7f);
}
inline u32 encodeI(u32 opcode, u32 rd, u32 funct3, u32 rs1, int imm) {
    return (((u32)imm & 0xfff) << 20) | ((rs1 & 31) << 15) | ((funct3 & 7) << 12) |
           ((rd & 31) << 7) | (opcode & 0x7f);
}
inline u32 encodeS(u32 opcode, u32 funct3, u32 rs1, u32 rs2, int imm) {
    u32 u = (u32)imm;
    return (((u >> 5) & 0x7f) << 25) | ((rs2 & 31) << 20) | ((rs1 & 31) << 15) |
           ((funct3 & 7) << 12) | ((u & 0x1f) << 7) | (opcode & 0x7f);
}
inline u32 encodeB(u32 opcode, u32 funct3, u32 rs1, u32 rs2, int imm) {
    u32 u = (u32)imm;
    return (((u >> 12) & 1) << 31) | (((u >> 5) & 0x3f) << 25) | ((rs2 & 31) << 20) |
           ((rs1 & 31) << 15) | ((funct3 & 7) << 12) | (((u >> 1) & 0xf) << 8) |
           (((u >> 11) & 1) << 7) | (opcode & 0x7f);
}
inline u32 encodeU(u32 opcode, u32 rd, u32 imm20) {
    return ((imm20 & 0xfffff) << 12) | ((rd & 31) << 7) | (opcode & 0x7f);
}
inline u32 encodeJ(u32 opcode, u32 rd, int imm) {
    u32 u = (u32)imm;
    return (((u >> 20) & 1) << 31) | (((u >> 1) & 0x3ff) << 21) | (((u >> 11) & 1) << 20) |
           (((u >> 12) & 0xff) << 12) | ((rd & 31) << 7) | (opcode & 0x7f);
}
// GJ extension canonical encoding: opcode=0x0B, funct7=0, funct3 selects the op.
inline u32 encodeGj(u32 funct3, u32 rd, u32 rs1, u32 rs2) {
    return encodeR(OPCODE_CUSTOM0, rd, funct3, rs1, rs2, 0x00);
}
inline bool isGj(u32 w) { return (w & 0x7f) == OPCODE_CUSTOM0; }
inline u32 gjFunct3(u32 w) { return (w >> 12) & 7; }
inline u32 gjRd(u32 w) { return (w >> 7) & 31; }
inline u32 gjRs1(u32 w) { return (w >> 15) & 31; }
inline u32 gjRs2(u32 w) { return (w >> 20) & 31; }

inline i32 sext(u32 v, int bits) {
    u32 m = 1u << (bits - 1);
    return (i32)((v ^ m) - m);
}

struct StepInfo {
    u32 pc = 0;
    u32 word = 0;
    int cycles = 1;
    bool custom = false;
    bool branch = false;
    bool taken = false;
    std::string name;
};

// Register usage masks for cycle-level pipeline scheduling in hw/riscv_cycle.h.
struct RegUse {
    u64 readMask = 0;   // bit i = x[i] read
    u64 writeMask = 0;  // bit i = x[i] written
    int latency = 1;    // result available latency (cycles)
    int unit = 0;       // 0=alu, 1=mul, 2=div, 3=mem/branch
    int ii = 1;         // initiation interval (structural occupancy)
    bool branch = false;
};

inline bool isMulWord(u32 w) {
    return (w & 0x7f) == 0x33 && ((w >> 25) & 0x7f) == 0x01;
}

inline RegUse regUseOf(u32 w) {
    RegUse r;
    const u32 op = w & 0x7f;
    const u32 rd = (w >> 7) & 31, rs1 = (w >> 15) & 31, rs2 = (w >> 20) & 31;
    const u32 f3 = (w >> 12) & 7;
    auto rdBit = [&](u32 d) { return d ? (1ULL << d) : 0ULL; };
    switch (op) {
        case 0x37: // LUI
        case 0x17: // AUIPC
            r.writeMask |= rdBit(rd); break;
        case 0x6f: // JAL
            r.writeMask |= rdBit(rd); r.branch = true; break;
        case 0x67: // JALR
            r.readMask |= rdBit(rs1); r.writeMask |= rdBit(rd); r.branch = true; break;
        case 0x63: // branches
            r.readMask |= rdBit(rs1) | rdBit(rs2); r.branch = true; break;
        case 0x03: // loads
            r.readMask |= rdBit(rs1); r.writeMask |= rdBit(rd); r.unit = 3; r.latency = 3; break;
        case 0x23: // stores
            r.readMask |= rdBit(rs1) | rdBit(rs2); r.unit = 3; break;
        case 0x13: // OP-IMM
            r.readMask |= rdBit(rs1); r.writeMask |= rdBit(rd); break;
        case 0x33: { // OP / M
            r.readMask |= rdBit(rs1) | rdBit(rs2); r.writeMask |= rdBit(rd);
            if (isMulWord(w)) {
                if (f3 == 4 || f3 == 5 || f3 == 6 || f3 == 7) {
                    r.latency = 12; r.unit = 2; r.ii = 12;
                } else {
                    r.latency = 3; r.unit = 1; r.ii = 1;
                }
            }
            break;
        }
        case 0x0f: // FENCE
        case 0x73: // ECALL/EBREAK
            break;
        case OPCODE_CUSTOM0: {
            const u32 f7 = (w >> 25) & 0x7f;
            if (f7 != 0) break;
            if (f3 == 0) { // gj.mfma: rd pair read+write, rs1, rs2
                r.readMask |= rdBit(rs1) | rdBit(rs2) | rdBit(rd) | rdBit((rd + 1) & 31);
                r.writeMask |= rdBit(rd) | rdBit((rd + 1) & 31);
                r.latency = 3; r.unit = 1; r.ii = 1;
            } else if (f3 == 1) { // gj.mulhu
                r.readMask |= rdBit(rs1) | rdBit(rs2); r.writeMask |= rdBit(rd);
                r.latency = 3; r.unit = 1; r.ii = 1;
            } else if (f3 == 2) { // gj.addc: rd pair read+write
                r.readMask |= rdBit(rs1) | rdBit(rs2) | rdBit(rd) | rdBit((rd + 1) & 31);
                r.writeMask |= rdBit(rd) | rdBit((rd + 1) & 31);
                r.latency = 1;
            }
            break;
        }
        default: break;
    }
    return r;
}

inline const char *customName(u32 f3) {
    switch (f3) {
        case 0: return "gj.mfma";
        case 1: return "gj.mulhu";
        case 2: return "gj.addc";
        default: return "gj.unknown";
    }
}

inline std::string disasm(u32 w) {
    const u32 op = w & 0x7f;
    const u32 rd = (w >> 7) & 31, rs1 = (w >> 15) & 31, rs2 = (w >> 20) & 31;
    const u32 f3 = (w >> 12) & 7, f7 = (w >> 25) & 0x7f;
    char buf[128];
    auto X = [](u32 i, char *b) { std::snprintf(b, 8, "x%u", i); };
    char a[8], b[8], c[8]; X(rd, a); X(rs1, b); X(rs2, c);
    switch (op) {
        case 0x37: std::snprintf(buf, sizeof buf, "lui %s,0x%x", a, w >> 12); return buf;
        case 0x17: std::snprintf(buf, sizeof buf, "auipc %s,0x%x", a, w >> 12); return buf;
        case 0x6f: {
            u32 u = ((w >> 31) << 20) | (((w >> 12) & 0xff) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3ff) << 1);
            std::snprintf(buf, sizeof buf, "jal %s,%d", a, (int)sext(u, 21)); return buf;
        }
        case 0x67: std::snprintf(buf, sizeof buf, "jalr %s,%d(%s)", a, (int)sext(w >> 20, 12), b); return buf;
        case 0x63: {
            const char *n = f3 == 0 ? "beq" : f3 == 1 ? "bne" : f3 == 4 ? "blt" : f3 == 5 ? "bge" : f3 == 6 ? "bltu" : f3 == 7 ? "bgeu" : "b?";
            u32 u = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3f) << 5) | (((w >> 8) & 0xf) << 1);
            std::snprintf(buf, sizeof buf, "%s %s,%s,%d", n, b, c, (int)sext(u, 13)); return buf;
        }
        case 0x03: {
            const char *n = f3 == 0 ? "lb" : f3 == 1 ? "lh" : f3 == 2 ? "lw" : f3 == 4 ? "lbu" : f3 == 5 ? "lhu" : "l?";
            std::snprintf(buf, sizeof buf, "%s %s,%d(%s)", n, a, (int)sext(w >> 20, 12), b); return buf;
        }
        case 0x23: {
            const char *n = f3 == 0 ? "sb" : f3 == 1 ? "sh" : f3 == 2 ? "sw" : "s?";
            u32 imm = ((w >> 25) << 5) | ((w >> 7) & 0x1f);
            std::snprintf(buf, sizeof buf, "%s %s,%d(%s)", n, c, (int)sext(imm, 12), b); return buf;
        }
        case 0x13: {
            const char *n = f3 == 0 ? "addi" : f3 == 2 ? "slti" : f3 == 3 ? "sltiu" : f3 == 4 ? "xori" : f3 == 6 ? "ori" : f3 == 7 ? "andi" : f3 == 1 ? "slli" : (f7 == 0x20 ? "srai" : "srli");
            int imm = (f3 == 1 || f3 == 5) ? (int)(rs2) : (int)sext(w >> 20, 12);
            std::snprintf(buf, sizeof buf, "%s %s,%s,%d", n, a, b, imm); return buf;
        }
        case 0x33: {
            const char *n;
            if (f7 == 0x01) {
                const char *m[] = {"mul", "mulh", "mulhsu", "mulhu", "div", "divu", "rem", "remu"};
                n = m[f3];
            } else if (f7 == 0x20) n = f3 == 0 ? "sub" : f3 == 5 ? "sra" : "op?";
            else { const char *m[] = {"add", "sll", "slt", "sltu", "xor", "srl", "or", "and"}; n = m[f3]; }
            std::snprintf(buf, sizeof buf, "%s %s,%s,%s", n, a, b, c); return buf;
        }
        case OPCODE_CUSTOM0: std::snprintf(buf, sizeof buf, "%s %s,%s,%s", customName(f3), a, b, c); return buf;
        case 0x0f: return "fence";
        case 0x73: return (w >> 20) == 0 ? "ecall" : "ebreak";
        default: std::snprintf(buf, sizeof buf, ".word 0x%08x", w); return buf;
    }
}

struct Core {
    u32 x[32] = {};
    u32 pc = 0;
    bool halted = false;
    bool ecall = false;
    u64 instret = 0;
    u64 cycles = 0;
    std::vector<std::uint8_t> mem;

    Core() : mem(MEM_BYTES, 0) {}

    u8 read8(u32 a) const { return a < mem.size() ? mem[a] : 0; }
    u16 read16(u32 a) const { return (u16)read8(a) | ((u16)read8(a + 1) << 8); }
    u32 read32(u32 a) const { return (u32)read8(a) | ((u32)read8(a + 1) << 8) | ((u32)read8(a + 2) << 16) | ((u32)read8(a + 3) << 24); }
    void write8(u32 a, u8 v) { if (a < mem.size()) mem[a] = v; }
    void write16(u32 a, u16 v) { write8(a, (u8)v); write8(a + 1, (u8)(v >> 8)); }
    void write32(u32 a, u32 v) { for (int i = 0; i < 4; ++i) write8(a + i, (u8)(v >> (8 * i))); }
    void putWord(u32 addr, u32 w) { write32(addr, w); }

    void setX(u32 rd, u32 v) { if (rd) x[rd] = v; }

    // Backwards-compatible direct custom-instruction helper (uses canonical funct3).
    bool execGj(u32 funct3, u32 rd, u32 rs1, u32 rs2) {
        u64 a = x[rs1 & 31], b = x[rs2 & 31];
        if (funct3 == 0) {
            u64 acc = ((u64)x[(rd + 1) & 31] << 32) | x[rd & 31];
            u64 r = a * b + acc;
            setX(rd & 31, (u32)r);
            setX((rd + 1) & 31, (u32)(r >> 32));
            return true;
        }
        if (funct3 == 1) { setX(rd & 31, (u32)((a * b) >> 32)); return true; }
        if (funct3 == 2) {
            u64 r = a + b;
            setX(rd & 31, (u32)r);
            setX((rd + 1) & 31, (u32)(r >> 32));
            return true;
        }
        return false;
    }

    bool step(StepInfo *info = nullptr, std::string *err = nullptr) {
        StepInfo st;
        st.pc = pc;
        if (halted) { if (info) *info = st; return false; }
        if (pc & 3) { if (err) *err = "misaligned pc"; return false; }
        u32 w = read32(pc);
        st.word = w;
        const u32 op = w & 0x7f;
        const u32 rd = (w >> 7) & 31, f3 = (w >> 12) & 7;
        const u32 rs1 = (w >> 15) & 31, rs2 = (w >> 20) & 31, f7 = (w >> 25) & 0x7f;
        const i32 si = sext(w >> 20, 12);
        u32 next = pc + 4;
        int cyc = 1;
        bool branch = false, taken = false;
        switch (op) {
            case 0x37: setX(rd, w & 0xfffff000u); st.name = "lui"; break;
            case 0x17: setX(rd, pc + (w & 0xfffff000u)); st.name = "auipc"; break;
            case 0x6f: {
                u32 u = (((w >> 31) & 1) << 20) | (((w >> 12) & 0xff) << 12) | (((w >> 20) & 1) << 11) | (((w >> 21) & 0x3ff) << 1);
                setX(rd, pc + 4); next = pc + (u32)sext(u, 21); branch = true; taken = true; st.name = "jal"; break;
            }
            case 0x67: {
                u32 t = (x[rs1] + (u32)si) & ~1u;
                setX(rd, pc + 4); next = t; branch = true; taken = true; st.name = "jalr"; break;
            }
            case 0x63: {
                u32 u = (((w >> 31) & 1) << 12) | (((w >> 7) & 1) << 11) | (((w >> 25) & 0x3f) << 5) | (((w >> 8) & 0xf) << 1);
                i32 off = sext(u, 13);
                bool tk = false;
                switch (f3) {
                    case 0: tk = x[rs1] == x[rs2]; break;
                    case 1: tk = x[rs1] != x[rs2]; break;
                    case 4: tk = (i32)x[rs1] < (i32)x[rs2]; break;
                    case 5: tk = (i32)x[rs1] >= (i32)x[rs2]; break;
                    case 6: tk = x[rs1] < x[rs2]; break;
                    case 7: tk = x[rs1] >= x[rs2]; break;
                    default: if (err) *err = "illegal branch funct3"; return false;
                }
                if (tk) next = pc + (u32)off;
                branch = true; taken = tk; st.name = "branch"; break;
            }
            case 0x03: {
                u32 addr = x[rs1] + (u32)si;
                u32 v = 0;
                switch (f3) {
                    case 0: v = (u32)(i32)(std::int8_t)read8(addr); break;
                    case 1: v = (u32)(i32)(std::int16_t)read16(addr); break;
                    case 2: v = read32(addr); break;
                    case 4: v = read8(addr); break;
                    case 5: v = read16(addr); break;
                    default: if (err) *err = "illegal load funct3"; return false;
                }
                setX(rd, v); cyc = 3; st.name = "load"; break;
            }
            case 0x23: {
                u32 imm = ((w >> 25) << 5) | ((w >> 7) & 0x1f);
                u32 addr = x[rs1] + (u32)sext(imm, 12);
                if (f3 == 0) write8(addr, (u8)x[rs2]);
                else if (f3 == 1) write16(addr, (u16)x[rs2]);
                else if (f3 == 2) write32(addr, x[rs2]);
                else { if (err) *err = "illegal store funct3"; return false; }
                st.name = "store"; break;
            }
            case 0x13: {
                u32 a = x[rs1], sh = rs2 & 31, v = 0;
                switch (f3) {
                    case 0: v = a + (u32)si; break;
                    case 2: v = ((i32)a < si) ? 1u : 0u; break;
                    case 3: v = (a < (u32)si) ? 1u : 0u; break;
                    case 4: v = a ^ (u32)si; break;
                    case 6: v = a | (u32)si; break;
                    case 7: v = a & (u32)si; break;
                    case 1: if (f7 != 0) { if (err) *err = "illegal slli"; return false; } v = a << sh; break;
                    case 5:
                        if (f7 == 0) v = a >> sh;
                        else if (f7 == 0x20) v = (u32)((i32)a >> sh);
                        else { if (err) *err = "illegal shift imm"; return false; }
                        break;
                }
                setX(rd, v); st.name = "op-imm"; break;
            }
            case 0x33: {
                u32 a = x[rs1], b = x[rs2], v = 0;
                if (f7 == 0x01) {
                    switch (f3) {
                        case 0: v = a * b; break;
                        case 1: v = (u32)(((std::int64_t)(i32)a * (std::int64_t)(i32)b) >> 32); break;
                        case 2: v = (u32)(((std::int64_t)(i32)a * (u64)b) >> 32); break;
                        case 3: v = (u32)(((u64)a * b) >> 32); break;
                        case 4: v = b == 0 ? 0xffffffffu : ((i32)a == INT32_MIN && (i32)b == -1) ? a : (u32)((i32)a / (i32)b); break;
                        case 5: v = b == 0 ? 0xffffffffu : a / b; break;
                        case 6: v = b == 0 ? a : ((i32)a == INT32_MIN && (i32)b == -1) ? 0 : (u32)((i32)a % (i32)b); break;
                        case 7: v = b == 0 ? a : a % b; break;
                    }
                    cyc = (f3 >= 4) ? 12 : 3;
                    st.name = "mul";
                } else if (f7 == 0x00) {
                    switch (f3) {
                        case 0: v = a + b; break;
                        case 1: v = a << (b & 31); break;
                        case 2: v = ((i32)a < (i32)b) ? 1u : 0u; break;
                        case 3: v = a < b ? 1u : 0u; break;
                        case 4: v = a ^ b; break;
                        case 5: v = a >> (b & 31); break;
                        case 6: v = a | b; break;
                        case 7: v = a & b; break;
                    }
                    st.name = "op";
                } else if (f7 == 0x20) {
                    if (f3 == 0) v = a - b;
                    else if (f3 == 5) v = (u32)((i32)a >> (b & 31));
                    else { if (err) *err = "illegal op funct3"; return false; }
                    st.name = "op";
                } else { if (err) *err = "illegal op funct7"; return false; }
                setX(rd, v); break;
            }
            case OPCODE_CUSTOM0: {
                if (f7 != 0) { if (err) *err = "illegal custom funct7"; return false; }
                if ((f3 == 0 || f3 == 2) && (rd & 1)) { if (err) *err = "gj pair instruction needs even rd"; return false; }
                if (!execGj(f3, rd, rs1, rs2)) { if (err) *err = "unknown gj funct3"; return false; }
                st.custom = true;
                cyc = (f3 == 2) ? 1 : 3;
                st.name = customName(f3);
                break;
            }
            case 0x0f: st.name = "fence"; break;
            case 0x73:
                if ((w >> 20) == 0) { st.name = "ecall"; halted = true; ecall = true; next = pc; }
                else { st.name = "ebreak"; halted = true; next = pc; }
                break;
            default:
                if (err) *err = "illegal instruction 0x" + hex8(w);
                return false;
        }
        x[0] = 0;
        pc = next;
        instret++;
        cycles += (u64)cyc;
        st.cycles = cyc; st.branch = branch; st.taken = taken;
        if (info) *info = st;
        return true;
    }

    static std::string hex8(u32 v) {
        char b[16]; std::snprintf(b, sizeof b, "%08x", v); return b;
    }

    bool run(u64 maxSteps = 1000000, std::string *err = nullptr) {
        while (!halted) {
            if (instret >= maxSteps) { if (err) *err = "step limit"; return false; }
            if (!step(nullptr, err)) return false;
        }
        return true;
    }

    // Minimal ELF32 little-endian RISC-V loader for bare-metal test programs.
    bool loadElf(const std::string &path, std::string *err = nullptr) {
        std::ifstream f(path, std::ios::binary);
        if (!f) { if (err) *err = "cannot open ELF"; return false; }
        std::vector<u8> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (d.size() < 52 || d[0] != 0x7f || d[1] != 'E' || d[2] != 'L' || d[3] != 'F') { if (err) *err = "not ELF"; return false; }
        if (d[4] != 1 || d[5] != 1) { if (err) *err = "need ELF32 little-endian"; return false; }
        auto u16at = [&](size_t o) { return (u32)d[o] | ((u32)d[o + 1] << 8); };
        auto u32at = [&](size_t o) { return (u32)d[o] | ((u32)d[o + 1] << 8) | ((u32)d[o + 2] << 16) | ((u32)d[o + 3] << 24); };
        if (u16at(18) != 243) { if (err) *err = "not RISC-V ELF"; return false; }
        u32 entry = u32at(24), phoff = u32at(28), phentsize = u16at(42), phnum = u16at(44);
        for (u32 i = 0; i < phnum; ++i) {
            size_t o = phoff + (size_t)i * phentsize;
            if (o + 32 > d.size()) { if (err) *err = "bad phdr"; return false; }
            u32 type = u32at(o), off = u32at(o + 4), vaddr = u32at(o + 8), filesz = u32at(o + 16), memsz = u32at(o + 20);
            if (type != 1) continue;
            if (vaddr + memsz > mem.size() || off + filesz > d.size()) { if (err) *err = "segment out of memory"; return false; }
            for (u32 k = 0; k < filesz; ++k) mem[vaddr + k] = d[off + k];
            for (u32 k = filesz; k < memsz; ++k) mem[vaddr + k] = 0;
        }
        pc = entry;
        halted = false;
        return true;
    }
};

} // namespace gjrv

#endif