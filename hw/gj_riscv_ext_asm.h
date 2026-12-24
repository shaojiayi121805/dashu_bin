// Canonical RV32 custom-0 encodings for the GJ extension, accepted by GNU as.
// opcode=0x0B (custom-0), funct7=0x00, funct3 selects the operation.
//   gj.mfma  rd, rs1, rs2 : rd even, {x[rd+1],x[rd]} = x[rs1]*x[rs2] + {x[rd+1],x[rd]}
//   gj.mulhu rd, rs1, rs2 : x[rd] = high32(x[rs1]*x[rs2])
//   gj.addc  rd, rs1, rs2 : rd even, {x[rd+1],x[rd]} = x[rs1] + x[rs2]
#ifndef GJ_RISCV_EXT_ASM_H
#define GJ_RISCV_EXT_ASM_H

#define GJ_MFMA(rd, rs1, rs2)  .insn r 0x0B, 0, 0x00, rd, rs1, rs2
#define GJ_MULHU(rd, rs1, rs2) .insn r 0x0B, 1, 0x00, rd, rs1, rs2
#define GJ_ADDC(rd, rs1, rs2)  .insn r 0x0B, 2, 0x00, rd, rs1, rs2

#endif