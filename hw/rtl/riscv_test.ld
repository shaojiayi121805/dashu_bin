OUTPUT_ARCH(riscv)
ENTRY(_start)
SECTIONS
{
  . = 0x00010000;
  .text : { *(.text*) }
  . = 0x00020000;
  .data : { *(.data*) *(.rodata*) *(.sdata*) *(.bss*) }
}