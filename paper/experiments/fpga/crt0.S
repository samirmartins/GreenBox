  .section .text.init
  .globl _start
_start:
  li sp, 0x20000
  la t0, __bss_start
  la t1, _end
1: bgeu t0, t1, 2f
  sw zero, 0(t0)
  addi t0, t0, 4
  j 1b
2:
#ifdef FPU
  li t0, 0x6000      /* mstatus.FS = dirty: enable the FPU */
  csrs mstatus, t0
#endif
  call main
  li t0, 0x44A00004
  sw zero, 0(t0)
3: j 3b
