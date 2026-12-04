/*
 * Copyright 2026 The ExecuTorch Authors.
 *
 * This source code is licensed under the BSD-style license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Boot stub for the qemu virt RISC-V baremetal runner: install a trap
// handler, set sp, enable FPU, zero .bss, run C++ static ctors via
// __libc_init_array, jump to main. On return, call baremetal_exit so qemu
// terminates deterministically.

#if __riscv_xlen == 64
#define SX sd
#define XLEN_BYTES 8
#define XWORD .dword
#else
#define SX sw
#define XLEN_BYTES 4
#define XWORD .word
#endif

// See semihosting.h: the slli/ebreak/srai sequence must stay uncompressed.
.macro SEMIHOST op, arg
    li      a0, \op
    la      a1, \arg
    .option push
    .option norvc
    slli    x0, x0, 0x1f
    ebreak
    srai    x0, x0, 0x7
    .option pop
.endm

    .section .text.boot, "ax"
    .globl _start
    .type _start, @function
_start:
    // Without a trap vector any fault re-traps forever and qemu hangs silently.
    la      t0, trap_handler
    csrw    mtvec, t0

    la      sp, _stack_top

    // mstatus.FS resets to Off in M-mode, so any FP insn (libstdc++ template
    // code emits fsd/fld) traps. We have no trap vector, so the CPU would
    // loop on the fault. FS=Dirty (0b11 in bits 13-14) keeps the FPU live.
    li      t0, 0x6000
    csrs    mstatus, t0

    la      a0, _bss_start
    la      a1, _bss_end
1:
    bgeu    a0, a1, 2f
    SX      zero, 0(a0)
    addi    a0, a0, XLEN_BYTES
    j       1b
2:
    call    __libc_init_array
    li      a0, 0
    li      a1, 0
    call    main
    call    baremetal_exit
3:
    wfi
    j       3b

    .size _start, .-_start

    // Report and exit through semihosting only: sp may be what faulted.
    .balign 4
trap_handler:
    SEMIHOST 0x04, trap_msg
    SEMIHOST 0x20, trap_exit_block
4:
    j       4b

    .section .rodata
trap_msg:
    .asciz  "FATAL: unhandled trap (rerun qemu with -d int for mcause/mepc)\n"
    .balign XLEN_BYTES
trap_exit_block:
    // ADP_Stopped_ApplicationExit, status 1
    XWORD   0x20026, 1
