// A static Linux program for AArch64 that computes the price of an order with
// a small bytecode interpreter. It has what an engine has: a dispatcher that
// goes through a table of handlers, a loop whose branches depend on the input,
// a function that looks values up in a table, and vector arithmetic.
//
// Standard input is three numbers of 64 bits: quantity, price and membership.
// The program writes the total in cents and a digest of it.
//
//     clang --target=aarch64-linux-gnu -c aarch64-quote.s -o quote.o
//     ld.lld --image-base=0x400000 -z max-page-size=4096 quote.o -o quote
//     llvm-objcopy --strip-sections quote
//     xxd -p -c 32 quote
//
// The last command gives aarch64-quote.hex. `quote` is the start of the region
// that the tests recover, 0x401350, and `quoted` is its end.

.equ READ, 63
.equ WRITE, 64
.equ EXIT, 93

.equ REGISTERS, 32              // where the frame has the virtual registers

.text
.global _start
_start:
        mov     x0, #0
        adrp    x1, order
        add     x1, x1, :lo12:order
        mov     x2, #24
        mov     x8, #READ
        svc     #0
        cmp     x0, #24
        b.ne    failed

        adrp    x0, order
        add     x0, x0, :lo12:order
        adrp    x1, result
        add     x1, x1, :lo12:result
.global quote
quote:
        bl      interpret
.global quoted
quoted:
        bl      print
        mov     x0, #0
        mov     x8, #EXIT
        svc     #0
failed:
        mov     x0, #1
        mov     x8, #EXIT
        svc     #0

// interpret(order: x0, result: x1). A handler finds its operands at x21 and
// leaves whether to go on in w0.
interpret:
        stp     x29, x30, [sp, #-112]!
        mov     x29, sp
        stp     x19, x20, [sp, #16]
        stp     x21, x22, [sp, #96]
        mov     x19, x0
        mov     x20, x1
        adrp    x21, program
        add     x21, x21, :lo12:program
        adrp    x22, handlers
        add     x22, x22, :lo12:handlers
next:
        ldrb    w9, [x21], #1
        ldr     x9, [x22, w9, uxtw #3]
        blr     x9
        cbnz    w0, next
        ldp     x21, x22, [sp, #96]
        ldp     x19, x20, [sp, #16]
        ldp     x29, x30, [sp], #112
        ret

// Get two operands: the number of a register in x9, and any number in x10.
.macro operands
        ldrb    w9, [x21], #1
        ldrb    w10, [x21], #1
        add     x11, x29, #REGISTERS
.endm

// Get the numbers of two registers in x9 and x10 and their values in x12, x13.
.macro values
        operands
        ldr     x12, [x11, x9, lsl #3]
        ldr     x13, [x11, x10, lsl #3]
.endm

.macro finish value
        str     \value, [x11, x9, lsl #3]
        mov     w0, #1
        ret
.endm

load_field:                     // field r, offset
        operands
        ldr     x12, [x19, x10]
        finish  x12

load_constant:                  // constant r, number
        operands
        finish  x10

add_register:                   // add r, s
        values
        add     x12, x12, x13
        finish  x12

subtract:                       // subtract r, s
        values
        sub     x12, x12, x13
        finish  x12

multiply:                       // multiply r, s
        values
        mul     x12, x12, x13
        finish  x12

divide:                         // divide r, s
        values
        udiv    x12, x12, x13
        finish  x12

skip_if_less:                   // skip r, s, bytes
        values
        ldrb    w14, [x21], #1
        cmp     x12, x13
        b.hs    1f
        add     x21, x21, x14
1:      mov     w0, #1
        ret

// Mix the lower half of s into r, byte by byte.
mix:                            // mix r, s
        stp     x30, x23, [sp, #-16]!
        values
        mov     x15, #4
1:      mov     x0, x12
        mov     x1, x13
        bl      substitute
        mov     x12, x0
        lsr     x13, x13, #8
        subs    x15, x15, #1
        b.ne    1b
        ldp     x30, x23, [sp], #16
        finish  x12

// substitute(digest: x0, value: x1): the digest without its lowest byte, and
// what the table has for that byte.
substitute:
        eor     w2, w0, w1
        and     x2, x2, #0xff
        adrp    x3, table
        add     x3, x3, :lo12:table
        ldrb    w2, [x3, x2]
        ror     x0, x0, #8
        eor     x0, x0, x2
        ret

// Combine r and s in the lanes of a vector.
fold:                           // fold r, s
        values
        fmov    d0, x12
        ins     v0.d[1], x13
        adrp    x14, multipliers
        add     x14, x14, :lo12:multipliers
        ldp     q1, q2, [x14]
        mul     v3.4s, v0.4s, v1.4s
        rev64   v4.4s, v3.4s
        usra    v3.2d, v4.2d, #13
        tbl     v3.16b, {v3.16b}, v2.16b
        eor     v0.16b, v0.16b, v3.16b
        umull   v4.2d, v0.2s, v1.2s
        umlal2  v4.2d, v0.4s, v1.4s
        addp    d4, v4.2d
        fmov    x12, d4
        finish  x12

store:                          // store r, offset
        operands
        ldr     x12, [x11, x9, lsl #3]
        str     x12, [x20, x10]
        mov     w0, #1
        ret

halt:
        mov     w0, #0
        ret

// Write the two numbers of the result, each on a line of its own.
print:
        sub     sp, sp, #32
        adrp    x9, result
        add     x9, x9, :lo12:result
        add     x10, x9, #16
        mov     x15, #10
1:      ldr     x12, [x9], #8
        add     x11, sp, #32
        mov     w13, #'\n'
        strb    w13, [x11, #-1]!
2:      udiv    x14, x12, x15
        msub    x13, x14, x15, x12
        add     w13, w13, #'0'
        strb    w13, [x11, #-1]!
        mov     x12, x14
        cbnz    x12, 2b
        mov     x0, #1
        mov     x1, x11
        add     x2, sp, #32
        sub     x2, x2, x11
        mov     x8, #WRITE
        svc     #0
        cmp     x9, x10
        b.ne    1b
        add     sp, sp, #32
        ret

.section .rodata
.balign 16
multipliers:
        .word   0x9e3779b1, 0x85ebca77, 0xc2b2ae3d, 0x27d4eb2f
        .byte   7, 2, 13, 8, 0, 11, 5, 14, 10, 3, 15, 4, 9, 1, 12, 6
handlers:
        .xword  halt, load_field, load_constant, add_register, subtract
        .xword  multiply, divide, skip_if_less, mix, fold, store
table:
        .set    index, 0
        .rept   256
        .byte   (index * 167 + 91) & 0xff
        .set    index, index + 1
        .endr

.equ HALT, 0
.equ FIELD, 1
.equ CONSTANT, 2
.equ ADD, 3
.equ SUBTRACT, 4
.equ MULTIPLY, 5
.equ DIVIDE, 6
.equ SKIP_IF_LESS, 7
.equ MIX, 8
.equ FOLD, 9
.equ STORE, 10

program:
        .byte   FIELD, 0, 0             // r0 = quantity
        .byte   FIELD, 1, 8             // r1 = price
        .byte   FIELD, 2, 16            // r2 = membership
        .byte   CONSTANT, 3, 0          // r3 = percent off
        .byte   CONSTANT, 4, 10
        .byte   SKIP_IF_LESS, 0, 4, 6   // ten or more are cheaper
        .byte   CONSTANT, 5, 5
        .byte   ADD, 3, 5
        .byte   CONSTANT, 4, 1
        .byte   SKIP_IF_LESS, 2, 4, 6   // and so it is for members
        .byte   CONSTANT, 5, 3
        .byte   ADD, 3, 5
        .byte   MULTIPLY, 1, 0          // r1 = all of them
        .byte   MULTIPLY, 3, 1
        .byte   CONSTANT, 5, 100
        .byte   DIVIDE, 3, 5
        .byte   SUBTRACT, 1, 3          // r1 = total
        .byte   CONSTANT, 6, 0          // r6 = digest
        .byte   MIX, 6, 0
        .byte   MIX, 6, 1
        .byte   FOLD, 6, 1
        .byte   STORE, 1, 0
        .byte   STORE, 6, 8
        .byte   HALT

.bss
.balign 16
order:  .skip   24
.balign 16
result: .skip   16
