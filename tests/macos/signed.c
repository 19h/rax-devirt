// A small interpreter whose handlers are reached through pointers in memory.
//
// Built for arm64e, the pointers are signed: the handlers with the key for
// code, the list of them with the key for data, and every return address with
// the stack pointer. Nothing here is imported, so the region from
// `interpret` to its return can run without any library.

#include <ptrauth.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef uint64_t (*Handler)(uint64_t value, uint64_t operand);

struct Machine {
    // The compiler signs a handler for this place and type only.
    Handler handlers[4];
};

struct Step {
    uint8_t handler;
    uint64_t operand;
};

__attribute__((noinline)) static uint64_t add(uint64_t value, uint64_t operand) {
    return value + operand;
}

__attribute__((noinline)) static uint64_t mask(uint64_t value, uint64_t operand) {
    return value ^ operand;
}

__attribute__((noinline)) static uint64_t scale(uint64_t value, uint64_t operand) {
    return value * operand;
}

__attribute__((noinline)) static uint64_t turn(uint64_t value, uint64_t operand) {
    return value << operand | value >> (64 - operand);
}

// Neither is constant, so the compiler has to go through the pointers.
struct Machine machine = {{add, mask, scale, turn}};
struct Machine *selected = &machine;

struct Step program[] = {
    {0, 0x1234567},
    {3, 13},
    {1, 0xdeadbeefcafef00d},
    {2, 0x100000001b3},
    {3, 41},
    {0, 99},
};

__attribute__((noinline)) uint64_t interpret(uint64_t value) {
    // Sign and check the pointer to the machine as well.
    struct Machine *signed_machine = ptrauth_sign_unauthenticated(
        selected, ptrauth_key_process_dependent_data, ptrauth_string_discriminator("machine"));

    for (unsigned i = 0; i < sizeof(program) / sizeof(program[0]); i++) {
        struct Machine *checked = ptrauth_auth_data(
            signed_machine, ptrauth_key_process_dependent_data,
            ptrauth_string_discriminator("machine"));
        value = checked->handlers[program[i].handler](value, program[i].operand);
    }

    return value;
}

// Where `interpret` returns to when it runs alone. The program never comes here.
__attribute__((noinline, used)) void landing(void) {
    abort();
}

int main(int count, char **arguments) {
    uint64_t value = count > 1 ? strtoull(arguments[1], NULL, 0) : 0;

    printf("%llu\n", interpret(value));

    return 0;
}
