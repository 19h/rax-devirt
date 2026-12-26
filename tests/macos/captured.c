// What a capture has to cope with, one case for each name on the command line.
//
// Nearly every case calls `target` with the number that follows the name, and
// prints what it returns. How the program gets there is different.

#include <fcntl.h>
#include <pthread.h>
#include <ptrauth.h>
#include <signal.h>
#include <spawn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

__attribute__((noinline)) uint64_t target(uint64_t value) {
    value ^= value >> 7;
    __asm__("" : "+r"(value));

    return value * 0x9e3779b97f4a7c15;
}

// Where a region ends that begins in `target`.
__attribute__((noinline)) void show(uint64_t value) {
    printf("%llu\n", value);
    fflush(stdout);
}

static uint64_t argument;

// The code of a function that is only there after the program has decoded it, at
// the address 0x500000000. It returns (value ^ value << 13) + 77.
static const uint32_t packed[] = {
    0xca003400 ^ 0x5a5a5a5a, // eor x0, x0, x0, lsl #13
    0x91013400 ^ 0x5a5a5a5a, // add x0, x0, #77
    0xd65f03c0 ^ 0x5a5a5a5a, // ret
};

static int unpack(void) {
    void *place = (void *)0x500000000;
    uint32_t *code = mmap(place, 0x4000, PROT_READ | PROT_WRITE,
                          MAP_FIXED | MAP_PRIVATE | MAP_ANON, -1, 0);

    if (code == MAP_FAILED) {
        perror("mmap");
        return 1;
    }

    for (unsigned i = 0; i < sizeof(packed) / sizeof(packed[0]); i++) {
        code[i] = packed[i] ^ 0x5a5a5a5a;
    }

    if (mprotect(code, 0x4000, PROT_READ | PROT_EXEC) != 0) {
        perror("mprotect");
        return 1;
    }

    uint64_t (*function)(uint64_t) = ptrauth_sign_unauthenticated(
        (uint64_t (*)(uint64_t))code, ptrauth_key_function_pointer, 0);
    show(function(argument));

    return 0;
}

static void *worker(void *result) {
    *(uint64_t *)result = target(argument);

    return NULL;
}

static int threads(void) {
    pthread_t thread;
    uint64_t result = 0;

    if (pthread_create(&thread, NULL, worker, &result) != 0) {
        return 1;
    }

    pthread_join(thread, NULL);
    show(result);

    return 0;
}

static volatile sig_atomic_t handled;
static uint64_t in_handler;

static void handler(int signal) {
    in_handler = target(argument);
    handled = signal;
}

// The signal of a timer comes while the program counts.
static int timer(void) {
    struct itimerval soon = {{0, 0}, {0, 2000}};
    volatile uint64_t count = 0;

    signal(SIGALRM, handler);
    setitimer(ITIMER_REAL, &soon, NULL);

    while (!handled) {
        count = count + 1;
    }

    show(in_handler);

    return 0;
}

// The program breaks into itself, and its handler goes on after the BRK.
static void after_break(int signal, siginfo_t *info, void *context) {
    (void)info;
    ucontext_t *state = context;
    arm_thread_state64_t *thread = &state->uc_mcontext->__ss;
    uintptr_t pc = arm_thread_state64_get_pc(*thread);
    void (*next)(void) = ptrauth_sign_unauthenticated(
        (void (*)(void))(pc + 4), ptrauth_key_function_pointer, 0);
    arm_thread_state64_set_pc_fptr(*thread, next);
    handled = signal;
}

static int breakpoint(void) {
    struct sigaction action = {0};
    action.sa_sigaction = after_break;
    action.sa_flags = SA_SIGINFO;
    sigaction(SIGTRAP, &action, NULL);
    __builtin_debugtrap();

    if (handled != SIGTRAP) {
        return 1;
    }

    show(target(argument));

    return 0;
}

// The child visits `target` first and says so with its status.
static int forks(void) {
    pid_t child = fork();

    if (child < 0) {
        perror("fork");
        return 1;
    }

    if (child == 0) {
        uint64_t result = target(argument);
        printf("child %llu\n", result);
        fflush(stdout);
        _exit((int)(result & 0x3f) + 1);
    }

    int status = 0;
    waitpid(child, &status, 0);
    printf("status %d\n", WEXITSTATUS(status));
    show(target(argument));

    return 0;
}

static int spawns(void) {
    char *arguments[] = {"echo", "spawned", NULL};
    pid_t child = 0;
    int error = posix_spawn(&child, "/bin/echo", NULL, NULL, arguments, environ);

    if (error != 0) {
        fprintf(stderr, "posix_spawn: %s\n", strerror(error));
        return 1;
    }

    int status = 0;
    waitpid(child, &status, 0);
    show(target(argument));

    return status;
}

// A variable, a file, the standard input and the working directory.
static int surroundings(void) {
    char bytes[64] = {0};
    int file = open("/data/number", O_RDONLY);
    ssize_t length = file < 0 ? 0 : read(file, bytes, sizeof(bytes) - 1);
    const char *variable = getenv("DEVIRT_TEST");
    printf("variable %s, file %zd %s, ", variable ? variable : "none", length, bytes);

    char line[64] = {0};
    char *found = fgets(line, sizeof(line), stdin);
    printf("input %s, ", found ? found : "none");
    printf("home %s\n", access("/Users", R_OK) == 0 ? "there" : "hidden");
    show(target(argument));

    return 0;
}

static int plain(void) {
    show(target(argument));

    return 0;
}

// Functions of the system that nothing has called by then. They give back the
// lower half of the value.
__attribute__((noinline)) uint64_t library(uint64_t value) {
    return (uint64_t)a64l(l64a((long)value));
}

static int libraries(void) {
    show(library(argument));

    return 0;
}

int main(int count, char **arguments) {
    static const struct {
        const char *name;
        int (*run)(void);
    } cases[] = {
        {"plain", plain},   {"unpack", unpack},         {"threads", threads},
        {"timer", timer},   {"breakpoint", breakpoint}, {"forks", forks},
        {"spawns", spawns}, {"surroundings", surroundings},
        {"libraries", libraries},
    };
    const char *name = count > 1 ? arguments[1] : "plain";
    argument = count > 2 ? strtoull(arguments[2], NULL, 0) : 0;

    for (unsigned i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        if (strcmp(cases[i].name, name) == 0) {
            return cases[i].run();
        }
    }

    fprintf(stderr, "no case %s\n", name);

    return 2;
}
