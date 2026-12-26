//! Captures of AArch64 programs. Each has a counterpart among the x86 tests,
//! except for those about the clock and about breakpoints.

use super::tests::{ENTRY, capture_in, guest};
use super::*;
use crate::capture::{Capture, to_elf};
use crate::fixture::load_elf;
use crate::mem::{PAGE, Prot};
use crate::micro::Reg;
use rax::user::linux::embedding::PID;
use rax::user::linux::signal::{SIGALRM, SIGCHLD, SIGSEGV, SIGUSR1};

/// A piece of a program and where it is.
type Piece = (u64, Vec<u32>);

/// Where the captures below stop, unless they say something else.
const AT: u64 = 0x40_1800;

/// A number that programs count or keep something in.
const COUNTER: u32 = 0x40_0900;

/// Where the argument of `sigaction` is, and where a handler returns to.
const ACTION: u32 = 0x40_0800;
const RESTORER: u64 = 0x40_0700;

const SVC: u32 = 0xd400_0001;
const RET: u32 = 0xd65f_03c0;
const BR_X16: u32 = 0xd61f_0200;
const BLR_X16: u32 = 0xd63f_0200;
const BRK: u32 = 0xd420_0000;
/// To itself.
const B: u32 = 0x1400_0000;
/// `ldr w0, [x9]`.
const LOAD_W0: u32 = 0xb940_0120;

mod number {
    pub const FUTEX: u32 = 98;
    pub const EXIT: u32 = 93;
    pub const EXIT_GROUP: u32 = 94;
    pub const NANOSLEEP: u32 = 101;
    pub const SETITIMER: u32 = 103;
    pub const PPOLL: u32 = 73;
    pub const TGKILL: u32 = 131;
    pub const SIGACTION: u32 = 134;
    pub const SIGPROCMASK: u32 = 135;
    pub const SIGPENDING: u32 = 136;
    pub const SIGRETURN: u32 = 139;
    pub const CLONE: u32 = 220;
    pub const EXECVE: u32 = 221;
    pub const MPROTECT: u32 = 226;
    pub const TGSIGQUEUEINFO: u32 = 240;
    pub const WAIT4: u32 = 260;
    pub const GETRANDOM: u32 = 278;
}

fn capture(name: &str, program: &[Piece], at: u64) -> Result<Capture, CaptureError> {
    impatient(name, program, at, PATIENCE)
}

fn impatient(
    name: &str,
    program: &[Piece],
    at: u64,
    patience: Duration,
) -> Result<Capture, CaptureError> {
    let code: Vec<(u64, Vec<u8>)> = program
        .iter()
        .map(|(start, words)| (*start, bytes(words)))
        .collect();

    capture_in(Isa::Aarch64, name, &code, at, patience)
}

fn bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Numbers of 64 bits as a piece of a program.
fn data(values: &[u64]) -> Vec<u32> {
    values
        .iter()
        .flat_map(|&value| [value as u32, (value >> 32) as u32])
        .collect()
}

/// `movz` and `movk` of a number to a register, whose upper half is then zero.
fn set(register: u32, value: u32) -> Vec<u32> {
    let low = value & 0xffff;
    let high = value >> 16;

    vec![
        0x5280_0000 | low << 5 | register,
        0x72a0_0000 | high << 5 | register,
    ]
}

/// A system call, whose first arguments are numbers.
fn call(number: u32, args: &[u32]) -> Vec<u32> {
    let mut code: Vec<u32> = (0..)
        .zip(args)
        .flat_map(|(register, &value)| set(register, value))
        .collect();
    code.extend(set(8, number));
    code.push(SVC);

    code
}

fn jump(to: u64) -> Vec<u32> {
    [set(16, to as u32), vec![BR_X16]].concat()
}

/// Call a function at an address.
fn visit(to: u64) -> Vec<u32> {
    [set(16, to as u32), vec![BLR_X16]].concat()
}

fn exit(code: u32) -> Vec<u32> {
    call(number::EXIT_GROUP, &[code])
}

/// `exit_group(w0)`.
fn exit_w0() -> Vec<u32> {
    call(number::EXIT_GROUP, &[])
}

/// The program sends itself a signal.
fn send(signal: i32) -> Vec<u32> {
    let me = PID as u32;

    call(number::TGKILL, &[me, me, signal as u32])
}

/// Calls [`handler`] for a signal from now on.
fn handle(signal: i32) -> Vec<u32> {
    call(number::SIGACTION, &[signal as u32, ACTION, 0, 8])
}

/// What `sigaction` reads, and the code that a handler returns to. While the
/// handler runs, the signals in `mask` are blocked.
fn handler(at: u64, mask: u64) -> [Piece; 2] {
    const SA_RESTORER: u64 = 0x400_0000;
    let action = data(&[at, SA_RESTORER, RESTORER, mask]);

    [
        (u64::from(ACTION), action),
        (RESTORER, call(number::SIGRETURN, &[])),
    ]
}

/// Block the signals of the set at an address.
fn block(set: u32) -> Vec<u32> {
    call(number::SIGPROCMASK, &[0, set, 0, 8])
}

fn protect(page: u64, protection: u32) -> Vec<u32> {
    call(number::MPROTECT, &[page as u32, PAGE as u32, protection])
}

/// A function that adds one to [`COUNTER`].
fn count() -> Vec<u32> {
    let mut code = set(9, COUNTER);
    code.extend([
        0xb940_012a, // ldr w10, [x9]
        0x1100_054a, // add w10, w10, #1
        0xb900_012a, // str w10, [x9]
        RET,
    ]);

    code
}

/// `exit_group` with the number that [`count`] counts.
fn exit_count() -> Vec<u32> {
    [set(9, COUNTER), vec![LOAD_W0], exit_w0()].concat()
}

fn counted(capture: &Capture) -> u8 {
    capture.image.read(u64::from(COUNTER), 1).unwrap()[0]
}

/// Calls 0x401010 three times, which calls 0x401000. They add 2 and 5 to the
/// exit code.
fn calls() -> [Piece; 3] {
    let start = vec![
        0x5280_0074, // mov w20, #3
        0x5280_0013, // mov w19, #0
        0x9400_0402, // bl 0x401010
        0x7100_0694, // subs w20, w20, #1
        0x54ff_ffc1, // b.ne to the bl
        0x2a13_03e0, // mov w0, w19
        0x5280_0bc8, // mov w8, #94 (exit_group)
        SVC,
    ];
    let inner = vec![
        0x1100_1673, // add w19, w19, #5
        RET,
    ];
    let outer = vec![
        0xa9bf_7bfd, // stp x29, x30, [sp, #-16]!
        0x97ff_fffb, // bl 0x401000
        0x1100_0a73, // add w19, w19, #2
        0xa8c1_7bfd, // ldp x29, x30, [sp], #16
        RET,
    ];

    [(ENTRY, start), (0x40_1000, inner), (0x40_1010, outer)]
}

#[test]
fn an_image_survives_the_file() {
    let mut image = Image::for_isa(Isa::Aarch64);
    image.map_zero(ENTRY, PAGE as u64, Prot::CODE);
    image.write(ENTRY, &bytes(&[RET])).unwrap();

    let file = to_elf(&image, ENTRY);
    let again = load_elf(&file).unwrap();

    assert_eq!(again.isa(), Isa::Aarch64);
    assert!(again.pages() == image.pages());
}

#[test]
fn the_first_visit_is_captured_and_the_program_goes_on() {
    // The address, then w19, w20 and x30 there, and how many instructions
    // were before it.
    for (at, sum, left, link, instructions) in [
        (0x40_0008, 0, 3, 0, 2),
        (0x40_1010, 0, 3, 0x40_000c, 3),
        (0x40_1000, 0, 3, 0x40_1018, 5),
        (0x40_1018, 5, 3, 0x40_1018, 7),
        (0x40_000c, 7, 3, 0x40_000c, 10),
        (0x40_0014, 21, 0, 0x40_000c, 32),
    ] {
        let mut capture = capture("calls", &calls(), at).unwrap();

        let cpu = &capture.cpu;
        assert_eq!((cpu.family, cpu.pc), (Family::Aarch64, at));
        let found = [19, 20, 30].map(|n| cpu.reg(Reg::x(n)));
        assert_eq!(found, [sum, left, link], "{at:#x}");
        assert_eq!(capture.instructions, instructions, "{at:#x}");
        assert_eq!(capture.image.isa(), Isa::Aarch64);

        // Nothing is left of the stop.
        let thread = &guest(&mut capture).process.threads[0];
        assert_eq!(thread.fault, FaultState::default());
        assert!(!thread.sigpending);
        assert_eq!(capture.finish().unwrap().status, "exit code 21");
    }
}

#[test]
fn a_signal_is_delivered_once() {
    // The handler is in the page of the address.
    let [action, back] = handler(0x40_1000, 0);
    let start = [handle(SIGUSR1), send(SIGUSR1), jump(AT)].concat();
    let program = [
        (ENTRY, start),
        action,
        back,
        (0x40_1000, count()),
        (AT, exit_count()),
    ];

    let capture = capture("signal", &program, AT).unwrap();

    assert_eq!(counted(&capture), 1);
    assert_eq!(capture.finish().unwrap().status, "exit code 1");
}

/// The system call right before the address sends a signal, and its handler
/// has to run first. If that is a SIGTRAP, it can even look like the one of a
/// breakpoint.
#[test]
fn a_pending_signal_comes_first() {
    let forged = data(&[SIGTRAP as u64, TRAP_HWBKPT as u64, 0, 0]);
    let me = PID as u32;
    let forge = [me, me, SIGTRAP as u32, 0x40_0a00];

    for (name, signal, mut last) in [
        ("user", SIGUSR1, send(SIGUSR1)),
        ("trap", SIGTRAP, send(SIGTRAP)),
        ("forged", SIGTRAP, call(number::TGSIGQUEUEINFO, &forge)),
    ] {
        let [action, back] = handler(0x40_0600, 0);
        assert_eq!(last.pop(), Some(SVC));
        let start = [handle(signal), last, jump(AT - 4)].concat();
        let program = [
            (ENTRY, start),
            action,
            back,
            (0x40_0600, count()),
            (0x40_0a00, forged.clone()),
            (AT - 4, [vec![SVC], exit_count()].concat()),
        ];

        let capture = capture(name, &program, AT).unwrap();

        assert_eq!(counted(&capture), 1, "{name}");
        assert_eq!(capture.finish().unwrap().status, "exit code 1", "{name}");
    }
}

#[test]
fn sigtrap_stays_what_the_program_made_it() {
    let sends = (AT, [send(SIGTRAP), exit(5)].concat());

    // Blocked in a handler, in which the capture is made.
    let [action, back] = handler(AT, TRAP);
    let start = [handle(SIGUSR1), send(SIGUSR1)].concat();
    let masked = [(ENTRY, start), action, back, sends.clone()];

    // Ignored.
    let [action, back] = handler(1, 0);
    let start = [handle(SIGTRAP), jump(AT)].concat();
    let ignored = [(ENTRY, start), action, back, sends.clone()];

    // Blocked in the handler of a timer, for which the program waits in a
    // loop.
    let [action, back] = handler(AT, TRAP);
    let timer = (0x40_0a00, data(&[0, 0, 0, 1000]));
    let set_timer = call(number::SETITIMER, &[0, 0x40_0a00, 0]);
    let start = [handle(SIGALRM), set_timer, vec![B]].concat();
    let timed = [(ENTRY, start), timer, action, back, sends];

    // Blocked, as is SIGSEGV, and one of each is waiting.
    let both = TRAP | 1 << (SIGSEGV - 1);
    let start = [block(ACTION), send(SIGSEGV), send(SIGTRAP), jump(AT)].concat();
    let look = [
        call(number::SIGPENDING, &[COUNTER, 8]),
        set(9, COUNTER),
        vec![LOAD_W0],
        vec![0x5304_7c00], // lsr w0, w0, #4
        exit_w0(),
    ];
    let waiting = [
        (ENTRY, start),
        (u64::from(ACTION), data(&[both])),
        (AT, look.concat()),
    ];

    for (name, program, status) in [
        ("masked", &masked[..], 5),
        ("ignored", &ignored, 5),
        ("timed", &timed, 5),
        ("waiting", &waiting, both >> 4),
    ] {
        let capture = capture(name, program, AT).unwrap();
        let status = format!("exit code {status}");
        assert_eq!(capture.finish().unwrap().status, status, "{name}");
    }
}

/// The program has blocked a SIGTRAP and lets it come with the system call
/// right before the address, which it therefore never executes.
#[test]
fn a_sigtrap_can_end_the_program_at_the_address() {
    let mut unblock = call(number::SIGPROCMASK, &[1, ACTION, 0, 8]);
    assert_eq!(unblock.pop(), Some(SVC));
    let start = [block(ACTION), send(SIGTRAP), unblock, jump(AT - 4)].concat();
    let program = [
        (ENTRY, start),
        (u64::from(ACTION), data(&[TRAP])),
        (AT - 4, [vec![SVC], exit(5)].concat()),
    ];

    let ended = capture("unblocks", &program, AT).map(|c| c.cpu.pc);

    let Err(CaptureError::Ended(why)) = ended else {
        panic!("{ended:x?}");
    };
    assert!(why.starts_with("killed by SIGTRAP"), "{why}");
}

/// Writes `add w19, w19, #7; ret` to 0x402000, protects the page and calls it.
fn unpacks(protections: &[u32]) -> Vec<u32> {
    let function = 0x40_2000;
    let mut code = set(9, function as u32);
    for (word, store) in [
        (0x1100_1e73, 0xb900_012a), // str w10, [x9]
        (RET, 0xb900_052a),         // str w10, [x9, #4]
    ] {
        code.extend(set(10, word));
        code.push(store);
    }
    for &protection in protections {
        code.extend(protect(function, protection));
    }
    code.extend(visit(function));
    code.push(0x2a13_03e0); // mov w0, w19
    code.extend(exit_w0());

    code
}

#[test]
fn code_that_the_program_writes_is_captured() {
    let program = [(ENTRY, unpacks(&[5]))];

    let capture = capture("unpacks", &program, 0x40_2000).unwrap();

    let written = capture.image.read(0x40_2000, 8).unwrap();
    assert_eq!(written, bytes(&[0x1100_1e73, RET]));
    assert_eq!(capture.image.prot(0x40_2000), Some(Prot::CODE));
    assert_eq!(capture.finish().unwrap().status, "exit code 7");
}

#[test]
fn a_fault_of_the_program_stays_one() {
    // The page can only be read when it is called, from the beginning or
    // after it could be executed for a while.
    for protections in [&[1][..], &[5, 1]] {
        let program = [(ENTRY, unpacks(protections))];

        let ended = capture("faults", &program, 0x40_2000).map(|c| c.cpu.pc);

        let Err(CaptureError::Ended(why)) = ended else {
            panic!("{ended:x?}");
        };
        assert!(why.starts_with("killed by SIGSEGV"), "{why}");
    }
}

/// The jump to the page is a fault, and the handler lets the page be executed
/// and sends a SIGUSR1. That one comes first, to the same handler. A SIGTRAP
/// of the program's own is blocked and waiting.
#[test]
fn a_handler_can_return_to_the_address() {
    let at = 0x40_2000;
    let set = 0x40_0a00;
    let start = [
        block(set),
        send(SIGTRAP),
        handle(SIGSEGV),
        handle(SIGUSR1),
        protect(at, 1),
        jump(at),
    ];
    let unlock = [protect(at, 5), send(SIGUSR1)].concat();
    let after = unlock.len() as u32 + 1;
    let handles = [
        vec![
            0x7100_281f,              // cmp w0, #10 (SIGUSR1)
            0x5400_0000 | after << 5, // b.eq to the last part
        ],
        unlock,
        count(),
    ];
    let [action, back] = handler(0x40_0600, 1 << (SIGUSR1 - 1));
    let program = [
        (ENTRY, start.concat()),
        (u64::from(set), data(&[TRAP])),
        action,
        back,
        (0x40_0600, handles.concat()),
        (at, exit_count()),
    ];

    let capture = capture("unlocks", &program, at).unwrap();

    assert_eq!(counted(&capture), 2);
    assert_eq!(capture.finish().unwrap().status, "exit code 2");
}

/// BRK is a SIGTRAP as well. The handler goes on at the address, where there
/// is another one.
#[test]
fn a_breakpoint_of_the_program_is_its_own() {
    let mut redirect = set(16, AT as u32);
    redirect.push(0xf901_1ff0); // str x16, [sp, #568], the pc of the frame
    redirect.extend(count());
    let [action, back] = handler(0x40_0600, 0);
    let program = [
        (ENTRY, [handle(SIGTRAP), vec![BRK]].concat()),
        action,
        back,
        (0x40_0600, redirect),
        (AT, vec![BRK]),
    ];

    let capture = capture("breaks", &program, AT).unwrap();

    assert_eq!(counted(&capture), 1);
}

#[test]
fn a_program_can_sleep() {
    // For a millisecond, and then again right before the address, where the
    // result of the call has to be there.
    let sleep = call(number::NANOSLEEP, &[ACTION, 0]);
    let mut again = sleep.clone();
    assert_eq!(again.pop(), Some(SVC));
    let program = [
        (ENTRY, [sleep, again, jump(AT - 4)].concat()),
        (u64::from(ACTION), data(&[0, 1_000_000])),
        (AT - 4, [vec![SVC], exit_w0()].concat()),
    ];

    let capture = capture("sleeps", &program, AT).unwrap();

    assert_eq!(capture.cpu.reg(Reg::x(0)), 0);
    assert_eq!(capture.finish().unwrap().status, "exit code 0");
}

#[test]
fn a_program_that_waits_forever() {
    let forever = call(number::PPOLL, &[0, 0, 0, 0]);
    let patience = Duration::from_millis(20);
    let program = [(ENTRY, forever)];

    let ended = impatient("waits", &program, AT, patience).map(|c| c.cpu.pc);

    let waited = matches!(&ended, Err(CaptureError::Blocked(t)) if *t >= patience);
    assert!(waited, "{ended:?}");

    // The same after a capture.
    let mut capture = capture("waits", &program, ENTRY).unwrap();
    let Guest { process, meter, .. } = guest(&mut capture);
    let clock = Arc::clone(&meter.clock);
    let _clock = clock.enter();
    let ended = meter.run_to_end(process, patience);

    let waited = matches!(&ended, Err(CaptureError::Endless(t)) if *t >= patience);
    assert!(waited, "{ended:?}");
}

/// `clone` like `fork`. The child does what `child` says, and the parent goes
/// on after it with the number of the child in x0.
fn fork(child: &[u32]) -> Vec<u32> {
    let mut code = call(number::CLONE, &[SIGCHLD as u32, 0, 0, 0, 0]);
    let after = child.len() as u32 + 1;
    code.push(0xb500_0000 | after << 5); // cbnz x0 over the child
    code.extend(child);

    code
}

/// `wait4` for the child whose number is in x0. Its status is in [`COUNTER`].
fn wait() -> Vec<u32> {
    let all = call(number::WAIT4, &[0, COUNTER, 0, 0]);

    all[2..].to_vec()
}

#[test]
fn a_child_is_not_disturbed() {
    // The child exits with what the function at 0x401000 gives. Then the
    // parent calls the function and exits with that status.
    let function = 0x40_1000;
    let child = [visit(function), call(number::EXIT, &[])].concat();
    let parent = [
        fork(&child),
        wait(),
        visit(function),
        set(9, COUNTER),
        vec![0x3940_0520], // ldrb w0, [x9, #1]
        exit_w0(),
    ];
    let seven = [set(0, 7), vec![RET]].concat();
    let program = [(ENTRY, parent.concat()), (function, seven)];

    let capture = capture("fork", &program, function).unwrap();

    let status = capture.image.read(u64::from(COUNTER), 4).unwrap();
    assert_eq!(status, [0, 7, 0, 0]);
    assert_eq!(capture.finish().unwrap().status, "exit code 7");
}

/// RAX counts nothing for the child, and still the limit holds.
#[test]
fn a_child_that_never_ends_meets_the_limit() {
    let program = [(ENTRY, [fork(&[B]), wait()].concat())];

    let ended = capture("endless", &program, AT).map(|c| c.cpu.pc);

    assert!(matches!(ended, Err(CaptureError::Limit)), "{ended:?}");
}

#[test]
fn a_new_thread_is_captured() {
    // clone with a stack and its number in the counter, which the system
    // clears when the thread ends.
    let mut start = call(number::CLONE, &[0x135_0f00, 0x40_2800, COUNTER, 0, COUNTER]);
    start.push(0xb500_0080); // cbnz x0 over the jump
    start.extend(jump(AT));
    start.push(0x2a00_03e2); // mov w2, w0
    // futex(COUNTER, FUTEX_WAIT, w2, 0)
    start.extend(set(3, 0));
    start.extend(call(number::FUTEX, &[COUNTER, 0]));
    start.extend(set(9, COUNTER));
    start.push(0xb940_0520); // ldr w0, [x9, #4]
    start.extend(exit_w0());
    let mut thread = set(9, COUNTER);
    thread.extend(set(10, 8));
    thread.push(0xb900_052a); // str w10, [x9, #4]
    thread.extend(call(number::EXIT, &[0]));

    let capture = capture("thread", &[(ENTRY, start), (AT, thread)], AT).unwrap();

    let registers = [Reg::x(0), Reg::SP].map(|r| capture.cpu.reg(r));
    assert_eq!(registers, [0, 0x40_2800]);
    assert_ne!(counted(&capture), 0);
    assert_eq!(capture.finish().unwrap().status, "exit code 8");
}

#[test]
fn a_program_that_starts_itself_again() {
    // Only with a second argument does it go to the address.
    let mut start = vec![
        0xf940_03f3, // ldr x19, [sp]
        0xf100_067f, // cmp x19, #1
        0x5400_0080, // b.eq over the jump
    ];
    start.extend(jump(AT));
    start.extend(set(9, COUNTER));
    start.extend([
        0xf940_07e0, // ldr x0, [sp, #8]
        0xf900_0120, // str x0, [x9]
        0xf900_0520, // str x0, [x9, #8]
    ]);
    let execve = call(number::EXECVE, &[0, COUNTER, 0]);
    start.extend(&execve[2..]);
    let program = [(ENTRY, start), (AT, exit(4))];

    let capture = capture("again", &program, AT).unwrap();

    assert_eq!(capture.cpu.reg(Reg::x(19)), 2);
    assert_eq!(capture.finish().unwrap().status, "exit code 4");
}

/// Before the capture and after it, the program waits until its counter goes
/// on. That happens between two turns.
#[test]
fn time_passes_for_a_program_that_waits_for_it() {
    let wait = [
        0xd53b_e054, // mrs x20, cntvct_el0
        0xd53b_e055, // mrs x21, cntvct_el0
        0xcb14_02b5, // sub x21, x21, x20
        0xb4ff_ffd5, // cbz x21 to the second mrs
    ];
    let program = [
        (ENTRY, [wait.to_vec(), jump(AT)].concat()),
        (AT, [wait.to_vec(), exit(6)].concat()),
    ];

    let capture = capture("clock", &program, AT).unwrap();

    let turns = capture.instructions / SLICE;
    assert_eq!(turns, 1, "{}", capture.instructions);
    assert_eq!(capture.finish().unwrap().status, "exit code 6");
}

#[test]
fn a_capture_can_be_repeated() {
    let mut start = call(number::GETRANDOM, &[COUNTER, 16, 0]);
    start.push(0xd53b_e054); // mrs x20, cntvct_el0
    start.extend(jump(AT));
    let program = [(ENTRY, start)];

    let [one, two] = [(); 2].map(|()| capture("repeated", &program, AT).unwrap());

    assert_ne!(one.image.read(u64::from(COUNTER), 16).unwrap(), [0; 16]);
    assert_eq!(one.cpu.differences(&two.cpu), []);
    assert!(one.image.pages() == two.image.pages());
    assert_eq!(one.instructions, two.instructions);
}

#[test]
fn the_first_instruction_can_be_captured() {
    let capture = capture("status", &[(ENTRY, exit(0x101))], ENTRY).unwrap();

    assert_eq!(capture.instructions, 0);
    assert_eq!(capture.finish().unwrap().status, "exit code 1");
}

#[test]
fn an_address_that_is_never_reached() {
    // The second one is in the middle of an instruction that is executed.
    for at in [AT, 0x40_100a, 0x40_1012] {
        let ended = capture("ends", &calls(), at).map(|c| c.cpu.pc);
        let Err(CaptureError::Ended(why)) = ended else {
            panic!("{at:#x}: {ended:x?}");
        };
        assert!(why.contains("exit code 21"), "{at:#x}: {why}");
    }

    let ended = capture("loops", &[(ENTRY, vec![B])], ENTRY + 4).map(|c| c.cpu.pc);
    assert!(matches!(ended, Err(CaptureError::Limit)), "{ended:?}");
}
