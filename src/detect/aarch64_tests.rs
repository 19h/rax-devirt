//! Calls on AArch64, where the return address is in a register.
//!
//! What makes a function a primitive does not depend on the processor. So these
//! are only about where a call ends.

use super::*;
use crate::model::tests::{CODE, DATA, aarch64_program};

const NOP: u32 = 0xd503_201f;
const RET: u32 = 0xd65f_03c0;

/// `ldrb w2, [x1, w0 & 0xff, #0x200]`, in three instructions.
const LOOKUP: [u32; 3] = [
    0x9240_1c09, // and x9, x0, #0xff
    0x8b09_0029, // add x9, x1, x9
    0x3948_0122, // ldrb w2, [x9, #0x200]
];

/// `stp x29, x30, [sp, #-16]!` and `ldp x29, x30, [sp], #16`.
const SAVE: u32 = 0xa9bf_7bfd;
const RESTORE: u32 = 0xa8c1_7bfd;

/// `b` or `bl` from one instruction to another.
fn branch(link: bool, from: usize, to: usize) -> u32 {
    let distance = to as i32 - from as i32;
    let operation = if link { 0x9400_0000 } else { 0x1400_0000 };

    operation | (distance as u32 & 0x3ff_ffff)
}

/// A program that starts with functions and then goes on with `main`.
struct Program {
    words: Vec<u32>,
}

impl Program {
    fn new() -> Program {
        // The branch to the main part comes here.
        Program { words: vec![NOP] }
    }

    /// Append instructions. The result is the number of the first one.
    fn add(&mut self, words: &[u32]) -> usize {
        let first = self.words.len();
        self.words.extend(words);

        first
    }

    fn call(&mut self, function: usize) {
        let from = self.words.len();
        self.words.push(branch(true, from, function));
    }

    /// The main part starts at the next instruction.
    fn main(&mut self) {
        self.words[0] = branch(false, 0, self.words.len());
    }

    /// Run it with the addresses of handlers in the data at 0x100.
    fn report(mut self, handlers: &[usize]) -> Report {
        self.words.push(NOP);
        let mut fixture = aarch64_program(&self.words, 0x1234_5679);
        let table: Vec<u8> = handlers
            .iter()
            .flat_map(|&handler| address(handler).to_le_bytes())
            .collect();
        fixture.image.write(DATA + 0x100, &table).unwrap();

        detect(&fixture, &Options::default()).unwrap()
    }
}

/// The address of an instruction with this number.
fn address(instruction: usize) -> u64 {
    CODE + 4 * instruction as u64
}

fn entries(functions: &[Function]) -> Vec<u64> {
    functions.iter().map(|f| f.entry).collect()
}

/// The function in the report that starts at an instruction.
fn function(report: &Report, entry: usize) -> Function {
    let found = report.functions.iter().find(|f| f.entry == address(entry));

    *found.unwrap_or_else(|| panic!("no function {entry}: {report:?}"))
}

/// A leaf that is called twice, with `before` in front of its lookup and
/// `after` behind it.
fn called_twice(before: &[u32], after: &[u32]) -> (usize, Report) {
    let mut program = Program::new();
    let leaf = program.add(before);
    program.add(&LOOKUP);
    program.add(after);
    program.main();
    program.call(leaf);
    program.call(leaf);

    (leaf, program.report(&[]))
}

#[test]
fn a_small_engine() {
    let mut program = Program::new();
    let lookup = program.add(&LOOKUP);
    program.add(&[RET]);
    let bit = program.add(&[
        0x5280_0002, // mov w2, #0
        0x3608_0040, // tbz w0, #1, over the next one
        0x1100_0442, // add w2, w2, #1
        RET,
    ]);
    // A jump is no instruction that a merged block may have.
    let decider = program.add(&LOOKUP);
    program.add(&[
        0x3600_0040, // tbz w0, #0, over the next one
        0x1400_0001, // b to the ret
        RET,
    ]);
    let outer = program.add(&[SAVE]);
    program.call(lookup);
    program.add(&[RESTORE, RET]);
    let dispatch = program.add(&[
        SAVE,
        0x5280_0014, // mov w20, #0
        0x8b14_0c29, // add x9, x1, x20, lsl #3
        0xf940_8129, // ldr x9, [x9, #0x100]
        0xd63f_0120, // blr x9
        0x1100_0694, // add w20, w20, #1
        0x7100_229f, // cmp w20, #8
        0x54ff_ff61, // b.ne to the first add
        RESTORE,
        RET,
    ]);
    let handlers = program.add(&[RET; 8]);
    program.main();
    for entry in [lookup, lookup, bit, bit, decider, decider, outer, dispatch] {
        program.call(entry);
    }

    let all: Vec<usize> = (handlers..handlers + 8).collect();
    let report = program.report(&all);

    assert_eq!(entries(&report.primitives), [address(lookup), address(bit)]);
    let [first, second] = [report.primitives[0], report.primitives[1]];
    assert_eq!((first.calls, first.lookups, first.merged), (3, 3, 0));
    assert_eq!((second.calls, second.lookups, second.merged), (2, 0, 2));
    // Bit 1 of the input is 0, so the run skips the block.
    assert_eq!((first.steps, second.steps), (3 * 4, 2 * 3));
    assert_eq!(entries(&report.but_for_conditions), [address(decider)]);
    assert_eq!(report.but_for_conditions[0].conditions, 1);
    let around = function(&report, outer);
    assert_eq!((around.callers, around.lookups), (1, 1));
    let dispatcher = Dispatcher {
        function: address(dispatch),
        site: address(dispatch + 4),
        calls: 8,
        targets: 8,
    };
    assert_eq!(report.dispatchers, [dispatcher]);
    assert_eq!(report.functions.len(), 5 + 8);
}

/// `bl` to the next instruction, or over data, gives a function its address.
/// It is a call all the same, but nothing comes back from it.
#[test]
fn a_function_that_asks_for_its_address_makes_a_call() {
    let (leaf, report) = called_twice(&[], &[RET]);
    assert_eq!(entries(&report.primitives), [address(leaf)]);

    let to_next = &[0x9400_0001][..];
    let over_data = &[0x9400_0002, 0][..];
    for get_address in [to_next, over_data] {
        let mut before = vec![0xaa1e_03ea]; // mov x10, x30
        before.extend(get_address);
        let ret_x10 = 0xd65f_0140;

        let (leaf, report) = called_twice(&before, &[ret_x10]);

        assert!(report.primitives.is_empty(), "{report:?}");
        assert_eq!(entries(&report.functions), [address(leaf)]);
        let leaf = report.functions[0];
        assert_eq!((leaf.calls, leaf.callers), (2, 2));
    }
}

/// A branch to where the call came from is no return.
#[test]
fn other_ways_back_are_no_returns() {
    let br_x30 = 0xd61f_03c0;

    let (_, report) = called_twice(&[], &[br_x30]);

    assert!(report.functions.is_empty(), "{report:?}");
}

/// A function that saves registers for others returns with a lower stack than
/// it was called with. Its caller is called and returns as any other.
#[test]
fn a_function_can_leave_the_stack_lower() {
    let mut program = Program::new();
    let save = program.add(&[
        0xa9bf_2ffd, // stp x29, x11, [sp, #-16]!
        RET,
    ]);
    let user = program.add(&[0xaa1e_03eb]); // mov x11, x30
    program.call(save);
    program.add(&LOOKUP);
    program.add(&[RESTORE, RET]);
    program.main();
    program.call(user);
    program.call(user);

    let report = program.report(&[]);

    let save = function(&report, save);
    assert_eq!((save.calls, save.steps, save.callers), (2, 2 * 2, 0));
    let user = function(&report, user);
    assert_eq!((user.calls, user.callers, user.lookups), (2, 2, 2));
    assert!(report.primitives.is_empty(), "{report:?}");
}

/// Of two open calls from one place, the one with the same stack pointer ends,
/// though the other one is the later.
#[test]
fn a_return_ends_the_call_with_its_stack_pointer() {
    let mut program = Program::new();
    let dispatch = program.add(&[
        SAVE,
        0x8b14_0c29, // add x9, x1, x20, lsl #3
        0xf940_8129, // ldr x9, [x9, #0x100]
        0xd63f_0120, // blr x9
        RESTORE,
        RET,
    ]);
    let outer = program.add(&[
        0xaa1e_03ec, // mov x12, x30
        0x5280_0034, // mov w20, #1
    ]);
    program.call(dispatch);
    let rest = program.add(&LOOKUP);
    program.add(&[0xd65f_0180]); // ret x12
    // It drops the frame of the second dispatch and goes on in its caller.
    let inner = program.add(&[0x9100_43ff]); // add sp, sp, #16
    program.add(&[branch(false, inner + 1, rest)]);
    program.main();
    for _ in 0..2 {
        program.add(&[0x5280_0014]); // mov w20, #0
        program.call(dispatch);
    }

    let report = program.report(&[outer, inner]);

    assert_eq!(
        entries(&report.functions),
        [address(dispatch), address(outer)]
    );
    assert!(report.primitives.is_empty(), "{:?}", report.primitives);
    let outer = function(&report, outer);
    assert_eq!((outer.calls, outer.callers, outer.lookups), (2, 2, 2));
}

/// In the third call the function decides about the input, drops the frame of
/// its caller and returns to the caller of that. The condition is its own.
#[test]
fn what_is_decided_in_a_call_that_never_comes_back_counts() {
    for calls_after in [false, true] {
        let mut program = Program::new();
        let leaf = program.add(&LOOKUP);
        program.add(&[
            0x7100_0694, // subs w20, w20, #1
            0x5400_0085, // b.pl to the ret
            0x3600_0040, // tbz w0, #0, over the next one
            0x1400_0001, // b to the next one
            RESTORE,
        ]);
        let ret = program.add(&[RET]);
        let outer = program.add(&[SAVE]);
        program.call(leaf);
        program.add(&[RESTORE, RET]);
        program.main();
        program.add(&[0x5280_0054]); // mov w20, #2
        for entry in [leaf, leaf, outer] {
            program.call(entry);
        }
        // What is decided later is not its doing.
        program.add(&[
            0x3610_0040, // tbz w0, #2, over the next one
            0x1400_0001, // b to the next one
        ]);
        if calls_after {
            program.call(ret);
        }

        let report = program.report(&[]);

        assert!(report.primitives.is_empty(), "{:?}", report.primitives);
        assert_eq!(entries(&report.but_for_conditions), [address(leaf)]);
        let leaf = report.but_for_conditions[0];
        assert_eq!((leaf.calls, leaf.lookups, leaf.conditions), (2, 2, 1));
    }
}
