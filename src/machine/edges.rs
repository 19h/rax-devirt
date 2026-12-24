//! Lookups and merged branches in cases that the random programs of `branches`
//! do not reach or do not tell apart. Most tests compare with RAX for other
//! inputs, and all of them say what the machine has to do with the branch or
//! the load.

use super::*;
use crate::lockstep::{Failure, Lockstep, What};
use crate::mem::Prot;

const CODE: u64 = 0x40_0000;
const DATA: u64 = 0x60_0000;
const RDI: Reg = Reg::gpr(7);
const RWX: Prot = Prot {
    write: true,
    exec: true,
};

fn merging(merge: usize) -> Policy {
    Policy {
        lookups: true,
        merge,
    }
}

/// Both sides before the first instruction of `code`, with `prot` for the code
/// page. RSI points to DATA + 0x100, RDI holds `rdi`, which is an input of
/// eight bytes.
fn begin(code: &[u8], prot: Prot, rdi: u64, policy: Policy) -> Lockstep {
    let mut image = Image::new();
    image.map_zero(CODE, 0x1000, prot);
    image.map_zero(DATA, 0x1000, Prot::DATA);
    image.write(CODE, code).unwrap();
    let mut cpu = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    cpu.set(Reg::RSI, DATA + 0x100);
    cpu.set(RDI, rdi);
    let mut lockstep = Lockstep::new(Arc::new(image), cpu).unwrap();
    lockstep.machine.policy = policy;
    lockstep.machine.symbolize_regs("x", &[RDI], 8).unwrap();
    lockstep
}

fn run_to(lockstep: &mut Lockstep, stop: u64) {
    match lockstep.run(stop, 100) {
        Ok(true) => {}
        Ok(false) => panic!("did not reach {stop:#x}"),
        Err(failure) => panic!("{failure}"),
    }
}

fn whys(machine: &Machine) -> Vec<Why> {
    machine.constraints().iter().map(|c| c.why).collect()
}

/// What the terms of a run give for RAX with each of these inputs, or `None`
/// if a condition does not hold.
fn predicted(machine: &Machine, inputs: &[u64]) -> Vec<Option<u64>> {
    let one = |&x: &u64| {
        let mut values = machine.values().to_vec();
        values[0] = x;
        let eval = |t: TermId| machine.graph.eval(&[t], &values).unwrap()[0];
        let holds = machine.constraints().iter().all(|c| {
            let got = machine.graph.eval(&[c.term], &values);
            got.is_ok_and(|v| v[0] == c.value)
        });
        let rax = machine.reg_term(Reg::RAX);
        holds.then(|| rax.map_or(machine.cpu.reg(Reg::RAX), eval))
    };
    inputs.iter().map(one).collect()
}

/// `run` has come to `stop`. For every input that fulfills its conditions, the
/// program has to come there as well, and with the RAX that the term says.
fn compare(run: &Lockstep, code: &[u8], prot: Prot, stop: u64, inputs: &[u64]) {
    let first = run.machine.values()[0];
    for (&x, got) in inputs.iter().zip(predicted(&run.machine, inputs)) {
        let Some(got) = got else { continue };
        let mut other = begin(code, prot, x, Policy::default());
        run_to(&mut other, stop);
        let want = other.machine.cpu.reg(Reg::RAX);
        assert_eq!(got, want, "{x:#x} fulfills the conditions of {first:#x}");
    }
}

/// Run `code` to its end on input `first` and compare with other inputs.
fn agrees(code: &[u8], prot: Prot, first: u64, policy: Policy, inputs: &[u64]) -> Lockstep {
    let end = CODE + code.len() as u64;
    let mut lockstep = begin(code, prot, first, policy);
    run_to(&mut lockstep, end);
    lockstep.machine.audit().unwrap();
    compare(&lockstep, code, prot, end, inputs);
    lockstep
}

/// A table whose last entry was stored to is no lookup in the initial image.
#[test]
fn a_store_to_the_last_entry_spoils_the_table() {
    // mov byte [rsi + 0xff], 7; movzx eax, dil; mov al, [rsi + rax]
    let code = [
        0xc6, 0x86, 0xff, 0, 0, 0, 7, 0x40, 0x0f, 0xb6, 0xc7, 0x8a, 0x04, 0x06,
    ];
    agrees(&code, Prot::CODE, 3, merging(0), &[0, 3, 0xfe, 0xff]);
}

/// An index that is extended with its sign can lead to both sides of the base.
#[test]
fn a_signed_index_reads_on_both_sides() {
    // mov byte [rsi - 1], 7; movsx rax, dil; mov al, [rsi + rax]
    let code = [
        0xc6, 0x46, 0xff, 7, 0x48, 0x0f, 0xbe, 0xc7, 0x8a, 0x04, 0x06,
    ];
    for first in [3, 0xff] {
        let inputs = [0, 3, 0x7f, 0x80, 0xfe, 0xff];
        agrees(&code, Prot::CODE, first, merging(0), &inputs);
    }
}

/// A table that some index leads out of is no lookup, even if this run does
/// not go there.
#[test]
fn a_load_that_can_leave_the_image_is_a_condition() {
    for (scale, lookups) in [(3, 1), (4, 0)] {
        // movzx eax, dil; shl eax, scale; mov al, [rsi + rax]
        let code = [0x40, 0x0f, 0xb6, 0xc7, 0xc1, 0xe0, scale, 0x8a, 0x04, 0x06];
        let lockstep = agrees(&code, Prot::CODE, 1, merging(0), &[0, 1]);
        let machine = &lockstep.machine;
        assert_eq!(machine.counts().lookups, lookups);
        assert_eq!(whys(machine).contains(&Why::LoadAddress), lookups == 0);
    }
}

/// The conditions of the path can fix what a lookup gives. Then it is only a
/// number.
#[test]
fn a_lookup_that_is_decided_is_a_number() {
    // movzx eax, dil; mov cl, [rsi + rax]; cmp cl, 0; jne +0x10;
    // mov dl, [rsi + rax]; xor eax, eax
    let code = [
        0x40, 0x0f, 0xb6, 0xc7, 0x8a, 0x0c, 0x06, 0x80, 0xf9, 0, 0x75, 0x10, 0x8a, 0x14, 0x06,
        0x31, 0xc0,
    ];
    let lockstep = agrees(&code, Prot::CODE, 3, merging(0), &[0, 3]);
    let machine = &lockstep.machine;
    assert_eq!(machine.counts().lookups, 2);
    assert_eq!(whys(machine), [Why::Branch]);
    assert_eq!([Reg::RCX, Reg::RDX].map(|r| machine.reg_term(r)), [None; 2]);
}

/// If both ways lead to the same number, the place is only a number.
#[test]
fn a_choice_of_one_number_is_a_number() {
    // bt edi, 0; jc +1; stc
    let code = [0x0f, 0xba, 0xe7, 0, 0x72, 1, 0xf9];
    for first in [0, 1] {
        let lockstep = agrees(&code, Prot::CODE, first, merging(4), &[0, 1]);
        assert_eq!(lockstep.machine.counts().merged, 1);
        assert_eq!(lockstep.machine.cpu.flag(Flag::Cf), 1);
        assert!(lockstep.machine.flag_is_number(Flag::Cf));
    }
}

/// `Policy::merge` counts instructions, however long they are.
#[test]
fn a_block_has_as_many_instructions_as_allowed() {
    for count in 1..=5 {
        // test dil, 1; jnz (over the block); (movabs rax, ...) * count
        let mut code = vec![0x40, 0xf6, 0xc7, 1, 0x75, 10 * count as u8];
        for n in 0..count {
            code.extend([0x48, 0xb8, n as u8, 2, 3, 4, 5, 6, 7, 8]);
        }
        for first in [0, 1] {
            let lockstep = agrees(&code, Prot::CODE, first, merging(3), &[0, 1, 2, 3]);
            let merged = lockstep.machine.counts().merged;
            assert_eq!(merged, (count <= 3) as u64, "{count} instructions");
        }
    }
}

/// Only the executor knows what CPUID returns, and it does not go through a
/// block that the run skips.
#[test]
fn a_block_with_a_value_from_outside_is_not_merged() {
    // test dil, 1; jnz +2; cpuid
    let code = [0x40, 0xf6, 0xc7, 1, 0x75, 2, 0x0f, 0xa2];
    for first in [0, 1] {
        let mut lockstep = begin(&code, Prot::CODE, first, merging(4));
        run_to(&mut lockstep, CODE + code.len() as u64);
        assert_eq!(lockstep.machine.counts().merged, 0);
        assert_eq!(whys(&lockstep.machine), [Why::Branch]);
    }
}

/// A branch into the middle of the instruction after it skips no block.
#[test]
fn a_branch_into_an_instruction_is_a_condition() {
    // test dil, 1; jnz +1; mov eax, 0x909005b0. From its second byte on this
    // is mov al, 5; nop; nop.
    let code = [0x40, 0xf6, 0xc7, 1, 0x75, 1, 0xb8, 0xb0, 5, 0x90, 0x90];
    for first in [0, 1] {
        let lockstep = agrees(&code, Prot::CODE, first, merging(4), &[0, 1, 2, 3]);
        assert_eq!(lockstep.machine.counts().merged, 0);
        assert_eq!(whys(&lockstep.machine), [Why::Branch]);
    }
}

/// A block that the run executes and that adds a condition of its own makes
/// the branch over it a condition.
#[test]
fn a_condition_inside_the_block_decides_the_branch() {
    // test dil, 1; jnz +4; mov al, [rsi + rdi]; nop
    let code = [0x40, 0xf6, 0xc7, 1, 0x75, 4, 0x8a, 0x04, 0x3e, 0x90];
    let lockstep = agrees(&code, Prot::CODE, 0x10, merging(4), &[0, 1, 0x10]);
    assert_eq!(lockstep.machine.counts().merged, 0);
    let whys = whys(&lockstep.machine);
    assert!(whys.contains(&Why::Branch) && whys.contains(&Why::LoadAddress));
}

/// The formula has no lookup from a block that was tried and given up.
#[test]
fn a_block_that_is_taken_back_leaves_no_count() {
    // xor edx, edx; movzx ecx, dil; test dil, 1; jz +7; mov al, [rsi + rcx];
    // mov rax, [rdx]; nop; nop
    let code = [
        0x31, 0xd2, 0x40, 0x0f, 0xb6, 0xcf, 0x40, 0xf6, 0xc7, 1, 0x74, 7, 0x8a, 0x04, 0x0e, 0x48,
        0x8b, 0x02, 0x90, 0x90,
    ];
    let lockstep = agrees(&code, Prot::CODE, 2, merging(4), &[0, 2, 4]);
    assert_eq!(lockstep.machine.counts(), Counts::default());
    assert_eq!(whys(&lockstep.machine), [Why::Branch]);
}

/// A block that is given up has written nothing, so a table that it would have
/// stored to is still the one of the image.
#[test]
fn a_block_that_is_taken_back_leaves_the_table_alone() {
    // movzx ecx, dil; test dil, 1; jnz +6; mov byte [rsi], 7;
    // mov dl, [rsi + rdi]; mov al, [rsi + rcx]
    let code = [
        0x40, 0x0f, 0xb6, 0xcf, 0x40, 0xf6, 0xc7, 1, 0x75, 6, 0xc6, 0x06, 7, 0x8a, 0x14, 0x3e,
        0x8a, 0x04, 0x0e,
    ];
    for merge in [0, 4] {
        let lockstep = agrees(&code, Prot::CODE, 3, merging(merge), &[0, 1, 3, 0xff]);
        let counts = lockstep.machine.counts();
        assert_eq!((counts.lookups, counts.merged), (1, 0));
        assert_eq!(whys(&lockstep.machine), [Why::Branch]);
    }
}

/// Eight rounds, each with a block that is skipped if a bit of the input is 0:
/// `xor eax, eax; l: bt edi, eax; jnc s; mov cl, 1; nop; s: inc eax;
/// cmp eax, 8; jb l`. The last instruction of the block has only one byte.
const ROUNDS: [u8; 17] = [
    0x31, 0xc0, 0x0f, 0xa3, 0xc7, 0x73, 3, 0xb1, 1, 0x90, 0xff, 0xc0, 0x83, 0xf8, 8, 0x72, 0xf1,
];
/// The two instructions of the block, the one after it, and the end.
const STOPS: [u64; 4] = [CODE + 7, CODE + 9, CODE + 10, CODE + 17];

/// Inputs with which `ROUNDS` comes to each of these addresses.
fn round_inputs() -> Vec<u64> {
    (1..32).collect()
}

/// An input that goes through the block in which a run ends gets no further, so
/// it must not be told that it does.
#[test]
fn a_block_that_the_run_can_end_in_is_not_merged() {
    let inputs = round_inputs();
    for (stop, merged) in STOPS.into_iter().zip([0, 0, 1, 8]) {
        for &first in &inputs {
            let mut lockstep = begin(&ROUNDS, Prot::CODE, first, merging(4));
            run_to(&mut lockstep, stop);
            assert_eq!(lockstep.machine.counts().merged, merged, "{stop:#x}");
            compare(&lockstep, &ROUNDS, Prot::CODE, stop, &inputs);
        }
    }
}

/// Without an address, no block is known to be one that the run cannot end in.
#[test]
fn a_run_with_another_kind_of_end_merges_nothing() {
    let inputs = round_inputs();
    for stop in STOPS {
        for &first in &inputs {
            let mut lockstep = begin(&ROUNDS, Prot::CODE, first, merging(4));
            assert!(lockstep.run_with(100, |m| m.cpu.pc == stop).unwrap());
            assert_eq!(lockstep.machine.counts().merged, 0);
            compare(&lockstep, &ROUNDS, Prot::CODE, stop, &inputs);
        }
    }
}

/// The limit may cut a run anywhere, also at an open branch or in a block.
#[test]
fn a_run_in_pieces_is_as_good_as_one() {
    let inputs = round_inputs();
    for stop in STOPS {
        for part in 1..=6 {
            for &first in &inputs {
                let mut lockstep = begin(&ROUNDS, Prot::CODE, first, merging(4));
                assert!((0..100).any(|_| lockstep.run(stop, part).unwrap()));
                compare(&lockstep, &ROUNDS, Prot::CODE, stop, &inputs);
            }
        }
    }
}

/// The largest number means that a block can have any length.
#[test]
fn any_number_of_instructions_can_be_allowed() {
    for merge in [usize::MAX / 15 + 1, usize::MAX] {
        let mut lockstep = begin(&ROUNDS, Prot::CODE, 2, merging(merge));
        run_to(&mut lockstep, STOPS[3]);
        assert_eq!(lockstep.machine.counts().merged, 8);
    }
}

/// If a run was cut and gets another end, it is too late for the branches over
/// that end which were merged already, whichever way the run took.
#[test]
fn an_end_that_is_named_too_late_is_refused() {
    let [block, _, after, end] = STOPS;
    let cut = |first, limit| {
        let mut lockstep = begin(&ROUNDS, Prot::CODE, first, merging(4));
        assert!(!lockstep.run(end, limit).unwrap());
        assert_eq!(lockstep.machine.counts().merged, 1);
        lockstep
    };
    let refused = |result: Result<bool, Failure>, at: (u64, u64)| {
        let failure = result.unwrap_err();
        assert!(matches!(failure.what, What::Passed), "{failure}");
        assert_eq!((failure.step, failure.pc), at);
    };
    // The first round skips the block or goes through it. The run comes to the
    // block in the next round or in the one after that.
    for (first, limit, step) in [(2, 3, 8), (5, 5, 15)] {
        let mut lockstep = cut(first, limit);
        let mut other = cut(first, limit);
        // Asking again changes nothing.
        for _ in 0..2 {
            refused(lockstep.run(block, 100), (step, block));
            refused(other.run_with(100, |m| m.cpu.pc == block), (step, block));
        }
        for stop in [after, end] {
            assert!(cut(first, limit).run(stop, 100).unwrap());
        }
        // This end is in no block, but a closure could have ended the run in
        // any.
        let result = cut(first, limit).run_with(100, |m| m.cpu.pc == after);
        refused(result, (limit, after));
    }
    // A run that has come to its end can go on to any other from there.
    let mut lockstep = begin(&ROUNDS, Prot::CODE, 2, merging(4));
    run_to(&mut lockstep, after);
    assert_eq!(lockstep.machine.counts().merged, 1);
    run_to(&mut lockstep, block);
    assert_eq!(lockstep.machine.cpu.reg(Reg::RAX), 1);
}

/// A run that was cut may have been at its new end itself. Then every other
/// input was there as often, and the terms give the state of the next time.
#[test]
fn a_run_that_was_cut_can_come_to_an_end_again() {
    let [_, _, after, end] = STOPS;
    let mut lockstep = begin(&ROUNDS, Prot::CODE, 2, merging(4));
    assert!(!lockstep.run(end, 4).unwrap());
    assert!(lockstep.machine.cpu.pc > after);
    run_to(&mut lockstep, after);
    let inputs = round_inputs();
    for (&x, got) in inputs.iter().zip(predicted(&lockstep.machine, &inputs)) {
        let mut other = begin(&ROUNDS, Prot::CODE, x, Policy::default());
        // The instruction at `after` has two bytes.
        for stop in [after, after + 2, after] {
            run_to(&mut other, stop);
        }
        assert_eq!(got, Some(other.machine.cpu.reg(Reg::RAX)), "{x:#x}");
    }
}

/// A run can end right after a block, at its address or because no more
/// instructions are allowed, and the branch is merged all the same.
#[test]
fn a_run_that_ends_after_a_block_has_merged_it() {
    // test dil, 1; jnz +2; mov al, 5
    let code = [0x40, 0xf6, 0xc7, 1, 0x75, 2, 0xb0, 5, 0x90];
    for (first, steps) in [(0, 3), (1, 2)] {
        for limit in [steps, 100] {
            let mut lockstep = begin(&code, Prot::CODE, first, merging(4));
            assert!(lockstep.run(CODE + 8, limit).unwrap());
            let machine = &lockstep.machine;
            assert_eq!((machine.step, machine.counts().merged), (steps, 1));
            assert!(machine.constraints().is_empty());
            assert_eq!(predicted(machine, &[2, 3]), [Some(5), Some(0)]);
        }
    }
}

/// A run that ends inside a block holds only for inputs that get there.
#[test]
fn a_run_that_ends_inside_a_block_has_the_branch_as_a_condition() {
    // test dil, 1; jnz +4; mov al, 5; mov cl, 6
    let code = [0x40, 0xf6, 0xc7, 1, 0x75, 4, 0xb0, 5, 0xb1, 6, 0x90];
    for (stop, limit) in [(CODE + 8, 100), (0, 3)] {
        let mut lockstep = begin(&code, Prot::CODE, 0, merging(4));
        assert_eq!(lockstep.run(stop, limit).unwrap(), stop != 0);
        assert_eq!(lockstep.machine.cpu.pc, CODE + 8);
        assert_eq!(whys(&lockstep.machine), [Why::Branch]);
        assert_eq!(predicted(&lockstep.machine, &[2, 3]), [Some(5), None]);
    }
}

/// A block that changes translated code makes the branch a condition, whether
/// the run goes through it or not. Merged, the code would depend on the input,
/// and the run could not go on.
#[test]
fn a_block_that_changes_code_is_not_merged() {
    // mov ecx, 2; l: mov al, 5; test dil, 1; jnz +7;
    // mov byte [rip - 14], 9 (the 5); dec ecx; jnz l
    let code = [
        0xb9, 2, 0, 0, 0, 0xb0, 5, 0x40, 0xf6, 0xc7, 1, 0x75, 7, 0xc6, 0x05, 0xf2, 0xff, 0xff,
        0xff, 9, 0xff, 0xc9, 0x75, 0xed,
    ];
    for first in [0, 1] {
        let lockstep = agrees(&code, RWX, first, merging(4), &[0, 1, 2, 3]);
        assert_eq!(lockstep.machine.counts().merged, 0);
        assert_eq!(whys(&lockstep.machine), [Why::Branch]);
    }
}

/// The same for code that runs for the first time after the block.
#[test]
fn a_block_that_writes_new_code_is_not_merged() {
    // test dil, 1; jnz +7; mov byte [rip + 1], 9 (the 5); mov al, 5
    let code = [
        0x40, 0xf6, 0xc7, 1, 0x75, 7, 0xc6, 0x05, 1, 0, 0, 0, 9, 0xb0, 5,
    ];
    for merge in [0, 4] {
        for (first, al) in [(0, 9), (1, 5)] {
            let lockstep = agrees(&code, RWX, first, merging(merge), &[0, 1, 2, 3]);
            assert_eq!(lockstep.machine.cpu.reg(Reg::RAX), al);
            assert_eq!(whys(&lockstep.machine), [Why::Branch]);
        }
    }
}

/// Code that is made from what a merged branch leaves behind depends on the
/// input. The run is refused, and one that merges nothing is not.
#[test]
fn code_that_depends_on_a_merged_branch_is_refused() {
    // test dil, 1; jnz +2; mov cl, 9; mov [rip + 1], cl (the 5); mov al, 5
    let code = [
        0x40, 0xf6, 0xc7, 1, 0x75, 2, 0xb1, 9, 0x88, 0x0d, 1, 0, 0, 0, 0xb0, 5,
    ];
    for first in [0, 1] {
        agrees(&code, RWX, first, merging(0), &[0, 1, 2, 3]);
        let mut lockstep = begin(&code, RWX, first, merging(4));
        let failure = lockstep.run(CODE + code.len() as u64, 100).unwrap_err();
        assert!(matches!(failure.what, What::SymbolicCode), "{failure}");
    }
}

/// A block that the run skips and that changes its own code cannot be executed
/// with the translations made before.
#[test]
fn a_skipped_block_that_changes_its_own_code_is_not_merged() {
    // test dil, 1; jnz +9; mov byte [rip + 1], 9; mov al, 5; nop
    let code = [
        0x40, 0xf6, 0xc7, 1, 0x75, 9, 0xc6, 0x05, 1, 0, 0, 0, 9, 0xb0, 5, 0x90,
    ];
    let lockstep = agrees(&code, RWX, 1, merging(4), &[0, 1, 2, 3]);
    assert_eq!(lockstep.machine.counts().merged, 0);
}

/// A block that turns itself into a jump never comes to the instruction after
/// it. Its branch is a condition as soon as the code has changed, and the next
/// one is merged as usual.
#[test]
fn a_block_that_becomes_a_jump_is_not_merged() {
    // test dil, 1; jnz +10; mov byte [rip + 0], 0xeb; mov al, 3 (now jmp +3);
    // nop; mov al, 1; test dil, 2; jnz +2; mov al, 7
    let code = [
        0x40, 0xf6, 0xc7, 1, 0x75, 10, 0xc6, 0x05, 0, 0, 0, 0, 0xeb, 0xb0, 3, 0x90, 0xb0, 1, 0x40,
        0xf6, 0xc7, 2, 0x75, 2, 0xb0, 7,
    ];
    let inputs = [0, 1, 2, 3, 4, 5, 6, 7];
    for (stop, merged) in [(CODE + 18, 0), (CODE + 26, 1)] {
        for first in [0, 1, 2, 3] {
            let mut lockstep = begin(&code, RWX, first, merging(4));
            run_to(&mut lockstep, stop);
            assert_eq!(lockstep.machine.counts().merged, merged);
            assert_eq!(whys(&lockstep.machine), [Why::Branch]);
            compare(&lockstep, &code, RWX, stop, &inputs);
        }
    }
}

/// Bytes that are no code yet when a branch skips them can be a block later.
#[test]
fn a_block_that_becomes_code_is_merged_from_then_on() {
    // xor eax, eax; mov ecx, 2; l: bt edi, ecx; jc +2; 06 05 (then mov al, 5);
    // mov byte [rip - 9], 0xb0 (the 06); dec ecx; jnz l
    let code = [
        0x31, 0xc0, 0xb9, 2, 0, 0, 0, 0x0f, 0xa3, 0xcf, 0x72, 2, 0x06, 5, 0xc6, 0x05, 0xf7, 0xff,
        0xff, 0xff, 0xb0, 0xff, 0xc9, 0x75, 0xee,
    ];
    // The first round looks at bit 2 and has to skip the block.
    for first in [4, 6] {
        let lockstep = agrees(&code, RWX, first, merging(4), &[4, 5, 6, 7]);
        assert_eq!(lockstep.machine.counts().merged, 1);
        assert_eq!(whys(&lockstep.machine), [Why::Branch]);
        let got = predicted(&lockstep.machine, &[2, 4, 6]);
        assert_eq!(got, [None, Some(5), Some(0)]);
    }
}

/// The block that a run skips is translated again after its code has changed.
#[test]
fn a_skipped_block_is_executed_as_it_is_now() {
    // mov ecx, 2; l: test dil, 1; jnz +2; mov al, 5;
    // mov byte [rip - 8], 9 (the 5); dec ecx; jnz l
    let code = [
        0xb9, 2, 0, 0, 0, 0x40, 0xf6, 0xc7, 1, 0x75, 2, 0xb0, 5, 0xc6, 0x05, 0xf8, 0xff, 0xff,
        0xff, 9, 0xff, 0xc9, 0x75, 0xed,
    ];
    for first in [0, 1] {
        let lockstep = agrees(&code, RWX, first, merging(4), &[0, 1, 2, 3]);
        assert_eq!(lockstep.machine.counts().merged, 2);
        assert_eq!(predicted(&lockstep.machine, &[2, 3]), [Some(9), Some(0)]);
    }
}

/// A translation that is replaced is also used in a block that was found
/// before.
#[test]
fn a_replaced_translation_is_used_in_blocks() {
    // mov ecx, 2; l: test dil, 1; jnz +2; mov al, 5; dec ecx; jnz l
    let code = [
        0xb9, 2, 0, 0, 0, 0x40, 0xf6, 0xc7, 1, 0x75, 2, 0xb0, 5, 0xff, 0xc9, 0x75, 0xf4,
    ];
    let end = CODE + code.len() as u64;
    let mut lockstep = begin(&code, Prot::CODE, 1, merging(4));
    // One round, which skips the block.
    assert!(!lockstep.run(end, 5).unwrap());
    assert_eq!(lockstep.machine.counts().merged, 1);
    let other = crate::lift::translate(CODE + 11, &[0xb0, 9]).unwrap();
    lockstep.code.replace(other);
    run_to(&mut lockstep, end);
    assert_eq!(predicted(&lockstep.machine, &[2, 3]), [Some(9), Some(0)]);
}
