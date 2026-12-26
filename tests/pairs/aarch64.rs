//! Random programs for AArch64, and inputs for them.
//!
//! Most instructions come from the list of supported families, with other
//! registers and some other bits. What decides about the path has its own
//! proposals, so that most programs go on for a while.

use super::{CODE, DATA, DATA_LEN, Input, Program, Rng, START};
use devirt::cpu::Cpu;
use devirt::exec::{Executor, Session};
use devirt::lift;
use devirt::mem::{Image, Isa, PAGE, Prot};
use devirt::micro::{Family, Flag, Micro, Reg, Uop};
use std::collections::BTreeSet;

/// One supported instruction in each line: its word and its text.
const FAMILIES: &str = include_str!("../../src/lift/aarch64/families.txt");

const NOP: u32 = 0xd503_201f;
/// In the first operand of a load or store, this is the stack pointer.
const STACK: u32 = 31;
/// This register points to the code until the program changes it.
const CODE_BASE: u8 = 28;
/// These two begin with the same value and can be one input together.
const TWINS: [u8; 2] = [9, 10];
/// Programs use only the first registers, and some that are special. The more
/// they share, the more depends on an input.
const FEW: u64 = 13;

fn register(rng: &mut Rng) -> u32 {
    match rng.below(16) {
        0 => 30,
        1 => 31,
        _ => rng.below(FEW) as u32,
    }
}

/// The word with `value` in the bits from `lsb`.
fn with_field(word: u32, lsb: u32, width: u32, value: u32) -> u32 {
    let mask = (1 << width) - 1;

    word & !(mask << lsb) | (value & mask) << lsb
}

/// A register that points to data, or the stack pointer.
fn pointer(rng: &mut Rng, cpu: &Cpu) -> u32 {
    for _ in 0..20 {
        let n = rng.below(FEW) as u32;
        let value = cpu.reg(Reg::x(n as u8));

        if (DATA..DATA + DATA_LEN).contains(&value) {
            return n;
        }
    }

    STACK
}

/// Branches, calls, exceptions and system instructions.
fn is_control(word: u32) -> bool {
    word >> 26 & 7 == 0b101
}

fn is_system(word: u32) -> bool {
    word >> 24 == 0xd5
}

/// Loads, stores and what does both.
fn is_transfer(word: u32) -> bool {
    word >> 25 & 0b101 == 0b100
}

/// A supported instruction with other registers. Some of the results do not
/// exist or are not supported, and others are of another family.
fn vary_family(rng: &mut Rng, cpu: &Cpu, words: &[u32]) -> u32 {
    let mut word = rng.pick(words);

    if is_system(word) {
        return with_field(word, 0, 5, register(rng));
    }

    word = with_field(word, 0, 5, register(rng));

    if is_transfer(word) {
        word = with_field(word, 5, 5, pointer(rng, cpu));
    } else {
        word = with_field(word, 5, 5, register(rng));
    }

    // The third register, or a part of the immediate operand.
    if rng.one_in(2) {
        word = with_field(word, 16, 5, register(rng));
    }

    // The fourth register, or a shift.
    if rng.one_in(4) {
        word = with_field(word, 10, 5, register(rng));
    }

    if rng.one_in(6) {
        word ^= 1 << (10 + rng.below(14));
    }

    word
}

/// A word that puts an address into a register: of the code ahead, or of a
/// page of data.
fn address(rng: &mut Rng, pc: u64) -> u32 {
    let destination = rng.below(FEW) as u32;

    if rng.one_in(2) {
        let words_ahead = 1 + rng.below(12) as u32;

        return 0x1000_0000 | words_ahead << 5 | destination;
    }

    let page = DATA + PAGE as u64 * rng.below(DATA_LEN / PAGE as u64);
    let pages_ahead = ((page - (pc & !(PAGE as u64 - 1))) / PAGE as u64) as u32;

    0x9000_0000 | (pages_ahead & 3) << 29 | (pages_ahead >> 2) << 5 | destination
}

/// A branch to a register that points to code ahead, if there is one.
fn indirect(rng: &mut Rng, cpu: &Cpu, pc: u64) -> Option<u32> {
    let is_ahead = |n: &u32| {
        let value = cpu.reg(Reg::x(*n as u8));

        (pc + 4..pc + 64).contains(&value)
    };
    let target = (0..31).find(is_ahead)?;
    let kind = rng.pick(&[0xd61f_0000, 0xd63f_0000, 0xd65f_0000]);

    Some(kind | target << 5)
}

/// A proposal for the next instruction.
fn propose(rng: &mut Rng, cpu: &Cpu, pc: u64, words: &[u32], changes: bool) -> u32 {
    let near = 1 + rng.below(8) as u32;
    let condition = rng.below(14) as u32;
    let tested = register(rng);

    match rng.below(40) {
        0..=2 => return 0x5400_0000 | near << 5 | condition,
        3 => {
            let kind = rng.pick(&[0x3400_0000, 0x3500_0000, 0xb400_0000, 0xb500_0000]);

            return kind | near << 5 | tested;
        }
        4 => {
            let bit = rng.below(64) as u32;
            let kind = rng.pick(&[0x3600_0000, 0x3700_0000]);

            return kind | (bit >> 5) << 31 | (bit & 31) << 19 | near << 5 | tested;
        }
        5 => return rng.pick(&[0x1400_0000, 0x9400_0000]) | near,
        6 | 7 => {
            // cmp; a branch may follow.
            let other = register(rng);

            return 0xeb00_001f | other << 16 | tested << 5;
        }
        8 | 9 => return address(rng, pc),
        10 | 11 => {
            if let Some(word) = indirect(rng, cpu, pc) {
                return word;
            }
        }
        12 if rng.one_in(3) => {
            let back = 0u32.wrapping_sub(near);

            return with_field(0x5400_0000 | condition, 5, 19, back);
        }
        13..=15 if changes => {
            // Store to the byte that has the first register of an instruction.
            let offset = (pc - CODE) as u32 + 4 * rng.below(24) as u32 - 32;

            return 0x3900_0000 | offset << 10 | u32::from(CODE_BASE) << 5 | tested;
        }
        _ => {}
    }

    vary_family(rng, cpu, words)
}

/// Eight bytes of integers, or of one or two floating-point numbers.
fn elements(rng: &mut Rng) -> u64 {
    let mut number = || (rng.below(1 << 14) as f32 - 8192.0) / 32.0;
    let [first, second] = [number(), number()];

    match rng.below(4) {
        0 => f64::from(first).to_bits(),
        1 => u64::from(first.to_bits()) << 32 | u64::from(second.to_bits()),
        _ => rng.word(),
    }
}

/// The state in which a program starts.
fn start(rng: &mut Rng) -> Cpu {
    let mut cpu = Cpu::new(Family::Aarch64);
    cpu.pc = START;
    cpu.set_nzcv(rng.next());

    for n in 0..31 {
        let value = match rng.below(12) {
            0..=2 => rng.target(),
            3..=5 => rng.target() & !15,
            // For branches whose target depends on an input.
            6 => START + 4 * rng.below(40),
            _ => rng.word(),
        };
        cpu.set(Reg::x(n), value);
    }

    for n in 0..32 {
        cpu.set(Reg::v(n, 0), elements(rng));
        cpu.set(Reg::v(n, 1), elements(rng));
    }

    let stack = DATA + PAGE as u64 + 16 * rng.below(6);
    cpu.set(Reg::SP, stack);
    cpu.set(Reg::TPIDR_EL0, DATA + 0x100);
    cpu.set(Reg::x(CODE_BASE), CODE);

    let [first, second] = TWINS.map(Reg::x);
    cpu.set(second, cpu.reg(first));

    cpu
}

/// Zeros and a program that does nothing, with random numbers in the data.
fn image(rng: &mut Rng, changes: bool) -> Image {
    let mut image = Image::for_isa(Isa::Aarch64);
    let prot = Prot {
        write: changes,
        exec: true,
    };
    image.map_zero(CODE, PAGE as u64, prot);
    image.map_zero(DATA, DATA_LEN, Prot::DATA);

    for at in (DATA..DATA + DATA_LEN).step_by(8) {
        image.write(at, &rng.word().to_le_bytes()).unwrap();
    }

    for at in (CODE..CODE + PAGE as u64).step_by(4) {
        image.write(at, &NOP.to_le_bytes()).unwrap();
    }

    image
}

/// Execute `micro` in place of what is there. If it fails, everything is as it
/// was, and the result is false.
fn try_step(run: &mut Session, micro: &Micro) -> bool {
    let before = run.state();
    let mut old_code = [0; 4];
    run.read(micro.pc, &mut old_code).unwrap();

    // A store that fails in the middle leaves its first part in memory.
    let stores = micro.ops.iter().any(|op| matches!(op, Uop::Store { .. }));
    let old_data = stores.then(|| {
        let mut data = vec![0; DATA_LEN as usize];
        run.read(DATA, &mut data).unwrap();

        data
    });

    run.write(micro.pc, micro.code()).unwrap();

    if run.step().is_ok() {
        return true;
    }

    run.write(micro.pc, &old_code).unwrap();
    run.set_state(&before);

    if let Some(data) = old_data {
        run.write(DATA, &data).unwrap();
    }

    false
}

/// A next instruction that RAX could execute.
fn next_instruction(
    rng: &mut Rng,
    run: &mut Session,
    words: &[u32],
    changes: bool,
) -> Option<Micro> {
    let before = run.state();

    for _ in 0..60 {
        let word = propose(rng, &before, before.pc, words, changes);
        let Ok(micro) = lift::translate_in(Isa::Aarch64, before.pc, &word.to_le_bytes()) else {
            continue;
        };

        if try_step(run, &micro) {
            return Some(micro);
        }
    }

    None
}

/// The words of the list without the branches.
fn family_words() -> Vec<u32> {
    let all = FAMILIES.lines().map(|line| {
        let (word, _) = line.split_once(' ').expect("a word and its text");

        u32::from_str_radix(word, 16).expect("hexadecimal")
    });

    all.filter(|&word| !is_control(word) || is_system(word))
        .collect()
}

/// Choose instructions one after the other while RAX executes them.
pub fn generate(rng: &mut Rng) -> Program {
    let words = family_words();
    let changes = rng.one_in(4);
    let mut image = image(rng, changes);
    let cpu = start(rng);
    let mut chosen: Vec<Micro> = Vec::new();
    let mut steps = 0;
    let want = 4 + rng.below(40);

    let mut exec = Executor::new(&image, &cpu).unwrap();
    let mut run = exec.start();

    while steps < want {
        let pc = run.state().pc;
        let is_inside = (CODE + 0x40..CODE + PAGE as u64 - 0x40).contains(&pc);

        if !is_inside || !pc.is_multiple_of(4) {
            break;
        }

        if chosen.iter().any(|micro| micro.pc == pc) {
            if run.step().is_err() {
                break;
            }
        } else {
            let Some(micro) = next_instruction(rng, &mut run, &words, changes) else {
                break;
            };
            chosen.push(micro);
        }

        steps += 1;
    }

    drop(run);

    for micro in &chosen {
        image.write(micro.pc, micro.code()).unwrap();
    }

    Program {
        image,
        cpu,
        steps,
        changes,
    }
}

/// Up to six inputs, most of them in registers and memory that programs use.
pub fn choose(rng: &mut Rng, program: &Program) -> Vec<Input> {
    let count = 1 + rng.below(6);

    (0..count).map(|_| input(rng, program)).collect()
}

fn input(rng: &mut Rng, program: &Program) -> Input {
    let odd = 1 + rng.below(8) as u8;
    let size = rng.pick(&[8, 8, 8, 4, odd]);

    match rng.below(12) {
        0..=4 => {
            let n = rng.below(FEW) as u8;

            Input::Regs(vec![Reg::x(n)], size)
        }
        5 if rng.one_in(3) => Input::Regs(TWINS.map(Reg::x).to_vec(), size),
        5 => {
            let n = rng.below(FEW) as u8;
            let lane = rng.below(2) as u8;

            Input::Regs(vec![Reg::v(n, lane)], size)
        }
        6 => Input::Regs(vec![rng.pick(&[Reg::SP, Reg::TPIDR_EL0, Reg::x(30)])], size),
        7 if program.changes => {
            let at = START + rng.below(0x60);

            Input::Mem(at, 1 + rng.below(9))
        }
        7..=9 => {
            let at = rng.target();
            let most = rng.pick(&[20, 20, 20, 100]);
            let left = DATA + DATA_LEN - at;

            Input::Mem(at, (1 + rng.below(most)).min(left))
        }
        _ => Input::Flag(rng.pick(&Flag::AARCH64)),
    }
}

/// The part of a word that tells most families apart.
fn kind(word: u32) -> u32 {
    word >> 21
}

#[test]
fn programs_have_all_kinds_of_instructions() {
    let mut missing: BTreeSet<u32> = family_words().into_iter().map(kind).collect();
    let mut steps = 0;
    let programs = 4000;

    for seed in 0..programs {
        let program = generate(&mut Rng(seed));
        let code = program.image.read(CODE, PAGE).unwrap();
        steps += program.steps;

        for bytes in code.as_chunks().0 {
            let word = u32::from_le_bytes(*bytes);
            missing.remove(&kind(word));
        }
    }

    assert!(missing.is_empty(), "no program has {missing:03x?}");
    assert!(steps > 10 * programs, "only {steps} instructions execute");
}
