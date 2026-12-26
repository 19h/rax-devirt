//! Every A64 word that translates is executed by RAX and by the translation.
//!
//! As for x86, the words are not chosen by hand. The sweep goes through all
//! values of bits 31 to 10, which name the operation, and picks the registers
//! in the others at random. Whatever [`translate`] accepts has to agree with
//! RAX, including the cases in which the instruction faults.
//!
//! The list in `families.txt` keeps the sweep honest: each instruction in it
//! has to translate, so support cannot disappear without a failing test.
//!
//! What RAX's lifter and interpreter both get wrong cannot show here. The test
//! in `tests/native_aarch64.rs` compares translations with the processor.

use super::*;
use crate::cpu::Cpu;
use crate::decimal::operand_format;
use crate::environment::{Key, KeyName, Signing};
use crate::exec::{ExecError, Executor, Session};
use crate::float::tests::number;
use crate::float::{Calculation, Format, Mode};
use crate::lift::tests::{Rng, Seen, break_it, compare_terms, for_every, report};
use crate::machine::{Machine, Stop};
use crate::mem::{Image, PAGE, Prot};
use crate::micro::Family;
use rax::arm::aarch64::pauth::{PauthAddressLayout, PauthAlgorithm, PauthKey, PauthProfile};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Far above 4 GiB, so that an address that loses its upper half is wrong.
const CODE: u64 = 0x12_3440_0000;
/// Near enough for loads relative to the program counter.
const DATA: u64 = CODE + 0x8_0000;
const DATA_LEN: u64 = 0x1_0000;

/// Bits 31 to 21 of a word. All words with the same ones are one unit of work.
const TOPS: u32 = 1 << 11;

/// The bits that the control registers can have.
const FPCR_BITS: u64 = 0x07c8_0000;
const FPSR_BITS: u64 = 0xf800_009f;

const FAMILIES: &str = include_str!("families.txt");

impl Rng {
    /// Two registers for bits 9 to 0. Some operations have a part there that
    /// has to be 0 or 31.
    fn registers(&mut self) -> u32 {
        let first = self.below(32) as u32;
        let second = match self.below(8) {
            0 => 31,
            1 => 0,
            2 => first,
            _ => self.below(32) as u32,
        };

        first << 5 | second
    }

    /// An address in the data or next to it.
    fn address(&mut self) -> u64 {
        let around = match self.below(8) {
            0 => PAGE as u64 * (1 + self.below(14)),
            1 => DATA_LEN - 0x90,
            _ => 0x100 + self.below(DATA_LEN - 0x400),
        };
        let address = DATA + around + self.below(17) - 8;

        if self.below(2) == 0 {
            address & !15
        } else {
            address
        }
    }

    /// A number like an index, a shift count or a distance.
    fn small(&mut self) -> u64 {
        let number = self.below(70);

        if self.below(3) == 0 {
            number.wrapping_neg()
        } else {
            number
        }
    }

    /// Eight bytes of elements of one size. Most are near a value at which an
    /// element overflows or changes sign.
    fn elements(&mut self) -> u64 {
        let width = 8 << self.below(4);
        let mut out = 0;

        for lsb in (0..64).step_by(width) {
            let element = match self.below(8) {
                0..=2 => self.below(3).wrapping_sub(1),
                3 | 4 => (1u64 << (width - 1))
                    .wrapping_add(self.below(3))
                    .wrapping_sub(1),
                5 => self.small(),
                _ => self.next(),
            };
            out |= (element & mask(width as u8)) << lsb;
        }

        out
    }

    /// Eight bytes of numbers in one of the formats, or of integers.
    fn numbers(&mut self, formats: &[Format]) -> u64 {
        if formats.is_empty() || self.below(16) == 0 {
            return self.elements();
        }

        let mut format = formats[self.below(formats.len() as u64) as usize];
        let mut out = 0;

        // Some instructions take the halves of a word for `bfloat16` numbers.
        if format == Format::Single && self.below(4) == 0 {
            format = Format::Brain;
        }

        for lsb in (0..64).step_by(format.width().into()) {
            out |= number(format, &mut || self.next()) << lsb;
        }

        out
    }

    /// A state in which to execute `micro`.
    fn aarch64_state(&mut self, micro: &Micro, environment: &Environment) -> Cpu {
        let word = word_of(micro);
        let formats = number_formats(micro);
        let mut cpu = Cpu::new(Family::Aarch64);
        cpu.pc = micro.pc;

        for n in 0..31 {
            let value = match self.below(8) {
                0..=2 => self.address(),
                3 | 4 => self.small(),
                _ => self.word(),
            };
            cpu.set(Reg::x(n), value);
        }

        for n in 0..32 {
            cpu.set(Reg::v(n, 0), self.numbers(&formats));
            cpu.set(Reg::v(n, 1), self.numbers(&formats));
        }

        // Equal numbers, or some that only differ in their signs.
        if !formats.is_empty() && self.below(4) == 0 {
            let [first, second] = [5, 16].map(|lsb| (word >> lsb & 31) as u8);
            let signs = 0x8000_8000_8000_8000 * self.below(2);

            for half in 0..2 {
                let numbers = cpu.reg(Reg::v(first, half));
                cpu.set(Reg::v(second, half), numbers ^ signs);
            }
        }

        let is_transfer = word >> 25 & 0b101 == 0b100;
        let base = (word >> 5 & 31) as u8;

        if is_transfer && base < 31 && self.below(8) != 0 {
            let address = self.address();
            cpu.set(Reg::x(base), address);
        }

        let misalignment = if self.below(8) == 0 {
            self.below(16)
        } else {
            0
        };
        let stack = self.address() & !15 | misalignment;
        cpu.set(Reg::SP, stack);
        cpu.set(Reg::TPIDR_EL0, self.word());
        cpu.set(Reg::TPIDRRO_EL0, self.word());
        cpu.set(Reg::FPCR, self.next() & FPCR_BITS);
        cpu.set(Reg::FPSR, self.next() & FPSR_BITS);
        cpu.set(Reg::DIT, self.next() & 1 << 24);
        if word >> 25 & 15 == 2 {
            for n in 0..16 {
                cpu.set(Reg::predicate(n), self.next() & 0xffff);
            }
            cpu.set(Reg::FFR, self.next() & 0xffff);
        }
        cpu.set_nzcv(self.next());

        let address = if base < 31 {
            cpu.reg(Reg::x(base))
        } else {
            stack
        };
        cpu.set(Reg::EXCLUSIVE, self.mark(word, address));

        // The upper byte of an address is ignored in one of the environments.
        if base < 31 && self.below(8) == 0 {
            let tagged = address | self.next() << 56;
            cpu.set(Reg::x(base), tagged);
        }

        if let Some(expected) = Signature::expected_by(word)
            && let Some(key) = environment.key(expected.key)
            && self.below(8) != 0
        {
            let modifier = expected.modifier.map_or(0, |reg| cpu.reg(reg));
            let signed = expected.sign(cpu.reg(expected.pointer), modifier, key);
            let wrong_bit = match self.below(8) {
                0 => 1 << self.below(64),
                _ => 0,
            };
            cpu.set(expected.pointer, signed ^ wrong_bit);
        }

        cpu
    }

    /// What an exclusive load before the store `word` has left behind.
    fn mark(&mut self, word: u32, address: u64) -> u64 {
        let is_pair = word >> 21 & 1;
        let bytes = 1 << ((word >> 30) + is_pair);

        match self.below(8) {
            0 | 1 => 0,
            2 => self.next(),
            _ => bytes << 56 | address,
        }
    }
}

/// The signature that an instruction wants to find. A random pointer has
/// hardly ever the right one.
struct Signature {
    key: KeyName,
    pointer: Reg,
    /// `None` for 0.
    modifier: Option<Reg>,
}

impl Signature {
    fn expected_by(word: u32) -> Option<Signature> {
        const KEYS: [KeyName; 4] = [KeyName::Ia, KeyName::Ib, KeyName::Da, KeyName::Db];

        let register = |lo: u32| match word >> lo & 31 {
            31 => Reg::SP,
            n => Reg::x(n as u8),
        };
        let instruction_key = |bit: u32| KEYS[(word >> bit & 1) as usize];
        let is_register_form = word & 0xffff_0000 == 0xdac1_0000;
        let is_branch = word & 0xfedf_f800 == 0xd61f_0800;
        let is_load = word & 0xff20_0400 == 0xf820_0400;
        let is_hint = word & 0xffff_f01f == 0xd503_201f;

        let (key, pointer, modifier) = if word & 0xffff_fbff == 0xd65f_0bff {
            (instruction_key(10), Reg::x(30), Some(Reg::SP))
        } else if is_register_form && word >> 12 & 0b1101 == 1 {
            let is_zero_form = word >> 13 & 1 == 1;
            let modifier = (!is_zero_form).then(|| register(5));

            (KEYS[(word >> 10 & 3) as usize], register(0), modifier)
        } else if is_branch {
            let is_zero_form = word >> 24 & 1 == 0;
            let modifier = (!is_zero_form).then(|| register(0));

            (instruction_key(10), register(5), modifier)
        } else if is_load {
            (KEYS[(2 + (word >> 23 & 1)) as usize], register(5), None)
        } else if is_hint {
            match word >> 5 & 0x7f {
                12 | 14 => (instruction_key(6), Reg::x(17), Some(Reg::x(16))),
                28 | 30 => (instruction_key(6), Reg::x(30), None),
                29 | 31 => (instruction_key(6), Reg::x(30), Some(Reg::SP)),
                _ => return None,
            }
        } else {
            return None;
        };

        Some(Signature {
            key,
            pointer,
            modifier,
        })
    }

    /// As RAX does it.
    fn sign(&self, pointer: u64, modifier: u64, key: Key) -> u64 {
        let has_tag = self.key.is_for_data() && pointer >> 55 & 1 == 0;
        let layout = PauthAddressLayout::new(48, has_tag).unwrap();
        let key = PauthKey {
            hi: key.high,
            lo: key.low,
        };

        layout.sign(
            PauthAlgorithm::Qarma5,
            PauthProfile::FpacCombine,
            pointer,
            modifier,
            key,
        )
    }
}

/// Each rule of an environment is on in one of these and off in the other.
fn environments() -> [Environment; 2] {
    [Environment::default(), Environment::apple(Signing::Arm64e)]
}

/// The upper bits of a word, and what the word is translated for.
type Unit<'a> = (u32, &'a Environment);

fn units(environments: &[Environment]) -> Vec<Unit<'_>> {
    environments
        .iter()
        .flat_map(|environment| (0..TOPS).map(move |top| (top, environment)))
        .collect()
}

/// The formats of the numbers that an instruction calculates with.
fn number_formats(micro: &Micro) -> Vec<Format> {
    let mut all = Vec::new();

    for micro_op in &micro.ops {
        let Uop::Float { op, format, .. } = *micro_op else {
            continue;
        };
        let what = Calculation {
            op,
            format,
            mode: Mode::default(),
        };

        for format in (0..3).filter_map(|n| operand_format(what, n)) {
            if !all.contains(&format) {
                all.push(format);
            }
        }
    }

    all
}

fn word_of(micro: &Micro) -> u32 {
    let bytes = micro.code().first_chunk().expect("four bytes");

    u32::from_le_bytes(*bytes)
}

/// The words with the given upper bits.
fn words(top: u32, rng: &mut Rng) -> Vec<u32> {
    let base = top << 21;

    // Everything about a system instruction except its register is above bit 4.
    if base & 0xffc0_0000 == 0xd500_0000 {
        let all = 0..1 << 16;

        return all
            .map(|middle| base | middle << 5 | rng.registers() & 31)
            .collect();
    }

    // The branches to registers are few, and most words among them are none.
    let is_register_branch = base & 0xfe00_0000 == 0xd600_0000;
    let tries = if is_register_branch { 16 } else { 1 };
    let mut out = Vec::new();

    for middle in 0..1 << 11 {
        for _ in 0..tries {
            out.push(base | middle << 10 | rng.registers());
        }
    }

    out
}

/// Let most loads relative to the program counter end in the data.
fn aim(word: u32, at: u64, rng: &mut Rng) -> u32 {
    let is_literal = word & 0x3b00_0000 == 0x1800_0000;

    if !is_literal || rng.below(4) == 0 {
        return word;
    }

    let distance = (rng.address() & !3) - at;

    word & 0xff00_001f | (distance as u32 / 4) << 5
}

/// Why words were refused, with one of them and how many there were.
type Refused = BTreeMap<String, (u32, usize)>;

/// All translations of one unit, each at its own address.
fn translations(unit: Unit, rng: &mut Rng, refused: &mut Refused) -> Vec<Micro> {
    let (top, environment) = unit;
    let mut out: Vec<Micro> = Vec::new();

    for word in words(top, rng) {
        let at = CODE + 4 * out.len() as u64;
        let word = aim(word, at, rng);

        match translate(environment, at, &word.to_le_bytes()) {
            Ok(micro) => out.push(micro),
            Err(error) => refused.entry(error.to_string()).or_insert((word, 0)).1 += 1,
        }
    }

    out
}

struct Pair {
    exec: Executor,
    machine: Machine,
}

/// Both sides with neighbouring instructions and the same data in memory.
fn pair(all: &[Micro], environment: &Environment, rng: &mut Rng) -> Pair {
    let mut image = Image::for_isa(Isa::Aarch64);
    image.set_environment(environment.clone());
    let first = all.first().map_or(CODE, |micro| micro.pc);
    image.map_zero(first, 4 * all.len() as u64 + 0x1000, Prot::CODE);
    image.map_zero(DATA, DATA_LEN, Prot::DATA);

    for at in (DATA..DATA + DATA_LEN).step_by(8) {
        image.write(at, &rng.elements().to_le_bytes()).unwrap();
    }

    for micro in all {
        image.write(micro.pc, micro.code()).unwrap();
    }

    let image = Arc::new(image);
    let cpu = Cpu::new(Family::Aarch64);

    Pair {
        exec: Executor::new(&image, &cpu).unwrap(),
        machine: Machine::new(image, cpu),
    }
}

/// One execution on numbers. False means that both sides fault.
fn compare(
    micro: &Micro,
    session: &mut Session,
    machine: &mut Machine,
    state: &Cpu,
) -> Result<bool, String> {
    // The machine would take whatever RAX has for such a value.
    if micro.ops.iter().any(|op| matches!(op, Uop::Undef { .. })) {
        return Err("no instruction leaves anything undefined".into());
    }

    session.set_state(state);
    machine.set_cpu(state);

    let faulted = match session.step() {
        Ok(_) => None,
        Err(ExecError::Stopped { why, .. }) => Some(why),
        Err(other) => return Err(format!("{other} in state {state:?}")),
    };
    let after = session.state();

    match (machine.execute(micro, &after), faulted) {
        (Err(_), Some(_)) => {
            undo_partial_stores(micro, session, machine);

            return Ok(false);
        }
        // RAX notices this at the next instruction.
        (Err(Stop::Fault(Fault::PcAlignment)), None) if !after.pc.is_multiple_of(4) => {
            return Ok(false);
        }
        (Err(stop), None) => {
            return Err(format!("only the translation stops: {stop} in {state:?}"));
        }
        (Ok(()), Some(why)) => return Err(format!("only RAX stops: {why} in {state:?}")),
        (Ok(()), None) => {}
    }

    if machine.cpu != after {
        let all = after.differences(&machine.cpu);
        let text: Vec<String> = all.iter().map(|d| d.to_string()).collect();

        return Err(format!("RAX != translation: {}", text.join(", ")));
    }

    if machine.accesses != session.accesses() {
        return Err(format!(
            "RAX accesses {:x?}, the translation {:x?}",
            session.accesses(),
            machine.accesses
        ));
    }

    Ok(true)
}

/// A store that leaves the data in the middle has done a part of its work. How
/// much of it is not defined, so go on with the memory of the machine.
fn undo_partial_stores(micro: &Micro, session: &mut Session, machine: &mut Machine) {
    let stores = micro.ops.iter().any(|op| matches!(op, Uop::Store { .. }));

    if !stores {
        return;
    }

    for page in [DATA, DATA + DATA_LEN - PAGE as u64] {
        let bytes = machine.mem.read(page, PAGE).unwrap();
        session.write(page, &bytes).unwrap();
    }
}

/// How often something happened during a sweep.
#[derive(Default)]
struct Tally {
    words: usize,
    executions: usize,
    completed: usize,
    refused: Refused,
}

impl Tally {
    fn add(&mut self, other: Tally) {
        self.words += other.words;
        self.executions += other.executions;
        self.completed += other.completed;

        for (why, (word, count)) in other.refused {
            self.refused.entry(why).or_insert((word, 0)).1 += count;
        }
    }
}

fn seeded(top: u32) -> Rng {
    Rng(u64::from(top) * 257 + 1)
}

/// Bits that name the operation. Failures of the same one are shown once.
fn describe(word: u32) -> String {
    format!("{:#05x}/{:#04x}", word >> 21, word >> 10 & 63)
}

#[test]
fn sm4e_matches_the_first_four_rounds_of_the_standard_example() {
    let environment = Environment::default();
    let instruction = 0xcec0_8420u32.to_le_bytes();
    let micro = translate(&environment, CODE, &instruction).unwrap();
    let Pair {
        mut exec,
        mut machine,
    } = pair(std::slice::from_ref(&micro), &environment, &mut seeded(0));
    let mut cpu = Cpu::new(Family::Aarch64);
    cpu.pc = CODE;
    cpu.set(Reg::v(0, 0), 0x89ab_cdef_0123_4567);
    cpu.set(Reg::v(0, 1), 0x7654_3210_fedc_ba98);
    cpu.set(Reg::v(1, 0), 0x4166_2b61_f121_86f9);
    cpu.set(Reg::v(1, 1), 0x7ba9_2077_5a6a_b19a);

    let mut session = exec.start();
    assert!(compare(&micro, &mut session, &mut machine, &cpu).unwrap());
    let result = session.state();

    assert_eq!(result.reg(Reg::v(0, 0)), 0xa18b_4cb2_27fa_d345);
    assert_eq!(result.reg(Reg::v(0, 1)), 0xcc13_e2ee_11c1_e22a);
}

#[test]
fn nested_exception_calls_restore_stacks_flags_and_return_addresses() {
    let environment = Environment {
        exception_vectors: true,
        ..Environment::default()
    };
    let words = [
        0xd400_0061u32, // SVC #3
        0xd538_4240,    // MRS X0, CurrentEL
        0xd400_0082,    // HVC #4
        0xd53c_4021,    // MRS X1, ELR_EL2
        0xd400_00a3,    // SMC #5
        0xd53e_5202,    // MRS X2, ESR_EL3
        0xd69f_03e0,    // ERET
    ];
    let mut code = Vec::new();
    for (index, word) in words.into_iter().enumerate() {
        let pc = CODE + index as u64 * 4;
        code.push(translate(&environment, pc, &word.to_le_bytes()).unwrap());
    }

    let Pair {
        mut exec,
        mut machine,
    } = pair(&code, &environment, &mut seeded(0));
    let mut session = exec.start();
    let mut cpu = Cpu::new(Family::Aarch64);
    cpu.set(Reg::SP, DATA);
    cpu.set_nzcv(0xa000_0000);
    for el in 1..=3 {
        let offset = u64::from(el) << 12;
        cpu.set(Reg::stack(el), DATA + offset);
        cpu.set(Reg::bank(el, 3), CODE + offset);
    }

    let path = [
        (0, 5),
        (1, 5),
        (2, 9),
        (3, 9),
        (4, 13),
        (5, 13),
        (6, 9),
        (6, 5),
        (6, 0),
    ];
    for (index, expected) in path {
        cpu.pc = code[index].pc;
        let completed = compare(&code[index], &mut session, &mut machine, &cpu);
        assert_eq!(completed, Ok(true), "instruction {index}");
        cpu = session.state();
        assert_eq!(cpu.reg(Reg::MODE), expected);
        assert_eq!(cpu.reg(Reg::SP), DATA + ((expected >> 2) << 12));
    }

    assert_eq!(cpu.reg(Reg::x(0)), 4);
    assert_eq!(cpu.reg(Reg::x(1)), CODE + 12);
    assert_eq!(cpu.reg(Reg::x(2)), 0x5e00_0005);
    assert_eq!(cpu.pc, CODE + 4);
    assert_eq!(cpu.nzcv(), 0xa000_0000);
    assert_eq!(cpu.reg(Reg::DAIF), 0);
}

#[test]
fn wide_predicates_select_both_segments() {
    let environment = Environment {
        wide_vectors: true,
        ..Environment::default()
    };
    let words = [
        0x04bf_5020u32, // RDVL X0, #1
        0x2518_e3e0,    // PTRUE P0.B
        0x04a2_0020,    // ADD Z0.S, Z1.S, Z2.S
        0x04d0_0020,    // MUL Z0.D, P0/M, Z0.D, Z1.D
    ];
    let mut cpu = Cpu::new(Family::Aarch64);
    cpu.set(Reg::z(1, 3), 9);
    cpu.set(Reg::z(2, 3), 3);
    cpu.set(Reg::z(1, 2), 8);

    let mut code = Vec::new();
    for (index, word) in words.into_iter().enumerate() {
        let pc = CODE + index as u64 * 4;
        code.push(translate(&environment, pc, &word.to_le_bytes()).unwrap());
    }
    let Pair {
        mut exec,
        mut machine,
    } = pair(&code, &environment, &mut seeded(0));
    let mut session = exec.start();
    for (index, micro) in code.iter().enumerate() {
        cpu.pc = micro.pc;
        if index == 3 {
            assert_eq!(cpu.reg(Reg::predicate(0)), 0xffff_ffff);
            cpu.set(Reg::predicate(0), 1 << 24);
        }
        assert!(compare(micro, &mut session, &mut machine, &cpu).unwrap());
        cpu = session.state();
    }

    assert_eq!(cpu.reg(Reg::x(0)), 32);
    assert_eq!(cpu.reg(Reg::z(0, 3)), 108);
    assert_eq!(cpu.reg(Reg::z(0, 2)), 8);
}

#[test]
fn streaming_outer_product_respects_byte_predicates_and_tile_selection() {
    let environment = Environment::default();
    let words = [
        0xd503_477fu32, // SMSTART
        0xa083_2040,    // SMOPA ZA0.S, P0/M, P1/M, Z2.B, Z3.B
        0xc008_0011,    // ZERO {ZA0.S}
        0xd503_467f,    // SMSTOP
    ];
    let mut code = Vec::new();
    for (index, word) in words.into_iter().enumerate() {
        let pc = CODE + index as u64 * 4;
        code.push(translate(&environment, pc, &word.to_le_bytes()).unwrap());
    }
    let Pair {
        mut exec,
        mut machine,
    } = pair(&code, &environment, &mut seeded(0));
    let mut session = exec.start();
    let mut cpu = Cpu::new(Family::Aarch64);
    cpu.pc = code[1].pc;
    assert!(!compare(&code[1], &mut session, &mut machine, &cpu).unwrap());

    cpu.pc = CODE;
    cpu.set(Reg::v(2, 0), 123);
    assert!(compare(&code[0], &mut session, &mut machine, &cpu).unwrap());
    cpu = session.state();
    assert_eq!(cpu.reg(Reg::v(2, 0)), 0);
    assert_eq!(cpu.reg(Reg::SVCR), 3);
    cpu.set(Reg::za(1, 0), 101);
    cpu.set(Reg::v(2, 0), 0x0403_02ff);
    cpu.set(Reg::v(3, 0), 0x0102_0304);
    cpu.set(Reg::predicate(0), 15);
    cpu.set(Reg::predicate(1), 7);
    assert!(compare(&code[1], &mut session, &mut machine, &cpu).unwrap());
    cpu = session.state();
    assert_eq!(cpu.reg(Reg::za(0, 0)), 8);
    assert!(compare(&code[2], &mut session, &mut machine, &cpu).unwrap());
    cpu = session.state();
    assert_eq!(cpu.reg(Reg::za(0, 0)), 0);
    assert_eq!(cpu.reg(Reg::za(1, 0)), 101);
    assert!(compare(&code[3], &mut session, &mut machine, &cpu).unwrap());
    cpu = session.state();
    assert_eq!(cpu.reg(Reg::SVCR), 0);
    assert_eq!(cpu.reg(Reg::za(1, 0)), 0);
}

#[test]
fn allocation_tags_are_independent_of_data_and_check_both_granules() {
    let environment = Environment {
        checked_tags: true,
        ..Environment::default()
    };
    let words = [
        0xd920_0820u32, // STG X0, [X1]
        0xd960_0022,    // LDG X2, [X1]
        0xf940_0003,    // LDR X3, [X0]
        0xd9e0_0820,    // STZ2G X0, [X1]
        0xf900_0004,    // STR X4, [X0]
        0xa900_1003,    // STP X3, X4, [X0]
        0xa940_1003,    // LDP X3, X4, [X0]
    ];
    let mut code = Vec::new();
    for (index, word) in words.into_iter().enumerate() {
        let pc = CODE + index as u64 * 4;
        code.push(translate(&environment, pc, &word.to_le_bytes()).unwrap());
    }

    let Pair {
        mut exec,
        mut machine,
    } = pair(&code, &environment, &mut seeded(0));
    let mut session = exec.start();
    let mut cpu = Cpu::new(Family::Aarch64);
    let pointer = DATA | (7 << 56);
    cpu.set(Reg::x(0), pointer);
    cpu.set(Reg::x(1), DATA);
    cpu.set(Reg::x(2), 123);
    cpu.set(Reg::x(4), 456);
    let original = machine.mem.load(DATA, 8).unwrap();
    let mut run = |index: usize, state: &mut Cpu| {
        state.pc = code[index].pc;
        let completed = compare(&code[index], &mut session, &mut machine, state).unwrap();
        if completed {
            *state = session.state();
        }

        completed
    };

    assert!(run(0, &mut cpu));
    assert!(run(1, &mut cpu));
    assert_eq!(cpu.reg(Reg::x(2)), 123 | (7 << 56));
    assert!(run(2, &mut cpu));
    assert_eq!(cpu.reg(Reg::x(3)), original);
    cpu.set(Reg::x(0), pointer + 12);
    assert!(!run(2, &mut cpu));
    assert!(!run(4, &mut cpu));
    assert!(run(3, &mut cpu));
    assert!(run(2, &mut cpu));
    assert_eq!(cpu.reg(Reg::x(3)), 0);
    assert!(run(4, &mut cpu));
    assert!(run(5, &mut cpu));
    assert!(run(6, &mut cpu));
    assert_eq!(cpu.reg(Reg::x(4)), 456);
}

#[test]
fn every_translation_agrees_with_rax() {
    let states = 3;
    let environments = environments();
    let results = for_every(&units(&environments), |(top, environment)| {
        let mut rng = seeded(top);
        let mut tally = Tally::default();
        let mut failures = BTreeMap::new();
        let all = translations((top, environment), &mut rng, &mut tally.refused);
        let Pair {
            mut exec,
            mut machine,
        } = pair(&all, environment, &mut rng);
        let mut session = exec.start();
        tally.words = all.len();

        for micro in &all {
            for _ in 0..states {
                let state = rng.aarch64_state(micro, environment);
                tally.executions += 1;

                match compare(micro, &mut session, &mut machine, &state) {
                    Ok(completed) => tally.completed += usize::from(completed),
                    Err(why) => {
                        let word = word_of(micro);
                        failures.entry(describe(word)).or_insert((word, why));
                        break;
                    }
                }
            }
        }

        // What neither side reported would show in memory.
        let mut theirs = vec![0; DATA_LEN as usize];
        session.read(DATA, &mut theirs).unwrap();
        let ours = machine.mem.read(DATA, DATA_LEN as usize).unwrap();

        if failures.is_empty() && ours != theirs {
            failures.insert(describe(top << 21), (top << 21, "memory differs".into()));
        }

        (failures, tally)
    });

    let mut total = Tally::default();
    let mut failures = Vec::new();

    for (found, tally) in results {
        total.add(tally);
        let named = found
            .into_values()
            .map(|(word, why)| (format!("{word:08x}"), why));
        failures.push(named.collect());
    }

    println!(
        "{} words, {} executions, {} completed",
        total.words, total.executions, total.completed
    );

    if std::env::var_os("DEVIRT_SWEEP_DETAILS").is_some() {
        for (why, (word, count)) in &total.refused {
            println!("refused {word:08x} and {} more: {why}", count - 1);
        }
        for (word, why) in failures.iter().flatten() {
            println!("differs {word}: {why}");
        }
    }

    report(failures);
    assert!(total.words > 1_000_000, "{} words translate", total.words);
    assert!(total.completed * 2 > total.executions);
}

/// The instructions of `families.txt`, each with its place in the code.
fn families(environment: &Environment) -> Vec<(&'static str, Result<Micro, LiftError>)> {
    let translated = FAMILIES.lines().enumerate().map(|(i, line)| {
        let (word, text) = line.split_once(' ').expect("a word and its text");
        let word = u32::from_str_radix(word, 16).expect("hexadecimal");
        let micro = translate(environment, CODE + 4 * i as u64, &word.to_le_bytes());

        (text, micro)
    });

    translated.collect()
}

#[test]
fn the_listed_families_translate_and_agree() {
    let environments = environments();
    let failures = for_every(&[0, 1], |n: usize| failing_families(&environments[n]));

    report(failures);
}

/// The instructions of the list that do not translate or not agree, each with
/// the reason.
fn failing_families(environment: &Environment) -> BTreeMap<String, String> {
    let mut rng = Rng(3);
    let mut failures = BTreeMap::new();
    let mut all = Vec::new();

    for (text, micro) in families(environment) {
        match micro {
            Ok(micro) => all.push((text, micro)),
            Err(error) => {
                failures.insert(text.to_owned(), error.to_string());
            }
        }
    }

    let code: Vec<Micro> = all.iter().map(|(_, micro)| micro.clone()).collect();
    let Pair {
        mut exec,
        mut machine,
    } = pair(&code, environment, &mut rng);
    let mut session = exec.start();

    for (text, micro) in &all {
        let mut completed = 0;

        for _ in 0..500 {
            let state = rng.aarch64_state(micro, environment);

            match compare(micro, &mut session, &mut machine, &state) {
                Ok(done) => completed += usize::from(done),
                Err(why) => {
                    failures.insert((*text).to_owned(), why);
                    break;
                }
            }
        }

        if completed < 50 && !failures.contains_key(*text) {
            let why = format!("it completes only {completed} times");
            failures.insert((*text).to_owned(), why);
        }
    }

    failures
}

/// FJCVTZS says with Z whether a number is an integer. A tiny number is none,
/// also if it counts as zero, and random states hardly ever have one.
#[test]
fn a_tiny_number_is_no_integer_for_javascript() {
    const FJCVTZS_W0_D1: u32 = 0x1e7e_0020;
    let environment = Environment::default();
    let micro = translate(&environment, CODE, &FJCVTZS_W0_D1.to_le_bytes()).unwrap();
    let Pair {
        mut exec,
        mut machine,
    } = pair(std::slice::from_ref(&micro), &environment, &mut Rng(1));
    let mut session = exec.start();

    for (number, is_integer) in [(0, 1), (1, 0), (1 << 63, 0), (1 << 63 | 1, 0)] {
        for mode in [0, Mode::FLUSH] {
            let mut state = Cpu::new(Family::Aarch64);
            state.pc = CODE;
            state.set(Reg::v(1, 0), number);
            state.set(Reg::FPCR, u64::from(mode) << Mode::LOWEST_BIT);

            let completed = compare(&micro, &mut session, &mut machine, &state);
            assert_eq!(completed, Ok(true), "{number:#x} in mode {mode}");
            assert_eq!(machine.cpu.flag(Flag::Z), is_integer, "{number:#x}");
        }
    }
}

#[test]
fn terms_predict_other_states() {
    let environments = environments();
    let results = for_every(&units(&environments), |(top, environment)| {
        let mut rng = seeded(top);
        let all = translations((top, environment), &mut rng, &mut Refused::new());
        let Pair {
            mut exec,
            mut machine,
        } = pair(&all, environment, &mut rng);
        let mut session = exec.start();
        let mut failures = BTreeMap::new();
        let mut seen = Seen::default();

        for micro in all.iter().step_by(11) {
            let first = rng.aarch64_state(micro, environment);
            let mut second = rng.aarch64_state(micro, environment);

            // A term of floating point is about one way of rounding.
            if rng.below(8) != 0 {
                second.set(Reg::FPCR, first.reg(Reg::FPCR));
            }

            let states = [&first, &second];
            let result = compare_terms(micro, &mut session, &mut machine, states, &mut seen);

            if let Err(why) = result {
                let word = word_of(micro);
                failures.entry(describe(word)).or_insert((word, why));
            }
        }

        let named = failures
            .into_values()
            .map(|(word, why)| (format!("{word:08x}"), why));

        (named.collect(), seen)
    });

    let mut total = Seen::default();
    let mut failures = Vec::new();

    for (found, seen) in results {
        failures.push(found);
        total.add(&seen);
    }

    println!(
        "{} terms audited, {} predicted another state, {} states on another path",
        total.audited, total.transferred, total.elsewhere
    );
    report(failures);
    assert!(total.transferred > 160_000);
}

/// True if the upper byte of an address, which is ignored, becomes copies of
/// the bit below. No program has an address with that bit, so this is the same
/// as zeros.
fn copies_bit_55(micro: &Micro) -> bool {
    let is_copy = |op: &Uop| matches!(op, Uop::Sext { from: 56, .. });

    micro.ops.iter().any(is_copy)
}

/// The comparison is only worth something if it fails for a wrong translation.
#[test]
fn planted_mistakes_are_found() {
    let environments = environments();
    let results = for_every(&units(&environments), |(top, environment)| {
        let mut rng = seeded(top);
        let all = translations((top, environment), &mut rng, &mut Refused::new());
        let mut survivors = Vec::new();
        let mut planted = 0;

        for micro in all.iter().step_by(401) {
            let Some((broken, what)) = break_it(micro, &mut rng) else {
                continue;
            };

            if copies_bit_55(&broken) && !copies_bit_55(micro) {
                continue;
            }

            // Memory is no longer the same on both sides after a mistake.
            let Pair {
                mut exec,
                mut machine,
            } = pair(std::slice::from_ref(micro), environment, &mut rng);
            let mut session = exec.start();
            let mut completed = 0;
            let found = (0..200).any(|_| {
                let state = rng.aarch64_state(micro, environment);

                match compare(&broken, &mut session, &mut machine, &state) {
                    Err(_) => return true,
                    Ok(done) => completed += usize::from(done),
                }

                false
            });

            if found {
                planted += 1;
            } else if completed >= 20 {
                planted += 1;
                survivors.push(format!("{:08x}: {what}", word_of(micro)));
            }
        }

        (planted, survivors)
    });

    let planted: usize = results.iter().map(|r| r.0).sum();
    let survivors: Vec<_> = results.iter().flat_map(|r| &r.1).collect();
    println!("{planted} mistakes, {} not found", survivors.len());

    for survivor in &survivors {
        println!("{survivor}");
    }

    // As for x86, those that remain change nothing or need a rare coincidence.
    assert!(planted > 2_000);
    assert!(survivors.len() * 100 < planted * 5);
}
