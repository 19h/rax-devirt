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
use crate::exec::{ExecError, Executor, Session};
use crate::lift::tests::{Rng, Seen, break_it, compare_terms, for_every, report};
use crate::machine::{Machine, Stop};
use crate::mem::{Image, PAGE, Prot};
use crate::micro::Family;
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
const FPCR_BITS: u64 = 0x07c8_0007;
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

    /// A state in which to execute `micro`.
    fn aarch64_state(&mut self, micro: &Micro) -> Cpu {
        let word = word_of(micro);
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
            cpu.set(Reg::v(n, 0), self.elements());
            cpu.set(Reg::v(n, 1), self.elements());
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
        cpu.set(Reg::FPCR, self.next() & FPCR_BITS);
        cpu.set(Reg::FPSR, self.next() & FPSR_BITS);
        cpu.set_nzcv(self.next());

        cpu
    }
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
fn translations(top: u32, rng: &mut Rng, refused: &mut Refused) -> Vec<Micro> {
    let mut out: Vec<Micro> = Vec::new();

    for word in words(top, rng) {
        let at = CODE + 4 * out.len() as u64;
        let word = aim(word, at, rng);

        match translate(at, &word.to_le_bytes()) {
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
fn pair(all: &[Micro], rng: &mut Rng) -> Pair {
    let mut image = Image::for_isa(Isa::Aarch64);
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

fn all_tops() -> Vec<u32> {
    (0..TOPS).collect()
}

/// Bits that name the operation. Failures of the same one are shown once.
fn describe(word: u32) -> String {
    format!("{:#05x}/{:#04x}", word >> 21, word >> 10 & 63)
}

#[test]
fn every_translation_agrees_with_rax() {
    let states = 3;
    let results = for_every(&all_tops(), |top| {
        let mut rng = seeded(top);
        let mut tally = Tally::default();
        let mut failures = BTreeMap::new();
        let all = translations(top, &mut rng, &mut tally.refused);
        let Pair {
            mut exec,
            mut machine,
        } = pair(&all, &mut rng);
        let mut session = exec.start();
        tally.words = all.len();

        for micro in &all {
            for _ in 0..states {
                let state = rng.aarch64_state(micro);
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
    assert!(total.words > 500_000, "{} words translate", total.words);
    assert!(total.completed * 2 > total.executions);
}

/// The instructions of `families.txt`, each with its place in the code.
fn families() -> Vec<(&'static str, Result<Micro, LiftError>)> {
    let translated = FAMILIES.lines().enumerate().map(|(i, line)| {
        let (word, text) = line.split_once(' ').expect("a word and its text");
        let word = u32::from_str_radix(word, 16).expect("hexadecimal");
        let micro = translate(CODE + 4 * i as u64, &word.to_le_bytes());

        (text, micro)
    });

    translated.collect()
}

#[test]
fn the_listed_families_translate_and_agree() {
    let mut rng = Rng(3);
    let mut failures = BTreeMap::new();
    let mut all = Vec::new();

    for (text, micro) in families() {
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
    } = pair(&code, &mut rng);
    let mut session = exec.start();

    for (text, micro) in &all {
        let mut completed = 0;

        for _ in 0..500 {
            let state = rng.aarch64_state(micro);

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

    report(vec![failures]);
}

#[test]
fn terms_predict_other_states() {
    let results = for_every(&all_tops(), |top| {
        let mut rng = seeded(top);
        let all = translations(top, &mut rng, &mut Refused::new());
        let Pair {
            mut exec,
            mut machine,
        } = pair(&all, &mut rng);
        let mut session = exec.start();
        let mut failures = BTreeMap::new();
        let mut seen = Seen::default();

        for micro in all.iter().step_by(11) {
            let states = [rng.aarch64_state(micro), rng.aarch64_state(micro)];
            let states = [&states[0], &states[1]];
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
    assert!(total.transferred > 80_000);
}

/// The comparison is only worth something if it fails for a wrong translation.
#[test]
fn planted_mistakes_are_found() {
    let results = for_every(&all_tops(), |top| {
        let mut rng = seeded(top);
        let all = translations(top, &mut rng, &mut Refused::new());
        let mut survivors = Vec::new();
        let mut planted = 0;

        for micro in all.iter().step_by(401) {
            let Some((broken, what)) = break_it(micro, &mut rng) else {
                continue;
            };
            // Memory is no longer the same on both sides after a mistake.
            let Pair {
                mut exec,
                mut machine,
            } = pair(std::slice::from_ref(micro), &mut rng);
            let mut session = exec.start();
            let mut completed = 0;
            let found = (0..200).any(|_| {
                let state = rng.aarch64_state(micro);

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
    assert!(planted > 1_000);
    assert!(survivors.len() * 100 < planted * 5);
}
