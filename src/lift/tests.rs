//! Every encoding that translates is executed by RAX and by the translation.
//!
//! The encodings are not chosen by hand. The sweep goes through all opcodes of
//! four opcode maps with many prefixes, operands and immediates, and whatever
//! [`translate`] accepts has to agree with RAX, including the cases in which
//! the instruction faults.
//!
//! What RAX's lifter and interpreter both get wrong cannot show here. The test
//! in `tests/native.rs` compares translations with the processor instead.
//!
//! RAX cannot tell which results are undefined, because it always produces
//! some value and the machine copies that value. So [`undefined`] states it a
//! second time, from the flag tables of the architecture manual and from the
//! instruction bytes alone.

use super::*;
use crate::cpu::Cpu;
use crate::exec::{ExecError, Executor};
use crate::float::{FloatOp, Format};
use crate::machine::{Machine, Stop, Why};
use crate::mem::{Image, Prot};
use crate::polynomial::PolynomialOp;
use crate::term::{LeafKind, TermId};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

const CODE: u64 = 0x40_0000;
/// Below 2 GiB, so that every kind of displacement reaches it.
const DATA: u64 = 0x1000_0000;
/// Data that is only reached if 32-bit addresses are zero-extended.
const HIGH_DATA: u64 = 0xf000_0000;
const DATA_LEN: u64 = 0x1_0000;
const SLOT: u64 = 16;

pub(crate) struct Rng(pub u64);

impl Rng {
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    /// Mostly a value at which something overflows, changes sign or is zero.
    pub(super) fn word(&mut self) -> u64 {
        match self.below(8) {
            0..=4 => {
                let edge = 1u64 << [0, 7, 8, 15, 16, 31, 32, 63][self.below(8) as usize];
                let near = edge.wrapping_add(self.below(3)).wrapping_sub(1);
                if self.below(3) == 0 { !near } else { near }
            }
            5 => self.next() >> self.below(64),
            _ => self.next(),
        }
    }

    fn pointer(&mut self) -> u64 {
        let around = match self.below(8) {
            // Next to a page boundary, and next to the end of the data.
            0 => 0x1000 * (1 + self.below(14)),
            1 => DATA_LEN - 0x90,
            _ => 0x100 + self.below(DATA_LEN - 0x400),
        };
        let data = if self.below(4) == 0 { HIGH_DATA } else { DATA };
        data + around + self.below(17) - 8
    }

    /// A state in which to execute `micro`.
    fn state(&mut self, micro: &Micro) -> Cpu {
        let mut cpu = Cpu {
            pc: micro.pc,
            ..Cpu::default()
        };
        // The immediate, if there is one. Sums and differences with it should
        // hit 0 and overflow.
        let code = micro.code();
        let byte = code[code.len() - 1] as i8 as u64;
        let word = match code.last_chunk::<4>() {
            Some(&last) => i32::from_le_bytes(last) as u64,
            None => byte,
        };
        for lane in &mut cpu.lanes[..48] {
            *lane = match self.below(16) {
                0 => byte.wrapping_add(self.below(3)).wrapping_sub(1),
                1 => word.wrapping_add(self.below(3)).wrapping_sub(1),
                2 => self.below(3).wrapping_sub(byte).wrapping_sub(1),
                3 => self.below(3).wrapping_sub(word).wrapping_sub(1),
                4 | 5 => self.pointer(),
                _ => self.word(),
            };
        }
        // RBX, RBP, RSI, R11, R13 and R14 are the bases of memory operands.
        for n in [3, 5, 6, 11, 13, 14] {
            if self.below(4) != 0 {
                cpu.lanes[n] = self.pointer();
            }
        }
        if self.below(16) != 0 {
            cpu.set(Reg::RSP, self.pointer());
        }
        // RCX is a shift count, and an index with R9.
        if self.below(4) != 0 {
            // Often with something above the low byte.
            let high = (self.next() << 8) * self.below(2);
            cpu.set(Reg::RCX, high | self.below(70));
        }
        cpu.set(Reg::gpr(9), self.below(16));
        cpu.set(Reg::FS_BASE, self.below(64));
        cpu.set(Reg::GS_BASE, self.below(64));
        // Besides the tracked flags: IF, NT, AC and ID.
        cpu.set_rflags(self.next() & (Flag::RFLAGS_MASK | 0x24_4200));
        cpu
    }
}

const PREFIXES: [&[u8]; 28] = [
    &[0x64, 0x3e],
    &[0x3e, 0x64],
    &[0x2e, 0x65, 0x48],
    &[0x67, 0x65],
    &[0x67, 0x64, 0x4d],
    &[0x67, 0x66],
    &[0xf3, 0x41],
    &[0xf2, 0x66],
    &[],
    &[0x66],
    &[0x48],
    &[0x40],
    &[0x41],
    &[0x44],
    &[0x47],
    &[0x4f],
    &[0x66, 0x48],
    &[0x66, 0x45],
    &[0xf2],
    &[0xf3],
    &[0xf2, 0x48],
    &[0xf3, 0x48],
    &[0xf0],
    &[0x67],
    &[0x67, 0x48],
    &[0x64],
    &[0x65, 0x48],
    &[0x48, 0x66],
];

/// Immediates and what is left of a displacement after an opcode without ModRM.
const TAILS: [[u8; 8]; 16] = [
    [0; 8],
    [1, 0, 0, 0, 0, 0, 0, 0],
    [2, 1, 0, 0, 0, 0, 0, 0x80],
    [7, 0, 0, 0, 1, 0, 0, 0],
    [8, 0x80, 0, 0, 0, 0, 0, 0],
    [9, 0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 0x70],
    [15, 0, 0, 0x80, 0, 0, 0, 0],
    [16, 0xff, 0xff, 0x7f, 0xff, 0xff, 0xff, 0x7f],
    [17, 0, 0, 0, 0, 0, 0, 0],
    [18, 0xff, 0, 0, 0, 0, 0, 0],
    [31, 0, 1, 0, 0, 0, 0, 0],
    [32, 0, 0, 0, 0, 0, 0, 0],
    [33, 0, 0, 0, 0, 0, 0, 0],
    [63, 0, 0, 0, 0, 0, 0, 0],
    [0x80, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff],
    [0xff; 8],
];

/// ModRM, SIB and displacement for each kind of operand. The register field is
/// filled in later. `at` is the address of the instruction.
fn operands(at: u64) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = (0..8).map(|rm| vec![0xc0 | rm]).collect();
    // [rsi], [rbp - 16], [rbx + 0x44]
    out.push(vec![0x06]);
    out.push(vec![0x45, 0xf0]);
    out.push(vec![0x83, 0x44, 0, 0, 0]);
    // [rsp], [rbx + rcx * 2 + 8], [rcx * 8 + data]
    out.push(vec![0x04, 0x24]);
    out.push(vec![0x44, 0x4b, 0x08]);
    let data = (DATA as u32 + 0x900).to_le_bytes();
    out.push([&[0x04, 0xcd][..], &data].concat());
    // [rip + somewhere in the data]
    let reach = (DATA + 0x800 - at) as u32;
    out.push([&[0x05][..], &reach.to_le_bytes()].concat());
    // As the operand of MOV with an absolute address of 32 or 64 bits.
    out.push((DATA + 0x900).to_le_bytes().to_vec());
    out.push((HIGH_DATA + 0x900).to_le_bytes().to_vec());
    out
}

/// Every opcode of the one-byte map and of the maps 0F, 0F 38 and 0F 3A.
fn opcodes() -> Vec<Vec<u8>> {
    let one = (0..=255u8).filter(|&b| !is_prefix(b) && b >> 4 != 4 && b != 0x0f);
    let two = (0..=255u8).filter(|b| !matches!(b, 0x38 | 0x3a));
    one.map(|b| vec![b])
        .chain(two.map(|b| vec![0x0f, b]))
        .chain((0..=255u8).map(|b| vec![0x0f, 0x38, b]))
        .chain((0..=255u8).map(|b| vec![0x0f, 0x3a, b]))
        .collect()
}

/// All translations that one prefix leads to, each at its own address.
fn translations(prefix: &[u8], refused: &mut BTreeMap<String, String>) -> Vec<Micro> {
    let mut out: Vec<Micro> = Vec::new();
    let mut seen = HashSet::new();
    for opcode in opcodes() {
        for reg in 0..8 {
            let at = CODE + SLOT * out.len() as u64;
            for operand in operands(at) {
                for (i, tail) in TAILS.iter().enumerate() {
                    let at = CODE + SLOT * out.len() as u64;
                    let mut code = [prefix, &opcode, &operand].concat();
                    code[prefix.len() + opcode.len()] |= reg << 3;
                    let fixed = code.len();
                    code.extend(tail);
                    code.resize(15, 0);
                    match translate(at, &code) {
                        Ok(micro) => {
                            let last = micro.len as usize <= fixed;
                            if seen.insert(micro.code().to_vec()) {
                                out.push(micro);
                            }
                            if last {
                                break;
                            }
                        }
                        Err(e) => {
                            let key = format!("{prefix:02x?} {opcode:02x?} /{reg}");
                            refused.entry(key).or_insert_with(|| e.to_string());
                            // An immediate can be what is not supported.
                            if i == 0 && !matches!(opcode[..], [0x0f, 0xa4 | 0xac]) {
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

/// What an instruction leaves undefined: a mask of RFLAGS, and whether its
/// destination register is undefined.
///
/// `source` is the operand of a bit scan.
fn undefined(code: &[u8], before: &Cpu, source: u64) -> (u64, bool) {
    const CF: u64 = 1;
    const PF: u64 = 4;
    const AF: u64 = 16;
    const ZF: u64 = 64;
    const SF: u64 = 128;
    const OF: u64 = 2048;
    let n = code.iter().take_while(|&&b| is_prefix(b)).count();
    let (word, mut rest) = (code[..n].contains(&0x66), &code[n..]);
    let mut wide = false;
    if rest[0] >> 4 == 4 {
        wide = rest[0] & 8 != 0;
        rest = &rest[1..];
    }
    let width = if wide {
        64
    } else if word {
        16
    } else {
        32
    };
    let limit = if wide { 63 } else { 31 };
    let cl = before.reg(Reg::RCX) & limit;
    let imm = code[code.len() - 1] as u64 & limit;
    let shift = |op: u8, bytes: bool, count: u64| {
        // REX.W does not widen the count of a byte shift. The manual can be
        // read otherwise; an Intel Core i9-13900KF settles it.
        let count = if bytes { count & 31 } else { count };
        let width = if bytes { 8 } else { width };
        let of = if count == 1 { 0 } else { OF };
        match op {
            _ if count == 0 => 0,
            0..=3 => of,
            7 => of | AF,
            _ if count >= width => of | AF | CF,
            _ => of | AF,
        }
    };
    let ext = |i: usize| rest.get(i).map_or(0, |m| m >> 3 & 7);
    match *rest {
        // OR, AND and XOR in all their forms, and TEST.
        [op @ 0x00..=0x3f, ..] if op & 7 < 6 && matches!(op >> 3, 1 | 4 | 6) => (AF, false),
        [0x80 | 0x81 | 0x83, ..] if matches!(ext(1), 1 | 4 | 6) => (AF, false),
        [0x84 | 0x85 | 0xa8 | 0xa9, ..] => (AF, false),
        [0xf6 | 0xf7, ..] => match ext(1) {
            0 | 1 => (AF, false),
            4 | 5 => (SF | ZF | AF | PF, false),
            6 | 7 => (CF | PF | AF | ZF | SF | OF, false),
            _ => (0, false),
        },
        [0x69 | 0x6b, ..] | [0x0f, 0xaf, ..] => (SF | ZF | AF | PF, false),
        [op @ (0xc0 | 0xc1), ..] => (shift(ext(1), op & 1 == 0, imm), false),
        [op @ (0xd0 | 0xd1), ..] => (shift(ext(1), op & 1 == 0, 1), false),
        [op @ (0xd2 | 0xd3), ..] => (shift(ext(1), op & 1 == 0, cl), false),
        [0x0f, op @ (0xa4 | 0xa5 | 0xac | 0xad), ..] => {
            let count = if op & 1 == 0 { imm } else { cl };
            match count {
                0 => (0, false),
                1 => (AF, false),
                _ if count > width => (CF | PF | AF | ZF | SF | OF, true),
                _ => (AF | OF, false),
            }
        }
        [0x0f, 0xa3 | 0xab | 0xb3 | 0xbb, ..] => (OF | SF | AF | PF, false),
        [0x0f, 0xba, ..] => (OF | SF | AF | PF, false),
        [0x0f, 0xbc | 0xbd, ..] => (CF | OF | SF | AF | PF, source == 0),
        [0x0f, 0xc8..=0xcf] => (0, width == 16),
        _ => (0, false),
    }
}

struct Pair {
    exec: Executor,
    machine: Machine,
}

/// Both sides, with all translations of one prefix or a single one in memory.
fn pair(all: &[Micro], rng: &mut Rng) -> Pair {
    let mut image = Image::new();
    let first = all.first().map_or(CODE, |micro| micro.pc);
    image.map_zero(first, SLOT * all.len() as u64 + 32, Prot::CODE);
    for data in [DATA, HIGH_DATA] {
        image.map_zero(data, DATA_LEN, Prot::DATA);
        for at in (data..data + DATA_LEN).step_by(8) {
            image.write(at, &rng.word().to_le_bytes()).unwrap();
        }
    }
    for micro in all {
        // What follows is not 0 because of the defect that
        // `the_comparison_finds_defects_of_rax` shows.
        image.write(micro.pc, &[0x90; SLOT as usize]).unwrap();
        image.write(micro.pc, micro.code()).unwrap();
    }
    let image = Arc::new(image);
    Pair {
        exec: Executor::new(&image, &Cpu::default()).unwrap(),
        machine: Machine::new(image, Cpu::default()),
    }
}

/// How often something happened during a sweep.
#[derive(Default, Debug)]
struct Tally {
    encodings: usize,
    executions: usize,
    faults: usize,
    undefined: usize,
    opcodes: BTreeSet<Vec<u8>>,
}

impl Tally {
    fn add(&mut self, other: Tally) {
        self.encodings += other.encodings;
        self.executions += other.executions;
        self.faults += other.faults;
        self.undefined += other.undefined;
        self.opcodes.extend(other.opcodes);
    }
}

fn opcode_of(micro: &Micro) -> Vec<u8> {
    let head = Head::parse(micro.code(), Isa::X86_64);
    let n = match *head.opcode {
        [0x0f, 0x38 | 0x3a, ..] => 3,
        [0x0f, ..] => 2,
        _ => 1,
    };
    head.opcode[..n].to_vec()
}

/// The register or memory operand of a bit scan, zero-extended.
fn bit_scan_source(micro: &Micro, before: &Cpu, machine: &Machine) -> u64 {
    if let Some(load) = machine.accesses.first() {
        return load.value;
    }
    let head = Head::parse(micro.code(), Isa::X86_64);
    let rm = head.opcode.get(2).map_or(0, |m| m & 7) + 8 * (head.rex & 1);
    let w = match (head.rex & 8 != 0, head.operand16) {
        (true, _) => 64,
        (false, true) => 16,
        (false, false) => 32,
    };
    before.reg(Reg::gpr(rm)) & mask(w)
}

/// RAX computes the address of a bit string with an overflow if the bit offset
/// is within 63 of the smallest number. Its checked build panics.
fn overflows_in_rax(micro: &Micro, state: &Cpu) -> bool {
    let head = Head::parse(micro.code(), Isa::X86_64);
    match *head.opcode {
        [0x0f, 0xa3 | 0xab | 0xb3 | 0xbb, m, ..] if m >> 6 != 3 && head.rex & 8 != 0 => {
            let index = Reg::gpr((m >> 3 & 7) + 8 * (head.rex >> 2 & 1));
            (state.reg(index) as i64) < i64::MIN + 63
        }
        _ => false,
    }
}

/// One execution on numbers. `Ok(None)` means that both sides fault.
fn compare(
    micro: &Micro,
    session: &mut crate::exec::Session,
    machine: &mut Machine,
    state: &Cpu,
) -> Result<Option<(u64, bool)>, String> {
    session.set_state(state);
    // Some bits of RFLAGS cannot be set.
    let before = session.state();
    machine.set_cpu(&before);
    let faulted = match session.step() {
        Ok(_) => None,
        Err(ExecError::Stopped { why, .. }) => Some(why),
        Err(other) => return Err(format!("{other} in state {before:?}")),
    };
    let after = session.state();
    match (machine.execute(micro, &after), faulted) {
        (Err(_), Some(_)) => return Ok(None),
        // RAX does not look at either of these.
        (Err(Stop::Fault(Fault::NonCanonical)), None)
            if (after.pc as i64) << 16 >> 16 != after.pc as i64 =>
        {
            return Ok(None);
        }
        (Err(Stop::Fault(Fault::AlignmentCheck)), None) if after.rflags() >> 18 & 1 == 1 => {
            return Ok(None);
        }
        (Err(Stop::Fault(Fault::SingleStep)), None) if after.rflags() >> 8 & 1 == 1 => {
            return Ok(None);
        }
        (Err(stop), None) => return Err(format!("only the translation stops: {stop}")),
        (Ok(()), Some(why)) => return Err(format!("only RAX stops: {why}")),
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
    let source = bit_scan_source(micro, &before, machine);
    let (flags, reg) = undefined(micro.code(), &before, source);
    let mut have = 0;
    for flag in Flag::ALL {
        if !machine.flag_is_number(flag) {
            have |= 1 << flag.bit();
        }
    }
    if have != flags {
        return Err(format!(
            "flags {flags:#x} are undefined, in the translation {have:#x}"
        ));
    }
    let external = micro
        .ops
        .iter()
        .any(|op| matches!(op, Uop::External { .. }));
    let have = (0..16).any(|n| machine.reg_term(Reg::gpr(n)).is_some());
    if have != (reg || external) {
        return Err(format!(
            "undefined destination: {reg}, in the translation {have}"
        ));
    }
    Ok(Some((flags, reg)))
}

/// Run `work` for every prefix on a few threads and collect what it returns.
fn for_every_prefix<T: Send>(work: impl Fn(&'static [u8]) -> T + Sync) -> Vec<T> {
    for_every(&PREFIXES, work)
}

/// Run `work` for every item on a few threads and collect what it returns.
pub(super) fn for_every<I: Copy + Sync, T: Send>(
    items: &[I],
    work: impl Fn(I) -> T + Sync,
) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let run = || {
        let mut out = Vec::new();
        while let Some(&item) = items.get(next.fetch_add(1, Ordering::Relaxed)) {
            out.push(work(item));
        }
        out
    };
    std::thread::scope(|s| {
        let threads: Vec<_> = (0..8).map(|_| s.spawn(run)).collect();
        threads
            .into_iter()
            .flat_map(|t| t.join().unwrap())
            .collect()
    })
}

fn seeded(prefix: &[u8]) -> Rng {
    Rng(prefix.iter().fold(1, |h, &b| h * 257 + b as u64))
}

pub(super) fn report(failures: Vec<BTreeMap<String, String>>) {
    let all: Vec<_> = failures.into_iter().flatten().collect();
    for (what, why) in all.iter().take(60) {
        eprintln!("{what}: {why}");
    }
    assert!(all.is_empty(), "{} kinds of instructions differ", all.len());
}

fn describe(micro: &Micro) -> String {
    let head = Head::parse(micro.code(), Isa::X86_64);
    let ext = head.opcode.get(1).map_or(0, |m| m >> 3 & 7);
    format!("{:02x?} /{ext} w{}", opcode_of(micro), head.rex >> 3 & 1)
}

#[test]
fn every_translation_agrees_with_rax() {
    let states = 24;
    let results = for_every_prefix(|prefix| {
        let mut refused = BTreeMap::new();
        let all = translations(prefix, &mut refused);
        let mut rng = seeded(prefix);
        let Pair {
            mut exec,
            mut machine,
        } = pair(&all, &mut rng);
        let mut failures = BTreeMap::new();
        let mut tally = Tally {
            encodings: all.len(),
            ..Tally::default()
        };
        let mut session = exec.start();
        for micro in &all {
            tally.opcodes.insert(opcode_of(micro));
            for _ in 0..states {
                let state = rng.state(micro);
                if overflows_in_rax(micro, &state) {
                    continue;
                }
                tally.executions += 1;
                match compare(micro, &mut session, &mut machine, &state) {
                    Ok(None) => tally.faults += 1,
                    Ok(Some((flags, reg))) => {
                        tally.undefined += (flags != 0 || reg) as usize;
                    }
                    Err(why) => {
                        let text = format!("{} e.g. {:02x?}", describe(micro), micro.code());
                        failures.entry(describe(micro)).or_insert((text, why));
                        break;
                    }
                }
            }
        }
        let mut failures: BTreeMap<String, String> = failures.into_values().collect();
        // What neither side reported would show in memory.
        for data in [DATA, HIGH_DATA] {
            let mut theirs = vec![0; DATA_LEN as usize];
            session.read(data, &mut theirs).unwrap();
            let ours = machine.mem.read(data, DATA_LEN as usize).unwrap();
            if failures.is_empty() && ours != theirs {
                failures.insert(format!("{prefix:02x?}"), "memory differs".into());
            }
        }
        (failures, tally, refused)
    });
    let mut total = Tally::default();
    let mut failures = Vec::new();
    let mut refused = BTreeMap::new();
    for (f, tally, r) in results {
        failures.push(f);
        total.add(tally);
        refused.extend(r);
    }
    println!(
        "{} encodings, {} executions, {} faults, {} with undefined results",
        total.encodings, total.executions, total.faults, total.undefined
    );
    println!("opcodes: {:02x?}", total.opcodes);
    if std::env::var_os("DEVIRT_SHOW_REFUSED").is_some() {
        for (what, why) in &refused {
            println!("{what}: {why}");
        }
    }
    report(failures);
}

/// What the execution of one instruction on terms showed.
#[derive(Default)]
pub(super) struct Seen {
    /// Terms whose value was compared with a number from the same run.
    pub audited: usize,
    /// Terms that were evaluated for another state and compared with RAX.
    pub transferred: usize,
    /// Other states that violate a recorded constraint.
    pub elsewhere: usize,
}

impl Seen {
    pub fn add(&mut self, other: &Seen) {
        self.audited += other.audited;
        self.transferred += other.transferred;
        self.elsewhere += other.elsewhere;
    }
}

/// Execute an instruction on variables, in one state, and use the terms to
/// predict what RAX does in another state on the same path.
pub(super) fn compare_terms(
    micro: &Micro,
    session: &mut crate::exec::Session,
    machine: &mut Machine,
    states: [&Cpu; 2],
    seen: &mut Seen,
) -> Result<(), String> {
    let [first, second] = states;
    session.set_state(first);
    let before = session.state();
    machine.set_cpu(&before);
    machine.forget_terms();
    let mut inputs = Vec::new();
    for op in &micro.ops {
        let place = match *op {
            Uop::Get { reg, .. } => Place::Reg { reg, lo: 0 },
            Uop::GetFlag { flag, .. } => Place::Flag(flag),
            _ => continue,
        };
        // A translation reads each place once.
        inputs.push(place);
        match place {
            Place::Reg { reg, .. } => {
                let t = machine.input(reg.to_string(), 64, before.reg(reg));
                machine.set_reg_term(reg, Some(t));
            }
            Place::Flag(flag) => {
                let t = machine.input(format!("{flag:?}"), 1, before.flag(flag));
                machine.set_flag_term(flag, Some(t));
            }
        }
    }
    if session.step().is_err() {
        return Ok(());
    }
    let after = session.state();
    match machine.execute(micro, &after) {
        Ok(()) => {}
        // `compare` checks when these happen.
        Err(Stop::Fault(
            Fault::NonCanonical | Fault::PcAlignment | Fault::AlignmentCheck | Fault::SingleStep,
        )) => return Ok(()),
        Err(stop) => return Err(format!("only the translation stops: {stop}")),
    }
    if machine.cpu != after {
        return Err("the numbers depend on the terms".into());
    }
    seen.audited += machine.audit()?;
    if !machine.accesses.is_empty() {
        return Ok(());
    }

    let mut other = before.clone();
    for place in &inputs {
        match *place {
            Place::Reg { reg, .. } => other.set(reg, second.reg(reg)),
            Place::Flag(flag) => other.set_flag(flag, second.flag(flag)),
        }
    }
    session.set_state(&other);
    let other = session.state();
    let faults = session.step().is_err();
    let after = session.state();
    let lookup = |cpu: &Cpu, place: Place, w: u8| match place {
        Place::Flag(flag) => cpu.flag(flag),
        Place::Reg { reg, lo } => word::extract(cpu.reg(reg), lo, w),
    };
    let mut terms: Vec<Option<TermId>> = Vec::new();
    terms.extend((0..Reg::COUNT as u16).map(|n| machine.reg_term(Reg(n))));
    for flag in Flag::ALL {
        let t = machine.flag_term(flag);
        terms.push(t);
    }
    let values: Vec<u64> = machine
        .graph
        .leaves()
        .iter()
        .map(|leaf| match leaf.kind {
            LeafKind::Input(n) => lookup(&other, inputs[n as usize], leaf.w),
            LeafKind::Undefined { place, .. } => lookup(&after, place, leaf.w),
            LeafKind::External { what, .. } => after.reg(what.register()) & mask(leaf.w),
            LeafKind::Fresh(_) => unreachable!("only analyses make these"),
        })
        .collect();
    let eval = |t: TermId| {
        machine
            .graph
            .eval(&[t], &values)
            .map(|v| v[0])
            .map_err(|e| e.to_string())
    };
    let mut same_path = true;
    for c in machine.constraints() {
        if eval(c.term)? != c.value {
            same_path = false;
            let expected = match c.why {
                Why::Fault(_) => faults,
                Why::Branch | Why::Target => after.pc != machine.cpu.pc || is_empty_branch(micro),
                Why::Operand => true,
                Why::LoadAddress | Why::StoreAddress => false,
            };
            if !expected {
                return Err(format!("{c:?} has no effect in {other:?}"));
            }
        }
    }
    if !same_path {
        seen.elsewhere += 1;
        return Ok(());
    }
    if faults {
        return Err(format!("no constraint excludes the fault in {other:?}"));
    }
    if after.pc != machine.cpu.pc {
        return Err(format!("no constraint excludes {:#x}", after.pc));
    }
    for (n, term) in terms.iter().enumerate() {
        let (name, number, expected) = match n.checked_sub(Reg::COUNT) {
            None => {
                let reg = Reg(n as u16);
                (reg.to_string(), machine.cpu.reg(reg), after.reg(reg))
            }
            Some(i) => {
                let flag = Flag::ALL[i];
                let (number, expected) = (machine.cpu.flag(flag), after.flag(flag));
                (format!("{flag:?}"), number, expected)
            }
        };
        let got = match *term {
            Some(t) => eval(t)?,
            None => number,
        };
        seen.transferred += term.is_some() as usize;
        if got != expected {
            return Err(format!(
                "{name} is {expected:#x} in {other:?}, but the term says {got:#x}"
            ));
        }
    }
    Ok(())
}

/// A conditional branch to the next instruction.
fn is_empty_branch(micro: &Micro) -> bool {
    matches!(micro.flow, Flow::Branch { taken, .. } if taken == micro.next_pc())
}

#[test]
fn terms_predict_other_states() {
    let results = for_every_prefix(|prefix| {
        let all = translations(prefix, &mut BTreeMap::new());
        let mut rng = seeded(prefix);
        let Pair {
            mut exec,
            mut machine,
        } = pair(&all, &mut rng);
        let mut session = exec.start();
        let mut failures = BTreeMap::new();
        let mut seen = Seen::default();
        for micro in &all {
            let states = [rng.state(micro), rng.state(micro)];
            if states.iter().any(|s| overflows_in_rax(micro, s)) {
                continue;
            }
            let states = [&states[0], &states[1]];
            if let Err(why) = compare_terms(micro, &mut session, &mut machine, states, &mut seen) {
                let text = format!("{} e.g. {:02x?}", describe(micro), micro.code());
                failures.entry(describe(micro)).or_insert((text, why));
            }
        }
        let failures: BTreeMap<String, String> = failures.into_values().collect();
        (failures, seen)
    });
    let mut total = Seen::default();
    let mut failures = Vec::new();
    for (f, seen) in results {
        failures.push(f);
        total.add(&seen);
    }
    println!(
        "{} terms audited, {} predicted another state, {} states on another path",
        total.audited, total.transferred, total.elsewhere
    );
    report(failures);
}

/// Another operation on the same number of words, all of the same widths.
fn similar_operation(op: FloatOp, format: Format, rng: &mut Rng) -> Option<FloatOp> {
    let widths = |op: FloatOp| (op.operand_widths(format), op.result_width(format));
    let all: Vec<FloatOp> = FloatOp::ALL
        .into_iter()
        .filter(|&other| other != op && widths(other) == widths(op))
        .collect();

    if all.is_empty() {
        return None;
    }

    Some(all[rng.below(all.len() as u64) as usize])
}

/// Make one mistake in a translation. Returns `None` if the result would not
/// pass [`Micro::check`] or is the same program.
pub(crate) fn break_it(micro: &Micro, rng: &mut Rng) -> Option<(Micro, String)> {
    use BinOp::*;
    let mut ops = micro.ops.to_vec();
    let mut broken = micro.clone();
    let at = rng.below(ops.len() as u64 + 1) as usize;
    let mut drop = false;
    let mut insert = None;
    let is_undefined = |t: Tmp| {
        let mut all = micro.ops.iter();
        all.any(|op| matches!(op, Uop::Undef { dst, .. } if *dst == t))
    };
    match ops.get_mut(at) {
        None => match &mut broken.flow {
            Flow::Next => {
                broken.flow = Flow::Jump {
                    target: micro.next_pc() + 1,
                };
            }
            Flow::Jump { target } => *target ^= 1,
            Flow::Branch { taken, .. } => *taken ^= 1,
            Flow::Indirect { .. } => return None,
        },
        Some(op) => match op {
            Uop::Const { w, value, .. } => *value ^= 1 << rng.below(*w as u64),
            Uop::Get { reg, .. } if reg.is_gpr() => reg.0 ^= 1 << rng.below(4),
            Uop::Set { reg, .. } if reg.is_gpr() && rng.below(2) == 0 => {
                reg.0 ^= 1 << rng.below(4);
            }
            Uop::GetFlag { flag, .. } => *flag = Flag::ALL[rng.below(7) as usize],
            Uop::Bin { op, a, b, .. } => {
                let all: &[BinOp] = match op {
                    Eq | Ult | Slt => &[Eq, Ult, Slt],
                    _ => &[Add, Sub, Mul, MulHiU, MulHiS, And, Or, Xor, Shl, Lshr, Ashr],
                };
                if rng.below(3) == 0 {
                    if op.commutes() {
                        return None;
                    }
                    std::mem::swap(a, b);
                } else {
                    *op = all[rng.below(all.len() as u64) as usize];
                }
            }
            Uop::Ter {
                op: TerOp::Ite,
                b,
                c,
                ..
            } => std::mem::swap(b, c),
            Uop::Ter { op, .. } => {
                *op = match op {
                    TerOp::DivQU => TerOp::DivQS,
                    TerOp::DivRU => TerOp::DivRS,
                    TerOp::DivQS => TerOp::DivQU,
                    _ => TerOp::DivRU,
                }
            }
            Uop::Extract { from, lo, w, .. } => {
                *lo = rng.below((*from - *w) as u64 + 1) as u8;
            }
            Uop::Zext { dst, a, from, to } => {
                *op = Uop::Sext {
                    dst: *dst,
                    a: *a,
                    from: *from,
                    to: *to,
                };
            }
            Uop::Sext { dst, a, from, to } => {
                *op = Uop::Zext {
                    dst: *dst,
                    a: *a,
                    from: *from,
                    to: *to,
                };
            }
            Uop::Concat {
                hi, hi_w, lo, lo_w, ..
            } if hi_w == lo_w => std::mem::swap(hi, lo),
            Uop::Sign { data, modifier, .. } => std::mem::swap(data, modifier),
            Uop::Float { op, format, .. } | Uop::Raised { op, format, .. } => {
                *op = similar_operation(*op, *format, rng)?;
            }
            Uop::Polynomial { op, .. } => {
                let old = *op;
                let similar = PolynomialOp::ALL.into_iter().filter(|new| {
                    let is_other = *new != old;

                    is_other && new.is_product() == old.is_product()
                });
                let similar: Vec<PolynomialOp> = similar.collect();
                *op = similar[rng.below(similar.len() as u64) as usize];
            }
            Uop::SetFlag { flag, w, a, .. } if rng.below(2) == 0 && !is_undefined(*a) => {
                // Say that the flag is undefined.
                insert = Some(Uop::Undef {
                    dst: micro.tmps,
                    w: 1,
                    place: Place::Flag(*flag),
                });
                *op = Uop::SetFlag {
                    flag: *flag,
                    rule: FlagRule::Bit,
                    w: (*w).min(1),
                    a: micro.tmps,
                    b: 0,
                    c: 0,
                };
                broken.tmps += 1;
            }
            Uop::Set { .. }
            | Uop::SetFlag { .. }
            | Uop::Store { .. }
            | Uop::Load { .. }
            | Uop::Require { .. } => drop = true,
            _ => return None,
        },
    }
    let what = match micro.ops.get(at) {
        Some(old) if drop => format!("without {old:?}"),
        Some(old) => format!("{:?} instead of {old:?}", ops[at]),
        None => format!("{:?} instead of {:?}", broken.flow, micro.flow),
    };
    if drop {
        ops.remove(at);
    }
    if let Some(new) = insert {
        ops.insert(at, new);
    }
    broken.ops = ops.into();
    if broken == *micro || broken.check().is_err() {
        return None;
    }
    Some((broken, what))
}

/// The comparison is only worth something if it fails for a wrong translation.
#[test]
fn planted_mistakes_are_found() {
    let results = for_every_prefix(|prefix| {
        let all = translations(prefix, &mut BTreeMap::new());
        let mut rng = seeded(prefix);
        let mut survivors = Vec::new();
        let mut planted = 0;
        for micro in all.iter().step_by(97) {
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
                let state = rng.state(micro);
                if overflows_in_rax(micro, &state) {
                    return false;
                }
                match compare(&broken, &mut session, &mut machine, &state) {
                    Err(_) => return true,
                    Ok(None) => {}
                    Ok(Some(_)) => completed += 1,
                }
                false
            });
            if found {
                planted += 1;
            } else if completed >= 20 {
                planted += 1;
                survivors.push(format!("{:02x?}: {what}", micro.code()));
            }
            // Otherwise it nearly always faults, as with most fixed addresses.
        }
        (planted, survivors)
    });
    let planted: usize = results.iter().map(|r| r.0).sum();
    let survivors: Vec<_> = results.iter().flat_map(|r| &r.1).collect();
    println!("{planted} mistakes, {} not found", survivors.len());
    for s in &survivors {
        println!("{s}");
    }
    // Those that remain are not mistakes, such as OR for XOR where no bit is
    // set twice, or need a rare coincidence with a fixed operand.
    assert!(planted > 10_000);
    assert!(survivors.len() * 100 < planted * 4);
}

/// The mistakes that RAX's lifter and interpreter share. Each encoding is next
/// to a similar one that is right and has to stay accepted.
#[test]
fn what_rax_gets_wrong_on_both_sides_is_refused() {
    let load = [0x48, 0x8b, 0x04, 0x25, 0x00, 0xf0, 0xff, 0x07];
    let with = |prefixes: &[u8]| [prefixes, &load].concat();
    let refused = |code: &[u8], why: &str| match translate(CODE, code) {
        Err(LiftError::Unsupported(what)) => assert!(what.contains(why), "{code:02x?}: {what}"),
        other => panic!("{code:02x?}: {other:?}"),
    };
    let accepted = |code: &[u8]| {
        let result = translate(CODE, code);
        assert!(result.is_ok(), "{code:02x?}: {result:?}");
    };
    for null in [0x26, 0x2e, 0x36, 0x3e] {
        refused(&with(&[0x65, null]), "FS or GS");
        refused(&with(&[0x64, 0x66, null]), "FS or GS");
        accepted(&with(&[null, 0x65]));
        accepted(&with(&[null]));
    }
    refused(&[0xf3, 0x41, 0x90], "PAUSE");
    refused(&[0xf3, 0x4d, 0x90], "PAUSE");
    accepted(&[0x41, 0x90]);
    for op in [0xa3, 0xab, 0xb3, 0xbb] {
        refused(&[0x67, 0x0f, op, 0x08], "bit string");
        accepted(&[0x67, 0x0f, op, 0xc8]);
        accepted(&[0x0f, op, 0x08]);
    }
    accepted(&[0x67, 0x0f, 0xba, 0x20, 5]);
    refused(&[0xc7, 0xf8, 0x10, 0, 0, 0], "XBEGIN");
    accepted(&[0xc7, 0xc0, 0x10, 0, 0, 0]);
    for prefix in [0xf2, 0xf3] {
        refused(&[prefix, 0x0f, 0x38, 0xf9, 0x08], "MOVDIRI");
    }
    accepted(&[0x0f, 0x38, 0xf9, 0x08]);
    refused(&[0x0f, 0x38, 0x8a, 0x08], "MOVRS");
    refused(&[0x0f, 0x38, 0x8b, 0x08], "MOVRS");
}

/// RAX lifts all of these, and the sweep would not notice if one were let
/// through: the state it compares is the same or both sides are wrong alike.
#[test]
fn guards_refuse_what_rax_lifts() {
    let refused: [(&[u8], &str); 11] = [
        // Only the last REX prefix counts. Without REX.W, MOVSXD is lifted wrongly.
        (&[0x48, 0x40, 0x63, 0xc1], "not the last one"),
        (&[0x48, 0x41, 0x89, 0xc0], "not the last one"),
        // jmp, call and jmp rax
        (&[0x66, 0xeb, 0x10], "a 16-bit operand size"),
        (&[0x66, 0xe8, 0, 0, 0, 0], "a 16-bit operand size"),
        (&[0x66, 0xff, 0xe0], "a 16-bit operand size"),
        // fwait, fnop and prefetcht0
        (&[0x9b], "RAX lifts it to nothing"),
        (&[0xd9, 0xd0], "RAX lifts it to nothing"),
        (&[0x0f, 0x18, 0x0e], "RAX lifts it to nothing"),
        // blsr and andn with VEX, add with EVEX
        (&[0xc4, 0xe2, 0x78, 0xf3, 0xc9], "a vector prefix"),
        (&[0xc4, 0xe2, 0x78, 0xf2, 0xc1], "a vector prefix"),
        (&[0x62, 0xf4, 0x7c, 0x18, 0x01, 0xc8], "a vector prefix"),
    ];
    for (code, why) in refused {
        match translate(CODE, code) {
            Ok(micro) => panic!("{code:02x?} translates to {:?}", micro.ops),
            Err(e) => assert!(e.to_string().contains(why), "{code:02x?}: {e}"),
        }
    }
}

/// One encoding of each kind that the lifter supports. The sweep passes over
/// whatever is refused, so it cannot tell that something is missing.
#[test]
fn every_family_translates() {
    let supported: [&[u8]; 40] = [
        &[0x90],                         // nop
        &[0x41, 0x90],                   // xchg r8, rax
        &[0x0f, 0x1f, 0x00],             // nop [rax]
        &[0xf3, 0x0f, 0x1e, 0xfa],       // endbr64
        &[0x48, 0x01, 0xc8],             // add rax, rcx
        &[0x18, 0xc8],                   // sbb al, cl
        &[0x66, 0xf7, 0xd8],             // neg ax
        &[0xfe, 0xc4],                   // inc ah
        &[0x31, 0xc8],                   // xor eax, ecx
        &[0xf7, 0xd0],                   // not eax
        &[0xf7, 0xe1],                   // mul ecx
        &[0x0f, 0xaf, 0xc1],             // imul eax, ecx
        &[0xf6, 0xf1],                   // div cl
        &[0x48, 0xf7, 0xf9],             // idiv rcx
        &[0xd3, 0xe0],                   // shl eax, cl
        &[0xc0, 0xf8, 0x03],             // sar al, 3
        &[0x0f, 0xa5, 0xc8],             // shld eax, ecx, cl
        &[0x66, 0x0f, 0xac, 0xc8, 0x03], // shrd ax, cx, 3
        &[0xd2, 0xc0],                   // rol al, cl
        &[0x66, 0xd3, 0xd8],             // rcr ax, cl
        &[0x0f, 0xa3, 0xc8],             // bt eax, ecx
        &[0x0f, 0xba, 0xf8, 0x03],       // btc eax, 3
        &[0x0f, 0xbc, 0xc1],             // bsf eax, ecx
        &[0x66, 0x0f, 0xbd, 0xc1],       // bsr ax, cx
        &[0x48, 0x0f, 0xc8],             // bswap rax
        &[0x66, 0x0f, 0xc8],             // bswap ax
        &[0x0f, 0x44, 0xc1],             // cmove eax, ecx
        &[0x0f, 0xbe, 0xc4],             // movsx eax, ah
        &[0x48, 0x63, 0xc1],             // movsxd rax, ecx
        &[0x48, 0x99],                   // cqo
        &[0x67, 0x8d, 0x04, 0x4e],       // lea eax, [esi + ecx * 2]
        &[0x0f, 0xc0, 0xe0],             // xadd al, ah
        &[0x65, 0x48, 0x8b, 0x06],       // mov rax, gs:[rsi]
        &[0x0f, 0x16, 0x06],             // movhps xmm0, [rsi]
        &[0x0f, 0x94, 0xc0],             // sete al
        &[0x9c],                         // pushfq
        &[0x9d],                         // popfq
        &[0x9f],                         // lahf
        &[0x0f, 0x31],                   // rdtsc
        &[0x0f, 0xa2],                   // cpuid
    ];
    for code in supported {
        if let Err(e) = translate(CODE, code) {
            panic!("{code:02x?}: {e}");
        }
    }
}

/// The undefined result of BSWAP on 16 bits is that of its own register.
#[test]
fn an_undefined_result_names_its_register() {
    for (code, reg) in [
        (&[0x66, 0x0f, 0xcb][..], Reg::gpr(3)),
        (&[0x66, 0x41, 0x0f, 0xcb], Reg::gpr(11)),
        // bsf cx, dx; bsf r9d, edx
        (&[0x66, 0x0f, 0xbc, 0xca], Reg::gpr(1)),
        (&[0x44, 0x0f, 0xbc, 0xca], Reg::gpr(9)),
        // shld bx, ax, 17
        (&[0x66, 0x0f, 0xa4, 0xc3, 17], Reg::gpr(3)),
    ] {
        let micro = translate(CODE, code).unwrap();
        let (mut undefined, mut written) = (Vec::new(), Vec::new());
        for op in &micro.ops {
            match *op {
                Uop::Undef {
                    place: Place::Reg { reg, lo: 0 },
                    ..
                } => undefined.push(reg),
                Uop::Set { reg, .. } => written.push(reg),
                _ => {}
            }
        }
        assert_eq!((undefined, written), (vec![reg], vec![reg]), "{code:02x?}");
    }
}

/// POPF clears RF whatever it pops. No state of the sweep has RF set.
#[test]
fn popf_clears_the_resume_flag() {
    let micro = translate(CODE, &[0x9d]).unwrap();
    let Pair {
        mut exec,
        mut machine,
    } = pair(std::slice::from_ref(&micro), &mut Rng(1));
    let mut state = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    // The popped image has RF as well, but neither AC nor TF.
    let popped = |at: &u64| machine.mem.load(*at, 8).unwrap() & 0x5_0100 == RESUME;
    let stack = (DATA..DATA + 0x1000).step_by(8).find(popped).unwrap();
    state.set(Reg::RSP, stack);
    state.set_rflags(RESUME | 0x246);
    let done = compare(&micro, &mut exec.start(), &mut machine, &state).unwrap();
    assert!(done.is_some());
    assert_eq!(machine.cpu.rflags() & RESUME, 0);
}

/// A conditional move that is not taken writes nothing, not even the upper
/// half of a 32-bit destination. RAX lifts CMOV with an extension after it,
/// which hides the difference; CMPXCHG has none.
#[test]
fn a_conditional_move_that_is_not_taken_writes_nothing() {
    let [rax, rcx] = [X86Reg::Rax, X86Reg::Rcx].map(|r| VReg::Arch(ArchReg::X86(r)));
    let mut b = Build {
        pc: CODE,
        ..Build::default()
    };
    b.conditional_move(rax, rcx, Condition::Eq, OpWidth::W32)
        .unwrap();
    let micro = b.finish([0x90; 15], 1, Flow::Next, false);
    micro.check().unwrap();
    let mut state = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    (state.lanes[0], state.lanes[1]) = (0x1111_2222_3333_4444, 0x5555_6666_7777_8888);
    let mut machine = pair(std::slice::from_ref(&micro), &mut Rng(1)).machine;
    for (zero, want) in [(0, 0x1111_2222_3333_4444), (1, 0x7777_8888)] {
        state.set_flag(Flag::Zf, zero);
        machine.set_cpu(&state);
        machine.execute(&micro, &state).unwrap();
        assert_eq!(machine.cpu.reg(Reg::RAX), want);
    }
}

/// A 32-bit offset wraps before the base of the segment is added.
#[test]
fn a_segment_base_is_added_after_the_offset_wraps() {
    // mov eax, fs:[esi + 16]
    let micro = translate(CODE, &[0x64, 0x67, 0x8b, 0x46, 0x10]).unwrap();
    let Pair {
        mut exec,
        mut machine,
    } = pair(std::slice::from_ref(&micro), &mut Rng(1));
    let mut session = exec.start();
    let mut state = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    // 0xffff_fff8 + 16 is 8, and the upper half of RSI does not count.
    state.set(Reg::RSI, 0x1234_ffff_fff8);
    state.set(Reg::FS_BASE, DATA + 0x800);
    let done = compare(&micro, &mut session, &mut machine, &state).unwrap();
    assert!(done.is_some());
    assert_eq!(machine.accesses[0].addr, DATA + 0x808);
    // The sum with the base does not wrap: it is above 4 GiB, where nothing is
    // mapped. Its low half would be DATA + 0x700.
    state.set(Reg::RSI, 0xffff_fef0);
    let done = compare(&micro, &mut session, &mut machine, &state).unwrap();
    assert!(done.is_none(), "{:x?}", machine.accesses);
}

/// A load can fault, so it stays even if nothing uses what it loads. An
/// operation without an effect goes.
#[test]
fn a_load_is_never_dropped() {
    let mut b = Build::default();
    let rsi = b.lane(Reg::RSI);
    b.load(rsi, 4);
    b.not(rsi);
    let micro = b.finish([0x90; 15], 1, Flow::Next, false);
    micro.check().unwrap();
    let kinds = [
        matches!(micro.ops[0], Uop::Get { reg: Reg::RSI, .. }),
        matches!(micro.ops[1], Uop::Load { size: 4, .. }),
    ];
    assert_eq!((kinds, micro.ops.len()), ([true; 2], 2));
}

/// What an analysis relies on and no comparison with RAX looks at.
#[test]
fn transfers_say_what_they_are() {
    use Transfer::*;
    let transfers: [(&[u8], Option<Transfer>, bool); 8] = [
        (&[0xe8, 0, 1, 0, 0], None, true),    // call
        (&[0xff, 0xd0], Some(Call), true),    // call rax
        (&[0xff, 0x16], Some(Call), true),    // call [rsi]
        (&[0xe9, 0, 1, 0, 0], None, false),   // jmp
        (&[0xff, 0xe0], Some(Jump), false),   // jmp rax
        (&[0xff, 0x26], Some(Jump), false),   // jmp [rsi]
        (&[0xc3], Some(Return), false),       // ret
        (&[0xc2, 8, 0], Some(Return), false), // ret 8
    ];
    for (code, kind, is_call) in transfers {
        let micro = translate(CODE, code).unwrap();
        let have = match micro.flow {
            Flow::Indirect { kind, .. } => Some(kind),
            Flow::Jump { .. } => None,
            flow => panic!("{code:02x?}: {flow:?}"),
        };
        assert_eq!((have, micro.is_call), (kind, is_call), "{code:02x?}");
    }
}

/// CPUID is executed for one leaf and subleaf, so a result holds only for
/// these, and each result is a variable of its own.
#[test]
fn cpuid_constrains_both_of_its_operands() {
    let micro = translate(CODE, &[0x0f, 0xa2]).unwrap();
    let Pair {
        mut exec,
        mut machine,
    } = pair(std::slice::from_ref(&micro), &mut Rng(1));
    let mut state = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    (state.pc, state.lanes[0], state.lanes[1]) = (CODE, 7, 0);
    exec.set_state(&state);
    machine.set_cpu(&state);
    let leaf = machine.symbolize_regs("leaf", &[Reg::RAX], 4).unwrap();
    let subleaf = machine.symbolize_regs("subleaf", &[Reg::RCX], 4).unwrap();
    exec.start().step().unwrap();
    machine.execute(&micro, &exec.state()).unwrap();
    let have: Vec<_> = machine
        .constraints()
        .iter()
        .map(|c| (c.why, c.term, c.value))
        .collect();
    assert_eq!(have, [(Why::Operand, leaf, 7), (Why::Operand, subleaf, 0)]);
    let results = [Reg::RAX, Reg::RBX, Reg::RCX, Reg::RDX];
    let terms: HashSet<_> = results.map(|r| machine.reg_term(r).unwrap()).into();
    assert_eq!(terms.len(), 4);
}

/// The shortcuts that [`Build`] takes do not change what is computed, whether
/// an instruction needs them today or not.
#[test]
fn shortcuts_keep_the_meaning() {
    use BinOp::*;
    let mut image = Image::new();
    image.map_zero(0, 0x1000, Prot::CODE);
    let image = Arc::new(image);
    let run = |mut b: Build, t: Tmp, rcx: u64| {
        let t = b.resize(t, 64);
        b.set_lane(Reg::RAX, t);
        let micro = b.finish([0x90; 15], 1, Flow::Next, false);
        micro.check().unwrap();
        let mut cpu = Cpu::default();
        cpu.set(Reg::RCX, rcx);
        let mut machine = Machine::new(image.clone(), cpu.clone());
        machine.execute(&micro, &cpu).unwrap();
        machine.cpu.reg(Reg::RAX)
    };
    let ops = [
        Add, Sub, Mul, MulHiU, MulHiS, And, Or, Xor, Shl, Lshr, Ashr, Eq, Ult, Slt,
    ];
    // Two parts of a word: 8 bits from 0 and 24 bits from 13.
    let parts = |b: &mut Build| {
        let rcx = b.lane(Reg::RCX);
        (b.extract(rcx, 0, 8), b.extract(rcx, 13, 24))
    };
    for x in [0, 1, 0x8765_4321_8fed_cba9, u64::MAX] {
        for op in ops {
            for w in [8, 16, 32, 64] {
                for c in [0, 1, mask(w)] {
                    let make = |b: &mut Build| {
                        let rcx = b.lane(Reg::RCX);
                        (b.extract(rcx, 0, w), b.constant(w, c))
                    };
                    let x = x & mask(w);
                    let mut b = Build::default();
                    let (v, k) = make(&mut b);
                    let t = b.bin(op, v, k);
                    let want = word::bin(op, w, x, c);
                    assert_eq!(run(b, t, x), want, "{op:?} {w} {x:#x} {c:#x}");
                    let mut b = Build::default();
                    let (v, k) = make(&mut b);
                    let t = b.bin(op, k, v);
                    let want = word::bin(op, w, c, x);
                    assert_eq!(run(b, t, x), want, "{op:?} {w} {c:#x} {x:#x}");
                }
            }
        }
        // Fields of 32 bits that are made of parts, also across their seams.
        let (low, high) = (x & 0xff, x >> 13 & 0xff_ffff);
        for lo in 0..32 {
            for w in 1..=32 - lo {
                for kind in 0..4 {
                    let mut b = Build::default();
                    let (byte, rest) = parts(&mut b);
                    let (all, value) = match kind {
                        0 => (b.zext(byte, 32), low),
                        1 => (b.sext(byte, 32), low as i8 as u32 as u64),
                        2 => (b.concat(rest, byte), high << 8 | low),
                        _ => (b.concat(byte, rest), low << 24 | high),
                    };
                    let t = b.extract(all, lo, w);
                    let want = word::extract(value, lo, w);
                    assert_eq!(run(b, t, x), want, "{w} bits from {lo} of {value:#x}");
                }
            }
        }
    }
}

/// The state of the processor after these two is not one that is modelled.
#[test]
fn transfers_and_flags_that_end_a_run() {
    let run = |code: &[u8], rax: u64, stack: u64| {
        let mut image = Image::new();
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.write(CODE, code).unwrap();
        image.map_zero(DATA, 0x1000, Prot::DATA);
        image.write(DATA, &stack.to_le_bytes()).unwrap();
        let mut state = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        state.set(Reg::RAX, rax);
        state.set(Reg::RSP, DATA);
        let mut machine = Machine::new(Arc::new(image), state.clone());
        machine.execute(&translate(CODE, code).unwrap(), &state)
    };
    let far = Err(Stop::Fault(Fault::NonCanonical));
    let last = (1 << 47) - 1;
    // jmp rax; ret
    for (target, result) in [
        (last, Ok(())),
        (last + 1, far),
        (1 << 63, far),
        (!last, Ok(())),
        (!last - 1, far),
    ] {
        assert_eq!(run(&[0xff, 0xe0], target, 0), result, "{target:#x}");
        assert_eq!(run(&[0xc3], 0, target), result, "{target:#x}");
    }
    // popfq
    let checked = Err(Stop::Fault(Fault::AlignmentCheck));
    let traced = Err(Stop::Fault(Fault::SingleStep));
    assert_eq!(run(&[0x9d], 0, 1 << 18), checked);
    assert_eq!(run(&[0x9d], 0, 1 << 8), traced);
    assert_eq!(run(&[0x9d], 0, !(1 << 18 | 1 << 8)), Ok(()));
}

/// MOV r64, imm32 before four bytes that continue the sign of the constant.
/// Earlier revisions of RAX's interpreter skipped them, which lockstep reported.
#[test]
fn a_constant_ends_where_its_encoding_does() {
    let code = [0x48, 0xc7, 0xc0, 1, 0, 0, 0, 0, 0, 0, 0];
    let micro = translate(CODE, &code).unwrap();
    assert_eq!(micro.len, 7);
    let mut image = Image::new();
    image.map_zero(CODE, 0x1000, Prot::CODE);
    image.write(CODE, &code).unwrap();
    let image = Arc::new(image);
    let state = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    let mut exec = Executor::new(&image, &state).unwrap();
    let mut machine = Machine::new(image, state.clone());
    let result = compare(&micro, &mut exec.start(), &mut machine, &state);
    assert_eq!(result, Ok(Some((0, false))));
    assert_eq!(exec.state().pc, CODE + 7);
}

/// MOVSXD r32, r/m32 moves 32 bits. RAX's interpreter does that, but its lifter
/// extends them to 64, so the translation is refused.
#[test]
fn a_move_that_rax_lifts_wrongly_is_refused() {
    let code = [0x63, 0xc1];
    assert!(translate(CODE, &code).is_err());
    let mut image = Image::new();
    image.map_zero(CODE, 0x1000, Prot::CODE);
    image.write(CODE, &code).unwrap();
    let mut state = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    state.set(Reg::RCX, 0x8000_0000);
    let mut exec = Executor::new(&image, &state).unwrap();
    exec.start().step().unwrap();
    assert_eq!(exec.state().reg(Reg::RAX), 0x8000_0000);
}
