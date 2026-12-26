//! Random programs, each run on terms with one input and on numbers with
//! others.
//!
//! What the terms of a run say has to be true for every input that satisfies
//! its constraints: the same path, the same addresses, and at the end the
//! registers, flags and memory that the terms evaluate to. An input that
//! violates a constraint has to do the same up to that instruction, and
//! something else there.
//!
//! Programs for x86 are made here, those for AArch64 in `pairs/aarch64.rs`.
//! The runs are compared in the same way.

#[path = "pairs/aarch64.rs"]
mod aarch64;

use devirt::cpu::Cpu;
use devirt::exec::{Access, Executor};
use devirt::lift;
use devirt::lockstep::{Failure, Lockstep, What};
use devirt::machine::{Constraint, Machine, Stop, Why};
use devirt::mem::{Image, PAGE, Prot};
use devirt::micro::{Family, Fault, Flag, Place, Reg};
use devirt::term::{LeafKind, TermId};
use devirt::word;
use std::collections::BTreeMap;
use std::sync::Arc;

const CODE: u64 = 0x40_0000;
const START: u64 = CODE + 0x100;
const DATA: u64 = 0x60_0000;
const DATA_LEN: u64 = 0x3000;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, all: &[T]) -> T {
        all[self.below(all.len() as u64) as usize]
    }

    /// A number at the edge of a width, a small one or any.
    fn word(&mut self) -> u64 {
        match self.below(4) {
            0 => {
                let edge = 1u64 << self.pick(&[0, 7, 8, 15, 16, 31, 32, 63]);
                let near = edge.wrapping_add(self.below(3)).wrapping_sub(1);
                if self.one_in(3) { !near } else { near }
            }
            1 => self.below(70),
            2 => self.next() >> self.below(64),
            _ => self.next(),
        }
    }

    /// An address in the data, often close to the end of a page.
    fn target(&mut self) -> u64 {
        match self.below(4) {
            0 | 1 => DATA + PAGE as u64 - 12 + self.below(20),
            2 => DATA + 0x800 + self.below(12),
            _ => DATA + 0x40 + self.below(DATA_LEN - 0x80),
        }
    }
}

/// ModRM, SIB and displacement with `reg` in the register field, and the two
/// bits of REX that belong to them. In memory it names an address in the data.
fn operand(rng: &mut Rng, cpu: &Cpu, pc: u64, reg: u8, memory: bool) -> (Vec<u8>, u8) {
    if !memory {
        let rm = rng.below(16) as u8;
        return (vec![0xc0 | reg << 3 | rm & 7], rm >> 3);
    }
    let to = rng.target();
    if rng.one_in(8) {
        // Relative to the next instruction, if this one has seven bytes.
        let d = to.wrapping_sub(pc + 7) as u32;
        return ([&[5 | reg << 3][..], &d.to_le_bytes()].concat(), 0);
    }
    for _ in 0..40 {
        let (base, index) = (rng.below(16) as u8, rng.below(16) as u8);
        let scale = rng.below(4) as u8;
        let indexed = rng.one_in(2) && index != 4;
        let mut sum = cpu.reg(Reg::gpr(base));
        if indexed {
            sum = sum.wrapping_add(cpu.reg(Reg::gpr(index)) << scale);
        }
        let d = to.wrapping_sub(sum) as i64;
        if d != d as i32 as i64 {
            continue;
        }
        let short = d == d as i8 as i64;
        let mode = if short { 0x40 } else { 0x80 };
        let mut rex = base >> 3;
        let mut out = vec![mode | reg << 3 | base & 7];
        if indexed || base & 7 == 4 {
            let index = if indexed { index } else { 4 };
            rex |= index >> 3 << 1;
            out[0] = mode | reg << 3 | 4;
            out.push(scale << 6 | (index & 7) << 3 | base & 7);
        }
        let size = if short { 1 } else { 4 };
        out.extend(&d.to_le_bytes()[..size]);
        return (out, rex);
    }
    operand(rng, cpu, pc, reg, false)
}

/// Opcodes of one byte and of two that are worth having more often.
const ONE: &[u8] = &[
    0x69, 0x6b, 0x80, 0x81, 0x83, 0x85, 0x86, 0x87, 0x88, 0x89, 0x8a, 0x8b, 0x8d, 0x98, 0x99, 0xa8,
    0xb0, 0xb8, 0xc0, 0xc1, 0xc6, 0xc7, 0xd0, 0xd1, 0xd2, 0xd3, 0xf6, 0xf7, 0xf7, 0xfe, 0xff, 0x50,
    0x58, 0x9c, 0x9d, 0xf5, 0xf8, 0xf9, 0x68, 0x6a, 0x8f, 0xc9,
];
const TWO: &[u8] = &[
    0xa3, 0xa4, 0xa5, 0xab, 0xac, 0xad, 0xaf, 0xb3, 0xb6, 0xb7, 0xba, 0xbb, 0xbc, 0xbd, 0xbe, 0xbf,
    0xc8, 0xcb, 0x10, 0x11, 0x28, 0x29, 0x6e, 0x7e, 0xd6, 0x6f, 0x7f, 0xa2, 0xa2, 0x31, 0x1f,
];

/// A proposal for the next instruction. What comes after it does not matter.
fn propose(rng: &mut Rng, cpu: &Cpu, pc: u64, changes: bool) -> Vec<u8> {
    let near = rng.below(24) as u8;
    let any = rng.below(16) as u8;
    match rng.below(40) {
        0..=2 => return vec![0x70 | any, near],
        3 if rng.one_in(2) => return vec![0x0f, 0x80 | any, near, 0, 0, 0],
        3 => {
            // cmp a, b; the jump may follow.
            let b = rng.below(16) as u8;
            let modrm = 0xc0 | (b & 7) << 3 | any & 7;
            return vec![0x48 | b >> 3 << 2 | any >> 3, 0x39, modrm];
        }
        4 => return vec![0xe8, near, 0, 0, 0],
        5 => return vec![0xe0 | any & 3, near],
        6 => return vec![0xc3],
        7 | 8 if any != 4 => {
            // lea any, [rip + d]: an address in the data or in code ahead.
            let data = rng.target().wrapping_sub(pc + 7) as u32;
            let d = rng.pick(&[data, 12 + near as u32]).to_le_bytes();
            let head = [0x48 | any >> 3 << 2, 0x8d, 5 | (any & 7) << 3];
            return [&head[..], &d].concat();
        }
        9 => {
            // Jump to, call or push a register that points to code ahead.
            let ahead = |&r: &u8| (pc..pc + 60).contains(&cpu.reg(Reg::gpr(r)));
            if let Some(r) = (0..16).find(ahead) {
                let rm = r & 7;
                let rest = rng.pick(&[[0xff, 0xe0 | rm], [0xff, 0xd0 | rm], [0x50 | rm, 0x90]]);
                return vec![0x40 | r >> 3, rest[0], rest[1]];
            }
        }
        10 if rng.one_in(3) => return vec![0x70 | any, 0u8.wrapping_sub(2 + near)],
        11 | 12 if changes => {
            // Store a byte to code ahead or behind.
            let d = (rng.below(60) as i32 - 40).to_le_bytes();
            return [&[0xc6, 5][..], &d, &[rng.next() as u8]].concat();
        }
        _ => {}
    }
    let mut out = Vec::new();
    for (prefix, often) in [(0x66, 5), (0xf2, 28), (0xf3, 28), (0x67, 16), (0x64, 60)] {
        if rng.one_in(often) {
            out.push(prefix);
        }
    }
    let opcode = match rng.below(10) {
        0 => vec![rng.next() as u8],
        1 => vec![0x0f, rng.next() as u8],
        2..=4 => vec![(rng.below(8) << 3 | rng.below(6)) as u8],
        5..=7 => match rng.pick(ONE) {
            group @ (0x50 | 0x58 | 0xb0 | 0xb8) => vec![group | rng.below(8) as u8],
            other => vec![other],
        },
        8 => vec![0x0f, rng.pick(TWO)],
        _ => vec![0x0f, rng.pick(&[0x40, 0x90]) | any],
    };
    let (memory, reg) = (rng.one_in(2), rng.below(8) as u8);
    let (modrm, bits) = operand(rng, cpu, pc, reg, memory);
    let wide = if rng.one_in(2) { rng.below(4) as u8 } else { 0 };
    // RAX's interpreter reads too much of MOV r64, imm32.
    let wide = if opcode == [0xc7] { wide & 1 } else { wide };
    if bits | wide != 0 {
        out.push(0x40 | wide << 2 | bits);
    }
    out.extend(opcode);
    out.extend(modrm);
    if rng.one_in(2) {
        out.push(rng.below(70) as u8);
    }
    while out.len() < 15 {
        out.push(rng.next() as u8);
    }
    out.truncate(15);
    out
}

/// A bit test in memory whose distance overflows inside RAX.
fn overflows(code: &[u8], cpu: &Cpu) -> bool {
    let rex = code.iter().position(|b| b & 0xf0 == 0x40);
    let far = |r: u8| (cpu.reg(Reg::gpr(r)) as i64) < i64::MIN + 63;
    rex.is_some_and(|at| match code[at..] {
        [rex, 0x0f, 0xa3 | 0xab | 0xb3 | 0xbb, m, ..] => far((m >> 3 & 7) + 8 * (rex >> 2 & 1)),
        _ => false,
    })
}

struct Program {
    image: Image,
    cpu: Cpu,
    steps: u64,
    /// It may store to its own code.
    changes: bool,
}

/// Choose instructions one after the other while RAX executes them.
fn generate(rng: &mut Rng) -> Program {
    let changes = rng.one_in(4);
    let mut image = Image::new();
    let prot = Prot {
        write: changes,
        exec: true,
    };
    image.map_zero(CODE, PAGE as u64, prot);
    image.map_zero(DATA, DATA_LEN, Prot::DATA);
    for at in (DATA..DATA + DATA_LEN).step_by(8) {
        image.write(at, &rng.word().to_le_bytes()).unwrap();
    }
    let mut code = [0x90; PAGE];
    image.write(CODE, &code).unwrap();
    let mut cpu = Cpu {
        pc: START,
        ..Cpu::default()
    };
    cpu.set_rflags(rng.next() & Flag::RFLAGS_MASK);
    for r in 0..48 {
        let value = match r {
            4 => DATA + PAGE as u64 + 4 * rng.below(6),
            0..16 if rng.one_in(2) => rng.target(),
            _ => rng.word(),
        };
        cpu.set(Reg(r), value);
    }
    cpu.set(Reg::FS_BASE, DATA + 0x100);
    // For inputs in several registers.
    cpu.set(Reg::gpr(12), cpu.reg(Reg::RBX));
    let mut exec = Executor::new(&image, &cpu).unwrap();
    let mut run = exec.start();
    let mut taken = [false; PAGE];
    let mut steps = 0;
    let want = 4 + rng.below(40);
    'program: while steps < want {
        let before = run.state();
        let pc = before.pc;
        if !(CODE + 0x40..CODE + PAGE as u64 - 0x40).contains(&pc) {
            break;
        }
        let at = (pc - CODE) as usize;
        if taken[at] {
            if run.step().is_err() {
                break;
            }
            steps += 1;
            continue;
        }
        for tries in 0.. {
            if tries == 60 {
                break 'program;
            }
            let mut bytes = propose(rng, &before, pc, changes);
            bytes.resize(15, 0x90);
            let Ok(micro) = lift::translate(pc, &bytes) else {
                continue;
            };
            let len = micro.len as usize;
            if overflows(&bytes[..len], &before) || taken[at..at + len].contains(&true) {
                continue;
            }
            run.write(pc, &bytes[..len]).unwrap();
            if run.step().is_ok() {
                code[at..at + len].copy_from_slice(&bytes[..len]);
                taken[at..at + len].fill(true);
                steps += 1;
                break;
            }
            run.write(pc, &code[at..at + len]).unwrap();
            run.set_state(&before);
        }
    }
    drop(run);
    image.write(CODE, &code).unwrap();
    Program {
        image,
        cpu,
        steps,
        changes,
    }
}

/// A place that becomes an input.
#[derive(Debug)]
enum Input {
    Regs(Vec<Reg>, u8),
    Mem(u64, u64),
    Flag(Flag),
}

fn choose(rng: &mut Rng, p: &Program) -> Vec<Input> {
    let count = 1 + rng.below(6);
    let one = |_| {
        let size = rng.pick(&[8, 8, 8, 4, 1 + rng.0 as u8 % 8]);
        match rng.below(10) {
            0..=3 => Input::Regs(vec![Reg::gpr(rng.below(16) as u8)], size),
            4 if p.cpu.reg(Reg::RBX) == p.cpu.reg(Reg::gpr(12)) => {
                Input::Regs(vec![Reg::RBX, Reg::gpr(12)], size)
            }
            5 if p.changes => Input::Mem(START + rng.below(0x60), 1 + rng.below(9)),
            4 | 5 => Input::Regs(vec![Reg(16 + rng.below(34) as u16)], size),
            6..=8 => {
                let at = rng.target();
                let most = rng.pick(&[20, 20, 20, 100]);
                Input::Mem(at, (1 + rng.below(most)).min(DATA + DATA_LEN - at))
            }
            _ => Input::Flag(rng.pick(&Flag::X86)),
        }
    };
    (0..count).map(one).collect()
}

/// The state before every step and at the end, and what each step accessed.
struct Trace {
    states: Vec<Cpu>,
    accesses: Vec<Vec<Access>>,
    error: Option<Failure>,
}

fn trace(lockstep: &mut Lockstep, steps: u64) -> Trace {
    let mut states = Vec::new();
    let mut accesses = Vec::new();
    let result = lockstep.run_with(steps, |m| {
        if !states.is_empty() {
            accesses.push(m.accesses.clone());
        }
        states.push(m.cpu.clone());
        false
    });
    Trace {
        states,
        accesses,
        error: result.err(),
    }
}

fn number(bytes: &[u8]) -> u64 {
    let mut all = [0; 8];
    all[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(all)
}

/// The values of all inputs before the first step.
fn values(p: &Program, inputs: &[Input]) -> Vec<Vec<u8>> {
    let one = |input: &Input| match input {
        Input::Regs(regs, n) => p.cpu.reg(regs[0]).to_le_bytes()[..*n as usize].to_vec(),
        Input::Mem(at, n) => p.image.read(*at, *n as usize).unwrap(),
        Input::Flag(f) => vec![p.cpu.flag(*f) as u8],
    };
    inputs.iter().map(one).collect()
}

/// The start of the program with other values in the inputs.
fn with(p: &Program, inputs: &[Input], values: &[Vec<u8>]) -> Lockstep {
    let (mut image, mut cpu) = (p.image.clone(), p.cpu.clone());
    for (input, bytes) in inputs.iter().zip(values) {
        match input {
            Input::Regs(regs, n) => {
                for &r in regs {
                    let keep = cpu.reg(r) & !word::mask(8 * n);
                    cpu.set(r, keep | number(bytes));
                }
            }
            Input::Mem(at, _) => image.write(*at, bytes).unwrap(),
            Input::Flag(f) => cpu.set_flag(*f, bytes[0] as u64),
        }
    }
    Lockstep::new(Arc::new(image), cpu).unwrap()
}

/// The start of the program with variables in the inputs. Also returns the
/// input that each variable belongs to, and which of its bytes it has.
fn with_terms(p: &Program, inputs: &[Input]) -> (Lockstep, Vec<(usize, usize, usize)>) {
    let mut lockstep = Lockstep::new(Arc::new(p.image.clone()), p.cpu.clone()).unwrap();
    let m = &mut lockstep.machine;
    let mut parts = Vec::new();
    for (i, input) in inputs.iter().enumerate() {
        let made = match input {
            Input::Regs(regs, n) => vec![m.symbolize_regs("r", regs, *n).unwrap()],
            Input::Mem(at, n) => m.symbolize_mem("m", *at, *n).unwrap(),
            Input::Flag(f) => {
                let t = m.input("f", 1, m.cpu.flag(*f));
                m.set_flag_term(*f, Some(t));
                vec![t]
            }
        };
        let mut at = 0;
        for t in made {
            let n = m.graph.width(t).div_ceil(8) as usize;
            parts.push((i, at, n));
            at += n;
        }
    }
    (lockstep, parts)
}

/// Any of the general registers.
fn general(rng: &mut Rng, family: Family) -> Reg {
    match family {
        Family::X86 => Reg::gpr(rng.below(16) as u8),
        Family::Aarch64 => Reg::x(rng.below(31) as u8),
    }
}

/// Other values for some of the inputs.
fn mutate(rng: &mut Rng, cpu: &Cpu, inputs: &[Input], first: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let mut out = first.to_vec();
    let only = rng.below(inputs.len() as u64) as usize;
    let all = rng.one_in(3);
    for (i, bytes) in out.iter_mut().enumerate() {
        if !all && i != only {
            continue;
        }
        for chunk in bytes.chunks_mut(8) {
            let old = number(chunk);
            let bits = 8 * chunk.len() as u64;
            let new = match rng.below(7) {
                0 => rng.next(),
                1 => rng.word(),
                2 => old ^ 1 << rng.below(bits),
                3 => old.wrapping_add(rng.below(5)).wrapping_sub(2),
                4 => old ^ rng.next() << rng.below(64),
                // Makes comparisons of two registers come out equal.
                5 => cpu.reg(general(rng, cpu.family)),
                _ => old,
            };
            let n = chunk.len();
            chunk.copy_from_slice(&new.to_le_bytes()[..n]);
        }
        if let Input::Flag(_) = inputs[i] {
            bytes[0] &= 1;
        }
    }
    out
}

/// The variables of a machine with the values they have in a second run. For
/// those of steps that it did not reach, the value from the first.
fn assignment(
    m: &Machine,
    parts: &[(usize, usize, usize)],
    values: &[Vec<u8>],
    second: Option<&Trace>,
) -> Vec<u64> {
    let after = |step: u64| second.and_then(|t| t.states.get(step as usize + 1));
    let leaves = m.graph.leaves().iter().zip(m.values());
    let value = |(leaf, &old): (&devirt::term::Leaf, &u64)| match leaf.kind {
        LeafKind::Input(n) => {
            let (input, at, len) = parts[n as usize];
            number(&values[input][at..at + len])
        }
        LeafKind::Undefined { step, place } => after(step).map_or(old, |cpu| match place {
            Place::Flag(f) => cpu.flag(f),
            Place::Reg { reg, lo } => word::extract(cpu.reg(reg), lo, leaf.w),
        }),
        LeafKind::External { step, what } => {
            after(step).map_or(old, |cpu| cpu.reg(what.register()) & word::mask(leaf.w))
        }
        LeafKind::Fresh(_) => unreachable!("only analyses make these"),
    };
    leaves.map(value).collect()
}

/// The constraints of the first step at which the values violate one.
fn violated(m: &Machine, values: &[u64]) -> Vec<Constraint> {
    let all = m.constraints();
    let terms: Vec<TermId> = all.iter().map(|c| c.term).collect();
    let got = m.graph.eval(&terms, values).unwrap();
    let bad = all.iter().zip(got).filter(|(c, v)| c.value != *v);
    let bad: Vec<Constraint> = bad.map(|(c, _)| *c).collect();
    let first = bad.iter().map(|c| c.step).min();
    bad.into_iter().filter(|c| Some(c.step) == first).collect()
}

fn shape(all: &[Access]) -> Vec<(bool, u8, u64)> {
    all.iter().map(|a| (a.write, a.size, a.addr)).collect()
}

#[derive(Default)]
struct Tally {
    programs: usize,
    /// Second runs on the same path.
    same: usize,
    /// Registers, flags and bytes at the end of those whose value has changed.
    changed: usize,
    /// Second runs that violated a constraint, by its reason.
    other: BTreeMap<String, usize>,
}

/// Run the program with other values and compare with what the terms say.
fn compare(
    second: &mut Lockstep,
    ours: &mut Lockstep,
    first: &Trace,
    parts: &[(usize, usize, usize)],
    values: &[Vec<u8>],
    tally: &mut Tally,
) -> Result<(), String> {
    let n = first.accesses.len();
    let theirs = trace(second, n as u64);
    // Flags become terms when they are read, and may bring new variables.
    let m = &mut ours.machine;
    let family = m.cpu.family;
    let flags: Vec<Option<TermId>> = family.flags().iter().map(|&f| m.flag_term(f)).collect();
    let assignment = assignment(m, parts, values, Some(&theirs));
    let bad = violated(m, &assignment);
    let until = bad.first().map_or(n, |c| c.step as usize);
    for i in 0..=until {
        let (a, b) = (&first.states[i], theirs.states.get(i));
        let Some(b) = b else {
            let e = theirs.error.as_ref().map(|e| e.to_string());
            return Err(format!("the second run ends before step {i}: {e:?}"));
        };
        if a.pc != b.pc {
            return Err(format!("step {i} is at {:#x}, not {:#x}", b.pc, a.pc));
        }
        if i < until && shape(&first.accesses[i]) != shape(&theirs.accesses[i]) {
            let (a, b) = (&first.accesses[i], &theirs.accesses[i]);
            return Err(format!("step {i} accesses {b:x?}, not {a:x?}"));
        }
    }
    if !bad.is_empty() {
        let next = |t: &Trace| t.states.get(until + 1).map(|cpu| cpu.pc);
        let did = |t: &Trace| t.accesses.get(until).map(|a| shape(a));
        let effect = next(first) != next(&theirs) || did(first) != did(&theirs);
        for c in &bad {
            *tally.other.entry(format!("{:?}", c.why)).or_default() += 1;
        }
        // Another operand, or a trap that comes after the next instruction,
        // need not be seen here. Nor does a branch to the next instruction.
        let longest = family.longest_instruction() as u64;
        let quiet = |c: &Constraint| match c.why {
            Why::Operand | Why::Fault(Fault::SingleStep | Fault::AlignmentCheck) => true,
            Why::Branch => next(first).is_some_and(|pc| pc.wrapping_sub(c.pc) <= longest),
            _ => false,
        };
        if !effect && !bad.iter().any(quiet) {
            return Err(format!("nothing depends on {bad:?}"));
        }
        return Ok(());
    }
    tally.same += 1;
    second.compare_memory().map_err(|e| e.to_string())?;
    let mut roots = Vec::new();
    // The number of the first run, the term and which byte of it counts, and
    // the number of the second run.
    let mut checks = Vec::new();
    let mut add = |name: String, number: u64, term: Option<(TermId, u8)>, want: u64| {
        let place = term.map(|(t, lane)| {
            roots.push(t);
            (roots.len() - 1, lane)
        });
        checks.push((name, number, place, want));
    };
    let theirs = &second.machine.cpu;
    for r in family.registers() {
        let term = m.reg_term(r).map(|t| (t, u8::MAX));
        add(r.to_string(), m.cpu.reg(r), term, theirs.reg(r));
    }
    for (&f, term) in family.flags().iter().zip(flags) {
        let term = term.map(|t| (t, u8::MAX));
        add(format!("{f:?}"), m.cpu.flag(f), term, theirs.flag(f));
    }
    let symbolic = m.mem.symbolic_bytes();
    let symbolic: BTreeMap<u64, _> = symbolic.into_iter().map(|(a, t, l)| (a, (t, l))).collect();
    let data = (DATA..DATA + DATA_LEN).step_by(PAGE);
    for page in [CODE].into_iter().chain(data) {
        let numbers = m.mem.page_bytes(page).unwrap();
        let want = second.machine.mem.page_bytes(page).unwrap();
        for (i, (a, b)) in numbers.iter().zip(want).enumerate() {
            let at = page + i as u64;
            let term = symbolic.get(&at).copied();
            if term.is_some() || a != b {
                add(format!("[{at:#x}]"), *a as u64, term, *b as u64);
            }
        }
    }
    let got = m.graph.eval(&roots, &assignment).unwrap();
    for (name, number, place, want) in checks {
        let value = match place {
            None => number,
            Some((i, u8::MAX)) => got[i],
            Some((i, lane)) => got[i] >> (8 * lane) & 0xff,
        };
        if value != want {
            let kind = if place.is_some() { "term" } else { "number" };
            return Err(format!("{name} is {want:#x}, the {kind} says {value:#x}"));
        }
        tally.changed += (number != want) as usize;
    }
    Ok(())
}

/// How programs and their inputs are made for one family of processors.
struct Source {
    generate: fn(&mut Rng) -> Program,
    choose: fn(&mut Rng, &Program) -> Vec<Input>,
}

/// One program with a few choices of inputs.
fn round(source: &Source, seed: u64, tally: &mut Tally) -> Result<(), String> {
    let rng = &mut Rng(seed);
    let p = (source.generate)(rng);
    tally.programs += 1;
    for _ in 0..3 {
        let inputs = (source.choose)(rng, &p);
        let mut steps = p.steps;
        // Take only as many steps as go well. Inputs in the code end a run, and
        // so does a jump to nowhere. A program that has changed itself while it
        // was generated can do anything.
        let (mut ours, first, parts) = loop {
            let (mut ours, parts) = with_terms(&p, &inputs);
            ours.machine.compact_from(rng.pick(&[1, 8, 64, 1 << 20]));
            let first = trace(&mut ours, steps);
            let Some(e) = &first.error else {
                break (ours, first, parts);
            };
            match e.what {
                What::Lift(_) | What::SymbolicCode | What::Exec(_) => {}
                What::Stop(Stop::Fault(Fault::NonCanonical | Fault::PcAlignment)) => {}
                What::Stop(Stop::Fault(Fault::SingleStep | Fault::AlignmentCheck)) => {}
                _ => return Err(format!("{inputs:?}: {e}")),
            }
            steps = e.step;
        };
        ours.compare_memory().map_err(|e| e.to_string())?;
        ours.machine.audit()?;
        let old = values(&p, &inputs);
        let (mut same, mut other) = (0, 0);
        for _ in 0..30 {
            let new = mutate(rng, &p.cpu, &inputs, &old);
            // A guess, because the second run may bring other undefined values.
            let guess = assignment(&ours.machine, &parts, &new, None);
            let count = match violated(&ours.machine, &guess).is_empty() {
                true => &mut same,
                false => &mut other,
            };
            if new == old || *count == 3 {
                continue;
            }
            *count += 1;
            let mut second = with(&p, &inputs, &new);
            compare(&mut second, &mut ours, &first, &parts, &new, tally)
                .map_err(|e| format!("{e}\n  {inputs:x?}\n  from {old:x?}\n  to   {new:x?}"))?;
        }
    }
    Ok(())
}

/// Compare the runs of many programs. A run has to violate a constraint for
/// each of `reasons` at least once.
fn check_programs(source: &Source, reasons: &[&str]) {
    const THREADS: u64 = 8;
    let work = |thread: u64| {
        let mut tally = Tally::default();
        let mut wrong = Vec::new();
        for seed in (thread..4000).step_by(THREADS as usize) {
            if let Err(e) = round(source, seed, &mut tally) {
                wrong.push(format!("seed {seed}: {e}"));
            }
        }
        (tally, wrong)
    };
    let results: Vec<_> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..THREADS).map(|t| scope.spawn(move || work(t))).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let mut sum = Tally::default();
    let mut wrong = Vec::new();
    for (tally, w) in results {
        sum.programs += tally.programs;
        sum.same += tally.same;
        sum.changed += tally.changed;
        for (why, n) in tally.other {
            *sum.other.entry(why).or_default() += n;
        }
        wrong.extend(w);
    }
    let (same, changed) = (sum.same, sum.changed);
    println!("{} programs, {same} runs on the same path", sum.programs);
    println!("{changed} changed places, other paths: {:?}", sum.other);
    let some = wrong[..wrong.len().min(5)].join("\n");
    assert!(wrong.is_empty(), "{} are wrong:\n{some}", wrong.len());
    assert!(same > 10_000 && changed > 100_000);
    for why in reasons {
        assert!(sum.other.contains_key(*why), "no run violates {why}");
    }
}

#[test]
fn terms_predict_runs_with_other_inputs() {
    let source = Source { generate, choose };
    let reasons = [
        "LoadAddress",
        "StoreAddress",
        "Branch",
        "Target",
        "Operand",
        "Fault(DivideError)",
    ];

    check_programs(&source, &reasons);
}

#[test]
fn aarch64_terms_predict_runs_with_other_inputs() {
    let source = Source {
        generate: aarch64::generate,
        choose: aarch64::choose,
    };
    let reasons = [
        "LoadAddress",
        "StoreAddress",
        "Branch",
        "Target",
        "Fault(Misaligned)",
        "Fault(StackAlignment)",
    ];

    check_programs(&source, &reasons);
}
