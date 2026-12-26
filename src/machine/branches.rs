//! Random programs with short branches and tables. The terms of one run must
//! give what RAX computes for other inputs, whichever way the branches go.
//! Some of the programs change their own code, and some runs end in the middle
//! of the program, which can be in a block that they have skipped before.

use super::*;
use crate::lift::tests::Rng;
use crate::lockstep::{Failure, Lockstep, What};
use crate::mem::Prot;
use crate::term::LeafKind;

const CODE: u64 = 0x40_0000;
const DATA: u64 = 0x60_0000;
/// Offsets in the data: a few words that programs store to, a table that they
/// index with a byte, how many rounds are left, and where the stack starts.
const TABLE: u32 = 0x400;
const ROUNDS: u32 = 0x900;
const STACK: u64 = 0xc00;
const PAGE: u64 = 0x1000;
const RSP: Reg = Reg::RSP;
const INPUTS: [Reg; 3] = [Reg::gpr(3), Reg::gpr(7), Reg::gpr(8)];
/// The registers that programs compute with. RSI points to the data.
const FREE: [u8; 14] = [0, 1, 2, 3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// What is at some place in the code.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mark {
    /// The start of an instruction.
    Start,
    /// A byte of an operand. With any other value the instruction is as good.
    Operand,
    /// `mov byte [rip + x], value` without its x, which is the way to an
    /// operand.
    Patch,
}

struct Program {
    rng: Rng,
    code: Vec<u8>,
    marks: Vec<(Mark, usize)>,
    /// The program changes its own code.
    patches: bool,
}

impl Program {
    fn mark(&mut self, mark: Mark) {
        self.marks.push((mark, self.code.len()));
    }

    fn marked(&self, mark: Mark) -> Vec<usize> {
        let all = self.marks.iter().filter(|m| m.0 == mark);
        all.map(|m| m.1).collect()
    }

    /// Bytes of an operand.
    fn operand(&mut self, bytes: &[u8]) {
        for &byte in bytes {
            self.mark(Mark::Operand);
            self.code.push(byte);
        }
    }

    fn below(&mut self, n: u64) -> u64 {
        self.rng.below(n)
    }

    fn one_of(&mut self, all: &[u8]) -> u8 {
        all[self.below(all.len() as u64) as usize]
    }

    fn bytes(&mut self, bytes: &[u8]) {
        self.code.extend(bytes);
    }

    /// An instruction with two registers.
    fn two(&mut self, wide: bool, op: &[u8], reg: u8, other: u8) {
        self.bytes(&[0x40 | (wide as u8) << 3 | (reg >> 3) << 2 | other >> 3]);
        self.bytes(op);
        self.bytes(&[0xc0 | (reg & 7) << 3 | other & 7]);
    }

    /// An instruction with a register and `[rsi + index + offset]`.
    fn memory(&mut self, wide: bool, op: &[u8], reg: u8, index: Option<u8>, offset: u32) {
        // RSP in the place of an index stands for none.
        let x = index.unwrap_or(4);
        self.bytes(&[0x40 | (wide as u8) << 3 | (reg >> 3) << 2 | (x >> 3) << 1]);
        self.bytes(op);
        self.bytes(&[0x84 | (reg & 7) << 3, (x & 7) << 3 | 6]);
        self.bytes(&offset.to_le_bytes());
    }

    fn instruction(&mut self) {
        self.mark(Mark::Start);
        if self.patches && self.below(8) == 0 {
            self.mark(Mark::Patch);
            self.bytes(&[0xc6, 0x05, 0, 0, 0, 0]);
            let value = self.rng.next() as u8;
            return self.operand(&[value]);
        }
        let (a, b) = (self.one_of(&FREE), self.one_of(&FREE));
        let wide = self.below(2) == 0;
        let word = self.below(0x20) as u32;
        let cond = self.below(16) as u8;
        match self.below(20) {
            0..=5 => {
                let op = self.one_of(&[0x01, 0x29, 0x21, 0x09, 0x31, 0x89]);
                self.two(wide, &[op], a, b);
            }
            6 => {
                let op = self.one_of(&[0x39, 0x85]);
                self.two(wide, &[op], a, b);
            }
            7 => {
                // Shifts and rotations leave some flags undefined.
                let (kind, count) = (self.one_of(&[0, 1, 4, 5, 7]), self.below(66) as u8);
                self.two(wide, &[0xc1], kind, b);
                self.operand(&[count]);
            }
            8 => self.two(wide, &[0x0f, 0xaf], a, b),
            9 => self.two(false, &[0x0f, 0x90 | cond], 0, b),
            10 => self.two(wide, &[0x0f, 0x40 | cond], a, b),
            11..=13 => {
                let op = self.one_of(&[0x88, 0x89]);
                self.memory(wide, &[op], a, None, word);
            }
            14 => self.memory(wide, &[0x8b], a, None, word),
            15..=17 => {
                self.two(false, &[0x0f, 0xb6], a, b);
                self.memory(wide, &[0x8b], a, Some(a), TABLE);
            }
            18 => {
                self.bytes(&[0x40 | a >> 3, 0xb8 | a & 7]);
                let value = self.rng.next() as u32;
                self.operand(&value.to_le_bytes());
            }
            _ => self.rare(a, b),
        }
    }

    /// Something that makes a branch around it a condition of the path, or that
    /// spoils a table.
    fn rare(&mut self, a: u8, b: u8) {
        match self.below(7) {
            0 => {
                // A store whose address depends on an input.
                self.two(false, &[0x0f, 0xb6], a, b);
                self.memory(true, &[0x89], b, Some(a), 0x100);
            }
            1 | 2 => {
                // xor edx, edx; mov eax, a; or b, 1; div b
                let b = 8 | b;
                self.two(false, &[0x31], 2, 2);
                self.two(false, &[0x89], a, 0);
                if self.below(3) > 0 {
                    self.two(false, &[0x83], 1, b);
                    self.bytes(&[1]);
                }
                self.two(false, &[0xf7], 6, b);
            }
            3 => {
                let at = TABLE + self.below(0x100) as u32;
                self.memory(false, &[0x89], a, None, at);
            }
            // push, pop, jmp +0
            4 => self.bytes(&[0x50 | a & 7]),
            5 => {
                let to = self.one_of(&[0, 1, 2, 3, 5, 7]);
                self.bytes(&[0x58 | to]);
            }
            _ => self.bytes(&[0xeb, 0]),
        }
    }

    /// A question about few bits, and a jump over what `depth` allows.
    fn branch(&mut self, depth: u32) {
        self.mark(Mark::Start);
        let (a, b) = (self.one_of(&FREE), self.one_of(&FREE));
        let bit = self.below(8) as u8;
        let mut cond = self.below(2) as u8;
        match self.below(4) {
            0 => {
                // bt a, bit; jc or jnc
                self.two(false, &[0x0f, 0xba], 4, a);
                self.bytes(&[bit]);
                cond |= 2;
            }
            1 | 2 => {
                // test a, 1 << bit; je or jne
                self.two(false, &[0xf7], 0, a);
                self.bytes(&(1u32 << bit).to_le_bytes());
                cond |= 4;
            }
            _ => {
                self.two(true, &[0x39], a, b);
                cond = self.below(16) as u8;
            }
        }
        let before = std::mem::take(&mut self.code);
        let marks = self.marks.len();
        for _ in 0..self.below(7) {
            if depth > 0 && self.below(8) == 0 {
                self.branch(depth - 1);
            } else {
                self.instruction();
            }
        }
        let block = std::mem::replace(&mut self.code, before);
        match i8::try_from(block.len()) {
            Ok(n) => self.bytes(&[0x70 | cond, n as u8]),
            Err(_) => {
                self.bytes(&[0x0f, 0x80 | cond]);
                self.bytes(&(block.len() as u32).to_le_bytes());
            }
        }
        let start = self.code.len();
        self.marks[marks..].iter_mut().for_each(|m| m.1 += start);
        self.bytes(&block);
    }

    fn new(seed: u64) -> Program {
        let mut program = Program {
            rng: Rng(seed),
            code: Vec::new(),
            marks: Vec::new(),
            patches: false,
        };
        program.patches = program.below(4) == 0;
        // Most registers start with an input that is rotated.
        for reg in FREE {
            if program.below(4) > 0 {
                let input = program.one_of(&INPUTS.map(|input| input.0 as u8));
                program.two(true, &[0x89], input, reg);
                let count = program.below(64) as u8;
                program.two(true, &[0xc1], 0, reg);
                program.bytes(&[count]);
            }
        }
        let head = program.code.len();
        for _ in 0..4 + program.below(10) {
            for _ in 0..program.below(3) {
                program.instruction();
            }
            program.branch(1);
        }
        // dec dword [rsi + ROUNDS]; jnz head; end: jmp end
        program.bytes(&[0xff, 0x8e]);
        program.bytes(&ROUNDS.to_le_bytes());
        let back = head as i32 - (program.code.len() as i32 + 6);
        program.bytes(&[0x0f, 0x85]);
        program.bytes(&back.to_le_bytes());
        program.bytes(&[0xeb, 0xfe]);
        let operands = program.marked(Mark::Operand);
        for at in program.marked(Mark::Patch) {
            let to = operands[program.below(operands.len() as u64) as usize];
            let way = to as i32 - (at as i32 + 7);
            program.code[at + 2..at + 6].copy_from_slice(&way.to_le_bytes());
        }
        program
    }

    /// The instruction after the last round.
    fn end(&self) -> u64 {
        CODE + self.code.len() as u64 - 2
    }

    /// Both sides before the first instruction.
    fn start(&self, data: &[u8], inputs: [u64; 3]) -> Lockstep {
        let mut image = Image::new();
        let prot = Prot {
            write: self.patches,
            exec: true,
        };
        image.map_zero(CODE, PAGE, prot);
        image.map_zero(DATA, PAGE, Prot::DATA);
        image.write(CODE, &self.code).unwrap();
        image.write(DATA, data).unwrap();
        let mut cpu = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        cpu.set(Reg::RSI, DATA);
        cpu.set(RSP, DATA + STACK);
        for (reg, value) in INPUTS.into_iter().zip(inputs) {
            cpu.set(reg, value);
        }
        Lockstep::new(Arc::new(image), cpu).unwrap()
    }
}

/// Everything that a program can leave behind: registers, flags, and memory in
/// words of eight bytes.
fn numbers(machine: &mut Machine) -> Vec<u64> {
    let mut out: Vec<u64> = (0..16).map(|n| machine.cpu.reg(Reg::gpr(n))).collect();
    out.extend(Flag::X86.map(|flag| machine.cpu.flag(flag)));
    out.extend(words().map(|at| machine.mem.load(at, 8).unwrap()));
    out
}

/// A term for each of the same places.
fn terms(machine: &mut Machine) -> Vec<TermId> {
    let numbers = numbers(machine);
    let mut terms: Vec<Option<TermId>> = (0..16).map(|n| machine.reg_term(Reg::gpr(n))).collect();
    terms.extend(Flag::X86.map(|flag| machine.flag_term(flag)));
    terms.extend(words().map(|at| machine.mem.load_term(&mut machine.graph, at, 8)));
    let width = |i: usize| if (16..23).contains(&i) { 1 } else { 64 };
    let all = terms.into_iter().zip(numbers).enumerate();
    all.map(|(i, (term, n))| term.unwrap_or_else(|| machine.graph.constant(width(i), n)))
        .collect()
}

fn words() -> impl Iterator<Item = u64> {
    let page = |start| (start..start + PAGE).step_by(8);
    page(DATA).chain(page(CODE))
}

#[derive(Default, Debug)]
struct Tally {
    programs: usize,
    /// Those of them that change their code, those that end before the last
    /// instruction, and those that are cut into pieces.
    special: [usize; 3],
    /// Branches that were merged, in runs that skip the block and others.
    merged: [u64; 2],
    lookups: u64,
    /// Conditions of each kind that stayed.
    branches: usize,
    others: usize,
    /// Other inputs that fulfill all conditions, and those that do not.
    cases: [usize; 2],
    /// Places compared for them, and places that depend on something undefined.
    compared: usize,
    undefined: usize,
    /// Cases in which RAX executed another number of instructions.
    other_ways: usize,
}

fn compare_with_other_inputs(seed: u64, tally: &mut Tally) {
    let mut program = Program::new(seed);
    let mut data: Vec<u8> = (0..PAGE).map(|_| program.rng.next() as u8).collect();
    let rounds = 1 + program.below(3) as u32;
    data[ROUNDS as usize..][..4].copy_from_slice(&rounds.to_le_bytes());
    // Few distinct values, so that comparisons go both ways.
    let small = |rng: &mut Rng| match rng.below(3) {
        0 => rng.below(4),
        1 => rng.below(0x100),
        _ => rng.next(),
    };
    let mut inputs = || [(); 3].map(|_| small(&mut program.rng));
    let first = inputs();
    let others: Vec<[u64; 3]> = (0..12).map(|_| inputs()).collect();
    let merge = [2, 4, 64][program.below(3) as usize];
    let lookups = program.below(4) > 0;
    let end = program.end();
    let starts = program.marked(Mark::Start);
    let stop = match program.below(3) {
        0 => CODE + starts[program.below(starts.len() as u64) as usize] as u64,
        _ => end,
    };
    let limit = 1000;
    let part = match program.below(4) {
        0 => 1 + program.below(20),
        _ => limit,
    };

    let mut lockstep = program.start(&data, first);
    let machine = &mut lockstep.machine;
    machine.policy = Policy { lookups, merge };
    if program.below(3) == 0 {
        machine.compact_from(64);
    }
    for reg in INPUTS {
        machine.symbolize_regs("x", &[reg], 8).unwrap();
    }
    let mut ways = [0; 2];
    let (mut before, mut inside) = (0, false);
    // A branch is merged only when the next instruction is due, so this sees
    // whether the run was in the block.
    let mut count = |m: &Machine| {
        let merged = m.counts().merged;
        ways[inside as usize] += merged - before;
        before = merged;
        inside = m.fork.as_ref().is_some_and(|f| f.stage == Stage::Inside);
    };
    let ran = loop {
        let left = limit - lockstep.machine.step;
        match lockstep.run_and_watch(stop, part.min(left), |_, m| count(m)) {
            Ok(false) if lockstep.machine.step < limit => {}
            ran => break ran,
        }
    };
    count(&lockstep.machine);
    match ran {
        Ok(true) => {}
        // This input does not lead there.
        Ok(false) if stop != end => return,
        Ok(false) => panic!("{seed:#x}: no end"),
        // The program divides by zero.
        Err(Failure {
            what: What::Exec(_),
            ..
        }) => return,
        Err(failure) => panic!("{seed:#x}: {failure}"),
    }
    lockstep.compare_memory().unwrap();
    let machine = &mut lockstep.machine;
    if let Err(error) = machine.audit() {
        panic!("{seed:#x}: {error}");
    }
    tally.programs += 1;
    let special = [program.patches, stop != end, part < limit];
    for (sum, special) in tally.special.iter_mut().zip(special) {
        *sum += special as usize;
    }
    tally.merged[0] += ways[0];
    tally.merged[1] += ways[1];
    tally.lookups += machine.counts().lookups;
    assert!(lookups || machine.counts().lookups == 0);
    for c in machine.constraints() {
        match c.why {
            Why::Branch => tally.branches += 1,
            _ => tally.others += 1,
        }
    }

    let terms = terms(machine);
    let graph = &machine.graph;
    let free = |term: TermId| {
        let input = |leaf| matches!(graph.leaf_info(leaf).kind, LeafKind::Input(_));
        graph.support([term]).into_iter().all(input)
    };
    let defined: Vec<bool> = terms.iter().map(|&t| free(t)).collect();
    if machine.constraints().iter().any(|c| !free(c.term)) {
        return;
    }
    let conditions: Vec<TermId> = machine.constraints().iter().map(|c| c.term).collect();
    let steps = machine.step;
    for other in others {
        let mut values = machine.values().to_vec();
        values[..3].copy_from_slice(&other);
        let assumed = graph.eval(&conditions, &values);
        let holds = match &assumed {
            Ok(got) => machine
                .constraints()
                .iter()
                .zip(got)
                .all(|(c, v)| c.value == *v),
            // Only a load that a condition excludes can fail.
            Err(_) => false,
        };
        let mut fresh = program.start(&data, other);
        tally.cases[!holds as usize] += 1;
        if !holds {
            continue;
        }
        let ran = fresh.run(stop, limit);
        assert!(matches!(ran, Ok(true)), "{seed:#x} {first:x?} {other:x?}");
        tally.other_ways += (fresh.machine.step != steps) as usize;
        let want = numbers(&mut fresh.machine);
        let got = graph.eval(&terms, &values).unwrap();
        for i in 0..want.len() {
            if !defined[i] {
                tally.undefined += 1;
                continue;
            }
            tally.compared += 1;
            let (got, want) = (got[i], want[i]);
            assert_eq!(got, want, "{seed:#x}: place {i}, {first:x?} {other:x?}");
        }
    }
}

/// For each of eight threads.
const PROGRAMS: u64 = 1000;

#[test]
fn merged_branches_predict_other_inputs() {
    let threads = 8;
    let tallies: Vec<Tally> = std::thread::scope(|s| {
        let work = |n: u64| {
            let mut tally = Tally::default();
            for i in 0..PROGRAMS {
                compare_with_other_inputs(n << 32 | i, &mut tally);
            }
            tally
        };
        let running: Vec<_> = (0..threads).map(|n| s.spawn(move || work(n))).collect();
        running.into_iter().map(|t| t.join().unwrap()).collect()
    });
    for tally in &tallies {
        println!("{tally:?}");
    }
    let sum = |f: fn(&Tally) -> usize| tallies.iter().map(f).sum::<usize>();
    assert!(sum(|t| t.special[0]) > 1000);
    assert!(sum(|t| t.special[1]) > 1000);
    assert!(sum(|t| t.special[2]) > 1000);
    assert!(sum(|t| t.merged[0] as usize) > 1000);
    assert!(sum(|t| t.merged[1] as usize) > 1000);
    assert!(sum(|t| t.lookups as usize) > 1000);
    assert!(sum(|t| t.branches) > 500 && sum(|t| t.others) > 100);
    assert!(sum(|t| t.cases[0]) > 2000 && sum(|t| t.other_ways) > 1000);
    assert!(sum(|t| t.compared) > 100 * sum(|t| t.cases[0]));
}
