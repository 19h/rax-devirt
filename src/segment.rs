//! The effect of one stretch of a program, for many start states at once.
//!
//! A [`Segment`] runs from a [`State`] in which some places are variables and
//! all others hold the numbers of that state. Its result holds for every start
//! state that has the same numbers in the other places and for which the
//! conditions of the segment are true: such a run executes the same
//! instructions and ends as the terms say.
//!
//! Segments can be put together at a point where the state is the same apart
//! from the variables. [`crate::loops`] does that for the head of a loop.

use crate::cpu::Cpu;
use crate::exec::ExecError;
use crate::lockstep::{Failure, Lockstep};
use crate::machine::{Machine, Why};
use crate::mem::{Image, PAGE};
use crate::micro::{Family, Flag, Reg};
use crate::term::TermId;
use crate::word::BinOp;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

/// A place in the state of a program that is tracked as a whole.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Loc {
    Reg(Reg),
    Flag(Flag),
    /// The eight bytes at an address that is a multiple of eight.
    Word(u64),
}

impl std::fmt::Display for Loc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Loc::Reg(r) => write!(f, "{r}"),
            Loc::Flag(x) => write!(f, "{}", format!("{x:?}").to_lowercase()),
            Loc::Word(at) => write!(f, "[{at:#x}]"),
        }
    }
}

impl std::fmt::Debug for Loc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl Loc {
    /// Width in bits.
    pub fn width(self) -> u8 {
        if matches!(self, Loc::Flag(_)) { 1 } else { 64 }
    }

    /// Every register and flag.
    fn all_registers(family: Family) -> impl Iterator<Item = Loc> {
        let regs = family.registers().map(Loc::Reg);
        regs.chain(family.flags().iter().copied().map(Loc::Flag))
    }

    fn in_cpu(self, cpu: &Cpu) -> Option<u64> {
        match self {
            Loc::Reg(r) => Some(cpu.reg(r)),
            Loc::Flag(f) => Some(cpu.flag(f)),
            Loc::Word(_) => None,
        }
    }
}

/// Everything a program can depend on between two instructions, as numbers.
#[derive(Clone)]
pub struct State {
    pub image: Arc<Image>,
    pub cpu: Cpu,
}

impl State {
    /// The numbers that a machine holds now.
    pub fn of(machine: &Machine) -> State {
        State {
            image: Arc::new(machine.mem.to_image()),
            cpu: machine.cpu.clone(),
        }
    }

    pub fn value(&self, loc: Loc) -> u64 {
        loc.in_cpu(&self.cpu).unwrap_or_else(|| {
            let Loc::Word(at) = loc else { unreachable!() };
            let bytes = self.image.read(at, 8).expect("a word of the image");
            u64::from_le_bytes(bytes.try_into().unwrap())
        })
    }

    pub fn set(&mut self, loc: Loc, value: u64) {
        match loc {
            Loc::Reg(r) => self.cpu.set(r, value),
            Loc::Flag(f) => self.cpu.set_flag(f, value),
            Loc::Word(at) => Arc::make_mut(&mut self.image)
                .write(at, &value.to_le_bytes())
                .expect("a word of the image"),
        }
    }

    /// Places outside `except` in which a machine that runs the same program
    /// holds another number, apart from the instruction pointer. With `quick`,
    /// memory is only looked at if the registers do not differ.
    pub fn differences(&self, machine: &Machine, except: &BTreeSet<Loc>, quick: bool) -> Vec<Loc> {
        let mut out: Vec<Loc> = Loc::all_registers(self.cpu.family)
            .filter(|l| l.in_cpu(&self.cpu) != l.in_cpu(&machine.cpu))
            .filter(|l| !except.contains(l))
            .collect();
        if quick && !out.is_empty() {
            return out;
        }
        let mut pages: Vec<u64> = self.image.pages().iter().map(|page| page.0).collect();

        // Of distant memory, the image holds only what was stored to before.
        if !self.image.distant_ranges().is_empty() {
            pages.extend(machine.mem.changeable_pages());
            pages.sort_unstable();
            pages.dedup();
        }

        for addr in pages {
            let ours = self.image.page_bytes(addr).expect("the same program");
            let theirs = machine.mem.page_bytes(addr).expect("the same program");
            if ours == theirs {
                continue;
            }
            for at in (0..PAGE).step_by(8) {
                let loc = Loc::Word(addr + at as u64);
                if ours[at..at + 8] != theirs[at..at + 8] && !except.contains(&loc) {
                    out.push(loc);
                }
            }
        }
        out
    }

    /// Both sides at this state, with `vars` as variables, in this order.
    pub fn start(&self, vars: &BTreeSet<Loc>) -> Result<Lockstep, ExecError> {
        let mut lockstep = Lockstep::new(self.image.clone(), self.cpu.clone())?;
        for &loc in vars {
            symbolize(&mut lockstep.machine, loc);
        }
        Ok(lockstep)
    }
}

/// The path depends on the start state: this one-bit term must be 1.
#[derive(Clone, Copy, Debug)]
pub struct Condition {
    pub term: TermId,
    pub why: Why,
    /// Where in the segment, from 0, and in the program.
    pub step: u64,
    pub pc: u64,
}

/// A finished run. Variables that the run started with are the first ones of
/// the graph, in the order in which they were made.
pub struct Segment {
    pub machine: Machine,
    pub conditions: Vec<Condition>,
    /// The places that depend on a variable at the end.
    pub after: BTreeMap<Loc, TermId>,
}

#[derive(Debug, thiserror::Error)]
pub enum SegmentError {
    #[error(transparent)]
    Exec(#[from] ExecError),
    #[error(transparent)]
    Failure(#[from] Failure),
    #[error("no end after {0} instructions")]
    NoEnd(u64),
    #[error("the terms are wrong: {0}")]
    Audit(String),
}

impl Segment {
    /// Run until `done` says so, which is asked before every instruction.
    pub fn run(
        mut lockstep: Lockstep,
        limit: u64,
        done: impl FnMut(&mut Machine) -> bool,
    ) -> Result<Segment, SegmentError> {
        if !lockstep.run_with(limit, done)? {
            return Err(SegmentError::NoEnd(limit));
        }
        lockstep.compare_memory()?;
        let mut machine = lockstep.machine;
        machine.audit().map_err(SegmentError::Audit)?;
        let recorded = machine.constraints().to_vec();
        let conditions = recorded
            .into_iter()
            .map(|c| {
                let g = &mut machine.graph;
                let value = g.constant(g.width(c.term), c.value);
                Condition {
                    term: g.bin(BinOp::Eq, c.term, value),
                    why: c.why,
                    step: c.step,
                    pc: c.pc,
                }
            })
            .collect();
        Ok(Segment {
            after: symbolic_places(&mut machine),
            conditions,
            machine,
        })
    }

    /// Term of a place at the end. If nothing there depends on a variable it
    /// is a constant.
    pub fn result(&mut self, loc: Loc) -> TermId {
        if let Some(&t) = self.after.get(&loc) {
            return t;
        }
        let machine = &mut self.machine;
        let value = loc.in_cpu(&machine.cpu).unwrap_or_else(|| {
            let Loc::Word(at) = loc else { unreachable!() };
            machine.mem.load(at, 8).expect("a word of the image")
        });
        machine.graph.constant(loc.width(), value)
    }
}

/// Make a place an input that has the value the place holds.
fn symbolize(machine: &mut Machine, loc: Loc) {
    let name = loc.to_string();
    match loc {
        Loc::Reg(r) => {
            let made = machine.symbolize_regs(&name, &[r], 8);
            made.expect("one register has one value");
        }
        Loc::Flag(f) => {
            let term = machine.input(name, 1, machine.cpu.flag(f));
            machine.set_flag_term(f, Some(term));
        }
        Loc::Word(at) => {
            let made = machine.symbolize_mem(&name, at, 8);
            made.expect("a program can only change what it can write");
        }
    }
}

/// Every place that has a term.
fn symbolic_places(machine: &mut Machine) -> BTreeMap<Loc, TermId> {
    let mut out = BTreeMap::new();
    for loc in Loc::all_registers(machine.cpu.family) {
        let term = match loc {
            Loc::Reg(r) => machine.reg_term(r),
            Loc::Flag(f) => machine.flag_term(f),
            Loc::Word(_) => unreachable!(),
        };
        out.extend(term.map(|t| (loc, t)));
    }
    let bytes = machine.mem.symbolic_bytes();
    let mut words: Vec<u64> = bytes.iter().map(|&(addr, ..)| addr & !7).collect();
    words.dedup();
    for at in words {
        let term = machine.mem.load_term(&mut machine.graph, at, 8);
        out.insert(Loc::Word(at), term.expect("one of its bytes has a term"));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::{CODE, DATA, program};
    use crate::word::UnOp;

    /// `mov [rsi + 5], di; add rax, rdi; jc e; inc rcx; e: nop`
    const SAMPLE: [u8; 13] = [
        0x66, 0x89, 0x7e, 0x05, 0x48, 0x01, 0xf8, 0x72, 0x03, 0x48, 0xff, 0xc1, 0x90,
    ];

    fn state() -> State {
        let fixture = program(&SAMPLE, 0x1234);
        State::of(&Lockstep::of(&fixture).unwrap().machine)
    }

    #[test]
    fn places_in_a_state() {
        let mut s = state();
        let places = [
            (Loc::Reg(Reg::RDI), 0x1234, "rdi"),
            (Loc::Flag(Flag::Cf), 0, "cf"),
            (Loc::Word(DATA + 8), 0, "[0x500008]"),
        ];
        for (loc, value, name) in places {
            assert_eq!((s.value(loc), loc.to_string()), (value, name.to_string()));
        }
        let before = s.clone();
        let vars = BTreeSet::from(places.map(|(loc, ..)| loc));
        s.set(Loc::Flag(Flag::Cf), 1);
        s.set(Loc::Word(DATA + 8), 77);
        s.set(Loc::Reg(Reg::RDI), 5);
        assert_eq!(places.map(|(loc, ..)| s.value(loc)), [5, 1, 77]);
        // The other state is not changed with it.
        assert_eq!(before.value(Loc::Word(DATA + 8)), 0);

        let run = s.start(&BTreeSet::new()).unwrap();
        let none = BTreeSet::new();
        let all = before.differences(&run.machine, &none, false);
        assert_eq!(all.into_iter().collect::<BTreeSet<_>>(), vars);
        assert!(before.differences(&run.machine, &vars, false).is_empty());
        // Only the registers, because they differ.
        let quick = before.differences(&run.machine, &none, true);
        assert_eq!(quick.len(), 2);
        let registers = BTreeSet::from([Loc::Reg(Reg::RDI), Loc::Flag(Flag::Cf)]);
        let quick = before.differences(&run.machine, &registers, true);
        assert_eq!(quick, [Loc::Word(DATA + 8)]);
    }

    #[test]
    fn the_effect_of_a_segment() {
        let s = state();
        let vars = BTreeSet::from([Loc::Reg(Reg::RAX), Loc::Reg(Reg::RDI)]);
        let end = CODE + SAMPLE.len() as u64 - 1;
        let run = s.start(&vars).unwrap();
        let mut segment = Segment::run(run, 100, |m| m.cpu.pc == end).unwrap();
        // The two bytes at DATA + 5 are in one word, those at + 7 are not.
        let words: Vec<Loc> = segment.after.keys().copied().collect();
        assert!(words.contains(&Loc::Word(DATA)));
        assert!(!words.contains(&Loc::Word(DATA + 8)));
        assert!(!words.contains(&Loc::Reg(Reg::RCX)));

        let sum = segment.result(Loc::Reg(Reg::RAX));
        let word = segment.result(Loc::Word(DATA));
        let one = segment.result(Loc::Reg(Reg::RCX));
        let far = segment.result(Loc::Word(DATA + 8));
        let [jump] = segment.conditions[..] else {
            panic!("{:?}", segment.conditions);
        };
        assert_eq!((jump.why, jump.step, jump.pc), (Why::Branch, 2, CODE + 7));
        let g = &mut segment.machine.graph;
        assert_eq!((g.as_const(one), g.as_const(far)), (Some(1), Some(0)));
        // The variables come in the order of the places: rax, rdi.
        let got = g.eval(&[sum, word, jump.term], &[1000, 0xabcd]).unwrap();
        assert_eq!(got, [1000 + 0xabcd, 0xabcd << 40, 1]);
        let got = g.eval(&[jump.term], &[u64::MAX, 1]).unwrap();
        assert_eq!(got, [0]);
        // The condition is the opposite of the carry.
        let carry = g.bin(BinOp::Ult, sum, sum);
        assert_eq!(g.as_const(carry), Some(0));
        let not = g.un(UnOp::Not, jump.term);
        assert_eq!(g.eval(&[not], &[u64::MAX, 1]).unwrap(), [1]);
    }

    /// A term with another value than the number beside it ends the run, and so
    /// does a byte that differs from RAX's.
    #[test]
    fn a_segment_is_checked_at_its_end() {
        let mut run = state().start(&BTreeSet::new()).unwrap();
        let wrong = run.machine.input("wrong", 64, 1);
        run.machine.set_reg_term(Reg::RAX, Some(wrong));
        let error = Segment::run(run, 1, |_| true).err().unwrap();
        assert!(matches!(error, SegmentError::Audit(_)), "{error}");

        let mut run = state().start(&BTreeSet::new()).unwrap();
        run.machine.mem.store(DATA + 0x105, 1, 7).unwrap();
        let error = Segment::run(run, 1, |_| true).err().unwrap();
        assert!(matches!(error, SegmentError::Failure(_)), "{error}");
        assert!(error.to_string().contains("memory differs at 0x500105"));
    }

    #[test]
    fn a_difference_in_any_byte_is_found() {
        let before = state();
        let none = BTreeSet::new();
        for byte in 0..8 {
            let mut other = before.clone();
            let word = Loc::Word(DATA + 16);
            other.set(word, 0x80 << (8 * byte));
            let run = other.start(&none).unwrap();
            let found = before.differences(&run.machine, &none, false);
            assert_eq!(found, [word], "byte {byte}");
        }
    }

    /// `cmp rdi, 5; jne e; nop; e:`: after the branch rdi is 5, and nothing
    /// depends on a variable any more.
    #[test]
    fn a_place_that_a_condition_fixes_is_a_number() {
        let fixture = program(&[0x48, 0x83, 0xff, 0x05, 0x75, 0x01, 0x90, 0x90], 5);
        let start = State::of(&Lockstep::of(&fixture).unwrap().machine);
        let run = start.start(&BTreeSet::from([Loc::Reg(Reg::RDI)])).unwrap();
        let stop = fixture.manifest.stop;
        let segment = Segment::run(run, 10, |m| m.cpu.pc == stop).unwrap();
        assert_eq!(segment.conditions.len(), 1);
        assert_eq!(segment.after, BTreeMap::new());
    }

    #[test]
    fn a_segment_needs_an_end() {
        let run = state().start(&BTreeSet::new()).unwrap();
        let error = Segment::run(run, 3, |m| m.cpu.pc == 0).err().unwrap();
        assert!(matches!(error, SegmentError::NoEnd(3)), "{error}");
    }
}
