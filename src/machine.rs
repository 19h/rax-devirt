//! Runs [`Micro`] programs on numbers and on terms at the same time.
//!
//! Every place in the state holds a number, the one it has in this run. A place
//! that depends on a free variable also has a term, and evaluating the term
//! with the values the variables have in this run gives that number. Work on
//! terms is only done where there is one, so code that no variable reaches runs
//! on numbers alone.
//!
//! The run follows one path. Where the path depends on a term, because the term
//! is an address, a branch condition or a divisor, the machine records a
//! [`Constraint`]: the results hold for every assignment that satisfies all of
//! them.
//!
//! Flags are computed as numbers at once, but as terms only when something
//! reads them, because nearly all flags are overwritten first.
//!
//! A [`Policy`] makes the results hold for more assignments in two cases. A
//! load from a table that the run never writes can stay a lookup, whatever the
//! index. And a branch over a few instructions does not have to be a condition:
//! the machine finds out what both ways do and keeps `condition ? this : that`
//! for every place where they differ. That is only right if both ways go on to
//! the instruction after the block, so a branch stays a condition if the run
//! may end in the block or if the block may change code.

use crate::cpu::Cpu;
use crate::exec::Access;
use crate::float::{Calculation, Mode};
use crate::mem::{Denied, Image, Memory};
use crate::micro::{Family, Fault, Flag, Flow, Micro, Place, Reg, Tmp, Uop};
use crate::polynomial;
use crate::term::{Graph, LeafId, Node, Rom, TermId};
use crate::word::{self, BinOp, FlagRule, TerOp, UnOp};
use rustc_hash::{FxHashMap, FxHashSet};
use std::sync::Arc;

/// Why the path depends on a term.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Why {
    LoadAddress,
    StoreAddress,
    /// Condition of a conditional branch.
    Branch,
    /// Target of an indirect transfer.
    Target,
    /// The instruction completes only under this condition.
    Fault(Fault),
    /// The instruction was translated for this operand only.
    Operand,
}

/// This run is on the path where `term` equals `value`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Constraint {
    pub step: u64,
    pub pc: u64,
    pub why: Why,
    pub term: TermId,
    pub value: u64,
}

/// Keep these address equalities for the audit without using them to
/// specialize the rest of the computation. A caller that wants to relax
/// them must account for every access that might observe the moving cell.
pub(crate) struct DeferredAddress {
    pub input: LeafId,
    pub constraints: Vec<usize>,
}

/// When the machine follows more than the one path of this run. By default
/// never.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    /// Keep a load as a lookup in the initial image if its address is always
    /// in the image and nothing it can read was written.
    pub lookups: bool,
    /// Most instructions that a branch may skip to be merged with the path that
    /// does not skip them. Nothing is merged in a run whose end is not an
    /// address, see [`Lockstep::run_with`](crate::lockstep::Lockstep::run_with).
    pub merge: usize,
}

/// What a [`Policy`] has led to.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    /// Loads that stayed lookups.
    pub lookups: u64,
    /// Branches that are no condition.
    pub merged: u64,
}

/// Why an instruction did not complete.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Stop {
    #[error(transparent)]
    Memory(#[from] Denied),
    #[error("{0:?}")]
    Fault(Fault),
}

/// The symbolic side of a temporary.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sym {
    /// It is only a number.
    None,
    Term(TermId),
    /// Left undefined by the current instruction. Most of these are never
    /// looked at, so the variable is made at the first use.
    Undefined(Place),
}

impl Sym {
    fn of(term: Option<TermId>) -> Sym {
        term.map_or(Sym::None, Sym::Term)
    }
}

/// A number and the term it is the value of, if there is one.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Val {
    num: u64,
    term: Option<TermId>,
}

/// The symbolic side of a flag.
#[derive(Clone, Copy, PartialEq, Eq)]
enum FlagSym {
    None,
    Term(TermId),
    /// Left undefined by the instruction at this step.
    Undefined(u64),
    /// Not computed yet.
    Rule {
        rule: FlagRule,
        w: u8,
        a: Val,
        b: Val,
        c: Val,
    },
}

/// Registers and flags at some moment.
struct Registers {
    cpu: Cpu,
    regs: [Option<TermId>; Reg::COUNT],
    flags: [FlagSym; Flag::ALL.len()],
}

/// How far the machine is with a branch that it may merge.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stage {
    /// The branch was executed, and nothing is decided about it.
    Open,
    /// The run is in the block that the branch can skip.
    Inside,
    /// The run skips the block. The machine executes it on its own.
    Aside,
}

/// A branch over a block of instructions, and the state at the branch.
pub(crate) struct Fork {
    pub(crate) stage: Stage,
    /// The condition to record if the two ways are not merged. Its value is 1
    /// if the run skips the block.
    branch: Constraint,
    /// The first instruction of the block, and the first after it.
    pub(crate) block: (u64, u64),
    before: Registers,
    counts: Counts,
    /// The block depends on a condition of its own.
    failed: bool,
}

/// Most temporaries that one instruction can have.
pub(crate) const MAX_TMPS: usize = 512;

pub struct Machine {
    pub cpu: Cpu,
    pub mem: Memory,
    pub graph: Graph,
    /// Instructions executed so far. While one executes, its number from 0.
    pub step: u64,
    /// Data accesses of the last instruction, in order.
    pub accesses: Vec<Access>,
    pub policy: Policy,
    pub(crate) deferred: Option<DeferredAddress>,
    counts: Counts,
    pub(crate) fork: Option<Box<Fork>>,
    /// Where the run is to end, if that is an address.
    pub(crate) stop: Option<u64>,
    /// The blocks that were merged since the run was last where it was to end.
    merged: FxHashSet<(u64, u64)>,
    /// What the path depends on. No constraint follows from earlier ones just
    /// by replacing terms with their values, unless there are so many terms in
    /// the state that this is done late, see `news_at`.
    constraints: Vec<Constraint>,
    /// Terms that have one value whenever the constraints hold.
    facts: FxHashMap<TermId, u64>,
    /// The facts that the state does not make use of yet.
    news: Vec<(TermId, u64)>,
    /// They are used at this step at the earliest.
    news_at: u64,
    regs: [Option<TermId>; Reg::COUNT],
    flags: [FlagSym; Flag::ALL.len()],
    /// Value of each free variable in this run.
    pub(crate) values: Vec<u64>,
    nums: Box<[u64; MAX_TMPS]>,
    syms: Box<[Sym; MAX_TMPS]>,
    /// Graph size below which nothing is dropped.
    compact_from: usize,
    /// Graph size at which unused terms are dropped next.
    compact_at: usize,
}

const COMPACT_FROM: usize = 1 << 20;

/// Why a place cannot become an input.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum InputError {
    #[error(transparent)]
    Memory(#[from] Denied),
    #[error("input {name:?} is in {first} and in {other}, which hold different values")]
    Differ {
        name: String,
        first: Reg,
        other: Reg,
    },
}

/// Registers declared as copies of an input must agree on exactly the bits
/// that are about to become symbolic. Their upper bits remain independent.
pub(crate) fn register_input(
    cpu: &Cpu,
    name: &str,
    registers: &[Reg],
    width: u8,
) -> Result<u64, InputError> {
    let first = registers[0];
    let mask = word::mask(width);
    let value = cpu.reg(first) & mask;

    for &other in &registers[1..] {
        if cpu.reg(other) & mask != value {
            return Err(InputError::Differ {
                name: name.into(),
                first,
                other,
            });
        }
    }

    Ok(value)
}

/// Why a processor cannot go on at the address that an instruction computed.
fn bad_target(family: Family, target: u64) -> Option<Fault> {
    match family {
        Family::X86 => {
            let is_canonical = word::sext64(target & word::mask(48), 48) as u64 == target;

            (!is_canonical).then_some(Fault::NonCanonical)
        }
        Family::Aarch64 => {
            let is_aligned = target.is_multiple_of(4);

            (!is_aligned).then_some(Fault::PcAlignment)
        }
    }
}

impl Machine {
    pub fn new(image: Arc<Image>, cpu: Cpu) -> Machine {
        Machine {
            cpu,
            graph: Graph::new(image.clone()),
            mem: Memory::new(image),
            step: 0,
            accesses: Vec::new(),
            policy: Policy::default(),
            deferred: None,
            counts: Counts::default(),
            fork: None,
            stop: None,
            merged: FxHashSet::default(),
            constraints: Vec::new(),
            facts: FxHashMap::default(),
            news: Vec::new(),
            news_at: 0,
            regs: [None; Reg::COUNT],
            flags: [FlagSym::None; Flag::ALL.len()],
            values: Vec::new(),
            nums: Box::new([0; MAX_TMPS]),
            syms: Box::new([Sym::None; MAX_TMPS]),
            compact_from: COMPACT_FROM,
            compact_at: COMPACT_FROM,
        }
    }

    /// Drop unused terms as soon as the graph has this many. The values of
    /// results do not depend on it, only memory use and speed. A field that is
    /// taken again after its term was dropped can have another form.
    pub fn compact_from(&mut self, nodes: usize) {
        self.compact_from = nodes;
        self.compact_at = nodes;
    }

    pub fn constraints(&self) -> &[Constraint] {
        &self.constraints
    }

    /// How often the policy made a difference.
    pub fn counts(&self) -> Counts {
        self.counts
    }

    /// Value of each free variable in this run, by [`crate::term::LeafId`].
    pub fn values(&self) -> &[u64] {
        &self.values
    }

    /// Replace all registers and flags with numbers. Memory stays as it is.
    pub fn set_cpu(&mut self, cpu: &Cpu) {
        self.cpu = cpu.clone();
        self.regs = [None; Reg::COUNT];
        self.flags = [FlagSym::None; Flag::ALL.len()];
    }

    /// Forget every term, variable and constraint. The numbers stay.
    pub fn forget_terms(&mut self) {
        self.regs = [None; Reg::COUNT];
        self.flags = [FlagSym::None; Flag::ALL.len()];
        self.mem.forget_terms();
        self.mem.take_log();
        self.fork = None;
        self.merged.clear();
        self.graph = Graph::new(self.mem.image().clone());
        self.values.clear();
        self.constraints.clear();
        self.deferred = None;
        self.facts.clear();
        self.news.clear();
        self.news_at = 0;
    }

    /// True if a flag does not depend on a variable.
    pub fn flag_is_number(&self, flag: Flag) -> bool {
        matches!(self.flags[flag as usize], FlagSym::None)
    }

    /// Replace the term of a flag. The value of `term` must be the number that
    /// the flag holds.
    pub fn set_flag_term(&mut self, flag: Flag, term: Option<TermId>) {
        debug_assert!(term.is_none_or(|t| self.graph.width(t) == 1));
        self.flags[flag as usize] = term.map_or(FlagSym::None, FlagSym::Term);
    }

    /// Term of a register, or `None` if it is only a number.
    pub fn reg_term(&self, reg: Reg) -> Option<TermId> {
        self.regs[reg.0 as usize]
    }

    /// Replace the term of a register. The value of `term` must be the number
    /// that the register holds.
    pub fn set_reg_term(&mut self, reg: Reg, term: Option<TermId>) {
        debug_assert!(term.is_none_or(|t| self.graph.width(t) == 64));
        self.regs[reg.0 as usize] = term;
    }

    /// Term of a flag, or `None` if it is only a number.
    pub fn flag_term(&mut self, flag: Flag) -> Option<TermId> {
        let term = match self.flags[flag as usize] {
            FlagSym::None => return None,
            FlagSym::Term(t) => return Some(t),
            FlagSym::Undefined(step) => {
                let value = self.cpu.flag(flag);
                Some(self.new_undefined(step, Place::Flag(flag), 1, value))
            }
            FlagSym::Rule { rule, w, a, b, c } => {
                let cw = match rule {
                    FlagRule::AddCarry | FlagRule::SubBorrow => 1,
                    _ => w,
                };
                let (a, b, c) = (self.term_of(a, w), self.term_of(b, w), self.term_of(c, cw));
                let t = self.graph.flag(rule, a, b, c);
                self.simplest(t, self.cpu.flag(flag))
            }
        };
        self.flags[flag as usize] = term.map_or(FlagSym::None, FlagSym::Term);
        term
    }

    /// A new input whose value in this run is `value`.
    ///
    /// The id that this and the functions below return is good until the next
    /// call of [`Machine::execute`], which may renumber the terms. The position
    /// of a variable changes only if one before it is dropped, so inputs that
    /// are made first and stay in use keep theirs.
    pub fn input(&mut self, name: impl Into<String>, w: u8, value: u64) -> TermId {
        debug_assert_eq!(value & !word::mask(w), 0);
        self.values.push(value);
        self.graph.input(name, w)
    }

    /// Make the low `size` bytes of some registers, which hold the same value,
    /// one input.
    pub fn symbolize_regs(
        &mut self,
        name: &str,
        regs: &[Reg],
        size: u8,
    ) -> Result<TermId, InputError> {
        let w = 8 * size;
        let value = register_input(&self.cpu, name, regs, w)?;
        let input = self.input(name, w, value);

        for &reg in regs {
            let number = self.cpu.reg(reg);
            let whole = if w == 64 {
                input
            } else {
                let rest = match self.regs[reg.0 as usize] {
                    Some(old) => self.graph.extract(old, w, 64 - w),
                    None => self.graph.constant(64 - w, number >> w),
                };
                self.graph.concat(rest, input)
            };
            self.regs[reg.0 as usize] = Some(whole);
        }

        Ok(input)
    }

    /// Make a range of memory inputs of up to eight bytes each, called
    /// `name[0]`, `name[8]` and so on if there are several.
    pub fn symbolize_mem(
        &mut self,
        name: &str,
        addr: u64,
        size: u64,
    ) -> Result<Vec<TermId>, Denied> {
        let mut inputs = Vec::new();
        let mut at = 0;
        while at < size {
            let n = [8, 4, 2, 1].into_iter().find(|&n| at + n <= size).unwrap();
            let value = self.mem.load(addr + at, n as u8)?;
            let name = if n == size {
                name.to_string()
            } else {
                format!("{name}[{at}]")
            };
            let input = self.input(name, 8 * n as u8, value);
            self.mem.store_term(addr + at, n as u8, value, input)?;
            inputs.push(input);
            at += n;
        }
        Ok(inputs)
    }

    /// A new variable for an analysis, whose value in this run is `value`.
    pub fn fresh(&mut self, w: u8, value: u64) -> TermId {
        debug_assert_eq!(value & !word::mask(w), 0);
        self.values.push(value);
        self.graph.fresh(w)
    }

    fn new_undefined(&mut self, step: u64, place: Place, w: u8, value: u64) -> TermId {
        self.values.push(value);
        self.graph.undefined(step, place, w)
    }

    fn term_of(&mut self, v: Val, w: u8) -> TermId {
        match v.term {
            Some(t) => t,
            None => self.graph.constant(w, v.num),
        }
    }

    /// A term that turned out to be a constant is dropped for the number, and
    /// so is one that has only this value on the path so far.
    fn simplest(&self, t: TermId, num: u64) -> Option<TermId> {
        let known = self
            .graph
            .as_const(t)
            .or_else(|| self.facts.get(&t).copied());
        match known {
            Some(value) => {
                debug_assert_eq!(value, num);
                None
            }
            None => Some(t),
        }
    }

    /// Term of a temporary of width `w`. Makes the variable of an undefined
    /// one.
    fn tmp_term(&mut self, t: Tmp, w: u8) -> Option<TermId> {
        match self.syms[t as usize] {
            Sym::None => None,
            Sym::Term(term) => Some(term),
            Sym::Undefined(place) => {
                let term = self.new_undefined(self.step, place, w, self.nums[t as usize]);
                self.syms[t as usize] = Sym::Term(term);
                Some(term)
            }
        }
    }

    fn val(&mut self, t: Tmp, w: u8) -> Val {
        Val {
            num: self.nums[t as usize],
            term: self.tmp_term(t, w),
        }
    }

    /// Term of an operand, as a constant if it is only a number.
    fn operand(&mut self, t: Tmp, w: u8) -> TermId {
        let v = self.val(t, w);
        self.term_of(v, w)
    }

    /// Record that the path depends on a term.
    ///
    /// The condition is replaced by simpler ones that hold exactly when it
    /// does. In protected code nearly every one comes down to a single bit: an
    /// address or a jump target is computed from one of two constants, and the
    /// bit says which. From the end of the instruction on, the terms that are
    /// fixed by the conditions are only numbers.
    #[cold]
    fn constrain(&mut self, why: Why, term: TermId, value: u64) {
        if let Some(fork) = &mut self.fork {
            if fork.stage == Stage::Aside {
                fork.failed = true;
                return;
            }
            // What follows holds only on this side of the branch.
            self.decide();
        }
        let (step, pc) = (self.step, self.cpu.pc);
        let constraint = Constraint {
            step,
            pc,
            why,
            term,
            value,
        };

        if let Some(address) = &mut self.deferred
            && matches!(why, Why::LoadAddress | Why::StoreAddress)
            && let Node::Leaf { leaf, .. } = self.graph.node(term)
            && leaf == address.input
        {
            address.constraints.push(self.constraints.len());
            self.constraints.push(constraint);

            return;
        }

        self.record(constraint);
    }

    fn record(&mut self, whole: Constraint) {
        let Constraint {
            step,
            pc,
            why,
            term,
            value,
        } = whole;
        let before = self.constraints.len();
        let mut todo = vec![(term, value)];
        // The search for a bit goes through the whole term. If it found none,
        // there is none for the only operand of the term either.
        let mut searched = false;
        while let Some((term, value)) = todo.pop() {
            let search = !std::mem::take(&mut searched);
            if self.facts.contains_key(&term) || self.graph.as_const(term).is_some() {
                continue;
            }
            self.facts.insert(term, value);
            self.news.push((term, value));
            if search
                && let Some((bit, [zero, one])) = self.graph.deciding_bit(term, 10_000)
                && bit != term
            {
                match (zero == value, one == value) {
                    // The value does not depend on the bit after all.
                    (true, true) => {}
                    (true, false) => todo.push((bit, 0)),
                    (false, true) => todo.push((bit, 1)),
                    (false, false) => unreachable!("a term does not have its value"),
                }
                continue;
            }
            let rest = todo.len();
            if self.split(term, value, &mut todo) {
                searched = todo.len() == rest + 1;
                continue;
            }
            self.constraints.push(Constraint {
                step,
                pc,
                why,
                term,
                value,
            });
        }
        while self.join(before) {}
    }

    /// The load of `size` bytes from the initial image at an address that is
    /// not one number, or `None` if such a load can fail or miss a store.
    fn lookup(&mut self, addr: TermId, size: u8) -> Option<TermId> {
        let (first, last) = self.graph.bounds(addr);
        let last = last.checked_add(size as u64 - 1)?;
        let holds =
            self.mem.image().covers(first, last) && self.mem.is_initial(first, last - first + 1);
        if !holds {
            return None;
        }
        self.counts.lookups += 1;
        Some(self.graph.load(addr, size))
    }

    /// True if an input that goes through a block may end the run in it.
    fn may_end_in(&self, block: (u64, u64)) -> bool {
        self.stop
            .is_none_or(|stop| block.0 <= stop && stop < block.1)
    }

    /// The run is where it was to end. Returns false if some inputs may have
    /// been there more often than this run, or less, because the place is in a
    /// block that was merged when the run was to end somewhere else. That stays
    /// so until the run comes to an end that is in no such block.
    pub(crate) fn arrive(&mut self) -> bool {
        self.settle();
        let same = !self.merged.iter().any(|&block| self.may_end_in(block));
        if same {
            self.merged.clear();
        }
        same
    }

    /// Note a branch that depends on `term`. It is a condition of the path at
    /// once unless its block may be merged. Then the caller has to go on with
    /// [`Machine::enter`], [`Machine::run_aside`] or [`Machine::decide`].
    #[cold]
    fn branch(&mut self, term: TermId, value: u64, next: u64, taken: u64) {
        assert!(self.fork.is_none(), "there is no branch in a block");
        let longest = self.cpu.family.longest_instruction() as u64;
        let most = (self.policy.merge as u64).saturating_mul(longest);
        let short = taken > next && taken - next <= most;
        if !short || self.may_end_in((next, taken)) {
            return self.constrain(Why::Branch, term, value);
        }
        self.fork = Some(Box::new(Fork {
            stage: Stage::Open,
            branch: Constraint {
                step: self.step,
                pc: self.cpu.pc,
                why: Why::Branch,
                term,
                value,
            },
            block: (next, taken),
            before: Registers {
                cpu: self.cpu.clone(),
                regs: self.regs,
                flags: self.flags,
            },
            counts: self.counts,
            failed: false,
        }));
    }

    /// True if the run skips the block of the open branch.
    pub(crate) fn skips(&self) -> bool {
        self.fork.as_ref().is_some_and(|f| f.branch.value == 1)
    }

    /// Make the open branch a condition of the path after all.
    pub(crate) fn decide(&mut self) {
        if let Some(fork) = self.fork.take() {
            self.mem.take_log();
            self.record(fork.branch);
        }
    }

    /// The run goes through the block of the open branch. When it has executed
    /// the last instruction, [`Machine::leave`] has to be called, or
    /// [`Machine::decide`] as soon as an instruction has stored to code.
    pub(crate) fn enter(&mut self) {
        let fork = self.fork.as_mut().expect("a branch is open");
        fork.stage = Stage::Inside;
        self.mem.begin_log();
    }

    /// Merge the state after the block with the one before it.
    pub(crate) fn leave(&mut self) {
        let fork = self.fork.take().expect("a branch is open");
        self.merge(*fork);
        self.tidy();
    }

    /// Execute the block of the open branch, which the run skips, and merge the
    /// state after it with the one before. There is no executor to compare
    /// this with, so the block gets no value from outside: `block` must have no
    /// instruction that asks for one, except where it leaves something
    /// undefined.
    pub(crate) fn run_aside(&mut self, block: &[Micro]) {
        let fork = self.fork.as_mut().expect("a branch is open");
        fork.stage = Stage::Aside;
        self.cpu.pc = fork.block.0;
        self.mem.begin_log();
        let step = self.step;
        let done = block.iter().all(|micro| {
            let same = self.cpu.clone();
            self.execute(micro, &same).is_ok() && !self.fork.as_ref().unwrap().failed
        });
        self.step = step;
        self.accesses.clear();
        if done && !self.mem.log_has_code() {
            let fork = self.fork.take().unwrap();
            self.merge(*fork);
        } else {
            let log = self.mem.take_log();
            self.mem.undo(&log);
            let fork = self.fork.take().unwrap();
            self.cpu = fork.before.cpu;
            self.cpu.pc = fork.block.1;
            self.regs = fork.before.regs;
            self.flags = fork.before.flags;
            self.counts = fork.counts;
            self.record(fork.branch);
        }
        self.tidy();
    }

    /// Go from the state after a block to one that holds whether the block was
    /// executed or not. The numbers are those of the way the run took.
    fn merge(&mut self, fork: Fork) {
        self.counts.merged += 1;
        self.merged.insert(fork.block);
        let (skipped, skip) = (fork.branch.term, fork.branch.value == 1);
        let before = fork.before;
        for reg in self.cpu.family.registers() {
            let i = reg.0 as usize;
            let old = Val {
                num: before.cpu.reg(reg),
                term: before.regs[i],
            };
            let new = Val {
                num: self.cpu.reg(reg),
                term: self.regs[i],
            };
            let one = self.choice(skipped, skip, 64, old, new);
            self.cpu.set(reg, one.num);
            self.regs[i] = one.term;
        }
        for &flag in self.cpu.family.flags() {
            let i = flag as usize;
            let (old, new) = (before.flags[i], self.flags[i]);
            let (old_num, new_num) = (before.cpu.flag(flag), self.cpu.flag(flag));
            if old == new && old_num == new_num {
                continue;
            }
            let new = Val {
                num: new_num,
                term: self.flag_term(flag),
            };
            self.cpu.set_flag(flag, old_num);
            self.flags[i] = old;
            let old = Val {
                num: old_num,
                term: self.flag_term(flag),
            };
            let one = self.choice(skipped, skip, 1, old, new);
            self.cpu.set_flag(flag, one.num);
            self.flags[i] = one.term.map_or(FlagSym::None, FlagSym::Term);
        }
        let log = self.mem.take_log();
        let ranges = log.ranges();
        let read = |machine: &mut Machine| -> Vec<Val> {
            let one = |&(at, size): &(u64, u8)| Val {
                num: machine.mem.load(at, size).expect("it was stored to"),
                term: machine.mem.load_term(&mut machine.graph, at, size),
            };
            ranges.iter().map(one).collect()
        };
        let new = read(self);
        self.mem.undo(&log);
        let old = read(self);
        for (i, &(at, size)) in ranges.iter().enumerate() {
            let one = self.choice(skipped, skip, 8 * size, old[i], new[i]);
            let stored = match one.term {
                None => self.mem.store(at, size, one.num),
                Some(term) => self.mem.store_term(at, size, one.num, term),
            };
            stored.expect("it was stored to");
        }
        self.cpu.pc = fork.block.1;
    }

    /// `old` if the block was skipped and `new` if it was executed, where
    /// `skip` says which of them happened in this run.
    fn choice(&mut self, skipped: TermId, skip: bool, w: u8, old: Val, new: Val) -> Val {
        if old == new {
            return old;
        }
        let num = if skip { old.num } else { new.num };
        let (a, b) = (self.term_of(old, w), self.term_of(new, w));
        let t = self.graph.ter(TerOp::Ite, skipped, a, b);
        Val {
            num,
            term: self.simplest(t, num),
        }
    }

    /// Make one condition of two from position `from` on, if together they are
    /// one comparison or one bit. "Above" is decided by two flags, and is one
    /// decision all the same.
    fn join(&mut self, from: usize) -> bool {
        let count = self.constraints.len();
        // More than a few come only from words that are fixed bit by bit.
        if count - from > 8 {
            return false;
        }
        for i in from..count {
            for j in i + 1..count {
                let pair = [self.constraints[i], self.constraints[j]];
                let g = &mut self.graph;
                if pair.iter().any(|c| g.width(c.term) != 1) {
                    continue;
                }
                let [a, b] = pair.map(|c| match c.value {
                    0 => g.un(UnOp::Not, c.term),
                    _ => c.term,
                });
                let both = g.bin(BinOp::And, a, b);
                let (term, value) = match g.node(both) {
                    Node::Un {
                        op: UnOp::Not, a, ..
                    } => (a, 0),
                    _ => (both, 1),
                };
                let single = match g.node(term) {
                    Node::Bin { op, .. } => !matches!(op, BinOp::And | BinOp::Or),
                    Node::Leaf { .. } | Node::Extract { .. } => true,
                    _ => false,
                };
                if single {
                    self.constraints.remove(j);
                    self.constraints[i].term = term;
                    self.constraints[i].value = value;
                    if self.facts.insert(term, value).is_none() {
                        self.news.push((term, value));
                    }
                    return true;
                }
            }
        }
        false
    }

    /// Replace `term == value` by conditions on the operands, if there are
    /// some that say the same. Returns false if there are none.
    fn split(&self, term: TermId, value: u64, out: &mut Vec<(TermId, u64)>) -> bool {
        let g = &self.graph;
        let mask = word::mask(g.width(term));
        match g.node(term) {
            Node::Un {
                op: op @ (UnOp::Not | UnOp::Neg),
                w,
                a,
            } => out.push((a, word::un(op, w, value))),
            Node::Zext { a, .. } => out.push((a, value)),
            Node::Sext { a, .. } => out.push((a, value & word::mask(g.width(a)))),
            Node::Concat { hi, lo } => {
                let w = g.width(lo);
                out.push((lo, value & word::mask(w)));
                out.push((hi, value >> w));
            }
            Node::Bin { op, w, a, b } => match (op, g.as_const(a), g.as_const(b)) {
                (BinOp::And, None, None) if value == mask => out.extend([(b, mask), (a, mask)]),
                (BinOp::Or, None, None) if value == 0 => out.extend([(b, 0), (a, 0)]),
                (BinOp::Eq, None, Some(c)) if value == 1 => out.push((a, c)),
                (BinOp::Eq, Some(c), None) if value == 1 => out.push((b, c)),
                (BinOp::Add, None, Some(c)) => out.push((a, value.wrapping_sub(c) & mask)),
                (BinOp::Add, Some(c), None) => out.push((b, value.wrapping_sub(c) & mask)),
                (BinOp::Sub, None, Some(c)) => out.push((a, value.wrapping_add(c) & mask)),
                (BinOp::Sub, Some(c), None) => out.push((b, c.wrapping_sub(value) & mask)),
                (BinOp::Xor, None, Some(c)) => out.push((a, value ^ c)),
                (BinOp::Xor, Some(c), None) => out.push((b, value ^ c)),
                _ => {
                    debug_assert!(w > 0);
                    return false;
                }
            },
            _ => return false,
        }
        true
    }

    /// Replace terms of the state that the conditions so far have fixed. A run
    /// does this by itself, but not always at once.
    ///
    /// If a block is being merged, its branch becomes a condition.
    pub fn settle(&mut self) {
        self.decide();
        if !self.news.is_empty() {
            self.apply_news();
        }
    }

    #[cold]
    fn apply_news(&mut self) {
        let news = std::mem::take(&mut self.news);
        let mut roots = Vec::new();
        self.for_each_state_term(|t| roots.push(t.unwrap()));
        // This looks at every term. With thousands of them, some instructions
        // have to pass until the next time, or the time for a run that decides
        // something about each would grow with their square.
        let many = roots.len().saturating_sub(4096);
        self.news_at = self.step + many as u64 / 64;
        self.graph.assume(&mut roots, &news);
        let known = |t: TermId| self.graph.as_const(t).is_some();
        let known: Vec<bool> = roots.iter().map(|&t| known(t)).collect();
        let mut next = roots.iter().zip(known);
        self.for_each_state_term(|t| {
            let (&new, known) = next.next().unwrap();
            *t = if known { None } else { Some(new) };
        });
    }

    /// One bit for each temporary of the instruction that was executed last, 1
    /// if it depends on a variable. `None` if none does.
    pub(crate) fn unknown_temporaries(&self, micro: &Micro) -> Option<Box<[u64]>> {
        let count = micro.tmps as usize;
        if self.syms[..count].iter().all(|s| *s == Sym::None) {
            return None;
        }
        let mut bits = vec![0; count.div_ceil(64)];
        for i in (0..count).filter(|&i| self.syms[i] != Sym::None) {
            bits[i / 64] |= 1 << (i % 64);
        }
        Some(bits.into())
    }

    #[inline(always)]
    fn is_plain(&self, t: Tmp) -> bool {
        self.syms[t as usize] == Sym::None
    }

    /// Terms of the operands that a floating-point operation uses, or `None` if
    /// all of them are only numbers.
    fn float_operands(
        &mut self,
        calculation: Calculation,
        operands: [Tmp; 3],
    ) -> Option<Vec<TermId>> {
        let operands = &operands[..calculation.operands()];

        if operands.iter().all(|&t| self.is_plain(t)) {
            return None;
        }

        let widths = calculation.op.operand_widths(calculation.format);
        let terms = operands
            .iter()
            .zip(widths)
            .map(|(&t, w)| self.operand(t, w));

        Some(terms.collect())
    }

    /// Execute one translated instruction.
    ///
    /// `after` is the state in which the executor left the same instruction.
    /// Only values that the instruction leaves undefined or takes from outside
    /// are read from it. If the result is an error, the machine must not be
    /// used any more.
    ///
    /// This calls [`Machine::compact`] when the graph has grown a lot, after
    /// which ids of terms mean something else.
    pub fn execute(&mut self, micro: &Micro, after: &Cpu) -> Result<(), Stop> {
        debug_assert_eq!(micro.pc, self.cpu.pc);
        assert!(micro.tmps as usize <= MAX_TMPS, "too many temporaries");
        self.accesses.clear();
        for op in &micro.ops {
            match *op {
                Uop::Const { dst, value, .. } => self.define(dst, value, Sym::None),
                Uop::Get { dst, reg } => {
                    let term = self.regs[reg.0 as usize];
                    self.define(dst, self.cpu.reg(reg), Sym::of(term));
                }
                Uop::Set { reg, src } => {
                    self.cpu.set(reg, self.nums[src as usize]);
                    self.regs[reg.0 as usize] = self.tmp_term(src, 64);
                }
                Uop::GetFlag { dst, flag } => {
                    let term = self.flag_term(flag);
                    self.define(dst, self.cpu.flag(flag), Sym::of(term));
                }
                Uop::SetFlag {
                    flag,
                    rule,
                    w,
                    a,
                    b,
                    c,
                } => self.set_flag(flag, rule, w, a, b, c),
                Uop::Undef { dst, w, place } => {
                    let num = match place {
                        Place::Flag(flag) => after.flag(flag),
                        Place::Reg { reg, lo } => word::extract(after.reg(reg), lo, w),
                    };
                    self.define(dst, num, Sym::Undefined(place));
                }
                Uop::Un { op, w, dst, a } => {
                    let num = word::un(op, w, self.nums[a as usize]);
                    let mut sym = Sym::None;
                    if !self.is_plain(a) {
                        let a = self.operand(a, w);
                        let t = self.graph.un(op, a);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Bin { op, w, dst, a, b } => {
                    let num = word::bin(op, w, self.nums[a as usize], self.nums[b as usize]);
                    let mut sym = Sym::None;
                    if !(self.is_plain(a) && self.is_plain(b)) {
                        let (a, b) = (self.operand(a, w), self.operand(b, w));
                        let t = self.graph.bin(op, a, b);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Ter {
                    op: TerOp::Ite,
                    w,
                    dst,
                    a,
                    b,
                    c,
                } => {
                    let chosen = if self.nums[a as usize] != 0 { b } else { c };
                    let num = self.nums[chosen as usize];
                    let sym = if self.is_plain(a) {
                        self.syms[chosen as usize]
                    } else {
                        let a = self.operand(a, 1);
                        let (b, c) = (self.operand(b, w), self.operand(c, w));
                        let t = self.graph.ter(TerOp::Ite, a, b, c);
                        Sym::of(self.simplest(t, num))
                    };
                    self.define(dst, num, sym);
                }
                Uop::Ter {
                    op,
                    w,
                    dst,
                    a,
                    b,
                    c,
                } => {
                    let n = [a, b, c].map(|t| self.nums[t as usize]);
                    let num = word::ter(op, w, n[0], n[1], n[2]);
                    let mut sym = Sym::None;
                    if !(self.is_plain(a) && self.is_plain(b) && self.is_plain(c)) {
                        let [a, b, c] = [a, b, c].map(|t| self.operand(t, w));
                        let t = self.graph.ter(op, a, b, c);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Extract {
                    dst,
                    a,
                    from,
                    lo,
                    w,
                } => {
                    let num = word::extract(self.nums[a as usize], lo, w);
                    let mut sym = Sym::None;
                    if !self.is_plain(a) {
                        let a = self.operand(a, from);
                        let t = self.graph.extract(a, lo, w);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Concat {
                    dst,
                    hi,
                    hi_w,
                    lo,
                    lo_w,
                } => {
                    let num = word::concat(self.nums[hi as usize], self.nums[lo as usize], lo_w);
                    let mut sym = Sym::None;
                    if !(self.is_plain(hi) && self.is_plain(lo)) {
                        let (hi, lo) = (self.operand(hi, hi_w), self.operand(lo, lo_w));
                        let t = self.graph.concat(hi, lo);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Zext { dst, a, from, to } => {
                    let num = self.nums[a as usize];
                    let mut sym = Sym::None;
                    if !self.is_plain(a) {
                        let a = self.operand(a, from);
                        let t = self.graph.zext(a, to);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Sext { dst, a, from, to } => {
                    let num = word::sext64(self.nums[a as usize], from) as u64 & word::mask(to);
                    let mut sym = Sym::None;
                    if !self.is_plain(a) {
                        let a = self.operand(a, from);
                        let t = self.graph.sext(a, to);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Sign {
                    dst,
                    key,
                    data,
                    modifier,
                } => {
                    let value = self.graph.keys()[&key];
                    let num = value.hash(self.nums[data as usize], self.nums[modifier as usize]);
                    let mut sym = Sym::None;
                    if !(self.is_plain(data) && self.is_plain(modifier)) {
                        let (data, modifier) = (self.operand(data, 64), self.operand(modifier, 64));
                        let t = self.graph.sign(key, data, modifier);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Float {
                    dst,
                    op,
                    format,
                    mode,
                    a,
                    b,
                    c,
                } => {
                    let mode = Mode(self.nums[mode as usize] as u8);
                    let calculation = Calculation { op, format, mode };
                    let num = calculation.value([a, b, c].map(|t| self.nums[t as usize]));
                    let mut sym = Sym::None;
                    if let Some(operands) = self.float_operands(calculation, [a, b, c]) {
                        let t = self.graph.float(calculation, &operands);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Raised {
                    dst,
                    op,
                    format,
                    mode,
                    a,
                    b,
                    c,
                } => {
                    let mode = Mode(self.nums[mode as usize] as u8);
                    let calculation = Calculation { op, format, mode };
                    let raised = calculation.raised([a, b, c].map(|t| self.nums[t as usize]));
                    let mut sym = Sym::None;
                    if let Some(operands) = self.float_operands(calculation, [a, b, c]) {
                        let t = self.graph.raised(calculation, &operands);
                        sym = Sym::of(self.simplest(t, raised.into()));
                    }
                    self.define(dst, raised.into(), sym);
                }
                Uop::Polynomial { op, w, dst, a, b } => {
                    let [x, y] = [a, b].map(|t| self.nums[t as usize]);
                    let num = polynomial::value(op, w, x, y);
                    let mut sym = Sym::None;
                    if !(self.is_plain(a) && self.is_plain(b)) {
                        let (a, b) = (self.operand(a, w), self.operand(b, w));
                        let t = self.graph.polynomial(op, a, b);
                        sym = Sym::of(self.simplest(t, num));
                    }
                    self.define(dst, num, sym);
                }
                Uop::Load {
                    dst,
                    addr,
                    size,
                    active,
                } => {
                    if !self.access_enabled(active) {
                        self.define(dst, 0, Sym::None);

                        continue;
                    }

                    let at = self.nums[addr as usize];
                    let index = self.tmp_term(addr, 64);
                    let entry = match index {
                        Some(term) if self.policy.lookups => self.lookup(term, size),
                        _ => None,
                    };
                    if let (Some(term), None) = (index, entry) {
                        self.constrain(Why::LoadAddress, term, at);
                    }
                    let num = self.mem.load(at, size)?;
                    let term = match entry {
                        Some(t) => self.simplest(t, num),
                        None => self.mem.load_term(&mut self.graph, at, size),
                    };
                    self.accesses.push(Access {
                        write: false,
                        size,
                        addr: at,
                        value: num,
                    });
                    self.define(dst, num, Sym::of(term));
                }
                Uop::Store {
                    addr,
                    src,
                    size,
                    active,
                } => {
                    if !self.access_enabled(active) {
                        continue;
                    }

                    let at = self.nums[addr as usize];
                    if let Some(term) = self.tmp_term(addr, 64) {
                        self.constrain(Why::StoreAddress, term, at);
                    }
                    let num = self.nums[src as usize];
                    match self.tmp_term(src, 8 * size) {
                        None => self.mem.store(at, size, num)?,
                        Some(term) => self.mem.store_term(at, size, num, term)?,
                    }
                    self.accesses.push(Access {
                        write: true,
                        size,
                        addr: at,
                        value: num,
                    });
                }
                Uop::Require { cond, fault } => {
                    if self.nums[cond as usize] == 0 {
                        return Err(Stop::Fault(fault));
                    }
                    if let Some(term) = self.tmp_term(cond, 1) {
                        self.constrain(Why::Fault(fault), term, 1);
                    }
                }
                Uop::Pin { src, .. } => {
                    if let Sym::Term(term) = self.syms[src as usize] {
                        self.constrain(Why::Operand, term, self.nums[src as usize]);
                    }
                }
                Uop::External { dst, what } => {
                    let num = after.reg(what.register()) & word::mask(what.width());
                    self.values.push(num);
                    let term = self.graph.external(self.step, what, what.width());
                    self.define(dst, num, Sym::Term(term));
                }
            }
        }
        self.cpu.pc = match micro.flow {
            Flow::Next => micro.next_pc(),
            Flow::Jump { target } => target,
            Flow::Branch { cond, taken } => {
                let num = self.nums[cond as usize];
                let next = micro.next_pc();
                // A jump to the next instruction is common in protected code
                // and decides nothing.
                if taken != next
                    && let Some(term) = self.tmp_term(cond, 1)
                {
                    self.branch(term, num, next, taken);
                }
                if num != 0 { taken } else { next }
            }
            Flow::Indirect { target, .. } => {
                let num = self.nums[target as usize];
                if let Some(fault) = bad_target(self.cpu.family, num) {
                    return Err(Stop::Fault(fault));
                }
                if let Some(term) = self.tmp_term(target, 64) {
                    self.constrain(Why::Target, term, num);
                }
                num
            }
        };
        self.step += 1;
        // The state at an open branch must stay as it is.
        if self.fork.is_none() {
            self.tidy();
        }
        Ok(())
    }

    /// Bring the state up to date and drop unused terms, when it is time.
    #[inline(always)]
    pub(crate) fn tidy(&mut self) {
        if !self.news.is_empty() && self.step >= self.news_at {
            self.apply_news();
        }
        if self.graph.len() >= self.compact_at {
            self.compact(&mut []);
        }
    }

    #[inline(always)]
    /// The order and number of actual accesses are part of the path.
    fn access_enabled(&mut self, active: Option<Tmp>) -> bool {
        let Some(bit) = active else {
            return true;
        };
        let value = self.nums[bit as usize];
        if let Some(term) = self.tmp_term(bit, 1) {
            self.constrain(Why::Operand, term, value);
        }

        value != 0
    }

    pub(crate) fn predicate_value(&self, bit: Tmp) -> bool {
        self.nums[bit as usize] != 0
    }

    #[inline(always)]
    fn define(&mut self, dst: Tmp, num: u64, sym: Sym) {
        self.nums[dst as usize] = num;
        self.syms[dst as usize] = sym;
    }

    #[inline(always)]
    fn set_flag(&mut self, flag: Flag, rule: FlagRule, w: u8, a: Tmp, b: Tmp, c: Tmp) {
        let n = [a, b, c].map(|t| self.nums[t as usize]);
        let value = word::flag(rule, w, n[0], n[1], n[2]);
        self.cpu.set_flag(flag, value);
        // The rule looks at one operand or at all three.
        let one = matches!(
            rule,
            FlagRule::Bit | FlagRule::Zero | FlagRule::Sign | FlagRule::Parity
        );
        let plain = self.is_plain(a) && (one || self.is_plain(b) && self.is_plain(c));
        self.flags[flag as usize] = if plain {
            FlagSym::None
        } else {
            self.lazy_flag(flag, rule, w, a, b, c, one)
        };
    }

    #[allow(clippy::too_many_arguments)]
    fn lazy_flag(
        &mut self,
        flag: Flag,
        rule: FlagRule,
        w: u8,
        a: Tmp,
        b: Tmp,
        c: Tmp,
        one: bool,
    ) -> FlagSym {
        if rule == FlagRule::Bit {
            return match self.syms[a as usize] {
                Sym::None => FlagSym::None,
                Sym::Term(t) => FlagSym::Term(t),
                Sym::Undefined(Place::Flag(f)) if f == flag => FlagSym::Undefined(self.step),
                Sym::Undefined(_) => FlagSym::Term(self.operand(a, 1)),
            };
        }
        let plain = Val { num: 0, term: None };
        let cw = match rule {
            FlagRule::AddCarry | FlagRule::SubBorrow => 1,
            _ => w,
        };
        FlagSym::Rule {
            rule,
            w,
            a: self.val(a, w),
            b: if one { plain } else { self.val(b, w) },
            c: if one { plain } else { self.val(c, cw) },
        }
    }

    /// Call `f` on every term of the state, always in the same order. `f` may
    /// change the term or remove it.
    fn for_each_state_term(&mut self, mut f: impl FnMut(&mut Option<TermId>)) {
        let mut each = |t: &mut Option<TermId>| {
            if t.is_some() {
                f(t);
            }
        };
        self.regs.iter_mut().for_each(&mut each);
        for flag in &mut self.flags {
            match flag {
                FlagSym::None | FlagSym::Undefined(_) => {}
                FlagSym::Term(t) => {
                    let mut term = Some(*t);
                    each(&mut term);
                    *flag = term.map_or(FlagSym::None, FlagSym::Term);
                }
                FlagSym::Rule { a, b, c, .. } => {
                    for v in [&mut *a, &mut *b, &mut *c] {
                        each(&mut v.term);
                    }
                    if a.term.or(b.term).or(c.term).is_none() {
                        *flag = FlagSym::None;
                    }
                }
            }
        }
        self.mem.for_each_term(each);
    }

    /// Drop every term that neither the state, the constraints nor `extra`
    /// needs. Renumbers the terms in `extra`; all other ids are invalid
    /// afterwards.
    pub fn compact(&mut self, extra: &mut [&mut TermId]) {
        self.settle();
        let mut roots: Vec<TermId> = extra.iter().map(|t| **t).collect();
        roots.extend(self.constraints.iter().map(|c| c.term));
        self.for_each_state_term(|t| roots.push(t.unwrap()));
        let leaves = self.graph.leaves().len();
        let map = self.graph.compact(roots);
        let mut kept = 0;
        for i in 0..leaves {
            if let Some(new) = map.leaf(crate::term::LeafId(i as u32)) {
                debug_assert_eq!(new.0 as usize, kept);
                self.values[kept] = self.values[i];
                kept += 1;
            }
        }
        self.values.truncate(kept);
        for t in extra.iter_mut() {
            **t = map.get(**t);
        }
        for c in &mut self.constraints {
            c.term = map.get(c.term);
        }
        self.for_each_state_term(|t| *t = Some(map.get(t.unwrap())));
        // A fact about a term that is gone is of no use.
        self.facts = std::mem::take(&mut self.facts)
            .into_iter()
            .filter_map(|(t, value)| Some((map.try_get(t)?, value)))
            .collect();
        self.compact_at = self.compact_from.max(2 * self.graph.len());
    }

    /// Evaluate every term of the state and of the constraints with the values
    /// the variables have in this run, and compare with the numbers. Returns
    /// how many terms were compared.
    pub fn audit(&mut self) -> Result<usize, String> {
        let mut roots = Vec::new();
        let mut expected = Vec::new();
        let mut names = Vec::new();
        for reg in self.cpu.family.registers() {
            if let Some(t) = self.regs[reg.0 as usize] {
                roots.push(t);
                expected.push(self.cpu.reg(reg));
                names.push(reg.to_string());
            }
        }
        for &flag in self.cpu.family.flags() {
            if let Some(t) = self.flag_term(flag) {
                roots.push(t);
                expected.push(self.cpu.flag(flag));
                names.push(format!("{flag:?}"));
            }
        }
        for c in &self.constraints {
            roots.push(c.term);
            expected.push(c.value);
            names.push(format!("{:?} at step {}", c.why, c.step));
        }
        let first_byte = roots.len();
        let mut lanes = Vec::new();
        for (addr, t, lane) in self.mem.symbolic_bytes() {
            roots.push(t);
            lanes.push(lane);
            let byte = self.mem.load(addr, 1).map_err(|e| e.to_string())?;
            expected.push(byte);
            names.push(format!("byte {addr:#x}"));
        }
        let got = self
            .graph
            .eval(&roots, &self.values)
            .map_err(|e| e.to_string())?;
        for i in 0..roots.len() {
            let mut value = got[i];
            if i >= first_byte {
                value = value >> (8 * lanes[i - first_byte]) & 0xff;
            }
            if value != expected[i] {
                return Err(format!(
                    "{} is {:#x} but its term is {value:#x}",
                    names[i], expected[i]
                ));
            }
        }
        Ok(roots.len())
    }
}

#[cfg(test)]
mod branches;
#[cfg(test)]
mod edges;
#[cfg(test)]
mod tests;
