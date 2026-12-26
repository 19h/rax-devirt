//! Which instructions of a run its results depend on, and on what they depend
//! at the start.
//!
//! A [`Recording`] is one run of a region. [`Recording::slice`] walks it
//! backwards from the outputs and follows single bits: an instruction is kept
//! if it writes a bit that something kept reads. What is still wanted at the
//! first instruction are the real inputs of the region, whether the fixture
//! names them or not.
//!
//! There is more than one answer to what a result depends on, see [`Follow`].
//! Nothing here is needed for the formulas, which come from
//! [`crate::machine`]. A slice says which part of the run they stand for.
//!
//! [`Recording::check`] tests a slice: it runs the instructions that were kept
//! once more, with random bits everywhere else. That is evidence and no proof.
//! A bit that is missing from a slice goes unnoticed if the random one is right
//! by chance, or if it changes nothing for this input. Every further check with
//! another seed makes the first case less likely, but not the second.

use crate::cpu::Cpu;
use crate::fixture::{Fixture, Place};
use crate::float::{self, Mode};
use crate::mem::{Image, Memory};
use crate::micro::{Flag, Flow, Micro, Place as Lane, Reg, Tmp, Uop};
use crate::model::{ModelError, begin};
use crate::polynomial::{self, PolynomialOp};
use crate::segment::SegmentError;
use crate::term::Rom;
use crate::word::{self, BinOp, FlagRule, TerOp, UnOp, mask};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;

/// What belongs to a slice. The instruction that writes an output always does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Follow {
    /// How the outputs are computed from the inputs. Values that are the same
    /// for all inputs on this path are taken as given.
    Formulas,
    /// The same, and how the conditions of the path are computed. The operand
    /// of a CPUID is one of them if it depends on an input.
    Conditions,
    /// Everything that the outputs are computed from, so also where the
    /// constants come from. If the run has written an instruction of the slice
    /// itself, its bytes count as such constants. The run goes where it went,
    /// and so does every access.
    Data,
    /// The same, and all decisions, and the address of every access that
    /// matters. What is executed next is a decision too, so this follows the
    /// bytes of every instruction that the run has written. A store that does
    /// not matter is taken to go where it went.
    Everything,
}

impl Follow {
    /// Stable name used for slice selection and in reports.
    pub fn name(self) -> &'static str {
        match self {
            Self::Formulas => "formulas",
            Self::Conditions => "conditions",
            Self::Data => "data",
            Self::Everything => "everything",
        }
    }

    pub const ALL: [Follow; 4] = [
        Follow::Formulas,
        Follow::Conditions,
        Follow::Data,
        Follow::Everything,
    ];

    /// Are values that do not depend on an input taken as given?
    fn takes_numbers(self) -> bool {
        matches!(self, Follow::Formulas | Follow::Conditions)
    }
}

/// One instruction, and what the walk needs to know about it.
struct Code {
    micro: Micro,
    /// Value of the temporaries that are constants.
    known: Box<[Option<u64>]>,
    /// Number of loads and stores.
    accesses: usize,
    /// Number of undefined and external values.
    choices: usize,
    /// One bit for each byte of the instruction that the run had stored to.
    written: u16,
}

/// Bits of registers, flags and memory.
#[derive(Clone, Debug)]
pub struct Bits {
    pub regs: [u64; Reg::COUNT],
    /// One bit for each [`Flag`], by its number.
    pub flags: u16,
    /// By address divided by eight.
    words: FxHashMap<u64, u64>,
}

/// One run of a region.
pub struct Recording {
    code: Vec<Code>,
    /// Position in `code` of every instruction executed.
    steps: Vec<u32>,
    /// Address of every load and store, in order.
    addresses: Vec<Option<u64>>,
    /// Every undefined and external value, in order.
    choices: Vec<u64>,
    /// For each step that computes with an input, one bit for each temporary
    /// that depends on it.
    unknown: FxHashMap<usize, Box<[u64]>>,
    /// Steps whose decisions, addresses or operands depend on the inputs.
    dependent: FxHashSet<usize>,
    /// The bits of the outputs.
    wanted: Bits,
    image: Image,
    start: Cpu,
    end: Cpu,
}

/// The part of a run that matters.
pub struct Slice {
    pub follow: Follow,
    /// Is the instruction at this step part of it?
    pub kept: Vec<bool>,
    /// Arithmetic and logic operations whose results matter.
    pub operations: u64,
    /// The bits it needs at the start.
    pub start: Bits,
    /// Values it takes that the architecture leaves undefined.
    pub undefined: u64,
    /// Values it takes from CPUID and RDTSC.
    pub external: u64,
    /// Step and temporary of each decision, address and operand of CPUID that
    /// belongs to it, the last first.
    pins: Vec<(usize, Tmp)>,
    /// Step and temporary of each value that is taken as given, the last
    /// first.
    given: Vec<(usize, Tmp)>,
}

impl Slice {
    /// Number of instructions executed.
    pub fn len(&self) -> usize {
        self.kept.iter().filter(|&&k| k).count()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Does it follow where the instruction of a step comes from?
    fn needs_code(&self, step: usize) -> bool {
        match self.follow {
            Follow::Formulas | Follow::Conditions => false,
            Follow::Data => self.kept[step],
            Follow::Everything => true,
        }
    }

    /// Number of values taken as given.
    pub fn constants(&self) -> usize {
        self.given.len()
    }
}

impl Bits {
    fn none() -> Bits {
        Bits {
            regs: [0; Reg::COUNT],
            flags: 0,
            words: FxHashMap::default(),
        }
    }

    fn add(&mut self, addr: u64, size: u8, bits: u64) {
        let shift = 8 * (addr % 8) as u32;
        *self.words.entry(addr / 8).or_default() |= bits << shift;
        if shift + 8 * size as u32 > 64 {
            let next = addr / 8 + 1;
            *self.words.entry(next).or_default() |= bits >> (64 - shift);
        }
    }

    /// Remove the bits of a range and return those that were in it.
    fn take(&mut self, addr: u64, size: u8) -> u64 {
        let shift = 8 * (addr % 8) as u32;
        let all = mask(8 * size);
        let mut found = 0;
        if let Some(word) = self.words.get_mut(&(addr / 8)) {
            found = *word >> shift & all;
            *word &= !(all << shift);
        }
        if shift + 8 * size as u32 > 64
            && let Some(word) = self.words.get_mut(&(addr / 8 + 1))
        {
            let up = 64 - shift;
            found |= *word << up & all;
            *word &= !(all >> up);
        }
        found
    }

    /// The bits of the byte at an address.
    pub fn byte(&self, addr: u64) -> u8 {
        let word = self.words.get(&(addr / 8)).copied().unwrap_or(0);
        (word >> (8 * (addr % 8))) as u8
    }

    /// Ranges of memory of which every byte has a bit, as address and length.
    pub fn memory(&self) -> Vec<(u64, u64)> {
        let mut words: Vec<_> = self.words.iter().filter(|w| *w.1 != 0).collect();
        words.sort_unstable();
        let mut out: Vec<(u64, u64)> = Vec::new();
        for (&n, &bits) in words {
            for i in (0..8).filter(|i| bits >> (8 * i) & 0xff != 0) {
                let addr = 8 * n + i;
                match out.last_mut() {
                    Some((start, len)) if *start + *len == addr => *len += 1,
                    _ => out.push((addr, 1)),
                }
            }
        }
        out
    }

    /// The words of a place that have a bit, by their names.
    pub fn of(&self, place: &Place) -> BTreeMap<String, u64> {
        let mut out = BTreeMap::new();
        let mut at = 0;
        for word in place.words() {
            let size = word.width as u64 / 8;
            let bits = match place.mem {
                None => {
                    let regs = place.registers().into_iter();
                    let all = regs.fold(0, |all, r| all | self.regs[r.0 as usize]);
                    all & mask(word.width)
                }
                Some(start) => (0..size).fold(0, |all, i| {
                    all | (self.byte(start + at + i) as u64) << (8 * i)
                }),
            };
            at += size;
            if bits != 0 {
                out.insert(word.name, bits);
            }
        }
        out
    }
}

impl Code {
    fn new(micro: &Micro, written: u16) -> Code {
        let mut known = vec![None; micro.tmps as usize];
        let (mut accesses, mut choices) = (0, 0);
        for op in &micro.ops {
            match *op {
                Uop::Const { dst, value, .. } => known[dst as usize] = Some(value),
                Uop::Load { .. } | Uop::Store { .. } => accesses += 1,
                Uop::Undef { .. } | Uop::External { .. } => choices += 1,
                _ => {}
            }
        }
        Code {
            micro: micro.clone(),
            known: known.into(),
            accesses,
            choices,
            written,
        }
    }

    /// Address and value of the bytes that the run had stored to.
    fn written_bytes(&self) -> impl Iterator<Item = (u64, u8)> {
        let bytes = (self.micro.pc..).zip(self.micro.code().iter().copied());
        let written = (0..).map(|i| self.written >> i & 1 != 0);
        bytes.zip(written).filter(|b| b.1).map(|b| b.0)
    }
}

/// One bit for each byte of an instruction that the run has stored to. If the
/// instruction stores to itself, that counts as well.
fn written(mem: &Memory, micro: &Micro) -> u16 {
    let len = micro.len as u64;
    if mem.is_initial(micro.pc, len) {
        return 0;
    }
    let stored = |i: &u64| !mem.is_initial(micro.pc + i, 1);
    (0..len).filter(stored).fold(0, |all, i| all | 1 << i)
}

impl Recording {
    /// Run a fixture to its end. Its inputs are variables, so that it is known
    /// what depends on them.
    pub fn new(fixture: &Fixture, limit: u64) -> Result<Recording, ModelError> {
        let mut lockstep = begin(fixture, &fixture.values())?;
        let start = lockstep.machine.cpu.clone();
        let image = Image::clone(lockstep.machine.mem.image());
        let mut code: Vec<Code> = Vec::new();
        let mut index: FxHashMap<u64, u32> = FxHashMap::default();
        let (mut steps, mut addresses, mut choices) = (Vec::new(), Vec::new(), Vec::new());
        let mut unknown = FxHashMap::default();
        let stop = fixture.manifest.stop;
        let ended = lockstep.run_and_watch(stop, limit, |micro, machine| {
            let written = written(&machine.mem, micro);
            let same = |&at: &u32| {
                let code = &code[at as usize];
                code.written == written && code.micro.code() == micro.code()
            };
            let at = index.get(&micro.pc).copied().filter(same);
            let at = at.unwrap_or_else(|| {
                code.push(Code::new(micro, written));
                index.insert(micro.pc, code.len() as u32 - 1);
                code.len() as u32 - 1
            });
            if let Some(bits) = machine.unknown_temporaries(micro) {
                unknown.insert(steps.len(), bits);
            }
            steps.push(at);
            let count = code[at as usize].accesses;
            if count == machine.accesses.len() {
                addresses.extend(machine.accesses.iter().map(|a| Some(a.addr)));
            } else {
                let mut actual = machine.accesses.iter();
                for op in &micro.ops {
                    if let Uop::Load { active, .. } | Uop::Store { active, .. } = *op {
                        let enabled = active.is_none_or(|bit| machine.predicate_value(bit));
                        addresses.push(enabled.then(|| actual.next().expect("active access").addr));
                    }
                }
                assert!(actual.next().is_none());
            }
            if code[at as usize].choices == 0 {
                return;
            }
            let cpu = &machine.cpu;
            choices.extend(micro.ops.iter().filter_map(|op| match *op {
                Uop::Undef { w, place, .. } => Some(match place {
                    Lane::Flag(f) => cpu.flag(f),
                    Lane::Reg { reg, lo } => word::extract(cpu.reg(reg), lo, w),
                }),
                Uop::External { what, .. } => Some(cpu.reg(what.register()) & mask(32)),
                _ => None,
            }));
        })?;
        if !ended {
            return Err(SegmentError::NoEnd(limit).into());
        }
        let mut wanted = Bits::none();
        for place in &fixture.manifest.output {
            match place.mem {
                Some(at) => (at..at + place.size).for_each(|a| wanted.add(a, 1, 0xff)),
                None => {
                    let reg = place.registers()[0];
                    wanted.regs[reg.0 as usize] |= mask(8 * place.size as u8);
                }
            }
        }
        let constraints = lockstep.machine.constraints();
        Ok(Recording {
            dependent: constraints.iter().map(|c| c.step as usize).collect(),
            end: lockstep.machine.cpu.clone(),
            code,
            steps,
            addresses,
            choices,
            unknown,
            wanted,
            image,
            start,
        })
    }

    /// Number of instructions executed.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// The instruction at a step.
    pub fn instruction(&self, step: usize) -> &Micro {
        &self.code[self.steps[step] as usize].micro
    }

    /// Number of different instructions among the steps of a slice.
    pub fn distinct(&self, slice: &Slice) -> usize {
        let kept = self.steps.iter().zip(&slice.kept).filter(|s| *s.1);
        let kept: FxHashSet<u32> = kept.map(|s| *s.0).collect();
        let micros = kept.iter().map(|&at| &self.code[at as usize].micro);
        // One that was written again as it was is still the same.
        let kept: FxHashSet<_> = micros.map(|m| (m.pc, m.code())).collect();
        kept.len()
    }

    /// What the outputs depend on.
    pub fn slice(&self, follow: Follow) -> Slice {
        let mut state = self.wanted.clone();
        let mut slice = Slice {
            follow,
            kept: vec![false; self.steps.len()],
            operations: 0,
            start: Bits::none(),
            undefined: 0,
            external: 0,
            pins: Vec::new(),
            given: Vec::new(),
        };
        let most = self.code.iter().map(|c| c.micro.tmps).max().unwrap_or(0);
        let mut need = vec![0; most as usize];
        let mut access = self.addresses.len();
        for step in (0..self.steps.len()).rev() {
            let code = &self.code[self.steps[step] as usize];
            need[..code.micro.tmps as usize].fill(0);
            access -= code.accesses;
            let mut walk = Walk {
                code,
                step,
                unknown: self.unknown.get(&step).map_or(&[], |bits| bits),
                need: &mut need,
                state: &mut state,
                addresses: &self.addresses[access..access + code.accesses],
                dependent: self.dependent.contains(&step),
                slice: &mut slice,
            };
            slice.kept[step] = walk.back();
            if code.written != 0 && slice.needs_code(step) {
                for (at, _) in code.written_bytes() {
                    state.add(at, 1, 0xff);
                }
            }
        }
        state.words.retain(|_, bits| *bits != 0);
        slice.start = state;
        slice
    }
}

/// All bits up to the highest one of `bits`. A sum or product depends on the
/// lower bits of its operands, but not on higher ones.
fn up_to(bits: u64) -> u64 {
    u64::MAX.checked_shr(bits.leading_zeros()).unwrap_or(0)
}

/// `all` if any bit is wanted.
fn if_any(bits: u64, all: u64) -> u64 {
    if bits == 0 { 0 } else { all }
}

/// All bits of the bytes in which any bit is wanted.
fn whole_bytes(bits: u64) -> u64 {
    let whole = bits.to_le_bytes().map(|byte| match byte {
        0 => 0,
        _ => u8::MAX,
    });

    u64::from_le_bytes(whole)
}

/// One instruction on the way back.
struct Walk<'a> {
    code: &'a Code,
    step: usize,
    /// The temporaries that depend on an input.
    unknown: &'a [u64],
    /// The bits of each temporary that matter.
    need: &'a mut [u64],
    state: &'a mut Bits,
    /// Of the accesses that are not walked over yet.
    addresses: &'a [Option<u64>],
    /// Does the run depend on a decision, address or operand of this one?
    dependent: bool,
    slice: &'a mut Slice,
}

impl Walk<'_> {
    fn want(&mut self, t: Tmp, bits: u64) {
        self.need[t as usize] |= bits;
    }

    /// A decision, an address or an operand of CPUID belongs to the slice.
    fn pin(&mut self, t: Tmp, bits: u64) {
        self.want(t, bits);
        self.slice.pins.push((self.step, t));
    }

    /// The bits that matter of a value that an operation computes. None if the
    /// value is taken as given.
    fn result(&mut self, dst: Tmp) -> u64 {
        let bits = self.need[dst as usize];
        if bits == 0 || !self.slice.follow.takes_numbers() {
            return bits;
        }
        let word = self.unknown.get(dst as usize / 64).copied().unwrap_or(0);
        if word >> (dst % 64) & 1 != 0 {
            return bits;
        }
        self.slice.given.push((self.step, dst));
        0
    }

    /// The same for an arithmetic operation, which is counted.
    fn computed(&mut self, dst: Tmp) -> u64 {
        let bits = self.result(dst);
        self.slice.operations += (bits != 0) as u64;
        bits
    }

    fn next_address(&mut self) -> Option<u64> {
        let (&last, rest) = self.addresses.split_last().expect("counted with the code");
        self.addresses = rest;
        last
    }

    /// Do the decisions of the instruction belong to the slice?
    fn follows_decisions(&self) -> bool {
        match self.slice.follow {
            Follow::Formulas | Follow::Data => false,
            Follow::Conditions => self.dependent,
            Follow::Everything => true,
        }
    }

    /// Does the address of an access belong to the slice, if these bits of the
    /// value do?
    fn follows_address(&self, bits: u64) -> bool {
        match self.slice.follow {
            Follow::Formulas | Follow::Data => false,
            Follow::Conditions => self.dependent,
            Follow::Everything => bits != 0,
        }
    }

    /// Returns true if the instruction matters.
    fn back(&mut self) -> bool {
        let micro = &self.code.micro;
        let pins = self.slice.pins.len();
        let decisions = self.follows_decisions();
        if decisions {
            match micro.flow {
                Flow::Next | Flow::Jump { .. } => {}
                Flow::Branch { cond, .. } => self.pin(cond, 1),
                Flow::Indirect { target, .. } => self.pin(target, u64::MAX),
            }
        }
        let mut writes = false;
        let mut external = false;
        for op in micro.ops.iter().rev() {
            match *op {
                Uop::Set { reg, src } => {
                    let bits = std::mem::take(&mut self.state.regs[reg.0 as usize]);
                    self.want(src, bits);
                    writes |= bits != 0;
                }
                Uop::SetFlag {
                    flag,
                    rule,
                    w,
                    a,
                    b,
                    c,
                } => {
                    let bit = 1 << flag as u8;
                    if self.state.flags & bit != 0 {
                        self.state.flags &= !bit;
                        self.flag(rule, w, [a, b, c]);
                        writes = true;
                    }
                }
                Uop::Store {
                    addr,
                    src,
                    size,
                    active,
                } => {
                    if decisions && let Some(bit) = active {
                        self.pin(bit, 1);
                    }
                    let Some(at) = self.next_address() else {
                        continue;
                    };
                    let bits = self.state.take(at, size);
                    self.want(src, bits);
                    writes |= bits != 0;
                    if self.follows_address(bits) {
                        self.pin(addr, u64::MAX);
                    }
                }
                Uop::Load {
                    dst,
                    addr,
                    size,
                    active,
                } => {
                    if decisions && let Some(bit) = active {
                        self.pin(bit, 1);
                    }
                    let Some(at) = self.next_address() else {
                        continue;
                    };
                    let bits = self.result(dst);
                    if bits != 0 {
                        self.state.add(at, size, bits);
                    }
                    if self.follows_address(bits) {
                        self.pin(addr, u64::MAX);
                    }
                }
                Uop::Require { cond, .. } => {
                    if decisions {
                        self.pin(cond, 1);
                    }
                }
                Uop::Pin { src, w } => {
                    // Results that matter are those for this operand. A
                    // condition on it belongs to the path in any case.
                    if external || decisions && self.dependent {
                        self.pin(src, mask(w));
                    }
                }
                Uop::External { dst, .. } => {
                    if self.result(dst) != 0 {
                        self.slice.external += 1;
                        external = true;
                    }
                }
                Uop::Undef { dst, .. } => {
                    self.slice.undefined += (self.result(dst) != 0) as u64;
                }
                Uop::Const { .. } => {}
                Uop::Get { dst, reg } => {
                    self.state.regs[reg.0 as usize] |= self.result(dst);
                }
                Uop::GetFlag { dst, flag } => {
                    self.state.flags |= ((self.result(dst) & 1) as u16) << flag as u8;
                }
                Uop::Un { op, w, dst, a } => {
                    let bits = self.computed(dst);
                    let bits = match op {
                        UnOp::Not => bits,
                        UnOp::Neg => up_to(bits),
                        UnOp::Ctz | UnOp::Clz => if_any(bits, mask(w)),
                        UnOp::ParityEven => if_any(bits, 0xff),
                    };
                    self.want(a, bits);
                }
                Uop::Bin { op, w, dst, a, b } => {
                    let bits = self.computed(dst);
                    self.binary(op, w, bits, a, b);
                }
                Uop::Ter {
                    op,
                    w,
                    dst,
                    a,
                    b,
                    c,
                } => {
                    let bits = self.computed(dst);
                    // Of a choice both sides, because another input may choose
                    // the other one.
                    let all = if_any(bits, mask(w));
                    let [x, y, z] = match op {
                        TerOp::Ite => [if_any(bits, 1), bits, bits],
                        _ => [all; 3],
                    };
                    self.want(a, x);
                    self.want(b, y);
                    self.want(c, z);
                }
                Uop::Extract { dst, a, lo, .. } => {
                    let bits = self.result(dst);
                    self.want(a, bits << lo);
                }
                Uop::Concat {
                    dst, hi, lo, lo_w, ..
                } => {
                    let bits = self.result(dst);
                    self.want(lo, bits & mask(lo_w));
                    self.want(hi, bits >> lo_w);
                }
                Uop::Zext { dst, a, from, .. } => {
                    let bits = self.result(dst);
                    self.want(a, bits & mask(from));
                }
                Uop::Sext { dst, a, from, .. } => {
                    let bits = self.result(dst);
                    let copies = if_any(bits & !mask(from), 1 << (from - 1));
                    self.want(a, bits & mask(from) | copies);
                }
                Uop::Sign {
                    dst,
                    data,
                    modifier,
                    ..
                } => {
                    let all = if_any(self.result(dst), u64::MAX);
                    self.want(data, all);
                    self.want(modifier, all);
                }
                Uop::Float {
                    dst,
                    op,
                    format,
                    mode,
                    a,
                    b,
                    c,
                }
                | Uop::Raised {
                    dst,
                    op,
                    format,
                    mode,
                    a,
                    b,
                    c,
                } => {
                    let bits = self.computed(dst);
                    self.want(mode, if_any(bits, mask(8)));

                    for (operand, w) in [a, b, c].into_iter().zip(op.operand_widths(format)) {
                        if w > 0 {
                            self.want(operand, if_any(bits, mask(w)));
                        }
                    }
                }
                Uop::Polynomial { op, w, dst, a, b } => {
                    let bits = self.computed(dst);
                    let bits = match op {
                        PolynomialOp::CarrylessProduct => up_to(bits),
                        PolynomialOp::AesSubstitute
                        | PolynomialOp::AesInverseSubstitute
                        | PolynomialOp::Sm4Substitute => whole_bytes(bits),
                        _ => if_any(bits, mask(w)),
                    };
                    self.want(a, bits);
                    self.want(b, bits);
                }
            }
        }
        writes || self.slice.pins.len() > pins
    }

    fn binary(&mut self, op: BinOp, w: u8, bits: u64, a: Tmp, b: Tmp) {
        if a == b && matches!(op, BinOp::Xor | BinOp::Sub) {
            // Always 0.
            return;
        }
        let [known_a, known_b] = [a, b].map(|t| self.code.known[t as usize]);
        let (left, right) = match (op, known_b) {
            (BinOp::Add | BinOp::Sub | BinOp::Mul, _) => (up_to(bits), up_to(bits)),
            (BinOp::Xor, _) => (bits, bits),
            (BinOp::And, _) => (
                bits & known_b.unwrap_or(u64::MAX),
                bits & known_a.unwrap_or(u64::MAX),
            ),
            (BinOp::Or, _) => (bits & !known_b.unwrap_or(0), bits & !known_a.unwrap_or(0)),
            (BinOp::Shl, Some(count)) => (bits.checked_shr(count as u32).unwrap_or(0), 0),
            (BinOp::Lshr, Some(count)) if count < w as u64 => (bits << count & mask(w), 0),
            (BinOp::Ashr, Some(count)) if count < w as u64 => {
                // The upper `count` bits, and the one below, are the sign.
                let copies = if_any(bits >> (w as u64 - 1 - count), 1 << (w - 1));
                (bits << count & mask(w) | copies, 0)
            }
            _ => (if_any(bits, mask(w)), if_any(bits, mask(w))),
        };
        self.want(a, left);
        self.want(b, right);
    }

    fn flag(&mut self, rule: FlagRule, w: u8, [a, b, c]: [Tmp; 3]) {
        let sign = 1 << (w - 1);
        let [x, y, z] = match rule {
            FlagRule::Bit => [1, 0, 0],
            FlagRule::Zero => [mask(w), 0, 0],
            FlagRule::Sign => [sign, 0, 0],
            FlagRule::Parity => [0xff, 0, 0],
            FlagRule::AddCarry | FlagRule::SubBorrow => [mask(w), mask(w), 1],
            FlagRule::AddOverflow | FlagRule::SubOverflow => [sign; 3],
            FlagRule::HalfCarry => [1 << 4; 3],
        };
        self.want(a, x);
        self.want(b, y);
        self.want(c, z);
    }
}

/// Random numbers, the same for the same seed.
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    /// `value` with random bits where `right` has a 0.
    fn mix(&mut self, value: u64, right: u64) -> u64 {
        value & right | self.next() & !right
    }
}

/// The state of a run on numbers alone.
struct Run<'a> {
    regs: [u64; Reg::COUNT],
    flags: u16,
    /// Every byte that was read or written.
    bytes: FxHashMap<u64, u8>,
    image: &'a Image,
    /// The bits that are right at the start. `None` means all.
    right: Option<&'a Bits>,
    noise: Noise,
    nums: Vec<u64>,
}

impl<'a> Run<'a> {
    fn new(recording: &'a Recording, right: Option<&'a Bits>, seed: u64) -> Run<'a> {
        let mut noise = Noise(seed);
        let start = &recording.start;
        let regs = std::array::from_fn(|r| {
            let right = right.map_or(u64::MAX, |bits| bits.regs[r]);
            noise.mix(start.lanes[r], right)
        });
        let flags = start.family.flags().iter();
        let flags: u64 = flags.map(|&f| start.flag(f) << f as u8).sum();
        let right_flags = right.map_or(u64::MAX, |bits| bits.flags as u64);
        Run {
            regs,
            flags: noise.mix(flags, right_flags) as u16,
            bytes: FxHashMap::default(),
            image: &recording.image,
            right,
            noise,
            nums: vec![0; crate::machine::MAX_TMPS],
        }
    }

    fn load(&mut self, addr: u64, size: u8) -> u64 {
        let mut value = 0;
        for i in 0..size as u64 {
            let at = addr.wrapping_add(i);
            let byte = match self.bytes.get(&at) {
                Some(&byte) => byte,
                None => {
                    let right = self.right.map_or(0xff, |bits| bits.byte(at));
                    let byte = self.image.load(at, 1).unwrap_or(0);
                    let byte = self.noise.mix(byte, right as u64) as u8;
                    self.bytes.insert(at, byte);
                    byte
                }
            };
            value |= (byte as u64) << (8 * i);
        }
        value
    }

    fn store(&mut self, addr: u64, size: u8, value: u64) {
        for i in 0..size as u64 {
            let byte = (value >> (8 * i)) as u8;
            self.bytes.insert(addr.wrapping_add(i), byte);
        }
    }

    fn set_flag(&mut self, flag: Flag, value: u64) {
        let bit = 1 << flag as u8;
        self.flags = self.flags & !bit | if value & 1 != 0 { bit } else { 0 };
    }

    /// Execute one instruction. If there is another run, every access goes
    /// where it goes there, and the values in `given` come from there.
    fn execute(&mut self, micro: &Micro, choices: &[u64], real: Option<&[u64]>, given: &[Tmp]) {
        let mut choices = choices.iter();
        for op in &micro.ops {
            let n = |t: Tmp| self.nums[t as usize];
            let address = |t: Tmp| real.map_or(n(t), |real| real[t as usize]);
            let (dst, value) = match *op {
                Uop::Const { dst, value, .. } => (dst, value),
                Uop::Get { dst, reg } => (dst, self.regs[reg.0 as usize]),
                Uop::GetFlag { dst, flag } => (dst, (self.flags >> flag as u8 & 1) as u64),
                Uop::Undef { dst, .. } | Uop::External { dst, .. } => {
                    (dst, *choices.next().expect("counted with the code"))
                }
                Uop::Un { op, w, dst, a } => (dst, word::un(op, w, n(a))),
                Uop::Bin { op, w, dst, a, b } => (dst, word::bin(op, w, n(a), n(b))),
                Uop::Ter {
                    op,
                    w,
                    dst,
                    a,
                    b,
                    c,
                } => (dst, word::ter(op, w, n(a), n(b), n(c))),
                Uop::Extract { dst, a, lo, w, .. } => (dst, word::extract(n(a), lo, w)),
                Uop::Concat {
                    dst, hi, lo, lo_w, ..
                } => (dst, word::concat(n(hi), n(lo), lo_w)),
                Uop::Zext { dst, a, .. } => (dst, n(a)),
                Uop::Sext { dst, a, from, to } => (dst, word::sext64(n(a), from) as u64 & mask(to)),
                Uop::Sign {
                    dst,
                    key,
                    data,
                    modifier,
                } => {
                    let key = self.image.environment().keys[&key];

                    (dst, key.hash(n(data), n(modifier)))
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
                    let mode = Mode(n(mode) as u8);

                    (dst, float::value(op, format, mode, n(a), n(b), n(c)))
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
                    let mode = Mode(n(mode) as u8);
                    let raised = float::raised(op, format, mode, n(a), n(b), n(c));

                    (dst, raised.into())
                }
                Uop::Polynomial { op, w, dst, a, b } => (dst, polynomial::value(op, w, n(a), n(b))),
                Uop::Load {
                    dst,
                    addr,
                    size,
                    active,
                } => {
                    let value = if active.is_none_or(|bit| address(bit) != 0) {
                        self.load(address(addr), size)
                    } else {
                        0
                    };

                    (dst, value)
                }
                Uop::Store {
                    addr,
                    src,
                    size,
                    active,
                } => {
                    if active.is_none_or(|bit| address(bit) != 0) {
                        self.store(address(addr), size, n(src));
                    }
                    continue;
                }
                Uop::Set { reg, src } => {
                    self.regs[reg.0 as usize] = n(src);
                    continue;
                }
                Uop::SetFlag {
                    flag,
                    rule,
                    w,
                    a,
                    b,
                    c,
                } => {
                    self.set_flag(flag, word::flag(rule, w, n(a), n(b), n(c)));
                    continue;
                }
                Uop::Require { .. } | Uop::Pin { .. } => continue,
            };
            self.nums[dst as usize] = match real {
                Some(real) if given.contains(&dst) => real[dst as usize],
                _ => value,
            };
        }
    }

    /// Write something random to every place that an instruction writes.
    fn garble(&mut self, micro: &Micro, real: &[u64]) {
        for op in &micro.ops {
            let value = self.noise.next();
            match *op {
                Uop::Set { reg, .. } => self.regs[reg.0 as usize] = value,
                Uop::SetFlag { flag, .. } => self.set_flag(flag, value),
                Uop::Store {
                    addr, size, active, ..
                } if active.is_none_or(|bit| real[bit as usize] != 0) => {
                    self.store(real[addr as usize], size, value);
                }
                _ => {}
            }
        }
    }
}

/// Take what belongs to `step` from the end of a list that is ordered from the
/// last step to the first.
fn take_step(list: &mut &[(usize, Tmp)], step: usize) -> Vec<Tmp> {
    let mut out = Vec::new();
    while let Some((&(at, t), rest)) = list.split_last()
        && at == step
    {
        out.push(t);
        *list = rest;
    }
    out
}

impl Recording {
    /// Execute the instructions of a slice once more. Every bit at the start
    /// that it does not ask for is random, and so is everything that the other
    /// instructions write. The outputs have to be the same as in the run, and
    /// so do the decisions and addresses that belong to the slice and the bytes
    /// of instructions that it follows.
    pub fn check(&self, slice: &Slice, seed: u64) -> Result<(), String> {
        let mut real = Run::new(self, None, 0);
        let mut ours = Run::new(self, Some(&slice.start), seed);
        let (mut pins, mut given) = (&slice.pins[..], &slice.given[..]);
        let mut choices = &self.choices[..];
        for (step, &at) in self.steps.iter().enumerate() {
            let code = &self.code[at as usize];
            let (mine, rest) = choices.split_at(code.choices);
            choices = rest;
            real.execute(&code.micro, mine, None, &[]);
            let given = take_step(&mut given, step);
            if code.written != 0 && slice.needs_code(step) {
                let mut bytes = code.written_bytes();
                if bytes.any(|(at, byte)| ours.load(at, 1) != byte as u64) {
                    let pc = code.micro.pc;
                    return Err(format!("step {step} at {pc:#x} is another instruction"));
                }
            }
            if slice.kept[step] {
                ours.execute(&code.micro, mine, Some(&real.nums), &given);
            } else {
                ours.garble(&code.micro, &real.nums);
            }
            for t in take_step(&mut pins, step) {
                if ours.nums[t as usize] != real.nums[t as usize] {
                    let pc = code.micro.pc;
                    return Err(format!("step {step} at {pc:#x} goes elsewhere"));
                }
            }
        }
        if real.regs != self.end.lanes {
            return Err("the run itself cannot be repeated".into());
        }
        for r in 0..Reg::COUNT {
            if (real.regs[r] ^ ours.regs[r]) & self.wanted.regs[r] != 0 {
                return Err(format!("{} is different at the end", Reg(r as u16)));
            }
        }
        for (start, len) in self.wanted.memory() {
            for at in start..start + len {
                if real.load(at, 1) != ours.load(at, 1) {
                    return Err(format!("the byte at {at:#x} is different at the end"));
                }
            }
        }
        Ok(())
    }

    /// How many of the bytes that a slice needs at the start are in memory
    /// that the program can write, in code, and in other memory.
    pub fn sources(&self, slice: &Slice) -> [u64; 3] {
        let mut out = [0; 3];
        for (start, len) in slice.start.memory() {
            for at in start..start + len {
                let kind = match self.image.prot(at) {
                    Some(p) if p.write => 0,
                    Some(p) if p.exec => 1,
                    _ => 2,
                };
                out[kind] += 1;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::{Environment, KeyName, Signing};
    use crate::fixture::Manifest;
    use crate::mem::Prot;
    use std::path::Path;

    const CODE: u64 = 0x20_0000;
    const DATA: u64 = 0x30_0000;

    #[test]
    fn predicated_memory_leaves_inactive_lanes_unmapped() {
        let words = [
            0x25a3_1fe0u32, // WHILELO P0.S, XZR, X3
            0xa540_a020,    // LD1W {Z0.S}, P0/Z, [X1]
            0xe540_e040,    // ST1W {Z0.S}, P0, [X2]
        ];
        let text = format!(
            r#"
                name = "predicated"
                about = ""
                elf = ""
                sha256 = ""
                start = {CODE}
                stop = {}
                nzcv = 0
                registers = {{ x1 = {}, x2 = {DATA}, x3 = 1 }}
                environment = {{ wide_vectors = true }}
                input = [
                    {{ name = "count", reg = ["x3"], size = 8 }},
                    {{ name = "data", mem = {}, size = 4 }}
                ]
                output = [{{ name = "result", mem = {DATA}, size = 4 }}]
            "#,
            CODE + 12,
            DATA + 4092,
            DATA + 4092,
        );
        let manifest = toml::from_str::<Manifest>(&text).unwrap();
        let mut image = Image::for_isa(crate::mem::Isa::Aarch64);
        image.map_zero(CODE, 4096, Prot::CODE);
        image.map_zero(DATA, 4096, Prot::DATA);
        let code: Vec<_> = words.into_iter().flat_map(u32::to_le_bytes).collect();
        image.write(CODE, &code).unwrap();
        image.write(DATA + 4092, &[1, 2, 3, 4]).unwrap();
        let mut fixture = Fixture::from_image(manifest, Path::new("predicated"), image).unwrap();

        let recording = Recording::new(&fixture, 3).unwrap();
        assert_eq!(recording.addresses.iter().flatten().count(), 2);
        for follow in Follow::ALL {
            let slice = recording.slice(follow);
            recording.check(&slice, 42).unwrap();
        }

        fixture.set_word("count", 2).unwrap();
        assert!(Recording::new(&fixture, 3).is_err());
    }

    fn load(name: &str) -> Fixture {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
        Fixture::load(&path.join(name)).unwrap()
    }

    /// Runs `code` with rdi as input and rax as output. rsi points to data.
    fn program(code: &[u8]) -> Fixture {
        let mut fixture = load("engine-round.toml");
        let stop = CODE + code.len() as u64;
        let text = format!(
            "name = 'p'\nabout = ''\nelf = ''\nsha256 = ''\n\
             start = {CODE}\nstop = {stop}\nrflags = 2\n\
             [[input]]\nname = 'x'\nreg = ['rdi']\nsize = 8\n\
             [[output]]\nname = 'y'\nreg = ['rax']\nsize = 8\n"
        );
        fixture.manifest = toml::from_str::<Manifest>(&text).unwrap();
        fixture.image = Image::new();
        fixture.image.map_zero(CODE, 0x1000, Prot::CODE);
        fixture.image.write(CODE, code).unwrap();
        fixture.image.map_zero(DATA, 0x1000, Prot::DATA);
        fixture.cpu = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        fixture.cpu.set(Reg::RSP, DATA + 0x800);
        fixture.cpu.set(Reg::RSI, DATA);
        fixture
    }

    /// The same for code that can write to itself.
    fn self_writing(code: &[u8]) -> Fixture {
        let mut fixture = program(code);
        fixture.image.map_zero(CODE, 0x1000, Prot::DATA);
        fixture
    }

    /// Steps of each kind of slice of a program with this input.
    fn kept(code: &[u8], input: u64) -> [Vec<usize>; 4] {
        let mut fixture = program(code);
        fixture.set("x", input).unwrap();
        let recording = Recording::new(&fixture, 100).unwrap();
        Follow::ALL.map(|follow| {
            let slice = recording.slice(follow);
            for seed in 0..20 {
                recording.check(&slice, seed).unwrap();
            }
            let kept = slice.kept.iter().enumerate().filter(|k| *k.1);
            kept.map(|k| k.0).collect()
        })
    }

    fn list<const N: usize>(all: [&[usize]; N]) -> [Vec<usize>; N] {
        all.map(|steps| steps.to_vec())
    }

    #[test]
    fn only_what_matters_is_kept() {
        // mov eax, edi; mov ecx, 5; add eax, 3; xor ecx, eax
        let code = [0x89, 0xf8, 0xb9, 5, 0, 0, 0, 0x83, 0xc0, 3, 0x31, 0xc1];
        assert_eq!(kept(&code, 7), list([&[0, 2]; 4]));
        // mov [rsi], rdi; mov byte [rsi + 1], 0; movzx eax, byte [rsi]
        let code = [0x48, 0x89, 0x3e, 0xc6, 0x46, 1, 0, 0x0f, 0xb6, 0x06];
        assert_eq!(kept(&code, 7), list([&[0, 2]; 4]));
        // push rdi; mov ecx, [rsp + 6]; shl rcx, 16; movzx eax, cl; pop rdx:
        // the low byte is always 0 after the shift.
        let code = [
            0x57, 0x8b, 0x4c, 0x24, 6, 0x48, 0xc1, 0xe1, 16, 0x0f, 0xb6, 0xc1, 0x5a,
        ];
        assert_eq!(kept(&code, 7), list([&[3], &[3], &[2, 3], &[2, 3]]));
        // and edi, 8; mov rax, [rsi + rdi]: the address depends on the input.
        let code = [0x83, 0xe7, 8, 0x48, 0x8b, 0x04, 0x3e];
        assert_eq!(kept(&code, 8), list([&[1], &[0, 1], &[1], &[0, 1]]));
    }

    #[test]
    fn decisions_and_constants() {
        // xor eax, eax; test edi, edi; je +2; mov al, 1
        let code = [0x31, 0xc0, 0x85, 0xff, 0x74, 2, 0xb0, 1];
        let want: [&[usize]; 4] = [&[3], &[1, 2, 3], &[0, 3], &[0, 1, 2, 3]];
        assert_eq!(kept(&code, 7), list(want));
        // xor eax, eax; mov ecx, 1; test ecx, ecx; je +2; mov al, 1
        let code = [0x31, 0xc0, 0xb9, 1, 0, 0, 0, 0x85, 0xc9, 0x74, 2, 0xb0, 1];
        let want = [&[4][..], &[4], &[0, 4], &[0, 1, 2, 3, 4]];
        assert_eq!(kept(&code, 7), list(want));
        // mov ecx, 5; lea eax, [rdi + rcx]: how the 5 gets there is only part
        // of where the data come from.
        let code = [0xb9, 5, 0, 0, 0, 0x8d, 0x04, 0x0f];
        assert_eq!(kept(&code, 7), list([&[1], &[1], &[0, 1], &[0, 1]]));
    }

    /// Is the slice wrong without the needs that `drop` removes?
    fn needs(recording: &Recording, slice: &mut Slice, drop: fn(&mut Bits)) -> bool {
        let old = slice.start.clone();
        drop(&mut slice.start);
        let found = (0..20).any(|seed| recording.check(slice, seed).is_err());
        slice.start = old;
        found
    }

    #[test]
    fn an_operand_of_cpuid_is_a_condition() {
        // mov eax, edi; and eax, 1; cpuid; mov rax, rdi
        let code = [0x89, 0xf8, 0x83, 0xe0, 1, 0x0f, 0xa2, 0x48, 0x89, 0xf8];
        let want = [&[3][..], &[0, 1, 2, 3], &[3], &[0, 1, 2, 3]];
        assert_eq!(kept(&code, 7), list(want));
        // Without the last instruction the results depend on the operand.
        assert_eq!(kept(&code[..7], 7), list([&[0, 1, 2]; 4]));
        let mut fixture = program(&code[..7]);
        fixture.set("x", 7).unwrap();
        let recording = Recording::new(&fixture, 100).unwrap();
        for follow in Follow::ALL {
            let mut slice = recording.slice(follow);
            recording.check(&slice, 0).unwrap();
            assert_eq!(slice.start.regs[Reg::RDI.0 as usize], 1);
            let drop = |bits: &mut Bits| bits.regs[Reg::RDI.0 as usize] = 0;
            assert!(needs(&recording, &mut slice, drop), "{follow:?}");
        }
    }

    #[test]
    fn instructions_that_the_run_writes() {
        // mov [rip + 1], dl; mov al, 0: the program writes the 0, so al is dl.
        let code = [0x88, 0x15, 1, 0, 0, 0, 0xb0, 0, 0x31, 0xc0];
        // xor eax, eax: with it the written instruction changes no result, but
        // it could have been a jump.
        let without = ([0, 0, 0xff, 0xff], &[true][..]);
        let with = ([0, 0, 0, 0xff], &[false, true][..]);
        for (len, (needed, rest)) in [(8, without), (10, with)] {
            let mut fixture = self_writing(&code[..len]);
            fixture.cpu.set(Reg::RDX, 7);
            let recording = Recording::new(&fixture, 100).unwrap();
            for (follow, bits) in Follow::ALL.into_iter().zip(needed) {
                let mut slice = recording.slice(follow);
                recording.check(&slice, 0).unwrap();
                assert_eq!(slice.kept[0], bits != 0, "{follow:?}");
                assert_eq!(slice.kept[1..], *rest, "{follow:?}");
                assert_eq!(slice.start.regs[Reg::RDX.0 as usize], bits, "{follow:?}");
                let drop = |bits: &mut Bits| bits.regs[Reg::RDX.0 as usize] = 0;
                let found = needs(&recording, &mut slice, drop);
                assert_eq!(found, bits != 0, "{follow:?}");
            }
        }
    }

    /// An instruction that is written with other bytes is another one.
    #[test]
    fn instructions_that_are_written_again() {
        for (byte, distinct) in [(1, 2), (2, 3)] {
            // l: add al, 1; mov byte [l + 1], byte; inc cl; cmp cl, 2; jne l
            let code = [
                0x04, 1, 0xc6, 0x05, 0xf8, 0xff, 0xff, 0xff, byte, 0xfe, 0xc1, 0x80, 0xf9, 2, 0x75,
                0xf0,
            ];
            let recording = Recording::new(&self_writing(&code), 100).unwrap();
            let slice = recording.slice(Follow::Data);
            recording.check(&slice, 0).unwrap();
            let kept: Vec<usize> = (0..recording.len()).filter(|&i| slice.kept[i]).collect();
            assert_eq!(kept, [0, 1, 5]);
            assert_eq!(recording.distinct(&slice), distinct);
        }
    }

    /// The byte that the run writes is the tenth of an instruction.
    #[test]
    fn long_instructions_that_the_run_writes() {
        // mov [rip + 9], dl; mov rax, 0
        let code = [0x88, 0x15, 9, 0, 0, 0, 0x48, 0xb8, 0, 0, 0, 0, 0, 0, 0, 0];
        let mut fixture = self_writing(&code);
        fixture.cpu.set(Reg::RDX, 7);
        let recording = Recording::new(&fixture, 100).unwrap();
        for follow in [Follow::Data, Follow::Everything] {
            let slice = recording.slice(follow);
            recording.check(&slice, 0).unwrap();
            assert_eq!(slice.kept, [true, true], "{follow:?}");
            assert_eq!(slice.start.regs[Reg::RDX.0 as usize], 0xff, "{follow:?}");
        }
    }

    /// What an instruction writes to itself comes too late to be executed.
    #[test]
    fn an_instruction_that_writes_to_itself() {
        // mov [rip + 6], dl; mov byte [rip - 1], 0; mov rax, rdi: the first one
        // writes the 0, and the second one writes it once more.
        let code = [
            0x88, 0x15, 6, 0, 0, 0, 0xc6, 0x05, 0xff, 0xff, 0xff, 0xff, 0, 0x48, 0x89, 0xf8,
        ];
        let mut fixture = self_writing(&code);
        fixture.cpu.set(Reg::RDX, 7);
        let recording = Recording::new(&fixture, 100).unwrap();
        let slice = recording.slice(Follow::Everything);
        recording.check(&slice, 0).unwrap();
        assert_eq!(slice.kept, [true, false, true]);
        assert_eq!(slice.start.regs[Reg::RDX.0 as usize], 0xff);
    }

    /// Where the run goes, and which memory it reads.
    #[test]
    fn targets_and_addresses() {
        // lea rcx, [rip + 3]; jmp rcx; nop; mov eax, edi
        let code = [0x48, 0x8d, 0x0d, 3, 0, 0, 0, 0xff, 0xe1, 0x90, 0x89, 0xf8];
        let want: [&[usize]; 4] = [&[2], &[2], &[2], &[0, 1, 2]];
        assert_eq!(kept(&code, 7), list(want));
        // mov rcx, rsi; mov rax, [rcx]; shr rax, 8; add rax, rdi: the lowest
        // byte is loaded and not used.
        let code = [
            0x48, 0x89, 0xf1, 0x48, 0x8b, 0x01, 0x48, 0xc1, 0xe8, 8, 0x48, 0x01, 0xf8,
        ];
        let want: [&[usize]; 4] = [&[3], &[3], &[1, 2, 3], &[0, 1, 2, 3]];
        assert_eq!(kept(&code, 7), list(want));
        // xor eax, eax; cpuid; mov rax, rdi: nothing of CPUID is used, and what
        // it is asked for is the same on every path.
        let code = [0x31, 0xc0, 0x0f, 0xa2, 0x48, 0x89, 0xf8];
        assert_eq!(kept(&code, 7), list([&[2]; 4]));
    }

    /// What the check of a slice has to notice.
    #[test]
    fn stores_that_are_left_out() {
        // mov [rsi], rdi; mov [rsi], rdi; mov rax, [rsi]: the second store
        // writes what is there already, but that is not known without it.
        let code = [0x48, 0x89, 0x3e, 0x48, 0x89, 0x3e, 0x48, 0x8b, 0x06];
        let mut fixture = program(&code);
        fixture.set("x", 0x0123_4567_89ab_cdef).unwrap();
        let recording = Recording::new(&fixture, 100).unwrap();
        let mut slice = recording.slice(Follow::Data);
        assert_eq!(slice.kept, [false, true, true]);
        assert!(!needs(&recording, &mut slice, |_| {}));
        slice.kept = vec![true, false, true];
        assert!(needs(&recording, &mut slice, |_| {}));
        // With memory as the output, its last byte counts as well.
        let output = format!("name = 'm'\nsize = 8\nmem = {DATA}");
        fixture.manifest.output = vec![toml::from_str(&output).unwrap()];
        let recording = Recording::new(&fixture, 100).unwrap();
        let mut slice = recording.slice(Follow::Data);
        assert_eq!(slice.kept, [false, true, false]);
        let drop = |bits: &mut Bits| bits.regs[Reg::RDI.0 as usize] = u64::MAX >> 8;
        assert!(needs(&recording, &mut slice, drop));
    }

    /// A run of one instruction that puts a temporary into rbx, of which `bits`
    /// are wanted at the end.
    fn single(mut ops: Vec<Uop>, src: Tmp, start: &Cpu, bits: u64) -> Recording {
        let reg = Reg::RBX;
        ops.push(Uop::Set { reg, src });
        let micro = Micro {
            pc: CODE,
            bytes: [0x90; 15],
            len: 1,
            ops: ops.into(),
            flow: Flow::Next,
            tmps: src + 1,
            is_call: false,
        };
        micro.check().unwrap();
        let mut image = Image::new();
        image.set_environment(Environment::apple(Signing::Arm64e));
        let mut recording = Recording {
            code: vec![Code::new(&micro, 0)],
            steps: vec![0],
            addresses: Vec::new(),
            choices: Vec::new(),
            unknown: FxHashMap::default(),
            dependent: FxHashSet::default(),
            wanted: Bits::none(),
            image,
            start: start.clone(),
            end: start.clone(),
        };
        recording.wanted.regs[reg.0 as usize] = bits;
        let mut run = Run::new(&recording, None, 0);
        run.execute(&micro, &[], None, &[]);
        recording.end.lanes = run.regs;
        recording
    }

    /// Which temporaries depend on an input is kept in words of 64 bits. Here
    /// rax is an input and rcx is not, with constants in the temporaries before
    /// them.
    #[test]
    fn many_temporaries() {
        let mut start = Cpu::default();
        start.set(Reg::RAX, 5);
        start.set(Reg::RCX, 7);
        for first in [0, 31, 40, 70, 130] {
            let (op, w, value) = (BinOp::Add, 64, 0);
            let constants = (0..first).map(|dst| Uop::Const { dst, w, value });
            let mut ops: Vec<Uop> = constants.collect();
            let [a, b, dst] = [first, first + 1, first + 2];
            for (dst, reg) in [(a, Reg::RAX), (b, Reg::RCX)] {
                ops.push(Uop::Get { dst, reg });
            }
            ops.push(Uop::Bin { op, w, dst, a, b });
            let mut recording = single(ops, dst, &start, u64::MAX);
            let mut unknown = [0; 3];
            for t in [a, dst] {
                unknown[t as usize / 64] |= 1 << (t % 64);
            }
            recording.unknown.insert(0, unknown.into());
            let slice = recording.slice(Follow::Formulas);
            recording.check(&slice, 0).unwrap();
            let needed = [Reg::RAX, Reg::RCX].map(|r| slice.start.regs[r.0 as usize]);
            assert_eq!(needed, [u64::MAX, 0], "from {first} on");
        }
    }

    /// Operations that put something into temporary 6, and the widths of their
    /// operands 3, 4 and 5 and of the result.
    fn operations(w: u8) -> Vec<(Vec<Uop>, [u8; 4])> {
        use BinOp::{Add, And, Ashr, Eq, Lshr, Mul, MulHiS, MulHiU, Or, Shl, Slt, Sub, Ult, Xor};
        use FlagRule::{AddCarry, AddOverflow, HalfCarry, Parity, Sign, SubBorrow, SubOverflow};
        let [a, b, c, dst] = [3, 4, 5, 6];
        let mut all = Vec::new();
        let uns = [UnOp::Not, UnOp::Neg, UnOp::Ctz, UnOp::Clz, UnOp::ParityEven];
        for op in uns {
            let of = vec![Uop::Un { op, w, dst, a }];
            all.push((of, [w, w, w, op.result_width(w)]));
        }
        let bins = [
            Add, Sub, Mul, MulHiU, MulHiS, And, Or, Xor, Shl, Lshr, Ashr, Eq, Ult, Slt,
        ];
        for op in bins {
            let of = vec![Uop::Bin { op, w, dst, a, b }];
            all.push((of, [w, w, w, op.result_width(w)]));
        }
        let divisions = [TerOp::DivQU, TerOp::DivRU, TerOp::DivQS, TerOp::DivRS];
        for op in divisions.into_iter().chain([TerOp::Ite]) {
            let first = if op == TerOp::Ite { 1 } else { w };
            let of = Uop::Ter {
                op,
                w,
                dst,
                a,
                b,
                c,
            };
            all.push((vec![of], [first, w, w, w]));
        }
        for (rule, count, [x, z]) in [
            (FlagRule::Bit, 1, [1, w]),
            (FlagRule::Zero, 1, [w, w]),
            (Sign, 1, [w, w]),
            (Parity, 1, [w, w]),
            (AddCarry, 3, [w, 1]),
            (SubBorrow, 3, [w, 1]),
            (AddOverflow, 3, [w, w]),
            (SubOverflow, 3, [w, w]),
            (HalfCarry, 3, [w, w]),
        ] {
            let flag = Flag::Cf;
            let [b, c] = if count == 1 { [0, 0] } else { [b, c] };
            let set = Uop::SetFlag {
                flag,
                rule,
                w,
                a,
                b,
                c,
            };
            all.push((vec![set, Uop::GetFlag { dst, flag }], [x, w, z, 1]));
        }
        let half = w / 2;
        let field = Uop::Extract {
            dst,
            a,
            from: w,
            lo: 3,
            w: half,
        };
        all.push((vec![field], [w, w, w, half]));
        let pair = Uop::Concat {
            dst,
            hi: a,
            hi_w: half,
            lo: b,
            lo_w: half,
        };
        all.push((vec![pair], [half, half, w, w]));
        let (from, to) = (half, w);
        all.push((vec![Uop::Zext { dst, a, from, to }], [half, w, w, w]));
        all.push((vec![Uop::Sext { dst, a, from, to }], [half, w, w, w]));
        if w == 64 {
            let sign = Uop::Sign {
                dst,
                key: KeyName::Ib,
                data: a,
                modifier: b,
            };
            all.push((vec![sign], [w; 4]));
        }
        for op in PolynomialOp::ALL {
            let b = if op.is_product() { b } else { a };
            if op.has_width(w) {
                let of = vec![Uop::Polynomial { op, w, dst, a, b }];
                all.push((of, [w; 4]));
            }
        }
        all
    }

    /// In the check every bit is random that the walk does not ask for.
    #[test]
    fn every_operation_asks_for_enough() {
        let mut noise = Noise(5);
        for (of, widths) in [8, 32, 64].into_iter().flat_map(operations) {
            for round in 0..300 {
                let [.., out] = widths;
                let mut start = Cpu::default();
                let mut ops = Vec::new();
                for (i, reg) in [Reg::RAX, Reg::RCX, Reg::RDX].into_iter().enumerate() {
                    let any = noise.next();
                    // Words with few bits show what random ones hide.
                    let kinds = [any, any & 15, !(any & 15), 1 << (any % 64)];
                    start.set(reg, kinds[noise.next() as usize % 4]);
                    let (a, dst, w) = (i as Tmp, i as Tmp + 3, widths[i]);
                    ops.push(Uop::Get { dst: a, reg });
                    ops.push(if noise.next().is_multiple_of(4) {
                        // Mostly less than the width, for shifts.
                        let value = (any % (w as u64 + 8)) & mask(w);
                        Uop::Const { dst, w, value }
                    } else {
                        let (from, lo) = (64, 0);
                        Uop::Extract {
                            dst,
                            a,
                            from,
                            lo,
                            w,
                        }
                    });
                }
                ops.extend(&of);
                let src = if out == 64 { 6 } else { 7 };
                if out < 64 {
                    let (dst, a, from, to) = (7, 6, out, 64);
                    ops.push(Uop::Zext { dst, a, from, to });
                }
                // Often a single bit, because the highest one asks for the most.
                let bits = match round % 3 {
                    0 => noise.next() & mask(out),
                    _ => 1 << (noise.next() % out as u64),
                };
                let recording = single(ops, src, &start, bits);
                let slice = recording.slice(Follow::Data);
                for seed in 0..4 {
                    let checked = recording.check(&slice, seed);
                    assert_eq!(checked, Ok(()), "{of:?} of {start:x?} for {bits:#x}");
                }
            }
        }
    }

    /// The needs of a slice name the inputs, down to the bit.
    #[test]
    fn needs_are_bits() {
        // movzx eax, dil; and eax, 0x18
        let fixture = program(&[0x40, 0x0f, 0xb6, 0xc7, 0x83, 0xe0, 0x18]);
        let recording = Recording::new(&fixture, 100).unwrap();
        for follow in Follow::ALL {
            let slice = recording.slice(follow);
            let needs = slice.start.of(&fixture.manifest.input[0]);
            assert_eq!(needs, BTreeMap::from([("x".to_string(), 0x18)]));
            assert_eq!(slice.start.regs.iter().filter(|&&b| b != 0).count(), 1);
            assert!(slice.start.memory().is_empty());
        }
    }

    #[test]
    fn bits_of_memory() {
        let mut bits = Bits::none();
        bits.add(0x1005, 4, 0x0102_0304);
        assert_eq!(bits.memory(), [(0x1005, 4)]);
        assert_eq!([5, 6, 7, 8].map(|n| bits.byte(0x1000 + n)), [4, 3, 2, 1]);
        assert_eq!(bits.take(0x1004, 4), 0x0203_0400);
        assert_eq!(bits.memory(), [(0x1008, 1)]);
        assert_eq!(bits.take(0x1001, 8), 1 << 56);
        assert!(bits.memory().is_empty());
        for (bits, all) in [(0, 0), (1, 1), (0x10, 0x1f), (1 << 63, u64::MAX)] {
            assert_eq!(up_to(bits), all);
        }
    }

    /// Slices of protected programs hold with random bits everywhere else, and
    /// hardly ever without one of their instructions.
    #[test]
    fn slices_of_protected_code() {
        let mut fixture = load("fibonacci.toml");
        fixture.set("n", 3).unwrap();
        let recording = Recording::new(&fixture, 1_000_000).unwrap();
        let mut sizes = Vec::new();
        for follow in Follow::ALL {
            let mut slice = recording.slice(follow);
            for seed in 0..5 {
                recording.check(&slice, seed).unwrap();
            }
            let steps: Vec<usize> = (0..recording.len()).filter(|&i| slice.kept[i]).collect();
            sizes.push(steps.len());
            let mut missed = 0;
            for i in 0..40.min(steps.len()) {
                let step = steps[i * steps.len() / 40.min(steps.len())];
                slice.kept[step] = false;
                missed += recording.check(&slice, 1).is_ok() as usize;
                slice.kept[step] = true;
            }
            let count = steps.len();
            println!("{follow:?}: {count} steps, {missed} of 40 not needed");
            assert!(missed <= 4);
        }
        // With a given path the result is a number, which one instruction
        // writes.
        assert_eq!(sizes[0], 1);
        assert!(sizes.is_sorted());
    }
}
