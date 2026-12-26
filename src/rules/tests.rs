//! Random programs, worked out in four ways that must agree.
//!
//! A program is a list of steps over earlier steps. Each step is computed
//! directly with [`crate::word`], through the constructors of [`Graph`] with
//! variables for the inputs, through the same constructors with numbers for the
//! inputs, and by z3. The first is the reference.

use super::*;
use crate::smt::{self, Limits, Proof};
use crate::term::{LeafId, NoRom, Rom};
use crate::word::FlagRule;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

thread_local! {
    static FIRED: RefCell<Vec<&'static str>> = const { RefCell::new(Vec::new()) };
}

pub(super) fn fired(name: &'static str) {
    FIRED.with_borrow_mut(|f| f.push(name));
}

fn take_fired() -> BTreeSet<&'static str> {
    FIRED.with_borrow_mut(|f| f.drain(..).collect())
}

/// The name of every rule, as written in the source.
fn rule_names() -> BTreeSet<&'static str> {
    let mut names = BTreeSet::new();
    for line in include_str!("../rules.rs").lines() {
        if let Some(rest) = line.trim().strip_prefix("rule!(\"") {
            let name = rest.strip_suffix("\");").expect("a rule on one line");
            assert!(names.insert(name), "two rules are called {name:?}");
        }
    }
    assert!(names.len() > 100, "found only {} rules", names.len());
    names
}

fn next(s: &mut u64) -> u64 {
    *s ^= *s >> 12;
    *s ^= *s << 25;
    *s ^= *s >> 27;
    s.wrapping_mul(0x2545_f491_4f6c_dd1d)
}

/// Six bytes at `BASE`, so that a small index can be inside or outside.
struct Small;

const BASE: u64 = 0x100;
const BYTES: [u8; 6] = [0x00, 0xff, 0x7f, 0x80, 0x01, 0xa5];

impl Rom for Small {
    fn load(&self, addr: u64, size: u8) -> Option<u64> {
        (0..size as u64).try_fold(0, |v, i| {
            let at = addr.wrapping_add(i).wrapping_sub(BASE);
            Some(v | (*BYTES.get(at as usize)? as u64) << (8 * i))
        })
    }
}

/// Operands are positions of earlier steps.
#[derive(Clone, Copy, Debug)]
enum Step {
    Input(usize),
    Const(u64),
    Un(UnOp, usize),
    Bin(BinOp, usize, usize),
    Ter(TerOp, usize, usize, usize),
    Extract(usize, u8),
    Concat(usize, usize),
    Zext(usize),
    Sext(usize),
    Load(usize),
    Flag(FlagRule, usize, usize, usize),
}

/// The value of a step, or `None` if it needs a load from outside the image.
fn compute(
    step: Step,
    w: u8,
    widths: &[u8],
    inputs: &[u64],
    v: impl Fn(usize) -> Option<u64>,
) -> Option<u64> {
    Some(match step {
        Step::Input(n) => inputs[n],
        Step::Const(c) => c,
        Step::Un(op, a) => word::un(op, widths[a], v(a)?),
        Step::Bin(op, a, b) => word::bin(op, widths[a], v(a)?, v(b)?),
        Step::Ter(TerOp::Ite, k, b, c) => {
            if v(k)? != 0 {
                v(b)?
            } else {
                v(c)?
            }
        }
        Step::Ter(op, a, b, c) => word::ter(op, w, v(a)?, v(b)?, v(c)?),
        Step::Extract(a, lo) => word::extract(v(a)?, lo, w),
        Step::Concat(hi, lo) => word::concat(v(hi)?, v(lo)?, widths[lo]),
        Step::Zext(a) => v(a)?,
        Step::Sext(a) => word::sext64(v(a)?, widths[a]) as u64 & mask(w),
        Step::Load(a) => Small.load(v(a)?, w / 8)?,
        Step::Flag(rule, a, b, c) => word::flag(rule, widths[a], v(a)?, v(b)?, v(c)?),
    })
}

/// The step through the constructors, that is, with the rules.
fn build(g: &mut Graph, step: Step, w: u8, inputs: &[TermId], t: &[TermId]) -> TermId {
    match step {
        Step::Input(n) => inputs[n],
        Step::Const(c) => g.constant(w, c),
        Step::Un(op, a) => g.un(op, t[a]),
        Step::Bin(op, a, b) => g.bin(op, t[a], t[b]),
        Step::Ter(op, a, b, c) => g.ter(op, t[a], t[b], t[c]),
        Step::Extract(a, lo) => g.extract(t[a], lo, w),
        Step::Concat(hi, lo) => g.concat(t[hi], t[lo]),
        Step::Zext(a) => g.zext(t[a], w),
        Step::Sext(a) => g.sext(t[a], w),
        Step::Load(a) => g.load(t[a], w / 8),
        Step::Flag(rule, a, b, c) => g.flag(rule, t[a], t[b], t[c]),
    }
}

/// The step as one node, without the rules. Flags are not a node.
fn plain(g: &mut Graph, step: Step, w: u8, inputs: &[TermId], t: &[TermId]) -> Option<TermId> {
    let node = match step {
        Step::Input(n) => return Some(inputs[n]),
        Step::Const(value) => Node::Const { w, value },
        Step::Un(op, a) => Node::Un {
            op,
            w: g.width(t[a]),
            a: t[a],
        },
        Step::Bin(op, a, b) => Node::Bin {
            op,
            w: g.width(t[a]),
            a: t[a],
            b: t[b],
        },
        Step::Ter(op, a, b, c) => Node::Ter {
            op,
            w,
            a: t[a],
            b: t[b],
            c: t[c],
        },
        Step::Extract(a, _) if g.width(t[a]) == w => return Some(t[a]),
        Step::Extract(a, lo) => Node::Extract { a: t[a], lo, w },
        Step::Concat(hi, lo) => Node::Concat {
            hi: t[hi],
            lo: t[lo],
        },
        Step::Zext(a) | Step::Sext(a) if g.width(t[a]) == w => return Some(t[a]),
        Step::Zext(a) => Node::Zext { a: t[a], w },
        Step::Sext(a) => Node::Sext { a: t[a], w },
        Step::Load(a) => Node::Load {
            addr: t[a],
            size: w / 8,
        },
        Step::Flag(..) => return None,
    };
    Some(g.intern(node))
}

/// A program and the source of its random choices.
struct Program {
    seed: u64,
    /// Width that most steps have.
    main: u8,
    inputs: Vec<u8>,
    steps: Vec<Step>,
    widths: Vec<u8>,
}

impl Program {
    fn new(seed: u64, inputs: &[u8]) -> Program {
        let mut p = Program {
            seed,
            main: inputs[0],
            inputs: inputs.to_vec(),
            steps: Vec::new(),
            widths: Vec::new(),
        };
        for (n, &w) in inputs.iter().enumerate() {
            p.push(Step::Input(n), w);
        }
        p
    }

    fn below(&mut self, n: u64) -> u64 {
        // The low bits of the generator are its weakest.
        (next(&mut self.seed) >> 16) % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn choose<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }

    fn push(&mut self, step: Step, w: u8) -> usize {
        self.steps.push(step);
        self.widths.push(w);
        self.steps.len() - 1
    }

    /// Words at which something tends to happen, and any others.
    fn word(&mut self, w: u8) -> u64 {
        let m = mask(w);
        let any = next(&mut self.seed);
        let bit = 1u64 << self.below(w as u64);
        let v = match self.below(10) {
            0 => 0,
            1 => 1,
            2 => m,
            3 => m >> 1,
            4 => (m >> 1) + 1,
            5 => bit,
            6 => bit - 1,
            7 => self.below(2 * w as u64),
            8 => (m >> self.below(w as u64)) & !(bit - 1),
            _ => any,
        };
        v & m
    }

    /// A step of the given width.
    fn operand(&mut self, w: u8) -> usize {
        let have: Vec<usize> = (0..self.steps.len())
            .filter(|&i| self.widths[i] == w)
            .collect();
        if have.is_empty() || self.one_in(6) {
            let c = self.word(w);
            return self.push(Step::Const(c), w);
        }
        self.choose(&have)
    }

    fn any(&mut self) -> usize {
        self.below(self.steps.len() as u64) as usize
    }

    fn grow(&mut self) {
        let w = match self.below(4) {
            0 => {
                let i = self.any();
                self.widths[i]
            }
            _ => self.main,
        };
        match self.below(60) {
            59 => {
                // A multiple, compared with a constant.
                let x = self.operand(w);
                let t = if w == 1 || self.one_in(2) {
                    let odd = self.word(w) | 1;
                    let odd = self.push(Step::Const(odd), w);
                    self.push(Step::Bin(BinOp::Mul, x, odd), w)
                } else {
                    let k = 1 + self.below(w as u64 - 1);
                    let k = self.push(Step::Const(k), w);
                    let shifted = self.push(Step::Bin(BinOp::Shl, x, k), w);
                    let (a, b) = if self.one_in(2) {
                        (x, shifted)
                    } else {
                        (shifted, x)
                    };
                    self.push(Step::Bin(BinOp::Add, a, b), w)
                };
                let c = self.word(w);
                let c = self.push(Step::Const(c), w);
                self.push(Step::Bin(BinOp::Eq, t, c), 1);
            }
            58 => {
                // A bit above or below a field, compared with a constant.
                let (a, b) = (self.any(), self.any());
                let n = 1 + self.below(self.widths[b].min(63) as u64) as u8;
                let at = self.below(self.widths[a] as u64) as u8;
                let bit = self.push(Step::Extract(a, at), 1);
                let field = self.push(Step::Extract(b, 0), n);
                let (hi, lo) = if self.one_in(2) {
                    (bit, field)
                } else {
                    (field, bit)
                };
                let both = self.push(Step::Concat(hi, lo), n + 1);
                let c = self.word(n + 1);
                let c = self.push(Step::Const(c), n + 1);
                self.push(Step::Bin(BinOp::Eq, both, c), 1);
            }
            57 => {
                // Two values of the same width, compared after widening.
                let (a, b) = (self.any(), self.any());
                let most = self.widths[a].min(self.widths[b]).min(63);
                let n = 1 + self.below(most as u64) as u8;
                let to = n + 1 + self.below(64 - n as u64) as u8;
                let [a, b] = [a, b].map(|t| {
                    let field = self.push(Step::Extract(t, 0), n);
                    self.push(Step::Zext(field), to)
                });
                let op = [BinOp::Eq, BinOp::Ult][self.below(2) as usize];
                self.push(Step::Bin(op, a, b), 1);
            }
            56 => {
                // The sum of two values without a common bit.
                let (a, b) = (self.any(), self.any());
                let n = 1 + self.below(self.widths[a].min(32) as u64) as u8;
                let m = 1 + self.below(self.widths[b].min(64 - n) as u64) as u8;
                let to = n + m + self.below(65 - n as u64 - m as u64) as u8;
                let low = self.push(Step::Extract(a, 0), n);
                let low = self.push(Step::Zext(low), to);
                let high = self.push(Step::Extract(b, 0), m);
                let zeros = self.push(Step::Const(0), n);
                let high = self.push(Step::Concat(high, zeros), n + m);
                let high = self.push(Step::Zext(high), to);
                let (a, b) = if self.one_in(2) {
                    (low, high)
                } else {
                    (high, low)
                };
                self.push(Step::Bin(BinOp::Add, a, b), to);
            }
            53 => {
                // Exclusive or, spelled with AND, OR and complements.
                let (x, y) = (self.operand(w), self.operand(w));
                let [nx, ny] = [x, y].map(|t| self.push(Step::Un(UnOp::Not, t), w));
                let (first, second, last) = match self.below(3) {
                    0 => {
                        let both = self.push(Step::Bin(BinOp::And, x, y), w);
                        let either = self.push(Step::Bin(BinOp::Or, x, y), w);
                        let not = self.push(Step::Un(UnOp::Not, both), w);
                        (either, not, BinOp::And)
                    }
                    1 => {
                        let both = self.push(Step::Bin(BinOp::And, x, y), w);
                        let either = self.push(Step::Bin(BinOp::Or, x, y), w);
                        let not = self.push(Step::Un(UnOp::Not, either), w);
                        (both, not, BinOp::Or)
                    }
                    _ => {
                        let left = self.push(Step::Bin(BinOp::And, x, ny), w);
                        let right = self.push(Step::Bin(BinOp::And, nx, y), w);
                        (left, right, BinOp::Or)
                    }
                };
                let (a, b) = if self.one_in(2) {
                    (first, second)
                } else {
                    (second, first)
                };
                self.push(Step::Bin(last, a, b), w);
            }
            54..=55 => {
                // Fields put together, complemented, and put together again.
                let (a, b) = (self.any(), self.any());
                let n = 1 + self.below(self.widths[a].min(30) as u64) as u8;
                let m = 1 + self.below(self.widths[b].min(30) as u64) as u8;
                let low = self.push(Step::Extract(a, 0), n);
                let high = if self.one_in(3) {
                    self.push(Step::Const(mask(m)), m)
                } else {
                    let at = self.below((self.widths[b] - m) as u64 + 1) as u8;
                    self.push(Step::Extract(b, at), m)
                };
                let t = self.push(Step::Concat(high, low), n + m);
                let t = self.push(Step::Un(UnOp::Not, t), n + m);
                let below = self.any();
                let k = self.widths[below].min(64 - n - m);
                let below = self.push(Step::Extract(below, 0), k);
                self.push(Step::Concat(t, below), n + m + k);
            }
            52 => {
                // A product with a negated operand.
                let x = self.operand(w);
                let x = self.push(Step::Un(UnOp::Neg, x), w);
                let y = if self.one_in(2) {
                    let c = self.word(w);
                    self.push(Step::Const(c), w)
                } else {
                    self.operand(w)
                };
                self.push(Step::Bin(BinOp::Mul, x, y), w);
            }
            46..=48 => {
                // An operand that is absorbed: x and x or its complement in
                // two operations of AND and OR.
                let (x, y) = (self.operand(w), self.operand(w));
                let mut sides = [x, x];
                match self.below(3) {
                    0 => {}
                    side => sides[side as usize - 1] = self.push(Step::Un(UnOp::Not, x), w),
                }
                let ops = [BinOp::And, BinOp::Or];
                let inner = self.choose(&ops);
                let (a, b) = if self.one_in(2) {
                    (sides[0], y)
                } else {
                    (y, sides[0])
                };
                let t = self.push(Step::Bin(inner, a, b), w);
                let outer = self.choose(&ops);
                let (a, b) = if self.one_in(2) {
                    (sides[1], t)
                } else {
                    (t, sides[1])
                };
                self.push(Step::Bin(outer, a, b), w);
            }
            49 => {
                // A choice between two constants, complemented or compared.
                let k = self.operand(1);
                let values = [self.word(w), self.word(w), self.word(w)];
                let c = values.map(|c| self.push(Step::Const(c), w));
                let t = self.push(Step::Ter(TerOp::Ite, k, c[0], c[1]), w);
                self.push(Step::Un(UnOp::Not, t), w);
                let other = self.choose(&c);
                self.push(Step::Bin(BinOp::Eq, t, other), 1);
                // And between a constant bit and another one.
                let value = self.word(1);
                let (c, x) = (self.push(Step::Const(value), 1), self.operand(1));
                let (x, y) = if self.one_in(2) { (x, c) } else { (c, x) };
                self.push(Step::Ter(TerOp::Ite, k, x, y), 1);
            }
            50..=51 => {
                // A narrow value made negative and extended, or extended,
                // negated and cut.
                let a = self.any();
                let n = 1 + self.below(self.widths[a].min(63) as u64) as u8;
                let x = self.push(Step::Extract(a, 0), n);
                let to = n + 1 + self.below(64 - n as u64) as u8;
                if self.one_in(2) {
                    let top = self.word(n) | 1 << (n - 1);
                    let top = self.push(Step::Const(top), n);
                    let t = self.push(Step::Bin(BinOp::Or, x, top), n);
                    let negative = self.push(Step::Sext(t), to);
                    let positive = self.push(Step::Zext(x), to);
                    let (a, b) = if self.one_in(2) {
                        (negative, positive)
                    } else {
                        (positive, negative)
                    };
                    self.push(Step::Bin(BinOp::Slt, a, b), 1);
                    let t = self.push(Step::Sext(x), to);
                    let more = to + self.below(65 - to as u64) as u8;
                    self.push(Step::Sext(t), more);
                } else {
                    let t = self.push(Step::Zext(x), to);
                    let t = self.push(Step::Un(UnOp::Neg, t), to);
                    let m = 1 + self.below(to as u64) as u8;
                    self.push(Step::Extract(t, 0), m);
                }
            }
            44..=45 => {
                // A choice between a constant bit and one that is loaded from
                // an address that may be outside the image.
                let a = self.any();
                let index = self.push(Step::Zext(a), 64);
                let base = self.push(Step::Const(BASE), 64);
                let addr = self.push(Step::Bin(BinOp::Add, base, index), 64);
                let load = self.push(Step::Load(addr), 8);
                let at = self.below(8) as u8;
                let bit = self.push(Step::Extract(load, at), 1);
                let value = self.word(1);
                let c = self.push(Step::Const(value), 1);
                let k = self.operand(1);
                let (x, y) = if self.one_in(2) { (bit, c) } else { (c, bit) };
                self.push(Step::Ter(TerOp::Ite, k, x, y), 1);
            }
            42..=43 => {
                // An operand that meets itself again one operation later.
                let ops = [BinOp::Add, BinOp::Sub, BinOp::Sub, BinOp::Xor];
                let (a, b) = (self.operand(w), self.operand(w));
                let first = self.choose(&ops);
                let t = self.push(Step::Bin(first, a, b), w);
                let again = if self.one_in(2) { a } else { b };
                let (x, y) = if self.one_in(2) {
                    (t, again)
                } else {
                    (again, t)
                };
                let second = self.choose(&ops);
                self.push(Step::Bin(second, x, y), w);
            }
            32..=35 => self.same_on_both_sides(w),
            36..=38 => self.two_constants(w),
            39..=40 => {
                // Two comparisons of the same operands, combined.
                let (a, b) = (self.operand(w), self.operand(w));
                let compare = [BinOp::Eq, BinOp::Ult, BinOp::Slt];
                let (first, second) = (self.choose(&compare), self.choose(&compare));
                let x = self.push(Step::Bin(first, a, b), 1);
                let (a, b) = if self.one_in(2) { (b, a) } else { (a, b) };
                let y = self.push(Step::Bin(second, a, b), 1);
                let op = self.choose(&[BinOp::Or, BinOp::Or, BinOp::And, BinOp::Xor]);
                self.push(Step::Bin(op, x, y), 1);
            }
            41 => {
                // A constant field beside another, compared with a number that
                // may have the same field.
                let x = self.any();
                let from = self.widths[x];
                let n = 1 + self.below(4) as u8;
                if from + n <= 64 {
                    let field = self.word(n);
                    let c = self.push(Step::Const(field), n);
                    let other = self.word(from);
                    let (hi, lo, k) = if self.one_in(2) {
                        (c, x, word::concat(field, other, from))
                    } else {
                        (x, c, word::concat(other, field, n))
                    };
                    let t = self.push(Step::Concat(hi, lo), from + n);
                    let k = self.push(Step::Const(k), from + n);
                    self.push(Step::Bin(BinOp::Eq, t, k), 1);
                }
            }
            0..=4 => {
                let mut ops = vec![UnOp::Not, UnOp::Not, UnOp::Neg];
                if w >= 8 {
                    ops.extend([UnOp::Ctz, UnOp::Clz, UnOp::ParityEven]);
                }
                let op = self.choose(&ops);
                let a = self.operand(w);
                self.push(Step::Un(op, a), op.result_width(w));
            }
            5..=16 => {
                let op = self.choose(&[
                    BinOp::Add,
                    BinOp::Add,
                    BinOp::Sub,
                    BinOp::Sub,
                    BinOp::Mul,
                    BinOp::MulHiU,
                    BinOp::MulHiS,
                    BinOp::And,
                    BinOp::And,
                    BinOp::Or,
                    BinOp::Or,
                    BinOp::Xor,
                    BinOp::Xor,
                    BinOp::Shl,
                    BinOp::Lshr,
                    BinOp::Ashr,
                    BinOp::Eq,
                    BinOp::Eq,
                    BinOp::Ult,
                    BinOp::Slt,
                ]);
                let (a, b) = (self.operand(w), self.operand(w));
                self.push(Step::Bin(op, a, b), op.result_width(w));
            }
            17..=19 => {
                let (k, b, c) = (self.operand(1), self.operand(w), self.operand(w));
                self.push(Step::Ter(TerOp::Ite, k, b, c), w);
            }
            20 => {
                let op = self.choose(&[TerOp::DivQU, TerOp::DivRU, TerOp::DivQS, TerOp::DivRS]);
                let a = if self.one_in(2) {
                    self.push(Step::Const(0), w)
                } else {
                    self.operand(w)
                };
                let c = match self.below(4) {
                    0 => {
                        let c = self.word(w);
                        self.push(Step::Const(c), w)
                    }
                    1 => {
                        let c = 1 << self.below(w as u64);
                        self.push(Step::Const(c), w)
                    }
                    _ => self.operand(w),
                };
                let b = self.operand(w);
                self.push(Step::Ter(op, a, b, c), w);
            }
            21..=23 => {
                let a = self.any();
                let w = self.widths[a];
                let lo = self.below(w as u64) as u8;
                let n = 1 + self.below((w - lo) as u64) as u8;
                self.push(Step::Extract(a, lo), n);
            }
            24..=26 => {
                let (hi, lo) = (self.any(), self.any());
                let w = self.widths[hi] as u32 + self.widths[lo] as u32;
                if w <= 64 {
                    self.push(Step::Concat(hi, lo), w as u8);
                }
            }
            27 => {
                // A value in two parts, put together again above another.
                let a = self.any();
                let w = self.widths[a];
                if w > 1 {
                    let cut = 1 + self.below(w as u64 - 1) as u8;
                    let hi = self.push(Step::Extract(a, cut), w - cut);
                    let lo = self.push(Step::Extract(a, 0), cut);
                    self.push(Step::Concat(hi, lo), w);
                    let low = self.any();
                    let below = cut as u32 + self.widths[low] as u32;
                    if below + (w - cut) as u32 <= 64 {
                        let c = self.push(Step::Concat(lo, low), below as u8);
                        self.push(Step::Concat(hi, c), below as u8 + w - cut);
                    }
                }
            }
            28..=29 => {
                let a = self.any();
                let from = self.widths[a];
                let to = if from <= self.main && self.one_in(2) {
                    self.main
                } else {
                    from + self.below(65 - from as u64) as u8
                };
                let step = if self.one_in(2) {
                    Step::Zext(a)
                } else {
                    Step::Sext(a)
                };
                self.push(step, to);
            }
            30 => {
                let a = self.any();
                let index = self.push(Step::Zext(a), 64);
                let base = self.push(Step::Const(BASE), 64);
                let addr = self.push(Step::Bin(BinOp::Add, base, index), 64);
                let bits = self.choose(&[8, 8, 16]);
                let load = self.push(Step::Load(addr), bits);
                if self.main < bits {
                    self.push(Step::Extract(load, 0), self.main);
                }
            }
            _ => {
                let mut rules = vec![
                    FlagRule::Bit,
                    FlagRule::Zero,
                    FlagRule::Sign,
                    FlagRule::AddCarry,
                    FlagRule::SubBorrow,
                    FlagRule::AddOverflow,
                    FlagRule::SubOverflow,
                    FlagRule::SubOverflow,
                ];
                if w >= 8 {
                    rules.extend([FlagRule::Parity, FlagRule::HalfCarry]);
                }
                let rule = self.choose(&rules);
                let w = if rule == FlagRule::Bit { 1 } else { w };
                let (a, b) = (self.operand(w), self.operand(w));
                let c = match rule {
                    FlagRule::AddCarry | FlagRule::SubBorrow => self.operand(1),
                    FlagRule::SubOverflow if self.one_in(2) => {
                        self.push(Step::Bin(BinOp::Sub, a, b), w)
                    }
                    _ => self.operand(w),
                };
                self.push(Step::Flag(rule, a, b, c), 1);
            }
        }
    }

    /// The same change to both operands of an operation, or to one of them.
    fn same_on_both_sides(&mut self, w: u8) {
        let (mut a, mut b) = (self.operand(w), self.operand(w));
        let to = w + self.below(65 - w as u64) as u8;
        let change = self.choose(&[0, 0, 0, 1, 2, 2, 3]);
        let (step, to): (fn(usize) -> Step, u8) = match change {
            0 => (|x| Step::Un(UnOp::Not, x), w),
            1 => (|x| Step::Un(UnOp::Neg, x), w),
            2 => (Step::Zext, to),
            _ => (Step::Sext, to),
        };
        let only = if to == w { self.below(4) } else { 3 };
        if only != 0 {
            a = self.push(step(a), to);
        }
        if only != 1 {
            b = self.push(step(b), to);
        }
        let op = self.choose(&[
            BinOp::Add,
            BinOp::Add,
            BinOp::Sub,
            BinOp::And,
            BinOp::Or,
            BinOp::Xor,
            BinOp::Eq,
            BinOp::Ult,
            BinOp::Slt,
        ]);
        let t = self.push(Step::Bin(op, a, b), op.result_width(to));
        if self.one_in(2) {
            self.push(Step::Un(UnOp::Not, t), op.result_width(to));
        }
    }

    /// One operation after another, each with a constant on one side.
    fn two_constants(&mut self, w: u8) {
        let mut t = self.operand(w);
        let ops = [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::And,
            BinOp::Or,
            BinOp::Xor,
        ];
        let first = self.choose(&ops);
        let second = if self.one_in(2) {
            first
        } else {
            self.choose(&ops)
        };
        for op in [first, second] {
            let c = self.word(w);
            let c = self.push(Step::Const(c), w);
            let (a, b) = if self.one_in(2) { (c, t) } else { (t, c) };
            t = self.push(Step::Bin(op, a, b), w);
        }
    }

    /// Input values to try: all of them if there are few.
    fn samples(&mut self) -> Vec<Vec<u64>> {
        let bits: u32 = self.inputs.iter().map(|&w| w as u32).sum();
        let widths = self.inputs.clone();
        if bits <= 8 {
            return (0..1u64 << bits)
                .map(|mut n| {
                    let take = |&w: &u8| {
                        let v = n & mask(w);
                        n >>= w;
                        v
                    };
                    widths.iter().map(take).collect()
                })
                .collect();
        }
        (0..40)
            .map(|_| widths.iter().map(|&w| self.word(w)).collect())
            .collect()
    }
}

/// Values of every node of a graph for a number of samples.
#[derive(Default)]
struct Values(Vec<Vec<Option<u64>>>);

impl Values {
    /// Work out the nodes that are new, and check what the graph claims to
    /// know about them.
    fn extend(&mut self, g: &Graph, samples: &[Vec<u64>]) {
        for i in self.0.len()..g.len() {
            let t = TermId::from_index(i);
            let (node, k, m) = (g.node(t), g.known(t), mask(g.width(t)));
            let row: Vec<Option<u64>> = samples
                .iter()
                .enumerate()
                .map(|(s, leaves)| {
                    let v = |t: TermId| self.0[t.index()][s];
                    if let Node::Ter {
                        op: TerOp::Ite,
                        a,
                        b,
                        c,
                        ..
                    } = node
                    {
                        return if v(a)? != 0 { v(b) } else { v(c) };
                    }
                    let mut whole = true;
                    node.for_each_child(|c| whole &= v(c).is_some());
                    if !whole {
                        return None;
                    }
                    g.apply(node, leaves, |t| v(t).unwrap()).ok()
                })
                .collect();
            for v in row.iter().flatten() {
                assert_eq!(v & !m, 0, "{node:?}");
                assert_eq!(v & k.zeros, 0, "{node:?} has known bits {k:x?}");
                assert_eq!(!v & k.ones, 0, "{node:?} has known bits {k:x?}");
            }
            if row.contains(&None) {
                assert!(g.can_fail(t), "{node:?}");
            }
            self.0.push(row);
        }
    }
}

/// How often a rule was exercised.
#[derive(Clone, Copy, Default, Debug)]
struct Count {
    /// In programs whose inputs were all tried.
    exhaustive: u32,
    /// In programs with inputs of 8, 16, 32 and 64 bits.
    sampled: [u32; 4],
    /// Steps proved by z3 in those.
    proved: [u32; 4],
    /// Steps z3 gave up on in those.
    unknown: [u32; 4],
    /// Widths of the operands in steps that were compared by value, and in
    /// steps that were proved. Bit `w - 1` stands for `w`.
    widths: u64,
    proved_widths: u64,
    /// Attempts at a proof in programs of any width.
    tried: u32,
}

type Counts = BTreeMap<&'static str, Count>;

/// Widths of the inputs. The first four are small enough to try every value.
const SHAPES: [&[u8]; 8] = [
    &[2, 2, 2, 1],
    &[3, 3, 1, 1],
    &[4, 4],
    &[1, 1, 1, 1, 1],
    &[8, 8, 8, 1],
    &[16, 16, 16, 1],
    &[32, 32, 32, 1],
    &[64, 64, 64, 1],
];

/// Rules that only apply to single bits, besides those that say so.
const ONE_BIT: [&str; 7] = [
    "k ? 1 : 0 = k",
    "k ? 0 : 1 = ~k",
    "k ? 1 : y = k | y",
    "k ? 0 : y = ~k & y",
    "k ? x : 0 = k & x",
    "k ? x : 1 = ~k | x",
    "x = y or x < y is not y < x",
];

/// The widths of the inputs of program `n`. One in three has some other width.
fn shape(n: usize, seed: u64) -> (usize, Vec<u8>) {
    let kind = n % 12;
    match SHAPES.get(kind) {
        Some(shape) => (kind, shape.to_vec()),
        None => {
            let w = 1 + ((seed ^ n as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 58) as u8;
            (8, vec![w, w, w, 1])
        }
    }
}

/// Width of what a step operates on.
fn operand_width(step: Step, w: u8, widths: &[u8]) -> u8 {
    match step {
        Step::Un(_, a) | Step::Bin(_, a, _) | Step::Extract(a, _) | Step::Flag(_, a, ..) => {
            widths[a]
        }
        _ => w,
    }
}

const PROOF: Limits = Limits {
    work: 1_000_000,
    seconds: 20,
    memory: 2048,
    rounds: 20,
    plain: true,
    terms: 2_000_000,
};

/// Threads of the test below. Each rule is proved by a quarter of them.
const THREADS: u64 = 12;

fn proves(thread: u64, name: &str) -> bool {
    let sum: u64 = name.bytes().map(u64::from).sum();
    (sum + thread).is_multiple_of(4)
}

/// Run programs and check each step of each on its own.
fn check_rules(thread: u64, programs: usize) -> Counts {
    let seed = 0x1234_5678 + thread * 0x1_0000_0001;
    let mut counts = Counts::new();
    take_fired();
    for n in 0..programs {
        let (shape, inputs) = shape(n, seed);
        let mut p = Program::new(seed ^ (n as u64 + 1).wrapping_mul(0x9e37_79b9), &inputs);
        let samples = p.samples();
        let mut g = Graph::new(Arc::new(Small));
        let inputs: Vec<TermId> = inputs.iter().map(|&w| g.input("x", w)).collect();
        let mut values = Values::default();
        let mut terms: Vec<TermId> = Vec::new();
        while p.steps.len() < 24 {
            p.grow();
            for i in terms.len()..p.steps.len() {
                let (step, w) = (p.steps[i], p.widths[i]);
                let t = build(&mut g, step, w, &inputs, &terms);
                let rules = take_fired();
                assert_eq!(g.width(t), w, "{step:?}");
                values.extend(&g, &samples);
                for (s, x) in samples.iter().enumerate() {
                    let v = |i: usize| values.0[terms[i].index()][s];
                    if let Some(want) = compute(step, w, &p.widths, x, v) {
                        let got = values.0[t.index()][s];
                        assert_eq!(
                            got,
                            Some(want),
                            "{step:?} by {rules:?} for {x:x?} in {:?}",
                            p.steps
                        );
                    }
                }
                let k = shape.wrapping_sub(4);
                let width = 1u64 << (operand_width(step, w, &p.widths) - 1);
                let mut wanted = false;
                for name in &rules {
                    let c = counts.entry(name).or_default();
                    c.widths |= width;
                    let mine = proves(thread, name);
                    match shape {
                        0..4 => c.exhaustive += 1,
                        4..8 => {
                            c.sampled[k] += 1;
                            wanted |= mine && c.proved[k] < 1 && c.unknown[k] < 20;
                        }
                        _ => wanted |= mine && c.proved_widths & width == 0 && c.tried < 6,
                    }
                }
                if wanted && let Some(raw) = plain(&mut g, step, w, &inputs, &terms) {
                    let proof = smt::prove_equal(&mut g, &[], raw, t, &PROOF);
                    if let Proof::Refuted(x) = &proof {
                        panic!("{step:?} by {rules:?} is wrong for {x:x?} in {:?}", p.steps);
                    }
                    for name in &rules {
                        let c = counts.get_mut(name).unwrap();
                        if proof.is_proved() {
                            c.proved_widths |= width;
                        }
                        if shape == 8 {
                            c.tried += 1;
                        } else if proof.is_proved() {
                            c.proved[k] += 1;
                        } else {
                            c.unknown[k] += 1;
                        }
                    }
                }
                terms.push(t);
            }
        }
    }
    counts
}

/// Every rule gives an equal term: for all values of small inputs, for chosen
/// values of large ones at many widths, and by proof for a few of its uses in
/// programs of 8, 16, 32 and 64 bits and of other widths.
#[test]
fn every_rule_is_exercised_and_proved() {
    let all: Vec<Counts> = std::thread::scope(|s| {
        let running: Vec<_> = (0..THREADS)
            .map(|n| s.spawn(move || check_rules(n, 16_000)))
            .collect();
        running.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let mut total = Counts::new();
    for (name, c) in all.into_iter().flatten() {
        let t = total.entry(name).or_default();
        t.exhaustive += c.exhaustive;
        t.widths |= c.widths;
        t.proved_widths |= c.proved_widths;
        for k in 0..4 {
            t.sampled[k] += c.sampled[k];
            t.proved[k] += c.proved[k];
            t.unknown[k] += c.unknown[k];
        }
    }
    let mut weak = Vec::new();
    for name in rule_names() {
        let c = total.get(name).copied().unwrap_or_default();
        println!(
            "{name:45} {:2} widths, {:2} proved, {:8} {:?} proved {:?} unknown {:?}",
            c.widths.count_ones(),
            c.proved_widths.count_ones(),
            c.exhaustive,
            c.sampled,
            c.proved,
            c.unknown
        );
        let one_bit = name.ends_with("one bit") || ONE_BIT.contains(&name);
        let widths = if one_bit { 1 } else { 40 };
        if c.exhaustive < 20 || c.proved.contains(&0) || c.widths.count_ones() < widths {
            weak.push(name);
        }
    }
    assert!(weak.is_empty(), "not exercised enough: {weak:#?}");
}

/// Also if the equality alone is about something else, here x = 10.
#[test]
fn less_or_equal_is_one_comparison_whatever_is_compared() {
    let mut g = Graph::new(Arc::new(NoRom));
    let x = g.input("x", 32);
    let (three, thirty) = (g.constant(32, 3), g.constant(32, 30));
    let product = g.bin(BinOp::Mul, x, three);
    let byte = g.extract(x, 0, 8);
    let byte = g.sext(byte, 32);
    for y in [product, byte] {
        for less in [BinOp::Ult, BinOp::Slt] {
            let equal = g.bin(BinOp::Eq, y, thirty);
            let below = g.bin(less, y, thirty);
            let above = g.bin(less, thirty, y);
            let want = g.un(UnOp::Not, above);
            assert_eq!(g.bin(BinOp::Or, equal, below), want);
            assert_eq!(g.bin(BinOp::Or, below, equal), want);
        }
    }
}

/// Whole programs: the reference, evaluation, folding and z3 agree.
/// Bits below the lowest and above the highest one of a product are 0, and no
/// others are claimed to be.
#[test]
fn known_bits_of_products_without_carries() {
    let mut g = Graph::new(Arc::new(NoRom));
    let (x, y) = (g.input("x", 64), g.input("y", 64));
    let mut seed = 11;

    // The width, and for each factor the lowest bit and the number of bits.
    for (w, first, second) in [
        (64, [0, 64], [0, 64]),
        (64, [3, 20], [7, 30]),
        (64, [40, 24], [40, 20]),
        (32, [8, 8], [20, 12]),
        (8, [0, 1], [5, 3]),
    ] {
        let mut factor = |input, [low, bits]: [u8; 2]| {
            let field = g.extract(input, 0, bits);
            let wide = g.zext(field, w);
            let count = g.constant(w, low.into());

            g.bin(BinOp::Shl, wide, count)
        };
        let (a, b) = (factor(x, first), factor(y, second));
        let products = [
            PolynomialOp::CarrylessProduct,
            PolynomialOp::CarrylessProductHigh,
        ]
        .map(|op| g.polynomial(op, a, b));
        let mut ones = [0; 2];

        for _ in 0..1000 {
            let inputs = [next(&mut seed), next(&mut seed)];
            let values = g.eval(&products, &inputs).unwrap();
            ones = [ones[0] | values[0], ones[1] | values[1]];
        }

        let known = products.map(|product| g.known(product));
        assert_eq!(known.map(|k| k.zeros), ones.map(|ones| mask(w) & !ones));
        assert_eq!(known.map(|k| k.ones), [0; 2], "{w} {first:?} {second:?}");
    }
}

#[test]
fn folding_evaluation_and_z3_agree() {
    let threads = 12;
    let outcomes: Vec<[u32; 3]> = std::thread::scope(|s| {
        let running: Vec<_> = (0..threads)
            .map(|n| s.spawn(move || compare_programs(0xabcd_ef01 + n * 0x1_0000_0001, 280)))
            .collect();
        running.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let total = |i: usize| outcomes.iter().map(|o| o[i]).sum::<u32>();
    let (values, fixed, unknown) = (total(0), total(1), total(2));
    println!("{values} values compared, {fixed} fixed by z3, {unknown} unknown");
    assert!(values > 100_000 && fixed > 1_000);
    assert_eq!(unknown, 0, "z3 must decide a term whose inputs are given");
}

fn compare_programs(seed: u64, programs: usize) -> [u32; 3] {
    let mut out = [0; 3];
    for n in 0..programs {
        let (_, shape) = shape(n, seed);
        let mut p = Program::new(seed ^ (n as u64 + 1).wrapping_mul(0x9e37_79b9), &shape);
        while p.steps.len() < 60 {
            p.grow();
        }
        let rom: Arc<dyn Rom> = Arc::new(Small);
        let mut g = Graph::new(rom.clone());
        let inputs: Vec<TermId> = shape.iter().map(|&w| g.input("x", w)).collect();
        let mut terms = Vec::new();
        for i in 0..p.steps.len() {
            terms.push(build(&mut g, p.steps[i], p.widths[i], &inputs, &terms));
        }
        let samples = p.samples();
        for (s, x) in samples.iter().take(40).enumerate() {
            // The reference.
            let mut want: Vec<Option<u64>> = Vec::new();
            for i in 0..p.steps.len() {
                let v = compute(p.steps[i], p.widths[i], &p.widths, x, |i| want[i]);
                want.push(v);
            }
            // Folding, in a graph that never sees a variable.
            let mut f = Graph::new(rom.clone());
            let numbers: Vec<TermId> = (0..x.len()).map(|i| f.constant(shape[i], x[i])).collect();
            let mut folded = Vec::new();
            for i in 0..p.steps.len() {
                folded.push(build(&mut f, p.steps[i], p.widths[i], &numbers, &folded));
            }
            for i in 0..p.steps.len() {
                let Some(want) = want[i] else { continue };
                out[0] += 1;
                let context = || format!("step {i} {:?} for {x:x?}", p.steps[i]);
                assert_eq!(g.eval(&[terms[i]], x), Ok(vec![want]), "{}", context());
                let (low, high) = g.bounds(terms[i]);
                assert!(low <= want && want <= high, "{}", context());
                assert_eq!(f.eval(&[folded[i]], &[]), Ok(vec![want]), "{}", context());
                // Only a load that fails can stand in the way of a number.
                if !f.can_fail(folded[i]) {
                    assert_eq!(f.as_const(folded[i]), Some(want), "{}", context());
                }
            }
            // z3, with the inputs given, for all steps in one claim.
            if s % 10 == n % 10 {
                let given: Vec<TermId> = (0..x.len())
                    .map(|i| {
                        let c = g.constant(shape[i], x[i]);
                        let a = g.leaf_term(LeafId(i as u32));
                        g.intern(Node::Bin {
                            op: BinOp::Eq,
                            w: shape[i],
                            a,
                            b: c,
                        })
                    })
                    .collect();
                let mut claim = g.constant(1, 1);
                let mut steps = 0;
                for i in 0..p.steps.len() {
                    let Some(want) = want[i] else { continue };
                    let b = g.constant(p.widths[i], want);
                    let equal = g.intern(Node::Bin {
                        op: BinOp::Eq,
                        w: p.widths[i],
                        a: terms[i],
                        b,
                    });
                    claim = g.intern(Node::Bin {
                        op: BinOp::And,
                        w: 1,
                        a: claim,
                        b: equal,
                    });
                    steps += 1;
                }
                let limits = Limits {
                    plain: true,
                    ..Limits::default()
                };
                match smt::prove(&mut g, &given, claim, &limits) {
                    Proof::Proved => out[1] += steps,
                    Proof::Unknown(_) => out[2] += steps,
                    Proof::Refuted(v) => panic!("z3 finds {v:x?} in {:?}", p.steps),
                }
            }
        }
    }
    out
}
