//! Rewrite rules applied when a term is built.
//!
//! The constructors of [`Graph`] fold constants and then call into this module,
//! which either returns a simpler equal term or stores the node. A rule must be
//! an identity for every value of its variables at every width it accepts.
//!
//! Every rule is announced with `rule!("name")` where it fires. The tests read
//! the names back from this file and fail if one of them was never exercised.
//!
//! The rules aim at a few normal forms:
//!
//! - A constant operand is on the right, and constants added to a sum move
//!   outwards, where they meet and fold. `x - c` is `x + (-c)`.
//! - Complements move outwards: `~a & ~b` is `~(a | b)`.
//! - A shift by a constant, and an AND with a contiguous mask, are written with
//!   extracts and concatenations. Moving a field somewhere and back is then the
//!   field again, which is most of what a stack machine does.
//!
//! A rule may drop a load that would have failed, but never add a failure: a
//! term that the original evaluated only under a condition may be evaluated
//! always only if it cannot fail. See [`Graph::can_fail`].

use crate::polynomial::PolynomialOp;
use crate::term::{Graph, Known, Node, TermId};
use crate::word::{self, BinOp, TerOp, UnOp, mask};

macro_rules! rule {
    ($name:literal) => {{
        #[cfg(test)]
        tests::fired($name);
    }};
}

/// Mask of the lowest `n` bits, `n` from 0 to 64.
const fn low(n: u32) -> u64 {
    if n == 0 { 0 } else { u64::MAX >> (64 - n) }
}

/// Number of low bits, at most `w`, known to be 0.
fn trailing_zeros(k: Known, w: u8) -> u32 {
    k.zeros.trailing_ones().min(w as u32)
}

/// Number of high bits, at most `w`, known to be 0.
fn leading_zeros(k: Known, w: u8) -> u32 {
    (k.zeros << (64 - w as u32)).leading_ones().min(w as u32)
}

/// Known bits of `a + b + carry`.
fn known_sum(a: Known, b: Known, carry: u64, w: u8) -> Known {
    let most = (!a.zeros).wrapping_add(!b.zeros).wrapping_add(carry);
    let least = a.ones.wrapping_add(b.ones).wrapping_add(carry);
    // Where the carry into a bit is the same for the smallest and the largest
    // operands, it is the same for all of them.
    let carry_zero = !(most ^ !a.zeros ^ !b.zeros);
    let carry_one = least ^ a.ones ^ b.ones;
    let known = (a.zeros | a.ones) & (b.zeros | b.ones) & (carry_zero | carry_one) & mask(w);
    Known {
        zeros: !most & known,
        ones: least & known,
    }
}

/// Bits of `node`, of width `w`, that no assignment changes.
pub(crate) fn known_bits(g: &Graph, node: Node, w: u8) -> Known {
    let m = mask(w);
    let none = Known::default();
    match node {
        Node::Const { value, .. } => Known {
            zeros: !value & m,
            ones: value,
        },
        Node::Leaf { .. } | Node::Load { .. } | Node::Sign { .. } | Node::Float { .. } => none,
        // Bits 6 and 5 are not used.
        Node::Raised { .. } => Known {
            zeros: 0x60,
            ones: 0,
        },
        Node::Un { op, a, .. } => {
            let k = g.known(a);
            match op {
                UnOp::Not => Known {
                    zeros: k.ones,
                    ones: k.zeros,
                },
                UnOp::Neg => Known {
                    zeros: low(trailing_zeros(k, w)),
                    ones: 0,
                },
                // The result is at most w.
                UnOp::Ctz | UnOp::Clz => Known {
                    zeros: m & !low(8 - w.leading_zeros()),
                    ones: 0,
                },
                UnOp::ParityEven => none,
            }
        }
        Node::Bin { op, w: from, a, b } => {
            let (ka, kb) = (g.known(a), g.known(b));
            match op {
                BinOp::And => Known {
                    zeros: ka.zeros | kb.zeros,
                    ones: ka.ones & kb.ones,
                },
                BinOp::Or => Known {
                    zeros: ka.zeros & kb.zeros,
                    ones: ka.ones | kb.ones,
                },
                BinOp::Xor => Known {
                    zeros: ka.zeros & kb.zeros | ka.ones & kb.ones,
                    ones: ka.zeros & kb.ones | ka.ones & kb.zeros,
                },
                BinOp::Add => known_sum(ka, kb, 0, w),
                BinOp::Sub => {
                    let not_b = Known {
                        zeros: kb.ones | !m,
                        ones: kb.zeros,
                    };
                    known_sum(ka, not_b, 1, w)
                }
                BinOp::Mul => {
                    let below = trailing_zeros(ka, from) + trailing_zeros(kb, from);
                    let above = leading_zeros(ka, from) + leading_zeros(kb, from);
                    let bits = (2 * w as u32 - above).min(w as u32);
                    Known {
                        zeros: (low(below.min(w as u32)) | !low(bits)) & m,
                        ones: 0,
                    }
                }
                BinOp::MulHiU => {
                    let above = leading_zeros(ka, from) + leading_zeros(kb, from);
                    Known {
                        zeros: !low((w as u32).saturating_sub(above)) & m,
                        ones: 0,
                    }
                }
                BinOp::Shl => Known {
                    zeros: low(trailing_zeros(ka, from)),
                    ones: 0,
                },
                BinOp::Lshr => Known {
                    zeros: !low(w as u32 - leading_zeros(ka, from)) & m,
                    ones: 0,
                },
                BinOp::MulHiS | BinOp::Ashr | BinOp::Eq | BinOp::Ult | BinOp::Slt => none,
            }
        }
        Node::Polynomial { op, a, b, .. } if op.is_product() => {
            let (ka, kb) = (g.known(a), g.known(b));
            let below = trailing_zeros(ka, w) + trailing_zeros(kb, w);
            // Without carries, the product of numbers of m and n bits has at
            // most m + n - 1 bits.
            let above = leading_zeros(ka, w) + leading_zeros(kb, w) + 1;
            let bits = (2 * w as u32).saturating_sub(above);
            let from = match op {
                PolynomialOp::CarrylessProductHigh => w as u32,
                _ => 0,
            };
            // Of the bits from `from` on, those below number `n`.
            let up_to = |n: u32| low(n.saturating_sub(from).min(w as u32));
            Known {
                zeros: (up_to(below) | !up_to(bits)) & m,
                ones: 0,
            }
        }
        Node::Polynomial { .. } => none,
        Node::Ter { op, b, c, .. } => match op {
            TerOp::Ite => {
                let (kb, kc) = (g.known(b), g.known(c));
                Known {
                    zeros: kb.zeros & kc.zeros,
                    ones: kb.ones & kc.ones,
                }
            }
            TerOp::DivQU | TerOp::DivRU | TerOp::DivQS | TerOp::DivRS => none,
        },
        Node::Extract { a, lo, .. } => {
            let k = g.known(a);
            Known {
                zeros: k.zeros >> lo & m,
                ones: k.ones >> lo & m,
            }
        }
        Node::Concat { hi, lo } => {
            let (kh, kl) = (g.known(hi), g.known(lo));
            let at = g.width(lo);
            Known {
                zeros: kh.zeros << at | kl.zeros,
                ones: kh.ones << at | kl.ones,
            }
        }
        Node::Zext { a, .. } => {
            let k = g.known(a);
            Known {
                zeros: k.zeros | m & !mask(g.width(a)),
                ones: k.ones,
            }
        }
        Node::Sext { a, .. } => {
            let k = g.known(a);
            let from = g.width(a);
            let above = m & !mask(from);
            let sign = 1 << (from - 1);
            Known {
                zeros: k.zeros | if k.zeros & sign != 0 { above } else { 0 },
                ones: k.ones | if k.ones & sign != 0 { above } else { 0 },
            }
        }
    }
}

/// Store the node, unless its bits are all known.
fn finish(g: &mut Graph, node: Node) -> TermId {
    let t = g.intern(node);
    let k = g.known(t);
    let w = g.width(t);
    if k.zeros | k.ones == mask(w) && g.as_const(t).is_none() {
        rule!("all bits known");
        return g.constant(w, k.ones);
    }
    t
}

/// True if taking bits out of the term costs no new operation, apart from a
/// complement that is there already.
fn made_of_fields(g: &Graph, t: TermId) -> bool {
    matches!(
        g.node(complement(g, t).unwrap_or(t)),
        Node::Const { .. }
            | Node::Extract { .. }
            | Node::Concat { .. }
            | Node::Zext { .. }
            | Node::Sext { .. }
    )
}

/// The operand of a complement.
fn complement(g: &Graph, t: TermId) -> Option<TermId> {
    match g.node(t) {
        Node::Un {
            op: UnOp::Not, a, ..
        } => Some(a),
        _ => None,
    }
}

/// True if one of the two is written as the complement of the other.
fn opposite(g: &Graph, x: TermId, y: TermId) -> bool {
    complement(g, x) == Some(y) || complement(g, y) == Some(x)
}

/// The operand of a negation.
fn negation(g: &Graph, t: TermId) -> Option<TermId> {
    match g.node(t) {
        Node::Un {
            op: UnOp::Neg, a, ..
        } => Some(a),
        _ => None,
    }
}

/// The operands of a two-operand node with operation `want`.
fn operands(g: &Graph, t: TermId, want: BinOp) -> Option<(TermId, TermId)> {
    match g.node(t) {
        Node::Bin { op, a, b, .. } if op == want => Some((a, b)),
        _ => None,
    }
}

pub(crate) fn un(g: &mut Graph, op: UnOp, w: u8, a: TermId) -> TermId {
    let m = mask(w);
    match op {
        UnOp::Not => {
            if let Some(x) = complement(g, a) {
                rule!("~~x = x");
                return x;
            }
            if let Some(x) = negation(g, a) {
                rule!("~-x = x - 1");
                let ones = g.constant(w, m);
                return g.bin(BinOp::Add, x, ones);
            }
            if let Some((x, y)) = operands(g, a, BinOp::Add) {
                if let Some(c) = g.as_const(y) {
                    rule!("~(x + c) = (-c - 1) - x");
                    let c = g.constant(w, !c & m);
                    return g.bin(BinOp::Sub, c, x);
                }
                if let Some(p) = complement(g, x) {
                    rule!("~(~p + y) = p - y");
                    return g.bin(BinOp::Sub, p, y);
                }
                if let Some(q) = complement(g, y) {
                    rule!("~(x + ~q) = q - x");
                    return g.bin(BinOp::Sub, q, x);
                }
            }
            if let Some((x, y)) = operands(g, a, BinOp::Sub)
                && let Some(c) = g.as_const(x)
            {
                rule!("~(c - y) = y + (-c - 1)");
                let c = g.constant(w, !c & m);
                return g.bin(BinOp::Add, y, c);
            }
            if let Node::Ter {
                op: TerOp::Ite,
                a: k,
                b,
                c,
                ..
            } = g.node(a)
                && let (Some(b), Some(c)) = (g.as_const(b), g.as_const(c))
            {
                rule!("~(k ? c1 : c2) = k ? ~c1 : ~c2");
                let b = g.constant(w, !b & m);
                let c = g.constant(w, !c & m);
                return g.ter(TerOp::Ite, k, b, c);
            }
            if let Node::Zext { a: x, .. } = g.node(a)
                && let Some(x) = complement(g, x)
            {
                rule!("~(0 : ~x) = -1 : x");
                let above = w - g.width(x);
                let ones = g.constant(above, mask(above));
                return g.concat(ones, x);
            }
            if let Node::Concat { hi, lo } = g.node(a)
                && g.as_const(hi) == Some(mask(g.width(hi)))
            {
                rule!("~(-1 : x) = 0 : ~x");
                let x = g.un(UnOp::Not, lo);
                return g.zext(x, w);
            }
        }
        UnOp::Neg => {
            if w == 1 {
                rule!("-x = x, one bit");
                return a;
            }
            if let Some(x) = negation(g, a) {
                rule!("--x = x");
                return x;
            }
            if let Some(x) = complement(g, a) {
                rule!("-~x = x + 1");
                let one = g.constant(w, 1);
                return g.bin(BinOp::Add, x, one);
            }
            if let Some((x, y)) = operands(g, a, BinOp::Sub) {
                rule!("-(x - y) = y - x");
                return g.bin(BinOp::Sub, y, x);
            }
            if let Some((x, y)) = operands(g, a, BinOp::Add)
                && let Some(c) = g.as_const(y)
            {
                rule!("-(x + c) = -c - x");
                let c = g.constant(w, c.wrapping_neg() & m);
                return g.bin(BinOp::Sub, c, x);
            }
        }
        UnOp::ParityEven if w > 8 => {
            rule!("parity looks at the low byte");
            let byte = g.extract(a, 0, 8);
            return g.un(UnOp::ParityEven, byte);
        }
        UnOp::ParityEven | UnOp::Ctz | UnOp::Clz => {}
    }
    finish(g, Node::Un { op, w, a })
}

pub(crate) fn bin(g: &mut Graph, op: BinOp, w: u8, a: TermId, b: TermId) -> TermId {
    // Constants go right, otherwise the older term comes first.
    let swap = op.commutes() && (g.as_const(a).is_some() || g.as_const(b).is_none() && b < a);
    let (a, b) = if swap { (b, a) } else { (a, b) };
    let done = match op {
        BinOp::Add => add(g, w, a, b),
        BinOp::Sub => sub(g, w, a, b),
        BinOp::Mul => mul(g, w, a, b),
        BinOp::MulHiU | BinOp::MulHiS => match g.as_const(b) {
            Some(0) => {
                rule!("high half of x * 0 = 0");
                Some(b)
            }
            Some(1) if op == BinOp::MulHiU => {
                rule!("unsigned high half of x * 1 = 0");
                Some(g.constant(w, 0))
            }
            _ => None,
        },
        BinOp::And => and(g, w, a, b),
        BinOp::Or => or(g, w, a, b),
        BinOp::Xor => xor(g, w, a, b),
        BinOp::Shl | BinOp::Lshr | BinOp::Ashr => shift(g, op, w, a, b),
        BinOp::Eq => eq(g, w, a, b),
        BinOp::Ult => ult(g, w, a, b),
        BinOp::Slt => slt(g, w, a, b),
    };
    match done {
        Some(t) => t,
        None => finish(g, Node::Bin { op, w, a, b }),
    }
}

fn add(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if w == 1 {
        rule!("x + y = x ^ y, one bit");
        return Some(g.bin(BinOp::Xor, a, b));
    }
    if let Some(c) = g.as_const(b) {
        if c == 0 {
            rule!("x + 0 = x");
            return Some(a);
        }
        if let Some((x, y)) = operands(g, a, BinOp::Add)
            && let Some(c1) = g.as_const(y)
        {
            rule!("(x + c1) + c2 = x + (c1 + c2)");
            let c = g.constant(w, c.wrapping_add(c1) & m);
            return Some(g.bin(BinOp::Add, x, c));
        }
        if let Some((x, y)) = operands(g, a, BinOp::Sub)
            && let Some(c1) = g.as_const(x)
        {
            rule!("(c1 - y) + c2 = (c1 + c2) - y");
            let c = g.constant(w, c.wrapping_add(c1) & m);
            return Some(g.bin(BinOp::Sub, c, y));
        }
        if let Some(x) = complement(g, a) {
            rule!("~x + c = (c - 1) - x");
            let c = g.constant(w, c.wrapping_sub(1) & m);
            return Some(g.bin(BinOp::Sub, c, x));
        }
        if let Some(n) = negation(g, a) {
            rule!("-y + c = c - y");
            return Some(g.bin(BinOp::Sub, b, n));
        }
        return None;
    }
    if g.known(a).zeros | g.known(b).zeros == m {
        rule!("x + y = x | y without a common bit");
        return Some(g.bin(BinOp::Or, a, b));
    }
    for (x, y) in [(a, b), (b, a)] {
        if let Some(n) = negation(g, y) {
            rule!("x + -y = x - y");
            return Some(g.bin(BinOp::Sub, x, n));
        }
        if let Some((p, q)) = operands(g, y, BinOp::Sub) {
            if q == x {
                rule!("x + (p - x) = p");
                return Some(p);
            }
            if g.as_const(p).is_some() {
                rule!("x + (c - q) = (x - q) + c");
                let d = g.bin(BinOp::Sub, x, q);
                return Some(g.bin(BinOp::Add, d, p));
            }
        }
        if let Some((p, q)) = operands(g, y, BinOp::Add)
            && g.as_const(q).is_some()
        {
            rule!("x + (p + c) = (x + p) + c");
            let s = g.bin(BinOp::Add, x, p);
            return Some(g.bin(BinOp::Add, s, q));
        }
    }
    None
}

fn sub(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if w == 1 {
        rule!("x - y = x ^ y, one bit");
        return Some(g.bin(BinOp::Xor, a, b));
    }
    if a == b {
        rule!("x - x = 0");
        return Some(g.constant(w, 0));
    }
    if let Some(c) = g.as_const(b) {
        rule!("x - c = x + -c");
        let c = g.constant(w, c.wrapping_neg() & m);
        return Some(g.bin(BinOp::Add, a, c));
    }
    if let Some(n) = negation(g, b) {
        rule!("x - -y = x + y");
        return Some(g.bin(BinOp::Add, a, n));
    }
    if let Some(c) = g.as_const(a) {
        if c == 0 {
            rule!("0 - x = -x");
            return Some(g.un(UnOp::Neg, b));
        }
        if c == m {
            rule!("-1 - x = ~x");
            return Some(g.un(UnOp::Not, b));
        }
        if let Some((x, y)) = operands(g, b, BinOp::Add)
            && let Some(c1) = g.as_const(y)
        {
            rule!("c2 - (x + c1) = (c2 - c1) - x");
            let c = g.constant(w, c.wrapping_sub(c1) & m);
            return Some(g.bin(BinOp::Sub, c, x));
        }
        if let Some((x, y)) = operands(g, b, BinOp::Sub)
            && let Some(c1) = g.as_const(x)
        {
            rule!("c2 - (c1 - y) = y + (c2 - c1)");
            let c = g.constant(w, c.wrapping_sub(c1) & m);
            return Some(g.bin(BinOp::Add, y, c));
        }
        if let Some(x) = complement(g, b) {
            rule!("c - ~x = x + (c + 1)");
            let c = g.constant(w, c.wrapping_add(1) & m);
            return Some(g.bin(BinOp::Add, x, c));
        }
        return None;
    }
    if let (Some(x), Some(y)) = (complement(g, a), complement(g, b)) {
        rule!("~x - ~y = y - x");
        return Some(g.bin(BinOp::Sub, y, x));
    }
    if let Some((x, y)) = operands(g, a, BinOp::Add) {
        if x == b {
            rule!("(x + y) - x = y");
            return Some(y);
        }
        if y == b {
            rule!("(x + y) - y = x");
            return Some(x);
        }
        if g.as_const(y).is_some() {
            rule!("(x + c) - b = (x - b) + c");
            let d = g.bin(BinOp::Sub, x, b);
            return Some(g.bin(BinOp::Add, d, y));
        }
    }
    if let Some((x, y)) = operands(g, b, BinOp::Add) {
        if x == a {
            rule!("x - (x + y) = -y");
            return Some(g.un(UnOp::Neg, y));
        }
        if y == a {
            rule!("y - (x + y) = -x");
            return Some(g.un(UnOp::Neg, x));
        }
        if let Some(c) = g.as_const(y) {
            rule!("a - (x + c) = (a - x) + -c");
            let d = g.bin(BinOp::Sub, a, x);
            let c = g.constant(w, c.wrapping_neg() & m);
            return Some(g.bin(BinOp::Add, d, c));
        }
    }
    if let Some((x, y)) = operands(g, b, BinOp::Sub)
        && x == a
    {
        rule!("x - (x - y) = y");
        return Some(y);
    }
    if let Some((x, y)) = operands(g, a, BinOp::Sub)
        && x == b
    {
        rule!("(x - y) - x = -y");
        return Some(g.un(UnOp::Neg, y));
    }
    None
}

fn mul(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if w == 1 {
        rule!("x * y = x & y, one bit");
        return Some(g.bin(BinOp::And, a, b));
    }
    let c = g.as_const(b)?;
    if c == 0 {
        rule!("x * 0 = 0");
        return Some(b);
    }
    if c == 1 {
        rule!("x * 1 = x");
        return Some(a);
    }
    if c == m {
        rule!("x * -1 = -x");
        return Some(g.un(UnOp::Neg, a));
    }
    if c.is_power_of_two() {
        rule!("x * 2^k = x << k");
        let k = g.constant(w, c.trailing_zeros() as u64);
        return Some(g.bin(BinOp::Shl, a, k));
    }
    if let Some((x, y)) = operands(g, a, BinOp::Mul)
        && let Some(c1) = g.as_const(y)
    {
        rule!("(x * c1) * c2 = x * (c1 * c2)");
        let c = g.constant(w, c.wrapping_mul(c1) & m);
        return Some(g.bin(BinOp::Mul, x, c));
    }
    if let Some(x) = negation(g, a) {
        rule!("-x * c = x * -c");
        let c = g.constant(w, c.wrapping_neg() & m);
        return Some(g.bin(BinOp::Mul, x, c));
    }
    None
}

/// Upper part, lower part and width of the lower part, if the term is made by
/// putting one field above another.
fn fields(g: &mut Graph, t: TermId) -> Option<(TermId, TermId, u8)> {
    match g.node(t) {
        Node::Concat { hi, lo } => Some((hi, lo, g.width(lo))),
        Node::Zext { a, w } => {
            let at = g.width(a);
            let zero = g.constant(w - at, 0);
            Some((zero, a, at))
        }
        Node::Un {
            op: UnOp::Not, a, ..
        } => {
            let (hi, lo, at) = fields(g, a)?;
            Some((g.un(UnOp::Not, hi), g.un(UnOp::Not, lo), at))
        }
        _ => None,
    }
}

/// AND, OR and XOR work on each field by itself. Done where at least one of
/// the two halves becomes simpler.
fn bitwise_fields(g: &mut Graph, op: BinOp, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    for (x, y) in [(a, b), (b, a)] {
        let Some((hi, lo, at)) = fields(g, x) else {
            continue;
        };
        let k = g.known(y).zeros;
        let below = mask(at);
        let above = mask(w) & !below;
        let same_cut = matches!(fields(g, y), Some((_, _, other)) if other == at);
        // The upper half of x decides the upper half of the result.
        let decided = match op {
            BinOp::And => g.as_const(hi) == Some(0),
            BinOp::Or => g.as_const(hi) == Some(mask(w - at)),
            _ => false,
        };
        let useful = g.as_const(y).is_some()
            || same_cut
            || decided
            || k & below == below
            || k & above == above;
        if useful {
            rule!("bitwise operation field by field");
            let y_hi = g.extract(y, at, w - at);
            let y_lo = g.extract(y, 0, at);
            let hi = g.bin(op, hi, y_hi);
            let lo = g.bin(op, lo, y_lo);
            return Some(g.concat(hi, lo));
        }
    }
    None
}

/// `a | b`, or `a ^ b`, where one is above the other.
fn adjacent(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    for (x, y) in [(a, b), (b, a)] {
        let cut = trailing_zeros(g.known(x), w) as u8;
        if cut > 0 && cut < w && g.known(y).zeros | mask(cut) == m {
            rule!("fields that do not overlap");
            let hi = g.extract(x, cut, w - cut);
            let lo = g.extract(y, 0, cut);
            return Some(g.concat(hi, lo));
        }
    }
    None
}

fn and(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if a == b {
        rule!("x & x = x");
        return Some(a);
    }
    if let Some(c) = g.as_const(b) {
        if c == 0 {
            rule!("x & 0 = 0");
            return Some(b);
        }
        if c | g.known(a).zeros == m {
            rule!("the mask keeps every bit that can be set");
            return Some(a);
        }
        if let Some((x, y)) = operands(g, a, BinOp::And)
            && let Some(c1) = g.as_const(y)
        {
            rule!("(x & c1) & c2 = x & (c1 & c2)");
            let c = g.constant(w, c & c1);
            return Some(g.bin(BinOp::And, x, c));
        }
        let at = c.trailing_zeros();
        let n = (c >> at).trailing_ones();
        if c == low(n) << at {
            rule!("x & contiguous mask is a field");
            let field = g.extract(a, at as u8, n as u8);
            let mut t = field;
            if at > 0 {
                let zero = g.constant(at as u8, 0);
                t = g.concat(t, zero);
            }
            return Some(g.zext(t, w));
        }
        return bitwise_fields(g, BinOp::And, w, a, b);
    }
    if let (Some(x), Some(y)) = (complement(g, a), complement(g, b)) {
        rule!("~x & ~y = ~(x | y)");
        let or = g.bin(BinOp::Or, x, y);
        return Some(g.un(UnOp::Not, or));
    }
    for (x, y) in [(a, b), (b, a)] {
        if complement(g, y) == Some(x) {
            rule!("x & ~x = 0");
            return Some(g.constant(w, 0));
        }
        if let Some((p, q)) = operands(g, x, BinOp::Or)
            && let Some(both) = complement(g, y)
            && operands(g, both, BinOp::And) == Some((p, q))
        {
            rule!("(x | y) & ~(x & y) = x ^ y");
            return Some(g.bin(BinOp::Xor, p, q));
        }
        if let Some((p, q)) = operands(g, y, BinOp::And)
            && (p == x || q == x)
        {
            rule!("x & (x & y) = x & y");
            return Some(y);
        }
        if let Some((p, q)) = operands(g, y, BinOp::Or) {
            if p == x || q == x {
                rule!("x & (x | y) = x");
                return Some(x);
            }
            for (p, q) in [(p, q), (q, p)] {
                if complement(g, p) == Some(x) || complement(g, x) == Some(p) {
                    rule!("x & (~x | y) = x & y");
                    return Some(g.bin(BinOp::And, x, q));
                }
            }
        }
    }
    bitwise_fields(g, BinOp::And, w, a, b)
}

fn or(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if a == b {
        rule!("x | x = x");
        return Some(a);
    }
    if let Some(c) = g.as_const(b) {
        if c == 0 {
            rule!("x | 0 = x");
            return Some(a);
        }
        if c == m {
            rule!("x | -1 = -1");
            return Some(b);
        }
        if let Some((x, y)) = operands(g, a, BinOp::Or)
            && let Some(c1) = g.as_const(y)
        {
            rule!("(x | c1) | c2 = x | (c1 | c2)");
            let c = g.constant(w, c | c1);
            return Some(g.bin(BinOp::Or, x, c));
        }
    } else {
        if let (Some(x), Some(y)) = (complement(g, a), complement(g, b)) {
            rule!("~x | ~y = ~(x & y)");
            let and = g.bin(BinOp::And, x, y);
            return Some(g.un(UnOp::Not, and));
        }
        if let (Some((p, q)), Some((r, s))) =
            (operands(g, a, BinOp::And), operands(g, b, BinOp::And))
            && (opposite(g, p, r) && opposite(g, q, s) || opposite(g, p, s) && opposite(g, q, r))
        {
            rule!("(x & y) | (~x & ~y) = ~(x ^ y)");
            let t = g.bin(BinOp::Xor, p, q);
            return Some(g.un(UnOp::Not, t));
        }
        for (x, y) in [(a, b), (b, a)] {
            if complement(g, y) == Some(x) {
                rule!("x | ~x = -1");
                return Some(g.constant(w, m));
            }
            if let Some((p, q)) = operands(g, x, BinOp::And)
                && let Some(either) = complement(g, y)
                && operands(g, either, BinOp::Or) == Some((p, q))
            {
                rule!("(x & y) | ~(x | y) = ~(x ^ y)");
                let t = g.bin(BinOp::Xor, p, q);
                return Some(g.un(UnOp::Not, t));
            }
            if let Some((p, q)) = operands(g, y, BinOp::Or)
                && (p == x || q == x)
            {
                rule!("x | (x | y) = x | y");
                return Some(y);
            }
            if let Some((p, q)) = operands(g, y, BinOp::And) {
                if p == x || q == x {
                    rule!("x | (x & y) = x");
                    return Some(x);
                }
                for (p, q) in [(p, q), (q, p)] {
                    if complement(g, p) == Some(x) || complement(g, x) == Some(p) {
                        rule!("x | (~x & y) = x | y");
                        return Some(g.bin(BinOp::Or, x, q));
                    }
                }
            }
            for less in [BinOp::Ult, BinOp::Slt] {
                // The equality may have been rewritten, so it is built again
                // and not taken apart.
                if let Some((r, s)) = operands(g, y, less)
                    && g.bin(BinOp::Eq, r, s) == x
                {
                    rule!("x = y or x < y is not y < x");
                    let more = g.bin(less, s, r);
                    return Some(g.un(UnOp::Not, more));
                }
            }
        }
    }
    adjacent(g, w, a, b).or_else(|| bitwise_fields(g, BinOp::Or, w, a, b))
}

fn xor(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if a == b {
        rule!("x ^ x = 0");
        return Some(g.constant(w, 0));
    }
    if let Some(c) = g.as_const(b) {
        if c == 0 {
            rule!("x ^ 0 = x");
            return Some(a);
        }
        if c == m {
            rule!("x ^ -1 = ~x");
            return Some(g.un(UnOp::Not, a));
        }
        if let Some((x, y)) = operands(g, a, BinOp::Xor)
            && let Some(c1) = g.as_const(y)
        {
            rule!("(x ^ c1) ^ c2 = x ^ (c1 ^ c2)");
            let c = g.constant(w, c ^ c1);
            return Some(g.bin(BinOp::Xor, x, c));
        }
        if let Some(x) = complement(g, a) {
            rule!("~x ^ c = x ^ ~c");
            let c = g.constant(w, !c & m);
            return Some(g.bin(BinOp::Xor, x, c));
        }
    } else {
        for (x, y) in [(a, b), (b, a)] {
            if let Some(n) = complement(g, y) {
                rule!("x ^ ~y = ~(x ^ y)");
                let t = g.bin(BinOp::Xor, x, n);
                return Some(g.un(UnOp::Not, t));
            }
            if let Some((p, q)) = operands(g, y, BinOp::Xor) {
                if p == x {
                    rule!("x ^ (x ^ y) = y");
                    return Some(q);
                }
                if q == x {
                    rule!("x ^ (y ^ x) = y");
                    return Some(p);
                }
                if g.as_const(q).is_some() {
                    rule!("x ^ (y ^ c) = (x ^ y) ^ c");
                    let t = g.bin(BinOp::Xor, x, p);
                    return Some(g.bin(BinOp::Xor, t, q));
                }
            }
        }
    }
    adjacent(g, w, a, b).or_else(|| bitwise_fields(g, BinOp::Xor, w, a, b))
}

fn shift(g: &mut Graph, op: BinOp, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    if g.as_const(a) == Some(0) {
        rule!("0 shifted = 0");
        return Some(a);
    }
    let count = g.as_const(b)?;
    if count == 0 {
        rule!("x shifted by 0 = x");
        return Some(a);
    }
    if op == BinOp::Ashr {
        rule!("arithmetic shift is a sign-extended field");
        let n = count.min(w as u64 - 1) as u8;
        let t = g.extract(a, n, w - n);
        return Some(g.sext(t, w));
    }
    if count >= w as u64 {
        rule!("everything shifted out");
        return Some(g.constant(w, 0));
    }
    let n = count as u8;
    if op == BinOp::Shl {
        rule!("left shift is a field above zeros");
        let t = g.extract(a, 0, w - n);
        let zero = g.constant(n, 0);
        Some(g.concat(t, zero))
    } else {
        rule!("right shift is a zero-extended field");
        let t = g.extract(a, n, w - n);
        Some(g.zext(t, w))
    }
}

/// The number that gives 1 when it is multiplied by an odd one.
fn inverse(odd: u64) -> u64 {
    // The lowest three bits of a square are 001. Each round doubles the bits
    // that are right.
    (0..5).fold(odd, |x, _| {
        x.wrapping_mul(2u64.wrapping_sub(x.wrapping_mul(odd)))
    })
}

/// `x` and an odd `c` if the term is `x * c` or `x + (x << k)`.
fn odd_multiple(g: &mut Graph, t: TermId) -> Option<(TermId, u64)> {
    let Node::Bin { op, w, a, b } = g.node(t) else {
        return None;
    };
    match op {
        BinOp::Mul => g.as_const(b).filter(|c| c & 1 == 1).map(|c| (a, c)),
        BinOp::Add => [(a, b), (b, a)].into_iter().find_map(|(x, y)| {
            let Node::Concat { hi, lo } = g.node(y) else {
                return None;
            };
            let k = g.width(lo);
            let shifted = g.as_const(lo) == Some(0) && g.extract(x, 0, w - k) == hi;
            shifted.then_some((x, 1 + (1 << k)))
        }),
        _ => None,
    }
}

/// If the term is an operation with a constant that maps no two words to the
/// same one, its operand and the way back, up to the width.
fn undo(g: &mut Graph, t: TermId) -> Option<(TermId, impl Fn(u64) -> u64 + use<>)> {
    enum Back {
        Not,
        Neg,
        Less(u64),
        From(u64),
        Xor(u64),
        Times(u64),
    }
    let (operand, back) = match g.node(t) {
        Node::Un {
            op: UnOp::Not, a, ..
        } => {
            rule!("~x == c");
            (a, Back::Not)
        }
        Node::Un {
            op: UnOp::Neg, a, ..
        } => {
            rule!("-x == c");
            (a, Back::Neg)
        }
        Node::Bin { op, a, b, .. } => match (op, g.as_const(a), g.as_const(b)) {
            (BinOp::Add, _, Some(c)) => {
                rule!("x + c1 == c2");
                (a, Back::Less(c))
            }
            (BinOp::Sub, Some(c), _) => {
                rule!("c1 - x == c2");
                (b, Back::From(c))
            }
            (BinOp::Xor, _, Some(c)) => {
                rule!("x ^ c1 == c2");
                (a, Back::Xor(c))
            }
            _ => {
                let (x, c) = odd_multiple(g, t)?;
                rule!("x * odd == c");
                (x, Back::Times(inverse(c)))
            }
        },
        _ => return None,
    };
    let inverse = move |value: u64| match back {
        Back::Not => !value,
        Back::Neg => value.wrapping_neg(),
        Back::Less(c) => value.wrapping_sub(c),
        Back::From(c) => c.wrapping_sub(value),
        Back::Xor(c) => value ^ c,
        Back::Times(c) => value.wrapping_mul(c),
    };
    Some((operand, inverse))
}

fn eq(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if a == b {
        rule!("x == x");
        return Some(g.constant(1, 1));
    }
    let (ka, kb) = (g.known(a), g.known(b));
    if ka.ones & kb.zeros | ka.zeros & kb.ones != 0 {
        rule!("a bit that always differs");
        return Some(g.constant(1, 0));
    }
    let Some(c) = g.as_const(b) else {
        if w == 1 {
            rule!("(x == y) = ~(x ^ y), one bit");
            let t = g.bin(BinOp::Xor, a, b);
            return Some(g.un(UnOp::Not, t));
        }
        if let (Some(x), Some(y)) = (complement(g, a), complement(g, b)) {
            rule!("~x == ~y is x == y");
            return Some(g.bin(BinOp::Eq, x, y));
        }
        if let (Node::Zext { a: x, .. }, Node::Zext { a: y, .. }) = (g.node(a), g.node(b))
            && g.width(x) == g.width(y)
        {
            rule!("zero-extended x == y");
            return Some(g.bin(BinOp::Eq, x, y));
        }
        for (s, x) in [(a, b), (b, a)] {
            if let Some((p, q)) = operands(g, s, BinOp::Add)
                && (p == x || q == x)
            {
                rule!("x + y == x is y == 0");
                let zero = g.constant(w, 0);
                return Some(g.bin(BinOp::Eq, if p == x { q } else { p }, zero));
            }
        }
        return None;
    };
    if w == 1 {
        rule!("comparison of a bit with a constant");
        return Some(if c == 1 { a } else { g.un(UnOp::Not, a) });
    }
    let against = |g: &mut Graph, x: TermId, c: u64| {
        let c = g.constant(g.width(x), c);
        Some(g.bin(BinOp::Eq, x, c))
    };
    // A chain of these can be as long as a run, so it is not left to recursion.
    let (mut x, mut value) = (a, c);
    while let Some((operand, inverse)) = undo(g, x) {
        (x, value) = (operand, inverse(value) & m);
    }
    if x != a {
        return against(g, x, value);
    }
    match g.node(a) {
        Node::Bin {
            op: BinOp::Sub | BinOp::Xor,
            a: x,
            b: y,
            ..
        } if c == 0 => {
            rule!("the difference is 0");
            Some(g.bin(BinOp::Eq, x, y))
        }
        // The bits above are known to be 0, so `c` fits or the terms differ in
        // a known bit.
        Node::Zext { a: x, .. } => {
            rule!("zero-extended x == c");
            against(g, x, c)
        }
        Node::Sext { a: x, .. } => {
            let from = g.width(x);
            let part = c & mask(from);
            if word::sext64(part, from) as u64 & m == c {
                rule!("sign-extended x == c");
                against(g, x, part)
            } else {
                rule!("sign-extended x cannot be c");
                Some(g.constant(1, 0))
            }
        }
        Node::Concat { hi, lo } => {
            let at = g.width(lo);
            if g.as_const(lo).is_some() {
                rule!("lower field is constant");
                against(g, hi, c >> at)
            } else if g.as_const(hi).is_some() {
                rule!("upper field is constant");
                against(g, lo, c & mask(at))
            } else if at == 1 || w - at == 1 {
                // Two flags of a virtual machine, tested at the same time.
                rule!("a bit beside x == c");
                let hi = against(g, hi, c >> at)?;
                let lo = against(g, lo, c & mask(at))?;
                Some(g.bin(BinOp::And, hi, lo))
            } else {
                None
            }
        }
        Node::Ter {
            op: TerOp::Ite,
            a: k,
            b: x,
            c: y,
            ..
        } => {
            let (x, y) = (g.as_const(x)?, g.as_const(y)?);
            rule!("(k ? c1 : c2) == c3");
            let x = g.constant(1, (x == c) as u64);
            let y = g.constant(1, (y == c) as u64);
            Some(g.ter(TerOp::Ite, k, x, y))
        }
        _ => None,
    }
}

fn ult(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if a == b {
        rule!("x < x is false");
        return Some(g.constant(1, 0));
    }
    let (ka, kb) = (g.known(a), g.known(b));
    if (!ka.zeros & m) < kb.ones {
        rule!("always below");
        return Some(g.constant(1, 1));
    }
    if ka.ones >= !kb.zeros & m {
        rule!("never below");
        return Some(g.constant(1, 0));
    }
    if w == 1 {
        rule!("x < y = ~x & y, one bit");
        let n = g.un(UnOp::Not, a);
        return Some(g.bin(BinOp::And, n, b));
    }
    if g.as_const(b) == Some(1) {
        rule!("x < 1 is x == 0");
        let zero = g.constant(w, 0);
        return Some(g.bin(BinOp::Eq, a, zero));
    }
    if g.as_const(b) == Some(m) {
        rule!("x < -1 is x != -1");
        let t = g.bin(BinOp::Eq, a, b);
        return Some(g.un(UnOp::Not, t));
    }
    if g.as_const(a) == Some(0) {
        rule!("0 < x is x != 0");
        let t = g.bin(BinOp::Eq, b, a);
        return Some(g.un(UnOp::Not, t));
    }
    if let (Some(x), Some(y)) = (complement(g, a), complement(g, b)) {
        rule!("~x < ~y is y < x");
        return Some(g.bin(BinOp::Ult, y, x));
    }
    if let (Node::Zext { a: x, .. }, Node::Zext { a: y, .. }) = (g.node(a), g.node(b))
        && g.width(x) == g.width(y)
    {
        rule!("zero-extended x < y");
        return Some(g.bin(BinOp::Ult, x, y));
    }
    None
}

fn slt(g: &mut Graph, w: u8, a: TermId, b: TermId) -> Option<TermId> {
    let m = mask(w);
    if a == b {
        rule!("signed x < x is false");
        return Some(g.constant(1, 0));
    }
    if w == 1 {
        rule!("signed x < y = x & ~y, one bit");
        let n = g.un(UnOp::Not, b);
        return Some(g.bin(BinOp::And, a, n));
    }
    let sign = 1u64 << (w - 1);
    let (ka, kb) = (g.known(a), g.known(b));
    if ka.zeros & kb.zeros & sign != 0 || ka.ones & kb.ones & sign != 0 {
        rule!("signed x < y with equal signs");
        return Some(g.bin(BinOp::Ult, a, b));
    }
    if ka.ones & kb.zeros & sign != 0 {
        rule!("negative < non-negative");
        return Some(g.constant(1, 1));
    }
    if ka.zeros & kb.ones & sign != 0 {
        rule!("non-negative < negative");
        return Some(g.constant(1, 0));
    }
    if g.as_const(b) == Some(sign) || g.as_const(a) == Some(sign - 1) {
        rule!("nothing is below the smallest or above the largest");
        return Some(g.constant(1, 0));
    }
    if g.as_const(b) == Some(sign - 1) || g.as_const(a) == Some(sign) {
        rule!("signed x < largest and smallest < x are inequalities");
        let t = g.bin(BinOp::Eq, a, b);
        return Some(g.un(UnOp::Not, t));
    }
    if g.as_const(b) == Some(0) {
        rule!("x < 0 is the sign");
        return Some(g.extract(a, w - 1, 1));
    }
    if g.as_const(a) == Some(m) {
        rule!("-1 < x is the complemented sign");
        let t = g.extract(b, w - 1, 1);
        return Some(g.un(UnOp::Not, t));
    }
    if let (Some(x), Some(y)) = (complement(g, a), complement(g, b)) {
        rule!("signed ~x < ~y is y < x");
        return Some(g.bin(BinOp::Slt, y, x));
    }
    None
}

pub(crate) fn ter(g: &mut Graph, op: TerOp, w: u8, a: TermId, b: TermId, c: TermId) -> TermId {
    let done = match op {
        TerOp::Ite => ite(g, w, a, b, c),
        TerOp::DivQU | TerOp::DivRU => divide(g, op, w, a, b, c),
        TerOp::DivQS | TerOp::DivRS => None,
    };
    match done {
        Some(t) => t,
        None => finish(g, Node::Ter { op, w, a, b, c }),
    }
}

fn ite(g: &mut Graph, w: u8, k: TermId, b: TermId, c: TermId) -> Option<TermId> {
    if let Some(k) = g.as_const(k) {
        rule!("the condition is constant");
        return Some(if k != 0 { b } else { c });
    }
    if b == c {
        rule!("both arms are the same");
        return Some(b);
    }
    if let Some(n) = complement(g, k) {
        rule!("~k ? x : y = k ? y : x");
        return Some(g.ter(TerOp::Ite, n, c, b));
    }
    if let Node::Ter {
        op: TerOp::Ite,
        a: k2,
        b: inner,
        ..
    } = g.node(b)
        && k2 == k
    {
        rule!("k ? (k ? x : y) : z = k ? x : z");
        return Some(g.ter(TerOp::Ite, k, inner, c));
    }
    if let Node::Ter {
        op: TerOp::Ite,
        a: k2,
        c: inner,
        ..
    } = g.node(c)
        && k2 == k
    {
        rule!("k ? x : (k ? y : z) = k ? x : z");
        return Some(g.ter(TerOp::Ite, k, b, inner));
    }
    if w > 1 {
        return None;
    }
    // One bit, with a constant arm. The other arm is now always computed, so it
    // must not be able to fail.
    match (g.as_const(b), g.as_const(c)) {
        (Some(1), Some(0)) => {
            rule!("k ? 1 : 0 = k");
            Some(k)
        }
        (Some(0), Some(1)) => {
            rule!("k ? 0 : 1 = ~k");
            Some(g.un(UnOp::Not, k))
        }
        (Some(1), None) if !g.can_fail(c) => {
            rule!("k ? 1 : y = k | y");
            Some(g.bin(BinOp::Or, k, c))
        }
        (Some(0), None) if !g.can_fail(c) => {
            rule!("k ? 0 : y = ~k & y");
            let n = g.un(UnOp::Not, k);
            Some(g.bin(BinOp::And, n, c))
        }
        (None, Some(0)) if !g.can_fail(b) => {
            rule!("k ? x : 0 = k & x");
            Some(g.bin(BinOp::And, k, b))
        }
        (None, Some(1)) if !g.can_fail(b) => {
            rule!("k ? x : 1 = ~k | x");
            let n = g.un(UnOp::Not, k);
            Some(g.bin(BinOp::Or, n, b))
        }
        _ => None,
    }
}

/// Unsigned division of `a:b` by a power of two, with nothing in `a`.
fn divide(g: &mut Graph, op: TerOp, w: u8, a: TermId, b: TermId, c: TermId) -> Option<TermId> {
    let d = g.as_const(c)?;
    if g.as_const(a) != Some(0) || !d.is_power_of_two() {
        return None;
    }
    if op == TerOp::DivQU {
        rule!("x / 2^k = x >> k");
        let k = g.constant(w, d.trailing_zeros() as u64);
        Some(g.bin(BinOp::Lshr, b, k))
    } else {
        rule!("x % 2^k = x & (2^k - 1)");
        let k = g.constant(w, d - 1);
        Some(g.bin(BinOp::And, b, k))
    }
}

/// [`Graph::extract`] remembers the results, because a field of a chain such
/// as `h = (h << 5) + h + c` asks for the same fields again and again. The
/// chain can also be long, so the rules that follow it stop at some depth.
pub(crate) fn extract(g: &mut Graph, a: TermId, lo: u8, w: u8) -> TermId {
    match g.node(a) {
        Node::Extract { a: x, lo: at, .. } => {
            rule!("field of a field");
            return g.extract(x, at + lo, w);
        }
        Node::Concat { hi, lo: below } => {
            rule!("field of a concatenation");
            let at = g.width(below);
            if lo + w <= at {
                return g.extract(below, lo, w);
            }
            if lo >= at {
                return g.extract(hi, lo - at, w);
            }
            let hi = g.extract(hi, 0, lo + w - at);
            let below = g.extract(below, lo, at - lo);
            return g.concat(hi, below);
        }
        Node::Zext { a: x, .. } => {
            rule!("field of a zero extension");
            let from = g.width(x);
            if lo >= from {
                return g.constant(w, 0);
            }
            let n = w.min(from - lo);
            let t = g.extract(x, lo, n);
            return g.zext(t, w);
        }
        Node::Sext { a: x, .. } => {
            rule!("field of a sign extension");
            let from = g.width(x);
            let lo = lo.min(from - 1);
            let n = w.min(from - lo);
            let t = g.extract(x, lo, n);
            return g.sext(t, w);
        }
        Node::Un {
            op: UnOp::Not,
            a: x,
            ..
        } => {
            rule!("field of a complement");
            let t = g.extract(x, lo, w);
            return g.un(UnOp::Not, t);
        }
        Node::Un {
            op: UnOp::Neg,
            a: x,
            ..
        } if lo == 0 && made_of_fields(g, x) && g.may_descend() => {
            rule!("low field of a negation");
            let t = g.extract(x, 0, w);
            return g.un(UnOp::Neg, t);
        }
        Node::Bin {
            op: BinOp::Sub,
            w: from,
            a: c,
            b: x,
        } if lo > 0 && g.as_const(c).is_some() => {
            rule!("upper field of c - x = ~(x + (-c - 1))");
            let c = g.constant(from, !g.as_const(c).unwrap() & mask(from));
            let sum = g.bin(BinOp::Add, x, c);
            let t = g.extract(sum, lo, w);
            return g.un(UnOp::Not, t);
        }
        Node::Bin { op, a: x, b: y, .. } if g.may_descend() => {
            let bitwise = matches!(op, BinOp::And | BinOp::Or | BinOp::Xor);
            // The low bits of these depend on the low bits of the operands.
            let upward = matches!(op, BinOp::Add | BinOp::Sub | BinOp::Mul);
            if (bitwise || upward && lo == 0) && (made_of_fields(g, x) || made_of_fields(g, y)) {
                rule!("field of an operation on fields");
                let x = g.extract(x, lo, w);
                let y = g.extract(y, lo, w);
                return g.bin(op, x, y);
            }
        }
        Node::Ter {
            op: TerOp::Ite,
            a: k,
            b,
            c,
            ..
        } if made_of_fields(g, b) && made_of_fields(g, c) && g.may_descend() => {
            rule!("field of a choice between fields");
            let b = g.extract(b, lo, w);
            let c = g.extract(c, lo, w);
            return g.ter(TerOp::Ite, k, b, c);
        }
        _ => {}
    }
    finish(g, Node::Extract { a, lo, w })
}

/// One term for `hi` above `lo` if they are parts of the same thing.
fn fuse(g: &mut Graph, hi: TermId, lo: TermId) -> Option<TermId> {
    let (hi_w, lo_w) = (g.width(hi), g.width(lo));
    if let (Some(h), Some(l)) = (g.as_const(hi), g.as_const(lo)) {
        return Some(g.constant(hi_w + lo_w, word::concat(h, l, lo_w)));
    }
    if let (Some(h), Some(l)) = (complement(g, hi), complement(g, lo)) {
        let t = fuse(g, h, l)?;
        return Some(g.un(UnOp::Not, t));
    }
    let (
        Node::Extract {
            a: x, lo: at_hi, ..
        },
        Node::Extract {
            a: y, lo: at_lo, ..
        },
    ) = (g.node(hi), g.node(lo))
    else {
        return None;
    };
    (x == y && at_hi == at_lo + lo_w).then(|| g.extract(x, at_lo, hi_w + lo_w))
}

pub(crate) fn concat(g: &mut Graph, hi: TermId, lo: TermId) -> TermId {
    let w = g.width(hi) + g.width(lo);
    if g.as_const(hi) == Some(0) {
        rule!("zeros above x");
        return g.zext(lo, w);
    }
    if let Some(t) = fuse(g, hi, lo) {
        rule!("neighbouring fields");
        return t;
    }
    // Complements move outwards if nothing below them stays behind.
    let inside = |g: &mut Graph, t: TermId| match g.as_const(t) {
        Some(c) => Some(g.constant(g.width(t), !c & mask(g.width(t)))),
        None => complement(g, t),
    };
    if let (Some(h), Some(l)) = (inside(g, hi), inside(g, lo)) {
        rule!("~x : ~y = ~(x : y)");
        let t = g.concat(h, l);
        return g.un(UnOp::Not, t);
    }
    if let Some(x) = complement(g, hi)
        && let Node::Concat { hi: top, lo: mid } = g.node(x)
    {
        rule!("~(x : y) : z = ~x : (~y : z)");
        let (top, mid) = (g.un(UnOp::Not, top), g.un(UnOp::Not, mid));
        let below = g.concat(mid, lo);
        return g.concat(top, below);
    }
    match g.node(hi) {
        Node::Concat { hi: top, lo: mid } => {
            rule!("(x : y) : z = x : (y : z)");
            let below = g.concat(mid, lo);
            return g.concat(top, below);
        }
        Node::Zext { a: x, .. } => {
            rule!("(0 : x) : y = 0 : (x : y)");
            let t = g.concat(x, lo);
            return g.zext(t, w);
        }
        _ => {}
    }
    match g.node(lo) {
        Node::Concat { hi: mid, lo: below } => {
            if let Some(t) = fuse(g, hi, mid) {
                rule!("neighbouring fields above another");
                return g.concat(t, below);
            }
        }
        Node::Zext { a: x, .. } => {
            if let Some(h) = g.as_const(hi) {
                rule!("c : (0 : x) = (c : 0) : x");
                let gap = g.width(lo) - g.width(x);
                let top = g.constant(g.width(hi) + gap, h << gap);
                return g.concat(top, x);
            }
        }
        _ => {}
    }
    finish(g, Node::Concat { hi, lo })
}

pub(crate) fn zext(g: &mut Graph, a: TermId, w: u8) -> TermId {
    if let Node::Zext { a: x, .. } = g.node(a) {
        rule!("zero extension of a zero extension");
        return g.zext(x, w);
    }
    finish(g, Node::Zext { a, w })
}

pub(crate) fn sext(g: &mut Graph, a: TermId, w: u8) -> TermId {
    if let Node::Sext { a: x, .. } = g.node(a) {
        rule!("sign extension of a sign extension");
        return g.sext(x, w);
    }
    let from = g.width(a);
    let sign = 1u64 << (from - 1);
    if g.known(a).zeros & sign != 0 {
        rule!("sign extension of a non-negative term");
        return g.zext(a, w);
    }
    if g.known(a).ones & sign != 0 {
        rule!("sign extension of a negative term");
        let ones = g.constant(w - from, mask(w - from));
        return g.concat(ones, a);
    }
    finish(g, Node::Sext { a, w })
}

#[cfg(test)]
mod tests;
