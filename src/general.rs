//! Questions made easier by asking for more.
//!
//! z3 works on bits. A claim like "these two ways to compute a price agree" is
//! hard for it if the prices are products of long words, although nothing in
//! the claim depends on that. [`generalize`] replaces
//!
//! - every product and division of long words, every result of floating-point
//!   arithmetic, and every substitution of AES by a new variable, and
//! - every sum that is compared with something by a new variable, if one of its
//!   terms is a variable that only occurs in sums. That one is then written as
//!   the new variable less the rest, so nothing is lost.
//!
//! If no assignment satisfies the general question, none satisfies the
//! original one, because its products have some values, too. The opposite does
//! not follow.

use crate::float::{Calculation, FloatOp, Format, Mode};
use crate::polynomial::PolynomialOp;
use crate::term::{Graph, LeafId, NoRom, Node, TermId};
use crate::word::{BinOp, TerOp, UnOp};
use std::collections::BTreeMap;
use std::sync::Arc;

/// Words up to this width are left to z3.
const SHORT: u8 = 8;

/// Most nodes to look at in the search for sums. The whole question is looked
/// at again for every sum that gets a name, so the time for thousands of them
/// would grow with the square of their number. This many took up to three
/// seconds. It is no time limit, because the form of a question must not depend
/// on the machine.
const WORK: u64 = 50_000_000;

/// The one-bit terms `wanted` in a more general form, in a graph of their own.
/// `None` if there is nothing to gain. If there are too many sums, some keep
/// their form. The question is more general than the original one all the same.
pub fn generalize(g: &Graph, wanted: &[TermId]) -> Option<(Graph, Vec<TermId>)> {
    if g.loads(wanted.iter().copied()) {
        return None;
    }
    let mut changed = false;
    let mut bounds = vec![None; g.len()];
    let mut facts = Vec::new();
    let mut graph = Graph::new(Arc::new(NoRom));
    let mut wanted = graph.replace(g, wanted, |new, t| {
        let node = g.node(t);
        if matches!(node, Node::Leaf { .. }) {
            return Some(new.fresh(g.width(t)));
        }
        is_product(node).then(|| {
            changed = true;
            // The bits that are always the same stay so.
            let (w, known) = (g.width(t), g.known(t));
            let any = new.fresh(w);
            let open = new.constant(w, crate::word::mask(w) & !known.zeros);
            let ones = new.constant(w, known.ones);
            let any = new.bin(BinOp::And, any, open);
            let result = new.bin(BinOp::Or, any, ones);
            if w == 64 {
                let range = arithmetic_bounds(node, |child| {
                    bounds[child.index()].unwrap_or_else(|| g.bounds(child))
                });
                bounds[t.index()] = range;
                if let Some(interval) = range {
                    constrain_range(new, result, interval, &mut facts);
                }
            }

            result
        })
    });
    wanted.extend(facts);
    let mut left = WORK;
    while let Some((next, terms)) = name_a_sum(&graph, &wanted, &mut left) {
        (graph, wanted, changed) = (next, terms, true);
    }
    changed.then_some((graph, wanted))
}

type Interval = (u64, u64);

fn constrain_range(g: &mut Graph, value: TermId, (low, high): Interval, facts: &mut Vec<TermId>) {
    if low > 0 {
        let minimum = g.constant(64, low);
        let below = g.bin(BinOp::Ult, value, minimum);
        facts.push(g.un(UnOp::Not, below));
    }

    if high < u64::MAX {
        let maximum = g.constant(64, high);
        let above = g.bin(BinOp::Ult, maximum, value);
        facts.push(g.un(UnOp::Not, above));
    }
}

/// Signed order agrees with unsigned order within either sign. Keep an
/// interval only if truncation maps it to one contiguous unsigned range.
fn signed_corners(
    left: Interval,
    right: Interval,
    calculate: impl Fn(i128, i128) -> Option<i128>,
) -> Option<Interval> {
    if left.0 as i64 > left.1 as i64 || right.0 as i64 > right.1 as i64 {
        return None;
    }

    let mut low = i128::MAX;
    let mut high = i128::MIN;
    for a in [left.0, left.1] {
        for b in [right.0, right.1] {
            let value = calculate(a as i64 as i128, b as i64 as i128)?;
            low = low.min(value);
            high = high.max(value);
        }
    }

    (low >> 64 == high >> 64).then_some((low as u64, high as u64))
}

/// Enclose a result before replacing it with a variable. Never truncate a
/// bound across a wrap, even when both endpoint residues happen to be small.
fn arithmetic_bounds(node: Node, of: impl Fn(TermId) -> Interval) -> Option<Interval> {
    match node {
        Node::Float { what, a, b, .. } if what.format == Format::Double => {
            double_bounds(what, of(a), of(b))
        }
        Node::Bin { op, a, b, .. } => {
            let (left, right) = (of(a), of(b));
            let low = u128::from(left.0) * u128::from(right.0);
            let high = u128::from(left.1) * u128::from(right.1);

            match op {
                BinOp::MulHiU => Some(((low >> 64) as u64, (high >> 64) as u64)),
                BinOp::MulHiS => signed_corners(left, right, |a, b| Some((a * b) >> 64)),
                BinOp::Mul if low >> 64 == high >> 64 => Some((low as u64, high as u64)),
                BinOp::Mul => signed_corners(left, right, |a, b| Some(a * b)),
                _ => None,
            }
        }
        Node::Ter { op, a, b, c, .. } => {
            let (high, low, divisor) = (of(a), of(b), of(c));
            if divisor.0 == 0 {
                return None;
            }

            let wide = |hi: u64, lo: u64| u128::from(hi) << 64 | u128::from(lo);

            match op {
                TerOp::DivQU if high.1 < divisor.0 => {
                    let least = wide(high.0, low.0) / u128::from(divisor.1);
                    let most = wide(high.1, low.1) / u128::from(divisor.0);

                    Some((least as u64, most as u64))
                }
                TerOp::DivRU => Some((0, divisor.1 - 1)),
                TerOp::DivQS if high.0 == high.1 => {
                    let upper = i128::from(high.0) << 64;

                    signed_corners(low, divisor, |bits, denominator| {
                        let numerator = upper | i128::from(bits as u64);

                        numerator.checked_div(denominator)
                    })
                }
                _ => None,
            }
        }
        _ => None,
    }
}

/// On a finite interval of one sign, bit order is monotone (reversed for
/// negatives). Products and quotients attain extrema at corners. Evaluate
/// those corners using the guest's rounding, independent of host FP state.
fn double_bounds(what: Calculation, left: Interval, right: Interval) -> Option<Interval> {
    const SIGN: u64 = 1 << 63;
    const INFINITY: u64 = 0x7ff0_0000_0000_0000;
    let finite = |(low, high): Interval| (low ^ high) & SIGN == 0 && high & !SIGN < INFINITY;
    if !finite(left) || what.mode.0 & (Mode::FLUSH | Mode::ODD) != 0 {
        return None;
    }

    let evaluate = |a, b| what.value([a, b, 0]);
    match what.op {
        FloatOp::Sqrt if left.1 < SIGN => Some((evaluate(left.0, 0), evaluate(left.1, 0))),
        FloatOp::Mul | FloatOp::Div if finite(right) => {
            if what.op == FloatOp::Div && right.0 & !SIGN == 0 {
                return None;
            }

            let (mut low, mut high) = (u64::MAX, 0);
            for a in [left.0, left.1] {
                for b in [right.0, right.1] {
                    let value = evaluate(a, b);
                    low = low.min(value);
                    high = high.max(value);
                }
            }

            Some((low, high))
        }
        _ => None,
    }
}

/// A product, a division, floating-point arithmetic or a substitution of AES
/// that z3 would have a hard time with.
pub(crate) fn is_product(node: Node) -> bool {
    match node {
        Node::Float { what, .. } => !what.op.is_comparison(),
        Node::Raised { .. } => true,
        Node::Polynomial { op, w, .. } => match op {
            PolynomialOp::CarrylessProduct | PolynomialOp::CarrylessProductHigh => w > SHORT,
            PolynomialOp::AesSubstitute
            | PolynomialOp::AesInverseSubstitute
            | PolynomialOp::Sm4Substitute => true,
            PolynomialOp::AesMix | PolynomialOp::AesInverseMix => false,
        },
        Node::Bin { op, w, .. } => {
            w > SHORT && matches!(op, BinOp::Mul | BinOp::MulHiU | BinOp::MulHiS)
        }
        Node::Ter { op, w, .. } => w > SHORT && op != TerOp::Ite,
        _ => false,
    }
}

/// The operands of a node that adds, subtracts or negates.
fn summands(node: Node) -> Option<[Option<(TermId, bool)>; 2]> {
    match node {
        Node::Bin {
            op: BinOp::Add,
            a,
            b,
            ..
        } => Some([Some((a, false)), Some((b, false))]),
        Node::Bin {
            op: BinOp::Sub,
            a,
            b,
            ..
        } => Some([Some((a, false)), Some((b, true))]),
        Node::Un {
            op: UnOp::Neg, a, ..
        } => Some([Some((a, true)), None]),
        _ => None,
    }
}

/// How often each term is added, for a term made of sums. `None` if that takes
/// a look at more nodes than are `left`.
fn sum(g: &Graph, t: TermId, left: &mut u64) -> Option<BTreeMap<TermId, u64>> {
    let mut out: BTreeMap<TermId, u64> = BTreeMap::new();
    // Operands have smaller ids, so the largest one left is complete.
    let mut open = BTreeMap::from([(t, 1u64)]);
    while let Some((t, times)) = open.pop_last() {
        *left = left.checked_sub(1)?;
        match summands(g.node(t)) {
            None => {
                out.insert(t, times);
            }
            Some(parts) => {
                for (part, negative) in parts.into_iter().flatten() {
                    let more = if negative {
                        times.wrapping_neg()
                    } else {
                        times
                    };
                    let all = open.entry(part).or_insert(0);
                    *all = all.wrapping_add(more);
                }
            }
        }
    }
    let m = crate::word::mask(g.width(t));
    out.retain(|_, times| *times & m != 0);
    Some(out)
}

/// Make a sum that is compared with something a variable. `None` if there is
/// none, or if none was found among as many nodes as are `left`.
fn name_a_sum(g: &Graph, wanted: &[TermId], left: &mut u64) -> Option<(Graph, Vec<TermId>)> {
    let all = g.len() as u64;
    *left = left.checked_sub(all)?;
    let live = g.cone(wanted.iter().copied());
    // Variables that are used for something else than sums.
    let mut elsewhere = vec![false; live.len()];
    let mut compared = Vec::new();
    for i in (0..live.len()).filter(|&i| live[i]) {
        let node = g.node(TermId::from_index(i));
        if summands(node).is_none() {
            node.for_each_child(|c| elsewhere[c.index()] = true);
        }
        if let Node::Bin {
            op: BinOp::Eq | BinOp::Ult | BinOp::Slt,
            a,
            b,
            ..
        } = node
        {
            let sums = [a, b]
                .into_iter()
                .filter(|&t| summands(g.node(t)).is_some());
            compared.extend(sums.filter(|&t| g.width(t) > SHORT));
        }
    }
    for named in compared {
        let parts = sum(g, named, left)?;
        let m = crate::word::mask(g.width(named));
        let pivot = parts.iter().find(|&(&t, &times)| {
            let leaf = matches!(g.node(t), Node::Leaf { .. }) && !elsewhere[t.index()];
            leaf && (times & m == 1 || times & m == m)
        });
        let Some((&pivot, &times)) = pivot else {
            continue;
        };
        let rest: Vec<(TermId, u64)> = parts.into_iter().filter(|p| p.0 != pivot).collect();
        let terms: Vec<TermId> = rest.iter().map(|p| p.0).collect();
        let Node::Leaf {
            leaf: pivot_leaf, ..
        } = g.node(pivot)
        else {
            unreachable!("it was found among the variables");
        };
        // One of the others may contain it, below something that is no sum.
        *left = left.checked_sub(all)?;
        if g.support(terms.iter().copied()).contains(&pivot_leaf) {
            continue;
        }
        let mut new = Graph::new(Arc::new(NoRom));
        let leaves = g.leaves().iter();
        let leaves: Vec<TermId> = leaves.map(|l| new.fresh(l.w)).collect();
        let of = |leaf: LeafId| leaves[leaf.0 as usize];
        let terms = new.import(g, &terms, |_, leaf| of(leaf));
        // The variable of the pivot stands for the sum from here on.
        let name = of(pivot_leaf);
        let mut value = name;
        for (&term, &(_, times)) in terms.iter().zip(&rest) {
            let times = new.constant(g.width(named), times & m);
            let part = new.bin(BinOp::Mul, term, times);
            value = new.bin(BinOp::Sub, value, part);
        }
        if times & m != 1 {
            value = new.un(UnOp::Neg, value);
        }
        let wanted = new.replace(g, wanted, |_, t| match g.node(t) {
            _ if t == named => Some(name),
            _ if t == pivot => Some(value),
            Node::Leaf { leaf, .. } => Some(of(leaf)),
            _ => None,
        });
        return Some((new, wanted));
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::word::mask;

    fn next(s: &mut u64) -> u64 {
        *s ^= *s >> 12;
        *s ^= *s << 25;
        *s ^= *s >> 27;
        s.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    #[test]
    fn signed_bounds_keep_negative_results_and_refuse_wraps() {
        let negative = ((-20i64) as u64, (-10i64) as u64);
        let divisor = (2, 5);
        let quotient = signed_corners(negative, divisor, i128::checked_div);
        assert_eq!(quotient, Some(((-10i64) as u64, (-2i64) as u64)));
        assert_eq!(signed_corners(negative, (0, 1), i128::checked_div), None);
        for range in [(0, u64::MAX), (1, 1 << 62)] {
            let product = signed_corners(range, divisor, i128::checked_mul);
            assert_eq!(product, None);
        }
    }

    #[test]
    fn sums_are_counted() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y, z] = ["x", "y", "z"].map(|n| g.input(n, 32));
        let xy = g.bin(BinOp::Add, x, y);
        let t = g.bin(BinOp::Sub, xy, z);
        let t = g.bin(BinOp::Sub, t, z);
        let minus = u64::MAX;
        let all = BTreeMap::from([(x, 1), (y, 1), (z, minus - 1)]);
        assert_eq!(sum(&g, t, &mut 6), Some(all));
        assert_eq!(sum(&g, t, &mut 5), None);
        assert_eq!(sum(&g, x, &mut 1), Some(BTreeMap::from([(x, 1)])));
    }

    /// Two questions with a solution that is lost if the variable that a sum
    /// replaces gets the wrong sign, or if it may also be a part of the rest.
    #[test]
    fn the_rest_of_a_sum_is_exact() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y] = ["x", "y"].map(|name| g.input(name, 64));
        let between = |g: &mut Graph, low: u64, t: TermId, high: u64| {
            let [low, high] = [low, high].map(|n| g.constant(64, n));
            [g.bin(BinOp::Ult, low, t), g.bin(BinOp::Ult, t, high)]
        };
        // y is subtracted from, x is what the difference stands for.
        let difference = g.bin(BinOp::Sub, y, x);
        let sum = g.bin(BinOp::Add, x, y);
        let mut signs = between(&mut g, 100, difference, 200).to_vec();
        signs.extend(between(&mut g, 9, y, 20));
        signs.push(g.extract(sum, 63, 1));
        // x + y + (x + 5) / 2 with y = 0 and x = 5.
        let [three, five] = [3, 5].map(|n| g.constant(64, n));
        let more = g.bin(BinOp::Add, x, five);
        let half = g.extract(more, 1, 63);
        let half = g.zext(half, 64);
        let total = g.bin(BinOp::Add, sum, half);
        let mut inside = between(&mut g, 9, total, 11).to_vec();
        let more = g.bin(BinOp::Add, x, three);
        inside.extend(between(&mut g, 7, more, 9));
        let one = g.constant(64, 1);
        inside.push(g.bin(BinOp::Ult, y, one));

        let limits = crate::smt::Limits {
            plain: true,
            ..Default::default()
        };
        for (wanted, at) in [(signs, [100u64.wrapping_neg(), 10]), (inside, [5, 0])] {
            assert_eq!(g.eval(&wanted, &at), Ok(vec![1; wanted.len()]));
            let (more, wanted) = generalize(&g, &wanted).expect("a sum gets a name");
            let answer = crate::smt::solve(&more, &wanted, &limits);
            assert!(matches!(answer, crate::smt::Answer::Sat(_)), "{answer:?}");
        }
    }

    /// Random questions about sums and products that have a solution. The
    /// general ones must have one as well.
    #[test]
    fn no_solution_is_lost() {
        let mut seed = 11;
        let (mut general, mut open) = (0, 0);
        for _ in 0..1000 {
            let w = [9u8, 16, 33, 64][next(&mut seed) as usize % 4];
            let mut g = Graph::new(Arc::new(NoRom));
            let mut terms: Vec<TermId> = (0..4).map(|i| g.input(format!("x{i}"), w)).collect();
            let mut conditions = Vec::new();
            for _ in 0..14 {
                let pick = |s: &mut u64| {
                    let i = next(s) as usize % (terms.len());
                    terms[i]
                };
                let (a, b) = (pick(&mut seed), pick(&mut seed));
                use BinOp::{Add, Mul, MulHiU, Sub};
                let ops = [Add, Sub, Add, Mul, MulHiU];
                match next(&mut seed) % 8 {
                    n @ 0..5 => terms.push(g.bin(ops[n as usize], a, b)),
                    5 => {
                        let t = g.extract(a, 1, w - 1);
                        terms.push(g.zext(t, w));
                    }
                    _ => {
                        let op = [BinOp::Eq, BinOp::Ult, BinOp::Slt];
                        let op = op[next(&mut seed) as usize % 3];
                        let mut c = g.bin(op, a, b);
                        // Make it hold for the values below.
                        let at = [3, 5, 1000, u64::MAX].map(|v| v & mask(w));
                        if g.eval(&[c], &at) == Ok(vec![0]) {
                            c = g.un(UnOp::Not, c);
                        }
                        conditions.push(c);
                    }
                }
            }
            conditions.retain(|&c| g.as_const(c).is_none());
            let Some((more, wanted)) = generalize(&g, &conditions) else {
                continue;
            };
            general += 1;
            let limits = crate::smt::Limits {
                plain: true,
                work: 2_000_000,
                ..Default::default()
            };
            match crate::smt::solve(&more, &wanted, &limits) {
                crate::smt::Answer::Unsat => panic!("a solution was lost"),
                crate::smt::Answer::Sat(_) => {}
                crate::smt::Answer::Unknown(_) => open += 1,
            }
        }
        assert!(general > 300, "{general}");
        assert!(open < general / 20, "{open} of {general} are open");
    }
}
