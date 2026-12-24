//! Closed forms for a loop: how many rounds it has left, and what many rounds
//! do to the part of the state that changes linearly.
//!
//! Both start from a guess and keep it only if z3 proves it for every state at
//! the head. If z3 cannot say, the guess is dropped.

use crate::model::{Model, Origin, Path, To};
use crate::smt::{Limits, prove, prove_equal};
use crate::term::{Graph, Node, TermId};
use crate::word::{BinOp, TerOp, UnOp};

/// `v -> matrix * v + constant`, modulo 2^64.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Affine {
    pub matrix: Vec<Vec<u64>>,
    pub constant: Vec<u64>,
}

impl Affine {
    pub fn identity(n: usize) -> Affine {
        let row = |i| (0..n).map(|j| (i == j) as u64).collect();
        Affine {
            matrix: (0..n).map(row).collect(),
            constant: vec![0; n],
        }
    }

    pub fn apply(&self, v: &[u64]) -> Vec<u64> {
        let rows = self.matrix.iter().zip(&self.constant);
        rows.map(|(row, &c)| {
            row.iter()
                .zip(v)
                .fold(c, |sum, (a, x)| sum.wrapping_add(a.wrapping_mul(*x)))
        })
        .collect()
    }

    /// First `self`, then `next`.
    pub fn then(&self, next: &Affine) -> Affine {
        let n = self.constant.len();
        let mut matrix = vec![vec![0u64; n]; n];
        for (i, row) in matrix.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                for k in 0..n {
                    let product = next.matrix[i][k].wrapping_mul(self.matrix[k][j]);
                    *cell = cell.wrapping_add(product);
                }
            }
        }
        Affine {
            matrix,
            constant: next.apply(&self.constant),
        }
    }

    /// `n` times in a row.
    pub fn power(&self, mut n: u64) -> Affine {
        let mut out = Affine::identity(self.constant.len());
        let mut square = self.clone();
        while n > 0 {
            if n & 1 == 1 {
                out = out.then(&square);
            }
            square = square.then(&square);
            n >>= 1;
        }
        out
    }
}

/// A loop with one path through its body.
#[derive(Clone, Debug)]
pub struct Summary {
    /// How often the body will be executed from a state at the head, as a term
    /// over that state. Proved, and with it that the loop ends.
    pub rounds: Option<TermId>,
    /// Positions in [`Model::state`] of the variables whose new values are
    /// linear in each other.
    pub linear: Vec<usize>,
    /// What one round does to them.
    pub round: Affine,
}

/// Look for closed forms. Returns `None` if the program has no loop, or one
/// whose rounds take different paths.
pub fn summarize(model: &mut Model, limits: &Limits) -> Option<Summary> {
    let mut bodies = model.from_head.iter().filter(|p| p.to == To::Head);
    let body = bodies.next()?.clone();
    if bodies.next().is_some() {
        return None;
    }
    let rounds = rounds(model, &body, limits);
    let (linear, round) = linear(model, &body, limits);
    Some(Summary {
        rounds,
        linear,
        round,
    })
}

/// Terms over the state after a round, given as terms over the state at the
/// head, by the state before it.
pub fn after_round(model: &mut Model, body: &Path, terms: &[TermId]) -> Vec<TermId> {
    let first = model.inputs.len();
    model.graph.substitute(terms, |_, leaf| {
        body.values[(leaf.0 as usize)
            .checked_sub(first)
            .expect("a variable of the state")]
    })
}

/// A term `m` over the state is the number of rounds left if
///
/// - the body is taken exactly if `m` is not 0, and
/// - then `m` is less by one after it.
///
/// By induction over `m` the loop ends after `m` rounds.
fn rounds(model: &mut Model, body: &Path, limits: &Limits) -> Option<TermId> {
    let guard = body.taken;
    let guesses = distances(&mut model.graph, guard);
    guesses.into_iter().find(|&m| {
        let next = after_round(model, body, &[m])[0];
        let g = &mut model.graph;
        let w = g.width(m);
        let zero = g.constant(w, 0);
        let done = g.bin(BinOp::Eq, m, zero);
        let more = g.un(UnOp::Not, done);
        if !prove_equal(g, &[], guard, more, limits).is_proved() {
            return false;
        }
        let one = g.constant(w, 1);
        let less = g.bin(BinOp::Sub, m, one);
        prove_equal(g, &[guard], next, less, limits).is_proved()
    })
}

/// How far the two sides of a comparison are apart, counted such that it is 0
/// if and only if the comparison is false.
fn distances(g: &mut Graph, guard: TermId) -> Vec<TermId> {
    let (negated, comparison) = match g.node(guard) {
        Node::Un {
            op: UnOp::Not, a, ..
        } => (true, a),
        _ => (false, guard),
    };
    let Node::Bin { op, w, a, b } = g.node(comparison) else {
        return Vec::new();
    };
    let zero = g.constant(w, 0);
    match (op, negated) {
        (BinOp::Eq, true) => vec![g.bin(BinOp::Sub, a, b), g.bin(BinOp::Sub, b, a)],
        (BinOp::Ult | BinOp::Slt, false) => {
            let apart = g.bin(BinOp::Sub, b, a);
            vec![g.ter(TerOp::Ite, guard, apart, zero)]
        }
        (BinOp::Ult | BinOp::Slt, true) => {
            let apart = g.bin(BinOp::Sub, a, b);
            let one = g.constant(w, 1);
            let apart = g.bin(BinOp::Add, apart, one);
            vec![g.ter(TerOp::Ite, guard, apart, zero)]
        }
        _ => Vec::new(),
    }
}

/// The largest set of 64-bit variables whose new values are linear in the
/// variables of the set. The coefficients are read off at 0 and at the unit
/// vectors.
fn linear(model: &mut Model, body: &Path, limits: &Limits) -> (Vec<usize>, Affine) {
    let count = model.state.len();
    let at = |model: &Model, state: &[u64]| {
        let assignment = model.assignment(Origin::Head, state);
        let values = model.graph.eval(&body.values, &assignment);
        values.expect("the terms do not load from memory")
    };
    let constant = at(model, &vec![0; count]);
    let mut rows = vec![vec![0u64; count]; count];
    for j in 0..count {
        let mut unit = vec![0; count];
        unit[j] = 1;
        for (i, value) in at(model, &unit).into_iter().enumerate() {
            rows[i][j] = value.wrapping_sub(constant[i]);
        }
    }
    let widths: Vec<u8> = model
        .state
        .iter()
        .map(|v| model.graph.width(v.term))
        .collect();
    let mut set: Vec<usize> = (0..count).filter(|&i| widths[i] == 64).collect();
    // A variable goes if its new value is not linear, or uses one that went.
    set.retain(|&i| {
        let uses_narrow = (0..count).any(|j| rows[i][j] != 0 && widths[j] != 64);
        !uses_narrow && {
            let state: Vec<TermId> = model.state.iter().map(|v| v.term).collect();
            let g = &mut model.graph;
            let mut sum = g.constant(64, constant[i]);
            for j in (0..count).filter(|&j| rows[i][j] != 0) {
                let factor = g.constant(64, rows[i][j]);
                let product = g.bin(BinOp::Mul, state[j], factor);
                sum = g.bin(BinOp::Add, sum, product);
            }
            let claim = g.bin(BinOp::Eq, body.values[i], sum);
            prove(g, &[], claim, limits).is_proved()
        }
    });
    loop {
        let before = set.len();
        let kept = set.clone();
        set.retain(|&i| (0..count).all(|j| rows[i][j] == 0 || kept.contains(&j)));
        if set.len() == before {
            break;
        }
    }
    let round = Affine {
        matrix: set
            .iter()
            .map(|&i| set.iter().map(|&j| rows[i][j]).collect())
            .collect(),
        constant: set.iter().map(|&i| constant[i]).collect(),
    };
    (set, round)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_of_affine_maps() {
        let f = Affine {
            matrix: vec![vec![0, 1], vec![1, 1]],
            constant: vec![0, 0],
        };
        assert_eq!(f.power(0), Affine::identity(2));
        assert_eq!(f.power(9).matrix, [[21, 34], [34, 55]]);
        let g = Affine {
            matrix: vec![vec![3, u64::MAX], vec![5, 7]],
            constant: vec![11, 1 << 63],
        };
        let mut v = vec![123, u64::MAX - 5];
        let start = v.clone();
        for n in 0..70 {
            assert_eq!(g.power(n).apply(&start), v, "{n}");
            v = g.apply(&v);
        }
        // The order matters.
        assert_eq!(f.then(&g).apply(&start), g.apply(&f.apply(&start)));
        assert_ne!(f.then(&g), g.then(&f));
    }
}
