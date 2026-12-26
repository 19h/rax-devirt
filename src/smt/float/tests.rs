//! What z3 computes against the arithmetic in [`crate::float`], and questions
//! about numbers that are not known.

use crate::float::tests::{calculations, operands};
use crate::float::{Calculation, FloatOp, Format, Mode, value};
use crate::smt::{Answer, Encoder, Limits, Proof, prove, prove_equal, solve};
use crate::term::{Graph, NoRom, Node, TermId};
use crate::word::BinOp;
use std::sync::Arc;
use z3::Config;
use z3::ast::Ast;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;

        self.0
    }
}

/// The constants for the operands, and the node of the operation. It is
/// interned as it is, because the graph would compute it.
fn node(g: &mut Graph, what: Calculation, words: [u64; 3]) -> TermId {
    let widths = what.op.operand_widths(what.format);
    let mut terms = [g.constant(widths[0], words[0]); 3];

    for n in 1..what.operands() {
        terms[n] = g.constant(widths[n], words[n]);
    }

    let [a, b, c] = terms;

    g.intern(Node::Float { what, a, b, c })
}

#[test]
fn encoding_agrees_with_the_arithmetic() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);
    let mut g = Graph::new(Arc::new(NoRom));
    let mut cases = Vec::new();

    for what in calculations() {
        for _ in 0..40 {
            let words = operands(what, &mut || rng.next());
            cases.push((node(&mut g, what, words), what, words));
        }
    }

    let mut encoded = 0;
    z3::with_z3_config(&Config::new(), || {
        let roots: Vec<TermId> = cases.iter().map(|case| case.0).collect();
        let e = Encoder::new(&g, &roots);

        for &(term, what, words) in &cases {
            // What stays open has no number, and what needs a variable is
            // looked at below.
            let Some(computed) = e.value(term).simplify().as_u64() else {
                continue;
            };

            encoded += 1;
            assert_eq!(computed, what.value(words), "{what:?} {words:x?}");
        }
    });

    assert!(encoded > cases.len() / 3, "only {encoded}");
}

/// The same with operands that z3 has to find out first.
#[test]
fn results_of_variables_agree_with_the_arithmetic() {
    let mut rng = Rng(0x1111_2222_3333_4444);
    let mut calculations = calculations();
    calculations.retain(|what| what.mode.0 & (Mode::FLUSH | Mode::ALTERNATIVE_HALF) == 0);

    for what in calculations {
        let widths = what.op.operand_widths(what.format);
        let mut g = Graph::new(Arc::new(NoRom));
        let mut inputs = Vec::new();

        for (n, &w) in widths.iter().enumerate().take(what.operands()) {
            // The power of two is a constant in every instruction.
            inputs.push(match w {
                8 => g.constant(w, 3),
                _ => g.input(format!("x{n}"), w),
            });
        }

        let mut words = operands(what, &mut || rng.next());

        for (word, &w) in words.iter_mut().zip(&widths) {
            if w == 8 {
                *word = 3;
            }
        }

        let mut given = Vec::new();

        for (&input, &word) in inputs.iter().zip(&words) {
            let word = g.constant(g.width(input), word);
            given.push(g.bin(BinOp::Eq, input, word));
        }

        let result = g.float(what, &inputs);
        let expected = g.constant(g.width(result), what.value(words));
        let limits = Limits::default();
        let proof = prove_equal(&mut g, &given, result, expected, &limits);

        assert_eq!(proof, Proof::Proved, "{what:?} {words:x?}");
    }
}

fn nearest(op: FloatOp, format: Format) -> Calculation {
    Calculation {
        op,
        format,
        mode: Mode::default(),
    }
}

/// 1.25 x + 0.5 is 3 for a single x.
#[test]
fn an_equation_is_solved() {
    let format = Format::Double;
    let mut g = Graph::new(Arc::new(NoRom));
    let x = g.input("x", 64);
    let [factor, more, wanted] = [1.25, 0.5, 3.0].map(|n: f64| g.constant(64, n.to_bits()));
    let product = g.float(nearest(FloatOp::Mul, format), &[x, factor]);
    let sum = g.float(nearest(FloatOp::Add, format), &[product, more]);
    let is_wanted = g.float(nearest(FloatOp::Equal, format), &[sum, wanted]);
    let limits = Limits::default();

    let Answer::Sat(found) = solve(&g, &[is_wanted], &limits) else {
        panic!("2 is a solution");
    };
    assert_eq!(f64::from_bits(found[0]), 2.0);

    let two = g.constant(64, 2f64.to_bits());
    let is_two = g.bin(BinOp::Eq, x, two);
    let proof = prove(&mut g, &[is_wanted], is_two, &limits);
    assert_eq!(proof, Proof::Proved);
}

/// Addition can be done in any order, but NaNs show which one it was.
#[test]
fn sums_have_an_order_only_for_nans() {
    let format = Format::Single;
    let mut g = Graph::new(Arc::new(NoRom));
    let (x, y) = (g.input("x", 32), g.input("y", 32));
    let add = nearest(FloatOp::Add, format);
    let (first, second) = (g.float(add, &[x, y]), g.float(add, &[y, x]));
    let limits = Limits::default();

    let Proof::Refuted(values) = prove_equal(&mut g, &[], first, second, &limits) else {
        panic!("two NaNs are a counterexample");
    };
    let are_nans = values[..2]
        .iter()
        .all(|&v| f32::from_bits(v as u32).is_nan());
    assert!(are_nans);

    let zero = g.constant(1, 0);
    let is_nan = g.float(nearest(FloatOp::Unordered, format), &[x, y]);
    let is_number = g.bin(BinOp::Eq, is_nan, zero);
    let proof = prove_equal(&mut g, &[is_number], first, second, &limits);
    assert_eq!(proof, Proof::Proved);
}

/// z3 knows nothing of estimates and exceptions, so it has to ask.
#[test]
fn open_results_are_filled_in() {
    let format = Format::Single;
    let mut g = Graph::new(Arc::new(NoRom));
    let x = g.input("x", 32);
    let estimate = g.float(nearest(FloatOp::Reciprocal, format), &[x]);
    let four = g.constant(32, 4f32.to_bits().into());
    let is_four = g.bin(BinOp::Eq, x, four);
    let expected = value(
        FloatOp::Reciprocal,
        format,
        Mode::default(),
        4f32.to_bits().into(),
        0,
        0,
    );
    let expected = g.constant(32, expected);
    let limits = Limits::default();
    let proof = prove_equal(&mut g, &[is_four], estimate, expected, &limits);
    assert_eq!(proof, Proof::Proved);

    // Dividing by zero is an exception.
    let one = g.constant(32, 1f32.to_bits().into());
    let raised = g.raised(nearest(FloatOp::Div, format), &[one, x]);
    let zero = g.constant(32, 0);
    let is_zero = g.bin(BinOp::Eq, x, zero);
    let expected = g.constant(8, crate::float::DIVISION_BY_ZERO.into());
    let proof = prove_equal(&mut g, &[is_zero], raised, expected, &limits);
    assert_eq!(proof, Proof::Proved);
}
