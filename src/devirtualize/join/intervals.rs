//! A sequence of exits from an unrolled loop often tests the same expression
//! against consecutive constants. Keep the expression intact, including any
//! truncation, and check the proposed interval without assuming input ranges.

use crate::smt::{self, Answer, Limits};
use crate::term::{Graph, Node, TermId};
use crate::word::{BinOp, UnOp, mask};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn simplify(graph: &mut Graph, original: TermId, limits: &Limits) -> TermId {
    let mut pending = vec![original];
    let mut seen = BTreeSet::new();
    let mut groups = BTreeMap::<TermId, BTreeSet<u64>>::new();
    let mut others = Vec::new();

    while let Some(term) = pending.pop() {
        if !seen.insert(term) {
            continue;
        }

        if seen.len() > 1024 {
            return original;
        }

        match graph.node(term) {
            Node::Bin {
                op: BinOp::Or,
                a,
                b,
                ..
            } => {
                pending.push(a);
                pending.push(b);
            }
            Node::Bin {
                op: BinOp::Eq,
                a,
                b,
                ..
            } => {
                if let Some(value) = graph.as_const(b) {
                    groups.entry(a).or_default().insert(value);
                } else if let Some(value) = graph.as_const(a) {
                    groups.entry(b).or_default().insert(value);
                } else {
                    others.push(term);
                }
            }
            _ => others.push(term),
        }
    }

    if !groups.values().any(is_interval) {
        return original;
    }

    for (input, values) in groups {
        if is_interval(&values) {
            let first = *values.first().expect("nonempty interval");
            let last = *values.last().expect("nonempty interval");

            others.push(between(graph, input, first, last));
        } else {
            for value in values {
                let constant = graph.constant(graph.width(input), value);

                others.push(graph.bin(BinOp::Eq, input, constant));
            }
        }
    }

    let mut candidate = graph.constant(1, 0);

    for term in others {
        candidate = graph.bin(BinOp::Or, candidate, term);
    }

    let changed = graph.bin(BinOp::Xor, original, candidate);

    match smt::solve(graph, &[changed], limits) {
        Answer::Unsat => candidate,
        _ => original,
    }
}

fn is_interval(values: &BTreeSet<u64>) -> bool {
    if values.len() < 3 {
        return false;
    }

    let first = values.first().expect("at least three distinct values");
    let last = values.last().expect("at least three distinct values");

    last - first == values.len() as u64 - 1
}

pub(super) fn between(graph: &mut Graph, input: TermId, first: u64, last: u64) -> TermId {
    let width = graph.width(input);
    let mut lower = graph.constant(1, 1);

    if first > 0 {
        let minimum = graph.constant(width, first);
        let below = graph.bin(BinOp::Ult, input, minimum);

        lower = graph.un(UnOp::Not, below);
    }

    if last == mask(width) {
        return lower;
    }

    let maximum = graph.constant(width, last);
    let above = graph.bin(BinOp::Ult, maximum, input);
    let upper = graph.un(UnOp::Not, above);

    graph.bin(BinOp::And, lower, upper)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::NoRom;
    use std::sync::Arc;

    #[test]
    fn a_range_of_truncated_values_preserves_distinct_full_width_tests() {
        let mut graph = Graph::new(Arc::new(NoRom));
        let input = graph.input("position", 8);
        let low = graph.extract(input, 0, 4);
        let sentinel = graph.constant(8, 63);
        let mut original = graph.bin(BinOp::Eq, input, sentinel);

        for value in [7, 5, 6, 8] {
            let constant = graph.constant(4, value);
            let equal = graph.bin(BinOp::Eq, low, constant);

            original = graph.bin(BinOp::Or, equal, original);
        }

        let reduced = simplify(&mut graph, original, &Limits::default());

        assert_ne!(original, reduced);

        for value in 0..=255 {
            let results = graph.eval(&[original, reduced], &[value]).unwrap();
            let expected = u64::from(value == 63 || (5..=8).contains(&(value & 15)));

            assert_eq!(results, [expected, expected], "input {value}");
        }
    }

    #[test]
    fn a_hole_in_a_set_is_never_filled_in() {
        let values = BTreeSet::from([0, 1, 3, u64::MAX]);

        assert!(!is_interval(&values));
    }
}
