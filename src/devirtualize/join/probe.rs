//! Find witnesses, never infer a condition from a failed search. Each witness
//! is re-evaluated in the graph and drives a checked execution of the split.

use super::{Symbols, intervals};
use crate::devirtualize::Coverage;
use crate::machine::Constraint;
use crate::model;
use crate::smt::{self, Answer, Limits};
use crate::term::{LeafId, TermId};
use crate::word::{BinOp, UnOp, mask};

impl Symbols {
    /// Ask about the missing side of every retained guard. A timeout, an
    /// unsupported leaf or a counterexample leaves the program guarded.
    pub fn coverage(&mut self, guards: &mut [Constraint], limits: &Limits) -> Coverage {
        let limits = budget(limits);
        let mut coverage = Coverage::AllWords;

        for guard in guards {
            debug_assert_eq!(guard.value, 1);
            guard.term = intervals::simplify(&mut self.graph, guard.term, &limits);

            let missing = self.graph.un(UnOp::Not, guard.term);
            let used = self.graph.support([missing]);
            let Some(bounds) = self.ranges(&used) else {
                return Coverage::Guarded;
            };

            let domain = model::all(&mut self.graph, &bounds);
            let outside = self.graph.un(UnOp::Not, domain);

            if smt::solve(&self.graph, &[domain, missing], &limits) != Answer::Unsat {
                return Coverage::Guarded;
            }

            if bounds.is_empty() {
                continue;
            }

            coverage = Coverage::DeclaredRanges;

            // Proving that the domain suffices does not make it necessary.
            // Use this simpler test only after proving the reverse implication
            // without any domain constraints. Otherwise keep the original.
            let reverse = [guard.term, outside];

            if smt::solve(&self.graph, &reverse, &limits) == Answer::Unsat {
                guard.term = domain;
            }
        }

        coverage
    }

    fn ranges(&mut self, used: &[LeafId]) -> Option<Vec<TermId>> {
        let mut constraints = Vec::new();

        for leaf in used {
            let index = leaf.0 as usize;
            let word = self.inputs.get(index)?;
            let input = self.terms[index];

            if word.min != 0 || word.max != mask(word.width) {
                let range = intervals::between(&mut self.graph, input, word.min, word.max);

                constraints.push(range);
            }
        }

        Some(constraints)
    }

    pub fn alternative(
        &mut self,
        active: TermId,
        taken: TermId,
        witness: &[u64],
        limits: &Limits,
    ) -> Option<Vec<u64>> {
        let other = self.graph.un(UnOp::Not, taken);
        let wanted = self.graph.bin(BinOp::And, active, other);

        if self.graph.as_const(wanted) == Some(0) {
            return None;
        }

        let used = self.graph.support([wanted]);
        let mut sample = self.assignment(witness);
        let mut constraints = self.ranges(&used)?;
        constraints.push(wanted);

        for leaf in &used {
            let index = leaf.0 as usize;
            let word = &self.inputs[index];
            sample[index] = sample[index].clamp(word.min, word.max);
        }

        for leaf in &used {
            let index = leaf.0 as usize;
            let word = &self.inputs[index];
            let old = sample[index];

            for value in [
                word.min,
                word.max,
                old.saturating_sub(1),
                old.saturating_add(1),
            ] {
                sample[index] = value.clamp(word.min, word.max);

                if self.graph.eval(&[wanted], &sample).ok()? == [1] {
                    sample.truncate(self.inputs.len());

                    return Some(sample);
                }
            }

            sample[index] = old;
        }

        // Aggregate comparisons can need several inputs to move together.
        // Exercise both ends of each declared interval and progressively
        // larger magnitudes before passing the remaining question to Z3.
        for magnitude in [0, u64::MAX].into_iter().chain((0..64).map(|bit| 1 << bit)) {
            for leaf in &used {
                let index = leaf.0 as usize;
                let word = &self.inputs[index];
                sample[index] = magnitude.clamp(word.min, word.max);
            }

            if self.graph.eval(&[wanted], &sample).ok()? == [1] {
                sample.truncate(self.inputs.len());

                return Some(sample);
            }
        }

        // A probe that times out costs coverage only. Keep the recovered
        // predicate so an unvisited input can never select a guessed result.
        let Answer::Sat(values) = smt::solve(&self.graph, &constraints, &budget(limits)) else {
            return None;
        };

        for leaf in used {
            let index = leaf.0 as usize;
            sample[index] = values[index];
        }

        let holds = self.graph.eval(&constraints, &sample).ok()?;

        if holds.iter().any(|&value| value != 1) {
            return None;
        }

        sample.truncate(self.inputs.len());

        Some(sample)
    }
}

fn budget(limits: &Limits) -> Limits {
    Limits {
        work: limits.work.min(1_000_000),
        seconds: limits.seconds.min(1),
        ..*limits
    }
}
