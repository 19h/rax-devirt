//! Follow each distinct edge of one decision. Only alternatives whose
//! checked prefix reached another decision or an exit contribute coverage.

use super::{Error, Frame, Search, Strategy};
use crate::devirtualize::can_retain_path;
use crate::machine::{Constraint, Why};
use crate::model::{self, ModelError};
use crate::segment::Segment;
use crate::term::TermId;
use crate::word::{BinOp, UnOp};

struct Successor {
    frame: Frame,
    taken: TermId,
    reason: Option<Why>,
}

impl Search<'_> {
    /// An indirect transfer or an indexed address can have several distinct
    /// outcomes. Ask for the complement of everything already seen, keeping
    /// the original frame and scope for each new witness.
    pub(super) fn split(&mut self, frame: Frame, next: usize) -> Result<(), Error> {
        let primary = self.step(&frame, frame.witness.clone())?;
        let Some(reason) = primary.reason else {
            return self.advance(primary.frame, next);
        };

        let active = frame.scope.predicate(&mut self.symbols.graph);
        let mut covered = primary.taken;
        let mut successors = vec![primary];

        while self.symbols.graph.as_const(covered) != Some(1) {
            let alternative = self.symbols.alternative(
                active,
                covered,
                &frame.witness,
                &self.options.limits.solver,
            );
            let Some(inputs) = alternative else {
                break;
            };

            // A binary split costs one decision. Each further destination
            // requires another split of the still-uncovered alternatives.
            if successors.len() >= 2 && !self.reserve_decision()? {
                break;
            }

            let result = self.step(&frame, inputs);
            let Some(other) = self.checked_edge(result)? else {
                break;
            };

            covered = self.either(covered, other.taken);
            successors.push(other);
        }

        for successor in successors {
            let result = self.advance(successor.frame, next);

            if self.checked_edge(result)?.is_none() {
                let graph = &mut self.symbols.graph;
                let usable = graph.un(UnOp::Not, successor.taken);

                covered = graph.bin(BinOp::And, covered, usable);
            }
        }

        self.require_coverage(&frame, active, covered, reason);

        Ok(())
    }

    /// An unsupported guest path is outside the result. Disagreements
    /// with RAX, memory comparison failures and term audits remain fatal.
    fn checked_edge<T>(&mut self, result: Result<T, Error>) -> Result<Option<T>, Error> {
        match result {
            Ok(value) => Ok(Some(value)),
            Err(Error::Analysis(error @ ModelError::Segment(_)))
                if self.options.strategy == Strategy::Auto && can_retain_path(&error) =>
            {
                self.interruption.get_or_insert(error);

                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    fn either(&mut self, left: TermId, right: TermId) -> TermId {
        let graph = &mut self.symbols.graph;

        if graph.un(UnOp::Not, left) == right || graph.un(UnOp::Not, right) == left {
            return graph.constant(1, 1);
        }

        graph.bin(BinOp::Or, left, right)
    }

    fn reserve_decision(&mut self) -> Result<bool, Error> {
        let budget = self.options.limits.paths;

        if self.decisions < budget {
            self.decisions += 1;

            return Ok(true);
        }

        if self.options.strategy != Strategy::Auto {
            return Err(Error::DecisionLimit(budget));
        }

        self.unfinished += 1;

        Ok(false)
    }

    /// Every reachable split must take a recovered edge. With unfinished
    /// states excluded, each accepted input therefore reaches a checked exit.
    fn require_coverage(&mut self, frame: &Frame, active: TermId, covered: TermId, why: Why) {
        let graph = &mut self.symbols.graph;

        if graph.as_const(covered) == Some(1) {
            return;
        }

        let skipped = graph.un(UnOp::Not, active);
        let term = graph.bin(BinOp::Or, skipped, covered);

        if graph.as_const(term) != Some(1) {
            self.guards.push(Constraint {
                term,
                value: 1,
                why,
                pc: frame.state.cpu.pc,
                step: frame.steps,
            });
        }
    }

    fn step(&mut self, frame: &Frame, inputs: Vec<u64>) -> Result<Successor, Error> {
        let run = frame.resume(&self.symbols, &inputs)?;
        let segment =
            Segment::run(run, 1, |machine| machine.step == 1).map_err(ModelError::from)?;
        let roots: Vec<_> = segment
            .conditions
            .iter()
            .map(|condition| condition.term)
            .collect();
        let conditions = self.symbols.import(&segment, &roots, frame.steps);
        let taken = model::all(&mut self.symbols.graph, &conditions);
        let scope = frame.scope.under(&self.symbols.graph, taken);
        let successor = Frame::capture(&mut self.symbols, &segment, scope, inputs, frame.steps);

        Ok(Successor {
            frame: successor,
            taken,
            reason: segment.conditions.first().map(|condition| condition.why),
        })
    }
}
