//! A back edge updates the next frame in parallel. Remove invariant
//! parameters only when they have one initializer and every back edge
//! copies them unchanged.

use super::{Arm, Block, Body, Builder, Expression, Facts, Slot, Statement, complementary};
use crate::word::{BinOp, mask};

struct Counted {
    index: Slot,
    first: u64,
    end: Slot,
}

impl Builder {
    pub(super) fn loop_body(
        &mut self,
        entry: &[Arm],
        head: &Block,
        mut facts: Facts,
        body: &mut Body,
    ) -> Option<()> {
        let incoming: Vec<_> = entry.iter().filter(|arm| arm.repeats).collect();
        let unique = match incoming.as_slice() {
            [only] => Some(*only),
            _ => None,
        };
        let single_entry = self.split_entry(entry, unique, &mut facts, body);
        let head_arms = self.state(head, unique)?;

        if head_arms.iter().any(|arm| arm.repeats && arm.cost == 0) {
            return None;
        }

        let back = head_arms.iter().find(|arm| arm.repeats);
        let exit = head_arms.iter().find(|arm| !arm.repeats);

        if head_arms.len() == 2
            && !head_arms.iter().any(Arm::has_reads)
            && let (Some(back), Some(exit)) = (back, exit)
        {
            let again = self.predicate(back, &facts);
            let stop = self.predicate(exit, &facts);

            // A long condition needs local calculations on every iteration.
            // The general loop below keeps those inside the loop body.
            if self.values.short(again)
                && !self.values.has_choice(again)
                && complementary(&self.values, again, stop)
            {
                let counted =
                    single_entry.and_then(|start| self.counted(start, back, exit, again, &facts));

                self.initialize(entry, single_entry, facts.clone(), body);
                let mut updates = Body::new();
                self.action(back, facts.clone(), &mut updates);

                let iteration = match counted {
                    Some(counted) => Statement::For {
                        index: counted.index,
                        first: counted.first,
                        end: self.values.test(counted.end),
                        columns: Vec::new(),
                        body: updates,
                    },
                    None => Statement::While {
                        test: self.values.test(again),
                        body: updates,
                    },
                };
                body.push(iteration);
                self.action(exit, facts, body);

                return Some(());
            }
        }

        self.initialize(entry, single_entry, facts.clone(), body);
        let mut choices = Body::new();
        self.dispatch(&head_arms, facts, &mut choices);
        let always = self.values.constant(1);
        body.push(Statement::While {
            test: self.values.test(always),
            body: choices,
        });

        Some(())
    }

    fn split_entry<'a>(
        &mut self,
        entry: &[Arm],
        unique: Option<&'a Arm>,
        facts: &mut Facts,
        body: &mut Body,
    ) -> Option<&'a Arm> {
        let start = unique?;

        if entry.iter().any(Arm::has_reads) {
            return None;
        }

        if entry.len() == 1 {
            self.require(&start.tests, facts, body);

            return Some(start);
        }

        if entry.len() != 2 {
            return None;
        }

        let early = entry.iter().find(|arm| !arm.repeats)?;
        let enter = self.predicate(start, facts);
        let stop = self.predicate(early, facts);

        if !complementary(&self.values, enter, stop) {
            return None;
        }

        let mut yes = Body::new();
        self.action(early, facts.clone(), &mut yes);
        self.values.branch(stop, yes, Body::new(), body);
        facts.assume(&self.values, enter, true);

        Some(start)
    }

    fn initialize(&mut self, arms: &[Arm], start: Option<&Arm>, facts: Facts, body: &mut Body) {
        match start {
            Some(arm) => self.action(arm, facts, body),
            None => self.dispatch(arms, facts, body),
        }
    }

    fn state(&mut self, head: &Block, unique: Option<&Arm>) -> Option<Vec<Arm>> {
        let mut parameters: Vec<_> = head
            .parameters
            .iter()
            .map(|_| self.values.variable("state"))
            .collect();
        let provisional = self.import(head, &parameters)?;
        let back: Vec<_> = provisional.iter().filter(|arm| arm.repeats).collect();
        let mut mutable = vec![true; parameters.len()];

        if let Some(start) = unique {
            for (position, parameter) in parameters.iter_mut().enumerate() {
                if back.iter().all(|arm| arm.results[position] == *parameter) {
                    mutable[position] = false;
                    *parameter = start.results[position];
                }
            }
        }

        // A value rotated from another changing register represents
        // the previous version of that register, regardless of its address.
        if let [update] = back.as_slice() {
            for (position, &value) in update.results.iter().enumerate() {
                let destination = parameters[position];

                if value != destination
                    && mutable[position]
                    && parameters
                        .iter()
                        .zip(&mutable)
                        .any(|(&source, &changes)| changes && source == value)
                {
                    self.values.names.assign(destination, "previous");
                    self.values.names.assign(value, "current");
                }
            }
        }

        let arms = self.import(head, &parameters)?;
        self.mutable = mutable;
        self.parameters = parameters;

        Some(arms)
    }

    /// A positive, unit-stride pre-increment tested with a strict upper
    /// bound can be printed as a range. Reject wraparound, varying bounds
    /// and counters whose final or intermediate values are otherwise used.
    fn counted(
        &mut self,
        entry: &Arm,
        back: &Arm,
        exit: &Arm,
        again: Slot,
        facts: &Facts,
    ) -> Option<Counted> {
        let Expression::Binary(op, width, increment, bound) = self.values[again] else {
            return None;
        };

        if width < 2 || !matches!(op, BinOp::Ult | BinOp::Slt) {
            return None;
        }

        let maximum = match op {
            BinOp::Slt => mask(width - 1),
            _ => mask(width),
        };

        if facts.maximum(&self.values, bound) > maximum {
            return None;
        }

        for (&state, &changes) in self.parameters.iter().zip(&self.mutable) {
            if changes && self.values.uses(bound, state) {
                return None;
            }
        }

        let Expression::Binary(BinOp::Add, bits, left, right) = self.values[increment] else {
            return None;
        };

        if bits != width {
            return None;
        }

        let base = match (self.values.literal(left), self.values.literal(right)) {
            (_, Some(1)) => left,
            (Some(1), _) => right,
            _ => return None,
        };
        let index = match self.values[base] {
            Expression::Extract {
                input,
                low: 0,
                width: part,
            } if part == bits => input,
            Expression::Input(_) => base,
            _ => return None,
        };
        let position = self.parameters.iter().position(|&id| id == index)?;

        if !self.mutable[position] || back.results[position] != increment {
            return None;
        }

        let initial = self.values.literal(entry.results[position])?;
        let first = initial.checked_add(1)?;

        if first > maximum {
            return None;
        }

        for (other, &value) in back.results.iter().enumerate() {
            if position != other && self.values.uses(value, index) {
                return None;
            }
        }

        if exit
            .results
            .iter()
            .any(|&value| self.values.uses(value, index))
        {
            return None;
        }

        self.mutable[position] = false;
        self.values.names.assign(index, "i");

        Some(Counted {
            index,
            first,
            end: bound,
        })
    }
}
