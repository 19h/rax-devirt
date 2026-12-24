//! Expose a selection wherever its result is consumed, including inside
//! arithmetic, predicates and guards. Each nested choice draws from the
//! same work budget as the surrounding assignment.

use super::{Assignment, Body, GROUP_LIMIT, Slot, Statement, Values};
use rustc_hash::FxHashSet;

impl Values {
    pub(super) fn choice(&self, slot: Slot) -> bool {
        self.selection(slot).is_some() && self.extremum(slot).is_none()
    }

    /// Find choices inside arithmetic without descending through the arms
    /// of another choice. Those arms must stay under their own condition.
    fn choices(&self, roots: &[Slot]) -> Vec<Slot> {
        let mut pending = roots.to_vec();
        let mut seen = FxHashSet::default();
        let mut choices = Vec::new();

        while let Some(value) = pending.pop() {
            if !seen.insert(value) {
                continue;
            }

            if self.choice(value) {
                choices.push(value);
            } else {
                pending.extend(self[value].operands());
            }
        }

        choices.sort_unstable();

        choices
    }

    /// Emit decisions before the computation that consumes their results.
    /// Stage every selected value in a fresh local so a parallel update
    /// continues to see all of its old inputs until the final assignment.
    pub(super) fn expose_choices(
        &mut self,
        roots: Vec<Slot>,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) -> Vec<Slot> {
        let choices = self.choices(&roots);

        if choices.is_empty() {
            return roots;
        }

        let mut bindings = Vec::with_capacity(choices.len());
        let mut replacements = Vec::with_capacity(choices.len());

        for value in choices {
            let destination = self.temporary(value);
            bindings.push(Assignment { destination, value });
            replacements.push((value, destination));
        }

        self.group(bindings, body, budget, depth + 1);

        self.substitute(&roots, &replacements)
    }

    pub fn has_choice(&self, root: Slot) -> bool {
        !self.choices(&[root]).is_empty()
    }

    pub fn prepare_tests(&mut self, tests: Vec<Slot>, body: &mut Body) -> Vec<Slot> {
        let mut budget = GROUP_LIMIT;
        let rewritten = self.expose_choices(tests, body, &mut budget, 0);

        self.shorten(&rewritten, body)
    }

    pub fn branch(&mut self, test: Slot, yes: Body, no: Body, body: &mut Body) {
        let mut budget = GROUP_LIMIT;

        self.choose(test, yes, no, body, &mut budget, 0);
    }

    pub(super) fn choose(
        &mut self,
        test: Slot,
        yes: Body,
        no: Body,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) {
        if let Some(value) = self.literal(test) {
            let selected = if value == 0 { no } else { yes };
            body.extend(selected);

            return;
        }

        if yes.is_empty() && no.is_empty() {
            return;
        }

        let (condition, yes, no) = if yes.is_empty() {
            (self.not(test), no, yes)
        } else {
            (test, yes, no)
        };
        let rewritten = self.expose_choices(vec![condition], body, budget, depth);
        let value = self.shorten(&rewritten, body)[0];
        let test = self.test(value);

        body.push(Statement::If { test, yes, no });
    }
}
