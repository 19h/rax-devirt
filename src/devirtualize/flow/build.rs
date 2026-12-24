//! Structure entry, exit and back edges. Import every transfer into a shared
//! graph before comparing conditions, so local slot numbers never leak into
//! the pseudocode.

mod loops;

use super::facts::complementary;
use super::{Assignment, Body, ControlFlow, Expression, Facts, Graph, Program, Slot, Statement};
use super::{Values, print};
use crate::devirtualize::{Block, Route};
use crate::word;

struct Arm {
    reads: Vec<Assignment>,
    tests: Vec<Slot>,
    results: Vec<Slot>,
    repeats: bool,
    cost: u64,
}

impl Arm {
    fn charge(&self, body: &mut Body) {
        if self.cost > 0 {
            body.push(Statement::Charge(self.cost));
        }
    }

    fn has_reads(&self) -> bool {
        !self.reads.is_empty()
    }
}

struct Builder {
    values: Values,
    outputs: Vec<Slot>,
    parameters: Vec<Slot>,
    mutable: Vec<bool>,
    inputs: usize,
}

impl<'a> ControlFlow<'a> {
    pub(super) fn build(program: &'a Program) -> Option<Self> {
        if !fits(program) {
            return None;
        }

        let mut builder = Builder::new(program);
        let inputs: Vec<_> = (0..builder.inputs as Slot).collect();
        let mut entry = builder.import(&program.blocks[0], &inputs)?;
        let mut body = Body::new();
        let mut facts = Facts::default();

        if entry.len() > 1 && !entry.iter().any(Arm::has_reads) {
            builder.common_guards(&mut entry, &mut facts, &mut body);
        }

        if let Some(head) = program.blocks.get(1) {
            builder.loop_body(&entry, head, facts, &mut body)?;
        } else {
            builder.dispatch(&entry, facts, &mut body);
        }

        let (code, lines) = print::listing(&builder.values, &body);
        let graph = Graph::build(&builder.values, &body, lines);

        Some(Self {
            program,
            values: builder.values,
            body,
            code,
            graph,
        })
    }
}

/// Structuring is optional, never a limit on recovery. Keep expansion and
/// nesting bounded for very large table-driven or deeply nested programs.
pub(super) fn fits(program: &Program) -> bool {
    if program.blocks.is_empty() || program.blocks.len() > 2 {
        return false;
    }

    let mut total = 0;

    for block in &program.blocks {
        if block.routes.is_empty() || block.routes.len() > 64 {
            return false;
        }

        for route in &block.routes {
            total += route.code.len();

            if total > 16_384 || route.guards.len() > 256 {
                return false;
            }

            let mut depth = Vec::<usize>::with_capacity(route.code.len());

            for expression in &route.code {
                let parents = expression.operands().map(|slot| depth[slot as usize]);
                let height = 1 + parents.max().unwrap_or_default();

                if height > 384 {
                    return false;
                }

                depth.push(height);
            }
        }
    }

    true
}

impl Builder {
    fn new(program: &Program) -> Self {
        let mut values = Values::default();

        for word in &program.inputs {
            values.variable_bounded(&word.name, word::mask(word.width));
        }

        let outputs = program
            .outputs
            .iter()
            .map(|word| values.variable(&word.name))
            .collect();

        Self {
            inputs: program.inputs.len(),
            parameters: Vec::new(),
            mutable: Vec::new(),
            values,
            outputs,
        }
    }

    fn import(&mut self, block: &Block, parameters: &[Slot]) -> Option<Vec<Arm>> {
        block
            .routes
            .iter()
            .map(|route| self.route(route, parameters))
            .collect()
    }

    fn route(&mut self, route: &Route, parameters: &[Slot]) -> Option<Arm> {
        if route.target.is_some_and(|target| target != 1) {
            return None;
        }

        let mut local = Vec::with_capacity(route.code.len());
        let mut reads = Vec::new();

        for &expression in &route.code {
            let value = match expression {
                Expression::Input(position) => *parameters.get(position as usize)?,
                _ => {
                    let expression = expression.map_operands(|input| local[input as usize]);

                    self.values.intern(expression)
                }
            };

            // Transfers read their tables before testing their guards.
            // A lookup may fail even when a later choice skips its result.
            if matches!(expression, Expression::Lookup { .. }) {
                let destination = self.values.temporary(value);
                reads.push(Assignment { destination, value });
                local.push(destination);
            } else {
                local.push(value);
            }
        }

        let mut tests = Vec::new();

        for guard in &route.guards {
            let value = local[guard.slot as usize];
            let condition = self.values.condition(value, guard.expected);
            tests.push(condition);
        }

        let results = route.results.iter().map(|&id| local[id as usize]).collect();

        Some(Arm {
            reads,
            tests,
            results,
            repeats: route.target.is_some(),
            cost: route.cost,
        })
    }

    fn require(&mut self, tests: &[Slot], facts: &mut Facts, body: &mut Body) {
        let mut conditions = Vec::new();

        for &test in tests {
            let reduced = facts.simplify(&mut self.values, &[test])[0];

            if self.values.literal(reduced) != Some(1) {
                conditions.push(reduced);
                facts.assume(&self.values, reduced, true);
            }
        }

        for condition in self.values.prepare_tests(conditions, body) {
            body.push(Statement::Require(self.values.test(condition)));
        }
    }

    fn common_guards(&mut self, arms: &mut [Arm], facts: &mut Facts, body: &mut Body) {
        let mut common = arms[0].tests.clone();

        for arm in &arms[1..] {
            common.retain(|test| arm.tests.contains(test));
        }

        self.require(&common, facts, body);

        for arm in arms {
            arm.tests.retain(|test| !common.contains(test));
            arm.tests = facts.simplify(&mut self.values, &arm.tests);
        }
    }

    fn predicate(&mut self, arm: &Arm, facts: &Facts) -> Slot {
        let tests = facts.simplify(&mut self.values, &arm.tests);
        let mut all = self.values.constant(1);

        for test in tests {
            all = self.values.and(all, test);
        }

        all
    }

    /// Keep the original first-matching order except when the guards
    /// establish that exactly one of two alternatives can apply.
    fn dispatch(&mut self, arms: &[Arm], mut facts: Facts, body: &mut Body) {
        let first = &arms[0];

        for &read in &first.reads {
            self.values.assign(vec![read], body);
        }

        if arms.len() == 1 {
            if first.repeats {
                self.require(&first.tests, &mut facts, body);
                self.action(first, facts, body);
            } else {
                self.terminal(first, facts, body);
            }

            return;
        }

        let test = self.predicate(first, &facts);
        let mut on_true = facts.clone();
        on_true.assume(&self.values, test, true);
        let mut yes = Body::new();
        self.action(first, on_true, &mut yes);

        let complete = arms.len() == 2 && !arms[1].has_reads() && {
            let other = self.predicate(&arms[1], &facts);

            complementary(&self.values, test, other)
        };

        facts.assume(&self.values, test, false);
        let mut no = Body::new();

        if complete {
            self.action(&arms[1], facts, &mut no);
        } else {
            self.dispatch(&arms[1..], facts, &mut no);
        }

        self.values.branch(test, yes, no, body);
    }

    fn action(&mut self, arm: &Arm, facts: Facts, body: &mut Body) {
        arm.charge(body);
        let results = facts.simplify(&mut self.values, &arm.results);

        if arm.repeats {
            let mut assignments = Vec::new();

            for (position, value) in results.into_iter().enumerate() {
                if self.mutable[position] {
                    assignments.push(Assignment {
                        destination: self.parameters[position],
                        value,
                    });
                }
            }

            self.values.assign(assignments, body);
        } else {
            self.finish(results, &facts, body);
        }
    }

    /// Factor an early return out of a joined computation. Both sides
    /// still have to satisfy the original guards.
    fn terminal(&mut self, arm: &Arm, mut facts: Facts, body: &mut Body) {
        let Some((test, early, rest)) = self.early_return(&arm.results) else {
            self.require(&arm.tests, &mut facts, body);
            self.action(arm, facts, body);

            return;
        };

        let mut taken = facts.clone();
        taken.assume(&self.values, test, true);
        let mut yes = Body::new();
        self.require(&arm.tests, &mut taken, &mut yes);
        arm.charge(&mut yes);
        yes.push(Statement::Return(early));
        self.values.branch(test, yes, Body::new(), body);

        facts.assume(&self.values, test, false);
        self.require(&arm.tests, &mut facts, body);
        arm.charge(body);
        let results = facts.simplify(&mut self.values, &rest);

        self.finish(results, &facts, body);
    }

    fn early_return(&mut self, results: &[Slot]) -> Option<(Slot, Vec<Slot>, Vec<Slot>)> {
        let (test, _, _) = self.values.selection(*results.first()?)?;
        let mut yes = Vec::new();
        let mut no = Vec::new();

        for &result in results {
            let (decision, on_true, on_false) = self.values.selection(result)?;

            if decision != test {
                return None;
            }

            yes.push(on_true);
            no.push(on_false);
        }

        // A selected input can be the first element of a longer reduction.
        // Keep it together with the other exits during loop recognition.
        if yes
            .iter()
            .all(|&value| self.values.literal(value).is_some())
        {
            return Some((test, yes, no));
        }

        if no.iter().all(|&value| self.values.literal(value).is_some()) {
            return Some((self.values.not(test), no, yes));
        }

        None
    }

    fn finish(&mut self, mut results: Vec<Slot>, facts: &Facts, body: &mut Body) {
        if let Some(rolled) = self
            .values
            .repeat(&results, &self.outputs, self.inputs, facts)
        {
            results = rolled.expand(&mut self.values, &results, body);
        }

        let mut assignments = Vec::new();

        for (&destination, value) in self.outputs.iter().zip(&mut results) {
            if self.values.is_leaf(*value) {
                continue;
            }

            assignments.push(Assignment {
                destination,
                value: *value,
            });
            *value = destination;
        }

        self.values.assign(assignments, body);
        body.push(Statement::Return(results));
    }
}
