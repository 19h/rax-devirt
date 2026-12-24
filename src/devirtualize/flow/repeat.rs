//! Roll repeated reductions back into an indexed loop. Discover candidate
//! exits from equality ladders, infer a common update from the later rows,
//! then substitute every row, including the first. Only an exact match of
//! all reconstructed expression IDs permits the replacement.

use super::{Assignment, BinOp, Body, Column, Expression, Facts, Slot, Statement, TerOp, Values};
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::collections::hash_map::Entry;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Range {
    selector: Slot,
    first: u64,
    length: usize,
}

struct Reduction {
    result: Slot,
    rows: Vec<Slot>,
}

pub(super) struct Repeat {
    index: Slot,
    end: Slot,
    columns: Vec<Column>,
    initial: Vec<Assignment>,
    updates: Vec<Assignment>,
    replacements: Vec<(Slot, Slot)>,
}

struct Template {
    inputs: usize,
    index: Slot,
    columns: Vec<Column>,
    known: FxHashMap<Vec<Slot>, Slot>,
}

impl Values {
    pub fn repeat(
        &mut self,
        results: &[Slot],
        outputs: &[Slot],
        inputs: usize,
        facts: &Facts,
    ) -> Option<Repeat> {
        let mut groups = BTreeMap::<Range, Vec<Reduction>>::new();

        for root in self.live(results.iter().copied()) {
            if let Some((range, column)) = self.ladder(root) {
                groups.entry(range).or_default().push(column);
            }
        }

        let mut groups: Vec<_> = groups.into_iter().collect();
        groups.sort_by_key(|(range, group)| std::cmp::Reverse(range.length * group.len()));

        for (range, reductions) in groups.into_iter().take(16) {
            // Discard the temporary variables as well as their names if
            // any iteration contradicts the proposed loop.
            let mut candidate = self.clone();
            let proposal = Repeat::infer(
                &mut candidate,
                range,
                &reductions,
                results,
                outputs,
                inputs,
                facts,
            );

            if let Some(recovered) = proposal {
                *self = candidate;

                return Some(recovered);
            }
        }

        None
    }

    fn exit_test(&self, value: Slot) -> Option<(Slot, u64, Slot, Slot)> {
        let (test, exit, next) = self.selection(value)?;
        let Expression::Binary(BinOp::Eq, _, left, right) = self[test] else {
            return None;
        };

        if let Some(number) = self.literal(right) {
            return Some((left, number, exit, next));
        }

        Some((right, self.literal(left)?, exit, next))
    }

    fn ladder(&self, result: Slot) -> Option<(Range, Reduction)> {
        let (selector, first, exit, mut next) = self.exit_test(result)?;
        let mut rows = vec![exit];

        while let Some((tested, number, current, rest)) = self.exit_test(next) {
            if tested != selector || number != first.checked_add(rows.len() as u64)? {
                break;
            }

            rows.push(current);
            next = rest;
        }

        rows.push(next);

        if rows.len() < 3 {
            return None;
        }

        let range = Range {
            selector,
            first,
            length: rows.len(),
        };

        Some((range, Reduction { result, rows }))
    }
}

impl Repeat {
    fn infer(
        values: &mut Values,
        range: Range,
        reductions: &[Reduction],
        results: &[Slot],
        outputs: &[Slot],
        inputs: usize,
        facts: &Facts,
    ) -> Option<Self> {
        let index = values.variable("i");
        let mut template = Template {
            inputs,
            index,
            columns: Vec::new(),
            known: FxHashMap::default(),
        };
        let mut replacements = Vec::new();

        for reduction in reductions {
            let destination = results
                .iter()
                .position(|&result| result == reduction.result)
                .map(|position| outputs[position])
                .unwrap_or_else(|| values.variable("accumulator"));
            let previous = reduction.rows[..range.length - 1].to_vec();
            template.known.insert(previous, destination);
            replacements.push((reduction.result, destination));
        }

        let mut updates = Vec::new();

        for (reduction, &(_, destination)) in reductions.iter().zip(&replacements) {
            let value = template.unify(values, &reduction.rows[1..], 0)?;
            updates.push(Assignment { destination, value });
        }

        if template.columns.is_empty() {
            return None;
        }

        let initial = template.initializers(values, reductions, &updates);
        let proposal = Self {
            index,
            end: range.bound(values, facts)?,
            columns: template.columns,
            initial,
            updates,
            replacements,
        };

        if !proposal.matches(values, reductions, range.length) {
            return None;
        }

        Some(proposal)
    }

    fn matches(&self, values: &mut Values, reductions: &[Reduction], length: usize) -> bool {
        let updates: Vec<_> = self.updates.iter().map(|item| item.value).collect();
        let mut state: Vec<_> = self.initial.iter().map(|item| item.value).collect();

        for row in 0..length {
            let mut substitutions = Vec::new();

            for (update, &previous) in self.updates.iter().zip(&state) {
                substitutions.push((update.destination, previous));
            }

            for column in &self.columns {
                substitutions.push((column.variable, column.entries[row]));
            }

            state = values.substitute(&updates, &substitutions);

            for (&actual, reduction) in state.iter().zip(reductions) {
                if actual != reduction.rows[row] {
                    return false;
                }
            }
        }

        true
    }

    pub fn expand(mut self, values: &mut Values, roots: &[Slot], body: &mut Body) -> Vec<Slot> {
        self.initial.sort_by_key(|item| item.destination);
        values.assign(self.initial, body);
        let mut iteration = Body::new();
        values.assign(self.updates, &mut iteration);

        let bound = values.prepare_tests(vec![self.end], body)[0];
        let end = values.test(bound);
        body.push(Statement::For {
            index: self.index,
            first: 0,
            end,
            columns: self.columns,
            body: iteration,
        });

        values.substitute(roots, &self.replacements)
    }
}

impl Range {
    fn bound(self, values: &mut Values, facts: &Facts) -> Option<Slot> {
        let length = self.length as u64;
        let last = self.first.checked_add(length - 1)?;
        let selector = self.selector;
        let one = values.constant(1);
        let first = values.constant(self.first);

        let count = if self.first == 1 {
            selector
        } else {
            let offset = values.intern(Expression::Binary(BinOp::Sub, 64, selector, first));

            values.intern(Expression::Binary(BinOp::Add, 64, offset, one))
        };

        if facts.minimum(selector) >= self.first && facts.maximum(values, selector) <= last {
            return Some(count);
        }

        // Every input outside the tested equalities takes the final arm.
        // Never assume the surrounding program enforces a declared range.
        let last = values.constant(last);
        let limit = values.constant(length);
        let below = values.intern(Expression::Binary(BinOp::Ult, 64, selector, first));
        let above = values.intern(Expression::Binary(BinOp::Ult, 64, last, selector));
        let outside = values.intern(Expression::Binary(BinOp::Or, 1, below, above));

        Some(values.intern(Expression::Ternary(TerOp::Ite, 64, outside, limit, count)))
    }
}

impl Template {
    /// Match corresponding operand positions simultaneously. The graph
    /// contains no names here, just input positions and operation identities.
    fn unify(&mut self, values: &mut Values, rows: &[Slot], depth: usize) -> Option<Slot> {
        if let Some(&known) = self.known.get(rows) {
            return Some(known);
        }

        if rows.iter().all(|&row| row == rows[0]) {
            return Some(rows[0]);
        }

        if depth >= 64 {
            return None;
        }

        if rows.iter().all(|&row| (row as usize) < self.inputs) {
            let variable = self.column(values, rows)?;
            self.known.insert(rows.to_vec(), variable);

            return Some(variable);
        }

        let shape = values[rows[0]].map_operands(|_| 0);
        let mut arguments = vec![Vec::new(); shape.operands().count()];

        for &row in rows {
            if values[row].map_operands(|_| 0) != shape {
                return None;
            }

            for (column, operand) in arguments.iter_mut().zip(values[row].operands()) {
                column.push(operand);
            }
        }

        let mut operands = Vec::new();

        for column in arguments {
            operands.push(self.unify(values, &column, depth + 1)?);
        }

        let mut operands = operands.into_iter();
        let update = shape.map_operands(|_| operands.next().expect("same arity"));
        let value = values.intern(update);
        self.known.insert(rows.to_vec(), value);

        Some(value)
    }

    /// The first input is a hypothesis from the stride. Expansion checks
    /// its actual usage rather than relying on contiguous addresses.
    fn column(&mut self, values: &mut Values, rows: &[Slot]) -> Option<Slot> {
        let stride = i64::from(rows[1]) - i64::from(rows[0]);
        let first = Slot::try_from(i64::from(rows[0]) - stride).ok()?;

        if first as usize >= self.inputs {
            return None;
        }

        let entries: Vec<_> = std::iter::once(first).chain(rows.iter().copied()).collect();
        let variable = values.variable("element");
        values.names.bind_column(variable, &entries, self.index);
        self.columns.push(Column { variable, entries });

        Some(variable)
    }

    /// Prefer a visible initial value at the same position in the first
    /// expression. A folded addition can have removed a neutral zero.
    /// Both possibilities have to pass the same expansion check.
    fn initializers(
        &self,
        values: &mut Values,
        reductions: &[Reduction],
        updates: &[Assignment],
    ) -> Vec<Assignment> {
        let mut pending = Vec::new();

        for (reduction, update) in reductions.iter().zip(updates) {
            pending.push((update.value, reduction.rows[0]));
        }

        let mut guesses = FxHashMap::default();

        while let Some((template, first)) = pending.pop() {
            let Entry::Vacant(slot) = guesses.entry(template) else {
                continue;
            };
            slot.insert(first);

            if values[template].map_operands(|_| 0) == values[first].map_operands(|_| 0) {
                pending.extend(values[template].operands().zip(values[first].operands()));
            }
        }

        let zero = values.constant(0);

        updates
            .iter()
            .map(|update| Assignment {
                destination: update.destination,
                value: guesses.get(&update.destination).copied().unwrap_or(zero),
            })
            .collect()
    }
}
