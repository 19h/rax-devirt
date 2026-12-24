//! Turn simultaneous assignments of conditional values into branches.
//! A shared expression belongs before the first choice that needs it on
//! multiple sides. Independent choices stay inside their enclosing arm.

mod choices;

use super::{Assignment, Body, Slot, Statement, Values};
use rustc_hash::{FxHashMap, FxHashSet};

const GROUP_LIMIT: usize = 2048;

impl Values {
    pub fn assign(&mut self, assignments: Vec<Assignment>, body: &mut Body) {
        let mut budget = GROUP_LIMIT;

        self.group(assignments, body, &mut budget, 0);
    }

    fn group(
        &mut self,
        mut assignments: Vec<Assignment>,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) {
        loop {
            assignments.retain(|assignment| assignment.destination != assignment.value);

            if assignments.is_empty() {
                return;
            }

            if depth >= 64 || *budget == 0 {
                self.parallel(assignments, body);

                return;
            }

            *budget -= 1;
            let Some(pending) = self.schedule(assignments, body, budget, depth) else {
                return;
            };
            assignments = pending;
        }
    }

    /// A shared binding precedes its consumers at the same nesting level.
    /// Return the remaining writes to the caller's loop. Only the binding
    /// itself or the contents of a branch require a recursive call.
    fn schedule(
        &mut self,
        mut assignments: Vec<Assignment>,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) -> Option<Vec<Assignment>> {
        let simultaneous = self.interdependent(&assignments);
        let plain = assignments.iter().all(|item| !self.choice(item.value));

        if simultaneous || plain {
            let roots = assignments.iter().map(|item| item.value).collect();
            let rewritten = self.expose_choices(roots, body, budget, depth);

            for (item, value) in assignments.iter_mut().zip(rewritten) {
                item.value = value;
            }
        }

        if simultaneous {
            self.parallel(assignments, body);

            return None;
        }

        let groups = self.partition(assignments);

        if groups.len() > 1 {
            let partitions: Vec<Vec<_>> = groups
                .iter()
                .map(|group| group.iter().map(|item| item.value).collect())
                .collect();

            if let Some(shared) = self.shared(&partitions) {
                let all = groups.into_iter().flatten().collect();
                let pending = self.materialize(shared, all, body, budget, depth);

                return Some(pending);
            }

            for group in groups {
                self.group(group, body, budget, depth + 1);
            }

            return None;
        }

        let single = groups.into_iter().next().expect("nonempty assignments");

        self.same_test(single, body, budget, depth)
    }

    fn same_test(
        &mut self,
        single: Vec<Assignment>,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) -> Option<Vec<Assignment>> {
        let value = single[0].value;
        let Some((test, _, _)) = self.selection(value) else {
            self.parallel(single, body);

            return None;
        };

        if single.len() == 1 && self.extremum(value).is_some() {
            self.parallel(single, body);

            return None;
        }

        let mut yes = Vec::new();
        let mut no = Vec::new();

        for assignment in &single {
            let (_, left, right) = self.selection(assignment.value).expect("same condition");
            yes.push(left);
            no.push(right);
        }

        let partitions = [vec![test], yes, no];

        if let Some(shared) = self.shared(&partitions) {
            if single.len() == 1 && self.incremental(single[0], shared, body, budget, depth) {
                return None;
            }

            let pending = self.materialize(shared, single, body, budget, depth);

            return Some(pending);
        }

        let left = self.arm(&single, &partitions[1], budget, depth);
        let right = self.arm(&single, &partitions[2], budget, depth);
        self.choose(test, left, right, body, budget, depth);

        None
    }

    fn interdependent(&self, assignments: &[Assignment]) -> bool {
        if assignments.len() == 1 {
            return false;
        }

        let destinations: FxHashSet<_> = assignments.iter().map(|item| item.destination).collect();

        assignments.iter().any(|item| {
            self.live([item.value])
                .iter()
                .any(|slot| *slot != item.destination && destinations.contains(slot))
        })
    }

    fn partition(&self, assignments: Vec<Assignment>) -> Vec<Vec<Assignment>> {
        let mut groups = Vec::<Vec<Assignment>>::new();
        let mut by_test = FxHashMap::default();

        for item in assignments {
            let Some((test, _, _)) = self.selection(item.value) else {
                groups.push(vec![item]);
                continue;
            };

            let index = by_test.entry(test).or_insert_with(|| {
                let index = groups.len();
                groups.push(Vec::new());

                index
            });
            groups[*index].push(item);
        }

        groups
    }

    /// Propagate each region's identity backwards. A value needed in two
    /// regions is computed once in a new region of its own. Its dependencies
    /// then move outward only if there is another independent use.
    fn shared(&self, partitions: &[Vec<Slot>]) -> Option<Slot> {
        let roots = partitions.iter().flatten().copied();
        let mut owners = FxHashMap::<Slot, usize>::default();

        for (region, values) in partitions.iter().enumerate() {
            for &value in values {
                mark(&mut owners, value, region);
            }
        }

        let mut first = None;

        for slot in self.live(roots).into_iter().rev() {
            let mut region = owners[&slot];

            if region == usize::MAX {
                if !self.is_leaf(slot) && (self.maximum(slot) > 1 || !self.short(slot)) {
                    first = Some(slot);
                }

                region = partitions.len() + slot as usize;
            }

            for operand in self[slot].operands() {
                mark(&mut owners, operand, region);
            }
        }

        first
    }

    fn materialize(
        &mut self,
        shared: Slot,
        mut items: Vec<Assignment>,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) -> Vec<Assignment> {
        let variable = items
            .iter()
            .find(|item| item.value == shared)
            .map(|item| item.destination)
            .unwrap_or_else(|| self.temporary(shared));
        let binding = Assignment {
            destination: variable,
            value: shared,
        };
        self.group(vec![binding], body, budget, depth + 1);

        let roots: Vec<_> = items.iter().map(|item| item.value).collect();
        let rewrites = self.substitute(&roots, &[(shared, variable)]);

        for (item, value) in items.iter_mut().zip(rewrites) {
            item.value = value;
        }

        items
    }

    fn arm(
        &mut self,
        items: &[Assignment],
        roots: &[Slot],
        budget: &mut usize,
        depth: usize,
    ) -> Body {
        let assignments = items
            .iter()
            .zip(roots)
            .map(|(item, &value)| Assignment {
                destination: item.destination,
                value,
            })
            .collect();
        let mut body = Body::new();
        self.group(assignments, &mut body, budget, depth + 1);

        body
    }

    /// Recover a conditional update when the common expression is one
    /// whole arm. Otherwise bind the earlier shared dependency first so
    /// the condition can use it without repeating an inner decision.
    fn incremental(
        &mut self,
        item: Assignment,
        shared: Slot,
        body: &mut Body,
        budget: &mut usize,
        depth: usize,
    ) -> bool {
        let destination = item.destination;

        if self.uses(item.value, destination) {
            return false;
        }

        let (test, yes, no) = self.selection(item.value).expect("conditional update");

        for (original, changed, positive) in [(no, yes, true), (yes, no, false)] {
            if original != shared || !self.uses(changed, original) {
                continue;
            }

            let initial = Assignment {
                destination,
                value: original,
            };
            self.group(vec![initial], body, budget, depth + 1);

            let rewritten = self.substitute(&[test, changed], &[(original, destination)]);
            let condition = if positive {
                rewritten[0]
            } else {
                self.not(rewritten[0])
            };
            let update = Assignment {
                destination,
                value: rewritten[1],
            };
            let mut inner = Body::new();
            self.group(vec![update], &mut inner, budget, depth + 1);
            self.choose(condition, inner, Body::new(), body, budget, depth);

            return true;
        }

        false
    }

    /// A parallel copy is essential for rotations and interdependent state.
    /// Bound the size of printed expressions by naming shared and deep terms.
    fn parallel(&mut self, mut assignments: Vec<Assignment>, body: &mut Body) {
        let roots: Vec<_> = assignments.iter().map(|item| item.value).collect();
        let expressions = self.shorten(&roots, body);

        for (item, value) in assignments.iter_mut().zip(expressions) {
            item.value = value;
        }

        body.push(Statement::Assign(assignments));
    }

    /// Materialize shared calculations once, before the statements that
    /// need them. Also bound deep predicates and loop limits, which do
    /// not otherwise go through assignment scheduling.
    pub fn shorten(&mut self, roots: &[Slot], body: &mut Body) -> Vec<Slot> {
        if roots.iter().all(|&root| self.short(root)) {
            return roots.to_vec();
        }

        let order = self.live(roots.iter().copied());
        let mut uses = FxHashMap::<Slot, usize>::default();

        for &slot in &order {
            for operand in self[slot].operands() {
                *uses.entry(operand).or_default() += 1;
            }
        }

        let mut sizes = FxHashMap::<Slot, usize>::default();
        let mut rewritten = FxHashMap::default();

        for slot in order {
            let expression = self[slot];
            let weight = expression.operands().map(|id| sizes[&id]).sum::<usize>();
            let replaced = expression.map_operands(|input| rewritten[&input]);
            let current = self.intern(replaced);
            let shared = uses.get(&slot).copied().unwrap_or_default() > 1;

            if !self.is_leaf(current) && (weight > 12 || shared && weight > 3) {
                let variable = self.temporary(current);
                body.push(Statement::Assign(vec![Assignment {
                    destination: variable,
                    value: current,
                }]));
                rewritten.insert(slot, variable);
                sizes.insert(slot, 1);
            } else {
                rewritten.insert(slot, current);
                sizes.insert(slot, weight + 1);
            }
        }

        roots.iter().map(|root| rewritten[root]).collect()
    }
}

fn mark(owners: &mut FxHashMap<Slot, usize>, slot: Slot, region: usize) {
    let owner = owners.entry(slot).or_insert(region);

    if *owner != region {
        *owner = usize::MAX;
    }
}
