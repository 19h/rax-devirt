//! Lower both recovery engines to the same guarded transfers. Visit live
//! expressions in graph order, including for very deep table computations.

use super::program::{Block, Expression, Guard, Program, Route, Slot};
use super::tables::{Ranges, Tables};
use super::{Coverage, Error};
use crate::divide;
use crate::fixture::Fixture;
use crate::formula::Formula;
use crate::machine::Constraint;
use crate::model::{self, Model, Origin, To};
use crate::show;
use crate::term::{Graph, LeafId, Node, TermId};
use std::collections::BTreeMap;
use std::ops::Range;

impl Program {
    pub(super) fn empty(fixture: &Fixture, limit: u64) -> Self {
        Self {
            inputs: fixture.input_words(),
            outputs: fixture.output_words(),
            blocks: Vec::new(),
            tables: Tables::default(),
            limit,
            coverage: Coverage::Guarded,
        }
    }

    pub(super) fn from_model(fixture: &Fixture, model: &Model, limit: u64) -> Result<Self, Error> {
        let mut program = Self::empty(fixture, limit);
        let mut ranges = Ranges::default();
        program.tables.keys = model.graph.keys().clone();

        for origin in [Origin::Start, Origin::Head] {
            let paths = model.paths(origin);

            if paths.is_empty() {
                continue;
            }

            let first = match origin {
                Origin::Start => 0,
                Origin::Head => model.inputs.len(),
            };
            let parameters = model.vars(origin);
            let mut routes = Vec::new();

            for path in paths {
                let conditions = path.conditions.iter().map(|condition| Constraint {
                    term: condition.term,
                    value: 1,
                    step: condition.step,
                    pc: condition.pc,
                    why: condition.why,
                });
                let mut lowering = Lowering {
                    graph: &model.graph,
                    parameters: first..first + parameters.len(),
                    bindings: &[],
                    assumed: model.assumed.clone(),
                    ranges: &mut ranges,
                };
                let mut route = lowering.compile(conditions.collect(), &path.values)?;
                route.target = (path.to == To::Head).then_some(1);
                route.cost = path.steps;

                routes.push(route);
            }

            program.blocks.push(Block {
                parameters: parameters.iter().map(|var| var.name.clone()).collect(),
                routes,
            });
        }

        Ok(program)
    }

    pub(super) fn extend(&mut self, formula: &Formula) -> Result<(), Error> {
        let mut ranges = Ranges::default();
        let mut lowering = Lowering {
            graph: &formula.graph,
            parameters: 0..formula.inputs.len(),
            bindings: formula.bindings(),
            assumed: BTreeMap::new(),
            ranges: &mut ranges,
        };
        let open = formula
            .assumptions
            .iter()
            .filter(|assumption| !assumption.proved)
            .map(|assumption| assumption.about)
            .collect();
        let route = lowering.compile(open, &formula.terms)?;

        for (&start, data) in &self.tables.tables {
            ranges.include(start, start + (data.len() as u64 - 1));
        }

        self.tables = ranges.copy(formula.graph.rom().as_ref())?;

        if self.blocks.is_empty() {
            self.blocks.push(Block {
                parameters: self.inputs.iter().map(|word| word.name.clone()).collect(),
                routes: Vec::new(),
            });
        }

        if route.guards.is_empty() {
            self.coverage = Coverage::AllWords;
        }

        self.blocks[0].routes.push(route);

        Ok(())
    }

    pub(super) fn joined(
        &mut self,
        graph: &Graph,
        conditions: Vec<Constraint>,
        outputs: &[TermId],
        assumed: BTreeMap<String, u64>,
    ) -> Result<(), Error> {
        let mut ranges = Ranges::default();
        let mut lowering = Lowering {
            graph,
            parameters: 0..self.inputs.len(),
            bindings: &[],
            assumed,
            ranges: &mut ranges,
        };
        let route = lowering.compile(conditions, outputs)?;

        self.tables.keys = graph.keys().clone();
        self.blocks.push(Block {
            parameters: self.inputs.iter().map(|word| word.name.clone()).collect(),
            routes: vec![route],
        });

        Ok(())
    }
}

struct Lowering<'a> {
    graph: &'a Graph,
    parameters: Range<usize>,
    bindings: &'a [u64],
    assumed: BTreeMap<String, u64>,
    ranges: &'a mut Ranges,
}

impl Lowering<'_> {
    fn compile(&mut self, conditions: Vec<Constraint>, outputs: &[TermId]) -> Result<Route, Error> {
        let roots = outputs
            .iter()
            .copied()
            .chain(conditions.iter().map(|condition| condition.term));
        let live = self.live(roots);
        let mut slots = vec![0; live.len()];
        let mut code = Vec::new();

        for (index, used) in live.into_iter().enumerate() {
            if !used {
                continue;
            }

            let term = TermId::from_index(index);

            if let Node::Zext { a, .. } = self.graph.node(term)
                && divide::quotient(self.graph, term).is_none()
            {
                // Slots hold canonical u64 values, already zero-extended.
                slots[index] = slots[a.index()];
                continue;
            }

            let expression = self.expression(term, &slots)?;
            slots[index] = code.len() as Slot;
            code.push(expression);
        }

        let mut guards = Vec::new();

        for condition in conditions {
            let slot = slots[condition.term.index()];
            let description = if self.printable(condition.term) {
                show::equation(self.graph, condition.term, condition.value)
            } else {
                show::preview(self.graph, condition.term, Some(condition.value), &slots)
            };

            guards.push(Guard {
                slot,
                expected: condition.value,
                step: condition.step,
                pc: condition.pc,
                reason: format!("{:?}", condition.why),
                condition: description,
            });
        }

        let mut results = Vec::new();
        let mut formulas = Vec::new();

        for &term in outputs {
            let slot = slots[term.index()];
            let formula = if self.printable(term) {
                show::line(self.graph, term)
            } else {
                show::preview(self.graph, term, None, &slots)
            };

            results.push(slot);
            formulas.push(formula);
        }

        Ok(Route {
            code,
            guards,
            results,
            formulas,
            cost: 0,
            target: None,
            assumed: std::mem::take(&mut self.assumed),
        })
    }

    /// Keep a small expression readable even if it happens late in a
    /// computation. The printer indexes its scratch space by graph position,
    /// so cap both that position and the number of operands visited.
    fn printable(&self, term: TermId) -> bool {
        if matches!(
            self.graph.node(term),
            Node::Const { .. } | Node::Leaf { .. }
        ) {
            return true;
        }

        if term.index() >= 65_536 {
            return false;
        }

        let mut todo = vec![term];
        let mut seen = std::collections::BTreeSet::new();

        while let Some(node) = todo.pop() {
            if !seen.insert(node) {
                continue;
            }

            if seen.len() > 32 {
                return false;
            }

            self.graph
                .node(node)
                .for_each_child(|child| todo.push(child));
        }

        true
    }

    fn live(&self, roots: impl Iterator<Item = TermId>) -> Vec<bool> {
        let mut needed = vec![false; self.graph.len()];

        for root in roots {
            needed[root.index()] = true;
        }

        for index in (0..needed.len()).rev() {
            if !needed[index] {
                continue;
            }

            let term = TermId::from_index(index);

            if let Some((dividend, _)) = divide::quotient(self.graph, term) {
                needed[dividend.index()] = true;
            } else {
                self.graph.node(term).for_each_child(|operand| {
                    needed[operand.index()] = true;
                });
            }
        }

        needed
    }

    fn expression(&mut self, term: TermId, slots: &[Slot]) -> Result<Expression, Error> {
        let slot = |operand: TermId| slots[operand.index()];

        if let Some((dividend, divisor)) = divide::quotient(self.graph, term) {
            return Ok(Expression::Divide {
                input: slot(dividend),
                divisor,
            });
        }

        let expression = match self.graph.node(term) {
            Node::Const { value, .. } => Expression::Constant(value),
            Node::Leaf { leaf, .. } => self.leaf(leaf)?,
            Node::Un { op, w, a } => Expression::Unary(op, w, slot(a)),
            Node::Bin { op, w, a, b } => Expression::Binary(op, w, slot(a), slot(b)),
            Node::Ter { op, w, a, b, c } => Expression::Ternary(op, w, slot(a), slot(b), slot(c)),
            Node::Extract { a, lo, w } => Expression::Extract {
                input: slot(a),
                low: lo,
                width: w,
            },
            Node::Concat { hi, lo } => Expression::Concat {
                high: slot(hi),
                low: slot(lo),
                shift: self.graph.width(lo),
            },
            Node::Sext { a, w } => Expression::ExtendSign {
                input: slot(a),
                from: self.graph.width(a),
                to: w,
            },
            Node::Load { addr, size } => {
                let (first, last) = self.graph.bounds(addr);
                let end = last
                    .checked_add(u64::from(size) - 1)
                    .ok_or(Error::AddressOverflow)?;
                self.ranges.include(first, end);

                Expression::Lookup {
                    address: slot(addr),
                    bytes: size,
                }
            }
            Node::Sign {
                key,
                data,
                modifier,
            } => Expression::Sign {
                key,
                data: slot(data),
                modifier: slot(modifier),
            },
            Node::Float { what, a, b, c } => Expression::Float {
                what,
                operands: [slot(a), slot(b), slot(c)],
            },
            Node::Raised { what, a, b, c } => Expression::Raised {
                what,
                operands: [slot(a), slot(b), slot(c)],
            },
            Node::Polynomial { op, w, a, b } => Expression::Polynomial {
                op,
                width: w,
                operands: [slot(a), slot(b)],
            },
            Node::Zext { .. } => unreachable!("zero extension aliases its source"),
        };

        Ok(expression)
    }

    fn leaf(&mut self, leaf: LeafId) -> Result<Expression, Error> {
        let index = leaf.0 as usize;

        if self.parameters.contains(&index) {
            let position = (index - self.parameters.start) as u32;

            return Ok(Expression::Input(position));
        }

        let name = self.graph.leaf_name(leaf);

        if !model::is_cpuid(self.graph, leaf) {
            return Err(Error::External(name));
        }

        let value = self.bindings[index];
        self.assumed.insert(name, value);

        Ok(Expression::Constant(value))
    }
}
