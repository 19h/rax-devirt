//! Execute the structured statements independently of route selection. Counts
//! belong to decisions in the recovered flow, not guest branch instructions.

use super::trace::Cursor;
use super::{
    Assignment, Body, Column, ControlFlow, EvalError, NodeKind, Program, Slot, Statement, Test,
    Trace, Values,
};
use rustc_hash::FxHashMap;

/// Errors while evaluating the structured form. A failed reconstructed
/// condition need not correspond to a single guest instruction.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum FlowError {
    #[error(transparent)]
    Evaluation(#[from] EvalError),
    #[error("the input falls outside the recovered control flow")]
    OutsideCoverage,
    #[error("the structured execution disagrees with control-flow node {node}")]
    Graph { node: usize },
}

/// Values and branch counts from one execution of the recovered control flow.
#[derive(Debug, PartialEq, Eq)]
pub struct Execution {
    pub outputs: Vec<u64>,
    /// For each graph decision, counts of the false edge and the true edge.
    pub counts: Vec<[u64; 2]>,
    pub trace: Trace,
}

impl ControlFlow<'_> {
    /// Evaluate the structured form and record which branches it takes.
    /// Input widths, missing paths, table failures and budgets are checked.
    pub fn execute(&self, inputs: &[u64]) -> Result<Execution, FlowError> {
        self.trace(inputs, 0)
    }

    /// Also capture the first `limit` statement visits. The limit affects
    /// only the trace, never the loop budget, counts or output checks.
    pub fn trace(&self, inputs: &[u64], limit: usize) -> Result<Execution, FlowError> {
        self.program.validate(inputs)?;
        let mut frame = Frame {
            program: self.program,
            values: &self.values,
            words: vec![0; self.values.len()],
            counts: vec![[0, 0]; self.values.decisions],
            plans: FxHashMap::default(),
            remaining: self.program.limit(),
            cursor: Cursor::new(&self.graph, limit),
        };
        frame.words[..inputs.len()].copy_from_slice(inputs);
        let outputs = frame.run(&self.body)?.ok_or(FlowError::OutsideCoverage)?;

        Ok(Execution {
            outputs,
            counts: frame.counts,
            trace: frame.cursor.trace,
        })
    }
}

struct Frame<'a> {
    program: &'a Program,
    values: &'a Values,
    words: Vec<u64>,
    counts: Vec<[u64; 2]>,
    plans: FxHashMap<Slot, Vec<Slot>>,
    remaining: u64,
    cursor: Cursor<'a>,
}

impl Frame<'_> {
    fn read(&mut self, root: Slot) -> Result<u64, EvalError> {
        let plan = self
            .plans
            .entry(root)
            .or_insert_with(|| self.values.live([root]));

        for &slot in plan.iter() {
            let expression = self.values[slot];
            let value = expression.evaluate(&self.words, &self.words, &self.program.tables)?;
            self.words[slot as usize] = value;
        }

        Ok(self.words[root as usize])
    }

    fn decide(&mut self, kind: NodeKind, test: Test) -> Result<bool, FlowError> {
        let outcome = self.read(test.value)? != 0;
        self.counts[test.id][usize::from(outcome)] += 1;
        self.cursor
            .record(kind, Some((test, outcome)), || outcome.to_string())?;

        Ok(outcome)
    }

    /// Evaluate every right-hand side before committing the simultaneous writes.
    fn assign(&mut self, assignments: &[Assignment]) -> Result<(), FlowError> {
        let mut pending = Vec::with_capacity(assignments.len());

        for assignment in assignments {
            let value = self.read(assignment.value)?;
            pending.push((assignment.destination, value));
        }

        self.cursor.record(NodeKind::Assign, None, || {
            let writes: Vec<_> = pending
                .iter()
                .map(|&(word, value)| {
                    let name = self.values.names.get(word);

                    format!("{name} = {value}")
                })
                .collect();

            writes.join(", ")
        })?;

        for (word, value) in pending {
            self.words[word as usize] = value;
        }

        Ok(())
    }

    fn counted_loop(
        &mut self,
        index: Slot,
        first: u64,
        end: Test,
        columns: &[Column],
        body: &Body,
    ) -> Result<Option<Vec<u64>>, FlowError> {
        let limit = self.read(end.value)?;

        for iteration in first..limit {
            self.counts[end.id][1] += 1;
            self.words[index as usize] = iteration;
            self.cursor.record(NodeKind::Loop, Some((end, true)), || {
                let name = self.values.names.get(index);

                format!("{name} = {iteration}")
            })?;

            for column in columns {
                let input = column
                    .entries
                    .get(iteration as usize)
                    .ok_or(FlowError::OutsideCoverage)?;
                self.words[column.variable as usize] = self.words[*input as usize];
            }

            if let Some(outputs) = self.run(body)? {
                return Ok(Some(outputs));
            }
        }

        self.counts[end.id][0] += 1;
        self.cursor
            .record(NodeKind::Loop, Some((end, false)), || "done".into())?;

        Ok(None)
    }

    fn run(&mut self, body: &Body) -> Result<Option<Vec<u64>>, FlowError> {
        for statement in body {
            match statement {
                Statement::Assign(assignments) => self.assign(assignments)?,
                Statement::Require(test) => {
                    if !self.decide(NodeKind::Require, *test)? {
                        return Err(FlowError::OutsideCoverage);
                    }
                }
                Statement::If { test, yes, no } => {
                    let selected = if self.decide(NodeKind::Branch, *test)? {
                        yes
                    } else {
                        no
                    };

                    if let Some(outputs) = self.run(selected)? {
                        return Ok(Some(outputs));
                    }
                }
                Statement::While { test, body } => {
                    while self.decide(NodeKind::Loop, *test)? {
                        if let Some(outputs) = self.run(body)? {
                            return Ok(Some(outputs));
                        }
                    }
                }
                Statement::For {
                    index,
                    first,
                    end,
                    columns,
                    body,
                } => {
                    let result = self.counted_loop(*index, *first, *end, columns, body)?;

                    if result.is_some() {
                        return Ok(result);
                    }
                }
                Statement::Return(roots) => {
                    let mut outputs = Vec::with_capacity(roots.len());

                    for &value in roots {
                        outputs.push(self.read(value)?);
                    }

                    self.cursor.record(NodeKind::Return, None, || {
                        super::print::tuple(outputs.iter().map(u64::to_string))
                    })?;

                    return Ok(Some(outputs));
                }
                Statement::Charge(cost) => {
                    self.remaining = self
                        .remaining
                        .checked_sub(*cost)
                        .ok_or(EvalError::Limit(self.program.limit()))?;
                }
            }
        }

        Ok(None)
    }
}
