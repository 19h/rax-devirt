//! Reconstruct structured control flow from the executable transfers.
//!
//! A control-flow view has its own evaluator. It describes the recovered
//! computation, including choices that lowering merged into select operations.
//! The source program's spelling and exact instruction layout are unknown.

mod assignments;
mod build;
mod execute;
mod facts;
mod graph;
pub mod guest;
mod intervals;
mod names;
mod print;
mod repeat;
mod trace;
mod values;

use super::{Error, EvalError, Expression, Program, Recovery, Slot};
use crate::word::{BinOp, TerOp, UnOp};
pub use execute::{Execution, FlowError};
use facts::Facts;
pub use graph::{Edge, Graph, Node, NodeKind};
pub use trace::{Step, Trace};
use values::Values;

#[cfg(test)]
mod tests;

/// One assignment in a simultaneous update. The two sides are references
/// into the common value graph. A destination always denotes a variable.
#[derive(Clone, Copy)]
struct Assignment {
    destination: Slot,
    value: Slot,
}

type Body = Vec<Statement>;

#[derive(Clone, Copy)]
struct Test {
    id: usize,
    value: Slot,
}

enum Statement {
    Assign(Vec<Assignment>),
    Require(Test),
    If {
        test: Test,
        yes: Body,
        no: Body,
    },
    While {
        test: Test,
        body: Body,
    },
    For {
        index: Slot,
        first: u64,
        end: Test,
        columns: Vec<Column>,
        body: Body,
    },
    Return(Vec<Slot>),
    /// Preserve the original loop budget without showing bookkeeping as
    /// part of the guest algorithm.
    Charge(u64),
}

/// An indexed variable in a recovered sequence of repeated updates.
/// Entries refer to the original inputs, even when their names are unrelated.
struct Column {
    variable: Slot,
    entries: Vec<Slot>,
}

/// A structured, executable view of a recovered program. Selection and
/// arithmetic use the same word semantics as [`Program`]. The evaluator
/// walks the reconstructed branches and loops independently.
pub struct ControlFlow<'a> {
    program: &'a Program,
    values: Values,
    body: Body,
    code: String,
    graph: Graph,
}

/// Structured code and its branch counters for every checked observation.
pub struct CheckedFlow<'a> {
    pub flow: ControlFlow<'a>,
    /// Seed first, followed by cases and held-out checks in request order.
    pub counts: Vec<Vec<[u64; 2]>>,
    /// One trace per run. Only the requested prefixes are retained.
    pub traces: Vec<Trace>,
}

impl Recovery {
    /// Re-run the reconstructed flow independently on the same inputs that
    /// matched RAX. A mismatch fails the request. An oversized program
    /// returns `Ok(None)` and keeps its executable transfers.
    pub fn checked_flow(&self) -> Result<Option<CheckedFlow<'_>>, Error> {
        self.traced_flow(0, 0)
    }

    /// Like [`Self::checked_flow`], also keep up to `seed_limit` executed
    /// statements for the seed and `other_limit` for each case and check.
    /// All executions and comparisons still run to completion.
    pub fn traced_flow(
        &self,
        seed_limit: usize,
        other_limit: usize,
    ) -> Result<Option<CheckedFlow<'_>>, Error> {
        let Some(flow) = self.program.control_flow() else {
            return Ok(None);
        };

        let observations = std::iter::once(&self.sample)
            .chain(&self.cases)
            .chain(&self.checks);
        let mut counts = Vec::new();
        let mut traces = Vec::new();

        for (index, run) in observations.enumerate() {
            let limit = if index == 0 { seed_limit } else { other_limit };
            let execution = flow
                .trace(&run.inputs, limit)
                .map_err(|source| Error::ControlFlow { index, source })?;
            self.program.check_count(index, &execution.outputs)?;
            self.program.check_count(index, &run.outputs)?;
            let expected = run.outputs.iter().copied();
            self.program.compare(index, &execution.outputs, expected)?;

            counts.push(execution.counts);
            traces.push(execution.trace);
        }

        Ok(Some(CheckedFlow {
            flow,
            counts,
            traces,
        }))
    }
}

impl Program {
    /// Recover a structured view when the live computation fits in the
    /// structuring budget. Very large transfers remain available through
    /// [`Self::blocks`] and the portable exports.
    pub fn control_flow(&self) -> Option<ControlFlow<'_>> {
        ControlFlow::build(self)
    }
}

impl ControlFlow<'_> {
    /// Recovered pseudocode. Loop upper bounds are exclusive and tuple
    /// assignments read every right-hand side before writing any destination.
    pub fn pseudocode(&self) -> &str {
        &self.code
    }

    /// The control-flow graph of the same structured operations.
    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    /// Render code and graph together. Each ordinary graph node points to
    /// the first source line of its corresponding statement or basic block.
    pub fn listing(&self) -> (&str, &Graph) {
        (self.pseudocode(), self.graph())
    }
}
