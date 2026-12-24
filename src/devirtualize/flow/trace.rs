//! Cross-check the printed graph as the structured evaluator runs.
//! Assignments in the same basic block advance one source line at a time.
//! Branches follow the edge selected by the independently evaluated test.

use super::{FlowError, Graph, NodeKind, Test};
use serde::Serialize;

/// A visit to one pseudocode line. Word values are formatted in Rust so
/// that a browser never rounds the high bits of a guest word.
#[derive(Debug, PartialEq, Eq, Serialize)]
pub struct Step {
    pub node: usize,
    pub line: usize,
    pub detail: String,
}

/// A bounded prefix of an execution. The total includes any omitted steps.
#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct Trace {
    pub steps: Vec<Step>,
    pub total: u64,
}

pub(super) struct Cursor<'a> {
    graph: &'a Graph,
    node: usize,
    offset: usize,
    limit: usize,
    pub trace: Trace,
}

impl<'a> Cursor<'a> {
    pub fn new(graph: &'a Graph, limit: usize) -> Self {
        Self {
            graph,
            node: graph.nodes[0].edges[0].target,
            offset: 0,
            limit,
            trace: Trace::default(),
        }
    }

    pub fn record(
        &mut self,
        kind: NodeKind,
        decision: Option<(Test, bool)>,
        detail: impl FnOnce() -> String,
    ) -> Result<(), FlowError> {
        let node = &self.graph.nodes[self.node];
        let issue = || FlowError::Graph { node: node.id };

        if node.kind != kind || node.decision != decision.map(|(test, _)| test.id) {
            return Err(issue());
        }

        if self.trace.steps.len() < self.limit {
            self.trace.steps.push(Step {
                node: node.id,
                line: node.line.ok_or_else(issue)? + self.offset,
                detail: detail(),
            });
        }

        self.trace.total += 1;
        self.offset += 1;

        if self.offset == node.lines && kind != NodeKind::Return {
            let outcome = decision.map(|(_, taken)| taken);
            let edge = node
                .edges
                .iter()
                .find(|edge| edge.outcome == outcome)
                .ok_or_else(issue)?;

            self.node = edge.target;
            self.offset = 0;
        }

        Ok(())
    }
}
