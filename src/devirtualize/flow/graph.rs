//! Connect structured statements to their continuations. A loop's body
//! flows back to its test before execution can leave the loop.

use super::{Body, Statement, Test, Values};
use serde::Serialize;
use std::fmt::Write;

/// The role of a basic block in the reconstructed algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Entry,
    Assign,
    Require,
    Branch,
    Loop,
    Return,
    Reject,
}

/// A block in the reconstructed algorithm. Node zero is the entry.
#[derive(Debug, Serialize)]
pub struct Node {
    pub id: usize,
    pub kind: NodeKind,
    pub label: String,
    /// First source line, starting at one. Entry and rejection are implicit.
    pub line: Option<usize>,
    /// Number of executable source lines grouped in this block.
    pub lines: usize,
    /// Corresponding branch counter in [`super::Execution::counts`].
    pub decision: Option<usize>,
    pub edges: Vec<Edge>,
}

/// A destination and, for conditional edges, the required predicate value.
#[derive(Debug, Serialize)]
pub struct Edge {
    pub target: usize,
    pub outcome: Option<bool>,
}

/// A directed graph of the recovered control flow. Return and rejection
/// nodes are terminal. Unconditional edges have no predicate value.
#[derive(Debug, Default, Serialize)]
pub struct Graph {
    pub nodes: Vec<Node>,
}

impl Graph {
    pub(super) fn build(values: &Values, body: &Body, lines: Vec<usize>) -> Self {
        let mut graph = Self::default();
        let entry = graph.add(NodeKind::Entry, "Start".into(), None);
        let mut incoming = vec![(entry, None)];
        let mut rejected = Vec::new();
        graph.body(values, body, &mut incoming, &mut rejected);
        rejected.extend(incoming);

        debug_assert_eq!(graph.nodes.len(), lines.len() + 1);

        for (node, line) in graph.nodes[1..].iter_mut().zip(lines) {
            node.line = Some(line);
        }

        if !rejected.is_empty() {
            let stop = graph.add(NodeKind::Reject, "Outside coverage".into(), None);

            graph.connect(&mut rejected, stop);
        }

        graph.basic_blocks()
    }

    fn add(&mut self, kind: NodeKind, label: String, test: Option<Test>) -> usize {
        let id = self.nodes.len();
        self.nodes.push(Node {
            id,
            kind,
            label,
            line: None,
            lines: usize::from(!matches!(kind, NodeKind::Entry | NodeKind::Reject)),
            decision: test.map(|condition| condition.id),
            edges: Vec::new(),
        });

        id
    }

    /// Fuse straight-line assignments only along single-entry edges.
    /// A block is also a contiguous span in the listing. An early return
    /// can leave a single incoming edge across an intervening brace.
    fn basic_blocks(self) -> Self {
        let mut incoming = vec![0; self.nodes.len()];

        for node in &self.nodes {
            for edge in &node.edges {
                incoming[edge.target] += 1;
            }
        }

        let mut blocks = Vec::<Node>::new();
        let mut mapping = Vec::with_capacity(self.nodes.len());

        for mut node in self.nodes {
            if node.kind == NodeKind::Assign
                && incoming[node.id] == 1
                && let Some(previous) = blocks.last_mut()
                && previous.kind == NodeKind::Assign
                && let Some(first) = previous.line
                && node.line == Some(first + previous.lines)
                && let [edge] = previous.edges.as_slice()
                && edge.target == node.id
            {
                previous.label.push('\n');
                previous.label.push_str(&node.label);
                previous.lines += node.lines;
                previous.edges = node.edges;
                mapping.push(previous.id);
                continue;
            }

            node.id = blocks.len();
            mapping.push(node.id);
            blocks.push(node);
        }

        for node in &mut blocks {
            for edge in &mut node.edges {
                edge.target = mapping[edge.target];
            }
        }

        Self { nodes: blocks }
    }

    fn connect(&mut self, from: &mut Vec<(usize, Option<bool>)>, target: usize) {
        for (parent, outcome) in from.drain(..) {
            self.nodes[parent].edges.push(Edge { target, outcome });
        }
    }

    fn body(
        &mut self,
        values: &Values,
        body: &Body,
        incoming: &mut Vec<(usize, Option<bool>)>,
        rejected: &mut Vec<(usize, Option<bool>)>,
    ) {
        for statement in body {
            let id = match statement {
                Statement::Assign(items) => {
                    self.add(NodeKind::Assign, values.assignments(items), None)
                }
                Statement::Require(test) => {
                    self.add(NodeKind::Require, values.predicate(test.value), Some(*test))
                }
                Statement::If { test, .. } => {
                    self.add(NodeKind::Branch, values.predicate(test.value), Some(*test))
                }
                Statement::While { test, .. } => {
                    self.add(NodeKind::Loop, values.predicate(test.value), Some(*test))
                }
                Statement::For {
                    index, first, end, ..
                } => {
                    let range = values.range(*index, *first, end.value);

                    self.add(NodeKind::Loop, range, Some(*end))
                }
                Statement::Return(roots) => {
                    self.add(NodeKind::Return, values.returned(roots), None)
                }
                Statement::Charge(_) => continue,
            };
            self.connect(incoming, id);

            match statement {
                Statement::Assign(_) => incoming.push((id, None)),
                Statement::Require(_) => {
                    rejected.push((id, Some(false)));
                    incoming.push((id, Some(true)));
                }
                Statement::If { yes, no, .. } => {
                    let mut left = vec![(id, Some(true))];
                    let mut right = vec![(id, Some(false))];
                    self.body(values, yes, &mut left, rejected);
                    self.body(values, no, &mut right, rejected);
                    incoming.extend(left);
                    incoming.extend(right);
                }
                Statement::While { body, .. } | Statement::For { body, .. } => {
                    incoming.push((id, Some(true)));
                    self.body(values, body, incoming, rejected);
                    self.connect(incoming, id);

                    let unconditional = matches!(
                        statement,
                        Statement::While { test, .. } if values.literal(test.value) == Some(1)
                    );

                    if !unconditional {
                        incoming.push((id, Some(false)));
                    }
                }
                Statement::Return(_) | Statement::Charge(_) => {}
            }
        }
    }

    /// Graphviz DOT with explicit branch labels, joins and back edges.
    pub fn dot(&self) -> String {
        let mut out = String::from(
            r#"digraph recovered {
  graph [rankdir=TB, nodesep=0.4, ranksep=0.55]
  node [fontname="monospace", fontsize=11, style="rounded,filled"]
  edge [fontname="sans-serif", fontsize=10]
"#,
        );

        for node in &self.nodes {
            let (shape, color) = match node.kind {
                NodeKind::Entry | NodeKind::Return => ("oval", "#d4f4eb"),
                NodeKind::Reject => ("oval", "#ffe4e6"),
                NodeKind::Loop => ("hexagon", "#e7e5ff"),
                NodeKind::Branch | NodeKind::Require => ("diamond", "#fff1cc"),
                NodeKind::Assign => ("box", "#f1f5f9"),
            };
            let label = node
                .label
                .replace('\\', "\\\\")
                .replace('"', "\\\"")
                .replace('\n', "\\l");
            let id = node.id;
            writeln!(
                out,
                "  n{id} [shape={shape}, fillcolor=\"{color}\", label=\"{label}\"]"
            )
            .expect("formatting into a string cannot fail");
        }

        for node in &self.nodes {
            for edge in &node.edges {
                let (label, color) = match (edge.outcome, node.kind) {
                    (Some(true), NodeKind::Loop) => ("next", "#007669"),
                    (Some(false), NodeKind::Loop) => ("done", "#475569"),
                    (Some(true), _) => ("yes", "#007669"),
                    (Some(false), _) => ("no", "#b45309"),
                    (None, _) if edge.target <= node.id => ("repeat", "#6557ad"),
                    (None, _) => ("", "#475569"),
                };
                let (from, to) = (node.id, edge.target);
                writeln!(
                    out,
                    "  n{from} -> n{to} [label=\"{label}\", color=\"{color}\", fontcolor=\"{color}\"]"
                )
                .expect("formatting into a string cannot fail");
            }
        }

        out.push_str("}\n");

        out
    }
}
