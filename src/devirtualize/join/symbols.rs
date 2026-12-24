//! Keep one set of input variables across many independently checked segments.

use crate::fixture::Word;
use crate::model;
use crate::segment::Segment;
use crate::term::{Graph, LeafKind, NoRom, TermId};
use std::collections::BTreeMap;
use std::sync::Arc;

pub(super) struct Symbols {
    pub graph: Graph,
    pub terms: Vec<TermId>,
    pub inputs: Vec<Word>,
    pub assumed: BTreeMap<String, u64>,
    auxiliary: Vec<u64>,
}

impl Symbols {
    pub fn new(inputs: Vec<Word>) -> Self {
        let mut graph = Graph::new(Arc::new(NoRom));
        let terms = inputs
            .iter()
            .map(|word| graph.input(&word.name, word.width))
            .collect();

        Self {
            graph,
            terms,
            inputs,
            assumed: BTreeMap::new(),
            auxiliary: Vec::new(),
        }
    }

    pub fn assignment(&self, inputs: &[u64]) -> Vec<u64> {
        let mut assignment = inputs.to_vec();
        assignment.extend_from_slice(&self.auxiliary);

        assignment
    }

    /// Keep undefined temporaries symbolic. An overwritten flag then costs
    /// nothing, while one used in a live result is rejected during lowering.
    pub fn import(&mut self, segment: &Segment, roots: &[TermId], before: u64) -> Vec<TermId> {
        let machine = &segment.machine;
        let source = &machine.graph;

        self.graph.import(source, roots, |graph, leaf| {
            let info = source.leaf_info(leaf);
            let index = leaf.0 as usize;

            if matches!(info.kind, LeafKind::Input(_)) {
                return self.terms[index];
            }

            let value = machine.values()[index];

            if let LeafKind::External { step, what } = info.kind
                && model::is_cpuid(source, leaf)
            {
                let position = before + step;
                let name = format!("{what:?}@{position}");
                self.assumed.insert(name, value);

                return graph.constant(info.w, value);
            }

            let term = match info.kind {
                LeafKind::Undefined { step, place } => {
                    graph.undefined(before + step, place, info.w)
                }
                LeafKind::External { step, what } => graph.external(before + step, what, info.w),
                _ => graph.fresh(info.w),
            };
            self.terms.push(term);
            self.auxiliary.push(value);

            term
        })
    }
}
