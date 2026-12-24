//! A checkpoint is reached under a conjunction of decisions. Retain the
//! common prefix when paths meet, so sibling branches can cancel exactly.

use super::Symbols;
use crate::model;
use crate::term::{Graph, TermId};
use crate::word::{BinOp, UnOp};

#[derive(Clone, Default)]
pub(super) struct Scope {
    decisions: Vec<TermId>,
}

/// Join sibling paths first, including those that arrive at the exclusive
/// stop. A choice between identical values then disappears before an outer
/// condition can give them an artificial dependency on an unrelated input.
pub(super) trait Join: Sized {
    fn scope(&self) -> &Scope;

    fn absorb(&mut self, other: Self, symbols: &mut Symbols);

    fn combine(mut states: Vec<Self>, symbols: &mut Symbols) -> Option<Self> {
        while states.len() > 1 {
            let deepest = states
                .iter()
                .enumerate()
                .max_by_key(|(_, state)| state.scope().decisions.len())
                .map(|(index, _)| index)?;
            let state = states.swap_remove(deepest);
            let closest = states
                .iter_mut()
                .max_by_key(|other| other.scope().common(state.scope()))?;

            closest.absorb(state, symbols);
        }

        states.pop()
    }
}

impl Scope {
    pub fn predicate(&self, graph: &mut Graph) -> TermId {
        model::all(graph, &self.decisions)
    }

    pub fn under(&self, graph: &Graph, condition: TermId) -> Self {
        let mut scope = self.clone();

        if graph.as_const(condition) != Some(1) {
            scope.decisions.push(condition);
        }

        scope
    }

    fn common(&self, other: &Self) -> usize {
        self.decisions
            .iter()
            .zip(&other.decisions)
            .take_while(|(left, right)| left == right)
            .count()
    }

    /// Return the selector for the old left values within the joined scope.
    /// The common prefix already holds whenever either state can be selected.
    pub fn join(&mut self, other: &Self, graph: &mut Graph) -> TermId {
        let shared = self.common(other);
        let left = model::all(graph, &self.decisions[shared..]);
        let right = model::all(graph, &other.decisions[shared..]);
        self.decisions.truncate(shared);

        if graph.un(UnOp::Not, left) != right && graph.un(UnOp::Not, right) != left {
            let either = graph.bin(BinOp::Or, left, right);

            if graph.as_const(either) != Some(1) {
                self.decisions.push(either);
            }
        }

        left
    }
}
