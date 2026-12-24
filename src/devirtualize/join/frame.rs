//! A checkpoint is the complete concrete machine at an instruction boundary,
//! plus expressions for every location whose value can change. Equal PCs are
//! sufficient to join only because all other differences are preserved.

use super::{Join, Scope, Symbols};
use crate::lockstep::Lockstep;
use crate::machine::Machine;
use crate::model::ModelError;
use crate::segment::{Loc, Segment, SegmentError, State};
use crate::term::TermId;
use crate::word::TerOp;
use std::collections::{BTreeMap, BTreeSet};

pub(super) struct Frame {
    pub state: State,
    pub places: BTreeMap<Loc, TermId>,
    pub scope: Scope,
    pub witness: Vec<u64>,
    pub steps: u64,
}

impl Frame {
    pub fn capture(
        symbols: &mut Symbols,
        segment: &Segment,
        scope: Scope,
        witness: Vec<u64>,
        before: u64,
    ) -> Self {
        let local: Vec<_> = segment.after.values().copied().collect();
        let global = symbols.import(segment, &local, before);
        let places = segment.after.keys().copied().zip(global).collect();

        Self {
            state: State::of(&segment.machine),
            places,
            scope,
            witness,
            steps: before + segment.machine.step,
        }
    }

    /// Reconstruct both the RAX values and the symbolic state from the same
    /// assignment. Restoring a register alone would lose its dependence on the
    /// original inputs when a later instruction reads it.
    pub fn resume(&self, symbols: &Symbols, inputs: &[u64]) -> Result<Lockstep, ModelError> {
        let assignment = symbols.assignment(inputs);
        let roots: Vec<_> = self.places.values().copied().collect();
        let values = symbols
            .graph
            .eval(&roots, &assignment)
            .map_err(|error| ModelError::Path(error.to_string()))?;
        let mut state = self.state.clone();

        for (&place, &value) in self.places.keys().zip(&values) {
            state.set(place, value);
        }

        let mut run = Lockstep::new(state.image, state.cpu).map_err(SegmentError::from)?;
        let machine = &mut run.machine;
        let mut parameters = Vec::new();

        for (index, leaf) in symbols.graph.leaves().iter().enumerate() {
            let term = machine.input(format!("parameter_{index}"), leaf.w, assignment[index]);
            parameters.push(term);
        }

        let terms = machine.graph.import(&symbols.graph, &roots, |_, leaf| {
            parameters[leaf.0 as usize]
        });

        for ((&place, term), value) in self.places.keys().zip(terms).zip(values) {
            match place {
                Loc::Reg(register) => machine.set_reg_term(register, Some(term)),
                Loc::Flag(flag) => machine.set_flag_term(flag, Some(term)),
                Loc::Word(address) => machine.mem.store_term(address, 8, value, term)?,
            }
        }

        Ok(run)
    }

    fn value(&self, place: Loc, symbols: &mut Symbols) -> TermId {
        if let Some(&term) = self.places.get(&place) {
            return term;
        }

        let number = self.state.value(place);

        symbols.graph.constant(place.width(), number)
    }
}

impl Join for Frame {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn absorb(&mut self, other: Self, symbols: &mut Symbols) {
        assert_eq!(self.state.cpu.pc, other.state.cpu.pc);

        let selector = self.scope.join(&other.scope, &mut symbols.graph);
        let machine = Machine::new(other.state.image.clone(), other.state.cpu.clone());
        let mut places: BTreeSet<Loc> = self.places.keys().copied().collect();
        places.extend(other.places.keys().copied());
        let changed = self.state.differences(&machine, &places, false);
        places.extend(changed);

        for place in places {
            let left = self.value(place, symbols);
            let right = other.value(place, symbols);
            let value = symbols.graph.ter(TerOp::Ite, selector, left, right);

            if let Some(constant) = symbols.graph.as_const(value) {
                self.state.set(place, constant);
                self.places.remove(&place);
            } else {
                self.places.insert(place, value);
            }
        }

        self.steps = self.steps.max(other.steps);
    }
}
