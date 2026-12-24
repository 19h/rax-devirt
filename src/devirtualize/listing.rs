//! A bounded view of the computation. Keep control dependencies separate
//! from the inputs of each value expression.

use super::program::{Expression, Program, Route};
use serde::Serialize;
use std::collections::BTreeMap;

/// One way out of a block. Block zero receives the user inputs.
/// A missing destination means the assignments are final output words.
#[derive(Debug, Serialize)]
pub struct Transfer<'a> {
    pub from: usize,
    pub path: usize,
    pub to: Option<usize>,
    pub instructions: Option<u64>,
    pub assumptions: &'a BTreeMap<String, u64>,
    pub guards: Vec<Decision<'a>>,
    pub values: Vec<Assignment<'a>>,
}

/// One recorded condition that must hold for a transfer to apply.
#[derive(Debug, Serialize)]
pub struct Decision<'a> {
    /// Slot tested by this condition, local to its transfer.
    pub slot: u32,
    pub pc: String,
    pub step: u64,
    pub reason: &'a str,
    pub condition: &'a str,
    pub dependencies: Vec<&'a str>,
}

/// A value written at the end of a transfer, with its syntactic dependencies.
/// Large expressions are referred to by their local slot in the computation.
#[derive(Debug, Serialize)]
pub struct Assignment<'a> {
    /// Slot supplying the assigned value, local to its transfer.
    pub slot: u32,
    pub name: &'a str,
    pub formula: &'a str,
    pub dependencies: Vec<&'a str>,
}

impl Program {
    /// Describe all transfers, including their guards and external assumptions.
    pub fn listing(&self) -> Vec<Transfer<'_>> {
        let mut transfers = Vec::new();

        for (from, block) in self.blocks.iter().enumerate() {
            for (path, route) in block.routes.iter().enumerate() {
                let mut dependencies = route.dependencies(&block.parameters);
                let mut guards = Vec::new();
                let mut values = Vec::new();

                for guard in &route.guards {
                    guards.push(Decision {
                        slot: guard.slot,
                        pc: format!("{:#x}", guard.pc),
                        step: guard.step,
                        reason: &guard.reason,
                        condition: &guard.condition,
                        dependencies: dependencies.next().expect("one set per guard"),
                    });
                }

                for (index, formula) in route.formulas.iter().enumerate() {
                    let name = match route.target {
                        Some(next) => &self.blocks[next].parameters[index],
                        None => &self.outputs[index].name,
                    };

                    values.push(Assignment {
                        slot: route.results[index],
                        name,
                        formula,
                        dependencies: dependencies.next().expect("one set per output"),
                    });
                }

                transfers.push(Transfer {
                    from,
                    path,
                    to: route.target,
                    instructions: (route.cost != 0).then_some(route.cost),
                    assumptions: &route.assumed,
                    guards,
                    values,
                });
            }
        }

        transfers
    }
}

impl Route {
    /// Propagate a bit per argument through the DAG. A group at a time keeps
    /// working memory linear in program length, even for wide input buffers.
    fn dependencies<'a>(&self, parameters: &'a [String]) -> std::vec::IntoIter<Vec<&'a str>> {
        let guards = self.guards.iter().map(|guard| guard.slot);
        let roots: Vec<_> = guards.chain(self.results.iter().copied()).collect();
        let mut dependencies = vec![Vec::new(); roots.len()];
        let mut masks = vec![0u64; self.code.len()];

        for (group, names) in parameters.chunks(64).enumerate() {
            for (index, expression) in self.code.iter().enumerate() {
                masks[index] = match *expression {
                    Expression::Input(position) if position as usize / 64 == group => {
                        1 << (position % 64)
                    }
                    _ => expression
                        .operands()
                        .fold(0, |mask, operand| mask | masks[operand as usize]),
                };
            }

            for (&slot, inputs) in roots.iter().zip(&mut dependencies) {
                let mut mask = masks[slot as usize];

                while mask != 0 {
                    let bit = mask.trailing_zeros() as usize;
                    inputs.push(names[bit].as_str());
                    mask &= mask - 1;
                }
            }
        }

        dependencies.into_iter()
    }
}
