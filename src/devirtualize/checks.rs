//! Replay and compare only after recovery has finished. The order of
//! observations and the first reported error are independent of scheduling.

use super::{Error, Observation, Options, Program, Recovery};
use crate::explore::in_parallel;
use crate::machine::Machine;
use crate::micro::Micro;
use crate::{Fixture, ReplayOptions, replay};
use std::collections::{BTreeMap, BTreeSet};

/// What changed in held-out replays that varied only one input word.
/// No observed change does not establish independence.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Effect<'a> {
    /// Input word that differed from the seed.
    pub input: &'a str,
    /// Number of checks that changed only this word.
    pub checks: usize,
    /// Outputs that differed from the seed in at least one such check.
    pub outputs: Vec<&'a str>,
}

impl Recovery {
    /// Group single-input checks by word, in declaration order. Cases,
    /// unchanged checks and checks varying multiple words do not contribute.
    pub fn effects(&self) -> Vec<Effect<'_>> {
        let mut groups = BTreeMap::<usize, (usize, BTreeSet<usize>)>::new();

        for check in &self.checks {
            let Some(input) = single_change(&self.sample.inputs, &check.inputs) else {
                continue;
            };

            let (count, outputs) = groups.entry(input).or_default();
            *count += 1;

            let pairs = self.sample.outputs.iter().zip(&check.outputs);

            for (index, (initial, observed)) in pairs.enumerate() {
                if observed != initial {
                    outputs.insert(index);
                }
            }
        }

        let mut effects = Vec::with_capacity(groups.len());

        for (input, (checks, changed)) in groups {
            let outputs = changed
                .into_iter()
                .map(|index| self.program.outputs[index].name.as_str())
                .collect();

            effects.push(Effect {
                input: &self.program.inputs[input].name,
                checks,
                outputs,
            });
        }

        effects
    }
}

fn single_change(before: &[u64], after: &[u64]) -> Option<usize> {
    let mut changes = before
        .iter()
        .zip(after)
        .enumerate()
        .filter(|(_, (left, right))| left != right);
    let (index, _) = changes.next()?;

    changes.next().is_none().then_some(index)
}

#[derive(Clone, Copy)]
enum Input<'a> {
    Values(&'a [u64]),
    Flip { word: usize, bit: u8 },
}

impl Program {
    pub(super) fn verify_inputs(
        &self,
        fixture: &Fixture,
        options: &Options,
    ) -> Result<Vec<Observation>, Error> {
        let mut inputs = Vec::new();

        for values in options.cases.iter().chain(&options.checks) {
            inputs.push(Input::Values(values));
        }

        for name in &options.check_bits {
            let word = self
                .inputs
                .iter()
                .position(|input| &input.name == name)
                .expect("validated bit check");

            for bit in 0..self.inputs[word].width {
                inputs.push(Input::Flip { word, bit });
            }
        }

        let jobs: Vec<_> = inputs.into_iter().enumerate().collect();
        let parallelism = std::thread::available_parallelism().map_or(1, usize::from);
        let workers = options.threads.min(parallelism);
        let observations = in_parallel(workers, &jobs, |&(position, input)| {
            self.verify_input(fixture, position + 1, input)
        });

        observations.into_iter().collect()
    }

    fn verify_input(
        &self,
        fixture: &Fixture,
        index: usize,
        input: Input<'_>,
    ) -> Result<Observation, Error> {
        let mut prepared = fixture.clone();

        match input {
            Input::Values(values) => {
                prepared.set_values(values);

                self.check(&prepared, index)
            }
            Input::Flip { word, bit } => {
                let mut values = fixture.values();
                values[word] ^= 1u64 << bit;
                prepared.set_values(&values);

                self.check(&prepared, index)
                    .map_err(|source| Error::BitCheck {
                        word: self.inputs[word].name.clone(),
                        bit,
                        source: Box::new(source),
                    })
            }
        }
    }

    pub(super) fn check(&self, fixture: &Fixture, index: usize) -> Result<Observation, Error> {
        self.check_with(fixture, index, |_, _| {})
    }

    pub(super) fn check_with(
        &self,
        fixture: &Fixture,
        index: usize,
        observer: impl FnMut(&Micro, &Machine),
    ) -> Result<Observation, Error> {
        let inputs = fixture.values();
        let outputs = self
            .evaluate(&inputs)
            .map_err(|source| Error::Evaluation { index, source })?;

        self.check_count(index, &outputs)?;

        let options = ReplayOptions {
            limit: self.limit,
            ..ReplayOptions::default()
        };
        let observed = replay::watch(fixture, &options, observer)
            .map_err(|source| Error::Replay { index, source })?;
        let expected = self.outputs.iter().map(|word| observed.words[&word.name]);
        self.compare(index, &outputs, expected)?;

        Ok(Observation {
            inputs,
            outputs,
            instructions: observed.instructions,
        })
    }

    pub(super) fn check_count(&self, index: usize, outputs: &[u64]) -> Result<(), Error> {
        if outputs.len() != self.outputs.len() {
            return Err(Error::OutputCount {
                index,
                expected: self.outputs.len(),
                actual: outputs.len(),
            });
        }

        Ok(())
    }

    pub(super) fn compare(
        &self,
        index: usize,
        outputs: &[u64],
        expected: impl Iterator<Item = u64>,
    ) -> Result<(), Error> {
        for ((word, &actual), expected) in self.outputs.iter().zip(outputs).zip(expected) {
            if actual != expected {
                return Err(Error::Mismatch {
                    index,
                    name: word.name.clone(),
                    actual,
                    expected,
                });
            }
        }

        Ok(())
    }
}
