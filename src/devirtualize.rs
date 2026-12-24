//! Recover and check a reusable program from a prepared x86-64 region.
//!
//! The automatic strategy examines the recorded control decisions and table
//! reads. A small path space or a repeated decision can warrant a complete
//! model. Otherwise the program retains explicit guards on the lifted paths.
//! Every requested run is compared with a fresh concrete replay.

mod join;
mod listing;
mod lower;
mod program;
mod source;
mod tables;

#[cfg(test)]
mod tests;

pub use listing::{Assignment, Decision, Transfer};
pub use program::{Block, Coverage, EvalError, Expression, Guard, Program, Route, Size, Slot};

use crate::explore::in_parallel;
use crate::fixture::{Manifest, Place, Word};
use crate::formula::{self, Formula};
use crate::machine::{Policy, Why, register_input};
use crate::model::{self, ModelError};
use crate::segment::SegmentError;
use crate::term::{Node, TermId};
use crate::{Fixture, ReplayError, ReplayOptions, replay};
use std::collections::BTreeMap;
use std::ops::RangeInclusive;

/// How to obtain a program. No strategy depends on a fixture's identity.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Strategy {
    /// Select from live decisions, falling back only on analysis limitations.
    #[default]
    Auto,
    /// Require exhaustive path search at the entry and any discovered loop.
    Complete,
    /// Explore and rejoin bounded branch alternatives, retaining a coverage guard.
    Join,
    /// Lift each requested path with merged branches and bounded table reads.
    Guarded,
}

/// Bounds and extra inputs for a single recovery.
#[derive(Clone, Debug)]
pub struct Options {
    pub strategy: Strategy,
    /// Instruction, path and solver budgets. The instruction limit also
    /// applies to each independent replay and to recovered loops.
    pub limits: model::Options,
    pub policy: Policy,
    /// Maximum concurrent replays after the seed. Results and failures
    /// preserve argument order independently of worker scheduling.
    pub threads: usize,
    /// Inclusive ranges by input word name. Override the fixture's search
    /// domain without changing its bytes or suppressing runtime guards.
    pub ranges: BTreeMap<String, RangeInclusive<u64>>,
    /// Additional inputs to cover, in fixture word order.
    pub cases: Vec<Vec<u64>>,
    /// Held-out inputs to check. These never influence the recovered code.
    pub checks: Vec<Vec<u64>>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            strategy: Strategy::Auto,
            limits: model::Options {
                paths: 128,
                ..model::Options::default()
            },
            policy: formula::Options::default().policy,
            threads: formula::Options::default().threads,
            ranges: BTreeMap::new(),
            cases: Vec::new(),
            checks: Vec::new(),
        }
    }
}

/// A concrete replay on which every recovered output agreed with RAX.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Observation {
    pub inputs: Vec<u64>,
    pub outputs: Vec<u64>,
    pub instructions: u64,
}

/// Evidence accompanying an executable program. Exhaustive path search does
/// not imply termination, or independence of the initial machine state.
pub struct Recovery {
    pub program: Program,
    pub strategy: Strategy,
    pub reason: String,
    pub sample: Observation,
    pub cases: Vec<Observation>,
    pub checks: Vec<Observation>,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    #[error("invalid recovery settings: {0}")]
    Options(String),
    #[error("invalid input {index}: {message}")]
    Input { index: usize, message: String },
    #[error(transparent)]
    Analysis(#[from] ModelError),
    #[error("input {index}: {source}")]
    Replay { index: usize, source: ReplayError },
    #[error("input {index}: {source}")]
    Evaluation { index: usize, source: EvalError },
    #[error("input {index}: recovered {actual} output words, expected {expected}")]
    OutputCount {
        index: usize,
        expected: usize,
        actual: usize,
    },
    #[error("input {index}, output {name:?}: recovered {actual:#x}, RAX returned {expected:#x}")]
    Mismatch {
        index: usize,
        name: String,
        expected: u64,
        actual: u64,
    },
    #[error("a live result depends on the non-reproducible external value {0}")]
    External(String),
    #[error("missing initial memory byte at {0:#x}")]
    MissingByte(u64),
    #[error("lookup crosses the end of the address space")]
    AddressOverflow,
    #[error("no path reached the region's stop")]
    NoExit,
    #[error("joined recovery reached its decision budget of {0}")]
    DecisionLimit(usize),
}

/// Lift a fixture and check the resulting program on the seed, all additional
/// cases and all held-out checks. A failed check never yields an artifact.
pub fn devirtualize(fixture: &Fixture, options: &Options) -> Result<Recovery, Error> {
    let schema = options.validate(fixture)?;
    let (mut program, strategy, reason) = options.recover(fixture, &schema)?;
    program.inputs = schema;
    let mut prepared = fixture.clone();

    for inputs in &options.cases {
        if strategy != Strategy::Complete
            && let Err(EvalError::OutsideCoverage { .. }) = program.evaluate(inputs)
        {
            prepared.set_values(inputs);
            let formula = options.lift(&prepared)?;

            program.extend(&formula)?;
        }
    }

    let sample = program.check(fixture, 0)?;
    let mut cases = program.verify_inputs(fixture, options)?;
    let checks = cases.split_off(options.cases.len());

    Ok(Recovery {
        program,
        strategy,
        reason,
        sample,
        cases,
        checks,
    })
}

impl Options {
    fn validate(&self, fixture: &Fixture) -> Result<Vec<Word>, Error> {
        let solver = self.limits.solver;

        if self.threads == 0 {
            return Err(Error::Options("at least one worker is required".into()));
        }

        if solver.work == 0 || solver.seconds == 0 || solver.memory == 0 {
            return Err(Error::Options("solver budgets must be positive".into()));
        }

        if self.limits.paths == 0 || self.limits.path_steps == 0 || self.limits.steps == 0 {
            return Err(Error::Options(
                "instruction and path budgets must be positive".into(),
            ));
        }

        let schema = self.input_schema(&fixture.manifest)?;

        // Check before the first replay. Preparing a witness writes each
        // input to all its locations, which could conceal an invalid seed.
        for place in &fixture.manifest.input {
            if place.reg.len() > 1 {
                let width = place.size as u8 * 8;
                let registers = place.registers();

                register_input(&fixture.cpu, &place.name, &registers, width)
                    .map_err(ModelError::from)?;
            }
        }

        let mut prepared = fixture.clone();

        for (index, values) in self.cases.iter().chain(&self.checks).enumerate() {
            if let Err(message) = prepared.try_set_values(values) {
                return Err(Error::Input {
                    index: index + 1,
                    message,
                });
            }
        }

        Ok(schema)
    }

    /// Apply the requested ranges to a checked layout. Can be called before
    /// capturing a program to diagnose field errors without executing it.
    pub fn input_schema(&self, manifest: &Manifest) -> Result<Vec<Word>, Error> {
        if manifest.output.is_empty() {
            return Err(Error::Options("declare at least one output".into()));
        }

        manifest.validate_layout().map_err(Error::Options)?;
        let mut schema: Vec<_> = manifest.input.iter().flat_map(Place::words).collect();

        for (name, range) in &self.ranges {
            let Some(word) = schema.iter_mut().find(|word| &word.name == name) else {
                return Err(Error::Options(format!("no input word named {name:?}")));
            };

            if range.is_empty() || *range.end() > crate::word::mask(word.width) {
                let width = word.width;
                let message = format!("invalid {width}-bit range for {name:?}: {range:?}");

                return Err(Error::Options(message));
            }

            word.min = *range.start();
            word.max = *range.end();
        }

        Ok(schema)
    }

    fn lift(&self, fixture: &Fixture) -> Result<Formula, Error> {
        let options = formula::Options {
            steps: self.limits.steps,
            policy: self.policy,
            ..formula::Options::default()
        };

        Ok(Formula::of(fixture, &options)?)
    }

    fn recover(
        &self,
        fixture: &Fixture,
        schema: &[Word],
    ) -> Result<(Program, Strategy, String), Error> {
        match self.strategy {
            Strategy::Complete => return self.complete(fixture),
            Strategy::Join => return self.join(fixture, schema, None),
            Strategy::Guarded | Strategy::Auto => {}
        }

        let formula = self.lift(fixture)?;
        let reason = if self.strategy == Strategy::Guarded {
            "Guarded path recovery was requested.".into()
        } else if formula.assumptions.is_empty() {
            "The merged computation needs no path guards.".into()
        } else if !can_expand_tables(&formula, self.limits.paths) {
            "Kept symbolic table reads because their address ranges exceed the path budget.".into()
        } else {
            let result = self.search(fixture, &formula, schema);

            match result {
                Ok(recovery) => return Ok(recovery),
                Err(Error::Analysis(error)) if can_retain_path(&error) => {
                    format!("Kept the recorded path. Further exploration stopped because {error}.")
                }
                Err(error @ (Error::DecisionLimit(_) | Error::External(_))) => {
                    format!("Kept the recorded path because {error}.")
                }
                Err(error) => return Err(error),
            }
        };

        let mut program = Program::empty(fixture, self.limits.steps);
        program.extend(&formula)?;

        Ok((program, Strategy::Guarded, reason))
    }

    fn search(
        &self,
        fixture: &Fixture,
        formula: &Formula,
        schema: &[Word],
    ) -> Result<(Program, Strategy, String), Error> {
        let depth = self.limits.paths.ilog2() as usize;

        // A short seed path on a wide interface can be an early exit.
        // For a small interface or a regular loop, try exhaustive transitions
        // and scoped memory before joining alternatives, even with ranges.
        let small = formula.assumptions.len() <= depth && schema.len() <= depth;

        if small || periodic(formula) {
            match self.explore(fixture, formula, schema) {
                Err(Error::Analysis(error)) if can_retain_path(&error) => {}
                outcome => return outcome,
            }
        }

        self.join(fixture, schema, Some(formula))
    }

    fn join(
        &self,
        fixture: &Fixture,
        schema: &[Word],
        seed: Option<&Formula>,
    ) -> Result<(Program, Strategy, String), Error> {
        let (program, reason) = join::recover(fixture, schema, self, seed)?;

        Ok((program, Strategy::Join, reason))
    }

    fn explore(
        &self,
        fixture: &Fixture,
        formula: &Formula,
        schema: &[Word],
    ) -> Result<(Program, Strategy, String), Error> {
        let failure = match self.complete(fixture) {
            Err(Error::Analysis(error)) if can_retain_path(&error) => error,
            result => return result,
        };

        let Some(window) = address_window(fixture, formula)? else {
            return Err(failure.into());
        };

        let model = model::recover_in(fixture, &self.limits, Some(window))?;
        let mut program = Program::from_model(fixture, &model, self.limits.steps)?;
        let word = &schema[window.input.0 as usize];
        let reason = format!(
            "Explored every transition for {} in {:#x}..={:#x} on a private data page.",
            word.name, window.first, window.last
        );

        if word.min >= window.first && word.max <= window.last {
            program.coverage = Coverage::DeclaredRanges;
        }

        Ok((program, Strategy::Guarded, reason))
    }

    fn complete(&self, fixture: &Fixture) -> Result<(Program, Strategy, String), Error> {
        let model = model::recover_in(fixture, &self.limits, None)?;
        let mut program = Program::from_model(fixture, &model, self.limits.steps)?;
        program.coverage = Coverage::AllWords;
        let reason = if model.head.is_some() {
            "Exhaustive entry and loop transitions under the recorded machine assumptions."
        } else {
            "Exhaustive entry paths under the recorded machine assumptions."
        };

        Ok((program, Strategy::Complete, reason.into()))
    }
}

/// Estimate the cost of specializing symbolic reads. A tiny dispatch table
/// can be cheaper to explore than to keep as a guard. This estimate guides
/// strategy selection only. Search still has to check every transition.
fn can_expand_tables(formula: &Formula, paths: usize) -> bool {
    let mut remaining = paths as u64;

    if formula.counts.lookups == 0 {
        return true;
    }

    if formula.counts.lookups > remaining {
        return false;
    }

    let graph = &formula.graph;

    for index in 0..graph.len() {
        let term = TermId::from_index(index);

        if let Node::Load { addr, .. } = graph.node(term) {
            let (first, last) = graph.bounds(addr);

            if last - first >= remaining {
                return false;
            }

            remaining /= last - first + 1;
        }
    }

    true
}

fn address_window(fixture: &Fixture, formula: &Formula) -> Result<Option<model::Window>, Error> {
    let inputs = fixture.values();

    for assumption in &formula.assumptions {
        let address = assumption.about;

        if !matches!(address.why, Why::LoadAddress | Why::StoreAddress) {
            continue;
        }

        if let Node::Leaf { leaf, w: 64 } = formula.graph.node(address.term)
            && inputs.get(leaf.0 as usize) == Some(&address.value)
        {
            return Ok(model::Window::candidate(fixture, leaf, address)?);
        }
    }

    Ok(None)
}

/// A periodic trace suggests trying a loop cut. It proves no coverage.
fn periodic(formula: &Formula) -> bool {
    let decisions = &formula.assumptions;
    let periodic = decisions
        .windows(3)
        .filter(|window| {
            let first = window[0].about;
            let middle = window[1].about;
            let last = window[2].about;

            first.pc == middle.pc
                && middle.pc == last.pc
                && middle.step > first.step
                && middle.step - first.step == last.step - middle.step
        })
        .count();

    periodic * 2 >= decisions.len()
}

fn can_retain_path(error: &ModelError) -> bool {
    match error {
        ModelError::Paths(_)
        | ModelError::Unknown(_)
        | ModelError::Alias(_)
        | ModelError::Table(_)
        | ModelError::Undefined { .. }
        | ModelError::Segment(SegmentError::NoEnd(_)) => true,
        ModelError::Segment(SegmentError::Failure(failure)) => failure.what.is_about_the_program(),
        _ => false,
    }
}

impl Program {
    fn verify_inputs(
        &self,
        fixture: &Fixture,
        options: &Options,
    ) -> Result<Vec<Observation>, Error> {
        let inputs: Vec<_> = options
            .cases
            .iter()
            .chain(&options.checks)
            .enumerate()
            .collect();
        let parallelism = std::thread::available_parallelism().map_or(1, usize::from);
        let workers = options.threads.min(parallelism);
        let observations = in_parallel(workers, &inputs, |&(position, words)| {
            let mut prepared = fixture.clone();
            prepared.set_values(words);

            self.check(&prepared, position + 1)
        });

        observations.into_iter().collect()
    }

    fn check(&self, fixture: &Fixture, index: usize) -> Result<Observation, Error> {
        let inputs = fixture.values();
        let outputs = self
            .evaluate(&inputs)
            .map_err(|source| Error::Evaluation { index, source })?;

        if outputs.len() != self.outputs.len() {
            return Err(Error::OutputCount {
                index,
                expected: self.outputs.len(),
                actual: outputs.len(),
            });
        }

        let options = ReplayOptions {
            limit: self.limit,
            ..ReplayOptions::default()
        };
        let observed =
            replay(fixture, &options).map_err(|source| Error::Replay { index, source })?;

        for (word, &actual) in self.outputs.iter().zip(&outputs) {
            let expected = observed.words[&word.name];

            if actual != expected {
                return Err(Error::Mismatch {
                    index,
                    name: word.name.clone(),
                    actual,
                    expected,
                });
            }
        }

        Ok(Observation {
            inputs,
            outputs,
            instructions: observed.instructions,
        })
    }
}
