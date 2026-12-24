//! A complete checked replay without managing an executor or a term graph.

use crate::exec::ExecError;
use crate::fixture::Fixture;
use crate::lockstep::{Failure, Lockstep};
use crate::machine::{InputError, Machine};
use crate::mem::Denied;
use crate::micro::Micro;
use crate::show;
use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

/// Settings for one run. The defaults use concrete inputs, up to 100 million
/// instructions, and count path conditions without printing their expressions.
#[derive(Clone, Debug)]
pub struct ReplayOptions {
    pub limit: u64,
    /// Names of input places to track symbolically, in variable order.
    pub unknown: Vec<String>,
    /// Maximum number of path conditions to include as text.
    pub conditions: usize,
}

impl Default for ReplayOptions {
    fn default() -> Self {
        Self {
            limit: 100_000_000,
            unknown: Vec::new(),
            conditions: 0,
        }
    }
}

/// A successful run, including the final memory comparison and term audit.
#[derive(Clone, Debug, serde::Serialize)]
pub struct ReplayReport {
    pub fixture: String,
    pub instructions: u64,
    pub distinct_instructions: usize,
    /// Recorded bytes of each output place, in guest memory order.
    pub outputs: BTreeMap<String, Vec<u8>>,
    /// Each output word as a little-endian integer, keyed by its fixture name.
    pub words: BTreeMap<String, u64>,
    /// Expressions for nonconstant output words, valid on the recorded path.
    pub formulas: BTreeMap<String, Vec<String>>,
    pub path_conditions: BTreeMap<String, u64>,
    pub first_conditions: Vec<String>,
    pub terms: usize,
    pub terms_compared_with_numbers: usize,
    /// Time spent running the instructions, excluding setup and final checks.
    pub seconds: f64,
}

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum ReplayError {
    #[error("no input {name:?}, available inputs: {available}")]
    UnknownInput { name: String, available: String },
    #[error("input {0:?} was marked unknown twice")]
    DuplicateInput(String),
    #[error("no end after {limit} instructions (at {pc:#x}, stop {stop:#x})")]
    Limit { limit: u64, pc: u64, stop: u64 },
    #[error(transparent)]
    Setup(#[from] ExecError),
    #[error(transparent)]
    Input(#[from] InputError),
    #[error(transparent)]
    Execution(#[from] Failure),
    #[error(transparent)]
    Output(#[from] Denied),
    #[error("term audit failed: {0}")]
    Audit(String),
}

/// Run to the fixture's exclusive stop address. Compare the translation with
/// RAX at every step. An error never returns a partial report. The fixture
/// stays reusable for other runs.
pub fn replay(fixture: &Fixture, options: &ReplayOptions) -> Result<ReplayReport, ReplayError> {
    watch(fixture, options, |_, _| {})
}

/// Keep observers behind the same execution, final memory comparison and
/// audit as an ordinary replay. Callers discard their records on error.
pub(crate) fn watch(
    fixture: &Fixture,
    options: &ReplayOptions,
    observer: impl FnMut(&Micro, &Machine),
) -> Result<ReplayReport, ReplayError> {
    let mut seen = BTreeSet::new();
    let mut inputs = Vec::new();
    for name in &options.unknown {
        if !seen.insert(name) {
            return Err(ReplayError::DuplicateInput(name.clone()));
        }
        let place = fixture
            .input(name)
            .ok_or_else(|| ReplayError::UnknownInput {
                name: name.clone(),
                available: fixture.input_names(),
            })?;
        inputs.push(place);
    }
    let mut lockstep = Lockstep::of(fixture)?;
    for place in inputs {
        place.symbolize(&mut lockstep.machine)?;
    }
    let stop = fixture.manifest.stop;
    let begun = Instant::now();
    if !lockstep.run_and_watch(stop, options.limit, observer)? {
        return Err(ReplayError::Limit {
            limit: options.limit,
            pc: lockstep.machine.cpu.pc,
            stop,
        });
    }
    let seconds = begun.elapsed().as_secs_f64();
    lockstep.compare_memory()?;
    let machine = &mut lockstep.machine;
    let compared = machine.audit().map_err(ReplayError::Audit)?;
    let mut outputs = BTreeMap::new();
    let mut words = BTreeMap::new();
    let mut formulas = BTreeMap::new();
    for place in &fixture.manifest.output {
        let bytes = place.read(machine)?;
        let mut rest = bytes.as_slice();
        for (word, term) in place.words().into_iter().zip(place.terms(machine)?) {
            let n = usize::from(word.width / 8);
            let mut value = [0; 8];
            value[..n].copy_from_slice(&rest[..n]);
            rest = &rest[n..];
            if machine.graph.as_const(term).is_none() {
                formulas.insert(word.name.clone(), show::lines(&machine.graph, term));
            }
            words.insert(word.name, u64::from_le_bytes(value));
        }
        outputs.insert(place.name.clone(), bytes);
    }
    let mut path_conditions = BTreeMap::new();
    let mut first_conditions = Vec::new();
    for c in machine.constraints() {
        *path_conditions.entry(format!("{:?}", c.why)).or_default() += 1;
        if first_conditions.len() < options.conditions {
            let text = show::equation(&machine.graph, c.term, c.value);
            first_conditions.push(format!("{} {:#x}: {text}", c.step, c.pc));
        }
    }
    Ok(ReplayReport {
        fixture: fixture.manifest.name.clone(),
        instructions: machine.step,
        distinct_instructions: lockstep.code.translations().len(),
        outputs,
        words,
        formulas,
        path_conditions,
        first_conditions,
        terms: machine.graph.len(),
        terms_compared_with_numbers: compared,
        seconds,
    })
}
