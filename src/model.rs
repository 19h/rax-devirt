//! What a program computes, for every input: recovery of a program with at
//! most one loop.
//!
//! [`recover`] cuts the program at the head of its loop. The state there is a
//! *frame*, the numbers that are the same in every round, and a few places
//! that change, which become variables. What is left are paths without a loop:
//! from the start and from the head, each to the head or to the end. For
//! every path there is
//!
//! - the condition under which it is taken,
//! - the values it leaves behind, as terms over where it started.
//!
//! Why this describes every run and not only the ones that were made:
//!
//! - A path that ends at the head leaves the numbers of the frame in all
//!   places that are not variables. So it can be continued by any path from
//!   the head. This is checked. A place that depends on a variable there
//!   becomes one, and so does a place that holds another number if there is no
//!   end otherwise.
//! - z3 shows that there are no values for which none of the paths is taken.
//!   Until then it finds such values, and they are run to get another path.
//!
//! It is a statement about the code as translated by [`crate::lift`], with the
//! memory, registers and stubs of the fixture. It says nothing about how often
//! the loop is taken, so a run that never ends is described as well.

mod window;

pub(crate) use window::Window;

use crate::fixture::{Fixture, Word};
use crate::lockstep::{Failure, Lockstep};
use crate::loops::repetition;
use crate::machine::{InputError, Machine};
use crate::mem::Denied;
use crate::micro::External;
use crate::segment::{Condition, Loc, Segment, SegmentError, State};
use crate::smt::{self, Answer, Limits};
use crate::term::{Graph, LeafId, LeafKind, NoRom, TermId};
use crate::word::BinOp;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::Arc;

/// How much a recovery may use up.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Instructions of the sample, which goes through the whole program.
    pub steps: u64,
    /// Instructions of one path. If the sample does not show the loop, a path
    /// goes round it until this limit ends the recovery.
    pub path_steps: u64,
    /// Paths from the start, and paths from the head.
    pub paths: usize,
    pub solver: Limits,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            steps: 100_000_000,
            path_steps: 1_000_000,
            paths: 64,
            solver: Limits::default(),
        }
    }
}

/// Where a path starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Origin {
    /// At the first instruction of the region. The variables are its inputs.
    Start,
    /// At the head of the loop. The variables are the state there.
    Head,
}

/// Where a path ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum To {
    Head,
    /// At the end of the region.
    Stop,
}

/// A stretch without a loop.
#[derive(Clone, Debug)]
pub struct Path {
    pub to: To,
    /// Number of instructions, the same whenever this path is taken.
    pub steps: u64,
    /// The path is taken if all of these are 1.
    pub conditions: Vec<Condition>,
    /// All of them as one term.
    pub taken: TermId,
    /// The state at the head, or the outputs.
    pub values: Vec<TermId>,
}

/// A variable of a [`Model`].
#[derive(Clone, Debug)]
pub struct Var {
    pub name: String,
    pub term: TermId,
}

/// A recovered program.
pub struct Model {
    pub graph: Graph,
    pub inputs: Vec<Var>,
    /// The places at the head that matter for the outputs or for the path.
    pub state: Vec<Var>,
    /// Name and width of every output.
    pub outputs: Vec<(String, u8)>,
    pub from_start: Vec<Path>,
    /// Empty if the program has no loop.
    pub from_head: Vec<Path>,
    /// What CPUID has to return for this to be right.
    pub assumed: BTreeMap<String, u64>,
    /// Address of the head.
    pub head: Option<u64>,
    /// All places in which rounds differ. Most hold what is left of a round.
    pub all_places: Vec<Loc>,
    program: Program,
    /// Position in `all_places` of each variable of the state.
    relevant: Vec<usize>,
}

#[derive(Debug, thiserror::Error)]
pub enum ModelError {
    #[error(transparent)]
    Segment(#[from] SegmentError),
    #[error(transparent)]
    Input(#[from] InputError),
    #[error("an output cannot be read: {0}")]
    Output(#[from] Denied),
    #[error("more than {0} paths")]
    Paths(usize),
    #[error("z3 cannot say whether these are all paths: {0}")]
    Unknown(String),
    /// The architecture leaves the value undefined, or it comes from outside.
    #[error("the {what} depends on {on}, which is not an input")]
    Undefined { what: String, on: String },
    #[error("the {0} depends on the contents of a table")]
    Table(String),
    #[error("an access can alias the moving cell on page {0:#x}")]
    Alias(u64),
    /// A run did not go where the conditions of another one say.
    #[error("the conditions of a path are wrong: {0}")]
    Path(String),
}

impl From<Failure> for ModelError {
    fn from(e: Failure) -> ModelError {
        ModelError::Segment(e.into())
    }
}

/// The program and, if it has a loop, where it is cut.
#[derive(Clone)]
struct Program {
    fixture: Fixture,
    head: Option<Head>,
    path_steps: u64,
    window: Option<Window>,
}

#[derive(Clone)]
struct Head {
    frame: State,
    vars: BTreeSet<Loc>,
    /// Paths end whenever they are at this address. Otherwise they end only if
    /// the state is the frame as well: a virtual machine comes to the head of
    /// its loop, which is one of its handlers, several times in a round.
    every_visit: bool,
}

/// A run that ended where a path ends.
struct Run {
    segment: Segment,
    to: To,
}

/// Describe what the region of a fixture does for every value of its inputs.
///
/// The sample must expose a repeated loop body unless the program has
/// few enough paths to describe without a loop cut. Use [`crate::devirtualize()`]
/// to allow the search to propose a cut from a second witness.
pub fn recover(fixture: &Fixture, options: &Options) -> Result<Model, ModelError> {
    let program = Program::record(fixture, options, None)?;

    program.search(options, &mut None)
}

/// The one-command workflow can try an alternate loop witness and optionally
/// scope the entry to a private page. Its guards check the exact domain used
/// during exploration. Every candidate passes the same frame and coverage tests.
pub(crate) fn recover_in(
    fixture: &Fixture,
    options: &Options,
    window: Option<Window>,
) -> Result<Model, ModelError> {
    let mut program = Program::record(fixture, options, window)?;
    let mut alternate = None;

    let failure = match program.clone().search(options, &mut alternate) {
        Ok(model) => return Ok(model),
        Err(error @ ModelError::Segment(SegmentError::NoEnd(_))) => error,
        Err(error) => return Err(error),
    };

    let Some(inputs) = alternate else {
        return Err(failure);
    };

    // The alternate trace proposes a cut only. Start the new search with
    // the original fixture, including its initial memory and input values.
    let mut probe = program.clone();
    probe.fixture.set_values(&inputs);
    let limit = options.steps.min(options.path_steps);
    let Some(head) = probe.find_head(limit, true)? else {
        return Err(failure);
    };
    program.head = Some(head);

    program.search(options, &mut None)
}

impl Program {
    fn record(
        fixture: &Fixture,
        options: &Options,
        window: Option<Window>,
    ) -> Result<Self, ModelError> {
        let mut program = Self {
            fixture: fixture.clone(),
            head: None,
            path_steps: options.path_steps,
            window,
        };
        program.head = program.find_head(options.steps, false)?;

        Ok(program)
    }

    fn search(
        mut self,
        options: &Options,
        alternate: &mut Option<Vec<u64>>,
    ) -> Result<Model, ModelError> {
        if let (Some(window), Some(head)) = (self.window, &mut self.head) {
            head.vars.extend(window.words());
        }

        let mut again = self.clone();
        let error = match self.all_paths(options, alternate) {
            Ok((starts, heads)) => return self.model(starts, heads),
            Err(error) => error,
        };
        let endless = matches!(
            error,
            ModelError::Segment(SegmentError::NoEnd(_)) | ModelError::Paths(_)
        );

        // A path may have met the head with another number in a place that
        // never changed in the sample. Let widening discover those variables.
        if let (true, Some(head)) = (endless, &mut again.head) {
            head.every_visit = true;

            match again.all_paths(options, alternate) {
                Ok((starts, heads)) => return again.model(starts, heads),
                Err(ModelError::Segment(SegmentError::NoEnd(_)) | ModelError::Paths(_)) => {}
                Err(error) => return Err(error),
            }
        }

        Err(error)
    }

    /// The paths from the start and from the head. Make variables of places
    /// until every path to the head leads to the frame.
    fn all_paths(
        &mut self,
        options: &Options,
        alternate: &mut Option<Vec<u64>>,
    ) -> Result<(Vec<Run>, Vec<Run>), ModelError> {
        loop {
            let starts = self.explore(Origin::Start, options, alternate)?;
            let heads = if self.head.is_some() {
                self.explore(Origin::Head, options, &mut None)?
            } else {
                Vec::new()
            };

            if !self.widen(starts.iter().chain(&heads)) {
                return Ok((starts, heads));
            }
        }
    }

    fn stop(&self) -> u64 {
        self.fixture.manifest.stop
    }

    /// Run the sample once to see where it repeats itself and which places
    /// differ between the rounds.
    fn find_head(&self, limit: u64, prefix: bool) -> Result<Option<Head>, ModelError> {
        let stop = self.stop();
        let mut ids: HashMap<u64, u32> = HashMap::new();
        let mut trace: Vec<u32> = Vec::new();

        self.run_numbers(limit, |m| {
            if m.cpu.pc == stop || (prefix && m.step == limit) {
                return true;
            }

            let next = ids.len() as u32;
            trace.push(*ids.entry(m.cpu.pc).or_insert(next));

            false
        })?;

        let Some(found) = repetition(&trace) else {
            return Ok(None);
        };

        drop(trace);

        // The first rounds and the last one.
        let start = found.start as u64;
        let mut at: Vec<u64> = (0..found.rounds().min(4) as u64)
            .map(|k| start + k * found.period as u64)
            .collect();
        at.push(found.last_round() as u64);
        let mut frame = None;
        let mut vars = BTreeSet::new();
        let last = found.last_round() as u64;

        self.run_numbers(limit, |m| {
            if at.contains(&m.step) {
                let frame = frame.get_or_insert_with(|| State::of(m));
                vars.extend(frame.differences(m, &BTreeSet::new(), false));
            }

            m.step == last
        })?;

        let frame = frame.expect("the first round is part of the run");

        Ok(Some(Head {
            frame,
            vars,
            every_visit: false,
        }))
    }

    fn run_numbers(
        &self,
        limit: u64,
        done: impl FnMut(&mut Machine) -> bool,
    ) -> Result<(), ModelError> {
        let mut run = Lockstep::of(&self.fixture).map_err(SegmentError::from)?;
        if run.run_with(limit, done)? {
            Ok(())
        } else {
            Err(SegmentError::NoEnd(limit).into())
        }
    }

    /// Name and width of every variable.
    fn vars(&self, from: Origin) -> Vec<(String, u8)> {
        match from {
            Origin::Start => named(self.fixture.input_words()),
            Origin::Head => {
                let vars = self.head.iter().flat_map(|h| &h.vars);
                vars.map(|l| (l.to_string(), l.width())).collect()
            }
        }
    }

    /// Values of the variables in the sample. For the head those of the first
    /// round.
    fn values(&self, from: Origin) -> Vec<u64> {
        match from {
            Origin::Start => self.fixture.values(),
            Origin::Head => {
                let head = self.head.as_ref().expect("there is a loop");
                head.vars.iter().map(|&l| head.frame.value(l)).collect()
            }
        }
    }

    /// Both sides at the start of a path. The variables have these values, and
    /// are the first ones of the graph.
    fn start(&self, from: Origin, values: &[u64]) -> Result<Lockstep, ModelError> {
        if from == Origin::Head {
            let head = self.head.as_ref().expect("there is a loop");
            let mut state = head.frame.clone();
            for (&loc, &value) in head.vars.iter().zip(values) {
                state.set(loc, value);
            }
            return Ok(state.start(&head.vars).map_err(SegmentError::from)?);
        }
        begin(&self.fixture, values)
    }

    /// True if a machine is at the head of the loop and a path ends there.
    fn at_head(&self, machine: &Machine) -> bool {
        self.head.as_ref().is_some_and(|h| {
            h.frame.cpu.pc == machine.cpu.pc
                && (h.every_visit || h.frame.differences(machine, &h.vars, true).is_empty())
        })
    }

    /// Run from the start or from the head to where a path ends. If the number
    /// of instructions is given, it has to end after so many.
    fn run(&self, from: Origin, values: &[u64], steps: Option<u64>) -> Result<Run, ModelError> {
        let mut lockstep = self.start(from, values)?;
        let mut watch = self
            .window
            .map(|window| window.watch(&mut lockstep.machine, from));
        let stop = self.stop();
        let mut segment = Segment::run(lockstep, self.path_steps, |m| {
            if let Some(watch) = &mut watch {
                watch.observe(m);
            }

            let begun = from == Origin::Start || m.step > 0;

            m.cpu.pc == stop && begun
                || match steps {
                    None => begun && self.at_head(m),
                    Some(steps) => m.step == steps,
                }
        })?;

        if let Some(watch) = watch {
            watch.finish(&mut segment)?;
        }

        let machine = &segment.machine;

        if machine.cpu.pc != stop && !self.at_head(machine) {
            let (pc, step) = (machine.cpu.pc, machine.step);
            let what = format!("after {step} instructions RAX is at {pc:#x}, not at the head");

            return Err(ModelError::Path(what));
        }

        let to = if segment.machine.cpu.pc == stop {
            To::Stop
        } else {
            To::Head
        };

        Ok(Run { segment, to })
    }

    /// Explore the sample first, saving a witness for an overlong entry path.
    fn explore(
        &self,
        from: Origin,
        options: &Options,
        alternate: &mut Option<Vec<u64>>,
    ) -> Result<Vec<Run>, ModelError> {
        let sample = self.values(from);
        let vars = self.vars(from);
        let mut graph = Graph::new(Arc::new(NoRom));
        let leaves: Vec<TermId> = vars.iter().map(|(n, w)| graph.input(n, *w)).collect();
        let mut others: Vec<TermId> = Vec::new();

        if let (Origin::Start, Some(window)) = (from, self.window) {
            others.push(window.guard(&mut graph));
        }

        let mut runs = Vec::new();
        let mut next = Some(sample.clone());

        while let Some(values) = next {
            if runs.len() == options.paths {
                return Err(ModelError::Paths(options.paths));
            }

            let run = match self.run(from, &values, None) {
                Err(error @ ModelError::Segment(SegmentError::NoEnd(_)))
                    if from == Origin::Start && values != sample =>
                {
                    *alternate = Some(values);

                    return Err(error);
                }
                result => result?,
            };

            let conditions: Vec<_> = run
                .segment
                .conditions
                .iter()
                .map(|condition| condition.term)
                .collect();
            let mut assumed = BTreeMap::new();
            let at = |i: usize| format!("path at {:#x}", run.segment.conditions[i].pc);
            let conditions = import(
                &mut graph,
                &run.segment,
                &conditions,
                &leaves,
                &mut assumed,
                at,
            )?;
            let taken = all(&mut graph, &conditions);
            debug_assert_eq!(graph.eval(&[taken], &values), Ok(vec![1]));
            others.push(graph.un(crate::word::UnOp::Not, taken));
            runs.push(run);

            next = match smt::solve(&graph, &others, &options.solver) {
                Answer::Unsat => None,
                Answer::Unknown(why) => return Err(ModelError::Unknown(why)),
                Answer::Sat(mut found) => {
                    // What does not matter stays as it was.
                    let matters = graph.support(others.iter().copied());

                    for (i, value) in found.iter_mut().enumerate() {
                        if matters.binary_search(&LeafId(i as u32)).is_err() {
                            *value = sample[i];
                        }
                    }

                    Some(found)
                }
            };
        }

        Ok(runs)
    }

    /// Make every place a variable that depends on one after a path to the
    /// head, or that holds another number than the frame. Returns true if
    /// there was one.
    fn widen<'a>(&mut self, runs: impl Iterator<Item = &'a Run>) -> bool {
        let Some(head) = &mut self.head else {
            return false;
        };
        let before = head.vars.len();
        for run in runs.filter(|r| r.to == To::Head) {
            head.vars.extend(run.segment.after.keys());
            let machine = &run.segment.machine;
            let others = head.frame.differences(machine, &head.vars, false);
            head.vars.extend(others);
        }
        head.vars.len() > before
    }

    /// Put the paths into one graph, without the variables that do not matter.
    fn model(self, mut starts: Vec<Run>, mut heads: Vec<Run>) -> Result<Model, ModelError> {
        let places: Vec<Loc> = self.head.iter().flat_map(|h| &h.vars).copied().collect();
        let relevant = self.relevant(&mut heads, &places)?;
        let mut graph = Graph::new(Arc::new(NoRom));
        let mut var = |(name, w): (String, u8)| Var {
            term: graph.input(name.as_str(), w),
            name,
        };
        let inputs: Vec<Var> = self.vars(Origin::Start).into_iter().map(&mut var).collect();
        let state: Vec<Var> = relevant
            .iter()
            .map(|&i| var((places[i].to_string(), places[i].width())))
            .collect();

        // One leaf for each variable of a run. Those that do not matter are
        // not needed, so any will do.
        let start_leaves: Vec<TermId> = inputs.iter().map(|v| v.term).collect();
        let mut head_leaves: Vec<Option<TermId>> = vec![None; places.len()];
        for (&i, v) in relevant.iter().zip(&state) {
            head_leaves[i] = Some(v.term);
        }
        let mut assumed = BTreeMap::new();
        let mut paths = |runs: &mut [Run], leaves: &[Option<TermId>]| {
            let places = (&relevant[..], &places[..]);
            let mut one = |run: &mut Run| self.path(&mut graph, run, leaves, places, &mut assumed);
            runs.iter_mut().map(&mut one).collect::<Result<Vec<_>, _>>()
        };
        let some: Vec<Option<TermId>> = start_leaves.into_iter().map(Some).collect();
        let from_start = paths(&mut starts, &some)?;
        let from_head = paths(&mut heads, &head_leaves)?;

        Ok(Model {
            graph,
            inputs,
            state,
            outputs: self.outputs(),
            from_start,
            from_head,
            assumed,
            head: self.head.as_ref().map(|h| h.frame.cpu.pc),
            all_places: places,
            relevant,
            program: self,
        })
    }

    fn outputs(&self) -> Vec<(String, u8)> {
        named(self.fixture.output_words())
    }

    /// Terms of the outputs at the end of a run.
    fn results(&self, run: &mut Run) -> Result<Vec<TermId>, ModelError> {
        Ok(self.fixture.results(&mut run.segment.machine)?)
    }

    /// Positions of the places at the head that the outputs or the path of a
    /// round depend on, now or in a later round.
    fn relevant(&self, heads: &mut [Run], places: &[Loc]) -> Result<Vec<usize>, ModelError> {
        let mut found: BTreeSet<usize> = BTreeSet::new();
        let mut todo: Vec<usize> = Vec::new();
        let mut add = |todo: &mut Vec<usize>, leaves: Vec<LeafId>| {
            // Other variables are refused when the terms are put together.
            for i in leaves.iter().map(|l| l.0 as usize) {
                if i < places.len() && found.insert(i) {
                    todo.push(i);
                }
            }
        };
        for run in heads.iter_mut() {
            let mut roots: Vec<TermId> = run.segment.conditions.iter().map(|c| c.term).collect();
            if run.to == To::Stop {
                roots.extend(self.results(run)?);
            }
            add(&mut todo, run.segment.machine.graph.support(roots));
        }
        while let Some(i) = todo.pop() {
            for run in heads.iter_mut().filter(|r| r.to == To::Head) {
                let term = run.segment.result(places[i]);
                add(&mut todo, run.segment.machine.graph.support([term]));
            }
        }
        Ok(found.into_iter().collect())
    }

    fn path(
        &self,
        graph: &mut Graph,
        run: &mut Run,
        leaves: &[Option<TermId>],
        (relevant, places): (&[usize], &[Loc]),
        assumed: &mut BTreeMap<String, u64>,
    ) -> Result<Path, ModelError> {
        let values = match run.to {
            To::Stop => self.results(run)?,
            To::Head => {
                let values = relevant.iter().map(|&i| run.segment.result(places[i]));
                values.collect()
            }
        };
        let n = run.segment.conditions.len();
        let mut roots: Vec<TermId> = run.segment.conditions.iter().map(|c| c.term).collect();
        roots.extend(values);
        // Every variable that a root depends on was found to be relevant.
        let spare = graph.constant(1, 0);
        let leaves: Vec<TermId> = leaves.iter().map(|l| l.unwrap_or(spare)).collect();
        let names: Vec<String> = match run.to {
            To::Stop => self.outputs().into_iter().map(|(n, _)| n).collect(),
            To::Head => relevant.iter().map(|&i| places[i].to_string()).collect(),
        };
        let what = |i: usize| match i.checked_sub(n) {
            None => format!("path at {:#x}", run.segment.conditions[i].pc),
            Some(i) => format!("value of {}", names[i]),
        };
        let mut terms = import(graph, &run.segment, &roots, &leaves, assumed, what)?;
        let values = terms.split_off(n);
        let mut conditions = run.segment.conditions.clone();
        for (c, &term) in conditions.iter_mut().zip(&terms) {
            c.term = term;
        }
        Ok(Path {
            to: run.to,
            steps: run.segment.machine.step,
            conditions,
            taken: all(graph, &terms),
            values,
        })
    }
}

fn named(words: Vec<Word>) -> Vec<(String, u8)> {
    words.into_iter().map(|w| (w.name, w.width)).collect()
}

/// Both sides at the start of a region whose inputs are variables with these
/// values. They are the first ones of the graph.
pub(crate) fn begin(fixture: &Fixture, values: &[u64]) -> Result<Lockstep, ModelError> {
    let mut fixture = fixture.clone();
    fixture.set_values(values);
    let mut lockstep = Lockstep::of(&fixture).map_err(SegmentError::from)?;
    fixture.symbolize(&mut lockstep.machine)?;
    Ok(lockstep)
}

/// Terms of a run in another graph, where `leaves` stand for the variables it
/// started with. `what` names a root for the case that it depends on more.
///
/// What CPUID returned is taken for a constant, because a processor always
/// gives the same answer. It is added to `assumed`.
pub(crate) fn import(
    graph: &mut Graph,
    segment: &Segment,
    roots: &[TermId],
    leaves: &[TermId],
    assumed: &mut BTreeMap<String, u64>,
    what: impl Fn(usize) -> String,
) -> Result<Vec<TermId>, ModelError> {
    let from = &segment.machine.graph;
    let values = segment.machine.values();
    for (i, &root) in roots.iter().enumerate() {
        for leaf in from.support([root]) {
            if (leaf.0 as usize) < leaves.len() {
                continue;
            }
            if !is_cpuid(from, leaf) {
                return Err(ModelError::Undefined {
                    what: what(i),
                    on: from.leaf_name(leaf),
                });
            }
            assumed.insert(from.leaf_name(leaf), values[leaf.0 as usize]);
        }
        if from.loads([root]) {
            return Err(ModelError::Table(what(i)));
        }
    }
    Ok(graph.import(from, roots, |g, leaf| {
        let known = leaves.get(leaf.0 as usize).copied();
        known.unwrap_or_else(|| g.constant(32, values[leaf.0 as usize]))
    }))
}

pub(crate) fn is_cpuid(graph: &Graph, leaf: LeafId) -> bool {
    match graph.leaf_info(leaf).kind {
        LeafKind::External { what, .. } => !matches!(what, External::TscLo | External::TscHi),
        _ => false,
    }
}

/// 1 if all of the one-bit terms are.
pub(crate) fn all(graph: &mut Graph, terms: &[TermId]) -> TermId {
    let mut out = graph.constant(1, 1);
    for &t in terms {
        out = graph.bin(BinOp::And, out, t);
    }
    out
}

/// What a path led to, in numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Reached {
    pub to: To,
    pub values: Vec<u64>,
    pub steps: u64,
}

/// A whole run of a program, in numbers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub outputs: Vec<u64>,
    pub steps: u64,
    /// How often the head of the loop was reached.
    pub rounds: u64,
}

impl Model {
    pub fn paths(&self, from: Origin) -> &[Path] {
        match from {
            Origin::Start => &self.from_start,
            Origin::Head => &self.from_head,
        }
    }

    pub fn vars(&self, from: Origin) -> &[Var] {
        match from {
            Origin::Start => &self.inputs,
            Origin::Head => &self.state,
        }
    }

    /// Value of every variable of the graph, if those of one side have the
    /// given ones.
    pub fn assignment(&self, from: Origin, values: &[u64]) -> Vec<u64> {
        let mut out = vec![0; self.graph.leaves().len()];
        let first = match from {
            Origin::Start => 0,
            Origin::Head => self.inputs.len(),
        };
        assert_eq!(values.len(), self.vars(from).len());
        out[first..first + values.len()].copy_from_slice(values);
        out
    }

    /// The values of one side in an assignment.
    pub fn part(&self, from: Origin, assignment: &[u64]) -> Vec<u64> {
        let first = match from {
            Origin::Start => 0,
            Origin::Head => self.inputs.len(),
        };
        assignment[first..first + self.vars(from).len()].to_vec()
    }

    /// Where the model says that the program goes from here.
    pub fn follow(&self, from: Origin, values: &[u64]) -> Reached {
        let assignment = self.assignment(from, values);
        let eval = |roots: &[TermId]| {
            let values = self.graph.eval(roots, &assignment);
            values.expect("the terms do not load from memory")
        };
        let paths = self.paths(from);
        let taken: Vec<TermId> = paths.iter().map(|p| p.taken).collect();
        let taken = eval(&taken).iter().position(|&t| t == 1);
        let path = &paths[taken.expect("one of the paths is always taken")];
        Reached {
            to: path.to,
            values: eval(&path.values),
            steps: path.steps,
        }
    }

    /// Where RAX goes from here in as many instructions as the model says. The
    /// places at the head that do not matter get their values from `rest`.
    ///
    /// It is an error if RAX is in the middle of a round then. It may have been
    /// at the head before, because a place that does not matter can happen to
    /// hold the number of the frame there.
    pub fn replay(
        &self,
        from: Origin,
        values: &[u64],
        mut rest: impl FnMut(Loc) -> u64,
    ) -> Result<Reached, ModelError> {
        assert_eq!(values.len(), self.vars(from).len());
        let all: Vec<u64> = match from {
            Origin::Start => values.to_vec(),
            Origin::Head => {
                let mut all: Vec<u64> = self.all_places.iter().map(|&l| rest(l)).collect();
                for (&i, &value) in self.relevant.iter().zip(values) {
                    all[i] = value;
                }
                all
            }
        };
        let steps = self.follow(from, values).steps;
        let mut run = self.program.run(from, &all, Some(steps))?;
        let terms = match run.to {
            To::Stop => self.program.results(&mut run)?,
            To::Head => {
                let places = self.relevant.iter().map(|&i| self.all_places[i]);
                places.map(|l| run.segment.result(l)).collect()
            }
        };
        // `Segment::run` has compared the terms with RAX's numbers.
        let machine = &run.segment.machine;
        let values = machine.graph.eval(&terms, machine.values());
        Ok(Reached {
            to: run.to,
            values: values.map_err(|e| SegmentError::Audit(e.to_string()))?,
            steps: machine.step,
        })
    }

    /// Value of a place at the head in the first round of the sample.
    pub fn sample(&self, loc: Loc) -> u64 {
        let head = self.program.head.as_ref().expect("there is a loop");
        head.frame.value(loc)
    }

    /// The whole program in numbers, without RAX. Returns `None` if it does
    /// not end within `rounds` rounds.
    pub fn run(&self, inputs: &[u64], rounds: u64) -> Option<Outcome> {
        let mut at = self.follow(Origin::Start, inputs);
        let mut steps = at.steps;
        for done in 0..=rounds {
            if at.to == To::Stop {
                return Some(Outcome {
                    outputs: at.values,
                    steps,
                    rounds: done,
                });
            }
            at = self.follow(Origin::Head, &at.values);
            steps += at.steps;
        }
        None
    }
}

#[cfg(test)]
mod programs;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::cpu::Cpu;
    use crate::fixture::{Manifest, Place};
    use crate::mem::{Image, Isa, Prot};
    use crate::micro::{Family, Reg};
    use crate::summary::summarize;

    pub(crate) const CODE: u64 = 0x40_0000;
    pub(crate) const DATA: u64 = 0x50_0000;

    /// Code that takes `x` in rdi and leaves its result in rax. It ends where
    /// its last byte is.
    pub(crate) fn program(code: &[u8], x: u64) -> Fixture {
        let mut cpu = Cpu::default();
        cpu.set_rflags(2);
        cpu.set(Reg::RSI, DATA);
        cpu.set(Reg::RSP, DATA + 0x800);
        let stop = CODE + code.len() as u64 - 1;

        program_for(Isa::X86_64, cpu, code, stop, ["rdi", "rax"], x)
    }

    /// AArch64 code that takes `x` in x0 and leaves its result there. The data
    /// is at x1. It ends where its last instruction is.
    pub(crate) fn aarch64_program(words: &[u32], x: u64) -> Fixture {
        let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        let mut cpu = Cpu::new(Family::Aarch64);
        cpu.set(Reg::x(1), DATA);
        cpu.set(Reg::SP, DATA + 0x800);
        let stop = CODE + code.len() as u64 - 4;

        program_for(Isa::Aarch64, cpu, &code, stop, ["x0", "x0"], x)
    }

    /// A program with the registers that hold its input and its output.
    fn program_for(
        isa: Isa,
        mut cpu: Cpu,
        code: &[u8],
        stop: u64,
        [input, output]: [&str; 2],
        x: u64,
    ) -> Fixture {
        let mut image = Image::for_isa(isa);
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.map_zero(DATA, 0x1000, Prot::DATA);
        image.write(CODE, code).unwrap();
        let is_x86 = cpu.family == Family::X86;
        let place = |name: &str, reg: &str| Place {
            name: name.into(),
            reg: vec![reg.into()],
            mem: None,
            size: 8,
            fields: Vec::new(),
        };
        let manifest = Manifest {
            name: "test".into(),
            about: String::new(),
            elf: "none".into(),
            sha256: String::new(),
            start: CODE,
            stop,
            rflags: is_x86.then_some(2),
            nzcv: (!is_x86).then_some(0),
            registers: Default::default(),
            map: Vec::new(),
            patch: Vec::new(),
            input: vec![place("x", input)],
            output: vec![place("result", output)],
        };
        cpu.pc = CODE;
        let mut fixture = Fixture {
            manifest,
            image,
            cpu,
        };
        fixture.set("x", x).unwrap();
        fixture
    }

    pub(super) fn quick() -> Options {
        Options {
            steps: 10_000,
            path_steps: 1000,
            ..Options::default()
        }
    }

    /// Counts the bits of x:
    /// `xor eax, eax; test rdi, rdi; jz e; l: test dil, 1; jz s; inc eax;
    /// s: shr rdi, 1; jnz l; e:`
    pub(super) const POPCOUNT: [u8; 21] = [
        0x31, 0xc0, 0x48, 0x85, 0xff, 0x74, 0x0d, 0x40, 0xf6, 0xc7, 0x01, 0x74, 0x02, 0xff, 0xc0,
        0x48, 0xd1, 0xef, 0x75, 0xf3, 0x90,
    ];

    /// The sample takes the same path in every round. The others are found by
    /// asking for states that no known path covers.
    #[test]
    fn a_loop_whose_rounds_take_different_paths() {
        let m = recover(&program(&POPCOUNT, 0xff), &quick()).unwrap();
        assert_eq!(m.head, Some(CODE + 7));
        assert_eq!(m.from_start.len(), 2);
        // Bit set or not, last round or not.
        assert_eq!(m.from_head.len(), 4);
        let names: Vec<&str> = m.state.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["rax", "rdi"]);
        for x in [0, 1, 2, 0xff, 0xaaaa, u64::MAX, 1 << 63, 1 << 63 | 0x7001] {
            let outcome = m.run(&[x], 64).unwrap();
            assert_eq!(outcome.outputs, [x.count_ones() as u64], "{x:#x}");
            let fixture = program(&POPCOUNT, x);
            let mut run = Lockstep::of(&fixture).unwrap();
            assert!(run.run(fixture.manifest.stop, 1000).unwrap());
            assert_eq!(run.machine.step, outcome.steps, "{x:#x}");
        }
        // The program is described, but not in closed form.
        let mut m = m;
        assert!(summarize(&mut m, &Limits::default()).is_none());
    }

    /// A sample whose rounds alternate gives two rounds at a time, and the
    /// same function.
    #[test]
    fn a_sample_with_a_longer_period() {
        let m = recover(&program(&POPCOUNT, 0xaaaa_aaaa), &quick()).unwrap();
        for x in [0, 1, 2, 3, 0xff, 0xaaaa, u64::MAX, 0x8000_0001_0000_7001] {
            let outcome = m.run(&[x], 64).unwrap();
            assert_eq!(outcome.outputs, [x.count_ones() as u64], "{x:#x}");
        }
    }

    #[test]
    fn a_program_without_a_loop() {
        // mov rax, rdi; neg rax; cmovs rax, rdi
        let abs = [
            0x48, 0x89, 0xf8, 0x48, 0xf7, 0xd8, 0x48, 0x0f, 0x48, 0xc7, 0x90,
        ];
        let m = recover(&program(&abs, 5), &quick()).unwrap();
        assert_eq!((m.head, m.from_head.len()), (None, 0));
        // cmov does not branch.
        assert_eq!(m.from_start.len(), 1);
        for x in [0, 5, -5i64 as u64, i64::MIN as u64] {
            let outcome = m.run(&[x], 0).unwrap();
            assert_eq!(outcome.outputs, [(x as i64).wrapping_abs() as u64]);
        }
    }

    /// `l: add [rsi + 8], rdi; dec rdi; jnz l; mov rax, [rsi + 8]`
    #[test]
    fn state_in_memory() {
        let code = [
            0x48, 0x01, 0x7e, 0x08, 0x48, 0xff, 0xcf, 0x75, 0xf7, 0x48, 0x8b, 0x46, 0x08, 0x90,
        ];
        let mut m = recover(&program(&code, 9), &quick()).unwrap();
        let names: Vec<&str> = m.state.iter().map(|v| v.name.as_str()).collect();
        assert_eq!(names, ["rdi", "[0x500008]"]);
        assert_eq!(m.run(&[100], 200).unwrap().outputs, [5050]);
        // Both variables are linear in each other.
        let s = summarize(&mut m, &Limits::default()).unwrap();
        assert_eq!(s.linear, [0, 1]);
        assert_eq!(s.round.matrix, [[1, 0], [1, 1]]);
        assert_eq!(s.round.constant, [u64::MAX, 0]);
        let rounds = s.rounds.unwrap();
        let left = |x| {
            let all = m.assignment(Origin::Head, &[x, 0]);
            m.graph.eval(&[rounds], &all).unwrap()[0]
        };
        // The last round is the one that leaves the loop.
        assert_eq!([1, 2, 9, 0].map(left), [0, 1, 8, u64::MAX]);
    }

    /// `cmp rdi, rsi; pushfq; pop rax; and eax, 0x41; jz e; nop; e:` asks for
    /// "above" by way of two flags, as virtual machines do.
    #[test]
    fn one_decision_is_one_condition() {
        let code = [
            0x48, 0x39, 0xf7, 0x9c, 0x58, 0x25, 0x41, 0, 0, 0, 0x74, 0x01, 0x90, 0x90,
        ];
        let mut m = recover(&program(&code, DATA + 1), &quick()).unwrap();
        assert_eq!(m.from_start.len(), 2);
        let x = m.inputs[0].term;
        let limit = m.graph.constant(64, DATA);
        let above = m.graph.bin(BinOp::Ult, limit, x);
        let below = m.graph.un(crate::word::UnOp::Not, above);
        for (path, wanted) in m.from_start.iter().zip([above, below]) {
            assert_eq!(path.conditions.len(), 1);
            let same = |a, b| smt::prove_equal(&mut m.graph, &[], a, b, &Limits::default());
            assert!({ same }(path.taken, wanted).is_proved());
        }
    }

    #[test]
    fn what_is_undefined_is_not_a_result() {
        // imul rax, rdi; setz al
        let output = [0x48, 0x0f, 0xaf, 0xc7, 0x0f, 0x94, 0xc0, 0x90];
        let error = recover(&program(&output, 5), &quick()).err().unwrap();
        assert!(matches!(error, ModelError::Undefined { .. }), "{error}");
        assert!(error.to_string().contains("value of result"), "{error}");
        // imul rax, rdi; jz e; nop; e:
        let path = [0x48, 0x0f, 0xaf, 0xc7, 0x74, 0x01, 0x90, 0x90];
        let error = recover(&program(&path, 5), &quick()).err().unwrap();
        assert!(matches!(error, ModelError::Undefined { .. }), "{error}");
        assert!(error.to_string().contains("path at 0x400004"), "{error}");
    }

    #[test]
    fn limits_end_a_recovery() {
        let few = Options {
            paths: 3,
            ..quick()
        };
        let error = recover(&program(&POPCOUNT, 0xff), &few).err().unwrap();
        assert!(matches!(error, ModelError::Paths(3)), "{error}");
        // jmp to itself
        let error = recover(&program(&[0xeb, 0xfe, 0x90], 0), &quick());
        let error = error.err().unwrap();
        assert!(
            matches!(error, ModelError::Segment(SegmentError::NoEnd(10_000))),
            "{error}"
        );
    }

    #[test]
    fn a_run_that_does_not_end_has_no_outcome() {
        // l: sub rdi, 2; jnz l
        let code = [0x48, 0x83, 0xef, 0x02, 0x75, 0xfa, 0x90];
        let mut m = recover(&program(&code, 8), &quick()).unwrap();
        assert!(m.run(&[8], 100).is_some());
        assert_eq!(m.run(&[7], 100), None);
        // Counting by two is not a form that is tried.
        let s = summarize(&mut m, &Limits::default()).unwrap();
        assert_eq!(s.rounds, None);
    }
}
