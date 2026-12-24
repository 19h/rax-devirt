//! What a program without loops over its inputs computes, from one run.
//!
//! A [`Formula`] has a term for every output of a region, made in one run with
//! all inputs as variables. Table lookups stay lookups and short branches are
//! merged, see [`Policy`]. Whatever else the run did because of its inputs is
//! an [`Assumption`]: a term, and the value that it had. For every input that
//! fulfills all assumptions the program comes to the same end, and the outputs
//! are right.
//!
//! That is so if everything that is no input is as it was in the run. A
//! formula can also depend on what the processor leaves undefined or on what
//! comes from outside, and [`Formula::others`] names it. If that is different,
//! an input that fulfills all assumptions may still end in another way.
//!
//! An assumption that z3 proves is none any more. For the others there are
//! only tests: [`Formula::check`] runs the program in RAX on other inputs, and
//! compares every output and every assumption. An input that violates one can
//! end in any way, or not at all. An input that violates none and ends
//! differently contradicts the formula, see [`Check::contradicts`].

use crate::explore::in_parallel;
use crate::fixture::{Fixture, Word};
use crate::lockstep::Lockstep;
use crate::machine::{Constraint, Counts, Policy, Why};
use crate::model::{ModelError, begin};
use crate::segment::SegmentError;
use crate::smt::{self, Answer, Limits};
use crate::term::{Graph, LeafKind, Node, TermId};
use crate::word::{BinOp, UnOp};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Instructions of the run.
    pub steps: u64,
    pub policy: Policy,
    /// Runs of [`Formula::check`] and queries of [`Formula::prove`] at the same
    /// time.
    pub threads: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            steps: 100_000_000,
            policy: Policy {
                lookups: true,
                merge: 64,
            },
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
        }
    }
}

/// Something that the run did because of its inputs, and that the terms take
/// for granted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Assumption {
    /// Its term had this value in the run.
    pub about: Constraint,
    /// It has the same value for every input.
    pub proved: bool,
}

/// One run, for more inputs than its own.
pub struct Formula {
    /// Its first variables are the inputs, in the order of `inputs`.
    pub graph: Graph,
    pub inputs: Vec<Word>,
    pub outputs: Vec<Word>,
    /// A term for every output.
    pub terms: Vec<TermId>,
    pub assumptions: Vec<Assumption>,
    /// Instructions in the run.
    pub steps: u64,
    /// How many loads stayed lookups, and how many branches were merged.
    pub counts: Counts,
    /// What every variable was in the run.
    values: Vec<u64>,
    /// Most instructions for an input that fulfills all assumptions.
    longest: u64,
}

/// How a formula did on one input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Check {
    pub inputs: Vec<u64>,
    /// Instructions that RAX executed.
    pub steps: u64,
    /// Why the run did not come to its end: it faulted, it went on for too
    /// long, or it met something that RAX or this crate cannot do.
    pub failed: Option<String>,
    /// What every output is according to RAX. Empty if the run failed.
    pub outputs: Vec<u64>,
    /// Positions of the outputs that the formula has wrong.
    pub wrong: Vec<usize>,
    /// Positions of the assumptions that do not hold.
    pub violated: Vec<usize>,
    /// What is no input, and what the path or the outputs of this run depend
    /// on all the same, as in [`Formula::others`]. Another processor may give
    /// another result.
    ///
    /// If the run failed, that includes the registers and flags that the
    /// instruction there reads, or its bytes if it cannot be translated,
    /// whether they are the reason or not. What it reads from memory is not in
    /// the list.
    pub others: Vec<String>,
}

impl Check {
    /// The input fulfills every assumption, but it ends in another way: with
    /// another output or not at all. Either something had another value that is
    /// no input, or the formula is wrong.
    pub fn contradicts(&self) -> bool {
        self.violated.is_empty() && (self.failed.is_some() || !self.wrong.is_empty())
    }
}

impl Formula {
    /// Run the program on the inputs that the fixture has.
    pub fn of(fixture: &Fixture, options: &Options) -> Result<Formula, ModelError> {
        let mut lockstep = begin(fixture, &fixture.values())?;
        lockstep.machine.policy = options.policy;
        run(&mut lockstep, fixture, options.steps)?;
        let machine = &mut lockstep.machine;
        let mut terms = fixture.results(machine)?;
        machine.compact(&mut terms.iter_mut().collect::<Vec<_>>());
        machine.audit().map_err(ModelError::Path)?;
        let mut assumptions: Vec<Assumption> = Vec::new();
        for &about in machine.constraints() {
            assumptions.push(Assumption {
                about,
                proved: false,
            });
        }
        let nothing = Graph::new(machine.mem.image().clone());
        // Another input can execute the blocks that this run skipped.
        let each = options.policy.merge as u64;
        let skipped = machine.counts().merged.saturating_mul(each);
        Ok(Formula {
            inputs: fixture.input_words(),
            outputs: fixture.output_words(),
            terms,
            assumptions,
            steps: machine.step,
            longest: machine.step.saturating_add(skipped),
            counts: machine.counts(),
            values: machine.values().to_vec(),
            graph: std::mem::replace(&mut machine.graph, nothing),
        })
    }

    /// External values for specializing the live terms of a recorded run.
    pub(crate) fn bindings(&self) -> &[u64] {
        &self.values
    }

    /// The terms of all assumptions that are not proved.
    fn open(&self) -> impl Iterator<Item = (usize, Constraint)> {
        let all = self.assumptions.iter().enumerate();
        all.filter(|(_, a)| !a.proved).map(|(i, a)| (i, a.about))
    }

    /// Variables that are no inputs and on which an output or an assumption
    /// depends: values that the architecture leaves undefined or that come from
    /// outside. The formula is about runs in which they are what they were in
    /// its own. One with none says all there is to say.
    pub fn others(&self) -> Vec<String> {
        let assumed = self.assumptions.iter().map(|a| a.about.term);
        other_variables(&self.graph, self.terms.iter().copied().chain(assumed))
    }

    /// Operations that the outputs and the assumptions which are not proved
    /// need, and lookups.
    pub fn size(&self) -> (usize, usize) {
        let assumed = self.open().map(|(_, c)| c.term);
        self.size_of(self.terms.iter().copied().chain(assumed))
    }

    /// Every node that some terms need except constants, variables and
    /// lookups, and then the lookups.
    pub fn size_of(&self, terms: impl IntoIterator<Item = TermId>) -> (usize, usize) {
        let used = self.graph.cone(terms);
        let (mut operations, mut lookups) = (0, 0);
        for i in (0..used.len()).filter(|&i| used[i]) {
            match self.graph.node(TermId::from_index(i)) {
                Node::Const { .. } | Node::Leaf { .. } => {}
                Node::Load { .. } => lookups += 1,
                _ => operations += 1,
            }
        }
        (operations, lookups)
    }

    /// The outputs for some inputs, and the positions of the assumptions that
    /// do not hold for them. Variables that are no inputs keep the value that
    /// they had in the run.
    pub fn eval(&self, inputs: &[u64]) -> (Vec<u64>, Vec<usize>) {
        assert_eq!(inputs.len(), self.inputs.len(), "one value for each input");
        let mut values = self.values.clone();
        values[..inputs.len()].copy_from_slice(inputs);
        let mut roots = self.terms.clone();
        roots.extend(self.assumptions.iter().map(|a| a.about.term));
        let all = self.graph.eval(&roots, &values);
        let mut outputs = all.expect("lookups stay inside the image");
        let assumed = outputs.split_off(self.terms.len());
        let pairs = self.assumptions.iter().zip(assumed).enumerate();
        let violated = pairs
            .filter(|(_, (a, value))| a.about.value != *value)
            .map(|(i, _)| i)
            .collect();
        (outputs, violated)
    }

    /// A value for every input, within the limits that the fixture gives.
    /// `state` goes from one call to the next.
    pub fn random_inputs(&self, state: &mut u64) -> Vec<u64> {
        let one = |word: &Word| {
            *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let z = (*state ^ *state >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
            let z = z ^ z >> 31;
            match (word.max - word.min).checked_add(1) {
                Some(count) => word.min + z % count,
                None => z,
            }
        };
        self.inputs.iter().map(one).collect()
    }

    /// Run the program in RAX on each of `cases` and compare. There is a result
    /// for each of them, whatever the program does. An error means that RAX and
    /// the translation differ, or that nothing could be run at all.
    ///
    /// A run is given up after ten times the instructions of the formula's own
    /// run, and not before 100,000. A loop that decides about something that is
    /// no input in every round is slow, so a run is also given up when it has
    /// more than 10,000 conditions. Neither happens as long as an input that
    /// fulfills all assumptions can still be on its way.
    pub fn check(
        &self,
        fixture: &Fixture,
        cases: &[Vec<u64>],
        threads: usize,
    ) -> Result<Vec<Check>, ModelError> {
        let checks = in_parallel(threads, cases, |inputs| self.check_one(fixture, inputs));
        checks.into_iter().collect()
    }

    fn check_one(&self, fixture: &Fixture, inputs: &[u64]) -> Result<Check, ModelError> {
        let (ours, violated) = self.eval(inputs);
        let mut fixture = fixture.clone();
        fixture.set_values(inputs);
        let mut lockstep = Lockstep::of(&fixture).map_err(SegmentError::from)?;
        let failed = self.run_other(&mut lockstep, fixture.manifest.stop)?;
        let read = match failed {
            None => Vec::new(),
            Some(_) => lockstep.read_next(),
        };
        let machine = &mut lockstep.machine;
        let terms = match failed {
            None => fixture.results(machine)?,
            Some(_) => Vec::new(),
        };
        // There are no inputs among the variables of this run.
        let outputs = machine.graph.eval(&terms, machine.values());
        let outputs = outputs.expect("an address that is a number is no lookup");
        let wrong = (0..outputs.len()).filter(|&i| ours[i] != outputs[i]);
        let decided = machine.constraints().iter().map(|c| c.term);
        let used = terms.iter().copied().chain(decided).chain(read);
        Ok(Check {
            inputs: inputs.to_vec(),
            steps: machine.step,
            failed,
            wrong: wrong.collect(),
            outputs,
            violated,
            others: other_variables(&machine.graph, used),
        })
    }

    /// Run on another input. Returns why the run did not come to its end, if
    /// that is so.
    fn run_other(&self, lockstep: &mut Lockstep, stop: u64) -> Result<Option<String>, ModelError> {
        /// Instructions between two looks at the number of conditions.
        const PART: u64 = 10_000;
        let limit = self.steps.saturating_mul(10);
        let limit = limit.max(self.longest).max(100_000);
        let why = loop {
            let left = limit - lockstep.machine.step;
            if left == 0 {
                break Some(SegmentError::NoEnd(limit).to_string());
            }
            match lockstep.run(stop, left.min(PART)) {
                Ok(true) => break None,
                Ok(false) => {}
                Err(e) if e.what.is_about_the_program() => return Ok(Some(e.to_string())),
                Err(e) => return Err(e.into()),
            }
            let conditions = lockstep.machine.constraints().len();
            if conditions > 10_000 && lockstep.machine.step > self.longest {
                break Some(format!("no end after {conditions} conditions"));
            }
        };
        lockstep.compare_memory()?;
        Ok(why)
    }

    /// Ask z3 about every assumption whether it holds for all values of the
    /// variables. Returns how many it proved. Those that are refuted stay, like
    /// those without an answer, because the inputs may never have such values
    /// or the program may not get there with them.
    pub fn prove(&mut self, limits: &Limits, threads: usize) -> usize {
        let open: Vec<(usize, Constraint)> = self.open().collect();
        let mut others = Vec::new();
        for &(_, c) in &open {
            let value = self.graph.constant(self.graph.width(c.term), c.value);
            let same = self.graph.bin(BinOp::Eq, c.term, value);
            others.push(self.graph.un(UnOp::Not, same));
        }
        let graph = &self.graph;
        let proved = in_parallel(threads, &others, |&other| {
            smt::solve(graph, &[other], limits) == Answer::Unsat
        });
        let mut count = 0;
        for (&(i, _), proved) in open.iter().zip(proved) {
            self.assumptions[i].proved = proved;
            count += proved as usize;
        }
        count
    }

    /// Number of assumptions of each kind: all, and those that are proved.
    pub fn kinds(&self) -> Vec<(Why, usize, usize)> {
        let mut out: Vec<(Why, usize, usize)> = Vec::new();
        for a in &self.assumptions {
            let at = match out.iter().position(|k| k.0 == a.about.why) {
                Some(at) => at,
                None => {
                    out.push((a.about.why, 0, 0));
                    out.len() - 1
                }
            };
            out[at].1 += 1;
            out[at].2 += a.proved as usize;
        }
        out
    }
}

fn run(lockstep: &mut Lockstep, fixture: &Fixture, limit: u64) -> Result<(), ModelError> {
    let ended = lockstep.run(fixture.manifest.stop, limit)?;
    lockstep.compare_memory()?;
    match ended {
        true => Ok(()),
        false => Err(SegmentError::NoEnd(limit).into()),
    }
}

/// The names of the variables that `terms` depend on and that are no inputs.
fn other_variables(graph: &Graph, terms: impl Iterator<Item = TermId>) -> Vec<String> {
    let used = graph.support(terms).into_iter();
    used.filter(|&leaf| !matches!(graph.leaf_info(leaf).kind, LeafKind::Input(_)))
        .map(|leaf| graph.leaf_name(leaf))
        .collect()
}

#[cfg(test)]
mod tests;
