//! What a program decides about its inputs, and what it does otherwise.
//!
//! A [`Trail`] is one run of a region with all inputs as variables: the
//! decisions on the way and a formula for every output. The formulas hold for
//! every input for which all decisions fall the same way.
//!
//! [`Explorer::turn`] looks at the other side of decisions. It finds inputs
//! that agree with everything decided before and differ there. The program is
//! run with them, and has to leave the path exactly at the instruction that
//! makes the decision. Otherwise the conditions of the trail are wrong, which
//! is an error.
//!
//! The two lists of decisions do not show where the runs part, because their
//! lengths can differ at a single instruction: a branch that is taken if two
//! things are true makes two decisions then, and one otherwise. So the
//! conditions of the new run are tried on the old inputs. The runs part at the
//! first one that does not hold.
//!
//! A run that faults or does not end is a [`Side`] like any other. It says
//! something about the program and nothing about the other decisions. A
//! difference between RAX and the translation is an error of the whole call.
//!
//! [`Explorer::rule`] puts two trails together that differ in one decision
//! only. Its formulas hold on both sides.
//!
//! A trail says nothing about inputs that take other paths. For programs whose
//! paths can be listed completely there is [`crate::model`].

use crate::fixture::Fixture;
use crate::model::{ModelError, Var, all, begin, import};
use crate::segment::{Condition, Segment, SegmentError};
use crate::smt::{self, Answer, Limits};
use crate::term::{Graph, LeafId, NoRom, TermId};
use crate::word::{BinOp, TerOp, UnOp};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Instructions of one run.
    pub steps: u64,
    pub solver: Limits,
    /// Runs and queries at the same time.
    pub threads: usize,
    /// Only look for inputs within the limits that the fixture gives.
    pub limits: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            steps: 100_000_000,
            solver: Limits::default(),
            threads: std::thread::available_parallelism().map_or(1, |n| n.get().min(8)),
            limits: true,
        }
    }
}

/// One run.
#[derive(Clone, Debug)]
pub struct Trail {
    /// Value of every input.
    pub inputs: Vec<u64>,
    /// Number of instructions, the same for every input on this path.
    pub steps: u64,
    /// In the order in which they are made. Each is 1 on this path, and none
    /// follows from earlier ones just by putting in what they fix.
    pub decisions: Vec<Condition>,
    /// A term for every output.
    pub outputs: Vec<TermId>,
    /// What CPUID has to return for this to be right.
    pub assumed: BTreeMap<String, u64>,
}

/// The other side of a decision.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Side {
    /// Position of the trail that takes it.
    Trail(usize),
    /// These inputs take it, but there are no formulas for their run, and why:
    /// it faults, does not end, does something that this crate cannot follow,
    /// or depends on more than its inputs.
    NoTrail { inputs: Vec<u64>, why: String },
    /// No input takes it that agrees with the decisions before. If
    /// [`Options::limits`] is set, there may be some outside the limits.
    Never,
    /// z3 does not know, and why.
    Unknown(String),
}

#[derive(Debug, thiserror::Error)]
pub enum TurnError {
    #[error(transparent)]
    Model(#[from] ModelError),
    /// Perhaps nothing within the limits takes the path of such a trail, and
    /// then *Never* would mean nothing.
    #[error("a decision depends on {0}, which is outside the limits of the fixture")]
    Outside(String),
}

/// What two trails do that differ in one decision, if CPUID returns what both
/// assume.
#[derive(Clone, Debug)]
pub struct Rule {
    /// The decision.
    pub decision: TermId,
    /// All other decisions. The rule holds if they are 1.
    pub given: TermId,
    /// A term for every output.
    pub outputs: Vec<TermId>,
}

pub struct Explorer {
    fixture: Fixture,
    options: Options,
    /// Holds the terms of all trails.
    pub graph: Graph,
    pub inputs: Vec<Var>,
    /// Name of every output.
    pub outputs: Vec<String>,
    pub trails: Vec<Trail>,
    /// The limits of the inputs.
    legal: Vec<TermId>,
}

impl Explorer {
    /// Makes the first trail, with the inputs that the fixture has.
    pub fn new(fixture: &Fixture, options: Options) -> Result<Explorer, ModelError> {
        let mut graph = Graph::new(Arc::new(NoRom));
        let mut inputs = Vec::new();
        let mut legal = Vec::new();
        for word in fixture.input_words() {
            let term = graph.input(word.name.as_str(), word.width);
            if options.limits {
                let [min, max] = [word.min, word.max].map(|n| graph.constant(word.width, n));
                for (a, b) in [(max, term), (term, min)] {
                    let outside = graph.bin(BinOp::Ult, a, b);
                    legal.push(graph.un(UnOp::Not, outside));
                }
            }
            inputs.push(Var {
                name: word.name,
                term,
            });
        }
        let mut explorer = Explorer {
            options,
            graph,
            inputs,
            outputs: fixture.output_words().into_iter().map(|w| w.name).collect(),
            trails: Vec::new(),
            legal,
            fixture: fixture.clone(),
        };
        explorer.run(&fixture.values())?;
        Ok(explorer)
    }

    /// Run the program with some inputs. Returns the position of the trail.
    pub fn run(&mut self, inputs: &[u64]) -> Result<usize, ModelError> {
        let segment = whole(&self.fixture, inputs, self.options.steps)?;
        self.add(inputs, segment)
    }

    fn add(&mut self, inputs: &[u64], mut segment: Segment) -> Result<usize, ModelError> {
        let outputs = self.fixture.results(&mut segment.machine)?;
        let n = segment.conditions.len();
        let mut roots: Vec<TermId> = segment.conditions.iter().map(|c| c.term).collect();
        roots.extend(outputs);
        let leaves: Vec<TermId> = self.inputs.iter().map(|v| v.term).collect();
        let what = |i: usize| match i.checked_sub(n) {
            None => format!("path at {:#x}", segment.conditions[i].pc),
            Some(i) => format!("value of {}", self.outputs[i]),
        };
        let graph = &mut self.graph;
        let mut assumed = BTreeMap::new();
        let mut terms = import(graph, &segment, &roots, &leaves, &mut assumed, what)?;
        let outputs = terms.split_off(n);
        let conditions = segment.conditions.iter().zip(terms);
        let decisions = conditions
            .map(|(&c, term)| Condition { term, ..c })
            // Those on CPUID alone are no decisions about the inputs.
            .filter(|c| self.graph.as_const(c.term).is_none())
            .collect();
        self.trails.push(Trail {
            inputs: inputs.to_vec(),
            steps: segment.machine.step,
            decisions,
            outputs,
            assumed,
        });
        Ok(self.trails.len() - 1)
    }

    /// Take the other side of every decision of a trail, one at a time.
    pub fn turn(&mut self, trail: usize) -> Result<Vec<Side>, TurnError> {
        let all: Vec<usize> = (0..self.trails[trail].decisions.len()).collect();
        self.turn_some(trail, &all)
    }

    /// The same for some of the decisions.
    pub fn turn_some(&mut self, trail: usize, which: &[usize]) -> Result<Vec<Side>, TurnError> {
        let decisions = self.trails[trail].decisions.clone();
        let inputs = self.legal_inputs(trail)?;
        let mut questions = Vec::new();
        for &i in which {
            let mut wanted = self.legal.clone();
            wanted.extend(decisions[..i].iter().map(|c| c.term));
            wanted.push(self.graph.un(UnOp::Not, decisions[i].term));
            questions.push(wanted);
        }
        let (graph, options, fixture) = (&self.graph, &self.options, &self.fixture);
        let found = in_parallel(options.threads, &questions, |wanted| {
            let answer = smt::solve_near(graph, wanted, &inputs, &options.solver);
            match answer {
                Answer::Unsat => Err(Side::Never),
                Answer::Unknown(why) => Err(Side::Unknown(why)),
                Answer::Sat(mut values) => {
                    stay_close(graph, wanted, &mut values, &inputs);
                    let run = whole(fixture, &values, options.steps);
                    Ok((values, run))
                }
            }
        });
        let mut sides = Vec::new();
        for (&i, one) in which.iter().zip(found) {
            sides.push(match one {
                Err(side) => side,
                Ok((values, run)) => self.side(trail, i, values, run)?,
            });
        }
        Ok(sides)
    }

    /// Inputs that take the path of a trail and are within the limits, if those
    /// are used. The ones that a trail has may be outside where no decision
    /// looks, such as the unused lines of an order.
    fn legal_inputs(&self, trail: usize) -> Result<Vec<u64>, TurnError> {
        let trail = &self.trails[trail];
        let mut inputs = trail.inputs.clone();
        if self.options.limits {
            let used = self.graph.support(trail.decisions.iter().map(|c| c.term));
            for (i, word) in self.fixture.input_words().into_iter().enumerate() {
                let legal = inputs[i].clamp(word.min, word.max);
                if legal != inputs[i] && used.contains(&LeafId(i as u32)) {
                    return Err(TurnError::Outside(word.name));
                }
                inputs[i] = legal;
            }
        }
        Ok(inputs)
    }

    /// What came of a run whose inputs turn decision `i` of a trail.
    fn side(
        &mut self,
        trail: usize,
        i: usize,
        inputs: Vec<u64>,
        run: Result<Segment, ModelError>,
    ) -> Result<Side, ModelError> {
        let why = match run {
            Ok(segment) => {
                self.check_turn(trail, i, &segment)?;
                match self.add(&inputs, segment) {
                    Ok(new) => return Ok(Side::Trail(new)),
                    Err(e @ ModelError::Undefined { .. }) => e,
                    Err(e) => return Err(e),
                }
            }
            Err(e) => {
                let Some(steps) = given_up_after(&e) else {
                    return Err(e);
                };
                // Repeat what there is of it, up to the decision.
                let steps = steps.min(self.trails[trail].decisions[i].step + 1);
                let run = begin(&self.fixture, &inputs)?;
                let part = Segment::run(run, steps, |m| m.step == steps)?;
                self.check_turn(trail, i, &part)?;
                e
            }
        };
        let why = why.to_string();
        Ok(Side::NoTrail { inputs, why })
    }

    /// A run whose inputs turn decision `i` of a trail has to part from it at
    /// that instruction. Of a run that fails, `new` is what there is of it up
    /// to there.
    fn check_turn(&self, trail: usize, i: usize, new: &Segment) -> Result<(), ModelError> {
        let old = &self.trails[trail];
        let machine = &new.machine;
        let mut values = machine.values().to_vec();
        values[..old.inputs.len()].copy_from_slice(&old.inputs);
        let terms: Vec<TermId> = new.conditions.iter().map(|c| c.term).collect();
        let holds = machine.graph.eval(&terms, &values);
        let holds = holds.expect("the terms do not load from memory");
        let first = holds.iter().position(|&v| v == 0);
        // If all of them hold, the old run went the same way to the end of this
        // one. It parts there if the next instruction only fails in this one.
        let end = (machine.step, machine.cpu.pc);
        let (step, pc) = first.map_or(end, |n| (new.conditions[n].step, new.conditions[n].pc));
        let decision = old.decisions[i];
        if (step, pc) == (decision.step, decision.pc) {
            return Ok(());
        }
        let what = match step < decision.step {
            true => "parts from it before that, at",
            false => "goes on in the same way, up to",
        };
        Err(ModelError::Path(format!(
            "the run for the other side of decision {i} of trail {trail}, at step {}, {what} \
             step {step}, {pc:#x}",
            decision.step
        )))
    }

    /// Outputs and number of instructions for an input that takes the path of
    /// a trail. `None` if it takes another one.
    pub fn predict(&self, trail: usize, inputs: &[u64]) -> Option<(Vec<u64>, u64)> {
        let trail = &self.trails[trail];
        let decisions: Vec<TermId> = trail.decisions.iter().map(|c| c.term).collect();
        let taken = self.eval(&decisions, inputs).iter().all(|&c| c == 1);
        taken.then(|| (self.eval(&trail.outputs, inputs), trail.steps))
    }

    /// Terms in numbers.
    pub fn eval(&self, terms: &[TermId], inputs: &[u64]) -> Vec<u64> {
        let values = self.graph.eval(terms, inputs);
        values.expect("the terms do not load from memory")
    }

    /// What two trails do together. `None` unless they agree in all decisions
    /// but one.
    pub fn rule(&mut self, a: usize, b: usize) -> Option<Rule> {
        let terms =
            |t: &Trail| -> BTreeSet<TermId> { t.decisions.iter().map(|c| c.term).collect() };
        let [ours, theirs] = [a, b].map(|t| terms(&self.trails[t]));
        let mut only = ours.difference(&theirs);
        let (&decision, None) = (only.next()?, only.next()) else {
            return None;
        };
        let mut others = theirs.difference(&ours);
        let (&other, None) = (others.next()?, others.next()) else {
            return None;
        };
        if self.graph.un(UnOp::Not, decision) != other {
            return None;
        }
        let given: Vec<TermId> = ours.intersection(&theirs).copied().collect();
        let given = all(&mut self.graph, &given);
        let [a, b] = [a, b].map(|t| self.trails[t].outputs.clone());
        let both = a.into_iter().zip(b);
        let outputs = both.map(|(a, b)| self.graph.ter(TerOp::Ite, decision, a, b));
        Some(Rule {
            decision,
            given,
            outputs: outputs.collect(),
        })
    }
}

/// Give back their old values to as many of the inputs as possible, one after
/// the other, without losing the solution.
fn stay_close(graph: &Graph, wanted: &[TermId], values: &mut [u64], old: &[u64]) {
    loop {
        let mut changed = false;
        for i in 0..values.len() {
            if values[i] == old[i] {
                continue;
            }
            let new = std::mem::replace(&mut values[i], old[i]);
            let holds = graph.eval(wanted, values);
            if holds.is_ok_and(|all| all.iter().all(|&v| v == 1)) {
                changed = true;
            } else {
                values[i] = new;
            }
        }
        if !changed {
            return;
        }
    }
}

/// The number of instructions after which a run was given up because of what the
/// program does there. `None` if this crate or the computer is to blame, such as
/// for a difference between RAX and the translation.
fn given_up_after(e: &ModelError) -> Option<u64> {
    match e {
        ModelError::Segment(SegmentError::NoEnd(limit)) => Some(*limit),
        ModelError::Segment(SegmentError::Failure(f)) => {
            f.what.is_about_the_program().then_some(f.step)
        }
        _ => None,
    }
}

/// The whole region with its inputs as variables.
fn whole(fixture: &Fixture, inputs: &[u64], limit: u64) -> Result<Segment, ModelError> {
    let stop = fixture.manifest.stop;
    let run = begin(fixture, inputs)?;
    Ok(Segment::run(run, limit, |m| m.cpu.pc == stop)?)
}

/// `work` on every item, in the order of the items.
pub(crate) fn in_parallel<T: Sync, R: Send>(
    threads: usize,
    items: &[T],
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let worker = || {
        let mut done = Vec::new();
        while let Some((i, item)) = {
            let i = next.fetch_add(1, Ordering::Relaxed);
            items.get(i).map(|item| (i, item))
        } {
            done.push((i, work(item)));
        }
        done
    };
    let mut all: Vec<(usize, R)> = std::thread::scope(|scope| {
        let workers = threads.max(1).min(items.len());
        let handles: Vec<_> = (0..workers).map(|_| scope.spawn(worker)).collect();
        let joined = handles.into_iter().map(|h| h.join().expect("a worker"));
        joined.flatten().collect()
    });
    all.sort_by_key(|&(i, _)| i);
    all.into_iter().map(|(_, r)| r).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::ExecError;
    use crate::fixture::{Field, Place};
    use crate::lift::LiftError;
    use crate::lockstep::{Failure, What};
    use crate::machine::Stop;
    use crate::micro::{Fault, Malformed};
    use crate::model::tests::{DATA, program};

    fn options() -> Options {
        Options {
            steps: 1000,
            threads: 2,
            ..Options::default()
        }
    }

    /// `mov rax, rdi; cmp rdi, 10; jbe e; mov eax, 10; e: test dil, 1; jz f;
    /// inc rax; f: cmp rdi, 0; jz g; nop; g:` Smallest of two, plus the lowest
    /// bit, and a last question about 0.
    const CODE: [u8; 32] = [
        0x48, 0x89, 0xf8, 0x48, 0x83, 0xff, 0x0a, 0x76, 0x05, 0xb8, 0x0a, 0, 0, 0, 0x40, 0xf6,
        0xc7, 0x01, 0x74, 0x03, 0x48, 0xff, 0xc0, 0x48, 0x83, 0xff, 0, 0x74, 0x01, 0x90, 0x90,
        0x90,
    ];

    #[test]
    fn other_sides_and_rules() {
        let fixture = program(&CODE, 6);
        let mut e = Explorer::new(&fixture, options()).unwrap();
        assert_eq!(e.trails[0].decisions.len(), 3);
        assert_eq!(e.predict(0, &[8]), Some((vec![8], 9)));
        assert_eq!(e.predict(0, &[9]), None);
        let sides = e.turn(0).unwrap();
        let [Side::Trail(large), Side::Trail(odd), Side::Trail(zero)] = sides[..] else {
            panic!("{sides:?}");
        };
        assert!(e.trails[large].inputs[0] > 10);
        assert_eq!(e.trails[zero].inputs, [0]);
        assert!(e.rule(large, zero).is_none(), "two decisions differ");
        // The last question is asked for an odd number too, with one answer.
        assert_eq!(e.turn(odd).unwrap()[2], Side::Never);

        let rule = e.rule(0, zero).unwrap();
        assert_eq!(e.eval(&[rule.given, rule.outputs[0]], &[4]), [1, 4]);
        assert_eq!(e.eval(&[rule.given, rule.outputs[0]], &[0]), [1, 0]);
        // Every trail predicts RAX for whatever takes its path.
        let mut taken = 0;
        for x in (0..14).chain([u64::MAX, u64::MAX - 1]) {
            let run = e.run(&[x]).unwrap();
            let outputs = e.predict(run, &[x]).unwrap();
            assert_eq!(outputs.0, [x.min(10) + (x & 1)]);
            for t in 0..4 {
                let same = e.predict(t, &[x]);
                taken += same.is_some() as usize;
                assert!(same.is_none_or(|o| o == outputs), "{x} on trail {t}");
            }
        }
        // 5 even ones, 5 odd ones, 0, and those above 10 of one parity.
        assert!(taken >= 13, "{taken}");
    }

    /// `CODE` with its input in memory. The limits leave only 6 and 7. A second
    /// input is not used and has a value outside its limits.
    fn within_limits() -> Fixture {
        let mut fixture = program(&CODE, 6);
        let place = &mut fixture.manifest.input[0];
        place.name = "both".into();
        (place.reg, place.mem, place.size) = (Vec::new(), Some(DATA), 16);
        let field = |name: &str, at, min, max| Field {
            name: name.into(),
            at,
            times: None,
            every: 0,
            min,
            max,
        };
        place.fields = vec![field("x", 0, 6, 7), field("unused", 8, 1, 2)];
        // mov rdi, [rsi] in front.
        let mut code = vec![0x48, 0x8b, 0x3e];
        code.extend(CODE);
        let start = fixture.manifest.start;
        fixture.image.write(start, &code).unwrap();
        fixture.manifest.stop += 3;
        fixture.set_values(&[6, 0]);
        fixture
    }

    #[test]
    fn sides_that_nothing_takes() {
        let fixture = within_limits();
        let mut e = Explorer::new(&fixture, options()).unwrap();
        assert_eq!(e.legal_inputs(0).unwrap(), [6, 1]);
        let sides = e.turn(0).unwrap();
        assert_eq!(sides, [Side::Never, Side::Trail(1), Side::Never]);
        assert_eq!(e.trails[1].inputs, [7, 1]);
        // Without them the same decisions can fall otherwise.
        let anything = Options {
            limits: false,
            ..options()
        };
        let mut e = Explorer::new(&fixture, anything).unwrap();
        let sides = e.turn(0).unwrap();
        assert!(sides.iter().all(|s| matches!(s, Side::Trail(_))));
    }

    /// If they were not refused, no decision after the first would seem to have
    /// another side.
    #[test]
    fn inputs_outside_the_limits_are_refused() {
        let mut fixture = within_limits();
        fixture.set_values(&[20, 1]);
        let mut e = Explorer::new(&fixture, options()).unwrap();
        let error = e.turn(0).unwrap_err();
        assert!(matches!(&error, TurnError::Outside(x) if x == "x"));
        assert_eq!(e.trails.len(), 1);
    }

    /// The same for an input that only the second decision looks at.
    #[test]
    fn limits_count_for_every_decision() {
        // cmp qword [rsi], 10; jb e; nop; e: cmp qword [rsi + 8], 10; jb f; nop; f:
        let code = [
            0x48, 0x83, 0x3e, 0x0a, 0x72, 0x01, 0x90, 0x48, 0x83, 0x7e, 8, 0x0a, 0x72, 0x01, 0x90,
            0x90,
        ];
        let mut fixture = within_limits();
        let start = fixture.manifest.start;
        fixture.image.write(start, &code).unwrap();
        fixture.manifest.stop = start + code.len() as u64 - 1;
        let mut e = Explorer::new(&fixture, options()).unwrap();
        assert_eq!(e.trails[0].decisions.len(), 2);
        let error = e.turn(0).unwrap_err();
        assert!(matches!(&error, TurnError::Outside(x) if x == "unused"));
    }

    #[test]
    fn one_branch_with_several_decisions() {
        // cmp rdi, 10; setb al; test dil, 1; setz cl; test al, cl; jz e; nop; e:
        let both = [
            0x48, 0x83, 0xff, 0x0a, 0x0f, 0x92, 0xc0, 0x40, 0xf6, 0xc7, 0x01, 0x0f, 0x94, 0xc1,
            0x84, 0xc8, 0x74, 0x01, 0x90, 0x90,
        ];
        // lea eax, [rdi + rdi * 2]; cmp eax, 30; jbe e; nop; e:
        let multiple = [0x8d, 0x04, 0x7f, 0x83, 0xf8, 0x1e, 0x76, 0x01, 0x90, 0x90];
        for (code, x, decisions) in [(&both[..], 6, 2), (&both, 7, 1), (&multiple, 50, 1)] {
            let mut e = Explorer::new(&program(code, x), options()).unwrap();
            assert_eq!(e.trails[0].decisions.len(), decisions);
            let sides = e.turn(0).unwrap();
            let trails = sides.iter().all(|s| matches!(s, Side::Trail(_)));
            assert!(trails, "{x}: {sides:?}");
        }
    }

    /// `cmp rdi, 50; jb e; nop; e: mov eax, 1; xor edx, edx; div rdi`
    const DIVISION: [u8; 18] = [
        0x48, 0x83, 0xff, 0x32, 0x72, 0x01, 0x90, 0xb8, 1, 0, 0, 0, 0x31, 0xd2, 0x48, 0xf7, 0xf7,
        0x90,
    ];

    #[test]
    fn a_side_that_fails_does_not_hide_the_others() {
        let mut e = Explorer::new(&program(&DIVISION, 6), options()).unwrap();
        let sides = e.turn(0).unwrap();
        let [Side::Trail(1), Side::NoTrail { inputs, why }] = &sides[..] else {
            panic!("{sides:?}");
        };
        assert_eq!(inputs, &[0]);
        assert!(why.contains("RAX stopped"), "{why}");
        assert_eq!(e.trails.len(), 2);
    }

    /// What is done for 10 and more, after `cmp rdi, 10; jb e`.
    #[test]
    fn sides_without_formulas() {
        let cases: [(&[u8], &str); 5] = [
            // div by 0 long after the decision
            (&[0x31, 0xc9, 0x90, 0x48, 0xf7, 0xf1], "RAX stopped"),
            // here: jmp here
            (&[0xeb, 0xfe], "no end after 1000"),
            // shl rdi, 2; seto al
            (&[0x48, 0xc1, 0xe7, 2, 0x0f, 0x90, 0xc0], "value of result"),
            // xor eax, eax; jmp rax
            (&[0x31, 0xc0, 0xff, 0xe0], "no executable memory"),
            // vzeroupper
            (&[0xc5, 0xf8, 0x77], "not supported"),
        ];
        for (rest, reason) in cases {
            let mut code = vec![0x48, 0x83, 0xff, 0x0a, 0x72, rest.len() as u8];
            code.extend(rest);
            code.push(0x90);
            let mut e = Explorer::new(&program(&code, 6), options()).unwrap();
            let sides = e.turn(0).unwrap();
            let [Side::NoTrail { inputs, why }] = &sides[..] else {
                panic!("{sides:?}");
            };
            assert!(inputs[0] >= 10 && why.contains(reason), "{why}");
        }
    }

    /// If this crate is wrong about one side, there is no answer at all.
    #[test]
    fn mistakes_are_no_sides() {
        let failure = |what| {
            ModelError::from(Failure {
                step: 1,
                pc: 0,
                code: Vec::new(),
                what,
            })
        };
        let stopped = ExecError::Stopped {
            pc: 0,
            why: String::new(),
        };
        let mistakes = [
            failure(What::State(Vec::new())),
            failure(What::Accesses {
                rax: Vec::new(),
                ours: Vec::new(),
            }),
            failure(What::Memory {
                addr: 0,
                rax: 0,
                ours: 1,
            }),
            failure(What::Exec(ExecError::Memory(String::new()))),
            failure(What::Lift(LiftError::Malformed(Malformed {
                index: 0,
                what: "",
            }))),
            failure(What::Stop(Stop::Fault(Fault::DivideError))),
            SegmentError::Audit(String::new()).into(),
        ];
        let mut e = Explorer::new(&program(&DIVISION, 6), options()).unwrap();
        for error in mistakes {
            let text = error.to_string();
            let side = e.side(0, 0, vec![60], Err(error));
            assert_eq!(side.unwrap_err().to_string(), text);
        }
        // These are what the program does with its input.
        let fault = |fault| What::Stop(Stop::Fault(fault));
        for what in [
            What::Exec(stopped),
            fault(Fault::NonCanonical),
            fault(Fault::AlignmentCheck),
            fault(Fault::SingleStep),
        ] {
            let side = e.side(0, 0, vec![60], Err(failure(what)));
            assert!(matches!(side, Ok(Side::NoTrail { .. })), "{side:?}");
        }
    }

    /// Conditions that hold for the first run, but do not decide anything where
    /// they are said to.
    #[test]
    fn wrong_decisions_are_noticed() {
        // mov eax, 1; xor edx, edx; div rdi; cmp rdi, 50; jb e; nop; e:
        let divided_first = [
            0xb8, 1, 0, 0, 0, 0x31, 0xd2, 0x48, 0xf7, 0xf7, 0x48, 0x83, 0xff, 0x32, 0x72, 0x01,
            0x90, 0x90,
        ];
        // For each decision a number that x has to be below or, if it is 0, not
        // equal to. The last one is turned.
        let cases: [(&[u8], &[u64], &str); 7] = [
            // 7 goes on in the same way there, and 8 to the end.
            (&CODE, &[7], "same way, up to step 4, 0x400012"),
            (&CODE, &[9, 8], "same way, up to step 9, 0x40001f"),
            (&CODE, &[20, 11], "before that, at step 2, 0x400007"),
            (&CODE, &[11, 11, 7], "before that, at step 4, 0x400012"),
            // 0 fails, but only at the division.
            (&DIVISION, &[0], "same way, up to step 2, 0x400007"),
            (&DIVISION, &[60, 50], "before that, at step 1, 0x400004"),
            (&divided_first, &[60, 0], "before that, at step 2, 0x400007"),
        ];
        for (code, wrong, place) in cases {
            let mut e = Explorer::new(&program(code, 6), options()).unwrap();
            let x = e.inputs[0].term;
            for (i, &n) in wrong.iter().enumerate() {
                let number = e.graph.constant(64, n);
                let term = match n {
                    0 => e.graph.bin(BinOp::Ult, number, x),
                    _ => e.graph.bin(BinOp::Ult, x, number),
                };
                e.trails[0].decisions[i].term = term;
            }
            let error = e.turn_some(0, &[wrong.len() - 1]).unwrap_err().to_string();
            assert!(error.contains(place), "{wrong:?}: {error}");
            assert_eq!(e.trails.len(), 1);
        }
    }

    /// z3 cannot factor the number, and nobody has to ask it to.
    #[test]
    fn a_decision_that_is_hard_to_repeat() {
        let [p, q] = [4_294_967_291u64, 4_294_967_279];
        // imul rdi, r8; mov rax, p * q; cmp rdi, rax; jne e; nop; e:
        let mut code = vec![0x49, 0x0f, 0xaf, 0xf8, 0x48, 0xb8];
        code.extend((p * q).to_le_bytes());
        code.extend([0x48, 0x39, 0xc7, 0x75, 0x01, 0x90, 0x90]);
        let mut fixture = program(&code, 0);
        let place = |name: &str, reg: &str| Place {
            name: name.into(),
            reg: vec![reg.into()],
            mem: None,
            size: 4,
            format: None,
            fields: Vec::new(),
        };
        fixture.manifest.input = vec![place("x", "rdi"), place("y", "r8")];
        fixture.set_values(&[p, q]);
        let mut few = options();
        few.solver.work = 1_000_000;
        let mut e = Explorer::new(&fixture, few).unwrap();
        assert_eq!(e.turn(0).unwrap(), [Side::Trail(1)]);
    }

    #[test]
    fn each_trail_has_its_own_assumptions() {
        // mov eax, edi; xor ecx, ecx; cpuid
        let code = [0x89, 0xf8, 0x31, 0xc9, 0x0f, 0xa2, 0x90];
        let mut e = Explorer::new(&program(&code, 1), options()).unwrap();
        e.run(&[0]).unwrap();
        let returned = [0, 1].map(|t| {
            let trail = &e.trails[t];
            let eax = e.graph.as_const(trail.outputs[0]).unwrap();
            assert_eq!(trail.assumed, BTreeMap::from([("CpuidEax@2".into(), eax)]));
            eax
        });
        assert_ne!(returned[0], returned[1]);
    }

    /// A rule needs two trails that take opposite sides of one decision and
    /// agree in all others.
    #[test]
    fn trails_that_make_no_rule() {
        let mut e = Explorer::new(&program(&CODE, 6), options()).unwrap();
        let x = e.inputs[0].term;
        let bits = [0, 1, 2].map(|i| e.graph.extract(x, i, 1));
        let nots = bits.map(|bit| e.graph.un(UnOp::Not, bit));
        let like = e.trails[0].clone();
        let mut trail = |terms: &[TermId]| {
            let any = like.decisions[0];
            let decisions = terms.iter().map(|&term| Condition { term, ..any });
            e.trails.push(Trail {
                decisions: decisions.collect(),
                ..like.clone()
            });
            e.trails.len() - 1
        };
        let one = trail(&[bits[0], bits[1]]);
        let opposite = trail(&[bits[0], nots[1]]);
        let unrelated = trail(&[bits[0], bits[2]]);
        let more = trail(&[bits[0], nots[1], nots[2]]);
        assert!(e.rule(one, opposite).is_some());
        for (a, b) in [(one, unrelated), (one, more), (more, one), (one, one)] {
            assert!(e.rule(a, b).is_none(), "{a} and {b}");
        }
    }

    /// `mov eax, edi; imul ax, di; cmp ax, 0x5679; je g; nop; g:` There are
    /// numbers with this square, but z3 has to look for them.
    #[test]
    fn no_answer_is_not_never() {
        let code = [
            0x89, 0xf8, 0x66, 0x0f, 0xaf, 0xc7, 0x66, 0x3d, 0x79, 0x56, 0x74, 0x01, 0x90, 0x90,
        ];
        let mut few = options();
        few.solver.work = 100;
        let mut e = Explorer::new(&program(&code, 2), few).unwrap();
        let sides = e.turn(0).unwrap();
        assert!(matches!(sides[..], [Side::Unknown(_)]), "{sides:?}");
        let mut e = Explorer::new(&program(&code, 2), options()).unwrap();
        assert_eq!(e.turn(0).unwrap(), [Side::Trail(1)]);
    }

    /// The first input can only have its old value after the last one has it.
    #[test]
    fn inputs_get_their_old_values_back() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y, z] = ["x", "y", "z"].map(|name| g.input(name, 64));
        let three = g.constant(64, 3);
        let wanted = [g.bin(BinOp::Ult, x, z), g.bin(BinOp::Eq, y, three)];
        let mut values = [1, 3, 2];
        stay_close(&g, &wanted, &mut values, &[7, 0, 9]);
        assert_eq!(values, [7, 3, 9]);
    }

    #[test]
    fn work_in_parallel_keeps_its_order() {
        let items: Vec<u64> = (0..1000).collect();
        let squares = in_parallel(7, &items, |&n| n * n);
        let want: Vec<u64> = items.iter().map(|&n| n * n).collect();
        assert_eq!(squares, want);
        assert!(in_parallel(3, &[], |&n: &u64| n).is_empty());
    }
}
