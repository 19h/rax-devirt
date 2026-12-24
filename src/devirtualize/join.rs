//! Join checked executions at instruction boundaries. Each incoming state
//! carries its own reachability predicate. A missing branch therefore narrows
//! the final guard instead of silently adopting the result of its neighbour.

mod frame;
mod intervals;
mod probe;
mod schedule;
mod scope;
mod symbols;

use super::{Error, EvalError, Formula, Options, Program, Strategy};
use crate::fixture::{Fixture, Word};
use crate::machine::{Constraint, Why};
use crate::model::{self, ModelError};
use crate::segment::Segment;
use crate::term::TermId;
use crate::word::{BinOp, TerOp, UnOp};
use frame::Frame;
use schedule::{Arrival, Schedule, Site, Suffix};
use scope::{Join, Scope};
use symbols::Symbols;

struct Exit {
    scope: Scope,
    values: Vec<TermId>,
}

struct Successor {
    frame: Frame,
    taken: TermId,
    reason: Option<Why>,
}

struct Search<'a> {
    fixture: &'a Fixture,
    options: &'a Options,
    schedule: Schedule,
    symbols: Symbols,
    guards: Vec<Constraint>,
    exits: Vec<Exit>,
    decisions: usize,
    joins: usize,
    unfinished: usize,
}

pub(super) fn recover(
    fixture: &Fixture,
    schema: &[Word],
    options: &Options,
    seed: Option<&Formula>,
) -> Result<(Program, String), Error> {
    let inputs = fixture.values();
    let schedule = Schedule::of(fixture, schema, &inputs, &options.limits)?;
    let mut search = Search {
        fixture,
        options,
        schedule,
        symbols: Symbols::new(schema.to_vec()),
        guards: Vec::new(),
        exits: Vec::new(),
        decisions: 0,
        joins: 0,
        unfinished: 0,
    };
    let run = model::begin(fixture, &inputs)?;
    let initial = Segment::run(run, 0, |_| true).map_err(ModelError::from)?;
    let frame = Frame::capture(&mut search.symbols, &initial, Scope::default(), inputs, 0);
    search.advance(frame, 0)?;
    search.visit()?;

    let terminals = search.exits.len();
    let exit = Exit::combine(search.exits, &mut search.symbols).ok_or(Error::NoExit)?;
    let mut program = Program::empty(fixture, options.limits.steps);
    program.coverage = search
        .symbols
        .coverage(&mut search.guards, &options.limits.solver);
    program.joined(
        &search.symbols.graph,
        search.guards,
        &exit.values,
        search.symbols.assumed,
    )?;
    let decisions = counted(search.decisions, "decision");
    let joins = counted(search.joins, "state join");
    let exits = counted(terminals, "exit");
    let mut reason = format!("Examined {decisions}, performed {joins} and reached {exits}.");

    if search.unfinished > 0 {
        let excluded = counted(search.unfinished, "unfinished branch");
        let message = format!(" The decision budget excluded {excluded} from the joined result.");
        reason.push_str(&message);

        if let Some(formula) = seed
            && let Err(EvalError::OutsideCoverage { .. }) = program.evaluate(&fixture.values())
        {
            program.extend(formula)?;
            reason.push_str(" Included the recorded path separately.");
        }
    }

    Ok((program, reason))
}

fn counted(count: usize, noun: &str) -> String {
    match count {
        1 => format!("1 {noun}"),
        _ => format!("{count} {noun}s"),
    }
}

impl Search<'_> {
    fn visit(&mut self) -> Result<(), Error> {
        let budget = self.options.limits.paths;

        while let Some(pending) = self.schedule.next(budget - self.decisions) {
            if self.decisions >= budget {
                if self.options.strategy != Strategy::Auto || self.exits.is_empty() {
                    return Err(Error::DecisionLimit(budget));
                }

                self.unfinished += pending.arrivals.len();

                for arrival in pending.arrivals {
                    self.exclude(arrival);
                }

                continue;
            }

            let overlap = pending.overlap();
            let mut frames = Vec::new();

            for arrival in pending.arrivals {
                frames.push(self.prefix(arrival, overlap)?);
            }

            self.joins += frames.len() - 1;
            let frame = Frame::combine(frames, &mut self.symbols)
                .expect("every scheduled point has an arrival");

            if overlap == 0 {
                self.decisions += 1;
                self.split(frame, pending.next)?;
            } else {
                self.advance(frame, pending.start)?;
            }
        }

        Ok(())
    }

    /// Reject the whole incoming scope, including paths that would have
    /// taken the observed side of the next decision. Its suffix has not
    /// reached an exit, so neither branch can supply a result.
    fn exclude(&mut self, arrival: Arrival) {
        let graph = &mut self.symbols.graph;
        let scope = arrival.frame.scope.predicate(graph);
        let (offset, pc) = arrival.trace.before(0);

        self.guards.push(Constraint {
            term: graph.un(UnOp::Not, scope),
            value: 1,
            why: arrival.why,
            pc,
            step: arrival.frame.steps + offset,
        });
    }

    /// Stop immediately before the first instruction that introduces a path
    /// constraint. The second pass is necessary because constraints become
    /// visible only after executing the instruction that introduced them.
    fn advance(&mut self, frame: Frame, next: usize) -> Result<(), Error> {
        let run = frame.resume(&self.symbols, &frame.witness)?;
        let remaining = self.options.limits.steps.saturating_sub(frame.steps);
        let mut site = Site::default();
        let mut trace = Suffix::default();
        let stop = self.fixture.manifest.stop;
        let mut segment = Segment::run(run, remaining, |machine| {
            if !machine.constraints().is_empty() {
                return true;
            }

            site.observe(machine);
            trace.push(machine.cpu.pc);

            machine.cpu.pc == stop
        })
        .map_err(ModelError::from)?;

        let Some(first) = segment.conditions.first() else {
            let terms = self
                .fixture
                .results(&mut segment.machine)
                .map_err(ModelError::from)?;
            let values = self.symbols.import(&segment, &terms, frame.steps);

            self.exits.push(Exit {
                scope: frame.scope,
                values,
            });

            return Ok(());
        };

        if trace.before(0) != (first.step, first.pc) || first.pc != site.pc {
            return Err(ModelError::Path("an unrecorded decision reached a join".into()).into());
        }

        let arrival = Arrival {
            frame,
            trace,
            why: first.why,
        };
        self.schedule.insert(next, site, arrival);

        Ok(())
    }

    fn prefix(&mut self, arrival: Arrival, overlap: usize) -> Result<Frame, Error> {
        let Arrival { frame, trace, .. } = arrival;
        let (steps, pc) = trace.before(overlap);

        if steps == 0 {
            return Ok(frame);
        }

        let run = frame.resume(&self.symbols, &frame.witness)?;
        let prefix =
            Segment::run(run, steps, |machine| machine.step == steps).map_err(ModelError::from)?;

        if !prefix.conditions.is_empty() || prefix.machine.cpu.pc != pc {
            return Err(ModelError::Path("the prefix changed on replay".into()).into());
        }

        let checkpoint = Frame::capture(
            &mut self.symbols,
            &prefix,
            frame.scope,
            frame.witness,
            frame.steps,
        );

        Ok(checkpoint)
    }

    /// An indirect transfer or an indexed address can have several distinct
    /// outcomes. Ask for the complement of everything already seen, keeping
    /// the original frame and scope for each new witness.
    fn split(&mut self, frame: Frame, next: usize) -> Result<(), Error> {
        let primary = self.step(&frame, frame.witness.clone())?;
        let Some(reason) = primary.reason else {
            return self.advance(primary.frame, next);
        };

        let active = frame.scope.predicate(&mut self.symbols.graph);
        let mut covered = primary.taken;
        let mut successors = vec![primary.frame];

        while self.symbols.graph.as_const(covered) != Some(1) {
            let alternative = self.symbols.alternative(
                active,
                covered,
                &frame.witness,
                &self.options.limits.solver,
            );
            let Some(inputs) = alternative else {
                break;
            };

            // A binary split costs one decision. Each further destination
            // requires another split of the still-uncovered alternatives.
            if successors.len() >= 2 && !self.reserve_decision()? {
                break;
            }

            let other = self.step(&frame, inputs)?;
            let graph = &mut self.symbols.graph;
            let opposite = graph.un(UnOp::Not, covered) == other.taken
                || graph.un(UnOp::Not, other.taken) == covered;
            covered = if opposite {
                graph.constant(1, 1)
            } else {
                graph.bin(BinOp::Or, covered, other.taken)
            };

            successors.push(other.frame);
        }

        self.require_coverage(&frame, active, covered, reason);

        for successor in successors {
            self.advance(successor, next)?;
        }

        Ok(())
    }

    fn reserve_decision(&mut self) -> Result<bool, Error> {
        let budget = self.options.limits.paths;

        if self.decisions < budget {
            self.decisions += 1;

            return Ok(true);
        }

        if self.options.strategy != Strategy::Auto {
            return Err(Error::DecisionLimit(budget));
        }

        self.unfinished += 1;

        Ok(false)
    }

    /// Every reachable split must take a recovered edge. With unfinished
    /// states excluded, each accepted input therefore reaches a checked exit.
    fn require_coverage(&mut self, frame: &Frame, active: TermId, covered: TermId, why: Why) {
        let graph = &mut self.symbols.graph;

        if graph.as_const(covered) == Some(1) {
            return;
        }

        let skipped = graph.un(UnOp::Not, active);
        let term = graph.bin(BinOp::Or, skipped, covered);

        if graph.as_const(term) != Some(1) {
            self.guards.push(Constraint {
                term,
                value: 1,
                why,
                pc: frame.state.cpu.pc,
                step: frame.steps,
            });
        }
    }

    fn step(&mut self, frame: &Frame, inputs: Vec<u64>) -> Result<Successor, Error> {
        let run = frame.resume(&self.symbols, &inputs)?;
        let segment =
            Segment::run(run, 1, |machine| machine.step == 1).map_err(ModelError::from)?;
        let roots: Vec<_> = segment
            .conditions
            .iter()
            .map(|condition| condition.term)
            .collect();
        let conditions = self.symbols.import(&segment, &roots, frame.steps);
        let taken = model::all(&mut self.symbols.graph, &conditions);
        let scope = frame.scope.under(&self.symbols.graph, taken);
        let successor = Frame::capture(&mut self.symbols, &segment, scope, inputs, frame.steps);

        Ok(Successor {
            frame: successor,
            taken,
            reason: segment.conditions.first().map(|condition| condition.why),
        })
    }
}

impl Join for Exit {
    fn scope(&self) -> &Scope {
        &self.scope
    }

    fn absorb(&mut self, other: Self, symbols: &mut Symbols) {
        let graph = &mut symbols.graph;
        let selector = self.scope.join(&other.scope, graph);

        for (previous, value) in self.values.iter_mut().zip(other.values) {
            *previous = graph.ter(TerOp::Ite, selector, *previous, value);
        }
    }
}
