//! Join checked executions at instruction boundaries. Each incoming state
//! carries its own reachability predicate. A missing branch therefore narrows
//! the final guard instead of silently adopting the result of its neighbour.

mod frame;
mod intervals;
mod probe;
mod schedule;
mod scope;
mod symbols;

use super::{Error, Options, Program};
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
}

pub(super) fn recover(
    fixture: &Fixture,
    schema: &[Word],
    options: &Options,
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
    let reason = format!(
        "Examined {} decisions, joined {} states and reached {terminals} exits.",
        search.decisions, search.joins
    );

    Ok((program, reason))
}

impl Search<'_> {
    fn visit(&mut self) -> Result<(), Error> {
        while let Some(pending) = self.schedule.next() {
            if self.decisions >= self.options.limits.paths {
                return Err(Error::DecisionLimit(self.options.limits.paths));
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

        self.schedule.insert(next, site, Arrival { frame, trace });

        Ok(())
    }

    fn prefix(&mut self, arrival: Arrival, overlap: usize) -> Result<Frame, Error> {
        let Arrival { frame, trace } = arrival;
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

    fn split(&mut self, frame: Frame, next: usize) -> Result<(), Error> {
        let primary = self.step(&frame, frame.witness.clone())?;

        let active = frame.scope.predicate(&mut self.symbols.graph);
        let alternative = self.symbols.alternative(
            active,
            primary.taken,
            &frame.witness,
            &self.options.limits.solver,
        );
        let secondary = alternative
            .map(|inputs| self.step(&frame, inputs))
            .transpose()?;
        self.require_coverage(&frame, active, &primary, secondary.as_ref());
        self.advance(primary.frame, next)?;

        if let Some(other) = secondary {
            self.advance(other.frame, next)?;
        }

        Ok(())
    }

    /// Every reachable split must take a recovered edge. With the queue
    /// drained and no failed segment, induction over the visits then puts each
    /// accepted input at an exit. Complementary arms need no runtime check.
    fn require_coverage(
        &mut self,
        frame: &Frame,
        active: TermId,
        primary: &Successor,
        secondary: Option<&Successor>,
    ) {
        let Some(why) = primary.reason else {
            return;
        };
        let graph = &mut self.symbols.graph;
        let mut covered = primary.taken;

        if let Some(other) = secondary {
            if graph.un(UnOp::Not, covered) == other.taken
                || graph.un(UnOp::Not, other.taken) == covered
            {
                return;
            }

            covered = graph.bin(BinOp::Or, covered, other.taken);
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
