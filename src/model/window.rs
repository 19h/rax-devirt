//! A uniform, private data page can stand for one movable cell. The
//! concrete location is still accessed on both sides of lockstep. After
//! the audit we can relax the exact address only when all accesses alias
//! in exactly the same way for every address inside the window.

use super::{ModelError, Origin};
use crate::fixture::Fixture;
use crate::lockstep::Lockstep;
use crate::machine::{Constraint, DeferredAddress, Machine, Why};
use crate::mem::{PAGE, Prot};
use crate::segment::{Condition, Loc, Segment, SegmentError};
use crate::term::{Graph, LeafId, TermId};
use crate::word::BinOp;

#[derive(Clone, Copy)]
pub(crate) struct Window {
    pub input: LeafId,
    pub first: u64,
    pub last: u64,
    width: u8,
    why: Why,
    pc: u64,
    step: u64,
}

impl Window {
    /// An address constraint may have been simplified from a more complex
    /// expression. Check the actual access in the guest before proposing a
    /// window. The independent check on each symbolic path is mandatory.
    pub fn candidate(
        fixture: &Fixture,
        input: LeafId,
        address: Constraint,
    ) -> Result<Option<Self>, ModelError> {
        let first = address.value & !(PAGE as u64 - 1);

        if fixture.image.prot(first) != Some(Prot::DATA) {
            return Ok(None);
        }

        let manifest = &fixture.manifest;
        let places = manifest.input.iter().chain(&manifest.output);

        for place in places {
            if let Some(start) = place.mem
                && overlaps(first, start, place.size)
            {
                return Ok(None);
            }
        }

        let bytes = fixture.image.read(first, PAGE).expect("mapped data page");

        if bytes.iter().any(|&byte| byte != bytes[0]) {
            return Ok(None);
        }

        let mut run = Lockstep::of(fixture).map_err(SegmentError::from)?;
        run.run(manifest.stop, address.step)?;

        if run.machine.cpu.pc != address.pc {
            return Ok(None);
        }

        run.run(manifest.stop, 1)?;
        run.compare_memory()?;
        run.machine.audit().map_err(SegmentError::Audit)?;

        let width = run
            .machine
            .accesses
            .iter()
            .filter(|access| access.addr == address.value)
            .map(|access| access.size)
            .max();

        let Some(width) = width else {
            return Ok(None);
        };

        let last = first + PAGE as u64 - u64::from(width);

        if address.value > last {
            return Ok(None);
        }

        Ok(Some(Self {
            input,
            first,
            last,
            width,
            why: address.why,
            pc: address.pc,
            step: address.step,
        }))
    }

    /// The location varies with the input. Nothing from this page may be
    /// read after the cut, so these variables must all be dead at the head.
    pub(super) fn words(self) -> impl Iterator<Item = Loc> {
        let end = self.first + PAGE as u64;

        (self.first..end).step_by(8).map(Loc::Word)
    }

    pub(super) fn guard(self, graph: &mut Graph) -> TermId {
        let address = graph.leaf_term(self.input);
        let base = graph.constant(64, self.first);
        let offset = graph.bin(BinOp::Sub, address, base);
        let length = graph.constant(64, self.last - self.first + 1);

        graph.bin(BinOp::Ult, offset, length)
    }

    pub(super) fn watch(self, machine: &mut Machine, from: Origin) -> Watch {
        if from == Origin::Start {
            machine.deferred = Some(DeferredAddress {
                input: self.input,
                constraints: Vec::new(),
            });
        }

        Watch {
            window: self,
            touches: 0,
            too_wide: false,
        }
    }
}

fn overlaps(page: u64, address: u64, bytes: u64) -> bool {
    address < page + PAGE as u64 && address.saturating_add(bytes) > page
}

pub(super) struct Watch {
    window: Window,
    touches: usize,
    too_wide: bool,
}

impl Watch {
    /// Count *all* accesses independently, including constant addresses,
    /// partial overlaps and accesses from the loop head.
    pub(super) fn observe(&mut self, machine: &Machine) {
        for access in &machine.accesses {
            if overlaps(self.window.first, access.addr, u64::from(access.size)) {
                self.touches += 1;
                self.too_wide |= access.size > self.window.width;
            }
        }
    }

    /// Every deferred constraint is a direct access at the input, always
    /// inside the page. Equality of the counts excludes any other alias.
    /// Without deferral (at the head), even one such access is disallowed.
    pub(super) fn finish(self, segment: &mut Segment) -> Result<(), ModelError> {
        let window = self.window;
        let machine = &mut segment.machine;
        let deferred = machine.deferred.take();
        let movable = deferred.as_ref().map_or(0, |log| log.constraints.len());

        if self.too_wide || self.touches != movable {
            return Err(ModelError::Alias(window.first));
        }

        let Some(log) = deferred else {
            return Ok(());
        };

        let mut positions = log.constraints.into_iter().peekable();
        let mut conditions = Vec::new();
        conditions.push(Condition {
            term: window.guard(&mut machine.graph),
            why: window.why,
            step: window.step,
            pc: window.pc,
        });

        for (index, condition) in segment.conditions.drain(..).enumerate() {
            if positions.next_if_eq(&index).is_none() {
                conditions.push(condition);
            }
        }

        segment.conditions = conditions;

        Ok(())
    }
}
