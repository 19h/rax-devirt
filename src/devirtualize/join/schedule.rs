//! A trace orders candidate joins. The recent immutable reads help distinguish
//! several visits to a shared handler. The key affects scheduling only. Every
//! merge still compares complete machine states at the same program counter.

use super::Frame;
use crate::devirtualize::can_retain_path;
use crate::fixture::{Fixture, Word};
use crate::machine::Machine;
use crate::model::{self, ModelError};
use crate::segment::Segment;
use crate::word::mask;
use std::collections::VecDeque;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Site {
    pub pc: u64,
    recent: [u64; 4],
}

impl Site {
    pub fn observe(&mut self, machine: &Machine) {
        self.pc = machine.cpu.pc;

        for access in &machine.accesses {
            if access.write {
                continue;
            }

            let protection = machine.mem.image().prot(access.addr);

            if protection.is_some_and(|page| !page.write || page.exec) {
                self.recent.rotate_left(1);
                self.recent[3] = access.addr;
            }
        }
    }
}

pub(super) struct Arrival {
    pub frame: Frame,
    pub trace: Suffix,
}

/// Only a shared suffix can move a join earlier. Keeping a bounded tail
/// limits the cost of long straight-line stretches to 512 KiB per arrival.
/// A shorter match changes where we try a join, never which states arrive.
#[derive(Default)]
pub(super) struct Suffix {
    addresses: VecDeque<u64>,
    skipped: u64,
}

impl Suffix {
    const CAPACITY: usize = 65_536;

    pub fn push(&mut self, pc: u64) {
        if self.addresses.len() == Self::CAPACITY {
            self.addresses.pop_front();
            self.skipped += 1;
        }

        self.addresses.push_back(pc);
    }

    /// Original step and PC of the decision or a point before it.
    pub fn before(&self, distance: usize) -> (u64, u64) {
        let index = self.addresses.len() - 1 - distance;

        (self.skipped + index as u64, self.addresses[index])
    }

    fn shared(&self, other: &Self) -> usize {
        self.addresses
            .iter()
            .rev()
            .zip(other.addresses.iter().rev())
            .take_while(|(left, right)| left == right)
            .count()
    }
}

pub(super) struct Pending {
    pub start: usize,
    pub next: usize,
    site: Site,
    pub arrivals: Vec<Arrival>,
}

pub(super) struct Schedule {
    order: Vec<Site>,
    buckets: Vec<Vec<Arrival>>,
    detours: VecDeque<Pending>,
}

impl Schedule {
    pub fn of(
        fixture: &Fixture,
        schema: &[Word],
        inputs: &[u64],
        limits: &model::Options,
    ) -> Result<Self, ModelError> {
        let mut schedule = Self::record(fixture, inputs, limits)?;
        let mut upper = inputs.to_vec();

        for (value, word) in upper.iter_mut().zip(schema) {
            if word.max < mask(word.width) {
                *value = word.max;
            }
        }

        // A loop may skip the body on every empty record. Exercise the
        // declared bounds both with the original payload and with zero words
        // raised to the first admissible positive value. These traces order
        // the search only. They never add restrictions to the computation.
        if upper != inputs {
            schedule.consider(fixture, &upper, limits)?;
        }

        let mut populated = upper.clone();

        for (value, word) in populated.iter_mut().zip(schema) {
            if *value == 0 && word.max > 0 {
                *value = word.min.max(1);
            }
        }

        if populated != upper && populated != inputs {
            schedule.consider(fixture, &populated, limits)?;
        }

        Ok(schedule)
    }

    fn consider(
        &mut self,
        fixture: &Fixture,
        candidate: &[u64],
        limits: &model::Options,
    ) -> Result<(), ModelError> {
        match Self::record(fixture, candidate, limits) {
            Ok(other) if other.order.len() > self.order.len() => *self = other,
            Err(error) if !can_retain_path(&error) => return Err(error),
            _ => {}
        }

        Ok(())
    }

    fn record(
        fixture: &Fixture,
        inputs: &[u64],
        limits: &model::Options,
    ) -> Result<Self, ModelError> {
        let run = model::begin(fixture, inputs)?;
        let mut order = Vec::new();
        let mut seen = 0;
        let mut site = Site::default();

        Segment::run(run, limits.steps, |machine| {
            let count = machine.constraints().len();

            if count > seen {
                order.push(site);
                seen = count;
            }

            site.observe(machine);

            machine.cpu.pc == fixture.manifest.stop || order.len() == limits.paths
        })?;

        let buckets = (0..order.len()).map(|_| Vec::new()).collect();

        Ok(Self {
            order,
            buckets,
            detours: VecDeque::new(),
        })
    }

    pub fn insert(&mut self, start: usize, site: Site, arrival: Arrival) {
        if let Some(offset) = self.order[start..].iter().position(|&next| next == site) {
            self.buckets[start + offset].push(arrival);

            return;
        }

        for pending in &mut self.detours {
            if pending.start == start && pending.site == site {
                pending.arrivals.push(arrival);

                return;
            }
        }

        self.detours.push_back(Pending {
            start,
            next: start,
            site,
            arrivals: vec![arrival],
        });
    }

    pub fn next(&mut self) -> Option<Pending> {
        if let Some(pending) = self.detours.pop_front() {
            return Some(pending);
        }

        let (index, bucket) = self
            .buckets
            .iter_mut()
            .enumerate()
            .find(|(_, bucket)| !bucket.is_empty())?;

        Some(Pending {
            start: index,
            next: index + 1,
            site: self.order[index],
            arrivals: std::mem::take(bucket),
        })
    }
}

impl Pending {
    /// Rejoin before computing the next control operand. Joining immediately
    /// before the transfer can hide its one-bit choice in an address expression.
    pub fn overlap(&self) -> usize {
        let mut arrivals = self.arrivals.iter();
        let first = &arrivals.next().expect("a scheduled arrival").trace;
        let common = arrivals
            .map(|other| first.shared(&other.trace))
            .min()
            .unwrap_or(1);

        common.saturating_sub(1)
    }
}

#[cfg(test)]
mod tests {
    use super::Suffix;

    #[test]
    fn a_long_prefix_keeps_original_step_numbers_after_truncation() {
        let mut first = Suffix::default();
        let mut second = Suffix::default();
        let last = 2 * Suffix::CAPACITY as u64;

        for step in 0..=last {
            first.push(5 * step);

            if step >= last - 8 {
                second.push(5 * step);
            }
        }

        assert_eq!(first.shared(&second), 9);
        assert_eq!(first.before(0), (last, 5 * last));
        assert_eq!(first.before(8), (last - 8, 5 * (last - 8)));
        assert_eq!(second.before(8), (0, 5 * (last - 8)));
    }
}
