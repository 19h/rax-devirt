//! Choose one instruction order for the work queue. A reference trace
//! never supplies a value, a guard, or an assumed bound to the program.

use super::Site;
use crate::devirtualize::can_retain_path;
use crate::fixture::{Fixture, Word};
use crate::model::{self, ModelError};
use crate::segment::Segment;
use crate::word::mask;

struct Trace {
    order: Vec<Site>,
    repeated: Option<usize>,
    reached_stop: bool,
}

pub(super) fn select(
    fixture: &Fixture,
    schema: &[Word],
    inputs: &[u64],
    limits: &model::Options,
) -> Result<Vec<Site>, ModelError> {
    let mut trace = Trace::record(fixture, inputs, limits)?;
    let mut upper = inputs.to_vec();

    for (value, word) in upper.iter_mut().zip(schema) {
        if word.max < mask(word.width) {
            *value = word.max;
        }
    }

    // A loop may skip the body on every empty record. Exercise the
    // declared bounds both with the original payload and with zero words
    // raised to the first admissible positive value.
    if upper != inputs {
        trace.consider(fixture, &upper, limits)?;
    }

    let mut populated = upper.clone();

    for (value, word) in populated.iter_mut().zip(schema) {
        if *value == 0 && word.max > 0 {
            *value = word.min.max(1);
        }
    }

    if populated != upper && populated != inputs {
        trace.consider(fixture, &populated, limits)?;
    }

    if let Some(index) = trace.repeated
        && schema[index].max == mask(schema[index].width)
    {
        let ceiling = schema[index].max.min(limits.paths as u64);

        // A word tested repeatedly may control a loop. Grow just that
        // word while it exposes more decisions. Leave room to explore
        // alternatives to the resulting reference path.
        while trace.order.len() < limits.paths.div_ceil(2) && populated[index] < ceiling {
            populated[index] = populated[index].saturating_mul(2).min(ceiling);

            if !trace.consider(fixture, &populated, limits)? {
                break;
            }
        }
    }

    Ok(trace.order)
}

impl Trace {
    fn consider(
        &mut self,
        fixture: &Fixture,
        candidate: &[u64],
        limits: &model::Options,
    ) -> Result<bool, ModelError> {
        match Self::record(fixture, candidate, limits) {
            Ok(other) if other.reached_stop && other.order.len() > self.order.len() => {
                *self = other;

                Ok(true)
            }
            Err(error) if !can_retain_path(&error) => Err(error),
            _ => Ok(false),
        }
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
        let mut reached_stop = false;

        let segment = Segment::run(run, limits.steps, |machine| {
            let count = machine.constraints().len();

            if count > seen {
                // The last permitted decision can still have a straight
                // path to the exit. Stop only if there is another decision.
                if order.len() == limits.paths {
                    return true;
                }

                order.push(site);
                seen = count;
            }

            site.observe(machine);
            reached_stop = machine.cpu.pc == fixture.manifest.stop;

            reached_stop
        })?;
        let repeated = repeated_input(&segment, inputs.len());

        Ok(Self {
            order,
            repeated,
            reached_stop,
        })
    }
}

/// A common entry test checks one argument and later tests it again in
/// the loop. Look for its leaf in the remaining conditions in one pass,
/// independent of the number of times the loop executed.
fn repeated_input(segment: &Segment, count: usize) -> Option<usize> {
    let (entry, rest) = segment.conditions.split_first()?;
    let graph = &segment.machine.graph;
    let used = graph.support([entry.term]);
    let [leaf] = used.as_slice() else {
        return None;
    };
    let index = leaf.0 as usize;

    if index >= count {
        return None;
    }

    let later = graph.support(rest.iter().map(|condition| condition.term));

    later.contains(leaf).then_some(index)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::program;

    #[test]
    fn a_repeated_entry_word_can_extend_the_trace_beyond_an_empty_seed() {
        let code = [
            0x48, 0x85, 0xff, // test rdi, rdi
            0x74, 5, // je end
            0x48, 0xff, 0xcf, // dec rdi
            0x75, 0xfb, // jne loop
            0x90,
        ];
        let mut fixture = program(&code, 0);
        let mut other = fixture.manifest.input[0].clone();
        other.name = "other".into();
        other.reg = vec!["rcx".into()];
        fixture.manifest.input.push(other);

        let options = model::Options {
            paths: 16,
            ..model::Options::default()
        };
        let inputs = fixture.values();
        let mut words = fixture.input_words();

        let order = select(&fixture, &words, &inputs, &options).unwrap();
        words[1].max = 1;
        let unrelated = select(&fixture, &words, &inputs, &options).unwrap();
        words[0].max = 3;
        let bounded = select(&fixture, &words, &inputs, &options).unwrap();

        // A longer trace that loses the exit is a worse reference.
        let mut reference = Trace::record(&fixture, &[2, 0], &options).unwrap();
        let replaced = reference.consider(&fixture, &[64, 0], &options).unwrap();

        assert_eq!(order.len(), 9);
        assert_eq!(unrelated, order);
        assert_eq!(bounded.len(), 4);
        assert!(!replaced);
        assert_eq!(reference.order.len(), 3);
        assert_eq!(fixture.values(), [0, 0]);
    }
}
