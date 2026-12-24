//! Read the state class used at each word digit directly from RAX's loads.

use super::{Number, Rax, Result, WALK};
use serde_json::{Value, json};

/// The first of the walk's eight tables, also described by primitive.rs.
/// An index selects a group of 128 dwords, then an entry within the group.
const FIRST_TABLE: u64 = 0x1_4035_5600;
const TABLE_BYTES: u64 = 0x8000;
const GROUP_BYTES: u64 = 128 * 4;
const CLASSES: usize = 64;

pub(super) struct Observation {
    classes: [usize; 32],
    parity: [u32; 2],
}

impl Observation {
    pub fn capture(rax: &mut Rax, block: u64, left: Number, right: Number) -> Result<Self> {
        let mut classes = Vec::with_capacity(40);
        let table = FIRST_TABLE..FIRST_TABLE + TABLE_BYTES;

        rax.call_with(WALK, block, left, right, |accesses| {
            for access in accesses {
                if !access.write && table.contains(&access.addr) {
                    let offset = access.addr - FIRST_TABLE;

                    classes.push((offset / GROUP_BYTES) as usize);
                }
            }
        })?;

        if classes.len() != 40 {
            return Err(format!("expected 40 digit loads, got {}", classes.len()).into());
        }

        Ok(Self {
            classes: classes[8..].try_into()?,
            parity: [left, right].map(digit_parities),
        })
    }
}

fn digit_parities(number: Number) -> u32 {
    let mut parity = 0;

    for bit in 0..32 {
        let digit = (number >> (16 + 2 * bit)) & 3;

        parity |= (digit.count_ones() % 2) << bit;
    }

    parity
}

#[derive(Clone, Copy)]
pub(super) enum Side {
    Left,
    Right,
}

/// Each edge says whether two classes need the same label or opposite ones.
#[derive(Default)]
struct Relations {
    edges: Vec<(usize, usize, bool)>,
}

impl Relations {
    fn same_word(&mut self, side: Side, a: &Observation, b: &Observation) {
        let difference = a.parity[side as usize] ^ b.parity[side as usize];

        for bit in 0..32 {
            let opposite = difference & (1 << bit) != 0;

            self.edges.push((a.classes[bit], b.classes[bit], opposite));
        }
    }

    fn solve(&self, side: Side) -> Result<Reader> {
        let mut labels = [None; CLASSES];
        let mut components = 0;

        for start in 0..CLASSES {
            if labels[start].is_some() {
                continue;
            }

            components += 1;
            labels[start] = Some(false);
            let mut queue = vec![start];

            while let Some(current) = queue.pop() {
                for &(left, right, opposite) in &self.edges {
                    let next = if left == current {
                        right
                    } else if right == current {
                        left
                    } else {
                        continue;
                    };

                    let expected = labels[current].expect("labelled before queuing") ^ opposite;

                    match labels[next] {
                        None => {
                            labels[next] = Some(expected);
                            queue.push(next);
                        }
                        Some(actual) if actual != expected => {
                            let message = format!("conflicting labels for {current} and {next}");

                            return Err(message.into());
                        }
                        _ => {}
                    }
                }
            }
        }

        let labels = labels.map(|label| label.expect("all classes visited"));

        Ok(Reader {
            side,
            labels,
            components,
        })
    }
}

pub(super) struct Reader {
    side: Side,
    labels: [bool; CLASSES],
    components: usize,
}

impl Reader {
    pub fn learn(side: Side, examples: &[(Observation, Observation)]) -> Result<Self> {
        let mut relations = Relations::default();
        let (reference, _) = examples.first().ok_or("no training observations")?;

        for (matched, alternate) in examples {
            relations.same_word(side, reference, matched);
            relations.same_word(side, matched, alternate);
        }

        relations.solve(side)
    }

    pub fn word(&self, observation: &Observation) -> u32 {
        let mut word = observation.parity[self.side as usize];

        for (bit, &class) in observation.classes.iter().enumerate() {
            if self.labels[class] {
                word ^= 1 << bit;
            }
        }

        word
    }

    pub fn description(&self) -> Value {
        let set: Vec<_> = (0..CLASSES).filter(|&class| self.labels[class]).collect();

        json!({
            "components": self.components,
            "ones": set,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn equal_encodings_cannot_require_opposite_labels_for_the_same_class() {
        let original = Observation {
            classes: [0; 32],
            parity: [0, 0],
        };
        let inconsistent = Observation {
            classes: [0; 32],
            parity: [0x8000_0000, 0],
        };

        let observations = [(original, inconsistent)];

        assert!(Reader::learn(Side::Left, &observations).is_err());
        assert!(Reader::learn(Side::Right, &observations).is_ok());
    }
}
