//! Facts local to a dominated region. Only tests in the recovered program
//! can establish a bound. In particular a declaration alone cannot remove
//! a runtime test or a truncation.

use super::{BinOp, Expression, Slot, UnOp, Values};
use crate::word;
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Default)]
pub(super) struct Facts {
    truth: FxHashMap<Slot, bool>,
    lower: FxHashMap<Slot, u64>,
    upper: FxHashMap<Slot, u64>,
}

impl Facts {
    pub fn minimum(&self, value: Slot) -> u64 {
        self.lower.get(&value).copied().unwrap_or(0)
    }

    pub fn maximum(&self, values: &Values, value: Slot) -> u64 {
        let natural = values.maximum(value);
        let upper = self.upper.get(&value).copied().unwrap_or(natural);
        let (input, width) = match values[value] {
            Expression::Extract {
                input,
                low: 0,
                width,
            } => (input, width),
            _ => (value, 64),
        };
        let sign_bit = Expression::Extract {
            input,
            low: width - 1,
            width: 1,
        };

        if width > 1
            && let Some(sign) = values.find(sign_bit)
            && self.truth.get(&sign) == Some(&false)
        {
            return upper.min(word::mask(width - 1));
        }

        upper.min(natural)
    }

    fn at_least(&mut self, value: Slot, minimum: u64) {
        let lower = self.lower.entry(value).or_default();
        *lower = (*lower).max(minimum);
    }

    fn at_most(&mut self, value: Slot, maximum: u64) {
        let upper = self.upper.entry(value).or_insert(maximum);
        *upper = (*upper).min(maximum);
    }

    pub fn assume(&mut self, values: &Values, condition: Slot, holds: bool) {
        self.truth.insert(condition, holds);

        for (term, positive) in factors(values, condition, holds) {
            self.truth.insert(term, positive);

            match values[term] {
                Expression::Binary(BinOp::Ult, _, left, right) if positive => {
                    let min = self.minimum(left).saturating_add(1);
                    let max = self.maximum(values, right).saturating_sub(1);
                    self.at_least(right, min);
                    self.at_most(left, max);
                }
                Expression::Binary(BinOp::Ult, _, left, right) => {
                    self.at_least(left, self.minimum(right));
                    self.at_most(right, self.maximum(values, left));
                }
                Expression::Binary(BinOp::Eq, _, left, right) => {
                    for (word, other) in [(left, right), (right, left)] {
                        if let Some(number) = values.literal(other) {
                            if positive {
                                self.at_least(word, number);
                                self.at_most(word, number);
                            } else if number == 0 {
                                self.at_least(word, 1);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn simplify(&self, values: &mut Values, roots: &[Slot]) -> Vec<Slot> {
        if self.truth.is_empty() {
            return roots.to_vec();
        }

        let mut simplified = FxHashMap::default();

        for original in values.live(roots.iter().copied()) {
            let expression = values[original].map_operands(|input| simplified[&input]);
            let current = values.intern(expression);
            let value = self.reduce(values, current);

            simplified.insert(original, value);
        }

        roots.iter().map(|root| simplified[root]).collect()
    }

    fn reduce(&self, values: &mut Values, value: Slot) -> Slot {
        if let Some(&known) = self.truth.get(&value) {
            return values.constant(u64::from(known));
        }

        match values[value] {
            Expression::Extract { input, low, width } => {
                let maximum = self.maximum(values, input);

                if maximum >> low == 0 {
                    return values.constant(0);
                }

                if low == 0 && maximum <= word::mask(width) {
                    return input;
                }
            }
            Expression::Binary(BinOp::Ult, _, left, right) => {
                if self.maximum(values, left) < self.minimum(right) {
                    return values.constant(1);
                }

                if self.minimum(left) >= self.maximum(values, right) {
                    return values.constant(0);
                }
            }
            _ => {}
        }

        value
    }
}

/// A conjunction and the negation of the opposite disjunction have
/// identical factors, even if they came from different transfer graphs.
fn factors(values: &Values, root: Slot, holds: bool) -> Vec<(Slot, bool)> {
    let mut pending = vec![(root, holds)];
    let mut seen = FxHashSet::default();
    let mut result = Vec::new();

    while let Some((value, positive)) = pending.pop() {
        if !seen.insert((value, positive)) {
            continue;
        }

        match values[value] {
            Expression::Unary(UnOp::Not, 1, child) => pending.push((child, !positive)),
            Expression::Binary(op, 1, left, right)
                if (positive && op == BinOp::And) || (!positive && op == BinOp::Or) =>
            {
                pending.push((right, positive));
                pending.push((left, positive));
            }
            _ => result.push((value, positive)),
        }
    }

    result.sort_unstable();
    result.dedup();

    result
}

pub(super) fn complementary(values: &Values, left: Slot, right: Slot) -> bool {
    factors(values, left, true) == factors(values, right, false)
        || factors(values, left, false) == factors(values, right, true)
}
