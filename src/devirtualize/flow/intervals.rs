//! Adjacent equality tests often accumulate in path guards. Merge them
//! only when their union is one interval of the same unsigned word.
//! Keep any unrelated terms in the conjunction or disjunction.

use super::{BinOp, Expression, Slot, UnOp, Values};

#[derive(Clone, Copy)]
struct Interval {
    word: Slot,
    low: u64,
    high: u64,
}

impl Interval {
    fn union(self, other: Self) -> Option<Self> {
        if self.word != other.word {
            return None;
        }

        let last_start = self.low.max(other.low);
        let first_end = self.high.min(other.high);

        if last_start > first_end.saturating_add(1) {
            return None;
        }

        Some(Self {
            word: self.word,
            low: self.low.min(other.low),
            high: self.high.max(other.high),
        })
    }

    fn emit(self, values: &mut Values, included: bool) -> Slot {
        let low = values.constant(self.low);
        let high = values.constant(self.high);
        let before = values.intern(Expression::Binary(BinOp::Ult, 64, self.word, low));
        let after = values.intern(Expression::Binary(BinOp::Ult, 64, high, self.word));
        let outside = values.intern(Expression::Binary(BinOp::Or, 1, before, after));

        if included {
            values.not(outside)
        } else {
            outside
        }
    }
}

impl Values {
    /// Disjunctions collect included values. Conjunctions collect excluded
    /// values by the same union law after negating both tests.
    fn interval(&self, slot: Slot, included: bool) -> Option<Interval> {
        let (term, positive) = match self[slot] {
            Expression::Unary(UnOp::Not, 1, inner) => (inner, !included),
            _ => (slot, included),
        };

        if positive {
            let Expression::Binary(BinOp::Eq, _, left, right) = self[term] else {
                return None;
            };
            let (word, point) = match self.literal(left) {
                Some(number) => (right, number),
                None => (left, self.literal(right)?),
            };

            return Some(Interval {
                word,
                low: point,
                high: point,
            });
        }

        let Expression::Binary(BinOp::Or, 1, before, after) = self[term] else {
            return None;
        };
        let Expression::Binary(BinOp::Ult, _, word, low) = self[before] else {
            return None;
        };
        let Expression::Binary(BinOp::Ult, _, high, same) = self[after] else {
            return None;
        };
        let low = self.literal(low)?;
        let high = self.literal(high)?;

        (word == same && low <= high).then_some(Interval { word, low, high })
    }

    pub fn merge_intervals(&mut self, op: BinOp, left: Slot, right: Slot) -> Option<Slot> {
        let included = op == BinOp::Or;

        for (root, rest) in [(left, right), (right, left)] {
            let Some(first) = self.interval(root, included) else {
                continue;
            };

            if let Some(second) = self.interval(rest, included)
                && let Some(range) = first.union(second)
            {
                return Some(range.emit(self, included));
            }

            // In a right- or left-associated sequence the last term can
            // be a different predicate. Merge across that final junction.
            let Expression::Binary(inner, 1, a, b) = self[rest] else {
                continue;
            };

            if inner != op {
                continue;
            }

            for (candidate, remaining) in [(a, b), (b, a)] {
                if let Some(second) = self.interval(candidate, included)
                    && let Some(range) = first.union(second)
                {
                    let joined = range.emit(self, included);
                    let combined = Expression::Binary(op, 1, joined, remaining);

                    return Some(self.intern(combined));
                }
            }
        }

        None
    }
}
