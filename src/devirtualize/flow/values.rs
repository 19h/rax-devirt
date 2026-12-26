//! Share expressions between different transfers. Exact structural equality
//! lets the builder recognize complementary routes and check a re-rolled loop
//! by expanding it back to every original output expression.

use super::names::Names;
use super::{BinOp, Expression, Slot, TerOp, Test, UnOp};
use crate::float::Calculation;
use crate::word;
use rustc_hash::{FxHashMap, FxHashSet};
use std::ops::Index;

#[derive(Clone, Default)]
pub(super) struct Values {
    nodes: Vec<Expression>,
    ids: FxHashMap<Expression, Slot>,
    maxima: Vec<u64>,
    expanded: Vec<u16>,
    pub names: Names,
    pub decisions: usize,
}

impl Index<Slot> for Values {
    type Output = Expression;

    fn index(&self, index: Slot) -> &Expression {
        &self.nodes[index as usize]
    }
}

impl Values {
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn test(&mut self, value: Slot) -> Test {
        let id = self.decisions;
        self.decisions += 1;

        Test { id, value }
    }

    pub fn maximum(&self, value: Slot) -> u64 {
        self.maxima[value as usize]
    }

    /// The cost of inlining a DAG as a tree can grow exponentially.
    /// Saturation is sufficient because only small costs qualify.
    pub fn short(&self, value: Slot) -> bool {
        self.expanded[value as usize] <= 24
    }

    pub fn variable(&mut self, preferred: &str) -> Slot {
        self.variable_bounded(preferred, u64::MAX)
    }

    pub fn variable_bounded(&mut self, preferred: &str, max: u64) -> Slot {
        let slot = self.len() as Slot;
        self.names.assign(slot, preferred);
        self.nodes.push(Expression::Input(slot));
        self.maxima.push(max);
        self.expanded.push(1);

        slot
    }

    pub fn is_leaf(&self, slot: Slot) -> bool {
        matches!(self[slot], Expression::Input(_) | Expression::Constant(_))
    }

    pub fn literal(&self, slot: Slot) -> Option<u64> {
        match self[slot] {
            Expression::Constant(value) => Some(value),
            _ => None,
        }
    }

    pub fn find(&self, expression: Expression) -> Option<Slot> {
        self.ids.get(&expression).copied()
    }

    pub fn constant(&mut self, value: u64) -> Slot {
        self.intern(Expression::Constant(value))
    }

    pub fn not(&mut self, condition: Slot) -> Slot {
        self.intern(Expression::Unary(UnOp::Not, 1, condition))
    }

    pub fn and(&mut self, left: Slot, right: Slot) -> Slot {
        self.intern(Expression::Binary(BinOp::And, 1, left, right))
    }

    pub fn condition(&mut self, slot: Slot, expected: u64) -> Slot {
        if self.maximum(slot) <= 1 {
            match expected {
                0 => return self.not(slot),
                1 => return slot,
                _ => return self.constant(0),
            }
        }

        let other = self.constant(expected);

        self.intern(Expression::Binary(BinOp::Eq, 64, slot, other))
    }

    pub fn selection(&self, slot: Slot) -> Option<(Slot, Slot, Slot)> {
        let Expression::Ternary(TerOp::Ite, _, test, yes, no) = self[slot] else {
            return None;
        };

        Some((test, yes, no))
    }

    /// Visit each dependency once in operand order. This also handles a
    /// chain with thousands of terms without recursion on the host stack.
    pub fn live(&self, roots: impl IntoIterator<Item = Slot>) -> Vec<Slot> {
        let mut pending: Vec<_> = roots.into_iter().collect();
        let mut seen = FxHashSet::default();
        let mut needed = Vec::new();

        while let Some(slot) = pending.pop() {
            if seen.insert(slot) {
                pending.extend(self[slot].operands());
                needed.push(slot);
            }
        }

        needed.sort_unstable();

        needed
    }

    pub fn uses(&self, root: Slot, source: Slot) -> bool {
        if root < source {
            return false;
        }

        self.live([root]).binary_search(&source).is_ok()
    }

    /// Simultaneous substitution. A replacement can refer to an older
    /// version of the very value being replaced.
    pub fn substitute(&mut self, roots: &[Slot], changes: &[(Slot, Slot)]) -> Vec<Slot> {
        let mut rewritten: FxHashMap<_, _> = changes.iter().copied().collect();

        for slot in self.live(roots.iter().copied()) {
            if !rewritten.contains_key(&slot) {
                let expression = self[slot].map_operands(|input| rewritten[&input]);
                let value = self.intern(expression);
                rewritten.insert(slot, value);
            }
        }

        roots.iter().map(|root| rewritten[root]).collect()
    }

    pub fn intern(&mut self, expression: Expression) -> Slot {
        if let Expression::Input(slot) = expression {
            return slot;
        }

        // A select copies an already zero-extended value. Different users
        // can read the same choice at different widths or negate its test.
        // Share that decision without changing the widths of its operands.
        let expression = match expression {
            Expression::Ternary(TerOp::Ite, _, test, yes, no) => match self[test] {
                Expression::Unary(UnOp::Not, 1, positive) => {
                    Expression::Ternary(TerOp::Ite, 64, positive, no, yes)
                }
                _ => Expression::Ternary(TerOp::Ite, 64, test, yes, no),
            },
            other => other,
        };

        if let Some(&known) = self.ids.get(&expression) {
            return known;
        }

        if let Some(value) = self.identity(expression) {
            return value;
        }

        let slot = self.nodes.len() as Slot;
        let upper = self.upper_bound(expression);
        let weight = expression.operands().fold(1_u16, |size, operand| {
            size.saturating_add(self.expanded[operand as usize])
        });
        self.nodes.push(expression);
        self.maxima.push(upper);
        self.expanded.push(weight);
        self.ids.insert(expression, slot);

        slot
    }

    fn upper_bound(&self, expression: Expression) -> u64 {
        match expression {
            Expression::Input(input) => self.maximum(input),
            Expression::Constant(value) => value,
            Expression::Unary(op, width, _) => word::mask(op.result_width(width)),
            Expression::Binary(op, width, ..) => word::mask(op.result_width(width)),
            Expression::Ternary(TerOp::Ite, _, _, yes, no) => {
                self.maximum(yes).max(self.maximum(no))
            }
            Expression::Ternary(_, width, ..) | Expression::Extract { width, .. } => {
                word::mask(width)
            }
            Expression::Concat { .. } | Expression::Sign { .. } => u64::MAX,
            Expression::ExtendSign { to, .. } => word::mask(to),
            Expression::Float { what, .. } => word::mask(what.op.result_width(what.format)),
            Expression::Raised { .. } => word::mask(8),
            Expression::Polynomial { width, .. } => word::mask(width),
            Expression::Divide { input, divisor } => self.maximum(input) / divisor,
            Expression::Lookup { bytes, .. } => word::mask(bytes * 8),
        }
    }

    /// These identities apply to canonical, zero-extended word values.
    /// No declared input range is assumed to hold during simplification.
    fn identity(&mut self, expression: Expression) -> Option<Slot> {
        match expression {
            Expression::Unary(UnOp::Not, width, input) => match self[input] {
                Expression::Unary(UnOp::Not, inner, value) if inner == width => Some(value),
                Expression::Constant(value) => Some(self.constant(!value & word::mask(width))),
                _ => None,
            },
            Expression::Binary(op, width, left, right) => {
                self.binary_identity(op, width, left, right)
            }
            Expression::Ternary(TerOp::Ite, _, test, yes, no) => {
                if yes == no || self.literal(test) == Some(1) {
                    return Some(yes);
                }

                if self.literal(test) == Some(0) {
                    return Some(no);
                }

                // if x == y { x } else { y } always yields y.
                if let Expression::Binary(BinOp::Eq, _, left, right) = self[test]
                    && ((left == yes && right == no) || (left == no && right == yes))
                {
                    return Some(no);
                }

                None
            }
            Expression::Extract { input, low, width } => {
                if low == 0 && self.maximum(input) <= word::mask(width) {
                    return Some(input);
                }

                if self.maximum(input) >> low == 0 {
                    return Some(self.constant(0));
                }

                let number = self.literal(input)?;

                Some(self.constant(word::extract(number, low, width)))
            }
            _ => None,
        }
    }

    fn binary_identity(&mut self, op: BinOp, width: u8, left: Slot, right: Slot) -> Option<Slot> {
        let first = self.literal(left);
        let second = self.literal(right);

        if let (Some(a), Some(b)) = (first, second) {
            return Some(self.constant(word::bin(op, width, a, b)));
        }

        if left == right {
            match op {
                BinOp::Eq => return Some(self.constant(1)),
                BinOp::Ult | BinOp::Slt | BinOp::Sub | BinOp::Xor => return Some(self.constant(0)),
                BinOp::And | BinOp::Or => return Some(left),
                _ => {}
            }
        }

        if width == 1
            && matches!(op, BinOp::Or | BinOp::And)
            && let Some(joined) = self.merge_intervals(op, left, right)
        {
            return Some(joined);
        }

        match (op, first, second) {
            (BinOp::Add | BinOp::Or | BinOp::Xor, Some(0), _) => Some(right),
            (BinOp::Add | BinOp::Or | BinOp::Xor | BinOp::Sub, _, Some(0)) => Some(left),
            (BinOp::Mul, Some(1), _) => Some(right),
            (BinOp::Mul, _, Some(1)) => Some(left),
            (BinOp::And | BinOp::Mul, Some(0), _) => Some(left),
            (BinOp::And | BinOp::Mul, _, Some(0)) => Some(right),
            (BinOp::And, Some(value), _) if value == word::mask(width) => Some(right),
            (BinOp::And, _, Some(value)) if value == word::mask(width) => Some(left),
            (BinOp::Or, Some(value), _) if value == word::mask(width) => Some(left),
            (BinOp::Or, _, Some(value)) if value == word::mask(width) => Some(right),
            _ => None,
        }
    }
}

/// An operand that the operation does not use stays the same as the first.
fn map_float(
    what: Calculation,
    operands: [Slot; 3],
    mut map: impl FnMut(Slot) -> Slot,
) -> [Slot; 3] {
    let mut mapped = [map(operands[0]); 3];

    for n in 1..what.operands() {
        mapped[n] = map(operands[n]);
    }

    mapped
}

impl Expression {
    /// Apply a map to operands, preserving widths, immediates and operation.
    pub(super) fn map_operands(self, mut map: impl FnMut(Slot) -> Slot) -> Self {
        match self {
            Self::Input(_) | Self::Constant(_) => self,
            Self::Unary(op, width, input) => Self::Unary(op, width, map(input)),
            Self::Binary(op, width, left, right) => Self::Binary(op, width, map(left), map(right)),
            Self::Ternary(op, width, first, second, third) => {
                Self::Ternary(op, width, map(first), map(second), map(third))
            }
            Self::Extract { input, low, width } => Self::Extract {
                input: map(input),
                low,
                width,
            },
            Self::Concat { high, low, shift } => Self::Concat {
                high: map(high),
                low: map(low),
                shift,
            },
            Self::ExtendSign { input, from, to } => Self::ExtendSign {
                input: map(input),
                from,
                to,
            },
            Self::Divide { input, divisor } => Self::Divide {
                input: map(input),
                divisor,
            },
            Self::Lookup { address, bytes } => Self::Lookup {
                address: map(address),
                bytes,
            },
            Self::Sign {
                key,
                data,
                modifier,
            } => Self::Sign {
                key,
                data: map(data),
                modifier: map(modifier),
            },
            Self::Float { what, operands } => Self::Float {
                what,
                operands: map_float(what, operands, map),
            },
            Self::Raised { what, operands } => Self::Raised {
                what,
                operands: map_float(what, operands, map),
            },
            Self::Polynomial {
                op,
                width,
                operands,
            } => Self::Polynomial {
                op,
                width,
                operands: operands.map(map),
            },
        }
    }
}
