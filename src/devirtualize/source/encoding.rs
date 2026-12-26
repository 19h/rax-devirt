//! Share operation definitions on long, straight-line computations. Encode
//! operands as changes from the previous use of the same operation. In
//! particular, a table base used over and over costs a single zero byte.
//! Constants and input indices are immediate values.

use super::{Expression, Route};
use std::collections::HashMap;

#[derive(Default)]
pub(super) struct Plan {
    pub templates: Vec<Expression>,
    pub bytes: Vec<u8>,
}

impl Plan {
    pub fn build(route: &Route) -> Self {
        let mut plan = Self::default();
        let mut indices = HashMap::new();
        let mut previous = Vec::new();

        for &expression in &route.code {
            let template = template(expression);
            let opcode = indices.entry(template).or_insert_with(|| {
                let next = plan.templates.len();
                plan.templates.push(template);
                previous.push([0i64; 3]);

                next
            });
            number(&mut plan.bytes, *opcode as u64);

            match expression {
                Expression::Input(position) => number(&mut plan.bytes, u64::from(position)),
                Expression::Constant(value) => number(&mut plan.bytes, value),
                _ => {
                    let operands = &mut previous[*opcode];

                    for (last, operand) in operands.iter_mut().zip(expression.operands()) {
                        let current = i64::from(operand);
                        let delta = current - *last;
                        let encoded = ((delta << 1) ^ (delta >> 63)) as u64;
                        number(&mut plan.bytes, encoded);
                        *last = current;
                    }
                }
            }
        }

        plan
    }
}

fn template(expression: Expression) -> Expression {
    match expression {
        Expression::Constant(_) => Expression::Constant(0),
        Expression::Input(_) => Expression::Input(0),
        Expression::Unary(op, width, _) => Expression::Unary(op, width, 0),
        Expression::Binary(op, width, ..) => Expression::Binary(op, width, 0, 0),
        Expression::Ternary(op, width, ..) => Expression::Ternary(op, width, 0, 0, 0),
        Expression::Extract { low, width, .. } => Expression::Extract {
            input: 0,
            low,
            width,
        },
        Expression::Concat { shift, .. } => Expression::Concat {
            high: 0,
            low: 0,
            shift,
        },
        Expression::ExtendSign { from, to, .. } => Expression::ExtendSign { input: 0, from, to },
        Expression::Divide { divisor, .. } => Expression::Divide { input: 0, divisor },
        Expression::Lookup { bytes, .. } => Expression::Lookup { address: 0, bytes },
        Expression::Sign { key, .. } => Expression::Sign {
            key,
            data: 0,
            modifier: 0,
        },
        Expression::Float { what, .. } => Expression::Float {
            what,
            operands: [0; 3],
        },
        Expression::Raised { what, .. } => Expression::Raised {
            what,
            operands: [0; 3],
        },
        Expression::Polynomial { op, width, .. } => Expression::Polynomial {
            op,
            width,
            operands: [0; 2],
        },
    }
}

fn number(bytes: &mut Vec<u8>, mut value: u64) {
    while value >= 128 {
        bytes.push(value as u8 | 128);
        value >>= 7;
    }

    bytes.push(value as u8);
}

/// Greedy back-references. The most recent occurrence of a four-byte prefix
/// is enough to share long repeated sequences without a growing search tree.
pub(super) fn compress(input: &[u8]) -> Vec<u8> {
    let mut recent = vec![usize::MAX; 1 << 18];
    let mut encoded = Vec::new();
    let mut start = 0;
    let mut index = 0;

    while index + 4 <= input.len() {
        let prefix = input[index..index + 4].try_into().unwrap();
        let hash = u32::from_le_bytes(prefix).wrapping_mul(0x9e37_79b9);
        let key = (hash >> 14) as usize;
        let previous = std::mem::replace(&mut recent[key], index);

        if previous == usize::MAX || index - previous > u32::MAX as usize {
            index += 1;
            continue;
        }

        let length = input[index..]
            .iter()
            .zip(&input[previous..])
            .take(u32::MAX as usize)
            .take_while(|(left, right)| left == right)
            .count();

        if length <= 5 {
            index += 1;
            continue;
        }

        literals(&mut encoded, &input[start..index]);
        let distance = (index - previous) as u32;
        if length >= 131 {
            encoded.push(u8::MAX);
            encoded.extend((length as u32).to_le_bytes());
        } else {
            encoded.push(128 | (length - 4) as u8);
        }

        encoded.extend(distance.to_le_bytes());
        index += length;
        start = index;
    }

    literals(&mut encoded, &input[start..]);

    encoded
}

fn literals(encoded: &mut Vec<u8>, input: &[u8]) {
    for chunk in input.chunks(128) {
        encoded.push((chunk.len() - 1) as u8);
        encoded.extend_from_slice(chunk);
    }
}
