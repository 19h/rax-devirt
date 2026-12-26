//! Rust expressions shared by direct output and large straight-line plans.
//! Slot values are unsigned, masked u64 words, just as in the term evaluator.

use super::Expression;
use crate::environment::KeyName;
use crate::float::Calculation;
use crate::word::{BinOp, TerOp, UnOp, mask};

pub(super) fn render(expression: Expression, arguments: &[&str], indent: &str) -> String {
    let first = arguments[0];

    match expression {
        Expression::Unary(op, width, _) => unary(op, width, first),
        Expression::Binary(op, width, ..) => binary(op, width, first, arguments[1]),
        Expression::Ternary(TerOp::Ite, ..) => {
            let yes = arguments[1];
            let no = arguments[2];

            format!(
                "if {first} != 0 {{
{indent}    {yes}
{indent}}} else {{
{indent}    {no}
{indent}}}"
            )
        }
        Expression::Ternary(op, width, ..) => {
            let middle = arguments[1];
            let last = arguments[2];

            format!("word::ter(word::TerOp::{op:?}, {width}, {first}, {middle}, {last})")
        }
        Expression::Extract { low, width, .. } => {
            if low == 0 {
                return format!("{first} & {:#x}", mask(width));
            }

            let shifted = format!("{first} >> {low}");

            truncate(shifted, width)
        }
        Expression::Concat { shift, .. } => {
            let low = arguments[1];

            format!("({first} << {shift}) | {low}")
        }
        Expression::ExtendSign { from, to, .. } => {
            let value = signed(first, from);

            truncate(format!("{value} as u64"), to)
        }
        Expression::Divide { divisor, .. } => format!("{first} / {divisor}"),
        Expression::Lookup { bytes, .. } => format!("lookup({first}, {bytes})?"),
        Expression::Sign { key, .. } => {
            let modifier = arguments[1];
            let key = key_constant(key);

            format!("signature::hash({first}, {modifier}, {key}.0, {key}.1)")
        }
        Expression::Float { what, .. } => float("value", what, arguments),
        Expression::Raised { what, .. } => {
            let raised = float("raised", what, arguments);

            format!("u64::from({raised})")
        }
        Expression::Polynomial { op, width, .. } => {
            let last = arguments.get(1).copied().unwrap_or("0");

            format!("polynomial::value(polynomial::PolynomialOp::{op:?}, {width}, {first}, {last})")
        }
        Expression::Input(_) | Expression::Constant(_) => unreachable!("leaves are bound directly"),
    }
}

/// A call of one of the functions in [`crate::float`]. An operand that is not
/// used is 0.
fn float(function: &str, what: Calculation, arguments: &[&str]) -> String {
    let Calculation { op, format, mode } = what;
    let mode = mode.0;
    let [first, second, third] = [0, 1, 2].map(|n| arguments.get(n).copied().unwrap_or("0"));

    format!(
        "float::{function}(float::FloatOp::{op:?}, float::Format::{format:?}, \
         float::Mode({mode}), {first}, {second}, {third})"
    )
}

/// The name of the constant that holds both halves of a key.
pub(super) fn key_constant(key: KeyName) -> String {
    format!("KEY_{}", key.name().to_ascii_uppercase())
}

fn truncate(value: String, width: u8) -> String {
    if width == 64 {
        return value;
    }

    format!("({value}) & {:#x}", mask(width))
}

fn signed(value: &str, width: u8) -> String {
    match width {
        8 | 16 | 32 | 64 => format!("({value} as i{width})"),
        _ => format!("word::sext64({value}, {width})"),
    }
}

fn unary(op: UnOp, width: u8, value: &str) -> String {
    match op {
        UnOp::Not => truncate(format!("!{value}"), width),
        UnOp::Neg => truncate(format!("{value}.wrapping_neg()"), width),
        _ => format!("word::un(word::UnOp::{op:?}, {width}, {value})"),
    }
}

fn binary(op: BinOp, width: u8, left: &str, right: &str) -> String {
    match op {
        BinOp::Add => truncate(format!("{left}.wrapping_add({right})"), width),
        BinOp::Sub => truncate(format!("{left}.wrapping_sub({right})"), width),
        BinOp::Mul => truncate(format!("{left}.wrapping_mul({right})"), width),
        BinOp::And => format!("{left} & {right}"),
        BinOp::Or => format!("{left} | {right}"),
        BinOp::Xor => format!("{left} ^ {right}"),
        BinOp::Eq => format!("u64::from({left} == {right})"),
        BinOp::Ult => format!("u64::from({left} < {right})"),
        BinOp::Slt => {
            let left = signed(left, width);
            let right = signed(right, width);

            format!("u64::from({left} < {right})")
        }
        _ => format!("word::bin(word::BinOp::{op:?}, {width}, {left}, {right})"),
    }
}
