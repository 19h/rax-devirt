//! Render recovered word expressions with explicit truncations, signed
//! comparisons and sufficient parentheses to preserve evaluation order.

use super::super::{BinOp, Expression, Slot, TerOp, UnOp, Values};
use crate::decimal;
use crate::float::Calculation;
use crate::word::mask;

const OR: u8 = 1;
const AND: u8 = 2;
const COMPARE: u8 = 3;
const BIT_OR: u8 = 4;
const XOR: u8 = 5;
const BIT_AND: u8 = 6;
const SHIFT: u8 = 7;
const ADD: u8 = 8;
const PRODUCT: u8 = 9;
const UNARY: u8 = 10;
const ATOM: u8 = 11;

fn number(value: u64) -> String {
    if value > u64::from(u32::MAX) {
        return format!("{value:#x}");
    }

    value.to_string()
}

fn truncate(width: u8, expression: String, precedence: u8) -> (String, u8) {
    if width == 64 {
        return (expression, precedence);
    }

    (format!("u{width}({expression})"), ATOM)
}

impl Values {
    pub fn text(&self, value: Slot) -> String {
        self.inside(value, 0)
    }

    pub fn predicate(&self, value: Slot) -> String {
        match self.literal(value) {
            Some(0) => "false".into(),
            Some(1) => "true".into(),
            _ => self.text(value),
        }
    }

    fn inside(&self, value: Slot, parent: u8) -> String {
        let (text, precedence) = self.render(value);

        if precedence < parent {
            return format!("({text})");
        }

        text
    }

    fn render(&self, value: Slot) -> (String, u8) {
        if let Some((name, left, right)) = self.extremum(value) {
            let left = self.text(left);
            let right = self.text(right);

            return (format!("{name}({left}, {right})"), ATOM);
        }

        let text = match self[value] {
            Expression::Input(variable) => self.names.get(variable).to_owned(),
            Expression::Constant(constant) => number(constant),
            Expression::Unary(UnOp::Not, 1, input) => return self.negative(input),
            Expression::Unary(UnOp::Not, width, input) => {
                let input = self.inside(input, UNARY);

                return truncate(width, format!("~{input}"), UNARY);
            }
            Expression::Unary(UnOp::Neg, width, input) => {
                let input = self.inside(input, UNARY);

                return truncate(width, format!("-{input}"), UNARY);
            }
            Expression::Unary(operation, width, input) => {
                let name = match operation {
                    UnOp::Ctz => "trailing_zeros",
                    UnOp::Clz => "leading_zeros",
                    UnOp::ParityEven => "even_parity",
                    _ => unreachable!("other unary operations handled above"),
                };

                format!("{name}{}({})", width, self.text(input))
            }
            Expression::Binary(op, width, left, right) => {
                return self.binary(op, width, left, right);
            }
            Expression::Ternary(operation, width, first, second, third) => {
                let name = match operation {
                    TerOp::Ite => "select".into(),
                    TerOp::DivQU => format!("unsigned_quotient{width}"),
                    TerOp::DivRU => format!("unsigned_remainder{width}"),
                    TerOp::DivQS => format!("signed_quotient{width}"),
                    TerOp::DivRS => format!("signed_remainder{width}"),
                };
                let test = self.text(first);
                let yes = self.text(second);
                let no = self.text(third);

                format!("{name}({test}, {yes}, {no})")
            }
            Expression::Extract {
                input,
                low,
                width: 1,
            } => {
                format!("bit({}, {low})", self.text(input))
            }
            Expression::Extract {
                input,
                low: 0,
                width,
            } => {
                format!("u{width}({})", self.text(input))
            }
            Expression::Extract { input, low, width } if low + width == 64 => {
                let input = self.inside(input, ADD + 1);

                return (format!("{input} >> {low}"), SHIFT);
            }
            Expression::Extract { input, low, width } => {
                format!("bits({}, {low}, {width})", self.text(input))
            }
            Expression::Concat { high, low, shift } => {
                let high = self.text(high);
                let low = self.text(low);

                format!("concat({high}, {low}, {shift})")
            }
            Expression::ExtendSign { input, from, to } => {
                format!("u{to}(i{from}({}))", self.text(input))
            }
            Expression::Divide { input, divisor } => {
                let input = self.inside(input, PRODUCT);

                return (format!("{input} / {divisor}"), PRODUCT);
            }
            Expression::Lookup { address, bytes } => {
                format!("load{}({})", bytes * 8, self.text(address))
            }
            Expression::Sign {
                key,
                data,
                modifier,
            } => {
                let data = self.text(data);
                let modifier = self.text(modifier);

                format!("hash_{key}({data}, {modifier})")
            }
            Expression::Float { what, operands } => {
                let name = decimal::name(what);
                let operands = self.float_operands(what, operands);

                format!("{name}({operands})")
            }
            Expression::Raised { what, operands } => {
                let name = decimal::name(what);
                let operands = self.float_operands(what, operands);

                format!("flags_{name}({operands})")
            }
            Expression::Polynomial {
                op,
                width,
                operands,
            } => {
                let name = op.name();
                let [left, right] = operands.map(|operand| self.text(operand));

                match op.is_product() {
                    true => format!("{name}{width}({left}, {right})"),
                    false => format!("{name}({left})"),
                }
            }
        };

        (text, ATOM)
    }

    /// The operands of a floating-point operation. Finite numbers are decimal.
    fn float_operands(&self, what: Calculation, operands: [Slot; 3]) -> String {
        let mut written = Vec::new();

        for (n, operand) in operands.into_iter().take(what.operands()).enumerate() {
            let format = decimal::operand_format(what, n);
            let text = match (format, self.literal(operand)) {
                (Some(format), Some(bits)) if decimal::is_finite(format, bits) => {
                    decimal::text(format, bits)
                }
                _ => self.text(operand),
            };

            written.push(text);
        }

        written.join(", ")
    }

    fn negative(&self, input: Slot) -> (String, u8) {
        if let Expression::Binary(BinOp::Or, 1, left, right) = self[input]
            && let Some(range) = self.excluded_endpoints(left, right)
        {
            return (range, COMPARE);
        }

        if let Expression::Binary(op, width, left, right) = self[input]
            && matches!(op, BinOp::Eq | BinOp::Slt | BinOp::Ult)
        {
            return self.comparison(op, width, left, right, false);
        }

        (format!("!{}", self.inside(input, UNARY)), UNARY)
    }

    /// Keep the exact selector width visible in an inclusive interval.
    /// For an unsigned word, excluding zero is the same as requiring one
    /// or more.
    fn excluded_endpoints(&self, left: Slot, right: Slot) -> Option<String> {
        for (lower_test, upper_test) in [(left, right), (right, left)] {
            let Expression::Binary(BinOp::Ult, _, bound, word) = self[upper_test] else {
                continue;
            };
            let lower = match self[lower_test] {
                Expression::Binary(BinOp::Ult, _, candidate, start) if candidate == word => {
                    self.inside(start, COMPARE + 1)
                }
                Expression::Binary(BinOp::Eq, _, first, second)
                    if (first == word && self.literal(second) == Some(0))
                        || (second == word && self.literal(first) == Some(0)) =>
                {
                    "1".into()
                }
                _ => continue,
            };
            let value = self.inside(word, COMPARE + 1);
            let upper = self.inside(bound, COMPARE + 1);

            return Some(format!("{value} in {lower}..={upper}"));
        }

        None
    }

    fn binary(&self, op: BinOp, width: u8, left: Slot, right: Slot) -> (String, u8) {
        let (symbol, precedence) = match op {
            BinOp::Eq | BinOp::Slt | BinOp::Ult => {
                return self.comparison(op, width, left, right, true);
            }
            BinOp::And if width == 1 => ("&&", AND),
            BinOp::Or if width == 1 => ("||", OR),
            BinOp::And => ("&", BIT_AND),
            BinOp::Or => ("|", BIT_OR),
            BinOp::Xor => ("^", XOR),
            BinOp::Add => ("+", ADD),
            BinOp::Sub => ("-", ADD),
            BinOp::Mul => ("*", PRODUCT),
            BinOp::Shl => ("<<", SHIFT),
            BinOp::Lshr => (">>", SHIFT),
            BinOp::MulHiU | BinOp::MulHiS | BinOp::Ashr => {
                let name = match op {
                    BinOp::MulHiS => "high_signed_product",
                    BinOp::MulHiU => "high_unsigned_product",
                    _ => "arithmetic_shift",
                };
                let left = self.text(left);
                let right = self.text(right);

                return (format!("{name}{width}({left}, {right})"), ATOM);
            }
        };

        if op == BinOp::Add
            && let Some(number) = self.literal(right)
            && number > mask(width) / 2
        {
            let left = self.inside(left, ADD);
            let magnitude = number.wrapping_neg() & mask(width);

            return truncate(width, format!("{left} - {magnitude}"), ADD);
        }

        let left = if precedence == SHIFT {
            self.inside(left, ADD + 1)
        } else {
            self.inside(left, precedence)
        };
        let right = self.inside(right, precedence + 1);
        let expression = format!("{left} {symbol} {right}");

        match op {
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Shl => {
                truncate(width, expression, precedence)
            }
            _ => (expression, precedence),
        }
    }

    fn comparison(
        &self,
        op: BinOp,
        width: u8,
        left: Slot,
        right: Slot,
        positive: bool,
    ) -> (String, u8) {
        let reverse = self.literal(left).is_some() && self.literal(right).is_none();
        let symbol = match (op, positive, reverse) {
            (BinOp::Eq, true, _) => "==",
            (BinOp::Eq, false, _) => "!=",
            (_, true, false) => "<",
            (_, false, false) => ">=",
            (_, true, true) => ">",
            (_, false, true) => "<=",
        };
        let operand = |value| {
            if op == BinOp::Slt {
                return self.signed(value, width);
            }

            self.inside(value, COMPARE + 1)
        };
        let (left, right) = if reverse {
            (operand(right), operand(left))
        } else {
            (operand(left), operand(right))
        };

        (format!("{left} {symbol} {right}"), COMPARE)
    }

    fn signed(&self, value: Slot, width: u8) -> String {
        match self[value] {
            Expression::Constant(value) => crate::word::sext64(value, width).to_string(),
            Expression::Extract {
                input,
                low: 0,
                width: bits,
            } if width == bits => {
                format!("i{width}({})", self.text(input))
            }
            _ => format!("i{width}({})", self.text(value)),
        }
    }

    pub fn assignment(&self, destination: Slot, expression: Slot) -> String {
        let name = self.names.get(destination);

        if let Expression::Binary(op, 64, left, right) = self[expression] {
            match op {
                BinOp::Add if left == destination => {
                    return format!("{name} += {}", self.text(right));
                }
                BinOp::Add if right == destination => {
                    return format!("{name} += {}", self.text(left));
                }
                BinOp::Sub if left == destination => {
                    return format!("{name} -= {}", self.text(right));
                }
                BinOp::Mul if left == destination => {
                    return format!("{name} *= {}", self.text(right));
                }
                BinOp::Sub => {
                    if let Expression::Binary(BinOp::Add, 64, first, second) = self[left]
                        && second == destination
                    {
                        let lhs = self.inside(first, ADD);
                        let rhs = self.inside(right, ADD + 1);

                        return format!("{name} += {lhs} - {rhs}");
                    }
                }
                _ => {}
            }
        }

        format!("{name} = {}", self.text(expression))
    }
}
