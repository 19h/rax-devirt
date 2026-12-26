//! Floating-point arithmetic in questions to z3.
//!
//! The usual operations become those of z3's theory of floating-point numbers.
//! That theory has a single NaN, so which NaN a result is gets written down
//! here, case by case. Comparisons need no theory, because the order of the
//! numbers is that of their bits.
//!
//! z3 has nothing for some other results, such as estimates, exceptions, and
//! all arithmetic for which a tiny number counts as zero. [`Floats::encode`]
//! leaves those to its caller.

use super::is_one;
use crate::float::{Calculation, FloatOp, Format, Mode};
use crate::term::TermId;
use crate::word::{UnOp, mask};
use rustc_hash::FxHashMap;
use z3::Sort;
use z3::ast::{BV, Bool, Float, RoundingMode};

/// An operand: which term it is, its bits, and its value if it is a constant.
pub(super) struct Operand {
    pub term: TermId,
    pub bits: BV,
    pub constant: Option<u64>,
}

/// The numbers of one question.
#[derive(Default)]
pub(super) struct Floats {
    /// The number that the bits of a term stand for.
    numbers: FxHashMap<(TermId, Format), Float>,
    /// What z3 has to know about the variables among them. Each fact can be
    /// satisfied whatever the bits are, so it excludes no assignment.
    facts: Vec<Bool>,
    variables: usize,
}

/// Bits of the exponent and of the significand with its hidden bit.
fn sizes(format: Format) -> (u32, u32) {
    match format {
        Format::Half => (5, 11),
        Format::Brain => (8, 8),
        Format::Single => (8, 24),
        Format::Double => (11, 53),
    }
}

fn sort(format: Format) -> Sort {
    let (exponent, significand) = sizes(format);

    Sort::float(exponent, significand)
}

fn word(format: Format, value: u64) -> BV {
    BV::from_u64(value, format.width().into())
}

fn sign_bit(format: Format) -> u64 {
    1 << (format.width() - 1)
}

fn infinity(format: Format) -> u64 {
    let (_, significand) = sizes(format);

    (sign_bit(format) - 1) >> (significand - 1) << (significand - 1)
}

/// The bit that a quiet NaN has and a signaling one does not.
fn quiet_bit(format: Format) -> u64 {
    let (_, significand) = sizes(format);

    1 << (significand - 2)
}

fn default_nan(format: Format) -> u64 {
    infinity(format) | quiet_bit(format)
}

/// The bits without the sign.
fn magnitude(bits: &BV, format: Format) -> BV {
    bits.bvand(word(format, sign_bit(format) - 1))
}

fn is_nan(bits: &BV, format: Format) -> Bool {
    magnitude(bits, format).bvugt(word(format, infinity(format)))
}

fn is_infinite(bits: &BV, format: Format) -> Bool {
    magnitude(bits, format).eq(word(format, infinity(format)))
}

fn is_zero(bits: &BV, format: Format) -> Bool {
    magnitude(bits, format).eq(word(format, 0))
}

fn is_negative(bits: &BV, format: Format) -> Bool {
    let highest = u32::from(format.width()) - 1;

    is_one(&bits.extract(highest, highest))
}

fn is_signaling(bits: &BV, format: Format) -> Bool {
    let is_quiet = bits.bvand(word(format, quiet_bit(format)));
    let is_not_quiet = is_quiet.eq(word(format, 0));

    Bool::and(&[is_nan(bits, format), is_not_quiet])
}

fn is_senseless_product(x: &BV, y: &BV, format: Format) -> Bool {
    let first = [is_infinite(x, format), is_zero(y, format)];
    let second = [is_zero(x, format), is_infinite(y, format)];

    Bool::or(&[Bool::and(&first), Bool::and(&second)])
}

/// The bits, or a zero with the same sign for a tiny number that counts as one.
fn effective(bits: &BV, format: Format, mode: Mode) -> BV {
    let flush = match format {
        Format::Half => Mode::FLUSH_HALF,
        _ => Mode::FLUSH,
    };

    if mode.0 & flush == 0 {
        return bits.clone();
    }

    let (_, significand) = sizes(format);
    let smallest_normal = word(format, 1 << (significand - 1));
    let is_tiny = magnitude(bits, format).bvult(smallest_normal);
    let zero = bits.bvand(word(format, sign_bit(format)));

    is_tiny.ite(&zero, bits)
}

/// The quiet NaN of the format `to` that a NaN of the format `from` becomes.
fn quieted(bits: &BV, from: Format, to: Format, mode: Mode) -> BV {
    if mode.0 & Mode::DEFAULT_NAN != 0 {
        return word(to, default_nan(to));
    }

    let (from_bits, to_bits) = (sizes(from).1 - 1, sizes(to).1 - 1);
    let fraction = bits.extract(from_bits - 1, 0);
    let fraction = match to_bits >= from_bits {
        true if to_bits == from_bits => fraction,
        true => fraction.concat(BV::from_u64(0, to_bits - from_bits)),
        false => fraction.extract(from_bits - 1, from_bits - to_bits),
    };
    let fraction = fraction.zero_ext(u32::from(to.width()) - to_bits);
    let sign = is_negative(bits, from).ite(&word(to, sign_bit(to)), &word(to, 0));

    sign.bvor(word(to, default_nan(to))).bvor(fraction)
}

/// The NaN that is the result if one of the operands is a NaN: the first
/// signaling one, or else the first. The default one if none is.
fn chosen_nan(operands: &[&BV], format: Format, mode: Mode) -> BV {
    let mut chosen = word(format, default_nan(format));

    for bits in operands.iter().rev() {
        let quiet = quieted(bits, format, format, mode);
        chosen = is_nan(bits, format).ite(&quiet, &chosen);
    }

    for bits in operands.iter().rev() {
        let quiet = quieted(bits, format, format, mode);
        chosen = is_signaling(bits, format).ite(&quiet, &chosen);
    }

    chosen
}

/// `None` for a way of rounding that z3 does not have.
fn rounding(mode: Mode) -> Option<RoundingMode> {
    let rounding = match mode.0 & Mode::ROUNDING {
        0 => RoundingMode::round_nearest_ties_to_even(),
        Mode::AWAY => RoundingMode::round_nearest_ties_to_away(),
        Mode::UP => RoundingMode::round_towards_positive(),
        Mode::DOWN => RoundingMode::round_towards_negative(),
        Mode::TO_ZERO => RoundingMode::round_towards_zero(),
        _ => return None,
    };

    Some(rounding)
}

/// A number that every format can be converted to without a change.
fn double(value: f64) -> Float {
    Float::from_f64(value)
}

/// For two operands that are no NaNs.
fn is_equal(x: &BV, y: &BV, format: Format) -> Bool {
    let both_zero = Bool::and(&[is_zero(x, format), is_zero(y, format)]);

    Bool::or(&[x.eq(y), both_zero])
}

/// For two operands that are no NaNs.
fn is_less(x: &BV, y: &BV, format: Format) -> Bool {
    let (above, below) = (magnitude(x, format), magnitude(y, format));
    let is_both_zero = Bool::and(&[is_zero(x, format), is_zero(y, format)]);
    let y_is_negative = is_negative(y, format);
    let if_negative = y_is_negative.ite(&below.bvult(&above), &is_both_zero.not());
    let if_positive = y_is_negative.ite(&Bool::from_bool(false), &above.bvult(&below));

    is_negative(x, format).ite(&if_negative, &if_positive)
}

/// One of the comparisons, as a bit.
fn compare(op: FloatOp, x: &BV, y: &BV, format: Format) -> BV {
    let is_unordered = Bool::or(&[is_nan(x, format), is_nan(y, format)]);
    let holds = match op {
        FloatOp::Unordered => return super::bit(&is_unordered),
        FloatOp::Equal => is_equal(x, y, format),
        FloatOp::Less => is_less(x, y, format),
        _ => Bool::or(&[is_less(x, y, format), is_equal(x, y, format)]),
    };

    super::bit(&Bool::and(&[is_unordered.not(), holds]))
}

/// The larger number, or the smaller one.
fn extreme(x: &BV, y: &BV, format: Format, mode: Mode, is_largest: bool) -> BV {
    let is_any_nan = Bool::or(&[is_nan(x, format), is_nan(y, format)]);
    let both_zero = Bool::and(&[is_zero(x, format), is_zero(y, format)]);
    let zero = match is_largest {
        true => x.bvand(y),
        false => x.bvor(y),
    };
    let takes_first = match is_largest {
        true => is_less(y, x, format),
        false => is_less(x, y, format),
    };
    let number = both_zero.ite(&zero, &takes_first.ite(x, y));

    is_any_nan.ite(&chosen_nan(&[x, y], format, mode), &number)
}

/// The same, but a single quiet NaN counts as the infinity that any number is
/// taken instead of.
fn extreme_number(x: &BV, y: &BV, format: Format, mode: Mode, is_largest: bool) -> BV {
    let sign = if is_largest { sign_bit(format) } else { 0 };
    let neutral = word(format, sign | infinity(format));
    let is_quiet = |bits: &BV| {
        let is_not_signaling = is_signaling(bits, format).not();

        Bool::and(&[is_nan(bits, format), is_not_signaling])
    };
    let (first_is_quiet, second_is_quiet) = (is_quiet(x), is_quiet(y));
    let replaces_first = Bool::and(&[&first_is_quiet, &second_is_quiet.not()]);
    let replaces_second = Bool::and(&[&second_is_quiet, &first_is_quiet.not()]);
    let first = replaces_first.ite(&neutral, x);
    let second = replaces_second.ite(&neutral, y);

    extreme(&first, &second, format, mode, is_largest)
}

fn encode_comparison(what: Calculation, operands: &[Operand]) -> BV {
    let Calculation { op, format, mode } = what;
    let x = effective(&operands[0].bits, format, mode);
    let y = effective(&operands[1].bits, format, mode);

    match op {
        FloatOp::Max => extreme(&x, &y, format, mode, true),
        FloatOp::Min => extreme(&x, &y, format, mode, false),
        FloatOp::MaxNumber => extreme_number(&x, &y, format, mode, true),
        FloatOp::MinNumber => extreme_number(&x, &y, format, mode, false),
        _ => compare(op, &x, &y, format),
    }
}

/// Whether the operation counts tiny numbers as zero, or has numbers in the
/// place of infinity and NaNs. z3's theory has neither.
fn has_other_numbers(what: Calculation) -> bool {
    let Calculation { op, format, mode } = what;
    let is_conversion = matches!(
        op,
        FloatOp::ToHalf | FloatOp::ToBrain | FloatOp::ToSingle | FloatOp::ToDouble
    );

    if is_conversion {
        return mode.0 & (Mode::FLUSH | Mode::ALTERNATIVE_HALF) != 0;
    }

    match format {
        Format::Half => mode.0 & Mode::FLUSH_HALF != 0,
        _ => mode.0 & Mode::FLUSH != 0,
    }
}

impl Floats {
    /// Whether the question needs z3's theory.
    pub fn is_used(&self) -> bool {
        !self.numbers.is_empty()
    }

    pub fn facts(&self) -> &[Bool] {
        &self.facts
    }

    /// The bits of the result of an operation, which is the term `result`.
    /// `None` if z3 cannot be told how to compute it.
    pub fn encode(
        &mut self,
        what: Calculation,
        operands: &[Operand],
        result: TermId,
    ) -> Option<BV> {
        if what.op.is_comparison() {
            return Some(encode_comparison(what, operands));
        }

        if has_other_numbers(what) {
            return None;
        }

        let way = rounding(what.mode)?;

        match what.op {
            FloatOp::Add
            | FloatOp::Sub
            | FloatOp::Mul
            | FloatOp::Div
            | FloatOp::AddProduct
            | FloatOp::Sqrt
            | FloatOp::Round
            | FloatOp::RoundExact => Some(self.arithmetic(what, operands, result, &way)),
            FloatOp::ToHalf => Some(self.convert(what, &operands[0], Format::Half, result, &way)),
            FloatOp::ToBrain => Some(self.convert(what, &operands[0], Format::Brain, result, &way)),
            FloatOp::ToSingle => {
                Some(self.convert(what, &operands[0], Format::Single, result, &way))
            }
            FloatOp::ToDouble => {
                Some(self.convert(what, &operands[0], Format::Double, result, &way))
            }
            FloatOp::ToSigned16 | FloatOp::ToSigned32 | FloatOp::ToSigned64 => {
                self.integer_of(what, operands, true, &way)
            }
            FloatOp::ToUnsigned16 | FloatOp::ToUnsigned32 | FloatOp::ToUnsigned64 => {
                self.integer_of(what, operands, false, &way)
            }
            FloatOp::FromSigned => Some(self.convert_integer(what, operands, true, result, &way)),
            FloatOp::FromUnsigned => {
                Some(self.convert_integer(what, operands, false, result, &way))
            }
            _ => None,
        }
    }

    /// A variable for the number that has these bits.
    fn define(&mut self, bits: &BV, exponent: u32, significand: u32) -> Float {
        let name = format!("number{}", self.variables);
        self.variables += 1;

        let number = Float::new_const(name, exponent, significand);
        let same_bits = number.to_ieee_bv().eq(bits);
        self.facts
            .push(Bool::or(&[number.is_nan(), same_bits.clone()]));

        number
    }

    /// The number that an operand stands for.
    fn number(&mut self, operand: &Operand, format: Format) -> Float {
        let key = (operand.term, format);

        if let Some(number) = self.numbers.get(&key) {
            return number.clone();
        }

        let number = match operand.constant {
            Some(value) => numeral(value, format),
            None => {
                let (exponent, significand) = sizes(format);
                let number = self.define(&operand.bits, exponent, significand);
                let nan = is_nan(&operand.bits, format);
                self.facts.push(number.is_nan().iff(&nan));

                number
            }
        };
        self.numbers.insert(key, number.clone());

        number
    }

    /// The bits of a result: `nan` if it is no number.
    fn bits_of(&mut self, number: Float, format: Format, nan: &BV, result: TermId) -> BV {
        let bits = number.is_nan().ite(nan, &number.to_ieee_bv());
        self.numbers.insert((result, format), number);

        bits
    }

    fn arithmetic(
        &mut self,
        what: Calculation,
        operands: &[Operand],
        result: TermId,
        way: &RoundingMode,
    ) -> BV {
        let Calculation { op, format, mode } = what;
        let numbers: Vec<Float> = operands
            .iter()
            .map(|operand| self.number(operand, format))
            .collect();
        let words: Vec<&BV> = operands.iter().map(|operand| &operand.bits).collect();
        let mut nan = chosen_nan(&words, format, mode);

        let number = match op {
            FloatOp::Add => numbers[0].add_with_rounding_mode(&numbers[1], way),
            FloatOp::Sub => numbers[0].sub_with_rounding_mode(&numbers[1], way),
            FloatOp::Mul => numbers[0].mul_with_rounding_mode(&numbers[1], way),
            FloatOp::Div => numbers[0].div_with_rounding_mode(&numbers[1], way),
            FloatOp::Sqrt => numbers[0].sqrt_with_rounding_mode(way),
            FloatOp::AddProduct => {
                // A quiet NaN that is added does not hide a product that is none.
                let is_senseless = is_senseless_product(words[1], words[2], format);
                let is_not_signaling = is_signaling(words[0], format).not();
                let is_default = Bool::and(&[is_senseless, is_not_signaling]);
                nan = is_default.ite(&word(format, default_nan(format)), &nan);

                numbers[1].fma_with_rounding_mode(&numbers[2], &numbers[0], way)
            }
            _ => numbers[0].round_to_integral_with_rounding_mode(way),
        };

        self.bits_of(number, format, &nan, result)
    }

    /// The same number in another format.
    fn convert(
        &mut self,
        what: Calculation,
        operand: &Operand,
        to: Format,
        result: TermId,
        way: &RoundingMode,
    ) -> BV {
        let number = self.number(operand, what.format);
        let converted = number.to_fp_with_rounding_mode(way, &sort(to));
        let nan = quieted(&operand.bits, what.format, to, what.mode);

        self.bits_of(converted, to, &nan, result)
    }

    fn integer_of(
        &mut self,
        what: Calculation,
        operands: &[Operand],
        is_signed: bool,
        way: &RoundingMode,
    ) -> Option<BV> {
        let power = operands[1].constant?;
        let width = what.op.result_width(what.format);
        let number = self.number(&operands[0], what.format);
        let mut number = number.to_fp_with_rounding_mode(way, &sort(Format::Double));

        if power != 0 {
            let factor = double(2f64.powi(power as i32));
            number = number.mul_with_rounding_mode(&factor, way);
        }

        let integer = |value: u64| BV::from_u64(value & mask(width), width.into());
        let (smallest, largest, converted) = match is_signed {
            true => {
                let most = mask(width - 1);
                let converted = number.to_sbv_with_rounding_mode(way, width.into());

                (integer(!most), integer(most), converted)
            }
            false => {
                let converted = number.to_ubv_with_rounding_mode(way, width.into());

                (integer(0), integer(mask(width)), converted)
            }
        };
        let limit = 2f64.powi(i32::from(width) - i32::from(is_signed));
        let least = if is_signed { -limit } else { 0.0 };

        // The conversion is only defined for a number that fits after rounding.
        let rounded = number.round_to_integral_with_rounding_mode(way);
        let is_too_large = rounded.ge(double(limit));
        let is_too_small = rounded.lt(double(least));
        let is_zero = rounded.is_zero();
        let fits = is_zero.ite(&integer(0), &converted);
        let value = is_too_small.ite(&smallest, &fits);
        let value = is_too_large.ite(&largest, &value);

        Some(number.is_nan().ite(&integer(0), &value))
    }

    /// An integer of 64 bits divided by a power of two.
    fn convert_integer(
        &mut self,
        what: Calculation,
        operands: &[Operand],
        is_signed: bool,
        result: TermId,
        way: &RoundingMode,
    ) -> BV {
        /// A format that has every such number.
        const EXPONENT: u32 = 11;
        const SIGNIFICAND: u32 = 65;
        const BIAS: u64 = 1023;

        let integer = &operands[0].bits;
        let is_negative = match is_signed {
            true => is_one(&integer.extract(63, 63)),
            false => Bool::from_bool(false),
        };
        let magnitude = is_negative.ite(&integer.bvneg(), integer);
        let zeros = super::un(UnOp::Clz, 64, &magnitude);

        // Without the highest bit, and with a zero below.
        let fraction = magnitude.bvshl(&zeros).extract(62, 0);
        let fraction = fraction.concat(BV::from_u64(0, 1));
        let power = operands[1].bits.zero_ext(EXPONENT - 8);
        let exponent = BV::from_u64(BIAS + 63, EXPONENT)
            .bvsub(zeros.extract(EXPONENT - 1, 0))
            .bvsub(power);
        let bits = super::bit(&is_negative).concat(exponent).concat(fraction);

        let exact = self.define(&bits, EXPONENT, SIGNIFICAND);
        self.facts.push(exact.is_nan().not());

        let rounded = exact.to_fp_with_rounding_mode(way, &sort(what.format));
        let is_zero = integer.eq(BV::from_u64(0, 64));
        let number = is_zero.ite(&numeral(0, what.format), &rounded);
        let nan = word(what.format, default_nan(what.format));

        self.bits_of(number, what.format, &nan, result)
    }
}

/// The number that a constant stands for.
fn numeral(bits: u64, format: Format) -> Float {
    let to_double = Calculation {
        op: FloatOp::ToDouble,
        format,
        mode: Mode::default(),
    };
    let value = f64::from_bits(to_double.value([bits, 0, 0]));

    if value.is_nan() {
        return Float::nan(&sort(format));
    }

    // Every number of the format is one of a double word, so nothing is lost.
    let exact = RoundingMode::round_towards_zero();

    double(value).to_fp_with_rounding_mode(&exact, &sort(format))
}

#[cfg(test)]
mod tests;
