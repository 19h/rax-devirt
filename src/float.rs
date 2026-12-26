//! Floating-point arithmetic of AArch64, computed with integers.
//!
//! A number is a word that holds its bits. Every result is the exact one,
//! rounded once. NaNs, zeros and tiny numbers follow the definition of the
//! architecture without FEAT_AFP, whose other rules a program has to ask for.
//!
//! An operation has two results: the word, which [`value`] computes, and the
//! exceptions that it notes in FPSR, which [`raised`] computes.

/// How a word holds a number.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Format {
    /// 16 bits, five of them for the exponent.
    Half,
    /// 16 bits, eight of them for the exponent, also called `bfloat16`.
    Brain,
    /// 32 bits.
    Single,
    /// 64 bits.
    Double,
}

impl Format {
    pub const fn width(self) -> u8 {
        match self {
            Format::Half | Format::Brain => 16,
            Format::Single => 32,
            Format::Double => 64,
        }
    }

    const fn fraction_bits(self) -> u32 {
        match self {
            Format::Half => 10,
            Format::Brain => 7,
            Format::Single => 23,
            Format::Double => 52,
        }
    }

    const fn sign(self) -> u64 {
        1 << (self.width() - 1)
    }

    /// The field of the exponent in an infinity or NaN.
    const fn largest_field(self) -> u64 {
        (self.sign() - 1) >> self.fraction_bits()
    }

    /// What is added to an exponent to get its field.
    const fn bias(self) -> i32 {
        (self.largest_field() / 2) as i32
    }

    const fn infinity(self) -> u64 {
        self.largest_field() << self.fraction_bits()
    }

    /// The bit of a NaN that says that it is a quiet one.
    const fn quiet(self) -> u64 {
        1 << (self.fraction_bits() - 1)
    }

    const fn default_nan(self) -> u64 {
        self.infinity() | self.quiet()
    }
}

/// How an operation rounds, and what it does with tiny numbers and NaNs: bits
/// 26 to 19 of FPCR.
///
/// AArch64 does not use bits 1 and 2 of them. Here they stand for two ways of
/// rounding that only an instruction can ask for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Mode(pub u8);

impl Mode {
    /// Bit of FPCR that is bit 0 here.
    pub const LOWEST_BIT: u8 = 19;

    /// A tiny number of the format [`Format::Half`] counts as zero.
    pub const FLUSH_HALF: u8 = 1;
    /// To the nearest number, and the one further from zero of two.
    pub const AWAY: u8 = 1 << 1;
    /// To the number with an odd last bit, unless the result is exact.
    pub const ODD: u8 = 1 << 2;
    /// Towards positive infinity.
    pub const UP: u8 = 1 << 3;
    /// Towards negative infinity.
    pub const DOWN: u8 = 2 << 3;
    pub const TO_ZERO: u8 = 3 << 3;
    /// A tiny number of another format counts as zero.
    pub const FLUSH: u8 = 1 << 5;
    /// Every NaN that is a result is the default one.
    pub const DEFAULT_NAN: u8 = 1 << 6;
    /// [`Format::Half`] has larger numbers in place of infinity and NaNs.
    pub const ALTERNATIVE_HALF: u8 = 1 << 7;

    /// All bits that decide how to round. If none is set, it is to the nearest
    /// number, and the one with an even last bit of two.
    pub const ROUNDING: u8 = Mode::AWAY | Mode::ODD | Mode::TO_ZERO;

    const fn has(self, bits: u8) -> bool {
        self.0 & bits == bits
    }

    const fn without(self, bits: u8) -> Mode {
        Mode(self.0 & !bits)
    }

    const fn rounding(self) -> u8 {
        self.0 & Mode::ROUNDING
    }

    const fn flushes(self, format: Format) -> bool {
        match format {
            Format::Half => self.has(Mode::FLUSH_HALF),
            _ => self.has(Mode::FLUSH),
        }
    }
}

/// The exceptions, as bits of FPSR.
pub const INVALID: u8 = 1;
pub const DIVISION_BY_ZERO: u8 = 1 << 1;
pub const OVERFLOW: u8 = 1 << 2;
pub const UNDERFLOW: u8 = 1 << 3;
pub const INEXACT: u8 = 1 << 4;
/// An operand was a tiny number that counted as zero.
pub const TINY_INPUT: u8 = 1 << 7;

/// An operation on numbers of one format, which is that of the result unless
/// it says otherwise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum FloatOp {
    Add,
    Sub,
    Mul,
    /// The product, but 2 for zero times infinity.
    MulExtended,
    Div,
    /// `a + b * c`, rounded once.
    AddProduct,
    /// The same with `b` and `c` in the format [`Format::Half`].
    AddProductOfHalves,
    /// `2 - a * b`, rounded once.
    ReciprocalStep,
    /// `(3 - a * b) / 2`, rounded once.
    RootStep,
    Sqrt,
    /// If one operand is a NaN, so is the result.
    Max,
    Min,
    /// If one operand is a quiet NaN, the result is the other.
    MaxNumber,
    MinNumber,
    /// To an integer in the same format.
    Round,
    /// The same, and it notes whether that changed the number.
    RoundExact,
    /// The same, for numbers that fit an integer of 32 bits.
    RoundTo32,
    RoundTo64,
    /// An estimate of `1 / a` with eight bits.
    Reciprocal,
    /// An estimate of one divided by the square root of `a` with eight bits.
    ReciprocalRoot,
    /// A power of two near `1 / a`.
    ReciprocalExponent,
    /// The same estimates for fractions of 32 bits without a sign.
    ReciprocalFixed,
    ReciprocalRootFixed,
    /// The same number in another format.
    ToHalf,
    ToBrain,
    ToSingle,
    ToDouble,
    /// `a` times two to the power of `b`, as an integer. A number that does not
    /// fit becomes the nearest one that does.
    ToSigned16,
    ToSigned32,
    ToSigned64,
    ToUnsigned16,
    ToUnsigned32,
    ToUnsigned64,
    /// The lower 32 bits of the integer, as JavaScript converts a number.
    ToScript,
    /// 1 if [`FloatOp::ToScript`] gives the same number.
    IsScriptInteger,
    /// The integer `a` of 64 bits, divided by two to the power of `b`.
    FromSigned,
    FromUnsigned,
    /// 1 if both numbers are equal. Only a signaling NaN is an exception.
    Equal,
    /// 1 if `a < b`. Any NaN is an exception.
    Less,
    /// 1 if `a <= b`. Any NaN is an exception.
    LessEqual,
    /// 1 if one of them is a NaN. Only a signaling one is an exception.
    Unordered,
}

impl FloatOp {
    pub const ALL: [FloatOp; 41] = [
        FloatOp::Add,
        FloatOp::Sub,
        FloatOp::Mul,
        FloatOp::MulExtended,
        FloatOp::Div,
        FloatOp::AddProduct,
        FloatOp::AddProductOfHalves,
        FloatOp::ReciprocalStep,
        FloatOp::RootStep,
        FloatOp::Sqrt,
        FloatOp::Max,
        FloatOp::Min,
        FloatOp::MaxNumber,
        FloatOp::MinNumber,
        FloatOp::Round,
        FloatOp::RoundExact,
        FloatOp::RoundTo32,
        FloatOp::RoundTo64,
        FloatOp::Reciprocal,
        FloatOp::ReciprocalRoot,
        FloatOp::ReciprocalExponent,
        FloatOp::ReciprocalFixed,
        FloatOp::ReciprocalRootFixed,
        FloatOp::ToHalf,
        FloatOp::ToBrain,
        FloatOp::ToSingle,
        FloatOp::ToDouble,
        FloatOp::ToSigned16,
        FloatOp::ToSigned32,
        FloatOp::ToSigned64,
        FloatOp::ToUnsigned16,
        FloatOp::ToUnsigned32,
        FloatOp::ToUnsigned64,
        FloatOp::ToScript,
        FloatOp::IsScriptInteger,
        FloatOp::FromSigned,
        FloatOp::FromUnsigned,
        FloatOp::Equal,
        FloatOp::Less,
        FloatOp::LessEqual,
        FloatOp::Unordered,
    ];

    /// Whether the result only depends on the order of the operands. Nothing is
    /// rounded then.
    pub const fn is_comparison(self) -> bool {
        matches!(
            self,
            FloatOp::Equal
                | FloatOp::Less
                | FloatOp::LessEqual
                | FloatOp::Unordered
                | FloatOp::Max
                | FloatOp::Min
                | FloatOp::MaxNumber
                | FloatOp::MinNumber
        )
    }

    /// Bits of the word that the operation computes from `format`.
    pub const fn result_width(self, format: Format) -> u8 {
        match self {
            FloatOp::ToHalf | FloatOp::ToBrain => 16,
            FloatOp::ToSigned16 | FloatOp::ToUnsigned16 => 16,
            FloatOp::ToSingle | FloatOp::ToScript => 32,
            FloatOp::ToSigned32 | FloatOp::ToUnsigned32 => 32,
            FloatOp::ReciprocalFixed | FloatOp::ReciprocalRootFixed => 32,
            FloatOp::ToDouble | FloatOp::ToSigned64 | FloatOp::ToUnsigned64 => 64,
            FloatOp::Equal | FloatOp::Less | FloatOp::LessEqual => 1,
            FloatOp::Unordered | FloatOp::IsScriptInteger => 1,
            _ => format.width(),
        }
    }

    /// Bits of each operand. An operand that is not used has none and is 0.
    pub const fn operand_widths(self, format: Format) -> [u8; 3] {
        /// Bits of a power of two.
        const POWER: u8 = 8;
        let width = format.width();

        match self {
            FloatOp::AddProduct => [width; 3],
            FloatOp::AddProductOfHalves => [width, 16, 16],
            FloatOp::ReciprocalFixed | FloatOp::ReciprocalRootFixed => [32, 0, 0],
            FloatOp::FromSigned | FloatOp::FromUnsigned => [64, POWER, 0],
            FloatOp::ToSigned16 | FloatOp::ToSigned32 | FloatOp::ToSigned64 => [width, POWER, 0],
            FloatOp::ToUnsigned16 | FloatOp::ToUnsigned32 | FloatOp::ToUnsigned64 => {
                [width, POWER, 0]
            }
            FloatOp::Add
            | FloatOp::Sub
            | FloatOp::Mul
            | FloatOp::MulExtended
            | FloatOp::Div
            | FloatOp::ReciprocalStep
            | FloatOp::RootStep
            | FloatOp::Max
            | FloatOp::Min
            | FloatOp::MaxNumber
            | FloatOp::MinNumber
            | FloatOp::Equal
            | FloatOp::Less
            | FloatOp::LessEqual
            | FloatOp::Unordered => [width, width, 0],
            _ => [width, 0, 0],
        }
    }
}

/// An operation with everything that its results depend on except the operands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Calculation {
    pub op: FloatOp,
    pub format: Format,
    pub mode: Mode,
}

impl Calculation {
    /// How many operands it has: one to three.
    pub fn operands(self) -> usize {
        let widths = self.op.operand_widths(self.format);

        widths.iter().filter(|&&width| width > 0).count()
    }

    pub fn value(self, [a, b, c]: [u64; 3]) -> u64 {
        value(self.op, self.format, self.mode, a, b, c)
    }

    pub fn raised(self, [a, b, c]: [u64; 3]) -> u8 {
        raised(self.op, self.format, self.mode, a, b, c)
    }
}

/// The word that an operation computes. `format` is that of its operands,
/// and of the result if they are integers.
pub fn value(op: FloatOp, format: Format, mode: Mode, a: u64, b: u64, c: u64) -> u64 {
    evaluate(op, format, mode, a, b, c).0
}

/// The exceptions that an operation notes, as the lower byte of FPSR.
pub fn raised(op: FloatOp, format: Format, mode: Mode, a: u64, b: u64, c: u64) -> u8 {
    evaluate(op, format, mode, a, b, c).1
}

/// [`value`] and [`raised`].
pub fn evaluate(op: FloatOp, format: Format, mode: Mode, a: u64, b: u64, c: u64) -> (u64, u8) {
    let is_conversion = matches!(
        op,
        FloatOp::ToHalf | FloatOp::ToBrain | FloatOp::ToSingle | FloatOp::ToDouble
    );
    let ignored = match is_conversion {
        true => Mode::FLUSH_HALF,
        false => Mode::ALTERNATIVE_HALF,
    };
    let mut unit = Unit {
        format,
        mode: mode.without(ignored),
        raised: 0,
    };
    let value = unit.evaluate(op, a, b, c);

    (value, unit.raised)
}

/// What a word stands for.
#[derive(Clone, Copy)]
enum Kind {
    Nan,
    Infinity,
    /// `significand` times two to the power of `exponent`. Zero has the
    /// significand 0.
    Finite {
        significand: u64,
        exponent: i32,
    },
}

#[derive(Clone, Copy)]
struct Operand {
    bits: u64,
    format: Format,
    is_negative: bool,
    kind: Kind,
}

impl Operand {
    fn is_nan(self) -> bool {
        matches!(self.kind, Kind::Nan)
    }

    fn is_signaling(self) -> bool {
        self.is_nan() && self.bits & self.format.quiet() == 0
    }

    fn is_infinite(self) -> bool {
        matches!(self.kind, Kind::Infinity)
    }

    fn is_zero(self) -> bool {
        matches!(self.kind, Kind::Finite { significand: 0, .. })
    }

    /// The same with the other sign, which a NaN has as well.
    fn negated(self) -> Operand {
        Operand {
            bits: self.bits ^ self.format.sign(),
            is_negative: !self.is_negative,
            ..self
        }
    }

    /// A finite number.
    fn exact(self) -> Exact {
        let Kind::Finite {
            significand,
            exponent,
        } = self.kind
        else {
            unreachable!("infinities and NaNs are handled before");
        };

        Exact {
            is_negative: self.is_negative,
            significand: significand.into(),
            exponent,
            has_rest: false,
        }
    }

    /// The bits, except that a number that counts as zero is one.
    fn effective_bits(self) -> u64 {
        if self.is_zero() {
            self.bits & self.format.sign()
        } else {
            self.bits
        }
    }

    /// An integer that is in the same order as the numbers are.
    fn rank(self) -> i128 {
        let magnitude = i128::from(self.effective_bits() & !self.format.sign());

        if self.is_negative {
            -magnitude
        } else {
            magnitude
        }
    }
}

/// `significand` times two to the power of `exponent`, before it is rounded.
/// `has_rest` says that the magnitude is larger, by less than one unit of the
/// significand. Then the significand has far more bits than any format.
#[derive(Clone, Copy)]
struct Exact {
    is_negative: bool,
    /// Below two to the power of 127.
    significand: u128,
    exponent: i32,
    has_rest: bool,
}

/// How much was cut off, compared to one unit of what is left.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Rest {
    Nothing,
    BelowHalf,
    Half,
    AboveHalf,
}

/// Cut off the lowest `count` bits, or append zeros if it is negative.
fn cut(number: Exact, count: i32) -> (u128, Rest) {
    let Exact {
        significand,
        has_rest,
        ..
    } = number;

    if count <= 0 {
        let rest = match has_rest {
            true => Rest::BelowHalf,
            false => Rest::Nothing,
        };

        return (significand << -count, rest);
    }

    if count > 127 {
        let is_something = significand != 0 || has_rest;
        let rest = match is_something {
            true => Rest::BelowHalf,
            false => Rest::Nothing,
        };

        return (0, rest);
    }

    let kept = significand >> count;
    let dropped = significand & ((1 << count) - 1);
    let half = 1 << (count - 1);
    let rest = if dropped > half || dropped == half && has_rest {
        Rest::AboveHalf
    } else if dropped == half {
        Rest::Half
    } else if dropped != 0 || has_rest {
        Rest::BelowHalf
    } else {
        Rest::Nothing
    };

    (kept, rest)
}

/// The integer next to `kept` and `rest`, in the way of rounding `rounding`.
fn round_integer(kept: u128, rest: Rest, is_negative: bool, rounding: u8) -> u128 {
    let is_odd = kept & 1 == 1;
    let is_exact = rest == Rest::Nothing;
    let goes_up = match rounding {
        Mode::UP => !is_exact && !is_negative,
        Mode::DOWN => !is_exact && is_negative,
        Mode::AWAY => rest >= Rest::Half,
        Mode::ODD => !is_exact && !is_odd,
        Mode::TO_ZERO => false,
        _ => rest > Rest::Half || rest == Rest::Half && is_odd,
    };

    kept + u128::from(goes_up)
}

/// The exact sum of two numbers with at most 106 bits each.
fn sum(x: Exact, y: Exact) -> Exact {
    if x.significand == 0 {
        return y;
    }

    if y.significand == 0 {
        return x;
    }

    let (high, low) = match x.exponent >= y.exponent {
        true => (x, y),
        false => (y, x),
    };

    // Bring both to the same exponent, with one bit left for a carry. If the
    // room does not suffice, the lower one is far smaller, and the rest of it
    // only matters for the direction of rounding.
    let room = high.significand.leading_zeros() as i32 - 2;
    let distance = high.exponent - low.exponent;
    let up = distance.min(room);
    let exponent = high.exponent - up;
    let larger = high.significand << up;
    let (smaller, rest) = cut(low, distance - up);
    let has_rest = rest != Rest::Nothing;

    if high.is_negative == low.is_negative {
        return Exact {
            is_negative: high.is_negative,
            significand: larger + smaller,
            exponent,
            has_rest,
        };
    }

    let (is_negative, significand) = match larger >= smaller {
        true => (high.is_negative, larger - smaller - u128::from(has_rest)),
        false => (low.is_negative, smaller - larger),
    };

    Exact {
        is_negative,
        significand,
        exponent,
        has_rest,
    }
}

fn product(x: Exact, y: Exact) -> Exact {
    Exact {
        is_negative: x.is_negative != y.is_negative,
        significand: x.significand * y.significand,
        exponent: x.exponent + y.exponent,
        has_rest: false,
    }
}

/// `x / y` for finite numbers other than zero.
fn quotient(x: Exact, y: Exact) -> Exact {
    /// The dividend has its highest bit here, so the quotient has 73 bits at
    /// least.
    const HIGHEST: u32 = 126;
    let shift = x.significand.leading_zeros() - (127 - HIGHEST);
    let dividend = x.significand << shift;

    Exact {
        is_negative: x.is_negative != y.is_negative,
        significand: dividend / y.significand,
        exponent: x.exponent - shift as i32 - y.exponent,
        has_rest: !dividend.is_multiple_of(y.significand),
    }
}

/// The square root of a positive number.
fn root(x: Exact) -> Exact {
    let room = x.significand.leading_zeros() as i32 - 1;
    // Half of the exponent has to be an integer.
    let shift = room - (x.exponent - room).rem_euclid(2);
    let square = x.significand << shift;
    let significand = square.isqrt();

    Exact {
        is_negative: false,
        significand,
        exponent: (x.exponent - shift) / 2,
        has_rest: significand * significand != square,
    }
}

/// One operation while it is computed.
struct Unit {
    /// Of the operands. The same as in [`value`].
    format: Format,
    mode: Mode,
    raised: u8,
}

/// Numbers from and to words.
impl Unit {
    fn unpack(&mut self, bits: u64, format: Format) -> Operand {
        let fraction_bits = format.fraction_bits();
        let fraction = bits & ((1 << fraction_bits) - 1);
        let field = bits >> fraction_bits & format.largest_field();
        let has_no_infinity = format == Format::Half && self.mode.has(Mode::ALTERNATIVE_HALF);
        let is_tiny = field == 0 && fraction != 0;

        let kind = if field == format.largest_field() && !has_no_infinity {
            match fraction {
                0 => Kind::Infinity,
                _ => Kind::Nan,
            }
        } else if is_tiny && self.mode.flushes(format) {
            if format != Format::Half {
                self.raised |= TINY_INPUT;
            }

            Kind::Finite {
                significand: 0,
                exponent: 0,
            }
        } else {
            let hidden = u64::from(field != 0) << fraction_bits;

            Kind::Finite {
                significand: hidden | fraction,
                exponent: field.max(1) as i32 - format.bias() - fraction_bits as i32,
            }
        };

        Operand {
            bits,
            format,
            is_negative: bits & format.sign() != 0,
            kind,
        }
    }

    fn unpack_two(&mut self, a: u64, b: u64) -> (Operand, Operand) {
        let first = self.unpack(a, self.format);
        let second = self.unpack(b, self.format);

        (first, second)
    }

    /// The nearest word of the format `to` for a number other than zero.
    fn round(&mut self, number: Exact, to: Format) -> u64 {
        let is_negative = number.is_negative;
        let sign = if is_negative { to.sign() } else { 0 };
        let fraction_bits = to.fraction_bits() as i32;
        let highest_bit = 127 - number.significand.leading_zeros() as i32;
        let power = highest_bit + number.exponent;
        let smallest_power = 1 - to.bias();
        let is_tiny = power < smallest_power;

        if is_tiny && self.mode.flushes(to) {
            self.raised |= UNDERFLOW;

            return sign;
        }

        let last_place = power.max(smallest_power) - fraction_bits;
        let (kept, rest) = cut(number, last_place - number.exponent);
        let rounding = self.mode.rounding();
        let fraction = round_integer(kept, rest, is_negative, rounding);
        let is_exact = rest == Rest::Nothing;

        // The highest bit of a normal number adds one to the field of the
        // exponent, and so does a carry.
        let field = power.max(smallest_power) - smallest_power;
        let bits = ((field as u128) << fraction_bits) + fraction;
        let has_no_infinity = to == Format::Half && self.mode.has(Mode::ALTERNATIVE_HALF);

        if has_no_infinity && bits >= to.sign().into() {
            self.raised |= INVALID;

            return sign | (to.sign() - 1);
        }

        if !has_no_infinity && bits >= to.infinity().into() {
            self.raised |= OVERFLOW | INEXACT;
            let stays_finite = match rounding {
                Mode::UP => is_negative,
                Mode::DOWN => !is_negative,
                Mode::TO_ZERO | Mode::ODD => true,
                _ => false,
            };

            return sign | (to.infinity() - u64::from(stays_finite));
        }

        if !is_exact {
            self.raised |= INEXACT;
        }

        if !is_exact && is_tiny {
            self.raised |= UNDERFLOW;
        }

        sign | bits as u64
    }

    /// The word of the format of the operands for a sum. A sum of zero has a
    /// sign that depends on the way of rounding.
    fn round_sum(&mut self, number: Exact) -> u64 {
        if number.significand == 0 {
            return self.zero(self.mode.rounding() == Mode::DOWN);
        }

        self.round(number, self.format)
    }

    fn zero(&self, is_negative: bool) -> u64 {
        match is_negative {
            true => self.format.sign(),
            false => 0,
        }
    }

    fn infinity(&self, is_negative: bool) -> u64 {
        self.zero(is_negative) | self.format.infinity()
    }

    /// The result of an operation that makes no sense.
    fn invalid(&mut self) -> u64 {
        self.raised |= INVALID;

        self.format.default_nan()
    }

    /// A quiet NaN of the format `to` with what fits of this one.
    fn quiet_nan(&mut self, nan: Operand, to: Format) -> u64 {
        if nan.is_signaling() {
            self.raised |= INVALID;
        }

        if self.mode.has(Mode::DEFAULT_NAN) {
            return to.default_nan();
        }

        let from = nan.format;
        let fraction = nan.bits & (from.quiet() - 1);
        let (from_bits, to_bits) = (from.fraction_bits(), to.fraction_bits());
        let fraction = match to_bits >= from_bits {
            true => fraction << (to_bits - from_bits),
            false => fraction >> (from_bits - to_bits),
        };
        let sign = if nan.is_negative { to.sign() } else { 0 };

        sign | to.default_nan() | fraction
    }

    /// The NaN that is the result if an operand is one: the first signaling
    /// one, or else the first.
    fn nan_of(&mut self, operands: &[Operand]) -> Option<u64> {
        let signaling = operands.iter().find(|operand| operand.is_signaling());
        let nan = signaling.or_else(|| operands.iter().find(|operand| operand.is_nan()))?;

        Some(self.quiet_nan(*nan, self.format))
    }
}

/// True for zero times infinity, which is no number.
fn is_senseless_product(x: Operand, y: Operand) -> bool {
    x.is_infinite() && y.is_zero() || x.is_zero() && y.is_infinite()
}

/// The operations.
impl Unit {
    fn evaluate(&mut self, op: FloatOp, a: u64, b: u64, c: u64) -> u64 {
        match op {
            FloatOp::Add => {
                let (x, y) = self.unpack_two(a, b);

                self.add(x, y, false)
            }
            FloatOp::Sub => {
                let (x, y) = self.unpack_two(a, b);

                self.add(x, y, true)
            }
            FloatOp::Mul => self.multiply(a, b, None),
            FloatOp::MulExtended => self.multiply(a, b, Some(2)),
            FloatOp::Div => self.divide(a, b),
            FloatOp::AddProduct => self.multiply_add(a, b, c, self.format),
            FloatOp::AddProductOfHalves => self.multiply_add(a, b, c, Format::Half),
            FloatOp::ReciprocalStep => self.step(a, b, 2, 0),
            FloatOp::RootStep => self.step(a, b, 3, -1),
            FloatOp::Sqrt => self.square_root(a),
            FloatOp::Max => {
                let (x, y) = self.unpack_two(a, b);

                self.extreme(x, y, true)
            }
            FloatOp::Min => {
                let (x, y) = self.unpack_two(a, b);

                self.extreme(x, y, false)
            }
            FloatOp::MaxNumber => self.extreme_number(a, b, true),
            FloatOp::MinNumber => self.extreme_number(a, b, false),
            FloatOp::Round => self.round_to_integer(a, false),
            FloatOp::RoundExact => self.round_to_integer(a, true),
            FloatOp::RoundTo32 => self.round_within(a, 32),
            FloatOp::RoundTo64 => self.round_within(a, 64),
            FloatOp::Reciprocal => self.reciprocal(a),
            FloatOp::ReciprocalRoot => self.reciprocal_root(a),
            FloatOp::ReciprocalExponent => self.reciprocal_exponent(a),
            FloatOp::ReciprocalFixed => reciprocal_fixed(a),
            FloatOp::ReciprocalRootFixed => reciprocal_root_fixed(a),
            FloatOp::ToHalf => self.convert(a, Format::Half),
            FloatOp::ToBrain => self.convert(a, Format::Brain),
            FloatOp::ToSingle => self.convert(a, Format::Single),
            FloatOp::ToDouble => self.convert(a, Format::Double),
            FloatOp::ToSigned16 => self.integer_of(a, b, 16, true),
            FloatOp::ToSigned32 => self.integer_of(a, b, 32, true),
            FloatOp::ToSigned64 => self.integer_of(a, b, 64, true),
            FloatOp::ToUnsigned16 => self.integer_of(a, b, 16, false),
            FloatOp::ToUnsigned32 => self.integer_of(a, b, 32, false),
            FloatOp::ToUnsigned64 => self.integer_of(a, b, 64, false),
            FloatOp::ToScript => self.script_integer_of(a).0,
            FloatOp::IsScriptInteger => self.script_integer_of(a).1.into(),
            FloatOp::FromSigned => {
                let magnitude = (a as i64).unsigned_abs();

                self.convert_integer(magnitude, (a as i64) < 0, b)
            }
            FloatOp::FromUnsigned => self.convert_integer(a, false, b),
            FloatOp::Equal => self.compare(a, b, false, |x, y| x == y),
            FloatOp::Less => self.compare(a, b, true, |x, y| x < y),
            FloatOp::LessEqual => self.compare(a, b, true, |x, y| x <= y),
            FloatOp::Unordered => {
                let is_ordered = self.compare(a, b, false, |_, _| true);

                is_ordered ^ 1
            }
        }
    }

    /// `x + y`, or `x - y` if `is_difference`.
    fn add(&mut self, x: Operand, y: Operand, is_difference: bool) -> u64 {
        if let Some(nan) = self.nan_of(&[x, y]) {
            return nan;
        }

        let y = if is_difference { y.negated() } else { y };

        if x.is_infinite() && y.is_infinite() && x.is_negative != y.is_negative {
            return self.invalid();
        }

        if x.is_infinite() {
            return x.bits;
        }

        if y.is_infinite() {
            return y.bits;
        }

        if x.is_zero() && y.is_zero() && x.is_negative == y.is_negative {
            return self.zero(x.is_negative);
        }

        self.round_sum(sum(x.exact(), y.exact()))
    }

    /// `senseless` is the magnitude of zero times infinity, if it is a number.
    fn multiply(&mut self, a: u64, b: u64, senseless: Option<u128>) -> u64 {
        let (x, y) = self.unpack_two(a, b);

        if let Some(nan) = self.nan_of(&[x, y]) {
            return nan;
        }

        let is_negative = x.is_negative != y.is_negative;

        if is_senseless_product(x, y) {
            let Some(significand) = senseless else {
                return self.invalid();
            };
            let number = Exact {
                is_negative,
                significand,
                exponent: 0,
                has_rest: false,
            };

            return self.round(number, self.format);
        }

        if x.is_infinite() || y.is_infinite() {
            return self.infinity(is_negative);
        }

        if x.is_zero() || y.is_zero() {
            return self.zero(is_negative);
        }

        self.round(product(x.exact(), y.exact()), self.format)
    }

    fn divide(&mut self, a: u64, b: u64) -> u64 {
        let (x, y) = self.unpack_two(a, b);

        if let Some(nan) = self.nan_of(&[x, y]) {
            return nan;
        }

        let is_negative = x.is_negative != y.is_negative;

        if x.is_zero() && y.is_zero() || x.is_infinite() && y.is_infinite() {
            return self.invalid();
        }

        if x.is_infinite() {
            return self.infinity(is_negative);
        }

        if y.is_zero() {
            self.raised |= DIVISION_BY_ZERO;

            return self.infinity(is_negative);
        }

        if x.is_zero() || y.is_infinite() {
            return self.zero(is_negative);
        }

        self.round(quotient(x.exact(), y.exact()), self.format)
    }

    /// `a + b * c`, with the last two in the format `factors`.
    fn multiply_add(&mut self, a: u64, b: u64, c: u64, factors: Format) -> u64 {
        let addend = self.unpack(a, self.format);
        let x = self.unpack(b, factors);
        let y = self.unpack(c, factors);
        let is_senseless = is_senseless_product(x, y);

        // A quiet NaN that is added does not hide a product that is none.
        if is_senseless && !addend.is_signaling() {
            return self.invalid();
        }

        if let Some(nan) = self.nan_of(&[addend, x, y]) {
            return nan;
        }

        let is_negative = x.is_negative != y.is_negative;
        let is_infinite = x.is_infinite() || y.is_infinite();

        if is_infinite && addend.is_infinite() && is_negative != addend.is_negative {
            return self.invalid();
        }

        if addend.is_infinite() {
            return addend.bits;
        }

        if is_infinite {
            return self.infinity(is_negative);
        }

        let product = product(x.exact(), y.exact());

        if addend.is_zero() && product.significand == 0 && is_negative == addend.is_negative {
            return self.zero(is_negative);
        }

        self.round_sum(sum(addend.exact(), product))
    }

    /// `constant - a * b`, times two to the power of `power`.
    fn step(&mut self, a: u64, b: u64, constant: u128, power: i32) -> u64 {
        let (x, y) = self.unpack_two(a, b);
        let x = x.negated();

        if let Some(nan) = self.nan_of(&[x, y]) {
            return nan;
        }

        let constant = Exact {
            is_negative: false,
            significand: constant,
            exponent: 0,
            has_rest: false,
        };

        let sum = if is_senseless_product(x, y) {
            constant
        } else if x.is_infinite() || y.is_infinite() {
            return self.infinity(x.is_negative != y.is_negative);
        } else {
            sum(constant, product(x.exact(), y.exact()))
        };

        self.round_sum(Exact {
            exponent: sum.exponent + power,
            ..sum
        })
    }

    fn square_root(&mut self, a: u64) -> u64 {
        let x = self.unpack(a, self.format);

        if let Some(nan) = self.nan_of(&[x]) {
            return nan;
        }

        if x.is_zero() {
            return self.zero(x.is_negative);
        }

        if x.is_negative {
            return self.invalid();
        }

        if x.is_infinite() {
            return x.bits;
        }

        self.round(root(x.exact()), self.format)
    }

    /// The larger number, or the smaller one.
    fn extreme(&mut self, x: Operand, y: Operand, is_largest: bool) -> u64 {
        if let Some(nan) = self.nan_of(&[x, y]) {
            return nan;
        }

        if x.is_zero() && y.is_zero() {
            let is_negative = match is_largest {
                true => x.is_negative && y.is_negative,
                false => x.is_negative || y.is_negative,
            };

            return self.zero(is_negative);
        }

        let takes_first = (x.rank() > y.rank()) == is_largest;
        let chosen = if takes_first { x } else { y };

        chosen.effective_bits()
    }

    fn extreme_number(&mut self, a: u64, b: u64, is_largest: bool) -> u64 {
        let (x, y) = self.unpack_two(a, b);
        let is_quiet = |operand: Operand| operand.is_nan() && !operand.is_signaling();

        // Any number is as large as the infinity that a quiet NaN becomes.
        let neutral = Operand {
            bits: self.infinity(is_largest),
            format: self.format,
            is_negative: is_largest,
            kind: Kind::Infinity,
        };

        match (is_quiet(x), is_quiet(y)) {
            (true, false) => self.extreme(neutral, y, is_largest),
            (false, true) => self.extreme(x, neutral, is_largest),
            _ => self.extreme(x, y, is_largest),
        }
    }

    /// 0 or 1. `quiet_is_invalid` says that any NaN is an exception.
    fn compare(
        &mut self,
        a: u64,
        b: u64,
        quiet_is_invalid: bool,
        holds: fn(i128, i128) -> bool,
    ) -> u64 {
        let (x, y) = self.unpack_two(a, b);

        if x.is_nan() || y.is_nan() {
            if quiet_is_invalid || x.is_signaling() || y.is_signaling() {
                self.raised |= INVALID;
            }

            return 0;
        }

        holds(x.rank(), y.rank()).into()
    }
}

/// Integers and other formats.
impl Unit {
    fn convert(&mut self, a: u64, to: Format) -> u64 {
        let x = self.unpack(a, self.format);
        let sign = if x.is_negative { to.sign() } else { 0 };
        let has_no_infinity = to == Format::Half && self.mode.has(Mode::ALTERNATIVE_HALF);

        if x.is_nan() && has_no_infinity {
            self.raised |= INVALID;

            return sign;
        }

        if x.is_infinite() && has_no_infinity {
            self.raised |= INVALID;

            return sign | (to.sign() - 1);
        }

        if x.is_nan() {
            return self.quiet_nan(x, to);
        }

        if x.is_infinite() {
            return sign | to.infinity();
        }

        if x.is_zero() {
            return sign;
        }

        self.round(x.exact(), to)
    }

    fn round_to_integer(&mut self, a: u64, notes_change: bool) -> u64 {
        let x = self.unpack(a, self.format);

        if let Some(nan) = self.nan_of(&[x]) {
            return nan;
        }

        if x.is_infinite() || x.is_zero() {
            return x.effective_bits();
        }

        let number = x.exact();

        if number.exponent >= 0 {
            return x.bits;
        }

        let (kept, rest) = cut(number, -number.exponent);
        let integer = round_integer(kept, rest, x.is_negative, self.mode.rounding());

        if notes_change && rest != Rest::Nothing {
            self.raised |= INEXACT;
        }

        self.integer(integer, x.is_negative)
    }

    /// The word for an integer that the format has.
    fn integer(&mut self, significand: u128, is_negative: bool) -> u64 {
        if significand == 0 {
            return self.zero(is_negative);
        }

        let number = Exact {
            is_negative,
            significand,
            exponent: 0,
            has_rest: false,
        };

        self.round(number, self.format)
    }

    /// Round to an integer that fits `width` bits with a sign. Anything else
    /// becomes the smallest of them.
    fn round_within(&mut self, a: u64, width: u32) -> u64 {
        let x = self.unpack(a, self.format);
        let limit = 1u128 << (width - 1);

        if x.is_zero() {
            return x.effective_bits();
        }

        if let Some((integer, rest)) = self.nearest_integer(x, 0) {
            let largest = limit - u128::from(!x.is_negative);

            if integer <= largest {
                if rest != Rest::Nothing {
                    self.raised |= INEXACT;
                }

                return self.integer(integer, x.is_negative);
            }
        }

        self.raised |= INVALID;

        self.integer(limit, true)
    }

    /// The magnitude of a number times two to the power of `power`, as an
    /// integer, and what was cut off. `None` if it is far too large, or no
    /// number.
    fn nearest_integer(&self, x: Operand, power: i32) -> Option<(u128, Rest)> {
        const FAR_TOO_LARGE: i32 = 65;

        if x.is_nan() || x.is_infinite() {
            return None;
        }

        if x.is_zero() {
            return Some((0, Rest::Nothing));
        }

        let number = x.exact();
        let exponent = number.exponent + power;
        let highest_bit = 127 - number.significand.leading_zeros() as i32;

        if highest_bit + exponent >= FAR_TOO_LARGE {
            return None;
        }

        let (kept, rest) = cut(number, -exponent);
        let rounding = self.mode.rounding();

        Some((round_integer(kept, rest, x.is_negative, rounding), rest))
    }

    fn integer_of(&mut self, a: u64, power: u64, width: u32, is_signed: bool) -> u64 {
        let x = self.unpack(a, self.format);
        let all = u64::MAX >> (64 - width);

        if x.is_nan() {
            self.raised |= INVALID;

            return 0;
        }

        let largest = match (is_signed, x.is_negative) {
            (true, true) => 1 << (width - 1),
            (true, false) => (1 << (width - 1)) - 1,
            (false, true) => 0,
            (false, false) => all,
        };
        let nearest = self.nearest_integer(x, power as i32);
        let magnitude = match nearest {
            Some((integer, rest)) if integer <= largest.into() => {
                if rest != Rest::Nothing {
                    self.raised |= INEXACT;
                }

                integer as u64
            }
            _ => {
                self.raised |= INVALID;

                largest
            }
        };

        match x.is_negative {
            true => magnitude.wrapping_neg() & all,
            false => magnitude,
        }
    }

    /// The lower bits of the integer, and whether it is the same number.
    fn script_integer_of(&mut self, a: u64) -> (u64, bool) {
        const BITS: u32 = 32;
        let x = self.unpack(a, self.format);

        if x.is_nan() || x.is_infinite() {
            self.raised |= INVALID;

            return (0, false);
        }

        let number = x.exact();
        let is_beyond = number.exponent >= BITS as i32;
        let (magnitude, rest) = match is_beyond {
            true => (0, Rest::Nothing),
            false => cut(number, -number.exponent),
        };
        let largest = (1u128 << (BITS - 1)) - u128::from(!x.is_negative);
        let fits = !is_beyond && magnitude <= largest;
        let is_exact = rest == Rest::Nothing;

        if !fits {
            self.raised |= INVALID;
        } else if !is_exact {
            self.raised |= INEXACT;
        }

        let lower = magnitude as u32;
        let integer = match x.is_negative {
            true => lower.wrapping_neg(),
            false => lower,
        };
        // JavaScript has a negative zero, and a tiny number that counts as zero
        // is none.
        let is_other_zero = number.significand == 0 && a != 0;

        (integer.into(), fits && is_exact && !is_other_zero)
    }

    /// An integer divided by two to the power of `power`.
    fn convert_integer(&mut self, magnitude: u64, is_negative: bool, power: u64) -> u64 {
        if magnitude == 0 {
            return 0;
        }

        let number = Exact {
            is_negative,
            significand: magnitude.into(),
            exponent: -(power as i32),
            has_rest: false,
        };

        self.round(number, self.format)
    }
}

/// An estimate of `2^19 / (a + 1/2)` for 256 to 511, in the same range.
fn estimate_reciprocal(a: u64) -> u64 {
    ((1 << 19) / (2 * a + 1)).div_ceil(2)
}

/// The same for one divided by a square root, for 128 to 511.
fn estimate_reciprocal_root(a: u64) -> u64 {
    let middle = match a < 256 {
        true => 2 * a + 1,
        false => (a | 1) * 2,
    };
    let mut estimate = 512;

    while middle * (estimate + 1) * (estimate + 1) < 1 << 28 {
        estimate += 1;
    }

    estimate.div_ceil(2)
}

fn reciprocal_fixed(a: u64) -> u64 {
    if a >> 31 == 0 {
        return 0xffff_ffff;
    }

    estimate_reciprocal(a >> 23) << 23
}

fn reciprocal_root_fixed(a: u64) -> u64 {
    if a >> 30 == 0 {
        return 0xffff_ffff;
    }

    estimate_reciprocal_root(a >> 23) << 23
}

/// Estimates.
impl Unit {
    /// The field of the exponent and the fraction, moved up to 52 bits, of a
    /// finite number. That of a tiny one is as if it had a hidden bit.
    fn normal_fields(&self, bits: u64) -> (i32, u64) {
        const TOP: u32 = 52;
        let fraction_bits = self.format.fraction_bits();
        let field = bits >> fraction_bits & self.format.largest_field();
        let fraction = bits << (TOP - fraction_bits) & ((1 << TOP) - 1);

        if field != 0 {
            return (field as i32, fraction);
        }

        let shift = fraction.leading_zeros() - (63 - TOP);

        (1 - shift as i32, fraction << shift & ((1 << TOP) - 1))
    }

    fn reciprocal(&mut self, a: u64) -> u64 {
        let x = self.unpack(a, self.format);

        if let Some(nan) = self.nan_of(&[x]) {
            return nan;
        }

        if x.is_infinite() {
            return self.zero(x.is_negative);
        }

        if x.is_zero() {
            self.raised |= DIVISION_BY_ZERO;

            return self.infinity(x.is_negative);
        }

        let (field, fraction) = self.normal_fields(a);
        let bias = self.format.bias();

        // One divided by it is larger than any number.
        if field < -1 {
            self.raised |= OVERFLOW | INEXACT;
            let stays_finite = match self.mode.rounding() {
                Mode::UP => x.is_negative,
                Mode::DOWN => !x.is_negative,
                Mode::TO_ZERO => true,
                _ => false,
            };

            return self.infinity(x.is_negative) - u64::from(stays_finite);
        }

        // One divided by it is a tiny number.
        if field >= 2 * bias - 1 && self.mode.flushes(self.format) {
            self.raised |= UNDERFLOW;

            return self.zero(x.is_negative);
        }

        let estimate = estimate_reciprocal(256 | fraction >> 44);
        let result_field = 2 * bias - 1 - field;
        // The estimate has nine bits. The highest is the hidden one.
        let fraction_bits = self.format.fraction_bits();
        let significand = estimate << (fraction_bits - 8);
        let bits = match result_field {
            1.. => ((result_field as u64 - 1) << fraction_bits) + significand,
            _ => significand >> (1 - result_field),
        };

        self.zero(x.is_negative) | bits
    }

    fn reciprocal_root(&mut self, a: u64) -> u64 {
        let x = self.unpack(a, self.format);

        if let Some(nan) = self.nan_of(&[x]) {
            return nan;
        }

        if x.is_zero() {
            self.raised |= DIVISION_BY_ZERO;

            return self.infinity(x.is_negative);
        }

        if x.is_negative {
            return self.invalid();
        }

        if x.is_infinite() {
            return 0;
        }

        let (field, fraction) = self.normal_fields(a);
        let is_even = field & 1 == 0;
        let scaled = match is_even {
            true => 256 | fraction >> 44,
            false => 128 | fraction >> 45,
        };
        let result_field = (3 * self.format.bias() - 1 - field) / 2;
        let fraction_bits = self.format.fraction_bits();
        let significand = estimate_reciprocal_root(scaled) << (fraction_bits - 8);

        ((result_field as u64 - 1) << fraction_bits) + significand
    }

    fn reciprocal_exponent(&mut self, a: u64) -> u64 {
        let x = self.unpack(a, self.format);

        if let Some(nan) = self.nan_of(&[x]) {
            return nan;
        }

        let all = self.format.infinity();
        let field = a & all;
        let inverted = match field {
            0 => all - (1 << self.format.fraction_bits()),
            _ => !field & all,
        };

        self.zero(x.is_negative) | inverted
    }
}

#[cfg(test)]
pub(crate) mod tests;
