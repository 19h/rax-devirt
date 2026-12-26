//! Floating-point instructions.
//!
//! RAX's lifter leaves out how they round and which exceptions they note, so
//! they are decoded here. The arithmetic is that of [`crate::float`].
//!
//! FPCR says how to round and what tiny numbers and NaNs become. A translation
//! pins the bits that it uses, so a term is about one way of rounding, and a
//! run records that FPCR has these bits. The exceptions of all lanes are added
//! to FPSR. The other rules that FPCR can select with FEAT_AFP do not exist
//! here, because the processor does not have that extension.

use super::Arm;
use super::simd::{Shape, Vector};
use crate::float::{FloatOp, Format, Mode, OVERFLOW};
use crate::lift::{LiftError, unsupported};
use crate::micro::{Flag, Reg, Tmp, Uop};
use crate::word::{BinOp, FlagRule, TerOp, mask};
use rax::smir::Condition;

/// How an instruction rounds.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Way {
    /// As FPCR says.
    Current,
    /// In the one way that these bits of a [`Mode`] stand for.
    Fixed(u8),
}

const NEAREST: Way = Way::Fixed(0);
const UP: Way = Way::Fixed(Mode::UP);
const DOWN: Way = Way::Fixed(Mode::DOWN);
const TO_ZERO: Way = Way::Fixed(Mode::TO_ZERO);
const AWAY: Way = Way::Fixed(Mode::AWAY);
const ODD: Way = Way::Fixed(Mode::ODD);

/// The arithmetic of one instruction.
struct Unit {
    /// Eight bits, which are pinned.
    mode: Tmp,
    /// The exceptions of every operation so far.
    raised: Vec<Tmp>,
}

/// What becomes of a lane of the first register and one of the second.
#[derive(Clone, Copy)]
enum OfTwo {
    Op(FloatOp),
    /// The product is added to the lane of the destination, or subtracted.
    MultiplyAdd {
        is_negated: bool,
    },
    /// All ones if the comparison holds. All but [`FloatOp::Equal`] have the
    /// second lane on the left.
    Compare {
        op: FloatOp,
        is_absolute: bool,
    },
    /// The magnitude of the difference.
    Distance,
    /// An operation on neighbouring lanes of the first and then of the second
    /// register.
    Pairs(FloatOp),
}

/// What becomes of a lane of a single register.
#[derive(Clone, Copy)]
enum OfOne {
    Op(FloatOp, Way),
    /// All ones if the comparison with zero holds.
    CompareZero {
        op: FloatOp,
        zero_is_first: bool,
    },
    ToInteger {
        is_signed: bool,
        way: Way,
    },
    FromInteger {
        is_signed: bool,
    },
    Absolute,
    Negate,
}

impl OfOne {
    fn way(self) -> Way {
        match self {
            OfOne::Op(_, way) | OfOne::ToInteger { way, .. } => way,
            _ => Way::Current,
        }
    }
}

/// A turn of a complex number by a multiple of 90 degrees.
#[derive(Clone, Copy)]
struct Turn(u32);

impl Turn {
    /// Whether the real and the imaginary part change places.
    fn is_odd(self) -> bool {
        self.0 & 1 == 1
    }

    /// Whether the part that is added to the real one is negated, and the same
    /// for the imaginary one.
    fn negates(self) -> [bool; 2] {
        [matches!(self.0, 1 | 2), self.0 >= 2]
    }
}

fn to_integer(is_signed: bool, width: u8) -> FloatOp {
    match (is_signed, width) {
        (true, 16) => FloatOp::ToSigned16,
        (true, 32) => FloatOp::ToSigned32,
        (true, _) => FloatOp::ToSigned64,
        (false, 16) => FloatOp::ToUnsigned16,
        (false, 32) => FloatOp::ToUnsigned32,
        (false, _) => FloatOp::ToUnsigned64,
    }
}

/// The condition with this number in an instruction.
fn condition_of(number: u32) -> Condition {
    use Condition::*;

    const ALL: [Condition; 16] = [
        Eq, Ne, Uge, Ult, Negative, Positive, Overflow, NoOverflow, Ugt, Ule, Sge, Slt, Sgt, Sle,
        Always, Always,
    ];

    ALL[number as usize]
}

/// Operations and their exceptions.
impl Arm<'_> {
    fn unit(&mut self, way: Way) -> Unit {
        // Two bits have a meaning in a mode, but not in FPCR.
        let (dropped, added) = match way {
            Way::Current => (Mode::AWAY | Mode::ODD, 0),
            Way::Fixed(rounding) => (Mode::ROUNDING, rounding),
        };
        let control = self.build.lane(Reg::FPCR);
        let mode = self.build.extract(control, Mode::LOWEST_BIT, 8);
        let kept = self.build.constant(8, u64::from(!dropped));
        let added = self.build.constant(8, u64::from(added));
        let mode = self.build.bin(BinOp::And, mode, kept);
        let mode = self.build.bin(BinOp::Or, mode, added);

        self.unit_with_mode(mode)
    }

    fn unit_with_mode(&mut self, mode: Tmp) -> Unit {
        self.build.ops.push(Uop::Pin { src: mode, w: 8 });

        Unit {
            mode,
            raised: Vec::new(),
        }
    }

    /// The result of an operation. Its exceptions are not noted.
    fn float_value(&mut self, unit: &Unit, op: FloatOp, format: Format, operands: &[Tmp]) -> Tmp {
        let mode = unit.mode;
        let [a, b, c] = [0, 1, 2].map(|n| operands.get(n).copied().unwrap_or(0));

        self.build.pure(op.result_width(format), |dst| Uop::Float {
            dst,
            op,
            format,
            mode,
            a,
            b,
            c,
        })
    }

    /// The exceptions of an operation, eight bits wide.
    fn exceptions(&mut self, unit: &Unit, op: FloatOp, format: Format, operands: &[Tmp]) -> Tmp {
        let mode = unit.mode;
        let [a, b, c] = [0, 1, 2].map(|n| operands.get(n).copied().unwrap_or(0));

        self.build.pure(8, |dst| Uop::Raised {
            dst,
            op,
            format,
            mode,
            a,
            b,
            c,
        })
    }

    /// The result of an operation whose exceptions are noted.
    fn compute(&mut self, unit: &mut Unit, op: FloatOp, format: Format, operands: &[Tmp]) -> Tmp {
        let raised = self.exceptions(unit, op, format, operands);
        unit.raised.push(raised);

        self.float_value(unit, op, format, operands)
    }

    /// Add the exceptions to FPSR.
    fn note_exceptions(&mut self, unit: Unit) {
        let mut all = self.build.constant(8, 0);

        for raised in unit.raised {
            all = self.build.bin(BinOp::Or, all, raised);
        }

        let status = self.build.lane(Reg::FPSR);
        let all = self.build.zext(all, 64);
        let status = self.build.bin(BinOp::Or, status, all);
        self.build.set_lane(Reg::FPSR, status);
    }

    /// The number with the other sign. A NaN has a sign, too.
    fn negated(&mut self, value: Tmp) -> Tmp {
        let width = self.build.width(value);
        let sign = self.build.constant(width, 1 << (width - 1));

        self.build.bin(BinOp::Xor, value, sign)
    }

    fn negated_if(&mut self, condition: bool, value: Tmp) -> Tmp {
        if condition {
            return self.negated(value);
        }

        value
    }

    fn magnitude(&mut self, value: Tmp) -> Tmp {
        let width = self.build.width(value);
        let others = self.build.constant(width, mask(width - 1));

        self.build.bin(BinOp::And, value, others)
    }
}

/// Instructions on scalar registers.
impl Arm<'_> {
    /// Translate a floating-point instruction. Returns false if it is not one
    /// or only moves bits in a way that is decoded elsewhere.
    pub(super) fn float(&mut self) -> Result<bool, LiftError> {
        let word = self.word;

        if word & 0x7f00_0000 == 0x1e00_0000 {
            return self.scalar_float();
        }

        if word & 0xff00_0000 == 0x1f00_0000 {
            return self.scalar_multiply_add();
        }

        // Bit 28 is set for a single lane, which has bit 30 set as well.
        let is_vector = word & 0x9e00_0000 == 0x0e00_0000;
        let is_scalar = word & 0xde00_0000 == 0x5e00_0000;

        if !is_vector && !is_scalar {
            return Ok(false);
        }

        let has_other_operand = self.field(24, 1) == 1;

        if has_other_operand && self.field(10, 1) == 0 {
            return self.float_with_element(is_scalar);
        }

        if has_other_operand {
            return Ok(self.half_constants() || self.fixed_point_lanes(is_scalar)?);
        }

        Ok(self.float_of_two(is_scalar)?
            || self.float_of_one(is_scalar)?
            || self.float_reduction(is_scalar)?
            || !is_scalar && self.float_of_pairs()?)
    }

    fn scalar_format(&self) -> Result<Format, LiftError> {
        match self.field(22, 2) {
            0b00 => Ok(Format::Single),
            0b01 => Ok(Format::Double),
            0b11 => Ok(Format::Half),
            _ => unsupported("a reserved floating-point format"),
        }
    }

    /// The number in the lowest lane of a register.
    fn scalar(&mut self, n: u8, format: Format) -> Tmp {
        let [low, _] = self.vector_register(n);

        self.build.extract(low, 0, format.width())
    }

    /// A scalar result clears the rest of the register.
    fn set_scalar(&mut self, value: Tmp) {
        let vector = self.assemble(&[value]);
        self.set_vector_register(self.destination(), vector);
    }

    fn second_source(&self) -> u8 {
        self.field(16, 5) as u8
    }

    fn scalar_float(&mut self) -> Result<bool, LiftError> {
        let has_wide_general = self.field(31, 1) == 1;

        if self.field(21, 1) == 0 {
            self.fixed_point_conversion()?;

            return Ok(true);
        }

        if self.field(10, 6) == 0 {
            return self.integer_conversion();
        }

        if has_wide_general {
            return Ok(false);
        }

        match self.field(10, 2) {
            0b01 => self.conditional_compare()?,
            0b10 => self.scalar_of_two()?,
            0b11 => self.conditional_select()?,
            _ if self.field(12, 1) == 1 => return self.half_constant(),
            _ if self.field(13, 1) == 1 => self.compare_scalars()?,
            _ if self.field(14, 1) == 1 => self.scalar_of_one()?,
            _ => return Ok(false),
        }

        Ok(true)
    }

    /// FMOV of a constant to a half register. The other formats are decoded
    /// with the constants of vectors.
    fn half_constant(&mut self) -> Result<bool, LiftError> {
        if self.scalar_format()? != Format::Half {
            return Ok(false);
        }

        if self.field(5, 5) != 0 {
            return unsupported("a reserved constant");
        }

        let value = self.build.constant(16, half_immediate(self.field(13, 8)));
        self.set_scalar(value);

        Ok(true)
    }

    /// The same for every half of a vector.
    fn half_constants(&mut self) -> bool {
        if self.word & 0xbff8_fc00 != 0x0f00_fc00 {
            return false;
        }

        let byte = self.field(16, 3) << 5 | self.field(5, 5);
        let value = self.build.constant(16, half_immediate(byte));
        let result = self.repeat(value, self.vector_width() / 16);
        self.set_vector_register(self.destination(), result);

        true
    }

    fn scalar_of_two(&mut self) -> Result<(), LiftError> {
        let format = self.scalar_format()?;
        let (op, is_negated) = match self.field(12, 4) {
            0b0000 => (FloatOp::Mul, false),
            0b0001 => (FloatOp::Div, false),
            0b0010 => (FloatOp::Add, false),
            0b0011 => (FloatOp::Sub, false),
            0b0100 => (FloatOp::Max, false),
            0b0101 => (FloatOp::Min, false),
            0b0110 => (FloatOp::MaxNumber, false),
            0b0111 => (FloatOp::MinNumber, false),
            0b1000 => (FloatOp::Mul, true),
            _ => return unsupported("a reserved operation on two numbers"),
        };
        let mut unit = self.unit(Way::Current);
        let a = self.scalar(self.first_source(), format);
        let b = self.scalar(self.second_source(), format);
        let result = self.compute(&mut unit, op, format, &[a, b]);
        let result = self.negated_if(is_negated, result);
        self.set_scalar(result);
        self.note_exceptions(unit);

        Ok(())
    }

    /// FMADD, FMSUB, FNMADD and FNMSUB.
    fn scalar_multiply_add(&mut self) -> Result<bool, LiftError> {
        let format = self.scalar_format()?;
        let negates_addend = self.field(21, 1) == 1;
        let negates_product = negates_addend != (self.field(15, 1) == 1);
        let mut unit = self.unit(Way::Current);
        let a = self.scalar(self.first_source(), format);
        let b = self.scalar(self.second_source(), format);
        let addend = self.scalar(self.field(10, 5) as u8, format);
        let a = self.negated_if(negates_product, a);
        let addend = self.negated_if(negates_addend, addend);
        let result = self.compute(&mut unit, FloatOp::AddProduct, format, &[addend, a, b]);
        self.set_scalar(result);
        self.note_exceptions(unit);

        Ok(true)
    }

    /// Square roots, rounding to integers, and other formats.
    fn scalar_of_one(&mut self) -> Result<(), LiftError> {
        let opcode = self.field(15, 6);
        let is_brain_conversion = opcode == 0b000110 && self.field(22, 2) == 0b01;
        let format = match is_brain_conversion {
            true => Format::Single,
            false => self.scalar_format()?,
        };
        let value = self.scalar(self.first_source(), format);

        // What only moves bits, or changes the sign.
        let moved = match opcode {
            0b000000 => Some(value),
            0b000001 => Some(self.magnitude(value)),
            0b000010 => Some(self.negated(value)),
            _ => None,
        };

        if let Some(result) = moved {
            self.set_scalar(result);

            return Ok(());
        }

        let is_within = opcode >> 2 == 0b0100;
        let (op, way) = match opcode {
            0b000011 => (FloatOp::Sqrt, Way::Current),
            0b000100 if format != Format::Single => (FloatOp::ToSingle, Way::Current),
            0b000101 if format != Format::Double => (FloatOp::ToDouble, Way::Current),
            0b000110 if is_brain_conversion => (FloatOp::ToBrain, Way::Current),
            0b000111 if format != Format::Half => (FloatOp::ToHalf, Way::Current),
            0b001000 => (FloatOp::Round, NEAREST),
            0b001001 => (FloatOp::Round, UP),
            0b001010 => (FloatOp::Round, DOWN),
            0b001011 => (FloatOp::Round, TO_ZERO),
            0b001100 => (FloatOp::Round, AWAY),
            0b001110 => (FloatOp::RoundExact, Way::Current),
            0b001111 => (FloatOp::Round, Way::Current),
            _ if is_within && format != Format::Half => {
                let way = match opcode & 1 {
                    0 => TO_ZERO,
                    _ => Way::Current,
                };
                let op = match opcode & 2 {
                    0 => FloatOp::RoundTo32,
                    _ => FloatOp::RoundTo64,
                };

                (op, way)
            }
            _ => return unsupported("a reserved operation on one number"),
        };
        let mut unit = self.unit(way);
        let result = self.compute(&mut unit, op, format, &[value]);
        self.set_scalar(result);
        self.note_exceptions(unit);

        Ok(())
    }

    fn conditional_select(&mut self) -> Result<(), LiftError> {
        let format = self.scalar_format()?;
        let condition = self.condition(condition_of(self.field(12, 4)))?;
        let yes = self.scalar(self.first_source(), format);
        let no = self.scalar(self.second_source(), format);
        let result = self.build.ter(TerOp::Ite, condition, yes, no);
        self.set_scalar(result);

        Ok(())
    }

    /// N, Z, C and V for a comparison, and its exceptions. A quiet NaN is one
    /// if `is_signaling`.
    fn comparison(&mut self, format: Format, operands: [Tmp; 2], is_signaling: bool) -> [Tmp; 5] {
        let unit = self.unit(Way::Current);
        let less = self.float_value(&unit, FloatOp::Less, format, &operands);
        let equal = self.float_value(&unit, FloatOp::Equal, format, &operands);
        let unordered = self.float_value(&unit, FloatOp::Unordered, format, &operands);
        let not_less = self.build.not(less);
        let noted = match is_signaling {
            true => FloatOp::Less,
            false => FloatOp::Equal,
        };
        let raised = self.exceptions(&unit, noted, format, &operands);

        [less, equal, not_less, unordered, raised]
    }

    fn set_comparison(&mut self, [n, z, c, v, raised]: [Tmp; 5]) {
        for (flag, bit) in [(Flag::N, n), (Flag::Z, z), (Flag::C, c), (Flag::V, v)] {
            self.build.set_flag(flag, FlagRule::Bit, bit);
        }

        let status = self.build.lane(Reg::FPSR);
        let raised = self.build.zext(raised, 64);
        let status = self.build.bin(BinOp::Or, status, raised);
        self.build.set_lane(Reg::FPSR, status);
    }

    /// FCMP and FCMPE.
    fn compare_scalars(&mut self) -> Result<(), LiftError> {
        if self.field(14, 2) != 0 || self.field(0, 3) != 0 {
            return unsupported("a reserved comparison");
        }

        let format = self.scalar_format()?;
        let is_with_zero = self.field(3, 1) == 1;

        if is_with_zero && self.second_source() != 0 {
            return unsupported("a reserved comparison with zero");
        }

        let a = self.scalar(self.first_source(), format);
        let b = match is_with_zero {
            true => self.build.constant(format.width(), 0),
            false => self.scalar(self.second_source(), format),
        };
        let is_signaling = self.field(4, 1) == 1;
        let result = self.comparison(format, [a, b], is_signaling);
        self.set_comparison(result);

        Ok(())
    }

    /// FCCMP and FCCMPE: the flags of the instruction if the condition does
    /// not hold.
    fn conditional_compare(&mut self) -> Result<(), LiftError> {
        let format = self.scalar_format()?;
        let condition = self.condition(condition_of(self.field(12, 4)))?;
        let a = self.scalar(self.first_source(), format);
        let b = self.scalar(self.second_source(), format);
        let is_signaling = self.field(4, 1) == 1;
        let [n, z, c, v, raised] = self.comparison(format, [a, b], is_signaling);
        let mut select = |value: Tmp, width: u8, otherwise: u32| {
            let otherwise = self.build.constant(width, otherwise.into());

            self.build.ter(TerOp::Ite, condition, value, otherwise)
        };
        let flags = self.word & 0b1111;
        let result = [
            select(n, 1, flags >> 3),
            select(z, 1, flags >> 2 & 1),
            select(c, 1, flags >> 1 & 1),
            select(v, 1, flags & 1),
            select(raised, 8, 0),
        ];
        self.set_comparison(result);

        Ok(())
    }

    /// Conversions between a number and an integer in a general register.
    fn integer_conversion(&mut self) -> Result<bool, LiftError> {
        let is_wide = self.field(31, 1) == 1;
        let (way, opcode) = (self.field(19, 2), self.field(16, 3));

        // FMOV of the upper half of a vector is decoded elsewhere.
        if self.field(22, 2) == 0b10 {
            return Ok(false);
        }

        let format = self.scalar_format()?;

        if (way, opcode) == (0b11, 0b110) && format == Format::Double && !is_wide {
            self.convert_for_javascript();

            return Ok(true);
        }

        let is_signed = opcode & 1 == 0;

        match (way, opcode) {
            (_, 0b000 | 0b001) => {
                let way = [NEAREST, UP, DOWN, TO_ZERO][way as usize];
                self.set_integer(format, is_signed, way, 0);
            }
            (0b00, 0b100 | 0b101) => self.set_integer(format, is_signed, AWAY, 0),
            (0b00, 0b010 | 0b011) => self.set_number(format, is_signed, 0),
            (0b00, 0b110) if self.has_general_width(format) => {
                let value = self.scalar(self.first_source(), format);
                self.set_general(self.destination(), value);
            }
            (0b00, 0b111) if self.has_general_width(format) => {
                let value = self.general(self.first_source());
                let value = self.build.extract(value, 0, format.width());
                self.set_scalar(value);
            }
            _ => return unsupported("a reserved conversion"),
        }

        Ok(true)
    }

    /// Whether FMOV can move a number of this format as it is.
    fn has_general_width(&self, format: Format) -> bool {
        let is_wide = self.field(31, 1) == 1;

        match format {
            Format::Double => is_wide,
            Format::Single => !is_wide,
            Format::Half | Format::Brain => true,
        }
    }

    /// The same with a fixed point: the integer counts parts of one.
    fn fixed_point_conversion(&mut self) -> Result<(), LiftError> {
        let is_wide = self.field(31, 1) == 1;
        let scale = self.field(10, 6);

        if !is_wide && scale < 32 {
            return unsupported("a reserved position of the point");
        }

        let format = self.scalar_format()?;
        let places = 64 - scale as u8;
        let is_signed = self.field(16, 1) == 0;

        match (self.field(19, 2), self.field(17, 2)) {
            (0b00, 0b01) => self.set_number(format, is_signed, places),
            (0b11, 0b00) => self.set_integer(format, is_signed, TO_ZERO, places),
            _ => return unsupported("a reserved conversion"),
        }

        Ok(())
    }

    /// Convert the number in a SIMD register to an integer in a general one.
    fn set_integer(&mut self, format: Format, is_signed: bool, way: Way, places: u8) {
        let width = if self.field(31, 1) == 1 { 64 } else { 32 };
        let mut unit = self.unit(way);
        let value = self.scalar(self.first_source(), format);
        let places = self.build.constant(8, places.into());
        let op = to_integer(is_signed, width);
        let result = self.compute(&mut unit, op, format, &[value, places]);
        self.set_general(self.destination(), result);
        self.note_exceptions(unit);
    }

    /// Convert the integer in a general register to a number in a SIMD one.
    fn set_number(&mut self, format: Format, is_signed: bool, places: u8) {
        let width = if self.field(31, 1) == 1 { 64 } else { 32 };
        let mut unit = self.unit(Way::Current);
        let integer = self.general(self.first_source());
        let integer = self.build.extract(integer, 0, width);
        let result = self.number_of(&mut unit, format, integer, is_signed, places);
        self.set_scalar(result);
        self.note_exceptions(unit);
    }

    /// The number that an integer stands for, divided by two to the power of
    /// `places`.
    fn number_of(
        &mut self,
        unit: &mut Unit,
        format: Format,
        integer: Tmp,
        is_signed: bool,
        places: u8,
    ) -> Tmp {
        let integer = self.extend(integer, 64, is_signed);
        let places = self.build.constant(8, places.into());
        let op = match is_signed {
            true => FloatOp::FromSigned,
            false => FloatOp::FromUnsigned,
        };

        self.compute(unit, op, format, &[integer, places])
    }

    /// FJCVTZS: Z says whether the result is the same number.
    fn convert_for_javascript(&mut self) {
        let format = Format::Double;
        let mut unit = self.unit(TO_ZERO);
        let value = self.scalar(self.first_source(), format);
        let result = self.compute(&mut unit, FloatOp::ToScript, format, &[value]);
        let is_same = self.float_value(&unit, FloatOp::IsScriptInteger, format, &[value]);
        self.set_general(self.destination(), result);
        self.build.set_flag(Flag::Z, FlagRule::Bit, is_same);

        for flag in [Flag::N, Flag::C, Flag::V] {
            self.build.set_flag_const(flag, false);
        }

        self.note_exceptions(unit);
    }
}

/// The half that eight bits of an instruction stand for.
fn half_immediate(byte: u32) -> u64 {
    let sign = byte >> 7;
    let is_small = byte >> 6 & 1 == 1;
    let exponent = if is_small { 0x3000 } else { 0x4000 };

    u64::from(sign << 15 | exponent | (byte & 0x3f) << 6)
}

/// Instructions on lanes. A single lane is a vector that has no others.
impl Arm<'_> {
    fn float_shape(&self, format: Format, is_scalar: bool) -> Result<Shape, LiftError> {
        let bits = self.vector_width();

        if is_scalar {
            return Ok(Shape::new(format.width(), 1));
        }

        if format == Format::Double && bits == 64 {
            return unsupported("a vector of a single double");
        }

        Ok(Shape::filling(format.width(), bits))
    }

    /// Bit 22 tells doubles from singles.
    fn usual_format(&self) -> Format {
        match self.field(22, 1) {
            1 => Format::Double,
            _ => Format::Single,
        }
    }

    fn set_float_lanes(&mut self, unit: Unit, lanes: &[Tmp]) {
        let result = self.assemble(lanes);
        self.set_vector_register(self.destination(), result);
        self.note_exceptions(unit);
    }

    /// Operations on the lanes of two registers.
    fn float_of_two(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        let is_half = self.word & 0x0060_c400 == 0x0040_0400;
        let is_usual = self.word & 0x0020_c400 == 0x0020_c400;

        if !is_half && !is_usual {
            return Ok(false);
        }

        let format = match is_half {
            true => Format::Half,
            false => self.usual_format(),
        };
        let (u, a, opcode) = (self.field(29, 1), self.field(23, 1), self.field(11, 3));

        // FMLAL, FMLSL and the same with the upper half.
        let is_widening = matches!((u, opcode), (0, 0b101) | (1, 0b001));

        if is_widening && is_usual && !is_scalar {
            if format == Format::Double {
                return unsupported("a reserved operation on two vectors");
            }

            let second = self.vector_register(self.second_source());
            let bits = self.vector_width();
            let factors = self.half_of_halves(second, u == 1, bits);
            self.widening_multiply_add(a == 1, u == 1, &factors);

            return Ok(true);
        }

        let compare = |op, is_absolute| OfTwo::Compare { op, is_absolute };
        let what = match (u, a, opcode) {
            (0, 0, 0b000) => OfTwo::Op(FloatOp::MaxNumber),
            (0, 1, 0b000) => OfTwo::Op(FloatOp::MinNumber),
            (0, _, 0b001) => OfTwo::MultiplyAdd { is_negated: a == 1 },
            (0, 0, 0b010) => OfTwo::Op(FloatOp::Add),
            (0, 1, 0b010) => OfTwo::Op(FloatOp::Sub),
            (0, 0, 0b011) => OfTwo::Op(FloatOp::MulExtended),
            (0, 0, 0b100) => compare(FloatOp::Equal, false),
            (0, 0, 0b110) => OfTwo::Op(FloatOp::Max),
            (0, 1, 0b110) => OfTwo::Op(FloatOp::Min),
            (0, 0, 0b111) => OfTwo::Op(FloatOp::ReciprocalStep),
            (0, 1, 0b111) => OfTwo::Op(FloatOp::RootStep),
            (1, 0, 0b000) => OfTwo::Pairs(FloatOp::MaxNumber),
            (1, 1, 0b000) => OfTwo::Pairs(FloatOp::MinNumber),
            (1, 0, 0b010) => OfTwo::Pairs(FloatOp::Add),
            (1, 1, 0b010) => OfTwo::Distance,
            (1, 0, 0b011) => OfTwo::Op(FloatOp::Mul),
            (1, 0, 0b100) => compare(FloatOp::LessEqual, false),
            (1, 1, 0b100) => compare(FloatOp::Less, false),
            (1, 0, 0b101) => compare(FloatOp::LessEqual, true),
            (1, 1, 0b101) => compare(FloatOp::Less, true),
            (1, 0, 0b110) => OfTwo::Pairs(FloatOp::Max),
            (1, 1, 0b110) => OfTwo::Pairs(FloatOp::Min),
            (1, 0, 0b111) => OfTwo::Op(FloatOp::Div),
            _ => return unsupported("a reserved operation on two vectors"),
        };
        let has_scalar_form = match what {
            OfTwo::Compare { .. } | OfTwo::Distance => true,
            OfTwo::Op(op) => matches!(
                op,
                FloatOp::MulExtended | FloatOp::ReciprocalStep | FloatOp::RootStep
            ),
            OfTwo::MultiplyAdd { .. } | OfTwo::Pairs(_) => false,
        };

        if is_scalar && !has_scalar_form {
            return unsupported("a reserved operation on two scalars");
        }

        let shape = self.float_shape(format, is_scalar)?;
        let mut unit = self.unit(Way::Current);
        let first = self.vector_register(self.first_source());
        let second = self.vector_register(self.second_source());
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let second = self.lanes(second, shape);
        let old = self.lanes(old, shape);
        let mut results = Vec::new();

        if let OfTwo::Pairs(op) = what {
            let all: Vec<Tmp> = first.into_iter().chain(second).collect();

            for pair in all.chunks(2) {
                results.push(self.compute(&mut unit, op, format, pair));
            }
        } else {
            for ((&n, &m), &d) in first.iter().zip(&second).zip(&old) {
                results.push(self.lane_of_two(&mut unit, format, what, [n, m, d]));
            }
        }

        self.set_float_lanes(unit, &results);

        Ok(true)
    }

    /// One lane from lanes of both sources and of the destination.
    fn lane_of_two(
        &mut self,
        unit: &mut Unit,
        format: Format,
        what: OfTwo,
        [n, m, d]: [Tmp; 3],
    ) -> Tmp {
        match what {
            OfTwo::Op(op) | OfTwo::Pairs(op) => self.compute(unit, op, format, &[n, m]),
            OfTwo::MultiplyAdd { is_negated } => {
                let n = self.negated_if(is_negated, n);

                self.compute(unit, FloatOp::AddProduct, format, &[d, n, m])
            }
            OfTwo::Compare { op, is_absolute } => {
                let [n, m] = match is_absolute {
                    true => [n, m].map(|lane| self.magnitude(lane)),
                    false => [n, m],
                };
                let operands = match op {
                    FloatOp::Equal => [n, m],
                    _ => [m, n],
                };
                let holds = self.compute(unit, op, format, &operands);

                self.build.sext(holds, format.width())
            }
            OfTwo::Distance => {
                let difference = self.compute(unit, FloatOp::Sub, format, &[n, m]);

                self.magnitude(difference)
            }
        }
    }

    /// Operations on the lanes of one register.
    fn float_of_one(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        let is_half = self.word & 0x007e_0c00 == 0x0078_0800;
        let is_usual = self.word & 0x003e_0c00 == 0x0020_0800;

        if !is_half && !is_usual {
            return Ok(false);
        }

        let (u, a, opcode) = (self.field(29, 1), self.field(23, 1), self.field(12, 5));

        if is_usual && matches!(opcode, 0b10110 | 0b10111) {
            return self.lanes_in_other_format(is_scalar);
        }

        let format = match is_half {
            true => Format::Half,
            false => self.usual_format(),
        };
        let compare = |op, zero_is_first| OfOne::CompareZero { op, zero_is_first };
        let is_signed = u == 0;
        let is_single = format == Format::Single;
        let what = match (u, a, opcode) {
            (0, 1, 0b01100) => compare(FloatOp::Less, true),
            (0, 1, 0b01101) => compare(FloatOp::Equal, false),
            (0, 1, 0b01110) => compare(FloatOp::Less, false),
            (1, 1, 0b01100) => compare(FloatOp::LessEqual, true),
            (1, 1, 0b01101) => compare(FloatOp::LessEqual, false),
            (0, 1, 0b01111) => OfOne::Absolute,
            (1, 1, 0b01111) => OfOne::Negate,
            (0, 0, 0b11000) => OfOne::Op(FloatOp::Round, NEAREST),
            (0, 0, 0b11001) => OfOne::Op(FloatOp::Round, DOWN),
            (0, 1, 0b11000) => OfOne::Op(FloatOp::Round, UP),
            (0, 1, 0b11001) => OfOne::Op(FloatOp::Round, TO_ZERO),
            (1, 0, 0b11000) => OfOne::Op(FloatOp::Round, AWAY),
            (1, 0, 0b11001) => OfOne::Op(FloatOp::RoundExact, Way::Current),
            (1, 1, 0b11001) => OfOne::Op(FloatOp::Round, Way::Current),
            (_, 0, 0b11010) => OfOne::ToInteger {
                is_signed,
                way: NEAREST,
            },
            (_, 0, 0b11011) => OfOne::ToInteger {
                is_signed,
                way: DOWN,
            },
            (_, 1, 0b11010) => OfOne::ToInteger { is_signed, way: UP },
            (_, 1, 0b11011) => OfOne::ToInteger {
                is_signed,
                way: TO_ZERO,
            },
            (_, 0, 0b11100) => OfOne::ToInteger {
                is_signed,
                way: AWAY,
            },
            (_, 0, 0b11101) => OfOne::FromInteger { is_signed },
            (0, 1, 0b11100) if is_single => OfOne::Op(FloatOp::ReciprocalFixed, Way::Current),
            (1, 1, 0b11100) if is_single => OfOne::Op(FloatOp::ReciprocalRootFixed, Way::Current),
            (0, 1, 0b11101) => OfOne::Op(FloatOp::Reciprocal, Way::Current),
            (1, 1, 0b11101) => OfOne::Op(FloatOp::ReciprocalRoot, Way::Current),
            (0, 1, 0b11111) if is_scalar => OfOne::Op(FloatOp::ReciprocalExponent, Way::Current),
            (1, 1, 0b11111) if !is_scalar => OfOne::Op(FloatOp::Sqrt, Way::Current),
            (0, 0, 0b11110) if !is_half => OfOne::Op(FloatOp::RoundTo32, TO_ZERO),
            (0, 0, 0b11111) if !is_half => OfOne::Op(FloatOp::RoundTo64, TO_ZERO),
            (1, 0, 0b11110) if !is_half => OfOne::Op(FloatOp::RoundTo32, Way::Current),
            (1, 0, 0b11111) if !is_half => OfOne::Op(FloatOp::RoundTo64, Way::Current),
            _ => return Ok(false),
        };
        let has_scalar_form = match what {
            OfOne::CompareZero { .. } | OfOne::ToInteger { .. } | OfOne::FromInteger { .. } => true,
            OfOne::Op(op, _) => matches!(
                op,
                FloatOp::Reciprocal | FloatOp::ReciprocalRoot | FloatOp::ReciprocalExponent
            ),
            OfOne::Absolute | OfOne::Negate => false,
        };

        if is_scalar && !has_scalar_form {
            return unsupported("a reserved operation on a scalar");
        }

        let shape = self.float_shape(format, is_scalar)?;
        let source = self.vector_register(self.first_source());
        let lanes = self.lanes(source, shape);

        if let OfOne::Absolute | OfOne::Negate = what {
            let results: Vec<Tmp> = lanes
                .into_iter()
                .map(|lane| match what {
                    OfOne::Absolute => self.magnitude(lane),
                    _ => self.negated(lane),
                })
                .collect();
            let result = self.assemble(&results);
            self.set_vector_register(self.destination(), result);

            return Ok(true);
        }

        let mut unit = self.unit(what.way());
        let mut results = Vec::new();

        for lane in lanes {
            results.push(self.lane_of_one(&mut unit, format, what, lane));
        }

        self.set_float_lanes(unit, &results);

        Ok(true)
    }

    fn lane_of_one(&mut self, unit: &mut Unit, format: Format, what: OfOne, lane: Tmp) -> Tmp {
        match what {
            OfOne::Op(op, _) => self.compute(unit, op, format, &[lane]),
            OfOne::CompareZero { op, zero_is_first } => {
                let zero = self.build.constant(format.width(), 0);
                let operands = match zero_is_first {
                    true => [zero, lane],
                    false => [lane, zero],
                };
                let holds = self.compute(unit, op, format, &operands);

                self.build.sext(holds, format.width())
            }
            OfOne::ToInteger { is_signed, .. } => {
                let op = to_integer(is_signed, format.width());
                let places = self.build.constant(8, 0);

                self.compute(unit, op, format, &[lane, places])
            }
            OfOne::FromInteger { is_signed } => self.number_of(unit, format, lane, is_signed, 0),
            OfOne::Absolute => self.magnitude(lane),
            OfOne::Negate => self.negated(lane),
        }
    }

    /// Conversions between fixed point and floating point.
    fn fixed_point_lanes(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        let is_shift = self.field(23, 1) == 0 && self.field(19, 4) != 0;
        let is_from_integer = match self.field(11, 5) {
            0b11100 => true,
            0b11111 => false,
            _ => return Ok(false),
        };

        if !is_shift {
            return Ok(false);
        }

        let encoded = self.field(16, 7) as u8;
        let format = match encoded >> 3 {
            0b1000.. => Format::Double,
            0b0100.. => Format::Single,
            0b0010.. => Format::Half,
            _ => return unsupported("a reserved conversion of lanes"),
        };
        let places = 2 * format.width() - encoded;
        let is_signed = self.field(29, 1) == 0;
        let shape = self.float_shape(format, is_scalar)?;
        let mut unit = self.unit(match is_from_integer {
            true => Way::Current,
            false => TO_ZERO,
        });
        let source = self.vector_register(self.first_source());
        let mut results = Vec::new();

        for lane in self.lanes(source, shape) {
            results.push(match is_from_integer {
                true => self.number_of(&mut unit, format, lane, is_signed, places),
                false => {
                    let op = to_integer(is_signed, format.width());
                    let places = self.build.constant(8, places.into());

                    self.compute(&mut unit, op, format, &[lane, places])
                }
            });
        }

        self.set_float_lanes(unit, &results);

        Ok(true)
    }

    /// FCVTN, FCVTXN, BFCVTN and FCVTL. The narrow numbers are in the lower
    /// half of a register, or in the upper one if Q is set.
    fn lanes_in_other_format(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        let is_double = self.field(22, 1) == 1;
        let is_upper = self.field(30, 1) == 1;
        let (narrow, wide) = match is_double {
            true => (Format::Single, Format::Double),
            false => (Format::Half, Format::Single),
        };
        let source = self.vector_register(self.first_source());

        match (self.field(29, 1), self.field(23, 1), self.field(12, 5)) {
            (0, 0, 0b10111) if !is_scalar => {
                let op = match is_double {
                    true => FloatOp::ToDouble,
                    false => FloatOp::ToSingle,
                };
                let mut unit = self.unit(Way::Current);
                let half = [source[usize::from(is_upper)]; 2];
                let mut results = Vec::new();

                for lane in self.lanes(half, Shape::filling(narrow.width(), 64)) {
                    results.push(self.compute(&mut unit, op, narrow, &[lane]));
                }

                self.set_float_lanes(unit, &results);
            }
            (0, 0, 0b10110) if !is_scalar => {
                let op = match is_double {
                    true => FloatOp::ToSingle,
                    false => FloatOp::ToHalf,
                };
                self.narrow_lanes(source, op, wide, Way::Current);
            }
            (0, 1, 0b10110) if !is_scalar && !is_double => {
                self.narrow_lanes(source, FloatOp::ToBrain, wide, Way::Current);
            }
            (1, 0, 0b10110) if is_double && is_scalar => {
                let mut unit = self.unit(ODD);
                let value = self.build.extract(source[0], 0, 64);
                let result = self.compute(&mut unit, FloatOp::ToSingle, wide, &[value]);
                self.set_float_lanes(unit, &[result]);
            }
            (1, 0, 0b10110) if is_double => {
                self.narrow_lanes(source, FloatOp::ToSingle, wide, ODD);
            }
            _ => return Ok(false),
        }

        Ok(true)
    }

    fn narrow_lanes(&mut self, source: Vector, op: FloatOp, from: Format, way: Way) {
        let mut unit = self.unit(way);
        let mut results = Vec::new();

        for lane in self.lanes(source, Shape::filling(from.width(), 128)) {
            results.push(self.compute(&mut unit, op, from, &[lane]));
        }

        let word = self.pack(&results);
        let is_upper = self.field(30, 1) == 1;
        let result = match is_upper {
            true => {
                let [low, _] = self.vector_register(self.destination());

                [low, word]
            }
            false => [word, self.build.constant(64, 0)],
        };
        self.set_vector_register(self.destination(), result);
        self.note_exceptions(unit);
    }

    /// One number from all lanes of a vector, or from two lanes.
    fn float_reduction(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        if self.word & 0x003e_0c00 != 0x0030_0800 {
            return Ok(false);
        }

        let is_smallest = self.field(23, 1) == 1;
        let op = match (self.field(12, 5), is_smallest) {
            (0b01100, false) => FloatOp::MaxNumber,
            (0b01100, true) => FloatOp::MinNumber,
            (0b01101, false) if is_scalar => FloatOp::Add,
            (0b01111, false) => FloatOp::Max,
            (0b01111, true) => FloatOp::Min,
            _ => return Ok(false),
        };
        let is_half = self.field(29, 1) == 0;
        let has_size = self.field(22, 1) == 1;
        let format = match (is_half, has_size) {
            (true, false) => Format::Half,
            (false, _) => self.usual_format(),
            (true, true) => return unsupported("a reserved reduction"),
        };
        let shape = match is_scalar {
            true => Shape::new(format.width(), 2),
            false => Shape::filling(format.width(), self.vector_width()),
        };

        if !is_scalar && !is_half && shape != Shape::new(32, 4) {
            return unsupported("a reserved reduction");
        }

        let mut unit = self.unit(Way::Current);
        let source = self.vector_register(self.first_source());
        let mut lanes = self.lanes(source, shape);

        // Halves of halves, so which NaN is the result follows from the order.
        while lanes.len() > 1 {
            let pairs = std::mem::take(&mut lanes);

            for pair in pairs.chunks(2) {
                lanes.push(self.compute(&mut unit, op, format, pair));
            }
        }

        self.set_float_lanes(unit, &lanes);

        Ok(true)
    }

    /// Products of every lane with one lane of another register.
    fn float_with_element(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        let (u, opcode) = (self.field(29, 1), self.field(12, 4));
        let size = self.field(22, 2);
        let (low, middle, high) = (self.field(21, 1), self.field(20, 1), self.field(11, 1));
        let is_turned_product = u == 1 && opcode & 0b1001 == 0b0001;

        if is_turned_product && !is_scalar {
            return self.turned_product_with_element();
        }

        // Products of halves that become singles.
        if size == 0b10 && !is_scalar && opcode & 0b0011 == 0 && opcode >> 3 == u {
            let register = self.vector_register(self.field(16, 4) as u8);
            let halves = self.lanes(register, Shape::filling(16, 128));
            let factor = halves[(high << 2 | low << 1 | middle) as usize];
            let count = usize::from(self.vector_width() / 32);
            let is_negated = opcode >> 2 & 1 == 1;
            self.widening_multiply_add(is_negated, u == 1, &vec![factor; count]);

            return Ok(true);
        }

        if u == 0 && opcode == 0b1111 && size & 1 == 1 && !is_scalar {
            self.brain_product_with_element(size == 0b11);

            return Ok(true);
        }

        let what = match (u, opcode) {
            (0, 0b0001) => OfTwo::MultiplyAdd { is_negated: false },
            (0, 0b0101) => OfTwo::MultiplyAdd { is_negated: true },
            (0, 0b1001) => OfTwo::Op(FloatOp::Mul),
            (1, 0b1001) => OfTwo::Op(FloatOp::MulExtended),
            _ => return Ok(false),
        };
        let (format, index, register) = match size {
            0b00 => (
                Format::Half,
                high << 2 | low << 1 | middle,
                self.field(16, 4),
            ),
            0b10 => (Format::Single, high << 1 | low, self.field(16, 5)),
            0b11 if low == 0 => (Format::Double, high, self.field(16, 5)),
            _ => return unsupported("a reserved product with an element"),
        };
        let shape = self.float_shape(format, is_scalar)?;
        let mut unit = self.unit(Way::Current);
        let first = self.vector_register(self.first_source());
        let second = self.vector_register(register as u8);
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let old = self.lanes(old, shape);
        let factor = self.lanes(second, Shape::filling(format.width(), 128))[index as usize];
        let mut results = Vec::new();

        for (&n, &d) in first.iter().zip(&old) {
            results.push(self.lane_of_two(&mut unit, format, what, [n, factor, d]));
        }

        self.set_float_lanes(unit, &results);

        Ok(true)
    }

    /// The halves in the lower or upper half of `bits` bits of a vector.
    fn half_of_halves(&mut self, vector: Vector, is_upper: bool, bits: u8) -> Vec<Tmp> {
        let mut lanes = self.lanes(vector, Shape::filling(16, bits));
        let upper = lanes.split_off(lanes.len() / 2);

        if is_upper { upper } else { lanes }
    }

    /// FMLAL and FMLSL: products of halves are added to singles.
    fn widening_multiply_add(&mut self, is_negated: bool, is_upper: bool, factors: &[Tmp]) {
        let format = Format::Single;
        let bits = self.vector_width();
        let mut unit = self.unit(Way::Current);
        let first = self.vector_register(self.first_source());
        let first = self.half_of_halves(first, is_upper, bits);
        let old = self.vector_register(self.destination());
        let old = self.lanes(old, Shape::filling(32, bits));
        let mut results = Vec::new();

        for ((n, &m), d) in first.into_iter().zip(factors).zip(old) {
            let n = self.negated_if(is_negated, n);
            results.push(self.compute(&mut unit, FloatOp::AddProductOfHalves, format, &[d, n, m]));
        }

        self.set_float_lanes(unit, &results);
    }
}

/// Complex numbers, with the real part in the lower lane, and products of
/// `bfloat16` numbers.
impl Arm<'_> {
    fn float_of_pairs(&mut self) -> Result<bool, LiftError> {
        let is_extra = self.word & 0x0020_8400 == 0x0000_8400 && self.field(29, 1) == 1;

        if !is_extra {
            return Ok(false);
        }

        let (size, opcode) = (self.field(22, 2), self.field(11, 4));
        let is_wide = self.field(30, 1) == 1;

        match (opcode, size) {
            (0b1000..=0b1011, 0b01..) => {
                let format = self.scalar_like_format(size)?;
                let shape = self.float_shape(format, false)?;
                let second = self.vector_register(self.second_source());
                let second = self.lanes(second, shape);
                self.turned_product(format, Turn(opcode & 3), &second);
            }
            (0b1100 | 0b1110, 0b01..) => {
                let format = self.scalar_like_format(size)?;
                let turn = if opcode == 0b1100 { Turn(1) } else { Turn(3) };
                self.turned_sum(format, turn)?;
            }
            (0b1111, 0b01) => {
                let second = self.vector_register(self.second_source());
                let bits = self.vector_width();
                let factors = self.lanes(second, Shape::filling(32, bits));
                self.brain_dot_product(&factors);
            }
            (0b1111, 0b11) => {
                let second = self.vector_register(self.second_source());
                let halves = self.lanes(second, Shape::filling(16, 128));
                let factors: Vec<Tmp> = halves
                    .into_iter()
                    .skip(usize::from(is_wide))
                    .step_by(2)
                    .collect();
                self.brain_multiply_add(&factors);
            }
            (0b1101, 0b01) if is_wide => self.brain_matrix_product(),
            _ => return Ok(false),
        }

        Ok(true)
    }

    fn scalar_like_format(&self, size: u32) -> Result<Format, LiftError> {
        match size {
            0b01 => Ok(Format::Half),
            0b10 => Ok(Format::Single),
            0b11 => Ok(Format::Double),
            _ => unsupported("complex numbers of this size"),
        }
    }

    /// FCADD: add a number that is turned by 90 or 270 degrees.
    fn turned_sum(&mut self, format: Format, turn: Turn) -> Result<(), LiftError> {
        let shape = self.float_shape(format, false)?;
        let mut unit = self.unit(Way::Current);
        let first = self.vector_register(self.first_source());
        let second = self.vector_register(self.second_source());
        let first = self.lanes(first, shape);
        let second = self.lanes(second, shape);
        let is_real_negated = turn.0 == 1;
        let mut results = Vec::new();

        for (n, m) in first.chunks(2).zip(second.chunks(2)) {
            let real = self.negated_if(is_real_negated, m[1]);
            let imaginary = self.negated_if(!is_real_negated, m[0]);
            results.push(self.compute(&mut unit, FloatOp::Add, format, &[n[0], real]));
            results.push(self.compute(&mut unit, FloatOp::Add, format, &[n[1], imaginary]));
        }

        self.set_float_lanes(unit, &results);

        Ok(())
    }

    /// FCMLA: add the products of one part of each number of the first register
    /// with a number of the second that is turned.
    fn turned_product(&mut self, format: Format, turn: Turn, second: &[Tmp]) {
        let shape = Shape::filling(format.width(), self.vector_width());
        let mut unit = self.unit(Way::Current);
        let first = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let old = self.lanes(old, shape);
        let [negates_real, negates_imaginary] = turn.negates();
        let part = usize::from(turn.is_odd());
        let mut results = Vec::new();

        for ((n, m), d) in first.chunks(2).zip(second.chunks(2)).zip(old.chunks(2)) {
            let factor = n[part];
            let real = self.negated_if(negates_real, m[part]);
            let imaginary = self.negated_if(negates_imaginary, m[1 - part]);
            let op = FloatOp::AddProduct;
            results.push(self.compute(&mut unit, op, format, &[d[0], factor, real]));
            results.push(self.compute(&mut unit, op, format, &[d[1], factor, imaginary]));
        }

        self.set_float_lanes(unit, &results);
    }

    fn turned_product_with_element(&mut self) -> Result<bool, LiftError> {
        let (low, high) = (self.field(21, 1), self.field(11, 1));
        let is_wide = self.field(30, 1) == 1;
        let (format, index) = match self.field(22, 2) {
            0b01 if is_wide || high == 0 => (Format::Half, high << 1 | low),
            0b10 if is_wide && low == 0 => (Format::Single, high),
            _ => return unsupported("a reserved product with a complex element"),
        };
        let second = self.vector_register(self.second_source());
        let all = self.lanes(second, Shape::filling(format.width(), 128));
        let number = &all[2 * index as usize..][..2];
        let count = self.vector_width() / format.width() / 2;
        let turn = Turn(self.field(13, 2));
        self.turned_product(format, turn, &number.repeat(usize::from(count)));

        Ok(true)
    }

    /// The single with the same value as a `bfloat16`, which is its upper half.
    fn brain_to_single(&mut self, value: Tmp) -> Tmp {
        let zeros = self.build.constant(16, 0);

        self.build.concat(value, zeros)
    }

    fn brain_product_with_element(&mut self, is_long: bool) {
        let (low, middle, high) = (self.field(21, 1), self.field(20, 1), self.field(11, 1));

        if is_long {
            let register = self.vector_register(self.field(16, 4) as u8);
            let halves = self.lanes(register, Shape::filling(16, 128));
            let factor = halves[(high << 2 | low << 1 | middle) as usize];
            self.brain_multiply_add(&[factor; 4]);

            return;
        }

        let register = self.vector_register(self.second_source());
        let pairs = self.lanes(register, Shape::filling(32, 128));
        let factor = pairs[(high << 1 | low) as usize];
        let count = usize::from(self.vector_width() / 32);
        self.brain_dot_product(&vec![factor; count]);
    }

    /// BFMLALB and BFMLALT: products of every other number are added to
    /// singles.
    fn brain_multiply_add(&mut self, factors: &[Tmp]) {
        let format = Format::Single;
        let is_top = self.field(30, 1) == 1;
        let mut unit = self.unit(Way::Current);
        let first = self.vector_register(self.first_source());
        let first = self.lanes(first, Shape::filling(16, 128));
        let first = first.into_iter().skip(usize::from(is_top)).step_by(2);
        let old = self.vector_register(self.destination());
        let old = self.lanes(old, Shape::filling(32, 128));
        let mut results = Vec::new();

        for ((n, &m), d) in first.zip(factors).zip(old) {
            let [n, m] = [n, m].map(|value| self.brain_to_single(value));
            results.push(self.compute(&mut unit, FloatOp::AddProduct, format, &[d, n, m]));
        }

        self.set_float_lanes(unit, &results);
    }

    /// The arithmetic of BFDOT and BFMMLA, which does not depend on FPCR and
    /// notes no exceptions.
    fn brain_unit(&mut self) -> Unit {
        let mode = Mode::ODD | Mode::FLUSH | Mode::DEFAULT_NAN;
        let mode = self.build.constant(8, mode.into());

        self.unit_with_mode(mode)
    }

    /// An operation of this arithmetic. A result that is too large is infinite,
    /// although it rounds to odd.
    fn brain_value(&mut self, unit: &Unit, op: FloatOp, operands: [Tmp; 2]) -> Tmp {
        let format = Format::Single;
        let value = self.float_value(unit, op, format, &operands);
        let raised = self.exceptions(unit, op, format, &operands);
        let is_too_large = self
            .build
            .extract(raised, OVERFLOW.trailing_zeros() as u8, 1);
        let one = self.build.constant(32, 1);
        let next = self.build.bin(BinOp::Add, value, one);

        self.build.ter(TerOp::Ite, is_too_large, next, value)
    }

    /// `sum + (a0 * b0 + a1 * b1)`, where `a` and `b` are two numbers each.
    fn brain_dot_step(&mut self, unit: &Unit, sum: Tmp, a: Tmp, b: Tmp) -> Tmp {
        let products = [0, 16].map(|lsb| {
            let factors = [a, b].map(|pair| {
                let number = self.build.extract(pair, lsb, 16);

                self.brain_to_single(number)
            });

            self.brain_value(unit, FloatOp::Mul, factors)
        });
        let more = self.brain_value(unit, FloatOp::Add, products);

        self.brain_value(unit, FloatOp::Add, [sum, more])
    }

    /// BFDOT.
    fn brain_dot_product(&mut self, factors: &[Tmp]) {
        let shape = Shape::filling(32, self.vector_width());
        let unit = self.brain_unit();
        let first = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let old = self.lanes(old, shape);
        let mut results = Vec::new();

        for ((n, &m), d) in first.into_iter().zip(factors).zip(old) {
            results.push(self.brain_dot_step(&unit, d, n, m));
        }

        let result = self.assemble(&results);
        self.set_vector_register(self.destination(), result);
    }

    /// BFMMLA: the product of two rows of four numbers with two rows.
    fn brain_matrix_product(&mut self) {
        let shape = Shape::filling(32, 128);
        let unit = self.brain_unit();
        let first = self.vector_register(self.first_source());
        let second = self.vector_register(self.second_source());
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let second = self.lanes(second, shape);
        let mut results = self.lanes(old, shape);

        for (at, sum) in results.iter_mut().enumerate() {
            let (row, column) = (at / 2, at % 2);

            for pair in 0..2 {
                let (n, m) = (first[2 * row + pair], second[2 * column + pair]);
                *sum = self.brain_dot_step(&unit, *sum, n, m);
            }
        }

        let result = self.assemble(&results);
        self.set_vector_register(self.destination(), result);
    }
}
