//! SIMD instructions that saturate.
//!
//! A result that does not fit becomes the nearest number that does, and FPSR.QC
//! is set and stays so. RAX's lifter leaves the flag out, so these instructions
//! are decoded here. Every lane says on its own whether it was limited.

use super::Arm;
use super::simd::{Shape, SignedShift, Vector};
use crate::lift::{LiftError, unsupported};
use crate::micro::{Reg, Tmp};
use crate::word::{BinOp, TerOp, UnOp, mask};

/// The number of FPSR.QC.
const SATURATED: u8 = 27;

/// For every lane, whether it was limited, as one bit.
type Limited = Vec<Tmp>;

/// What becomes of the lanes at the same place in two registers.
#[derive(Clone, Copy)]
enum OfTwo {
    Add,
    Subtract,
    /// By the low byte of the second lane, to the right if it is negative.
    Shift {
        is_rounding: bool,
    },
    /// The upper half of twice the product.
    HighProduct {
        is_rounding: bool,
    },
    /// The same, rounded and added to the lane of the destination.
    AddHighProduct,
    SubtractHighProduct,
}

impl OfTwo {
    fn is_product(self) -> bool {
        matches!(
            self,
            OfTwo::HighProduct { .. } | OfTwo::AddHighProduct | OfTwo::SubtractHighProduct
        )
    }
}

/// What becomes of twice the product of two lanes, which has twice their width.
#[derive(Clone, Copy)]
enum LongProduct {
    Keep,
    /// Add it to the lane of the destination.
    Add,
    Subtract,
}

/// What becomes of a lane of one register.
#[derive(Clone, Copy)]
enum OfOne {
    /// Add it to a lane of the destination that is signed if this one is not.
    AddOtherSign,
    Absolute,
    Negate,
}

/// Whether the lanes before and after an operation are signed.
#[derive(Clone, Copy)]
struct Signs {
    before: bool,
    after: bool,
}

/// The largest and the smallest number of a lane.
fn highest(is_signed: bool, width: u8) -> u64 {
    if is_signed {
        mask(width - 1)
    } else {
        mask(width)
    }
}

fn lowest(is_signed: bool, width: u8) -> u64 {
    if is_signed { 1 << (width - 1) } else { 0 }
}

/// Arithmetic on one lane.
impl Arm<'_> {
    /// `value`, or `limit` if it is outside.
    fn limited(&mut self, all: &mut Limited, is_outside: Tmp, limit: Tmp, value: Tmp) -> Tmp {
        all.push(is_outside);

        self.build.ter(TerOp::Ite, is_outside, limit, value)
    }

    /// The end of the numbers of a lane on the side that `is_below` names.
    fn end(&mut self, is_signed: bool, width: u8, is_below: Tmp) -> Tmp {
        let low = self.build.constant(width, lowest(is_signed, width));
        let high = self.build.constant(width, highest(is_signed, width));

        self.build.ter(TerOp::Ite, is_below, low, high)
    }

    fn limited_sum(&mut self, all: &mut Limited, is_signed: bool, a: Tmp, b: Tmp) -> Tmp {
        let width = self.build.width(a);
        let sum = self.build.bin(BinOp::Add, a, b);

        if !is_signed {
            let carry = self.build.bin(BinOp::Ult, sum, a);
            let limit = self.build.constant(width, mask(width));

            return self.limited(all, carry, limit, sum);
        }

        // Both operands have another sign than the sum.
        let changed_a = self.build.bin(BinOp::Xor, a, sum);
        let changed_b = self.build.bin(BinOp::Xor, b, sum);
        let both = self.build.bin(BinOp::And, changed_a, changed_b);
        let overflow = self.build.top(both);
        let is_negative = self.build.top(a);
        let limit = self.end(true, width, is_negative);

        self.limited(all, overflow, limit, sum)
    }

    fn limited_difference(&mut self, all: &mut Limited, is_signed: bool, a: Tmp, b: Tmp) -> Tmp {
        let width = self.build.width(a);
        let difference = self.build.bin(BinOp::Sub, a, b);

        if !is_signed {
            let borrow = self.build.bin(BinOp::Ult, a, b);
            let limit = self.build.constant(width, 0);

            return self.limited(all, borrow, limit, difference);
        }

        // The operands have different signs, and that of the first is lost.
        let differ = self.build.bin(BinOp::Xor, a, b);
        let changed = self.build.bin(BinOp::Xor, a, difference);
        let both = self.build.bin(BinOp::And, differ, changed);
        let overflow = self.build.top(both);
        let is_negative = self.build.top(a);
        let limit = self.end(true, width, is_negative);

        self.limited(all, overflow, limit, difference)
    }

    /// The sum of `old` and a number of the other kind, as a number like `old`.
    fn sum_of_other_sign(
        &mut self,
        all: &mut Limited,
        old_is_signed: bool,
        old: Tmp,
        a: Tmp,
    ) -> Tmp {
        let width = self.build.width(a);
        let sum = self.build.bin(BinOp::Add, old, a);

        if old_is_signed {
            // From a signed number up to the highest one there is always an
            // unsigned number of steps.
            let limit = self.build.constant(width, highest(true, width));
            let room = self.build.bin(BinOp::Sub, limit, old);
            let is_outside = self.build.bin(BinOp::Ult, room, a);

            return self.limited(all, is_outside, limit, sum);
        }

        // The sum is below `old` if a positive number carries, and if a
        // negative one does not borrow.
        let is_less = self.build.bin(BinOp::Ult, sum, old);
        let is_negative = self.build.top(a);
        let is_outside = self.build.bin(BinOp::Xor, is_less, is_negative);
        let limit = self.end(false, width, is_negative);

        self.limited(all, is_outside, limit, sum)
    }

    /// A number in a lane of `width` bits, which are less than it has.
    fn narrowed(&mut self, all: &mut Limited, signs: Signs, value: Tmp, width: u8) -> Tmp {
        let from = self.build.width(value);
        let low = self.build.extract(value, 0, width);
        let fits = if signs.before && signs.after {
            let extended = self.build.sext(low, from);

            self.build.bin(BinOp::Eq, extended, value)
        } else {
            let above = self.build.extract(value, width, from - width);

            self.build.eq_const(above, 0)
        };
        let is_outside = self.build.not(fits);
        let limit = if signs.before {
            let is_negative = self.build.top(value);

            self.end(signs.after, width, is_negative)
        } else {
            self.build.constant(width, mask(width))
        };

        self.limited(all, is_outside, limit, low)
    }

    fn shifted_left(&mut self, all: &mut Limited, signs: Signs, a: Tmp, distance: u8) -> Tmp {
        let width = self.build.width(a);
        let count = self.build.constant(width, distance.into());
        let shifted = self.build.bin(BinOp::Shl, a, count);
        let is_outside = if signs.after {
            let back = self.build.bin(BinOp::Ashr, shifted, count);
            let fits = self.build.bin(BinOp::Eq, back, a);

            self.build.not(fits)
        } else {
            // The bits that are shifted out, and a sign in any case.
            let lost = if signs.before {
                distance.max(1)
            } else {
                distance
            };

            if lost == 0 {
                return a;
            }

            let lost = self.build.extract(a, width - lost, lost);
            let fits = self.build.eq_const(lost, 0);

            self.build.not(fits)
        };
        let limit = if signs.before {
            let is_negative = self.build.top(a);

            self.end(signs.after, width, is_negative)
        } else {
            self.build.constant(width, mask(width))
        };

        self.limited(all, is_outside, limit, shifted)
    }

    fn limited_shift(&mut self, all: &mut Limited, kind: SignedShift, a: Tmp, amount: Tmp) -> Tmp {
        let width = self.build.width(a);
        let shifted = self.shift_by_lane(kind, a, amount);

        // A shift to the left loses nothing if it can be undone.
        let count = self.build.extract(amount, 0, 8);
        let is_right = self.build.top(count);
        let count = self.build.zext(count, width);
        let left = self.build.bin(BinOp::Shl, a, count);
        let undo = if kind.is_signed {
            BinOp::Ashr
        } else {
            BinOp::Lshr
        };
        let back = self.build.bin(undo, left, count);
        let is_same = self.build.bin(BinOp::Eq, back, a);
        let fits = self.build.bin(BinOp::Or, is_right, is_same);
        let is_outside = self.build.not(fits);
        let limit = if kind.is_signed {
            let is_negative = self.build.top(a);

            self.end(true, width, is_negative)
        } else {
            self.build.constant(width, mask(width))
        };

        self.limited(all, is_outside, limit, shifted)
    }

    /// The product of two signed lanes with twice their width.
    fn whole_product(&mut self, a: Tmp, b: Tmp) -> Tmp {
        let wide = 2 * self.build.width(a);
        let a = self.build.sext(a, wide);
        let b = self.build.sext(b, wide);

        self.build.bin(BinOp::Mul, a, b)
    }

    /// The upper half of twice a product, not limited yet and with twice the
    /// width of a lane.
    fn high_half_of_twice(&mut self, product: Tmp, is_rounding: bool) -> Tmp {
        let wide = self.build.width(product);
        let distance = wide / 2 - 1;
        let half = if is_rounding { 1 << (distance - 1) } else { 0 };
        let half = self.build.constant(wide, half);
        let sum = self.build.bin(BinOp::Add, product, half);
        let distance = self.build.constant(wide, distance.into());

        self.build.bin(BinOp::Ashr, sum, distance)
    }

    fn of_two(
        &mut self,
        all: &mut Limited,
        op: OfTwo,
        is_signed: bool,
        [a, b, old]: [Tmp; 3],
    ) -> Tmp {
        let width = self.build.width(a);
        let is_rounding = match op {
            OfTwo::Add => return self.limited_sum(all, is_signed, a, b),
            OfTwo::Subtract => return self.limited_difference(all, is_signed, a, b),
            OfTwo::Shift { is_rounding } => {
                let kind = SignedShift {
                    is_signed,
                    is_rounding,
                };

                return self.limited_shift(all, kind, a, b);
            }
            OfTwo::HighProduct { is_rounding } => is_rounding,
            OfTwo::AddHighProduct | OfTwo::SubtractHighProduct => true,
        };

        let mut product = self.whole_product(a, b);

        if matches!(op, OfTwo::SubtractHighProduct) {
            product = self.build.un(UnOp::Neg, product);
        }

        let mut result = self.high_half_of_twice(product, is_rounding);

        // The lane of the destination stands above the bits that are dropped,
        // so it can be added after them.
        if !matches!(op, OfTwo::HighProduct { .. }) {
            let old = self.build.sext(old, 2 * width);
            result = self.build.bin(BinOp::Add, old, result);
        }

        let signs = Signs {
            before: true,
            after: true,
        };

        self.narrowed(all, signs, result, width)
    }

    fn long_product(&mut self, all: &mut Limited, op: LongProduct, [a, b, old]: [Tmp; 3]) -> Tmp {
        let product = self.whole_product(a, b);
        let doubled = self.limited_sum(all, true, product, product);

        match op {
            LongProduct::Keep => doubled,
            LongProduct::Add => self.limited_sum(all, true, old, doubled),
            LongProduct::Subtract => self.limited_difference(all, true, old, doubled),
        }
    }

    fn of_one(&mut self, all: &mut Limited, op: OfOne, is_signed: bool, a: Tmp, old: Tmp) -> Tmp {
        let width = self.build.width(a);
        let negated = self.build.un(UnOp::Neg, a);
        let value = match op {
            // The instruction is named after the lane of the destination.
            OfOne::AddOtherSign => return self.sum_of_other_sign(all, is_signed, old, a),
            OfOne::Absolute => {
                let is_negative = self.build.top(a);

                self.build.ter(TerOp::Ite, is_negative, negated, a)
            }
            OfOne::Negate => negated,
        };
        // The lowest number has no positive counterpart.
        let is_lowest = self.build.eq_const(a, lowest(true, width));
        let limit = self.build.constant(width, highest(true, width));

        self.limited(all, is_lowest, limit, value)
    }
}

/// Decoding.
impl Arm<'_> {
    /// Translate an instruction that saturates. Returns false if it is not one.
    pub(super) fn saturating(&mut self) -> Result<bool, LiftError> {
        // Bit 28 is set for a single lane, which has bit 30 set as well.
        let is_vector = self.word & 0x9e00_0000 == 0x0e00_0000;
        let is_scalar = self.word & 0xde00_0000 == 0x5e00_0000;

        if !is_vector && !is_scalar {
            return Ok(false);
        }

        let mut all = Limited::new();
        let is_done = match (self.field(24, 1), self.field(10, 1)) {
            (0, 0) => {
                self.saturating_long_product(&mut all, is_scalar)?
                    || self.saturating_lane(&mut all, is_scalar)?
            }
            (0, _) => self.saturating_lanes(&mut all, is_scalar)?,
            (_, 0) => self.saturating_element(&mut all, is_scalar)?,
            (_, _) => self.saturating_shift(&mut all, is_scalar)?,
        };

        if is_done {
            self.note_saturation(all);
        }

        Ok(is_done)
    }

    /// Set FPSR.QC if a lane was limited.
    fn note_saturation(&mut self, all: Limited) {
        let mut any = self.build.constant(1, 0);

        for is_limited in all {
            any = self.build.bin(BinOp::Or, any, is_limited);
        }

        let below = self.build.constant(SATURATED, 0);
        let any = self.build.concat(any, below);
        let any = self.build.zext(any, 64);
        let status = self.build.lane(Reg::FPSR);
        let status = self.build.bin(BinOp::Or, status, any);
        self.build.set_lane(Reg::FPSR, status);
    }

    /// The lanes that an instruction works on. A scalar is the lowest one.
    fn saturating_shape(&self, width: u8, is_scalar: bool) -> Result<Shape, LiftError> {
        if is_scalar {
            return Ok(Shape::new(width, 1));
        }

        let bits = self.vector_width();

        if width == 64 && bits == 64 {
            return unsupported("a single 64-bit lane in a vector");
        }

        Ok(Shape::filling(width, bits))
    }

    /// The width of the factors of a product.
    fn factor_width(&self) -> Result<u8, LiftError> {
        match self.field(22, 2) {
            0b01 => Ok(16),
            0b10 => Ok(32),
            _ => unsupported("a saturating product of lanes of this width"),
        }
    }

    /// Operations on the lanes of two registers.
    fn saturating_lanes(&mut self, all: &mut Limited, is_scalar: bool) -> Result<bool, LiftError> {
        let is_signed = self.field(29, 1) == 0;
        let is_usual_group = self.field(21, 1) == 1;
        let op = match (is_usual_group, self.field(11, 5)) {
            (true, 0b00001) => OfTwo::Add,
            (true, 0b00101) => OfTwo::Subtract,
            (true, 0b01001) => OfTwo::Shift { is_rounding: false },
            (true, 0b01011) => OfTwo::Shift { is_rounding: true },
            (true, 0b10110) => OfTwo::HighProduct {
                is_rounding: !is_signed,
            },
            (false, 0b10000) if !is_signed => OfTwo::AddHighProduct,
            (false, 0b10001) if !is_signed => OfTwo::SubtractHighProduct,
            _ => return Ok(false),
        };
        let width = if op.is_product() {
            self.factor_width()?
        } else {
            8 << self.field(22, 2)
        };
        let shape = self.saturating_shape(width, is_scalar)?;
        let second = self.vector_register(self.field(16, 5) as u8);
        let second = self.lanes(second, shape);
        self.saturating_lanes_with(all, op, is_signed, shape, &second);

        Ok(true)
    }

    /// Combine each lane of the first register with one of `second`.
    fn saturating_lanes_with(
        &mut self,
        all: &mut Limited,
        op: OfTwo,
        is_signed: bool,
        shape: Shape,
        second: &[Tmp],
    ) {
        let first = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let old = self.lanes(old, shape);
        let mut lanes = Vec::new();

        for ((a, &b), old) in first.into_iter().zip(second).zip(old) {
            lanes.push(self.of_two(all, op, is_signed, [a, b, old]));
        }

        let result = self.assemble(&lanes);
        self.set_vector_register(self.destination(), result);
    }

    /// Products of the lanes of two registers with twice their width.
    fn saturating_long_product(
        &mut self,
        all: &mut Limited,
        is_scalar: bool,
    ) -> Result<bool, LiftError> {
        let is_group = self.field(21, 1) == 1 && self.field(10, 2) == 0;
        let is_signed = self.field(29, 1) == 0;

        if !is_group || !is_signed {
            return Ok(false);
        }

        let op = match self.field(12, 4) {
            0b1001 => LongProduct::Add,
            0b1011 => LongProduct::Subtract,
            0b1101 => LongProduct::Keep,
            _ => return Ok(false),
        };
        let width = self.factor_width()?;
        let second = self.vector_register(self.field(16, 5) as u8);
        let second = self.factors(second, width, is_scalar);
        self.long_products_with(all, op, is_scalar, &second);

        Ok(true)
    }

    /// The lanes of half a register, the upper one if Q is set, or the lowest.
    fn factors(&mut self, vector: Vector, width: u8, is_scalar: bool) -> Vec<Tmp> {
        if is_scalar {
            return vec![self.build.extract(vector[0], 0, width)];
        }

        let is_upper = self.vector_width() == 128;
        let half = vector[usize::from(is_upper)];

        self.lanes([half; 2], Shape::filling(width, 64))
    }

    fn long_products_with(
        &mut self,
        all: &mut Limited,
        op: LongProduct,
        is_scalar: bool,
        second: &[Tmp],
    ) {
        let width = self.build.width(second[0]);
        let first = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let first = self.factors(first, width, is_scalar);
        let old = self.lanes(old, Shape::new(2 * width, second.len() as u8));
        let mut lanes = Vec::new();

        for ((a, &b), old) in first.into_iter().zip(second).zip(old) {
            lanes.push(self.long_product(all, op, [a, b, old]));
        }

        let result = self.assemble(&lanes);
        self.set_vector_register(self.destination(), result);
    }

    /// Products of every lane with one lane of another register.
    fn saturating_element(
        &mut self,
        all: &mut Limited,
        is_scalar: bool,
    ) -> Result<bool, LiftError> {
        let is_signed = self.field(29, 1) == 0;
        let long = match (is_signed, self.field(12, 4)) {
            (true, 0b0011) => Some(LongProduct::Add),
            (true, 0b0111) => Some(LongProduct::Subtract),
            (true, 0b1011) => Some(LongProduct::Keep),
            _ => None,
        };
        let high = match (is_signed, self.field(12, 4)) {
            (true, 0b1100) => Some(OfTwo::HighProduct { is_rounding: false }),
            (true, 0b1101) => Some(OfTwo::HighProduct { is_rounding: true }),
            (false, 0b1101) => Some(OfTwo::AddHighProduct),
            (false, 0b1111) => Some(OfTwo::SubtractHighProduct),
            _ => None,
        };

        if long.is_none() && high.is_none() {
            return Ok(false);
        }

        let width = self.factor_width()?;
        let factor = self.element(width);

        if let Some(op) = long {
            let count = if is_scalar { 1 } else { 64 / width };
            self.long_products_with(all, op, is_scalar, &vec![factor; count.into()]);
        }

        if let Some(op) = high {
            let shape = self.saturating_shape(width, is_scalar)?;
            let factors = vec![factor; shape.count.into()];
            self.saturating_lanes_with(all, op, true, shape, &factors);
        }

        Ok(true)
    }

    /// Operations on the lanes of one register.
    fn saturating_lane(&mut self, all: &mut Limited, is_scalar: bool) -> Result<bool, LiftError> {
        if self.field(17, 5) != 0b10000 || self.field(10, 2) != 0b10 {
            return Ok(false);
        }

        let is_signed = self.field(29, 1) == 0;
        let width = 8 << self.field(22, 2);
        let op = match (self.field(12, 5), is_signed) {
            (0b00011, _) => OfOne::AddOtherSign,
            (0b00111, true) => OfOne::Absolute,
            (0b00111, false) => OfOne::Negate,
            (0b10010, false) => {
                let signs = Signs {
                    before: true,
                    after: false,
                };

                return self.saturating_narrow(all, signs, width, None, is_scalar);
            }
            (0b10100, _) => {
                let signs = Signs {
                    before: is_signed,
                    after: is_signed,
                };

                return self.saturating_narrow(all, signs, width, None, is_scalar);
            }
            _ => return Ok(false),
        };
        let shape = self.saturating_shape(width, is_scalar)?;
        let source = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let source = self.lanes(source, shape);
        let old = self.lanes(old, shape);
        let mut lanes = Vec::new();

        for (a, old) in source.into_iter().zip(old) {
            lanes.push(self.of_one(all, op, is_signed, a, old));
        }

        let result = self.assemble(&lanes);
        self.set_vector_register(self.destination(), result);

        Ok(true)
    }

    /// Lanes of `width` bits from those of twice the width, which are shifted
    /// to the right before.
    fn saturating_narrow(
        &mut self,
        all: &mut Limited,
        signs: Signs,
        width: u8,
        shift: Option<RightShift>,
        is_scalar: bool,
    ) -> Result<bool, LiftError> {
        if width > 32 {
            return unsupported("a narrowing operation on lanes of 128 bits");
        }

        let count = if is_scalar { 1 } else { 64 / width };
        let source = self.vector_register(self.first_source());
        let mut lanes = self.lanes(source, Shape::new(2 * width, count));

        for lane in &mut lanes {
            if let Some(shift) = shift {
                *lane = self.shifted_right(*lane, shift, signs.before);
            }

            *lane = self.narrowed(all, signs, *lane, width);
        }

        let [narrow, zero] = self.assemble(&lanes);
        let is_upper = !is_scalar && self.vector_width() == 128;
        let result = if is_upper {
            let [old, _] = self.vector_register(self.destination());

            [old, narrow]
        } else {
            [narrow, zero]
        };
        self.set_vector_register(self.destination(), result);

        Ok(true)
    }

    fn shifted_right(&mut self, a: Tmp, shift: RightShift, is_signed: bool) -> Tmp {
        let width = self.build.width(a);
        let op = if is_signed { BinOp::Ashr } else { BinOp::Lshr };
        let distance = self.build.constant(width, shift.distance.into());
        let shifted = self.build.bin(op, a, distance);

        if !shift.is_rounding {
            return shifted;
        }

        // Adding half of the divisor first adds the last bit shifted out.
        let last = self.build.extract(a, shift.distance - 1, 1);
        let last = self.build.zext(last, width);

        self.build.bin(BinOp::Add, shifted, last)
    }

    /// Shifts by a constant.
    fn saturating_shift(&mut self, all: &mut Limited, is_scalar: bool) -> Result<bool, LiftError> {
        let encoded = self.field(16, 7) as u8;

        // Without a width, these are constants of vectors.
        if self.field(23, 1) == 1 || encoded < 8 {
            return Ok(false);
        }

        let width = 8 << (encoded >> 3).ilog2();
        let is_signed = self.field(29, 1) == 0;
        let same = Signs {
            before: is_signed,
            after: is_signed,
        };
        let to_unsigned = Signs {
            before: true,
            after: false,
        };
        let (signs, is_left) = match (self.field(11, 5), is_signed) {
            (0b01100, false) => (to_unsigned, true),
            (0b01110, _) => (same, true),
            (0b10000 | 0b10001, false) => (to_unsigned, false),
            (0b10010 | 0b10011, _) => (same, false),
            _ => return Ok(false),
        };

        if !is_left {
            let shift = RightShift {
                distance: 2 * width - encoded,
                is_rounding: self.field(11, 1) == 1,
            };

            return self.saturating_narrow(all, signs, width, Some(shift), is_scalar);
        }

        let shape = self.saturating_shape(width, is_scalar)?;
        let source = self.vector_register(self.first_source());
        let mut lanes = self.lanes(source, shape);

        for lane in &mut lanes {
            *lane = self.shifted_left(all, signs, *lane, encoded - width);
        }

        let result = self.assemble(&lanes);
        self.set_vector_register(self.destination(), result);

        Ok(true)
    }
}

/// A shift to the right by at least one bit.
#[derive(Clone, Copy)]
struct RightShift {
    distance: u8,
    is_rounding: bool,
}
