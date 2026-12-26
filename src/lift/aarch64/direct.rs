//! Instructions that are decoded here because RAX does not lift them.
//!
//! They are SIMD instructions that compilers use all the time: constants, a
//! lane as a scalar, EXT, SLI, SRI, dot products and products with one element.
//! The encodings and their meaning are those of the architecture manual. As for
//! every other instruction, each step is compared with RAX's interpreter.

use super::Arm;
use super::simd::{Long, Shape, Vector};
use crate::lift::{LiftError, unsupported};
use crate::micro::Tmp;
use crate::word::{BinOp, mask};

/// What a vector constant is used for.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Constant {
    /// It replaces the register.
    Move,
    /// Its bits are set in the register.
    Set,
    /// Its bits are cleared in the register.
    Clear,
}

/// A vector constant as the instruction encodes it.
#[derive(Clone, Copy)]
struct Immediate {
    /// Eight bits that the constant is made of.
    byte: u64,
    /// How the constant is made of them.
    mode: u32,
    is_inverted: bool,
}

impl Immediate {
    fn usage(self) -> Constant {
        // The odd modes that shift, except those that shift ones in.
        let combines = self.mode & 1 == 1 && self.mode < 12;

        match (combines, self.is_inverted) {
            (false, _) => Constant::Move,
            (true, false) => Constant::Set,
            (true, true) => Constant::Clear,
        }
    }

    /// The 64-bit word that every word of the vector is made with.
    fn word(self) -> u64 {
        let byte = self.byte;
        let twice = |half: u64| half << 32 | half;
        let word = match self.mode {
            0..=7 => twice(byte << (8 * (self.mode / 2))),
            8..=11 => twice(byte << 16 | byte) << (8 * (self.mode / 2 - 4)),
            12 => twice(byte << 8 | 0xff),
            13 => twice(byte << 16 | 0xffff),
            14 if self.is_inverted => {
                // Every bit becomes a byte, and nothing is inverted.
                return (0..8)
                    .filter(|bit| byte >> bit & 1 == 1)
                    .fold(0, |word, bit| word | 0xff << (8 * bit));
            }
            14 => byte * 0x0101_0101_0101_0101,
            _ => return self.floating_point(),
        };
        let is_complement = self.is_inverted && self.usage() == Constant::Move;

        if is_complement { !word } else { word }
    }

    /// The bits of a small number, as two single or one double.
    fn floating_point(self) -> u64 {
        let sign = self.byte >> 7;
        let is_small = self.byte >> 6 & 1 == 1;
        let fraction = self.byte & 0x3f;

        if self.is_inverted {
            let exponent = if is_small { 0x3fc0 } else { 0x4000 };

            return sign << 63 | exponent << 48 | fraction << 48;
        }

        let exponent = if is_small { 0x3e00 } else { 0x4000 };
        let single = sign << 31 | exponent << 16 | fraction << 19;

        single << 32 | single
    }
}

impl Arm<'_> {
    /// Translate an instruction that is decoded here. Returns false if it is
    /// not one.
    pub(super) fn direct(&mut self) -> Result<bool, LiftError> {
        let word = self.word;

        if word & 0x9ff8_0c00 == 0x0f00_0400 {
            return self.vector_constant();
        }

        if word & 0xffa0_1fe0 == 0x1e20_1000 {
            self.scalar_constant();

            return Ok(true);
        }

        if word & 0xffe0_fc00 == 0x5e00_0400 {
            return self.scalar_lane();
        }

        if word & 0xbfe0_8400 == 0x2e00_0000 {
            return self.concatenated_bytes();
        }

        if word & 0x9fe0_fc00 == 0x0e80_9400 || word & 0xbfe0_fc00 == 0x0e80_9c00 {
            self.dot_product_of_vectors();

            return Ok(true);
        }

        // SUDOT and USDOT with one element.
        if word & 0xbf40_f400 == 0x0f00_f000 {
            let is_first_signed = self.field(23, 1) == 0;
            let factor = self.element(32);
            self.dot_product_with(factor, [is_first_signed, !is_first_signed]);

            return Ok(true);
        }

        if word & 0xdfe0_f400 == 0x4e80_a400 {
            return self.matrix_product();
        }

        let is_insertion = matches!(self.field(10, 6), 0b010001 | 0b010101);
        let is_vector_shift = word & 0xbf80_0000 == 0x2f00_0000;
        let is_scalar_shift = word & 0xff80_0000 == 0x7f00_0000;

        if is_insertion && (is_vector_shift || is_scalar_shift) {
            return self.shift_and_insert(is_scalar_shift);
        }

        if word & 0x9f00_0400 == 0x0f00_0000 {
            return self.product_with_element();
        }

        Ok(false)
    }

    /// Width of the vectors: 64 bits, or 128 if Q is set.
    pub(super) fn vector_width(&self) -> u8 {
        if self.field(30, 1) == 1 { 128 } else { 64 }
    }

    /// Clear the upper word if the instruction works on 64 bits.
    fn set_result(&mut self, bits: u8, [low, high]: Vector) {
        let high = if bits > 64 {
            high
        } else {
            self.build.constant(64, 0)
        };

        self.set_vector_register(self.destination(), [low, high]);
    }

    /// MOVI, MVNI, ORR and BIC with an immediate, and FMOV of a constant.
    fn vector_constant(&mut self) -> Result<bool, LiftError> {
        let bits = self.vector_width();
        let immediate = Immediate {
            byte: u64::from(self.field(16, 3) << 5 | self.field(5, 5)),
            mode: self.field(12, 4),
            is_inverted: self.field(29, 1) == 1,
        };

        if immediate.mode == 15 && immediate.is_inverted && bits == 64 {
            return unsupported("a reserved vector constant");
        }

        let old = self.vector_register(self.destination());
        let usage = immediate.usage();
        let constant = self.build.constant(64, immediate.word());
        let others = self.build.not(constant);
        let result = old.map(|word| match usage {
            Constant::Move => constant,
            Constant::Set => self.build.bin(BinOp::Or, word, constant),
            Constant::Clear => self.build.bin(BinOp::And, word, others),
        });
        self.set_result(bits, result);

        Ok(true)
    }

    /// FMOV of a constant to a single or double register.
    fn scalar_constant(&mut self) {
        let is_double = self.field(22, 1) == 1;
        let width = if is_double { 64 } else { 32 };
        let immediate = Immediate {
            byte: u64::from(self.field(13, 8)),
            mode: 15,
            is_inverted: is_double,
        };
        let constant = self.build.constant(width, immediate.word() & mask(width));
        let result = self.assemble(&[constant]);

        self.set_vector_register(self.destination(), result);
    }

    /// DUP of a lane to a scalar register, which is also called MOV.
    fn scalar_lane(&mut self) -> Result<bool, LiftError> {
        let encoded = self.field(16, 5);
        let size = encoded.trailing_zeros();

        if size > 3 {
            return unsupported("a reserved lane");
        }

        let source = self.vector_register(self.first_source());
        let lanes = self.lanes(source, Shape::filling(8 << size, 128));
        let index = encoded >> (size + 1);
        let result = self.assemble(&[lanes[index as usize]]);
        self.set_vector_register(self.destination(), result);

        Ok(true)
    }

    /// EXT: neighbouring bytes of two registers, one above the other.
    fn concatenated_bytes(&mut self) -> Result<bool, LiftError> {
        let bits = self.vector_width();
        let first_byte = self.field(11, 4) as usize;
        let bytes = Shape::filling(8, bits);

        if first_byte >= usize::from(bytes.count) {
            return unsupported("EXT past the end of a register");
        }

        let low = self.vector_register(self.first_source());
        let high = self.vector_register(self.field(16, 5) as u8);
        let mut lanes = self.lanes(low, bytes);
        lanes.extend(self.lanes(high, bytes));
        let result = self.assemble(&lanes[first_byte..][..usize::from(bytes.count)]);
        self.set_result(bits, result);

        Ok(true)
    }

    /// SLI and SRI: shift a lane and keep the bits of the destination that
    /// nothing is shifted into.
    fn shift_and_insert(&mut self, is_scalar: bool) -> Result<bool, LiftError> {
        let encoded = self.field(16, 7) as u8;

        if encoded < 8 {
            return unsupported("a reserved shift of vectors");
        }

        let width = 8 << (encoded >> 3).ilog2();
        let bits = self.vector_width();

        if width == 64 && !is_scalar && bits == 64 {
            return unsupported("a shift of a single 64-bit lane in a vector");
        }

        let shape = if is_scalar {
            Shape::new(64, 1)
        } else {
            Shape::filling(width, bits)
        };

        if is_scalar && width != 64 {
            return unsupported("a scalar shift of less than 64 bits");
        }

        let is_left = self.field(12, 1) == 1;
        let source = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let result = self.zip(shape, source, old, |arm, source, old| {
            if is_left {
                let distance = encoded - width;
                let kept = arm.build.extract(source, 0, width - distance);

                return arm.insert(old, kept, distance);
            }

            let distance = 2 * width - encoded;

            if distance == width {
                return old;
            }

            let kept = arm.build.extract(source, distance, width - distance);

            arm.insert(old, kept, 0)
        });
        self.set_result(shape.bits(), result);

        Ok(true)
    }

    /// SDOT, UDOT and USDOT of two vectors.
    fn dot_product_of_vectors(&mut self) {
        let bits = self.vector_width();
        let factors = self.vector_register(self.field(16, 5) as u8);
        let factors = self.lanes(factors, Shape::filling(32, bits));
        let is_mixed = self.field(11, 1) == 1;
        let is_signed = self.field(29, 1) == 0;
        let signs = if is_mixed {
            [false, true]
        } else {
            [is_signed; 2]
        };

        self.dot_product(&factors, signs);
    }

    /// The same with the four bytes of `factor` for every lane.
    fn dot_product_with(&mut self, factor: Tmp, signs: [bool; 2]) {
        let count = self.vector_width() / 32;

        self.dot_product(&vec![factor; count.into()], signs);
    }

    /// Add the products of its four bytes to each 32-bit lane. The second
    /// factors of a lane are the bytes of one of `factors`. `signs` says for
    /// both factors whether they are signed.
    fn dot_product(&mut self, factors: &[Tmp], signs: [bool; 2]) {
        let shape = Shape::new(32, factors.len() as u8);
        let first = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let first = self.lanes(first, shape);
        let mut sums = self.lanes(old, shape);

        for ((sum, first), &second) in sums.iter_mut().zip(first).zip(factors) {
            *sum = self.with_products_of_bytes(*sum, [first, second], signs);
        }

        let result = self.assemble(&sums);
        self.set_vector_register(self.destination(), result);
    }

    /// `sum` and the products of the bytes at the same places in two words.
    fn with_products_of_bytes(&mut self, sum: Tmp, words: [Tmp; 2], signs: [bool; 2]) -> Tmp {
        let mut sum = sum;

        for lsb in (0..self.build.width(words[0])).step_by(8) {
            let [a, b] = [0, 1].map(|n| {
                let byte = self.build.extract(words[n], lsb, 8);

                self.extend(byte, 32, signs[n])
            });
            let product = self.build.bin(BinOp::Mul, a, b);
            sum = self.build.bin(BinOp::Add, sum, product);
        }

        sum
    }

    /// SMMLA, UMMLA and USMMLA: the product of two matrices, which is added to
    /// a third one. The factors have two rows of eight bytes, the result has
    /// two rows of two words.
    fn matrix_product(&mut self) -> Result<bool, LiftError> {
        let is_mixed = self.field(11, 1) == 1;
        let is_signed = self.field(29, 1) == 0;

        if is_mixed && !is_signed {
            return unsupported("a reserved product of matrices");
        }

        let signs = if is_mixed {
            [false, true]
        } else {
            [is_signed; 2]
        };
        let rows = self.vector_register(self.first_source());
        let columns = self.vector_register(self.field(16, 5) as u8);
        let old = self.vector_register(self.destination());
        let mut sums = self.lanes(old, Shape::new(32, 4));

        for (n, sum) in sums.iter_mut().enumerate() {
            *sum = self.with_products_of_bytes(*sum, [rows[n / 2], columns[n % 2]], signs);
        }

        let result = self.assemble(&sums);
        self.set_vector_register(self.destination(), result);

        Ok(true)
    }

    /// The lane that an instruction names as its second factor. If it has 16
    /// bits, it is in one of the first 16 registers.
    pub(super) fn element(&mut self, width: u8) -> Tmp {
        let (low, middle, high) = (self.field(21, 1), self.field(20, 1), self.field(11, 1));
        let (index, register) = if width == 16 {
            (high << 2 | low << 1 | middle, self.field(16, 4))
        } else {
            (high << 1 | low, self.field(16, 5))
        };
        let factors = self.vector_register(register as u8);

        self.lanes(factors, Shape::filling(width, 128))[index as usize]
    }

    /// Integer products of every lane with one lane of another register.
    fn product_with_element(&mut self) -> Result<bool, LiftError> {
        let bits = self.vector_width();
        let width = match self.field(22, 2) {
            0b01 => 16,
            0b10 => 32,
            _ => return unsupported("a product with an element that is no integer"),
        };
        let is_signed = self.field(29, 1) == 0;
        let is_upper = bits == 128;

        let first = self.vector_register(self.first_source());
        let old = self.vector_register(self.destination());
        let factor = self.element(width);
        let is_dot_product = self.field(12, 4) == 0b1110 && width == 32;

        if is_dot_product {
            self.dot_product_with(factor, [is_signed; 2]);

            return Ok(true);
        }

        let long = match self.field(12, 4) {
            0b0010 => Some(Long::MultiplyAccumulate),
            0b0110 => Some(Long::MultiplySubtract),
            0b1010 => Some(Long::Multiply),
            _ => None,
        };

        if let Some(kind) = long {
            let lanes = self.widened(first, width, is_upper, is_signed);
            let factor = self.extend(factor, 2 * width, is_signed);
            let factors = vec![factor; lanes.len()];
            let result = self.long(kind, &lanes, &factors, old);
            self.set_result(128, result);

            return Ok(true);
        }

        let accumulate = match (self.field(12, 4), is_signed) {
            (0b1000, true) => None,
            (0b0000, false) => Some(BinOp::Add),
            (0b0100, false) => Some(BinOp::Sub),
            _ => return unsupported("a reserved product with an element"),
        };
        let shape = Shape::filling(width, bits);
        let result = self.zip(shape, first, old, |arm, lane, old| {
            let product = arm.build.bin(BinOp::Mul, lane, factor);

            match accumulate {
                Some(op) => arm.build.bin(op, old, product),
                None => product,
            }
        });
        self.set_result(bits, result);

        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One constant of every kind, from the assembler.
    #[test]
    fn vector_constants_expand_as_documented() {
        let constant = |mode, is_inverted, byte| Immediate {
            byte,
            mode,
            is_inverted,
        };

        for (immediate, usage, word) in [
            (
                constant(0, false, 0x12),
                Constant::Move,
                0x0000_0012_0000_0012,
            ),
            (
                constant(5, false, 0x12),
                Constant::Set,
                0x0012_0000_0012_0000,
            ),
            (
                constant(6, true, 0x12),
                Constant::Move,
                0xedff_ffff_edff_ffff,
            ),
            (
                constant(3, true, 0x12),
                Constant::Clear,
                0x0000_1200_0000_1200,
            ),
            (
                constant(10, false, 0x12),
                Constant::Move,
                0x1200_1200_1200_1200,
            ),
            (
                constant(9, true, 0x12),
                Constant::Clear,
                0x0012_0012_0012_0012,
            ),
            (
                constant(12, false, 0x12),
                Constant::Move,
                0x0000_12ff_0000_12ff,
            ),
            (
                constant(13, true, 0x12),
                Constant::Move,
                0xffed_0000_ffed_0000,
            ),
            (
                constant(14, false, 0x12),
                Constant::Move,
                0x1212_1212_1212_1212,
            ),
            (
                constant(14, true, 0x81),
                Constant::Move,
                0xff00_0000_0000_00ff,
            ),
            (
                constant(15, false, 0x70),
                Constant::Move,
                0x3f80_0000_3f80_0000,
            ),
            (
                constant(15, true, 0x70),
                Constant::Move,
                0x3ff0_0000_0000_0000,
            ),
            (
                constant(15, true, 0x80),
                Constant::Move,
                0xc000_0000_0000_0000,
            ),
        ] {
            let mode = immediate.mode;

            assert!(immediate.usage() == usage, "usage in mode {mode}");
            assert_eq!(immediate.word(), word, "mode {mode}");
        }
    }
}
