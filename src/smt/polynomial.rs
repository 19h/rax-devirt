//! Arithmetic without carries, and the steps of AES, for z3.
//!
//! The arithmetic is written down with shifts and exclusive ors, unlike in
//! [`crate::polynomial`]. The substitutions are tables of that module.

use super::{choose, is_one};
use crate::polynomial::{self, PolynomialOp};
use z3::ast::BV;

/// z3 terms for one bit of a factor, see [`product`].
const TERMS_OF_A_BIT: u64 = 6;

/// z3 terms for the table of one byte, see [`substitute`].
const TERMS_OF_A_TABLE: u64 = 4 * 256;

/// z3 terms for one step of [`mix`].
const TERMS_OF_A_MIX: u64 = 40;

/// Most terms that [`encode`] makes.
pub(super) fn size(op: PolynomialOp, w: u8) -> u64 {
    match op {
        PolynomialOp::CarrylessProduct | PolynomialOp::CarrylessProductHigh => {
            TERMS_OF_A_BIT * u64::from(w) + 4
        }
        PolynomialOp::AesSubstitute
        | PolynomialOp::AesInverseSubstitute
        | PolynomialOp::Sm4Substitute => 4 * TERMS_OF_A_TABLE + 8,
        PolynomialOp::AesMix => TERMS_OF_A_MIX,
        PolynomialOp::AesInverseMix => 3 * TERMS_OF_A_MIX,
    }
}

/// The result for operands of `w` bits. An operation on one word ignores `b`.
pub(super) fn encode(op: PolynomialOp, w: u8, a: &BV, b: &BV) -> BV {
    let w = u32::from(w);

    match op {
        PolynomialOp::CarrylessProduct => product(a, b, w),
        PolynomialOp::CarrylessProductHigh => product(&a.zero_ext(w), b, w).extract(2 * w - 1, w),
        PolynomialOp::AesSubstitute
        | PolynomialOp::AesInverseSubstitute
        | PolynomialOp::Sm4Substitute => substitute(op, a),
        PolynomialOp::AesMix => mix(a),
        PolynomialOp::AesInverseMix => mix(&mix(&mix(a))),
    }
}

/// The sum of `a` shifted by the number of each bit of `b` that is set, as wide
/// as `a`. `b` has `bits` bits.
fn product(a: &BV, b: &BV, bits: u32) -> BV {
    let w = a.get_size();
    let mut sum = BV::from_u64(0, w);

    for bit in 0..bits {
        let shifted = a.bvshl(BV::from_u64(bit.into(), w));
        let is_set = b.extract(bit, bit).sign_ext(w - 1);

        sum = sum.bvxor(shifted.bvand(is_set));
    }

    sum
}

fn substitute(op: PolynomialOp, column: &BV) -> BV {
    let entries: Vec<Option<u64>> = (0..256)
        .map(|byte| Some(polynomial::value(op, 32, byte, 0) & 0xff))
        .collect();
    let replaced = |n: u32| {
        let select: Vec<_> = (8 * n..8 * n + 8)
            .map(|bit| is_one(&column.extract(bit, bit)))
            .collect();

        choose(&entries, &select, &|entry| {
            BV::from_u64(entry.unwrap_or(0), 8)
        })
    };
    let upper = replaced(3).concat(replaced(2));
    let lower = replaced(1).concat(replaced(0));

    upper.concat(lower)
}

/// Each byte becomes twice itself, three times the next one, and the others.
fn mix(column: &BV) -> BV {
    let turned = |bits: u32| {
        let low = column.extract(bits - 1, 0);

        low.concat(column.extract(31, bits))
    };
    let next = turned(8);
    let sum = twice_each_byte(&column.bvxor(&next));

    sum.bvxor(&next).bvxor(turned(16)).bvxor(turned(24))
}

/// All bytes times `x`. Where one becomes too long, 0x1b is subtracted.
fn twice_each_byte(column: &BV) -> BV {
    let word = |value: u64| BV::from_u64(value, 32);
    let too_long = column.bvlshr(word(7)).bvand(word(0x0101_0101));
    let shifted = column.bvand(word(0x7f7f_7f7f)).bvshl(word(1));

    shifted.bvxor(too_long.bvmul(word(0x1b)))
}
