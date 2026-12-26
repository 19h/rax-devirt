//! Arithmetic on polynomials whose coefficients are bits.
//!
//! Bit `n` of a word is the coefficient of `x^n`. A sum is an exclusive or, so
//! nothing carries from one bit to the next. AES calculates with bytes in this
//! way. It replaces a product by the remainder of a division by [`MODULUS`].

/// An operation on words of equal width, which is that of the result as well.
/// Those of AES take a column of its state: four bytes, the first one lowest.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum PolynomialOp {
    /// Lower half of the product of two words.
    CarrylessProduct,
    /// Upper half of the product.
    CarrylessProductHigh,
    /// What SubBytes of AES makes of each byte.
    AesSubstitute,
    AesInverseSubstitute,
    /// What MixColumns of AES makes of the column.
    AesMix,
    AesInverseMix,
}

impl PolynomialOp {
    pub const ALL: [PolynomialOp; 6] = [
        PolynomialOp::CarrylessProduct,
        PolynomialOp::CarrylessProductHigh,
        PolynomialOp::AesSubstitute,
        PolynomialOp::AesInverseSubstitute,
        PolynomialOp::AesMix,
        PolynomialOp::AesInverseMix,
    ];

    pub const fn is_product(self) -> bool {
        matches!(
            self,
            PolynomialOp::CarrylessProduct | PolynomialOp::CarrylessProductHigh
        )
    }

    pub const fn operands(self) -> usize {
        if self.is_product() { 2 } else { 1 }
    }

    /// The name in the text of a term.
    pub const fn name(self) -> &'static str {
        match self {
            PolynomialOp::CarrylessProduct => "carryless_product",
            PolynomialOp::CarrylessProductHigh => "carryless_product_high",
            PolynomialOp::AesSubstitute => "aes_substitute",
            PolynomialOp::AesInverseSubstitute => "aes_inverse_substitute",
            PolynomialOp::AesMix => "aes_mix",
            PolynomialOp::AesInverseMix => "aes_inverse_mix",
        }
    }

    /// True if there is such an operation on words of `w` bits.
    pub const fn has_width(self, w: u8) -> bool {
        if self.is_product() {
            return w > 0 && w <= 64;
        }

        w == 32
    }
}

/// The result for operands of `w` bits. An operation on one word ignores `b`.
pub fn value(op: PolynomialOp, w: u8, a: u64, b: u64) -> u64 {
    match op {
        PolynomialOp::CarrylessProduct => product(a, b) as u64 & (u64::MAX >> (64 - w)),
        PolynomialOp::CarrylessProductHigh => (product(a, b) >> w) as u64,
        PolynomialOp::AesSubstitute => replace_bytes(a, &SUBSTITUTE),
        PolynomialOp::AesInverseSubstitute => replace_bytes(a, &SUBSTITUTE_BACK),
        PolynomialOp::AesMix => mix(a as u32).into(),
        // Four times is the same as not at all.
        PolynomialOp::AesInverseMix => mix(mix(mix(a as u32))).into(),
    }
}

fn product(a: u64, b: u64) -> u128 {
    (0..64)
        .filter(|bit| b >> bit & 1 == 1)
        .fold(0, |sum, bit| sum ^ u128::from(a) << bit)
}

/// `x^8 + x^4 + x^3 + x + 1`
const MODULUS: u16 = 0x11b;

const TABLES: [[u8; 256]; 2] = substitutions();
const SUBSTITUTE: [u8; 256] = TABLES[0];
const SUBSTITUTE_BACK: [u8; 256] = TABLES[1];

/// `x` times a byte.
const fn double(byte: u8) -> u8 {
    let doubled = (byte as u16) << 1;

    if doubled > 0xff {
        return (doubled ^ MODULUS) as u8;
    }

    doubled as u8
}

const fn multiply(a: u8, b: u8) -> u8 {
    let mut sum = 0;
    let mut power = a;
    let mut bit = 0;

    while bit < 8 {
        if b >> bit & 1 == 1 {
            sum ^= power;
        }

        power = double(power);
        bit += 1;
    }

    sum
}

/// What becomes of each byte in SubBytes, and the same backwards: the number
/// that gives 1 when it is multiplied by the byte, with its bits mixed.
const fn substitutions() -> [[u8; 256]; 2] {
    // Every byte but 0 is a power of 3.
    const GENERATOR: u8 = 3;
    const ITS_INVERSE: u8 = 0xf6;
    const OFFSET: u8 = 0x63;

    let mut table = [OFFSET; 256];
    let mut back = [0; 256];
    let mut byte = 1;
    let mut inverse = 1u8;
    let mut left = 255;

    while left > 0 {
        let mixed = inverse
            ^ inverse.rotate_left(1)
            ^ inverse.rotate_left(2)
            ^ inverse.rotate_left(3)
            ^ inverse.rotate_left(4);
        let replacement = mixed ^ OFFSET;
        table[byte as usize] = replacement;
        back[replacement as usize] = byte;

        byte = multiply(byte, GENERATOR);
        inverse = multiply(inverse, ITS_INVERSE);
        left -= 1;
    }

    [table, back]
}

fn replace_bytes(column: u64, table: &[u8; 256]) -> u64 {
    let bytes = (column as u32).to_le_bytes();

    u32::from_le_bytes(bytes.map(|byte| table[usize::from(byte)])).into()
}

/// Each byte becomes twice itself, three times the next one, and the others.
fn mix(column: u32) -> u32 {
    let next = column.rotate_right(8);
    let doubled = u32::from_le_bytes((column ^ next).to_le_bytes().map(double));

    doubled ^ next ^ column.rotate_right(16) ^ column.rotate_right(24)
}

#[cfg(test)]
mod tests {
    use super::*;
    use PolynomialOp::*;

    /// Examples of FIPS 197: the substitution of 0x53, the bytes of a round key
    /// in its key expansion, and the first round of its cipher example.
    #[test]
    fn aes_agrees_with_its_definition() {
        assert_eq!(SUBSTITUTE[0x53], 0xed);
        assert_eq!(SUBSTITUTE[0x00], 0x63);
        assert_eq!(SUBSTITUTE[0xff], 0x16);

        let column = |bytes: [u8; 4]| u64::from(u32::from_le_bytes(bytes));
        let rotated_key = column([0xcf, 0x4f, 0x3c, 0x09]);
        let substituted = column([0x8a, 0x84, 0xeb, 0x01]);
        assert_eq!(value(AesSubstitute, 32, rotated_key, 0), substituted);

        let after_shift = column([0xd4, 0xbf, 0x5d, 0x30]);
        let mixed = column([0x04, 0x66, 0x81, 0xe5]);
        assert_eq!(value(AesMix, 32, after_shift, 0), mixed);
    }

    #[test]
    fn every_byte_has_an_inverse() {
        for byte in 0..=255 {
            let replaced = usize::from(SUBSTITUTE[usize::from(byte)]);
            assert_eq!(SUBSTITUTE_BACK[replaced], byte);
        }

        for n in 0..10_000u32 {
            let column = u64::from(n.wrapping_mul(0x9e37_79b9));

            for (there, back) in [
                (AesSubstitute, AesInverseSubstitute),
                (AesMix, AesInverseMix),
            ] {
                let other = value(there, 32, column, 0);

                assert_eq!(value(back, 32, other, 0), column);
            }
        }
    }

    /// The factors of InvMixColumns are 14, 11, 13 and 9.
    #[test]
    fn a_column_is_mixed_back_with_the_documented_factors() {
        for n in 0..10_000u32 {
            let column = n.wrapping_mul(0x9e37_79b9);
            let bytes = column.to_le_bytes();
            let expected = [0, 1, 2, 3].map(|row| {
                [14, 11, 13, 9]
                    .into_iter()
                    .enumerate()
                    .fold(0, |sum, (n, factor)| {
                        sum ^ multiply(bytes[(row + n) % 4], factor)
                    })
            });
            let expected = u64::from(u32::from_le_bytes(expected));

            assert_eq!(value(AesInverseMix, 32, column.into(), 0), expected);
        }
    }

    /// Without carries, a product with a power of `x` is a shift, and products
    /// of sums are sums of products.
    #[test]
    fn products_have_no_carries() {
        assert_eq!(value(CarrylessProduct, 8, 0b11, 0b11), 0b101);
        assert_eq!(value(CarrylessProduct, 64, u64::MAX, u64::MAX) & 0xff, 0x55);

        for w in [1, 8, 16, 33, 64] {
            let mask = u64::MAX >> (64 - w);
            let [a, b, c] = [
                0x0123_4567_89ab_cdef,
                0xfedc_ba98_7654_3210,
                0xdead_beef_0bad_f00d,
            ]
            .map(|word: u64| word & mask);

            for op in [CarrylessProduct, CarrylessProductHigh] {
                let of = |a, b| value(op, w, a, b);

                assert_eq!(of(a, b), of(b, a));
                assert_eq!(of(a, b ^ c), of(a, b) ^ of(a, c));
                assert_eq!(of(a, b) & !mask, 0);
            }

            for bit in 0..w {
                let shifted = u128::from(a) << bit;
                let [low, high] =
                    [CarrylessProduct, CarrylessProductHigh].map(|op| value(op, w, a, 1 << bit));

                assert_eq!(u128::from(high) << w | u128::from(low), shifted);
            }
        }
    }

    #[test]
    fn every_operation_is_listed() {
        for (n, op) in PolynomialOp::ALL.into_iter().enumerate() {
            assert_eq!(op as usize, n);
            assert!(op.has_width(32));
        }
    }
}
