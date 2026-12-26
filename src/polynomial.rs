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
    /// Apply the SM4 S-box independently to the four bytes.
    Sm4Substitute,
}

impl PolynomialOp {
    pub const ALL: [PolynomialOp; 7] = [
        PolynomialOp::CarrylessProduct,
        PolynomialOp::CarrylessProductHigh,
        PolynomialOp::AesSubstitute,
        PolynomialOp::AesInverseSubstitute,
        PolynomialOp::AesMix,
        PolynomialOp::AesInverseMix,
        PolynomialOp::Sm4Substitute,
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
            PolynomialOp::Sm4Substitute => "sm4_substitute",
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
        PolynomialOp::Sm4Substitute => replace_bytes(a, &SM4_SBOX),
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

// GB/T 32907-2016, byte substitution table.
const SM4_SBOX: [u8; 256] = [
    0xd6, 0x90, 0xe9, 0xfe, 0xcc, 0xe1, 0x3d, 0xb7, 0x16, 0xb6, 0x14, 0xc2, 0x28, 0xfb, 0x2c, 0x05,
    0x2b, 0x67, 0x9a, 0x76, 0x2a, 0xbe, 0x04, 0xc3, 0xaa, 0x44, 0x13, 0x26, 0x49, 0x86, 0x06, 0x99,
    0x9c, 0x42, 0x50, 0xf4, 0x91, 0xef, 0x98, 0x7a, 0x33, 0x54, 0x0b, 0x43, 0xed, 0xcf, 0xac, 0x62,
    0xe4, 0xb3, 0x1c, 0xa9, 0xc9, 0x08, 0xe8, 0x95, 0x80, 0xdf, 0x94, 0xfa, 0x75, 0x8f, 0x3f, 0xa6,
    0x47, 0x07, 0xa7, 0xfc, 0xf3, 0x73, 0x17, 0xba, 0x83, 0x59, 0x3c, 0x19, 0xe6, 0x85, 0x4f, 0xa8,
    0x68, 0x6b, 0x81, 0xb2, 0x71, 0x64, 0xda, 0x8b, 0xf8, 0xeb, 0x0f, 0x4b, 0x70, 0x56, 0x9d, 0x35,
    0x1e, 0x24, 0x0e, 0x5e, 0x63, 0x58, 0xd1, 0xa2, 0x25, 0x22, 0x7c, 0x3b, 0x01, 0x21, 0x78, 0x87,
    0xd4, 0x00, 0x46, 0x57, 0x9f, 0xd3, 0x27, 0x52, 0x4c, 0x36, 0x02, 0xe7, 0xa0, 0xc4, 0xc8, 0x9e,
    0xea, 0xbf, 0x8a, 0xd2, 0x40, 0xc7, 0x38, 0xb5, 0xa3, 0xf7, 0xf2, 0xce, 0xf9, 0x61, 0x15, 0xa1,
    0xe0, 0xae, 0x5d, 0xa4, 0x9b, 0x34, 0x1a, 0x55, 0xad, 0x93, 0x32, 0x30, 0xf5, 0x8c, 0xb1, 0xe3,
    0x1d, 0xf6, 0xe2, 0x2e, 0x82, 0x66, 0xca, 0x60, 0xc0, 0x29, 0x23, 0xab, 0x0d, 0x53, 0x4e, 0x6f,
    0xd5, 0xdb, 0x37, 0x45, 0xde, 0xfd, 0x8e, 0x2f, 0x03, 0xff, 0x6a, 0x72, 0x6d, 0x6c, 0x5b, 0x51,
    0x8d, 0x1b, 0xaf, 0x92, 0xbb, 0xdd, 0xbc, 0x7f, 0x11, 0xd9, 0x5c, 0x41, 0x1f, 0x10, 0x5a, 0xd8,
    0x0a, 0xc1, 0x31, 0x88, 0xa5, 0xcd, 0x7b, 0xbd, 0x2d, 0x74, 0xd0, 0x12, 0xb8, 0xe5, 0xb4, 0xb0,
    0x89, 0x69, 0x97, 0x4a, 0x0c, 0x96, 0x77, 0x7e, 0x65, 0xb9, 0xf1, 0x09, 0xc5, 0x6e, 0xc6, 0x84,
    0x18, 0xf0, 0x7d, 0xec, 0x3a, 0xdc, 0x4d, 0x20, 0x79, 0xee, 0x5f, 0x3e, 0xd7, 0xcb, 0x39, 0x48,
];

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
