//! The primitive operations on machine words, defined once.
//!
//! Everything that gives meaning to an operation goes through this module: the
//! evaluator computes with [`un`], [`bin`] and [`ter`], the term graph folds
//! constants with them, and the z3 encoding is tested against them. An
//! operation that is not listed here does not exist for the rest of the crate.
//!
//! A word has a width of 1 to 64 bits and is stored in a `u64` whose bits above
//! the width are zero. Every function takes canonical words and returns one.

/// Bits of a word of width `w`.
#[inline(always)]
pub const fn mask(w: u8) -> u64 {
    debug_assert!(w >= 1 && w <= 64);
    u64::MAX >> (64 - w as u32)
}

/// Sign-extend the `w`-bit word `a` to 64 bits.
#[inline(always)]
pub const fn sext64(a: u64, w: u8) -> i64 {
    let s = 64 - w as u32;
    ((a << s) as i64) >> s
}

/// One operand of width `w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum UnOp {
    /// Bitwise complement. Result width `w`.
    Not,
    /// Two's-complement negation. Result width `w`.
    Neg,
    /// Number of trailing zero bits, `w` for zero. Result width `w`, `w >= 8`.
    Ctz,
    /// Number of leading zero bits, `w` for zero. Result width `w`, `w >= 8`.
    Clz,
    /// 1 if the low eight bits hold an even number of ones. Result width 1, `w >= 8`.
    ParityEven,
}

/// Two operands of width `w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum BinOp {
    Add,
    Sub,
    /// Low half of the product.
    Mul,
    /// High half of the unsigned product.
    MulHiU,
    /// High half of the signed product.
    MulHiS,
    And,
    Or,
    Xor,
    /// Shift left. A count of `w` or more gives 0.
    Shl,
    /// Logical shift right. A count of `w` or more gives 0.
    Lshr,
    /// Arithmetic shift right. A count of `w` or more gives copies of the sign.
    Ashr,
    /// Equality. Result width 1.
    Eq,
    /// Unsigned less-than. Result width 1.
    Ult,
    /// Signed less-than. Result width 1.
    Slt,
}

/// Three operands. `a` of [`TerOp::Ite`] has width 1, all others width `w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum TerOp {
    /// `if a { b } else { c }`.
    Ite,
    /// Quotient of the unsigned `2w`-bit value `a:b` by `c`, truncated to `w`
    /// bits. Zero when `c` is zero; a lifted division requires `c != 0` and a
    /// quotient that fits before it uses the result.
    DivQU,
    /// Remainder of the unsigned `2w`-bit value `a:b` by `c`; the low half
    /// when `c` is zero.
    DivRU,
    /// Quotient of the signed `2w`-bit value `a:b` by `c`, rounded towards
    /// zero and truncated to `w` bits. Zero when `c` is zero.
    DivQS,
    /// Remainder of the signed `2w`-bit value `a:b` by `c`, with the sign of
    /// the dividend; the low half when `c` is zero.
    DivRS,
}

/// How a flag follows from the operands of the instruction that defines it.
///
/// Rules are evaluated only when the flag is read, because most flags are
/// overwritten first. Each expands into the operations above, so a rule adds no
/// new semantics: see [`flag`] and the expansion in the term builder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FlagRule {
    /// The one-bit word `a` itself.
    Bit,
    /// `a == 0`.
    Zero,
    /// Most significant bit of `a`.
    Sign,
    /// Even parity of the low byte of `a`.
    Parity,
    /// Carry out of `a + b + c`, with `c` a one-bit word.
    AddCarry,
    /// Borrow out of `a - b - c`, with `c` a one-bit word.
    SubBorrow,
    /// Signed overflow of an addition: operands `a`, `b`, result `c`.
    AddOverflow,
    /// Signed overflow of a subtraction: operands `a`, `b`, result `c`.
    SubOverflow,
    /// Carry or borrow between bits 3 and 4: operands `a`, `b`, result `c`.
    /// Holds for addition and subtraction, with or without carry-in.
    HalfCarry,
}

impl UnOp {
    #[inline(always)]
    pub const fn result_width(self, w: u8) -> u8 {
        match self {
            UnOp::ParityEven => 1,
            _ => w,
        }
    }
}

impl BinOp {
    #[inline(always)]
    pub const fn result_width(self, w: u8) -> u8 {
        match self {
            BinOp::Eq | BinOp::Ult | BinOp::Slt => 1,
            _ => w,
        }
    }

    pub const fn commutes(self) -> bool {
        matches!(
            self,
            BinOp::Add
                | BinOp::Mul
                | BinOp::MulHiU
                | BinOp::MulHiS
                | BinOp::And
                | BinOp::Or
                | BinOp::Xor
                | BinOp::Eq
        )
    }
}

#[inline(always)]
pub fn un(op: UnOp, w: u8, a: u64) -> u64 {
    match op {
        UnOp::Not => !a & mask(w),
        UnOp::Neg => a.wrapping_neg() & mask(w),
        UnOp::Ctz => {
            if a == 0 {
                w as u64
            } else {
                a.trailing_zeros() as u64
            }
        }
        UnOp::Clz => (a.leading_zeros() - (64 - w as u32)) as u64,
        UnOp::ParityEven => ((a as u8).count_ones() & 1 ^ 1) as u64,
    }
}

#[inline(always)]
pub fn bin(op: BinOp, w: u8, a: u64, b: u64) -> u64 {
    match op {
        BinOp::Add => a.wrapping_add(b) & mask(w),
        BinOp::Sub => a.wrapping_sub(b) & mask(w),
        BinOp::Mul => a.wrapping_mul(b) & mask(w),
        BinOp::MulHiU => ((a as u128 * b as u128) >> w) as u64 & mask(w),
        BinOp::MulHiS => ((sext64(a, w) as i128 * sext64(b, w) as i128) >> w) as u64 & mask(w),
        BinOp::And => a & b,
        BinOp::Or => a | b,
        BinOp::Xor => a ^ b,
        BinOp::Shl => {
            if b >= w as u64 {
                0
            } else {
                (a << b) & mask(w)
            }
        }
        BinOp::Lshr => {
            if b >= w as u64 {
                0
            } else {
                a >> b
            }
        }
        BinOp::Ashr => {
            let n = if b >= w as u64 {
                w as u32 - 1
            } else {
                b as u32
            };
            (sext64(a, w) >> n) as u64 & mask(w)
        }
        BinOp::Eq => (a == b) as u64,
        BinOp::Ult => (a < b) as u64,
        BinOp::Slt => (sext64(a, w) < sext64(b, w)) as u64,
    }
}

#[inline(always)]
pub fn ter(op: TerOp, w: u8, a: u64, b: u64, c: u64) -> u64 {
    match op {
        TerOp::Ite => {
            if a != 0 {
                b
            } else {
                c
            }
        }
        TerOp::DivQU | TerOp::DivRU => {
            let n = ((a as u128) << w) | b as u128;
            match (op, c) {
                (TerOp::DivQU, 0) => 0,
                (_, 0) => b,
                (TerOp::DivQU, _) => (n / c as u128) as u64 & mask(w),
                _ => (n % c as u128) as u64,
            }
        }
        TerOp::DivQS | TerOp::DivRS => {
            let n = ((sext64(a, w) as i128) << w) | b as i128;
            let d = sext64(c, w) as i128;
            // The one quotient that overflows i128 is -2^127 / -1.
            match (op, d) {
                (TerOp::DivQS, 0) => 0,
                (_, 0) => b,
                (TerOp::DivQS, _) => n.wrapping_div(d) as u64 & mask(w),
                _ => n.wrapping_rem(d) as u64 & mask(w),
            }
        }
    }
}

/// Bits `lo .. lo + w` of `a`.
#[inline(always)]
pub const fn extract(a: u64, lo: u8, w: u8) -> u64 {
    (a >> lo) & mask(w)
}

/// `hi` above the `lo_w`-bit word `lo`. The total width must not exceed 64.
#[inline(always)]
pub const fn concat(hi: u64, lo: u64, lo_w: u8) -> u64 {
    (hi << lo_w) | lo
}

/// Value of a flag, as 0 or 1. `w` is the width of the operands the rule names
/// as words of the instruction; one-bit operands stay one bit wide.
#[inline(always)]
pub fn flag(rule: FlagRule, w: u8, a: u64, b: u64, c: u64) -> u64 {
    let top = |x: u64| (x >> (w - 1)) & 1;
    match rule {
        FlagRule::Bit => a,
        FlagRule::Zero => (a == 0) as u64,
        FlagRule::Sign => top(a),
        FlagRule::Parity => un(UnOp::ParityEven, w, a),
        FlagRule::AddCarry => ((a as u128 + b as u128 + c as u128) >> w) as u64,
        FlagRule::SubBorrow => ((a as u128) < b as u128 + c as u128) as u64,
        FlagRule::AddOverflow => top(!(a ^ b) & (a ^ c)),
        FlagRule::SubOverflow => top((a ^ b) & (a ^ c)),
        FlagRule::HalfCarry => ((a ^ b ^ c) >> 4) & 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: [u8; 6] = [1, 7, 8, 16, 32, 64];

    /// Exhaustive over all byte pairs, against arithmetic in a wider type.
    #[test]
    fn bytes_match_wide_arithmetic() {
        for a in 0..=255u64 {
            let sa = a as u8 as i8 as i64;
            assert_eq!(un(UnOp::Neg, 8, a), (a as u8).wrapping_neg() as u64);
            assert_eq!(un(UnOp::Not, 8, a), !(a as u8) as u64);
            assert_eq!(un(UnOp::Clz, 8, a), (a as u8).leading_zeros() as u64);
            assert_eq!(un(UnOp::Ctz, 8, a), (a as u8).trailing_zeros() as u64);
            assert_eq!(
                un(UnOp::ParityEven, 8, a),
                (0..8).fold(1, |p, i| p ^ (a >> i) & 1)
            );
            for b in 0..=255u64 {
                let sb = b as u8 as i8 as i64;
                let low = |x: i64| x as u8 as u64;
                assert_eq!(bin(BinOp::Add, 8, a, b), low((a + b) as i64));
                assert_eq!(bin(BinOp::Sub, 8, a, b), low(a as i64 - b as i64));
                assert_eq!(bin(BinOp::Mul, 8, a, b), low((a * b) as i64));
                assert_eq!(bin(BinOp::MulHiU, 8, a, b), (a * b) >> 8);
                assert_eq!(bin(BinOp::MulHiS, 8, a, b), low((sa * sb) >> 8));
                assert_eq!(bin(BinOp::Slt, 8, a, b), (sa < sb) as u64);
                assert_eq!(bin(BinOp::Ult, 8, a, b), (a < b) as u64);
                let n = b.min(20) as u32;
                assert_eq!(bin(BinOp::Shl, 8, a, b), (a << n) & 0xff);
                assert_eq!(bin(BinOp::Lshr, 8, a, b), a >> n);
                assert_eq!(bin(BinOp::Ashr, 8, a, b), low(sa >> n));
                for c in 0..=1u64 {
                    let sum = a + b + c;
                    let dif = a as i64 - b as i64 - c as i64;
                    let ssum = sa + sb + c as i64;
                    let sdif = sa - sb - c as i64;
                    let fits = |x: i64| (-128..128).contains(&x);
                    assert_eq!(flag(FlagRule::AddCarry, 8, a, b, c), sum >> 8);
                    assert_eq!(flag(FlagRule::SubBorrow, 8, a, b, c), (dif < 0) as u64);
                    let (r, d) = (sum & 0xff, low(dif));
                    assert_eq!(flag(FlagRule::AddOverflow, 8, a, b, r), !fits(ssum) as u64);
                    assert_eq!(flag(FlagRule::SubOverflow, 8, a, b, d), !fits(sdif) as u64);
                    let half = (a & 15) + (b & 15) + c;
                    assert_eq!(flag(FlagRule::HalfCarry, 8, a, b, r), half >> 4);
                    let half = (a & 15) as i64 - (b & 15) as i64 - c as i64;
                    assert_eq!(flag(FlagRule::HalfCarry, 8, a, b, d), (half < 0) as u64);
                }
            }
        }
    }

    #[test]
    fn byte_division_matches_wide_arithmetic() {
        for n in 0..=0xffffu64 {
            for d in [0u64, 1, 2, 3, 7, 127, 128, 254, 255] {
                let (hi, lo) = (n >> 8, n & 0xff);
                let q = ter(TerOp::DivQU, 8, hi, lo, d);
                let r = ter(TerOp::DivRU, 8, hi, lo, d);
                assert_eq!(q, n.checked_div(d).unwrap_or(0) & 0xff);
                assert_eq!(r, n.checked_rem(d).unwrap_or(lo));
                let (sn, sd) = (n as u16 as i16 as i64, d as u8 as i8 as i64);
                let q = ter(TerOp::DivQS, 8, hi, lo, d);
                let r = ter(TerOp::DivRS, 8, hi, lo, d);
                assert_eq!(q, sn.checked_div(sd).unwrap_or(0) as u8 as u64);
                assert_eq!(r, sn.checked_rem(sd).unwrap_or(lo as i64) as u8 as u64);
            }
        }
    }

    /// Extreme operands must neither panic nor leave bits above the width.
    #[test]
    fn results_are_canonical_at_every_width() {
        for w in W {
            let m = mask(w);
            let words = [0, 1, m >> 1, (m >> 1) + 1, m];
            for a in words {
                let a = a & m;
                for op in [UnOp::Not, UnOp::Neg, UnOp::Ctz, UnOp::Clz, UnOp::ParityEven] {
                    if w >= 8 || matches!(op, UnOp::Not | UnOp::Neg) {
                        assert_eq!(un(op, w, a) & !mask(op.result_width(w)), 0);
                    }
                }
                for b in words {
                    let b = b & m;
                    for op in [
                        BinOp::Add,
                        BinOp::Sub,
                        BinOp::Mul,
                        BinOp::MulHiU,
                        BinOp::MulHiS,
                        BinOp::And,
                        BinOp::Or,
                        BinOp::Xor,
                        BinOp::Shl,
                        BinOp::Lshr,
                        BinOp::Ashr,
                        BinOp::Eq,
                        BinOp::Ult,
                        BinOp::Slt,
                    ] {
                        let r = bin(op, w, a, b);
                        assert_eq!(r & !mask(op.result_width(w)), 0, "{op:?} {w} {a:x} {b:x}");
                        if op.commutes() {
                            assert_eq!(r, bin(op, w, b, a));
                        }
                    }
                    for c in words {
                        let c = c & m;
                        for op in [TerOp::DivQU, TerOp::DivRU, TerOp::DivQS, TerOp::DivRS] {
                            assert_eq!(ter(op, w, a, b, c) & !m, 0, "{op:?} {w} {a:x} {b:x} {c:x}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn extract_and_concat_are_inverse() {
        let x = 0x0123_4567_89ab_cdef;
        for cut in 1..64u8 {
            let (lo, hi) = (extract(x, 0, cut), extract(x, cut, 64 - cut));
            assert_eq!(concat(hi, lo, cut), x);
        }
        assert_eq!(extract(x, 0, 64), x);
    }
}
