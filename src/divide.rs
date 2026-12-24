//! Finds divisions by constants that a compiler has turned into
//! multiplications.
//!
//! A compiler computes `x / 1000` as `((x >> 3) *h 0x20c49ba5e353f7cf) >> 4`.
//! Within the default limits z3 proves the two equal for `x` below 2^16 and
//! gives up from 2^18 on. The proof here needs no solver, only integers of 128
//! bits.
//!
//! Let words have `w` bits, `y = x >> k` and `K = w + s`. The compiled form is
//! `floor(y * m / 2^K)`. Let `d` be `2^K / m`, rounded up, and
//! `e = m * d - 2^K`, which is not negative. Then
//!
//! ```text
//! y * m / 2^K  =  y / d  +  (y * e / 2^K) / d
//! ```
//!
//! The fraction of `y / d` is at most `(d - 1) / d`. So if `y * e < 2^K`, the
//! second part does not reach the next integer, and both sides have the same
//! floor. It is enough to look at the largest `y` there is, `(2^w - 1) >> k`.
//! And `floor(floor(x / 2^k) / d)` is `floor(x / (2^k * d))`.

use crate::term::{Graph, Node, TermId};
use crate::word::{BinOp, mask};

/// If `t` is an unsigned division by a constant for every value of its
/// variables, the dividend and the divisor.
pub fn quotient(g: &Graph, t: TermId) -> Option<(TermId, u64)> {
    let (product, s) = shifted(g, t).unwrap_or((t, 0));
    let Node::Bin {
        op: BinOp::MulHiU,
        w,
        a,
        b,
    } = g.node(product)
    else {
        return None;
    };
    let (y, m) = match (g.as_const(a), g.as_const(b)) {
        (None, Some(m)) => (a, m),
        (Some(m), None) => (b, m),
        _ => return None,
    };
    let (x, k) = shifted(g, y).unwrap_or((y, 0));
    Some((x, divisor(w, k, m, s)?))
}

/// If `t` is `x >> k` with the width of `x`, both of them.
pub fn shifted(g: &Graph, t: TermId) -> Option<(TermId, u8)> {
    let Node::Zext { a, .. } = g.node(t) else {
        return None;
    };
    match g.node(a) {
        Node::Extract { a: x, lo, w } if lo + w == g.width(x) && g.width(x) == g.width(t) => {
            Some((x, lo))
        }
        _ => None,
    }
}

/// `n` such that `((x >> k) *h m) >> s` is `x / n` for every word of `w` bits,
/// if the proof above finds one.
fn divisor(w: u8, k: u8, m: u64, s: u8) -> Option<u64> {
    // Up to here everything fits into 128 bits.
    let power = 1u128.checked_shl(w as u32 + s as u32)?;
    if m < 2 || power > 1 << 126 {
        return None;
    }
    let d = power.div_ceil(m as u128);
    let e = m as u128 * d - power;
    let largest = (mask(w) >> k) as u128;
    if largest * e >= power {
        return None;
    }
    let n = d.checked_mul(1 << k)?;
    u64::try_from(n).ok().filter(|&n| n <= mask(w))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::NoRom;
    use std::sync::Arc;

    /// Every multiplier and both shifts for words of eight bits, against every
    /// word. What the proof says is right. Where it says nothing there may be
    /// a division all the same.
    #[test]
    fn all_multipliers_of_eight_bits() {
        let (mut found, mut missed) = (0, 0);
        for (k, s) in (0..8).flat_map(|k| (0..8).map(move |s| (k, s))) {
            for m in 1..256u64 {
                let value = |x: u64| ((x >> k) * m) >> 8 >> s;
                let is_division = |n: u64| (0..256).all(|x| value(x) == x / n);
                match divisor(8, k, m, s) {
                    Some(n) => {
                        assert!(is_division(n), "k={k} m={m} s={s} is not x / {n}");
                        found += 1;
                    }
                    None => missed += (1..256).any(is_division) as usize,
                }
            }
        }
        assert_eq!((found, missed), (1929, 579));
    }

    /// The forms that compilers emit for these divisors, on words around the
    /// multiples of the divisor, where a mistake would show.
    #[test]
    fn divisions_of_64_bits() {
        let mut g = Graph::new(Arc::new(NoRom));
        let x = g.input("x", 64);
        for (n, k, m, s) in [
            (1000, 3, 0x20c4_9ba5_e353_f7cf, 4),
            (10, 0, 0xcccc_cccc_cccc_cccd, 3),
            (100, 2, 0x28f5_c28f_5c28_f5c3, 2),
            (3, 0, 0xaaaa_aaaa_aaaa_aaab, 1),
        ] {
            let down = |g: &mut Graph, t, by| {
                let part = g.extract(t, by, 64 - by);
                g.zext(part, 64)
            };
            let y = down(&mut g, x, k);
            let factor = g.constant(64, m);
            let product = g.bin(BinOp::MulHiU, y, factor);
            let t = down(&mut g, product, s);
            assert_eq!(quotient(&g, t), Some((x, n)));
            for i in 0..1000u64 {
                let multiple = (u64::MAX / n / 1000 * i + i) * n;
                let below = multiple.wrapping_sub(1);
                for value in [below, multiple, multiple + 1, u64::MAX - i] {
                    assert_eq!(g.eval(&[t], &[value]), Ok(vec![value / n]), "{value} / {n}");
                }
            }
            // One less is not a division by anything.
            let factor = g.constant(64, m - 1);
            let product = g.bin(BinOp::MulHiU, y, factor);
            let t = down(&mut g, product, s);
            assert_eq!(quotient(&g, t), None);
        }
        // The usual form for 7 needs 65 bits, so this one is wrong for large x.
        assert_eq!(divisor(64, 0, 0x2492_4924_9249_2493, 0), None);
    }
}
