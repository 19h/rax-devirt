//! The arithmetic against that of the host, which rounds to the nearest number,
//! and against the definition. The processor of a Mac and RAX check every
//! operation in every mode, see `tests/native_aarch64.rs` and the sweep in
//! `src/lift/aarch64/tests.rs`.

use super::*;
use crate::decimal::operand_format;

const NEAREST: Mode = Mode(0);
const MODES: [u8; 4] = [0, Mode::UP, Mode::DOWN, Mode::TO_ZERO];

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;

        self.0
    }

    fn number(&mut self, format: Format) -> u64 {
        number(format, &mut || self.next())
    }
}

/// A number whose exponent or fraction is often at an end or in the middle.
pub(crate) fn number(format: Format, next: &mut impl FnMut() -> u64) -> u64 {
    let fraction_bits = format.fraction_bits();
    let largest = format.largest_field();
    let near = next() % 5;
    let field = match next() % 8 {
        0 => 0,
        1 => 1 + near,
        2 => largest,
        3 => largest - 1 - near,
        4 | 5 => format.bias() as u64 + near - 2,
        // As large as an integer.
        6 => largest.min(format.bias() as u64 + next() % 66),
        _ => next() % (largest + 1),
    };
    let all = (1 << fraction_bits) - 1;
    let fraction = match next() % 6 {
        0 => 0,
        1 => near,
        2 => all - near,
        3 => 1 << (next() % u64::from(fraction_bits)),
        _ => next() & all,
    };
    let sign = next() % 2 * format.sign();

    sign | field << fraction_bits | fraction
}

/// Operands for an operation, 0 for the ones that it does not use.
pub(crate) fn operands(what: Calculation, next: &mut impl FnMut() -> u64) -> [u64; 3] {
    let widths = what.op.operand_widths(what.format);

    [0, 1, 2].map(|n| match (widths[n], operand_format(what, n)) {
        (0, _) => 0,
        (8, _) => next() % 65,
        (_, Some(format)) => number(format, next),
        (width, None) => {
            let integer = next() >> (next() % 64);

            integer & (u64::MAX >> (64 - width))
        }
    })
}

/// Every operation in the formats and in some of the modes that instructions
/// use it with.
pub(crate) fn calculations() -> Vec<Calculation> {
    const MODES: [u8; 4] = [
        0,
        Mode::UP | Mode::FLUSH | Mode::FLUSH_HALF,
        Mode::DOWN | Mode::DEFAULT_NAN,
        Mode::TO_ZERO | Mode::ALTERNATIVE_HALF,
    ];
    let mut all = Vec::new();

    for op in FloatOp::ALL {
        let name = format!("{op:?}");
        let is_conversion = ["ToHalf", "ToBrain", "ToSingle", "ToDouble"].contains(&&*name);
        let gives_integer = ["ToSigned", "ToUnsigned", "Round"]
            .iter()
            .any(|start| name.starts_with(start));
        let mut modes = MODES.to_vec();

        if gives_integer {
            modes.push(Mode::AWAY);
        }

        if is_conversion {
            modes.push(Mode::ODD);
        }

        for format in [Format::Half, Format::Brain, Format::Single, Format::Double] {
            if format == Format::Brain && !is_conversion {
                continue;
            }

            for &mode in &modes {
                let mode = Mode(mode);
                all.push(Calculation { op, format, mode });
            }
        }
    }

    all
}

fn is_nan(format: Format, bits: u64) -> bool {
    bits & !format.sign() > format.infinity()
}

/// Both NaNs, or the same word.
#[track_caller]
fn assert_same(format: Format, ours: u64, theirs: u64, what: &dyn std::fmt::Debug) {
    let are_nans = is_nan(format, ours) && is_nan(format, theirs);

    assert!(
        are_nans || ours == theirs,
        "{what:x?}: {ours:#x} != {theirs:#x}"
    );
}

#[test]
fn doubles_agree_with_the_host() {
    let mut rng = Rng(0x1234_5678_9abc_def1);
    let format = Format::Double;

    for _ in 0..300_000 {
        let [a, b, c] = [(); 3].map(|()| rng.number(format));
        let [x, y, z] = [a, b, c].map(f64::from_bits);
        let ours = |op| value(op, format, NEAREST, a, b, c);

        for (op, theirs) in [
            (FloatOp::Add, x + y),
            (FloatOp::Sub, x - y),
            (FloatOp::Mul, x * y),
            (FloatOp::Div, x / y),
            (FloatOp::Sqrt, x.sqrt()),
            (FloatOp::AddProduct, y.mul_add(z, x)),
            (FloatOp::Round, x.round_ties_even()),
        ] {
            assert_same(format, ours(op), theirs.to_bits(), &(op, a, b, c));
        }

        assert_eq!(ours(FloatOp::Equal), u64::from(x == y));
        assert_eq!(ours(FloatOp::Less), u64::from(x < y));
        assert_eq!(ours(FloatOp::LessEqual), u64::from(x <= y));

        let is_unordered = x.partial_cmp(&y).is_none();
        assert_eq!(ours(FloatOp::Unordered), u64::from(is_unordered));

        let single = (x as f32).to_bits();
        assert_same(Format::Single, ours(FloatOp::ToSingle), single.into(), &a);
    }
}

#[test]
fn singles_agree_with_the_host() {
    let mut rng = Rng(0x0fed_cba9_8765_4321);
    let format = Format::Single;

    for _ in 0..300_000 {
        let [a, b, c] = [(); 3].map(|()| rng.number(format));
        let [x, y, z] = [a, b, c].map(|bits| f32::from_bits(bits as u32));
        let ours = |op| value(op, format, NEAREST, a, b, c);

        for (op, theirs) in [
            (FloatOp::Add, x + y),
            (FloatOp::Sub, x - y),
            (FloatOp::Mul, x * y),
            (FloatOp::Div, x / y),
            (FloatOp::Sqrt, x.sqrt()),
            (FloatOp::AddProduct, y.mul_add(z, x)),
        ] {
            let theirs = theirs.to_bits().into();
            assert_same(format, ours(op), theirs, &(op, a, b, c));
        }

        let double = f64::from(x).to_bits();
        assert_same(Format::Double, ours(FloatOp::ToDouble), double, &a);
    }
}

#[test]
fn integers_agree_with_the_host() {
    let mut rng = Rng(0x5555_aaaa_1234_8765);
    let format = Format::Double;
    let to_zero = Mode(Mode::TO_ZERO);

    for n in 0..300_000 {
        // Most numbers with an exponent of its own do not fit.
        let shift = rng.next() % 64;
        let integer = rng.next() >> shift;
        let a = match n % 2 {
            0 => rng.number(format),
            _ => ((integer as i64 as f64) / 8.0).to_bits(),
        };
        let x = f64::from_bits(a);
        let ours = |op| value(op, format, to_zero, a, 0, 0);

        assert_eq!(ours(FloatOp::ToSigned64), x as i64 as u64, "{x}");
        assert_eq!(ours(FloatOp::ToUnsigned64), x as u64, "{x}");
        assert_eq!(ours(FloatOp::ToSigned32), u64::from(x as i32 as u32), "{x}");
        assert_eq!(ours(FloatOp::ToUnsigned32), u64::from(x as u32), "{x}");
        assert_eq!(ours(FloatOp::ToSigned16), u64::from(x as i16 as u16), "{x}");
        assert_eq!(ours(FloatOp::ToUnsigned16), u64::from(x as u16), "{x}");

        let from = |op, format| value(op, format, NEAREST, integer, 0, 0);
        let signed = integer as i64;
        let double = (signed as f64).to_bits();
        assert_eq!(from(FloatOp::FromSigned, format), double);

        let double = (integer as f64).to_bits();
        assert_eq!(from(FloatOp::FromUnsigned, format), double);

        let single = u64::from((signed as f32).to_bits());
        assert_eq!(from(FloatOp::FromSigned, Format::Single), single);
    }
}

/// Every number of 16 bits survives a wider format, and every single next to
/// one of them goes to the side that the way of rounding says.
#[test]
fn halves_are_converted_in_every_mode() {
    let formats = [
        (Format::Half, FloatOp::ToHalf),
        (Format::Brain, FloatOp::ToBrain),
    ];

    for (format, to) in formats {
        for bits in 0..1 << 16 {
            if is_nan(format, bits) {
                continue;
            }

            let is_negative = bits & format.sign() != 0;
            let magnitude = bits & !format.sign();
            let single = value(FloatOp::ToSingle, format, NEAREST, bits, 0, 0);

            // Single has no numbers between two tiny ones of the other format
            // with eight bits for the exponent, and none beyond the last.
            let is_tiny_everywhere = format == Format::Brain && magnitude < 1 << 7;
            let has_next = magnitude < format.infinity() - 1 && !is_tiny_everywhere;

            for mode in MODES.map(Mode) {
                let evaluate = |single| evaluate(to, Format::Single, mode, single, 0, 0);
                assert_eq!(evaluate(single), (bits, 0));

                if !has_next {
                    continue;
                }

                let goes_up = match mode.0 {
                    Mode::UP => !is_negative,
                    Mode::DOWN => is_negative,
                    _ => false,
                };
                let further_from_zero = match magnitude {
                    0 => single | 1 << 23,
                    _ => single + 1,
                };
                let (rounded, exceptions) = evaluate(further_from_zero);

                assert_eq!(rounded, bits + u64::from(goes_up), "{bits:#x} {mode:?}");
                assert_eq!(exceptions & INEXACT, INEXACT);
            }
        }
    }
}

/// The nearest number is one of the two that the other ways give, and an exact
/// result is the same in all of them.
#[test]
fn ways_of_rounding_enclose_the_result() {
    let mut rng = Rng(0x0123_4567_89ab_cdef);

    for n in 0..200_000 {
        let format = [Format::Half, Format::Single, Format::Double][n % 3];
        let [a, b, c] = [(); 3].map(|()| rng.number(format));

        for op in [
            FloatOp::Add,
            FloatOp::Mul,
            FloatOp::Div,
            FloatOp::Sqrt,
            FloatOp::AddProduct,
            FloatOp::ReciprocalStep,
            FloatOp::RootStep,
        ] {
            let results = MODES.map(|mode| evaluate(op, format, Mode(mode), a, b, c));
            let [nearest, up, down, to_zero] = results.map(|(bits, _)| bits);
            let what = (op, format, a, b, c);

            if is_nan(format, nearest) {
                assert_eq!([up, down, to_zero], [nearest; 3], "{what:x?}");

                continue;
            }

            let rank = |bits| {
                let magnitude = i128::from(bits & !format.sign());

                match bits & format.sign() {
                    0 => magnitude,
                    _ => -magnitude,
                }
            };
            let is_exact = results[0].1 & INEXACT == 0;
            assert_eq!(rank(up) - rank(down), i128::from(!is_exact), "{what:x?}");
            assert!([up, down].contains(&nearest) || is_exact, "{what:x?}");

            let nearer_to_zero = match rank(down) < 0 {
                true => up,
                false => down,
            };
            assert_eq!(rank(to_zero), rank(nearer_to_zero), "{what:x?}");

            let odd = value(op, format, Mode(Mode::ODD), a, b, c);
            let expected = if up & 1 == 1 { up } else { down };

            if !is_exact {
                assert_eq!(odd, expected, "{what:x?}");
            }
        }
    }
}

#[test]
fn nans_and_exceptions_follow_the_definition() {
    use FloatOp::*;

    #[track_caller]
    fn check(op: FloatOp, mode: u8, operands: &[u64], bits: u64, exceptions: u8) {
        let operand = |n| operands.get(n).copied().unwrap_or(0);
        let [a, b, c] = [0, 1, 2].map(operand);
        let result = evaluate(op, Format::Single, Mode(mode), a, b, c);

        assert_eq!(result, (bits, exceptions), "{result:x?}");
    }

    const ONE: u64 = 0x3f80_0000;
    const HALF: u64 = 0x3f00_0000;
    const THREE: u64 = 0x4040_0000;
    const INFINITY: u64 = 0x7f80_0000;
    const NAN: u64 = 0x7fc0_0000;
    const QUIET: u64 = 0xffc0_1234;
    const SIGNALING: u64 = 0x7f80_5678;
    const SILENCED: u64 = 0x7fc0_5678;
    const NEGATIVE: u64 = 1 << 31;
    const TINY: u64 = 1;
    const SMALLEST_NORMAL: u64 = 0x0080_0000;
    const LARGEST: u64 = 0x7f7f_ffff;
    const TOO_LARGE: u8 = OVERFLOW | INEXACT;

    // A signaling NaN goes first, and becomes a quiet one.
    check(Add, 0, &[QUIET, SIGNALING], SILENCED, INVALID);
    check(Add, 0, &[QUIET, ONE], QUIET, 0);
    check(Add, Mode::DEFAULT_NAN, &[QUIET, ONE], NAN, 0);
    check(Max, 0, &[QUIET, ONE], QUIET, 0);
    check(MaxNumber, 0, &[QUIET, ONE], ONE, 0);
    check(MinNumber, 0, &[ONE, SIGNALING], SILENCED, INVALID);
    check(ToHalf, 0, &[QUIET], 0xfe00, 0);

    // Operations without a sensible result
    check(Sub, 0, &[INFINITY, INFINITY], NAN, INVALID);
    check(Mul, 0, &[INFINITY, 0], NAN, INVALID);
    check(MulExtended, 0, &[INFINITY, NEGATIVE], 0xc000_0000, 0);
    check(AddProduct, 0, &[QUIET, INFINITY, 0], NAN, INVALID);
    check(Div, 0, &[0, 0], NAN, INVALID);
    check(Div, 0, &[ONE, 0], INFINITY, DIVISION_BY_ZERO);
    check(Sqrt, 0, &[NEGATIVE | ONE], NAN, INVALID);
    check(ReciprocalStep, 0, &[INFINITY, 0], 0x4000_0000, 0);
    check(RootStep, 0, &[INFINITY, 0], 0x3fc0_0000, 0);

    // Zeros and their signs
    check(Sub, 0, &[ONE, ONE], 0, 0);
    check(Sub, Mode::DOWN, &[ONE, ONE], NEGATIVE, 0);
    check(Sqrt, 0, &[NEGATIVE], NEGATIVE, 0);
    check(Max, 0, &[0, NEGATIVE], 0, 0);
    check(Min, 0, &[0, NEGATIVE], NEGATIVE, 0);

    // Results that are rounded, too large or too small
    check(Div, 0, &[ONE, THREE], 0x3eaa_aaab, INEXACT);
    check(Add, 0, &[LARGEST, LARGEST], INFINITY, TOO_LARGE);
    check(Add, Mode::DOWN, &[LARGEST, LARGEST], LARGEST, TOO_LARGE);
    check(Mul, 0, &[TINY, HALF], 0, UNDERFLOW | INEXACT);
    check(Mul, Mode::FLUSH, &[TINY, ONE], 0, TINY_INPUT);
    check(Mul, Mode::FLUSH, &[SMALLEST_NORMAL, HALF], 0, UNDERFLOW);
    check(ToHalf, Mode::ALTERNATIVE_HALF, &[INFINITY], 0x7fff, INVALID);

    // Comparisons
    check(Equal, 0, &[QUIET, ONE], 0, 0);
    check(Less, 0, &[QUIET, ONE], 0, INVALID);
    check(Unordered, 0, &[QUIET, ONE], 1, 0);

    // Integers
    check(RoundExact, 0, &[0x3fc0_0000], 0x4000_0000, INEXACT);
    check(Round, Mode::AWAY, &[0x4020_0000], THREE, 0);
    check(RoundTo32, 0, &[QUIET], 0xcf00_0000, INVALID);
    check(ToSigned32, 0, &[SIGNALING], 0, INVALID);
    check(ToUnsigned32, 0, &[NEGATIVE | ONE], 0, INVALID);
    check(ToSigned32, 0, &[THREE, 4], 48, 0);
    check(FromSigned, 0, &[u64::MAX, 1], NEGATIVE | HALF, 0);

    // Estimates
    check(Reciprocal, 0, &[ONE], 0x3f7f_8000, 0);
    check(ReciprocalRoot, 0, &[ONE], 0x3f7f_8000, 0);
    check(Reciprocal, 0, &[0], INFINITY, DIVISION_BY_ZERO);
    check(Reciprocal, 0, &[TINY], INFINITY, TOO_LARGE);
}

/// Numbers that JavaScript has rules for: too large, negative, not an integer.
#[test]
fn numbers_are_converted_for_javascript() {
    let convert_in = |mode: Mode, x: f64| {
        let bits = x.to_bits();
        let evaluate = |op| evaluate(op, Format::Double, mode, bits, 0, 0);
        let (integer, raised) = evaluate(FloatOp::ToScript);

        (integer as i32, evaluate(FloatOp::IsScriptInteger).0, raised)
    };
    let convert = |x| convert_in(NEAREST, x);

    assert_eq!(convert(-5.0), (-5, 1, 0));
    assert_eq!(convert(-5.5), (-5, 0, INEXACT));
    assert_eq!(convert(4_294_967_301.0), (5, 0, INVALID));
    assert_eq!(convert(2_147_483_648.0), (i32::MIN, 0, INVALID));
    assert_eq!(convert(-2_147_483_648.0), (i32::MIN, 1, 0));
    assert_eq!(convert(-0.0), (0, 0, 0));
    assert_eq!(convert(f64::NAN), (0, 0, INVALID));
    assert_eq!(convert(1e300), (0, 0, INVALID));

    // A tiny number that counts as zero is no integer.
    let tiny = f64::from_bits(1);
    assert_eq!(convert(tiny), (0, 0, INEXACT));
    assert_eq!(convert_in(Mode(Mode::FLUSH), tiny), (0, 0, TINY_INPUT));
    assert_eq!(convert_in(Mode(Mode::FLUSH), 0.0), (0, 1, 0));
}

/// No operation leaves bits above its result or panics.
#[test]
fn results_are_canonical() {
    let mut rng = Rng(0x7777_1111_3333_9999);

    for n in 0..60_000_usize {
        let format = [Format::Half, Format::Single, Format::Double][n % 3];
        let mode = Mode(rng.next() as u8 & !(Mode::AWAY | Mode::ODD));

        for op in FloatOp::ALL {
            let widths = op.operand_widths(format);
            let [a, b, c] = widths.map(|width| match width {
                0 => 0,
                8 => rng.next() % 65,
                16 => rng.number(Format::Half),
                32 => rng.number(Format::Single),
                _ => rng.number(Format::Double),
            });
            let result = value(op, format, mode, a, b, c);
            let above = result.checked_shr(op.result_width(format).into());
            let what = (op, format, mode, a, b, c);

            assert_eq!(above.unwrap_or(0), 0, "{what:x?}");
        }
    }
}
