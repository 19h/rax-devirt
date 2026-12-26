//! Floating-point numbers and operations as text.

use crate::float::{Calculation, FloatOp, Format, Mode, value};

/// What manifests, options and formulas call the formats.
pub const FORMAT_NAMES: [&str; 4] = ["f16", "bf16", "f32", "f64"];

/// The one of [`FORMAT_NAMES`] for a format.
pub fn format_name(format: Format) -> &'static str {
    match format {
        Format::Half => "f16",
        Format::Brain => "bf16",
        Format::Single => "f32",
        Format::Double => "f64",
    }
}

/// The format with one of [`FORMAT_NAMES`].
pub fn format_named(name: &str) -> Option<Format> {
    [Format::Half, Format::Brain, Format::Single, Format::Double]
        .into_iter()
        .find(|&format| format_name(format) == name)
}

/// The shortest decimal number that is read back as the same bits, `inf`,
/// `-inf` or `nan`. A number of 16 bits is written with the digits that tell it
/// from its neighbours among those of 32 bits.
pub fn text(format: Format, bits: u64) -> String {
    let number = match format {
        Format::Double => {
            let number = f64::from_bits(bits);

            format!("{number:?}")
        }
        _ => {
            let single = convert(FloatOp::ToSingle, format, bits);
            let number = f32::from_bits(single as u32);

            format!("{number:?}")
        }
    };

    number.to_ascii_lowercase()
}

/// The bits of the number that is nearest to a decimal one. For 16 bits it is
/// the nearest to the one of 64 bits. `None` if the text is no number, and for a
/// NaN, because it does not say which one.
pub fn parse(format: Format, text: &str) -> Option<u64> {
    if format == Format::Single {
        let number: f32 = text.parse().ok()?;

        return (!number.is_nan()).then(|| number.to_bits().into());
    }

    let number: f64 = text.parse().ok()?;

    if number.is_nan() {
        return None;
    }

    let op = match format {
        Format::Half => FloatOp::ToHalf,
        Format::Brain => FloatOp::ToBrain,
        Format::Single | Format::Double => FloatOp::ToDouble,
    };

    Some(convert(op, Format::Double, number.to_bits()))
}

fn convert(op: FloatOp, from: Format, bits: u64) -> u64 {
    value(op, from, Mode::default(), bits, 0, 0)
}

pub(crate) fn is_finite(format: Format, bits: u64) -> bool {
    f64::from_bits(convert(FloatOp::ToDouble, format, bits)).is_finite()
}

/// The format of an operand. `None` if it is no floating-point number.
pub(crate) fn operand_format(what: Calculation, operand: usize) -> Option<Format> {
    match what.op {
        FloatOp::FromSigned | FloatOp::FromUnsigned => None,
        FloatOp::ReciprocalFixed | FloatOp::ReciprocalRootFixed => None,
        FloatOp::AddProductOfHalves if operand > 0 => Some(Format::Half),
        // The other operand is a power of two.
        FloatOp::ToSigned16 | FloatOp::ToSigned32 | FloatOp::ToSigned64 if operand > 0 => None,
        FloatOp::ToUnsigned16 | FloatOp::ToUnsigned32 | FloatOp::ToUnsigned64 if operand > 0 => {
            None
        }
        _ => Some(what.format),
    }
}

/// What formulas call an operation: `f64_add_product`, or `f64_add_product_up`
/// if it does not round to the nearest number.
pub(crate) fn name(what: Calculation) -> String {
    const WAYS: [(u8, u8, &str); 9] = [
        (Mode::ROUNDING, Mode::UP, "_up"),
        (Mode::ROUNDING, Mode::DOWN, "_down"),
        (Mode::ROUNDING, Mode::TO_ZERO, "_truncated"),
        (Mode::ROUNDING, Mode::AWAY, "_away"),
        (Mode::ROUNDING, Mode::ODD, "_odd"),
        (Mode::FLUSH, Mode::FLUSH, "_flush"),
        (Mode::FLUSH_HALF, Mode::FLUSH_HALF, "_flush_half"),
        (Mode::DEFAULT_NAN, Mode::DEFAULT_NAN, "_default_nan"),
        (
            Mode::ALTERNATIVE_HALF,
            Mode::ALTERNATIVE_HALF,
            "_alternative_half",
        ),
    ];
    let mut name = String::from(format_name(what.format));

    // AddProduct becomes _add_product.
    for letter in format!("{:?}", what.op).chars() {
        if letter.is_ascii_uppercase() {
            name.push('_');
        }

        name.push(letter.to_ascii_lowercase());
    }

    for (bits, value, suffix) in WAYS {
        if what.mode.0 & bits == value {
            name.push_str(suffix);
        }
    }

    name
}

#[cfg(test)]
mod tests {
    use super::*;

    const FORMATS: [Format; 4] = [Format::Half, Format::Brain, Format::Single, Format::Double];

    #[test]
    fn numbers_are_read_back() {
        for format in FORMATS {
            let width = format.width();

            for n in 0..100_000u64 {
                let bits = n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - width);
                let written = text(format, bits);

                match written.as_str() {
                    "nan" => assert_eq!(parse(format, &written), None),
                    _ => assert_eq!(parse(format, &written), Some(bits), "{written}"),
                }
            }
        }
    }

    #[test]
    fn formats_have_names() {
        let named = FORMAT_NAMES.map(|name| format_named(name).map(format_name));

        assert_eq!(named, FORMAT_NAMES.map(Some));
        assert_eq!(format_named("f80"), None);
    }

    #[test]
    fn examples() {
        assert_eq!(text(Format::Double, 0x3ff8_0000_0000_0000), "1.5");
        assert_eq!(text(Format::Double, 1 << 63), "-0.0");
        assert_eq!(text(Format::Single, 0x7f80_0000), "inf");
        assert_eq!(text(Format::Half, 0x3c00), "1.0");
        assert_eq!(parse(Format::Double, "1.25"), Some(0x3ff4_0000_0000_0000));
        assert_eq!(parse(Format::Single, "-inf"), Some(0xff80_0000));
        assert_eq!(parse(Format::Single, "0x10"), None);

        let mut what = Calculation {
            op: FloatOp::AddProduct,
            format: Format::Double,
            mode: Mode::default(),
        };
        assert_eq!(name(what), "f64_add_product");

        what.mode = Mode(Mode::UP | Mode::FLUSH);
        assert_eq!(name(what), "f64_add_product_up_flush");
    }
}
