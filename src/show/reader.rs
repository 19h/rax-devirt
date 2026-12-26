//! Reads the notation back, knowing no more of it than its description says.
//! What is printed has to mean the same as the term.

use super::{equation, line};
use crate::decimal;
use crate::environment::{Environment, KeyName, Signing};
use crate::float::tests::{calculations, operands};
use crate::float::{Calculation, FloatOp};
use crate::lift::tests::Rng;
use crate::polynomial::{self, PolynomialOp};
use crate::term::{Graph, Keys, Rom, TermId};
use crate::word::{self, BinOp, TerOp, UnOp, mask};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock};

/// Signs with more than one character, the longer ones first.
const SIGNS: [&str; 12] = [
    ">>s", "<=s", "*hs", ">>", "<<", "<=", "<s", "==", "!=", "*h", "/s", "%s",
];

/// Operations on two operands, from loosest to tightest. All bind to the left.
const LEVELS: [&[&str]; 8] = [
    &["|"],
    &["^"],
    &["&"],
    &["==", "!="],
    &["<", "<=", "<s", "<=s"],
    &["<<", ">>", ">>s"],
    &["+", "-"],
    &["*", "*h", "*hs", "/", "%", "/s", "%s"],
];

const BINARY: [(&str, BinOp); 14] = [
    ("+", BinOp::Add),
    ("-", BinOp::Sub),
    ("*", BinOp::Mul),
    ("*h", BinOp::MulHiU),
    ("*hs", BinOp::MulHiS),
    ("&", BinOp::And),
    ("|", BinOp::Or),
    ("^", BinOp::Xor),
    ("<<", BinOp::Shl),
    (">>", BinOp::Lshr),
    (">>s", BinOp::Ashr),
    ("==", BinOp::Eq),
    ("<", BinOp::Ult),
    ("<s", BinOp::Slt),
];

fn tokens(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut rest = text;
    while !rest.is_empty() {
        let word = rest.find(|c: char| !c.is_ascii_alphanumeric() && c != '_');
        let sign = SIGNS.iter().find(|sign| rest.starts_with(**sign));
        let len = match word.unwrap_or(rest.len()) {
            0 => sign.map_or(1, |sign| sign.len()),
            _ if rest.starts_with(|c: char| c.is_ascii_digit()) => number_length(rest),
            len => len,
        };
        out.push(&rest[..len]);
        rest = rest[len..].trim_start();
    }
    out
}

/// A number may have a point, or an exponent with a sign.
fn number_length(text: &str) -> usize {
    let bytes = text.as_bytes();
    let is_hexadecimal = text.starts_with("0x");
    let mut len = 0;

    while len < bytes.len() {
        let follows_exponent = !is_hexadecimal && len > 0 && bytes[len - 1] == b'e';
        let belongs = match bytes[len] {
            b'.' => true,
            b'-' => follows_exponent,
            c => c.is_ascii_alphanumeric(),
        };

        if !belongs {
            break;
        }

        len += 1;
    }

    len
}

fn is_decimal(token: &str) -> bool {
    let is_number = token.starts_with(|c: char| c.is_ascii_digit());

    is_number && !token.starts_with("0x") && token.contains(['.', 'e'])
}

/// The operation that a name stands for, and whether it means the exceptions.
fn float_operation(name: &str) -> Option<(Calculation, bool)> {
    static NAMES: OnceLock<BTreeMap<String, Calculation>> = OnceLock::new();
    let names = NAMES.get_or_init(|| {
        let all = calculations().into_iter();

        all.map(|what| (decimal::name(what), what)).collect()
    });
    let result = name.strip_prefix("flags_");
    let what = names.get(result.unwrap_or(name))?;

    Some((*what, result.is_some()))
}

fn polynomial_operation(name: &str) -> Option<PolynomialOp> {
    PolynomialOp::ALL.into_iter().find(|op| op.name() == name)
}

/// Width and value of each name.
type Names = BTreeMap<String, (u8, u64)>;

enum Tree<'a> {
    Number(u64),
    /// A floating-point number.
    Decimal(String),
    Name(String),
    Sized(Box<Tree<'a>>, u8),
    /// From the first bit down to the second.
    Field(Box<Tree<'a>>, u8, u8),
    /// Named by its sign, or by its first one: `(`, `{`, `?`.
    Op(&'a str, Vec<Tree<'a>>),
}

use Tree::{Decimal, Field, Name, Number, Op, Sized};

impl Tree<'_> {
    /// The width that the text itself says.
    fn width(&self, names: &Names) -> Option<u8> {
        let (sign, of) = match self {
            Number(_) | Decimal(_) => return None,
            Name(name) => return Some(names[name].0),
            Sized(_, w) => return Some(*w),
            Field(_, high, low) => return Some(high - low + 1),
            Op(sign, of) => (*sign, of),
        };
        match float_operation(sign) {
            Some((_, true)) => return Some(8),
            Some((what, false)) => return Some(what.op.result_width(what.format)),
            None => {}
        }
        let mut widths = of.iter().map(|t| t.width(names));
        match sign {
            "==" | "!=" | "<" | "<=" | "<s" | "<=s" | "parityeven" => Some(1),
            "{" => widths.sum(),
            "?" => widths.skip(1).flatten().next(),
            _ if sign.starts_with("hash_") => Some(64),
            _ if polynomial_operation(sign).is_some_and(|op| !op.is_product()) => Some(32),
            // zext64 and rom32
            _ if sign.ends_with(|c: char| c.is_ascii_digit()) => {
                let digits = sign.trim_start_matches(|c: char| c.is_ascii_lowercase());
                Some(digits.parse().unwrap())
            }
            _ => widths.find_map(|w| w),
        }
    }

    fn alone(&self, names: &Names) -> (u8, u64) {
        let w = self.width(names).expect("nothing says how wide it is");
        (w, self.value(w, names))
    }

    /// The value where a word of `w` bits is expected.
    fn value(&self, w: u8, names: &Names) -> u64 {
        assert!(self.width(names).is_none_or(|own| own == w));
        let (sign, of) = match self {
            Number(value) => return *value,
            Decimal(text) => panic!("{text} is not an operand of a floating-point operation"),
            Name(name) => return names[name].1,
            Sized(t, w) => return t.value(*w, names),
            Field(t, _, low) => return word::extract(t.alone(names).1, *low, w),
            Op(sign, of) => (*sign, &of[..]),
        };
        if let Some((what, is_raised)) = float_operation(sign) {
            let widths = what.op.operand_widths(what.format);
            let mut words = [0; 3];
            assert_eq!(of.len(), what.operands());

            for (n, operand) in of.iter().enumerate() {
                words[n] = match operand {
                    Decimal(text) => {
                        let format = decimal::operand_format(what, n).unwrap();

                        decimal::parse(format, text).unwrap()
                    }
                    _ => operand.value(widths[n], names),
                };
            }

            return match is_raised {
                true => what.raised(words).into(),
                false => what.value(words),
            };
        }
        if let Some(op) = polynomial_operation(sign) {
            let last = &of[op.operands() - 1];
            assert_eq!(of.len(), op.operands());

            return polynomial::value(op, w, of[0].value(w, names), last.value(w, names));
        }
        let un = |op| word::un(op, w, of[0].value(w, names));
        let ter = |op, a, b| {
            let [a, b] = [a, b].map(|t: Option<&Tree>| t.map_or(0, |t| t.value(w, names)));
            word::ter(op, w, a, b, of[of.len() - 1].value(w, names))
        };
        // Of a pair, or of one word, which is the lower half.
        let divide = |op| match of {
            [a, b, _] => ter(op, Some(a), Some(b)),
            _ => ter(op, None, Some(&of[0])),
        };
        let bin = |sign: &str, a: &Tree, b: &Tree| {
            let op = BINARY.iter().find(|op| op.0 == sign).unwrap().1;
            let w = match op {
                BinOp::Eq | BinOp::Ult | BinOp::Slt => {
                    let says = a.width(names).or(b.width(names));
                    says.expect("nothing says what is compared")
                }
                _ => w,
            };
            word::bin(op, w, a.value(w, names), b.value(w, names))
        };
        match sign {
            "(" => of[0].value(w, names),
            "{" => {
                let [high, (low_w, low)] = [0, 1].map(|i| of[i].alone(names));
                word::concat(high.1, low, low_w)
            }
            "?" if of[0].value(1, names) == 1 => of[1].value(w, names),
            "?" => of[2].value(w, names),
            "~" => un(UnOp::Not),
            "-" if of.len() == 1 => un(UnOp::Neg),
            "clz" => un(UnOp::Clz),
            "ctz" => un(UnOp::Ctz),
            "parityeven" => 1 - (of[0].alone(names).1 as u8).count_ones() as u64 % 2,
            "/" => divide(TerOp::DivQU),
            "%" => divide(TerOp::DivRU),
            "/s" => divide(TerOp::DivQS),
            "%s" => divide(TerOp::DivRS),
            "!=" => 1 - bin("==", &of[0], &of[1]),
            "<=" => 1 - bin("<", &of[1], &of[0]),
            "<=s" => 1 - bin("<s", &of[1], &of[0]),
            _ if sign.starts_with("hash_") => {
                let named = |key: &KeyName| sign == format!("hash_{key}");
                let key = KeyName::ALL.into_iter().find(named).unwrap();
                let [data, modifier] = [0, 1].map(|i| of[i].value(64, names));
                Bytes.keys()[&key].hash(data, modifier)
            }
            _ if sign.starts_with("rom") => Bytes.load(of[0].value(64, names), w / 8).unwrap(),
            _ if sign.starts_with("zext") => of[0].alone(names).1,
            _ if sign.starts_with("sext") => {
                let (from, value) = of[0].alone(names);
                word::sext64(value, from) as u64 & mask(w)
            }
            _ => bin(sign, &of[0], &of[1]),
        }
    }
}

struct Reader<'a> {
    tokens: Vec<&'a str>,
    at: usize,
}

impl<'a> Reader<'a> {
    fn peek(&self, after: usize) -> &'a str {
        self.tokens.get(self.at + after).copied().unwrap_or("")
    }

    fn next(&mut self) -> &'a str {
        self.at += 1;
        self.tokens[self.at - 1]
    }

    fn eat(&mut self, token: &str) -> bool {
        let found = self.peek(0) == token;
        self.at += found as usize;
        found
    }

    fn need(&mut self, token: &str) {
        assert_eq!(self.next(), token);
    }

    fn number(&mut self) -> u8 {
        self.next().parse().unwrap()
    }

    fn any(&mut self) -> Tree<'a> {
        let first = self.level(0);
        if !self.eat("?") {
            return first;
        }
        let second = self.any();
        self.need(":");
        Op("?", vec![first, second, self.any()])
    }

    fn level(&mut self, n: usize) -> Tree<'a> {
        let Some(signs) = LEVELS.get(n) else {
            return self.prefix();
        };
        let mut left = self.level(n + 1);
        while signs.contains(&self.peek(0)) {
            let sign = self.next();
            let right = self.level(n + 1);
            left = match left {
                Op("{", mut halves) if matches!(sign, "/" | "%" | "/s" | "%s") => {
                    halves.push(right);
                    Op(sign, halves)
                }
                left => Op(sign, vec![left, right]),
            };
        }
        left
    }

    fn prefix(&mut self) -> Tree<'a> {
        if self.peek(0) == "-" && is_decimal(self.peek(1)) {
            let text = [self.next(), self.next()].concat();

            return Decimal(text);
        }
        if matches!(self.peek(0), "~" | "-") {
            return Op(self.next(), vec![self.prefix()]);
        }
        let mut t = self.atom();
        loop {
            if self.eat("'") {
                t = Sized(t.into(), self.number());
            } else if self.eat("[") {
                let high = self.number();
                self.need(":");
                t = Field(t.into(), high, self.number());
                self.need("]");
            } else {
                return t;
            }
        }
    }

    fn atom(&mut self) -> Tree<'a> {
        let token = self.next();
        let mut of = Vec::new();
        let end = match (token, self.peek(0)) {
            ("(", _) => ")",
            ("{", _) => {
                of.push(self.any());
                self.need(",");
                "}"
            }
            (_, "(") => {
                self.at += 1;
                let operands = match (float_operation(token), polynomial_operation(token)) {
                    (Some((what, _)), _) => what.operands(),
                    (None, Some(op)) => op.operands(),
                    (None, None) => 1 + token.starts_with("hash_") as usize,
                };
                for _ in 1..operands {
                    of.push(self.any());
                    self.need(",");
                }
                ")"
            }
            (_, "[") if token.starts_with("rom") => {
                self.at += 1;
                "]"
            }
            (_, "[") if self.peek(2) == "]" => {
                let name = [token, self.next(), self.next(), self.next()];
                return Name(name.concat());
            }
            _ if is_decimal(token) => return Decimal(token.into()),
            _ if token.starts_with(|c: char| c.is_ascii_digit()) => {
                return Number(match token.strip_prefix("0x") {
                    Some(digits) => u64::from_str_radix(digits, 16).unwrap(),
                    None => token.parse().unwrap(),
                });
            }
            _ => return Name(token.into()),
        };
        of.push(self.any());
        self.need(end);
        Op(token, of)
    }
}

/// The value of a line for each of `inputs`.
fn read(text: &str, w: u8, inputs: &[Names]) -> Vec<u64> {
    let mut reader = Reader {
        tokens: tokens(text),
        at: 0,
    };
    let whole = reader.any();
    let mut definitions = Vec::new();
    let mut more = reader.eat("where");
    while more {
        let name = reader.next();
        reader.need("=");
        definitions.push((name, reader.any()));
        more = reader.eat(",");
    }
    assert_eq!(reader.at, reader.tokens.len());
    let value = |inputs: &Names| {
        let mut names = inputs.clone();
        for (name, t) in &definitions {
            let old = names.insert(name.to_string(), t.alone(&names));
            assert_eq!(old, None, "{name} is taken");
        }
        whole.value(w, &names)
    };
    inputs.iter().map(value).collect()
}

/// Memory with something everywhere.
struct Bytes;

impl Rom for Bytes {
    fn load(&self, addr: u64, size: u8) -> Option<u64> {
        let byte = |i: u64| Rng(addr.wrapping_add(i)).next() & 0xff;
        Some((0..size as u64).fold(0, |all, i| all | byte(i) << (8 * i)))
    }

    fn covers(&self, _: u64, _: u64) -> bool {
        true
    }

    fn keys(&self) -> Keys {
        Environment::apple(Signing::Arm64e).keys
    }
}

const INPUTS: [(&str, u8); 6] = [
    ("k", 1),
    ("t2", 8),
    ("m[0]", 16),
    ("m[2]", 32),
    ("x", 64),
    ("y", 64),
];

fn number(rng: &mut Rng, w: u8) -> u64 {
    let value = match rng.below(4) {
        0 => rng.below(4),
        1 => !rng.below(4),
        2 => rng.next() >> rng.below(64),
        _ => rng.next(),
    };
    value & mask(w)
}

fn fit(g: &mut Graph, rng: &mut Rng, t: TermId, w: u8) -> TermId {
    let have = g.width(t);
    if have > w {
        let low = rng.below((have - w) as u64 + 1) as u8;
        g.extract(t, low, w)
    } else if rng.below(2) == 0 {
        g.zext(t, w)
    } else {
        g.sext(t, w)
    }
}

/// The multiplication that a compiler makes of a division by a constant.
fn quotient(g: &mut Graph, rng: &mut Rng, x: TermId) -> TermId {
    let w = g.width(x);
    let by = number(rng, w).max(1);
    let shift = by.ilog2() as u8;
    let factor = (1u128 << (w + shift)).div_ceil(by as u128);
    let factor = g.constant(w, factor as u64 & mask(w));
    let product = g.bin(BinOp::MulHiU, x, factor);
    let upper = g.extract(product, shift, w - shift);
    g.zext(upper, w)
}

/// One more operation, mostly on what was made last.
fn grow(g: &mut Graph, rng: &mut Rng, all: &mut Vec<TermId>, float: &[Calculation]) {
    let pick = |rng: &mut Rng| {
        let among = all.len().min([6, all.len()][rng.below(2) as usize]);
        all[all.len() - 1 - rng.below(among as u64) as usize]
    };
    let a = pick(rng);
    let w = g.width(a);
    let other = |g: &mut Graph, rng: &mut Rng, w: u8| match rng.below(3) {
        0 => {
            let value = number(rng, w);
            g.constant(w, value)
        }
        _ => {
            let t = pick(rng);
            fit(g, rng, t, w)
        }
    };
    if rng.below(12) == 0 {
        let what = float[rng.below(float.len() as u64) as usize];
        let words = operands(what, &mut || rng.next());
        let widths = what.op.operand_widths(what.format);
        let terms: Vec<TermId> = (0..what.operands())
            .map(|n| match rng.below(3) {
                0 => g.constant(widths[n], words[n]),
                _ => {
                    let t = pick(rng);
                    fit(g, rng, t, widths[n])
                }
            })
            .collect();
        all.push(match rng.below(3) {
            0 => g.raised(what, &terms),
            _ => g.float(what, &terms),
        });

        return;
    }
    if rng.below(12) == 0 {
        let count = PolynomialOp::ALL.len() as u64;
        let op = PolynomialOp::ALL[rng.below(count) as usize];
        let (a, b) = match op.is_product() {
            true => (a, other(g, rng, w)),
            false => {
                let column = fit(g, rng, a, 32);
                (column, column)
            }
        };
        all.push(g.polynomial(op, a, b));

        return;
    }
    let b = other(g, rng, w);
    let (a, b) = if rng.below(2) == 0 { (a, b) } else { (b, a) };
    all.push(match rng.below(16) {
        0..=6 => g.bin(BINARY[rng.below(14) as usize].1, a, b),
        7 | 8 => {
            let all = [UnOp::Not, UnOp::Neg, UnOp::Ctz, UnOp::Clz, UnOp::ParityEven];
            let count = if w < 8 { 2 } else { 5 };
            g.un(all[rng.below(count) as usize], a)
        }
        9 | 10 => {
            let k = other(g, rng, 1);
            g.ter(TerOp::Ite, k, a, b)
        }
        11 => {
            let all = [TerOp::DivQU, TerOp::DivRU, TerOp::DivQS, TerOp::DivRS];
            let high = other(g, rng, w);
            g.ter(all[rng.below(4) as usize], high, a, b)
        }
        12 => quotient(g, rng, a),
        13 => {
            let part = 1 + rng.below(w as u64) as u8;
            fit(g, rng, a, part)
        }
        14 if w < 64 => {
            let more = 1 + rng.below(64 - w as u64) as u8;
            let low = other(g, rng, more);
            g.concat(a, low)
        }
        15 if rng.below(3) == 0 => {
            let data = fit(g, rng, a, 64);
            let modifier = other(g, rng, 64);
            let key = KeyName::ALL[rng.below(5) as usize];
            g.sign(key, data, modifier)
        }
        15 => {
            let addr = fit(g, rng, a, 64);
            g.load(addr, 1 << rng.below(4))
        }
        _ => {
            let more = w + rng.below(65 - w as u64) as u8;
            fit(g, rng, a, more)
        }
    });
}

#[test]
fn what_is_printed_means_the_same() {
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let float = calculations();
    for seed in 0..20_000 {
        let rng = &mut Rng(seed);
        let mut g = Graph::new(Arc::new(Bytes));
        let mut all = INPUTS.map(|(name, w)| g.input(name, w)).to_vec();
        for _ in 0..4 + rng.below(10) {
            grow(&mut g, rng, &mut all, &float);
        }
        let t = all[all.len() - 1];
        let (mut inputs, mut want) = (Vec::new(), Vec::new());
        for _ in 0..10 {
            let values = INPUTS.map(|(_, w)| number(rng, w));
            want.push(g.eval(&[t], &values).unwrap()[0]);
            let named = INPUTS.iter().zip(values);
            inputs.push(named.map(|(i, v)| (i.0.to_string(), (i.1, v))).collect());
        }
        let text = line(&g, t);
        assert_eq!(read(&text, g.width(t), &inputs), want, "{seed}: {text}");
        seen.extend(tokens(&text).into_iter().map(String::from));
        let text = equation(&g, t, want[0]);
        let same: Vec<u64> = want.iter().map(|v| (*v == want[0]) as u64).collect();
        assert_eq!(read(&text, 1, &inputs), same, "{seed}: {text}");
    }
    let others = "? { ( ' ~ zext64 sext64 rom8 rom16 rom32 rom64 clz ctz parityeven where \
                  hash_ia hash_ib hash_da hash_db hash_ga";
    let polynomials = PolynomialOp::ALL.map(PolynomialOp::name);
    let others = others.split(' ').chain(polynomials);
    for token in LEVELS.concat().into_iter().chain(others) {
        assert!(seen.contains(token), "{token} was never printed");
    }
    let printed = float.iter().filter(|&&what| {
        let name = decimal::name(what);

        seen.contains(&name) && seen.contains(&format!("flags_{name}"))
    });
    let printed: BTreeSet<FloatOp> = printed.map(|what| what.op).collect();
    assert_eq!(printed.len(), FloatOp::ALL.len(), "{printed:?}");
}
