//! Terms as text for people.
//!
//! The notation is that of C, with its precedence, and says all there is to say
//! about a term but the width of the whole, which is that of the place it is
//! for. The reader in the tests is written from this description.
//!
//! | Text | Meaning |
//! |---|---|
//! | `price[3]` | An element of an input, as the fixture names it. |
//! | `rom32[a]` | The 32 bits at address `a` of the memory at the start. |
//! | `x[31:0]`, `x[31:31]` | A field, and a single bit. |
//! | `{a, b}` | `a` above `b`. |
//! | `zext64(a)`, `sext64(a)` | `a` with zeros, or copies of its sign, up to 64 bits. |
//! | `a *h b`, `a *hs b` | The upper half of a product, of unsigned or signed words. |
//! | `{a, b} / c`, `{a, b} % c` | Quotient and remainder of a dividend with two halves. If the quotient has two halves as well, this is the lower one. If `c` is 0, the quotient is 0 and the remainder is `b`. With `/s` and `%s` everything is signed. |
//! | `a / 1000` | The quotient of one unsigned word. No term has it: it stands for a multiplication that [`crate::divide`] has proved to be the same. |
//! | `a << b`, `a >> b`, `a >>s b` | A shift that brings in zeros, or with `>>s` copies of the sign, also if `b` is the width or more. |
//! | `a < b`, `a <= b`, `a <s b`, `a <=s b` | Comparisons of unsigned and of signed words. |
//! | `clz(a)`, `ctz(a)` | The number of zeros above the highest 1, and below the lowest. If there is no 1, the width. |
//! | `parityeven(a)` | 1 if the lowest byte has an even number of ones. |
//! | `hash_ib(a, b)` | The 64-bit hash of two 64-bit words under the key IB, which signatures are made of. See [`crate::signature`]. |
//! | `f64_add(a, 1.5)` | A floating-point operation on the bits of numbers, see [`crate::float::FloatOp`]. It begins with the format of the operands, or of the result if they are integers: `f16`, `bf16`, `f32` or `f64`. A finite number that is an operand is decimal, with a point or an exponent. |
//! | `f64_add_up(a, b)` | The same in another way than to the nearest number: `_up`, `_down`, `_truncated`, `_away`, `_odd`. `_flush`, `_flush_half`, `_default_nan` and `_alternative_half` are the other choices in [`crate::float::Mode`]. |
//! | `flags_f64_add(a, b)` | The exceptions that the operation notes in FPSR, 8 bits. |
//! | `carryless_product(a, b)`, `carryless_product_high(a, b)` | Lower and upper half of a product in which nothing carries from one bit to the next. |
//! | `aes_substitute(a)`, `aes_mix(a)` | What SubBytes and MixColumns of AES make of 32 bits, a column of its state with the first byte lowest. `aes_inverse_substitute` and `aes_inverse_mix` undo it. See [`crate::polynomial`]. |
//! | `t1`, `t2` | Expressions that are used more than once. They are defined on lines of their own, or after `where`. |
//!
//! Names with `@` are values that the instruction at that step left undefined
//! or took from outside.
//!
//! The operands of an operation have the same width. A comparison gives one
//! bit, everything else a word of that width, where it wraps around. Signs that
//! C does not have bind like the ones they begin with, `*h` like `*` and `>>s`
//! like `>>`.
//!
//! A number has the width of what it is combined with. If there are only
//! numbers, the width follows them: `5'16` has 16 bits, and so does
//! `(k ? 3 : 1)'16`. Numbers are unsigned. From 100,000 on they are
//! hexadecimal, but the last ones before `2^w` are written as `-1`, `-2` and so
//! on.

use crate::decimal;
use crate::divide::{quotient, shifted};
use crate::float::Calculation;
use crate::term::{Graph, LeafId, LeafKind, Node, TermId};
use crate::word::{self, BinOp, TerOp, UnOp};
use rustc_hash::{FxHashMap, FxHashSet};

/// Precedence of a text, from loosest to tightest.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Tie {
    Choice,
    Or,
    Xor,
    And,
    Compare,
    Shift,
    Sum,
    /// What rounds. In C it binds like a product, but `y * (x / 3)` is not
    /// `y * x / 3`.
    Quotient,
    Product,
    Prefix,
    /// `{a, b}`, which a division takes for both halves of its dividend.
    Pair,
    Atom,
}

struct Text {
    text: String,
    tie: Tie,
    /// Does it say how wide it is? `0` and `k ? 1 : 2` do not.
    says_width: bool,
}

impl Text {
    /// In parentheses, if it binds less tightly than `least`.
    fn at(&self, least: Tie) -> String {
        if self.tie >= least {
            self.text.clone()
        } else {
            format!("({})", self.text)
        }
    }

    /// The same where nothing else says that it has `w` bits.
    fn alone(&self, least: Tie, w: u8) -> String {
        if self.says_width {
            self.at(least)
        } else {
            format!("{}'{w}", self.at(Tie::Atom))
        }
    }
}

/// What a term is printed as.
enum View {
    Node(Node),
    /// Logical shift right by a constant.
    Shift(TermId, u8),
    Quotient(TermId, u64),
    /// `!=`, `<=` or `<=s`: a comparison that does not hold.
    Unless(TermId, &'static str, TermId),
    /// A term has a value.
    Is(TermId, u64),
}

impl View {
    fn of(g: &Graph, t: TermId) -> View {
        if let Some((x, d)) = quotient(g, t) {
            return View::Quotient(x, d);
        }
        if let Some((x, by)) = shifted(g, t) {
            return View::Shift(x, by);
        }
        match g.node(t) {
            Node::Un {
                op: UnOp::Not, a, ..
            } => View::not(g, a),
            node => View::Node(node),
        }
    }

    /// The opposite of a term, which need not be in the graph.
    fn not(g: &Graph, t: TermId) -> View {
        let not = View::Node(Node::Un {
            op: UnOp::Not,
            w: g.width(t),
            a: t,
        });
        match g.node(t) {
            Node::Un {
                op: UnOp::Not, a, ..
            } => View::of(g, a),
            Node::Bin { op, a, b, .. } => match op {
                BinOp::Eq => View::Unless(a, "!=", b),
                BinOp::Ult => View::Unless(b, "<=", a),
                BinOp::Slt => View::Unless(b, "<=s", a),
                _ => not,
            },
            _ => not,
        }
    }

    fn for_each_child(&self, mut f: impl FnMut(TermId)) {
        match *self {
            View::Node(node) => node.for_each_child(f),
            View::Shift(x, _) | View::Quotient(x, _) | View::Is(x, _) => f(x),
            View::Unless(a, _, b) => {
                f(a);
                f(b);
            }
        }
    }
}

/// Lines of the form `name = expression`, one for every operation that is used
/// more than once, and the expression for `t` last.
pub fn lines(g: &Graph, t: TermId) -> Vec<String> {
    print(g, View::of(g, t))
}

/// The whole term on one line.
pub fn line(g: &Graph, t: TermId) -> String {
    joined(lines(g, t))
}

/// That a term has a value, on one line. A term of one bit is a condition that
/// holds or does not.
pub fn equation(g: &Graph, t: TermId, value: u64) -> String {
    let whole = equation_view(g, t, value);

    joined(print(g, whole))
}

fn equation_view(graph: &Graph, term: TermId, value: u64) -> View {
    match (graph.width(term), value) {
        (1, 0) => View::not(graph, term),
        (1, _) => View::of(graph, term),
        _ => View::Is(term, value),
    }
}

/// Show the last two operations on each incoming edge, naming earlier work
/// by its slot in the transfer. Keep the same precedence and width notation
/// as full expressions without allocating scratch space for the whole graph.
pub(crate) fn preview(graph: &Graph, term: TermId, expected: Option<u64>, slots: &[u32]) -> String {
    let whole = match expected {
        Some(value) => equation_view(graph, term, value),
        None => View::of(graph, term),
    };
    let mut operands = Vec::new();
    whole.for_each_child(|child| operands.push(child));
    operands.sort_unstable();
    operands.dedup();

    let mut texts = FxHashMap::default();

    for operand in operands {
        let view = View::of(graph, operand);

        view.for_each_child(|child| {
            if texts.contains_key(&child) {
                return;
            }

            let text = match graph.node(child) {
                leaf @ (Node::Const { .. } | Node::Leaf { .. }) => {
                    expression(graph, View::Node(leaf), &texts)
                }
                _ => Text {
                    text: format!("v{}", slots[child.index()]),
                    tie: Tie::Atom,
                    says_width: true,
                },
            };

            texts.insert(child, text);
        });

        let text = expression(graph, view, &texts);
        texts.insert(operand, text);
    }

    expression(graph, whole, &texts).text
}

fn joined(mut lines: Vec<String>) -> String {
    let last = lines.pop().unwrap();
    if lines.is_empty() {
        last
    } else {
        format!("{last} where {}", lines.join(", "))
    }
}

fn print(g: &Graph, whole: View) -> Vec<String> {
    // Operands come before the terms that use them.
    let mut uses: Vec<u32> = Vec::new();
    whole.for_each_child(|c| {
        uses.resize(uses.len().max(c.index() + 1), 0);
        uses[c.index()] += 1;
    });
    for i in (0..uses.len()).rev() {
        if uses[i] > 0 {
            let view = View::of(g, TermId::from_index(i));
            view.for_each_child(|c| uses[c.index()] += 1);
        }
    }
    // An input may be called t1, or have elements t1[0] and t1[1].
    let leaves = (0..g.leaves().len() as u32).map(LeafId);
    let inputs = leaves.filter(|&l| matches!(g.leaf_info(l).kind, LeafKind::Input(_)));
    let inputs: Vec<String> = inputs.map(|l| g.leaf_name(l)).collect();
    let taken: FxHashSet<&str> = inputs.iter().filter_map(|n| n.split('[').next()).collect();
    let mut names = (1..)
        .map(|n| format!("t{n}"))
        .filter(|name| !taken.contains(&**name));
    let mut out = Vec::new();
    let mut texts: FxHashMap<TermId, Text> = FxHashMap::default();
    for i in (0..uses.len()).filter(|&i| uses[i] > 0) {
        let id = TermId::from_index(i);
        let mut text = expression(g, View::of(g, id), &texts);
        let simple = matches!(g.node(id), Node::Const { .. } | Node::Leaf { .. });
        if !simple && uses[i] > 1 {
            let name = names.next().unwrap();
            out.push(format!("{name} = {}", text.alone(Tie::Choice, g.width(id))));
            text = Text {
                text: name,
                tie: Tie::Atom,
                says_width: true,
            };
        }
        texts.insert(id, text);
    }
    out.push(expression(g, whole, &texts).text);
    out
}

fn unsigned(value: u64) -> String {
    if value < 100_000 {
        value.to_string()
    } else {
        format!("{value:#x}")
    }
}

/// A number of `w` bits, negative if it is large and that makes it short.
fn number(w: u8, value: u64) -> String {
    let negative = value.wrapping_neg() & word::mask(w);
    if value >= 100_000 && negative < 1024 {
        format!("-{negative}")
    } else {
        unsigned(value)
    }
}

/// The operands of a floating-point operation. Finite numbers are decimal.
fn float_operands(
    g: &Graph,
    what: Calculation,
    operands: [TermId; 3],
    texts: &FxHashMap<TermId, Text>,
) -> String {
    let mut written = Vec::new();

    for (n, operand) in operands.into_iter().take(what.operands()).enumerate() {
        let format = decimal::operand_format(what, n);
        let text = match (format, g.as_const(operand)) {
            (Some(format), Some(bits)) if decimal::is_finite(format, bits) => {
                decimal::text(format, bits)
            }
            _ => texts[&operand].at(Tie::Choice),
        };

        written.push(text);
    }

    written.join(", ")
}

fn expression(g: &Graph, view: View, texts: &FxHashMap<TermId, Text>) -> Text {
    let at = |t: TermId, least: Tie| texts[&t].at(least);
    let alone = |t: TermId, least: Tie| texts[&t].alone(least, g.width(t));
    let says = |t: TermId| texts[&t].says_width;
    let compared = |a: TermId, sign: &str, b: TermId| {
        let right = match says(a) {
            true => at(b, Tie::Shift),
            false => alone(b, Tie::Shift),
        };
        format!("{} {sign} {right}", at(a, Tie::Shift))
    };
    let (text, tie, says_width) = match view {
        View::Shift(x, by) => {
            // Parentheses around a sum are not needed, but easier to read.
            let text = format!("{} >> {by}", at(x, Tie::Quotient));
            (text, Tie::Shift, says(x))
        }
        View::Quotient(x, d) => {
            let least = match texts[&x].tie {
                Tie::Pair => Tie::Atom,
                _ => Tie::Product,
            };
            let text = format!("{} / {}", at(x, least), unsigned(d));
            (text, Tie::Quotient, says(x))
        }
        View::Unless(a, sign, b) => (compared(a, sign, b), Tie::Compare, true),
        View::Is(t, value) => {
            let value = number(g.width(t), value);
            let text = format!("{} == {value}", alone(t, Tie::Shift));
            (text, Tie::Compare, true)
        }
        View::Node(node) => match node {
            Node::Const { w, value } => (number(w, value), Tie::Atom, false),
            Node::Leaf { leaf, .. } => (g.leaf_name(leaf), Tie::Atom, true),
            Node::Un { op, a, .. } => match op {
                UnOp::Not => (format!("~{}", at(a, Tie::Prefix)), Tie::Prefix, says(a)),
                UnOp::Neg => (format!("-{}", at(a, Tie::Prefix)), Tie::Prefix, says(a)),
                UnOp::Ctz | UnOp::Clz | UnOp::ParityEven => {
                    let name = format!("{op:?}").to_lowercase();
                    let text = format!("{name}({})", alone(a, Tie::Choice));
                    (text, Tie::Atom, true)
                }
            },
            Node::Bin { op, w, a, b } => {
                // The ties of the result and of both operands. Associative
                // operations need no parentheses on either side.
                let (sign, tie, left, right) = match op {
                    BinOp::Add => ("+", Tie::Sum, Tie::Sum, Tie::Sum),
                    BinOp::Sub => ("-", Tie::Sum, Tie::Sum, Tie::Quotient),
                    BinOp::Mul => ("*", Tie::Product, Tie::Product, Tie::Product),
                    BinOp::MulHiU => ("*h", Tie::Quotient, Tie::Prefix, Tie::Prefix),
                    BinOp::MulHiS => ("*hs", Tie::Quotient, Tie::Prefix, Tie::Prefix),
                    BinOp::And => ("&", Tie::And, Tie::And, Tie::And),
                    BinOp::Or => ("|", Tie::Or, Tie::Or, Tie::Or),
                    BinOp::Xor => ("^", Tie::Xor, Tie::Xor, Tie::Xor),
                    BinOp::Shl => ("<<", Tie::Shift, Tie::Shift, Tie::Sum),
                    BinOp::Lshr => (">>", Tie::Shift, Tie::Shift, Tie::Sum),
                    BinOp::Ashr => (">>s", Tie::Shift, Tie::Shift, Tie::Sum),
                    BinOp::Eq => ("==", Tie::Compare, Tie::Shift, Tie::Shift),
                    BinOp::Ult => ("<", Tie::Compare, Tie::Shift, Tie::Shift),
                    BinOp::Slt => ("<s", Tie::Compare, Tie::Shift, Tie::Shift),
                };
                // x + -3 reads better as x - 3.
                let negative = match (op, g.as_const(b)) {
                    (BinOp::Add, Some(c)) => number(w, c).strip_prefix('-').map(String::from),
                    _ => None,
                };
                let compares = tie == Tie::Compare;
                let text = match negative {
                    _ if compares => compared(a, sign, b),
                    Some(c) => format!("{} - {c}", at(a, left)),
                    None => format!("{} {sign} {}", at(a, left), at(b, right)),
                };
                (text, tie, compares || says(a) || says(b))
            }
            Node::Ter {
                op: TerOp::Ite,
                a,
                b,
                c,
                ..
            } => {
                let [k, x, y] = [at(a, Tie::Or), at(b, Tie::Or), at(c, Tie::Choice)];
                (format!("{k} ? {x} : {y}"), Tie::Choice, says(b) || says(c))
            }
            Node::Ter { op, a, b, c, .. } => {
                let sign = match op {
                    TerOp::DivQU => "/",
                    TerOp::DivRU => "%",
                    TerOp::DivQS => "/s",
                    _ => "%s",
                };
                let [hi, lo] = [a, b].map(|t| at(t, Tie::Choice));
                let text = format!("{{{hi}, {lo}}} {sign} {}", at(c, Tie::Prefix));
                (text, Tie::Quotient, [a, b, c].into_iter().any(says))
            }
            Node::Extract { a, lo, w } => {
                let text = format!("{}[{}:{lo}]", alone(a, Tie::Pair), lo + w - 1);
                (text, Tie::Atom, true)
            }
            Node::Concat { hi, lo } => {
                let [hi, lo] = [hi, lo].map(|t| alone(t, Tie::Choice));
                (format!("{{{hi}, {lo}}}"), Tie::Pair, true)
            }
            Node::Zext { a, w } => {
                let text = format!("zext{w}({})", alone(a, Tie::Choice));
                (text, Tie::Atom, true)
            }
            Node::Sext { a, w } => {
                let text = format!("sext{w}({})", alone(a, Tie::Choice));
                (text, Tie::Atom, true)
            }
            Node::Load { addr, size } => {
                let text = format!("rom{}[{}]", 8 * size as u32, at(addr, Tie::Choice));
                (text, Tie::Atom, true)
            }
            Node::Sign {
                key,
                data,
                modifier,
            } => {
                let [data, modifier] = [data, modifier].map(|t| at(t, Tie::Choice));
                (format!("hash_{key}({data}, {modifier})"), Tie::Atom, true)
            }
            Node::Float { what, a, b, c } => {
                let operands = float_operands(g, what, [a, b, c], texts);
                let name = decimal::name(what);
                (format!("{name}({operands})"), Tie::Atom, true)
            }
            Node::Raised { what, a, b, c } => {
                let operands = float_operands(g, what, [a, b, c], texts);
                let name = decimal::name(what);
                (format!("flags_{name}({operands})"), Tie::Atom, true)
            }
            Node::Polynomial { op, a, b, .. } => {
                let name = op.name();
                match op.is_product() {
                    true => {
                        let [left, right] = [a, b].map(|t| at(t, Tie::Choice));
                        let text = format!("{name}({left}, {right})");
                        (text, Tie::Atom, says(a) || says(b))
                    }
                    false => (format!("{name}({})", at(a, Tie::Choice)), Tie::Atom, true),
                }
            }
        },
    };
    Text {
        text,
        tie,
        says_width,
    }
}

#[cfg(test)]
mod reader;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::term::NoRom;
    use std::sync::Arc;

    #[test]
    fn text() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let k = g.input("k", 1);
        let five = g.constant(64, 5);
        let sum = g.bin(BinOp::Add, x, y);
        let product = g.bin(BinOp::Mul, sum, five);
        assert_eq!(line(&g, product), "(x + y) * 5");
        let one = g.constant(64, 1);
        let less = g.bin(BinOp::Sub, x, one);
        assert_eq!(line(&g, less), "x - 1");
        let difference = g.bin(BinOp::Sub, y, sum);
        let choice = g.ter(TerOp::Ite, k, product, y);
        let half = g.extract(choice, 0, 32);
        let half = g.sext(half, 64);
        assert_eq!(line(&g, difference), "-x");
        assert!(line(&g, half).starts_with("sext64("), "{}", line(&g, half));
        let square = g.bin(BinOp::Mul, sum, sum);
        assert_eq!(line(&g, square), "t1 * t1 where t1 = x + y");
        let signed = g.bin(BinOp::Slt, square, five);
        assert_eq!(lines(&g, signed), ["t1 = x + y", "t1 * t1 <s 5"]);
        let bit = g.extract(square, 63, 1);
        assert_eq!(line(&g, bit), "(t1 * t1)[63:63] where t1 = x + y");
        let big = g.constant(64, 0x1_0000_0000);
        let shifted = g.bin(BinOp::Shl, big, y);
        assert_eq!(line(&g, shifted), "0x100000000 << y");
    }

    #[test]
    fn comparisons_that_do_not_hold() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let sum = g.bin(BinOp::Add, x, y);
        for (op, holds, not) in [
            (BinOp::Eq, "x + y == x * y", "x + y != x * y"),
            (BinOp::Ult, "x + y < x * y", "x * y <= x + y"),
            (BinOp::Slt, "x + y <s x * y", "x * y <=s x + y"),
        ] {
            let product = g.bin(BinOp::Mul, x, y);
            let t = g.bin(op, sum, product);
            assert_eq!(line(&g, t), holds);
            let t = g.un(UnOp::Not, t);
            assert_eq!(line(&g, t), not);
            let k = g.input("k", 1);
            let both = g.bin(BinOp::And, t, k);
            assert!(!line(&g, both).contains('('), "{}", line(&g, both));
        }
    }

    #[test]
    fn shifts_and_divisions() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let sum = g.bin(BinOp::Add, x, y);
        let down = |g: &mut Graph, t, by| {
            let part = g.extract(t, by, 64 - by);
            g.zext(part, 64)
        };
        let eighth = down(&mut g, sum, 3);
        assert_eq!(line(&g, eighth), "(x + y) >> 3");
        let factor = g.constant(64, 0x20c4_9ba5_e353_f7cf);
        let product = g.bin(BinOp::MulHiU, eighth, factor);
        let quotient = down(&mut g, product, 4);
        // The eighth is not named, because it is not printed.
        let twice = g.bin(BinOp::Sub, quotient, eighth);
        let want = "t1 / 1000 - (t1 >> 3) where t1 = x + y";
        assert_eq!(line(&g, twice), want);
        let back = g.bin(BinOp::Mul, y, quotient);
        assert_eq!(line(&g, back), "y * ((x + y) / 1000)");
        let rest = g.bin(BinOp::Sub, x, back);
        assert_eq!(line(&g, rest), "x - y * ((x + y) / 1000)");
        // The multiplication alone divides by nothing.
        assert!(line(&g, product).contains("*h"));
        // 2^64 - 3 is a large number, not a negative one.
        let factor = g.constant(64, 0x4000_0000_0000_0001);
        let product = g.bin(BinOp::MulHiU, x, factor);
        let quotient = down(&mut g, product, 62);
        assert_eq!(line(&g, quotient), "x / 0xfffffffffffffffd");
    }

    #[test]
    fn factors_that_are_no_products() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let zero = g.constant(64, 0);
        let quotient = g.ter(TerOp::DivQU, zero, x, y);
        let product = g.bin(BinOp::Mul, quotient, y);
        let rest = g.bin(BinOp::Sub, x, product);
        assert_eq!(g.eval(&[rest], &[100, 7]), Ok(vec![2]));
        assert_eq!(line(&g, rest), "x - y * ({0, x} / y)");
        let high = g.bin(BinOp::MulHiU, x, y);
        let t = g.bin(BinOp::Mul, x, high);
        assert_eq!(line(&g, t), "x * (x *h y)");
    }

    #[test]
    fn numbers_have_a_width() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, k) = (g.input("x", 64), g.input("k", 1));
        let low = g.extract(x, 0, 8);
        for (zeros, want) in [(8, "{x[7:0], 0'8}"), (16, "{x[7:0], 0'16}")] {
            let zero = g.constant(zeros, 0);
            let t = g.concat(low, zero);
            assert_eq!(line(&g, t), want);
        }
        for (w, want) in [(2, "sext64((k ? 3 : 1)'2)"), (8, "zext64((k ? 3 : 1)'8)")] {
            let (three, one) = (g.constant(w, 3), g.constant(w, 1));
            let either = g.ter(TerOp::Ite, k, three, one);
            let t = g.sext(either, 64);
            assert_eq!(line(&g, t), want);
        }
    }

    /// Two choices between numbers do not say how wide they are, and neither
    /// does what is computed from them.
    #[test]
    fn choices_have_a_width() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [a, b, c] = [("i", 3, 1), ("j", 4, 2), ("k", 6, 5)].map(|(name, yes, no)| {
            let [yes, no] = [yes, no].map(|n| g.constant(8, n));
            let k = g.input(name, 1);
            g.ter(TerOp::Ite, k, yes, no)
        });
        let less = g.bin(BinOp::Ult, a, b);
        assert_eq!(line(&g, less), "(i ? 3 : 1) < (j ? 4 : 2)'8");
        let sum = g.bin(BinOp::Add, a, b);
        let half = g.extract(sum, 1, 7);
        let half = g.zext(half, 8);
        let less = g.bin(BinOp::Ult, half, c);
        let want = "((i ? 3 : 1) + (j ? 4 : 2)) >> 1 < (k ? 6 : 5)'8";
        assert_eq!(line(&g, less), want);
    }

    #[test]
    fn equations() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let sum = g.bin(BinOp::Add, x, y);
        let square = g.bin(BinOp::Mul, sum, sum);
        // The definitions come after the value.
        let want = "t1 * t1 == 5 where t1 = x + y";
        assert_eq!(equation(&g, square, 5), want);
        assert_eq!(equation(&g, x, 0x40_0957), "x == 0x400957");
        // Conditions hold or do not.
        let less = g.bin(BinOp::Ult, x, y);
        let bit = g.extract(x, 31, 1);
        for (t, holds, not) in [(less, "x < y", "y <= x"), (bit, "x[31:31]", "~x[31:31]")] {
            assert_eq!([1, 0].map(|value| equation(&g, t, value)), [holds, not]);
            let other = g.un(UnOp::Not, t);
            assert_eq!([0, 1].map(|value| equation(&g, other, value)), [holds, not]);
        }
    }

    #[test]
    fn names_of_lines_are_new() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (a, b) = (g.input("t1", 64), g.input("t2[0]", 64));
        let sum = g.bin(BinOp::Add, a, b);
        let square = g.bin(BinOp::Mul, sum, sum);
        assert_eq!(lines(&g, square), ["t3 = t1 + t2[0]", "t3 * t3"]);
    }
}
