//! Give state variables stable names based on their use. Input and output
//! labels come from the supplied schema and never decide how to recover code.

use super::{BinOp, Expression, Slot, Values};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Default)]
pub(super) struct Names {
    labels: FxHashMap<Slot, String>,
    taken: FxHashSet<String>,
    suffixes: FxHashMap<String, usize>,
}

impl Names {
    pub fn assign(&mut self, slot: Slot, preferred: &str) {
        let base = identifier(preferred);
        let mut label = base.clone();
        let suffix = self.suffixes.entry(base.clone()).or_insert(2);

        while !self.taken.insert(label.clone()) {
            label = format!("{base}_{suffix}");
            *suffix += 1;
        }

        self.labels.insert(slot, label);
    }

    pub fn get(&self, variable: Slot) -> &str {
        &self.labels[&variable]
    }

    pub fn bind_column(&mut self, variable: Slot, entries: &[Slot], index: Slot) {
        let label = self.column(entries, index).unwrap_or_else(|| {
            let words: Vec<_> = entries.iter().map(|&word| self.get(word)).collect();

            format!("[{}][{}]", words.join(", "), self.get(index))
        });

        self.labels.insert(variable, label);
    }

    /// Show a regular column as an indexed access only when the proposed
    /// spelling reproduces every declared element, including the stride.
    pub fn column(&self, entries: &[Slot], index: Slot) -> Option<String> {
        let (stem, start) = indexed(self.get(*entries.first()?))?;
        let (_, next) = indexed(self.get(*entries.get(1)?))?;
        let stride = next.checked_sub(start)?;

        for (row, word) in entries.iter().enumerate() {
            let at = start.checked_add(stride.checked_mul(row)?)?;

            if self.get(*word) != format!("{stem}[{at}]") {
                return None;
            }
        }

        let name = self.get(index);
        let offset = match (start, stride) {
            (0, 1) => name.into(),
            (0, _) => format!("{stride} * {name}"),
            (_, 1) => format!("{start} + {name}"),
            _ => format!("{start} + {stride} * {name}"),
        };

        Some(format!("{stem}[{offset}]"))
    }
}

fn indexed(label: &str) -> Option<(&str, usize)> {
    let (stem, number) = label.strip_suffix(']')?.rsplit_once('[')?;

    Some((stem, number.parse().ok()?))
}

fn identifier(label: &str) -> String {
    let base = indexed(label).map_or(label, |(stem, _)| stem);
    let reserved = [
        "if", "else", "return", "require", "while", "for", "in", "true", "false", "loop",
    ];
    let mut chars = base.chars();
    let starts = chars
        .next()
        .is_some_and(|c| c == '_' || c.is_ascii_alphabetic());
    let plain = starts && chars.all(|c| c == '_' || c.is_ascii_alphanumeric());

    if plain && !reserved.contains(&base) {
        return label.to_owned();
    }

    format!("[{label:?}]")
}

impl Values {
    pub fn temporary(&mut self, expression: Slot) -> Slot {
        let label = match self[expression] {
            Expression::Binary(BinOp::Add, ..) => "sum",
            Expression::Binary(BinOp::Sub, ..) => "difference",
            Expression::Binary(BinOp::Mul, ..) => "product",
            Expression::Binary(BinOp::Eq | BinOp::Slt | BinOp::Ult, ..) => "condition",
            Expression::Divide { .. } => "quotient",
            Expression::Lookup { .. } => "entry",
            Expression::Extract { .. } => "bits",
            _ if self.extremum(expression).is_some() => "selected",
            _ => "value",
        };

        self.variable_bounded(label, self.maximum(expression))
    }

    /// A comparison selecting its operands is a minimum or a maximum.
    pub fn extremum(&self, value: Slot) -> Option<(&'static str, Slot, Slot)> {
        let (test, yes, no) = self.selection(value)?;
        let Expression::Binary(BinOp::Ult, _, left, right) = self[test] else {
            return None;
        };

        if (yes, no) == (left, right) {
            return Some(("min", left, right));
        }

        if (yes, no) == (right, left) {
            return Some(("max", left, right));
        }

        None
    }
}
