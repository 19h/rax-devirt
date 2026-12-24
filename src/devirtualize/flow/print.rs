//! Source-like presentation shared by the terminal, the control-flow graph
//! and the offline report. The generated Rust and JavaScript remain separate.

mod expressions;

use super::{Assignment, Body, Slot, Statement, Values};

pub(super) fn listing(values: &Values, body: &Body) -> (String, Vec<usize>) {
    let mut listing = Listing {
        values,
        output: String::new(),
        lines: Vec::new(),
        next_line: 1,
    };
    listing.body(body, 0);

    (listing.output, listing.lines)
}

pub(super) fn tuple(items: impl Iterator<Item = String>) -> String {
    let words: Vec<_> = items.collect();

    if let [word] = words.as_slice() {
        return word.clone();
    }

    format!("({})", words.join(", "))
}

impl Values {
    pub fn assignments(&self, items: &[Assignment]) -> String {
        if let [item] = items {
            return self.assignment(item.destination, item.value);
        }

        let destinations = tuple(items.iter().map(|item| self.text(item.destination)));
        let sources = tuple(items.iter().map(|item| self.text(item.value)));

        format!("{destinations} = {sources}")
    }

    pub fn returned(&self, values: &[Slot]) -> String {
        let expressions = tuple(values.iter().map(|&value| self.text(value)));

        format!("return {expressions}")
    }

    pub fn range(&self, index: Slot, first: u64, end: Slot) -> String {
        let index = self.names.get(index);
        let end = self.text(end);

        format!("{index} in {first}..{end}")
    }
}

struct Listing<'a> {
    values: &'a Values,
    output: String,
    /// One-based source lines in the same preorder as the graph nodes.
    lines: Vec<usize>,
    next_line: usize,
}

impl Listing<'_> {
    fn line(&mut self, level: usize, text: &str) {
        self.output.push_str(&"    ".repeat(level));
        self.output.push_str(text);
        self.output.push('\n');
        self.next_line += 1;
    }

    fn body(&mut self, body: &Body, level: usize) {
        let mut previous: Option<&Statement> = None;

        for statement in body {
            if matches!(statement, Statement::Charge(_)) {
                continue;
            }

            let together = matches!(
                (previous, statement),
                (Some(Statement::Assign(_)), Statement::Assign(_))
                    | (Some(Statement::Require(_)), Statement::Require(_))
            );

            if previous.is_some() && !together {
                self.line(0, "");
            }

            previous = Some(statement);
            self.lines.push(self.next_line);

            match statement {
                Statement::Assign(items) => self.line(level, &self.values.assignments(items)),
                Statement::Require(test) => {
                    let expression = self.values.predicate(test.value);
                    self.line(level, &format!("require {expression}"));
                }
                Statement::If { test, yes, no } => {
                    self.choice(level, test.value, yes, no, "if");
                }
                Statement::While { test, body } => {
                    let expression = self.values.predicate(test.value);
                    self.line(level, &format!("while {expression} {{"));
                    self.body(body, level + 1);
                    self.line(level, "}");
                }
                Statement::For {
                    index,
                    first,
                    end,
                    body,
                    ..
                } => {
                    let range = self.values.range(*index, *first, end.value);
                    self.line(level, &format!("for {range} {{"));
                    self.body(body, level + 1);
                    self.line(level, "}");
                }
                Statement::Return(values) => self.line(level, &self.values.returned(values)),
                Statement::Charge(_) => unreachable!("budget bookkeeping was skipped"),
            }
        }
    }

    fn choice(&mut self, level: usize, test: Slot, yes: &Body, no: &Body, keyword: &str) {
        let expression = self.values.predicate(test);
        self.line(level, &format!("{keyword} {expression} {{"));
        self.body(yes, level + 1);

        if let [Statement::If { test, yes, no }] = no.as_slice() {
            self.lines.push(self.next_line);
            self.choice(level, test.value, yes, no, "} else if");

            return;
        }

        if !no.is_empty() {
            self.line(level, "} else {");
            self.body(no, level + 1);
        }

        self.line(level, "}");
    }
}
