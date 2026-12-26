//! Emit a standalone Rust module. All names from the guest are escaped data.
//! Small computations become Rust expressions. Large ones share an operation
//! dictionary so the Rust compiler need not optimize millions of statements.

mod encoding;
mod expressions;
mod javascript;
mod packed;

use super::program::{Block, Expression, Program, Route};
use crate::decimal;
use crate::fixture::Word;
use std::fmt::{self, Write};

const INLINE_LIMIT: usize = 2048;

#[derive(Default)]
struct Module {
    code: String,
    data: String,
}

impl Program {
    /// Standalone Rust with positional and named evaluators, schemas,
    /// coverage and assumptions. Invalid or uncovered inputs and exhausted
    /// loop budgets return `None`. No dependencies beyond std.
    pub fn rust_source(&self) -> String {
        let mut module = Module::default();
        module
            .emit(self)
            .expect("formatting into a String cannot fail");

        module.code
    }
}

impl Module {
    fn emit(&mut self, program: &Program) -> fmt::Result {
        writeln!(self.code, "// Recovered with devirt. Widths are in bits.")?;
        schema(&mut self.code, "INPUTS", &program.inputs)?;
        schema(&mut self.code, "OUTPUTS", &program.outputs)?;
        contract(&mut self.code, program)?;
        entry(&mut self.code, program)?;
        writeln!(self.code)?;
        self.code.push_str(include_str!("source/named.rs"));

        let body = self.code.len();
        for (index, block) in program.blocks.iter().enumerate() {
            for (path, route) in block.routes.iter().enumerate() {
                let name = format!("path_{index}_{path}");

                if route.code.len() <= INLINE_LIMIT {
                    direct(&mut self.code, &name, block, route, index)?;
                } else {
                    self.packed(&name, route)?;
                }
            }
        }

        if !program.tables.tables.is_empty() {
            self.tables(&program.tables)?;
        }

        for (&name, key) in &program.keys() {
            let constant = expressions::key_constant(name);

            writeln!(self.code, "\n/// The key that the guest calls {name}.")?;
            writeln!(self.code, "const {constant}: (u64, u64) =")?;
            writeln!(self.code, "    ({:#x}, {:#x});", key.high, key.low)?;
        }

        if self.code[body..].contains("word::") {
            self.module("word", include_str!("../word.rs"))?;
        }

        if self.code[body..].contains("signature::") {
            self.module("signature", include_str!("../signature.rs"))?;
        }

        if self.code[body..].contains("float::") {
            self.module("float", include_str!("../float.rs"))?;
        }

        if self.code[body..].contains("polynomial::") {
            self.module("polynomial", include_str!("../polynomial.rs"))?;
        }

        if !self.data.is_empty() {
            writeln!(self.code, "\n{}", include_str!("source/unpack.rs"))?;
            writeln!(self.code, "// Packed data")?;
            self.code.push_str(&self.data);
        }

        Ok(())
    }

    /// Embed a module of this crate that depends on nothing else, without its
    /// tests.
    fn module(&mut self, name: &str, source: &str) -> fmt::Result {
        let definitions = source.split("#[cfg(test)]").next().unwrap();

        writeln!(self.code, "\npub mod {name} {{")?;

        for line in definitions.trim_end().lines() {
            if line.is_empty() {
                writeln!(self.code)?;
            } else {
                writeln!(self.code, "    {line}")?;
            }
        }

        writeln!(self.code, "}}")
    }
}

fn schema(out: &mut String, name: &str, words: &[Word]) -> fmt::Result {
    writeln!(out, "\npub const {name}: &[(&str, u8)] = &[")?;

    for word in words {
        let note = match word.format {
            None => String::new(),
            Some(format) => format!(" // bits of {}", decimal::format_name(format)),
        };
        writeln!(out, "    ({:?}, {}),{note}", word.name, word.width)?;
    }

    writeln!(out, "];")
}

fn contract(out: &mut String, program: &Program) -> fmt::Result {
    let coverage = program.coverage().as_str();
    let limit = program.limit();
    writeln!(
        out,
        r#"
/// Transition coverage under the initial machine assumptions.
/// A guarded program may reject an input. Loops can exhaust the budget.
pub const COVERAGE: &str = "{coverage}";
pub const INSTRUCTION_LIMIT: u64 = {limit};

/// Inclusive bounds declared for INPUTS. Guards are checked on every run.
pub const INPUT_RANGES: &[(u64, u64)] = &["#
    )?;

    for word in &program.inputs {
        writeln!(out, "    ({}, {}),", word.min, word.max)?;
    }

    writeln!(out, "];")?;
    writeln!(
        out,
        "\n/// Block, path, external value and its required machine value."
    )?;
    writeln!(
        out,
        "pub const ASSUMPTIONS: &[(usize, usize, &str, u64)] = &["
    )?;

    for (block, state) in program.blocks.iter().enumerate() {
        for (path, route) in state.routes.iter().enumerate() {
            for (name, value) in &route.assumed {
                writeln!(out, "    ({block}, {path}, {name:?}, {value}),")?;
            }
        }
    }

    writeln!(out, "];")
}

fn entry(out: &mut String, program: &Program) -> fmt::Result {
    out.push_str(
        r#"
/// Values are in INPUTS order. A rejected input has no predicted outputs.
pub fn evaluate(input: &[u64]) -> Option<Vec<u64>> {
    if input.len() != INPUTS.len() {
        return None;
    }

    for (&value, &(_, width)) in input.iter().zip(INPUTS) {
        if width < 64 && value >> width != 0 {
            return None;
        }
    }

"#,
    );

    if program.blocks.len() == 1 {
        for (index, route) in program.blocks[0].routes.iter().enumerate() {
            writeln!(out, "    if let Some(output) = path_0_{index}(input) {{")?;

            if route.cost != 0 {
                let cost = route.cost;
                writeln!(out, "        INSTRUCTION_LIMIT.checked_sub({cost})?;\n")?;
            }

            writeln!(out, "        return Some(output);")?;
            writeln!(out, "    }}\n")?;
        }

        return writeln!(out, "    None\n}}");
    }

    writeln!(out, "    let mut remaining = INSTRUCTION_LIMIT;")?;
    writeln!(out, "    let mut frame = input.to_vec();")?;
    writeln!(out, "    let mut block = 0usize;\n")?;
    writeln!(out, "    loop {{\n        match block {{")?;

    for (index, block) in program.blocks.iter().enumerate() {
        writeln!(out, "            {index} => {{")?;

        for (path, route) in block.routes.iter().enumerate() {
            transition(out, index, path, route)?;
        }

        writeln!(out, "                return None;")?;
        writeln!(out, "            }}")?;
    }

    writeln!(out, "            _ => return None,\n        }}\n    }}\n}}")
}

fn transition(out: &mut String, block: usize, path: usize, route: &Route) -> fmt::Result {
    let name = format!("path_{block}_{path}");
    writeln!(
        out,
        "                if let Some(values) = {name}(&frame) {{"
    )?;
    let cost = route.cost;

    if let Some(target) = route.target {
        writeln!(
            out,
            "                    remaining = remaining.checked_sub({cost})?;"
        )?;
        writeln!(out, "                    block = {target};")?;
        writeln!(out, "                    frame = values;")?;
        writeln!(out, "                    continue;")?;
    } else {
        writeln!(out, "                    remaining.checked_sub({cost})?;\n")?;
        writeln!(out, "                    return Some(values);")?;
    }

    writeln!(out, "                }}\n")
}

fn direct(
    out: &mut String,
    name: &str,
    block: &Block,
    route: &Route,
    block_index: usize,
) -> fmt::Result {
    let uses_input = route
        .code
        .iter()
        .any(|expression| matches!(expression, Expression::Input(_)));
    let parameter = match uses_input {
        true => "input",
        false => "_",
    };
    writeln!(
        out,
        "\nfn {name}({parameter}: &[u64]) -> Option<Vec<u64>> {{"
    )?;
    let mut names: Vec<String> = Vec::new();

    for (slot, &expression) in route.code.iter().enumerate() {
        let binding = match expression {
            Expression::Constant(value) => format!("{value}u64"),
            Expression::Input(position) => {
                let parameter = &block.parameters[position as usize];
                let binding = if block_index == 0 {
                    argument_name(parameter, position)
                } else {
                    format!("state_{position}")
                };
                writeln!(out, "    let {binding} = input[{position}];")?;

                binding
            }
            _ => {
                let arguments: Vec<_> = expression
                    .operands()
                    .map(|operand| names[operand as usize].as_str())
                    .collect();
                let value = expressions::render(expression, &arguments, "    ");
                let binding = format!("v{slot}");
                writeln!(out, "    let {binding} = {value};")?;

                binding
            }
        };

        names.push(binding);
    }

    let has_bindings = route
        .code
        .iter()
        .any(|op| !matches!(op, Expression::Constant(_)));

    if has_bindings {
        writeln!(out)?;
    }

    for guard in &route.guards {
        let value = &names[guard.slot as usize];
        let expected = guard.expected;
        writeln!(out, "    if {value} != {expected} {{")?;
        writeln!(out, "        return None;\n    }}\n")?;
    }

    let results = route
        .results
        .iter()
        .map(|&slot| names[slot as usize].as_str());

    return_values(out, results)
}

fn argument_name(parameter: &str, position: u32) -> String {
    let mut name = format!("arg_{position}");

    for part in parameter.split(|character: char| !character.is_ascii_alphanumeric()) {
        if !part.is_empty() {
            name.push('_');
            name.push_str(&part.to_ascii_lowercase());
        }
    }

    name
}

fn return_values<'a>(out: &mut String, results: impl Iterator<Item = &'a str>) -> fmt::Result {
    let values: Vec<_> = results.collect();

    if values.len() <= 3 {
        let values = values.join(", ");

        return writeln!(out, "    Some(vec![{values}])\n}}");
    }

    writeln!(out, "    Some(vec![")?;

    for value in values {
        writeln!(out, "        {value},")?;
    }

    writeln!(out, "    ])\n}}")
}
