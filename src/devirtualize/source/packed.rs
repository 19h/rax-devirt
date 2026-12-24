//! Emit the Rust decoder and operation dictionary for large computations.

use super::encoding::{Plan, compress};
use super::{Expression, Module, Route, expressions, return_values};
use crate::devirtualize::tables::Tables;
use std::fmt::{self, Write};

impl Module {
    pub(super) fn packed(&mut self, name: &str, route: &Route) -> fmt::Result {
        let plan = Plan::build(route);
        let id = name.to_ascii_uppercase();
        let count = route.code.len();
        let templates = plan.templates.len();
        let has_operands = plan
            .templates
            .iter()
            .any(|operation| operation.operands().next().is_some());
        let parameter = if plan.templates.contains(&Expression::Input(0)) {
            "input"
        } else {
            "_"
        };

        data(&mut self.data, &id, &plan.bytes)?;
        writeln!(
            self.code,
            r#"
fn {name}({parameter}: &[u64]) -> Option<Vec<u64>> {{
    static PLAN: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
    let plan = PLAN.get_or_init(|| unpack({id}));
    let mut bytes = plan.iter().copied();
    let mut values: Vec<u64> = Vec::with_capacity({count});"#
        )?;

        if has_operands {
            writeln!(
                self.code,
                "    let mut previous = vec![[0i64; 3]; {templates}];"
            )?;
        }

        writeln!(
            self.code,
            r#"
    let mut number = || {{
        let mut value = 0u64;

        for shift in (0..64).step_by(7) {{
            let byte = bytes.next()?;
            value |= u64::from(byte & 127) << shift;

            if byte < 128 {{
                return Some(value);
            }}
        }}

        None
    }};

    for _ in 0..{count} {{
        let operation = number()? as usize;"#
        )?;

        if has_operands {
            self.code.push_str(
                r#"        let mut operand = |position: usize| {
            let change = number()?;
            let delta = (change >> 1) as i64 ^ -((change & 1) as i64);
            let last = &mut previous[operation][position];
            *last += delta;

            values.get(*last as usize).copied()
        };
"#,
            );
        }

        self.code
            .push_str("\n        let value = match operation {\n");

        for (opcode, &operation) in plan.templates.iter().enumerate() {
            operation_case(&mut self.code, opcode, operation)?;
        }

        self.code.push_str(
            r#"            _ => return None,
        };

        values.push(value);
    }

"#,
        );

        for guard in &route.guards {
            let slot = guard.slot;
            let expected = guard.expected;
            writeln!(self.code, "    if values[{slot}] != {expected} {{")?;
            writeln!(self.code, "        return None;\n    }}\n")?;
        }

        let results: Vec<_> = route
            .results
            .iter()
            .map(|slot| format!("values[{slot}]"))
            .collect();

        return_values(&mut self.code, results.iter().map(String::as_str))
    }

    pub(super) fn tables(&mut self, tables: &Tables) -> fmt::Result {
        self.code.push_str(
            r#"
fn lookup(address: u64, size: usize) -> Option<u64> {
    let (data, offset) = match address {
"#,
        );

        for (index, (&start, bytes)) in tables.tables.iter().enumerate() {
            let end = start + (bytes.len() as u64 - 1);
            let name = format!("TABLE_{index}");
            data(&mut self.data, &name, bytes)?;

            writeln!(
                self.code,
                r#"        {start:#x}..={end:#x} => {{
            static BYTES: std::sync::OnceLock<Vec<u8>> = std::sync::OnceLock::new();
            let bytes = BYTES.get_or_init(|| unpack({name}));

            (bytes, (address - {start:#x}) as usize)
        }}"#
            )?;
        }

        self.code.push_str(
            r#"        _ => return None,
    };
    let mut bytes = [0; 8];
    bytes[..size].copy_from_slice(data.get(offset..)?.get(..size)?);

    Some(u64::from_le_bytes(bytes))
}
"#,
        );

        Ok(())
    }
}

fn operation_case(out: &mut String, opcode: usize, operation: Expression) -> fmt::Result {
    match operation {
        Expression::Input(_) => writeln!(out, "            {opcode} => input[number()? as usize],"),
        Expression::Constant(_) => writeln!(out, "            {opcode} => number()?,"),
        _ => {
            let names = ["first", "second", "third"];
            writeln!(out, "            {opcode} => {{")?;

            let arguments = names.iter().take(operation.operands().count());

            for (position, argument) in arguments.enumerate() {
                writeln!(
                    out,
                    "                let {argument} = operand({position})?;"
                )?;
            }

            let result = expressions::render(operation, &names, "                ");

            writeln!(out, "\n                {result}\n            }}")
        }
    }
}

fn data(out: &mut String, name: &str, bytes: &[u8]) -> fmt::Result {
    writeln!(out, "\nconst {name}: &[u8] = b\"\\")?;

    for chunk in compress(bytes).chunks(44) {
        let text = crate::fixture::hex(chunk);

        writeln!(out, "    {text}\\")?;
    }

    writeln!(out, "\";")
}
