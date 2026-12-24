//! A dependency-free ES module. Encode every guest word as a string before
//! it reaches JavaScript so that JSON parsing cannot round a 64-bit value.

use super::encoding::{Plan, compress};
use super::{Expression, Program, Route, Word};
use crate::fixture::hex;
use serde_json::{Value, json};

impl Program {
    /// An ES module exposing `evaluate`, `evaluateNamed` and `trace`. Use BigInt,
    /// decimal or hexadecimal strings, or safe integers as arguments.
    /// Results are BigInt values. Invalid inputs, guard misses and loop
    /// exhaustion throw RangeError. A trace can follow individual result
    /// slots across transfers using the same evaluator.
    pub fn javascript_source(&self) -> String {
        let mut blocks = Vec::new();
        let mut assumptions = Vec::new();

        for (index, block) in self.blocks.iter().enumerate() {
            let mut routes = Vec::new();

            for (path, route) in block.routes.iter().enumerate() {
                routes.push(transfer(route));

                for (name, value) in &route.assumed {
                    assumptions.push(json!([index, path, name, value.to_string()]));
                }
            }

            blocks.push(routes);
        }

        let mut tables = Vec::new();

        for (address, bytes) in &self.tables.tables {
            tables.push(json!([
                address.to_string(),
                bytes.len(),
                hex(&compress(bytes))
            ]));
        }

        let schema = json!({
            "inputs": words(self.inputs()),
            "outputs": words(self.outputs()),
            "coverage": self.coverage().as_str(),
            "limit": self.limit().to_string(),
            "assumptions": assumptions,
        });
        let parameters: Vec<_> = self.blocks.iter().map(|block| &block.parameters).collect();
        let plan = json!({
            "blocks": blocks,
            "parameters": parameters,
            "tables": tables,
        });
        let runtime = include_str!("runtime.js");
        let trace = include_str!("trace.js");

        format!(
            r#"{runtime}
{trace}
const schema = {schema};

// Packed data
const plan = {plan};

export const {{
  inputs, outputs, coverage, limit, assumptions, evaluate, evaluateNamed, trace
}} = createProgram(schema, plan);
"#
        )
    }
}

fn words(schema: &[Word]) -> Vec<Value> {
    schema
        .iter()
        .map(|word| {
            json!({
                "name": word.name,
                "bits": word.width,
                "min": word.min.to_string(),
                "max": word.max.to_string(),
            })
        })
        .collect()
}

fn transfer(route: &Route) -> Value {
    let plan = Plan::build(route);
    let templates: Vec<_> = plan.templates.into_iter().map(operation).collect();
    let guards: Vec<_> = route
        .guards
        .iter()
        .map(|guard| json!([guard.slot, guard.expected.to_string()]))
        .collect();

    json!({
        "code": hex(&compress(&plan.bytes)),
        "bytes": plan.bytes.len(),
        "size": route.code.len(),
        "operations": templates,
        "guards": guards,
        "results": route.results,
        "target": route.target,
        "cost": route.cost.to_string(),
    })
}

fn operation(expression: Expression) -> Value {
    match expression {
        Expression::Input(_) => json!(["Input"]),
        Expression::Constant(_) => json!(["Constant"]),
        Expression::Unary(op, width, _) => json!([format!("{op:?}"), width]),
        Expression::Binary(op, width, ..) => json!([format!("{op:?}"), width]),
        Expression::Ternary(op, width, ..) => json!([format!("{op:?}"), width]),
        Expression::Extract { low, width, .. } => json!(["Extract", width, low]),
        Expression::Concat { shift, .. } => json!(["Concat", shift]),
        Expression::ExtendSign { from, to, .. } => json!(["ExtendSign", to, from]),
        Expression::Divide { divisor, .. } => json!(["Divide", divisor.to_string()]),
        Expression::Lookup { bytes, .. } => json!(["Lookup", bytes]),
    }
}
