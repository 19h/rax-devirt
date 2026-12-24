//! Follow the value returned by each gather through the instructions of its caller.

use super::{Recording, Result, rounds};
use devirt::fixture::Fixture;
use devirt::machine::{Constraint, Machine};
use devirt::show;
use devirt::term::Graph;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn report(fixture: &Fixture, mut recording: Recording, checks: usize) -> Result<Value> {
    recording.run.compare_memory()?;

    let verification = rounds::verify(fixture, &mut recording, checks)?;
    let machine = &mut recording.run.machine;
    let audited = machine.audit()?;
    let outputs = symbolic_outputs(fixture, machine)?;

    let uses: Vec<_> = machine
        .constraints()
        .iter()
        .map(|condition| describe_use(&machine.graph, condition))
        .collect();

    let path_sources: BTreeSet<_> = machine
        .constraints()
        .iter()
        .flat_map(|condition| machine.graph.support([condition.term]))
        .map(|leaf| machine.graph.leaf_name(leaf))
        .collect();

    let gathered = recording.returns.values().map(Vec::len).sum::<usize>();
    let outside_path: Vec<_> = recording
        .returns
        .values()
        .flatten()
        .filter(|index| !path_sources.contains(&format!("g{index}")))
        .collect();

    let returns: BTreeMap<_, _> = recording
        .returns
        .iter()
        .map(|(address, indices)| (format!("{address:#x}"), indices))
        .collect();

    Ok(json!({
        "calls": recording.calls.len(),
        "steps": machine.step,
        "caller_steps": recording.caller_path.len(),
        "caller_accesses": recording.accesses.len(),
        "audited": audited,
        "gathered": gathered,
        "path_sources": path_sources.len(),
        "outside_path": outside_path,
        "checks": verification,
        "returns": returns,
        "uses": uses,
        "outputs": outputs,
    }))
}

/// Keep the source names alongside the expression so a caller can find every
/// use of one gathered word without parsing the printed formula.
fn describe_use(graph: &Graph, condition: &Constraint) -> Value {
    let sources: Vec<_> = graph
        .support([condition.term])
        .into_iter()
        .map(|leaf| graph.leaf_name(leaf))
        .collect();

    let expression = show::equation(graph, condition.term, condition.value);

    json!({
        "at": format!("{:#x}", condition.pc),
        "why": format!("{:?}", condition.why),
        "sources": sources,
        "expression": expression,
    })
}

fn symbolic_outputs(fixture: &Fixture, machine: &mut Machine) -> Result<Vec<Value>> {
    let terms = fixture.results(machine)?;
    let words = fixture.output_words();
    let mut outputs = Vec::new();

    for (term, word) in terms.into_iter().zip(words) {
        if machine.graph.as_const(term).is_some() {
            continue;
        }

        let expression = show::line(&machine.graph, term);

        outputs.push(json!([word.name, expression]));
    }

    Ok(outputs)
}
