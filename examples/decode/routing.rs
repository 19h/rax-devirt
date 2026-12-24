//! Check observed selector comparisons against guest branches. Each trial
//! ends before the first instruction off the reference caller path.

use super::masks::{Decision, decisions};
use super::{Rax, Recording, Result, parallel};
use devirt::fixture::Fixture;
use devirt::machine::Why;
use devirt::micro::Reg;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn report(fixture: &Fixture, mut recording: Recording) -> Result<Value> {
    recording.run.compare_memory()?;
    recording.run.machine.audit()?;

    let selector = fixture.cpu.reg(Reg::gpr(8)) as u32;
    let mut rax = Rax::new(fixture)?;
    let decisions = decisions(&mut rax, &recording.calls, selector)?;
    let branches = single_source_branches(&recording);

    let mut probes = BTreeSet::from([0, u32::MAX]);
    let mut tests = Vec::new();

    for &test in &decisions {
        let pivot = test.pivot;
        let branch = branches.get(&test.index).ok_or("missing guest branch")?;
        let actual = recording.calls[test.index].rax as u32;

        if test.predict(selector) != actual {
            return Err(format!("baseline mismatch at gather {}", test.index).into());
        }

        probes.extend([pivot.wrapping_sub(1), pivot, pivot.wrapping_add(1)]);

        tests.push(json!({
            "gather": test.index,
            "branch": format!("{branch:#x}"),
            "pivot": format!("{pivot:#010x}"),
            "relation": if test.equality { "equal" } else { "unsigned_less" },
        }));
    }

    let last = decisions.last().ok_or("empty selector path")?;
    let last_branch = branches[&last.index];
    let path = &recording.caller_path;
    let probes: Vec<_> = probes.into_iter().collect();

    let replay = |_: &mut (), &input: &u32| {
        let mut variant = fixture.clone();
        variant.cpu.set(Reg::gpr(8), u64::from(input));

        let prefix = Recording::prefix(&variant, path, last.index, last_branch)?;

        compare(&prefix, path, &decisions, &branches, selector, input)
    };

    let trials = parallel(&probes, || Ok(()), replay)?;

    Ok(json!({
        "reference": format!("{selector:#010x}"),
        "tests": tests,
        "trials": trials,
    }))
}

fn single_source_branches(recording: &Recording) -> BTreeMap<usize, u64> {
    let machine = &recording.run.machine;
    let mut branches = BTreeMap::new();

    for condition in machine.constraints() {
        if condition.why != Why::Branch {
            continue;
        }

        let sources = machine.graph.support([condition.term]);
        let [source] = sources.as_slice() else {
            continue;
        };

        let name = machine.graph.leaf_name(*source);

        if let Some(index) = name.strip_prefix('g').and_then(|id| id.parse().ok()) {
            branches.insert(index, condition.pc);
        }
    }

    branches
}

fn compare(
    prefix: &Recording,
    reference: &[u64],
    decisions: &[Decision],
    branches: &BTreeMap<usize, u64>,
    selector: u32,
    input: u32,
) -> Result<Value> {
    let (&next, common) = prefix.caller_path.split_last().ok_or("empty prefix")?;
    let branch = *common.last().ok_or("no previous instruction")?;
    let original = *reference
        .get(common.len())
        .ok_or("prefix exceeds baseline")?;

    let changed = original != next;

    let first_flip = decisions.iter().find(|test| {
        let difference = test.predict(selector) ^ test.predict(input);

        difference >> 31 != 0
    });

    let mut checked = Vec::new();
    let mut wrong = Vec::new();

    for &test in decisions {
        let Some(call) = prefix.calls.get(test.index) else {
            break;
        };

        checked.push(test.index);

        if call.rax as u32 != test.predict(input) {
            wrong.push(test.index);
        }
    }

    let expected_branch = first_flip.map(|test| branches[&test.index]);
    let observed_branch = changed.then_some(branch);
    let expected_last = first_flip
        .or_else(|| decisions.last())
        .map(|test| test.index);

    let matched = expected_branch == observed_branch && checked.last().copied() == expected_last;

    Ok(json!({
        "selector": format!("{input:#010x}"),
        "steps": prefix.run.machine.step,
        "checked": checked,
        "wrong_words": wrong,
        "branch": format!("{branch:#x}"),
        "baseline_next": format!("{original:#x}"),
        "observed_next": format!("{next:#x}"),
        "changed": changed,
        "matched": matched,
    }))
}
