//! Keep the checked seed separate from editable inputs and from the
//! differences observed on extra runs. Large reports stay usable in a TTY.

use super::{Preset, Seed, View, count, display, items, memory_setup, number};
use serde_json::Value;

pub(super) fn build(view: &mut View, report: &Value, full: bool) {
    let size = &report["size"];
    view.flow = report["flow"].clone();
    let observed = view.flow["kind"] == "observed";
    view.kind = if observed {
        "Observed guest control flow"
    } else {
        "Recovered control flow"
    };

    let detailed = full || report["source"].is_string();

    if detailed {
        view.stat("Transfers", count(&size["paths"]));
        view.stat("Operations", count(&size["operations"]));
        view.stat("Table reads", count(&size["lookups"]));
        view.stat("Guards", count(&size["guards"]));
    }

    view.stat("Verified runs", count(&report["verified_runs"]));

    let coverage = match report["coverage"].as_str() {
        Some("all_words") => "Transitions cover all input words within the execution budget.",
        Some("declared_ranges") => "Transitions cover the declared input ranges.",
        _ => "Inputs outside the recovered paths are rejected.",
    };
    view.note = if detailed || report["coverage"] == "guarded" {
        format!(
            "{} {coverage} Every output matched RAX on the listed runs.",
            display(&report["reason"])
        )
    } else {
        format!("{coverage} All listed outputs matched RAX.")
    };

    let assumptions = items(&report["transfers"]).any(|transfer| {
        transfer["assumptions"]
            .as_object()
            .is_some_and(|values| !values.is_empty())
    });

    if assumptions && !detailed {
        view.note.push_str(" See --full for machine assumptions.");
    }

    if observed {
        view.note.insert_str(
            0,
            "The program exceeds the structuring budget. Guest edges describe the seed only. ",
        );
    }

    if let (Some(rust), Some(script)) = (report["source"].as_str(), report["javascript"].as_str()) {
        view.flow["guard_sites"] = guard_sites(report);
        view.sources.push(("recovered.rs".into(), rust.into()));
        view.sources.push(("recovered.mjs".into(), script.into()));
        view.seed = Some(Seed {
            inputs: seed(&report["inputs"]),
            outputs: seed(&report["outputs"]),
            presets: presets(report),
        });
    } else if !full {
        view.row_limit = Some(12);
    }

    observations(view, report);

    if detailed {
        transfers(view, report);
        region(view, report);
    }
}

fn guard_sites(report: &Value) -> Value {
    use std::collections::{BTreeMap, BTreeSet};

    let mut sites = BTreeMap::<String, BTreeSet<String>>::new();

    for transfer in items(&report["transfers"]) {
        for guard in items(&transfer["guards"]) {
            if guard["reason"] == "Branch" || guard["reason"] == "Target" {
                let address = display(&guard["pc"]);
                let names = items(&guard["dependencies"]).map(display);
                sites.entry(address).or_default().extend(names);
            }
        }
    }

    serde_json::json!(sites)
}

fn region(view: &mut View, report: &Value) {
    let setup = &report["setup"];
    let [flags, value] = super::flags(setup);
    let mut details = vec![
        ["Target".into(), display(&setup["target"])],
        ["Start".into(), display(&report["start"])],
        ["Exclusive stop".into(), display(&report["stop"])],
        ["SHA-256".into(), display(&report["sha256"])],
        ["Instruction budget".into(), count(&report["limit"])],
        ["Table bytes".into(), count(&report["size"]["table_bytes"])],
        [format!("Initial {flags}"), value],
    ];

    for (label, key) in [
        ("Architecture", "architecture"),
        ("Layout", "layout"),
        ("Raw base", "raw_base"),
    ] {
        if !setup[key].is_null() {
            details.push([label.into(), display(&setup[key])]);
        }
    }

    view.table("Region", ["Property", "Value"], details);
    view.pairs("Startup capture", &report["startup"]);

    let mut places = Vec::new();

    for (role, key) in [("Input", "inputs"), ("Output", "outputs")] {
        for place in items(&setup[key]) {
            let location = match place["address"].as_str() {
                Some(address) => address.to_owned(),
                None => items(&place["registers"])
                    .map(display)
                    .collect::<Vec<_>>()
                    .join(" + "),
            };

            places.push([
                role.into(),
                display(&place["name"]),
                location,
                count(&place["bytes"]),
            ]);
        }
    }

    view.table(
        "Input and output locations",
        ["Role", "Name", "Location", "Bytes"],
        places,
    );
    memory_setup(view, setup);

    if view.row_limit.is_none() {
        view.pairs("Registers before input overrides", &setup["registers"]);
    }
}

fn seed(words: &Value) -> String {
    items(words)
        .map(|word| display(&word["value"]))
        .collect::<Vec<_>>()
        .join(",")
}

fn presets(report: &Value) -> Vec<Preset> {
    let mut runs = Vec::new();

    for (kind, key) in [("Case", "cases"), ("Check", "checks")] {
        for (index, run) in items(&report[key]).enumerate() {
            let mut label = format!("{kind} {}", index + 1);
            let mut changes = items(&report["inputs"])
                .zip(items(&run["inputs"]))
                .filter(|(word, value)| word["value"] != **value);

            if let Some((word, value)) = changes.next() {
                let name = display(&word["name"]);
                let additional = changes.count();
                label.push_str(&format!(" · {name} = {value}"));

                if additional != 0 {
                    label.push_str(&format!(" +{additional}"));
                }
            }

            runs.push(Preset {
                label,
                inputs: items(&run["inputs"])
                    .map(display)
                    .collect::<Vec<_>>()
                    .join(","),
                outputs: items(&run["outputs"])
                    .map(display)
                    .collect::<Vec<_>>()
                    .join(","),
            });
        }
    }

    runs
}

fn observations(view: &mut View, report: &Value) {
    view.table(
        "Outputs",
        ["Word", "Bits", "Value"],
        items(&report["outputs"]).map(|word| {
            [
                display(&word["name"]),
                display(&word["bits"]),
                number(&word["value"], &word["format"]),
            ]
        }),
    );

    let compact = view.row_limit.is_some();

    if items(&report["checks"]).count() > 1 {
        view.table(
            "Single-input checks",
            [
                "Varied input",
                "Checks",
                "Outputs changed",
                "Changed at least once",
            ],
            items(&report["effects"]).map(|effect| {
                let changed: Vec<_> = items(&effect["outputs"]).map(display).collect();

                [
                    display(&effect["input"]),
                    count(&effect["checks"]),
                    changed.len().to_string(),
                    summarize(changed, compact),
                ]
            }),
        );
    }

    for (title, key) in [("Additional cases", "cases"), ("Held-out checks", "checks")] {
        view.table(
            title,
            ["Instructions", "Changed inputs", "Changed outputs"],
            items(&report[key]).map(|run| {
                [
                    count(&run["instructions"]),
                    differences(&report["inputs"], &run["inputs"], compact),
                    differences(&report["outputs"], &run["outputs"], compact),
                ]
            }),
        );
    }

    if compact {
        return;
    }

    view.table(
        "Inputs",
        ["Word", "Bits", "Value", "Declared range"],
        items(&report["inputs"]).map(|word| {
            let lower = display(&word["min"]);
            let upper = display(&word["max"]);

            [
                display(&word["name"]),
                display(&word["bits"]),
                number(&word["value"], &word["format"]),
                format!("{lower}..={upper}"),
            ]
        }),
    );
}

fn differences(schema: &Value, observed: &Value, compact: bool) -> String {
    let changes = items(schema)
        .zip(items(observed))
        .filter(|(word, value)| word["value"] != **value)
        .map(|(word, value)| {
            let name = display(&word["name"]);
            let value = number(value, &word["format"]);

            format!("{name} = {value}")
        })
        .collect();

    summarize(changes, compact)
}

fn summarize(mut values: Vec<String>, compact: bool) -> String {
    const PREVIEW: usize = 6;

    if compact && values.len() > PREVIEW {
        let hidden = values.len() - PREVIEW;
        values.truncate(PREVIEW);
        values.push(format!("+{hidden} more"));
    }

    values.join(", ")
}

fn transfers(view: &mut View, report: &Value) {
    let compact = view.row_limit.is_some();
    let dependencies = |item: &Value| {
        let names = items(&item["dependencies"]).map(display).collect();

        summarize(names, compact)
    };

    for transfer in items(&report["transfers"]) {
        let destination = match transfer["to"].as_u64() {
            Some(block) => format!("block {block}"),
            None => "return".into(),
        };
        let title = format!(
            "Block {} · Path {} → {destination}",
            display(&transfer["from"]),
            display(&transfer["path"])
        );
        view.table(
            title,
            ["Word", "Computation", "Reads"],
            items(&transfer["values"]).map(|value| {
                [
                    display(&value["name"]),
                    display(&value["formula"]),
                    dependencies(value),
                ]
            }),
        );
        view.table(
            "Required conditions",
            ["Address", "Kind", "Condition", "Reads"],
            items(&transfer["guards"]).map(|guard| {
                [
                    display(&guard["pc"]),
                    display(&guard["reason"]),
                    display(&guard["condition"]),
                    dependencies(guard),
                ]
            }),
        );
        view.pairs("Machine assumptions", &transfer["assumptions"]);
    }
}
