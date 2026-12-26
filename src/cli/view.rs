//! Keep the program, its measurements and the evidence tables in sync
//! between the terminal and the offline report.

mod program;

use super::args::{Command, InputValue};
use devirt::decimal;
use devirt::slice::Follow;
use serde_json::Value;

#[derive(Default)]
pub(super) struct View {
    pub kind: &'static str,
    pub title: String,
    pub note: String,
    pub stats: Vec<(&'static str, String)>,
    pub sections: Vec<Section>,
    pub flow: Value,
    pub sources: Vec<(String, String)>,
    pub seed: Option<Seed>,
    pub row_limit: Option<usize>,
}

pub(super) struct Seed {
    pub inputs: String,
    pub outputs: String,
    pub presets: Vec<Preset>,
}

pub(super) struct Preset {
    pub label: String,
    pub inputs: String,
    pub outputs: String,
}

pub(super) struct Section {
    pub title: String,
    pub columns: Vec<&'static str>,
    pub rows: Vec<Vec<String>>,
}

impl View {
    fn stat(&mut self, label: &'static str, value: impl ToString) {
        self.stats.push((label, value.to_string()));
    }

    fn table<const N: usize>(
        &mut self,
        title: impl Into<String>,
        columns: [&'static str; N],
        rows: impl IntoIterator<Item = [String; N]>,
    ) {
        let rows: Vec<_> = rows.into_iter().map(Vec::from).collect();
        if !rows.is_empty() {
            self.sections.push(Section {
                title: title.into(),
                columns: columns.to_vec(),
                rows,
            });
        }
    }

    fn pairs(&mut self, title: &str, data: &Value) {
        let pairs = data.as_object().into_iter().flatten();
        self.table(
            title,
            ["Name", "Value"],
            pairs.map(|(key, value)| [key.clone(), display(value)]),
        );
    }

    /// Words by name, with their formats by name if there are any.
    fn words(&mut self, title: &str, words: &Value, formats: &Value) {
        let pairs = words.as_object().into_iter().flatten();
        self.table(
            title,
            ["Name", "Value"],
            pairs.map(|(name, value)| [name.clone(), number(value, &formats[name.as_str()])]),
        );
    }

    fn lines(&mut self, title: &str, list: &Value) {
        self.table(
            title,
            ["Details"],
            items(list).map(|value| [display(value)]),
        );
    }
}

fn items(value: &Value) -> impl Iterator<Item = &Value> {
    value.as_array().into_iter().flatten()
}

fn display(value: &Value) -> String {
    match value {
        Value::String(s) => s.clone(),
        Value::Array(values) => values.iter().map(display).collect::<Vec<_>>().join(", "),
        Value::Object(map) => map
            .iter()
            .map(|(k, v)| format!("{k} = {}", display(v)))
            .collect::<Vec<_>>()
            .join(", "),
        Value::Null => "—".into(),
        _ => value.to_string(),
    }
}

/// The value of a word, and the number that its bits stand for if there is a
/// format.
fn number(value: &Value, format: &Value) -> String {
    let bits = display(value);
    let format = format.as_str().and_then(decimal::format_named);

    match (format, value.as_u64()) {
        (Some(format), Some(word)) => format!("{bits} = {}", decimal::text(format, word)),
        _ => bits,
    }
}

/// The name and the value of the flags in a report.
fn flags(report: &Value) -> [String; 2] {
    if report["nzcv"].is_null() {
        return ["RFLAGS".into(), display(&report["rflags"])];
    }

    ["NZCV".into(), display(&report["nzcv"])]
}

fn count(value: &Value) -> String {
    let n = display(value);
    let mut out = String::new();
    for (i, c) in n.char_indices() {
        if i > 0 && (n.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

pub(super) fn build(command: &Command, r: &Value) -> View {
    let mut v = View {
        title: display(&r["fixture"]),
        ..View::default()
    };
    if r["instructions"].is_number() {
        v.stat("Instructions", count(&r["instructions"]));
    }
    match command {
        Command::Run(args) => program::build(&mut v, r, args.full),
        Command::List { .. } => catalog(&mut v, r),
        Command::Inspect(_) => inspect(&mut v, r),
        Command::Replay(replay) => {
            v.kind = "Replay";
            v.stat("Distinct", count(&r["distinct_instructions"]));
            v.stat("Differences", &r["differences"]);
            v.stat("Terms checked", count(&r["terms_compared_with_numbers"]));
            v.note = "RAX and the translation agreed at every step.".into();
            if !replay.unknown.is_empty() {
                v.note.push_str(&format!(
                    " Symbolic inputs include {}. Formulas apply to this path.",
                    replay.unknown.join(", ")
                ));
            }
            v.words("Outputs", &r["words"], &r["formats"]);
            let formulas = r["formulas"].as_object().into_iter().flatten();
            v.table(
                "Formulas",
                ["Output", "Expression"],
                formulas.map(|(key, lines)| {
                    [
                        key.clone(),
                        items(lines).map(display).collect::<Vec<_>>().join("\n"),
                    ]
                }),
            );
            v.pairs("Path conditions", &r["path_conditions"]);
            v.lines("First conditions", &r["first_conditions"]);
        }
        Command::Recover(_) => recovery(&mut v, r),
        Command::Explore(options) => {
            explore(&mut v, r);
            if options.path_only {
                v.note = "Recorded path only. No alternative paths were requested.".into();
            }
        }
        Command::Formula(_) => formula(&mut v, r),
        Command::Detect(_) => detect(&mut v, r),
        Command::Slice(_) => slices(&mut v, r),
        Command::Capture(c) => {
            v.kind = "Capture";
            v.title = c.out.display().to_string();
            v.stat("Start", display(&r["start"]));
            v.stat("Bytes", count(&r["bytes"]));
            v.stat("Pages", count(&r["pages"]));
            v.table(
                "Image",
                ["Property", "Value"],
                [["SHA-256".into(), display(&r["sha256"])], flags(r)],
            );
            if r["access"] == "host" {
                v.note = "The program ran with access to this Mac.".into();
            }

            v.pairs("Environment", &r["environment"]);
            v.pairs("Registers", &r["registers"]);
            v.pairs("Program exit", &r["end"]);
        }
        Command::Z3 => {
            v.kind = "Solver";
            v.title = format!("Z3 {}", display(&r["z3"]));
        }
    }
    let program = match command {
        Command::Replay(c) => Some(&c.program),
        Command::Recover(c) => Some(&c.program),
        Command::Explore(c) => Some(&c.program),
        Command::Formula(c) => Some(&c.program),
        Command::Detect(c) => Some(&c.program),
        Command::Slice(c) => Some(&c.program),
        _ => None,
    };
    if let Some(program) = program {
        v.table(
            "Input overrides",
            ["Name", "Value"],
            program.inputs.set.iter().map(|(name, input)| {
                let value = match input {
                    InputValue::Number(n) => n.to_string(),
                    InputValue::Decimal(text) => text.clone(),
                    InputValue::File(path) => format!("@{path}"),
                };
                [name.clone(), value]
            }),
        );
    }
    if let Some(seconds) = r["seconds"].as_f64() {
        let label = if matches!(command, Command::Formula(_)) {
            "Build time"
        } else {
            "Run time"
        };
        v.stat(
            label,
            if seconds < 1.0 {
                format!("{:.2} ms", seconds * 1000.0)
            } else {
                format!("{seconds:.2} s")
            },
        );
    }
    v
}

fn catalog(v: &mut View, r: &Value) {
    v.kind = "Fixtures";
    v.title = display(&r["directory"]);
    let count = items(&r["fixtures"]).count();
    v.stat("Manifests", count);
    v.stat("Invalid", &r["invalid"]);
    v.note = if count == 0 {
        "No TOML manifests found. Pass a directory to devirt list or set DEVIRT_FIXTURES."
    } else {
        "Use devirt inspect <fixture> to see inputs, defaults and replay boundaries."
    }
    .into();
    v.table(
        "Verified fixtures",
        ["Fixture", "Inputs", "Outputs"],
        items(&r["fixtures"])
            .filter(|f| f["error"].is_null())
            .map(|f| {
                [
                    display(&f["id"]),
                    display(&f["inputs"]),
                    display(&f["outputs"]),
                ]
            }),
    );
    v.table(
        "Unavailable",
        ["Manifest", "Reason"],
        items(&r["fixtures"])
            .filter(|f| !f["error"].is_null())
            .map(|f| [display(&f["manifest"]), display(&f["error"])]),
    );
}

fn inspect(v: &mut View, r: &Value) {
    v.kind = "Inspect";
    v.note = display(&r["about"])
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    v.stat("Start", display(&r["start"]));
    v.stat("Stop before", display(&r["stop"]));
    v.stat("Inputs", items(&r["inputs"]).count());
    v.stat("Outputs", items(&r["outputs"]).count());
    for (label, places) in [("Inputs", &r["inputs"]), ("Outputs", &r["outputs"])] {
        v.table(
            label,
            ["Name", "Bytes", "Location", "Words"],
            items(places).map(|p| {
                let at = if p["address"].is_null() {
                    &p["registers"]
                } else {
                    &p["address"]
                };
                [
                    display(&p["name"]),
                    display(&p["bytes"]),
                    display(at),
                    items(&p["words"]).count().to_string(),
                ]
            }),
        );
    }
    for p in items(&r["inputs"]) {
        let title = format!("{} · input words", display(&p["name"]));
        v.table(
            title,
            ["Word", "Bits", "Value", "Field range"],
            items(&p["words"]).map(|w| {
                let bits = w["bits"].as_u64().unwrap_or(64);
                let range = if w["min"] == 0 && w["max"] == (u64::MAX >> (64 - bits)) {
                    "—".into()
                } else {
                    format!("{}…{}", w["min"], w["max"])
                };
                [
                    display(&w["name"]),
                    display(&w["bits"]),
                    number(&w["value"], &w["format"]),
                    range,
                ]
            }),
        );
    }
    for p in items(&r["outputs"]).filter(|p| items(&p["words"]).count() > 1) {
        let title = format!("{} · output words", display(&p["name"]));
        v.table(
            title,
            ["Word", "Bits", "Byte offset"],
            items(&p["words"]).map(|w| {
                [
                    display(&w["name"]),
                    display(&w["bits"]),
                    display(&w["offset"]),
                ]
            }),
        );
    }
    v.table(
        "Image",
        ["Property", "Value"],
        [
            ["Manifest".into(), display(&r["manifest"])],
            ["Image".into(), display(&r["elf"])],
            ["SHA-256".into(), display(&r["sha256"])],
        ],
    );
    memory_setup(v, r);
}

fn memory_setup(v: &mut View, r: &Value) {
    v.pairs("Environment", &r["environment"]);
    v.table(
        "Memory maps",
        ["Address", "Bytes", "Purpose"],
        items(&r["maps"]).map(|m| [display(&m["start"]), count(&m["bytes"]), display(&m["why"])]),
    );
    v.table(
        "Patches",
        ["Address", "Bytes", "Purpose"],
        items(&r["patches"]).map(|p| [display(&p["at"]), display(&p["bytes"]), display(&p["why"])]),
    );
}

fn recovery(v: &mut View, r: &Value) {
    v.kind = "Recover";
    v.stat("Start paths", items(&r["from_start"]).count());
    v.stat("Loop paths", items(&r["from_head"]).count());
    if !r["head"].is_null() {
        v.stat("Loop head", display(&r["head"]));
        v.stat("State words", &r["places_that_matter"]);
    }
    for (label, paths) in [
        ("From start", &r["from_start"]),
        ("From loop head", &r["from_head"]),
    ] {
        v.table(
            label,
            ["To", "Steps", "When", "Values"],
            items(paths).map(|p| {
                [
                    display(&p["to"]),
                    count(&p["instructions"]),
                    display(&p["if"]),
                    display(&p["values"]),
                ]
            }),
        );
    }
    if let Some(summary) = r["loop"].as_object() {
        v.table(
            "Loop summary",
            ["Property", "Value"],
            summary.iter().map(|(k, x)| {
                let value = if k == "matrix" {
                    items(x)
                        .map(|row| format!("[{}]", display(row)))
                        .collect::<Vec<_>>()
                        .join("\n")
                } else {
                    display(x)
                };
                [k.replace('_', " "), value]
            }),
        );
    }
}

fn explore(v: &mut View, r: &Value) {
    v.kind = "Explore";
    v.stat("Decisions", items(&r["decisions"]).count());
    if r["only_within_limits"] == true {
        v.note = "The search for alternative paths respects the fixture’s input ranges.".into();
    }
    v.words("Outputs", &r["outputs"], &r["formats"]);
    v.pairs("Formulas", &r["formulas"]);
    v.pairs("Assumed values", &r["assumed"]);
    v.table(
        "Decisions",
        ["Step", "Address", "Condition", "Other side"],
        items(&r["decisions"]).map(|d| {
            let mut other = display(&d["other_side"]);
            for (field, label) in [
                ("other_side_has_no_formulas", "No formulas"),
                ("other_side_instructions", "Instructions"),
                ("other_side_assumed", "Assumed"),
                ("both_sides", "Both sides"),
            ] {
                if !d[field].is_null() {
                    other.push_str(&format!("\n{label} · {}", display(&d[field])));
                }
            }
            [
                count(&d["step"]),
                display(&d["address"]),
                display(&d["condition"]),
                other,
            ]
        }),
    );
}

fn formula(v: &mut View, r: &Value) {
    v.kind = "Formula";
    v.stat("Operations", count(&r["operations"]));
    v.stat("Lookups", count(&r["lookups"]));
    v.stat("Contradictions", items(&r["contradictions"]).count());
    let checks = &r["checked_inputs"];
    v.note = format!(
        "{} inputs checked. {} violated an assumption. {} of those runs failed.",
        checks["all"], checks["violate_an_assumption"], checks["violate_one_and_fail"]
    );
    v.table(
        "Checks",
        ["Property", "Value"],
        [
            ["Merged branches".into(), count(&r["branches_merged"])],
            [
                "Loads kept as lookups".into(),
                count(&r["loads_kept_as_lookups"]),
            ],
            [
                "First failed run outside assumptions".into(),
                display(&checks["first_failure"]),
            ],
        ],
    );
    let assumptions = r["assumptions"].as_object().into_iter().flatten();
    v.table(
        "Assumptions",
        ["Kind", "Total", "Proved"],
        assumptions.map(|(key, x)| [key.clone(), count(&x["all"]), count(&x["proved"])]),
    );
    v.lines("First assumptions", &r["first_assumptions"]);
    v.lines("Other dependencies", &r["depends_on_other_values"]);
    v.lines("Contradictions", &r["contradictions"]);
}

fn detect(v: &mut View, r: &Value) {
    v.kind = "Detect";
    v.stat("Functions", count(&r["functions_called"]));
    v.stat("Primitives", items(&r["primitives"]).count());
    v.stat("Dispatchers", items(&r["dispatchers"]).count());
    for (label, list) in [
        ("Primitives", "primitives"),
        ("Excluded by conditions", "primitives_but_for_conditions"),
    ] {
        v.table(
            label,
            ["Entry", "Calls", "Steps", "Lookups", "Merged", "Conditions"],
            items(&r[list]).map(|p| {
                [
                    display(&p["entry"]),
                    count(&p["calls"]),
                    count(&p["instructions"]),
                    count(&p["lookups"]),
                    count(&p["merged_branches"]),
                    display(&p["conditions"]),
                ]
            }),
        );
    }
    v.table(
        "Dispatchers",
        ["Function", "Site", "Calls", "Targets"],
        items(&r["dispatchers"]).map(|d| {
            [
                display(&d["function"]),
                display(&d["call"]),
                count(&d["calls"]),
                display(&d["targets"]),
            ]
        }),
    );
}

fn slices(v: &mut View, r: &Value) {
    v.kind = "Slice";
    v.stat("Checks per slice", &r["checks_with_random_bits"]);
    v.table(
        "Retained instructions",
        ["Slice", "Kept", "Distinct", "Operations", "Inputs"],
        Follow::ALL.map(|follow| {
            let name = follow.name();
            let s = &r["slices"][name];
            [
                name.into(),
                count(&s["instructions"]),
                count(&s["distinct_instructions"]),
                count(&s["operations"]),
                display(&s["inputs"]),
            ]
        }),
    );
    v.table(
        "Sources",
        ["Slice", "Data B", "Code B", "Constant B", "Registers"],
        Follow::ALL.map(|follow| {
            let name = follow.name();
            let s = &r["slices"][name];
            [
                name.into(),
                count(&s["bytes_of_data"]),
                count(&s["bytes_of_code"]),
                count(&s["bytes_of_constants"]),
                display(&s["registers"]),
            ]
        }),
    );
    v.table(
        "Values",
        ["Slice", "Given", "Undefined", "External"],
        Follow::ALL.map(|follow| {
            let name = follow.name();
            let s = &r["slices"][name];
            [
                name.into(),
                count(&s["values_taken_as_given"]),
                count(&s["undefined_values"]),
                count(&s["external_values"]),
            ]
        }),
    );
    v.lines("Instruction listing", &r["list"]);
}
