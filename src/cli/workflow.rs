//! One invocation prepares a region, recovers code and checks every output.

use super::Error;
use super::args::{Format, Language, Run, Selection};
use super::catalog;
use devirt::devirtualize::flow::{Trace, guest};
use devirt::devirtualize::{Error as RecoveryError, EvalError, Options, Recovery, Strategy};
use devirt::fixture::{Fixture, Place, Word};
use devirt::machine::Policy;
use devirt::{devirtualize, model};
use serde_json::{Value, json};
use std::io::{self, Write};
use std::time::Instant;

pub(super) fn run(args: &Run, format: Format) -> Result<Value, Error> {
    let started = Instant::now();
    let mut options = Options {
        strategy: match args.strategy {
            Selection::Auto => Strategy::Auto,
            Selection::Complete => Strategy::Complete,
            Selection::Join => Strategy::Join,
            Selection::Guarded => Strategy::Guarded,
        },
        limits: model::Options {
            steps: args.program.limit,
            path_steps: args.path_limit,
            paths: args.paths,
            ..model::Options::default()
        },
        policy: Policy {
            lookups: true,
            merge: args.merge,
        },
        threads: args.threads,
        ranges: args.ranges.iter().cloned().collect(),
        check_bits: args.check_bits.clone(),
        ..Options::default()
    };

    let prepared = super::region::prepare(args, &options)?;
    let fixture = prepared.fixture;
    options.cases = prepared.cases;
    options.checks = prepared.checks;

    let recover = if args.source || args.trace.is_some() {
        devirtualize(&fixture, &options).map(|recovery| (recovery, None))
    } else {
        let capture = if args.guest_cfg || format == Format::Html {
            guest::Capture::Always
        } else {
            guest::Capture::WhenLarge
        };

        guest::recover(&fixture, &options, capture)
    };
    let (recovery, observed) = recover.map_err(|error| diagnostic(error, options.cases.len()))?;
    let program = &recovery.program;

    if args.source {
        let source = match args.language.unwrap_or_default() {
            Language::Rust => program.rust_source(),
            Language::Javascript => program.javascript_source(),
        };

        return Ok(Value::String(source));
    }

    if args.guest_cfg {
        let graph = observed.expect("guest export always records the seed");

        return Ok(Value::String(graph.dot()));
    }

    let flow = control_flow(&fixture, &recovery, observed, args, format)?;

    if args.flow || args.cfg || args.trace.is_some() {
        return Ok(flow);
    }

    let sample = &recovery.sample;
    let strategy = match recovery.strategy {
        Strategy::Complete => "complete",
        Strategy::Join => "join",
        Strategy::Guarded => "guarded",
        Strategy::Auto => unreachable!("recovery records its selected strategy"),
    };
    let mut report = json!({
        "fixture": fixture.manifest.name,
        "sha256": fixture.manifest.sha256,
        "start": format!("{:#x}", fixture.manifest.start),
        "stop": format!("{:#x}", fixture.manifest.stop),
        "setup": setup(&fixture, args),
        "strategy": strategy,
        "coverage": program.coverage(),
        "reason": recovery.reason,
        "size": program.size(),
        "flow": flow,
        "instructions": sample.instructions,
        "inputs": words(program.inputs(), &sample.inputs),
        "outputs": words(program.outputs(), &sample.outputs),
        "transfers": program.listing(),
        "cases": recovery.cases,
        "checks": recovery.checks,
        "effects": recovery.effects(),
        "verified_runs": 1 + recovery.cases.len() + recovery.checks.len(),
        "limit": options.limits.steps,
        "seconds": started.elapsed().as_secs_f64(),
    });

    if format == Format::Html {
        report["source"] = Value::String(program.rust_source());
        report["javascript"] = Value::String(program.javascript_source());
    }

    if let Some(startup) = prepared.startup {
        report["startup"] = startup;
    }

    Ok(report)
}

/// Use the same checked flow for both exports and reports. The guest graph
/// is computed only for its own export, the offline explorer or a program
/// too large to structure.
fn control_flow(
    fixture: &devirt::Fixture,
    recovery: &Recovery,
    observed: Option<guest::GuestGraph>,
    args: &Run,
    format: Format,
) -> Result<Value, Error> {
    let runs = 1 + recovery.cases.len() + recovery.checks.len();
    let checked = if format == Format::Html {
        let steps = (65_536 / runs).min(4096);

        recovery.traced_flow(steps, steps)?
    } else if let Some(limit) = args.trace {
        recovery.traced_flow(limit, 0)?
    } else {
        recovery.checked_flow()?
    };

    let Some(checked) = checked else {
        if args.trace.is_some() {
            return Err(
                "this program exceeds the structuring budget. Use --flow for observed guest blocks"
                    .into(),
            );
        }

        // A new transfer shape may fit the size budget but lack a structured form.
        let graph = match observed {
            Some(graph) => graph,
            None => guest::observe(fixture, recovery.program.limit())?,
        };

        if args.cfg {
            return Ok(Value::String(graph.dot()));
        }

        if args.flow {
            return Ok(Value::String(graph.listing()));
        }

        let guarded = recovery
            .program
            .blocks()
            .iter()
            .flat_map(|block| &block.routes)
            .flat_map(|route| &route.guards)
            .filter(|guard| guard.reason == "Branch" || guard.reason == "Target")
            .map(|guard| guard.pc)
            .collect();
        let mut result = json!({
            "kind": "observed",
            "preview": graph.overview(&guarded, 12),
            "code": graph.listing(),
            "graph": graph,
        });

        if format == Format::Html {
            result["dot"] = Value::String(graph.dot());
        }

        return Ok(result);
    };

    let flow = checked.flow;

    if args.trace.is_some() {
        let trace = executed(flow.pseudocode(), &checked.traces[0]);

        return Ok(Value::String(trace));
    }

    if args.cfg {
        return Ok(Value::String(flow.graph().dot()));
    }

    if args.flow {
        return Ok(Value::String(flow.pseudocode().to_owned()));
    }

    let (code, graph) = flow.listing();
    let mut result = json!({
        "kind": "structured",
        "code": code,
        "graph": graph,
        "counts": checked.counts,
    });

    if format == Format::Html {
        let observed = observed.expect("HTML always records the seed");
        result["traces"] = json!(checked.traces);
        result["dot"] = Value::String(graph.dot());
        result["guest"] = json!({
            "graph": observed,
            "dot": observed.dot(),
        });
    }

    Ok(result)
}

fn executed(code: &str, trace: &Trace) -> String {
    use std::fmt::Write as _;

    let mut out = String::new();
    let lines: Vec<_> = code.lines().collect();
    let width = lines.len().to_string().len();

    for step in &trace.steps {
        let number = step.line;
        let source = lines[number - 1]
            .trim()
            .trim_end_matches(" {")
            .trim_start_matches("} ");
        let detail = &step.detail;

        if source == detail {
            writeln!(out, "L{number:<width$}  {source}").unwrap();
        } else {
            writeln!(out, "L{number:<width$}  {source}  →  {detail}").unwrap();
        }
    }

    let omitted = trace.total - trace.steps.len() as u64;

    if omitted != 0 {
        let total = trace.total;
        writeln!(
            out,
            "… {omitted} more steps. Use --trace={total} to see them."
        )
        .unwrap();
    }

    out
}

fn diagnostic(error: RecoveryError, cases: usize) -> Error {
    if let RecoveryError::Case { index, source } = &error {
        return format!("--case {index}: {source}").into();
    }

    if let RecoveryError::BitCheck { word, bit, source } = &error {
        return format!("--check-bits {word}, bit {bit}: {source}").into();
    }

    let RecoveryError::Evaluation { index, source } = &error else {
        return error.into();
    };

    let label = if *index == 0 {
        "seed".to_owned()
    } else if *index <= cases {
        format!("--case {index}")
    } else {
        format!("--check {}", *index - cases)
    };

    let hint = match source {
        EvalError::OutsideCoverage { .. } if *index > cases => {
            ". Use --case with a separate input on this path to extend coverage."
        }
        EvalError::Limit(_) => ". Increase --limit for longer loops.",
        _ => "",
    };

    format!("{label}: {source}{hint}").into()
}

/// Record initial setup before overrides. The separate input schema contains
/// the actual seed words, including any replacements from files.
fn setup(fixture: &Fixture, args: &Run) -> Value {
    let manifest = &fixture.manifest;
    let registers: serde_json::Map<_, _> = manifest
        .registers
        .iter()
        .map(|(name, value)| (name.clone(), json!(format!("{value:#x}"))))
        .collect();

    let mut setup = json!({
        "target": args.program.inputs.manifest.to_string_lossy(),
        "layout": args.region.layout.as_ref().map(|path| path.to_string_lossy()),
        "raw_base": args.region.raw_base.map(|base| format!("{base:#x}")),
        "registers": registers,
        "inputs": locations(&manifest.input),
        "outputs": locations(&manifest.output),
        "maps": catalog::maps(manifest),
        "patches": catalog::patches(manifest),
    });
    let family = manifest.family().expect("checked with the image");
    let flags = manifest.rflags.or(manifest.nzcv);
    catalog::describe_flags(&mut setup, family, flags.expect("those of the family"));
    catalog::describe_environment(&mut setup, fixture.image.environment());

    setup
}

fn locations(places: &[Place]) -> Vec<Value> {
    places
        .iter()
        .map(|place| {
            let words: Vec<_> = place.words().into_iter().map(|word| word.name).collect();

            json!({
                "name": place.name,
                "address": place.mem.map(|at| format!("{at:#x}")),
                "registers": place.reg,
                "bytes": place.size,
                "words": words,
            })
        })
        .collect()
}

fn words(schema: &[Word], values: &[u64]) -> Vec<Value> {
    schema
        .iter()
        .zip(values)
        .map(|(word, value)| {
            let mut entry = json!({
                "name": word.name,
                "bits": word.width,
                "min": word.min,
                "max": word.max,
                "value": value,
            });
            catalog::describe_format(&mut entry, word);

            entry
        })
        .collect()
}

pub(super) fn write_export(out: &mut impl Write, report: &Value) -> io::Result<()> {
    let content = report
        .as_str()
        .ok_or_else(|| io::Error::other("no export in recovery result"))?;

    out.write_all(content.as_bytes())
}
