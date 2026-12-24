//! One invocation prepares a region, recovers code and checks every output.

use super::Error;
use super::args::{Format, Language, Run, Selection};
use super::catalog;
use devirt::devirtualize::{Error as RecoveryError, EvalError, Options, Strategy};
use devirt::fixture::{Manifest, Place, Word};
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
        ..Options::default()
    };

    let prepared = super::region::prepare(args, &options)?;
    let fixture = prepared.fixture;
    options.cases = prepared.cases;
    options.checks = prepared.checks;

    let recovery =
        devirtualize(&fixture, &options).map_err(|error| diagnostic(error, options.cases.len()))?;
    let program = recovery.program;

    if args.source {
        let source = match args.language.unwrap_or_default() {
            Language::Rust => program.rust_source(),
            Language::Javascript => program.javascript_source(),
        };

        return Ok(Value::String(source));
    }

    let sample = recovery.sample;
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
        "setup": setup(&fixture.manifest, args),
        "strategy": strategy,
        "coverage": program.coverage(),
        "reason": recovery.reason,
        "size": program.size(),
        "instructions": sample.instructions,
        "inputs": words(program.inputs(), &sample.inputs),
        "outputs": words(program.outputs(), &sample.outputs),
        "transfers": program.listing(),
        "cases": recovery.cases,
        "checks": recovery.checks,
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

fn diagnostic(error: RecoveryError, cases: usize) -> Error {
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
fn setup(manifest: &Manifest, args: &Run) -> Value {
    let registers: serde_json::Map<_, _> = manifest
        .registers
        .iter()
        .map(|(name, value)| (name.clone(), json!(format!("{value:#x}"))))
        .collect();

    json!({
        "target": args.program.inputs.manifest.to_string_lossy(),
        "layout": args.region.layout.as_ref().map(|path| path.to_string_lossy()),
        "raw_base": args.region.raw_base.map(|base| format!("{base:#x}")),
        "rflags": format!("{:#x}", manifest.rflags),
        "registers": registers,
        "inputs": locations(&manifest.input),
        "outputs": locations(&manifest.output),
        "maps": catalog::maps(manifest),
        "patches": catalog::patches(manifest),
    })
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
            json!({
                "name": word.name,
                "bits": word.width,
                "min": word.min,
                "max": word.max,
                "value": value,
            })
        })
        .collect()
}

pub(super) fn source(out: &mut impl Write, report: &Value) -> io::Result<()> {
    let source = report
        .as_str()
        .ok_or_else(|| io::Error::other("no source in recovery result"))?;

    out.write_all(source.as_bytes())
}
