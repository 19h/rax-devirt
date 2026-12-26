//! Compute reports independently of terminal formatting and process I/O.

use super::Error;
use super::args::*;
use super::catalog;
use devirt::capture::{self, Capture};
use devirt::detect;
use devirt::explore::{self, Explorer, Side};
use devirt::fixture::{Region, hex};
use devirt::formula::{self, Formula};
use devirt::machine::Policy;
use devirt::mem::Image;
use devirt::micro::{Family, Reg};
use devirt::model::{Model, Options, Origin, To, recover};
use devirt::show;
use devirt::slice::{Follow, Recording};
use devirt::smt::Limits;
use devirt::summary::summarize;
use devirt::term::{LeafId, TermId};
use devirt::{ReplayOptions, replay};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

impl Command {
    pub(super) fn run(&self, format: Format) -> Result<Value, Error> {
        match self {
            Self::Run(options) => super::workflow::run(options, format),
            Self::List { directory } => catalog::list(directory.as_deref()),
            Self::Inspect(inputs) => inputs.inspect(),
            Self::Replay(replay) => replay.run(matches!(format, Format::Text | Format::Html)),
            Self::Recover(recover) => recover.run(),
            Self::Explore(explore) => explore.run(),
            Self::Formula(formula) => formula.run(),
            Self::Detect(detect) => detect.run(),
            Self::Slice(slice) => slice.run(),
            Self::Capture(capture) => capture.run(),
            Self::Z3 => Ok(json!({ "z3": z3::full_version() })),
        }
    }
}

impl CaptureIt {
    /// Catch e.g. a repeated shell variable for PROGRAM and --out before
    /// spending time on the capture or truncating one of its sources.
    fn check_destination(&self) -> Result<(), Error> {
        let out = &self.out;
        if !out.try_exists()? {
            return Ok(());
        }
        let destination = out.metadata()?;
        if !destination.is_file() {
            return Err(format!("{} is not a regular file", out.display()).into());
        }
        let supplied = self.startup.files.iter().map(|(_, host)| host);

        for source in std::iter::once(&self.program)
            .chain(&self.input)
            .chain(supplied)
        {
            #[cfg(unix)]
            let same = {
                use std::os::unix::fs::MetadataExt;
                let info = source
                    .metadata()
                    .map_err(|e| format!("{}: {e}", source.display()))?;
                info.dev() == destination.dev() && info.ino() == destination.ino()
            };
            #[cfg(not(unix))]
            let same = source.canonicalize()? == out.canonicalize()?;
            if same {
                return Err(format!("--out would overwrite an input: {}", source.display()).into());
            }
        }
        Ok(())
    }

    fn run(&self) -> Result<Value, Error> {
        self.check_destination()?;
        let input = match &self.input {
            None => Vec::new(),
            Some(path) => std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?,
        };
        // A program with access to the host can change the working directory.
        let out = std::path::absolute(&self.out)?;
        let launch = self
            .startup
            .launch(&self.program, input, self.at, self.limit);

        let started = Instant::now();
        let mut capture = Capture::launch(&self.program, &launch)?;
        let seconds = started.elapsed().as_secs_f64();

        for Region { start, len, .. } in &self.include {
            capture
                .image
                .hold(*start, *len)
                .map_err(|at| format!("--include: the program has nothing at {at:#x}"))?;
        }

        // The rest of the run can fail, and it can use more of the libraries.
        let mut file = self.write(&capture.image, &out)?;
        let end = if self.no_end {
            None
        } else {
            let held = capture.image.pages().len();
            let end = capture.complete()?;

            if capture.image.pages().len() > held {
                file = self.write(&capture.image, &out)?;
            }

            Some(end)
        };

        let cpu = &capture.cpu;
        let mut registers = Map::new();

        for register in cpu.family.registers() {
            let value = cpu.reg(register);

            if value != 0 && register != Reg::SYSTEM_FLAGS {
                registers.insert(register.to_string(), format!("{value:#x}").into());
            }
        }

        let mut report = json!({
            "sha256": hex(&Sha256::digest(&file)),
            "bytes": file.len(),
            "pages": capture.image.pages().len(),
            "start": format!("{:#x}", cpu.pc),
            "registers": registers,
            "instructions": capture.instructions,
            "seconds": seconds,
        });
        let flags = match cpu.family {
            Family::X86 => cpu.rflags(),
            Family::Aarch64 => cpu.nzcv(),
        };
        catalog::describe_flags(&mut report, cpu.family, flags);
        catalog::describe_environment(&mut report, capture.image.environment());
        catalog::describe_access(&mut report, capture.access);

        if let Some(end) = end {
            report["end"] = json!({
                "status": end.status,
                "stdout": String::from_utf8_lossy(&end.stdout),
                "stderr": String::from_utf8_lossy(&end.stderr),
            });
        }

        Ok(report)
    }

    fn write(&self, image: &Image, out: &Path) -> Result<Vec<u8>, Error> {
        let file = capture::to_elf(image, self.at);
        std::fs::write(out, &file).map_err(|e| format!("{}: {e}", self.out.display()))?;

        Ok(file)
    }
}

impl Replay {
    fn run(&self, text: bool) -> Result<Value, Error> {
        let fixture = self.program.inputs.load()?;
        let options = ReplayOptions {
            limit: self.program.limit,
            unknown: self.unknown.clone(),
            conditions: self.conditions,
        };
        let report = replay(&fixture, &options)?;
        // Keep the original CLI wire format: only eight-byte places were
        // integers, all other places were hexadecimal bytes in memory order.
        let mut outputs = Map::new();
        for (name, bytes) in report.outputs {
            let value = match <[u8; 8]>::try_from(bytes.as_slice()) {
                Ok(word) => json!(u64::from_le_bytes(word)),
                Err(_) => json!(hex(&bytes)),
            };
            outputs.insert(name, value);
        }
        let mut result = json!({
            "fixture": report.fixture,
            "instructions": report.instructions,
            "distinct_instructions": report.distinct_instructions,
            "differences": 0,
            "outputs": outputs,
            "formulas": report.formulas,
            "path_conditions": report.path_conditions,
            "first_conditions": report.first_conditions,
            "terms": report.terms,
            "terms_compared_with_numbers": report.terms_compared_with_numbers,
            "seconds": report.seconds,
        });
        if self.words || text {
            result["words"] = json!(report.words);
        }
        catalog::describe_formats(&mut result, &fixture.output_words());
        Ok(result)
    }
}

impl Recover {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.inputs.load()?;
        let options = Options {
            steps: self.program.limit,
            path_steps: self.path_limit,
            paths: self.paths,
            ..Options::default()
        };
        let begun = Instant::now();
        let mut model = recover(&fixture, &options)?;
        let summary = summarize(&mut model, &options.solver);
        let seconds = begun.elapsed().as_secs_f64();
        let looped = summary.map(|s| {
            let names = |all: &[usize]| -> Vec<String> {
                all.iter().map(|&i| model.state[i].name.clone()).collect()
            };
            json!({
                "rounds_left": s.rounds.map(|t| show::line(&model.graph, t)),
                "linear_places": names(&s.linear),
                "matrix": s.round.matrix,
                "constant": s.round.constant,
            })
        });
        Ok(json!({
            "fixture": fixture.manifest.name,
            "from_start": paths(&model, Origin::Start),
            "head": model.head.map(|pc| format!("{pc:#x}")),
            "places_that_differ_between_rounds": model.all_places.len(),
            "places_that_matter": model.state.len(),
            "from_head": paths(&model, Origin::Head),
            "loop": looped,
            "seconds": seconds,
        }))
    }
}

impl Explore {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.inputs.load()?;
        let options = explore::Options {
            steps: self.program.limit,
            limits: !self.no_limits,
            ..explore::Options::default()
        };
        let begun = Instant::now();
        let mut e = Explorer::new(&fixture, options)?;
        let sides = if self.path_only {
            Vec::new()
        } else {
            e.turn(0)?
        };
        let mut decisions = Vec::new();
        for i in 0..e.trails[0].decisions.len() {
            let c = e.trails[0].decisions[i];
            let mut report = json!({
                "step": c.step,
                "address": format!("{:#x}", c.pc),
                "condition": show::line(&e.graph, c.term),
            });
            match sides.get(i) {
                None => {}
                Some(Side::Never) => {
                    let among = match self.no_limits {
                        false => "no input within the limits of the fixture",
                        true => "no input",
                    };
                    let text = format!("{among} takes it and agrees with all decisions before");
                    report["other_side"] = json!(text);
                }
                Some(Side::Unknown(why)) => report["other_side"] = json!(format!("open: {why}")),
                Some(Side::NoTrail { inputs, why }) => {
                    report["other_side"] = json!(changes(&e, inputs, |_| true));
                    report["other_side_has_no_formulas"] = json!(why);
                }
                Some(&Side::Trail(other)) => {
                    let side = &e.trails[other];
                    let mut roots: Vec<TermId> = side.decisions.iter().map(|c| c.term).collect();
                    roots.extend(&side.outputs);
                    let used = e.graph.support(roots);
                    let changed = changes(&e, &side.inputs, |leaf| used.contains(&leaf));
                    report["other_side"] = json!(changed);
                    report["other_side_instructions"] = json!(side.steps);
                    let assumed = side.assumed.iter();
                    let more = assumed.filter(|(n, v)| e.trails[0].assumed.get(*n) != Some(v));
                    let more: BTreeMap<_, _> = more.collect();
                    if !more.is_empty() {
                        report["other_side_assumed"] = json!(more);
                    }
                    if let Some(rule) = e.rule(0, other) {
                        report["both_sides"] = json!(named(&e, &rule.outputs));
                    }
                }
            }
            decisions.push(report);
        }
        let trail = &e.trails[0];
        let values = e.eval(&trail.outputs, &trail.inputs);
        let results = values.into_iter().map(|value| json!(value));
        let results: Map<String, Value> = e.outputs.iter().cloned().zip(results).collect();
        let mut report = json!({
            "fixture": fixture.manifest.name,
            "instructions": trail.steps,
            "outputs": results,
            "formulas": named(&e, &trail.outputs),
            "decisions": decisions,
            "only_within_limits": !self.no_limits,
            "assumed": trail.assumed,
            "seconds": begun.elapsed().as_secs_f64(),
        });
        catalog::describe_formats(&mut report, &fixture.output_words());

        Ok(report)
    }
}

/// A term for every output, as text.
fn named(e: &Explorer, outputs: &[TermId]) -> Map<String, Value> {
    let text = |&t: &TermId| json!(show::line(&e.graph, t));
    let texts = outputs.iter().map(text);
    e.outputs.iter().cloned().zip(texts).collect()
}

/// The inputs that differ from those of the first trail, as far as they matter.
fn changes(e: &Explorer, inputs: &[u64], matters: impl Fn(LeafId) -> bool) -> Map<String, Value> {
    let mut out = Map::new();
    for (i, (old, new)) in e.trails[0].inputs.iter().zip(inputs).enumerate() {
        if old != new && matters(LeafId(i as u32)) {
            out.insert(e.inputs[i].name.clone(), json!(new));
        }
    }
    out
}

impl FormulaIt {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.inputs.load()?;
        let options = formula::Options {
            steps: self.program.limit,
            policy: Policy {
                lookups: true,
                merge: self.merge,
            },
            threads: self.threads,
        };
        let begun = Instant::now();
        let mut formula = Formula::of(&fixture, &options)?;
        let seconds = begun.elapsed().as_secs_f64();
        let mut state = 1;
        let mut cases = Vec::new();
        cases
            .try_reserve_exact(self.checks)
            .map_err(|e| format!("--checks {}: {e}", self.checks))?;
        cases.extend((0..self.checks).map(|_| formula.random_inputs(&mut state)));
        let checks = formula.check(&fixture, &cases, self.threads)?;
        let violate = checks.iter().filter(|c| !c.violated.is_empty());
        let failed: Vec<_> = violate.clone().filter_map(|c| c.failed.as_ref()).collect();
        if self.prove > 0 {
            let limits = Limits {
                seconds: self.prove,
                ..Limits::default()
            };
            formula.prove(&limits, self.threads);
        }
        let mut kinds = Map::new();
        for (why, all, proved) in formula.kinds() {
            kinds.insert(format!("{why:?}"), json!({ "all": all, "proved": proved }));
        }
        let texts = formula.assumptions.iter().take(self.assumptions).map(|a| {
            let c = a.about;
            // The text of a long term is of no use to anyone.
            let text = match formula.size_of([c.term]) {
                (0..=40, 0..=5) => show::equation(&formula.graph, c.term, c.value),
                (operations, lookups) => format!(
                    "[{operations} operations, {lookups} lookups] == {:#x}",
                    c.value
                ),
            };
            let proved = if a.proved { "proved" } else { "assumed" };
            format!("{} {:#x} {:?} {proved}: {text}", c.step, c.pc, c.why)
        });
        let (operations, lookups) = formula.size();
        Ok(json!({
            "fixture": fixture.manifest.name,
            "instructions": formula.steps,
            "operations": operations,
            "lookups": lookups,
            "loads_kept_as_lookups": formula.counts.lookups,
            "branches_merged": formula.counts.merged,
            "assumptions": kinds,
            "first_assumptions": texts.collect::<Vec<_>>(),
            "depends_on_other_values": formula.others(),
            "contradictions": contradictions(&formula, &checks),
            "checked_inputs": {
                "all": checks.len(),
                "violate_an_assumption": violate.count(),
                "violate_one_and_fail": failed.len(),
                "first_failure": failed.first(),
            },
            "seconds": seconds,
        }))
    }
}

/// Every input that fulfills all assumptions and still ends differently.
fn contradictions(formula: &Formula, checks: &[formula::Check]) -> Vec<Value> {
    let one = |check: &formula::Check| {
        let inputs = formula.inputs.iter().zip(&check.inputs);
        let inputs = inputs.map(|(word, x)| (word.name.clone(), json!(x)));
        let (ours, _) = formula.eval(&check.inputs);
        let wrong = check.wrong.iter().map(|&i| {
            let values = json!({ "rax": check.outputs[i], "formula": ours[i] });
            (formula.outputs[i].name.clone(), values)
        });
        json!({
            "inputs": inputs.collect::<Map<_, _>>(),
            "failure": check.failed,
            "wrong_outputs": wrong.collect::<Map<_, _>>(),
            "depends_on_other_values": check.others,
        })
    };
    checks.iter().filter(|c| c.contradicts()).map(one).collect()
}

impl DetectIt {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.inputs.load()?;
        let options = detect::Options {
            steps: self.program.limit,
            policy: Policy {
                lookups: true,
                merge: self.merge,
            },
            calls: self.calls,
            targets: self.targets,
        };
        let begun = Instant::now();
        let report = detect::detect(&fixture, &options)?;
        let function = |f: &detect::Function| {
            json!({
                "entry": format!("{:#x}", f.entry),
                "calls": f.calls,
                "instructions": f.steps,
                "per_call": [f.shortest, f.longest],
                "lookups": f.lookups,
                "merged_branches": f.merged,
                "conditions": f.conditions,
            })
        };
        let dispatcher = |d: &detect::Dispatcher| {
            json!({
                "function": format!("{:#x}", d.function),
                "call": format!("{:#x}", d.site),
                "calls": d.calls,
                "targets": d.targets,
            })
        };
        Ok(json!({
            "fixture": fixture.manifest.name,
            "instructions": report.steps,
            "functions_called": report.functions.len(),
            "primitives": report.primitives.iter().map(function).collect::<Vec<_>>(),
            "instructions_in_primitives": report.in_primitives(),
            "primitives_but_for_conditions":
                report.but_for_conditions.iter().map(function).collect::<Vec<_>>(),
            "dispatchers": report.dispatchers.iter().map(dispatcher).collect::<Vec<_>>(),
            "seconds": begun.elapsed().as_secs_f64(),
        }))
    }
}

impl SliceIt {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.inputs.load()?;
        let recording = Recording::new(&fixture, self.program.limit)?;
        let mut slices = Map::new();
        let mut listed = None;
        for follow in Follow::ALL {
            let name = follow.name();
            let slice = recording.slice(follow);
            for seed in 0..self.checks {
                let checked = recording.check(&slice, seed);
                checked.map_err(|e| format!("the slice of {name} is wrong: {e}"))?;
            }
            if self.list.as_deref() == Some(name) {
                let steps = (0..recording.len()).filter(|&i| slice.kept[i]);
                let text = |i| {
                    let micro = recording.instruction(i);
                    format!("{i} {:#x} {}", micro.pc, hex(micro.code()))
                };
                listed = Some(steps.map(text).collect::<Vec<_>>());
            }
            let inputs = fixture.manifest.input.iter();
            let inputs: Vec<String> = inputs.flat_map(|p| slice.start.of(p).into_keys()).collect();
            let registers = fixture.cpu.family.registers();
            let registers: Vec<String> = registers
                .filter(|r| slice.start.regs[r.0 as usize] != 0)
                .map(|r| r.to_string())
                .collect();
            let [data, code, constants] = recording.sources(&slice);
            slices.insert(
                name.into(),
                json!({
                    "instructions": slice.len(),
                    "distinct_instructions": recording.distinct(&slice),
                    "operations": slice.operations,
                    "values_taken_as_given": slice.constants(),
                    "undefined_values": slice.undefined,
                    "external_values": slice.external,
                    "inputs": inputs,
                    "registers": registers,
                    "bytes_of_data": data,
                    "bytes_of_code": code,
                    "bytes_of_constants": constants,
                }),
            );
        }
        Ok(json!({
            "fixture": fixture.manifest.name,
            "instructions": recording.len(),
            "slices": slices,
            "checks_with_random_bits": self.checks,
            "list": listed,
        }))
    }
}

/// Every path of one side, as text.
fn paths(model: &Model, from: Origin) -> Vec<Value> {
    let text = |t| show::line(&model.graph, t);
    let mut out = Vec::new();
    for path in model.paths(from) {
        let names: Vec<&String> = match path.to {
            To::Head => model.state.iter().map(|v| &v.name).collect(),
            To::Stop => model.outputs.iter().map(|(n, _)| n).collect(),
        };
        let values = names.into_iter().zip(&path.values);
        let values: Map<String, Value> =
            values.map(|(n, &t)| (n.clone(), json!(text(t)))).collect();
        out.push(json!({
            "to": match path.to { To::Head => "head", To::Stop => "end" },
            "if": text(path.taken),
            "instructions": path.steps,
            "values": values,
        }));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;
    use devirt::Fixture;

    /// What `devirt explore` prints, and the other side of each decision.
    fn explore(fixture: &str, more: &[&str]) -> (Value, Vec<Value>) {
        let path = format!("{}/fixtures/{fixture}.toml", env!("CARGO_MANIFEST_DIR"));
        let words = ["devirt", "explore", &path];
        let Command::Explore(explore) = Cli::parse_from(words.iter().chain(more)).command else {
            panic!("another command");
        };
        let report = explore.run().unwrap();
        let decisions = report["decisions"].as_array().unwrap().iter();
        let sides = decisions.map(|d| d["other_side"].clone()).collect();
        (report, sides)
    }

    #[test]
    fn a_side_that_does_not_end_is_in_the_report() {
        let (report, sides) = explore("factorial", &["-s", "n=3", "--limit", "16"]);
        let n: Vec<&Value> = sides.iter().map(|side| &side["n"]).collect();
        assert_eq!(n, [0, 1, 2, 4]);
        let last = &report["decisions"][3];
        let why = "no end after 16 instructions";
        assert_eq!(last["other_side_has_no_formulas"], why);
        assert_eq!(last["other_side_instructions"], Value::Null);
    }

    /// Nearly every random input of these faults or goes on for too long. That
    /// is part of the report, and not the end of it.
    #[test]
    fn inputs_that_fail_are_in_the_report() {
        for name in ["fibonacci", "fibonacci-ret", "factorial"] {
            let path = format!("{}/fixtures/{name}.toml", env!("CARGO_MANIFEST_DIR"));
            let words = ["devirt", "formula", &path];
            let Command::Formula(formula) = Cli::parse_from(words).command else {
                panic!("another command");
            };
            let report = formula.run().unwrap();
            assert_eq!(report["contradictions"], json!([]), "{name}");
            let checked = &report["checked_inputs"];
            println!("{name}: {checked}");
            assert_eq!(checked["all"], 16);
            assert!(checked["violate_one_and_fail"].as_u64() > Some(0));
            assert!(checked["first_failure"].is_string());
        }
    }

    /// The report names the input, and what is wrong for it.
    #[test]
    fn a_contradiction_is_in_the_report() {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/fixtures/factorial.toml");
        let fixture = Fixture::load(path.as_ref()).unwrap();
        let mut formula = Formula::of(&fixture, &formula::Options::default()).unwrap();
        let inputs = fixture.values();
        let right = formula.eval(&inputs).0[0];
        let width = formula.outputs[0].width;
        formula.terms[0] = formula.graph.constant(width, 77);
        let input = json!(inputs[0]);
        let mut checks = formula.check(&fixture, &[inputs], 1).unwrap();
        let mut found = contradictions(&formula, &checks);
        let output = &formula.outputs[0].name;
        assert_eq!(found[0]["inputs"][&formula.inputs[0].name], input);
        let values = json!({ "rax": right, "formula": 77 });
        assert_eq!(found[0]["wrong_outputs"], json!({ output: values }));

        checks[0].wrong.clear();
        assert!(contradictions(&formula, &checks).is_empty());
        checks[0].failed = Some("no end".into());
        found = contradictions(&formula, &checks);
        assert_eq!((found.len(), &found[0]["failure"]), (1, &json!("no end")));
        checks[0].violated.push(0);
        assert!(contradictions(&formula, &checks).is_empty());
    }

    /// "No input" is not said without where it was looked for.
    #[test]
    fn what_nothing_takes_depends_on_the_limits() {
        let orders = concat!(env!("CARGO_MANIFEST_DIR"), "/../fulfillment/orders");
        let order = format!("order=@{orders}/mixed.bin");
        let (report, sides) = explore("checkout-raw", &["-s", &order]);
        assert_eq!(report["only_within_limits"], true);
        let never: Vec<&str> = sides.iter().filter_map(Value::as_str).collect();
        assert_eq!(never.len(), 4);
        assert!(never.iter().all(|text| text.contains("within the limits")));

        let (report, sides) = explore("checkout-raw", &["-s", &order, "--no-limits"]);
        assert_eq!(report["only_within_limits"], false);
        assert!(sides.iter().all(Value::is_object), "{sides:?}");
    }
}
