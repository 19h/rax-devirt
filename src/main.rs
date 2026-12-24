//! The `devirt` command.

use clap::{Args, Parser, Subcommand};
use devirt::capture::{self, Capture};
use devirt::detect;
use devirt::explore::{self, Explorer, Side};
use devirt::fixture::{Fixture, hex};
use devirt::formula::{self, Formula};
use devirt::lockstep::Lockstep;
use devirt::machine::Policy;
use devirt::micro::Reg;
use devirt::model::{Model, Options, Origin, To, recover};
use devirt::show;
use devirt::slice::{Follow, Recording};
use devirt::smt::Limits;
use devirt::summary::summarize;
use devirt::term::{LeafId, TermId};
use serde_json::{Map, Value, json};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

type Error = Box<dyn std::error::Error>;

/// Recover computations from protected x86-64 code: RAX executes and lifts,
/// z3 proves.
#[derive(Parser)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Replay a fixture and compare the translation with RAX after every
    /// instruction.
    Replay(Replay),
    /// Describe what a fixture computes for every value of its inputs. The
    /// program may have one loop, and the inputs that are set must make it go
    /// round at least twice.
    Recover(Recover),
    /// Print the formulas and decisions of one path of a fixture, and for each
    /// decision an input that takes the other side, or that there is none.
    Explore(Explore),
    /// Make formulas from one run of a fixture that hold for other inputs too:
    /// table lookups stay lookups, and short branches are merged. Run the
    /// program on other inputs and compare. An input that fulfills all
    /// assumptions and still ends differently is listed as a contradiction.
    Formula(FormulaIt),
    /// Find the primitives of an engine and its dispatchers. A primitive is a
    /// function that calls nothing, looks something up in a table by a value
    /// that depends on an input or has a short branch on one that is merged,
    /// and makes no other decision about an input. A dispatcher calls many
    /// functions from one place.
    Detect(DetectIt),
    /// Print how much of a run its results depend on, and on which bytes at
    /// the start.
    Slice(SliceIt),
    /// Run a Linux program from its first instruction until it is about to
    /// execute an address. Write its memory to an ELF file, and print what else
    /// a fixture needs to continue from there.
    Capture(CaptureIt),
    /// Print the version of the linked z3.
    Z3,
}

#[derive(Args)]
struct CaptureIt {
    program: PathBuf,
    /// The address to stop at. A child that the program forks does not stop
    /// there.
    #[arg(long, value_parser = address)]
    at: u64,
    /// The file to write.
    #[arg(long)]
    out: PathBuf,
    /// A file for the standard input of the program.
    #[arg(long)]
    input: Option<PathBuf>,
    /// Give up after this many instructions of the program and its children, or
    /// when the program has waited for a minute in all.
    #[arg(long, default_value_t = 10_000_000_000)]
    limit: u64,
    /// Do not let the program run to its end afterwards.
    #[arg(long)]
    no_end: bool,
}

/// Which program, and on what.
#[derive(Args)]
struct Program {
    /// The TOML file that describes the region.
    manifest: PathBuf,
    /// Value of an input: a number, or @FILE for its bytes.
    #[arg(short, long = "set", value_name = "INPUT=VALUE", value_parser = assignment)]
    set: Vec<(String, String)>,
    /// Give up after this many instructions.
    #[arg(long, default_value_t = 100_000_000)]
    limit: u64,
}

#[derive(Args)]
struct Replay {
    #[command(flatten)]
    program: Program,
    /// Treat an input as unknown and follow what depends on it.
    #[arg(short = 'u', long = "unknown", value_name = "INPUT")]
    unknown: Vec<String>,
    /// Print this many of the conditions under which the path is taken.
    #[arg(long, default_value_t = 0)]
    conditions: usize,
}

#[derive(Args)]
struct Recover {
    #[command(flatten)]
    program: Program,
    /// Give up after this many instructions on one path.
    #[arg(long, default_value_t = Options::default().path_steps)]
    path_limit: u64,
    /// Give up after this many paths.
    #[arg(long, default_value_t = Options::default().paths)]
    paths: usize,
}

#[derive(Args)]
struct Explore {
    #[command(flatten)]
    program: Program,
    /// Only print the path itself.
    #[arg(long)]
    path_only: bool,
    /// Look for any input, not only for those within the limits that the
    /// fixture gives.
    #[arg(long)]
    no_limits: bool,
}

#[derive(Args)]
struct FormulaIt {
    #[command(flatten)]
    program: Program,
    /// Most instructions of a block that is merged.
    #[arg(long, default_value_t = formula::Options::default().policy.merge)]
    merge: usize,
    /// Compare with RAX on this many random inputs. Such a run is given up
    /// after ten times the instructions of the first one, or 100,000 if that is
    /// more, or earlier if it keeps deciding about something that is no input.
    #[arg(long, default_value_t = 16)]
    checks: usize,
    /// Give z3 this many seconds for each assumption to prove that it always
    /// holds.
    #[arg(long, default_value_t = 0)]
    prove: u32,
    #[arg(long, default_value_t = formula::Options::default().threads)]
    threads: usize,
    /// Print this many of the assumptions.
    #[arg(long, default_value_t = 0)]
    assumptions: usize,
}

#[derive(Args)]
struct DetectIt {
    #[command(flatten)]
    program: Program,
    /// Most instructions of a block that is merged.
    #[arg(long, default_value_t = detect::Options::default().policy.merge)]
    merge: usize,
    /// Fewest calls of a primitive.
    #[arg(long, default_value_t = detect::Options::default().calls)]
    calls: u64,
    /// Fewest functions that a dispatcher calls from one place.
    #[arg(long, default_value_t = detect::Options::default().targets)]
    targets: usize,
}

#[derive(Args)]
struct SliceIt {
    #[command(flatten)]
    program: Program,
    /// Repeat the instructions of each slice this many times, with random bits
    /// everywhere else. That is evidence and no proof. Each time, a bit that a
    /// slice lacks has an even chance to go unnoticed.
    #[arg(long, default_value_t = 16)]
    checks: u64,
    /// Also list the instructions of one slice.
    #[arg(long, value_name = "SLICE")]
    list: Option<String>,
}

fn assignment(text: &str) -> Result<(String, String), String> {
    let (name, value) = text.split_once('=').ok_or("expected INPUT=VALUE")?;
    Ok((name.into(), value.into()))
}

fn number(text: &str) -> Result<u64, Error> {
    let parsed = match text.strip_prefix("0x") {
        Some(digits) => u64::from_str_radix(digits, 16),
        None => text.parse(),
    };
    parsed.map_err(|e| format!("{text:?}: {e}").into())
}

fn address(text: &str) -> Result<u64, String> {
    number(text).map_err(|e| e.to_string())
}

impl CaptureIt {
    fn run(&self) -> Result<Value, Error> {
        let input = match &self.input {
            None => Vec::new(),
            Some(path) => std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?,
        };
        let started = Instant::now();
        let capture = Capture::new(&self.program, input, self.at, self.limit)?;
        let seconds = started.elapsed().as_secs_f64();
        let file = capture::to_elf(&capture.image, self.at);
        let write = std::fs::write(&self.out, &file);
        write.map_err(|e| format!("{}: {e}", self.out.display()))?;
        let mut registers = Map::new();
        for n in 0..Reg::COUNT as u8 {
            let value = capture.cpu.reg(Reg(n));
            if value != 0 && Reg(n) != Reg::SYSTEM_FLAGS {
                registers.insert(Reg(n).to_string(), format!("{value:#x}").into());
            }
        }
        let mut report = json!({
            "sha256": hex(&Sha256::digest(&file)),
            "bytes": file.len(),
            "pages": capture.image.pages().len(),
            "start": format!("{:#x}", capture.cpu.pc),
            "rflags": format!("{:#x}", capture.cpu.rflags()),
            "registers": registers,
            "instructions": capture.instructions,
            "seconds": seconds,
        });
        if !self.no_end {
            let end = capture.finish()?;
            report["end"] = json!({
                "status": end.status,
                "stdout": String::from_utf8_lossy(&end.stdout),
                "stderr": String::from_utf8_lossy(&end.stderr),
            });
        }
        Ok(report)
    }
}

impl Program {
    fn load(&self) -> Result<Fixture, Error> {
        let mut fixture = Fixture::load(&self.manifest)?;
        for (name, value) in &self.set {
            match value.strip_prefix('@') {
                None => fixture.set(name, number(value)?)?,
                Some(path) => {
                    let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
                    fixture.set_bytes(name, &bytes)?;
                }
            }
        }
        Ok(fixture)
    }
}

impl Replay {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.load()?;
        let mut lockstep = Lockstep::of(&fixture)?;
        for name in &self.unknown {
            let place = fixture.input(name).ok_or(format!("no input {name:?}"))?;
            place.symbolize(&mut lockstep.machine)?;
        }
        let begun = Instant::now();
        if !lockstep.run(fixture.manifest.stop, self.program.limit)? {
            return Err(format!("no end after {} instructions", self.program.limit).into());
        }
        let seconds = begun.elapsed().as_secs_f64();
        lockstep.compare_memory()?;
        let compared = lockstep.machine.audit()?;
        let mut outputs = Map::new();
        let mut formulas = Map::new();
        for place in &fixture.manifest.output {
            let machine = &mut lockstep.machine;
            for (word, term) in place.words().into_iter().zip(place.terms(machine)?) {
                if machine.graph.as_const(term).is_none() {
                    formulas.insert(word.name, json!(show::lines(&machine.graph, term)));
                }
            }
            let bytes = place.read(&mut lockstep.machine)?;
            let value = match <[u8; 8]>::try_from(&*bytes) {
                Ok(word) => json!(u64::from_le_bytes(word)),
                Err(_) => json!(hex(&bytes)),
            };
            outputs.insert(place.name.clone(), value);
        }
        let mut reasons: BTreeMap<String, u64> = BTreeMap::new();
        let mut conditions = Vec::new();
        let graph = &lockstep.machine.graph;
        for c in lockstep.machine.constraints() {
            *reasons.entry(format!("{:?}", c.why)).or_default() += 1;
            if conditions.len() < self.conditions {
                let text = show::equation(graph, c.term, c.value);
                conditions.push(format!("{} {:#x}: {text}", c.step, c.pc));
            }
        }
        Ok(json!({
            "fixture": fixture.manifest.name,
            "instructions": lockstep.machine.step,
            "distinct_instructions": lockstep.code.translations().len(),
            "differences": 0,
            "outputs": outputs,
            "formulas": formulas,
            "path_conditions": reasons,
            "first_conditions": conditions,
            "terms": lockstep.machine.graph.len(),
            "terms_compared_with_numbers": compared,
            "seconds": seconds,
        }))
    }
}

impl Recover {
    fn run(&self) -> Result<Value, Error> {
        let fixture = self.program.load()?;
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
        let fixture = self.program.load()?;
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
        Ok(json!({
            "fixture": fixture.manifest.name,
            "instructions": trail.steps,
            "outputs": results,
            "formulas": named(&e, &trail.outputs),
            "decisions": decisions,
            "only_within_limits": !self.no_limits,
            "assumed": trail.assumed,
            "seconds": begun.elapsed().as_secs_f64(),
        }))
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
        let fixture = self.program.load()?;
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
        let cases: Vec<Vec<u64>> = (0..self.checks)
            .map(|_| formula.random_inputs(&mut state))
            .collect();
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
        let fixture = self.program.load()?;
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
        let fixture = self.program.load()?;
        let recording = Recording::new(&fixture, self.program.limit)?;
        let mut slices = Map::new();
        let mut listed = None;
        for follow in Follow::ALL {
            let name = format!("{follow:?}").to_lowercase();
            let slice = recording.slice(follow);
            for seed in 0..self.checks {
                let checked = recording.check(&slice, seed);
                checked.map_err(|e| format!("the slice of {name} is wrong: {e}"))?;
            }
            if self.list.as_ref() == Some(&name) {
                let steps = (0..recording.len()).filter(|&i| slice.kept[i]);
                let text = |i| {
                    let micro = recording.instruction(i);
                    format!("{i} {:#x} {}", micro.pc, hex(micro.code()))
                };
                listed = Some(steps.map(text).collect::<Vec<_>>());
            }
            let inputs = fixture.manifest.input.iter();
            let inputs: Vec<String> = inputs.flat_map(|p| slice.start.of(p).into_keys()).collect();
            let registers = (0..Reg::COUNT as u8).map(Reg);
            let registers: Vec<String> = registers
                .filter(|r| slice.start.regs[r.0 as usize] != 0)
                .map(|r| r.to_string())
                .collect();
            let [data, code, constants] = recording.sources(&slice);
            slices.insert(
                name,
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
        if self.list.is_some() && listed.is_none() {
            let names: Vec<&String> = slices.keys().collect();
            return Err(format!("the slices are {names:?}").into());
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

fn main() -> ExitCode {
    let result = match Cli::parse().command {
        Command::Replay(replay) => replay.run(),
        Command::Recover(recover) => recover.run(),
        Command::Explore(explore) => explore.run(),
        Command::Formula(formula) => formula.run(),
        Command::Detect(detect) => detect.run(),
        Command::Slice(slice) => slice.run(),
        Command::Capture(capture) => capture.run(),
        Command::Z3 => Ok(json!({ "z3": z3::full_version() })),
    };
    match result {
        Ok(report) => {
            println!("{report:#}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("devirt: {e}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
