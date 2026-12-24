//! Parsing only. No manifest or binary is opened until clap accepts the command.

use clap::{Args, Parser, Subcommand, ValueEnum, builder::PossibleValuesParser};
use devirt::{ReplayOptions, detect, formula, model, slice::Follow};
use std::path::PathBuf;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(super) enum Format {
    /// Text at a terminal, JSON when redirected.
    #[default]
    Auto,
    /// Tables with named output words.
    Text,
    /// Indented JSON for scripts.
    Json,
    /// A single JSON line, with runtime errors as JSON on stderr.
    Compact,
    /// A self-contained, searchable HTML report.
    Html,
}

/// Trace x86-64 programs and check the results against RAX.
#[derive(Parser)]
#[command(
    version,
    after_help = "\
Start here
  devirt list
  devirt inspect checkout-capture
  devirt replay checkout-capture -s credit=0
  devirt slice checkout-capture --format html > slices.html
  devirt replay factorial -s n=5 -u n --conditions 3 --format json

Use a TOML path or a short name from ./fixtures (override with DEVIRT_FIXTURES).
Run devirt <COMMAND> --help for details."
)]
pub(super) struct Cli {
    #[command(subcommand)]
    pub command: Command,
    /// Report format.
    #[arg(long, global = true, value_enum, default_value_t)]
    pub format: Format,
}

#[derive(Subcommand)]
pub(super) enum Command {
    /// List fixtures and check their manifests and binaries.
    List {
        /// Directory of TOML manifests. Defaults to DEVIRT_FIXTURES or ./fixtures.
        directory: Option<PathBuf>,
    },
    /// Show a fixture's inputs, outputs, addresses and setup without running it.
    Inspect(Inputs),
    /// Run a fixture and check each instruction against RAX.
    Replay(Replay),
    /// Recover a model of a program with at most one loop.
    ///
    /// For a loop, choose inputs that make the program go around at least twice.
    Recover(Recover),
    /// Explain a path and look for inputs that change each decision.
    ///
    /// Earlier decisions stay fixed. The report distinguishes impossible changes,
    /// open questions and alternate paths without formulas.
    Explore(Explore),
    /// Build formulas for one path and test their assumptions.
    ///
    /// Keep table lookups and merge short branches. A contradiction is a run that
    /// satisfies the assumptions but disagrees with the formula.
    Formula(FormulaIt),
    /// Find leaf primitives and dispatchers in one run.
    ///
    /// Primitives use input-dependent lookups or merged branches without other
    /// input-dependent decisions. Dispatchers call many targets from one site.
    Detect(DetectIt),
    /// Measure which instructions and inputs contribute to the results.
    Slice(SliceIt),
    /// Run a Linux program to an address and save its memory as an ELF.
    ///
    /// The report includes the register values needed to resume in a fixture.
    Capture(CaptureIt),
    /// Show the linked Z3 version.
    Z3,
}

#[derive(Args)]
pub(super) struct CaptureIt {
    pub program: PathBuf,
    /// Exclusive stop address for the program, in decimal or hexadecimal.
    #[arg(long, value_parser = number)]
    pub at: u64,
    /// Path of the ELF to write. Replaces an existing output file.
    #[arg(long)]
    pub out: PathBuf,
    /// File to use as standard input.
    #[arg(long)]
    pub input: Option<PathBuf>,
    /// Instruction budget across the program and its children.
    #[arg(long, default_value_t = 10_000_000_000)]
    pub limit: u64,
    /// Stop after saving the image.
    #[arg(long)]
    pub no_end: bool,
}

#[derive(Args)]
pub(super) struct Inputs {
    /// TOML manifest path or a short name from `devirt list`.
    #[arg(value_name = "FIXTURE")]
    pub manifest: PathBuf,
    /// Set an input or word, e.g. n=5, credit=0x40 or order=@FILE. Applied in order.
    #[arg(short, long = "set", value_name = "NAME=VALUE", value_parser = assignment)]
    pub set: Vec<(String, InputValue)>,
}

#[derive(Clone)]
pub(super) enum InputValue {
    Number(u64),
    File(String),
}

#[derive(Args)]
pub(super) struct Program {
    #[command(flatten)]
    pub inputs: Inputs,
    /// Maximum number of executed instructions.
    #[arg(long, default_value_t = ReplayOptions::default().limit)]
    pub limit: u64,
}

#[derive(Args)]
pub(super) struct Replay {
    #[command(flatten)]
    pub program: Program,
    /// Track a whole input symbolically. Repeat for more inputs.
    #[arg(short = 'u', long = "unknown", value_name = "INPUT")]
    pub unknown: Vec<String>,
    /// Show the first N path conditions.
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub conditions: usize,
    /// Include individual output words in JSON. Text always shows them.
    #[arg(long)]
    pub words: bool,
}

#[derive(Args)]
pub(super) struct Recover {
    #[command(flatten)]
    pub program: Program,
    /// Maximum instructions on one path.
    #[arg(long, default_value_t = model::Options::default().path_steps)]
    pub path_limit: u64,
    /// Maximum number of paths.
    #[arg(long, default_value_t = model::Options::default().paths)]
    pub paths: usize,
}

#[derive(Args)]
pub(super) struct Explore {
    #[command(flatten)]
    pub program: Program,
    /// Skip the search for alternative paths.
    #[arg(long)]
    pub path_only: bool,
    /// Ignore the input ranges declared in the manifest.
    #[arg(long)]
    pub no_limits: bool,
}

#[derive(Args)]
pub(super) struct FormulaIt {
    #[command(flatten)]
    pub program: Program,
    /// Maximum instructions in a block to merge.
    #[arg(long, default_value_t = formula::Options::default().policy.merge)]
    pub merge: usize,
    /// Number of random inputs to compare with RAX.
    #[arg(long, default_value_t = 16)]
    pub checks: usize,
    /// Seconds per assumption for Z3. Zero skips proof attempts.
    #[arg(long, default_value_t = 0)]
    pub prove: u32,
    /// Maximum workers for checks and proofs.
    #[arg(long, default_value_t = formula::Options::default().threads)]
    pub threads: usize,
    /// Show the first N assumptions.
    #[arg(long, value_name = "N", default_value_t = 0)]
    pub assumptions: usize,
}

#[derive(Args)]
pub(super) struct DetectIt {
    #[command(flatten)]
    pub program: Program,
    /// Maximum instructions in a block to merge.
    #[arg(long, default_value_t = detect::Options::default().policy.merge)]
    pub merge: usize,
    /// Minimum calls to a primitive.
    #[arg(long, default_value_t = detect::Options::default().calls)]
    pub calls: u64,
    /// Minimum distinct targets at a dispatch site.
    #[arg(long, default_value_t = detect::Options::default().targets)]
    pub targets: usize,
}

#[derive(Args)]
pub(super) struct SliceIt {
    #[command(flatten)]
    pub program: Program,
    /// Replay each slice N times with random bits elsewhere.
    #[arg(long, value_name = "N", default_value_t = 16)]
    pub checks: u64,
    /// List the retained instructions for one slice.
    #[arg(long, value_name = "SLICE", value_parser = slice_names())]
    pub list: Option<String>,
}

fn slice_names() -> PossibleValuesParser {
    PossibleValuesParser::new(Follow::ALL.map(Follow::name))
}

fn assignment(text: &str) -> Result<(String, InputValue), String> {
    let (name, value) = text
        .split_once('=')
        .filter(|(name, value)| !name.trim().is_empty() && !value.is_empty() && *value != "@")
        .ok_or("expected NAME=VALUE or NAME=@FILE")?;
    let value = match value.strip_prefix('@') {
        Some(file) => InputValue::File(file.into()),
        None => InputValue::Number(number(value)?),
    };
    Ok((name.into(), value))
}

fn number(text: &str) -> Result<u64, String> {
    let parsed = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(digits) => u64::from_str_radix(digits, 16),
        None => text.parse(),
    };
    parsed.map_err(|e| format!("expected decimal or 0x hexadecimal, got {text:?} ({e})"))
}
