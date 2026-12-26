//! Parsing only. No manifest or binary is opened until clap accepts the command.

use clap::builder::PossibleValuesParser;
use clap::error::ErrorKind;
use clap::{ArgGroup, Args, CommandFactory, Parser, Subcommand, ValueEnum};
use devirt::capture::{Access, Launch};
use devirt::fixture::{Patch, Place, Region, hex};
use devirt::micro::{Family, Reg};
use devirt::{ReplayOptions, decimal, detect, float, formula, model, slice::Follow};
use std::io::Write;
use std::ops::RangeInclusive;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(super) enum Format {
    /// Text at a terminal, JSON when redirected.
    #[default]
    Auto,
    /// Human-readable report, with control flow for recovered programs.
    Text,
    /// Indented JSON for scripts.
    Json,
    /// A single JSON line, with runtime errors as JSON on stderr.
    Compact,
    /// A self-contained, searchable HTML report.
    Html,
}

/// Devirtualize x86 and AArch64 regions and check the results against RAX.
#[derive(Parser)]
#[command(
    version,
    after_help = "\
Start here
  devirt list
  devirt inspect <FIXTURE>
  devirt run <FIXTURE> -s <NAME=VALUE>
  devirt run <FIXTURE> --flow
  devirt run <FIXTURE> --cfg
  devirt run <FIXTURE> --format html
  devirt run <FIXTURE> --source
  devirt run <IMAGE> --start <ADDRESS> --stop <ADDRESS> --output <NAME=REG>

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

impl Cli {
    pub(super) fn arguments() -> Self {
        let cli = Self::parse();

        if let Command::Run(run) = &cli.command
            && run.program.inputs.manifest.as_os_str() == "-"
            && let Some(input) = &run.region.stdin
            && input.as_os_str() == "-"
        {
            let message = "the image and --stdin cannot both read standard input";

            Self::command()
                .error(ErrorKind::ArgumentConflict, message)
                .exit();
        }

        cli
    }
}

#[derive(Subcommand)]
pub(super) enum Command {
    /// Devirtualize a region and check the recovered program against RAX.
    ///
    /// The terminal shows recovered pseudocode. Use --flow for plain code,
    /// --cfg for a graph, --source for an executable module or --format html
    /// to explore the program offline. Each --case and --check starts from
    /// the seed prepared with --set.
    #[command(visible_alias = "devirtualize")]
    Run(Box<Run>),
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
    /// Run a Linux or macOS program to an address and save its memory as an ELF.
    ///
    /// The report includes the register values needed to resume in a fixture. The
    /// program runs in a sandbox. A macOS program needs a Mac. Its snapshot has
    /// the parts of the system libraries that the program uses until it ends.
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
    #[command(flatten)]
    pub startup: Startup,
    /// Also save this part of the system libraries. Repeat for more parts.
    #[arg(long, value_name = "ADDRESS:BYTES", value_parser = mapping)]
    pub include: Vec<Region>,
    /// Instruction budget across the program and its children.
    #[arg(long, default_value_t = 10_000_000_000)]
    pub limit: u64,
    /// Stop after saving the image.
    #[arg(long)]
    pub no_end: bool,
}

/// What a program gets when it is started.
#[derive(Args)]
pub(super) struct Startup {
    /// Argument for the program. Repeat for more arguments.
    #[arg(long = "arg", value_name = "TEXT", allow_hyphen_values = true)]
    pub arguments: Vec<String>,
    /// Environment variable for the program. Repeat for more variables.
    #[arg(long = "env", value_name = "NAME=VALUE", value_parser = variable)]
    pub variables: Vec<(String, String)>,
    /// Let the program find a file, such as a library, at this absolute path.
    #[arg(long = "file", value_name = "GUEST=HOST", value_parser = supplied_file)]
    pub files: Vec<(String, PathBuf)>,
    /// Give a macOS program full access to this Mac. Only for programs you trust.
    ///
    /// It can then change files, use the network and start other processes, with
    /// your permissions. Without this option it is in a sandbox and can do none
    /// of this.
    #[arg(long, conflicts_with = "files")]
    pub host_access: bool,
}

impl Startup {
    /// Everything that a capture needs to know. A program with access to the
    /// host is announced first.
    pub fn launch(&self, program: &Path, input: Vec<u8>, at: u64, limit: u64) -> Launch {
        if self.host_access {
            let name = program.display();
            // Nobody may be reading. That is no reason to stop.
            let _ = writeln!(
                std::io::stderr(),
                "devirt: warning: {name} runs with access to this Mac and can change its files, \
                 use the network and start processes"
            );
        }

        Launch {
            arguments: self.arguments.clone(),
            variables: self.variables.clone(),
            files: self.files.iter().cloned().collect(),
            access: if self.host_access {
                Access::Host
            } else {
                Access::Closed
            },
            ..Launch::new(input, at, limit)
        }
    }
}

#[derive(Args)]
pub(super) struct Inputs {
    /// TOML manifest path or a short name from `devirt list`.
    #[arg(value_name = "FIXTURE")]
    pub manifest: PathBuf,
    /// Set an input or word, e.g. n=5, credit=0x40, rate=1.25 or order=@FILE. Applied in order.
    #[arg(short, long = "set", value_name = "NAME=VALUE", value_parser = assignment)]
    pub set: Vec<(String, InputValue)>,
}

#[derive(Clone)]
pub(super) enum InputValue {
    Number(u64),
    /// A floating-point number in decimal notation.
    Decimal(String),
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

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(super) enum Selection {
    /// Choose from observed branches and table reads.
    #[default]
    Auto,
    /// Require exhaustive path search at the entry and any recovered loop.
    Complete,
    /// Rejoin bounded alternatives at common instructions.
    Join,
    /// Retain the guards of the seed and additional paths.
    Guarded,
}

#[derive(Clone)]
pub(super) struct Case(pub Vec<(String, InputValue)>);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, ValueEnum)]
pub(super) enum Language {
    /// A Rust module with no dependencies beyond the standard library.
    #[default]
    Rust,
    /// An ES module using BigInt for exact guest arithmetic.
    #[value(alias = "js")]
    Javascript,
}

#[derive(Args)]
#[command(mut_arg("manifest", |argument| argument
    .value_name("TARGET")
    .requires_if("-", "region")
    .help("Fixture ID, TOML path, or an image with --start or --layout. Use - to pipe an image")))]
#[command(mut_arg("set", |argument| argument
    .help("Apply NAME=NUMBER or NAME=@FILE to the seed, in argument order")))]
#[command(mut_arg("limit", |argument| argument.value_parser(clap::value_parser!(u64).range(1..))))]
#[command(group(ArgGroup::new("export")
    .args(["flow", "cfg", "guest_cfg", "trace", "source"])
    .conflicts_with_all(["format", "full"])))]
pub(super) struct Run {
    #[command(flatten)]
    pub program: Program,
    /// Emit only pseudocode. For oversized programs, list observed guest blocks.
    #[arg(long, visible_alias = "pseudocode")]
    pub flow: bool,
    /// Emit the control-flow graph as DOT. Oversized programs use the guest graph.
    #[arg(long)]
    pub cfg: bool,
    /// Emit the guest blocks and edges executed by the seed as Graphviz DOT.
    #[arg(long)]
    pub guest_cfg: bool,
    /// Follow the seed through the pseudocode. Keep the first 4096 steps by
    /// default. Use --trace=N for a different display limit.
    #[arg(
        long,
        num_args = 0..=1,
        default_missing_value = "4096",
        require_equals = true,
        value_name = "N",
        value_parser = positive,
    )]
    pub trace: Option<usize>,
    /// Emit a standalone module to stdout after all checks pass.
    #[arg(long)]
    pub source: bool,
    /// Output language for --source. Defaults to Rust.
    #[arg(long, value_enum, requires = "source")]
    pub language: Option<Language>,
    /// Include the transfer tables, setup and all rows in text reports.
    #[arg(long)]
    pub full: bool,
    /// Cover an additional input. Repeat for more runs.
    #[arg(long = "case", value_name = "NAME=VALUE,...", value_parser = case)]
    pub cases: Vec<Case>,
    /// Verify a held-out input without extending coverage. Repeatable.
    #[arg(long = "check", value_name = "NAME=VALUE,...", value_parser = case)]
    pub checks: Vec<Case>,
    /// Check every one-bit change of WORD from the seed, low bit first.
    /// Runs after --check, even outside declared ranges. Repeat for more words.
    #[arg(long, value_name = "WORD")]
    pub check_bits: Vec<String>,
    /// Declare an inclusive input range for exploration. Guards still apply at runtime.
    #[arg(long = "range", value_name = "WORD=MIN..=MAX", value_parser = range)]
    pub ranges: Vec<(String, RangeInclusive<u64>)>,
    /// Select a recovery strategy.
    #[arg(long, value_enum, default_value_t)]
    pub strategy: Selection,
    /// Maximum paths per block in exhaustive search, or decisions to join.
    #[arg(
        long,
        value_parser = positive,
        default_value_t = devirt::devirtualize::Options::default().limits.paths,
    )]
    pub paths: usize,
    /// Instruction budget per path during exhaustive search.
    #[arg(
        long,
        value_parser = clap::value_parser!(u64).range(1..),
        default_value_t = model::Options::default().path_steps,
    )]
    pub path_limit: u64,
    /// Maximum concurrent workers for additional cases and checks.
    #[arg(
        long,
        value_parser = positive,
        default_value_t = devirt::devirtualize::Options::default().threads,
    )]
    pub threads: usize,
    /// Maximum instructions in a block to merge. Zero disables merging.
    #[arg(long, default_value_t = formula::Options::default().policy.merge)]
    pub merge: usize,
    #[command(flatten)]
    pub region: Direct,
}

/// The instruction set of code that has no header to say it.
#[derive(Clone, Copy, ValueEnum)]
pub(super) enum Architecture {
    #[value(name = "x86-64")]
    X86_64,
    #[value(name = "aarch64", alias = "arm64")]
    Aarch64,
}

/// Which pointers an AArch64 program signs.
#[derive(Clone, Copy, ValueEnum)]
pub(super) enum Signing {
    /// None, so an instruction that signs or checks one does nothing.
    Off,
    /// Return addresses, like an arm64 program on a Mac.
    Arm64,
    /// Return addresses, code and data. Load the arm64e part of a universal file.
    Arm64e,
}

#[derive(Args)]
#[command(group(ArgGroup::new("region").args(["start", "layout"])))]
#[command(group(
    ArgGroup::new("started")
        .args(["arguments", "variables", "files", "host_access"])
        .multiple(true)
        .requires("capture")
))]
#[command(next_help_heading = "Direct image input")]
pub(super) struct Direct {
    /// Start a region at this address in an ELF, PE, arm64 Mach-O or flat image.
    #[arg(long, visible_alias = "entry", value_parser = number, requires_all = ["stop", "output"])]
    pub start: Option<u64>,
    /// Exclusive end address of the region.
    #[arg(long, value_parser = number, requires = "start")]
    pub stop: Option<u64>,
    /// Name an input. Use REG+REG for mirrors or @ADDRESS for memory. For a floating-point
    /// number, use d0, s0 or h0, or f64, f32 or f16 in place of BYTES.
    #[arg(long, value_name = "NAME=LOCATION[:BYTES]", value_parser = place, requires = "start")]
    pub input: Vec<Place>,
    /// Name an output in a register or at @ADDRESS. Use eax or w0 for 4 bytes, rax or x0 for 8.
    #[arg(long, value_name = "NAME=LOCATION[:BYTES]", value_parser = output, requires = "start")]
    pub output: Vec<Place>,
    /// Reuse only the start, stop and input/output declarations of a manifest.
    #[arg(long, value_name = "FIXTURE")]
    pub layout: Option<PathBuf>,
    /// Load headerless machine code at this base address.
    #[arg(long, value_name = "ADDRESS", value_parser = number, requires = "region")]
    pub raw_base: Option<u64>,
    /// Instruction set of the headerless code. Defaults to x86-64.
    #[arg(long, value_enum, requires = "raw_base")]
    pub arch: Option<Architecture>,
    /// Pointers that AArch64 code signs. Defaults to the format of the image.
    #[arg(long, value_enum, requires = "region")]
    pub signing: Option<Signing>,
    /// Set an initial register. Repeat for more registers.
    #[arg(long, value_name = "REG=VALUE", value_parser = register, requires = "region")]
    pub register: Vec<(String, u64)>,
    /// Map zeroed data pages covering the specified byte range.
    #[arg(long, value_name = "ADDRESS:BYTES", value_parser = mapping, requires = "region")]
    pub map: Vec<Region>,
    /// Initialize a mapped little-endian word. Use eax for 4 bytes or rax for 8.
    #[arg(long, value_name = "ADDRESS=NUMBER[:BYTES]", value_parser = data, requires = "region")]
    pub data: Vec<Patch>,
    /// Initial flag register for a direct start of x86 code.
    #[arg(long, value_parser = number, requires = "region")]
    pub rflags: Option<u64>,
    /// Initial N, Z, C and V for a direct start of AArch64 code, in bits 31 to 28.
    #[arg(long, value_parser = number, requires = "region", conflicts_with = "rflags")]
    pub nzcv: Option<u64>,
    /// Start the Linux or macOS program in RAX and capture its state at the region.
    #[arg(
        long,
        requires = "region",
        conflicts_with_all = [
            "register", "map", "data", "rflags", "nzcv", "raw_base", "signing",
        ],
    )]
    pub capture: bool,
    /// Standard input for the captured program. Use - to pipe guest data.
    #[arg(long, value_name = "FILE", requires = "capture")]
    pub stdin: Option<PathBuf>,
    #[command(flatten)]
    pub startup: Startup,
    /// Maximum startup instructions before the region (default 10 billion).
    #[arg(long, requires = "capture", value_parser = clap::value_parser!(u64).range(1..))]
    pub capture_limit: Option<u64>,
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

fn positive(text: &str) -> Result<usize, String> {
    let count = text.parse::<usize>().map_err(|error| error.to_string())?;

    if count == 0 {
        return Err("expected a positive count".into());
    }

    Ok(count)
}

fn case(text: &str) -> Result<Case, String> {
    let changes = text
        .split(',')
        .map(str::trim)
        .map(assignment)
        .collect::<Result<Vec<_>, _>>()?;

    Ok(Case(changes))
}

fn split(text: &str) -> Result<(&str, &str), String> {
    let (name, value) = text
        .split_once('=')
        .filter(|(name, value)| !name.trim().is_empty() && !value.is_empty())
        .ok_or("expected NAME=VALUE")?;

    Ok((name, value))
}

/// An environment variable, whose value can be empty.
fn variable(text: &str) -> Result<(String, String), String> {
    let (name, value) = text
        .split_once('=')
        .filter(|(name, _)| !name.is_empty())
        .ok_or("expected NAME=VALUE")?;

    Ok((name.into(), value.into()))
}

fn supplied_file(text: &str) -> Result<(String, PathBuf), String> {
    let (guest, host) = split(text).map_err(|_| "expected GUEST=HOST")?;

    if !guest.starts_with('/') {
        return Err("the path in the guest has to start with /".into());
    }

    Ok((guest.into(), host.into()))
}

/// The low bytes of a register, which have a name of their own.
struct LowPart {
    reg: Reg,
    bytes: u64,
    /// What they hold if the name is one for floating-point numbers.
    format: Option<float::Format>,
}

/// The part with the name: eax to edi and w0 to w30, or the numbers d0 to d31,
/// s0 to s31 and h0 to h31.
fn low_part(text: &str) -> Option<LowPart> {
    let name = text.to_ascii_lowercase();
    let (kind, suffix) = name.split_at_checked(1)?;
    let (full, bytes, format) = match kind {
        "e" => (format!("r{suffix}"), 4, None),
        "w" => (format!("x{suffix}"), 4, None),
        "d" => (format!("v{suffix}.0"), 8, Some(float::Format::Double)),
        "s" => (format!("v{suffix}.0"), 4, Some(float::Format::Single)),
        "h" => (format!("v{suffix}.0"), 2, Some(float::Format::Half)),
        _ => return None,
    };
    let reg = Reg::from_name(&full)?;
    let is_part = match kind {
        "e" => reg.0 <= Reg::RDI.0,
        _ => reg.family() == Family::Aarch64,
    };

    is_part.then_some(LowPart { reg, bytes, format })
}

fn register_name(text: &str) -> Result<String, String> {
    if let Some(part) = low_part(text) {
        return Ok(part.reg.to_string());
    }

    let text = match text {
        "fp" => "x29",
        "lr" => "x30",
        _ => text,
    };

    if Reg::from_name(text).is_none_or(|reg| reg == Reg::SYSTEM_FLAGS) {
        return Err(format!("unknown register {text:?}"));
    }

    Ok(text.to_owned())
}

fn register(text: &str) -> Result<(String, u64), String> {
    let (name, value) = split(text)?;
    let part = low_part(name);
    let value = number_in(part.as_ref().and_then(|part| part.format), value)?;

    if part.is_some_and(|part| part.bytes < 8 && value >> (8 * part.bytes) != 0) {
        return Err(format!("{value:#x} does not fit {name}"));
    }

    Ok((register_name(name)?, value))
}

fn range(text: &str) -> Result<(String, RangeInclusive<u64>), String> {
    let (name, bounds) = split(text)?;
    let (first, last) = bounds.split_once("..=").ok_or("expected WORD=MIN..=MAX")?;
    let minimum = number(first)?;
    let maximum = number(last)?;

    if minimum > maximum {
        return Err("the minimum must be at most the maximum".into());
    }

    Ok((name.into(), minimum..=maximum))
}

fn mapping(text: &str) -> Result<Region, String> {
    let (address, bytes) = text.split_once(':').ok_or("expected ADDRESS:BYTES")?;
    let start = number(address)?;
    let len = number(bytes)?;

    if len == 0 || start.checked_add(len).is_none() {
        return Err("a mapping must have a positive, non-wrapping length".into());
    }

    Ok(Region {
        start,
        len,
        why: "Declared on the command line".into(),
    })
}

/// How many bytes a place or a value has, and what they hold if the text ends
/// with the name of a floating-point format in place of a number.
struct Width {
    bytes: u64,
    format: Option<float::Format>,
}

/// The text before a width, and the width if there is one.
fn width(text: &str) -> Result<(&str, Option<Width>), String> {
    let Some((value, width)) = text.split_once(':') else {
        return Ok((text, None));
    };
    let format = decimal::format_named(width);
    let bytes = match format {
        Some(format) => u64::from(format.width() / 8),
        None => number(width)?,
    };

    Ok((value, Some(Width { bytes, format })))
}

fn data(text: &str) -> Result<Patch, String> {
    let (address, value) = split(text)?;
    let at = number(address)?;
    let (value, width) = width(value)?;
    let size = width.as_ref().map_or(8, |width| width.bytes);
    let initial = number_in(width.and_then(|width| width.format), value)?;

    if !(1..=8).contains(&size) || at.checked_add(size).is_none() {
        return Err("a data word needs 1 to 8 bytes at a non-wrapping address".into());
    }

    if size < 8 && initial >> (8 * size) != 0 {
        return Err(format!("{value} does not fit in {size} bytes"));
    }

    let bytes = hex(&initial.to_le_bytes()[..size as usize]);

    Ok(Patch {
        at,
        bytes,
        why: "Initial data supplied on the command line".into(),
    })
}

fn place(text: &str) -> Result<Place, String> {
    let (name, location) = split(text)?;
    let (at, width) = width(location)?;

    if width.as_ref().is_some_and(|width| width.bytes == 0) {
        return Err("a place needs at least one byte".into());
    }

    let mut place = Place {
        name: name.into(),
        reg: Vec::new(),
        mem: None,
        size: 8,
        format: None,
        fields: Vec::new(),
    };

    if let Some(address) = at.strip_prefix('@') {
        place.mem = Some(number(address)?);
    } else {
        let parts = at.split('+').filter_map(low_part);

        // The narrowest register decides about the others that mirror it.
        if let Some(part) = parts.min_by_key(|part| part.bytes) {
            let (most, bits) = (part.bytes, 8 * part.bytes);

            if width.as_ref().is_some_and(|width| width.bytes > most) {
                return Err(format!("a {bits}-bit register holds at most {most} bytes"));
            }

            (place.size, place.format) = (part.bytes, part.format);
        }

        if width.as_ref().is_some_and(|width| width.bytes > 8) {
            return Err("a register holds at most 8 bytes".into());
        }

        place.reg = at.split('+').map(register_name).collect::<Result<_, _>>()?;
    }

    if let Some(width) = width {
        (place.size, place.format) = (width.bytes, width.format);
    }

    Ok(place)
}

fn output(text: &str) -> Result<Place, String> {
    let place = place(text)?;

    if place.reg.len() > 1 {
        return Err("only input registers can be mirrored".into());
    }

    Ok(place)
}

fn assignment(text: &str) -> Result<(String, InputValue), String> {
    let (name, value) = text
        .split_once('=')
        .filter(|(name, value)| !name.trim().is_empty() && !value.is_empty() && *value != "@")
        .ok_or("expected NAME=VALUE or NAME=@FILE")?;
    let value = match value.strip_prefix('@') {
        Some(file) => InputValue::File(file.into()),
        // Only the declaration of the input says how many bits this has.
        None if has_fraction(value) => InputValue::Decimal(value.into()),
        None => InputValue::Number(number(value)?),
    };
    Ok((name.into(), value))
}

/// True for a floating-point number, which has a point or an exponent or is
/// infinite. Everything else is an integer.
fn has_fraction(text: &str) -> bool {
    let has_mark = text.contains(['.', 'e', 'E']) || text.ends_with("inf");

    has_mark && text.parse::<f64>().is_ok()
}

/// An integer, or the bits of a floating-point number if there is a format.
fn number_in(format: Option<float::Format>, text: &str) -> Result<u64, String> {
    match format {
        Some(format) if has_fraction(text) => {
            decimal::parse(format, text).ok_or(format!("{text:?} is no number"))
        }
        _ => number(text),
    }
}

fn number(text: &str) -> Result<u64, String> {
    let parsed = match text.strip_prefix("0x").or_else(|| text.strip_prefix("0X")) {
        Some(digits) => u64::from_str_radix(digits, 16),
        None => text.parse(),
    };
    parsed.map_err(|e| format!("expected decimal or 0x hexadecimal, got {text:?} ({e})"))
}
