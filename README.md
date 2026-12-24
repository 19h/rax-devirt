# devirt

Recover a reusable program from an x86-64 region and check its outputs against
RAX. Give `devirt run` an image and a description of the region, or use an
existing manifest. The captured checkout below ships with its input and image.

[One command](#recover-a-program-in-one-command) · [Commands](#commands) · [Rust API](#rust-api) · [Integration](#integration) · [Design](DESIGN.md)

## First run

Build in this directory on x86-64 Linux. You need the adjacent [RAX checkout](../rax/README.md)
at `2fb910cee326b180f34e2a981c46cd85bb6a9bd9`, Rust 1.95 or later, a C++20
compiler, CMake 3.26 or later and Python 3 for the vendored Z3 build.
The [Cargo configuration](.cargo/config.toml) targets x86-64-v3.

```sh
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo build --locked --profile fast
export PATH="$PWD/target/fast:$PATH"

devirt run checkout-capture --check credit=0 --format html > report.html
```

Open `report.html` locally. Look at `due` in the output table. The captured
order uses 1,200 in credit and owes 8,165. Setting credit to zero leaves
9,365 due. The command verified both runs in RAX. Select a checked run in
the Inputs menu, edit a field and choose **Evaluate**. The report marks
manual results as predictions and can filter a long result list to changed
words. Both source downloads and the evaluator work offline. New predictions
in the page do not launch RAX.

## Recover a program in one command

`run` (alias `devirtualize`) prepares the state, follows all declared inputs,
recovers guarded transfers, and compares **every output word** to a fresh
checked replay. Each row below is an independent command. The first uses the
included capture. The others need the corresponding adjacent files.

| Region | Command | What to expect |
|---|---|---|
| [Packed checkout capture](fixtures/checkout-capture.toml) | `devirt run checkout-capture --check credit=0` | Seven outputs and a joined computation covering the declared field ranges |
| [Fibonacci, VMProtect](fixtures/fibonacci.toml) | `devirt run fibonacci -s n=10 --check n=0 --check n=93` | A reusable loop. The entry marker accesses a byte in the first mapped page, so this setup requires `n < 4096` |
| [Fulfillment, VMProtect](fixtures/checkout-raw.toml) | `devirt run checkout-raw -s order=@../fulfillment/orders/mixed.bin --check credit=0` | The same seven named words, with the unpacked region's own guards |
| [Fulfillment from Linux startup](fixtures/checkout-capture.toml) | `devirt run ../fulfillment/checkout.protected --layout checkout-capture --capture --stdin ../fulfillment/mixed.txt --check credit=0` | A new in-memory capture of the packed executable, then recovery and verification |
| [PE VM input round](fixtures/engine-round.toml) | `devirt run engine-round -s a4=74060131 -s a5=1628757079 --check a4=74060132 --check a5=1628757080` | All 99 output words of one isolated call, including the 776-byte object. This is a large guarded computation with table lookups |

Use the **same command** with one of these output options.

| Add | Result |
|---|---|
| `--format html` | A self-contained, interactive report. Redirect stdout to an HTML file |
| `--source` | A standalone Rust module. Redirect stdout to a `.rs` file |
| `--source --language js` | A standalone ES module. Redirect stdout to a `.mjs` file |
| `--format compact` | One JSON record with word schemas, sample values, guards, dependencies, sizes, cases and checks |
| `--format text --full` | The complete tables in the terminal. The default text view limits large tables |

### Point the tool at another image

The target is a **region**, from the first instruction to an exclusive stop.
Specify the input and output locations the caller observes. For example, for
a function taking two register inputs and returning a word in `rax`, use
addresses from your image and provide the stack and data it expects.

```sh
devirt run "$image" --start "$entry" --stop "$stop" \
  --input left=rdi --input right=rsi --output result=rax \
  --map 0x700000:0x10000 --register rsp=0x70fff8 \
  -s left=5 -s right=8 --check left=11,right=4 --format text
```

- Load a fixed-address x86-64 ELF, PE32+ at its preferred base, or flat code
  with `--raw-base ADDRESS`. The PE loader maps sections and headers. Supply
  any required process state yourself. Windows startup and imports are outside
  this loader's scope.
- Use `-` as the target to pipe image bytes directly to `run` with `--start`
  or `--layout`. Close the input stream after sending the image. This works
  for flat bytes, ELF, PE32+ and Linux ELF startup.
- Use `NAME=REG[:BYTES]`, `NAME=REG+REG[:BYTES]` for copies of one input, or
  `NAME=@ADDRESS[:BYTES]` for memory. Widths default to eight **bytes**. Copies
  must agree in the declared low bytes after applying `-s`. Large memory places
  split into little-endian words named by byte offset, such as `buffer[8]`.
- `--map ADDRESS:BYTES` adds zeroed data pages. `--data ADDRESS=NUMBER[:BYTES]`
  initializes mapped bytes. Use `--register NAME=VALUE` and `--rflags VALUE`
  for direct starts. These changes apply in memory only.
- `--layout FIXTURE` supplies only the boundaries and input/output declarations
  from a TOML file. The target supplies its own bytes. Use `--capture` to run a
  Linux ELF in RAX until the entry, optionally with `--stdin FILE`. When the
  executable comes from a file, use `--stdin -` to pipe the guest's data.
  Startup state replaces manual setup, and `--capture-limit` bounds startup
  separately.
- For a repeatable, hash-checked setup, pass the TOML file itself as the target.
  The manifest accepts either `image` or `elf` as its image path. All names,
  locations, initial values and declared ranges come from the supplied setup.

### Coverage and verification

Each `--case NAME=VALUE,...` and `--check NAME=VALUE,...` starts with a fresh
copy of the seed after all `-s` options. A case can add a missing path.
A **check** never participates in recovery. A mismatch or uncovered check
fails the command before any source or report is emitted. Use
`--range 'WORD=MIN..=MAX'` for known inclusive bounds. Ranges guide search,
and runtime guards still apply outside them.

| `coverage` | Meaning under the supplied initial state and reported machine assumptions |
|---|---|
| `all_words` | Transitions cover all word assignments of the declared widths |
| `declared_ranges` | Transitions cover the stated ranges. Some other inputs may work too |
| `guarded` | Only inputs satisfying the recovered guards get a result |

Coverage describes transitions. A loop can still exceed its instruction
budget. `--strategy auto` selects from the observed computation. If the
decision budget runs out during a join, it keeps completed paths and checks
guards that exclude unfinished ones. The report explains when this happened.
Use `complete` to require exhaustive transitions, `join` to require that
the join search finish within budget, or `guarded` to keep the specified
paths. Even a finished join can have guards.

For a missed check, keep it held out. Supply known bounds with `--range`,
raise the search budget with `--paths`, or supply a separate `--case` on
the missing path. `--path-limit`, `--limit`, `--merge` and `--threads`
control the other budgets.
See [the contracts](DESIGN.md#contracts) for assumptions and
[known limits](DESIGN.md#known-limits) for unsupported cases.

The report separates executed instructions in each replay from static
operations, lookups, table bytes and guards. Dependencies are syntactic.
They name the inputs to a value or decision and can include terms that
cancel. A local `v` number refers to a slot in one transfer. Large exports
store the computation as a compact sequence of word operations.

## Commands

| What you want to know | Command |
|---|---|
| How do I recover and check a reusable program? | `devirt run --help` |
| Which manifests and binaries are available? | `devirt list [DIRECTORY]` |
| Which inputs, fields and initial values will this run use? | `devirt inspect checkout-capture -s credit=0` |
| What did the guest return? | `devirt replay checkout-capture --words` |
| Which instructions supplied the results? | `devirt slice checkout-capture` |
| Which decisions depend on the input? | `devirt explore checkout-capture --path-only` |
| Does the path formula agree with other runs? | `devirt formula checkout-capture --checks 4` |
| What happens across iterations of a loop? | `devirt recover factorial -s n=5` |
| Which functions act as primitives or dispatchers? | `devirt detect factorial` |
| How do I create my own Linux snapshot? | `devirt capture --help` |
| Which solver is linked? | `devirt z3` |

`devirt` shows a quick start. `devirt COMMAND --help` shows the options and
defaults. `list` checks each TOML file and its image hash independently.
Six of the seven project fixtures refer to other directories in the full
workspace. You can run any verified fixture even if others are unavailable.

For a small symbolic run in the full workspace, try
`devirt replay factorial -s n=5 -u n --conditions 3`. Expect 24 instructions,
a result of 120 and six branch conditions, with the first three shown.
The expression applies to this path.

### Select a fixture and set inputs

A short name resolves to `./fixtures/NAME.toml`. Set `DEVIRT_FIXTURES` to
choose another directory. Existing paths take priority. You can always pass
a TOML path directly. The ELF path is relative to that TOML file.

- Use `-s NAME=VALUE` for decimal or hexadecimal integers, including an
  individual word such as `-s 'price[2]=0x100'`. Quote brackets in the shell.
- Use `-s NAME=@FILE` for a whole input in guest byte order. The size has to
  match exactly. The file path is relative to your working directory.
- Overrides apply left to right. To patch a single field of a saved order,
  try `-s order=@../fulfillment/orders/mixed.bin -s credit=0`.
- On replay, `-u order` marks the entire input symbolic. The current numbers
  still select the path. Use `--conditions N` to see the first N conditions.
- Field ranges guide the search in `explore`. Concrete runs check widths
  and allow values outside those ranges. The stop address is exclusive.

### Reports and pipelines

```sh
devirt slice checkout-capture --format html > slices.html
devirt replay checkout-capture --words --format compact | jq '.words.due'
devirt replay factorial -s n=5 --format text > result.txt
```

| Format | Behavior |
|---|---|
| `auto` | Readable tables on a terminal and indented JSON when piped or redirected |
| `text` | Tables with named output words. Set `NO_COLOR` to disable ANSI styling |
| `html` | One standalone file with searchable tables and collapsible sections. No server, network or build step |
| `json` | The original indented JSON report, including raw output places |
| `compact` | One JSON line, useful for subprocesses and logs |

The human views summarize each run. JSON carries the full machine report.
For `run`, `setup` records locations, initial registers, flags, mappings and
byte patches before input overrides. The `inputs` and `outputs` arrays give
the actual seed values. The vectors in `cases` and `checks` follow that same
order. `startup` includes the original executable and stdin hashes for a
fresh capture. Consider the contents of a report before sharing it.

Replay preserves the existing `outputs` encoding. An eight-byte place is a
little-endian unsigned integer. Other sizes are hexadecimal bytes in memory
order. Add `--words` to include a `words` object with named unsigned integers.
Choose a parser that preserves 64-bit integers. Inspect reports can contain
actual input values, and capture reports can include guest output.

Exit status is **0** for success, **2** for argument errors and **1** for
runtime errors. Invalid entries in `list` and contradictions in `formula`
also return **1**, with the report on stdout. A check outside an assumption
is counted separately. Unproved assumptions stay open, even when every
sample matches. Argument errors use clap's diagnostic on stderr. Runtime
errors go to stderr as text, or as `{"error":"…"}` in compact mode.

## Rust API

Use [`devirtualize`](src/devirtualize.rs) for recovery. A successful
`Recovery` includes the strategy, its reason, the seed observation and
the results for cases and checks in their original order. Its `Program`
owns the code, tables, schemas and guards. You can drop the fixture and
evaluate it repeatedly without executing the guest.

```rust
use devirt::devirtualize::{Options, Program};
use devirt::{Fixture, devirtualize};
use std::error::Error;
use std::path::Path;

fn recover(path: &Path) -> Result<Program, Box<dyn Error>> {
    let fixture = Fixture::load(path)?;
    let recovery = devirtualize(&fixture, &Options::default())?;
    let values = recovery.program.evaluate(&recovery.sample.inputs)?;

    assert_eq!(values, recovery.sample.outputs);

    Ok(recovery.program)
}
```

`program.inputs()` and `program.outputs()` define positional order.
`evaluate_named(&[(&str, u64)])` accepts all inputs once in any order.
`listing()` exposes transfers, `size()` gives counts, and `coverage()`
gives the transition guarantee. To implement a backend, iterate `blocks()`
and `tables()`. Each route's `code` is in dependency order. A slot in the
listing indexes that route's code. Select the first route whose guards
hold, then assign its results in parallel. `EvalError` distinguishes malformed
inputs, uncovered paths, missing table entries and exhausted budgets.
`Fixture::from_bytes` and `Fixture::from_flat` accept in-memory images.
For Linux startup, [`Capture::from_bytes`](src/capture.rs) accepts the
guest executable name, ELF bytes, guest stdin, entry address and startup
instruction limit. It returns the registers and memory at the entry.

### Checked replay

Load a fixture once and pass it by reference to [`replay`](src/replay.rs).
The report owns its data. It contains raw bytes per output place, integers
per named word, path formulas, counts and timings. Failures are typed, so
a caller can distinguish `ReplayError::Limit` from an execution mismatch.

```rust
use devirt::{Fixture, ReplayOptions, replay};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut fixture = Fixture::load(Path::new("fixtures/checkout-capture.toml"))?;
    fixture.set_word("credit", 0)?;
    let report = replay(&fixture, &ReplayOptions::default())?;
    println!("Amount due: {}", report.words["due"]);
    Ok(())
}
```

Run the [complete two-run client](examples/replay.rs) with
`cargo run --locked --example replay -- fixtures/checkout-capture.toml`.
For bulk input, use `fixture.input_words()` to get the ordering and
`fixture.try_set_values(&values)` to check count and widths before mutation.
For per-instruction work use [`Lockstep`](src/lockstep.rs).
See [DESIGN.md](DESIGN.md) for lower-level extension points and limits.

## Integration

To embed just the recovered computation, call `program.rust_source()` or
`program.javascript_source()`, or use the corresponding CLI export. Neither
module needs the guest, RAX, Z3 or the crate at runtime.

| Export | Interface |
|---|---|
| Rust | `INPUTS`, `OUTPUTS`, `INPUT_RANGES`, `COVERAGE`, `INSTRUCTION_LIMIT`, `ASSUMPTIONS`. Call `evaluate(&[u64])` or `evaluate_named(&[(&str, u64)])`. A rejected run returns `None` |
| JavaScript | `inputs`, `outputs`, `coverage`, `limit`, `assumptions`. Call `evaluate(array)` or `evaluateNamed(object)`. Use BigInt or exact decimal or hex strings for large inputs. Results are BigInt values. Rejected runs throw `RangeError` |

### Linking the recovery library

For a project next to `devirt/` and `rax/`, put these entries in the
**downstream workspace root**. Cargo reads dependency patches from the root.
Adjust the paths to suit your layout.

```toml
[dependencies]
devirt = { path = "../devirt" }

[patch.crates-io]
linux-loader = { git = "https://github.com/19h/linux-loader", rev = "f745b555942c4e840a784bca61e6f3976d101960" }
vm-memory = { path = "../rax/vendor/vm-memory" }
```

Use the same [target configuration](.cargo/config.toml) in the client
workspace. For other languages the compact CLI protocol requires only a
subprocess and a JSON parser. Prefer explicit manifest paths in automation.

## Inspect an engine round

The [decode example](examples/decode.rs) uses the [engine fixture](fixtures/engine-round.toml)
in the full workspace. Each command writes one JSON report. Call indices
start at zero. A name such as `g450` refers to the low 32 bits of RAX
on return from primitive call 450.

```sh
cargo build --locked --profile fast --example decode
target/fast/examples/decode live --checks 0
target/fast/examples/decode masks
target/fast/examples/decode routing
target/fast/examples/decode live --checks 8
```

| Report | What to inspect |
|---|---|
| `live --checks 0` | `returns` groups gathers by caller PC. Search `uses[].sources` for one name to find the branch and address expressions. `outputs` shows the expressions that reach the fixture results. |
| `masks` | For each pair of blocks, inspect `validation` for equality or `carry` for addition. The recorded failures are call indices. The fresh failures count isolated operand pairs. |
| `routing` | `tests` gives the inferred pivot and branch for each comparison. `trials` compares the predicted and observed first change of caller PC. A trial ends at that change or just after the last reference equality. |
| `live --checks N` with positive N | `checks.models` identifies input sites and table cells. Each reader uses the stated block and operand side with zero on the opposite side. Compare `wrong`, `stores`, `new_sites` and the per-run `same_*` fields. |

For example, to see just the writes that assemble the inputs, use
`target/fast/examples/decode live --checks 8 | jq '.checks.models[] | select(.stores | length > 1)'`.
The first nine runs include the reference and eight calibration pairs.
The next eight check the frozen formulas. A model predicts
`((input + add) mod 2^32) XOR xor`. Store masks predict
`(input AND input_mask) XOR xor`. Each store version combines all partial
writes to that cell between two primitive calls.

These are measurements in one isolated guest. The selected readers
provide a consistent way to interpret the bytes. Other offsets may work.
See the [findings](../findings.md#f66) for the observation boundaries and
the distinction between the selector path and the full dispatch table.

## Verification

```sh
cargo fmt --check
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo clippy --locked --all-targets -- -D warnings
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked --example decode
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked --lib -- devirtualize::tests::export --include-ignored
```

The full suite needs the adjacent fixture directories. The last command also
tests the ES module with Node.js. The optional native and capture checks in
[DESIGN.md](DESIGN.md#what-the-tests-establish) depend on the host CPU,
ptrace permissions and the installed libraries. The [project
guide](../devirt.md#the-rust-crate) records the measurements and assumptions.
