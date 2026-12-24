# devirt

Replay x86-64 code from a known starting state, follow its inputs and check the
translation against RAX at every step. Start with the captured checkout below.
Its input, executable image and manifest are included in this crate.

[Commands](#commands) · [Rust API](#rust-api) · [Integration](#integration) · [Design](DESIGN.md)

## First run

Build in this directory on x86-64 Linux. You need the adjacent [RAX checkout](../rax/README.md)
at `2fb910cee326b180f34e2a981c46cd85bb6a9bd9`, Rust 1.95 or later, a C++20
compiler, CMake 3.26 or later and Python 3 for the vendored Z3 build.
The [Cargo configuration](.cargo/config.toml) targets x86-64-v3.

```sh
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo build --locked --profile fast
export PATH="$PWD/target/fast:$PATH"

devirt inspect checkout-capture
devirt replay checkout-capture
devirt replay checkout-capture -s credit=0
```

Look at `due` in the output table. The captured order uses 1,200 in credit
and owes 8,165. Setting credit to zero leaves 9,365 due. Each replay starts
from the same image. Overrides are in memory for that run only.

For a small symbolic run in the full workspace, try
`devirt replay factorial -s n=5 -u n --conditions 3`. Expect 24 instructions,
a result of 120 and six branch conditions, with the first three shown.
The expression applies to this path.

## Commands

| What you want to know | Command |
|---|---|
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
defaults. `list` checks each TOML file and its ELF hash independently.
Six of the seven project fixtures refer to other directories in the full
workspace. You can run any verified fixture even if others are unavailable.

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
```

The full suite needs the adjacent fixture directories. The two optional
checks in [DESIGN.md](DESIGN.md#what-the-tests-establish) depend on the
host CPU, ptrace permissions and the installed libraries. The [project
guide](../devirt.md#the-rust-crate) records the measurements and assumptions.
