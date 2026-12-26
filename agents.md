# Working on devirt

These instructions apply throughout the `devirt` crate, including examples,
tests, documentation, manifests, and the offline report assets.

1. **Use dedicated editing tools for every file change. Never edit through
   the shell.** This includes formatting fixes and this guide itself.
2. **If the code you just wrote reads like code golf, stop and refactor it
   before continuing.** Do this while the intent is fresh, before adding the
   next feature, branch, or test. Review readability even when rustfmt passes.
3. **Preserve behavior and evidence.** Keep unrelated work intact. Make it
   easy to see what the code validates, what it changes, what can fail, and
   what it returns.

## Editing files

Use the dedicated `apply_patch` tool or an editor's file operations to create,
modify, rename, move, or delete files. Invoke the tool directly. This rule
also covers untracked files, temporary helpers, generated source, lockfiles,
documentation, and changes made by delegated agents.

- Use the shell for inspection and verification. Examples include `rg`,
  `git status --short`, `git diff`, `cargo fmt --check`, and the locked build,
  lint, and test commands below. Normal build artifacts under `target/` are
  expected. Keep commands from rewriting project files.
- Never write files with redirection, heredocs, `tee`, in-place substitutions,
  shell-launched scripts, or a patch command run in a terminal. Do not use
  shell file operations or Git restore/reset commands to implement edits.
  This includes one-line fixes, search-and-replace across files, and cleanup.
- Do not run rewriting tools such as bare `cargo fmt`, in-place `rustfmt`,
  `cargo fix`, `cargo clippy --fix`, `cargo add`, or `cargo update`. Inspect
  diagnostics, make the correction with the editor, and rerun the check.
- If a patch misses its context, reread the current file and apply a smaller
  patch. If no editor can make a required change, explain the specific block
  and continue any independent checks. The shell is never a fallback editor.

## Before changing code

- Read [README.md](README.md) for user-visible behavior and the relevant
  [design contracts](DESIGN.md#contracts). Inspect the owning module, its
  callers, and tests for both success and failure. Check the working tree,
  including untracked files. Preserve changes that were there when you began.
- In the full workspace, follow the [parent guide](../agents.md). Start with
  [the crate's project record](../devirt.md#the-rust-crate). Before extending
  an experiment, read the latest [progress](../progress.md) and relevant
  [findings](../findings.md). The crate is its own Git repository.
- Preserve the [cleanroom boundary](DESIGN.md#rules). Use the Rust crate, RAX
  sources, and project documentation. Keep the old Python implementations,
  `experiment/src/`, and `blog/companion/` closed. Documented answers belong
  in tests. Put program-specific setup in fixture manifests.
- Identify the observable behavior that must survive the change. For a bug,
  reproduce it and add a focused regression case. For a readability pass,
  keep evaluation order, side effects, error priority, and public output
  unchanged. Avoid unrelated formatting churn.

## Make the code readable before moving on

Read each changed function from its signature through its last expression.
If you have to mentally expand a chain, decode several single-letter names,
or trace nested calls to discover when state changes, revise the function
now. Apply the same standard to tests, macros, and short-lived experiments.

### Line breaks, whitespace, and indentation

- Write one statement per line. Give each nonempty function, loop, and
  control-flow block a multiline body. Keep a simple expression arm of a
  `match` on one line when its meaning is obvious.
- Use one blank line at a change of purpose. Typical boundaries are input
  validation, preparation, execution, verification, and result construction.
  Keep declarations beside their first use. Group related assignments and
  assertions. Blank lines between every statement obscure those groups.
- Use four spaces per Rust indentation level. Indent a continuation one level
  and align its closing delimiter with the opening statement. Use spaces
  around binary operators and after commas. Avoid tabs, columns made with
  padding, trailing spaces, and repeated empty lines. End files with a newline.
- Aim for rustfmt's 100-column Rust layout. Split a dense expression even if
  it fits. When rustfmt would collapse it again, extract a meaningful local
  or helper. Keep short, obvious operations together. Do not add
  `#[rustfmt::skip]` to preserve a layout.

### Arguments, calls, and chains

- Keep a short call such as `replay(fixture, options)?` together. When a
  signature or call wraps, put one parameter or argument per line, add a
  trailing comma, and put the closing parenthesis on its own line. Keep the
  return type with the closing parenthesis of a wrapped signature.
- Give a complex argument a name before the call. If two adjacent arguments
  have the same type, choose names that make their order clear. Use named
  fields when the existing API offers an options struct. Keep multi-field
  initializers vertical so reviewers can compare the fields.
- For a long method chain, put the receiver on the first line. Indent one
  level and line up each subsequent `.method(...)` on its own line. Keep
  `?` with the operation that can fail. A short field access or conversion
  can stay with its receiver.
- Use chains for one clear transformation. Break at a change of purpose.
  Prefer a named intermediate, a loop, or a helper when closures contain
  nested branches, perform mutations, or hide which operation failed.
  Preserve short-circuiting, borrow lifetimes, and when resources are dropped.

### Return values and control flow

- **Give the result its own line, with one blank line before it whenever
  other statements precede it in the block.** This applies to a bare Rust
  tail expression, `Ok(...)`, `Some(...)`, a final `match`, and explicit
  `return` statements. Keep a multiline result together as one expression.
- Use an idiomatic tail expression for the normal result. Omit its semicolon.
  Use explicit `return` for early exits. If a guard contains only a return,
  put it on its own indented line directly inside the guard. Leave a blank
  line after the guard before resuming the main path. Avoid empty lines
  immediately inside braces.
- Prefer a guard clause to several nested success branches. Name complicated
  predicates for the condition they test. Keep distinct failure cases visible.
  Use `?` to propagate ordinary errors and preserve the original error context.

### A worked example

Consider an integration test that reads one named output. The expression
`replay(f, o)?.words.get(k).copied().ok_or_else(|| format!("missing {k}").into())`
combines execution, lookup, and error construction. Give the report a name
and let the lookup read from top to bottom. Keep the error message unchanged.
The caller also shows where to place a multiline argument, an early return,
and a final result.

```rust
use devirt::{Fixture, ReplayOptions, replay};
use std::error::Error;
use std::path::Path;

fn replay_word(
    fixture: &Fixture,
    options: &ReplayOptions,
    word_name: &str,
) -> Result<u64, Box<dyn Error>> {
    let report = replay(fixture, options)?;

    report
        .words
        .get(word_name)
        .copied()
        .ok_or_else(|| format!("missing {word_name}").into())
}

fn check_due(fixture: &Fixture, expected: u64) -> Result<(), Box<dyn Error>> {
    let actual = replay_word(
        fixture,
        &ReplayOptions {
            limit: 1_000_000,
            ..ReplayOptions::default()
        },
        "due",
    )?;

    if actual != expected {
        let message = format!("expected {expected} due, found {actual}");

        return Err(message.into());
    }

    Ok(())
}

#[test]
fn captured_checkout_reports_the_expected_total() -> Result<(), Box<dyn Error>> {
    let path = Path::new("fixtures/checkout-capture.toml");
    let fixture = Fixture::load(path)?;

    check_due(&fixture, 8_165)
}
```

### Names, helpers, and comments

- Name values by role and unit. `stop_pc`, `width_bits`, and `byte_count`
  distinguish quantities that can share a type. Keep conventional register
  names and local indices where their meanings are immediate.
- Extract a helper around a coherent operation or invariant. Use the narrowest
  visibility its callers need. Avoid passing a large bundle of unrelated
  mutable references just to shorten a function.
- Explain the reason for ordering, an unusual width, a mask, or a boundary.
  Use `//!` for module purpose and `///` for public contracts, including
  failure modes. Remove comments that merely repeat the next line.
- In tests, separate setup, the operation, and assertions with blank lines.
  Include enough context to identify the failing input and first difference.
  Keep report JavaScript and CSS readable in source and follow their local
  indentation. Review rendered output when presentation changes.

## Repository map and invariants

Start with [the library entry points](src/lib.rs) and the
[module map](DESIGN.md#modules-from-the-bottom-up). Keep each responsibility
in its existing layer.

- **Fixtures.** [Fixture](src/fixture.rs) resolves image paths relative to
  the [manifest](fixtures/) and verifies ELF hashes. Validate counts and
  widths before mutation. Apply overrides in order.
- **Checked replay.** [Lockstep](src/lockstep.rs) compares registers, flags,
  and ordered memory accesses at every step. [Replay](src/replay.rs) stops
  before the stop address. Complete memory comparison and the term audit
  before returning an owned report. On failure return a typed error.
- **Instruction semantics.** Keep widths, signedness, faults, and undefined
  values explicit from [lifting](src/lift.rs) through [execution](src/machine.rs).
  Preserve [`Micro::check`](src/micro.rs). Reject unsupported semantics with
  a useful error.
- **Terms and proofs.** Keep [concrete evaluation](src/word.rs) and the
  [solver encoding](src/smt.rs) independently testable. Exercise named
  [rewrites](src/rules.rs) at their supported widths. Recheck solver models
  with [`Graph::eval`](src/term.rs). An assumption is proved when the solver
  finds its negation unsatisfiable. Timeouts and `Unknown` leave it open.
- **Analysis.** Preserve path conditions, bounds, and assumptions in
  [slices](src/slice.rs), [exploration](src/explore.rs), [formulas](src/formula.rs),
  and [models](src/model.rs). Distinguish a contradiction from an input
  outside an assumption.
- **CLI.** Keep [parsing](src/cli/args.rs) and [fixture lookup](src/cli/catalog.rs)
  separate. Validate arguments before expensive work. [Commands](src/cli/commands.rs)
  call the library. Share [tables](src/cli/view.rs) between text and offline
  HTML. Escape guest data at the [rendering boundary](src/cli/render.rs).

Preserve the [CLI contract](README.md#reports-and-pipelines). Reports go to
stdout and diagnostics to stderr. Automatic output is text on a terminal and
JSON through a pipe. Keep raw output encoding, optional named words, and
64-bit integer precision. Exit codes are 0 for success, 1 for runtime failure,
and 2 for argument errors. Invalid catalog entries and formula contradictions
still produce a report and exit 1. Treat a closed output pipe gracefully.

## Build and verification

Run commands from this directory. Check [Cargo.toml](Cargo.toml),
[the target configuration](.cargo/config.toml), and the [build notes](DESIGN.md#building)
before changing dependencies. The tested host is x86-64 Linux with the
x86-64-v3 baseline, Rust 1.95 or newer (edition 2024), C++20, CMake 3.26 or
newer, and Python 3 for the vendored Z3 build.

- Verify `git -C ../rax4 rev-parse HEAD` against the revision in [DESIGN.md](DESIGN.md).
  Keep RAX's default features disabled, its direct interpreter as the execution
  reference, and the JIT out of the build. Retain the root dependency patches,
  the single vendored Z3 backend, and the tracked lockfile.
- Keep the `unsafe_code` and `unused_must_use` lints in force. Do not silence a
  warning, weaken a comparison, or adjust an expected result to hide a failure.
- Start with the narrowest test that observes the behavior, then run broader
  checks as appropriate. For documentation alone, check links, commands,
  formatting, and examples. Inspect new files directly since plain `git diff`
  omits untracked files.

| Change | Focused checks |
| --- | --- |
| Public API, arguments, formats, or errors | `--test interface` and [the replay client](examples/replay.rs) |
| Execution, fixtures, or lifting | `--test replay`, `--test pairs`, and affected library tests |
| Rewrites or solver encoding | `--lib rules::tests` and affected term and solver tests |
| Path analysis, slicing, or loops | `--test checkout`, `--test engine`, or `--test recover` as applicable |
| Decode example | `--example decode` explicitly, including its parser tests |

Use the relevant selector after `cargo test --locked`. The usual Rust checks
are listed below. Apply every formatting correction with the editing tool.

```sh
cargo fmt --check
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo clippy --locked --all-targets -- -D warnings
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked --example decode
```

For a quick end-to-end check, the [captured checkout](fixtures/checkout-capture.toml)
includes its image and input. The [example client](examples/replay.rs) should
print `due=8165` and then `due=9365`, each after 411,827 instructions.

```sh
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS \
    cargo run --locked --profile fast --example replay -- fixtures/checkout-capture.toml
```

The other six fixtures need neighboring project files. The ignored native
comparison needs a compatible CPU and ptrace. The fresh capture comparison
depends on the packed program and host libraries. Consult
[what the tests establish](DESIGN.md#what-the-tests-establish) and report
missing prerequisites or skipped checks explicitly.

## Evidence and handoff

- For experimental results, identify the binary and hash, input, start and
  exclusive stop, observed output, stubs, overrides, and relevant limits.
  Distinguish native execution, packed execution, and isolated RAX replay.
  Count executed instructions, retained instructions, and arithmetic operations
  separately. Preserve the baseline and keep raw traces and dumps out of Git.
- State whether a result was observed, fitted, checked on independent inputs,
  or proved under specified assumptions. Keep fitting samples separate from
  held-out checks. Record counterexamples and unresolved assumptions.
- Update the README for interface changes and DESIGN.md for contract or limit
  changes. In the full workspace, append meaningful work, including documentation
  changes, to the dated progress log. Give new findings stable IDs and update
  the project guide when a supported result changes.
- Reread the final diff and all new files. Confirm that each paragraph of
  code has a purpose, calls can be scanned in order, and return values stand
  apart. Run `git diff --check` and check working-tree status. Summarize the
  changes, checks actually run, and remaining limitations.
