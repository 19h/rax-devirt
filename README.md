# devirt

**The implementation supplement to [Devirtualization: Start from the answer](https://stack.int.mov/start-from-the-answer/).**
Read the article for the method and use this crate to
[apply it](#from-the-article-to-this-crate).

Recover a reusable program from an x86 or AArch64 region and check its outputs
against RAX. Give `devirt run` an image and a description of the region, or use
an existing manifest. The captured checkout below ships with its input and image.

[The article](#from-the-article-to-this-crate) · [One command](#recover-a-program-in-one-command) · [Control flow](#read-the-control-flow) · [Commands](#commands) · [Rust API](#rust-api) · [Integration](#integration) · [Design](DESIGN.md)

## First run

Build in this directory on x86-64 Linux or on macOS with Apple silicon. You
need a checkout of RAX at `945cbb7e13c961a64ccf4802cde7c7ae8b9431da` where
[Cargo.toml](Cargo.toml) expects it, Rust 1.95 or later, a C++20 compiler,
CMake 3.26 or later and Python 3 for the vendored Z3 build. On Linux the
[Cargo configuration](.cargo/config.toml) targets x86-64-v3.

```sh
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo build --locked --profile fast
export PATH="$PWD/target/fast:$PATH"

devirt run checkout-capture --check credit=0 --format html > report.html
```

Open `report.html` locally. Start with **Pseudocode**. Find the item loop,
then follow the branches that set freight and apply credit. Switch to
**Graph** to see where the paths meet. Choose a checked run under **Trace**
and step through it. The order uses 1,200 in credit and owes 8,165.
Setting credit to zero leaves 9,365 due. The command verified both runs in RAX.

To try a different value, select a checked run in the **Inputs** menu,
edit a field and choose **Evaluate**. The report marks
manual results as predictions and can filter a long result list to changed
words. Both source downloads and the evaluator work offline. New predictions
in the page do not launch RAX.

Select an **output name** to follow its calculation. The trace shows the
operation, its value and each operand. Choose an operand to follow it, even
when it comes from the previous loop iteration. **Back** retraces your
steps. **Result** returns to the output. To investigate a condition, choose
**Inspect a guard** or enter a slot such as `v8` in the current transfer.
Editing an input closes the trace until you evaluate again.

## From the article to this crate

[Start from the answer](https://stack.int.mov/start-from-the-answer/) records one
run of a virtualized function, picks an output and walks back to the instructions
that supplied it. This crate does the same for the same VMProtect programs. The
images in [fixtures](fixtures/) have the SHA-256 that the article prints.

| Section of the article | Try here |
|---|---|
| 7. Fibonacci: a quarter of a million instructions, nine additions | `devirt run fibonacci -s n=10 --flow` prints the loop behind the 253,841 instructions |
| 9. A program with real arithmetic in it | `devirt slice checkout-raw -s order=@fixtures/orders/mixed.bin` shows which of the 403,518 instructions the results need |
| 10. One path is not a program | `devirt explore checkout-raw -s order=@fixtures/orders/mixed.bin` finds an order for the other side of each decision, or reports that none exists within the limits |
| 11. From a packed binary to something you can replay | `devirt replay checkout-capture --words` replays a captured image, and `devirt capture --help` explains how to make one |

The crate is a separate, [cleanroom](DESIGN.md#rules) implementation and not the
scripts of the article, which links to those itself. Both agree on instruction
counts and results. Sizes of slices differ, because each tool divides the work
in its own way. The crate also goes further than the article. It lifts through
RAX's intermediate form, covers AArch64, compares every data access with RAX and
exports what it recovers as a program.

## Recover a program in one command

`run` (alias `devirtualize`) prepares the state, follows all declared inputs,
recovers guarded transfers, and compares **every output word** to a fresh
checked replay. Each row below is an independent command that uses the files in
[fixtures](fixtures/). The one from Linux startup runs a dynamically linked
program, so it needs an x86-64 Linux host with its libraries. The image of the
PE VM input round is not published, so that row does not run from a clone.

| Region | Command | What to expect |
|---|---|---|
| [Packed checkout capture](fixtures/checkout-capture.toml) | `devirt run checkout-capture --check credit=0` | Seven outputs and a joined computation covering the declared field ranges |
| [Fibonacci, VMProtect](fixtures/fibonacci.toml) | `devirt run fibonacci -s n=10 --check n=0 --check n=93` | A reusable loop. The entry marker accesses a byte in the first mapped page, so this setup requires `n < 4096` |
| [Fulfillment, VMProtect](fixtures/checkout-raw.toml) | `devirt run checkout-raw -s order=@fixtures/orders/mixed.bin --check credit=0` | The same seven named words, with the unpacked region's own guards |
| [Fulfillment from Linux startup](fixtures/checkout-capture.toml) | `devirt run fixtures/checkout.protected --layout checkout-capture --capture --stdin fixtures/orders/mixed.txt --check credit=0` | A new in-memory capture of the packed executable, then recovery and verification |
| [PE VM input round](fixtures/engine-round.toml) | `devirt run engine-round -s a4=74060131 -s a5=1628757079 --check a4=74060132 --check a5=1628757080` | All 99 output words of one isolated call, including the 776-byte object. This is a large guarded computation with table lookups |

Use the **same command** with one of these output options.

| Add | Result |
|---|---|
| `--flow` | Just the pseudocode, suitable for reading or piping |
| `--cfg` | The recovered control-flow graph in Graphviz DOT. Pipe it to `dot -Tsvg` for an SVG |
| `--trace` | Follow the seed line by line with actual values. Use `--trace=N` to change the 4,096-step display limit |
| `--guest-cfg` | Graphviz DOT for the actual guest blocks and edges visited by the seed |
| `--format html` | A self-contained report with code, an interactive graph, checked traces and a guest block explorer |
| `--source` | A standalone Rust module. Redirect stdout to a `.rs` file |
| `--source --language js` | A standalone ES module. Redirect stdout to a `.mjs` file |
| `--format compact` | One JSON record with control flow, word schemas, sample values, guards, dependencies, sizes, cases, checks and observed changes |
| `--format text --full` | The code followed by all transfers, guards, machine assumptions and setup |

### Read the control flow

On a terminal, `run` starts with the recovered algorithm. A pipe or file
receives JSON by default. Choose `--flow` to send just the code through a
pipe or `--format text` to keep the code and the verification summary.

- **Branches** show choices that affect the result. A `require` rejects
  inputs outside the recovered paths. A missing table entry or exhausted
  execution budget can also stop evaluation.
- **Loops** use an exclusive upper bound in `first..end`. The notation
  `low..=high` includes both endpoints. A tuple assignment reads every
  expression on the right before updating any name on the left.
- **Values** are fixed-width words with wrapping arithmetic. For example,
  `u61(x)` takes the low 61 bits and `i32(x)` interprets the low 32 bits
  as signed. A return tuple follows the output declaration order.
- **Names and structure** are inferred from the computation. A branch
  can represent a value selection and a loop can summarize repeated
  updates. The original source spelling and instruction layout are unknown.

In HTML, click a block to jump to its lines. **All paths** shows the
recovered graph. Choosing a run highlights the edges it took, including
loop counts. The slider follows the displayed trace in either direction.
The report keeps up to 4,096 steps per run, sharing a 65,536-step limit
across runs. Counts and output checks include the entire execution.

**Guest blocks** follows the guest's execution of the seed. Search for a
block or address, filter to control guard sites and follow predecessors
and successors. Each edge carries its observed count. A missing edge may
run on another input. This graph can include interpreter dispatch, calls
and returns that disappear from the recovered algorithm.

For a computation beyond the [structuring budget](DESIGN.md#known-limits),
the terminal labels a preview **Observed guest control flow**. This applies
to the large isolated PE round above. Here `--flow` lists all observed
blocks, `--cfg` gives the guest graph and `--trace` reports that structured
stepping is unavailable. The checked program and both source exports remain
available.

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

- Load a fixed-address ELF for x86-64 or AArch64, a PE32 for i386, a PE32+ for
  x86-64 or ARM64, or an arm64 or arm64e Mach-O at its preferred base. For flat
  code give `--raw-base ADDRESS`, and `--arch aarch64` if it is not for x86-64.
  The PE loader maps sections and headers. Supply
  any required process state yourself. Windows startup and imports are outside
  this loader's scope.
- Use `-` as the target to pipe image bytes directly to `run` with `--start`
  or `--layout`. Close the input stream after sending the image. This works
  for flat bytes, every image format and Linux ELF startup.
- Use `NAME=REG[:BYTES]`, `NAME=REG+REG[:BYTES]` for copies of one input, or
  `NAME=@ADDRESS[:BYTES]` for memory. The CLI accepts `eax` through `edi` as
  four-byte locations, including `esp` and `ebp`, and also `w0` through `w30`.
  The [floating-point registers](#floating-point-numbers) of AArch64 are `d0`,
  `s0` and `h0`. Other locations default to
  eight **bytes**. In a manifest use the full lane name and size, such as
  `reg = ["rax"]` and `size = 4` for EAX. Copies must agree in the declared
  low bytes after applying `-s`. Large memory places
  split into little-endian words named by byte offset, such as `buffer[8]`.
- `--map ADDRESS:BYTES` adds zeroed data pages. `--data ADDRESS=NUMBER[:BYTES]`
  initializes mapped bytes. Use `--register NAME=VALUE` and `--rflags VALUE`,
  or `--nzcv VALUE` on AArch64, for direct starts. These changes apply in memory
  only.
- `--layout FIXTURE` supplies only the boundaries and input/output declarations
  from a TOML file. The target supplies its own bytes. Use `--capture` to run a
  Linux ELF, or on a Mac a [macOS program](#capturing-a-macos-program), in RAX
  until the entry, optionally with `--stdin FILE`. When the
  executable comes from a file, use `--stdin -` to pipe the guest's data.
  Startup state replaces manual setup, and `--capture-limit` bounds startup
  separately.
- A captured program gets arguments with `--arg TEXT`, environment variables with
  `--env NAME=VALUE`, and files with `--file GUEST=HOST`, each as often as
  needed. `GUEST` is the absolute path at which the program finds the file, for
  example that of a library that comes with it.
- For a repeatable, hash-checked setup, pass the TOML file itself as the target.
  The manifest accepts either `image` or `elf` as its image path. All names,
  locations, initial values and declared ranges come from the supplied setup.

### Reading a 32-bit PE region

The PE headers select the execution mode automatically. For a self-contained
region with an input in EAX and its result in EDX, supply the virtual addresses
of the first instruction and the exclusive stop.

```sh
target/release/devirt run "$IMAGE" --start "$START" --stop "$STOP" \
  --input x=eax --output result=edx -s x=5 --check x=11 --pseudocode
```

For code that needs a stack, map free memory and set ESP, for example
`--map 0x700000:0x10000 --register esp=0x70fff0`. Supply the state the region
expects at entry. The loader leaves uninitialized sections zero-filled and
does not run Windows startup, resolve imports or initialize TLS. The i386
lifter rejects 16-bit addressing. The interpreter checks each translated
instruction on the executed path.

### Reading an AArch64 region

All commands work on AArch64. The image says which processor it is for. The
included [example program](fixtures/aarch64-quote.s) is a static Linux ELF that
prices an order with a small bytecode interpreter. It is stored as
[hexadecimal text](fixtures/aarch64-quote.hex). These commands restore it and
recover the calculation behind the interpreter. The order is 12 items at 1999
cents for a member.

```sh
xxd -r -p fixtures/aarch64-quote.hex > quote
printf '\014\0\0\0\0\0\0\0\317\7\0\0\0\0\0\0\1\0\0\0\0\0\0\0' |
  devirt run quote --start 0x401350 --stop 0x401354 --capture --stdin - \
    --input quantity=@0x4025f0 --input price=@0x4025f8 --input member=@0x402600 \
    --output total=@0x402610 \
    --case quantity=3 --case member=0 --case quantity=3,member=0 \
    --check quantity=40,price=250 --format text
```

The total is 22069. Large orders get five percent off, members three, and
members with a large order eight. The interpreter needs 428 instructions for
this order.

- **Registers** are `x0` to `x30`, `sp`, `tpidr_el0`, `tpidrro_el0`, and `v0.0`
  to `v31.1` for the low and high halves of the SIMD registers. On the command
  line `w0` to `w30` have four bytes, and `fp` and `lr` are other names of `x29`
  and `x30`. `fpcr`, `fpsr` and `dit` can be set for the start but are neither
  inputs nor outputs. The low two words of `z0` to `z31` alias the corresponding
  `v` register. Set `wide_vectors = true` in the manifest's `[environment]`
  table to enable words `.2` and `.3`. Initialize `p0` through `p15` and `ffr`
  with one bit per vector byte. At VL=128, `svcr` holds SM and ZA in bits 0
  and 1. `za0.0` through `za15.1` name the two words of each ZA row.
- **Flags** are set with `--nzcv`, or with `nzcv` in a manifest in place of
  `rflags`. N, Z, C and V are bits 31 to 28. Reports for AArch64 have
  `"architecture": "aarch64"`, `nzcv` and `environment`. Those for x86 are as
  before.
- **Instructions** that translate are those on integers, SIMD, floating point,
  the atomics of ARMv8.1, exclusive loads and stores, AES, SHA-1, SHA-2, SHA-3,
  SM3, SM4, pointer authentication, selected integer SVE and streaming SME
  operations, ordered transfers and tag arithmetic. See the
  [instruction and state limits](DESIGN.md#known-limits).
- **Replay controls** in `[environment]` are optional. `checked_tags = true`
  enables allocation tags and synchronous checking on scalar memory accesses.
  Tags start at zero. `random_replies = [42, 0]` gives RNDR a fixed result and
  makes RNDRRS report failure. Omission makes both fail. Untimed waits wake
  immediately unless `suspend_on_wait = true`, which reports a pending wait.
  Timed waits retire immediately.
- **Exception vectors** are enabled with `exception_vectors = true`. Set
  `mode` in `[registers]` to 0, 5, 9 or 13 for EL0t, EL1h, EL2h or EL3h.
  Initialize the active stack with `sp` and inactive stacks with `sp_el0`
  through `sp_el3`. Map handler code and set `vbar_el1`, `vbar_el2` or
  `vbar_el3` for synchronous calls. Addresses remain flat.
- **Mach-O** files are loaded thin or from a universal file, with the pointers
  that dyld would put into them. Encrypted files, object files, and files of a
  kernel or of the shared cache are refused.
- **Captures** of Linux programs that are linked statically work on every host. A
  program that needs a dynamic loader also needs the libraries for its processor,
  so it needs a Linux host that has them, or gets them with `--file`.

### Reading an arm64e region

Code for arm64e signs its pointers and checks them before it uses them. This
needs no option, because the file says which kind it is. This
[test program](tests/macos/signed.c) reaches the handlers of a small interpreter
through signed pointers. On a Mac, build it and look up two addresses. They
depend on the compiler.

```sh
xcrun clang -O2 -arch arm64e -o signed tests/macos/signed.c
start=0x$(nm signed | awk '$3 == "_interpret" { print $1 }')
stop=0x$(nm signed | awk '$3 == "_landing" { print $1 }')

devirt run signed --start $start --stop $stop --input value=x0 --output result=x0 \
  --map 0x700000:0x10000 --register sp=0x70fff0 --register lr=$stop \
  -s value=5 --check value=6 --format text
```

The result is 10289651378104175114, as `./signed 5` prints. Loading and running
the file this way needs no Mac.

- **Signatures** depend on secret keys, and Apple's way to compute them is not
  public. A file on its own gets fixed keys that the crate documents, and the
  algorithm of the Arm architecture, QARMA5. So the bits of a signed pointer are
  never those of a real Mac. A program that only signs and checks its pointers
  cannot tell. In the recovered program the two cancel.
- **A wrong signature** ends the run, as it ends the program on a current Mac. If
  the input decides whether a signature is right, that becomes a guard.
- **`--signing`** overrides what the file says. `off` leaves all pointers plain,
  `arm64` signs return addresses only, and `arm64e` signs all kinds. Of a
  universal file with both parts, `arm64e` takes the one for arm64e. Without the
  option it is the one for arm64.
- **Imports** are not resolved, because no library is loaded. A region that calls
  one ends with its name, as in `the program needs _getenv, which its file
  imports`. Capture the running program instead.
- **A manifest** keeps these rules in a table `[environment]`, with the keys
  below it in `[environment.keys]`. Without the table, the format of the image
  decides. Reports for AArch64 show them under `environment`.

### Capturing a macOS program

On a Mac, `--capture` starts a program for arm64 or arm64e in RAX, with the dyld
and the libraries of this Mac, and stops it at the start of the region. This is
the way to code that a program unpacks first, and to code that calls into
libraries. Addresses are those that a disassembler shows, because nothing slides.
This [test program](tests/macos/captured.c) decodes a function to 0x500000000 and
calls it.

```sh
xcrun clang -O2 -arch arm64e -o captured tests/macos/captured.c
stop=0x$(nm captured | awk '$3 == "_show" { print $1 }')

devirt run captured --capture --arg unpack --arg 1234567 \
  --start 0x500000000 --stop $stop --input value=x0 --output result=x0 \
  --check value=5 --flow
```

It prints the function that the file does not show.

```text
result = (value ^ concat(u51(value), 0, 13)) + 77

return result
```

Programs of Apple work as well. For example,
`devirt capture /bin/echo --at 0x1000004f0 --arg hello --out echo.elf` stops at
`main` in the one of macOS 27.3.

- **The sandbox** is closed unless you open it. The program sees the libraries of
  this Mac, what `--file` gives it, its standard input, and nothing else. It
  cannot change a file or use the network.
- **`--host-access`** gives a macOS program everything that you can do: it can
  read and change your files, use the network and start other programs, which go
  on after devirt has ended. Use it only for programs that you trust. It prints
  a warning first, and reports have `"access": "host"`. It does not go together
  with `--file`. A program with windows may still not start.
- **Snapshots** from `devirt capture` hold the memory of the program and those
  parts of the libraries that it used until its end. If a replay needs another
  part, it ends with its address. Add that with `--include ADDRESS:BYTES`. With
  `--no-end` the program is not run on after the snapshot, which then has only
  what was used before. The snapshot can be replayed on any host. Copy the
  registers, `nzcv` and `environment` from the report into the manifest.
- **An address can be missed.** Every thread of the program stops at it, but a
  child process does not.
- **Two captures can differ** in small ways, because the clocks are those of this
  Mac. The random numbers of the program are the same each time.

### Floating-point numbers

`d0`, `s0` and `h0` name registers that hold a number of 64, 32 or 16 bits. For
memory, or to be explicit, put `f64`, `f32`, `f16` or `bf16` in place of the
number of bytes, as in `rate=@0x4025f0:f64`. In a manifest the place has
`format = "f64"`, and the register is the lane, `v0.0` for `d0`. The code here
is `fmul d0, d0, d1`, then `fadd d0, d0, d2`, then `fcvtas x0, d0`.

```sh
printf '\000\010\141\036\000\050\142\036\000\000\144\236' |
  devirt run - --raw-base 0x10000 --arch aarch64 --start 0x10000 --stop 0x1000c \
    --input price=d0 --input rate=d1 --input fee=d2 \
    --output total=d0 --output cents=x0 \
    -s price=1999.0 -s rate=1.25 -s fee=0.5 --check price=250.0,fee=-0.75 --format text
```

```text
total = f64_add(f64_mul(price, rate), fee)
cents = f64_to_signed64_away(total, 0)
```

The total is 2499.25 and `cents` is 2499.

- **A value with a point or an exponent** is a decimal number, such as `1999.0`,
  `2e3` or `-1.0`. So is `inf`. An integer is the *bits* of the number, in decimal
  or hexadecimal, as for every other word. So `price=1999` is a tiny number and
  not 1999. Text reports show both, and JSON always has the exact bits.
- **Names of operations** begin with the format. If one does not round to the
  nearest number, with ties to even, the name ends with how it does: `up`,
  `down`, `truncated`, `away` for ties away from zero, or `odd`. After that,
  `flush` says that tiny numbers count as zero, and `default_nan` that a NaN
  loses its bits. An example is `f64_mul_up_flush`.
- **Operands** are those of the instruction. `f64_add_product(a, b, c)` is
  `a + b * c`, rounded once. The second one of a conversion between numbers and
  integers is the power of two that it scales by.
- **The way to round** comes from FPCR. A recovered program has the one that
  FPCR had in the run, which the names show. Set another with
  `--register fpcr=0x400000`.
- **Nothing is simplified** except operations on constants, because the usual
  rules for numbers do not hold here. z3 can take long for products and
  quotients of 64 bits. A search that it does not finish leaves a guarded
  program, not a wrong one.

### Coverage and verification

Each `--case NAME=VALUE,...` and `--check NAME=VALUE,...` starts with a fresh
copy of the seed after all `-s` options. A case can add a missing path.
A **check** never participates in recovery. A mismatch or uncovered check
fails the command before any source or report is emitted. Use
`--range 'WORD=MIN..=MAX'` for known inclusive bounds. Ranges guide search,
and runtime guards still apply outside them.

To see which outputs change when you vary one input, add `--check-bits WORD`.
Each check flips **one bit of the original seed**, starting at the low bit.
Repeat the option for more words. The bit checks run after explicit checks
and include values outside declared ranges. A failure identifies the word
and bit and stops the export.

```sh
devirt run engine-round -s a4=74060131 -s a5=1628757079 --check-bits a4 --check-bits a5
```

For this seed the 32 flips of `a4` changed 30 object words, the 32 flips of
`a5` changed seven, and five appear in both groups. The report's **Single-input
checks** table groups held-out runs that differ from the seed in exactly one
word. JSON calls this list `effects`. It includes ordinary checks too. An
unchanged output could still depend on that word for another input.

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
| How do I create my own Linux or macOS snapshot? | `devirt capture --help` |
| Which solver is linked? | `devirt z3` |

`devirt` shows a quick start. `devirt COMMAND --help` shows the options and
defaults. `list` checks each TOML file and its image hash independently.
Six of the seven fixtures come with their images. The image of `engine-round` is
not published, so `list` reports that fixture as unavailable and exits with 1.
You can run any verified fixture even if others are unavailable.

For a small symbolic run, try
`devirt replay factorial -s n=5 -u n --conditions 3`. Expect 24 instructions,
a result of 120 and six branch conditions, with the first three shown.
The expression applies to this path.

### Select a fixture and set inputs

A short name resolves to `./fixtures/NAME.toml`. Set `DEVIRT_FIXTURES` to
choose another directory. Existing paths take priority. You can always pass
a TOML path directly. The ELF path is relative to that TOML file.

- Use `-s NAME=VALUE` for decimal or hexadecimal integers, including an
  individual word such as `-s 'price[2]=0x100'`. Quote brackets in the shell.
  A [floating-point input](#floating-point-numbers) also takes `-s rate=1.25`.
- Use `-s NAME=@FILE` for a whole input in guest byte order. The size has to
  match exactly. The file path is relative to your working directory.
- Overrides apply left to right. To patch a single field of a saved order,
  try `-s order=@fixtures/orders/mixed.bin -s credit=0`.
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
| `auto` | Human-readable terminal output and indented JSON when piped or redirected |
| `text` | Control flow for `run` and tables of results. Set `NO_COLOR` to disable ANSI styling |
| `html` | One standalone file with searchable tables and collapsible sections. No server, network or build step |
| `json` | The original indented JSON report, including raw output places |
| `compact` | One JSON line, useful for subprocesses and logs |

The human views summarize each run. JSON carries the full machine report.
For `run`, `setup` records locations, initial registers, flags, mappings and
byte patches before input overrides. The `inputs` and `outputs` arrays give
the actual seed values. The vectors in `cases` and `checks` follow that same
order. `startup` includes the original executable and stdin hashes for a
fresh capture. Consider the contents of a report before sharing it.

For a structured `run`, `flow.kind` is `structured`. `flow.code` and
`flow.graph.nodes` describe the same program. Node zero is the entry.
Each ordinary node has a one-based `line` and a line count. Edges carry
a zero-based `target` and an `outcome` of true, false or null. Use
`flow.counts[run][node.decision]` for the pair of false and true counts
at a test. Runs are ordered by seed, cases, then checks. For an observed
graph, `flow.kind` is `observed` and `flow.graph.blocks` gives the seed's
actual blocks, visits and outgoing edges. A null destination is the stop.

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
Set `Options::check_bits` to a list of input word names for one-bit checks.
Call `recovery.effects()` to inspect observed changes in declaration order.
`listing()` exposes transfers, `size()` gives counts, and `coverage()`
gives the transition guarantee. To implement a backend, iterate `blocks()`
and `tables()`. Each route's `code` is in dependency order. A slot in the
listing indexes that route's code. Select the first route whose guards
hold, then assign its results in parallel. `EvalError` distinguishes malformed
inputs, uncovered paths, missing table entries and exhausted budgets.
`Fixture::from_bytes` and `Fixture::from_flat` accept in-memory images.
`Fixture::from_flat_in` also takes the instruction set of flat code.
To start a program, [`Capture::from_bytes`](src/capture.rs) accepts the
guest executable name, ELF or Mach-O bytes, guest stdin, entry address and
startup instruction limit. It returns the registers and memory at the entry.
`Capture::launch_bytes` takes a `Launch` with arguments, variables, files and
the access to the host as well. `Manifest::environment` has the keys and rules
of an AArch64 program, and `image.environment()` those of a capture.

### Control flow in Rust

`recovery.checked_flow()?` returns `Some(checked)` when the structured
program agrees with every verified run. A mismatch is an error. Use
`recovery.traced_flow(seed_steps, other_steps)?` to request trace prefixes.
The [flow API](src/devirtualize/flow.rs) exposes `checked.flow.pseudocode()`,
`checked.flow.graph().dot()` and `checked.flow.execute(&inputs)`. If you
only have a `Program`, `program.control_flow()` builds the same representation
without running checks. Both constructors return `None` if the program
cannot be structured.

To record a guest graph in the verification replay, call
[`guest::recover`](src/devirtualize/flow/guest.rs) with `Capture::Always`
or `Capture::WhenLarge`. The result pairs a `Recovery` with an optional
graph. `guest::observe(&fixture, limit)` collects the graph on its own.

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
| JavaScript | `inputs`, `outputs`, `coverage`, `limit`, `assumptions`. Call `evaluate(array)`, `evaluateNamed(object)` or `trace(array)`. Use BigInt or exact decimal or hex strings for large inputs. Results are BigInt values. Rejected runs throw `RangeError` |

### Following a value in JavaScript

The ES module exports the same [trace](src/devirtualize/source/trace.js)
that powers the HTML report. `trace(input)` runs the recovered computation
under its normal guards and instruction limit. Its `values` are the final
output words and its `length` counts transfers. Indices in the API start at
zero. The page numbers transfers from one.

| Method | Result |
|---|---|
| `output(index)` | The operation that supplied this output |
| `at(turn, slot)` | An operation, its arguments, exact value and operand references. Follow a reference with `at(ref.turn, ref.slot)` |
| `transfer(turn)` | Block, selected path, slot count, result slots and guard slots with their expected values |

Each `turn` is one visit to a recovered block. A loop can visit a block
many times. A parameter's source points into the preceding transfer.
An input or a constant has no source. A conditional selection exposes
both alternatives, including the unused value. Intermediate values come
from the recovered evaluator. The independent replays check final outputs.

### Linking the recovery library

Put these entries in the **downstream workspace root**. Cargo reads dependency
patches from the root. Replace `/path/to/devirt` with your checkout of this
repository and `/path/to/rax` with the RAX checkout that it builds against.

```toml
[dependencies]
devirt = { path = "/path/to/devirt" }

[patch.crates-io]
vm-memory = { path = "/path/to/rax/vendor/vm-memory" }
```

Use the same [target configuration](.cargo/config.toml) in the client
workspace. For other languages the compact CLI protocol requires only a
subprocess and a JSON parser. Prefer explicit manifest paths in automation.

## Inspect an engine round

The [decode example](examples/decode.rs) uses the [engine fixture](fixtures/engine-round.toml),
whose image is not published. Each command writes one JSON report. Call indices start at zero. A name such as
`g450` refers to the low 32 bits of RAX on return from primitive call 450.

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

## Verification

```sh
cargo fmt --check
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo clippy --locked --all-targets -- -D warnings
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked --example decode
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --locked --lib -- devirtualize::tests::export --include-ignored
```

Tests that load the `engine-round` fixture fail without its image, which is not
published. The last command also tests the ES module with Node.js. On a Mac,
`cargo test --locked --test macos -- --ignored` builds small arm64 and arm64e
programs with Xcode's compiler and captures them. Some of them run with
`--host-access`. The optional native and capture checks in
[DESIGN.md](DESIGN.md#what-the-tests-establish) depend on the host CPU,
ptrace permissions and the installed libraries.
