# devirt: design

A cleanroom reimplementation of this project's analysis in one Rust crate. RAX
executes, decodes and lifts. z3 proves. Nothing here needs Python, iced-x86 or
IDA at run time. Results and limits are in the [guide](../devirt.md#the-rust-crate),
the sequence of work in the [log](../progress.md).

Pinned: RAX commit `1999684dc1b2b586182e299fc46a5f9a8d252c01` in `../rax4`, used
in place and not modified, with the features `guest-x86_64`, `guest-arm` and
`user-linux` and without the default ones. Crate `z3` `=0.25.0` with only the feature `vendored`,
which is Z3 5.4.1, linked statically (`devirt z3` prints the version).

## Rules

- **Cleanroom.** The old `*.py`, `experiment/src/` and `blog/companion` stay
  closed. The design comes from RAX's sources and the project's documents.
  Documented answers appear only in tests. What belongs to one program (start,
  stop, inputs, stubs) is in its file under `fixtures/`, never in the code.
- **File edits.** Files are changed with editing tools, not by shell commands:
  no `sed -i`, no `cargo add`, no `cargo fmt` (only `cargo fmt --check`).
- **Refuse rather than guess.** An operation, hint, width or prefix that is not
  known is an error. So is a solver without an answer: *Unknown* is never taken
  for a proof.

## Modules, from the bottom up

| Module | What it does |
|---|---|
| `word` | Operations on words of 1 to 64 bits, as functions on numbers. Evaluation and constant folding use them. The z3 encoding is written a second time in `smt` and tested against them. |
| `micro` | `Micro`, one instruction as a list of `Uop` and a `Flow`. Says everything that SMIR leaves to its reader: the push of CALL, the target of RET, partial registers, undefined results (`Undef`), faults (`Require`), values that must stay fixed (`Pin`), outside values (`External`). `Micro::check` enforces single assignment, widths and definition before use. |
| `lift` | From SMIR to `Micro`. Refuses what RAX is known to get wrong, including mistakes that its lifter and interpreter share (`Head::shared_mistake`). |
| [`lift::aarch64`](src/lift/aarch64.rs) | The same for AArch64. [Lanes](src/lift/aarch64/simd.rs) of SIMD registers are computed one by one, and instructions that RAX does not lift are [decoded here](src/lift/aarch64/direct.rs). |
| `term` | `Graph`, a graph of terms in which equal terms are one node. Children have smaller ids than parents, so every pass over it is a loop. Keeps the bits of each term that are the same for all inputs. |
| `rules` | Rewrite rules, applied when a term is built. Each has a name, and a test reads the names back from the source and demands proofs for every one of them. |
| `smt` | Questions to z3 in QF_BV, one context for each. A model is evaluated with `Graph::eval` before it counts. |
| `mem` | Pages with a number and possibly a term for every byte. |
| `cpu`, `exec` | The registers as numbers. RAX's direct interpreters for [x86](src/exec/x86.rs) and [AArch64](src/exec/aarch64.rs), one instruction at a time, with their memory accesses. |
| `machine` | Executes a `Micro` on numbers and terms at once and records what the path depends on. |
| `lockstep` | Runs a machine beside RAX. After every instruction all registers, flags and accesses must be the same. |
| `fixture` | A prepared machine state from a declaration and a hash-checked image. Fixed-address ELF for x86-64 and AArch64, [PE](src/fixture/pe.rs) for i386, x86-64 and ARM64, arm64 [Mach-O](src/fixture/macho.rs) and headerless regions share setup and validation. |
| [`replay`](src/replay.rs) | Checked replay of a prepared fixture with owned results and typed errors. |
| [`cli`](src/cli/mod.rs) | Argument parsing, fixture lookup, reports and terminal or HTML output for the binary. |
| `segment` | The effect of a stretch of a program from a state in which some places are variables. |
| `loops`, `model`, `summary` | Finds the loop of a trace, describes the program by paths from the start and from the head of the loop, and finds closed forms. |
| `explore` | One run with all inputs as variables, the other side of each of its decisions, and rules that hold on both sides of one. |
| `general` | Makes a question easier for z3 by replacing products and compared sums with variables. |
| `slice` | Walks a recording backwards, bit by bit, and tests what it kept by running it again. |
| `divide` | Recognises a multiplication by a reciprocal as a division, with an integer proof. |
| `formula` | One run with all inputs as variables, table loads kept as lookups and short branches merged, and what it assumes. Tests the result against RAX on other inputs and asks z3 about each assumption. |
| [`devirtualize`](src/devirtualize.rs) | Chooses a strategy, joins checked paths, lowers live values and checks the resulting program against fresh replays. The owned [program](src/devirtualize/program.rs) supplies evaluation, inspection and [standalone exports](src/devirtualize/source.rs). |
| [`devirtualize::flow`](src/devirtualize/flow.rs) | Reconstructs and executes structured statements, builds a graph and links basic blocks to lines and branch counts. |
| [`devirtualize::flow::guest`](src/devirtualize/flow/guest.rs) | Records the seed's guest control flow during checked replay. |
| `detect` | Finds the primitives and dispatchers of an engine from such a run, by how its calls behave. |
| `show` | Terms as text. |
| `capture` | Runs a whole Linux program in RAX up to an address and writes its memory and registers as a fixture. |

## Contracts

**Interfaces.** The [quick start](README.md) and [two-run example](examples/replay.rs)
use the same `replay` entry point as the CLI. A successful report includes the
final memory comparison and term audit. A limit hit returns a typed error
with the current and stop addresses. No partial result is returned.
`Fixture::set_word` follows the manifest's word names and widths.
`Fixture::try_set_values` checks the entire vector before applying its values.

**Adding a command.** The library owns execution. [Arguments](src/cli/args.rs)
and [fixture lookup](src/cli/catalog.rs) are separate from the [report
builders](src/cli/commands.rs). Add the command's tables in
[`view`](src/cli/view.rs) once for both human formats. Keep guest text and
HTML separate at the [rendering boundary](src/cli/render.rs). Use JSON for
the complete machine report. The CLI keeps its original output-place encoding.
The Rust API exposes the actual bytes and the named integers separately.

**Instruction set.** The [PE loader](src/fixture/pe.rs) accepts matching i386
and PE32 headers or matching AMD64 or ARM64 and PE32+ headers. [Image](src/mem.rs)
owns the instruction set, so clones and checked replays retain it. An ELF file
names its processor, a Mach-O file has to be for arm64, and flat images
default to long mode. [Execution](src/exec.rs) uses RAX compatibility mode
for i386, and [translation](src/lift.rs) selects the matching SMIR decoder.
The same byte can be an increment in i386 and a REX prefix in long mode.
The machine retains 64-bit lanes in both modes. In i386, memory-indirect
near transfers read four bytes and calls push a four-byte return address.
The [CLI tests](tests/workflow.rs) check all of them with synthetic images.

**Families.** i386 and x86-64 are one [family](src/micro.rs) with the same
registers and flags, AArch64 is the other. Every register lane has one number in
all of the crate, and those of AArch64 follow after those of x86. A `Cpu` knows
its family. Only the lanes and flags of that family are compared, reported and
taken from a manifest, which has `rflags` for x86 and `nzcv` for AArch64. The
wrong one of the two is an error, as is a register of the other family. Reports
name the family of AArch64 only, so those for x86 did not change.

**AArch64.** The modelled processor is an ARMv8.2 core with the dot products. It
has neither pointer authentication nor branch target identification, so their
hints do nothing. [Execution](src/exec/aarch64.rs) drives RAX's core with a
memory of its own around RAX's, which records every access. These points are
settled in the [translation](src/lift/aarch64.rs):

- N, Z, C and V are four flags of their own. C after a subtraction says that
  there was *no* borrow, the opposite of CF, so it is not the same flag.
- A write of a W register clears the upper half, and one of a B, H, S or D
  register clears all of the SIMD register above it. Register 31 is zero or the
  stack pointer, depending on the operand.
- A division by zero gives zero and never faults.
- BL and BLR write X30 and nothing else. RAX lifts RET as any other indirect
  branch, so a return is recognised by its encoding.
- A load or store whose address starts from SP needs a multiple of 16 in it
  (`Fault::StackAlignment`). Atomic and ordered accesses have to be aligned to
  their size (`Fault::Misaligned`), as before ARMv8.4. A branch to an address
  that is no multiple of four is `Fault::PcAlignment`.
- There is one thread. Barriers do nothing, an ordered access is a plain one,
  and an atomic operation is a load and a store. CAS always stores: the old value
  if the comparison fails.
- RAX moves SIMD registers byte by byte, and those of a pair in turns. The
  executor joins the bytes to accesses of up to eight in ascending order, which
  is the form that translations have. A gap or a byte that appears twice is an
  error. Accesses of general registers are compared as they are.

**Machine.** Every number equals RAX's, or the run ends with an error. Nothing
is promised for a run that is continued after a difference. Every term has that
number as its value under `values()`. For every other assignment of the
variables that satisfies all `constraints()`, and for which no term fails, the
program comes to the end of the run in the state that the terms give. It
executes the same instructions on the way, unless branches were merged. Then it
may skip a block that this run went through, or go through one that this run
skipped, and the number of instructions differs.

**Conditions.** A condition is recorded in the smallest form that is equivalent
on the path so far. In virtualized code nearly every condition is a function of
one bit, because the address of the next handler is computed from one of two
constants. `Graph::deciding_bit` finds that bit. The bit is recorded, and every
term that the condition fixes becomes a number at the end of the instruction.

**Lookups and merged branches.** By default the machine follows the one path
of its run. A `Policy` widens that in two ways. A load whose address depends on
a variable stays a load from the initial image if `Graph::bounds` puts every
address it can have in mapped pages and the run has stored to none of those
bytes. A conditional branch forward over at most `merge` instructions that each
just go on to the next, without a value from outside, is merged. If the run
executes the block, its stores are noted so that they can be taken back. If it
skips the block, the machine executes it alone, with no executor to compare
against. Then every register, flag and stored byte that differs becomes
`skipped ? before : after`. A block that adds a condition or faults makes the
branch a condition after all, and what it stored is taken back, so a table that
it wrote to is as good as before. A branch over another branch is a condition.

A merged branch is right only if both ways go on to the instruction after the
block. So the branch is a condition if the run can end in the block. The machine
must know the end for that: `Lockstep::run` and `run_and_watch` take it as an
address, and `run_with`, where a closure decides, merges nothing. The branch is
also a condition as soon as the block stores to a page that can be executed,
whether the bytes were translated or not. That gives up merges where a program
keeps data in such a page. Code bytes that a merged branch has made depend on a
variable stop the run.

A run that its limit has cut may be continued to another end. If the run was
there before it was cut, every input that satisfies the constraints was there as
often, and the terms give the state of the next time. If a branch over that end
was merged before the cut, it depends on the input how often. Then the end is
refused, also when the caller asks again. A closure could have ended the run in
any block, so it cannot end a run that merged a branch before it was cut.

**Formulas.** For every input that satisfies all assumptions of a `Formula` the
program comes to the same end, and the outputs hold. A formula can also depend
on variables that are no inputs: what the architecture leaves undefined, and
what comes from outside. `Formula::others` names them, and the statement is then
only about runs in which they have the values that they had in the formula's own
run. An assumption counts as proved only if z3 answers that its negation has no
solution. All others are tested: `Formula::check` runs RAX on other inputs and
compares every output word and every assumption. Each input gets a result. If the
program faults, goes on for too long or does what cannot be translated or
followed, that is the result, with the reason. So it is if an output is undefined
there: the result has RAX's number and names the variable. If the run failed, the
variables behind the registers and flags of the instruction where it did are
named as well, because one of them can be the reason. Only a difference between
RAX and the translation is an error of the whole call. An input that violates no
assumption and still ends differently contradicts the formula
(`Check::contradicts`), and the command lists it by itself.

A run is given up after ten times the instructions of the formula's own run, at
least 100,000. A loop that decides about something undefined in every round is
slow, because every decision is one more condition. So a run is also given up
once it has more than 10,000 conditions. Neither happens before an input that
satisfies all assumptions must be at the end.

**Detection.** A primitive is a leaf that computes through tables or merged
branches: no call of it makes a call or adds a condition, and at least one keeps
a load as a lookup or merges a branch. Other arithmetic makes no difference. A
leaf that would be one but for its conditions is listed separately. Leaves that
only calculate or only decide are in neither list, and what the caller has
decided before is no condition of the leaf. A dispatcher is one indirect call
that reaches at least eight functions. Calls are matched by the place of the
return address on the stack: a return ends the call whose address it takes from
there, or from higher up if the function moved it. A call whose return address
is off the stack when the next call is made does not come back, as with
`call $+5; pop`. If the address was stored to its place again before that, it is
on the stack. Being left there in memory is not enough. A call that does not come
back counts for nothing except that the calls and the conditions that it made
keep its function from being a primitive. A function that calls
others while its return address is elsewhere, or that goes on with a stack at a
higher address, is not followed. AArch64 has the return address in a register. A
call is known there by that address and by the stack pointer. A `ret` to the
address ends it, and it does not come back if the stack pointer is above its own
at the next call, or if it only goes to the next instruction. Nothing in the
module names an address or an instruction of a particular engine.

**Undefined values.** What the architecture leaves undefined becomes a fresh
variable, made when it is first used, with RAX's choice as its value. A result
or a path that depends on one is an error in `model`.

**Rewrite rules.** A rule is an identity for every value of its variables at every
width it accepts. It may drop a load that would have failed, and never adds one.
One request to build a term makes a limited number of new nodes (`FIELD_NODES`).
Without the limit, chains of rotations grew exponentially.

**Model.** `recover` cuts the program at the head of its loop. The numbers that
are the same in every round form the frame. The other places become variables.
A path that ends at the head must leave the frame as it was, otherwise the place
it changed becomes a variable and everything starts again. z3 is asked for
values that no known path covers. They are run, and give another path, until
there are none. So the paths describe every run, not only the ones made.

**Recovery.** [`devirtualize`](src/devirtualize.rs) receives a prepared fixture
and options. It validates widths, initial register copies, search ranges and
additional input vectors. Selection in automatic mode uses the symbolic
decisions, periodicity, input ranges and table reads of the seed. For a path
that still has guards, small table address ranges can make exhaustive search
worth trying. The product of address spans estimates the cost. Large tables
stay symbolic. This estimate proves no coverage. The search can keep a
checked path if exploration exceeds its budget or encounters an unsupported
alternative. An execution disagreement or invalid term audit is fatal.
An explicit strategy bypasses automatic selection. Only a case may extend
the program. Checks are held out. Every requested output word must agree with
a new concrete replay, including when a complete model was found.

**Verification.** The [checker](src/devirtualize/checks.rs) verifies the
seed first, then cases, explicit checks and single-bit checks. Parallel
replay preserves this order for both observations and failures. Bit checks
toggle one bit of one seed word at a time, low bit first, regardless of
search ranges. `Recovery::effects` groups only held-out checks with exactly
one changed input word. Each group reports the union of observed output
changes. These measurements do not simplify expressions or discharge guards.

**Joined paths.** The [schedule](src/devirtualize/join/schedule.rs) uses a
reference order of decisions and recent instruction and data addresses to
choose where to attempt a join. The [reference search](src/devirtualize/join/schedule/reference.rs)
tries declared upper bounds and a populated input. If a word tested on
entry and again later has no upper bound, the search can double that word
while doing so adds decisions and the trace reaches the stop. The schedule
reserves part of the budget for remaining sites so a detour through a loop
cannot consume all the work. The order influences cost and coverage only.

Re-execution locates the common suffix before the decision. At a shared
instruction boundary the [frame](src/devirtualize/join/frame.rs) preserves
every symbolic place and every difference in registers, flags and memory.
Selections use the incoming path predicates. Each alternative witness is
evaluated in the graph and drives a checked execution. At each split a
reachable input must take a recovered edge. Otherwise the program rejects
it. A reported joined step is based on the longest predecessor at each join,
so it can exceed the instruction count of the seed.

For a [multiway decision](src/devirtualize/join/branches.rs) the search
requests a witness outside the union of the recovered edges. The first
two outcomes cost one decision together, then each additional outcome
costs one more. A failed witness search leaves a guard. Automatic mode
can also exclude an edge where the guest stops or reaches an unsupported
instruction. Strict joined recovery reports the underlying error.

If the decision budget runs out after an exit, automatic mode keeps the
finished transfers. Each queued state contributes a guard rejecting its
entire incoming path predicate. An accepted input must therefore follow
recovered edges to a finished exit. If these guards exclude the seed, its
original checked path is a separate alternative. Explicit joined recovery
returns a budget error instead. Neither mode consults the held-out checks
to choose a trace, add an alternative or discard a guard.

**Coverage.** A transfer selects all its next values in parallel. Entry is
block zero. A missing destination means return. `all_words` covers the input
widths under the recorded initial state and machine assumptions. A joined
program can claim `declared_ranges` only if z3 finds the negation of each
guard unsatisfiable within the ranges. A simplified guard must also be
equivalent without range assumptions. A timeout leaves the original test in
place. `guarded` programs check for a covered path at runtime. Loops consume
the recorded instruction cost per transition and can still fail to terminate
within that budget. Exhaustive transition search does not prove termination.

**A private cell.** [Scoped recovery](src/model/window.rs) can replace one
exact address with a checked interval on a uniform writable data page. Only
a direct 64-bit input qualifies. The page must be separate from memory
inputs and outputs. The original address constraints survive the lockstep
audit. A second count of every overlapping access must match the deferred
accesses, and the widest access must fit at every permitted address. No
other access may touch the page, including any access from a loop head.
All page words are potential state at the head and must be dead there.
The interval is a runtime guard. Ordinary `model::recover` never opts in.

**Reconstructed control flow.** The [builder](src/devirtualize/flow/build.rs)
imports each transfer into a shared value graph. An input slot is local to
its block. Ordered tests preserve first-match dispatch, table reads retain
their evaluation order and parallel assignments preserve the incoming
frame. The [loop pass](src/devirtualize/flow/build/loops.rs) removes invariant
parameters only with a unique entry and unchanged back edges. A counted
loop needs an invariant bound, a unit step, an initial value and evidence
that the comparison has the required signedness and cannot wrap. Other
loops keep explicit tests. [Facts](src/devirtualize/flow/facts.rs) used
to simplify code follow from dominating predicates. Declared search ranges
alone never license deleting a guard.

A join can replace decisions with nested value selections. The
[assignment pass](src/devirtualize/flow/assignments.rs) groups writes by
condition and names shared expressions. It processes sequential bindings
iteratively, reserving the nesting limit for their bodies. [Selections
inside calculations and guards](src/devirtualize/flow/assignments/choices.rs)
become branches followed by their common consumer. A selection copies an
already zero-extended word, so reads of the same alternatives can share a
test even when their widths differ. Explicit truncations stay in place.
Adjacent [equality tests](src/devirtualize/flow/intervals.rs) can form
one unsigned interval only for the same word and with no gap.

A sequence of equality tests can
select successive partial results. The [repetition pass](src/devirtualize/flow/repeat.rs)
infers one joint update and its indexed input columns. It substitutes
the proposed initial state and expands the update for **every** row.
Each original expression must match in the shared graph. Failure leaves
the selections in place. Input names affect presentation only.

The [printer](src/devirtualize/flow/print.rs) and [graph](src/devirtualize/flow/graph.rs)
consume the same statements. The [evaluator](src/devirtualize/flow/execute.rs)
executes these statements separately from transfer selection. It keeps
the original budget charges and records both outcomes of each test.
The [cursor](src/devirtualize/flow/trace.rs) must find the expected node
and traverse the selected edge at every step. Only the displayed prefix
is bounded. A checked flow compares every returned word with the RAX-checked
observations for the seed, cases and checks. This tests the reconstruction
on those inputs. It does not prove a unique source program or imply that
each printed branch corresponds to a machine branch.

**Observed guest control flow.** The [recorder](src/devirtualize/flow/guest/record.rs)
observes checked instructions during the seed replay. A site is keyed by
its PC and actual instruction bytes. A successor comes from the next
observed site or the exclusive stop. After replay the recorder splits
blocks at every jump target and join, including late back edges. It
combines only consecutive instructions with an unambiguous successor and
predecessor. Identical conditional destinations convey no direction.
Additional runs never contribute edges. A failed comparison or final
audit discards the graph. The offline viewer keeps this evidence separate
from the structured graph and its run selector.

**Portable evaluation.** A [lowering pass](src/devirtualize/lower.rs)
walks the live graph in topological order. Only initial table bytes in the
union of bounded lookup regions are copied. Positions and operation widths
are independent of names. The listing reports direct data dependencies
separately from guard dependencies. Small Rust transfers use direct
expressions. Large transfers and the JavaScript module use a dictionary
of word operations with encoded operand positions. No guest instruction
decoder, solver or executable is required at evaluation time. The offline
report tests the exported evaluator on the seed in a worker before enabling
interactive predictions.

**Tracing values.** The [ES module](src/devirtualize/source/runtime.js)
records the selected path and incoming frame of each transfer on request.
The [trace](src/devirtualize/source/trace.js) caches a bounded window of
frames and can repeat a prefix to recover an older frame. It indexes one
selected transfer at a time, retaining its slot values separately from
evaluation scratch space. The same decoder supplies operand indices for
both operations and the trace. Parameter links use the previous transfer's
result slots in parallel assignment order. A slot number is local to its
transfer. The [inspector](src/cli/inspector.js) invalidates pending requests
on input edits and checks the selected output before displaying its sources.

**Trails.** A trail holds the decisions of one run and a formula for each output.
The formulas hold for every input for which all decisions fall the same way.
`turn` looks for an input that agrees with all earlier decisions and differs in
one. It tries a few near the old one and then asks z3. The program is run with it
in RAX and has to leave the path exactly at the instruction that decides. The
decisions do not show that, because one instruction can make several, and how
many depends on how they fall. So the conditions of the new run are evaluated on
the old input, and the first one that does not hold has to be at that
instruction.

*Never* means that no input within the limits of the fixture agrees with the
earlier decisions and differs in this one, or no input at all if the limits are
not used. If a decision depends on an input that is itself outside them, the
question makes no sense and is refused. A run that faults, does not end, needs
something that is not translated or depends on an undefined value or on RDTSC has
no formulas. It is reported for its side, with the input and the reason. If RAX
and the translation differ, there is no report at all. Without an answer from z3
the outcome is *Unknown*. What CPUID returned is assumed to stay as it was. Every
trail has a list of these values of its own, because the question that is put to
CPUID can be another one on each.

**Rules.** Two trails that part at one decision and agree in all others give one
rule for both sides, for all inputs that satisfy the other decisions.

**Slices.** An instruction is kept if it writes a bit that something kept reads.
There are four answers to what a result depends on: the formulas alone, with the
conditions of the path, with every value on the way, or with everything. The
conditions are the reduced ones, so the many steps that only compute the address
of the next handler drop out. The last two answers also say where constants come
from. An instruction that the run has written itself is one of them, so they
follow its bytes back to the stores. A check runs the kept instructions again
with random bits everywhere else. It is evidence and no proof: a missing bit
passes if the random one is right by chance, or if it changes nothing for this
input. `devirt slice` makes 16 checks by default. With mistakes planted in short
random programs, they found every missing bit that 300 checks find, and 99.7
percent of the missing instructions.

**Captures.** The guest runs in RAX's Linux mode with a time stamp counter that
counts instructions and a fixed seed, so a capture can be repeated byte for byte
with the same libraries. That does not hold for a program that asks for the time
of day or for the processor time it has used, or that sets a timeout, because
those are the host's. The first debug register of the emulated processor stops
every thread of the program at the address, and the SIGTRAP that follows is taken back
before the guest sees it. A thread has arrived when its last system call has
returned, it has no signal to take, and the page can be executed. A guest that
sleeps is waited for, a minute in all. Pages that it never touched are read from
their file and not through the guest, and one that cannot be read is an error.

RAX's AArch64 processor does not put its instructions on the clock, so the
capture does that after each turn of a thread. The counter of such a guest
stands still during a turn. A turn that cannot be counted, of a forked child or
of a thread that ends or calls execve in it, is charged as the longest that a
turn can be. The number of instructions is then an upper bound. A host without
Linux has no libraries for a guest, so a program has to be linked statically
there.

The [capture API](src/capture.rs) hashes and starts the same owned ELF
bytes whether they come from a file or from memory. The guest sees a
root-relative executable name derived from the last path component. With
a piped target that name is `/-`. Programs that inspect their own name
can behave differently if the name changes. The single-command CLI accepts
one standard input stream, for either the image or guest input.

**Rounds.** A term `m` over the state counts the rounds left if the body is
taken exactly when `m` is not 0, and `m` is less by one after it. Both are
proved for every state, so by induction the loop ends after `m` rounds.

**Integer proofs.** Within the default limits z3 proves the reciprocal of 1,000
for dividends below 2^16 and gives up from 2^18 on.
`divide` proves such a multiplication equal to a division for every 64-bit input
with a bound on exact integers. The argument is in the module's documentation. It
is a different kind of proof from the others and only changes what is printed.

**z3.** `Limits` bounds work, time, memory and size of a query. The memory limit
is the solver's own `max_memory`, at which it gives up in good order. z3 checks
it only while it solves, so a query of more than `Limits::terms` terms is not put
at all, and nothing else is done with it before. `smt::size` is an upper bound of
the terms that the encoder makes: up to 7 for most operations and 258 for a
64-bit bit scan, more if a load can fail, and four for each entry of a table that
is written down. The global `memory_max_size` is only a backstop: when z3 runs
into that one, the z3 crate panics, every later query of the process fails and it
may crash.

z3 counts the memory of all queries of the process together. So a query waits
until all that go on hold no more than 2,000,000 terms with it, and queries are
served in the order in which they come. The terms need up to 800 bytes each,
1.5 GiB of the 6 GiB. While z3 solves, one of its tables can double between two
looks at the limit, so it can hold twice the 2 GiB that a query may have. The
most that was measured is 4.2 GiB. A query that ran out of memory while others
went on is put again when it is alone. The queries of other threads can therefore
delay an answer but not change it, except through the limit in seconds. Threads
that have put a query before keep about 17 MiB of z3's count each until they end.

z3 uses an incremental solver from the second call of a query on. After it has
run out of memory, that solver is damaged and calls impossible questions
possible. By default z3 lets another solver answer the call that failed and then
goes back to the damaged one (`solver2_unknown`). The crate turns this off, so
the call fails and the query is *Unknown*.

A question is made general first (`general`). The time for that can grow with the
square of its size, so it looks at 50,000,000 nodes at most, and the sums that
are left then keep their form. This is no limit in seconds, because the form of a
question must not depend on the machine.

## Known limits

- One loop cut. A trace must repeat its body or a pattern of paths. If the
  seed skips it, `run` can use a bounded prefix from an alternate witness.
  The original `recover` command still needs the loop in the seed. Nested
  loops can be unrolled within budgets.
- The caller supplies the region, initial state and observations. Direct PE
  loading uses the preferred image base and maps headers and sections.
  Windows loader work, imports, relocation and system calls are outside its
  contract. A raw image has only its supplied base and bytes.
- Joined exploration and merged short branches are bounded. Symbolic table
  computations can remain large and guarded. An uncovered input has no
  predicted result even if the seed and every check passed.
- [Structuring](src/devirtualize/flow/build.rs) currently supports an entry
  and at most one loop head, 64 routes per block, 256 guards per route,
  16,384 operation slots in total and expression depth at most 384. These
  are presentation limits. Larger programs retain their executable
  transfers. The CLI shows the seed's observed guest graph in that case.
  Within a structured representation, the assignment scheduler limits
  expansion to 2,048 groups per batch and 64 nested levels. A value
  selection can remain a `select` when this budget runs out.
- A Mach-O file is mapped at its preferred base without dyld, imports or slide.
  Refused are arm64e, whose pointers are signed, variants of arm64 that are not
  known, chained fixups, encrypted contents and object files. So are PE files
  for ARM64EC and ARM64X, and big-endian ELF files.
- Not translated on x86: VEX, EVEX and XOP, x87, string instructions, CMPXCHG and
  other atomic read-modify-write operations, SHLD and SHRD on 16 bits in memory
  with a count that may exceed 16, near branches with 66h, MOVSXD without REX.W.
- Not translated on AArch64: floating-point arithmetic, comparison and
  conversion, cryptography and polynomial products, operations that saturate and
  set FPSR.QC, SVE and SME, LDXR and STXR and their pairs, CASP, tagged
  addresses, pointer authentication outside the hint space (RETAA, BRAA, LDRAA),
  the wait and event hints, all system registers other than NZCV, FPCR, FPSR and
  TPIDR_EL0, and all cache and address maintenance. A load or store that changes
  its base and also moves it has no defined outcome and is refused.
- Code that an AArch64 region has written is executed as it was written. A
  processor promises that only after DC CVAU, IC IVAU and ISB, and the first two
  are refused. If a program unpacks itself, capture it behind the unpacking.
- Misaligned accesses do not fault when AC is set. A run ends if POPF sets AC or
  TF, and a fixture cannot start with either.
- CPUID answers from RAX's profile (signature `0x6F1`). RDTSC and CPUID give
  variables of their own. A trail through a decision on them holds for this
  profile only.
- `explore` follows one path at a time and joins trails in pairs. It does not
  list all paths of a program with several independent decisions.
- A capture is not a checkpoint. It has no open files, no other threads, and no
  x87 state or upper halves of YMM registers, which the crate does not model.
  `capture` stops the threads of the program itself, but not a child that it
  forks, nor a thread that comes to the address from an IRET that sets RF or from
  an instruction that loads SS.

## Facts about RAX that the design depends on

Paths are relative to `../rax4/crates`.

- `X86_64Lifter::lift_insn` returns operations, length and control flow
  (`smir/src/lift/mod.rs`). A near CALL has no operation for the push. The
  target of RET is the result of its first operation
  (`smir/src/lift/x86_64/scalar/control_flow.rs`).
- `SmirInterpreter` is not used. It differs from the direct interpreter on BSF
  and BSR of 0, on the carry across INC and DEC, and on CALL and RET.
- Accesses of x86 come from the direct interpreter's own records
  (`isa/x86_64/src/memory/mod.rs`), which hold 8 bytes. A 16-byte move is two
  records. The JIT is not compiled in.
- RAX's user-mode thread for AArch64 (`user/cpu/src/aarch64.rs`) records no
  accesses and takes its counter from the host's time. So the executor drives
  the core below it (`isa/arm/src/aarch64/cpu`), and only captures use the
  thread.
- The AArch64 core does not check the alignment of an atomic or ordered access
  that crosses a page. The executor's memory does.
- `Aarch64Lifter::strict` still lifts words that the modelled processor does not
  have or need not execute that way. `Arm::check_allocated` refuses them. The
  interpreter agrees with the lifter on ADDG and SUBG, which both take for ADD
  and SUB, and on stores that change their base and store it as well. Only the
  comparison with a processor showed these. The others, such as unprivileged
  loads and stores of pairs, were found with LLVM's disassembler for ARMv8.2.
- Defects are listed in the findings [F42](../findings.md#f42) and
  [F43](../findings.md#f43).

## Building

Linux on x86-64, Rust 1.95 or later, and for z3 a C++20 compiler, CMake 3.26 or
later and Python 3. The binary needs `libstdc++`. Clear `RUSTFLAGS`, `CFLAGS` and
`CXXFLAGS` first, so that results do not depend on `-march=native`:

```sh
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo build --release
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --test native -- --ignored --nocapture
```

The last one compares translations with the processor it runs on. It needs
ptrace, takes 20 seconds, and depends on the processor. `NATIVE_SEED` and
`NATIVE_SECONDS` change what it tries.

macOS on Apple silicon works as well, with the compiler of Xcode. The x86
comparison is then not available, but the one for AArch64 is. It runs in its own
process, without ptrace, and takes a few seconds. `NATIVE_SEED` and
`NATIVE_STATES` change what it tries:

```sh
env -u RUSTFLAGS -u CFLAGS -u CXXFLAGS cargo test --test native_aarch64 -- --ignored --nocapture
```

## What the tests establish

| Test | Statement |
|---|---|
| `rules::tests::every_rule_is_exercised_and_proved` | Every rule: all values of small inputs, chosen values at 40 or more widths, and proofs by z3 of some of its uses |
| `rules::tests::folding_evaluation_and_z3_agree` | Random programs: a separate reference, evaluation, folding and z3 give the same values |
| `lift::tests::every_translation_agrees_with_rax` | Every encoding that is accepted, from four opcode maps with 28 combinations of prefixes, in 24 states each. Undefined results are compared with a second table made from the manual |
| `lift::tests::terms_predict_other_states` | Terms from one state predict RAX in another on the same path |
| `lift::tests::planted_mistakes_are_found`, `lockstep::tests::a_replay_finds_planted_mistakes` | The two comparisons notice mistakes that are planted on purpose |
| [`lift::aarch64::tests`](src/lift/aarch64/tests.rs) | The same three statements for AArch64. The sweep goes through all values of bits 31 to 10 of an instruction, with registers in the others at random, in three states each. More than a million words translate. Each instruction in the [list of families](src/lift/aarch64/families.txt) has to be among them, so support cannot shrink unnoticed |
| `tests/native.rs` (ignored by default) | Translations against the processor |
| [`tests/native_aarch64.rs`](tests/native_aarch64.rs) (ignored by default) | The words of that sweep against an AArch64 processor. Run on Apple silicon under macOS |
| [`tests/aarch64.rs`](tests/aarch64.rs) | The [example program](fixtures/aarch64-quote.s) through every command, compared with the price and the digest computed in the test: capture and replay of the snapshot, formula, decisions, slices, detection, recovery with held-out orders, the exported Rust and JavaScript, and a program with a loop |
| [`capture::aarch64_tests`](src/capture/aarch64_tests.rs), [`detect::aarch64_tests`](src/detect/aarch64_tests.rs) | Small AArch64 programs with signals, breakpoints of their own, threads, children and execve, and calls that return in unusual ways or not at all |
| [`fixture::macho::tests`](src/fixture/macho/tests.rs) | Mach-O files that are thin, universal or wrong in one point |
| `tests/replay.rs` | Recorded instruction counts and results of six fixtures, and planted faults |
| [`tests/interface.rs`](tests/interface.rs) | Replay API, input validation, catalog failures, CLI streams, output formats, capture destination checks, short names and ordered overrides |
| [`tests/workflow.rs`](tests/workflow.rs) | Piped synthetic ELF, PE, Mach-O and flat programs without a catalog, Linux startup from memory, ordered bit checks, observed changes, case failures, precise words, HTML escaping, rejected arguments and clean standalone output |
| [`devirtualize::tests`](src/devirtualize/tests.rs) | Joined state and guards, early validation, address bounds and aliases, alternate loop discovery, tables, held-out checks and compilation of the exported Rust module |
| [`devirtualize::flow::tests`](src/devirtualize/flow/tests.rs) | Indexed updates and rejected near-matches, guard scope, loop budgets, source lines, branch counts and detection of a wrong graph edge |
| [`devirtualize::flow::guest::tests`](src/devirtualize/flow/guest.rs) | Late block splits, calls, returns, identical destinations, repeated versions and separation of seed and checks |
| [`devirtualize::tests::export`](src/devirtualize/tests/export.rs) | Standalone evaluator checks on loops, lookup data, rejected inputs and boundary cases of each word operation. The [JavaScript tests](src/devirtualize/tests/javascript.mjs) compare trace links with the original Rust graph and revisit evicted frames. They need Node.js and are ignored by default |
| `tests/recover.rs` | Fibonacci and factorial for every input, with altered specifications that must fail and counterexamples that are replayed in RAX |
| [`tests/pairs.rs`](tests/pairs.rs) | 4,000 random programs for each family, in which instructions use what others wrote. The terms of one run give the end of every other run on the same path, and a run on another path violates a condition where it leaves |
| `tests/checkout.rs` | The order program in three fixtures: 30 orders, 84 predicted fields of held-out orders, the same formulas and decisions in all builds, both sides of every decision, the credit rule with 39 probes, slices, and altered formulas that must fail |
| `tests/checkout.rs`, `a_new_capture_is_the_same` (ignored by default) | A new capture of the packed program equals the stored one, and the program prints the quote that the replays give. Takes a minute |
| `show::reader::what_is_printed_means_the_same` | Random terms are printed, read back by a separate parser, and have the same values as before |
| `machine::branches::merged_branches_predict_other_inputs` | Random programs with short branches, tables and code that they change: terms from one run, with branches merged and loads kept as lookups, give what a new run in RAX gives for every other input that satisfies the conditions. Some runs end in the middle of the program, and some are made in pieces |
| `machine::edges` | Small programs for each limit of merged branches and lookups: where a branch or a load has to be a condition, and that it is none just before that. Which ends are refused after a run was cut |
| `tests/engine.rs` | The engine round from one run: 75 inputs with no differing output and no violated assumption, the step count of each, each assumption proved or tested. The detector finds the six primitives and the dispatcher, and nothing in the other fixtures |

Step counts, final values and formulas on held-out inputs belong to the binary
and must match the record exactly. Sizes of slices and graphs belong to a tool
and are not compared.
