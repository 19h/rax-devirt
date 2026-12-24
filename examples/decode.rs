//! The numbers of the pemvmt engine, read back as the engine reads them.
//!
//! The round in `fixtures/engine-round.toml` keeps a word as a number of 48
//! two-bit digits. To get a plain word, the engine makes two calls:
//! `0x14004f7e8`, a walk like `0x14004f974` with tables of its own, on the
//! number and a second number under a parameter block, then `0x14004f488`,
//! which gathers the low bits of digits 8 to 39. Here such a pair with its
//! block and second number is a decoder. RAX is the only oracle.
//!
//! - `pool`: the calls of the six leaf primitives in the round, and whether
//!   the driver below gives what the round got.
//! - `decoders [--numbers N] [--decoders M]`: each of the round's decoders on
//!   the numbers that the walk sees. Does a second decoder give the word of
//!   the first up to a constant xor, a constant difference or an affine map?
//! - `walks [--blocks K] [--fresh N]`: for the blocks that the round passes
//!   to the walk most often, is the decoded result a simple function of the
//!   decoded operands? First on the round's own calls, then on new pairs of
//!   the numbers that the block saw.
//! - `chains [--flips N]`: the round's pairs of a walk and a decoding walk as
//!   one decoder each, and which digits of a number its word depends on.
//! - `steps [--numbers N]`: for the first such pair, which digits of the result
//!   each digit of the operand reaches, in each of the two calls.
//! - `log`: every call of the round with its operands and its result.
//! - `noise [--samples N] [--span L]`: each operand of each call site replaced
//!   by random digits. Does a gathered word within L calls change?
//! - `flow [--skip S] [--sites N] [--samples M] [--span L] [--pattern 1]`: a
//!   plain number that the round reads again, replaced by other words. The
//!   words gathered after it are fitted as functions of the new word on half
//!   of the samples and counted on the other half.
//! - `live [--checks N]`: track actual gather returns into caller decisions
//!   and outputs. Fit input words at loaders and stores on nine runs and
//!   check them on N others. Zero skips the additional runs.
//! - `masks`: learn both operand readers and test equality and carry models
//!   on the recorded comparisons and fresh isolated pairs.
//! - `routing`: replay selector boundary cases until the first change in
//!   caller PC or the reference path's final selector equality.
//!
//! `noise` and `flow` run the recorded calls again in the recorded order. They
//! follow numbers from one primitive to the next and nothing else: a word
//! that the guest reads back and then uses outside the primitives, or to
//! choose its next calls, has no effect here.
//!
//! `cargo run --profile fast --example decode -- flow --skip 4 --sites 1`

use clap::Parser;
use devirt::cpu::Cpu;
use devirt::exec::{Access, Executor};
use devirt::fixture::Fixture;
use devirt::mem::Prot;
use devirt::micro::Reg;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::io::Write;
use std::path::Path;
use std::time::Instant;

#[path = "decode/live.rs"]
mod live;

#[path = "decode/masks.rs"]
mod masks;

#[path = "decode/reader.rs"]
mod reader;

#[path = "decode/recording.rs"]
mod recording;

#[path = "decode/rounds.rs"]
mod rounds;

#[path = "decode/routing.rs"]
mod routing;

#[cfg(test)]
#[path = "decode/checks.rs"]
mod checks;

use recording::{Call, GatherMode, Recording};

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Writes a word as a number: bit k becomes digit k + 8.
const SPREAD: u64 = 0x1_4004_fcc4;
/// Combines the spread input and a site-specific constant in the loader.
const ENCODE: u64 = 0x1_4004_f65c;
/// The table walk: a in rcx, b in rdx, the result in r8, the block in r9.
const WALK: u64 = 0x1_4004_f974;
/// The same with other tables, before the gathering primitive.
const DECODE: u64 = 0x1_4004_f7e8;
/// Reads the low bits of digits 8 to 39 into eax.
const GATHER: u64 = 0x1_4004_f488;
const LEAVES: [u64; 6] = [SPREAD, WALK, DECODE, GATHER, ENCODE, 0x1_4004_fb00];

/// A page for the driver, where the fixture maps nothing, and two operands, the
/// result and the stack of the driver, in the fixture's stack.
const DRIVER: u64 = 0x200_0000;
const A: u64 = 0xdf_8000;
const B: u64 = 0xdf_8010;
const OUT: u64 = 0xdf_8020;
const STACK: u64 = 0xdf_c000;

/// The pair of inputs that the fixture was recorded with.
const PAIR0: [(&str, u64); 2] = [("a4", 74_060_131), ("a5", 1_628_757_079)];

/// Threads for RAX. The machine is shared with other work.
const THREADS: usize = 4;

/// 48 two-bit digits, digit k at bits 2k and 2k + 1, as the 12 bytes hold them.
type Number = u128;

fn to_bytes(n: Number) -> [u8; 12] {
    n.to_le_bytes()[..12].try_into().unwrap()
}

fn hex(n: Number) -> String {
    format!("{n:024x}")
}

/// Inspect the engine round and its primitive calls in isolated RAX replays. Writes JSON.
#[derive(Parser)]
enum Experiment {
    /// Replay the guest to the first changed caller PC around each selector pivot.
    Routing,

    /// Test equality and carry models for adjacent walk and decoding blocks.
    Masks,

    /// Follow gathered words into guest decisions and observe real round executions.
    Live {
        /// Fresh pairs after calibration. Zero only traces the reference caller.
        #[arg(long, default_value_t = 8)]
        checks: usize,
    },

    /// Check the driver against the recorded calls.
    Pool,
    /// Compare decoders across numbers used by the walks.
    Decoders {
        #[arg(long, default_value_t = 1000, value_parser = positive)]
        numbers: usize,
        #[arg(long, default_value_t = 12, value_parser = positive)]
        decoders: usize,
    },
    /// Compare walk and decoder chains, then vary individual digits.
    Chains {
        #[arg(long, default_value_t = 64)]
        flips: usize,
    },
    /// Trace digit dependencies through the first chain.
    Steps {
        #[arg(long, default_value_t = 16, value_parser = positive)]
        numbers: usize,
    },
    /// Print all recorded calls, operands and results.
    Log,
    /// Replace each operand and count changes in the observation window.
    Noise {
        #[arg(long, default_value_t = 6, value_parser = positive)]
        samples: usize,
        #[arg(long, default_value_t = 150, value_parser = positive)]
        span: usize,
    },
    /// Fit words on the first half of each sample and check the rest.
    Flow(FlowOptions),
    /// Compare decoded operands and results for frequent walk blocks.
    Walks {
        #[arg(long, default_value_t = 6, value_parser = positive)]
        blocks: usize,
        #[arg(long, default_value_t = 400)]
        fresh: usize,
    },
}

#[derive(clap::Args)]
struct FlowOptions {
    /// Skip this many eligible sites in recorded order.
    #[arg(long, default_value_t = 0)]
    skip: usize,
    /// Maximum number of sites to test.
    #[arg(long, default_value_t = 12, value_parser = positive)]
    sites: usize,
    /// Total per site, including the original word as the first fit sample.
    #[arg(long, default_value_t = 48, value_parser = split_count)]
    samples: usize,
    /// Observation window in recorded calls, with the end excluded.
    #[arg(long, default_value_t = 40, value_parser = positive)]
    span: usize,
    /// Zero for random words, one for bit flips, single bits and small words.
    #[arg(long, default_value_t = 0, value_parser = clap::value_parser!(u8).range(0..=1))]
    pattern: u8,
}

fn positive(s: &str) -> std::result::Result<usize, String> {
    s.parse::<std::num::NonZeroUsize>()
        .map(|n| n.get())
        .map_err(|_| "expected a positive integer".into())
}

fn split_count(s: &str) -> std::result::Result<usize, String> {
    match positive(s)? {
        1 => Err("need at least two samples for a fit and a check".into()),
        n => Ok(n),
    }
}

fn main() -> Result<()> {
    let experiment = Experiment::parse();
    let fixture = reference_round()?;
    let started = Instant::now();
    let mut report = experiment.run(&fixture)?;

    report["seconds"] = json!(started.elapsed().as_secs_f64());

    write_report(&report)
}

fn reference_round() -> Result<Fixture> {
    let mut fixture = Fixture::load(Path::new("fixtures/engine-round.toml"))?;

    for (name, value) in PAIR0 {
        fixture.set(name, value)?;
    }

    Ok(fixture)
}

fn write_report(report: &Value) -> Result<()> {
    let mut stdout = std::io::BufWriter::new(std::io::stdout().lock());
    let result = writeln!(stdout, "{report}").and_then(|()| stdout.flush());

    match result {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::BrokenPipe => Ok(()),
        Err(error) => Err(error.into()),
    }
}

impl Experiment {
    fn run(self, fixture: &Fixture) -> Result<Value> {
        let mode = match self {
            Self::Live { .. } | Self::Routing => GatherMode::Symbolic,
            _ => GatherMode::Concrete,
        };

        let recording = Recording::capture(fixture, mode)?;
        let calls = &recording.calls;

        match self {
            Self::Routing => routing::report(fixture, recording),
            Self::Masks => masks::report(fixture, calls),
            Self::Live { checks } => live::report(fixture, recording, checks),
            Self::Pool => pool(fixture, calls),
            Self::Decoders { numbers, decoders } => {
                compare_decoders(fixture, calls, numbers, decoders)
            }
            Self::Chains { flips } => chains(fixture, calls, flips),
            Self::Steps { numbers } => steps(fixture, calls, numbers),
            Self::Log => Ok(log(calls)),
            Self::Noise { samples, span } => noise(fixture, calls, samples, span),
            Self::Flow(options) => flow(fixture, calls, options),
            Self::Walks { blocks, fresh } => walks(fixture, calls, blocks, fresh),
        }
    }
}

/// The driver: a walk-like primitive in r12 on the numbers at A and B under
/// the block in rbx, the result at OUT, and then the gathering primitive on it.
fn driver() -> Vec<u8> {
    let mut code = Vec::new();
    let imm = |code: &mut Vec<u8>, op: [u8; 2], value: u64| {
        code.extend(op);
        code.extend(value.to_le_bytes());
    };
    imm(&mut code, [0x48, 0xb9], A); // mov rcx, A
    imm(&mut code, [0x48, 0xba], B); // mov rdx, B
    imm(&mut code, [0x49, 0xb8], OUT); // mov r8, OUT
    code.extend([0x49, 0x89, 0xd9]); // mov r9, rbx
    code.extend([0x41, 0xff, 0xd4]); // call r12
    imm(&mut code, [0x48, 0xb9], OUT); // mov rcx, OUT
    imm(&mut code, [0x48, 0xb8], GATHER); // mov rax, GATHER
    code.extend([0xff, 0xd0]); // call rax
    code
}

/// The driver in RAX's interpreter, one executor for many calls. The
/// primitives write all 12 bytes of their result, so nothing is left over.
struct Rax {
    exec: Executor,
    cpu: Cpu,
    stop: u64,
}

impl Rax {
    fn new(fixture: &Fixture) -> Result<Rax> {
        let code = driver();
        let mut image = fixture.image.clone();
        image.map_zero(DRIVER, 0x1000, Prot::CODE);
        image.write(DRIVER, &code).map_err(|a| format!("{a:#x}"))?;
        let mut cpu = fixture.cpu.clone();
        cpu.pc = DRIVER;
        cpu.set(Reg::RSP, STACK);
        Ok(Rax {
            exec: Executor::new(&image, &cpu)?,
            cpu,
            stop: DRIVER + code.len() as u64,
        })
    }

    /// `f` on a and b under block t: the number it writes, and the word that
    /// the gathering primitive reads from that.
    fn call(&mut self, f: u64, t: u64, a: Number, b: Number) -> Result<(Number, u32)> {
        self.call_with(f, t, a, b, |_| {})
    }

    fn call_with(
        &mut self,
        function: u64,
        block: u64,
        a: Number,
        b: Number,
        mut observe: impl FnMut(&[Access]),
    ) -> Result<(Number, u32)> {
        self.exec.write(A, &to_bytes(a))?;
        self.exec.write(B, &to_bytes(b))?;

        let mut cpu = self.cpu.clone();
        cpu.set(Reg::RBX, block);
        cpu.set(Reg::gpr(12), function);
        self.exec.set_state(&cpu);

        let mut session = self.exec.start();
        let mut steps = 0;

        while session.pc() != self.stop {
            let accesses = session.step()?;
            observe(accesses);

            steps += 1;

            if steps > 100_000 {
                return Err("the driver does not end".into());
            }
        }

        let word = session.state().reg(Reg::RAX) as u32;
        drop(session);

        let mut bytes = [0; 16];
        self.exec.read(OUT, &mut bytes[..12])?;

        Ok((Number::from_le_bytes(bytes), word))
    }
}

/// Reuse one isolated driver per worker for batches of primitive calls.
fn in_rax<T: Sync, R: Send>(
    fixture: &Fixture,
    items: &[T],
    one: impl Fn(&mut Rax, &T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    parallel(items, || Rax::new(fixture), one)
}

/// Whole guest runs need no driver. Both forms preserve input order, so
/// calibration and held-out jobs cannot exchange places as workers finish.
fn parallel<T: Sync, State, R: Send>(
    items: &[T],
    setup: impl Fn() -> Result<State> + Sync,
    one: impl Fn(&mut State, &T) -> Result<R> + Sync,
) -> Result<Vec<R>> {
    let chunk = items.len().div_ceil(THREADS).max(1);
    let work = |batch: &[T]| -> std::result::Result<Vec<R>, String> {
        let mut state = setup().map_err(|error| error.to_string())?;
        let mut results = Vec::with_capacity(batch.len());

        for item in batch {
            let result = one(&mut state, item).map_err(|error| error.to_string())?;

            results.push(result);
        }

        Ok(results)
    };

    std::thread::scope(|scope| {
        let mut workers = Vec::new();

        for batch in items.chunks(chunk) {
            workers.push(scope.spawn(move || work(batch)));
        }

        let mut results = Vec::with_capacity(items.len());

        for worker in workers {
            let batch = worker.join().map_err(|_| "replay worker panicked")??;

            results.extend(batch);
        }

        Ok(results)
    })
}

/// A decoder of the round: its block and its second number.
type Decoder = (u64, Number);

/// The decoders of the round, the most frequent first.
fn decoders(calls: &[Call]) -> Vec<(Decoder, usize)> {
    let mut count: BTreeMap<Decoder, usize> = BTreeMap::new();
    for c in calls.iter().filter(|c| c.f == DECODE) {
        *count.entry((c.regs[3], c.b)).or_default() += 1;
    }
    let mut all: Vec<(Decoder, usize)> = count.into_iter().collect();
    all.sort_by_key(|&(d, n)| (std::cmp::Reverse(n), d));
    all
}

/// The distinct numbers that the walk is given or writes.
fn walk_numbers(calls: &[Call]) -> Vec<Number> {
    let walks = calls.iter().filter(|c| c.f == WALK);
    let all: BTreeSet<Number> = walks.flat_map(|c| [c.a, c.b, c.out]).collect();
    all.into_iter().collect()
}

/// What the round passes to its leaf primitives, and the driver on the
/// round's own calls.
fn pool(fixture: &Fixture, calls: &[Call]) -> Result<Value> {
    let mut per: BTreeMap<String, (usize, BTreeSet<u64>)> = BTreeMap::new();
    for c in calls {
        let entry = per.entry(format!("{:#x}", c.f)).or_default();
        entry.0 += 1;
        if c.f != GATHER && c.f != SPREAD {
            entry.1.insert(c.regs[3]);
        }
    }
    let per: BTreeMap<String, Value> = per
        .into_iter()
        .map(|(f, (n, blocks))| (f, json!({"calls": n, "blocks": blocks.len()})))
        .collect();
    // Each decoding call is followed by the gathering of its result.
    let mut paired = 0;
    for w in calls.windows(2) {
        paired += (w[0].f == DECODE && w[1].f == GATHER && w[1].regs[0] == w[0].regs[2]) as usize;
    }
    // The driver against the round, for every call of the walk-like ones.
    let walklike: Vec<&Call> = calls
        .iter()
        .filter(|c| c.f == WALK || c.f == DECODE)
        .collect();
    let again = in_rax(fixture, &walklike, |rax, c| {
        Ok(rax.call(c.f, c.regs[3], c.a, c.b)?.0)
    })?;
    let wrong = walklike.iter().zip(&again).filter(|(c, n)| c.out != **n);
    let all = decoders(calls);
    let top: Vec<Value> = all
        .iter()
        .take(12)
        .map(|((t, k), n)| json!({"block": format!("{t:#x}"), "second": hex(*k), "calls": n}))
        .collect();
    Ok(json!({
        "steps": "the round to its end",
        "calls": per,
        "decode_then_gather": paired,
        "distinct_decoders": all.len(),
        "decoders": top,
        "walk_numbers": walk_numbers(calls).len(),
        "driver_vs_round": {"calls": walklike.len(), "wrong": wrong.count()},
    }))
}

/// Solve `y = c ^ xor of rows[j] for each input bit j that is set` over
/// GF(2): `inputs` bits of input, all output bits at once. Unknowns that
/// nothing fixes are 0. `None` if no such map fits.
fn solve_affine(samples: &[(u128, u32)], inputs: usize) -> Option<Vec<u32>> {
    let one = 1u128 << inputs;
    let mut rows: Vec<(u128, u32)> = samples.iter().map(|&(x, y)| (x | one, y)).collect();
    let mut pivots = Vec::new();
    let mut at = 0;
    for col in 0..=inputs {
        let Some(p) = (at..rows.len()).find(|&r| rows[r].0 >> col & 1 == 1) else {
            continue;
        };
        rows.swap(at, p);
        let pivot = rows[at];
        for (r, row) in rows.iter_mut().enumerate() {
            if r != at && row.0 >> col & 1 == 1 {
                row.0 ^= pivot.0;
                row.1 ^= pivot.1;
            }
        }
        pivots.push(col);
        at += 1;
    }
    if rows[at..].iter().any(|r| r.1 != 0) {
        return None;
    }
    let mut value = vec![0u32; inputs + 1];
    for (r, &col) in pivots.iter().enumerate() {
        value[col] = rows[r].1;
    }
    Some(value)
}

fn eval_affine(map: &[u32], x: u128) -> u32 {
    let inputs = map.len() - 1;
    let set = (0..inputs).filter(|j| x >> j & 1 == 1);
    set.fold(map[inputs], |r, j| r ^ map[j])
}

/// How a second word relates to a first one over the same numbers.
fn relation(first: &[u32], second: &[u32]) -> Value {
    let xors: BTreeSet<u32> = first.iter().zip(second).map(|(a, b)| a ^ b).collect();
    let diffs: BTreeSet<u32> = first
        .iter()
        .zip(second)
        .map(|(a, b)| b.wrapping_sub(*a))
        .collect();
    let half = first.len() / 2;
    let pairs = first.iter().zip(second);
    let samples: Vec<(u128, u32)> = pairs.map(|(&a, &b)| (a as u128, b)).collect();
    let affine = solve_affine(&samples[..half], 32).map(|map| {
        let rest = samples[half..].iter();
        rest.filter(|&&(x, y)| eval_affine(&map, x) != y).count()
    });
    let one = |s: &BTreeSet<u32>| match s.len() {
        1 => json!(format!("{:#010x}", s.first().unwrap())),
        n => json!(n),
    };
    json!({"xor": one(&xors), "difference": one(&diffs), "affine_wrong_on_second_half": affine})
}

/// Each decoder of the round on the numbers of the walk.
fn compare_decoders(
    fixture: &Fixture,
    calls: &[Call],
    numbers: usize,
    count: usize,
) -> Result<Value> {
    let all = walk_numbers(calls);
    let step = all.len().div_ceil(numbers).max(1);
    let chosen: Vec<Number> = all.iter().step_by(step).copied().collect();
    let used: Vec<(Decoder, usize)> = decoders(calls).into_iter().take(count).collect();
    let jobs: Vec<(usize, Number)> = (0..used.len())
        .flat_map(|d| chosen.iter().map(move |&n| (d, n)))
        .collect();
    let words = in_rax(fixture, &jobs, |rax, &(d, n)| {
        let ((t, k), _) = used[d];
        Ok(rax.call(DECODE, t, n, k)?.1)
    })?;
    let per: Vec<&[u32]> = words.chunks(chosen.len()).collect();
    let mut rows = Vec::new();
    for (d, ((t, k), n)) in used.iter().enumerate() {
        let distinct: BTreeSet<u32> = per[d].iter().copied().collect();
        rows.push(json!({
            "block": format!("{t:#x}"), "second": hex(*k), "calls_in_round": n,
            "distinct_words": distinct.len(),
            "against_the_first": relation(per[0], per[d]),
        }));
    }
    Ok(json!({"numbers": chosen.len(), "of": all.len(), "decoders": rows}))
}

/// The way from a number to a plain word, as one site of the round goes it: a
/// walk on the number and a second one under a block, then the decoding walk
/// with a third number under its block, then the gathering.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Chain {
    walk: (u64, Number),
    decode: (u64, Number),
}

impl Chain {
    fn word(&self, rax: &mut Rax, n: Number) -> Result<u32> {
        let (mid, _) = rax.call(WALK, self.walk.0, n, self.walk.1)?;
        Ok(rax.call(DECODE, self.decode.0, mid, self.decode.1)?.1)
    }

    fn text(&self) -> Value {
        json!({
            "walk": [format!("{:#x}", self.walk.0), hex(self.walk.1)],
            "decode": [format!("{:#x}", self.decode.0), hex(self.decode.1)],
        })
    }
}

/// The chains of the round: each decoding call with the walk that wrote its
/// first number just before it. Also the number that each chain was given.
fn round_chains(calls: &[Call]) -> Vec<(Chain, Number)> {
    let mut out = Vec::new();
    for (i, c) in calls.iter().enumerate().filter(|(_, c)| c.f == DECODE) {
        let mut earlier = calls[..i].iter().rev();
        let before = earlier.find(|w| w.f == WALK || w.f == DECODE);
        if let Some(w) = before.filter(|w| w.f == WALK && w.regs[2] == c.regs[0]) {
            let chain = Chain {
                walk: (w.regs[3], w.b),
                decode: (c.regs[3], c.b),
            };
            out.push((chain, w.a));
        }
    }
    out
}

/// The chains of the round, each on the numbers that all chains were given.
/// Then for the most frequent chain and its own numbers, each digit of a
/// number changed to each other value: does the word stay the same?
fn chains(fixture: &Fixture, calls: &[Call], flips: usize) -> Result<Value> {
    let found = round_chains(calls);
    let mut count: BTreeMap<Chain, usize> = BTreeMap::new();
    for (chain, _) in &found {
        *count.entry(*chain).or_default() += 1;
    }
    let mut ranked: Vec<(Chain, usize)> = count.into_iter().collect();
    ranked.sort_by_key(|&(c, n)| (std::cmp::Reverse(n), c));
    let inputs: Vec<Number> = found
        .iter()
        .map(|f| f.1)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let used: Vec<Chain> = ranked.iter().take(8).map(|r| r.0).collect();
    let jobs: Vec<(usize, Number)> = (0..used.len())
        .flat_map(|c| inputs.iter().map(move |&n| (c, n)))
        .collect();
    let words = in_rax(fixture, &jobs, |rax, &(c, n)| used[c].word(rax, n))?;
    let per: Vec<&[u32]> = words.chunks(inputs.len()).collect();
    let mut rows = Vec::new();
    for (c, chain) in used.iter().enumerate() {
        rows.push(json!({
            "chain": chain.text(), "calls_in_round": ranked[c].1,
            "against_the_first": relation(per[0], per[c]),
        }));
    }
    // Digits changed one at a time in the numbers that the first chain reads.
    let first = used[0];
    let own: Vec<Number> = found.iter().filter(|f| f.0 == first).map(|f| f.1).collect();
    let mut jobs = Vec::new();
    for &n in own.iter().take(flips) {
        for digit in 0..48 {
            for by in 1..4u128 {
                jobs.push((n, digit, by));
            }
        }
    }
    let changed = in_rax(fixture, &jobs, |rax, &(n, digit, by)| {
        let base = first.word(rax, n)?;
        let other = first.word(rax, n ^ by << (2 * digit))?;
        Ok(base ^ other)
    })?;
    // Each number: its word, and for each digit how many of the three changes
    // change the word, as one character from 0 to 3.
    let mut each = Vec::new();
    for (i, &n) in own.iter().take(flips).enumerate() {
        let part = &changed[i * 48 * 3..(i + 1) * 48 * 3];
        let marks: String = part
            .chunks(3)
            .map(|c| char::from(b'0' + c.iter().filter(|&&x| x != 0).count() as u8))
            .collect();
        each.push(json!({"number": hex(n), "changes_per_digit": marks}));
    }
    let flipped = &own[..own.len().min(flips)];
    let words = in_rax(fixture, flipped, |rax, &n| first.word(rax, n))?;
    for (row, w) in each.iter_mut().zip(words) {
        row["word"] = json!(format!("{w:#010x}"));
    }
    // What the round got from the gathering primitive after each chain.
    let mut got: BTreeMap<Chain, BTreeSet<u64>> = BTreeMap::new();
    for (i, c) in calls.iter().enumerate().filter(|(_, c)| c.f == GATHER) {
        let decode = calls[..i].iter().rposition(|d| d.f == DECODE);
        if let Some(d) = decode
            && let Some(walk) = calls[..d].iter().rev().find(|w| w.f == WALK)
        {
            let chain = Chain {
                walk: (walk.regs[3], walk.b),
                decode: (calls[d].regs[3], calls[d].b),
            };
            got.entry(chain).or_default().insert(c.rax & 0xffff_ffff);
        }
    }
    for (c, chain) in used.iter().enumerate() {
        let all: Vec<u64> = got.get(chain).into_iter().flatten().copied().collect();
        let first: Vec<String> = all.iter().take(12).map(|w| format!("{w:#x}")).collect();
        rows[c]["round_words"] = json!({"distinct": all.len(), "first": first});
    }
    // For each digit and each change: how often the word stayed, and which
    // bits of it changed when it did not.
    let mut table = Vec::new();
    for digit in 0..48 {
        let mut cells = Vec::new();
        for by in 1..4u128 {
            let these = jobs
                .iter()
                .zip(&changed)
                .filter(|(j, _)| j.1 == digit && j.2 == by);
            let (mut same, mut bits) = (0, BTreeSet::new());
            for (_, &x) in these {
                same += (x == 0) as usize;
                if x != 0 {
                    bits.insert(x.trailing_zeros());
                }
            }
            let lowest = bits.first().map_or(-1, |&b| b as i64);
            cells.push(format!("^{by}: same {same}, lowest bit {lowest}"));
        }
        table.push(format!("digit {digit:2}: {}", cells.join("; ")));
    }
    Ok(json!({
        "chains_in_round": found.len(), "distinct_chains": ranked.len(),
        "numbers": inputs.len(), "chains": rows,
        "flips": {"chain": first.text(), "numbers": own.len().min(flips), "digits": table, "each": each},
    }))
}

/// Every call of the round in its order: the primitive, the four registers,
/// both operands, the result and eax.
fn log(calls: &[Call]) -> Value {
    let rows: Vec<Value> = calls
        .iter()
        .map(|c| {
            let regs = c.regs.map(|r| format!("{r:#x}"));
            let (f, rax) = (format!("{:#x}", c.f), format!("{:#x}", c.rax));
            json!([f, regs, hex(c.a), hex(c.b), hex(c.out), rax])
        })
        .collect();
    json!({"calls": rows})
}

/// The digits that hold the word of a plain number: 8 to 39.
const WORD_DIGITS: Number = ((1 << 64) - 1) << 16;

/// A word as a plain number: bit k is digit k + 8, all other digits 0.
fn spread(word: u32) -> Number {
    (0..32).fold(0, |n, k| n | ((word >> k & 1) as Number) << (2 * (k + 8)))
}

/// What the gathering primitive reads: the low bit of each digit from 8 to 39.
fn gather(n: Number) -> u32 {
    (0..32).fold(0, |w, k| w | ((n >> (2 * (k + 8)) & 1) as u32) << k)
}

/// The round's calls as a graph. An operand comes from the latest earlier call
/// that wrote the same number, if there is one. This follows numbers only:
/// what the guest does with a gathered word outside the primitives, and which
/// calls it makes because of it, stays as the round had it.
struct Flow<'a> {
    calls: &'a [Call],
    from: Vec<[Option<usize>; 2]>,
}

impl Flow<'_> {
    fn of(calls: &[Call]) -> Flow<'_> {
        let mut last: BTreeMap<Number, usize> = BTreeMap::new();
        let mut from = Vec::new();
        for (i, c) in calls.iter().enumerate() {
            let find = |n: Number| if n == 0 { None } else { last.get(&n).copied() };
            from.push(match c.f {
                SPREAD => [None, None],
                GATHER => [find(c.a), None],
                _ => [find(c.a), find(c.b)],
            });
            if c.f != GATHER {
                last.insert(c.out, i);
            }
        }
        Flow { calls, from }
    }

    /// The calls after `at` and before `end` again, with `with` as the result
    /// of call `at`: the words of the gathering calls that this reaches.
    fn run(&self, rax: &mut Rax, at: usize, with: Number, end: usize) -> Result<Vec<(usize, u32)>> {
        self.run_from(rax, at + 1, BTreeMap::from([(at, with)]), None, end)
    }

    /// The same with `with` as one operand of call `at`, and only there.
    fn run_operand(
        &self,
        rax: &mut Rax,
        at: usize,
        operand: (usize, Number),
        end: usize,
    ) -> Result<Vec<(usize, u32)>> {
        self.run_from(rax, at, BTreeMap::new(), Some(operand), end)
    }

    fn run_from(
        &self,
        rax: &mut Rax,
        first: usize,
        mut outs: BTreeMap<usize, Number>,
        operand: Option<(usize, Number)>,
        end: usize,
    ) -> Result<Vec<(usize, u32)>> {
        let mut words = Vec::new();
        for i in first..end.min(self.calls.len()) {
            let c = &self.calls[i];
            let [mut a, mut b] = self.from[i].map(|j| j.and_then(|j| outs.get(&j).copied()));
            if let Some((k, with)) = operand.filter(|_| i == first) {
                *[&mut a, &mut b][k] = Some(with);
            }
            if a.is_none() && b.is_none() {
                continue;
            }
            let (a, b) = (a.unwrap_or(c.a), b.unwrap_or(c.b));
            if c.f == GATHER {
                words.push((i, gather(a)));
            } else {
                outs.insert(i, rax.call(c.f, c.regs[3], a, b)?.0);
            }
        }
        Ok(words)
    }
}

/// Plain numbers that the round uses again as operands: each replaced by
/// other words, and the gathered words after it fitted as functions of the
/// new word. Then the digits outside the word replaced: do they matter?
fn flow(fixture: &Fixture, calls: &[Call], options: FlowOptions) -> Result<Value> {
    let FlowOptions {
        skip,
        sites,
        samples,
        span,
        pattern,
    } = options;
    let flow = Flow::of(calls);
    // The model of the gathering, and the driver on the two other primitives.
    let gathers = calls.iter().filter(|c| c.f == GATHER);
    let wrong = gathers.filter(|c| gather(c.a) as u64 != c.rax & 0xffff_ffff);
    let gather_wrong = wrong.count();
    let others: Vec<&Call> = calls
        .iter()
        .filter(|c| c.f == LEAVES[4] || c.f == LEAVES[5])
        .collect();
    let again = in_rax(fixture, &others, |rax, c| {
        Ok(rax.call(c.f, c.regs[3], c.a, c.b)?.0)
    })?;
    let mut other_wrong: BTreeMap<String, usize> = BTreeMap::new();
    for (c, n) in others.iter().zip(&again) {
        *other_wrong.entry(format!("{:#x}", c.f)).or_default() += (c.out != *n) as usize;
    }
    // The results of the decoding walk that a later walk-like call reads.
    let mut users: BTreeMap<usize, Vec<String>> = BTreeMap::new();
    for (j, c) in calls.iter().enumerate().filter(|(_, c)| c.f != GATHER) {
        for (k, from) in flow.from[j].iter().enumerate() {
            if let Some(i) = from.filter(|&i| calls[i].f == DECODE || calls[i].f == SPREAD) {
                let text = format!("call {j} {:#x} block {:#x} operand {k}", c.f, c.regs[3]);
                users.entry(i).or_default().push(text);
            }
        }
    }
    let chosen: Vec<usize> = users.keys().copied().skip(skip).take(sites).collect();
    let mut rng = Rng(1);
    let mut jobs: Vec<(usize, u32, Number)> = Vec::new();
    for &i in &chosen {
        let out = calls[i].out;
        // The round's own number first, then new words, then new other digits.
        jobs.push((i, gather(out), out));
        for n in 1..samples {
            // By pattern: the round's word with one bit changed, then single
            // bits, then small words.
            let w = match (pattern, n) {
                (0, _) => rng.next() as u32,
                (_, 1..=32) => gather(out) ^ 1 << (n - 1),
                (_, 33..=64) => 1 << (n - 33),
                _ => (n - 65) as u32,
            };
            jobs.push((i, w, out & !WORD_DIGITS | spread(w)));
        }
        for _ in 0..samples / 2 {
            let other = (rng.next() as Number) << 64 | rng.next() as Number;
            let other = other & !WORD_DIGITS & ((1 << 96) - 1);
            jobs.push((i, gather(out), out & WORD_DIGITS | other));
        }
    }
    let ran = in_rax(fixture, &jobs, |rax, &(i, _, with)| {
        flow.run(rax, i, with, i.saturating_add(span))
    })?;
    let per = samples + samples / 2;
    let mut rows = Vec::new();
    for (s, &i) in chosen.iter().enumerate() {
        let (jobs, ran) = (&jobs[s * per..(s + 1) * per], &ran[s * per..(s + 1) * per]);
        let mut reached = Vec::new();
        // The constants that the carry words add, and the words that vary.
        let (mut added, mut varying) = (Vec::<u32>::new(), Vec::<(usize, Vec<Sample>)>::new());
        for (g, &(j, own)) in ran[0].iter().enumerate() {
            let words: Vec<Sample> = (0..samples).map(|n| (jobs[n].1, 0, ran[n][g].1)).collect();
            let distinct: BTreeSet<u32> = words.iter().map(|w| w.2).collect();
            let other: BTreeSet<u32> = ran[samples..].iter().map(|r| r[g].1).collect();
            // Fitted on the first half of the samples, counted on the second.
            let (fit, test) = words.split_at(samples / 2);
            let found = fits(fit);
            added.extend(found.iter().filter_map(|f| match f {
                Simple::Carry(_, m) => Some(*m),
                _ => None,
            }));
            if distinct.len() > 1 {
                varying.push((reached.len(), words.clone()));
            }
            let fitted: Vec<Value> = found
                .iter()
                .map(|f| {
                    let wrong = test.iter().filter(|s| f.eval(s.0, s.1) != s.2).count();
                    json!({"is": f.name(), "wrong_on_other_half": wrong, "of": test.len()})
                })
                .collect();
            let shown = if distinct.len() > 1 { &words[..] } else { &[] };
            let pair = |w: &Sample| format!("{:08x} {:08x}", w.0, w.2);
            let pairs: Vec<String> = shown.iter().map(pair).collect();
            reached.push(json!({
                "samples": pairs,
                "call": j, "round_word": format!("{:#x}", calls[j].rax & 0xffff_ffff),
                "same_as_round": own as u64 == calls[j].rax & 0xffff_ffff,
                "distinct_words": distinct.len(),
                "fits": fitted,
                "distinct_with_other_digits": other.len(),
            }));
        }
        // A word that is the equality test against k, where a carry word adds
        // -k: on all samples, also the ones no fit saw.
        for (at, words) in &varying {
            let fits = |k: u32| {
                let c = words[0].2 ^ below(words[0].0 ^ k);
                words.iter().all(|w| w.2 == c ^ below(w.0 ^ k))
            };
            if let Some(k) = added.iter().map(|m| m.wrapping_neg()).find(|&k| fits(k)) {
                reached[*at]["equality_with_minus_added"] = json!(format!("{k:#x}"));
            }
        }
        rows.push(json!({
            "call": i, "block": format!("{:#x}", calls[i].regs[3]),
            "word": format!("{:#x}", gather(calls[i].out)),
            "read_by": users[&i], "gathered_after": reached,
        }));
    }
    Ok(json!({
        "gather_model_wrong": gather_wrong, "driver_wrong": other_wrong,
        "fit_samples": samples / 2, "fit_includes_original": true,
        "check_samples": samples - samples / 2,
        "plain_numbers_read_again": users.len(), "samples": samples, "span": span, "sites": rows,
    }))
}

/// For the first call of each primitive with each block: each operand replaced
/// by numbers of 48 random digits. Does any gathered word within `span` calls
/// change? An operand that never changes one is noise to everything the round
/// reads back in that window.
fn noise(fixture: &Fixture, calls: &[Call], samples: usize, span: usize) -> Result<Value> {
    let flow = Flow::of(calls);
    let mut sites: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
    for (i, c) in calls.iter().enumerate() {
        if c.f != GATHER && c.f != SPREAD {
            sites.entry((c.f, c.regs[3])).or_default().push(i);
        }
    }
    let mut rng = Rng(2);
    let mut jobs: Vec<(usize, usize, Number)> = Vec::new();
    for own in sites.values() {
        for operand in 0..2 {
            for _ in 0..samples {
                let n = (rng.next() as Number) << 64 | rng.next() as Number;
                jobs.push((own[0], operand, n & ((1 << 96) - 1)));
            }
        }
    }
    let ran = in_rax(fixture, &jobs, |rax, &(i, operand, with)| {
        let words = flow.run_operand(rax, i, (operand, with), i.saturating_add(span))?;
        let same = |&&(j, w): &&(usize, u32)| w as u64 == calls[j].rax & 0xffff_ffff;
        Ok((words.len(), words.len() - words.iter().filter(same).count()))
    })?;
    let mut rows = Vec::new();
    let mut kinds: BTreeMap<String, usize> = BTreeMap::new();
    for (s, ((f, t), own)) in sites.iter().enumerate() {
        let mut row = json!({"f": format!("{f:#x}"), "block": format!("{t:#x}"), "calls": own.len(), "first": own[0]});
        let mut kind = format!("{f:#x}");
        for (operand, name) in ["a", "b"].iter().enumerate() {
            let part = &ran[(2 * s + operand) * samples..(2 * s + operand + 1) * samples];
            let reached = part.iter().map(|r| r.0).max().unwrap_or(0);
            let changed = part.iter().filter(|r| r.1 > 0).count();
            let number = |&i: &usize| [calls[i].a, calls[i].b][operand];
            let numbers: BTreeSet<Number> = own.iter().map(number).collect();
            let from = match flow.from[own[0]][operand] {
                Some(j) => format!("call {j} {:#x}", calls[j].f),
                None => "memory".to_string(),
            };
            let what = match (reached, changed) {
                (0, _) => "unseen",
                (_, 0) => "noise",
                _ => "value",
            };
            kind += &format!(" {name}:{what}");
            if numbers.len() == 1 && own.len() > 1 {
                kind += "(one number)";
            }
            row[*name] = json!({
                "words_reached": reached, "samples_that_change_one": changed,
                "distinct_in_round": numbers.len(), "from": from, "is": what,
            });
        }
        *kinds.entry(kind).or_default() += 1;
        rows.push(row);
    }
    Ok(json!({"samples": samples, "span": span, "kinds": kinds, "sites": rows}))
}

/// Only the walk-like call, without the gathering.
fn walk_only(rax: &mut Rax, f: u64, t: u64, a: Number, b: Number) -> Result<Number> {
    Ok(rax.call(f, t, a, b)?.0)
}

/// For each digit of an operand, which digits of the result change when that
/// digit changes: a row of 48 characters, `.` for none of the three changes,
/// else the number of changes of the operand digit (1 to 3) that change it.
fn digit_map(rax: &mut Rax, f: u64, t: u64, a: Number, b: Number) -> Result<Vec<String>> {
    let base = walk_only(rax, f, t, a, b)?;
    let mut rows = Vec::new();
    for digit in 0..48 {
        let mut count = [0u8; 48];
        for by in 1..4u128 {
            let other = walk_only(rax, f, t, a ^ by << (2 * digit), b)?;
            let x = base ^ other;
            for (j, c) in count.iter_mut().enumerate() {
                *c += (x >> (2 * j) & 3 != 0) as u8;
            }
        }
        let row = count.map(|c| if c == 0 { '.' } else { char::from(b'0' + c) });
        rows.push(row.iter().collect());
    }
    Ok(rows)
}

/// Each step of the first chain on its own numbers: how the digits of the
/// first operand reach the digits of the result, for the walk and for the
/// decoding walk, and the digits of the result that the gathering reads.
fn steps(fixture: &Fixture, calls: &[Call], numbers: usize) -> Result<Value> {
    let found = round_chains(calls);
    let first = found.first().ok_or("no chain")?.0;
    let own: Vec<Number> = found
        .iter()
        .filter(|f| f.0 == first)
        .map(|f| f.1)
        .take(numbers)
        .collect();
    let rows = in_rax(fixture, &own, |rax, &x| {
        let (t, k) = first.walk;
        let (t2, k2) = first.decode;
        let mid = walk_only(rax, WALK, t, x, k)?;
        let out = walk_only(rax, DECODE, t2, mid, k2)?;
        let word = first.word(rax, x)?;
        Ok(json!({
            "x": hex(x), "mid": hex(mid), "out": hex(out), "word": format!("{word:#010x}"),
            "walk": digit_map(rax, WALK, t, x, k)?,
            "decode": digit_map(rax, DECODE, t2, mid, k2)?,
        }))
    })?;
    Ok(json!({"chain": first.text(), "numbers": rows}))
}

/// `g(x, y)` as one of the simple classes, if one fits.
#[derive(Clone, Debug)]
enum Simple {
    Constant(u32),
    Affine(Vec<u32>),
    /// `(±(x ^ mx) ± (y ^ my)) ^ mr` modulo 2^32.
    Sum([bool; 2], [u32; 3]),
    /// Bit k of the result is bit `2 * y_k + x_k` of `gates[k]`.
    Gate([u8; 32]),
    /// `c ^ below(x ^ y ^ m)`: the bits below the lowest bit in which x and
    /// `y ^ m` differ, all 32 if they are equal.
    Below(u32, u32),
    /// `c ^ carries(x ^ y, m)`: the carries of an addition of a constant.
    Carry(u32, u32),
}

/// The carry out of each bit of `x + m`, bit 31 that of the whole sum.
fn carries(x: u32, m: u32) -> u32 {
    (((x as u64 + m as u64) ^ x as u64 ^ m as u64) >> 1) as u32
}

/// `c` and `m` of [`Simple::Carry`] that fit all samples, found from the
/// lowest bit up: the carry out of bit k needs only the bits up to k.
fn fit_carry(samples: &[Sample]) -> Option<(u32, u32)> {
    let mut alive: Vec<(u32, u32)> = vec![(0, 0)];
    for k in 0..32 {
        let low = if k == 31 { u32::MAX } else { (2 << k) - 1 };
        let mut next = Vec::new();
        for &(c, m) in &alive {
            for choice in 0..4u32 {
                let (c, m) = (c | (choice & 1) << k, m | (choice >> 1) << k);
                let fit = |&(x, y, g): &Sample| (c ^ carries(x ^ y, m) ^ g) & low == 0;
                if samples.iter().all(fit) {
                    next.push((c, m));
                }
            }
        }
        next.truncate(4096);
        alive = next;
        if alive.is_empty() {
            return None;
        }
    }
    alive.first().copied()
}

/// The bits below the lowest set bit of d, all bits for 0.
fn below(d: u32) -> u32 {
    !d & d.wrapping_sub(1)
}

/// `c` and `m` of [`Simple::Below`] that fit all samples. A bit of m that no
/// sample fixes is 0.
fn fit_below(samples: &[Sample]) -> Option<(u32, u32)> {
    let first = samples[0].2;
    'c: for k in 0..=32 {
        let c = first ^ (((1u64 << k) - 1) as u32);
        // What the samples say about each bit of m.
        let mut known = [None::<bool>; 32];
        for &(x, y, g) in samples {
            let mask = g ^ c;
            if mask & mask.wrapping_add(1) != 0 {
                continue 'c;
            }
            let d = x ^ y;
            // Below the mask's end m equals d, and at the end it differs.
            let end = mask.count_ones() as usize;
            for (bit, slot) in known.iter_mut().enumerate().take(end + 1) {
                let want = (d >> bit & 1 == 1) != (bit == end);
                if *slot.get_or_insert(want) != want {
                    continue 'c;
                }
            }
        }
        let set = (0..32).filter(|&bit| known[bit] == Some(true));
        return Some((c, set.fold(0, |m, bit| m | 1 << bit)));
    }
    None
}

impl Simple {
    fn eval(&self, x: u32, y: u32) -> u32 {
        match self {
            Simple::Constant(c) => *c,
            Simple::Affine(map) => eval_affine(map, x as u128 | (y as u128) << 32),
            Simple::Sum(neg, m) => sum(*neg, x ^ m[0], y ^ m[1]) ^ m[2],
            Simple::Gate(gates) => (0..32).fold(0, |r, k| {
                let i = (y >> k & 1) << 1 | x >> k & 1;
                r | ((gates[k] >> i) as u32 & 1) << k
            }),
            Simple::Below(c, m) => c ^ below(x ^ y ^ m),
            Simple::Carry(c, m) => c ^ carries(x ^ y, *m),
        }
    }

    fn name(&self) -> String {
        match self {
            Simple::Constant(c) => format!("constant {c:#010x}"),
            Simple::Affine(map) => {
                let x: Vec<String> = map[..32].iter().map(|c| format!("{c:x}")).collect();
                let y: Vec<String> = map[32..64].iter().map(|c| format!("{c:x}")).collect();
                let (c, x, y) = (map[64], x.join(" "), y.join(" "));
                format!("affine c={c:#x} x=[{x}] y=[{y}]")
            }
            Simple::Sum(neg, m) => {
                let sign = if neg[0] { "-" } else { "" };
                let op = if neg[1] { "-" } else { "+" };
                let [mx, my, mr] = *m;
                format!("({sign}(x ^ {mx:#x}) {op} (y ^ {my:#x})) ^ {mr:#x}")
            }
            Simple::Gate(g) => format!("gates {g:x?}"),
            Simple::Below(c, m) => format!("{c:#x} ^ below(x ^ y ^ {m:#x})"),
            Simple::Carry(c, m) => format!("{c:#x} ^ carries(x ^ y, {m:#x})"),
        }
    }
}

fn sum(neg: [bool; 2], a: u32, b: u32) -> u32 {
    let a = if neg[0] { a.wrapping_neg() } else { a };
    let b = if neg[1] { b.wrapping_neg() } else { b };
    a.wrapping_add(b)
}

type Sample = (u32, u32, u32);

/// The simple classes that fit all `samples`, in the order constant, affine,
/// sum, gate.
fn fits(samples: &[Sample]) -> Vec<Simple> {
    let mut found = Vec::new();
    let holds = |f: &Simple| samples.iter().all(|&(x, y, g)| f.eval(x, y) == g);
    let constant = Simple::Constant(samples[0].2);
    if holds(&constant) {
        found.push(constant);
    }
    let rows: Vec<(u128, u32)> = samples
        .iter()
        .map(|&(x, y, g)| (x as u128 | (y as u128) << 32, g))
        .collect();
    if let Some(map) = solve_affine(&rows, 64) {
        found.push(Simple::Affine(map));
    }
    for neg in [[false, false], [false, true], [true, false], [true, true]] {
        if let Some(m) = fit_sum(neg, samples) {
            found.push(Simple::Sum(neg, m));
            break;
        }
    }
    let mut gates = [[None::<u8>; 4]; 32];
    let mut consistent = true;
    for &(x, y, g) in samples {
        for (k, gate) in gates.iter_mut().enumerate() {
            let i = ((y >> k & 1) << 1 | x >> k & 1) as usize;
            let bit = (g >> k & 1) as u8;
            consistent &= *gate[i].get_or_insert(bit) == bit;
        }
    }
    if consistent {
        let table = |g: [Option<u8>; 4]| (0..4).fold(0, |t, i| t | g[i].unwrap_or(0) << i);
        found.push(Simple::Gate(gates.map(table)));
    }
    if let Some((c, m)) = fit_below(samples).filter(|_| found.is_empty()) {
        found.push(Simple::Below(c, m));
    }
    if let Some((c, m)) = fit_carry(samples).filter(|_| found.is_empty()) {
        found.push(Simple::Carry(c, m));
    }
    found
}

/// Masks for one choice of signs that fit all samples, found from the lowest
/// bit up, as in `primitive.rs`.
fn fit_sum(neg: [bool; 2], samples: &[Sample]) -> Option<[u32; 3]> {
    let mut alive: Vec<[u32; 3]> = vec![[0; 3]];
    for k in 0..32 {
        let low = if k == 31 { u32::MAX } else { (2 << k) - 1 };
        let mut next = Vec::new();
        for m in &alive {
            for choice in 0..8u32 {
                let m = [0, 1, 2].map(|i| m[i] | (choice >> i & 1) << k);
                let of = |x: u32, y: u32| sum(neg, x ^ m[0], y ^ m[1]) ^ m[2];
                let fit = |&(x, y, g): &Sample| (of(x, y) ^ g) & low == 0;
                if samples.iter().all(fit) {
                    next.push(m);
                }
            }
        }
        next.sort_unstable();
        next.dedup();
        next.truncate(4096);
        alive = next;
        if alive.is_empty() {
            return None;
        }
    }
    alive.first().copied()
}

/// For the blocks that the round passes to the walk most often: the round's
/// calls decoded with the first decoder, the simple classes that fit them, and
/// the first of these tested on new pairs of the numbers the block saw.
fn walks(fixture: &Fixture, calls: &[Call], blocks: usize, fresh: usize) -> Result<Value> {
    let ((t0, k0), _) = *decoders(calls).first().ok_or("no decoder")?;
    let mut per: BTreeMap<u64, Vec<&Call>> = BTreeMap::new();
    for c in calls.iter().filter(|c| c.f == WALK) {
        per.entry(c.regs[3]).or_default().push(c);
    }
    let mut ranked: Vec<(u64, Vec<&Call>)> = per.into_iter().collect();
    ranked.sort_by_key(|(t, c)| (std::cmp::Reverse(c.len()), *t));
    let decode = |rax: &mut Rax, n: &Number| Ok(rax.call(DECODE, t0, *n, k0)?.1);
    let mut rows = Vec::new();
    for (t, own) in ranked.iter().take(blocks) {
        let numbers: Vec<Number> = own.iter().flat_map(|c| [c.a, c.b, c.out]).collect();
        let words = in_rax(fixture, &numbers, decode)?;
        let samples: Vec<Sample> = words.chunks(3).map(|w| (w[0], w[1], w[2])).collect();
        let found = fits(&samples);
        let names: Vec<String> = found.iter().map(|f| f.name()).collect();
        let mut row = json!({
            "block": format!("{t:#x}"), "calls": own.len(),
            "distinct_x": samples.iter().map(|s| s.0).collect::<BTreeSet<_>>().len(),
            "distinct_y": samples.iter().map(|s| s.1).collect::<BTreeSet<_>>().len(),
            "fits_on_round": names,
        });
        if let Some(f) = found.first() {
            // New pairs: an a and a b that the block saw, in a new combination.
            let mut rng = Rng(*t);
            let pairs: Vec<(Number, Number)> = (0..fresh)
                .map(|_| {
                    let i = rng.below(own.len());
                    let j = rng.below(own.len());
                    (own[i].a, own[j].b)
                })
                .collect();
            let tried = in_rax(fixture, &pairs, |rax, &(a, b)| {
                let (out, _) = rax.call(WALK, *t, a, b)?;
                let [x, y, g] = [a, b, out].map(|n| rax.call(DECODE, t0, n, k0).map(|r| r.1));
                Ok((x?, y?, g?))
            })?;
            let wrong: Vec<&Sample> = tried.iter().filter(|s| f.eval(s.0, s.1) != s.2).collect();
            let text = |s: &&Sample| format!("{:#010x} {:#010x} {:#010x}", s.0, s.1, s.2);
            let (pairs, first) = (tried.len(), wrong.first().map(text));
            row["new_pairs"] = json!({"pairs": pairs, "wrong": wrong.len(), "first_wrong": first});
            let refit = fits(&[samples.clone(), tried.clone()].concat());
            row["fits_on_both"] = json!(refit.iter().map(|f| f.name()).collect::<Vec<_>>());
        }
        rows.push(row);
    }
    Ok(json!({"decoder": {"block": format!("{t0:#x}"), "second": hex(k0)}, "blocks": rows}))
}

/// SplitMix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let z = (self.0 ^ self.0 >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        let z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_sample_sizes_and_mistyped_options_are_refused_before_replay() {
        for args in [
            ["flow", "--samples", "0"],
            ["flow", "--samples", "1"],
            ["flow", "--sample", "4"],
            ["decoders", "--numbers", "0"],
            ["noise", "--samples", "0"],
        ] {
            assert!(Experiment::try_parse_from(["decode"].into_iter().chain(args)).is_err());
        }
        assert!(Experiment::try_parse_from(["decode", "flow", "--samples", "2"]).is_ok());
    }
}
