//! One primitive of the pemvmt engine as a function of two words.
//!
//! The round in `fixtures/engine-round.toml` keeps numbers as 48 two-bit
//! digits in three dwords. Three of the leaf primitives that `devirt detect`
//! finds are used here. `0x14004fcc4` writes a word as a number: bit k
//! becomes the low bit of digit k + 8, and every other bit is 0. `0x14004f974`
//! walks two numbers digit by digit through eight tables under a parameter
//! block `T` and writes a third. `0x14004f488` reads the low bits of digits 8
//! to 39 back into a word. For one `T`, `g(x, y)` is the three in a row.
//!
//! A driver of a few instructions in a page of its own makes the three calls,
//! so that RAX and the crate's machine each run `g` as one program. The
//! numbers and the driver's stack are in the fixture's stack.
//!
//! The manifest is `fixtures/engine-round.toml` unless an argument that ends
//! in `.toml` names another. Each subcommand prints one line of JSON, except
//! `calls` and `influence`, which print text:
//!
//! - `census`: the parameter blocks that the round passes to the walk, and
//!   the digits that it passes.
//! - `calls`: the first 80 calls of the six leaf primitives in the round.
//! - `fit T...`: `g` in RAX on chosen pairs, each class of function with a
//!   formula or a counterexample, and the first class that holds tested on
//!   100,000 fresh pairs (`--pairs N`), 0, all ones and single bits.
//! - `influence T`: how often each input bit changes each result bit.
//! - `symbolic T`: `g` as one term with x and y as variables, its size after
//!   each digit, the term against RAX, and questions to z3. `--larger` asks
//!   one of them again with larger limits.
//! - `states T`: the walk as read in the disassembly, compared with RAX, and
//!   its distinct states after each digit (`--most N`, 10 million by
//!   default). Then a sampled lower bound on the states of any machine that
//!   computes `g` bit by bit (`--prefixes N`).
//!
//! `cargo run --profile fast --example primitive -- fit 0x1403345f0`

use devirt::cpu::Cpu;
use devirt::exec::Executor;
use devirt::fixture::Fixture;
use devirt::lockstep::Lockstep;
use devirt::machine::{Machine, Policy};
use devirt::mem::{Image, Prot};
use devirt::micro::{Micro, Reg};
use devirt::smt::{self, Limits, Proof};
use devirt::term::{Graph, LeafId, Node, TermId};
use devirt::word::BinOp;
use serde_json::json;
use std::collections::BTreeMap;
use std::error::Error;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

/// Writes a word as digits 8 to 39: rcx points to 12 bytes, edx is the word.
const SPREAD: u64 = 0x1_4004_fcc4;
/// The table walk: a in rcx, b in rdx, out in r8, parameter block in r9.
const WALK: u64 = 0x1_4004_f974;
/// Reads the low bits of digits 8 to 39 back into eax.
const GATHER: u64 = 0x1_4004_f488;

/// A page for the driver, where the fixture maps nothing.
const DRIVER: u64 = 0x200_0000;
/// Scratch numbers and the stack of the driver, in the fixture's stack.
const A: u64 = 0xdf_8000;
const B: u64 = 0xdf_8010;
const OUT: u64 = 0xdf_8020;
const STACK: u64 = 0xdf_c000;

/// The pair of inputs that the fixture was recorded with.
const PAIR0: [(&str, u64); 2] = [("a4", 74_060_131), ("a5", 1_628_757_079)];

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let manifest = args
        .iter()
        .find(|a| a.ends_with(".toml"))
        .map_or("fixtures/engine-round.toml", |s| s.as_str());
    let mut fixture = Fixture::load(Path::new(manifest))?;
    for (name, value) in PAIR0 {
        fixture.set(name, value)?;
    }
    let number = |i: usize| -> Result<u64> {
        let text = args.get(i).ok_or("missing argument")?;
        let text = text.trim_start_matches("0x");
        Ok(u64::from_str_radix(text, 16)?)
    };
    match args.first().map(|s| s.as_str()) {
        Some("census") => census(&fixture),
        Some("calls") => calls(&fixture, 80),
        Some("states") => states(&fixture, number(1)?, &args),
        Some("symbolic") => symbolic(&fixture, number(1)?, &args),
        Some("influence") => {
            let rows = influence(&fixture, number(1)?, 400)?;
            for row in rows.as_array().unwrap() {
                println!("{}", row.as_str().unwrap());
            }
            Ok(())
        }
        Some("fit") => {
            let blocks = args[1..].iter().take_while(|a| a.starts_with("0x"));
            for i in 1..=blocks.count() {
                fit(&fixture, number(i)?, &args)?;
            }
            Ok(())
        }
        _ => Err("usage: primitive census|calls|fit T...|influence T|symbolic T|states T".into()),
    }
}

/// Run the round in lockstep and count the parameter blocks of the walk.
fn census(fixture: &Fixture) -> Result<()> {
    let started = Instant::now();
    let mut lockstep = Lockstep::of(fixture)?;
    let mut counts: BTreeMap<u64, u64> = BTreeMap::new();
    // Values of the digits that the round passes to the walk, by digit
    // position group (0 to 7, 8 to 39, 40 to 47) and value.
    let mut digits = [[0u64; 4]; 3];
    // Calls in which 0, 1 or 2 operands look like what the spreading
    // primitive writes: digits 8 to 39 are 0 or 1, all others 0.
    let mut spread_like = [0u64; 3];
    let stop = fixture.manifest.stop;
    let reached = lockstep.run_with(100_000_000, |m| {
        if m.cpu.pc == WALK {
            *counts.entry(m.cpu.reg(Reg::gpr(9))).or_default() += 1;
            let mut like = 0;
            for reg in [Reg::RCX, Reg::RDX] {
                let at = m.cpu.reg(reg);
                let words = (0..3).map(|i| m.mem.load(at + 4 * i, 4).unwrap_or(0));
                let words: Vec<u64> = words.collect();
                let mut plain = true;
                for d in 0..48 {
                    let value = words[d / 16] >> (2 * (d % 16)) & 3;
                    let group = match d {
                        0..8 => 0,
                        8..40 => 1,
                        _ => 2,
                    };
                    digits[group][value as usize] += 1;
                    plain &= value == 0 || group == 1 && value == 1;
                }
                like += plain as usize;
            }
            spread_like[like] += 1;
        }
        m.cpu.pc == stop
    })?;
    if !reached {
        return Err("the round did not end".into());
    }
    let mut ranked: Vec<(u64, u64)> = counts.iter().map(|(&t, &n)| (t, n)).collect();
    ranked.sort_by_key(|&(t, n)| (std::cmp::Reverse(n), t));
    let block = |t: u64| hex(&fixture.image.read(t, 60).unwrap_or_default());
    // Blocks at different addresses can hold the same bytes.
    let mut contents: BTreeMap<String, (u64, Vec<String>)> = BTreeMap::new();
    for (&t, &n) in &counts {
        let entry = contents.entry(block(t)).or_default();
        entry.0 += n;
        entry.1.push(format!("{t:#x}"));
    }
    let mut by_content: Vec<_> = contents.values().collect();
    by_content.sort_by_key(|(n, at)| (std::cmp::Reverse(*n), at.clone()));
    let top_contents: Vec<_> = by_content
        .iter()
        .take(4)
        .map(|(n, at)| json!({"calls": n, "at": at}))
        .collect();
    let top: Vec<_> = ranked
        .iter()
        .take(8)
        .map(|&(t, n)| json!({"T": format!("{t:#x}"), "calls": n, "bytes": block(t)}))
        .collect();
    let out = json!({
        "steps": lockstep.machine.step,
        "calls": counts.values().sum::<u64>(),
        "distinct_T": counts.len(),
        "distinct_contents": contents.len(),
        "input_digit_values": {"digits_0_7": digits[0], "digits_8_39": digits[1], "digits_40_47": digits[2]},
        "calls_with_0_1_2_spread_like_operands": spread_like,
        "top": top,
        "top_contents": top_contents,
        "seconds": started.elapsed().as_secs_f64(),
    });
    println!("{out}");
    Ok(())
}

/// The first calls of the six leaf primitives in the round, with rcx, rdx,
/// r8 and r9, to see how numbers go from one to the next.
fn calls(fixture: &Fixture, most: usize) -> Result<()> {
    const LEAVES: [u64; 6] = [
        GATHER,
        0x1_4004_f65c,
        0x1_4004_f7e8,
        WALK,
        0x1_4004_fb00,
        SPREAD,
    ];
    let mut lockstep = Lockstep::of(fixture)?;
    let mut seen = Vec::new();
    let stop = fixture.manifest.stop;
    lockstep.run_with(100_000_000, |m| {
        let pc = m.cpu.pc;
        if seen.len() < most && LEAVES.contains(&pc) {
            let regs = [Reg::RCX, Reg::RDX, Reg::gpr(8), Reg::gpr(9)].map(|r| m.cpu.reg(r));
            seen.push(format!(
                "{:x} rcx={:x} rdx={:x} r8={:x} r9={:x}",
                pc & 0xffff,
                regs[0],
                regs[1],
                regs[2],
                regs[3]
            ));
        }
        pc == stop
    })?;
    for line in seen {
        println!("{line}");
    }
    Ok(())
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The driver: x in edi and y in esi, the parameter block in rbx. It calls
/// the three primitives and ends with the word in eax.
fn driver() -> Vec<u8> {
    let mut code = Vec::new();
    let imm = |code: &mut Vec<u8>, op: [u8; 2], value: u64| {
        code.extend(op);
        code.extend(value.to_le_bytes());
    };
    let call = |code: &mut Vec<u8>, to: u64| {
        imm(code, [0x48, 0xb8], to); // mov rax, to
        code.extend([0xff, 0xd0]); // call rax
    };
    imm(&mut code, [0x48, 0xb9], A); // mov rcx, A
    code.extend([0x89, 0xfa]); // mov edx, edi
    call(&mut code, SPREAD);
    imm(&mut code, [0x48, 0xb9], B); // mov rcx, B
    code.extend([0x89, 0xf2]); // mov edx, esi
    call(&mut code, SPREAD);
    imm(&mut code, [0x48, 0xb9], A); // mov rcx, A
    imm(&mut code, [0x48, 0xba], B); // mov rdx, B
    imm(&mut code, [0x49, 0xb8], OUT); // mov r8, OUT
    code.extend([0x49, 0x89, 0xd9]); // mov r9, rbx
    call(&mut code, WALK);
    imm(&mut code, [0x48, 0xb9], OUT); // mov rcx, OUT
    call(&mut code, GATHER);
    code
}

/// The fixture's image with the driver, the state at its first instruction,
/// and the address after its last.
fn program(fixture: &Fixture, t: u64) -> Result<(Image, Cpu, u64)> {
    let code = driver();
    let mut image = fixture.image.clone();
    image.map_zero(DRIVER, 0x1000, Prot::CODE);
    image.write(DRIVER, &code).map_err(|a| format!("{a:#x}"))?;
    let mut cpu = fixture.cpu.clone();
    cpu.pc = DRIVER;
    cpu.set(Reg::RSP, STACK);
    cpu.set(Reg::RBX, t);
    Ok((image, cpu, DRIVER + code.len() as u64))
}

/// `g` in RAX's interpreter, one executor for many pairs. Nothing that a call
/// reads is left over from the one before: the spreading primitive clears its
/// 12 bytes, and the walk clears its own before it writes the result.
struct Oracle {
    exec: Executor,
    cpu: Cpu,
    stop: u64,
}

impl Oracle {
    fn new(fixture: &Fixture, t: u64) -> Result<Oracle> {
        let (image, cpu, stop) = program(fixture, t)?;
        Ok(Oracle {
            exec: Executor::new(&image, &cpu)?,
            cpu,
            stop,
        })
    }

    fn g(&mut self, x: u32, y: u32) -> Result<u32> {
        let mut cpu = self.cpu.clone();
        cpu.set(Reg::RDI, x as u64);
        cpu.set(Reg::RSI, y as u64);
        self.exec.set_state(&cpu);
        let mut session = self.exec.start();
        let mut steps = 0;
        while session.pc() != self.stop {
            session.step()?;
            steps += 1;
            if steps > 100_000 {
                return Err("g does not end".into());
            }
        }
        Ok(session.state().reg(Reg::RAX) as u32)
    }
}

/// `g` for many pairs, in several threads.
fn oracle(fixture: &Fixture, t: u64, pairs: &[(u32, u32)], threads: usize) -> Result<Vec<u32>> {
    let chunk = pairs.len().div_ceil(threads).max(1);
    let parts: Vec<std::result::Result<Vec<u32>, String>> = std::thread::scope(|s| {
        let handles: Vec<_> = pairs
            .chunks(chunk)
            .map(|part| {
                s.spawn(move || -> std::result::Result<Vec<u32>, String> {
                    let mut o = Oracle::new(fixture, t).map_err(|e| e.to_string())?;
                    part.iter()
                        .map(|&(x, y)| o.g(x, y).map_err(|e| e.to_string()))
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::new();
    for part in parts {
        out.extend(part?);
    }
    Ok(out)
}

/// Threads for RAX. The machine is shared with other work.
const THREADS: usize = 4;

/// A formula for `g`, from one of the classes that are tried.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Formula {
    Constant(u32),
    Affine(Box<Affine>),
    /// `(±(x ^ mx) ± (y ^ my)) ^ mr` modulo 2^32.
    Sum {
        neg_x: bool,
        neg_y: bool,
        mx: u32,
        my: u32,
        mr: u32,
    },
    /// Bit k of the result is bit `2 * y_k + x_k` of `gates[k]`.
    Gate([u8; 32]),
}

/// `c`, xor `x[i]` for every bit `i` of x that is set, and `y[i]` likewise.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Affine {
    c: u32,
    x: [u32; 32],
    y: [u32; 32],
}

impl Formula {
    fn eval(&self, x: u32, y: u32) -> u32 {
        match self {
            Formula::Constant(c) => *c,
            Formula::Affine(a) => (0..32).fold(a.c, |r, i| {
                let rx = if x >> i & 1 == 1 { a.x[i] } else { 0 };
                let ry = if y >> i & 1 == 1 { a.y[i] } else { 0 };
                r ^ rx ^ ry
            }),
            &Formula::Sum {
                neg_x,
                neg_y,
                mx,
                my,
                mr,
            } => sum(neg_x, neg_y, x ^ mx, y ^ my) ^ mr,
            Formula::Gate(gates) => (0..32).fold(0, |r, k| {
                let i = (y >> k & 1) << 1 | x >> k & 1;
                r | ((gates[k] >> i) as u32 & 1) << k
            }),
        }
    }

    fn text(&self) -> String {
        match self {
            Formula::Constant(c) => format!("{c:#010x}"),
            Formula::Affine(a) => {
                let cols = |v: &[u32; 32]| v.map(|c| format!("{c:08x}")).join(" ");
                let (c, x, y) = (a.c, cols(&a.x), cols(&a.y));
                format!("affine c={c:#010x} x=[{x}] y=[{y}]")
            }
            &Formula::Sum {
                neg_x,
                neg_y,
                mx,
                my,
                mr,
            } => {
                let sign = if neg_x { "-" } else { "" };
                let op = if neg_y { "-" } else { "+" };
                format!("({sign}(x ^ {mx:#010x}) {op} (y ^ {my:#010x})) ^ {mr:#010x}")
            }
            Formula::Gate(gates) => format!("gates {gates:02x?}"),
        }
    }
}

fn sum(neg_x: bool, neg_y: bool, a: u32, b: u32) -> u32 {
    let a = if neg_x { a.wrapping_neg() } else { a };
    let b = if neg_y { b.wrapping_neg() } else { b };
    a.wrapping_add(b)
}

/// One sample: x, y and `g(x, y)` from RAX.
type Sample = (u32, u32, u32);

fn sample_json(s: &Sample) -> serde_json::Value {
    let [x, y, g] = [s.0, s.1, s.2].map(|v| format!("{v:#010x}"));
    json!([x, y, g])
}

/// `g` in RAX for more pairs.
type Ask<'a> = &'a dyn Fn(&[(u32, u32)]) -> Result<Vec<u32>>;

/// Every class in order, each with a formula fitted to `fitting` and tested
/// on `testing`, or a counterexample.
fn classes(
    fitting: &[Sample],
    testing: &[Sample],
    ask: Ask,
) -> Result<(Vec<serde_json::Value>, Option<Formula>)> {
    let mut report = Vec::new();
    let mut winner = None;
    let all: Vec<Sample> = fitting.iter().chain(testing).copied().collect();
    let first_wrong = |f: &Formula| all.iter().find(|s| f.eval(s.0, s.1) != s.2).copied();
    // Constant: two samples that differ.
    let other = all.iter().find(|s| s.2 != all[0].2);
    let why = match other {
        None => json!(all.len()),
        Some(o) => json!([sample_json(&all[0]), sample_json(o)]),
    };
    if other.is_none() {
        winner = Some(Formula::Constant(all[0].2));
    }
    let formula = winner.as_ref().map(Formula::text);
    let holds = winner.is_some();
    report.push(json!({"class": "constant", "holds": holds, "formula": formula, "evidence": why}));

    // One operand: the same x with two values of y, and the other way round.
    let mut rng = Rng(77);
    let mut probes = Vec::new();
    for _ in 0..16 {
        let (x, y1, y2) = (rng.word(), rng.word(), rng.word());
        probes.extend([(x, y1), (x, y2)]);
    }
    for _ in 0..16 {
        let (x1, x2, y) = (rng.word(), rng.word(), rng.word());
        probes.extend([(x1, y), (x2, y)]);
    }
    let values = ask(&probes)?;
    let probe = |i: usize| (probes[i].0, probes[i].1, values[i]);
    let differ = |from: usize| {
        (from..from + 16)
            .map(|n| (probe(2 * n), probe(2 * n + 1)))
            .find(|(p, q)| p.2 != q.2)
    };
    let (on_y, on_x) = (differ(0), differ(16));
    let pair =
        |d: Option<(Sample, Sample)>| d.map(|(p, q)| json!([sample_json(&p), sample_json(&q)]));
    let one = on_x.is_none() || on_y.is_none();
    let why = json!({"same_x_other_y": pair(on_y), "same_y_other_x": pair(on_x)});
    report.push(json!({"class": "one operand", "holds": one, "evidence": why}));
    if one || winner.is_some() {
        return Ok((report, winner));
    }
    let mut found = |name: &str, f: Option<Formula>, why: serde_json::Value| {
        let holds = f.is_some();
        let formula = f.as_ref().map(Formula::text);
        if holds && winner.is_none() {
            winner = f;
        }
        let one = json!({"class": name, "holds": holds, "formula": formula, "evidence": why});
        report.push(one);
    };

    // Affine over GF(2), solved from the fitting samples and tested.
    let affine = solve_affine(fitting);
    let quads = affine_witness(ask)?;
    let (f, why) = match affine {
        Some(f) => match first_wrong(&f) {
            None => (Some(f), json!({"samples": all.len(), "quads": quads})),
            Some(s) => (
                None,
                json!({"fitted_then_wrong": sample_json(&s), "quads": quads}),
            ),
        },
        None => (None, json!({"inconsistent": fitting.len(), "quads": quads})),
    };
    found("affine", f, why);

    // Sums with masks, bit by bit from the lowest.
    let mut sums = Vec::new();
    let mut best = None;
    for (neg_x, neg_y) in [(false, false), (false, true), (true, false), (true, true)] {
        let (fits, died) = fit_sum(neg_x, neg_y, fitting);
        let tested = fits.iter().filter(|f| first_wrong(f).is_none()).count();
        if tested > 0 && best.is_none() {
            best = fits.iter().find(|f| first_wrong(f).is_none()).cloned();
        }
        let wrong = fits.first().and_then(first_wrong).map(|s| sample_json(&s));
        sums.push(json!({
            "neg_x": neg_x, "neg_y": neg_y, "fitted": fits.len(), "tested": tested,
            "no_masks_from_bit": died, "first_fitted_wrong_on": wrong,
        }));
    }
    found("sum with masks", best, json!(sums));

    // One gate for every bit. The lowest bit without one is reported.
    let mut gates = [[None::<u8>; 4]; 32];
    let mut conflict = None;
    'outer: for (k, gate) in gates.iter_mut().enumerate() {
        for s in &all {
            let i = ((s.1 >> k & 1) << 1 | s.0 >> k & 1) as usize;
            let bit = (s.2 >> k & 1) as u8;
            match gate[i] {
                None => gate[i] = Some(bit),
                Some(b) if b == bit => {}
                Some(_) => {
                    let before = all.iter().find(|p| {
                        ((p.1 >> k & 1) << 1 | p.0 >> k & 1) as usize == i
                            && (p.2 >> k & 1) as u8 != bit
                    });
                    conflict = Some((k, *before.unwrap(), *s));
                    break 'outer;
                }
            }
        }
    }
    match conflict {
        Some((k, p, q)) => found(
            "per-bit gate",
            None,
            json!({"bit": k, "pairs": [sample_json(&p), sample_json(&q)]}),
        ),
        None => {
            let table = |g: [Option<u8>; 4]| {
                let bits = g.iter().enumerate();
                bits.fold(0, |t, (i, b)| t | b.unwrap_or(0) << i)
            };
            let gate = Formula::Gate(gates.map(table));
            found("per-bit gate", Some(gate), json!(all.len()))
        }
    }
    Ok((report, winner))
}

/// The affine formula through the samples, if there is one. The unknowns of
/// all 32 result bits are solved at once: 64 input bits and a constant.
fn solve_affine(samples: &[Sample]) -> Option<Formula> {
    let mut rows: Vec<(u128, u32)> = samples
        .iter()
        .map(|&(x, y, g)| (x as u128 | (y as u128) << 32 | 1 << 64, g))
        .collect();
    let mut pivots = Vec::new();
    let mut at = 0;
    for col in 0..65 {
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
    // Free unknowns are 0, so each pivot row gives its unknown.
    let mut value = [0u32; 65];
    for (r, &col) in pivots.iter().enumerate() {
        value[col] = rows[r].1;
    }
    let mut x = [0; 32];
    let mut y = [0; 32];
    x.copy_from_slice(&value[..32]);
    y.copy_from_slice(&value[32..64]);
    let c = value[64];
    Some(Formula::Affine(Box::new(Affine { c, x, y })))
}

/// Quadruples of pairs p, q, r, p ^ q ^ r. For every affine function the four
/// values xor to 0, so one that does not is a counterexample for the whole class.
fn affine_witness(ask: Ask) -> Result<serde_json::Value> {
    let mut rng = Rng(99);
    let mut pairs = Vec::new();
    for _ in 0..8 {
        let p = (rng.word(), rng.word());
        let q = (rng.word(), rng.word());
        let r = (rng.word(), rng.word());
        pairs.extend([p, q, r, (p.0 ^ q.0 ^ r.0, p.1 ^ q.1 ^ r.1)]);
    }
    let values = ask(&pairs)?;
    let mut nonzero = 0;
    let mut first = None;
    for (quad, v) in pairs.chunks(4).zip(values.chunks(4)) {
        let xor = v[0] ^ v[1] ^ v[2] ^ v[3];
        if xor != 0 {
            nonzero += 1;
            if first.is_none() {
                let s = (0..4).map(|i| sample_json(&(quad[i].0, quad[i].1, v[i])));
                let s: Vec<_> = s.collect();
                first = Some(json!({"pairs": s, "xor": format!("{xor:#010x}")}));
            }
        }
    }
    Ok(json!({"quads": 8, "nonzero": nonzero, "first": first}))
}

/// Masks for one choice of signs that fit all samples, found from the lowest
/// bit up: bits 0 to k of the result depend on bits 0 to k of the operands
/// only. Also the bit at which no masks were left, if that happened. At most
/// 4,096 candidates are kept for each bit; a sum has a handful.
fn fit_sum(neg_x: bool, neg_y: bool, samples: &[Sample]) -> (Vec<Formula>, Option<u32>) {
    let mut alive: Vec<(u32, u32, u32)> = vec![(0, 0, 0)];
    for k in 0..32 {
        let low = if k == 31 { u32::MAX } else { (2 << k) - 1 };
        let mut next = Vec::new();
        for &(mx, my, mr) in &alive {
            for choice in 0..8u32 {
                let m = (
                    mx | (choice & 1) << k,
                    my | (choice >> 1 & 1) << k,
                    mr | (choice >> 2 & 1) << k,
                );
                let fits = samples
                    .iter()
                    .all(|s| (sum(neg_x, neg_y, s.0 ^ m.0, s.1 ^ m.1) ^ m.2 ^ s.2) & low == 0);
                if fits {
                    next.push(m);
                }
            }
        }
        next.sort_unstable();
        next.dedup();
        next.truncate(4096);
        if next.is_empty() {
            return (Vec::new(), Some(k));
        }
        alive = next;
    }
    let all = alive.into_iter().map(|(mx, my, mr)| Formula::Sum {
        neg_x,
        neg_y,
        mx,
        my,
        mr,
    });
    (all.collect(), None)
}

/// How often flipping one input bit changes one bit of the result, on random
/// pairs. Row k is result bit k. A character per input bit j: '.' never, '1'
/// to '9' in tenths, '#' always.
fn influence(fixture: &Fixture, t: u64, n: usize) -> Result<serde_json::Value> {
    let mut rng = Rng(5);
    let base: Vec<(u32, u32)> = (0..n).map(|_| (rng.word(), rng.word())).collect();
    let mut pairs = base.clone();
    for j in 0..64 {
        let flip = |&(x, y): &(u32, u32)| {
            if j < 32 {
                (x ^ 1 << j, y)
            } else {
                (x, y ^ 1 << (j - 32))
            }
        };
        pairs.extend(base.iter().map(flip));
    }
    let values = oracle(fixture, t, &pairs, THREADS)?;
    let mut rows = Vec::new();
    for k in 0..32 {
        let mut row = String::new();
        for j in 0..64 {
            if j == 32 {
                row.push(' ');
            }
            let changed = (0..n)
                .filter(|&i| (values[i] ^ values[(j + 1) * n + i]) >> k & 1 == 1)
                .count();
            row.push(match changed {
                0 => '.',
                c if c == n => '#',
                c => char::from(b'0' + (c * 10 / n).clamp(1, 9) as u8),
            });
        }
        rows.push(format!("{k:2} {row}"));
    }
    Ok(json!(rows))
}

/// Classes beyond those asked for: `g(x, y) = h(x) + k(y)` modulo 2^32, and
/// `g(x, y) = h(x) ^ k(y)`, for any h and k. Either holds exactly when the
/// rectangle `g(x1, y1), g(x1, y2), g(x2, y1), g(x2, y2)` always closes, and
/// one that does not is a counterexample for all h and k.
fn separable(fixture: &Fixture, t: u64, n: usize) -> Result<serde_json::Value> {
    let mut rng = Rng(11);
    let mut pairs = Vec::new();
    for _ in 0..n {
        let (x1, x2, y1, y2) = (rng.word(), rng.word(), rng.word(), rng.word());
        pairs.extend([(x1, y1), (x1, y2), (x2, y1), (x2, y2)]);
    }
    let v = oracle(fixture, t, &pairs, THREADS)?;
    let mut out = serde_json::Map::new();
    // What is left over when the rectangle is closed: 0 for every h and k.
    type Defect = fn(&[u32]) -> u32;
    let sum: Defect = |v| {
        v[0].wrapping_sub(v[1])
            .wrapping_sub(v[2].wrapping_sub(v[3]))
    };
    let xor: Defect = |v| v[0] ^ v[1] ^ v[2] ^ v[3];
    for (name, defect) in [("h(x) + k(y)", sum), ("h(x) ^ k(y)", xor)] {
        let open = (0..n).filter(|&i| defect(&v[4 * i..4 * i + 4]) != 0);
        let open: Vec<usize> = open.collect();
        let first = open.first().map(|&i| {
            let one =
                |j: usize| sample_json(&(pairs[i * 4 + j].0, pairs[i * 4 + j].1, v[i * 4 + j]));
            let s: Vec<_> = (0..4).map(one).collect();
            let left = defect(&v[4 * i..4 * i + 4]);
            json!({"pairs": s, "defect": format!("{left:#010x}")})
        });
        let one = json!({"rectangles": n, "open": open.len(), "first": first});
        out.insert(name.into(), one);
    }
    Ok(out.into())
}

/// The walk as read in the disassembly of `0x14004f974`, to count its states
/// fast. It is no evidence by itself: [`states`] first compares it with RAX.
struct Walk {
    /// The eight tables, in the order of their loads.
    tables: [Vec<u32>; 8],
    /// The parameter block: 20 bytes of nibbles, one for each digit, then a
    /// byte for each digit.
    block: Vec<u8>,
}

/// Address and number of dwords of each table.
const TABLES: [(u64, usize); 8] = [
    (0x1_4035_5600, 0x2000),
    (0x1_4035_d800, 0x100),
    (0x1_4035_d600, 0x80),
    (0x1_4035_dc00, 0x100),
    (0x1_4035_e000, 0x2000),
    (0x1_4036_6080, 0x40),
    (0x1_4036_6000, 0x20),
    (0x1_4036_6180, 0x40),
];

/// Digits of the walk, and the first that holds a bit of x or y.
const DIGITS: usize = 40;
const FIRST: usize = 8;

impl Walk {
    fn new(image: &Image, t: u64) -> Result<Walk> {
        let dwords = |(at, n): (u64, usize)| -> Result<Vec<u32>> {
            let bytes = image.read(at, 4 * n).ok_or("table not mapped")?;
            let word = |c: &[u8]| u32::from_le_bytes(c.try_into().unwrap());
            Ok(bytes.chunks(4).map(word).collect())
        };
        let mut tables: [Vec<u32>; 8] = Default::default();
        for (table, &place) in tables.iter_mut().zip(&TABLES) {
            *table = dwords(place)?;
        }
        let block = image.read(t, 20 + DIGITS).ok_or("block not mapped")?;
        Ok(Walk { tables, block })
    }

    /// One digit: the two state words and the digits of a and b, to the new
    /// state words and the digit that is written.
    #[inline(always)]
    fn step(&self, i: usize, s: u32, u: u32, a: u32, b: u32) -> (u32, u32, u32) {
        let t = &self.tables;
        let byte = self.block[i >> 1] as u32;
        let nibble = if i & 1 == 1 { byte >> 1 } else { byte << 3 } & 0x78;
        let index = nibble | a << 2 | b | (s >> 16) & 0x1f80;
        let s2 = t[0][index as usize]
            ^ t[1][(s >> 8 & 0xff) as usize]
            ^ t[2][(s >> 16 & 0x7f) as usize]
            ^ t[3][(s & 0xff) as usize];
        let index = self.block[20 + i] as u32 | (s2 >> 23) & 0x1c0 | (u >> 8) & 0x1e00;
        let u2 = t[4][index as usize]
            ^ t[5][(u >> 6 & 0x3f) as usize]
            ^ t[6][(u >> 12 & 0x1f) as usize]
            ^ t[7][(u & 0x3f) as usize];
        (s2, u2, u2 >> 21 & 3)
    }

    /// The state before the first digit with a bit of x or y.
    fn start(&self) -> (u32, u32) {
        (0..FIRST).fold((0, 0), |(s, u), i| {
            let (s, u, _) = self.step(i, s, u, 0, 0);
            (s, u)
        })
    }

    /// For each table, the entries that differ from the affine function
    /// through entry 0 and the entries at powers of two.
    fn nonaffine(&self) -> Vec<usize> {
        let one = |t: &Vec<u32>| {
            let predict = |i: usize| {
                let bits = (0..usize::BITS).filter(|b| i >> b & 1 == 1);
                bits.fold(t[0], |v, b| v ^ t[1 << b] ^ t[0])
            };
            (0..t.len()).filter(|&i| t[i] != predict(i)).count()
        };
        self.tables.iter().map(one).collect()
    }

    fn g(&self, x: u32, y: u32) -> u32 {
        let (mut s, mut u) = self.start();
        let mut out = 0;
        for k in 0..32 {
            let (s2, u2, digit) = self.step(FIRST + k, s, u, x >> k & 1, y >> k & 1);
            (s, u) = (s2, u2);
            out |= (digit & 1) << k;
        }
        out
    }
}

/// The bits of the state words that a later digit reads: s bits 0 to 28 and
/// u bits 0 to 20. States that agree in them have the same future.
fn relevant(s: u32, u: u32) -> u64 {
    (s as u64 & 0x1fff_ffff) << 21 | u as u64 & 0x1f_ffff
}

/// Distinct states of the walk after each digit, over all digits of x and y.
fn states(fixture: &Fixture, t: u64, args: &[String]) -> Result<()> {
    let started = Instant::now();
    let walk = Walk::new(&fixture.image, t)?;
    // The reading against RAX first.
    let mut rng = Rng(21);
    let mut pairs: Vec<(u32, u32)> = (0..100_000).map(|_| (rng.word(), rng.word())).collect();
    pairs.extend(edge_pairs());
    let values = oracle(fixture, t, &pairs, THREADS)?;
    let wrong = pairs
        .iter()
        .zip(&values)
        .filter(|(p, g)| walk.g(p.0, p.1) != **g)
        .count();
    let mut out = json!({
        "T": format!("{t:#x}"),
        "reading_vs_rax": {"pairs": pairs.len(), "wrong": wrong},
    });
    if wrong > 0 {
        println!("{out}");
        return Err("the reading of the walk is wrong".into());
    }
    let most: usize = match args.iter().position(|a| a == "--most") {
        Some(i) => args.get(i + 1).ok_or("--most N")?.parse()?,
        None => 10_000_000,
    };
    out["affine_tables"] = json!(walk.nonaffine());
    // Values of the digits that the walk writes at positions 8 to 39, of
    // which the gathering primitive reads only the low bit.
    let mut written = [0u64; 4];
    for &(x, y) in &pairs[..1000] {
        let (mut s, mut u) = walk.start();
        for k in 0..32 {
            let (s2, u2, digit) = walk.step(FIRST + k, s, u, x >> k & 1, y >> k & 1);
            (s, u) = (s2, u2);
            written[digit as usize] += 1;
        }
    }
    out["written_digit_values"] = json!(written);
    let mut layer: Vec<(u32, u32)> = vec![walk.start()];
    let mut rows = Vec::new();
    for k in 0..32 {
        let mut next: Vec<(u32, u32)> = Vec::with_capacity(4 * layer.len());
        for &(s, u) in &layer {
            for d in 0..4 {
                let (s2, u2, _) = walk.step(FIRST + k, s, u, d & 1, d >> 1);
                next.push((s2, u2));
            }
        }
        next.sort_unstable();
        next.dedup();
        let mut keys: Vec<u64> = next.iter().map(|&(s, u)| relevant(s, u)).collect();
        keys.sort_unstable();
        keys.dedup();
        let mut s_only: Vec<u32> = next.iter().map(|p| p.0).collect();
        s_only.sort_unstable();
        s_only.dedup();
        let mut u_only: Vec<u32> = next.iter().map(|p| p.1).collect();
        u_only.sort_unstable();
        u_only.dedup();
        rows.push(json!({
            "digit": FIRST + k, "bits_read": k + 1, "states": next.len(),
            "relevant": keys.len(), "s": s_only.len(), "u": u_only.len(),
            "seconds": started.elapsed().as_secs_f64(),
        }));
        layer = next;
        if layer.len() > most || started.elapsed().as_secs() > 60 {
            break;
        }
    }
    out["layers"] = json!(rows);
    let prefixes: usize = match args.iter().position(|a| a == "--prefixes") {
        Some(i) => args.get(i + 1).ok_or("--prefixes N")?.parse()?,
        None => 4096,
    };
    out["classes"] = residuals(&walk, prefixes, 256);
    out["seconds"] = json!(started.elapsed().as_secs_f64());
    println!("{out}");
    Ok(())
}

/// A lower bound on the states of the smallest machine that computes `g` bit
/// by bit from the lowest: after k bits, prefixes whose outputs differ for
/// some continuation need different states. `prefixes` random prefixes are
/// told apart by their outputs on `suffixes` random continuations.
fn residuals(walk: &Walk, prefixes: usize, suffixes: usize) -> serde_json::Value {
    let mut rng = Rng(31);
    let ends: Vec<(u32, u32)> = (0..suffixes).map(|_| (rng.word(), rng.word())).collect();
    let mut rows = Vec::new();
    for k in [1usize, 2, 3, 4, 6, 8, 12, 16, 20, 24, 28, 31] {
        let low = (1u32 << k) - 1;
        // The count after a quarter of the prefixes, to see whether it still
        // grows with them.
        let mut seen = std::collections::HashSet::new();
        let mut quarter = 0;
        for n in 0..prefixes {
            if n == prefixes / 4 {
                quarter = seen.len();
            }
            let (px, py) = (rng.word() & low, rng.word() & low);
            let signature: Vec<u32> = ends
                .iter()
                .map(|&(ex, ey)| walk.g(px | ex & !low, py | ey & !low) & !low)
                .collect();
            seen.insert(signature);
        }
        rows.push(json!({
            "bits_read": k, "prefixes": prefixes, "distinct_futures": seen.len(),
            "after_a_quarter": quarter,
        }));
    }
    json!(rows)
}

/// The head of the walk's loop, which each digit passes once, and the first
/// instruction after the loop.
const HEAD: u64 = 0x1_4004_f9c1;
const AFTER: u64 = 0x1_4004_facf;

/// Resident and peak resident memory of this process, in KiB.
fn memory() -> (u64, u64) {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let field = |name: &str| {
        let line = status.lines().find(|l| l.starts_with(name));
        let value = line.and_then(|l| l.split_whitespace().nth(1));
        value.and_then(|v| v.parse().ok()).unwrap_or(0)
    };
    (field("VmRSS:"), field("VmHWM:"))
}

/// Every node that `roots` need. The crate's own passes number nodes by
/// position, which it does not export, so this follows the operands.
fn cone(g: &Graph, roots: &[TermId]) -> Vec<TermId> {
    let mut seen = vec![false; g.len()];
    let mut todo = roots.to_vec();
    let mut out = Vec::new();
    while let Some(t) = todo.pop() {
        if std::mem::replace(&mut seen[t.index()], true) {
            continue;
        }
        out.push(t);
        g.node(t).for_each_child(|c| todo.push(c));
    }
    out
}

/// Operations and lookups in the cone of `roots`, as `Formula::size_of`
/// counts them, and about how many terms z3 would be given: one for each node,
/// and four for each entry of a table with at most 10 open address bits.
/// `smt::size` is an upper bound and gives more.
fn sizes(g: &Graph, roots: &[TermId]) -> (usize, usize, u64) {
    let (mut operations, mut lookups, mut terms) = (0, 0, 0);
    for t in cone(g, roots) {
        terms += match g.node(t) {
            Node::Load { addr, .. } => {
                lookups += 1;
                let k = g.known(addr);
                match (k.zeros | k.ones).count_zeros() {
                    open @ 0..=10 => 4 << open,
                    _ => 4,
                }
            }
            Node::Const { .. } | Node::Leaf { .. } => 1,
            _ => {
                operations += 1;
                1
            }
        };
    }
    (operations, lookups, terms)
}

/// The walk as a term, built from the reading in [`Walk::step`] with table
/// loads at the addresses in [`TABLES`]. A second way to the same function,
/// for z3 to compare with the lifted code.
fn reading_term(walk: &Walk, g: &mut Graph, x: TermId, y: TermId) -> TermId {
    fn num(g: &mut Graph, v: u64) -> TermId {
        g.constant(32, v)
    }
    fn field(g: &mut Graph, v: TermId, shift: u64, mask: u64) -> TermId {
        let shift = num(g, shift);
        let shifted = g.bin(BinOp::Lshr, v, shift);
        let mask = num(g, mask);
        g.bin(BinOp::And, shifted, mask)
    }
    fn load(g: &mut Graph, table: usize, index: TermId) -> TermId {
        let wide = g.zext(index, 64);
        let two = g.constant(64, 2);
        let offset = g.bin(BinOp::Shl, wide, two);
        let base = g.constant(64, TABLES[table].0);
        let addr = g.bin(BinOp::Add, base, offset);
        g.load(addr, 4)
    }
    fn xor4(g: &mut Graph, v: [TermId; 4]) -> TermId {
        let ab = g.bin(BinOp::Xor, v[0], v[1]);
        let abc = g.bin(BinOp::Xor, ab, v[2]);
        g.bin(BinOp::Xor, abc, v[3])
    }
    fn digit(g: &mut Graph, w: TermId, k: u8) -> TermId {
        let bit = g.extract(w, k, 1);
        g.zext(bit, 32)
    }
    let (s0, u0) = walk.start();
    let (mut s, mut u) = (num(g, s0 as u64), num(g, u0 as u64));
    let mut bits = Vec::new();
    for k in 0..32u8 {
        let i = FIRST + k as usize;
        let byte = walk.block[i >> 1] as u64;
        let nibble = if i & 1 == 1 { byte >> 1 } else { byte << 3 } & 0x78;
        let a = digit(g, x, k);
        let two = num(g, 2);
        let a = g.bin(BinOp::Shl, a, two);
        let b = digit(g, y, k);
        let high = field(g, s, 16, 0x1f80);
        let nibble = num(g, nibble);
        let index = g.bin(BinOp::Or, nibble, a);
        let index = g.bin(BinOp::Or, index, b);
        let index = g.bin(BinOp::Or, index, high);
        let parts = [
            index,
            field(g, s, 8, 0xff),
            field(g, s, 16, 0x7f),
            field(g, s, 0, 0xff),
        ];
        let loads = [0, 1, 2, 3].map(|n| load(g, n, parts[n]));
        let s2 = xor4(g, loads);
        let byte = num(g, walk.block[20 + i] as u64);
        let top = field(g, s2, 23, 0x1c0);
        let mid = field(g, u, 8, 0x1e00);
        let index = g.bin(BinOp::Or, byte, top);
        let index = g.bin(BinOp::Or, index, mid);
        let parts = [
            index,
            field(g, u, 6, 0x3f),
            field(g, u, 12, 0x1f),
            field(g, u, 0, 0x3f),
        ];
        let loads = [0, 1, 2, 3].map(|n| load(g, n + 4, parts[n]));
        let u2 = xor4(g, loads);
        bits.push(g.extract(u2, 21, 1));
        (s, u) = (s2, u2);
    }
    let mut word = bits[31];
    for &bit in bits[..31].iter().rev() {
        word = g.concat(word, bit);
    }
    word
}

/// One question to z3 with its time and memory: is `a` equal to `b` for all
/// x and y? A counterexample is run in RAX by `replay` and both terms are
/// evaluated for it.
fn ask_z3(
    g: &mut Graph,
    what: &str,
    [a, b]: [TermId; 2],
    limits: &Limits,
    replay: &dyn Fn(u32, u32) -> Result<u32>,
) -> Result<serde_json::Value> {
    let (_, peak_before) = memory();
    let (operations, lookups, terms) = sizes(g, &[a, b]);
    let started = Instant::now();
    let proof = smt::prove_equal(g, &[], a, b, limits);
    let seconds = started.elapsed().as_secs_f64();
    let (rss, peak) = memory();
    let answer = match &proof {
        Proof::Proved => json!("proved"),
        Proof::Refuted(values) => {
            let (x, y) = (values[0], values[1]);
            let both = g.eval(&[a, b], &[x, y])?;
            let rax = replay(x as u32, y as u32)?;
            json!({"refuted": {"x": x, "y": y, "a_and_b": both, "g_in_rax": rax}})
        }
        Proof::Unknown(why) => json!({"unknown": why}),
    };
    Ok(json!({
        "question": what,
        "answer": answer,
        "seconds": seconds,
        "cone": {"operations": operations, "lookups": lookups, "smt_terms": terms},
        "limits": {"work": limits.work, "seconds": limits.seconds, "memory_mib": limits.memory, "terms": limits.terms},
        "rss_kib_after": rss,
        "peak_kib_before": peak_before,
        "peak_kib_after": peak,
    }))
}

/// `g` as one term from a run with x and y as variables, its growth digit by
/// digit, a test of it against RAX, and questions to z3.
fn symbolic(fixture: &Fixture, t: u64, args: &[String]) -> Result<()> {
    let started = Instant::now();
    let (image, mut cpu, stop) = program(fixture, t)?;
    // The run follows the inputs of pair 0 of the round. With no condition
    // recorded, the term holds for all others as well.
    let (x0, y0) = (PAIR0[0].1, PAIR0[1].1);
    cpu.set(Reg::RDI, x0);
    cpu.set(Reg::RSI, y0);
    let mut lockstep = Lockstep::new(Arc::new(image), cpu)?;
    lockstep.machine.policy = Policy {
        lookups: true,
        merge: 64,
    };
    lockstep.machine.symbolize_regs("x", &[Reg::RDI], 4)?;
    lockstep.machine.symbolize_regs("y", &[Reg::RSI], 4)?;
    let mut rows = Vec::new();
    let watch = |_: &Micro, m: &Machine| {
        let pc = m.cpu.pc;
        let digits = m.cpu.reg(Reg::gpr(12));
        if pc == HEAD && digits > 0 || pc == AFTER {
            let rsp = m.cpu.reg(Reg::RSP);
            let nodes = m.graph.len();
            let mut state = Vec::new();
            for reg in [Reg::gpr(8), Reg::RBP] {
                state.extend(m.reg_term(reg));
            }
            let mut result = Vec::new();
            for (at, term, _) in m.mem.symbolic_bytes() {
                if (rsp..rsp + 12).contains(&at) {
                    result.push(term);
                }
            }
            let both: Vec<TermId> = state.iter().chain(&result).copied().collect();
            let (operations, lookups, terms) = sizes(&m.graph, &both);
            let (rss, _) = memory();
            rows.push(json!({
                "digit": digits - 1, "graph_nodes": nodes,
                "operations": operations, "lookups": lookups, "smt_terms": terms,
                "state_smt_terms": sizes(&m.graph, &state).2,
                "result_smt_terms": sizes(&m.graph, &result).2,
                "rss_kib": rss, "seconds": started.elapsed().as_secs_f64(),
            }));
        }
    };
    if !lockstep.run_and_watch(stop, 1_000_000, watch)? {
        return Err("g did not end".into());
    }
    let machine = &mut lockstep.machine;
    let steps = machine.step;
    let wide = machine.reg_term(Reg::RAX).ok_or("the result is a number")?;
    let mut result = machine.graph.extract(wide, 0, 32);
    machine.compact(&mut [&mut result]);
    let conditions = machine.constraints().len();
    let counts = machine.counts();
    let graph = &mut machine.graph;
    let support: Vec<String> = graph
        .support([result])
        .iter()
        .map(|&l| graph.leaf_name(l))
        .collect();
    let (operations, lookups, terms) = sizes(graph, &[result]);
    let mut out = json!({
        "T": format!("{t:#x}"),
        "steps": steps,
        "conditions": conditions,
        "lookups_made": counts.lookups,
        "branches_merged": counts.merged,
        "support": support,
        "can_fail": graph.can_fail(result),
        "result": {"graph_nodes": graph.len(), "operations": operations, "lookups": lookups, "smt_terms": terms},
        "growth": rows,
    });
    if conditions > 0 || support.len() != 2 {
        println!("{out}");
        return Err("the term does not hold for all pairs".into());
    }

    // The term against RAX.
    let mut rng = Rng(41);
    let count: usize = match args.iter().position(|a| a == "--pairs") {
        Some(i) => args.get(i + 1).ok_or("--pairs N")?.parse()?,
        None => 10_000,
    };
    let mut pairs: Vec<(u32, u32)> = (0..count).map(|_| (rng.word(), rng.word())).collect();
    pairs.extend(edge_pairs());
    let values = oracle(fixture, t, &pairs, THREADS)?;
    let eval_started = Instant::now();
    let mut wrong = Vec::new();
    for (&(x, y), &g) in pairs.iter().zip(&values) {
        let ours = graph.eval(&[result], &[x as u64, y as u64])?[0];
        if ours != g as u64 {
            wrong.push(sample_json(&(x, y, g)));
        }
    }
    out["eval_vs_rax"] = json!({
        "pairs": pairs.len(), "wrong": wrong.len(), "first_wrong": wrong.first(),
        "seconds": eval_started.elapsed().as_secs_f64(),
    });

    // z3. Bit 0 was never seen to change; the reading of the walk is a
    // second term for all of g.
    let x = graph.leaf_term(LeafId(0));
    let y = graph.leaf_term(LeafId(1));
    let bit0 = graph.extract(result, 0, 1);
    let seen = (values[0] & 1) as u64;
    let constant = graph.constant(1, seen);
    let walk = Walk::new(&fixture.image, t)?;
    let reading = reading_term(&walk, graph, x, y);
    let check = graph.eval(&[reading], &[x0, y0])?[0];
    let mut questions = Vec::new();
    let default = Limits::default();
    let replay = |x: u32, y: u32| Ok(oracle(fixture, t, &[(x, y)], 1)?[0]);
    let what = "bit 0 of g is constant";
    questions.push(ask_z3(graph, what, [bit0, constant], &default, &replay)?);
    let tag = format!("g equals the reading of the walk (value at pair 0: {check:#x})");
    questions.push(ask_z3(graph, &tag, [result, reading], &default, &replay)?);
    // Ten times the work and the terms, three times the time, and more
    // memory for z3, which stays below the process limit of the runs.
    let larger = Limits {
        terms: 20_000_000,
        work: 500_000_000,
        seconds: 180,
        memory: 3072,
        ..Limits::default()
    };
    if args.iter().any(|a| a == "--larger") {
        questions.push(ask_z3(graph, &tag, [result, reading], &larger, &replay)?);
    }
    out["z3"] = json!(questions);
    out["seconds"] = json!(started.elapsed().as_secs_f64());
    println!("{out}");
    Ok(())
}

/// Pairs that are no random words: 0, all ones and single bits.
fn edge_pairs() -> Vec<(u32, u32)> {
    let ones = u32::MAX;
    let mut out = vec![(0, 0), (0, ones), (ones, 0), (ones, ones)];
    for i in 0..32 {
        let b = 1u32 << i;
        out.extend([(b, 0), (0, b), (b, ones), (ones, b)]);
        out.extend((0..32).map(|j| (b, 1u32 << j)));
    }
    out
}

fn fit(fixture: &Fixture, t: u64, args: &[String]) -> Result<()> {
    let fresh: usize = match args.iter().position(|a| a == "--pairs") {
        Some(i) => args.get(i + 1).ok_or("--pairs N")?.parse()?,
        None => 100_000,
    };
    let started = Instant::now();
    let ask = |pairs: &[(u32, u32)]| oracle(fixture, t, pairs, THREADS);
    let samples = |seed: u64, n: usize| -> Result<Vec<Sample>> {
        let mut rng = Rng(seed);
        let pairs: Vec<(u32, u32)> = (0..n).map(|_| (rng.word(), rng.word())).collect();
        let values = ask(&pairs)?;
        let samples = pairs.iter().zip(values).map(|(&(x, y), g)| (x, y, g));
        Ok(samples.collect())
    };
    let fitting = samples(1, 100)?;
    let testing = samples(2, 100)?;
    let (report, winner) = classes(&fitting, &testing, &ask)?;
    let mut out = json!({
        "T": format!("{t:#x}"),
        "fitting_samples": fitting.len(),
        "testing_samples": testing.len(),
        "classes": report,
    });
    if let Some(f) = winner {
        // Fresh pairs from another seed, then the edge cases.
        let mut rng = Rng(3);
        let mut pairs: Vec<(u32, u32)> = (0..fresh).map(|_| (rng.word(), rng.word())).collect();
        let random = pairs.len();
        pairs.extend(edge_pairs());
        let values = ask(&pairs)?;
        let wrong: Vec<_> = pairs
            .iter()
            .zip(&values)
            .filter(|(p, g)| f.eval(p.0, p.1) != **g)
            .map(|(p, g)| sample_json(&(p.0, p.1, *g)))
            .take(5)
            .collect();
        out["winner"] = json!({
            "formula": f.text(),
            "random_pairs": random,
            "edge_pairs": pairs.len() - random,
            "wrong": wrong,
        });
    } else {
        out["beyond"] = separable(fixture, t, 1000)?;
        out["influence"] = influence(fixture, t, 400)?;
    }
    out["seconds"] = json!(started.elapsed().as_secs_f64());
    println!("{out}");
    Ok(())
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

    fn word(&mut self) -> u32 {
        self.next() as u32
    }
}
