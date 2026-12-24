//! What a fixture executes, before any translation of ours is involved.
//!
//! Runs a fixture in RAX alone, lifts each distinct instruction to SMIR once
//! and counts the shapes of the operations. Shows what `lift` has to support.
//!
//! ```sh
//! cargo run --example census -- fixtures/fibonacci.toml n=10
//! ```

use devirt::exec::Executor;
use devirt::fixture::Fixture;
use rax::smir::{LiftContext, SmirLifter, SourceArch, X86_64Lifter};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let usage = "usage: census MANIFEST [INPUT=NUMBER|INPUT=@FILE]...";
    let path = args.next().ok_or(usage)?;
    let mut fixture = Fixture::load(Path::new(&path))?;
    for arg in args {
        let (name, value) = arg.split_once('=').ok_or("an input is NAME=VALUE")?;
        match value.strip_prefix('@') {
            Some(file) => fixture.set_bytes(name, &std::fs::read(file)?)?,
            None => fixture.set(name, value.parse()?)?,
        }
    }

    let mut exec = Executor::new(&fixture.image, &fixture.cpu)?;
    let mut seen: HashMap<u64, u64> = HashMap::new();
    let begun = std::time::Instant::now();
    let mut steps = 0u64;
    let mut run = exec.start();
    while run.pc() != fixture.manifest.stop {
        *seen.entry(run.pc()).or_default() += 1;
        run.step()?;
        steps += 1;
    }
    let time = begun.elapsed().as_secs_f64();
    let (speed, addresses) = (steps as f64 / time / 1e6, seen.len());
    println!("{steps} steps, {addresses} addresses, {speed:.2} M steps/s");

    // Shape -> number of addresses, number of executions, one example.
    let mut shapes: BTreeMap<String, (u64, u64, String)> = BTreeMap::new();
    for (&pc, &count) in &seen {
        let mut bytes = Vec::new();
        let mut byte = [0];
        while bytes.len() < 15 && run.read(pc + bytes.len() as u64, &mut byte).is_ok() {
            bytes.push(byte[0]);
        }
        let mut context = LiftContext::new(SourceArch::X86_64);
        let lifted = X86_64Lifter::new().lift_insn(pc, &bytes, &mut context);
        let (shape, len) = match &lifted {
            Err(e) => (format!("ERROR {}", strip(&format!("{e:?}"))), 15),
            Ok(l) => {
                let mut ops: Vec<String> = l
                    .ops
                    .iter()
                    .map(|o| match &o.x86_hint {
                        None => strip(&format!("{:?}", o.kind)),
                        Some(h) => format!("{} <{h:?}>", strip(&format!("{:?}", o.kind))),
                    })
                    .collect();
                let flow = strip(&format!("{:?}", l.control_flow));
                if flow != "Fallthrough" {
                    ops.push(format!("=> {flow}"));
                }
                (ops.join("; "), l.bytes_consumed)
            }
        };
        let entry = shapes.entry(shape).or_insert((0, 0, String::new()));
        entry.0 += 1;
        entry.1 += count;
        let used = bytes.iter().take(len);
        let hex: String = used.map(|b| format!("{b:02x}")).collect();
        let example = format!("{pc:#x} {hex}");
        if entry.2.is_empty() || example < entry.2 {
            entry.2 = example;
        }
    }
    for (shape, (addresses, count, example)) in shapes {
        println!("{addresses:6} {count:9} {example:45} {shape}");
    }
    Ok(())
}

/// Remove what does not matter for the shape: numbers and register names.
fn strip(text: &str) -> String {
    let mut out = String::new();
    let mut word = String::new();
    for c in text.chars().chain([' ']) {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
            continue;
        }
        if !word.is_empty() {
            out.push_str(match word.as_str() {
                "Rax" | "Rbx" | "Rcx" | "Rdx" | "Rsi" | "Rdi" | "Rbp" | "R8" | "R9" | "R10"
                | "R11" | "R12" | "R13" | "R14" | "R15" => "r",
                w if w.starts_with(|c: char| c.is_ascii_digit()) => "#",
                w => w,
            });
            word.clear();
        }
        if !c.is_whitespace() {
            out.push(c);
        }
    }
    out
}
