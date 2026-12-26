//! AArch64 programs from their first instruction to exported source.
//!
//! The program in `fixtures/aarch64-quote.s` prices an order with a bytecode
//! interpreter. [`quote`] says the same in Rust. It was written from the
//! assembler source, and every result here is compared with it.

use devirt::capture::{Capture, to_elf};
use devirt::detect::{self, Function};
use devirt::devirtualize::{self, Program, Strategy, devirtualize};
use devirt::explore::{self, Explorer, Side};
use devirt::fixture::{Fixture, Manifest, hex};
use devirt::formula::{self, Formula};
use devirt::mem::Isa;
use devirt::micro::{Family, Reg};
use devirt::model::{self, Origin, To, recover};
use devirt::slice::{Follow, Recording};
use devirt::{ReplayOptions, replay};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::ops::RangeInclusive;
use std::path::Path;
use std::process::{Command, Stdio};

const IMAGE: &str = include_str!("../fixtures/aarch64-quote.hex");
const SHA256: &str = "7a4e5e3fae6cfae78a96d5d330d352f07554fa63aad8fdb6d2995b3b2d57b027";

/// The call of the interpreter and where it returns to.
const START: u64 = 0x40_1350;
const STOP: u64 = 0x40_1354;

/// The order that the runs below start from: quantity, price and membership.
const ORDER: [u64; 3] = [12, 1999, 1];

/// Where the program has its functions.
const INTERPRET: u64 = 0x40_1370;
const DISPATCH: u64 = 0x40_13a0;
const SUBSTITUTE: u64 = 0x40_14f0;

/// The inputs and outputs, and what the manifest says besides.
const PLACES: &str = r#"
[[input]]
name = "order"
mem = 0x4025f0
size = 24
field = [
    { name = "quantity", at = 0, min = 1, max = 1000 },
    { name = "price", at = 8, min = 1, max = 1_000_000 },
    { name = "member", at = 16, max = 1 },
]

[[output]]
name = "quote"
mem = 0x402610
size = 16
field = [{ name = "total", at = 0 }, { name = "digest", at = 8 }]
"#;

/// What the program finds in its registers when it calls the interpreter, and
/// a stack.
const SETUP: &str = r#"
nzcv = 0

[registers]
x0 = 0x4025f0
x1 = 0x402610
sp = 0x7f0000

[[map]]
start = 0x7e0000
len = 0x10000
why = "stack"
"#;

fn unhex(text: &str) -> Vec<u8> {
    let digits: Vec<u8> = text.bytes().filter(u8::is_ascii_hexdigit).collect();
    let byte = |pair: &[u8]| {
        let pair = std::str::from_utf8(pair).unwrap();

        u8::from_str_radix(pair, 16).unwrap()
    };

    digits.chunks(2).map(byte).collect()
}

fn image() -> Vec<u8> {
    let image = unhex(IMAGE);
    assert_eq!(hex(&Sha256::digest(&image)), SHA256);

    image
}

/// The region between two addresses of an image, with the rest of a manifest
/// as text.
fn region(image: &[u8], [start, stop]: [u64; 2], rest: &str) -> Manifest {
    let hash = hex(&Sha256::digest(image));

    toml::from_str(&format!(
        "name = \"quote\"\nabout = \"\"\nelf = \"quote\"\nsha256 = \"{hash}\"\n\
         start = {start}\nstop = {stop}\n{rest}"
    ))
    .unwrap()
}

/// The interpreter alone, called with an order.
fn fixture(order: [u64; 3]) -> Fixture {
    let image = image();
    let manifest = region(&image, [START, STOP], &format!("{SETUP}{PLACES}"));
    let mut fixture = Fixture::from_bytes(manifest, Path::new("quote.toml"), &image).unwrap();
    fixture.try_set_values(&order).unwrap();

    fixture
}

fn standard_input(order: [u64; 3]) -> Vec<u8> {
    order.iter().flat_map(|word| word.to_le_bytes()).collect()
}

fn mix(mut digest: u64, value: u64) -> u64 {
    for byte in (value as u32).to_le_bytes() {
        let index = digest as u8 ^ byte;
        let entry = index.wrapping_mul(167).wrapping_add(91);
        digest = digest.rotate_right(8) ^ u64::from(entry);
    }

    digest
}

fn fold(left: u64, right: u64) -> u64 {
    const MULTIPLIERS: [u32; 4] = [0x9e37_79b1, 0x85eb_ca77, 0xc2b2_ae3d, 0x27d4_eb2f];
    const ORDER: [usize; 16] = [7, 2, 13, 8, 0, 11, 5, 14, 10, 3, 15, 4, 9, 1, 12, 6];
    let lanes = [left, left >> 32, right, right >> 32].map(|lane| lane as u32);
    let products: Vec<u32> = (0..4)
        .map(|i| lanes[i].wrapping_mul(MULTIPLIERS[i]))
        .collect();
    let sums = [0, 2].map(|i| {
        let [low, high] = [products[i], products[i + 1]].map(u64::from);
        let forward = high << 32 | low;
        let swapped = low << 32 | high;

        forward.wrapping_add(swapped >> 13)
    });
    let bytes: Vec<u8> = sums.iter().flat_map(|sum| sum.to_le_bytes()).collect();
    let shuffled = ORDER.map(|i| bytes[i]);

    (0..4)
        .map(|i| {
            let word: [u8; 4] = shuffled[4 * i..][..4].try_into().unwrap();
            let mixed = lanes[i] ^ u32::from_le_bytes(word);

            u64::from(mixed) * u64::from(MULTIPLIERS[i])
        })
        .fold(0, u64::wrapping_add)
}

/// Total and digest.
fn quote([quantity, price, member]: [u64; 3]) -> [u64; 2] {
    let mut percent = 0;
    if quantity >= 10 {
        percent += 5;
    }
    if member >= 1 {
        percent += 3;
    }
    let all = price.wrapping_mul(quantity);
    let savings = all.wrapping_mul(percent) / 100;
    let total = all.wrapping_sub(savings);
    let digest = mix(mix(0, quantity), total);

    [total, fold(digest, total)]
}

/// How many instructions the interpreter takes.
fn steps([quantity, _, member]: [u64; 3]) -> u64 {
    // Each rule that applies has two more instructions of bytecode.
    384 + 22 * u64::from(quantity >= 10) + 22 * u64::from(member >= 1)
}

/// One order for each way through the bytecode.
const ORDERS: [[u64; 3]; 4] = [ORDER, [3, 1999, 1], [12, 1999, 0], [3, 1999, 0]];

/// Orders that no recovery has seen, with the largest and the smallest numbers.
const OTHERS: [[u64; 3]; 6] = [
    [9, 1_000_000, 1],
    [10, 1, 0],
    [1000, 1_000_000, 1],
    [1, 1, 0],
    [257, 65_537, 0],
    [u64::MAX, u64::MAX, u64::MAX],
];

/// The program runs from its first instruction, reads an order and writes the
/// quote. Its state in the middle is a fixture like any other.
#[test]
fn a_program_is_captured_and_its_snapshot_replayed() {
    let capture = Capture::from_bytes(
        Path::new("quote"),
        image(),
        standard_input(ORDER),
        START,
        1_000_000,
    )
    .unwrap();
    // As many as there are in front of the call.
    assert_eq!(capture.instructions, 12);

    let snapshot = to_elf(&capture.image, START);
    let registers: String = Family::Aarch64
        .registers()
        .filter(|&register| capture.cpu.reg(register) != 0)
        .map(|register| format!("\"{register}\" = {:#x}\n", capture.cpu.reg(register)))
        .collect();
    let flags = capture.cpu.nzcv();
    let setup = format!("nzcv = {flags:#x}\n[registers]\n{registers}{PLACES}");
    let manifest = region(&snapshot, [START, STOP], &setup);
    let fixture = Fixture::from_bytes(manifest, Path::new("quote.toml"), &snapshot).unwrap();
    assert_eq!(fixture.values(), ORDER);
    assert_eq!(fixture.cpu.differences(&capture.cpu), []);

    let report = replay(&fixture, &ReplayOptions::default()).unwrap();
    let end = capture.finish().unwrap();

    let [total, digest] = quote(ORDER);
    assert_eq!(report.instructions, steps(ORDER));
    let words = ["total", "digest"].map(|name| report.words[name]);
    assert_eq!(words, [total, digest]);
    assert_eq!(end.status, "exit code 0");
    let printed = String::from_utf8(end.stdout).unwrap();
    assert_eq!(printed, format!("{total}\n{digest}\n"));
}

#[test]
fn every_way_through_the_bytecode_is_replayed() {
    let options = ReplayOptions {
        unknown: vec!["order".into()],
        ..ReplayOptions::default()
    };

    for order in ORDERS.into_iter().chain(OTHERS) {
        let mut fixture = fixture(ORDER);
        fixture.set_values(&order);
        let report = replay(&fixture, &options).unwrap();

        let words = ["total", "digest"].map(|name| report.words[name]);
        assert_eq!(words, quote(order), "{order:?}");
        assert_eq!(report.instructions, steps(order), "{order:?}");
        assert!(report.terms_compared_with_numbers > 0);
    }
}

/// One run gives the formula for all orders that take the same way.
#[test]
fn a_formula_agrees_with_other_orders() {
    let fixture = fixture(ORDER);
    let options = formula::Options::default();
    let formula = Formula::of(&fixture, &options).unwrap();
    assert!(formula.others().is_empty(), "{:?}", formula.others());
    assert!(formula.counts.lookups >= 8 && formula.counts.merged == 2);

    let mut orders: Vec<Vec<u64>> = OTHERS.map(|order| order.to_vec()).to_vec();
    let mut state = 7;
    orders.extend((0..20).map(|_| formula.random_inputs(&mut state)));
    let checks = formula.check(&fixture, &orders, options.threads).unwrap();

    assert_eq!(checks.len(), orders.len());
    let mut same_way = 0;
    for check in &checks {
        assert!(!check.contradicts(), "{check:?}");
        same_way += usize::from(check.violated.is_empty());
        let order: [u64; 3] = check.inputs[..].try_into().unwrap();
        assert_eq!(check.steps, steps(order));
        let takes_the_same = order[0] >= 10 && order[2] >= 1;
        assert_eq!(check.violated.is_empty(), takes_the_same, "{check:?}");
        if takes_the_same {
            assert_eq!(formula.eval(&check.inputs).0, quote(order));
        }
    }
    assert!((3..checks.len()).contains(&same_way), "{same_way}");
}

/// The solver finds an order for the other side of each rule.
#[test]
fn both_rules_can_be_turned() {
    let mut explorer = Explorer::new(&fixture(ORDER), explore::Options::default()).unwrap();
    let decisions = explorer.trails[0].decisions.clone();
    let is_rule = |i: &usize| decisions[*i].pc == decisions[0].pc;
    let rules: Vec<usize> = (0..decisions.len()).filter(is_rule).collect();
    assert_eq!(rules.len(), 2);

    let sides = explorer.turn_some(0, &rules).unwrap();

    let mut found = Vec::new();
    for side in sides {
        let Side::Trail(trail) = side else {
            panic!("{side:?}");
        };
        let trail = &explorer.trails[trail];
        let order: [u64; 3] = trail.inputs[..].try_into().unwrap();
        assert_eq!(explorer.eval(&trail.outputs, &order), quote(order));
        assert_eq!(trail.steps, steps(order));
        found.push([order[0] >= 10, order[2] >= 1]);
    }
    assert_eq!(found, [[false, true], [true, false]]);
}

#[test]
fn slices_give_the_same_outputs() {
    let recording = Recording::new(&fixture(ORDER), 1_000_000).unwrap();
    assert_eq!(recording.len() as u64, steps(ORDER));
    let mut lengths = Vec::new();

    for follow in [
        Follow::Formulas,
        Follow::Conditions,
        Follow::Data,
        Follow::Everything,
    ] {
        let slice = recording.slice(follow);
        for seed in 1..=4 {
            recording.check(&slice, seed).unwrap();
        }
        lengths.push(slice.len());
    }

    // The interpreter around the calculation is gone.
    assert!(lengths.is_sorted(), "{lengths:?}");
    assert!(lengths[0] * 10 < recording.len(), "{lengths:?}");
}

#[test]
fn the_dispatcher_and_the_table_function_are_found() {
    let report = detect::detect(&fixture(ORDER), &detect::Options::default()).unwrap();

    assert_eq!(report.dispatchers.len(), 1, "{:?}", report.dispatchers);
    let dispatcher = &report.dispatchers[0];
    assert_eq!(
        (dispatcher.function, dispatcher.site, dispatcher.targets),
        (INTERPRET, DISPATCH, 11)
    );
    let is_substitute = |f: &&Function| f.entry == SUBSTITUTE;
    let substitute = report.primitives.iter().find(is_substitute).unwrap();
    assert_eq!((substitute.calls, substitute.lookups), (8, 8));
    assert_eq!((substitute.shortest, substitute.longest), (8, 8));
}

fn recovered(cases: &[[u64; 3]], checks: &[[u64; 3]]) -> Program {
    let all = |orders: &[[u64; 3]]| orders.iter().map(|order| order.to_vec()).collect();
    let options = devirtualize::Options {
        cases: all(cases),
        checks: all(checks),
        ..devirtualize::Options::default()
    };
    let recovery = devirtualize(&fixture(ORDER), &options).unwrap();

    assert_eq!(recovery.strategy, Strategy::Guarded);
    assert_eq!(recovery.sample.outputs, quote(ORDER));
    for (run, order) in recovery.cases.iter().zip(cases) {
        assert_eq!(run.outputs, quote(*order));
    }
    for (run, order) in recovery.checks.iter().zip(checks) {
        assert_eq!(run.outputs, quote(*order));
        assert_eq!(run.instructions, steps(*order));
    }

    recovery.program
}

/// A program for all four ways, compared with orders it was not made from.
#[test]
fn the_recovered_program_gives_the_same_quotes() {
    let program = recovered(&ORDERS[1..], &OTHERS);

    for order in ORDERS.into_iter().chain(OTHERS) {
        assert_eq!(program.evaluate(&order).unwrap(), quote(order));
    }

    // One way alone does not answer for the others.
    let one = recovered(&[], &[]);
    assert_eq!(one.evaluate(&ORDER).unwrap(), quote(ORDER));
    for order in &ORDERS[1..] {
        assert!(one.evaluate(order).is_err(), "{order:?}");
    }
}

/// Feed text to a command that reads its program from standard input.
fn run_source(command: &mut Command, source: &str) {
    let mut child = command
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    input.write_all(source.as_bytes()).unwrap();
    drop(input);

    let done = child.wait_with_output().unwrap();
    let errors = String::from_utf8_lossy(&done.stderr);
    assert!(done.status.success(), "{errors}");
}

/// The compiler puts nothing but the executable into the build directory.
#[test]
fn the_exported_rust_gives_the_same_quotes() {
    let module = recovered(&ORDERS[1..], &[]).rust_source();
    let checks: String = ORDERS
        .into_iter()
        .chain(OTHERS)
        .map(|order| {
            let expected = quote(order);

            format!("    assert_eq!(quote::evaluate(&{order:?}), Some(vec!{expected:?}));\n")
        })
        .collect();
    let source = format!("mod quote {{\n{module}\n}}\n\nfn main() {{\n{checks}}}\n");
    let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let name = format!("aarch64-quote{}", std::env::consts::EXE_SUFFIX);
    let executable = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);

    run_source(
        Command::new(compiler)
            .args(["--edition=2024", "--crate-name=aarch64_quote", "-o"])
            .arg(&executable)
            .arg("-"),
        &source,
    );
    let run = Command::new(executable).output().unwrap();

    assert!(run.status.success(), "{run:?}");
}

#[test]
#[ignore = "requires Node.js with ES modules and BigInt"]
fn the_exported_javascript_gives_the_same_quotes() {
    let program = recovered(&ORDERS[1..], &[]);
    let mut source = program.javascript_source();
    for order in ORDERS.into_iter().chain(OTHERS) {
        let numbers = |words: &[u64]| {
            let words: Vec<String> = words.iter().map(|word| format!("{word}n")).collect();

            words.join(", ")
        };
        let [inputs, expected] = [&order[..], &quote(order)].map(numbers);
        source += &format!(
            "\nif (evaluate([{inputs}]).join() !== [{expected}].join()) {{\n    \
             throw new Error(\"{inputs}\");\n}}\n"
        );
    }

    run_source(Command::new("node").arg("--input-type=module"), &source);
}

/// Multiplies x0 and x1 by adding, one bit of x0 in each round.
const PRODUCT: [u32; 9] = [
    0xd280_0002, // mov x2, #0
    0xb400_00c0, // cbz x0 to the last mov
    0x3600_0040, // tbz w0, #0, over the next one
    0x8b01_0042, // add x2, x2, x1
    0xd37f_f821, // lsl x1, x1, #1
    0xd341_fc00, // lsr x0, x0, #1
    0xb5ff_ff80, // cbnz x0 to the tbz
    0xaa02_03e0, // mov x0, x2
    0xd503_201f, // nop
];

fn product(a: u64, b: u64) -> Fixture {
    const BASE: u64 = 0x1_0000;
    const REGISTERS: &str = r#"
nzcv = 0

[[input]]
name = "a"
reg = ["x0"]
size = 8

[[input]]
name = "b"
reg = ["x1"]
size = 8

[[output]]
name = "product"
reg = ["x0"]
size = 8
"#;
    let code: Vec<u8> = PRODUCT.iter().flat_map(|word| word.to_le_bytes()).collect();
    let stop = BASE + code.len() as u64 - 4;
    let manifest = region(&code, [BASE, stop], REGISTERS);
    let path = Path::new("product.toml");
    let mut fixture = Fixture::from_flat_in(Isa::Aarch64, manifest, path, &code, BASE).unwrap();
    fixture.set_values(&[a, b]);

    fixture
}

/// The loop is recovered for every input: which ways there are from its head,
/// and what each does.
#[test]
fn a_loop_with_branches_is_recovered() {
    let model = recover(&product(11, 13), &model::Options::default()).unwrap();
    let bits: RangeInclusive<u64> = 0..=63;
    let numbers: Vec<u64> = [0, 1, 11, 0xffff_ffff, u64::MAX]
        .into_iter()
        .chain(bits.step_by(21).map(|bit| 1 << bit | 5))
        .collect();

    assert!(model.head.is_some());
    // The lowest bit is set or not, and there are others or not.
    let ends = model.from_head.iter().filter(|path| path.to == To::Stop);
    assert_eq!((model.from_head.len(), ends.count()), (4, 2));

    for &a in &numbers {
        for &b in &numbers {
            let outcome = model.run(&[a, b], 64).unwrap();
            assert_eq!(outcome.outputs, [a.wrapping_mul(b)], "{a} * {b}");
            let report = replay(&product(a, b), &ReplayOptions::default()).unwrap();
            assert_eq!(report.words["product"], a.wrapping_mul(b), "{a} * {b}");
            assert_eq!(report.instructions, outcome.steps, "{a} * {b}");
        }

        // From the head with any state, in RAX and in the model.
        let state: Vec<u64> = (0..model.state.len() as u32)
            .map(|i| a.rotate_left(17 * i))
            .collect();
        let found = model.replay(Origin::Head, &state, |_| 0).unwrap();
        assert_eq!(found, model.follow(Origin::Head, &state), "{state:x?}");
    }
}

/// The whole recovery in one command, with the image in a pipe.
#[test]
fn the_command_line_recovers_from_a_new_capture() {
    let input = Path::new(env!("CARGO_TARGET_TMPDIR")).join("aarch64-quote-order");
    std::fs::write(&input, standard_input(ORDER)).unwrap();
    let mut child = Command::new(env!("CARGO_BIN_EXE_devirt"))
        .args(["run", "-", "--capture", "--format", "compact"])
        .args(["--start", "0x401350", "--stop", "0x401354"])
        .args(["--input", "quantity=@0x4025f0"])
        .args(["--input", "price=@0x4025f8"])
        .args(["--input", "member=@0x402600"])
        .args(["--output", "total=@0x402610"])
        .args(["--output", "digest=@0x402618"])
        .args(["--range", "quantity=1..=1000"])
        .args(["--range", "price=1..=1000000"])
        .args(["--range", "member=0..=1"])
        .args(["--case", "quantity=3"])
        .args(["--case", "member=0"])
        .args(["--case", "quantity=3,member=0"])
        .args(["--check", "quantity=1000,price=1000000"])
        .arg("--stdin")
        .arg(&input)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut pipe = child.stdin.take().unwrap();
    pipe.write_all(&image()).unwrap();
    drop(pipe);
    let output = child.wait_with_output().unwrap();

    assert!(output.status.success(), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["startup"]["program_sha256"], SHA256);
    assert_eq!(report["startup"]["instructions"], 12);
    assert_eq!(report["setup"]["architecture"], "aarch64");
    let sp = &report["setup"]["registers"][Reg::SP.to_string()];
    assert!(sp.as_str().is_some_and(|sp| sp.starts_with("0x")), "{sp}");
    let [total, digest] = quote(ORDER);
    assert_eq!(report["outputs"][0]["value"], total);
    assert_eq!(report["outputs"][1]["value"], digest);
    for (run, order) in report["cases"].as_array().unwrap().iter().zip(&ORDERS[1..]) {
        assert_eq!(run["outputs"], serde_json::json!(quote(*order)));
    }
    let check = &report["checks"][0]["outputs"];
    assert_eq!(*check, serde_json::json!(quote([1000, 1_000_000, 1])));
}
