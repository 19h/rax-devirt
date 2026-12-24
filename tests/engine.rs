//! The engine round as one formula, and the parts of the engine found from a
//! run.
//!
//! The inputs, step counts and addresses that these tests expect were recorded
//! by earlier tools of this project (devirt.md, "A second engine", findings
//! F14, F15 and F16) and appear only here.

use devirt::detect::{self, Function};
use devirt::fixture::Fixture;
use devirt::formula::{self, Formula};
use devirt::machine::Why;
use devirt::smt::{self, Limits};
use std::path::Path;

fn fixture(name: &str) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/{name}.toml"));
    Fixture::load(&path).unwrap()
}

/// Dword pair 0 of the reference input.
const BASELINE: [u64; 2] = [0x046a_1163, 0x6114_dc57];

fn engine() -> Fixture {
    let mut fixture = fixture("engine-round");
    fixture.set_values(&BASELINE);
    fixture
}

/// Instructions of a round, a model from devirt.md that this checks again.
fn steps(a4: u64, a5: u64) -> u64 {
    8_044_383 + 72 * a4.count_ones() as u64 + 32 * a5.count_ones() as u64
}

/// The gate of the engine round: one run with both inputs as variables gives
/// the 776-byte object, the status and the word for other inputs, under 388
/// assumptions that hold for all 75. That is a test of them and no proof.
#[test]
fn one_run_gives_the_round_for_75_inputs() {
    let fixture = engine();
    let options = formula::Options::default();
    let mut formula = Formula::of(&fixture, &options).unwrap();
    assert_eq!(formula.steps, steps(BASELINE[0], BASELINE[1]));
    assert!(formula.others().is_empty(), "{:?}", formula.others());
    // As many as the earlier lift merged (F16).
    assert_eq!(formula.counts.merged, 12_512);

    let [a4, a5] = BASELINE;
    let mut cases = vec![vec![a4, a5], vec![a4 + 1, a5], vec![a4, a5 + 1]];
    for pair in [
        [0, 0],
        [0xffff_ffff, 0xffff_ffff],
        [1, 0],
        [0x8000, 0],
        [0x8000_0000, 0],
        [0, 1],
        [0, 0x8000],
        [0, 0x8000_0000],
    ] {
        cases.push(pair.to_vec());
    }
    let mut state = 75;
    cases.extend((0..64).map(|_| formula.random_inputs(&mut state)));
    assert_eq!(cases.len(), 75);
    let checks = formula.check(&fixture, &cases, options.threads).unwrap();
    for check in &checks {
        let [a4, a5] = check.inputs[..] else {
            unreachable!()
        };
        assert_eq!(check.steps, steps(a4, a5), "{a4:#x} {a5:#x}");
        assert_eq!(check.failed, None, "{check:?}");
        assert!(check.wrong.is_empty(), "{check:?}");
        assert!(check.violated.is_empty(), "{check:?}");
    }

    // Not one of the assumptions is proved. Each depends on so many tables
    // that its question is too large to be put to z3.
    let limits = Limits::default();
    let least = formula.assumptions.iter();
    let least = least.map(|a| smt::size(&formula.graph, &[a.about.term]));
    let least = least.min().unwrap();
    assert!(least > limits.terms as u64, "{least} terms can be put");
    assert_eq!(formula.prove(&limits, options.threads), 0);
    let kinds = [
        (Why::Branch, 286, 0),
        (Why::StoreAddress, 22, 0),
        (Why::LoadAddress, 80, 0),
    ];
    assert_eq!(formula.kinds(), kinds);
    println!("{} instructions, {:?}", formula.steps, formula.counts);
    println!("operations and lookups: {:?}", formula.size());
    println!("the smallest question about an assumption has {least} terms");
}

fn entries(list: &[Function]) -> Vec<u64> {
    list.iter().map(|f| f.entry).collect()
}

/// The six leaf primitives and the dispatcher, found from what the run does
/// and not from their addresses.
#[test]
fn the_detector_finds_the_primitives_and_the_dispatcher() {
    let report = detect::detect(&engine(), &detect::Options::default()).unwrap();
    let primitives = [
        0x1_4004_f488,
        0x1_4004_f65c,
        0x1_4004_f7e8,
        0x1_4004_f974,
        0x1_4004_fb00,
        0x1_4004_fcc4,
    ];
    assert_eq!(entries(&report.primitives), primitives);
    assert!(report.but_for_conditions.is_empty());
    let calls: u64 = report.primitives.iter().map(|f| f.calls).sum();
    assert_eq!(calls, 3_158);
    // With the call instructions, as counted before.
    assert_eq!(report.in_primitives() + calls, 8_021_631);
    for f in &report.primitives[1..5] {
        let each = if f.entry == 0x1_4004_fb00 {
            3_404
        } else {
            2_839
        };
        assert_eq!((f.shortest, f.longest), (each, each), "{:#x}", f.entry);
        assert!(f.lookups > 0 && f.merged == 0, "{f:?}");
    }
    for f in [&report.primitives[0], &report.primitives[5]] {
        assert!(f.lookups == 0 && f.merged > 0, "{f:?}");
    }
    let dispatchers = report.dispatchers;
    assert_eq!(dispatchers.len(), 1, "{dispatchers:?}");
    let d = &dispatchers[0];
    assert_eq!(
        (d.function, d.site, d.calls, d.targets),
        (0x1_4004_ae10, 0x1_4004_af81, 69, 58)
    );
}

/// VMProtect's handlers are no functions that are called and return, and
/// the plain builds have no engine.
#[test]
fn the_detector_finds_nothing_in_the_other_builds() {
    for name in [
        "fibonacci",
        "fibonacci-ret",
        "checkout-packed",
        "checkout-capture",
        "checkout-raw",
        "factorial",
    ] {
        let report = detect::detect(&fixture(name), &detect::Options::default()).unwrap();
        assert!(
            report.primitives.is_empty(),
            "{name}: {:?}",
            report.primitives
        );
        let others = report.but_for_conditions;
        assert!(others.is_empty(), "{name}: {others:?}");
        assert!(
            report.dispatchers.is_empty(),
            "{name}: {:?}",
            report.dispatchers
        );
    }
}
