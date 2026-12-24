//! Lockstep over the recorded fixtures.
//!
//! The step counts and results were recorded by earlier tools of this project
//! (see devirt.md and the fixture READMEs) and appear only here. After every
//! instruction the translation is compared with RAX, so a run that ends has no
//! differences.

use devirt::fixture::Fixture;
use devirt::lockstep::Lockstep;
use std::path::{Path, PathBuf};

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("..")
}

fn fixture(name: &str) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/{name}.toml"));
    Fixture::load(&path).unwrap()
}

/// What a run ended with.
struct Run {
    steps: u64,
    lockstep: Lockstep,
}

/// Replay a fixture to its end. With `symbolic`, the named inputs are
/// variables, and at the end every term is compared with the numbers.
fn replay(fixture: &Fixture, symbolic: &[&str]) -> Run {
    let mut lockstep = Lockstep::of(fixture).unwrap();
    for name in symbolic {
        let place = fixture.input(name).unwrap();
        place.symbolize(&mut lockstep.machine).unwrap();
    }
    let begun = std::time::Instant::now();
    match lockstep.run(fixture.manifest.stop, 20_000_000) {
        Ok(true) => {}
        Ok(false) => panic!("{} does not end", fixture.manifest.name),
        Err(e) => panic!("{}: {e}", fixture.manifest.name),
    }
    let (steps, time) = (lockstep.machine.step, begun.elapsed().as_secs_f64());
    lockstep.compare_memory().unwrap();
    let audited = lockstep.machine.audit().unwrap();
    println!(
        "{} {symbolic:?}: {steps} steps, {:.2} M steps/s, {} constraints, {} nodes, {audited} terms",
        fixture.manifest.name,
        steps as f64 / time / 1e6,
        lockstep.machine.constraints().len(),
        lockstep.machine.graph.len(),
    );
    // The packed build also uses values from outside: CPUID and the clock.
    assert!(audited > 0 || symbolic.is_empty());
    Run { steps, lockstep }
}

fn output(fixture: &Fixture, run: &mut Run, name: &str) -> Vec<u8> {
    let place = fixture.output(name).unwrap();
    place.read(&mut run.lockstep.machine).unwrap()
}

fn word(bytes: &[u8]) -> u64 {
    let mut all = [0; 8];
    all[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(all)
}

#[test]
fn factorial() {
    for (n, result, steps) in [(5, 120, Some(24)), (6, 720, None)] {
        let mut f = fixture("factorial");
        f.set("n", n).unwrap();
        for symbolic in [&[][..], &["n"]] {
            let mut run = replay(&f, symbolic);
            assert_eq!(word(&output(&f, &mut run, "result")), result);
            assert!(steps.is_none_or(|s| s == run.steps));
        }
    }
}

const FIBONACCI: [(u64, u64, u64); 8] = [
    (0, 0, 30_166),
    (1, 1, 50_918),
    (2, 1, 73_465),
    (5, 5, 141_106),
    (10, 55, 253_841),
    (11, 89, 276_388),
    (20, 6765, 479_311),
    (93, 12_200_160_415_121_876_738, 2_125_242),
];

#[test]
fn fibonacci() {
    for (n, result, steps) in FIBONACCI {
        let mut f = fixture("fibonacci");
        f.set("n", n).unwrap();
        let mut run = replay(&f, &[]);
        assert_eq!(word(&output(&f, &mut run, "result")), result);
        assert_eq!(run.steps, steps);
    }
}

#[test]
fn fibonacci_with_a_symbolic_argument() {
    let mut f = fixture("fibonacci");
    f.set("n", 10).unwrap();
    let mut run = replay(&f, &["n"]);
    assert_eq!(word(&output(&f, &mut run, "result")), 55);
    assert_eq!(run.steps, 253_841);
    // The marker stores at address n, so the only condition is n == 10.
    assert_eq!(run.lockstep.machine.constraints().len(), 1);
}

fn checkout(build: &str, order: &str, symbolic: &[&str]) -> Run {
    let mut f = fixture(build);
    let path = |ext| repository().join(format!("fulfillment/orders/{order}.{ext}"));
    f.set_bytes("order", &std::fs::read(path("bin")).unwrap())
        .unwrap();
    let mut run = replay(&f, symbolic);
    let expected = std::fs::read(path("out")).unwrap();
    assert_eq!(output(&f, &mut run, "quote"), expected, "{build} {order}");
    run
}

#[test]
fn checkout_raw() {
    assert_eq!(checkout("checkout-raw", "mixed", &[]).steps, 403_518);
}

#[test]
fn checkout_packed() {
    assert_eq!(checkout("checkout-packed", "mixed", &[]).steps, 411_826);
}

/// One condition for each decision that the program makes about the order. The
/// recorded list has 25, because it counts the test of `member` for line 4 as
/// well, which the one for line 1 has decided already.
#[test]
fn checkout_with_a_symbolic_order() {
    let run = checkout("checkout-raw", "mixed", &["order"]);
    assert_eq!(run.steps, 403_518);
    assert_eq!(run.lockstep.machine.constraints().len(), 24);
}

/// The packed build makes one decision less about the order, because it has no
/// decoy, and two about what CPUID returned.
#[test]
fn checkout_packed_with_a_symbolic_order() {
    let run = checkout("checkout-packed", "mixed", &["order"]);
    assert_eq!(run.steps, 411_826);
    assert_eq!(run.lockstep.machine.constraints().len(), 25);
}

fn engine(symbolic: &[&str]) -> Run {
    let mut f = fixture("engine-round");
    f.set("a4", 74_060_131).unwrap();
    f.set("a5", 1_628_757_079).unwrap();
    let mut run = replay(&f, symbolic);
    assert_eq!(run.steps, 8_045_655);
    assert_eq!(word(&output(&f, &mut run, "status")), 1);
    assert_eq!(word(&output(&f, &mut run, "word")), 0);
    let expected = std::fs::read(repository().join("pemvmt/pair0/baseline/obj.bin")).unwrap();
    assert_eq!(output(&f, &mut run, "object"), expected);
    run
}

#[test]
fn engine_round() {
    engine(&[]);
}

/// The path depends on every bit of the two words, and on nothing else.
#[test]
fn engine_round_with_symbolic_words() {
    let run = engine(&["a4", "a5"]);
    let conditions = run.lockstep.machine.constraints();
    let graph = &run.lockstep.machine.graph;
    assert_eq!(conditions.len(), 64);
    assert!(conditions.iter().all(|c| graph.width(c.term) == 1));
}
