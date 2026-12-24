//! The order program in two protected builds, one of them captured twice: by an
//! earlier tool, which needed a stand-in for the stack and for a marker, and by
//! `devirt capture`, which needs neither.
//!
//! The orders and their quotes were recorded by earlier tools of this project,
//! the quotes from the unprotected program (see fulfillment/README.md). The
//! formulas are compared with the C++ source of the program, which appears only
//! here.

use devirt::capture::Capture;
use devirt::explore::{Explorer, Options, Side};
use devirt::fixture::Fixture;
use devirt::lockstep::Lockstep;
use devirt::show;
use devirt::slice::{Follow, Recording, Slice};
use devirt::smt::{self, Answer, Limits};
use devirt::term::{Graph, NoRom, TermId};
use devirt::word::{BinOp, TerOp, UnOp};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const BUILDS: [&str; 3] = ["checkout-raw", "checkout-packed", "checkout-capture"];

/// Instructions for the mixed order. The third build has one more than the
/// second, because the marker at the end is the real one.
const STEPS: [u64; 3] = [403_518, 411_826, 411_827];

/// Positions in the order and in the quote.
const CREDIT: usize = 4;
const APPLIED: usize = 5;
const DUE: usize = 6;

fn orders() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../fulfillment/orders")
}

fn words(path: &Path) -> Vec<u64> {
    let bytes = std::fs::read(path).unwrap();
    let word = |b: &[u8]| u64::from_le_bytes(b.try_into().unwrap());
    bytes.chunks(8).map(word).collect()
}

fn order(name: &str) -> Vec<u64> {
    words(&orders().join(format!("{name}.bin")))
}

fn quote(name: &str) -> Vec<u64> {
    words(&orders().join(format!("{name}.out")))
}

/// Names of the files with an ending.
fn names(ending: &str) -> Vec<String> {
    let files = std::fs::read_dir(orders()).unwrap();
    let names = files.map(|f| f.unwrap().file_name().into_string().unwrap());
    let mut out: Vec<String> = names
        .filter_map(|n| n.strip_suffix(ending).map(String::from))
        .collect();
    out.sort();
    out
}

fn fixture(build: &str, inputs: &[u64]) -> Fixture {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("fixtures/{build}.toml"));
    let mut fixture = Fixture::load(&path).unwrap();
    fixture.set_values(inputs);
    fixture
}

fn explorer(build: &str) -> Explorer {
    explorer_of(build, true)
}

fn explorer_of(build: &str, limits: bool) -> Explorer {
    let options = Options {
        threads: 4,
        limits,
        ..Options::default()
    };
    Explorer::new(&fixture(build, &order("mixed")), options).unwrap()
}

/// Outputs and number of instructions in RAX.
fn replay(build: &str, inputs: &[u64]) -> (Vec<u64>, u64) {
    let fixture = fixture(build, inputs);
    let mut run = Lockstep::of(&fixture).unwrap();
    assert!(run.run(fixture.manifest.stop, 2_000_000).unwrap());
    let terms = fixture.results(&mut run.machine).unwrap();
    let values = terms.iter().map(|&t| run.machine.graph.as_const(t));
    let values = values.map(|v| v.expect("the inputs are numbers"));
    (values.collect(), run.machine.step)
}

/// An order for which two terms differ.
fn refute(g: &mut Graph, given: &[TermId], a: TermId, b: TermId) -> Vec<u64> {
    let same = g.bin(BinOp::Eq, a, b);
    let mut wanted = given.to_vec();
    wanted.push(g.un(UnOp::Not, same));
    match smt::solve_near(g, &wanted, &order("mixed"), &Limits::default()) {
        Answer::Sat(order) => order,
        other => panic!("{other:?}"),
    }
}

/// The program that was protected, for the path of the mixed order: lines 1, 2
/// and 4 ship, 1 and 3 are short of stock, 1 and 4 have a discount, the parcel
/// weighs more than 2 kg and goes express.
fn mixed_path(order: &[u64]) -> [u64; 7] {
    let line = |i: usize| &order[5 + 5 * (i - 1)..][..5];
    let (price, requested, stock, grams) = (0, 1, 2, 3);
    let a = line(1)[price] * line(1)[stock];
    let b = line(2)[price] * line(2)[requested];
    let d = line(4)[price] * line(4)[requested];
    let savings = (a + 4) / 8 + (d + 4) / 8;
    let weight = line(1)[grams] * line(1)[stock]
        + line(2)[grams] * line(2)[requested]
        + line(4)[grams] * line(4)[requested];
    let missing = line(1)[requested] - line(1)[stock] + line(3)[requested] - line(3)[stock];
    let freight = 995 + 175 * ((weight - 1001) / 1000);
    let credit = order[CREDIT];
    let due = a + b + d - savings + freight - credit;
    [a + b + d, savings, weight, missing, freight, credit, due]
}

#[test]
fn thirty_orders() {
    let cases = names(".out");
    assert_eq!(cases.len(), 30);
    std::thread::scope(|scope| {
        for (part, build) in (0..3).flat_map(|p| BUILDS.map(|b| (p, b))) {
            let mine = cases.iter().skip(part).step_by(3);
            scope.spawn(move || {
                for name in mine {
                    assert_eq!(replay(build, &order(name)).0, quote(name), "{build} {name}");
                }
            });
        }
    });
}

/// The formulas come from the mixed order alone. Twelve other orders take the
/// same path.
#[test]
fn formulas_predict_orders_on_the_same_path() {
    let held_out: Vec<String> = names(".out")
        .into_iter()
        .filter(|n| n.starts_with("holdout"))
        .collect();
    assert_eq!(held_out.len(), 12);
    for (build, steps) in BUILDS.into_iter().zip(STEPS) {
        let e = explorer(build);
        let mut fields = 0;
        for name in &held_out {
            let order = order(name);
            let (outputs, n) = e.predict(0, &order).expect("the same path");
            assert_eq!(n, steps);
            for (i, (&ours, &recorded)) in outputs.iter().zip(&quote(name)).enumerate() {
                assert_eq!(ours, recorded, "{build} {name}: {}", e.outputs[i]);
                fields += 1;
            }
            assert_eq!(outputs, mixed_path(&order), "{name}");
        }
        assert_eq!(fields, 84);
        // Others are known to take another path, so nothing is claimed there.
        for other in ["guest", "remote", "credit", "stock", "bulk", "empty"] {
            assert_eq!(e.predict(0, &order(other)), None, "{other}");
        }
    }
}

/// Decisions and formulas of all builds are the same terms, although they run
/// different instructions.
#[test]
fn all_builds_compute_the_same() {
    let [raw, packed, captured] = BUILDS.map(explorer);
    assert!(raw.trails[0].assumed.is_empty());
    for e in [&packed, &captured] {
        let assumed = &e.trails[0].assumed;
        assert!(assumed.keys().all(|n| n.starts_with("Cpuid")));
        assert!(!assumed.is_empty());
    }
    let mut graph = Graph::new(Arc::new(NoRom));
    let names = raw.inputs.iter().map(|v| v.name.as_str());
    let words: Vec<TermId> = names.map(|n| graph.input(n, 64)).collect();
    let mut terms = |e: &Explorer| {
        let trail = &e.trails[0];
        let decisions = trail.decisions.iter().map(|c| c.term);
        let roots: Vec<TermId> = trail.outputs.iter().copied().chain(decisions).collect();
        let mut new = graph.import(&e.graph, &roots, |_, leaf| words[leaf.0 as usize]);
        let decisions = new.split_off(trail.outputs.len());
        (new, decisions)
    };
    let (raw_outputs, mut raw_decisions) = terms(&raw);
    // The raw build also asks a question that nothing depends on.
    let decoy = raw_decisions.remove(1);
    for e in [&packed, &captured] {
        let (outputs, decisions) = terms(e);
        assert_eq!(raw_outputs, outputs);
        assert_eq!(raw_decisions, decisions);
    }
    assert_eq!(show::line(&graph, decoy), "~member[31:31]");
}

/// Every decision is turned round, or z3 shows that no order accepted by the
/// program does it. The region itself accepts others, for which there is
/// another side in each case.
#[test]
fn every_decision_has_another_side_or_a_reason() {
    let [raw, packed, captured] = BUILDS;
    let cases = [
        (raw, true, 24, 4),
        (packed, true, 23, 3),
        (captured, true, 23, 3),
        (packed, false, 23, 0),
    ];
    for (build, limits, count, never) in cases {
        let mut e = explorer_of(build, limits);
        let sides = e.turn(0).unwrap();
        assert_eq!(sides.len(), count);
        let mut turned = 0;
        for (i, side) in sides.iter().enumerate() {
            let decision = show::line(&e.graph, e.trails[0].decisions[i].term);
            println!("{build} {i}: {decision}: {side:?}");
            match side {
                Side::Trail(t) => {
                    let trail = &e.trails[*t];
                    // `turn` has compared the run with RAX and with the
                    // conditions. The formulas have to say the same.
                    let (outputs, steps) = e.predict(*t, &trail.inputs).unwrap();
                    assert_eq!((outputs, steps), replay(build, &trail.inputs));
                    turned += 1;
                }
                Side::Never => {}
                Side::NoTrail { why, .. } | Side::Unknown(why) => panic!("{decision}: {why}"),
            }
        }
        assert_eq!((turned, sides.len() - turned), (count - never, never));
    }
}

/// Nothing tells the explorer to look at credit. The rule comes from turning
/// the last decision of the mixed order.
#[test]
fn the_credit_rule() {
    for build in BUILDS {
        let mut e = explorer(build);
        let last = e.trails[0].decisions.len() - 1;
        let sides = e.turn_some(0, &[last]).unwrap();
        let [Side::Trail(other)] = sides[..] else {
            panic!("{sides:?}");
        };
        let rule = e.rule(0, other).expect("only this decision differs");
        println!("{build}: if {}", show::line(&e.graph, rule.decision));
        println!("  due = {}", show::line(&e.graph, rule.outputs[DUE]));

        // applied = min(credit, net) and due = freight + max(net - credit, 0).
        let [subtotal, savings] = [0, 1].map(|i| rule.outputs[i]);
        let freight = rule.outputs[4];
        let credit = e.inputs[CREDIT].term;
        let g = &mut e.graph;
        let net = g.bin(BinOp::Sub, subtotal, savings);
        let more = g.bin(BinOp::Ult, net, credit);
        let applied = g.ter(TerOp::Ite, more, net, credit);
        let zero = g.constant(64, 0);
        let rest = g.bin(BinOp::Sub, net, credit);
        let rest = g.ter(TerOp::Ite, more, zero, rest);
        let due = g.bin(BinOp::Add, freight, rest);
        let limits = Limits::default();
        for (i, claim) in [(APPLIED, applied), (DUE, due)] {
            let proof = smt::prove_equal(g, &[rule.given], rule.outputs[i], claim, &limits);
            assert!(proof.is_proved(), "{build} {i}: {proof:?}");
        }
        // Credit that pays for freight as well is another rule.
        let total = g.bin(BinOp::Add, net, freight);
        let more = g.bin(BinOp::Ult, total, credit);
        let rest = g.bin(BinOp::Sub, total, credit);
        let wrong = g.ter(TerOp::Ite, more, zero, rest);
        let against = refute(g, &[rule.given], rule.outputs[DUE], wrong);
        let ours = e.eval(&rule.outputs, &against);
        assert_eq!(replay(build, &against).0, ours, "RAX sides with the rule");
        assert_ne!(e.eval(&[wrong], &against)[0], ours[DUE]);

        // One cent less than the net price, all of it, and one cent more.
        let probes: Vec<String> = names(".bin")
            .into_iter()
            .filter(|n| n.contains("-probe"))
            .collect();
        assert_eq!(probes.len(), 39);
        let results = std::thread::scope(|scope| {
            let run = |part: usize| {
                let mine = probes.iter().skip(part).step_by(4);
                let results = mine.map(|n| (n, replay(build, &order_of(n))));
                results.collect::<Vec<_>>()
            };
            let handles: Vec<_> = (0..4).map(|p| scope.spawn(move || run(p))).collect();
            let results = handles.into_iter().flat_map(|h| h.join().unwrap());
            results.collect::<Vec<_>>()
        });
        let mut capped = 0;
        for (name, (outputs, steps)) in results {
            let order = order_of(name);
            assert_eq!(e.eval(&[rule.given], &order), [1], "{name}");
            assert_eq!(e.eval(&rule.outputs, &order), outputs, "{build} {name}");
            let below = e.eval(&[rule.decision], &order) == [1];
            assert_eq!(steps, e.trails[if below { 0 } else { other }].steps);
            assert_eq!(below, name.ends_with("-1"), "{name}");
            capped += !below as usize;
        }
        assert_eq!(capped, 26);
    }

    fn order_of(name: &str) -> Vec<u64> {
        order(name)
    }
}

/// A slice contains every input that the formulas or decisions use, and its
/// instructions give the same results when everything else is random.
#[test]
fn slices_hold_what_the_formulas_use() {
    let mut formulas = Vec::new();
    for build in BUILDS {
        let e = explorer(build);
        let trail = &e.trails[0];
        let used = |roots: Vec<TermId>| -> BTreeSet<String> {
            let leaves = e.graph.support(roots);
            let names = leaves.iter().map(|l| e.inputs[l.0 as usize].name.clone());
            names.collect()
        };
        let mut decisions: Vec<TermId> = trail.decisions.iter().map(|c| c.term).collect();
        decisions.extend(&trail.outputs);
        let [by_formulas, by_all] = [used(trail.outputs.clone()), used(decisions)];

        let fixture = fixture(build, &order("mixed"));
        let recording = Recording::new(&fixture, 1_000_000).unwrap();
        assert_eq!(recording.len() as u64, trail.steps);
        let slices = Follow::ALL.map(|follow| recording.slice(follow));
        for slice in &slices {
            let place = &fixture.manifest.input[0];
            let inputs: BTreeSet<String> = slice.start.of(place).into_keys().collect();
            let (count, all) = (slice.len(), recording.len());
            let follow = slice.follow;
            println!(
                "{build} {follow:?}: {count} of {all} instructions, {} operations, {} inputs",
                slice.operations,
                inputs.len()
            );
            assert!(inputs.is_superset(&by_formulas), "{follow:?}");
            let with_decisions = matches!(follow, Follow::Conditions | Follow::Everything);
            assert!(!with_decisions || inputs.is_superset(&by_all), "{follow:?}");
            for seed in 0..3 {
                recording.check(slice, seed).unwrap();
            }
        }
        let within = |a: Follow, b: Follow| {
            let [a, b] = [a, b].map(|f| slices.iter().find(|s| s.follow == f).unwrap());
            a.kept.iter().zip(&b.kept).all(|(a, b)| !a || *b)
        };
        assert!(within(Follow::Formulas, Follow::Conditions));
        assert!(within(Follow::Formulas, Follow::Data));
        assert!(within(Follow::Conditions, Follow::Everything));
        assert!(within(Follow::Data, Follow::Everything));

        // Without one of its instructions the result is another one. The few
        // that can go change nothing for this order.
        let find = |s: &Slice| s.follow == Follow::Formulas;
        let mut slice = slices.into_iter().find(find).unwrap();
        let kept: Vec<usize> = (0..recording.len()).filter(|&i| slice.kept[i]).collect();
        let mut missed = 0;
        for &step in kept.iter().step_by(kept.len() / 30) {
            slice.kept[step] = false;
            missed += recording.check(&slice, 7).is_ok() as usize;
            slice.kept[step] = true;
        }
        assert!(missed <= 3, "{missed}");
        formulas.push(slice.operations);
    }
    assert!(formulas.iter().all(|&n| n == 56), "{formulas:?}");
}

/// Run the packed program from its start once more. It gives the file that the
/// fixture uses, as long as the installed libraries are the same, and the
/// program itself prints the quote that the replays give.
///
/// This takes a minute, and the file depends on this computer.
#[test]
#[ignore]
fn a_new_capture_is_the_same() {
    let lab = Path::new(env!("CARGO_MANIFEST_DIR")).join("../fulfillment");
    let recorded = fixture("checkout-capture", &order("mixed"));
    let input = std::fs::read(lab.join("mixed.txt")).unwrap();
    let program = lab.join("checkout.protected");
    let start = recorded.manifest.start;
    // It executes 470 million instructions until then.
    let capture = Capture::new(&program, input, start, 1_000_000_000).unwrap();
    assert_eq!(capture.cpu.differences(&recorded.cpu), []);
    let [new, old] = [&capture.image, &recorded.image].map(|image| image.pages());
    assert_eq!(new.len(), old.len());
    let changed = new.iter().zip(&old).filter(|(a, b)| a != b);
    let changed: Vec<u64> = changed.map(|(a, _)| a.0).collect();
    assert!(changed.is_empty(), "{changed:x?}");
    let end = capture.finish().unwrap();
    let [subtotal, savings, grams, missing, freight, applied, due] =
        quote("mixed").try_into().unwrap();
    let expected = format!(
        "subtotal={subtotal} savings={savings} grams={grams} backordered={missing} \
         freight={freight} applied={applied} due={due}\n"
    );
    assert_eq!(String::from_utf8_lossy(&end.stdout), expected);
    assert_eq!(end.status, "exit code 0");
}

/// Changes to the formulas that have to be noticed.
#[test]
fn altered_formulas_fail() {
    let mut e = explorer("checkout-raw");
    let trail = e.trails[0].clone();
    let given: Vec<TermId> = trail.decisions.iter().map(|c| c.term).collect();
    let g = &mut e.graph;
    let [subtotal, savings, freight, due] = [0, 1, 4, DUE].map(|i| trail.outputs[i]);
    let credit = e.inputs[CREDIT].term;
    let net = g.bin(BinOp::Sub, subtotal, savings);
    let total = g.bin(BinOp::Add, net, freight);
    let right = g.bin(BinOp::Sub, total, credit);
    let limits = Limits::default();
    assert!(smt::prove_equal(g, &given, due, right, &limits).is_proved());
    let one = g.constant(64, 1);
    let without_freight = g.bin(BinOp::Sub, net, credit);
    let without_savings = g.bin(BinOp::Add, right, savings);
    let off_by_one = g.bin(BinOp::Add, right, one);
    let negative = g.un(UnOp::Neg, right);
    let wrong = [without_freight, without_savings, off_by_one, negative];
    for claim in wrong {
        let order = refute(&mut e.graph, &given, due, claim);
        let (outputs, steps) = replay("checkout-raw", &order);
        assert_eq!(e.predict(0, &order), Some((outputs.clone(), steps)));
        assert_ne!(e.eval(&[claim], &order)[0], outputs[DUE]);
    }
}
