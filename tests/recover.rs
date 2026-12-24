//! Loops: what is recovered from the protected Fibonacci and from the native
//! factorial, compared with a specification, with RAX and with the recorded
//! results. Every specification is also altered, and must then fail.

use devirt::fixture::Fixture;
use devirt::lockstep::Lockstep;
use devirt::model::{Model, Options, Origin, To, recover};
use devirt::segment::{Loc, Segment, State};
use devirt::smt::{Answer, Limits, Proof, prove_equal, solve};
use devirt::summary::{after_round, summarize};
use devirt::term::{Graph, TermId};
use devirt::word::{BinOp, UnOp};
use std::path::Path;

fn fixture(name: &str, n: u64) -> Fixture {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let mut fixture = Fixture::load(&dir.join(name)).unwrap();
    fixture.set("n", n).unwrap();
    fixture
}

fn model(name: &str, n: u64) -> Model {
    recover(&fixture(name, n), &Options::default()).unwrap()
}

/// Output and number of instructions of a run in RAX.
fn replay(name: &str, n: u64) -> (u64, u64) {
    let fixture = fixture(name, n);
    let mut run = Lockstep::of(&fixture).unwrap();
    assert!(run.run(fixture.manifest.stop, 20_000_000).unwrap());
    let bytes = fixture.manifest.output[0].read(&mut run.machine).unwrap();
    (
        u64::from_le_bytes(bytes.try_into().unwrap()),
        run.machine.step,
    )
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Small numbers, numbers near a power of two and any other.
    fn interesting(&mut self) -> u64 {
        let any = self.next();
        match self.next() % 4 {
            0 => any % 4,
            1 => (1u64 << (any % 64))
                .wrapping_add(any >> 8 & 3)
                .wrapping_sub(1),
            2 => any >> 32,
            _ => any,
        }
    }
}

/// The states at the head that a run starting in `values` goes through next,
/// from the model and from RAX, must be the same whatever the places hold that
/// are said not to matter.
fn compare_with_rax(model: &Model, from: Origin, tests: usize, seed: u64) {
    let mut rng = Rng(seed);
    let mut ends = [0; 2];
    for _ in 0..tests {
        let values: Vec<u64> = model.vars(from).iter().map(|_| rng.interesting()).collect();
        let expected = model.follow(from, &values);
        let rest = |loc: Loc| rng.next() & (u64::MAX >> (64 - loc.width()));
        let found = model.replay(from, &values, rest).unwrap();
        assert_eq!(found, expected, "{from:?} {values:x?}");
        ends[(found.to == To::Stop) as usize] += 1;
    }
    assert!(ends[0] > 0 && ends[1] > 0, "one side was never tested");
}

/// Is a term over the state at the head equal to a specification of it?
/// If not, RAX is asked with the counterexample, and must side with the model.
fn agrees(model: &mut Model, what: What, spec: TermId) -> bool {
    let term = match what {
        What::Guard => body(model).taken,
        What::Next(i) => body(model).values[i],
    };
    // What the state is like after a round only matters if there is one.
    let assuming = match what {
        What::Guard => vec![],
        What::Next(_) => vec![body(model).taken],
    };
    let leaves = match prove_equal(&mut model.graph, &assuming, term, spec, &Limits::default()) {
        Proof::Proved => return true,
        Proof::Refuted(leaves) => leaves,
        Proof::Unknown(why) => panic!("no answer: {why}"),
    };
    let values = model.part(Origin::Head, &leaves);
    let rax = model.replay(Origin::Head, &values, |_| 0).unwrap();
    let claimed = model.graph.eval(&[spec], &leaves).unwrap()[0];
    let found = match what {
        What::Guard => (rax.to == To::Head) as u64,
        What::Next(i) => rax.values[i],
    };
    assert_ne!(found, claimed, "RAX agrees with the altered specification");
    false
}

#[derive(Clone, Copy)]
enum What {
    Guard,
    Next(usize),
}

/// The path from the head to the head.
fn body(model: &Model) -> &devirt::model::Path {
    let mut bodies = model.from_head.iter().filter(|p| p.to == To::Head);
    let body = bodies.next().unwrap();
    assert!(bodies.next().is_none());
    body
}

/// Every order of the numbers below `n`.
fn orders(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    for shorter in orders(n - 1) {
        for at in 0..n {
            let mut order = shorter.clone();
            order.insert(at, n - 1);
            out.push(order);
        }
    }
    out
}

/// `i + 1 <s n` in 32 bits.
fn fibonacci_guard(g: &mut Graph, i: TermId, n: TermId) -> TermId {
    let (i, n) = (g.extract(i, 0, 32), g.extract(n, 0, 32));
    let one = g.constant(32, 1);
    let next = g.bin(BinOp::Add, i, one);
    g.bin(BinOp::Slt, next, n)
}

/// The new counter: `i + 1` in 32 bits.
fn fibonacci_counter(g: &mut Graph, i: TermId) -> TermId {
    let i = g.extract(i, 0, 32);
    let one = g.constant(32, 1);
    let next = g.bin(BinOp::Add, i, one);
    g.zext(next, 64)
}

/// Which variable is x, y, i and n. Exactly one assignment of these roles may
/// satisfy the specification.
fn fibonacci_roles(model: &mut Model) -> [usize; 4] {
    assert_eq!(model.state.len(), 4);
    let mut found = Vec::new();
    for order in orders(4) {
        let [x, y, i, n] = [0, 1, 2, 3].map(|k| order[k]);
        let [tx, ty, ti, tn] = [x, y, i, n].map(|k| model.state[k].term);
        let guard = fibonacci_guard(&mut model.graph, ti, tn);
        let sum = model.graph.bin(BinOp::Add, tx, ty);
        let counter = fibonacci_counter(&mut model.graph, ti);
        if agrees(model, What::Guard, guard)
            && agrees(model, What::Next(x), ty)
            && agrees(model, What::Next(y), sum)
            && agrees(model, What::Next(i), counter)
            && agrees(model, What::Next(n), tn)
        {
            found.push([x, y, i, n]);
        }
    }
    assert_eq!(found.len(), 1);
    found[0]
}

/// The protected function, for every 64-bit n: 0 if the low half of n is not
/// positive, otherwise x and y start as 0 and 1, and `(x, y) -> (y, x + y)` is
/// done while `i + 1 <s n`.
#[test]
fn fibonacci_is_recovered_for_every_input() {
    let mut m = model("fibonacci-ret.toml", 10);
    let [x, y, i, n] = fibonacci_roles(&mut m);
    let limits = Limits::default();

    // Two paths from the start.
    assert_eq!((m.from_start.len(), m.from_head.len()), (2, 2));
    let input = m.inputs[0].term;
    let enter = m.from_start.iter().find(|p| p.to == To::Head).unwrap();
    let skip = m.from_start.iter().find(|p| p.to == To::Stop).unwrap();
    let (enter, skip) = (enter.clone(), skip.clone());
    let g = &mut m.graph;
    let low = g.extract(input, 0, 32);
    let zero = g.constant(32, 0);
    let positive = g.bin(BinOp::Slt, zero, low);
    assert!(prove_equal(g, &[], enter.taken, positive, &limits).is_proved());
    assert_eq!(g.as_const(skip.values[0]), Some(0));
    assert_eq!(g.as_const(enter.values[x]), Some(0));
    assert_eq!(g.as_const(enter.values[y]), Some(1));
    assert_eq!(g.as_const(enter.values[i]), Some(0));
    assert_eq!(enter.values[n], input);

    // The output is y.
    let exit = m.from_head.iter().find(|p| p.to == To::Stop).unwrap();
    assert_eq!(exit.values, [m.state[y].term]);

    // Lengths of the paths. The recorded counts follow from them.
    assert_eq!(enter.steps, 22_622);
    assert_eq!(body(&m).steps, 22_547);
    assert_eq!(exit.steps, 28_294);
    assert_eq!(skip.steps, 30_164);
}

#[test]
fn altered_fibonacci_specifications_fail() {
    let mut m = model("fibonacci-ret.toml", 10);
    let [x, y, i, n] = fibonacci_roles(&mut m);
    let [tx, ty, ti, tn] = [x, y, i, n].map(|k| m.state[k].term);
    let g = &mut m.graph;
    let (i32, n32) = (g.extract(ti, 0, 32), g.extract(tn, 0, 32));
    let one = g.constant(32, 1);
    let next = g.bin(BinOp::Add, i32, one);
    let wide_one = g.constant(64, 1);
    let wide = g.bin(BinOp::Add, ti, wide_one);
    let below = g.bin(BinOp::Slt, n32, next);
    let last = g.bin(BinOp::Eq, next, n32);
    let guards = [
        g.bin(BinOp::Ult, next, n32),
        g.un(UnOp::Not, below),
        g.un(UnOp::Not, last),
        g.bin(BinOp::Slt, i32, n32),
        g.bin(BinOp::Slt, wide, tn),
        g.constant(1, 1),
    ];
    let difference = g.bin(BinOp::Sub, tx, ty);
    let twice = g.bin(BinOp::Add, ty, ty);
    let either = g.bin(BinOp::Or, tx, ty);
    let sum = g.bin(BinOp::Add, tx, ty);
    let low_sum = g.extract(sum, 0, 32);
    let low_sum = g.zext(low_sum, 64);
    let off_by_one = g.bin(BinOp::Add, sum, wide_one);
    let mut altered: Vec<(What, TermId)> = guards.map(|t| (What::Guard, t)).to_vec();
    for t in [difference, twice, either, low_sum, off_by_one, tx, ty] {
        altered.push((What::Next(y), t));
    }
    for t in [tx, sum] {
        altered.push((What::Next(x), t));
    }
    altered.push((What::Next(i), wide));
    altered.push((What::Next(i), ti));
    altered.push((What::Next(n), ti));
    for (k, (what, spec)) in altered.into_iter().enumerate() {
        assert!(!agrees(&mut m, what, spec), "alteration {k} was accepted");
    }
}

/// `result = 34 x + 55 y` nine rounds before the end, found in two ways that
/// have nothing in common but the translation.
#[test]
fn nine_rounds_of_fibonacci() {
    let mut m = model("fibonacci-ret.toml", 10);
    let [x, y, i, n] = fibonacci_roles(&mut m);
    let limits = Limits::default();
    let s = summarize(&mut m, &limits).unwrap();

    // By the closed form.
    let at = |k: usize| s.linear.iter().position(|&l| l == k).unwrap();
    assert!(!s.linear.contains(&i));
    let nine = s.round.power(9);
    let row = &nine.matrix[at(y)];
    assert_eq!((row[at(x)], row[at(y)], row[at(n)]), (34, 55, 0));
    assert_eq!(nine.constant[at(y)], 0);

    // By following all instructions from the first time at the head, with only
    // x and y unknown.
    let begin = fixture("fibonacci-ret.toml", 10);
    let enter = m.from_start.iter().find(|p| p.to == To::Head).unwrap();
    let mut run = Lockstep::of(&begin).unwrap();
    assert!(!run.run_with(enter.steps, |_| false).unwrap());
    let state = State::of(&run.machine);
    assert_eq!(Some(state.cpu.pc), m.head);
    let places: Vec<Loc> = [x, y]
        .map(|k| {
            let name = &m.state[k].name;
            let mut all = m.all_places.iter();
            *all.find(|l| l.to_string() == *name).unwrap()
        })
        .to_vec();
    let lockstep = state.start(&places.iter().copied().collect()).unwrap();
    let stop = begin.manifest.stop;
    let mut rest = Segment::run(lockstep, 1_000_000, |machine| machine.cpu.pc == stop).unwrap();
    assert_eq!(rest.machine.step, 9 * 22_547 + 28_294);
    // The number of rounds is a number here, so no condition is left.
    assert_eq!(rest.conditions.len(), 0);
    let result = begin.manifest.output[0].terms(&mut rest.machine).unwrap()[0];
    let g = &mut rest.machine.graph;
    let leaf = |g: &mut Graph, l: Loc| {
        let find = |k: &u32| g.leaf_name(devirt::term::LeafId(*k)) == l.to_string();
        let k = (0..2).find(find).unwrap();
        g.leaf_term(devirt::term::LeafId(k))
    };
    let (tx, ty) = (leaf(g, places[0]), leaf(g, places[1]));
    let formula = |g: &mut Graph, a: u64, b: u64| {
        let (a, b) = (g.constant(64, a), g.constant(64, b));
        let (a, b) = (g.bin(BinOp::Mul, tx, a), g.bin(BinOp::Mul, ty, b));
        g.bin(BinOp::Add, a, b)
    };
    let right = formula(g, 34, 55);
    assert!(prove_equal(g, &[], result, right, &limits).is_proved());
    for (a, b) in [(55, 34), (34, 54), (21, 34), (34 + (1 << 63), 55)] {
        let wrong = formula(g, a, b);
        let answer = prove_equal(g, &[], result, wrong, &limits);
        assert!(matches!(answer, Proof::Refuted(_)), "{a} {b}: {answer:?}");
    }
}

/// The number of rounds is `n - 1`, for every n that enters the loop.
#[test]
fn the_fibonacci_loop_ends() {
    let mut m = model("fibonacci-ret.toml", 10);
    let limits = Limits::default();
    let s = summarize(&mut m, &limits).unwrap();
    let rounds = s.rounds.expect("the number of rounds was proved");
    let enter = m.from_start.iter().find(|p| p.to == To::Head).unwrap();
    let enter = enter.clone();
    let first = m.inputs.len();
    let at_entry = m
        .graph
        .substitute(&[rounds], |_, leaf| enter.values[leaf.0 as usize - first])[0];
    let g = &mut m.graph;
    let n = g.extract(m.inputs[0].term, 0, 32);
    let one = g.constant(32, 1);
    let expected = g.bin(BinOp::Sub, n, one);
    assert!(prove_equal(g, &[enter.taken], at_entry, expected, &limits).is_proved());
    let altered = prove_equal(g, &[enter.taken], at_entry, n, &limits);
    assert!(matches!(altered, Proof::Refuted(_)));

    // One round later there is one round less. The same with two is wrong.
    let round = body(&m).clone();
    let next = after_round(&mut m, &round, &[rounds])[0];
    let g = &mut m.graph;
    let less = [1, 2].map(|k| {
        let k = g.constant(32, k);
        g.bin(BinOp::Sub, rounds, k)
    });
    assert!(prove_equal(g, &[round.taken], next, less[0], &limits).is_proved());
    let altered = prove_equal(g, &[round.taken], next, less[1], &limits);
    assert!(matches!(altered, Proof::Refuted(_)));
}

/// Results and instruction counts from the record, and inputs that are not in
/// it. The marker in the file takes two instructions that the model does
/// without.
#[test]
fn the_fibonacci_model_predicts_runs() {
    let mut m = model("fibonacci-ret.toml", 5);
    let recorded = [
        (0, 0, 30_166),
        (1, 1, 50_918),
        (2, 1, 73_465),
        (5, 5, 141_106),
        (10, 55, 253_841),
        (11, 89, 276_388),
        (20, 6765, 479_311),
        (93, 12_200_160_415_121_876_738, 2_125_242),
    ];
    for (n, result, steps) in recorded {
        let outcome = m.run(&[n], 1000).unwrap();
        assert_eq!((outcome.outputs[0], outcome.steps + 2), (result, steps));
        assert_eq!(outcome.rounds, n);
    }
    let held_out = [3, 7, 30, u64::MAX, 1 << 63, 1 << 31, (1 << 32) + 7, 94];
    std::thread::scope(|scope| {
        for n in held_out {
            let m = &m;
            scope.spawn(move || {
                let outcome = m.run(&[n], 1000).unwrap();
                let (result, steps) = replay("fibonacci-ret.toml", n);
                assert_eq!((outcome.outputs[0], outcome.steps), (result, steps), "{n}");
            });
        }
    });

    // The closed form gives the same without going round the loop.
    let s = summarize(&mut m, &Limits::default()).unwrap();
    let exit = m.from_head.iter().find(|p| p.to == To::Stop).unwrap();
    let leaf = exit.values[0];
    let result = m.state.iter().position(|v| v.term == leaf).unwrap();
    let result = s.linear.iter().position(|&k| k == result).unwrap();
    for n in [1, 2, 10, 93, 94, 5000] {
        let head = m.follow(Origin::Start, &[n]);
        let all = m.assignment(Origin::Head, &head.values);
        let rounds = m.graph.eval(&[s.rounds.unwrap()], &all).unwrap()[0];
        let start: Vec<u64> = s.linear.iter().map(|&k| head.values[k]).collect();
        let end = s.round.power(rounds).apply(&start);
        let outcome = m.run(&[n], 10_000).unwrap();
        assert_eq!((rounds + 1, end[result]), (n, outcome.outputs[0]));
    }
}

#[test]
fn single_paths_of_fibonacci_agree_with_rax() {
    let m = model("fibonacci-ret.toml", 10);
    std::thread::scope(|scope| {
        for k in 1..=4 {
            let m = &m;
            scope.spawn(move || {
                compare_with_rax(m, Origin::Head, 12, 0x9e37 * k);
                compare_with_rax(m, Origin::Start, 12, 0x79b9 * k);
            });
        }
    });
}

/// `result *= counter` with all 64 bits of the register the first time, and
/// a counter of 32 bits that ends the loop at 1.
#[test]
fn factorial_is_recovered_for_every_input() {
    let mut m = model("factorial.toml", 5);
    let limits = Limits::default();
    assert_eq!((m.from_start.len(), m.from_head.len()), (2, 2));
    assert_eq!(m.state.len(), 2);
    let mut found = Vec::new();
    for order in orders(2) {
        let (p, c) = (order[0], order[1]);
        let (tp, tc) = (m.state[p].term, m.state[c].term);
        let g = &mut m.graph;
        let product = g.bin(BinOp::Mul, tp, tc);
        let low = g.extract(tc, 0, 32);
        let one = g.constant(32, 1);
        let last = g.bin(BinOp::Eq, low, one);
        let more = g.un(UnOp::Not, last);
        let less = g.bin(BinOp::Sub, low, one);
        let less = g.zext(less, 64);
        if agrees(&mut m, What::Guard, more)
            && agrees(&mut m, What::Next(p), product)
            && agrees(&mut m, What::Next(c), less)
        {
            found.push((p, c));
        }
    }
    let [(p, c)] = found[..] else {
        panic!("{} assignments of the roles", found.len());
    };
    let (tp, tc) = (m.state[p].term, m.state[c].term);
    let input = m.inputs[0].term;
    let enter = m.from_start.iter().find(|p| p.to == To::Head).unwrap();
    let skip = m.from_start.iter().find(|p| p.to == To::Stop).unwrap();
    let exit = m.from_head.iter().find(|p| p.to == To::Stop).unwrap();
    let (enter, skip, exit) = (enter.clone(), skip.clone(), exit.clone());
    let g = &mut m.graph;
    assert_eq!(g.as_const(enter.values[p]), Some(1));
    assert_eq!(enter.values[c], input);
    assert_eq!(g.as_const(skip.values[0]), Some(1));
    // The last multiplication happens on the way out.
    let product = g.bin(BinOp::Mul, tp, tc);
    assert!(prove_equal(g, &[], exit.values[0], product, &limits).is_proved());

    // Altered: 64-bit counter, unsigned end at 0, other products.
    let low = g.extract(tc, 0, 32);
    let wide_one = g.constant(64, 1);
    let wide = g.bin(BinOp::Sub, tc, wide_one);
    let last = g.bin(BinOp::Eq, tc, wide_one);
    let wide_guard = g.un(UnOp::Not, last);
    let zero = g.constant(32, 0);
    let one = g.constant(32, 1);
    let not_zero = g.bin(BinOp::Ult, zero, low);
    let above_one = g.bin(BinOp::Ult, one, low);
    let short = g.zext(low, 64);
    let short = g.bin(BinOp::Mul, tp, short);
    let sum = g.bin(BinOp::Add, tp, tc);
    for (what, spec) in [
        (What::Guard, wide_guard),
        (What::Guard, not_zero),
        (What::Guard, above_one),
        (What::Next(c), wide),
        (What::Next(p), short),
        (What::Next(p), sum),
    ] {
        assert!(!agrees(&mut m, what, spec));
    }

    // The loop ends after `counter - 1` rounds, 2^32 - 1 for a counter of 0.
    let s = summarize(&mut m, &limits).unwrap();
    let g = &mut m.graph;
    let expected = g.bin(BinOp::Sub, low, one);
    let rounds = s.rounds.expect("the number of rounds was proved");
    assert!(prove_equal(g, &[], rounds, expected, &limits).is_proved());

    for (n, result, steps) in [(5, 120, 24), (6, 720, 28)] {
        let outcome = m.run(&[n], 1000).unwrap();
        assert_eq!((outcome.outputs[0], outcome.steps), (result, steps));
    }
    let wide = (1 << 32) + 5;
    for n in [0, 1, 2, 3, 20, 66, 1 << 32, wide, u64::MAX << 32 | 9] {
        let outcome = m.run(&[n], 1000).unwrap();
        let replayed = replay("factorial.toml", n);
        assert_eq!((outcome.outputs[0], outcome.steps), replayed, "{n:#x}");
    }
    compare_with_rax(&m, Origin::Head, 200, 77);
}

/// A list of paths with one of them missing is not complete, and z3 says so.
#[test]
fn a_missing_path_is_noticed() {
    for (name, n) in [("fibonacci-ret.toml", 10), ("factorial.toml", 5)] {
        let mut m = model(name, n);
        for from in [Origin::Start, Origin::Head] {
            let taken: Vec<TermId> = m.paths(from).iter().map(|p| p.taken).collect();
            let g = &mut m.graph;
            let not: Vec<TermId> = taken.iter().map(|&t| g.un(UnOp::Not, t)).collect();
            assert_eq!(solve(g, &not, &Limits::default()), Answer::Unsat);
            for skip in 0..not.len() {
                let mut fewer = not.clone();
                fewer.remove(skip);
                let answer = solve(g, &fewer, &Limits::default());
                assert!(matches!(answer, Answer::Sat(_)));
            }
            // And no two are taken at once.
            assert_eq!(solve(g, &taken, &Limits::default()), Answer::Unsat);
        }
    }
}

/// Without the loop in the sample, the recovery ends with an error and not
/// with a wrong or endless answer.
#[test]
fn a_sample_without_the_loop_is_not_enough() {
    let options = Options {
        path_steps: 100_000,
        ..Options::default()
    };
    for (name, n) in [("fibonacci-ret.toml", 0), ("factorial.toml", 0)] {
        let error = recover(&fixture(name, n), &options).err();
        let error = error.unwrap_or_else(|| panic!("{name} was recovered from {n}"));
        println!("{name}: {error}");
    }
}
