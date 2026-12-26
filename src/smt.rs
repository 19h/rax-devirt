//! Questions to z3 about terms.
//!
//! [`solve`] looks for an assignment of the free variables that makes a set of
//! one-bit terms 1. [`prove`] asks the opposite question about a claim. Both
//! have three possible outcomes, and running out of resources is not one of the
//! other two.
//!
//! What an answer rests on:
//!
//! - *Unsat* rests on z3, on the encoding in this module, on
//!   [`Graph::known`], and for loads on [`crate::term::Rom`]. The encoding is
//!   tested against [`crate::word`].
//! - *Sat* rests on nothing here. The assignment is evaluated with
//!   [`Graph::eval`] before it is returned.
//!
//! A term that loads from outside the image has no value. An assignment under
//! which one of the terms has no value is not a solution, so a claim that
//! cannot be evaluated is not refuted by that.
//!
//! Loads from small tables become a choice between their entries. The contents
//! of larger ones are left open and filled in as models ask for them. Each fact
//! that is added is true of the image, so *Unsat* is right at any point. The
//! hash in a signature is treated in the same way: it can be anything that is
//! the same for the same operands, until a model asks for one in particular.
//! So are the results of floating-point operations that z3 does not have, see
//! `smt/float.rs`.
//!
//! A question that is not too large is first asked in a more general form, see
//! [`crate::general`]. Only *Unsat* is taken from there.
//!
//! Every query has its own z3 context, so queries may run on any number of
//! threads. The one thing that they share is the memory that z3 counts for the
//! whole process. A query therefore waits until there is room for its terms,
//! and is put once more on its own if it ran out of memory beside others. So
//! the queries of other threads can delay an answer. They make it another one
//! only through [`Limits::seconds`].
//!
//! Threads without a query count as well. z3 keeps about 17 MiB for each one
//! that has ever put one, until it ends, and never gives back about 60 KiB of
//! the count after that. A query has that much less of [`Limits::memory`]. With
//! the default this takes a hundred threads at once, or tens of thousands one
//! after the other.

mod float;
mod polynomial;

use crate::environment::KeyName;
use crate::float::Calculation;
use crate::general::{generalize, is_product};
use crate::term::{Graph, LeafId, NoRom, Node, TermId};
use crate::word::{BinOp, TerOp, UnOp, mask};
use float::{Floats, Operand};
use std::collections::BTreeSet;
use std::sync::{Arc, Condvar, Mutex, Once};
use z3::ast::{BV, Bool};
use z3::{Config, Params, SatResult, Solver};

/// What a query may use up. None of them may be 0, which would mean "no limit"
/// to z3.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// z3's own unit of work, for each call of the solver. The same query
    /// needs the same amount as long as the rest of the process leaves z3's
    /// memory alone, so this is the limit that should be hit first.
    pub work: u32,
    /// Real time for each call of the solver. Only a safety net, because it
    /// depends on the machine and what else runs on it. The time that a query
    /// waits for others does not count.
    pub seconds: u32,
    /// Memory in MiB that z3 may hold in the whole process while this query
    /// goes on. z3 looks at this now and then and gives up in good order. The
    /// query is then put again when no other one goes on. Between two looks
    /// one of z3's tables can double, so it may go up to twice as far. A limit
    /// of 3 GiB or more is therefore no protection.
    pub memory: u32,
    /// How often the contents of large tables may be filled in. Every round
    /// is one more call of the solver.
    pub rounds: u32,
    /// Put the question to z3 exactly as it is. Otherwise it is made easier
    /// first, with the rewrite rules. A proof of a rule must not do that.
    pub plain: bool,
    /// Most terms that z3 is given, see [`size`]. A larger query is not put at
    /// all. z3 checks [`Limits::memory`] only while it solves, not while it
    /// takes the query in, so this is the limit for that part. With more than
    /// the default, one query alone may need more memory than there is.
    pub terms: u32,
}

impl Default for Limits {
    fn default() -> Limits {
        Limits {
            work: 50_000_000,
            seconds: 60,
            memory: 2048,
            rounds: 200,
            plain: false,
            terms: TERMS_AT_ONCE as u32,
        }
    }
}

/// Memory in MiB at which z3 refuses to allocate. This is the last resort: the
/// z3 crate panics then, no later query can be answered, and the process may
/// crash. Queries within the default limits stay below, however many go on at
/// once: [`TERMS_AT_ONCE`] need up to 1.5 GiB, and while z3 solves it was
/// measured to go up to twice [`Limits::memory`], 4.2 GiB with the default. So
/// this has to be more than twice that limit.
const MEMORY_MIB: u32 = 6144;

/// Most terms that z3 holds for all queries of the process together. They were
/// measured to need up to 800 bytes each. The largest part of that is for
/// numbers and variables.
const TERMS_AT_ONCE: u64 = 2_000_000;

/// What the queries that go on have taken of the room for terms.
struct Taken {
    room: u64,
    terms: u64,
    /// Number of shares that were ever asked for, and of those that were taken.
    asked: u64,
    shares: u64,
}

static TAKEN: Mutex<Taken> = Mutex::new(Taken {
    room: TERMS_AT_ONCE,
    terms: 0,
    asked: 0,
    shares: 0,
});
/// A share was taken or returned.
static CHANGED: Condvar = Condvar::new();

/// Room for the terms of one query, for as long as z3 holds them.
struct Share {
    terms: u64,
    /// Which one it is, and whether no other one was out when it was taken.
    number: u64,
    first: bool,
}

impl Share {
    /// Waits until there is room. A query that is larger than all there is
    /// waits until it is alone. They are served in the order in which they
    /// come, or small ones could keep a large one waiting for ever.
    fn take(terms: u64) -> Share {
        let mut taken = TAKEN.lock().unwrap();
        let terms = terms.clamp(1, taken.room);
        let before = taken.asked;
        taken.asked += 1;
        let wait = |t: &mut Taken| t.shares < before || t.terms + terms > t.room;
        let mut taken = CHANGED.wait_while(taken, wait).unwrap();
        let first = taken.terms == 0;
        taken.terms += terms;
        taken.shares += 1;
        CHANGED.notify_all();
        Share {
            terms,
            number: taken.shares,
            first,
        }
    }

    /// Whether no other query went on at any time since it was taken.
    fn was_alone(&self) -> bool {
        self.first && TAKEN.lock().unwrap().shares == self.number
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        TAKEN.lock().unwrap().terms -= self.terms;
        CHANGED.notify_all();
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Answer {
    /// There is no such assignment.
    Unsat,
    /// Value of every free variable, by [`LeafId`]. Variables that do not
    /// matter are 0.
    Sat(Vec<u64>),
    /// Neither was established, and why.
    Unknown(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Proof {
    /// The claim holds for every assignment for which it and all assumptions
    /// have a value. A claim that never has one is proved, and so is its
    /// opposite. [`Graph::can_fail`] tells whether that can happen.
    Proved,
    /// An assignment for which the assumptions hold and the claim does not.
    Refuted(Vec<u64>),
    Unknown(String),
}

impl Proof {
    pub fn is_proved(&self) -> bool {
        *self == Proof::Proved
    }
}

/// Is there an assignment for which all of the one-bit terms `wanted` are 1?
pub fn solve(g: &Graph, wanted: &[TermId], limits: &Limits) -> Answer {
    static MEMORY: Once = Once::new();
    MEMORY.call_once(|| z3::set_global_param("memory_max_size", &MEMORY_MIB.to_string()));
    for &t in wanted {
        assert_eq!(g.width(t), 1, "a condition has one bit");
    }
    assert!(limits.work > 0 && limits.seconds > 0 && limits.memory > 0);
    // Many claims do not depend on what the products in them are. z3 would
    // work through those bit by bit all the same.
    if !limits.plain
        && size(g, wanted) <= limits.terms as u64
        && let Some((general, wanted)) = generalize(g, wanted)
    {
        let short = Limits {
            work: (limits.work / 4).max(1),
            seconds: (limits.seconds / 4).max(1),
            ..*limits
        };
        if ask(&general, &wanted, &short) == Answer::Unsat {
            return Answer::Unsat;
        }
    }
    ask(g, wanted, limits)
}

/// Put a question to z3 as it is, unless it is too large.
fn ask(g: &Graph, wanted: &[TermId], limits: &Limits) -> Answer {
    let terms = size(g, wanted);
    if terms > limits.terms as u64 {
        return Answer::Unknown(format!("about {terms} terms, more than {}", limits.terms));
    }
    let put = |share: Share| {
        let answer = z3::with_z3_config(&Config::new(), || search(g, wanted, limits));
        (answer, share.was_alone())
    };
    let (answer, alone) = put(Share::take(terms));
    match answer {
        Answer::Unknown(why) if !alone && is_for_memory(&why) => put(Share::take(u64::MAX)).0,
        answer => answer,
    }
}

/// Did z3 give up because of its memory? Its search does not say so, but it
/// names every other limit.
fn is_for_memory(why: &str) -> bool {
    why.contains("max. memory") || why.contains("no reason given")
}

/// The same question as [`solve`], if an assignment `near` is known that comes
/// close. A few others like it are tried before z3 is asked. Unknown factors of
/// products make a question hard, so z3 gets those with the values they have
/// there first, all but one of them. Variables that do not matter can have the
/// value that they have there, too.
pub fn solve_near(g: &Graph, wanted: &[TermId], near: &[u64], limits: &Limits) -> Answer {
    if let Some(found) = guess(g, wanted, near) {
        return Answer::Sat(found);
    }
    let factors = factors(g, wanted);
    let too_large = size(g, wanted) > limits.terms as u64;
    if factors.is_empty() || too_large || g.loads(wanted.iter().copied()) {
        return solve(g, wanted, limits);
    }
    let short = Limits {
        work: (limits.work / 50).max(1),
        seconds: (limits.seconds / 10).max(1),
        plain: true,
        ..*limits
    };
    for free in [None].into_iter().chain(factors.iter().map(Some)) {
        let mut easy = Graph::new(Arc::new(NoRom));
        let widths = g.leaves().iter().map(|l| l.w);
        let leaves: Vec<TermId> = widths.map(|w| easy.fresh(w)).collect();
        let asked = easy.import(g, wanted, |easy, leaf| {
            if factors.contains(&leaf) && Some(&leaf) != free {
                easy.constant(g.leaf_info(leaf).w, near[leaf.0 as usize])
            } else {
                leaves[leaf.0 as usize]
            }
        });
        if let Answer::Sat(mut found) = solve(&easy, &asked, &short) {
            for leaf in factors.iter().filter(|&leaf| Some(leaf) != free) {
                found[leaf.0 as usize] = near[leaf.0 as usize];
            }
            let values = g.eval(wanted, &found).expect("there are no loads");
            assert!(values.iter().all(|&v| v == 1), "a term changed its value");
            return Answer::Sat(found);
        }
    }
    solve(g, wanted, limits)
}

/// A solution that differs from `near` in one variable: one more, one less, 0,
/// 1, or as large as it can be. A question can be hard for z3 even if nearly
/// every value is a solution, for example if a hash must not be some number.
fn guess(g: &Graph, wanted: &[TermId], near: &[u64]) -> Option<Vec<u64>> {
    let holds = g.eval(wanted, near).ok()?;
    let open = wanted.iter().zip(holds).filter(|&(_, v)| v == 0);
    let mut values = near.to_vec();
    for leaf in g.support(open.map(|(&t, _)| t)) {
        let (i, most) = (leaf.0 as usize, mask(g.leaf_info(leaf).w));
        let (more, less) = (near[i].wrapping_add(1), near[i].wrapping_sub(1));
        for value in [more & most, less & most, 0, 1, most] {
            values[i] = value;
            let holds = g.eval(wanted, &values);
            if holds.is_ok_and(|all| all.iter().all(|&v| v == 1)) {
                return Some(values);
            }
        }
        values[i] = near[i];
    }
    None
}

/// The variables below products of long words and floating-point arithmetic.
fn factors(g: &Graph, wanted: &[TermId]) -> BTreeSet<LeafId> {
    let live = g.cone(wanted.iter().copied());
    let nodes = (0..live.len()).filter(|&i| live[i]);
    let nodes = nodes.map(TermId::from_index);
    let products = nodes.filter(|&t| is_product(g.node(t)));
    g.support(products).into_iter().collect()
}

/// Is the one-bit term `claim` 1 whenever all of `assuming` are? See
/// [`Proof::Proved`] for loads that can leave the image.
pub fn prove(g: &mut Graph, assuming: &[TermId], claim: TermId, limits: &Limits) -> Proof {
    let mut wanted = assuming.to_vec();
    // Stored without the rewrite rules, so that they can be proved like this.
    wanted.push(g.intern(Node::Un {
        op: UnOp::Not,
        w: 1,
        a: claim,
    }));
    match solve(g, &wanted, limits) {
        Answer::Unsat => Proof::Proved,
        Answer::Sat(leaves) => Proof::Refuted(leaves),
        Answer::Unknown(why) => Proof::Unknown(why),
    }
}

/// Is `a` equal to `b` whenever all of `assuming` are 1? See
/// [`Proof::Proved`] for loads that can leave the image.
pub fn prove_equal(
    g: &mut Graph,
    assuming: &[TermId],
    a: TermId,
    b: TermId,
    limits: &Limits,
) -> Proof {
    let w = g.width(a);
    assert_eq!(w, g.width(b));
    prove_cases(g, assuming, [a, b], 3, limits)
}

/// Equality of two terms. If one of them is a choice, each case is a question
/// of its own, down to a certain depth.
fn prove_cases(
    g: &mut Graph,
    assuming: &[TermId],
    [a, b]: [TermId; 2],
    depth: u32,
    limits: &Limits,
) -> Proof {
    let w = g.width(a);
    for (choice, other) in [(a, b), (b, a)] {
        let Node::Ter {
            op: TerOp::Ite,
            a: k,
            b: then,
            c: otherwise,
            ..
        } = g.node(choice)
        else {
            continue;
        };
        if w == 1 || depth == 0 || limits.plain {
            break;
        }
        let not = g.un(UnOp::Not, k);
        for (case, arm) in [(k, then), (not, otherwise)] {
            let given: Vec<TermId> = assuming.iter().copied().chain([case]).collect();
            let proof = prove_cases(g, &given, [arm, other], depth - 1, limits);
            if !proof.is_proved() {
                return proof;
            }
        }
        return Proof::Proved;
    }
    let claim = g.intern(Node::Bin {
        op: BinOp::Eq,
        w,
        a,
        b,
    });
    prove(g, assuming, claim, limits)
}

/// The number of terms that z3 is given at most to find out whether the one-bit
/// terms `wanted` can all be 1. An operation is one or a few of them, a count
/// of leading or trailing zeros is four for each bit, and a table that is
/// written down is four for each entry.
pub fn size(g: &Graph, wanted: &[TermId]) -> u64 {
    let live = g.cone(wanted.iter().copied());
    let nodes = (0..live.len()).filter(|&i| live[i]);
    let nodes = nodes.map(|i| g.node(TermId::from_index(i)));
    // Whether a node has a value takes terms of its own if any load can fail.
    let loads = g.loads(wanted.iter().copied()) as u64;
    let each = |node| match node {
        Node::Const { .. } | Node::Leaf { .. } => 1,
        Node::Extract { .. } | Node::Zext { .. } | Node::Sext { .. } => 1,
        Node::Concat { .. } => 1 + loads,
        // See `un`, `bin` and `ter`.
        Node::Un { op, w, .. } => match op {
            UnOp::Not | UnOp::Neg => 1,
            UnOp::Ctz | UnOp::Clz => 4 * w as u64 + 2,
            UnOp::ParityEven => 16,
        },
        Node::Bin { op, .. } => match op {
            BinOp::MulHiU | BinOp::MulHiS => 4 + loads,
            BinOp::Eq | BinOp::Ult | BinOp::Slt => 4 + loads,
            _ => 1 + loads,
        },
        Node::Ter { op, .. } => match op {
            TerOp::Ite => 3 + 3 * loads,
            _ => 7 + 2 * loads,
        },
        Node::Load { addr, .. } => {
            let k = g.known(addr);
            match (k.zeros | k.ones).count_zeros() {
                open @ 0..=TABLE_BITS => 4 << open,
                // The word, whether it is outside, and one fact about it. When
                // there are more facts, z3 has looked at its memory before.
                _ => 10,
            }
        }
        // The word, a fact about it, and a comparison with each of the others.
        Node::Sign { .. } | Node::Raised { .. } => 8 + 6 * COMPARED_RESULTS as u64,
        // The cases that make up a result, or the same as above.
        Node::Float { .. } => 200 + 2 * loads,
        Node::Polynomial { op, w, .. } => polynomial::size(op, w) + loads,
    };
    // Each condition is compared with 1, and has to have a value.
    nodes.map(each).sum::<u64>() + 3 * wanted.len() as u64
}

/// A solver for words, or for words and floating-point numbers.
fn new_solver(limits: &Limits, has_floats: bool) -> Solver {
    let logic = match has_floats {
        true => "QF_BVFP",
        false => "QF_BV",
    };
    let solver = Solver::new_for_logic(logic).expect("z3 knows both");
    let mut params = Params::new();
    params.set_u32("rlimit", limits.work);
    params.set_u32("timeout", limits.seconds.saturating_mul(1000));
    params.set_u32("max_memory", limits.memory);
    params.set_u32("random_seed", 0);
    params.set_bool("ctrl_c", false);
    // From its second call on, z3 uses an incremental solver. One that has run
    // out of memory is damaged and calls impossible questions possible. By
    // default z3 hides that: it lets another solver answer this one call and
    // goes back to the damaged one for the next. With 0 the call fails.
    params.set_u32("solver2_unknown", 0);
    solver
        .set_params(&params)
        .expect("z3 accepts the parameters");
    solver
}

fn search(g: &Graph, wanted: &[TermId], limits: &Limits) -> Answer {
    let mut e = Encoder::new(g, wanted);
    let solver = new_solver(limits, e.floats.is_used());
    for &t in wanted {
        solver.assert(is_one(e.value(t)));
        if let Some(fails) = &e.fails[t.index()] {
            solver.assert(fails.not());
        }
    }
    for fact in e.floats.facts() {
        solver.assert(fact);
    }
    for fact in e.equal_results() {
        solver.assert(fact);
    }
    for _ in 0..=limits.rounds {
        match solver.check() {
            SatResult::Unsat => return Answer::Unsat,
            SatResult::Unknown => {
                let why = solver.get_reason_unknown();
                return Answer::Unknown(why.unwrap_or_else(|| "no reason given".into()));
            }
            SatResult::Sat => {}
        }
        let model = solver.get_model().expect("sat has a model");
        let read = |v: &BV| {
            let value = model.eval(v, true).and_then(|v| v.as_u64());
            value.expect("a model gives every variable a number")
        };
        let mut leaves = vec![0; g.leaves().len()];
        for (leaf, v) in &e.leaves {
            leaves[leaf.0 as usize] = read(v);
        }
        if matches!(g.eval(wanted, &leaves), Ok(v) if v.iter().all(|&v| v == 1)) {
            return Answer::Sat(leaves);
        }
        // The model must have guessed the contents of memory, a hash or another
        // result wrong somewhere.
        let mut news = Vec::new();
        for load in &mut e.open {
            let addr = read(&load.addr);
            if !load.known.contains(&addr) {
                news.push(load.fact(g, addr));
            }
        }
        for result in &mut e.results {
            let operands: Vec<u64> = result.operands.iter().map(read).collect();
            if result.known.insert(operands.clone()) {
                news.push(result.fact(g, &operands));
            }
        }
        assert!(
            !news.is_empty(),
            "the solver and the evaluator disagree about a term"
        );
        for fact in news {
            solver.assert(fact);
        }
    }
    let open = e.open_parts();
    Answer::Unknown(format!("{open} still open after {} rounds", limits.rounds))
}

fn is_one(bit: &BV) -> Bool {
    bit.eq(BV::from_u64(1, 1))
}

fn bit(b: &Bool) -> BV {
    b.ite(&BV::from_u64(1, 1), &BV::from_u64(0, 1))
}

/// A load whose table is too large to write down.
struct OpenLoad {
    addr: BV,
    size: u8,
    value: BV,
    fails: Bool,
    /// Addresses the solver has been told about, one for each fact.
    known: BTreeSet<u64>,
}

impl OpenLoad {
    /// What the image says about a load from `addr`.
    fn fact(&mut self, g: &Graph, addr: u64) -> Bool {
        self.known.insert(addr);
        let word = |v: u64, bits: u32| BV::from_u64(v, bits);
        match g.rom().load(addr, self.size) {
            Some(value) => {
                let value = self.value.eq(word(value, self.size as u32 * 8));
                let there = self.addr.eq(word(addr, 64));
                there.implies(Bool::and(&[value, self.fails.not()]))
            }
            None => {
                let (first, last) = g.rom().gap(addr, self.size);
                assert!(first <= addr && addr <= last);
                for end in [first, last] {
                    debug_assert!(g.rom().load(end, self.size).is_none());
                }
                let above = self.addr.bvuge(word(first, 64));
                let below = self.addr.bvule(word(last, 64));
                Bool::and(&[above, below]).implies(&self.fails)
            }
        }
    }
}

/// A function that is not written down for z3.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Function {
    Hash(KeyName),
    Float(Calculation),
    Raised(Calculation),
}

impl Function {
    fn value(self, g: &Graph, operands: &[u64]) -> u64 {
        let padded = [0, 1, 2].map(|n| operands.get(n).copied().unwrap_or(0));

        match self {
            Function::Hash(key) => g.keys()[&key].hash(operands[0], operands[1]),
            Function::Float(what) => what.value(padded),
            Function::Raised(what) => what.raised(padded).into(),
        }
    }
}

/// A result that z3 knows nothing about but what it has been told.
struct OpenResult {
    function: Function,
    operands: Vec<BV>,
    value: BV,
    /// Operands for which the solver has been told the value.
    known: BTreeSet<Vec<u64>>,
}

impl OpenResult {
    /// The value for these operands.
    fn fact(&self, g: &Graph, operands: &[u64]) -> Bool {
        let value = self.function.value(g, operands);
        let same_operands: Vec<Bool> = self
            .operands
            .iter()
            .zip(operands)
            .map(|(operand, &number)| operand.eq(BV::from_u64(number, operand.get_size())))
            .collect();
        let same_value = self.value.eq(BV::from_u64(value, self.value.get_size()));

        Bool::and(&same_operands).implies(&same_value)
    }

    /// Equal operands give equal values.
    fn is_function(&self, other: &OpenResult) -> Bool {
        let same_operands: Vec<Bool> = self
            .operands
            .iter()
            .zip(&other.operands)
            .map(|(operand, other)| operand.eq(other))
            .collect();
        let same_value = self.value.eq(&other.value);

        Bool::and(&same_operands).implies(&same_value)
    }
}

/// Most open results that are compared with each other from the start. For
/// more, z3 is only told about the values that come up.
const COMPARED_RESULTS: usize = 32;

/// Loads with at most this many address bits that are not known are written
/// down as a table.
const TABLE_BITS: u32 = 10;

struct Encoder<'g> {
    g: &'g Graph,
    /// By [`TermId::index`]. Only the terms the query depends on.
    values: Vec<Option<BV>>,
    /// When the term has no value. `None` if it always has one.
    fails: Vec<Option<Bool>>,
    leaves: Vec<(LeafId, BV)>,
    open: Vec<OpenLoad>,
    results: Vec<OpenResult>,
    floats: Floats,
}

impl<'g> Encoder<'g> {
    fn new(g: &'g Graph, roots: &[TermId]) -> Encoder<'g> {
        let live = g.cone(roots.iter().copied());
        let mut e = Encoder {
            g,
            values: vec![None; live.len()],
            fails: vec![None; live.len()],
            leaves: Vec::new(),
            open: Vec::new(),
            results: Vec::new(),
            floats: Floats::default(),
        };
        for (i, _) in live.iter().enumerate().filter(|(_, live)| **live) {
            let t = TermId::from_index(i);
            let (value, fails) = match g.node(t) {
                Node::Load { addr, size } => e.load(addr, size),
                node => (e.encode(t, node), e.failure(node)),
            };
            debug_assert_eq!(value.get_size(), g.width(t) as u32);
            e.values[i] = Some(value);
            e.fails[i] = fails;
        }
        e
    }

    fn value(&self, t: TermId) -> &BV {
        self.values[t.index()]
            .as_ref()
            .expect("operands come first")
    }

    /// When a node that is not a load has no value.
    fn failure(&self, node: Node) -> Option<Bool> {
        let of = |t: TermId| self.fails[t.index()].clone();
        let any = |x: Option<Bool>, y: Option<Bool>| match (x, y) {
            (Some(x), Some(y)) => Some(Bool::or(&[x, y])),
            (x, y) => x.or(y),
        };
        if let Node::Ter {
            op: TerOp::Ite,
            a,
            b,
            c,
            ..
        } = node
        {
            let arm = match (of(b), of(c)) {
                (None, None) => None,
                (b, c) => {
                    let never = || Bool::from_bool(false);
                    let (b, c) = (b.unwrap_or_else(never), c.unwrap_or_else(never));
                    Some(is_one(self.value(a)).ite(&b, &c))
                }
            };
            return any(of(a), arm);
        }
        let mut fails = None;
        node.for_each_child(|c| fails = any(fails.take(), of(c)));
        fails
    }

    fn encode(&mut self, t: TermId, node: Node) -> BV {
        match node {
            Node::Const { w, value } => BV::from_u64(value, w as u32),
            Node::Leaf { w, leaf } => {
                let v = BV::new_const(format!("leaf{}", leaf.0), w as u32);
                self.leaves.push((leaf, v.clone()));
                v
            }
            Node::Un { op, w, a } => un(op, w as u32, self.value(a)),
            Node::Bin { op, w, a, b } => bin(op, w as u32, self.value(a), self.value(b)),
            Node::Ter { op, w, a, b, c } => {
                ter(op, w as u32, self.value(a), self.value(b), self.value(c))
            }
            Node::Extract { a, lo, w } => {
                self.value(a).extract(lo as u32 + w as u32 - 1, lo as u32)
            }
            Node::Concat { hi, lo } => self.value(hi).concat(self.value(lo)),
            Node::Zext { a, w } => self.value(a).zero_ext((w - self.g.width(a)) as u32),
            Node::Sext { a, w } => self.value(a).sign_ext((w - self.g.width(a)) as u32),
            Node::Load { .. } => unreachable!("see `load`"),
            Node::Sign {
                key,
                data,
                modifier,
            } => self.open_result(t, Function::Hash(key), &[data, modifier]),
            Node::Float { what, a, b, c } => {
                let terms = &[a, b, c][..what.operands()];
                let operands: Vec<Operand> = terms
                    .iter()
                    .map(|&term| Operand {
                        term,
                        bits: self.value(term).clone(),
                        constant: self.g.as_const(term),
                    })
                    .collect();
                let known = self.floats.encode(what, &operands, t);

                known.unwrap_or_else(|| self.open_result(t, Function::Float(what), terms))
            }
            Node::Raised { what, a, b, c } => {
                let terms = &[a, b, c][..what.operands()];

                self.open_result(t, Function::Raised(what), terms)
            }
            Node::Polynomial { op, w, a, b } => {
                polynomial::encode(op, w, self.value(a), self.value(b))
            }
        }
    }

    /// A variable for the term `t`, whose value z3 is told when it asks.
    fn open_result(&mut self, t: TermId, function: Function, operands: &[TermId]) -> BV {
        let n = self.results.len();
        let value = BV::new_const(format!("result{n}"), self.g.width(t).into());
        let operands = operands.iter().map(|&operand| self.value(operand).clone());
        let operands = operands.collect();
        self.results.push(OpenResult {
            function,
            operands,
            value: value.clone(),
            known: BTreeSet::new(),
        });

        value
    }

    /// That results of one function are equal if their operands are, unless
    /// there are many.
    fn equal_results(&self) -> Vec<Bool> {
        let mut facts = Vec::new();

        if self.results.len() > COMPARED_RESULTS {
            return facts;
        }

        for (n, result) in self.results.iter().enumerate() {
            let earlier = self.results[..n].iter();
            let same_function = earlier.filter(|other| other.function == result.function);

            facts.extend(same_function.map(|other| result.is_function(other)));
        }

        facts
    }

    /// What z3 could still be told about.
    fn open_parts(&self) -> String {
        let is_hash = |result: &OpenResult| matches!(result.function, Function::Hash(_));
        let mut parts = Vec::new();

        if !self.open.is_empty() {
            parts.push("table contents");
        }

        if self.results.iter().any(is_hash) {
            parts.push("signatures");
        }

        if !self.results.iter().all(is_hash) {
            parts.push("floating-point results");
        }

        parts.join(" and ")
    }

    fn load(&mut self, addr: TermId, size: u8) -> (BV, Option<Bool>) {
        let bits = size as u32 * 8;
        let k = self.g.known(addr);
        let a = self.value(addr).clone();
        let open: Vec<u32> = (0..64)
            .filter(|i| (k.zeros | k.ones) >> i & 1 == 0)
            .collect();
        let below = self.fails[addr.index()].clone();
        let (value, outside) = if open.len() as u32 <= TABLE_BITS {
            let entries: Vec<Option<u64>> = (0..1u64 << open.len())
                .map(|n| {
                    let at = open.iter().enumerate();
                    let at = at.fold(k.ones, |at, (i, to)| at | (n >> i & 1) << to);
                    self.g.rom().load(at, size)
                })
                .collect();
            let select: Vec<Bool> = open.iter().map(|&i| is_one(&a.extract(i, i))).collect();
            let value = choose(&entries, &select, &|e| BV::from_u64(e.unwrap_or(0), bits));
            let outside = choose(&entries, &select, &|e| BV::from_u64(e.is_none() as u64, 1));
            let fails = entries.contains(&None).then(|| is_one(&outside));
            (value, fails)
        } else {
            let n = self.open.len();
            let value = BV::new_const(format!("load{n}"), bits);
            let fails = Bool::new_const(format!("outside{n}"));
            self.open.push(OpenLoad {
                addr: a,
                size,
                value: value.clone(),
                fails: fails.clone(),
                known: BTreeSet::new(),
            });
            (value, Some(fails))
        };
        let fails = match (below, outside) {
            (Some(x), Some(y)) => Some(Bool::or(&[x, y])),
            (x, y) => x.or(y),
        };
        (value, fails)
    }
}

/// The entry that the bits in `select`, lowest first, are the number of.
fn choose(entries: &[Option<u64>], select: &[Bool], word: &impl Fn(Option<u64>) -> BV) -> BV {
    if entries.iter().all(|e| *e == entries[0]) {
        return word(entries[0]);
    }
    let (top, rest) = select.split_last().expect("one entry is left");
    let (low, high) = entries.split_at(entries.len() / 2);
    top.ite(&choose(high, rest, word), &choose(low, rest, word))
}

fn un(op: UnOp, w: u32, a: &BV) -> BV {
    // Number of zeros before the first one, looking at the bits in this order.
    let count = |order: &mut dyn Iterator<Item = u32>| {
        let bits: Vec<u32> = order.collect();
        let mut n = BV::from_u64(w as u64, w);
        for (i, at) in bits.into_iter().enumerate().rev() {
            n = is_one(&a.extract(at, at)).ite(&BV::from_u64(i as u64, w), &n);
        }
        n
    };
    match op {
        UnOp::Not => a.bvnot(),
        UnOp::Neg => a.bvneg(),
        UnOp::Ctz => count(&mut (0..w)),
        UnOp::Clz => count(&mut (0..w).rev()),
        UnOp::ParityEven => {
            let odd = (1..8).fold(a.extract(0, 0), |p, i| p.bvxor(a.extract(i, i)));
            odd.bvnot()
        }
    }
}

fn bin(op: BinOp, w: u32, a: &BV, b: &BV) -> BV {
    match op {
        BinOp::Add => a.bvadd(b),
        BinOp::Sub => a.bvsub(b),
        BinOp::Mul => a.bvmul(b),
        BinOp::MulHiU => a.zero_ext(w).bvmul(b.zero_ext(w)).extract(2 * w - 1, w),
        BinOp::MulHiS => a.sign_ext(w).bvmul(b.sign_ext(w)).extract(2 * w - 1, w),
        BinOp::And => a.bvand(b),
        BinOp::Or => a.bvor(b),
        BinOp::Xor => a.bvxor(b),
        // SMT-LIB shifts by the width or more the way `word` does.
        BinOp::Shl => a.bvshl(b),
        BinOp::Lshr => a.bvlshr(b),
        BinOp::Ashr => a.bvashr(b),
        BinOp::Eq => bit(&a.eq(b)),
        BinOp::Ult => bit(&a.bvult(b)),
        BinOp::Slt => bit(&a.bvslt(b)),
    }
}

fn ter(op: TerOp, w: u32, a: &BV, b: &BV, c: &BV) -> BV {
    let zero = || BV::from_u64(0, w);
    let low = |x: BV| x.extract(w - 1, 0);
    let by_zero = || c.eq(zero());
    // Division by zero has another result in SMT-LIB than in `word`.
    match op {
        TerOp::Ite => is_one(a).ite(b, c),
        TerOp::DivQU => {
            let q = a.concat(b).bvudiv(c.zero_ext(w));
            by_zero().ite(&zero(), &low(q))
        }
        TerOp::DivRU => {
            let r = a.concat(b).bvurem(c.zero_ext(w));
            by_zero().ite(b, &low(r))
        }
        TerOp::DivQS => {
            let q = a.concat(b).bvsdiv(c.sign_ext(w));
            by_zero().ite(&zero(), &low(q))
        }
        TerOp::DivRS => {
            let r = a.concat(b).bvsrem(c.sign_ext(w));
            by_zero().ite(b, &low(r))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::environment::{Environment, Signing};
    use crate::mem::{Image, Prot};
    use crate::polynomial::PolynomialOp;
    use crate::word::{self, mask};
    use std::collections::HashSet;
    use std::process::Command;
    use std::time::Instant;
    use z3::ast::{Ast, Dynamic, Int};

    fn next(s: &mut u64) -> u64 {
        *s ^= *s >> 12;
        *s ^= *s << 25;
        *s ^= *s >> 27;
        s.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    const UN: [UnOp; 5] = [UnOp::Not, UnOp::Neg, UnOp::Ctz, UnOp::Clz, UnOp::ParityEven];
    const BIN: [BinOp; 14] = [
        BinOp::Add,
        BinOp::Sub,
        BinOp::Mul,
        BinOp::MulHiU,
        BinOp::MulHiS,
        BinOp::And,
        BinOp::Or,
        BinOp::Xor,
        BinOp::Shl,
        BinOp::Lshr,
        BinOp::Ashr,
        BinOp::Eq,
        BinOp::Ult,
        BinOp::Slt,
    ];
    const TER: [TerOp; 5] = [
        TerOp::Ite,
        TerOp::DivQU,
        TerOp::DivRU,
        TerOp::DivQS,
        TerOp::DivRS,
    ];

    /// Every operation on numbers, computed by z3 and by `word`.
    #[test]
    fn encoding_agrees_with_word() {
        let mut seed = 7;
        for w in [1u8, 5, 8, 16, 32, 64] {
            let mut g = Graph::new(Arc::new(NoRom));
            let m = mask(w);
            let mut words = vec![0, 1, m >> 1, (m >> 1) + 1, m - (w > 1) as u64, m];
            words.extend([7 & m, 8 & m, w as u64 & m, (w as u64 - 1) & m]);
            words.extend((0..6).map(|_| next(&mut seed) & m));
            words.sort_unstable();
            words.dedup();
            let mut cases = Vec::new();
            for &a in &words {
                let ta = g.constant(w, a);
                for op in UN {
                    if w >= 8 || matches!(op, UnOp::Not | UnOp::Neg) {
                        let t = g.intern(Node::Un { op, w, a: ta });
                        cases.push((t, word::un(op, w, a)));
                    }
                }
                for &b in &words {
                    let tb = g.constant(w, b);
                    for op in BIN {
                        let t = g.intern(Node::Bin {
                            op,
                            w,
                            a: ta,
                            b: tb,
                        });
                        cases.push((t, word::bin(op, w, a, b)));
                    }
                    for op in TER {
                        let c = words[next(&mut seed) as usize % words.len()];
                        for c in [c, 0, m] {
                            let x = if op == TerOp::Ite { a & 1 } else { a };
                            let tx = g.constant(if op == TerOp::Ite { 1 } else { w }, x);
                            let tc = g.constant(w, c);
                            let t = g.intern(Node::Ter {
                                op,
                                w,
                                a: tx,
                                b: tb,
                                c: tc,
                            });
                            cases.push((t, word::ter(op, w, x, b, c)));
                        }
                    }
                }
            }
            for lo in 0..w {
                for n in 1..=w - lo {
                    let a = next(&mut seed) & m;
                    let ta = g.constant(w, a);
                    let t = g.intern(Node::Extract { a: ta, lo, w: n });
                    cases.push((t, word::extract(a, lo, n)));
                }
            }
            for lo_w in 1..=64 - w {
                let (a, b) = (next(&mut seed) & m, next(&mut seed) & mask(lo_w));
                let (hi, lo) = (g.constant(w, a), g.constant(lo_w, b));
                let t = g.intern(Node::Concat { hi, lo });
                cases.push((t, word::concat(a, b, lo_w)));
                let to = w + lo_w;
                let t = g.intern(Node::Zext { a: hi, w: to });
                cases.push((t, a));
                let t = g.intern(Node::Sext { a: hi, w: to });
                cases.push((t, word::sext64(a, w) as u64 & mask(to)));
            }
            for op in PolynomialOp::ALL.into_iter().filter(|op| op.has_width(w)) {
                for _ in 0..20 {
                    let a = next(&mut seed) & m;
                    let b = if op.is_product() {
                        next(&mut seed) & m
                    } else {
                        a
                    };
                    let (ta, tb) = (g.constant(w, a), g.constant(w, b));
                    let t = g.intern(Node::Polynomial {
                        op,
                        w,
                        a: ta,
                        b: tb,
                    });
                    cases.push((t, crate::polynomial::value(op, w, a, b)));
                }
            }
            z3::with_z3_config(&Config::new(), || {
                let roots: Vec<TermId> = cases.iter().map(|c| c.0).collect();
                let e = Encoder::new(&g, &roots);
                for (t, want) in &cases {
                    let got = e.value(*t).simplify().as_u64();
                    assert_eq!(got, Some(*want), "{:?} at width {w}", g.node(*t));
                }
            });
        }
    }

    /// What is known already helps where products are in the way.
    #[test]
    fn solutions_near_a_known_one() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [a, b, c, d, e] = ["a", "b", "c", "d", "e"].map(|n| g.input(n, 64));
        let near = [12_345, 678, 91_011, 1_213, 7];
        let (ab, cd) = (g.bin(BinOp::Mul, a, b), g.bin(BinOp::Mul, c, d));
        let sum = g.bin(BinOp::Add, ab, cd);
        let sum = g.bin(BinOp::Add, sum, e);
        let limits = Limits {
            work: 5_000_000,
            ..Limits::default()
        };
        // Only the last number has to change, or one factor as well.
        for (total, changed) in [(12_345 * 678 + 91_011 * 1_213, 0), (91_011, 1)] {
            let total = g.constant(64, total);
            let hundred = g.constant(64, 100);
            let wanted = [g.bin(BinOp::Eq, sum, total), g.bin(BinOp::Ult, e, hundred)];
            let answer = solve_near(&g, &wanted, &near, &limits);
            let Answer::Sat(found) = answer else {
                panic!("{answer:?}");
            };
            assert_eq!(g.eval(&wanted, &found), Ok(vec![1, 1]));
            let differ = (0..4).filter(|&i| found[i] != near[i]).count();
            assert_eq!(differ, changed);
        }
        // Without a solution near by, the question is still answered.
        let one = g.constant(64, 1);
        let odd = g.bin(BinOp::And, ab, one);
        let odd = g.extract(odd, 0, 1);
        let even = g.extract(a, 0, 1);
        let even = g.un(UnOp::Not, even);
        assert_eq!(solve_near(&g, &[odd, even], &near, &limits), Answer::Unsat);
    }

    /// Each of the values that are tried without z3, for the second variable.
    /// The first one, which is tried before it, keeps its value.
    #[test]
    fn solutions_that_are_guessed() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y] = ["x", "y"].map(|n| g.input(n, 8));
        let five = g.constant(8, 5);
        let same = g.bin(BinOp::Eq, x, five);
        for value in [10, 8, 0, 1, 255, 7] {
            let k = g.constant(8, value);
            let k = g.bin(BinOp::Eq, y, k);
            let both = g.bin(BinOp::And, same, k);
            let want = (value != 7).then(|| vec![5, value]);
            assert_eq!(guess(&g, &[both], &[5, 9]), want);
        }
        // One more than the largest number is 0.
        let most = g.constant(8, 255);
        let most = g.bin(BinOp::Eq, y, most);
        let other = g.un(UnOp::Not, most);
        assert_eq!(guess(&g, &[other], &[5, 255]), Some(vec![5, 0]));
    }

    /// Terms with loads stay in the graph that has the image.
    #[test]
    fn a_known_solution_does_not_help_with_loads() {
        let mut g = tables();
        let [a, b] = ["a", "b"].map(|n| g.input(n, 64));
        let i = g.input("i", 8);
        let base = g.constant(64, 0x5000);
        let index = g.zext(i, 64);
        let addr = g.bin(BinOp::Add, base, index);
        let entry = g.load(addr, 1);
        let product = g.bin(BinOp::Mul, a, b);
        let (six, nine) = (g.constant(64, 6), g.constant(8, 9));
        let wanted = [
            g.bin(BinOp::Eq, product, six),
            g.bin(BinOp::Eq, entry, nine),
        ];
        let answer = solve_near(&g, &wanted, &[2, 5, 0], &Limits::default());
        let Answer::Sat(found) = answer else {
            panic!("{answer:?}");
        };
        assert_eq!(found[2], 246);
        assert_eq!(g.eval(&wanted, &found), Ok(vec![1, 1]));
    }

    /// Claims that hold whatever the products are, and claims that do not.
    #[test]
    fn products_are_worked_out_only_if_that_matters() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y, z] = ["x", "y", "z"].map(|n| g.input(n, 64));
        let xy = g.bin(BinOp::Mul, x, y);
        let high = g.bin(BinOp::MulHiU, xy, z);
        let quotient = g.ter(TerOp::DivQU, xy, z, high);
        // max(high - quotient, 0) in two spellings.
        let less = g.bin(BinOp::Ult, high, quotient);
        let more = g.bin(BinOp::Ult, quotient, high);
        let difference = g.bin(BinOp::Sub, high, quotient);
        let zero = g.constant(64, 0);
        let a = g.ter(TerOp::Ite, less, zero, difference);
        let b = g.ter(TerOp::Ite, more, difference, zero);
        let small = Limits {
            work: 1_000_000,
            ..Limits::default()
        };
        assert_eq!(prove_equal(&mut g, &[], a, b, &small), Proof::Proved);
        let plain = Limits {
            plain: true,
            ..small
        };
        let hard = prove_equal(&mut g, &[], a, b, &plain);
        assert!(matches!(hard, Proof::Unknown(_)), "{hard:?}");
        let less = g.bin(BinOp::Ult, x, y);
        let a = g.ter(TerOp::Ite, less, xy, x);
        let Proof::Refuted(at) = prove_equal(&mut g, &[], a, xy, &Limits::default()) else {
            panic!("they differ for 2 and 1");
        };
        let values = g.eval(&[a, xy], &at).unwrap();
        assert_ne!(values[0], values[1]);

        // No square ends in the bits 10, which only the product itself shows.
        let v = g.input("v", 12);
        let square = g.bin(BinOp::Mul, v, v);
        let low = g.extract(square, 0, 2);
        let two = g.constant(2, 2);
        let ends = g.bin(BinOp::Eq, low, two);
        let (general, wanted) = generalize(&g, &[ends]).unwrap();
        let answer = solve(&general, &wanted, &Limits::default());
        assert!(matches!(answer, Answer::Sat(_)), "{answer:?}");
        assert_eq!(solve(&g, &[ends], &Limits::default()), Answer::Unsat);
    }

    /// The three outcomes, on several threads at once.
    #[test]
    fn all_three_answers_on_many_threads() {
        std::thread::scope(|s| {
            for n in 0..4u64 {
                s.spawn(move || {
                    let mut g = Graph::new(Arc::new(NoRom));
                    let _unused = g.input("unused", 8);
                    let x = g.input("x", 64);
                    let y = g.input("y", 64);
                    let limits = Limits::default();
                    // x * 3 == 9 + 3n has the one solution 3 + n.
                    let three = g.constant(64, 3);
                    let k = g.constant(64, 9 + 3 * n);
                    let product = g.bin(BinOp::Mul, x, three);
                    let found = g.bin(BinOp::Eq, product, k);
                    assert_eq!(solve(&g, &[found], &limits), Answer::Sat(vec![0, 3 + n, 0]));
                    let other = g.constant(64, 4 + n);
                    let other = g.bin(BinOp::Eq, x, other);
                    assert_eq!(solve(&g, &[found, other], &limits), Answer::Unsat);
                    assert_eq!(
                        prove(&mut g, &[found], other, &limits),
                        Proof::Refuted(vec![0, 3 + n, 0])
                    );
                    // Factoring a product of two 32-bit primes takes longer
                    // than this limit allows.
                    let small = Limits {
                        work: 20_000,
                        ..limits
                    };
                    let k = g.constant(64, 4_294_967_291 * 4_294_967_279);
                    let xy = g.bin(BinOp::Mul, x, y);
                    let factors = g.bin(BinOp::Eq, xy, k);
                    let max = g.constant(64, 0xffff_ffff);
                    let one = g.constant(64, 1);
                    let mut wanted = vec![factors];
                    for v in [x, y] {
                        let c = g.bin(BinOp::Ult, max, v);
                        wanted.push(g.un(UnOp::Not, c));
                        wanted.push(g.bin(BinOp::Ult, one, v));
                    }
                    let answer = solve(&g, &wanted, &small);
                    assert!(matches!(answer, Answer::Unknown(_)), "{answer:?}");
                });
            }
        });
    }

    /// An image with 256 bytes i -> 255 - i at 0x5000 and 4,096 words
    /// i -> 3 * i at 0x10000.
    fn tables() -> Graph {
        let mut image = Image::new();
        let small: Vec<u8> = (0..=255).rev().collect();
        let large: Vec<u8> = (0..4096u64).flat_map(|i| (3 * i).to_le_bytes()).collect();
        for (start, bytes) in [(0x5000, &small), (0x10000, &large)] {
            image.map_zero(start, bytes.len() as u64, Prot::READ);
            image.write(start, bytes).unwrap();
        }
        Graph::new(Arc::new(image))
    }

    #[test]
    fn small_tables_are_exact() {
        let mut g = tables();
        let x = g.input("x", 8);
        let base = g.constant(64, 0x5000);
        let index = g.zext(x, 64);
        let addr = g.bin(BinOp::Add, base, index);
        let entry = g.load(addr, 1);
        let want = g.un(UnOp::Not, x);
        let limits = Limits {
            rounds: 0,
            ..Limits::default()
        };
        assert!(prove_equal(&mut g, &[], entry, want, &limits).is_proved());
        assert!(matches!(
            prove_equal(&mut g, &[], entry, x, &limits),
            Proof::Refuted(_)
        ));
    }

    fn signing() -> Graph {
        let mut image = Image::new();
        image.set_environment(Environment::apple(Signing::Arm64e));

        Graph::new(Arc::new(image))
    }

    #[test]
    fn hashes_are_filled_in_on_demand() {
        let mut g = signing();
        let x = g.input("x", 64);
        let context = g.constant(64, 0x1234);
        let hash = g.sign(KeyName::Ib, x, context);
        let key = g.keys()[&KeyName::Ib];
        let limits = Limits::default();

        let mut is_below_8_and_gives = |data: u64| {
            let value = g.constant(64, key.hash(data, 0x1234));
            let end = g.constant(64, 8);
            let below = g.bin(BinOp::Ult, x, end);
            let same = g.bin(BinOp::Eq, hash, value);

            solve(&g, &[below, same], &limits)
        };

        assert_eq!(is_below_8_and_gives(5), Answer::Sat(vec![5]));
        assert_eq!(is_below_8_and_gives(9), Answer::Unsat);

        // One question for each value that x can have, and too few rounds.
        let short = Limits {
            rounds: 3,
            ..limits
        };
        let value = g.constant(64, key.hash(9, 0x1234));
        let end = g.constant(64, 8);
        let below = g.bin(BinOp::Ult, x, end);
        let same = g.bin(BinOp::Eq, hash, value);
        let answer = solve(&g, &[below, same], &short);

        let Answer::Unknown(why) = answer else {
            panic!("{answer:?}");
        };
        assert_eq!(why, "signatures still open after 3 rounds");
    }

    /// Two ways to write the operands, which z3 has to find equal. Under
    /// another key nothing is known about the values.
    #[test]
    fn equal_operands_have_equal_hashes() {
        let mut g = signing();
        let [x, y] = ["x", "y"].map(|name| g.input(name, 64));
        let both = g.bin(BinOp::And, x, y);
        let any = g.bin(BinOp::Or, x, y);
        let twice = g.bin(BinOp::Add, both, any);
        let sum = g.bin(BinOp::Add, x, y);
        assert_ne!(twice, sum, "no rule knows this one");

        let first = g.sign(KeyName::Ib, twice, x);
        let second = g.sign(KeyName::Ib, sum, x);
        let other = g.sign(KeyName::Db, sum, x);
        let limits = Limits::default();

        assert!(prove_equal(&mut g, &[], first, second, &limits).is_proved());

        let Proof::Refuted(at) = prove_equal(&mut g, &[], first, other, &limits) else {
            panic!("the keys differ");
        };
        let values = g.eval(&[first, other], &at).unwrap();
        assert_ne!(values[0], values[1]);
    }

    #[test]
    fn large_tables_are_filled_in_on_demand() {
        let mut g = tables();
        let x = g.input("x", 64);
        let base = g.constant(64, 0x10000);
        let three = g.constant(64, 3);
        let offset = g.bin(BinOp::Shl, x, three);
        let addr = g.bin(BinOp::Add, base, offset);
        let entry = g.load(addr, 8);
        let k = g.constant(64, 3 * 1234);
        let found = g.bin(BinOp::Eq, entry, k);
        let six = g.constant(64, 1240);
        let near = g.bin(BinOp::Ult, x, six);
        let k = g.constant(64, 1230);
        let below = g.bin(BinOp::Ult, x, k);
        let above = g.un(UnOp::Not, below);
        let limits = Limits::default();
        assert_eq!(
            solve(&g, &[found, near, above], &limits),
            Answer::Sat(vec![1234])
        );
        // The same word is not in the ten entries before that.
        let k = g.constant(64, 1220);
        let below = g.bin(BinOp::Ult, x, k);
        let low = g.un(UnOp::Not, below);
        let k = g.constant(64, 1230);
        let high = g.bin(BinOp::Ult, x, k);
        assert_eq!(solve(&g, &[found, low, high], &limits), Answer::Unsat);
        // Too few rounds is not an answer.
        let limits = Limits {
            rounds: 3,
            ..limits
        };
        assert!(matches!(
            solve(&g, &[found, low, high], &limits),
            Answer::Unknown(_)
        ));
    }

    /// An assignment for which a term has no value solves nothing. One that
    /// only skips a failing load is as good as any other.
    #[test]
    fn failing_loads_are_not_solutions() {
        let mut g = tables();
        let x = g.input("x", 64);
        let c = g.input("c", 1);
        let entry = g.load(x, 1);
        let zero = g.constant(8, 0);
        let is_zero = g.bin(BinOp::Eq, entry, zero);
        let first = g.constant(64, 0x1_0000);
        let low = g.bin(BinOp::Ult, x, first);
        let limits = Limits::default();
        // Below the second table only the last byte of the first is 0, and the
        // rest of its page.
        let Answer::Sat(v) = solve(&g, &[is_zero, low], &limits) else {
            panic!("there are zeros in the page of the first table");
        };
        assert!((0x50ff..0x6000).contains(&v[0]), "{v:x?}");
        let page = g.constant(64, 0x5000);
        let before = g.bin(BinOp::Ult, x, page);
        assert_eq!(solve(&g, &[is_zero, before], &limits), Answer::Unsat);
        let either = g.ter(TerOp::Ite, c, is_zero, before);
        let Answer::Sat(v) = solve(&g, &[either, before], &limits) else {
            panic!("the load is not needed when c is 0");
        };
        assert_eq!(v[1], 0);
    }

    /// A one-bit input `x`, the byte at 0x4000 or, if `x` is 1, at 0x5000,
    /// which is not mapped, and whether that byte is 0. The table is small
    /// enough to be written out, and half of it is missing.
    fn table_with_a_hole() -> (Graph, [TermId; 3]) {
        let mut image = Image::new();
        image.map_zero(0x4000, 0x1000, Prot::READ);
        image.map_zero(0x7000, 0x1000, Prot::READ);
        let mut g = Graph::new(Arc::new(image));
        let x = g.input("x", 1);
        let low = g.constant(12, 0);
        let high = g.constant(51, 2);
        let page = g.concat(x, low);
        let addr = g.concat(high, page);
        let entry = g.load(addr, 1);
        let zero = g.constant(8, 0);
        let is_zero = g.bin(BinOp::Eq, entry, zero);
        (g, [x, entry, is_zero])
    }

    #[test]
    fn a_hole_in_a_small_table_has_no_value() {
        let limits = Limits::default();
        let (mut g, [x, entry, is_zero]) = table_with_a_hole();
        assert_eq!(solve(&g, &[is_zero, x], &limits), Answer::Unsat);
        assert_eq!(solve(&g, &[is_zero], &limits), Answer::Sat(vec![0]));
        // Neither has a load from an address that has none.
        let base = g.constant(56, 0x70);
        let addr = g.concat(base, entry);
        let outer = g.load(addr, 1);
        let zero = g.constant(8, 0);
        let t = g.bin(BinOp::Eq, outer, zero);
        assert_eq!(solve(&g, &[t], &limits), Answer::Sat(vec![0]));
        assert_eq!(solve(&g, &[t, x], &limits), Answer::Unsat);
    }

    /// The solver is told about whole ranges of addresses that are not mapped.
    /// The first address after one, and the last before it, are fine.
    #[test]
    fn the_edges_of_a_gap_are_exact() {
        for size in [1u8, 8] {
            let mut image = Image::new();
            image.map_zero(0x5000, 0x1000, Prot::READ);
            image.write(0x5000, &[7; 0x1000]).unwrap();
            let mut g = Graph::new(Arc::new(image));
            let c = g.input("c", 1);
            let sevens = g.constant(8 * size, 0x0707_0707_0707_0707 & mask(8 * size));
            let last = 0x6000 - size as u64;
            // The two addresses differ in more bits than a table may have. In
            // one of the two orders the solver tries the unmapped one first.
            for (mapped, unmapped) in [(0x5000, 0x0fff), (last, 0x7fff_ffff_a000)] {
                for select in [0, 1] {
                    let (m, u) = (g.constant(64, mapped), g.constant(64, unmapped));
                    let (x, y) = if select == 1 { (m, u) } else { (u, m) };
                    let addr = g.ter(TerOp::Ite, c, x, y);
                    let entry = g.load(addr, size);
                    let found = g.bin(BinOp::Eq, entry, sevens);
                    let answer = solve(&g, &[found], &Limits::default());
                    assert_eq!(answer, Answer::Sat(vec![select]), "{size} {mapped:#x}");
                }
            }
        }
    }

    /// Any other key has another hash, but z3 does not find one.
    #[test]
    fn what_nearly_everything_solves_is_solved() {
        let mut g = Graph::new(Arc::new(NoRom));
        let key = g.input("key", 64);
        let by = g.constant(64, 29);
        let mut hash = key;
        for _ in 0..3 {
            let square = g.bin(BinOp::Mul, hash, hash);
            let sum = g.bin(BinOp::Add, square, key);
            let high = g.bin(BinOp::Lshr, sum, by);
            hash = g.bin(BinOp::Xor, sum, high);
        }
        let near = [0x1234_5678_9abc_def1];
        let old = g.eval(&[hash], &near).unwrap()[0];
        let old = g.constant(64, old);
        let same = g.bin(BinOp::Eq, hash, old);
        let other = g.un(UnOp::Not, same);
        let little = Limits {
            work: 1_000,
            ..Limits::default()
        };
        assert!(matches!(solve(&g, &[other], &little), Answer::Unknown(_)));
        let Answer::Sat(found) = solve_near(&g, &[other], &near, &little) else {
            panic!("not solved")
        };
        assert_eq!(g.eval(&[other], &found), Ok(vec![1]));
        // Two variables that both have to change are left to z3.
        let y = g.input("y", 64);
        let zero = g.constant(64, 0);
        let wanted = [g.bin(BinOp::Eq, key, zero), g.bin(BinOp::Eq, y, zero)];
        let answer = solve_near(&g, &wanted, &[5, 5], &Limits::default());
        assert_eq!(answer, Answer::Sat(vec![0, 0]));
    }

    /// Thousands of loads that are each written down as a table would make z3
    /// run out of memory before it starts. In several threads at once this
    /// ended the process.
    #[test]
    fn a_query_that_is_too_large_is_not_put() {
        let mut g = tables();
        let x = g.input("big", 64);
        let index = g.constant(64, 0x3ff);
        let mut sum = g.constant(64, 0);
        // 1,000 different loads from 31 tables of 1,024 bytes.
        for n in 0..1000 {
            let base = g.constant(64, 0x10000 + n % 31 * 0x400);
            let shifted = g.constant(64, n % 50);
            let moved = g.bin(BinOp::Lshr, x, shifted);
            let low = g.bin(BinOp::And, moved, index);
            let addr = g.bin(BinOp::Add, base, low);
            let entry = g.load(addr, 1);
            let entry = g.zext(entry, 64);
            sum = g.bin(BinOp::Add, sum, entry);
        }
        let zero = g.constant(64, 0);
        let wanted = g.bin(BinOp::Eq, sum, zero);
        assert!(
            size(&g, &[wanted]) > 4_000_000,
            "the tables are written down"
        );
        let answers = std::thread::scope(|s| {
            let ask = || s.spawn(|| solve(&g, &[wanted], &Limits::default()));
            let all: Vec<_> = (0..4).map(|_| ask()).collect();
            all.into_iter()
                .map(|t| t.join().unwrap())
                .collect::<Vec<_>>()
        });
        for answer in answers {
            let Answer::Unknown(why) = answer else {
                panic!("{answer:?}")
            };
            assert!(why.contains("terms"), "{why}");
        }
    }

    /// All conditions of a query count, not only the first.
    #[test]
    fn the_size_of_a_query_is_that_of_all_its_conditions() {
        let mut g = tables();
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let one = g.constant(64, 1);
        // x and 1, four terms for a comparison, and three for a condition.
        let easy = g.bin(BinOp::Eq, x, one);
        let sum = g.bin(BinOp::Add, x, y);
        let harder = g.bin(BinOp::Eq, sum, one);
        assert_eq!((size(&g, &[easy]), size(&g, &[easy, harder])), (9, 18));
        for (terms, enough) in [(17, false), (18, true)] {
            let limits = Limits {
                terms,
                ..Limits::default()
            };
            for wanted in [[easy, harder], [harder, easy]] {
                let answer = solve(&g, &wanted, &limits);
                assert_eq!(answer == Answer::Sat(vec![1, 0]), enough, "{answer:?}");
            }
        }
    }

    /// The terms that z3 holds for some conditions, each counted once, with
    /// one fact for each table that is not written down.
    fn held(g: &Graph, wanted: &[TermId]) -> u64 {
        z3::with_z3_config(&Config::new(), || {
            let mut e = Encoder::new(g, wanted);
            let mut open: Vec<Dynamic> = Vec::new();
            for &t in wanted {
                open.push(is_one(e.value(t)).into());
                open.extend(e.fails[t.index()].iter().map(|f| f.not().into()));
            }
            open.extend(e.open.iter_mut().map(|load| load.fact(g, 0x10000).into()));
            let mut seen = HashSet::new();
            while let Some(term) = open.pop() {
                if seen.insert(term.get_z3_ast()) {
                    open.extend(term.children());
                }
            }
            seen.len() as u64
        })
    }

    /// Those and the estimate, for a condition that depends on `t`.
    fn held_and_estimated(g: &mut Graph, t: TermId) -> (u64, u64) {
        // Without a rewrite rule, which could make something else of it.
        let wanted = [g.intern(Node::Extract { a: t, lo: 0, w: 1 })];
        (held(g, &wanted), size(g, &wanted))
    }

    /// Eight bytes from [`tables`] or from an address that is not mapped, as
    /// the lowest bit of `v` says.
    fn may_fail(g: &mut Graph, v: TermId) -> TermId {
        let bit = g.extract(v, 0, 1);
        let there = g.constant(64, 0x5000);
        let away = g.constant(64, 0x9000);
        let addr = g.ter(TerOp::Ite, bit, there, away);
        g.load(addr, 8)
    }

    /// For every operation, the estimate is at least what the encoder makes,
    /// and not a lot more. Of a few in a row that are alike, so that nothing
    /// else makes up for one that is counted too low. And of one alone, because
    /// a few share their constants.
    #[test]
    fn no_operation_has_more_terms_than_estimated() {
        for w in [8, 64] {
            for loads in [false, true] {
                let mut g = tables();
                let [x, y, z] = ["x", "y", "z"].map(|n| {
                    let v = g.input(n, 64);
                    let word = if loads { may_fail(&mut g, v) } else { v };
                    g.extract(word, 0, w)
                });
                let mut chain = |what: &str, link: &dyn Fn(&mut Graph, TermId, u8) -> Node| {
                    for links in [1, 40] {
                        let mut t = x;
                        for i in 0..links {
                            let node = link(&mut g, t, i);
                            t = g.intern(node);
                            if g.width(t) < w {
                                t = g.intern(Node::Zext { a: t, w });
                            }
                        }
                        let (held, most) = held_and_estimated(&mut g, t);
                        let fits = held <= most && (links == 1 || most <= 2 * held);
                        assert!(fits, "{what} {w} {loads} {links}: {held} terms, not {most}");
                    }
                };
                for op in UN {
                    chain(&format!("{op:?}"), &|_, a, _| Node::Un { op, w, a });
                }
                for op in BIN {
                    chain(&format!("{op:?}"), &|_, a, _| Node::Bin { op, w, a, b: y });
                    let node = |g: &mut Graph, a, i| {
                        let b = g.constant(w, 100 + i as u64);
                        Node::Bin { op, w, a, b }
                    };
                    chain(&format!("{op:?} of constants"), &node);
                }
                for op in TER {
                    let node = |g: &mut Graph, t, i| {
                        let bit = Node::Extract {
                            a: t,
                            lo: i % w,
                            w: 1,
                        };
                        let a = if op == TerOp::Ite { g.intern(bit) } else { t };
                        let (b, c) = if op == TerOp::Ite { (y, t) } else { (y, z) };
                        Node::Ter { op, w, a, b, c }
                    };
                    chain(&format!("{op:?}"), &node);
                }
                let half = |g: &mut Graph, a, lo| g.intern(Node::Extract { a, lo, w: w / 2 });
                chain("concat", &|g, t, i| Node::Concat {
                    hi: half(g, t, i % (w / 2)),
                    lo: half(g, y, i % (w / 2)),
                });
                chain("sext", &|g, t, i| Node::Sext {
                    a: half(g, t, i % (w / 2)),
                    w,
                });
            }
        }
    }

    /// The same for tables, with and without entries that are missing, and for
    /// an index that may have no value either.
    #[test]
    fn no_table_has_more_terms_than_estimated() {
        for (hole, below) in [(false, false), (true, false), (true, true)] {
            for open in below as u8..=11 {
                let mut g = tables();
                let x = g.input("x", 64);
                let index = if below { may_fail(&mut g, x) } else { x };
                let mut addr = g.constant(64, 0x10008);
                // Another word, and not 0, for each value of the low bits, and
                // nothing at all if the last one is 1.
                let last = open - (hole && open > 0) as u8;
                for i in 0..open {
                    let bit = g.extract(index, i, 1);
                    let wide = g.zext(bit, 64);
                    let to = g.constant(64, if i == last { 15 } else { 4 + i as u64 });
                    let moved = g.bin(BinOp::Shl, wide, to);
                    addr = g.bin(BinOp::Or, addr, moved);
                }
                let entry = g.load(addr, 8);
                assert_eq!(g.can_fail(entry), hole && open > 0);
                let (held, most) = held_and_estimated(&mut g, entry);
                let fits = held <= most;
                assert!(fits, "{open} {hole} {below}: {held} terms, not {most}");
                if below {
                    // Of the load alone, without what its address may have
                    // been given too much.
                    let (before, estimated) = held_and_estimated(&mut g, addr);
                    let (held, most) = (held - before, most - estimated);
                    assert!(held <= most, "{open}: {held} terms more, not {most}");
                }
            }
        }
    }

    /// Run a test of this module in a process of its own, where no other test
    /// uses z3 and nothing is lost if it crashes. Returns true in that process.
    fn on_its_own(test: &str) -> bool {
        const MARK: &str = "DEVIRT_TEST_ON_ITS_OWN";
        if std::env::var_os(MARK).is_some() {
            return true;
        }
        let mut process = Command::new(std::env::current_exe().unwrap());
        process.args(["--exact", &format!("smt::tests::{test}")]);
        let output = process.env(MARK, "1").output().unwrap();
        let text = String::from_utf8_lossy(&output.stdout);
        let passed = output.status.success() && text.contains("1 passed");
        assert!(passed, "{}: {text}", output.status);
        false
    }

    /// Queries that are each within the limits stay below the memory at which
    /// the z3 crate panics, however many go on at once. All numbers are a
    /// tenth of the real ones here.
    #[test]
    fn many_large_queries_have_room_together() {
        if !on_its_own("many_large_queries_have_room_together") {
            return;
        }
        const PART: u32 = 10;
        let all = Limits::default();
        let limits = Limits {
            terms: all.terms / PART,
            memory: all.memory / PART,
            ..all
        };
        let ask = |links: u64, seed: u64| {
            let mut g = Graph::new(Arc::new(NoRom));
            let (x, y) = (g.input("x", 64), g.input("y", 64));
            let mut sum = x;
            for i in 0..links {
                let k = g.constant(64, (seed + i) << 40 | 1);
                let mixed = g.bin(BinOp::Xor, sum, k);
                sum = g.bin(BinOp::Add, mixed, y);
            }
            let zero = g.constant(64, 0);
            let wanted = [g.bin(BinOp::Eq, sum, zero)];
            let share = size(&g, &wanted) as f64 / limits.terms as f64;
            (solve(&g, &wanted, &limits), share)
        };
        // The first query sets the memory limit of the process.
        assert!(matches!(ask(1, 0).0, Answer::Sat(_)));
        z3::set_global_param("memory_max_size", &(MEMORY_MIB / PART).to_string());
        TAKEN.lock().unwrap().room = TERMS_AT_ONCE / PART as u64;
        std::thread::scope(|s| {
            for n in 0..6 {
                s.spawn(move || {
                    let (answer, share) = ask(limits.terms as u64 / 3 - 10, n << 20);
                    assert!((0.99..1.0).contains(&share), "{share}");
                    println!("{answer:?}");
                });
            }
        });
        assert!(matches!(ask(1, 0).0, Answer::Sat(_)));
    }

    /// A query that runs out of memory only because of another one gets the
    /// answer that it has without it.
    #[test]
    fn other_queries_do_not_change_an_answer() {
        if !on_its_own("other_queries_do_not_change_an_answer") {
            return;
        }
        let mut g = Graph::new(Arc::new(NoRom));
        let x = g.input("x", 64);
        let mut mixed = x;
        for i in 0..100_000 {
            let k = g.constant(64, i << 40 | 1);
            mixed = g.intern(Node::Bin {
                op: BinOp::Xor,
                w: 64,
                a: mixed,
                b: k,
            });
        }
        let one = g.constant(64, 1);
        let easy = g.bin(BinOp::Eq, x, one);
        // Enough for the contexts, which take 17 each, and not for the terms.
        let limits = Limits {
            memory: 100,
            ..Limits::default()
        };
        let want = Answer::Sat(vec![1]);
        assert_eq!(solve(&g, &[easy], &limits), want);
        std::thread::scope(|s| {
            let share = Share::take(1);
            let asked = z3::with_z3_config(&Config::new(), || {
                let _large = Encoder::new(&g, &[mixed]);
                let asked = s.spawn(|| solve(&g, &[easy], &limits));
                // It has to wait until this memory is free again. Its first
                // try is over when its share is back.
                while !asked.is_finished() {
                    let taken = TAKEN.lock().unwrap();
                    if (taken.shares, taken.terms) == (share.number + 1, share.terms) {
                        break;
                    }
                    drop(taken);
                    std::thread::yield_now();
                }
                asked
            });
            drop(share);
            assert_eq!(asked.join().unwrap(), want);
        });
        assert_eq!(TAKEN.lock().unwrap().shares, 4);
    }

    /// A query that needs all the room gets it before a small one that comes
    /// later, although there is room for that one at once.
    #[test]
    fn queries_are_served_in_the_order_in_which_they_come() {
        if !on_its_own("queries_are_served_in_the_order_in_which_they_come") {
            return;
        }
        let wait_for = |asked: u64| {
            while TAKEN.lock().unwrap().asked < asked {
                std::thread::yield_now();
            }
        };
        let first = Share::take(1);
        std::thread::scope(|s| {
            let large = s.spawn(|| Share::take(u64::MAX).number);
            wait_for(2);
            let small = s.spawn(|| Share::take(1).number);
            wait_for(3);
            drop(first);
            assert_eq!([large, small].map(|t| t.join().unwrap()), [2, 3]);
        });
    }

    /// A query was not alone if another one came later, even if that one has
    /// ended before.
    #[test]
    fn a_query_that_others_joined_was_not_alone() {
        if !on_its_own("a_query_that_others_joined_was_not_alone") {
            return;
        }
        let first = Share::take(5);
        assert!(first.was_alone());
        let second = Share::take(5);
        assert!(!first.was_alone() && !second.was_alone());
        drop(second);
        assert!(!first.was_alone());
        drop(first);
        assert!(Share::take(5).was_alone());
    }

    /// The search of z3 ends without a word when it has no memory.
    #[test]
    fn a_query_that_ends_for_memory_is_known() {
        for why in ["max. memory exceeded", "no reason given"] {
            assert!(is_for_memory(why), "{why}");
        }
        for why in ["timeout", "max. resource limit exceeded"] {
            assert!(!is_for_memory(why), "{why}");
        }
    }

    /// Why z3 must not let another solver answer if the incremental one fails:
    /// that one is asked again in the next round, and is wrong then.
    #[test]
    fn a_solver_that_fails_is_not_replaced() {
        let limits = Limits::default();
        let word = |v: u64| BV::from_u64(v, 32);
        z3::with_z3_config(&Config::new(), || {
            let solver = new_solver(&limits, false);
            let set_memory = |most: u32| {
                let mut params = Params::new();
                params.set_u32("max_memory", most);
                solver.set_params(&params).unwrap();
            };
            let [x, y] = ["x", "y"].map(|name| BV::new_const(name, 32));
            solver.assert((&x * &y).eq(word(35)));
            solver.assert(x.bvult(word(10)));
            assert_eq!(solver.check(), SatResult::Sat);
            solver.assert(y.bvult(word(10)));
            assert_eq!(solver.check(), SatResult::Sat);
            solver.assert((&x + &y).eq(word(12)));
            set_memory(1);
            assert_eq!(solver.check(), SatResult::Unknown);
            // x is 5 or 7, so this is impossible.
            set_memory(limits.memory);
            solver.assert((&x & word(1)).eq(word(0)));
            assert_eq!(solver.check(), SatResult::Sat, "z3 has been repaired");
        });
        // The incremental solver fails for integers, too. The other one, which
        // knows them, is not asked.
        z3::with_z3_config(&Config::new(), || {
            let solver = new_solver(&limits, false);
            solver.assert(BV::new_const("x", 32).bvult(word(10)));
            assert_eq!(solver.check(), SatResult::Sat);
            solver.assert(Int::new_const("n").gt(Int::from_i64(5)));
            assert_eq!(solver.check(), SatResult::Unknown);
        });
    }

    /// The general form of a question with many sums can take minutes to find,
    /// and z3's limits do not end that.
    #[test]
    fn the_search_for_sums_comes_to_an_end() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y] = ["x", "y"].map(|n| g.input(n, 64));
        let k = g.constant(64, 12_345);
        // One long sum with 1,000 parts that are compared and have no name to
        // give, and then 1,000 sums that have one.
        let mut long: Vec<TermId> = [x, y].map(|v| g.bin(BinOp::Ult, v, k)).to_vec();
        let mut sum = x;
        for i in 0..4000 {
            sum = g.intern(Node::Bin {
                op: BinOp::Add,
                w: 64,
                a: sum,
                b: if i % 2 == 0 { y } else { x },
            });
            if i % 4 == 0 {
                long.push(g.bin(BinOp::Ult, sum, k));
            }
        }
        for _ in 0..1000 {
            let z = g.input("z", 64);
            let sum = g.bin(BinOp::Add, z, y);
            long.push(g.bin(BinOp::Ult, sum, k));
        }
        // Many short ones that have one.
        let mut many = Vec::new();
        for i in 0..10_000 {
            let z = g.input("z", 64);
            let k = g.constant(64, 1000 + i);
            let mixed = g.bin(BinOp::Xor, y, k);
            let sum = g.bin(BinOp::Add, z, mixed);
            many.push(g.bin(BinOp::Ult, sum, k));
        }
        let limits = Limits {
            work: 1000,
            seconds: 1,
            ..Limits::default()
        };
        for wanted in [long, many] {
            let begun = Instant::now();
            let answer = solve(&g, &wanted, &limits);
            assert!(matches!(answer, Answer::Unknown(_)), "{answer:?}");
            assert!(begun.elapsed().as_secs() < 15, "{:?}", begun.elapsed());
        }
    }

    /// A question that is too large is refused, even if its general form would
    /// not be.
    #[test]
    fn the_size_is_looked_at_first() {
        let mut g = Graph::new(Arc::new(NoRom));
        let [x, y] = ["x", "y"].map(|n| g.input(n, 64));
        let mut product = x;
        for i in 0..20 {
            let k = g.constant(64, 1000 + i);
            let mixed = g.bin(BinOp::Xor, product, k);
            product = g.bin(BinOp::Mul, mixed, y);
        }
        let wanted = [(product, x), (x, product)].map(|(a, b)| g.bin(BinOp::Ult, a, b));
        let limits = Limits {
            work: 1_000_000,
            ..Limits::default()
        };
        assert_eq!(solve(&g, &wanted, &limits), Answer::Unsat);
        let terms = size(&g, &wanted) as u32 - 1;
        let (general, less) = generalize(&g, &wanted).unwrap();
        assert!(size(&general, &less) < terms as u64);
        let answer = solve(&g, &wanted, &Limits { terms, ..limits });
        assert!(matches!(answer, Answer::Unknown(_)), "{answer:?}");

        // With the value of one factor, a product is smaller as well.
        let product = g.bin(BinOp::Mul, x, y);
        let k = g.constant(64, 35);
        let wanted = [g.bin(BinOp::Eq, product, k)];
        let terms = size(&g, &wanted) as u32;
        let near = [5, 100];
        for (terms, found) in [(terms, true), (terms - 1, false)] {
            let answer = solve_near(&g, &wanted, &near, &Limits { terms, ..limits });
            assert_eq!(answer == Answer::Sat(vec![5, 7]), found, "{answer:?}");
        }
    }

    /// Running into the limit is an answer, and the next query is not affected.
    #[test]
    fn the_memory_limit_ends_a_query_in_good_order() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let one = g.constant(64, 1);
        let k = g.constant(64, 4_294_967_291 * 4_294_967_279);
        let product = g.bin(BinOp::Mul, x, y);
        let mut wanted = vec![g.bin(BinOp::Eq, product, k)];
        wanted.extend([x, y].map(|v| g.bin(BinOp::Ult, one, v)));
        let limits = Limits {
            memory: 1,
            ..Limits::default()
        };
        let answer = solve(&g, &wanted, &limits);
        assert!(matches!(&answer, Answer::Unknown(_)), "{answer:?}");
        let easy = g.bin(BinOp::Eq, x, one);
        assert_eq!(
            solve(&g, &[easy], &Limits::default()),
            Answer::Sat(vec![1, 0])
        );
    }

    /// A choice has no value if its condition has none, whatever the arms
    /// are, and does not depend on the arm that is not selected.
    #[test]
    fn a_choice_needs_its_condition_and_one_arm() {
        let limits = Limits::default();
        let (mut g, [x, _, is_zero]) = table_with_a_hole();
        let (d, e) = (g.input("d", 1), g.input("e", 1));
        let t = g.ter(TerOp::Ite, is_zero, d, e);
        assert_eq!(solve(&g, &[t, x], &limits), Answer::Unsat);
        let other = g.un(UnOp::Not, e);
        for (t, want) in [
            (g.ter(TerOp::Ite, d, is_zero, e), [1, 0, 1]),
            (g.ter(TerOp::Ite, d, other, is_zero), [1, 1, 0]),
        ] {
            assert_eq!(solve(&g, &[t, x], &limits), Answer::Sat(want.to_vec()));
        }
    }

    /// Rules for a choice with a constant arm must not make the load in the
    /// other arm necessary: the solver would call a possible case impossible.
    #[test]
    fn a_load_that_is_not_selected_does_no_harm() {
        for (constant, first) in [(0, true), (0, false), (1, true), (1, false)] {
            let mut g = tables();
            let k = g.input("k", 1);
            let p = g.input("p", 64);
            let byte = g.load(p, 1);
            let load = g.extract(byte, 0, 1);
            let c = g.constant(1, constant);
            let (x, y) = if first { (c, load) } else { (load, c) };
            let t = g.ter(TerOp::Ite, k, x, y);
            let away = g.constant(64, 0x9000);
            let there = g.bin(BinOp::Eq, p, away);
            let want = g.constant(1, first as u64);
            let selected = g.bin(BinOp::Eq, k, want);
            let right = g.bin(BinOp::Eq, t, c);
            let answer = solve(&g, &[there, selected, right], &Limits::default());
            assert_eq!(answer, Answer::Sat(vec![first as u64, 0x9000]));
            let wrong = g.un(UnOp::Not, right);
            let answer = solve(&g, &[there, selected, wrong], &Limits::default());
            assert_eq!(answer, Answer::Unsat);
        }
    }
}
