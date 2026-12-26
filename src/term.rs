//! Expressions over machine words, as one shared graph.
//!
//! Every distinct expression is stored once, so equal terms have equal ids and
//! a value used a million times costs one node. Children always have smaller
//! ids than their parents, so evaluation, marking and translation are single
//! passes with no recursion.
//!
//! Terms use the operations of [`crate::word`] and nothing else. The
//! constructors fold constants with those same functions and then apply the
//! rewrite rules in [`crate::rules`].
//!
//! A load can fail, because its address may leave the initial image. A failure
//! spreads to everything computed from it, except through the arm of an
//! if-then-else that is not selected. That is what lets two paths of a program
//! be merged: the load that only one of them performs does not hurt the other.

use crate::environment::{Key, KeyName};
use crate::float::Calculation;
use crate::micro::{External, Place};
use crate::polynomial::{self, PolynomialOp};
use crate::word::{self, BinOp, FlagRule, TerOp, UnOp};
use hashbrown::HashTable;
use rustc_hash::FxHashMap;
use std::collections::BTreeMap;
use std::hash::{BuildHasher, BuildHasherDefault};
use std::num::NonZeroU32;
use std::sync::Arc;

/// Index of a node in its [`Graph`]. `Option<TermId>` takes four bytes.
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TermId(NonZeroU32);

impl TermId {
    #[inline(always)]
    fn new(index: usize) -> TermId {
        let raw = u32::try_from(index + 1).expect("more than 2^32 - 1 terms");
        TermId(NonZeroU32::new(raw).unwrap())
    }

    /// Inverse of [`TermId::index`].
    pub(crate) fn from_index(index: usize) -> TermId {
        TermId::new(index)
    }

    /// Position in the graph, from 0. Smaller than that of every user.
    #[inline(always)]
    pub fn index(self) -> usize {
        self.0.get() as usize - 1
    }
}

impl std::fmt::Debug for TermId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "t{}", self.index())
    }
}

/// Index of a free variable in its [`Graph`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LeafId(pub u32);

/// What a free variable stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum LeafKind {
    /// Chosen by the caller. The number selects the name.
    Input(u32),
    /// A value the architecture leaves undefined, made by the instruction at
    /// `step`. A result that depends on one is not a recovered result.
    Undefined { step: u64, place: Place },
    /// Taken from outside the modelled state by the instruction at `step`.
    External { step: u64, what: External },
    /// Introduced by an analysis, for example at the head of a loop.
    Fresh(u32),
}

/// A free variable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Leaf {
    pub kind: LeafKind,
    pub w: u8,
}

/// One node. The width of an operand is that of the node it names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Node {
    Const {
        w: u8,
        value: u64,
    },
    Leaf {
        w: u8,
        leaf: LeafId,
    },
    Un {
        op: UnOp,
        w: u8,
        a: TermId,
    },
    Bin {
        op: BinOp,
        w: u8,
        a: TermId,
        b: TermId,
    },
    Ter {
        op: TerOp,
        w: u8,
        a: TermId,
        b: TermId,
        c: TermId,
    },
    /// Bits `lo .. lo + w` of `a`.
    Extract {
        a: TermId,
        lo: u8,
        w: u8,
    },
    Concat {
        hi: TermId,
        lo: TermId,
    },
    Zext {
        a: TermId,
        w: u8,
    },
    Sext {
        a: TermId,
        w: u8,
    },
    /// Little-endian load of `size` bytes from the *initial* memory image.
    /// `addr` has width 64. Whoever builds one must make sure, by proof or by
    /// recording a constraint, that the run did not write there first.
    /// [`crate::mem::Memory`] keeps track of what was written.
    Load {
        addr: TermId,
        size: u8,
    },
    /// The hash of two 64-bit words under a key of the graph, which is what a
    /// signature is made of. See [`crate::signature`].
    Sign {
        key: KeyName,
        data: TermId,
        modifier: TermId,
    },
    /// The word that a floating-point operation computes. An operand that it
    /// does not use is the same as the first. See [`crate::float`].
    Float {
        what: Calculation,
        a: TermId,
        b: TermId,
        c: TermId,
    },
    /// The exceptions that the same operation notes, eight bits wide.
    Raised {
        what: Calculation,
        a: TermId,
        b: TermId,
        c: TermId,
    },
    /// Arithmetic without carries, or a step of AES. An operation on one word
    /// has it as both operands. See [`crate::polynomial`].
    Polynomial {
        op: PolynomialOp,
        w: u8,
        a: TermId,
        b: TermId,
    },
}

const _: () = assert!(size_of::<Node>() == 16);

impl Node {
    /// Call `f` on each operand.
    #[inline]
    pub fn for_each_child(&self, mut f: impl FnMut(TermId)) {
        match *self {
            Node::Const { .. } | Node::Leaf { .. } => {}
            Node::Un { a, .. }
            | Node::Extract { a, .. }
            | Node::Zext { a, .. }
            | Node::Sext { a, .. }
            | Node::Load { addr: a, .. } => f(a),
            Node::Bin { a, b, .. } => {
                f(a);
                f(b);
            }
            Node::Concat { hi, lo } => {
                f(hi);
                f(lo);
            }
            Node::Sign { data, modifier, .. } => {
                f(data);
                f(modifier);
            }
            Node::Float { what, a, b, c } | Node::Raised { what, a, b, c } => {
                for operand in [a, b, c].into_iter().take(what.operands()) {
                    f(operand);
                }
            }
            Node::Polynomial { op, a, b, .. } => {
                for operand in [a, b].into_iter().take(op.operands()) {
                    f(operand);
                }
            }
            Node::Ter { a, b, c, .. } => {
                f(a);
                f(b);
                f(c);
            }
        }
    }

    /// The same node with every operand replaced.
    #[inline]
    fn map_children(self, mut f: impl FnMut(TermId) -> TermId) -> Node {
        match self {
            Node::Const { .. } | Node::Leaf { .. } => self,
            Node::Un { op, w, a } => Node::Un { op, w, a: f(a) },
            Node::Extract { a, lo, w } => Node::Extract { a: f(a), lo, w },
            Node::Zext { a, w } => Node::Zext { a: f(a), w },
            Node::Sext { a, w } => Node::Sext { a: f(a), w },
            Node::Load { addr, size } => Node::Load {
                addr: f(addr),
                size,
            },
            Node::Bin { op, w, a, b } => Node::Bin {
                op,
                w,
                a: f(a),
                b: f(b),
            },
            Node::Concat { hi, lo } => Node::Concat {
                hi: f(hi),
                lo: f(lo),
            },
            Node::Sign {
                key,
                data,
                modifier,
            } => Node::Sign {
                key,
                data: f(data),
                modifier: f(modifier),
            },
            Node::Float { what, a, b, c } => {
                let [a, b, c] = float_operands(what, [a, b, c], f);

                Node::Float { what, a, b, c }
            }
            Node::Raised { what, a, b, c } => {
                let [a, b, c] = float_operands(what, [a, b, c], f);

                Node::Raised { what, a, b, c }
            }
            Node::Polynomial { op, w, a, b } => Node::Polynomial {
                op,
                w,
                a: f(a),
                b: f(b),
            },
            Node::Ter { op, w, a, b, c } => Node::Ter {
                op,
                w,
                a: f(a),
                b: f(b),
                c: f(c),
            },
        }
    }
}

/// The operands of a floating-point node with `f` applied to each that the
/// operation uses. The others stay the same as the first, so that equal nodes
/// are equal in every field.
fn float_operands(
    what: Calculation,
    [a, b, c]: [TermId; 3],
    mut f: impl FnMut(TermId) -> TermId,
) -> [TermId; 3] {
    let count = what.operands();
    let a = f(a);
    let b = if count > 1 { f(b) } else { a };
    let c = if count > 2 { f(c) } else { a };

    [a, b, c]
}

/// The initial memory image, as far as terms need it.
pub trait Rom: Send + Sync {
    /// Little-endian load of 1, 2, 4 or 8 bytes, or `None` if any byte is not
    /// part of the image.
    fn load(&self, addr: u64, size: u8) -> Option<u64>;

    /// First and last address of a range around `addr` in which every load of
    /// `size` bytes fails. The load at `addr` itself must fail. A wider range
    /// is never needed for a right answer, but makes the solver ask less often.
    /// One that is too wide makes it prove what is false.
    fn gap(&self, addr: u64, size: u8) -> (u64, u64) {
        debug_assert!(self.load(addr, size).is_none());
        (addr, addr)
    }

    /// True if every byte from `first` to `last` is known to be part of the
    /// image, so that no load in this range fails.
    fn covers(&self, first: u64, last: u64) -> bool {
        let _ = (first, last);
        false
    }

    /// The keys that the program of this image signs pointers with.
    fn keys(&self) -> Keys {
        Keys::new()
    }
}

/// See [`Environment::keys`](crate::environment::Environment::keys).
pub type Keys = BTreeMap<KeyName, Key>;

/// An image with nothing in it.
pub struct NoRom;

impl Rom for NoRom {
    fn load(&self, _: u64, _: u8) -> Option<u64> {
        None
    }

    fn gap(&self, _: u64, _: u8) -> (u64, u64) {
        (0, u64::MAX)
    }
}

/// A term evaluated to a load from outside the initial image.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("load of {size} bytes at {addr:#x} is outside the initial image")]
pub struct OutsideImage {
    pub addr: u64,
    pub size: u8,
}

type Hasher = BuildHasherDefault<rustc_hash::FxHasher>;

/// An entry of the table that finds a node by its contents. The hash is kept
/// with it, so that neither a search nor a growing table has to look at nodes
/// that are different anyway.
#[derive(Clone, Copy)]
struct Entry {
    hash: u32,
    term: TermId,
}

impl Entry {
    fn hash(node: &Node) -> u32 {
        let hash = Hasher::default().hash_one(node);
        (hash ^ hash >> 32) as u32
    }

    /// The table takes its bits from both ends of the word.
    #[inline(always)]
    fn spread(hash: u32) -> u64 {
        (hash as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}

/// Bits of a term that are the same for every assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Known {
    /// Bits that are always 0. Bits above the width are not listed.
    pub zeros: u64,
    /// Bits that are always 1.
    pub ones: u64,
}

/// Facts about a node that follow from its operands.
#[derive(Clone, Copy)]
struct Info {
    w: u8,
    can_fail: bool,
}

/// After one field of a term has added this many nodes, it is not followed any
/// further. A way that was already begun can still add a few nodes for each
/// level on the way back.
const FIELD_NODES: usize = 300;

/// A set of terms closed under operands.
pub struct Graph {
    nodes: Vec<Node>,
    info: Vec<Info>,
    known: Vec<Known>,
    table: HashTable<Entry>,
    /// Results of [`Graph::extract`].
    fields: FxHashMap<(TermId, u8, u8), TermId>,
    /// Calls of [`Graph::extract`] in progress.
    depth: u32,
    /// Number of nodes at which the outermost of them stops to look further.
    enough: usize,
    leaves: Vec<Leaf>,
    names: Vec<String>,
    fresh: u32,
    /// Those of `rom`, and of every graph that terms were taken from.
    keys: Keys,
    rom: Arc<dyn Rom>,
}

impl Graph {
    pub fn new(rom: Arc<dyn Rom>) -> Graph {
        Graph {
            keys: rom.keys(),
            nodes: Vec::new(),
            info: Vec::new(),
            known: Vec::new(),
            table: HashTable::new(),
            fields: FxHashMap::default(),
            depth: 0,
            enough: 0,
            leaves: Vec::new(),
            names: Vec::new(),
            fresh: 0,
            rom,
        }
    }

    /// Number of nodes.
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    #[inline(always)]
    pub fn node(&self, t: TermId) -> Node {
        self.nodes[t.index()]
    }

    #[inline(always)]
    pub fn width(&self, t: TermId) -> u8 {
        self.info[t.index()].w
    }

    /// False if no assignment makes the term load from outside the image.
    /// True means only that there is a load below it whose address was not
    /// shown to stay inside.
    #[inline(always)]
    pub fn can_fail(&self, t: TermId) -> bool {
        self.info[t.index()].can_fail
    }

    #[inline(always)]
    pub fn known(&self, t: TermId) -> Known {
        self.known[t.index()]
    }

    /// Two numbers that the term, taken as unsigned, is never below and never
    /// above. Table lookups in particular have tight ones: a constant plus a
    /// field times the size of an entry.
    pub fn bounds(&self, t: TermId) -> (u64, u64) {
        self.bounds_within(t, 6)
    }

    /// Looks at the operands `depth` levels down.
    fn bounds_within(&self, t: TermId, depth: u32) -> (u64, u64) {
        let k = self.known(t);
        let m = word::mask(self.width(t));
        let (least, most) = (k.ones, !k.zeros & m);
        if depth == 0 || least == most {
            return (least, most);
        }
        let of = |t: TermId| {
            let (low, high) = self.bounds_within(t, depth - 1);
            (low as i128, high as i128)
        };
        let (low, high) = match self.node(t) {
            Node::Bin { op, a, b, .. } => {
                let ((a0, a1), (b0, b1)) = (of(a), of(b));
                match op {
                    BinOp::Add => (a0 + b0, a1 + b1),
                    BinOp::Sub => (a0 - b1, a1 - b0),
                    // The product of two 64-bit numbers may not fit.
                    BinOp::Mul => match a1.checked_mul(b1) {
                        Some(high) if high <= m as i128 => (a0 * b0, high),
                        _ => return (least, most),
                    },
                    BinOp::And => (0, a1.min(b1)),
                    _ => return (least, most),
                }
            }
            Node::Ter {
                op: TerOp::Ite,
                b,
                c,
                ..
            } => {
                let ((b0, b1), (c0, c1)) = (of(b), of(c));
                (b0.min(c0), b1.max(c1))
            }
            Node::Concat { hi, lo } => {
                let ((h0, h1), (l0, l1)) = (of(hi), of(lo));
                let n = self.width(lo);
                (h0 << n | l0, h1 << n | l1)
            }
            Node::Zext { a, .. } => of(a),
            Node::Extract { a, lo, .. } => {
                let (a0, a1) = of(a);
                (a0 >> lo, a1 >> lo)
            }
            _ => return (least, most),
        };
        // Both ends lose the same multiple of 2^w, or the range wraps.
        let size = m as i128 + 1;
        if low.div_euclid(size) != high.div_euclid(size) {
            return (least, most);
        }
        let (low, high) = (low.rem_euclid(size) as u64, high.rem_euclid(size) as u64);
        (low.max(least), high.min(most))
    }

    /// Value of a constant term.
    #[inline(always)]
    pub fn as_const(&self, t: TermId) -> Option<u64> {
        match self.node(t) {
            Node::Const { value, .. } => Some(value),
            _ => None,
        }
    }

    pub fn rom(&self) -> &Arc<dyn Rom> {
        &self.rom
    }

    /// The keys that [`Node::Sign`] can name.
    pub fn keys(&self) -> &Keys {
        &self.keys
    }

    /// Take over the keys of another graph.
    ///
    /// # Panics
    ///
    /// If a key has another value here, because then the same term would have
    /// two values.
    fn share_keys(&mut self, from: &Graph) {
        for (&name, &key) in &from.keys {
            let known = self.keys.insert(name, key);

            assert!(
                known.is_none_or(|known| known == key),
                "the graphs have different keys {name}"
            );
        }
    }

    /// Every free variable, by [`LeafId`].
    pub fn leaves(&self) -> &[Leaf] {
        &self.leaves
    }

    pub fn leaf_info(&self, leaf: LeafId) -> Leaf {
        self.leaves[leaf.0 as usize]
    }

    /// Name of a free variable, for people.
    pub fn leaf_name(&self, leaf: LeafId) -> String {
        match self.leaf_info(leaf).kind {
            LeafKind::Input(n) => self.names[n as usize].clone(),
            LeafKind::Undefined { step, place } => format!("undefined@{step}:{place:?}"),
            LeafKind::External { step, what } => format!("{what:?}@{step}"),
            LeafKind::Fresh(n) => format!("fresh{n}"),
        }
    }

    /// Store a node as it is, or return the id it already has.
    ///
    /// Only the rewrite rules call this. Everyone else uses the constructors
    /// below, which keep operands in canonical order and apply the rules.
    pub(crate) fn intern(&mut self, node: Node) -> TermId {
        let hash = Entry::hash(&node);
        let nodes = &self.nodes;
        let same = |e: &Entry| e.hash == hash && nodes[e.term.index()] == node;
        if let Some(found) = self.table.find(Entry::spread(hash), same) {
            return found.term;
        }
        let w = match node {
            Node::Const { w, .. }
            | Node::Leaf { w, .. }
            | Node::Extract { w, .. }
            | Node::Zext { w, .. }
            | Node::Sext { w, .. }
            | Node::Polynomial { w, .. }
            | Node::Ter { w, .. } => w,
            Node::Un { op, w, .. } => op.result_width(w),
            Node::Bin { op, w, .. } => op.result_width(w),
            Node::Concat { hi, lo } => self.width(hi) + self.width(lo),
            Node::Load { size, .. } => size * 8,
            Node::Sign { .. } => 64,
            Node::Float { what, .. } => what.op.result_width(what.format),
            Node::Raised { .. } => 8,
        };
        let known = crate::rules::known_bits(self, node, w);
        debug_assert_eq!(known.zeros & known.ones, 0, "{node:?}");
        debug_assert_eq!((known.zeros | known.ones) & !word::mask(w), 0, "{node:?}");
        let mut can_fail = match node {
            Node::Load { addr, size } => {
                let (first, last) = self.bounds(addr);
                let last = last.checked_add(size as u64 - 1);
                !last.is_some_and(|last| self.rom.covers(first, last))
            }
            _ => false,
        };
        node.for_each_child(|c| can_fail |= self.can_fail(c));
        let t = TermId::new(self.nodes.len());
        self.nodes.push(node);
        self.info.push(Info { w, can_fail });
        self.known.push(known);
        let entry = Entry { hash, term: t };
        self.table
            .insert_unique(Entry::spread(hash), entry, |e| Entry::spread(e.hash));
        t
    }

    pub fn constant(&mut self, w: u8, value: u64) -> TermId {
        assert_eq!(value & !word::mask(w), 0);
        self.intern(Node::Const { w, value })
    }

    fn leaf(&mut self, kind: LeafKind, w: u8) -> TermId {
        assert!((1..=64).contains(&w));
        let leaf = LeafId(u32::try_from(self.leaves.len()).expect("more than 2^32 leaves"));
        self.leaves.push(Leaf { kind, w });
        self.intern(Node::Leaf { w, leaf })
    }

    /// A new input. Two calls give two variables, whatever the name.
    pub fn input(&mut self, name: impl Into<String>, w: u8) -> TermId {
        let n = u32::try_from(self.names.len()).unwrap();
        self.names.push(name.into());
        self.leaf(LeafKind::Input(n), w)
    }

    /// A new variable for a value that the architecture leaves undefined.
    pub fn undefined(&mut self, step: u64, place: Place, w: u8) -> TermId {
        self.leaf(LeafKind::Undefined { step, place }, w)
    }

    /// A new variable for a value from outside the modelled state.
    pub fn external(&mut self, step: u64, what: External, w: u8) -> TermId {
        self.leaf(LeafKind::External { step, what }, w)
    }

    /// A new variable that an analysis needs.
    pub fn fresh(&mut self, w: u8) -> TermId {
        self.fresh += 1;
        self.leaf(LeafKind::Fresh(self.fresh - 1), w)
    }

    /// The term of an existing variable.
    pub fn leaf_term(&mut self, leaf: LeafId) -> TermId {
        let w = self.leaf_info(leaf).w;
        self.intern(Node::Leaf { w, leaf })
    }

    pub fn un(&mut self, op: UnOp, a: TermId) -> TermId {
        let w = self.width(a);
        match self.as_const(a) {
            Some(a) => self.constant(op.result_width(w), word::un(op, w, a)),
            None => crate::rules::un(self, op, w, a),
        }
    }

    pub fn bin(&mut self, op: BinOp, a: TermId, b: TermId) -> TermId {
        let w = self.width(a);
        assert_eq!(w, self.width(b));
        match (self.as_const(a), self.as_const(b)) {
            (Some(a), Some(b)) => self.constant(op.result_width(w), word::bin(op, w, a, b)),
            _ => crate::rules::bin(self, op, w, a, b),
        }
    }

    pub fn ter(&mut self, op: TerOp, a: TermId, b: TermId, c: TermId) -> TermId {
        let w = self.width(b);
        assert_eq!(w, self.width(c));
        assert_eq!(self.width(a), if op == TerOp::Ite { 1 } else { w });
        match (self.as_const(a), self.as_const(b), self.as_const(c)) {
            (Some(a), Some(b), Some(c)) => self.constant(w, word::ter(op, w, a, b, c)),
            _ => crate::rules::ter(self, op, w, a, b, c),
        }
    }

    /// Bits `lo .. lo + w` of `a`.
    pub fn extract(&mut self, a: TermId, lo: u8, w: u8) -> TermId {
        let from = self.width(a);
        assert!(w >= 1 && lo as u32 + w as u32 <= from as u32);
        if w == from {
            return a;
        }
        if let Some(a) = self.as_const(a) {
            return self.constant(w, word::extract(a, lo, w));
        }
        if let Some(&t) = self.fields.get(&(a, lo, w)) {
            return t;
        }
        if self.depth == 0 {
            self.enough = self.nodes.len() + FIELD_NODES;
        }
        self.depth += 1;
        let t = crate::rules::extract(self, a, lo, w);
        self.depth -= 1;
        self.fields.insert((a, lo, w), t);
        t
    }

    /// False if fields of fields have been followed so far that the stack may
    /// not last, or if this has made many nodes. Then the term is stored as it
    /// is, which is correct as well.
    ///
    /// A word that is rotated and combined with itself again and again is cut
    /// at more places each time. Without a limit on the nodes their number
    /// would double every few rounds.
    pub(crate) fn may_descend(&self) -> bool {
        self.depth < 1000 && self.nodes.len() < self.enough
    }

    pub fn concat(&mut self, hi: TermId, lo: TermId) -> TermId {
        let (hi_w, lo_w) = (self.width(hi), self.width(lo));
        assert!(hi_w as u32 + lo_w as u32 <= 64);
        match (self.as_const(hi), self.as_const(lo)) {
            (Some(hi), Some(lo)) => self.constant(hi_w + lo_w, word::concat(hi, lo, lo_w)),
            _ => crate::rules::concat(self, hi, lo),
        }
    }

    pub fn zext(&mut self, a: TermId, w: u8) -> TermId {
        let from = self.width(a);
        assert!(from <= w && w <= 64);
        if w == from {
            return a;
        }
        match self.as_const(a) {
            Some(a) => self.constant(w, a),
            None => crate::rules::zext(self, a, w),
        }
    }

    pub fn sext(&mut self, a: TermId, w: u8) -> TermId {
        let from = self.width(a);
        assert!(from <= w && w <= 64);
        if w == from {
            return a;
        }
        match self.as_const(a) {
            Some(a) => self.constant(w, word::sext64(a, from) as u64 & word::mask(w)),
            None => crate::rules::sext(self, a, w),
        }
    }

    /// Load from the initial image. See [`Node::Load`] for the obligation this
    /// puts on the caller.
    pub fn load(&mut self, addr: TermId, size: u8) -> TermId {
        assert_eq!(self.width(addr), 64);
        assert!(matches!(size, 1 | 2 | 4 | 8));
        if let Some(a) = self.as_const(addr)
            && let Some(value) = self.rom.load(a, size)
        {
            return self.constant(size * 8, value);
        }
        self.intern(Node::Load { addr, size })
    }

    /// The hash of two 64-bit words under the key with this name, which must
    /// be one of [`Graph::keys`].
    pub fn sign(&mut self, key: KeyName, data: TermId, modifier: TermId) -> TermId {
        assert_eq!(self.width(data), 64);
        assert_eq!(self.width(modifier), 64);
        let value = *self.keys.get(&key).expect("the key is in use");

        match (self.as_const(data), self.as_const(modifier)) {
            (Some(data), Some(modifier)) => self.constant(64, value.hash(data, modifier)),
            _ => self.intern(Node::Sign {
                key,
                data,
                modifier,
            }),
        }
    }

    /// The word that a floating-point operation computes from the operands it
    /// uses. Only constants are simplified: no law of arithmetic holds for
    /// numbers that are rounded.
    pub fn float(&mut self, what: Calculation, operands: &[TermId]) -> TermId {
        let [a, b, c] = self.checked_operands(what, operands);

        if let Some(values) = self.float_constants(what, [a, b, c]) {
            let w = what.op.result_width(what.format);

            return self.constant(w, what.value(values));
        }

        self.intern(Node::Float { what, a, b, c })
    }

    /// The exceptions that the operation notes in FPSR, eight bits wide.
    pub fn raised(&mut self, what: Calculation, operands: &[TermId]) -> TermId {
        let [a, b, c] = self.checked_operands(what, operands);

        if let Some(values) = self.float_constants(what, [a, b, c]) {
            return self.constant(8, what.raised(values).into());
        }

        self.intern(Node::Raised { what, a, b, c })
    }

    /// Arithmetic without carries, or a step of AES. An operation on one word
    /// takes it as both operands. Only constants are simplified.
    pub fn polynomial(&mut self, op: PolynomialOp, a: TermId, b: TermId) -> TermId {
        let w = self.width(a);
        assert_eq!(w, self.width(b));
        assert!(op.has_width(w), "{op:?} of {w} bits");
        assert!(op.operands() == 2 || a == b, "{op:?} has one operand");

        if let (Some(a), Some(b)) = (self.as_const(a), self.as_const(b)) {
            return self.constant(w, polynomial::value(op, w, a, b));
        }

        // Products commute. The older term comes first, as in other products.
        self.intern(Node::Polynomial {
            op,
            w,
            a: a.min(b),
            b: a.max(b),
        })
    }

    fn checked_operands(&self, what: Calculation, operands: &[TermId]) -> [TermId; 3] {
        let widths = what.op.operand_widths(what.format);
        assert_eq!(operands.len(), what.operands());

        for (&operand, w) in operands.iter().zip(widths) {
            assert_eq!(self.width(operand), w, "{what:?}");
        }

        [0, 1, 2].map(|n| *operands.get(n).unwrap_or(&operands[0]))
    }

    fn float_constants(&self, what: Calculation, operands: [TermId; 3]) -> Option<[u64; 3]> {
        let mut values = [0; 3];

        for n in 0..what.operands() {
            values[n] = self.as_const(operands[n])?;
        }

        Some(values)
    }

    /// The flag that `rule` defines, as a one-bit term. `b` and `c` are only
    /// looked at if the rule uses them. Agrees with [`word::flag`].
    pub fn flag(&mut self, rule: FlagRule, a: TermId, b: TermId, c: TermId) -> TermId {
        let w = self.width(a);
        let top = |g: &mut Graph, x| g.extract(x, w - 1, 1);
        match rule {
            FlagRule::Bit => a,
            FlagRule::Zero => {
                let zero = self.constant(w, 0);
                self.bin(BinOp::Eq, a, zero)
            }
            FlagRule::Sign => top(self, a),
            FlagRule::Parity => {
                assert!(w >= 8, "parity needs at least 8 bits");
                self.un(UnOp::ParityEven, a)
            }
            FlagRule::AddCarry => {
                // a + b carries iff the sum is below a, or, which is the same,
                // iff ~a is below b. The second form is taken where it costs
                // no complement: a subtraction x - b done as ~(~x + b) then
                // borrows iff x < b. Adding c carries again iff the sum is all
                // ones. The two exclude each other.
                let sum = self.bin(BinOp::Add, a, b);
                let mut first = None;
                for (a, b) in [(a, b), (b, a)] {
                    let not = self.un(UnOp::Not, a);
                    let free = !matches!(self.node(not), Node::Un { op: UnOp::Not, .. });
                    if free && first.is_none() {
                        first = Some(self.bin(BinOp::Ult, not, b));
                    }
                }
                let first = match first {
                    Some(t) => t,
                    None => self.bin(BinOp::Ult, sum, a),
                };
                let ones = self.constant(w, word::mask(w));
                let full = self.bin(BinOp::Eq, sum, ones);
                let second = self.bin(BinOp::And, full, c);
                self.bin(BinOp::Or, first, second)
            }
            FlagRule::SubBorrow => {
                let below = self.bin(BinOp::Ult, a, b);
                let equal = self.bin(BinOp::Eq, a, b);
                let second = self.bin(BinOp::And, equal, c);
                self.bin(BinOp::Or, below, second)
            }
            // The sign of a - b without a borrow is wrong exactly on overflow,
            // so overflow = sign ^ (a < b). Written like this, the condition
            // SF != OF of a signed comparison is a < b again.
            FlagRule::SubOverflow if self.bin(BinOp::Sub, a, b) == c => {
                let sign = top(self, c);
                let less = self.bin(BinOp::Slt, a, b);
                self.bin(BinOp::Xor, sign, less)
            }
            // a + b overflows exactly when ~a - b does, and the sign of that
            // is the opposite of the sign of the sum.
            FlagRule::AddOverflow if self.bin(BinOp::Add, a, b) == c => {
                let sign = top(self, c);
                let sign = self.un(UnOp::Not, sign);
                let not = self.un(UnOp::Not, a);
                let less = self.bin(BinOp::Slt, not, b);
                self.bin(BinOp::Xor, sign, less)
            }
            FlagRule::AddOverflow | FlagRule::SubOverflow => {
                let mut ab = self.bin(BinOp::Xor, a, b);
                if rule == FlagRule::AddOverflow {
                    ab = self.un(UnOp::Not, ab);
                }
                let ac = self.bin(BinOp::Xor, a, c);
                let both = self.bin(BinOp::And, ab, ac);
                top(self, both)
            }
            FlagRule::HalfCarry => {
                assert!(w >= 8, "half carry needs at least 8 bits");
                let ab = self.bin(BinOp::Xor, a, b);
                let abc = self.bin(BinOp::Xor, ab, c);
                self.extract(abc, 4, 1)
            }
        }
    }

    /// Mark every node that `roots` depend on, themselves included.
    pub fn cone(&self, roots: impl IntoIterator<Item = TermId>) -> Vec<bool> {
        let mut live: Vec<bool> = Vec::new();
        for t in roots {
            if live.len() <= t.index() {
                live.resize(t.index() + 1, false);
            }
            live[t.index()] = true;
        }
        for i in (0..live.len()).rev() {
            if live[i] {
                self.nodes[i].for_each_child(|c| live[c.index()] = true);
            }
        }
        live
    }

    /// Free variables that `roots` depend on, in order of [`LeafId`].
    pub fn support(&self, roots: impl IntoIterator<Item = TermId>) -> Vec<LeafId> {
        let live = self.cone(roots);
        let mut out: Vec<LeafId> = (0..live.len())
            .filter(|&i| live[i])
            .filter_map(|i| match self.nodes[i] {
                Node::Leaf { leaf, .. } => Some(leaf),
                _ => None,
            })
            .collect();
        out.sort_unstable();
        out
    }

    /// True if one of `roots` depends on the contents of the initial image.
    pub fn loads(&self, roots: impl IntoIterator<Item = TermId>) -> bool {
        let live = self.cone(roots);
        let load = |i: usize| matches!(self.nodes[i], Node::Load { .. });
        (0..live.len()).any(|i| live[i] && load(i))
    }

    /// Evaluate `roots` with `leaves[i]` as the value of leaf `i`.
    ///
    /// Fails if a root needs a load from outside the initial image. The arm of
    /// an if-then-else that is not selected is not needed.
    pub fn eval(&self, roots: &[TermId], leaves: &[u64]) -> Result<Vec<u64>, OutsideImage> {
        for (leaf, value) in self.leaves.iter().zip(leaves) {
            assert_eq!(value & !word::mask(leaf.w), 0, "{leaf:?} does not fit");
        }
        let live = self.cone(roots.iter().copied());
        let mut v = vec![0u64; live.len()];
        // failed[i] is 0, or 1 + the position in `failures` of the load that
        // node i cannot do without. Allocated at the first failure.
        let mut failed: Vec<u32> = Vec::new();
        let mut failures: Vec<OutsideImage> = Vec::new();
        for i in 0..live.len() {
            if !live[i] {
                continue;
            }
            let node = self.nodes[i];
            if !failures.is_empty() {
                let mut why = 0;
                if let Node::Ter {
                    op: TerOp::Ite,
                    a,
                    b,
                    c,
                    ..
                } = node
                {
                    why = failed[a.index()];
                    if why == 0 {
                        why = failed[if v[a.index()] != 0 { b } else { c }.index()];
                    }
                } else {
                    node.for_each_child(|c| {
                        if why == 0 {
                            why = failed[c.index()];
                        }
                    });
                }
                if why != 0 {
                    failed[i] = why;
                    continue;
                }
            }
            match self.apply(node, leaves, |t| v[t.index()]) {
                Ok(value) => v[i] = value,
                Err(e) => {
                    failed.resize(live.len(), 0);
                    failures.push(e);
                    failed[i] = u32::try_from(failures.len()).expect("too many failures");
                }
            }
        }
        roots
            .iter()
            .map(|t| match failed.get(t.index()) {
                Some(&why) if why != 0 => Err(failures[why as usize - 1]),
                _ => Ok(v[t.index()]),
            })
            .collect()
    }

    /// Value of one node from the values of its operands.
    #[inline(always)]
    pub fn apply(
        &self,
        node: Node,
        leaves: &[u64],
        v: impl Fn(TermId) -> u64,
    ) -> Result<u64, OutsideImage> {
        Ok(match node {
            Node::Const { value, .. } => value,
            Node::Leaf { w, leaf } => {
                let value = leaves[leaf.0 as usize];
                debug_assert_eq!(value & !word::mask(w), 0);
                value
            }
            Node::Un { op, w, a } => word::un(op, w, v(a)),
            Node::Bin { op, w, a, b } => word::bin(op, w, v(a), v(b)),
            Node::Ter { op, w, a, b, c } => word::ter(op, w, v(a), v(b), v(c)),
            Node::Extract { a, lo, w } => word::extract(v(a), lo, w),
            Node::Concat { hi, lo } => word::concat(v(hi), v(lo), self.width(lo)),
            Node::Zext { a, .. } => v(a),
            Node::Sext { a, w } => word::sext64(v(a), self.width(a)) as u64 & word::mask(w),
            Node::Load { addr, size } => {
                let addr = v(addr);
                self.rom
                    .load(addr, size)
                    .ok_or(OutsideImage { addr, size })?
            }
            Node::Sign {
                key,
                data,
                modifier,
            } => self.keys[&key].hash(v(data), v(modifier)),
            Node::Float { what, a, b, c } => what.value([v(a), v(b), v(c)]),
            Node::Raised { what, a, b, c } => what.raised([v(a), v(b), v(c)]).into(),
            Node::Polynomial { op, w, a, b } => polynomial::value(op, w, v(a), v(b)),
        })
    }

    /// Build a node again from other operands, applying all rules.
    fn rebuild(&mut self, node: Node, f: impl Fn(TermId) -> TermId) -> TermId {
        match node {
            Node::Const { w, value } => self.constant(w, value),
            Node::Leaf { .. } => unreachable!("variables have no operands"),
            Node::Un { op, a, .. } => self.un(op, f(a)),
            Node::Bin { op, a, b, .. } => self.bin(op, f(a), f(b)),
            Node::Ter { op, a, b, c, .. } => self.ter(op, f(a), f(b), f(c)),
            Node::Extract { a, lo, w } => self.extract(f(a), lo, w),
            Node::Concat { hi, lo } => self.concat(f(hi), f(lo)),
            Node::Zext { a, w } => self.zext(f(a), w),
            Node::Sext { a, w } => self.sext(f(a), w),
            Node::Load { addr, size } => self.load(f(addr), size),
            Node::Sign {
                key,
                data,
                modifier,
            } => self.sign(key, f(data), f(modifier)),
            Node::Float { what, a, b, c } => {
                let operands = float_operands(what, [a, b, c], f);

                self.float(what, &operands[..what.operands()])
            }
            Node::Raised { what, a, b, c } => {
                let operands = float_operands(what, [a, b, c], f);

                self.raised(what, &operands[..what.operands()])
            }
            Node::Polynomial { op, a, b, .. } => self.polynomial(op, f(a), f(b)),
        }
    }

    /// The terms `roots` of this graph with every variable replaced by what
    /// `leaf` gives for it, which must have the same width.
    pub fn substitute(
        &mut self,
        roots: &[TermId],
        mut leaf: impl FnMut(&mut Graph, LeafId) -> TermId,
    ) -> Vec<TermId> {
        let live = self.cone(roots.iter().copied());
        let mut new: Vec<Option<TermId>> = vec![None; live.len()];
        for i in (0..live.len()).filter(|&i| live[i]) {
            let node = self.nodes[i];
            new[i] = Some(match node {
                Node::Leaf { w, leaf: id } => {
                    let t = leaf(self, id);
                    assert_eq!(self.width(t), w);
                    t
                }
                _ => self.rebuild(node, |c| new[c.index()].unwrap()),
            });
        }
        roots.iter().map(|t| new[t.index()].unwrap()).collect()
    }

    /// `roots` with some terms replaced by numbers wherever they are used.
    /// Terms that do not depend on one of them stay as they are.
    pub fn assume(&mut self, roots: &mut [TermId], facts: &[(TermId, u64)]) {
        let Some(first) = facts.iter().map(|f| f.0.index()).min() else {
            return;
        };
        let Some(last) = roots
            .iter()
            .map(|t| t.index())
            .max()
            .filter(|&l| l >= first)
        else {
            return;
        };
        // Only nodes from `first` on can depend on a fact.
        let mut live = vec![false; last + 1 - first];
        for t in roots.iter().filter(|t| t.index() >= first) {
            live[t.index() - first] = true;
        }
        for i in (0..live.len()).rev().filter(|&i| i > 0) {
            if live[i] {
                self.nodes[first + i].for_each_child(|c| {
                    if c.index() >= first {
                        live[c.index() - first] = true;
                    }
                });
            }
        }
        let mut new: Vec<Option<TermId>> = vec![None; live.len()];
        for &(t, value) in facts {
            if t.index() <= last {
                let w = self.width(t);
                new[t.index() - first] = Some(self.constant(w, value));
            }
        }
        for i in (0..live.len()).filter(|&i| live[i]) {
            if new[i].is_some() {
                continue;
            }
            let node = self.nodes[first + i];
            let get = |c: TermId| c.index().checked_sub(first).and_then(|i| new[i]);
            let mut changed = false;
            node.for_each_child(|c| changed |= get(c).is_some());
            if changed {
                new[i] = Some(self.rebuild(node, |c| get(c).unwrap_or(c)));
            }
        }
        for t in roots.iter_mut().filter(|t| t.index() >= first) {
            *t = new[t.index() - first].unwrap_or(*t);
        }
    }

    /// The bit that a term hangs on, if there is one, and the values of the
    /// term when that bit is 0 and 1. Of several such bits it is the one
    /// nearest to the variables.
    ///
    /// Gives up on terms with more than `limit` nodes above the bit.
    pub fn deciding_bit(&self, t: TermId, limit: usize) -> Option<(TermId, [u64; 2])> {
        if self.can_fail(t) {
            return None;
        }
        // Nodes from the top down. Whenever only one is left to look at,
        // everything seen so far depends on the variables through it alone.
        let mut open = std::collections::BinaryHeap::from([t.index()]);
        let mut seen: Vec<TermId> = Vec::new();
        let mut found = None;
        while let Some(i) = open.pop() {
            while open.peek() == Some(&i) {
                open.pop();
            }
            if open.is_empty() && self.info[i].w == 1 {
                found = Some((TermId::new(i), seen.len()));
            }
            seen.push(TermId::new(i));
            // Everything still open is below a variable now, so there will be
            // no other point like this.
            if matches!(self.nodes[i], Node::Leaf { .. }) || seen.len() > limit {
                break;
            }
            self.nodes[i].for_each_child(|c| {
                if !matches!(self.nodes[c.index()], Node::Const { .. }) {
                    open.push(c.index());
                }
            });
        }
        let (bit, above) = found?;
        let values = [0, 1].map(|value| {
            let mut values: FxHashMap<TermId, u64> = FxHashMap::default();
            values.insert(bit, value);
            for &node in seen[..above].iter().rev() {
                let value = self.apply(self.nodes[node.index()], &[], |c| {
                    match self.nodes[c.index()] {
                        Node::Const { value, .. } => value,
                        _ => values[&c],
                    }
                });
                values.insert(node, value.expect("no load below"));
            }
            values[&t]
        });
        Some((bit, values))
    }

    /// The same for terms of another graph. They must not load from memory,
    /// because the other graph may have another image.
    pub fn import(
        &mut self,
        from: &Graph,
        roots: &[TermId],
        mut leaf: impl FnMut(&mut Graph, LeafId) -> TermId,
    ) -> Vec<TermId> {
        self.replace(from, roots, |g, t| match from.node(t) {
            Node::Leaf { leaf: id, .. } => Some(leaf(g, id)),
            _ => None,
        })
    }

    /// Like [`Graph::import`], where `other` may give another term for any
    /// node. It is asked once for each node that `roots` depend on, operands
    /// first, and has to give one for every variable.
    pub fn replace(
        &mut self,
        from: &Graph,
        roots: &[TermId],
        mut other: impl FnMut(&mut Graph, TermId) -> Option<TermId>,
    ) -> Vec<TermId> {
        self.share_keys(from);
        let live = from.cone(roots.iter().copied());
        let mut new: Vec<Option<TermId>> = vec![None; live.len()];
        for i in (0..live.len()).filter(|&i| live[i]) {
            let t = TermId::new(i);
            let term = other(self, t).unwrap_or_else(|| match from.nodes[i] {
                Node::Load { .. } => panic!("a load belongs to the image of its graph"),
                node => self.rebuild(node, |c| new[c.index()].unwrap()),
            });
            assert_eq!(self.width(term), from.width(t));
            new[i] = Some(term);
        }
        roots.iter().map(|t| new[t.index()].unwrap()).collect()
    }

    /// Drop every node that `roots` do not depend on and renumber the rest.
    ///
    /// Inputs stay, used or not. Every other variable goes with its last use.
    /// Ids from before the call are invalid afterwards except through the
    /// returned map.
    pub fn compact(&mut self, roots: impl IntoIterator<Item = TermId>) -> Remap {
        let live = self.cone(roots);
        let mut leaf_live: Vec<bool> = self
            .leaves
            .iter()
            .map(|l| matches!(l.kind, LeafKind::Input(_)))
            .collect();
        for i in 0..live.len() {
            if live[i]
                && let Node::Leaf { leaf, .. } = self.nodes[i]
            {
                leaf_live[leaf.0 as usize] = true;
            }
        }
        let mut leaf_map: Vec<Option<LeafId>> = vec![None; self.leaves.len()];
        let mut kept_leaves = 0;
        for i in 0..self.leaves.len() {
            if leaf_live[i] {
                self.leaves[kept_leaves] = self.leaves[i];
                leaf_map[i] = Some(LeafId(kept_leaves as u32));
                kept_leaves += 1;
            }
        }
        self.leaves.truncate(kept_leaves);

        let mut map: Vec<Option<TermId>> = vec![None; live.len()];
        let mut kept = 0;
        for i in 0..live.len() {
            if live[i] {
                let mut node = self.nodes[i].map_children(|c| map[c.index()].unwrap());
                if let Node::Leaf { leaf, .. } = &mut node {
                    *leaf = leaf_map[leaf.0 as usize].unwrap();
                }
                self.nodes[kept] = node;
                self.info[kept] = self.info[i];
                self.known[kept] = self.known[i];
                map[i] = Some(TermId::new(kept));
                kept += 1;
            }
        }
        self.nodes.truncate(kept);
        self.info.truncate(kept);
        self.known.truncate(kept);
        // Without the known fields, a long chain would be followed again, and
        // cut in another place than before.
        let new = |t: TermId| map.get(t.index()).copied().flatten();
        let known = std::mem::take(&mut self.fields).into_iter();
        self.fields = known
            .filter_map(|((a, lo, w), t)| Some(((new(a)?, lo, w), new(t)?)))
            .collect();
        self.table.clear();
        self.table.shrink_to(kept, |e| Entry::spread(e.hash));
        for (i, node) in self.nodes.iter().enumerate() {
            let hash = Entry::hash(node);
            let term = TermId::new(i);
            self.table
                .insert_unique(Entry::spread(hash), Entry { hash, term }, |e| {
                    Entry::spread(e.hash)
                });
        }
        Remap {
            terms: map,
            leaves: leaf_map,
        }
    }
}

/// Where the nodes and variables went in a [`Graph::compact`].
pub struct Remap {
    terms: Vec<Option<TermId>>,
    leaves: Vec<Option<LeafId>>,
}

impl Remap {
    /// New id of a term that was a root or below one.
    pub fn get(&self, t: TermId) -> TermId {
        self.try_get(t).expect("term was not kept")
    }

    /// New id, or `None` if the term was dropped.
    pub fn try_get(&self, t: TermId) -> Option<TermId> {
        self.terms.get(t.index()).copied().flatten()
    }

    /// New id of a variable, or `None` if nothing used it any more.
    pub fn leaf(&self, leaf: LeafId) -> Option<LeafId> {
        self.leaves[leaf.0 as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro::Flag;

    /// xorshift64*, enough to spread test operands.
    fn next(s: &mut u64) -> u64 {
        *s ^= *s >> 12;
        *s ^= *s << 25;
        *s ^= *s >> 27;
        s.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }

    /// Four bytes, 10 11 12 13, at address 0x100.
    struct Small;

    impl Rom for Small {
        fn load(&self, addr: u64, size: u8) -> Option<u64> {
            let mut v = 0;
            for i in 0..size as u64 {
                let at = addr.wrapping_add(i).wrapping_sub(0x100);
                if at >= 4 {
                    return None;
                }
                v |= (0x10 + at) << (8 * i);
            }
            Some(v)
        }
    }

    #[test]
    fn equal_terms_share_a_node() {
        let mut g = Graph::new(Arc::new(NoRom));
        let x = g.input("x", 32);
        let y = g.input("y", 32);
        let a = g.bin(BinOp::Add, x, y);
        let b = g.bin(BinOp::Add, y, x);
        assert_eq!(a, b);
        assert_ne!(g.input("x", 32), x, "inputs are distinct");
    }

    #[test]
    fn flag_terms_agree_with_word_flags() {
        let mut seed = 1;
        for w in [8u8, 16, 32, 64] {
            let mut g = Graph::new(Arc::new(NoRom));
            let x = g.input("a", w);
            let y = g.input("b", w);
            let r = g.input("r", w);
            let c = g.input("c", 1);
            for rule in [
                FlagRule::Zero,
                FlagRule::Sign,
                FlagRule::Parity,
                FlagRule::AddCarry,
                FlagRule::SubBorrow,
                FlagRule::AddOverflow,
                FlagRule::SubOverflow,
                FlagRule::HalfCarry,
            ] {
                let carry = matches!(rule, FlagRule::AddCarry | FlagRule::SubBorrow);
                let t = g.flag(rule, x, y, if carry { c } else { r });
                assert_eq!(g.width(t), 1);
                // Overflow of a real sum or difference takes another form, and
                // so does the carry if an operand is a complement.
                let sub = g.bin(BinOp::Sub, x, y);
                let real = g.flag(FlagRule::SubOverflow, x, y, sub);
                let sum = g.bin(BinOp::Add, x, y);
                let real_sum = g.flag(FlagRule::AddOverflow, x, y, sum);
                let not = g.un(UnOp::Not, x);
                let not_sum = g.bin(BinOp::Add, not, y);
                let not_carry = g.flag(FlagRule::AddCarry, not, y, c);
                let carry_not = g.flag(FlagRule::AddCarry, y, not, c);
                let not_over = g.flag(FlagRule::AddOverflow, not, y, not_sum);
                let more = [real_sum, not_carry, carry_not, not_over];
                for i in 0..2000 {
                    let mut pick = || match next(&mut seed) % 4 {
                        0 => 0,
                        1 => word::mask(w),
                        2 => (word::mask(w) >> 1) + (next(&mut seed) & 1),
                        _ => next(&mut seed) & word::mask(w),
                    };
                    let (a, r) = (pick(), pick());
                    let b = if i % 5 == 0 { a } else { pick() };
                    let c = next(&mut seed) & 1;
                    let got = g.eval(&[t, real], &[a, b, r, c]).unwrap();
                    let want = word::flag(rule, w, a, b, if carry { c } else { r });
                    assert_eq!(got[0], want, "{rule:?} {w} {a:x} {b:x} {r:x} {c}");
                    let d = word::bin(BinOp::Sub, w, a, b);
                    let want = word::flag(FlagRule::SubOverflow, w, a, b, d);
                    assert_eq!(got[1], want, "overflow of {a:x} - {b:x} at {w}");
                    let n = word::un(UnOp::Not, w, a);
                    let sum = word::bin(BinOp::Add, w, a, b);
                    let not_sum = word::bin(BinOp::Add, w, n, b);
                    let carry = word::flag(FlagRule::AddCarry, w, n, b, c);
                    let want = [
                        word::flag(FlagRule::AddOverflow, w, a, b, sum),
                        carry,
                        carry,
                        word::flag(FlagRule::AddOverflow, w, n, b, not_sum),
                    ];
                    let got = g.eval(&more, &[a, b, r, c]).unwrap();
                    assert_eq!(got, want, "{w} {a:x} {b:x} {c}");
                }
            }
        }
    }

    #[test]
    fn a_load_that_is_not_selected_cannot_fail() {
        let mut g = Graph::new(Arc::new(Small));
        let c = g.input("c", 1);
        let p = g.input("p", 64);
        let byte = g.load(p, 1);
        let one = g.constant(8, 1);
        let used = g.bin(BinOp::Add, byte, one);
        let other = g.input("other", 8);
        let t = g.ter(TerOp::Ite, c, used, other);
        let after = g.bin(BinOp::Mul, t, other);
        let away = OutsideImage {
            addr: 0x500,
            size: 1,
        };
        assert_eq!(g.eval(&[t, after], &[1, 0x102, 3]), Ok(vec![0x13, 0x39]));
        assert_eq!(g.eval(&[t, after], &[0, 0x500, 3]), Ok(vec![3, 9]));
        assert_eq!(g.eval(&[after], &[1, 0x500, 3]), Err(away));
        assert_eq!(g.eval(&[used], &[0, 0x500, 3]), Err(away));
        // A condition that cannot be computed selects nothing.
        let bit = g.extract(byte, 0, 1);
        let t = g.ter(TerOp::Ite, bit, one, other);
        assert_eq!(g.eval(&[t], &[0, 0x500, 3]), Err(away));
    }

    /// A choice between a constant and a bit that can fail is not turned into
    /// an operation that needs the bit in any case.
    #[test]
    fn rules_do_not_make_a_load_necessary() {
        for constant in [0, 1] {
            for selects_constant in [0, 1] {
                let mut g = Graph::new(Arc::new(Small));
                let k = g.input("k", 1);
                let p = g.input("p", 64);
                let byte = g.load(p, 1);
                let bit = g.extract(byte, 0, 1);
                let c = g.constant(1, constant);
                let t = if selects_constant == 1 {
                    g.ter(TerOp::Ite, k, c, bit)
                } else {
                    g.ter(TerOp::Ite, k, bit, c)
                };
                assert_eq!(g.eval(&[t], &[selects_constant, 0x500]), Ok(vec![constant]));
                assert!(g.eval(&[t], &[1 - selects_constant, 0x500]).is_err());
                let read = g.eval(&[t, bit], &[1 - selects_constant, 0x102]).unwrap();
                assert_eq!(read[0], read[1]);
            }
        }
    }

    /// Chains whose fields are asked for again and again: each step mentions
    /// the one before twice or more.
    #[test]
    fn hash_chains_do_not_repeat_work() {
        let mut seed = 5;
        let mut values = vec![next(&mut seed)];
        let mut g = Graph::new(Arc::new(NoRom));
        let mut h = g.input("h", 64);
        let mut want = values[0];
        let five = g.constant(64, 5);
        for _ in 0..300 {
            // h = h * 33 + c, and an xorshift.
            let c = g.input("c", 8);
            values.push(next(&mut seed) & 0xff);
            let c = g.zext(c, 64);
            let up = g.bin(BinOp::Shl, h, five);
            let t = g.bin(BinOp::Add, up, h);
            h = g.bin(BinOp::Add, t, c);
            want = (want << 5).wrapping_add(want) + values.last().unwrap();
            for (op, n) in [(BinOp::Shl, 13), (BinOp::Lshr, 7), (BinOp::Shl, 17)] {
                let k = g.constant(64, n);
                let moved = g.bin(op, h, k);
                h = g.bin(BinOp::Xor, h, moved);
                want ^= word::bin(op, 64, want, n);
            }
        }
        assert!(g.len() < 200_000, "{} nodes", g.len());
        assert_eq!(g.eval(&[h], &values).unwrap()[0], want);
    }

    /// Dropping terms in between neither costs nodes nor changes the result.
    #[test]
    fn dropping_terms_does_not_make_fields_dearer() {
        let count = |drop: bool| {
            let mut g = Graph::new(Arc::new(NoRom));
            let mut x = g.input("x", 64);
            let mut made = 0;
            for i in 0..1300 {
                let before = g.len();
                for (op, n) in [(BinOp::Shl, 13), (BinOp::Lshr, 7), (BinOp::Shl, 17)] {
                    let n = g.constant(64, n);
                    let moved = g.bin(op, x, n);
                    x = g.bin(BinOp::Xor, x, moved);
                }
                made += g.len() - before;
                if drop && i % 100 == 99 {
                    x = g.compact([x]).get(x);
                }
            }
            let map = g.compact([x]);
            (made, g.len(), g.eval(&[map.get(x)], &[1]).unwrap()[0])
        };
        let [kept, dropped] = [false, true].map(count);
        assert!(
            dropped.0 <= 2 * kept.0,
            "{} nodes instead of {}",
            dropped.0,
            kept.0
        );
        assert_eq!((dropped.1, dropped.2), (kept.1, kept.2));
    }

    /// A field of a very long sum does not use up the stack.
    #[test]
    fn a_field_of_a_long_chain_is_found_on_a_small_stack() {
        let run = || {
            let mut g = Graph::new(Arc::new(NoRom));
            let mut sum = g.input("sum", 64);
            let byte = g.input("byte", 8);
            let byte = g.zext(byte, 64);
            let k = g.constant(64, 3);
            for _ in 0..300_000 {
                let t = g.bin(BinOp::Mul, sum, k);
                sum = g.bin(BinOp::Add, t, byte);
            }
            let low = g.extract(sum, 0, 32);
            let v = g.eval(&[sum, low], &[1, 2]).unwrap();
            assert_eq!(v[0] & 0xffff_ffff, v[1]);
        };
        let thread = std::thread::Builder::new().stack_size(1 << 21);
        thread.spawn(run).unwrap().join().unwrap();
    }

    #[test]
    fn compact_keeps_values_and_sharing() {
        let mut g = Graph::new(Arc::new(NoRom));
        let x = g.input("x", 64);
        let mut t = x;
        for i in 0..100 {
            let k = g.constant(64, i * 0x1234_5678_9abc + 1);
            let dead = g.bin(BinOp::Mul, t, k);
            g.un(UnOp::Not, dead);
            let y = g.bin(BinOp::Xor, t, k);
            t = g.bin(BinOp::Mul, y, x);
        }
        let before = g.eval(&[t], &[0xdead_beef]).unwrap();
        let (len, kept) = (g.len(), g.cone([t]).iter().filter(|&&l| l).count());
        let map = g.compact([t]);
        let t = map.get(t);
        assert!(kept < len);
        assert_eq!(g.len(), kept);
        assert_eq!(g.eval(&[t], &[0xdead_beef]).unwrap(), before);
        // The rebuilt table still finds existing nodes.
        let node = g.node(t);
        assert_eq!(g.intern(node), t);
    }

    /// Replacing terms by the values they have in some assignment does not
    /// change what is computed from them.
    #[test]
    fn assumed_terms_become_numbers() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let early = g.bin(BinOp::Mul, y, y);
        let sum = g.bin(BinOp::Add, x, y);
        let low = g.extract(sum, 0, 8);
        let flag = g.extract(x, 63, 1);
        let choice = g.ter(TerOp::Ite, flag, sum, early);
        let late = g.bin(BinOp::Xor, choice, x);
        let (a, b) = (0x8000_0000_0000_0001u64, 7u64);
        let mut roots = [early, sum, low, choice, late];
        let before = g.eval(&roots, &[a, b]).unwrap();
        g.assume(&mut roots, &[(flag, 1)]);
        assert_eq!(roots[..4], [early, sum, low, sum]);
        assert_eq!(g.eval(&roots, &[a, b]).unwrap(), before);
        g.assume(&mut roots, &[(sum, a + b), (early, 49)]);
        assert_eq!(g.eval(&roots, &[a, b]).unwrap(), before);
        assert_eq!(roots.map(|t| g.as_const(t).is_some())[..4], [true; 4]);
        assert_eq!(g.support([roots[4]]).len(), 1);
        let same = roots;
        g.assume(&mut roots, &[]);
        assert_eq!(roots, same);
    }

    #[test]
    fn a_term_that_hangs_on_one_bit() {
        let mut g = Graph::new(Arc::new(Small));
        let (x, y) = (g.input("x", 32), g.input("y", 32));
        let less = g.bin(BinOp::Slt, x, y);
        let sign = g.extract(x, 31, 1);
        let both = g.bin(BinOp::And, less, sign);
        let wide = g.zext(both, 64);
        let mask = g.un(UnOp::Neg, wide);
        let (one, two) = (g.constant(64, 0x1111), g.constant(64, 0x2222));
        let part = g.bin(BinOp::And, mask, one);
        let sum = g.bin(BinOp::Add, part, two);
        let square = g.bin(BinOp::Mul, sum, sum);
        let want = Some((both, [0x2222 * 0x2222, 0x3333 * 0x3333]));
        assert_eq!(g.deciding_bit(square, 100), want);
        assert_eq!(g.deciding_bit(square, 2), None);
        // Two bits, or a variable besides the bit, decide together.
        let other = g.zext(x, 64);
        let mixed = g.bin(BinOp::Add, square, other);
        assert_eq!(g.deciding_bit(mixed, 100), None);
        assert_eq!(g.deciding_bit(x, 100), None);
        let k = g.input("k", 1);
        let k_wide = g.zext(k, 64);
        let shifted = g.bin(BinOp::Shl, two, k_wide);
        assert_eq!(g.deciding_bit(shifted, 100), Some((k, [0x2222, 0x4444])));
        let load = g.load(shifted, 1);
        assert_eq!(g.deciding_bit(load, 100), None, "it may fail");
    }

    /// Of several bits it is the one nearest to the variables.
    #[test]
    fn a_bit_that_hangs_on_another_bit() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 32), g.input("y", 32));
        let less = g.bin(BinOp::Slt, x, y);
        let wide = g.zext(less, 64);
        let (k, limit) = (g.constant(64, 0x1111), g.constant(64, 0x1112 * 0x1112));
        let sum = g.bin(BinOp::Add, wide, k);
        let square = g.bin(BinOp::Mul, sum, sum);
        let below = g.bin(BinOp::Ult, square, limit);
        assert!(g.as_const(below).is_none() && below != less);
        let below = g.zext(below, 64);
        let last = g.bin(BinOp::Shl, k, below);
        assert_eq!(g.deciding_bit(last, 100), Some((less, [0x2222, 0x1111])));
    }

    /// Also if the only term of the state is the one that is known.
    #[test]
    fn an_assumed_term_that_is_a_root() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (y, x) = (g.input("y", 64), g.input("x", 64));
        let mut roots = [y, x];
        g.assume(&mut roots, &[(x, 7)]);
        assert_eq!(roots[0], y);
        assert_eq!(g.as_const(roots[1]), Some(7));
    }

    /// Terms with other variables are built again from the same operations.
    #[test]
    fn every_operation_is_built_again() {
        use {BinOp::*, TerOp::*, UnOp::*};
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let mut roots = Vec::new();
        roots.extend([Not, Neg, Ctz, Clz, ParityEven].map(|op| g.un(op, x)));
        let all = [
            Add, Sub, Mul, MulHiU, MulHiS, And, Or, Xor, Shl, Lshr, Ashr, Eq, Ult, Slt,
        ];
        roots.extend(all.map(|op| g.bin(op, x, y)));
        let sum = g.bin(Add, x, y);
        roots.extend([DivQU, DivRU, DivQS, DivRS].map(|op| g.ter(op, x, y, sum)));
        let (bit, low, high) = (g.extract(x, 5, 1), g.extract(x, 0, 8), g.extract(y, 9, 16));
        let more = [
            g.ter(Ite, bit, x, y),
            g.concat(low, high),
            g.zext(low, 32),
            g.sext(low, 32),
            g.sext(high, 64),
        ];
        roots.extend(more);
        let column = g.extract(x, 7, 32);
        roots.extend(PolynomialOp::ALL.map(|op| {
            let other = if op.is_product() { more[2] } else { column };
            g.polynomial(op, column, other)
        }));
        let swapped = g.substitute(&roots, |_, l| if l.0 == 0 { y } else { x });
        let mut other = Graph::new(Arc::new(NoRom));
        let (p, q) = (other.input("p", 64), other.input("q", 64));
        let moved = other.import(&g, &roots, |_, l| if l.0 == 0 { p } else { q });
        let mut seed = 3;
        for _ in 0..200 {
            let (a, b) = (next(&mut seed), next(&mut seed) >> (next(&mut seed) & 63));
            let want = g.eval(&roots, &[a, b]);
            assert_eq!(g.eval(&swapped, &[b, a]), want);
            assert_eq!(other.eval(&moved, &[a, b]), want);
        }
    }

    #[test]
    fn terms_with_other_variables() {
        let mut g = Graph::new(Arc::new(Small));
        let (x, y) = (g.input("x", 64), g.input("y", 64));
        let square = g.bin(BinOp::Mul, x, x);
        let t = g.bin(BinOp::Add, square, y);
        let byte = g.extract(t, 0, 8);
        // Swap the variables, then replace one by a number.
        let swapped = g.substitute(&[t, byte], |_, l| if l.0 == 0 { y } else { x });
        assert_eq!(g.eval(&swapped, &[3, 5]), Ok(vec![28, 28]));
        let seven = g.constant(64, 7);
        let fixed = g.substitute(&[t], |_, _| seven);
        assert_eq!(g.as_const(fixed[0]), Some(56));
        let mut other = Graph::new(Arc::new(NoRom));
        let z = other.input("z", 64);
        let moved = other.import(&g, &[t, byte], |_, _| z);
        assert_eq!(other.eval(&moved, &[0x101]), Ok(vec![0x10302, 2]));
    }

    /// Width, known bits and the like belong to a node, not to its number.
    #[test]
    fn compact_keeps_what_is_known_about_a_node() {
        let mut g = Graph::new(Arc::new(Small));
        let dropped = g.constant(8, 0);
        let x = g.input("x", 64);
        let p = g.input("p", 64);
        let load = g.load(p, 2);
        let byte = g.extract(x, 0, 8);
        let wide = g.zext(byte, 32);
        let sum = g.bin(BinOp::Add, x, p);
        let bit = g.extract(sum, 3, 1);
        let facts = |g: &Graph, t| (g.width(t), g.can_fail(t), g.known(t));
        let before: Vec<_> = (0..g.len())
            .map(TermId::from_index)
            .map(|t| (t, facts(&g, t)))
            .collect();
        let map = g.compact([x, load, wide, bit]);
        assert_eq!(map.try_get(dropped), None);
        for (t, old) in before {
            if let Some(new) = map.try_get(t) {
                assert_eq!(facts(&g, new), old, "{:?}", g.node(new));
            }
        }
        // A rule that relies on them.
        let one = g.constant(64, 1);
        let is_one = g.bin(BinOp::Eq, map.get(x), one);
        assert_eq!(g.as_const(is_one), None);
    }

    /// Of two loads that fail, the one that is selected is reported.
    #[test]
    fn the_failure_reported_is_the_one_that_matters() {
        let mut g = Graph::new(Arc::new(Small));
        let c = g.input("c", 1);
        let (p, q) = (g.input("p", 64), g.input("q", 64));
        let (first, second) = (g.load(p, 1), g.load(q, 1));
        let t = g.ter(TerOp::Ite, c, second, first);
        let away = |addr| Err(OutsideImage { addr, size: 1 });
        assert_eq!(g.eval(&[t], &[1, 0x500, 0x600]), away(0x600));
        assert_eq!(g.eval(&[t], &[0, 0x500, 0x600]), away(0x500));
    }

    /// The bounds hold for every operand, and are exact where a table is
    /// indexed the usual way.
    #[test]
    fn bounds_hold_and_are_exact_for_table_indices() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 5), g.input("y", 5));
        let c = |g: &mut Graph, value| g.constant(12, value);
        let all: Vec<[u64; 2]> = (0..1 << 10).map(|n| [n & 31, n >> 5]).collect();
        let exact = |g: &Graph, t: TermId| {
            let values = all.iter().map(|v| g.eval(&[t], v).unwrap()[0]);
            let range = (values.clone().min().unwrap(), values.max().unwrap());
            assert_eq!(g.bounds(t), range, "{:?}", g.node(t));
        };
        let wide = [x, y].map(|t| g.zext(t, 12));
        let eight = c(&mut g, 8);
        let scaled = g.bin(BinOp::Mul, wide[0], eight);
        for base in [0, 0x123, 0xfff - 31 * 8, 0x1000 - 31 * 8, 0xffc] {
            let base = c(&mut g, base);
            let t = g.bin(BinOp::Add, base, scaled);
            if base == c(&mut g, 0xffc) || base == c(&mut g, 0x1000 - 31 * 8) {
                // Some sums wrap, so there is next to nothing to say.
                let (low, high) = g.bounds(t);
                assert!(low < 8 && high > 0xff0);
            } else {
                exact(&g, t);
            }
        }
        let sum = g.bin(BinOp::Add, scaled, wide[1]);
        exact(&g, sum);
        let forty = c(&mut g, 40);
        let below = g.bin(BinOp::Sub, forty, wide[1]);
        exact(&g, below);
        let square = g.bin(BinOp::Mul, wide[0], wide[1]);
        exact(&g, square);
        let bit = g.extract(y, 0, 1);
        let choice = g.ter(TerOp::Ite, bit, sum, below);
        let (low, high) = g.bounds(choice);
        assert_eq!((low, high), (0, 31 * 8 + 31));
        let part = g.extract(sum, 3, 6);
        exact(&g, part);

        // Whatever the operands are.
        let mut seed = 5;
        let mut terms = vec![wide[0], wide[1], scaled, sum, below, square, choice];
        for _ in 0..3000 {
            let n = next(&mut seed);
            let one = |k: u32| terms[(n >> (8 * k)) as usize % terms.len()];
            let (a, b) = (one(1), one(2));
            let op = [BinOp::Add, BinOp::Sub, BinOp::Mul, BinOp::And, BinOp::Or];
            let t = match n >> 24 & 15 {
                0..=9 => g.bin(op[(n >> 28) as usize % 5], a, b),
                10 | 11 => {
                    let bit = g.extract(a, (n >> 32) as u8 % 12, 1);
                    g.ter(TerOp::Ite, bit, a, b)
                }
                12 => {
                    let lo = (n >> 32) as u8 % 11;
                    let part = g.extract(a, lo, 12 - lo);
                    g.zext(part, 12)
                }
                13 => {
                    let [a, b] = [a, b].map(|t| g.extract(t, (n >> 32) as u8 % 7, 6));
                    g.concat(a, b)
                }
                _ => {
                    let value = n >> 32 & 0xfff;
                    let value = g.constant(12, value);
                    g.bin(op[(n >> 28) as usize % 5], a, value)
                }
            };
            let (low, high) = g.bounds(t);
            for v in all.iter().skip(n as usize % 7).step_by(7) {
                let value = g.eval(&[t], v).unwrap()[0];
                assert!(low <= value && value <= high, "{:?}", g.node(t));
            }
            let n = next(&mut seed) as usize % 40;
            match terms.get_mut(n) {
                Some(old) => *old = t,
                None => terms.push(t),
            }
        }
    }

    /// What the test above does not make: sign extensions, and an AND of words
    /// that share a bit which is always 1.
    #[test]
    fn bounds_of_sign_extensions_and_of_known_bits() {
        let mut g = Graph::new(Arc::new(NoRom));
        let (x, y) = (g.input("x", 5), g.input("y", 5));
        let nine = g.constant(12, 9);
        let signed = g.sext(x, 12);
        let wide = g.zext(y, 12);
        for t in [
            signed,
            g.bin(BinOp::Add, signed, nine),
            g.bin(BinOp::Add, signed, wide),
            g.bin(BinOp::And, signed, wide),
            g.bin(BinOp::Mul, signed, wide),
        ] {
            let (low, high) = g.bounds(t);
            for n in 0..1 << 10 {
                let value = g.eval(&[t], &[n & 31, n >> 5]).unwrap()[0];
                assert!(low <= value && value <= high, "{:?} {n:#x}", g.node(t));
            }
        }
        let [eight, four] = [8, 4].map(|n| g.constant(12, n));
        let [a, b] = [x, y].map(|t| {
            let wide = g.zext(t, 12);
            let scaled = g.bin(BinOp::Mul, wide, eight);
            g.bin(BinOp::Add, scaled, four)
        });
        let both = g.bin(BinOp::And, a, b);
        assert_eq!(g.bounds(both), (4, 31 * 8 + 4));
    }

    #[test]
    fn compact_frees_variables_but_not_inputs() {
        let mut g = Graph::new(Arc::new(NoRom));
        let unused = g.input("unused", 8);
        let af = Place::Flag(Flag::Af);
        for step in 0..50 {
            g.undefined(step, af, 1);
        }
        let kept = g.undefined(50, af, 1);
        let x = g.input("x", 1);
        let t = g.bin(BinOp::Xor, kept, x);
        assert_eq!(g.leaves().len(), 53);
        let old_x = LeafId(52);
        let map = g.compact([t]);
        assert_eq!(map.try_get(unused), None);
        assert_eq!(g.leaves().len(), 3);
        let new_x = map.leaf(old_x).unwrap();
        assert_eq!(g.leaf_name(new_x), "x");
        assert_eq!(g.leaf_name(LeafId(0)), "unused");
        let t = map.get(t);
        assert_eq!(g.support([t]).len(), 2);
        let mut values = [0; 3];
        values[new_x.0 as usize] = 1;
        assert_eq!(g.eval(&[t], &values), Ok(vec![1]));
        let again = g.leaf_term(new_x);
        assert_eq!(g.node(again), Node::Leaf { w: 1, leaf: new_x });
    }
}
