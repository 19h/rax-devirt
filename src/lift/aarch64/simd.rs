//! Integer arithmetic on the lanes of SIMD registers.
//!
//! A register is two words of 64 bits. An operation on lanes takes them apart,
//! computes each lane on its own and puts the results together again. An
//! operation on bits works on the two words as they are. A result of 64 bits
//! clears the upper word.

use super::Arm;
use crate::lift::{LiftError, operation_name, unsupported};
use crate::micro::{Reg, Tmp};
use crate::word::{BinOp, TerOp, UnOp};
use rax::smir::ops::{
    ArmSimdLongKind, ArmSimdLongOp, ArmSimdNarrowKind, ArmSimdNarrowMode, ArmSimdNarrowOp,
    ArmSimdPart,
};
use rax::smir::{
    ArchReg, ArmReg, OpKind, ShiftOp, SignExtend, SrcOperand, VLaneOp, VReg, VecCmpCond,
    VecElementType, VecPermuteKind, VecReduceOp, VecUnaryOp, VecWidth,
};

/// The two 64-bit words of a SIMD register, low then high.
pub(super) type Vector = [Tmp; 2];

/// How a vector is divided into lanes. Lanes above `count` are cleared.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Shape {
    /// Bits of a lane: 8, 16, 32 or 64.
    pub width: u8,
    pub count: u8,
}

impl Shape {
    pub fn new(width: u8, count: u8) -> Shape {
        Shape { width, count }
    }

    /// As many lanes as fit `bits`.
    pub fn filling(width: u8, bits: u8) -> Shape {
        Shape::new(width, bits / width)
    }

    fn of(elem: VecElementType, count: u8) -> Result<Shape, LiftError> {
        let width = element_bits(elem);

        if count == 0 || u32::from(width) * u32::from(count) > 128 {
            return unsupported(format!("{count} lanes of {width} bits"));
        }

        Ok(Shape::new(width, count))
    }

    pub fn bits(self) -> u8 {
        self.width * self.count
    }
}

/// How the two operands of a long operation make a lane of twice the width.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Long {
    Add,
    Subtract,
    Distance,
    DistanceAccumulate,
    Multiply,
    MultiplyAccumulate,
    MultiplySubtract,
}

/// The shift of a lane by an amount in another one.
#[derive(Clone, Copy)]
pub(super) struct SignedShift {
    pub is_signed: bool,
    pub is_rounding: bool,
}

fn element_bits(elem: VecElementType) -> u8 {
    match elem {
        VecElementType::I8 => 8,
        VecElementType::I16 | VecElementType::F16 => 16,
        VecElementType::I32 | VecElementType::F32 => 32,
        VecElementType::I64 | VecElementType::F64 => 64,
    }
}

/// Bits of an element of integer arithmetic.
fn integer_bits(elem: VecElementType) -> Result<u8, LiftError> {
    match elem {
        VecElementType::I8 | VecElementType::I16 | VecElementType::I32 | VecElementType::I64 => {
            Ok(element_bits(elem))
        }
        _ => unsupported(format!("arithmetic on lanes of {elem:?}")),
    }
}

fn integer_shape(elem: VecElementType, count: u8) -> Result<Shape, LiftError> {
    integer_bits(elem)?;

    Shape::of(elem, count)
}

fn vector_bits(width: VecWidth) -> Result<u8, LiftError> {
    match width {
        VecWidth::V64 => Ok(64),
        VecWidth::V128 => Ok(128),
        _ => unsupported(format!("vector width {width:?}")),
    }
}

/// The comparison that tells which of two lanes is smaller.
pub(super) fn less_than(is_signed: bool) -> BinOp {
    if is_signed { BinOp::Slt } else { BinOp::Ult }
}

/// Number of a SIMD register.
fn vector_number(v: VReg) -> Option<u8> {
    match v {
        VReg::Arch(ArchReg::Arm(ArmReg::V(n))) if n < 32 => Some(n),
        _ => None,
    }
}

/// The numbers of a pair of registers if they are SIMD registers.
pub(super) fn registers(pair: [VReg; 2]) -> Option<[u8; 2]> {
    let [first, second] = pair.map(vector_number);

    Some([first?, second?])
}

/// Registers, words and lanes.
impl Arm<'_> {
    pub(super) fn vector_register(&mut self, n: u8) -> Vector {
        [0, 1].map(|word| self.build.lane(Reg::v(n, word)))
    }

    pub(super) fn set_vector_register(&mut self, n: u8, value: Vector) {
        for (word, value) in (0..).zip(value) {
            self.build.set_lane(Reg::v(n, word), value);
        }
    }

    fn vector(&mut self, v: VReg) -> Result<Vector, LiftError> {
        if let Some(n) = vector_number(v) {
            return Ok(self.vector_register(n));
        }

        match v {
            VReg::Imm(0) => {
                let zero = self.build.constant(64, 0);

                Ok([zero; 2])
            }
            VReg::Virtual(id) => match self.vectors.iter().find(|entry| entry.0 == id.0) {
                Some(&(_, value)) => Ok(value),
                None => unsupported("a SMIR vector is used before it is set"),
            },
            _ => unsupported(format!("vector register {v:?}")),
        }
    }

    fn set_vector(&mut self, dst: VReg, value: Vector) -> Result<(), LiftError> {
        if let Some(n) = vector_number(dst) {
            self.set_vector_register(n, value);

            return Ok(());
        }

        let VReg::Virtual(id) = dst else {
            return unsupported(format!("write to {dst:?}"));
        };

        match self.vectors.iter_mut().find(|entry| entry.0 == id.0) {
            Some(entry) => entry.1 = value,
            None => self.vectors.push((id.0, value)),
        }

        Ok(())
    }

    /// The low lanes of a vector, from lane 0 up.
    pub(super) fn lanes(&mut self, vector: Vector, shape: Shape) -> Vec<Tmp> {
        (0..shape.count)
            .map(|lane| {
                let at = lane * shape.width;

                self.build
                    .extract(vector[usize::from(at / 64)], at % 64, shape.width)
            })
            .collect()
    }

    /// A vector with these lanes from lane 0 up and zeros above them.
    pub(super) fn assemble(&mut self, lanes: &[Tmp]) -> Vector {
        let per_word = 64 / usize::from(self.build.width(lanes[0]));
        let mut vector = [self.build.constant(64, 0); 2];

        for (word, lanes) in vector.iter_mut().zip(lanes.chunks(per_word)) {
            let packed = self.pack(lanes);
            *word = self.build.zext(packed, 64);
        }

        vector
    }

    /// One word of several, with the first in its low bits.
    pub(super) fn pack(&mut self, parts: &[Tmp]) -> Tmp {
        let mut word = parts[0];

        for &part in &parts[1..] {
            word = self.build.concat(part, word);
        }

        word
    }

    /// `vector` with `value` in one of its lanes.
    pub(super) fn with_lane(&mut self, vector: Vector, lane: u8, value: Tmp) -> Vector {
        let at = lane * self.build.width(value);
        let word = usize::from(at / 64);
        let mut result = vector;
        result[word] = self.insert(vector[word], value, at % 64);

        result
    }

    /// Every lane holds `value`.
    pub(super) fn repeat(&mut self, value: Tmp, count: u8) -> Vector {
        self.assemble(&vec![value; usize::from(count)])
    }

    fn map(&mut self, shape: Shape, a: Vector, f: impl Fn(&mut Self, Tmp) -> Tmp) -> Vector {
        let mut lanes = self.lanes(a, shape);

        for lane in &mut lanes {
            *lane = f(self, *lane);
        }

        self.assemble(&lanes)
    }

    pub(super) fn zip(
        &mut self,
        shape: Shape,
        a: Vector,
        b: Vector,
        f: impl Fn(&mut Self, Tmp, Tmp) -> Tmp,
    ) -> Vector {
        let mut lanes = self.lanes(a, shape);
        let others = self.lanes(b, shape);

        for (lane, other) in lanes.iter_mut().zip(others) {
            *lane = f(self, *lane, other);
        }

        self.assemble(&lanes)
    }

    /// An operation on `bits` bits that does not care about lanes.
    fn bitwise(
        &mut self,
        bits: u8,
        a: Vector,
        b: Vector,
        f: impl Fn(&mut Self, Tmp, Tmp) -> Tmp,
    ) -> Vector {
        let low = f(self, a[0], b[0]);
        let high = if bits > 64 {
            f(self, a[1], b[1])
        } else {
            self.build.constant(64, 0)
        };

        [low, high]
    }

    /// `a` where a bit of `choice` is 1 and `b` where it is 0.
    fn select_bits(&mut self, choice: Tmp, a: Tmp, b: Tmp) -> Tmp {
        let others = self.build.not(choice);
        let taken = self.build.bin(BinOp::And, a, choice);
        let kept = self.build.bin(BinOp::And, b, others);

        self.build.bin(BinOp::Or, taken, kept)
    }

    /// The lanes of one half of a vector at twice their width.
    pub(super) fn widened(
        &mut self,
        vector: Vector,
        width: u8,
        is_upper: bool,
        is_signed: bool,
    ) -> Vec<Tmp> {
        let half = [vector[usize::from(is_upper)]; 2];
        let mut lanes = self.lanes(half, Shape::filling(width, 64));

        for lane in &mut lanes {
            *lane = self.extend(*lane, 2 * width, is_signed);
        }

        lanes
    }

    pub(super) fn extend(&mut self, value: Tmp, to: u8, is_signed: bool) -> Tmp {
        if is_signed {
            self.build.sext(value, to)
        } else {
            self.build.zext(value, to)
        }
    }
}

/// What one lane becomes.
impl Arm<'_> {
    pub(super) fn distance(&mut self, less: BinOp, a: Tmp, b: Tmp) -> Tmp {
        let is_less = self.build.bin(less, a, b);
        let up = self.build.bin(BinOp::Sub, b, a);
        let down = self.build.bin(BinOp::Sub, a, b);

        self.build.ter(TerOp::Ite, is_less, up, down)
    }

    /// Half of `a ^ b`, which is what the averages have in common. The sum of
    /// two lanes is `2 * (a & b) + (a ^ b)`, so none of them needs more bits
    /// than a lane has.
    fn half_difference(&mut self, is_signed: bool, a: Tmp, b: Tmp) -> Tmp {
        let shift = if is_signed { BinOp::Ashr } else { BinOp::Lshr };
        let differ = self.build.bin(BinOp::Xor, a, b);
        let one = self.build.constant(self.build.width(a), 1);

        self.build.bin(shift, differ, one)
    }

    /// `(a + b) >> 1`
    fn average_down(&mut self, is_signed: bool, a: Tmp, b: Tmp) -> Tmp {
        let half = self.half_difference(is_signed, a, b);
        let common = self.build.bin(BinOp::And, a, b);

        self.build.bin(BinOp::Add, common, half)
    }

    /// `(a + b + 1) >> 1`
    fn average_up(&mut self, is_signed: bool, a: Tmp, b: Tmp) -> Tmp {
        let half = self.half_difference(is_signed, a, b);
        let either = self.build.bin(BinOp::Or, a, b);

        self.build.bin(BinOp::Sub, either, half)
    }

    /// `(a - b) >> 1`
    fn half_of_difference(&mut self, is_signed: bool, a: Tmp, b: Tmp) -> Tmp {
        let half = self.half_difference(is_signed, a, b);
        let not_a = self.build.not(a);
        let borrow = self.build.bin(BinOp::And, not_a, b);

        self.build.bin(BinOp::Sub, half, borrow)
    }

    /// `a` shifted by the low byte of `amount`, which is a signed number: to
    /// the left if it is positive and to the right if it is negative.
    pub(super) fn shift_by_lane(&mut self, kind: SignedShift, a: Tmp, amount: Tmp) -> Tmp {
        let w = self.build.width(a);
        let count = self.build.extract(amount, 0, 8);
        let is_right = self.build.top(count);
        let left_by = self.build.zext(count, w);
        let left = self.build.bin(BinOp::Shl, a, left_by);

        let magnitude = self.build.un(UnOp::Neg, count);
        let right_by = self.build.zext(magnitude, w);
        let op = if kind.is_signed {
            BinOp::Ashr
        } else {
            BinOp::Lshr
        };
        let mut right = self.build.bin(op, a, right_by);

        if kind.is_rounding {
            // Adding half of the divisor first adds the last bit shifted out.
            let one = self.build.constant(w, 1);
            let less = self.build.bin(BinOp::Sub, right_by, one);
            let before = self.build.bin(op, a, less);
            let last = self.build.bin(BinOp::And, before, one);
            right = self.build.bin(BinOp::Add, right, last);
        }

        self.build.ter(TerOp::Ite, is_right, right, left)
    }

    /// All ones if the condition holds, else 0.
    fn compare(&mut self, cond: VecCmpCond, a: Tmp, b: Tmp) -> Result<Tmp, LiftError> {
        let (op, a, b) = match cond {
            VecCmpCond::Eq | VecCmpCond::Ne => (BinOp::Eq, a, b),
            VecCmpCond::Lt | VecCmpCond::Ge => (BinOp::Slt, a, b),
            VecCmpCond::Gt | VecCmpCond::Le => (BinOp::Slt, b, a),
            VecCmpCond::Ltu | VecCmpCond::Geu => (BinOp::Ult, a, b),
            VecCmpCond::Gtu | VecCmpCond::Leu => (BinOp::Ult, b, a),
            VecCmpCond::False | VecCmpCond::True => {
                return unsupported(format!("comparison {cond:?}"));
            }
        };
        let is_opposite = matches!(
            cond,
            VecCmpCond::Ne | VecCmpCond::Ge | VecCmpCond::Le | VecCmpCond::Geu | VecCmpCond::Leu
        );
        let w = self.build.width(a);
        let mut bit = self.build.bin(op, a, b);

        if is_opposite {
            bit = self.build.not(bit);
        }

        Ok(self.build.sext(bit, w))
    }

    fn absolute(&mut self, a: Tmp) -> Tmp {
        let is_negative = self.build.top(a);
        let negated = self.build.un(UnOp::Neg, a);

        self.build.ter(TerOp::Ite, is_negative, negated, a)
    }

    /// How many bits after the first are equal to it.
    fn leading_sign_bits(&mut self, a: Tmp) -> Tmp {
        let one = self.build.constant(self.build.width(a), 1);
        let shifted = self.build.bin(BinOp::Ashr, a, one);
        let changes = self.build.bin(BinOp::Xor, a, shifted);
        let zeros = self.build.un(UnOp::Clz, changes);

        self.build.bin(BinOp::Sub, zeros, one)
    }

    /// The number of ones in each byte of a word.
    fn count_ones_of_bytes(&mut self, word: Tmp) -> Tmp {
        const PAIRS: u64 = 0x5555_5555_5555_5555;
        const NIBBLES: u64 = 0x3333_3333_3333_3333;
        const BYTES: u64 = 0x0f0f_0f0f_0f0f_0f0f;
        let low_half = |arm: &mut Arm, word: Tmp, distance: u64, low_bits: u64| {
            let distance = arm.build.constant(64, distance);
            let low_bits = arm.build.constant(64, low_bits);
            let moved = arm.build.bin(BinOp::Lshr, word, distance);

            arm.build.bin(BinOp::And, moved, low_bits)
        };

        let odd = low_half(self, word, 1, PAIRS);
        let pairs = self.build.bin(BinOp::Sub, word, odd);
        let low = low_half(self, pairs, 0, NIBBLES);
        let high = low_half(self, pairs, 2, NIBBLES);
        let nibbles = self.build.bin(BinOp::Add, low, high);
        let low = low_half(self, nibbles, 0, BYTES);
        let high = low_half(self, nibbles, 4, BYTES);

        self.build.bin(BinOp::Add, low, high)
    }

    /// The byte of `table` that `index` selects, or `otherwise` past its end.
    fn look_up(&mut self, table: &[Tmp], index: Tmp, otherwise: Tmp) -> Tmp {
        let bytes = self.build.constant(8, 8 * table.len() as u64);
        let is_inside = self.build.bin(BinOp::Ult, index, bytes);

        // Halve the words that are left with one bit of the index at a time.
        let mut words = table.to_vec();
        let mut bit = 3;

        while words.len() > 1 {
            let is_second = self.build.extract(index, bit, 1);
            words = words
                .chunks(2)
                .map(|pair| match *pair {
                    [first, second] => self.build.ter(TerOp::Ite, is_second, second, first),
                    _ => pair[0],
                })
                .collect();
            bit += 1;
        }

        let in_word = self.build.extract(index, 0, 3);
        let zeros = self.build.constant(3, 0);
        let distance = self.build.concat(in_word, zeros);
        let distance = self.build.zext(distance, 64);
        let moved = self.build.bin(BinOp::Lshr, words[0], distance);
        let byte = self.build.extract(moved, 0, 8);

        self.build.ter(TerOp::Ite, is_inside, byte, otherwise)
    }
}

/// The vector operations of SMIR.
impl Arm<'_> {
    pub(super) fn vector_op(&mut self, kind: &OpKind) -> Result<(), LiftError> {
        use OpKind as K;

        let (dst, result) = match kind {
            K::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                sign,
            } => return self.extract_lane(*dst, *vec, *lane, *elem, *sign),
            K::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => {
                let width = element_bits(*elem);
                Shape::of(*elem, lane.saturating_add(1))?;
                let value = self.read(*scalar, width)?;
                let old = self.vector(*vec)?;

                (dst, self.with_lane(old, *lane, value))
            }
            K::VBroadcast {
                dst,
                scalar,
                elem,
                lanes,
            } => {
                let shape = Shape::of(*elem, *lanes)?;
                let value = self.read(*scalar, shape.width)?;

                (dst, self.repeat(value, shape.count))
            }

            K::VAdd {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let result = self.lane_op(VLaneOp::Add, false, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VSub {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let result = self.lane_op(VLaneOp::Sub, false, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VMul {
                dst,
                src1,
                src2,
                elem,
                lanes,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let result = self.lane_op(VLaneOp::Mul, false, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VLane {
                dst,
                src1,
                src2,
                elem,
                lanes,
                op,
                signed,
                set_ovf: false,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let result = self.lane_op(*op, *signed, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VNavg {
                dst,
                src1,
                src2,
                elem,
                lanes,
                signed,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let (a, b) = (self.vector(*src1)?, self.vector(*src2)?);
                let result = self.zip(shape, a, b, |arm, a, b| {
                    arm.half_of_difference(*signed, a, b)
                });

                (dst, result)
            }
            K::VCmp {
                dst,
                src1,
                src2,
                cond,
                elem,
                lanes,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let (a, b) = (self.vector(*src1)?, self.vector(*src2)?);
                let mut lanes = self.lanes(a, shape);
                let others = self.lanes(b, shape);

                for (lane, other) in lanes.iter_mut().zip(others) {
                    *lane = self.compare(*cond, *lane, other)?;
                }

                (dst, self.assemble(&lanes))
            }

            K::VAnd {
                dst,
                src1,
                src2,
                width,
            } => {
                let shape = Shape::filling(8, vector_bits(*width)?);
                let result = self.lane_op(VLaneOp::And, false, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VOr {
                dst,
                src1,
                src2,
                width,
            } => {
                let shape = Shape::filling(8, vector_bits(*width)?);
                let result = self.lane_op(VLaneOp::Or, false, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VXor {
                dst,
                src1,
                src2,
                width,
            } => {
                let shape = Shape::filling(8, vector_bits(*width)?);
                let result = self.lane_op(VLaneOp::Xor, false, shape, [*src1, *src2])?;

                (dst, result)
            }
            K::VBitSelect {
                dst,
                mask,
                src_true,
                src_false,
                width,
            } => {
                let bits = vector_bits(*width)?;
                let choice = self.vector(*mask)?;
                let (yes, no) = (self.vector(*src_true)?, self.vector(*src_false)?);
                let low = self.select_bits(choice[0], yes[0], no[0]);
                let high = if bits > 64 {
                    self.select_bits(choice[1], yes[1], no[1])
                } else {
                    self.build.constant(64, 0)
                };

                (dst, [low, high])
            }

            K::VShift {
                dst,
                src,
                amount: SrcOperand::Imm(amount),
                shift,
                elem,
                lanes,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let source = self.vector(*src)?;

                (dst, self.shift_lanes(shape, source, *shift, *amount)?)
            }
            K::VShiftAcc {
                dst,
                src,
                amount: SrcOperand::Imm(amount),
                shift,
                elem,
                lanes,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let (old, source) = (self.vector(*dst)?, self.vector(*src)?);
                let shifted = self.shift_lanes(shape, source, *shift, *amount)?;
                let mut sum = self.zip(shape, old, shifted, |arm, a, b| {
                    arm.build.bin(BinOp::Add, a, b)
                });

                // This operation keeps what it has no lanes for.
                if shape.bits() == 64 {
                    sum[1] = old[1];
                }

                (dst, sum)
            }

            K::VUnary {
                dst,
                src,
                elem,
                lanes,
                op,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let source = self.vector(*src)?;

                (dst, self.unary(*op, shape, source)?)
            }
            K::VReduce {
                dst,
                src,
                elem,
                lanes,
                op,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let source = self.vector(*src)?;

                (dst, self.reduce(*op, shape, source)?)
            }
            K::VPermute2 {
                dst,
                src1,
                src2,
                elem,
                lanes,
                kind,
            } => {
                let shape = integer_shape(*elem, *lanes)?;
                let (a, b) = (self.vector(*src1)?, self.vector(*src2)?);

                (dst, self.permute(*kind, shape, a, b)?)
            }
            K::VTableLookup {
                dst,
                table,
                num_tables,
                index,
                lanes,
                is_tbx,
            } => {
                let shape = Shape::of(VecElementType::I8, *lanes)?;
                let otherwise = if *is_tbx { *dst } else { VReg::Imm(0) };
                let otherwise = self.vector(otherwise)?;
                let index = self.vector(*index)?;
                let table = self.table(*table, *num_tables)?;
                let result = self.zip(shape, index, otherwise, |arm, index, otherwise| {
                    arm.look_up(&table, index, otherwise)
                });

                (dst, result)
            }

            K::ArmSimdLong(op) => (&op.dst, self.long_op(op)?),
            K::ArmSimdNarrow(op) => (&op.dst, self.narrow_op(op)?),

            other => return unsupported(format!("SMIR operation {}", operation_name(other))),
        };

        self.set_vector(*dst, result)
    }

    /// Copy a lane to a general register or a temporary.
    fn extract_lane(
        &mut self,
        dst: VReg,
        vector: VReg,
        lane: u8,
        elem: VecElementType,
        sign: SignExtend,
    ) -> Result<(), LiftError> {
        let shape = Shape::of(elem, lane.saturating_add(1))?;
        let at = lane * shape.width;
        let words = self.vector(vector)?;
        let value = self
            .build
            .extract(words[usize::from(at / 64)], at % 64, shape.width);
        let value = self.extend(value, 64, sign == SignExtend::Sign);

        self.write(dst, value)
    }

    fn lane_op(
        &mut self,
        op: VLaneOp,
        is_signed: bool,
        shape: Shape,
        operands: [VReg; 2],
    ) -> Result<Vector, LiftError> {
        let (a, b) = (self.vector(operands[0])?, self.vector(operands[1])?);
        let bits = shape.bits();
        let less = less_than(is_signed);
        let on_lanes =
            |arm: &mut Arm, op: BinOp| arm.zip(shape, a, b, |arm, a, b| arm.build.bin(op, a, b));
        let on_bits =
            |arm: &mut Arm, op: BinOp| arm.bitwise(bits, a, b, |arm, a, b| arm.build.bin(op, a, b));
        let shift = |arm: &mut Arm, is_rounding: bool| {
            let kind = SignedShift {
                is_signed,
                is_rounding,
            };

            arm.zip(shape, a, b, |arm, a, b| arm.shift_by_lane(kind, a, b))
        };

        Ok(match op {
            VLaneOp::Add => on_lanes(self, BinOp::Add),
            VLaneOp::Sub => on_lanes(self, BinOp::Sub),
            VLaneOp::Mul => on_lanes(self, BinOp::Mul),
            VLaneOp::And => on_bits(self, BinOp::And),
            VLaneOp::Or => on_bits(self, BinOp::Or),
            VLaneOp::Xor => on_bits(self, BinOp::Xor),
            VLaneOp::AndNot => self.bitwise(bits, a, b, |arm, a, b| {
                let others = arm.build.not(b);

                arm.build.bin(BinOp::And, a, others)
            }),
            VLaneOp::OrNot => self.bitwise(bits, a, b, |arm, a, b| {
                let others = arm.build.not(b);

                arm.build.bin(BinOp::Or, a, others)
            }),
            VLaneOp::Not => self.bitwise(bits, a, b, |arm, a, _| arm.build.not(a)),
            VLaneOp::Min => self.zip(shape, a, b, |arm, a, b| arm.smaller(less, a, b)),
            VLaneOp::Max => self.zip(shape, a, b, |arm, a, b| arm.larger(less, a, b)),
            VLaneOp::AbsDiff => self.zip(shape, a, b, |arm, a, b| arm.distance(less, a, b)),
            VLaneOp::Avg => self.zip(shape, a, b, |arm, a, b| arm.average_down(is_signed, a, b)),
            VLaneOp::AvgRnd => self.zip(shape, a, b, |arm, a, b| arm.average_up(is_signed, a, b)),
            VLaneOp::ShiftSigned8 => shift(self, false),
            VLaneOp::ShiftSigned8Rnd => shift(self, true),
            VLaneOp::AddSat | VLaneOp::SubSat | VLaneOp::Sign => {
                return unsupported(format!("lane operation {op:?}"));
            }
        })
    }

    fn shift_lanes(
        &mut self,
        shape: Shape,
        source: Vector,
        shift: ShiftOp,
        amount: i64,
    ) -> Result<Vector, LiftError> {
        let op = match shift {
            ShiftOp::Lsl => BinOp::Shl,
            ShiftOp::Lsr => BinOp::Lshr,
            ShiftOp::Asr => BinOp::Ashr,
            ShiftOp::Ror | ShiftOp::Rrx => return unsupported("a rotation of lanes"),
        };

        if !(0..i64::from(shape.width)).contains(&amount) {
            return unsupported(format!("a shift of {} bits by {amount}", shape.width));
        }

        let amount = self.build.constant(shape.width, amount as u64);

        Ok(self.map(shape, source, |arm, lane| arm.build.bin(op, lane, amount)))
    }

    fn unary(&mut self, op: VecUnaryOp, shape: Shape, source: Vector) -> Result<Vector, LiftError> {
        let bits = shape.bits();

        Ok(match op {
            VecUnaryOp::Clz | VecUnaryOp::Cls if shape.width == 64 => {
                return unsupported("a count of leading bits in 64-bit lanes");
            }
            VecUnaryOp::Neg => self.map(shape, source, |arm, a| arm.build.un(UnOp::Neg, a)),
            VecUnaryOp::Clz => self.map(shape, source, |arm, a| arm.build.un(UnOp::Clz, a)),
            VecUnaryOp::Abs => self.map(shape, source, Arm::absolute),
            VecUnaryOp::Cls => self.map(shape, source, Arm::leading_sign_bits),
            VecUnaryOp::Not => {
                self.bitwise(bits, source, source, |arm, word, _| arm.build.not(word))
            }
            VecUnaryOp::Rbit => self.bitwise(bits, source, source, |arm, word, _| {
                arm.reverse_bits_of_bytes(word)
            }),
            VecUnaryOp::Cnt => self.bitwise(bits, source, source, |arm, word, _| {
                arm.count_ones_of_bytes(word)
            }),
            VecUnaryOp::Rev16 => self.reverse_lanes(shape, source, 16)?,
            VecUnaryOp::Rev32 => self.reverse_lanes(shape, source, 32)?,
            VecUnaryOp::Rev64 => self.reverse_lanes(shape, source, 64)?,
            _ => return unsupported(format!("vector operation {op:?}")),
        })
    }

    /// Reverse the order of the lanes within each group of `group` bits.
    fn reverse_lanes(
        &mut self,
        shape: Shape,
        source: Vector,
        group: u8,
    ) -> Result<Vector, LiftError> {
        if shape.width >= group {
            return unsupported(format!("lanes of {} bits in {group} bits", shape.width));
        }

        let mut lanes = self.lanes(source, shape);

        for group in lanes.chunks_mut(usize::from(group / shape.width)) {
            group.reverse();
        }

        Ok(self.assemble(&lanes))
    }

    /// One lane from all of them. The rest of the register is cleared.
    fn reduce(
        &mut self,
        op: VecReduceOp,
        shape: Shape,
        source: Vector,
    ) -> Result<Vector, LiftError> {
        let mut lanes = self.lanes(source, shape);

        if matches!(op, VecReduceOp::SAddLong | VecReduceOp::UAddLong) {
            if shape.width > 32 {
                return unsupported("a sum of more than 64 bits");
            }

            for lane in &mut lanes {
                *lane = self.extend(*lane, 2 * shape.width, op == VecReduceOp::SAddLong);
            }
        }

        let mut result = lanes[0];

        for &lane in &lanes[1..] {
            result = match op {
                VecReduceOp::Add | VecReduceOp::SAddLong | VecReduceOp::UAddLong => {
                    self.build.bin(BinOp::Add, result, lane)
                }
                VecReduceOp::SMax => self.larger(BinOp::Slt, result, lane),
                VecReduceOp::UMax => self.larger(BinOp::Ult, result, lane),
                VecReduceOp::SMin => self.smaller(BinOp::Slt, result, lane),
                VecReduceOp::UMin => self.smaller(BinOp::Ult, result, lane),
                _ => return unsupported(format!("reduction {op:?}")),
            };
        }

        Ok(self.assemble(&[result]))
    }

    fn permute(
        &mut self,
        kind: VecPermuteKind,
        shape: Shape,
        a: Vector,
        b: Vector,
    ) -> Result<Vector, LiftError> {
        if shape.count < 2 {
            return unsupported("a permutation of single lanes");
        }

        let (a, b) = (self.lanes(a, shape), self.lanes(b, shape));
        let half = a.len() / 2;
        let interleave = |a: &[Tmp], b: &[Tmp]| -> Vec<Tmp> {
            a.iter().zip(b).flat_map(|(&a, &b)| [a, b]).collect()
        };
        let every_second = |lanes: &[Tmp], first: usize| -> Vec<Tmp> {
            lanes.iter().skip(first).step_by(2).copied().collect()
        };
        let lanes = match kind {
            VecPermuteKind::Zip1 => interleave(&a[..half], &b[..half]),
            VecPermuteKind::Zip2 => interleave(&a[half..], &b[half..]),
            VecPermuteKind::Uzp1 => [every_second(&a, 0), every_second(&b, 0)].concat(),
            VecPermuteKind::Uzp2 => [every_second(&a, 1), every_second(&b, 1)].concat(),
            VecPermuteKind::Trn1 => interleave(&every_second(&a, 0), &every_second(&b, 0)),
            VecPermuteKind::Trn2 => interleave(&every_second(&a, 1), &every_second(&b, 1)),
        };

        Ok(self.assemble(&lanes))
    }

    /// The words of up to four registers that follow each other, where V0
    /// comes after V31.
    fn table(&mut self, first: VReg, count: u8) -> Result<Vec<Tmp>, LiftError> {
        let Some(first) = vector_number(first) else {
            return unsupported(format!("a table in {first:?}"));
        };

        if !(1..=4).contains(&count) {
            return unsupported(format!("a table of {count} registers"));
        }

        Ok((0..count)
            .flat_map(|i| self.vector_register((first + i) % 32))
            .collect())
    }

    fn long_op(&mut self, op: &ArmSimdLongOp) -> Result<Vector, LiftError> {
        let width = integer_bits(op.elem)?;

        if width > 32 {
            return unsupported(format!("lanes of twice {width} bits"));
        }

        let first = self.vector(op.src1)?;

        if let ArmSimdLongKind::PairwiseAdd {
            width: vector,
            accumulate,
        } = op.kind
        {
            let shape = Shape::filling(width, vector_bits(vector)?);
            let old = if accumulate {
                Some(self.vector(op.dst)?)
            } else {
                None
            };

            return Ok(self.add_neighbours(shape, first, op.signed, old));
        }

        let is_upper = match op.part {
            ArmSimdPart::LowerHalf => false,
            ArmSimdPart::UpperHalf => true,
            ArmSimdPart::Scalar => return unsupported("a long operation on a scalar"),
        };
        let wide = Shape::filling(2 * width, 128);
        let old = self.vector(op.dst)?;

        if let ArmSimdLongKind::ShiftLeft { amount } = op.kind {
            let mut lanes = self.widened(first, width, is_upper, op.signed);
            let amount = self.build.constant(2 * width, u64::from(amount));

            for lane in &mut lanes {
                *lane = self.build.bin(BinOp::Shl, *lane, amount);
            }

            return Ok(self.assemble(&lanes));
        }

        let Some(second) = op.src2 else {
            return unsupported("a long operation with one operand");
        };
        let second = self.vector(second)?;
        let has_wide_operand = matches!(
            op.kind,
            ArmSimdLongKind::AddWide | ArmSimdLongKind::SubtractWide
        );
        let first = if has_wide_operand {
            self.lanes(first, wide)
        } else {
            self.widened(first, width, is_upper, op.signed)
        };
        let second = self.widened(second, width, is_upper, op.signed);
        let kind = match op.kind {
            ArmSimdLongKind::Add | ArmSimdLongKind::AddWide => Long::Add,
            ArmSimdLongKind::Subtract | ArmSimdLongKind::SubtractWide => Long::Subtract,
            ArmSimdLongKind::AbsoluteDifference => Long::Distance,
            ArmSimdLongKind::AbsoluteDifferenceAccumulate => Long::DistanceAccumulate,
            ArmSimdLongKind::Multiply => Long::Multiply,
            ArmSimdLongKind::MultiplyAccumulate => Long::MultiplyAccumulate,
            ArmSimdLongKind::MultiplySubtract => Long::MultiplySubtract,
            _ => return unsupported("an operation that saturates"),
        };

        Ok(self.long(kind, &first, &second, old))
    }

    /// `first` and `second` are extended already, so that each of their lanes
    /// is below its sign bit or a sign extension, and a signed comparison is
    /// right for both.
    pub(super) fn long(
        &mut self,
        kind: Long,
        first: &[Tmp],
        second: &[Tmp],
        old: Vector,
    ) -> Vector {
        let shape = Shape::filling(self.build.width(first[0]), 128);
        let old = self.lanes(old, shape);
        let mut lanes = Vec::new();

        for ((&a, &b), &old) in first.iter().zip(second).zip(&old) {
            let value = match kind {
                Long::Add => self.build.bin(BinOp::Add, a, b),
                Long::Subtract => self.build.bin(BinOp::Sub, a, b),
                Long::Distance | Long::DistanceAccumulate => self.distance(BinOp::Slt, a, b),
                Long::Multiply | Long::MultiplyAccumulate | Long::MultiplySubtract => {
                    self.build.bin(BinOp::Mul, a, b)
                }
            };
            let value = match kind {
                Long::DistanceAccumulate | Long::MultiplyAccumulate => {
                    self.build.bin(BinOp::Add, old, value)
                }
                Long::MultiplySubtract => self.build.bin(BinOp::Sub, old, value),
                _ => value,
            };
            lanes.push(value);
        }

        self.assemble(&lanes)
    }

    /// Lanes of twice the width that hold the sums of neighbours, added to the
    /// lanes of `old` if it is given.
    fn add_neighbours(
        &mut self,
        shape: Shape,
        source: Vector,
        is_signed: bool,
        old: Option<Vector>,
    ) -> Vector {
        let wide = Shape::new(2 * shape.width, shape.count / 2);
        let lanes = self.lanes(source, shape);
        let mut sums = Vec::new();

        for pair in lanes.chunks(2) {
            let first = self.extend(pair[0], wide.width, is_signed);
            let second = self.extend(pair[1], wide.width, is_signed);
            sums.push(self.build.bin(BinOp::Add, first, second));
        }

        let sums = self.assemble(&sums);

        match old {
            Some(old) => self.zip(wide, old, sums, |arm, a, b| arm.build.bin(BinOp::Add, a, b)),
            None => sums,
        }
    }

    fn narrow_op(&mut self, op: &ArmSimdNarrowOp) -> Result<Vector, LiftError> {
        let width = integer_bits(op.elem)?;

        if width > 32 {
            return unsupported(format!("lanes of twice {width} bits"));
        }

        let wide = Shape::filling(2 * width, 128);
        let source = self.vector(op.src1)?;
        // A lane is taken from bit `lsb` up after `bias` was added to it.
        let (source, lsb, is_rounding) = match op.kind {
            ArmSimdNarrowKind::Extract {
                mode: ArmSimdNarrowMode::Truncate,
            } => (source, 0, false),
            ArmSimdNarrowKind::ShiftRight {
                amount,
                rounding,
                mode: ArmSimdNarrowMode::Truncate,
            } if (1..=width).contains(&amount) => (source, amount, rounding),
            ArmSimdNarrowKind::HighArithmetic { subtract, rounding } => {
                let Some(second) = op.src2 else {
                    return unsupported("a sum with one operand");
                };
                let second = self.vector(second)?;
                let op = if subtract { BinOp::Sub } else { BinOp::Add };
                let sum = self.zip(wide, source, second, |arm, a, b| arm.build.bin(op, a, b));

                (sum, width, rounding)
            }
            _ => return unsupported("an operation that saturates"),
        };
        let bias = match lsb {
            0 => 0,
            _ if is_rounding => 1 << (lsb - 1),
            _ => 0,
        };
        let bias = self.build.constant(wide.width, bias);
        let mut lanes = self.lanes(source, wide);

        for lane in &mut lanes {
            let sum = self.build.bin(BinOp::Add, *lane, bias);
            *lane = self.build.extract(sum, lsb, width);
        }

        let [narrow, zero] = self.assemble(&lanes);

        match op.part {
            ArmSimdPart::LowerHalf => Ok([narrow, zero]),
            ArmSimdPart::UpperHalf => {
                let [old, _] = self.vector(op.dst)?;

                Ok([old, narrow])
            }
            ArmSimdPart::Scalar => unsupported("a narrowing operation on a scalar"),
        }
    }
}
