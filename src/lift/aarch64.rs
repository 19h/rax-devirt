//! AArch64 instructions as [`Micro`].
//!
//! RAX's lifter decodes most of them. As for x86, everything that SMIR leaves
//! to its reader is settled here: that a subtraction sets the carry flag if it
//! does not borrow, that a write of 32 bits clears the upper half of a
//! register, how an address has to be aligned, and which indirect branch is a
//! return. The encodings that RAX does not lift but programs need are decoded
//! in [`direct`], [`exclusive`], [`signing`], [`system`] and [`transfer`]. Those
//! of floating point are in [`float`], those of cryptography in [`cipher`], and
//! those that saturate in [`saturate`]. Arithmetic on lanes is in [`simd`].
//!
//! Vector length arithmetic and the supported SVE operations are in [`sve`].

mod cipher;
mod direct;
mod exception;
mod exclusive;
mod float;
mod mte;
mod saturate;
mod signing;
mod simd;
mod sme;
mod sve;
mod system;
#[cfg(test)]
mod tests;
mod transfer;

use super::{
    Build, FlagNow, LiftError, bits, is_plain, operation_name, size, unsupported, updates,
};
use crate::environment::Environment;
use crate::machine::MAX_TMPS;
use crate::mem::Isa;
use crate::micro::{Fault, Flag, Flow, Micro, Reg, Tmp, Transfer, Uop};
use crate::word::{BinOp, FlagRule, TerOp, UnOp, mask};
use rax::smir::{
    Aarch64Lifter, Address, ArchReg, ArmReg, AtomicOp, CallTarget, Condition, ControlFlow,
    ExtendOp, FlagSet, FlagUpdate, LiftContext, MemWidth, OpKind, OpWidth, ShiftOp, SignExtend,
    SmirLifter, SmirOp, SourceArch, SrcOperand, VReg,
};
use simd::Vector;

/// Bytes of every instruction.
const LENGTH: u8 = 4;

/// Translate the instruction at `pc` for a program with this environment.
pub(super) fn translate(
    environment: &Environment,
    pc: u64,
    code: &[u8],
) -> Result<Micro, LiftError> {
    let Some(word) = code.first_chunk::<4>() else {
        return Err(LiftError::NoCode);
    };

    if !pc.is_multiple_of(u64::from(LENGTH)) {
        return unsupported("an instruction at a misaligned address");
    }

    let mut arm = Arm {
        build: Build {
            isa: Isa::Aarch64,
            pc,
            next: pc.wrapping_add(u64::from(LENGTH)),
            ..Build::default()
        },
        environment,
        word: u32::from_le_bytes(*word),
        vectors: Vec::new(),
    };
    let (flow, is_call) = arm.instruction(word)?;
    if environment.wide_vectors && arm.word >> 25 & 15 != 2 {
        // A non-SVE write to V must clear the upper part of Z, even
        // when the lower bits do not change. Only the fixed-width
        // profile can currently execute these writes in the reference.
        let vectors = Reg::v(0, 0).0 as usize..=Reg::v(31, 1).0 as usize;
        if arm.build.lanes.written[vectors].contains(&true) {
            return unsupported("a fixed-width SIMD write at VL=256");
        }
    }

    if environment.checked_tags {
        arm.finish_tag_checks()?;
    }

    let mut bytes = [0; 15];
    bytes[..word.len()].copy_from_slice(word);
    let mut micro = arm.build.finish(bytes, LENGTH, flow, is_call);
    if environment.checked_tags {
        // Validate both halves of a pair before the first store.
        micro.ops.sort_by_key(Uop::writes);
    }

    if usize::from(micro.tmps) > MAX_TMPS {
        return unsupported(format!("an instruction with {} parts", micro.tmps));
    }

    micro.check()?;

    Ok(micro)
}

/// A translation under construction.
struct Arm<'a> {
    build: Build,
    environment: &'a Environment,
    word: u32,
    /// SMIR's temporaries that hold a vector, by number.
    vectors: Vec<(u32, Vector)>,
}

/// An addition or a subtraction, which is an addition of the complement.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sum {
    Add,
    Subtract,
    AddCarry,
    SubtractCarry,
}

/// The product of a multiply-accumulate instruction is added or subtracted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Accumulate {
    Add,
    Subtract,
}

/// Reading and writing what an instruction names.
impl Arm<'_> {
    /// Bits `lo .. lo + count` of the instruction.
    fn field(&self, lo: u32, count: u32) -> u32 {
        self.word >> lo & ((1 << count) - 1)
    }

    /// The register that the lowest bits of the instruction name.
    fn destination(&self) -> u8 {
        self.field(0, 5) as u8
    }

    /// The first source register.
    fn first_source(&self) -> u8 {
        self.field(5, 5) as u8
    }

    /// General register `n`, where 31 is the zero register.
    fn general(&mut self, n: u8) -> Tmp {
        if n == 31 {
            return self.build.constant(64, 0);
        }

        self.build.lane(Reg::x(n))
    }

    /// Replace general register `n`. A narrow value clears the upper half, and
    /// a write to the zero register has no effect.
    fn set_general(&mut self, n: u8, value: Tmp) {
        if n != 31 {
            let value = self.build.zext(value, 64);
            self.build.set_lane(Reg::x(n), value);
        }
    }

    /// The register that an address starts from, where 31 is the stack pointer.
    fn base(n: u8) -> Reg {
        if n == 31 { Reg::SP } else { Reg::x(n) }
    }

    /// The SMIR temporary behind `v`, at the width it was written with.
    fn virtual_word(&self, v: VReg) -> Option<Tmp> {
        let VReg::Virtual(id) = v else {
            return None;
        };
        let (_, word) = self.build.virtuals.iter().find(|entry| entry.0 == id.0)?;

        Some(*word)
    }

    /// The low `w` bits of a register, a SMIR temporary or an immediate.
    fn read(&mut self, v: VReg, w: u8) -> Result<Tmp, LiftError> {
        match v {
            VReg::Arch(ArchReg::Arm(ArmReg::Nzcv)) => {
                let image = self.nzcv();

                Ok(self.build.resize(image, w))
            }
            VReg::Arch(ArchReg::Arm(reg)) => {
                let lane = self.build.lane(register(reg)?);

                Ok(self.build.extract(lane, 0, w))
            }
            _ => self.build.read(v, w),
        }
    }

    /// Every write of a register replaces it. What `value` lacks is 0.
    fn write(&mut self, dst: VReg, value: Tmp) -> Result<(), LiftError> {
        match dst {
            VReg::Arch(ArchReg::Arm(ArmReg::Nzcv)) => self.set_nzcv(value),
            VReg::Arch(ArchReg::Arm(reg)) => {
                let reg = register(reg)?;
                let value = self.build.zext(value, 64);
                self.build.set_lane(reg, value);
            }
            _ => return self.build.write(dst, value),
        }

        Ok(())
    }

    fn source(&mut self, src: &SrcOperand, w: u8) -> Result<Tmp, LiftError> {
        match *src {
            SrcOperand::Reg(v) => self.read(v, w),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                Ok(self.build.constant(w, value as u64 & mask(w)))
            }
            SrcOperand::Shifted { reg, shift, amount } => {
                let value = self.read(reg, w)?;
                let amount = self.build.constant(w, u64::from(amount));

                self.shifted(shift, value, amount)
            }
            SrcOperand::Extended { reg, extend, shift } => {
                let value = self.extended(reg, extend, w)?;
                let shift = self.build.constant(w, u64::from(shift));

                Ok(self.build.bin(BinOp::Shl, value, shift))
            }
        }
    }

    /// `value` shifted by `amount`, which is below the width.
    fn shifted(&mut self, shift: ShiftOp, value: Tmp, amount: Tmp) -> Result<Tmp, LiftError> {
        let w = self.build.width(value);
        let op = match shift {
            ShiftOp::Lsl => BinOp::Shl,
            ShiftOp::Lsr => BinOp::Lshr,
            ShiftOp::Asr => BinOp::Ashr,
            ShiftOp::Ror => {
                // A shift by the full width gives 0, so an amount of 0 works.
                let whole = self.build.constant(w, u64::from(w));
                let rest = self.build.bin(BinOp::Sub, whole, amount);
                let low = self.build.bin(BinOp::Lshr, value, amount);
                let high = self.build.bin(BinOp::Shl, value, rest);

                return Ok(self.build.bin(BinOp::Or, low, high));
            }
            ShiftOp::Rrx => return unsupported("a rotation through the carry flag"),
        };

        Ok(self.build.bin(op, value, amount))
    }

    fn extended(&mut self, reg: VReg, extend: ExtendOp, w: u8) -> Result<Tmp, LiftError> {
        let (from, is_signed) = match extend {
            ExtendOp::Uxtb => (8, false),
            ExtendOp::Uxth => (16, false),
            ExtendOp::Uxtw => (32, false),
            ExtendOp::Uxtx => (64, false),
            ExtendOp::Sxtb => (8, true),
            ExtendOp::Sxth => (16, true),
            ExtendOp::Sxtw => (32, true),
            ExtendOp::Sxtx => (64, true),
        };
        let part = self.read(reg, w.min(from))?;

        Ok(if is_signed {
            self.build.sext(part, w)
        } else {
            self.build.zext(part, w)
        })
    }

    fn operands(
        &mut self,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
    ) -> Result<[Tmp; 2], LiftError> {
        let w = bits(width)?;

        Ok([self.read(src1, w)?, self.source(src2, w)?])
    }

    /// Whether a register or temporary is not 0, as one bit.
    fn is_set(&mut self, v: VReg) -> Result<Tmp, LiftError> {
        if let Some(word) = self.virtual_word(v)
            && self.build.width(word) == 1
        {
            return Ok(word);
        }

        let word = self.read(v, 64)?;
        let zero = self.build.eq_const(word, 0);

        Ok(self.build.not(zero))
    }
}

fn register(reg: ArmReg) -> Result<Reg, LiftError> {
    match reg {
        ArmReg::X(n) if n < 31 => Ok(Reg::x(n)),
        ArmReg::Sp => Ok(Reg::SP),
        ArmReg::Fpcr => Ok(Reg::FPCR),
        ArmReg::Fpsr => Ok(Reg::FPSR),
        _ => unsupported(format!("register {reg:?}")),
    }
}

/// Condition flags.
impl Arm<'_> {
    /// A flag as it is now. The instruction may have changed it already.
    fn flag(&mut self, flag: Flag) -> Tmp {
        let build = &mut self.build;
        let FlagNow::New { rule, a, b, c, .. } = build.flags[flag as usize] else {
            return build.pure(1, |dst| Uop::GetFlag { dst, flag });
        };

        match rule {
            FlagRule::Bit => a,
            FlagRule::Zero => build.eq_const(a, 0),
            FlagRule::Sign => build.top(a),
            FlagRule::AddCarry => {
                let sum = build.bin(BinOp::Add, a, b);
                let carry = build.bin(BinOp::Ult, sum, a);

                if build.const_of(c) == Some(0) {
                    return carry;
                }

                let full = build.eq_const(sum, mask(build.width(sum)));
                let second = build.bin(BinOp::And, full, c);

                build.bin(BinOp::Or, carry, second)
            }
            FlagRule::AddOverflow => {
                // The operands have the same sign and the sum has the other.
                let differ = build.bin(BinOp::Xor, a, b);
                let same = build.not(differ);
                let changed = build.bin(BinOp::Xor, a, c);
                let both = build.bin(BinOp::And, same, changed);

                build.top(both)
            }
            FlagRule::SubOverflow => {
                let sign = build.top(c);
                let less = build.bin(BinOp::Slt, a, b);

                build.bin(BinOp::Xor, sign, less)
            }
            FlagRule::Parity | FlagRule::SubBorrow | FlagRule::HalfCarry => {
                unreachable!("no flag of AArch64 follows {rule:?}")
            }
        }
    }

    /// The flags at their places in PSTATE, 32 bits wide.
    fn nzcv(&mut self) -> Tmp {
        let mut image = self.build.constant(28, 0);

        for flag in [Flag::V, Flag::C, Flag::Z, Flag::N] {
            let bit = self.flag(flag);
            image = self.build.concat(bit, image);
        }

        image
    }

    fn set_nzcv(&mut self, image: Tmp) {
        for flag in Flag::AARCH64 {
            let bit = self.bit(image, flag.bit());
            self.build.set_flag(flag, FlagRule::Bit, bit);
        }
    }

    /// One bit of a word. A choice between two words becomes a choice between
    /// two bits, so that a conditional compare gives flags of a simple form.
    fn bit(&mut self, word: Tmp, at: u8) -> Tmp {
        let Uop::Ter {
            op: TerOp::Ite,
            a: condition,
            b: yes,
            c: no,
            ..
        } = self.build.def(word)
        else {
            return self.build.extract(word, at, 1);
        };
        let yes = self.bit(yes, at);
        let no = self.bit(no, at);

        self.build.ter(TerOp::Ite, condition, yes, no)
    }

    fn condition(&mut self, condition: Condition) -> Result<Tmp, LiftError> {
        use Condition::*;

        let value = match condition {
            Always => self.build.constant(1, 1),
            Eq | Ne => self.flag(Flag::Z),
            Uge | Ult => self.flag(Flag::C),
            Ule | Ugt => {
                let (carry, zero) = (self.flag(Flag::C), self.flag(Flag::Z));
                let borrow = self.build.not(carry);

                self.build.bin(BinOp::Or, borrow, zero)
            }
            Slt | Sge => self.signed_less(),
            Sle | Sgt => {
                let (less, zero) = (self.signed_less(), self.flag(Flag::Z));

                self.build.bin(BinOp::Or, less, zero)
            }
            Negative | Positive => self.flag(Flag::N),
            Overflow | NoOverflow => self.flag(Flag::V),
            _ => return unsupported(format!("condition {condition:?}")),
        };
        let is_opposite = matches!(
            condition,
            Ne | Ult | Ugt | Sge | Sgt | Positive | NoOverflow
        );

        Ok(if is_opposite {
            self.build.not(value)
        } else {
            value
        })
    }

    fn signed_less(&mut self) -> Tmp {
        let (negative, overflow) = (self.flag(Flag::N), self.flag(Flag::V));

        self.build.bin(BinOp::Xor, negative, overflow)
    }

    fn set_result_flags(&mut self, result: Tmp) {
        self.build.set_flag(Flag::N, FlagRule::Sign, result);
        self.build.set_flag(Flag::Z, FlagRule::Zero, result);
    }
}

/// The instruction as a whole.
impl Arm<'_> {
    fn instruction(&mut self, code: &[u8]) -> Result<(Flow, bool), LiftError> {
        if self.environment.exception_vectors
            && let Some(flow) = self.privileged()
        {
            return Ok((flow, false));
        }

        if let Some(flow) = self.signing()? {
            return Ok(flow);
        }

        let is_done = self.sme()?
            || self.sve()?
            || self.tag_arithmetic()
            || self.tag_memory()?
            || self.float()?
            || self.cryptographic()?
            || self.saturating()?
            || self.direct()?
            || self.ordered_transfer()?
            || self.vector_transfer()?
            || self.system()?
            || self.exclusive()?;

        if is_done {
            return Ok((Flow::Next, false));
        }

        self.check_allocated()?;

        let mut context = LiftContext::new(SourceArch::Aarch64);
        let lifted = Aarch64Lifter::strict()
            .lift_insn(self.build.pc, code, &mut context)
            .map_err(|e| LiftError::Rax(e.to_string()))?;

        if lifted.bytes_consumed != code.len() {
            let message = format!("{} bytes consumed", lifted.bytes_consumed);

            return Err(LiftError::Rax(message));
        }

        if lifted.ops.is_empty() && is_plain(&lifted.control_flow) {
            return unsupported("RAX lifts it to nothing");
        }

        let is_hint = lifted.ops.iter().all(|op| matches!(op.kind, OpKind::Nop));

        // A prefetch never faults.
        if self.is_transfer() && !is_hint {
            self.require_aligned_stack();
        }

        for op in &lifted.ops {
            self.op(op)?;
        }

        self.flow(&lifted.control_flow)
    }

    /// Refuse words that RAX lifts although a processor need not execute them
    /// that way.
    fn check_allocated(&self) -> Result<(), LiftError> {
        // RAX takes the instructions on tagged addresses for ADD and SUB.
        if self.word & 0x1f80_0000 == 0x1180_0000 {
            return unsupported("an addition to a tagged address");
        }

        // DSB, DMB and ISB are the only ones without a register that are left
        // here. The others are decoded before.
        let is_barrier = self.word & 0xffff_f01f == 0xd503_301f;
        let is_known_barrier = is_barrier && matches!(self.field(5, 3), 4..=6);

        if self.word & 0xfff8_0000 == 0xd500_0000 && !is_known_barrier {
            return unsupported("a barrier or change of the processor state");
        }

        let is_pair = self.word & 0x3e00_0000 == 0x2800_0000;
        let is_single = self.word & 0x3f20_0000 == 0x3800_0000;

        if is_pair && self.field(30, 2) == 0b11 {
            return unsupported("an unprivileged load or store of a pair");
        }

        let base = self.field(5, 5);
        let is_moved = self.field(0, 5) == base || is_pair && self.field(10, 5) == base;
        let changes_base = is_pair && self.field(23, 1) == 1 || is_single && self.field(10, 1) == 1;

        // The architecture leaves the outcome open, and some processors do not
        // have the instruction.
        if changes_base && is_moved && base != 31 {
            return unsupported("a load or store that changes its base and moves it as well");
        }

        Ok(())
    }

    /// True for a load or store whose address starts from a register.
    fn is_transfer(&self) -> bool {
        let is_literal = self.word & 0x3b00_0000 == 0x1800_0000;

        self.word >> 25 & 0b0101 == 0b0100 && !is_literal
    }

    /// The stack pointer has to be aligned if an address starts from it.
    fn require_aligned_stack(&mut self) {
        if self.field(5, 5) != 31 {
            return;
        }

        let stack = self.build.lane(Reg::SP);
        self.require_multiple(stack, 16, Fault::StackAlignment);
    }

    /// The instruction faults unless `bytes`, a power of two, divides `value`.
    fn require_multiple(&mut self, value: Tmp, bytes: u8, fault: Fault) {
        if bytes == 1 {
            return;
        }

        let low = self.build.extract(value, 0, bytes.trailing_zeros() as u8);
        let is_multiple = self.build.eq_const(low, 0);

        if self.build.const_of(is_multiple) != Some(1) {
            self.build.require(is_multiple, fault);
        }
    }

    fn flow(&mut self, flow: &ControlFlow) -> Result<(Flow, bool), LiftError> {
        let next = self.build.next;

        match flow {
            ControlFlow::Fallthrough | ControlFlow::NextInsn => Ok((Flow::Next, false)),
            ControlFlow::Branch { target }
            | ControlFlow::DirectBranch(target)
            | ControlFlow::CondBranch {
                cond: Condition::Always,
                target,
                ..
            } => Ok((Flow::Jump { target: *target }, false)),
            ControlFlow::CondBranch {
                cond,
                target,
                fallthrough,
            } if *fallthrough == next => {
                let cond = self.condition(*cond)?;
                let flow = Flow::Branch {
                    cond,
                    taken: *target,
                };

                Ok((flow, false))
            }
            ControlFlow::CondBranchReg {
                cond,
                taken,
                not_taken,
            } => {
                let is_set = self.is_set(*cond)?;
                let (cond, taken) = if *not_taken == next {
                    (is_set, *taken)
                } else if *taken == next {
                    (self.build.not(is_set), *not_taken)
                } else {
                    return unsupported("a branch that does not fall through");
                };

                Ok((Flow::Branch { cond, taken }, false))
            }
            ControlFlow::IndirectBranch { target } => {
                // RAX does not tell a return from a jump.
                let is_return = self.word & 0xffff_fc1f == 0xd65f_0000;
                let kind = if is_return {
                    Transfer::Return
                } else {
                    Transfer::Jump
                };

                Ok((self.indirect(*target, kind)?, false))
            }
            ControlFlow::Call {
                target: CallTarget::GuestAddr(target),
            } => Ok((Flow::Jump { target: *target }, true)),
            ControlFlow::Call {
                target: CallTarget::Indirect(target),
            } => Ok((self.indirect(*target, Transfer::Call)?, true)),
            other => unsupported(format!("control flow {}", operation_name(other))),
        }
    }

    fn indirect(&mut self, target: VReg, kind: Transfer) -> Result<Flow, LiftError> {
        let target = self.read(target, 64)?;

        Ok(Flow::Indirect { target, kind })
    }
}

/// The operations of SMIR on general registers and memory.
impl Arm<'_> {
    fn op(&mut self, op: &SmirOp) -> Result<(), LiftError> {
        use OpKind as K;

        match &op.kind {
            // One thread sees its own accesses in order.
            K::Nop | K::SpinHint | K::Fence { .. } => Ok(()),

            K::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.sum(Sum::Add, Some(*dst), operands, *flags)
            }
            K::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.sum(Sum::Subtract, Some(*dst), operands, *flags)
            }
            K::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.sum(Sum::AddCarry, Some(*dst), operands, *flags)
            }
            K::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.sum(Sum::SubtractCarry, Some(*dst), operands, *flags)
            }
            K::Cmp { src1, src2, width } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.sum(Sum::Subtract, None, operands, FlagUpdate::All)
            }
            K::Cmn { src1, src2, width } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.sum(Sum::Add, None, operands, FlagUpdate::All)
            }
            K::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                let operands = self.operands(VReg::Imm(0), &SrcOperand::Reg(*src), *width)?;
                self.sum(Sum::Subtract, Some(*dst), operands, *flags)
            }

            K::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.logic(BinOp::And, Some(*dst), operands, *flags)
            }
            K::AndNot {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let [a, b] = self.operands(*src1, src2, *width)?;
                let kept = self.build.not(b);
                self.logic(BinOp::And, Some(*dst), [a, kept], *flags)
            }
            K::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.logic(BinOp::Or, Some(*dst), operands, *flags)
            }
            K::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.logic(BinOp::Xor, Some(*dst), operands, *flags)
            }
            K::Test { src1, src2, width } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.logic(BinOp::And, None, operands, FlagUpdate::All)
            }
            K::Not { dst, src, width } => {
                let value = self.read(*src, bits(*width)?)?;
                let result = self.build.not(value);
                self.write(*dst, result)
            }

            K::Shl {
                dst,
                src,
                amount,
                width,
                flags: FlagUpdate::None,
            } => {
                let operands = self.operands(*src, amount, *width)?;
                self.shift(ShiftOp::Lsl, *dst, operands)
            }
            K::Shr {
                dst,
                src,
                amount,
                width,
                flags: FlagUpdate::None,
            } => {
                let operands = self.operands(*src, amount, *width)?;
                self.shift(ShiftOp::Lsr, *dst, operands)
            }
            K::Sar {
                dst,
                src,
                amount,
                width,
                flags: FlagUpdate::None,
            } => {
                let operands = self.operands(*src, amount, *width)?;
                self.shift(ShiftOp::Asr, *dst, operands)
            }
            K::Ror {
                dst,
                src,
                amount,
                width,
                flags: FlagUpdate::None,
            } => {
                let operands = self.operands(*src, amount, *width)?;
                self.shift(ShiftOp::Ror, *dst, operands)
            }

            K::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags: FlagUpdate::None,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.multiply(BinOp::MulHiU, *dst_lo, *dst_hi, operands)
            }
            K::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags: FlagUpdate::None,
            } => {
                let operands = self.operands(*src1, src2, *width)?;
                self.multiply(BinOp::MulHiS, *dst_lo, *dst_hi, operands)
            }
            K::MulAdd {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                let operands = self.operands(*src1, &SrcOperand::Reg(*src2), *width)?;
                self.multiply_accumulate(Accumulate::Add, *dst, *acc, operands)
            }
            K::MulSub {
                dst,
                acc,
                src1,
                src2,
                width,
            } => {
                let operands = self.operands(*src1, &SrcOperand::Reg(*src2), *width)?;
                self.multiply_accumulate(Accumulate::Subtract, *dst, *acc, operands)
            }
            K::DivU {
                quot,
                rem: None,
                src1,
                src2,
                width,
                flags: FlagUpdate::None,
            } => {
                let [dividend, divisor] = self.operands(*src1, src2, *width)?;
                let high = self.build.constant(bits(*width)?, 0);
                let quotient = self.build.ter(TerOp::DivQU, high, dividend, divisor);
                self.write(*quot, quotient)
            }
            K::DivS {
                quot,
                rem: None,
                src1,
                src2,
                width,
                flags: FlagUpdate::None,
            } => {
                let [dividend, divisor] = self.operands(*src1, src2, *width)?;
                let sign = self.build.top(dividend);
                let high = self.build.sext(sign, bits(*width)?);
                let quotient = self.build.ter(TerOp::DivQS, high, dividend, divisor);
                self.write(*quot, quotient)
            }

            K::Clz { dst, src, width } => {
                let value = self.read(*src, bits(*width)?)?;
                let result = self.build.un(UnOp::Clz, value);
                self.write(*dst, result)
            }
            K::Rbit { dst, src, width } => {
                let value = self.read(*src, bits(*width)?)?;
                let turned = self.reverse_bits_of_bytes(value);
                let result = self.build.swap_bytes(turned);
                self.write(*dst, result)
            }
            K::Bswap { dst, src, width } => {
                let value = self.read(*src, bits(*width)?)?;
                let result = self.build.swap_bytes(value);
                self.write(*dst, result)
            }
            K::Bfx {
                dst,
                src,
                lsb,
                width_bits,
                sign_extend,
                op_width,
            } => {
                let w = bits(*op_width)?;
                check_field(*lsb, *width_bits, w)?;
                let whole = self.read(*src, w)?;
                let part = self.build.extract(whole, *lsb, *width_bits);
                let result = if *sign_extend {
                    self.build.sext(part, w)
                } else {
                    self.build.zext(part, w)
                };
                self.write(*dst, result)
            }
            K::Bfi {
                dst,
                dst_in,
                src,
                lsb,
                width_bits,
                op_width,
            } => {
                let w = bits(*op_width)?;
                check_field(*lsb, *width_bits, w)?;
                let whole = self.read(*dst_in, w)?;
                let part = self.read(*src, *width_bits)?;
                let result = self.insert(whole, part, *lsb);
                self.write(*dst, result)
            }

            K::Mov { dst, src, width } => {
                let value = self.source(src, bits(*width)?)?;
                self.write(*dst, value)
            }
            K::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let part = self.read(*src, bits(*from_width)?)?;
                let result = self.build.resize(part, bits(*to_width)?);
                self.write(*dst, result)
            }
            K::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let (from, to) = (bits(*from_width)?, bits(*to_width)?);

                if from > to {
                    return unsupported("a sign extension that narrows");
                }

                let part = self.read(*src, from)?;
                let result = self.build.sext(part, to);
                self.write(*dst, result)
            }
            K::TestCondition { dst, cond } => {
                let value = self.condition(*cond)?;
                self.write(*dst, value)
            }
            K::Select {
                dst,
                cond,
                src_true,
                src_false,
                width,
            } => {
                let w = bits(*width)?;
                let cond = self.is_set(*cond)?;
                let yes = self.read(*src_true, w)?;
                let no = self.read(*src_false, w)?;
                let result = self.build.ter(TerOp::Ite, cond, yes, no);
                self.write(*dst, result)
            }
            K::CMove {
                dst: dst @ VReg::Virtual(_),
                src,
                cond,
                width,
            } => {
                let w = bits(*width)?;
                let cond = self.condition(*cond)?;
                let yes = self.read(*src, w)?;
                let no = self.read(*dst, w)?;
                let result = self.build.ter(TerOp::Ite, cond, yes, no);
                self.write(*dst, result)
            }

            K::Load {
                dst,
                addr,
                width,
                sign,
            } => {
                let addr = self.address(addr)?;
                let loaded = self.load(addr, size(*width)?);
                let value = if *sign == SignExtend::Sign {
                    self.build.sext(loaded, 64)
                } else {
                    loaded
                };
                self.write(*dst, value)
            }
            K::Store { src, addr, width } => {
                let value = self.read(*src, 8 * size(*width)?)?;
                let addr = self.address(addr)?;
                self.store(addr, value);

                Ok(())
            }
            K::LoadPair {
                dst1,
                dst2,
                addr,
                width,
            } => self.load_pair([*dst1, *dst2], addr, *width),
            K::StorePair {
                src1,
                src2,
                addr,
                width,
            } => self.store_pair([*src1, *src2], addr, *width),

            K::AtomicLoad {
                dst, addr, width, ..
            } => {
                let addr = self.atomic_address(addr, *width)?;
                let value = self.load(addr, size(*width)?);
                self.write(*dst, value)
            }
            K::AtomicStore {
                src, addr, width, ..
            } => {
                let addr = self.atomic_address(addr, *width)?;
                let value = self.read(*src, 8 * size(*width)?)?;
                self.store(addr, value);

                Ok(())
            }
            K::AtomicRmw {
                dst,
                addr,
                src,
                op,
                width,
                ..
            } => {
                let addr = self.atomic_address(addr, *width)?;
                let operand = self.read(*src, 8 * size(*width)?)?;
                let old = self.load(addr, size(*width)?);
                let new = self.atomic_result(*op, old, operand)?;
                self.store(addr, new);
                self.write(*dst, old)
            }
            K::Cas {
                dst,
                success,
                addr,
                expected,
                new_val,
                width,
                ..
            } => {
                let addr = self.atomic_address(addr, *width)?;
                let w = 8 * size(*width)?;
                let expected = self.read(*expected, w)?;
                let new = self.read(*new_val, w)?;
                let old = self.load(addr, size(*width)?);
                let is_equal = self.build.bin(BinOp::Eq, old, expected);

                // The executor writes the old value back if they differ, which
                // the architecture allows.
                let stored = self.build.ter(TerOp::Ite, is_equal, new, old);
                self.store(addr, stored);
                self.write(*dst, old)?;
                self.write(*success, is_equal)
            }

            other => self.vector_op(other),
        }
    }

    /// Without `dst` only the flags are set.
    fn sum(
        &mut self,
        kind: Sum,
        dst: Option<VReg>,
        [a, b]: [Tmp; 2],
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let sets_flags = updates(flags, Some(FlagSet::NZCV))?;
        let w = self.build.width(a);
        let result = match kind {
            Sum::Subtract => {
                let result = self.build.bin(BinOp::Sub, a, b);

                if sets_flags {
                    let borrow = self.build.bin(BinOp::Ult, a, b);
                    let carry = self.build.not(borrow);
                    self.set_result_flags(result);
                    self.build.set_flag(Flag::C, FlagRule::Bit, carry);
                    self.build
                        .set_flag3(Flag::V, FlagRule::SubOverflow, a, b, result);
                }

                result
            }
            Sum::Add | Sum::AddCarry | Sum::SubtractCarry => {
                // a - b - 1 + C is a + !b + C.
                let addend = if kind == Sum::SubtractCarry {
                    self.build.not(b)
                } else {
                    b
                };
                let carry_in = if kind == Sum::Add {
                    self.build.constant(1, 0)
                } else {
                    self.flag(Flag::C)
                };
                let sum = self.build.bin(BinOp::Add, a, addend);
                let carry_word = self.build.zext(carry_in, w);
                let result = self.build.bin(BinOp::Add, sum, carry_word);

                if sets_flags {
                    self.set_result_flags(result);
                    self.build
                        .set_flag3(Flag::C, FlagRule::AddCarry, a, addend, carry_in);
                    self.build
                        .set_flag3(Flag::V, FlagRule::AddOverflow, a, addend, result);
                }

                result
            }
        };

        match dst {
            Some(dst) => self.write(dst, result),
            None => Ok(()),
        }
    }

    /// Without `dst` only the flags are set.
    fn logic(
        &mut self,
        op: BinOp,
        dst: Option<VReg>,
        [a, b]: [Tmp; 2],
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let result = self.build.bin(op, a, b);

        if updates(flags, Some(FlagSet::NZCV))? {
            self.set_result_flags(result);
            self.build.set_flag_const(Flag::C, false);
            self.build.set_flag_const(Flag::V, false);
        }

        match dst {
            Some(dst) => self.write(dst, result),
            None => Ok(()),
        }
    }

    /// Only the low bits of the amount count, as many as the width needs.
    fn shift(
        &mut self,
        kind: ShiftOp,
        dst: VReg,
        [value, amount]: [Tmp; 2],
    ) -> Result<(), LiftError> {
        let w = self.build.width(value);
        let used = self.build.constant(w, u64::from(w) - 1);
        let amount = self.build.bin(BinOp::And, amount, used);
        let result = self.shifted(kind, value, amount)?;

        self.write(dst, result)
    }

    fn multiply(
        &mut self,
        high_op: BinOp,
        low: VReg,
        high: Option<VReg>,
        [a, b]: [Tmp; 2],
    ) -> Result<(), LiftError> {
        let product = self.build.bin(BinOp::Mul, a, b);
        self.write(low, product)?;

        let Some(high) = high else {
            return Ok(());
        };
        let product = self.build.bin(high_op, a, b);

        self.write(high, product)
    }

    fn multiply_accumulate(
        &mut self,
        kind: Accumulate,
        dst: VReg,
        accumulator: VReg,
        [a, b]: [Tmp; 2],
    ) -> Result<(), LiftError> {
        let old = self.read(accumulator, self.build.width(a))?;
        let product = self.build.bin(BinOp::Mul, a, b);
        let op = match kind {
            Accumulate::Add => BinOp::Add,
            Accumulate::Subtract => BinOp::Sub,
        };
        let result = self.build.bin(op, old, product);

        self.write(dst, result)
    }

    /// Reverse the order of the bits within each byte.
    fn reverse_bits_of_bytes(&mut self, value: Tmp) -> Tmp {
        const STEPS: [(u64, u64); 3] = [
            (1, 0x5555_5555_5555_5555),
            (2, 0x3333_3333_3333_3333),
            (4, 0x0f0f_0f0f_0f0f_0f0f),
        ];
        let w = self.build.width(value);
        let mut result = value;

        for (distance, low_bits) in STEPS {
            let distance = self.build.constant(w, distance);
            let low_bits = self.build.constant(w, low_bits & mask(w));
            let moved = self.build.bin(BinOp::Lshr, result, distance);
            let high = self.build.bin(BinOp::And, moved, low_bits);
            let kept = self.build.bin(BinOp::And, result, low_bits);
            let low = self.build.bin(BinOp::Shl, kept, distance);
            result = self.build.bin(BinOp::Or, high, low);
        }

        result
    }

    /// `whole` with `part` in place of its bits from `lsb` up.
    fn insert(&mut self, whole: Tmp, part: Tmp, lsb: u8) -> Tmp {
        let w = self.build.width(whole);
        let end = lsb + self.build.width(part);
        let mut result = part;

        if lsb > 0 {
            let below = self.build.extract(whole, 0, lsb);
            result = self.build.concat(result, below);
        }
        if end < w {
            let above = self.build.extract(whole, end, w - end);
            result = self.build.concat(above, result);
        }

        result
    }

    /// A 64-bit address. RAX computes all but the simplest ones beforehand.
    fn address(&mut self, addr: &Address) -> Result<Tmp, LiftError> {
        match *addr {
            Address::Direct(base) => self.read(base, 64),
            Address::BaseOffset { base, offset, .. } => {
                let base = self.read(base, 64)?;

                Ok(self.plus(base, offset as u64))
            }
            Address::PcRel { offset, base, .. } => {
                let base = base.unwrap_or(self.build.pc);

                Ok(self.build.constant(64, base.wrapping_add(offset as u64)))
            }
            _ => unsupported(format!("address {addr:?}")),
        }
    }

    fn plus(&mut self, address: Tmp, offset: u64) -> Tmp {
        let offset = self.build.constant(64, offset);

        self.build.bin(BinOp::Add, address, offset)
    }

    /// Load `bytes` bytes through `address`.
    fn load(&mut self, address: Tmp, bytes: u8) -> Tmp {
        self.check_tags(address, bytes);
        let address = self.data_address(address);

        self.build.load(address, bytes)
    }

    /// Store `value` through `address`.
    fn store(&mut self, address: Tmp, value: Tmp) {
        self.check_tags(address, self.build.width(value) / 8);
        let address = self.data_address(address);
        self.build.store(address, value);
    }

    /// The part of `address` that a load or store looks at.
    fn data_address(&mut self, address: Tmp) -> Tmp {
        if !self.environment.data_ignores_top_byte() {
            return address;
        }

        let used = self.build.extract(address, 0, 56);

        self.build.zext(used, 64)
    }

    /// The address of an atomic or ordered access, which has to be aligned.
    fn atomic_address(&mut self, addr: &Address, width: MemWidth) -> Result<Tmp, LiftError> {
        let bytes = size(width)?;
        let address = self.address(addr)?;
        self.require_atomic_alignment(address, bytes);

        Ok(address)
    }

    /// The instruction faults unless `address` is good for an atomic or ordered
    /// access to `bytes` bytes.
    fn require_atomic_alignment(&mut self, address: Tmp, bytes: u8) {
        if !self.environment.atomics_within_16_bytes || bytes == 16 {
            return self.require_multiple(address, bytes, Fault::Misaligned);
        }

        if bytes == 1 {
            return;
        }

        let offset = self.build.extract(address, 0, 4);
        let end = self.build.constant(4, u64::from(17 - bytes));
        let is_inside = self.build.bin(BinOp::Ult, offset, end);

        if self.build.const_of(is_inside) != Some(1) {
            self.build.require(is_inside, Fault::Misaligned);
        }
    }

    fn atomic_result(&mut self, op: AtomicOp, old: Tmp, operand: Tmp) -> Result<Tmp, LiftError> {
        Ok(match op {
            AtomicOp::Swap => operand,
            AtomicOp::Add => self.build.bin(BinOp::Add, old, operand),
            AtomicOp::And => self.build.bin(BinOp::And, old, operand),
            AtomicOp::Or => self.build.bin(BinOp::Or, old, operand),
            AtomicOp::Xor => self.build.bin(BinOp::Xor, old, operand),
            AtomicOp::Max => self.larger(BinOp::Slt, old, operand),
            AtomicOp::Min => self.smaller(BinOp::Slt, old, operand),
            AtomicOp::Umax => self.larger(BinOp::Ult, old, operand),
            AtomicOp::Umin => self.smaller(BinOp::Ult, old, operand),
            AtomicOp::Sub | AtomicOp::Neg | AtomicOp::Nand => {
                return unsupported(format!("atomic operation {op:?}"));
            }
        })
    }

    /// The smaller of two words in the order that `less` gives.
    fn smaller(&mut self, less: BinOp, a: Tmp, b: Tmp) -> Tmp {
        let is_less = self.build.bin(less, a, b);

        self.build.ter(TerOp::Ite, is_less, a, b)
    }

    /// The larger of two words in the order that `less` gives.
    fn larger(&mut self, less: BinOp, a: Tmp, b: Tmp) -> Tmp {
        let is_less = self.build.bin(less, a, b);

        self.build.ter(TerOp::Ite, is_less, b, a)
    }

    fn load_pair(
        &mut self,
        registers: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LiftError> {
        let address = self.address(addr)?;

        if let Some(vectors) = simd::registers(registers) {
            return self.load_vectors(address, vectors, width);
        }

        let bytes = size(width)?;
        let first = self.load(address, bytes);
        let second_address = self.plus(address, u64::from(bytes));
        let second = self.load(second_address, bytes);
        self.write(registers[0], first)?;

        self.write(registers[1], second)
    }

    fn store_pair(
        &mut self,
        registers: [VReg; 2],
        addr: &Address,
        width: MemWidth,
    ) -> Result<(), LiftError> {
        let address = self.address(addr)?;

        if let Some(vectors) = simd::registers(registers) {
            return self.store_vectors(address, vectors, width);
        }

        let bytes = size(width)?;
        let first = self.read(registers[0], 8 * bytes)?;
        let second = self.read(registers[1], 8 * bytes)?;
        self.store(address, first);
        let second_address = self.plus(address, u64::from(bytes));
        self.store(second_address, second);

        Ok(())
    }
}

/// A bit field that is empty or reaches past the word is an error of RAX.
fn check_field(lsb: u8, width: u8, word: u8) -> Result<(), LiftError> {
    if width == 0 || u32::from(lsb) + u32::from(width) > u32::from(word) {
        return unsupported(format!("{width} bits from bit {lsb} of a {word}-bit word"));
    }

    Ok(())
}
