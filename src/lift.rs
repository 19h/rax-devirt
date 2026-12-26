//! From RAX's SMIR to [`Micro`].
//!
//! RAX decodes the instruction and names its operations. This module supplies
//! everything SMIR leaves to its reader, each point in one place: how a narrow
//! write treats the rest of a register (`Build::write`), which flags an
//! operation defines and which it leaves undefined, how shift counts are
//! masked, what CALL pushes, and which byte an encoding hint selects.
//!
//! Anything that is not listed here is an error. So are forms that RAX is known
//! to lift incorrectly. An instruction that translates has one meaning, and the
//! tests compare it with RAX's direct interpreter, which shares no code with
//! the lifter.
//!
//! A translation reads every register first and writes each register and flag at
//! most once, at the end. Loads and stores stay in program order.

use crate::environment::Environment;
use crate::mem::Isa;
use crate::micro::{External, Fault, Flag, Flow, Malformed, Micro, Place, Reg, Tmp, Transfer, Uop};
use crate::word::{self, BinOp, FlagRule, TerOp, UnOp, mask};
use rax::smir::lift::x86_64::X86LiftMode;
use rax::smir::ops::{X86GprOperand, X86OpHint, X86StackFlagsKind};
use rax::smir::{
    Address, ArchReg, CallTarget, Condition, ControlFlow, FlagSet, FlagUpdate, LiftContext,
    MemWidth, OpKind, OpWidth, SignExtend, SmirLifter, SmirOp, SourceArch, SrcOperand, VReg,
    VecElementType, X86_64Lifter, X86Reg,
};
use std::fmt::Debug;

mod aarch64;
#[cfg(test)]
pub(crate) mod tests;

#[derive(Debug, thiserror::Error)]
pub enum LiftError {
    #[error("no executable memory")]
    NoCode,
    #[error("RAX cannot lift it: {0}")]
    Rax(String),
    #[error("not supported: {0}")]
    Unsupported(String),
    #[error("the translation is malformed: {0}")]
    Malformed(#[from] Malformed),
}

fn unsupported<T>(what: impl Into<String>) -> Result<T, LiftError> {
    Err(LiftError::Unsupported(what.into()))
}

/// The name of a SMIR operation without its operands.
fn operation_name(kind: &impl Debug) -> String {
    let text = format!("{kind:?}");
    let end = text.find([' ', '(', '{']).unwrap_or(text.len());

    text[..end].to_owned()
}

/// Translate the x86-64 instruction at `pc`. `code` holds the bytes from there
/// on, up to 15 of them.
pub fn translate(pc: u64, code: &[u8]) -> Result<Micro, LiftError> {
    translate_in(Isa::X86_64, pc, code)
}

/// Translate for the same processor as the guest interpreter, in the default
/// [`Environment`].
pub fn translate_in(isa: Isa, pc: u64, code: &[u8]) -> Result<Micro, LiftError> {
    translate_for(isa, &Environment::default(), pc, code)
}

/// Translate for a program with this environment, which only code for AArch64
/// depends on. The result holds for a run of an image with the same one.
pub fn translate_for(
    isa: Isa,
    environment: &Environment,
    pc: u64,
    code: &[u8],
) -> Result<Micro, LiftError> {
    if code.is_empty() {
        return Err(LiftError::NoCode);
    }

    match isa {
        Isa::Aarch64 => aarch64::translate(environment, pc, code),
        Isa::I386 | Isa::X86_64 => translate_x86(isa, pc, code),
    }
}

fn translate_x86(isa: Isa, pc: u64, code: &[u8]) -> Result<Micro, LiftError> {
    let mut lifter = X86_64Lifter::new();

    if isa == Isa::I386 {
        lifter.set_mode(X86LiftMode::Mode32);
    }

    let mut context = LiftContext::new(SourceArch::X86_64);
    let lifted = lifter
        .lift_insn(pc, code, &mut context)
        .map_err(|e| LiftError::Rax(e.to_string()))?;
    let len = lifted.bytes_consumed;
    if len == 0 || len > code.len() || len > 15 {
        return Err(LiftError::Rax(format!("{len} bytes consumed")));
    }
    let mut bytes = [0; 15];
    bytes[..len].copy_from_slice(&code[..len]);
    let head = Head::parse(&code[..len], isa);

    if isa == Isa::I386 && head.prefixes.contains(&0x67) {
        return unsupported("16-bit addressing in i386 mode");
    }

    match *head.opcode {
        [] => return unsupported("prefixes without an opcode"),
        [b, ..] if is_prefix(b) || (isa == Isa::X86_64 && b >> 4 == 4) => {
            return unsupported("a REX prefix that is not the last one");
        }
        // EVEX, VEX and XOP. They share operations with the instructions here
        // but not the flags.
        [0x62 | 0xc4 | 0xc5, ..] => return unsupported("a vector prefix"),
        [0x8f, m, ..] if m >> 3 & 7 != 0 => return unsupported("a vector prefix"),
        _ => {}
    }
    if let Some(why) = head.shared_mistake() {
        return unsupported(why);
    }

    let mut b = Build {
        isa,
        pc,
        next: pc.wrapping_add(len as u64),
        ..Build::default()
    };
    match head.special() {
        Special::None if lifted.ops.is_empty() && is_plain(&lifted.control_flow) => {
            return unsupported("RAX lifts it to nothing");
        }
        Special::None => {}
        Special::Nop if lifted.ops.is_empty() => {}
        Special::Nop => return unsupported("a no-operation with effects"),
        Special::Swap16(reg) if lifted.ops.is_empty() => {
            // The result of BSWAP on 16 bits is undefined. RAX lifts nothing.
            let value = b.undef(16, Place::Reg { reg, lo: 0 });
            b.write_reg(reg, value);
        }
        Special::Swap16(_) => return unsupported("BSWAP of 16 bits with effects"),
        // Without REX.W nothing is sign-extended, but RAX's lifter does it.
        Special::Movsxd => return unsupported("MOVSXD without REX.W, which RAX lifts wrongly"),
    }
    for op in &lifted.ops {
        b.op(op)?;
    }
    let (flow, is_call) = b.flow(&lifted.ops, &lifted.control_flow)?;
    if head.operand16 && !matches!(flow, Flow::Next) {
        return unsupported("a branch with a 16-bit operand size, which processors disagree on");
    }
    let micro = b.finish(bytes, len as u8, flow, is_call);
    micro.check()?;
    Ok(micro)
}

fn is_plain(flow: &ControlFlow) -> bool {
    matches!(flow, ControlFlow::Fallthrough | ControlFlow::NextInsn)
}

fn is_prefix(b: u8) -> bool {
    matches!(
        b,
        0x26 | 0x2e | 0x36 | 0x3e | 0x64 | 0x65 | 0x66 | 0x67 | 0xf0 | 0xf2 | 0xf3
    )
}

/// The parts of the encoding that are needed besides RAX's decoding.
struct Head<'a> {
    prefixes: &'a [u8],
    operand16: bool,
    rex: u8,
    opcode: &'a [u8],
}

/// Encodings that cannot be recognised from the lifted operations.
enum Special {
    None,
    Nop,
    Swap16(Reg),
    Movsxd,
}

impl Head<'_> {
    fn parse(code: &[u8], isa: Isa) -> Head<'_> {
        let n = code.iter().take_while(|&&b| is_prefix(b)).count();
        let operand16 = code[..n].contains(&0x66);
        let (rex, opcode) = match &code[n..] {
            [rex @ 0x40..=0x4f, rest @ ..] if isa == Isa::X86_64 => (*rex, rest),
            rest => (0, rest),
        };
        Head {
            prefixes: &code[..n],
            operand16,
            rex,
            opcode,
        }
    }

    /// Encodings that RAX's lifter and its interpreter get wrong in the same
    /// way, so that comparing the two cannot show it. They were found with a
    /// real processor, see `tests/native.rs`.
    fn shared_mistake(&self) -> Option<&'static str> {
        let has = |wanted: &[u8]| self.prefixes.iter().any(|b| wanted.contains(b));
        let last = |wanted: &[u8]| self.prefixes.iter().rposition(|b| wanted.contains(b));
        let segment = last(&[0x64, 0x65]);
        if segment.is_some() && last(&[0x26, 0x2e, 0x36, 0x3e]) > segment {
            // The later prefix has no effect in 64-bit mode.
            return Some("FS or GS before another segment prefix, where RAX forgets it");
        }
        match *self.opcode {
            [0x90] if self.rex & 1 != 0 && has(&[0xf3]) => {
                Some("PAUSE with REX.B, which RAX takes for an exchange")
            }
            [0x0f, 0xa3 | 0xab | 0xb3 | 0xbb, m, ..] if m >> 6 != 3 && has(&[0x67]) => {
                Some("a bit string with 32-bit addresses, which RAX does not wrap around")
            }
            [0xc7, 0xf8, ..] => Some("XBEGIN, which RAX lets abort instead of refusing it"),
            [0x0f, 0x38, 0xf9, ..] if has(&[0xf2, 0xf3]) => {
                Some("MOVDIRI with a prefix that makes it invalid, which RAX ignores")
            }
            [0x0f, 0x38, 0x8a | 0x8b, ..] => {
                Some("MOVRS, which RAX executes although its CPUID denies it")
            }
            _ => None,
        }
    }

    fn special(&self) -> Special {
        let wide = self.rex & 8 != 0;
        let low = self.rex & 1;
        match *self.opcode {
            // XCHG with r8 shares the opcode of NOP.
            [0x90] if low == 0 => Special::Nop,
            // Long NOP and ENDBR64.
            [0x0f, 0x1f, ..] | [0x0f, 0x1e, 0xfa] => Special::Nop,
            [0x0f, op @ 0xc8..=0xcf] if self.operand16 && !wide => {
                Special::Swap16(Reg::gpr(op - 0xc8 + 8 * low))
            }
            [0x63, ..] if !wide => Special::Movsxd,
            _ => Special::None,
        }
    }
}

/// A flag while the instruction is being translated.
#[derive(Clone, Copy, Default)]
enum FlagNow {
    /// As it was before the instruction.
    #[default]
    Old,
    New {
        rule: FlagRule,
        w: u8,
        a: Tmp,
        b: Tmp,
        c: Tmp,
    },
}

/// A translation under construction.
#[derive(Default)]
struct Build {
    isa: Isa,
    pc: u64,
    next: u64,
    ops: Vec<Uop>,
    /// Width of each temporary and the operation that defines it.
    tmps: Vec<(u8, u32)>,
    /// Current value of each register that was read or written.
    lanes: Lanes,
    flags: [FlagNow; Flag::ALL.len()],
    /// SMIR's own temporaries, by number. SMIR may assign them repeatedly.
    virtuals: Vec<(u32, Tmp)>,
}

struct Lanes {
    value: [Option<Tmp>; Reg::COUNT],
    written: [bool; Reg::COUNT],
}

impl Default for Lanes {
    fn default() -> Lanes {
        Lanes {
            value: [None; Reg::COUNT],
            written: [false; Reg::COUNT],
        }
    }
}

/// Which flags an addition or subtraction defines.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Carry {
    Keep,
    Define,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Shift {
    Left,
    Logical,
    Arithmetic,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Rotate {
    Left,
    Right,
    /// Through the carry flag.
    CarryLeft,
    CarryRight,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BitTest {
    Keep,
    Set,
    Reset,
    Complement,
}

/// Making operations. Constants are folded and equal operations are shared, so
/// the callers can be written without special cases.
impl Build {
    fn width(&self, t: Tmp) -> u8 {
        self.tmps[t as usize].0
    }

    fn def(&self, t: Tmp) -> Uop {
        self.ops[self.tmps[t as usize].1 as usize]
    }

    fn const_of(&self, t: Tmp) -> Option<u64> {
        match self.def(t) {
            Uop::Const { value, .. } => Some(value),
            _ => None,
        }
    }

    /// Append an operation that defines a temporary of width `w`. `make` gets
    /// the number of the temporary.
    fn define(&mut self, w: u8, make: impl Fn(Tmp) -> Uop) -> Tmp {
        let t = self.tmps.len() as Tmp;
        self.tmps.push((w, self.ops.len() as u32));
        self.ops.push(make(t));
        t
    }

    /// Like [`Build::define`] for an operation whose result depends on its
    /// operands alone.
    fn pure(&mut self, w: u8, make: impl Fn(Tmp) -> Uop) -> Tmp {
        for (t, &(_, at)) in self.tmps.iter().enumerate() {
            if self.ops[at as usize] == make(t as Tmp) {
                return t as Tmp;
            }
        }
        self.define(w, make)
    }

    fn constant(&mut self, w: u8, value: u64) -> Tmp {
        self.pure(w, |dst| Uop::Const { dst, w, value })
    }

    fn un(&mut self, op: UnOp, a: Tmp) -> Tmp {
        let w = self.width(a);
        if let Some(a) = self.const_of(a) {
            return self.constant(op.result_width(w), word::un(op, w, a));
        }
        self.pure(op.result_width(w), |dst| Uop::Un { op, w, dst, a })
    }

    fn bin(&mut self, op: BinOp, a: Tmp, b: Tmp) -> Tmp {
        use BinOp::*;
        let w = self.width(a);
        match (self.const_of(a), self.const_of(b)) {
            (Some(a), Some(b)) => {
                return self.constant(op.result_width(w), word::bin(op, w, a, b));
            }
            (_, Some(0)) if matches!(op, Add | Sub | Or | Xor | Shl | Lshr | Ashr) => return a,
            (Some(0), _) if matches!(op, Add | Or | Xor) => return b,
            _ => {}
        }
        self.pure(op.result_width(w), |dst| Uop::Bin { op, w, dst, a, b })
    }

    fn ter(&mut self, op: TerOp, a: Tmp, b: Tmp, c: Tmp) -> Tmp {
        let w = self.width(b);
        if op == TerOp::Ite {
            match self.const_of(a) {
                Some(0) => return c,
                Some(_) => return b,
                None if b == c => return b,
                None => {}
            }
        } else if let (Some(a), Some(b), Some(c)) =
            (self.const_of(a), self.const_of(b), self.const_of(c))
        {
            return self.constant(w, word::ter(op, w, a, b, c));
        }
        self.pure(w, |dst| Uop::Ter {
            op,
            w,
            dst,
            a,
            b,
            c,
        })
    }

    /// Bits `lo .. lo + w` of `a`.
    fn extract(&mut self, a: Tmp, lo: u8, w: u8) -> Tmp {
        let from = self.width(a);
        if w == from {
            return a;
        }
        match self.def(a) {
            Uop::Const { value, .. } => self.constant(w, word::extract(value, lo, w)),
            Uop::Zext { a, from, .. } if lo + w <= from => self.extract(a, lo, w),
            Uop::Concat { lo: a, lo_w, .. } if lo + w <= lo_w => self.extract(a, lo, w),
            Uop::Concat { hi, lo_w, .. } if lo >= lo_w => self.extract(hi, lo - lo_w, w),
            Uop::Extract { a, lo: more, .. } => self.extract(a, lo + more, w),
            _ => self.pure(w, |dst| Uop::Extract {
                dst,
                a,
                from,
                lo,
                w,
            }),
        }
    }

    fn concat(&mut self, hi: Tmp, lo: Tmp) -> Tmp {
        let (hi_w, lo_w) = (self.width(hi), self.width(lo));
        if let (Some(h), Some(l)) = (self.const_of(hi), self.const_of(lo)) {
            return self.constant(hi_w + lo_w, word::concat(h, l, lo_w));
        }
        self.pure(hi_w + lo_w, |dst| Uop::Concat {
            dst,
            hi,
            hi_w,
            lo,
            lo_w,
        })
    }

    fn zext(&mut self, a: Tmp, to: u8) -> Tmp {
        let from = self.width(a);
        match self.const_of(a) {
            _ if from == to => a,
            Some(value) => self.constant(to, value),
            None => self.pure(to, |dst| Uop::Zext { dst, a, from, to }),
        }
    }

    fn sext(&mut self, a: Tmp, to: u8) -> Tmp {
        let from = self.width(a);
        match self.const_of(a) {
            _ if from == to => a,
            Some(value) => self.constant(to, word::sext64(value, from) as u64 & mask(to)),
            None => self.pure(to, |dst| Uop::Sext { dst, a, from, to }),
        }
    }

    /// The low `w` bits of `a`, or `a` with zeros above it.
    fn resize(&mut self, a: Tmp, w: u8) -> Tmp {
        if w < self.width(a) {
            self.extract(a, 0, w)
        } else {
            self.zext(a, w)
        }
    }

    fn not(&mut self, a: Tmp) -> Tmp {
        self.un(UnOp::Not, a)
    }

    /// The bytes of `a` in the opposite order.
    fn swap_bytes(&mut self, a: Tmp) -> Tmp {
        let mut swapped = self.extract(a, 0, 8);
        for at in (8..self.width(a)).step_by(8) {
            let byte = self.extract(a, at, 8);
            swapped = self.concat(swapped, byte);
        }

        swapped
    }

    fn eq_const(&mut self, a: Tmp, value: u64) -> Tmp {
        let value = self.constant(self.width(a), value);
        self.bin(BinOp::Eq, a, value)
    }

    fn undef(&mut self, w: u8, place: Place) -> Tmp {
        self.pure(w, |dst| Uop::Undef { dst, w, place })
    }

    fn load(&mut self, addr: Tmp, size: u8) -> Tmp {
        self.load_if(addr, size, None)
    }

    fn load_if(&mut self, addr: Tmp, size: u8, active: Option<Tmp>) -> Tmp {
        self.define(size * 8, |dst| Uop::Load {
            dst,
            addr,
            size,
            active,
        })
    }

    fn store(&mut self, addr: Tmp, src: Tmp) {
        self.store_if(addr, src, None);
    }

    fn store_if(&mut self, addr: Tmp, src: Tmp, active: Option<Tmp>) {
        let size = self.width(src) / 8;
        self.ops.push(Uop::Store {
            addr,
            src,
            size,
            active,
        });
    }

    fn require(&mut self, cond: Tmp, fault: Fault) {
        self.ops.push(Uop::Require { cond, fault });
    }
}

/// Registers and flags.
impl Build {
    fn lane(&mut self, reg: Reg) -> Tmp {
        if let Some(t) = self.lanes.value[reg.0 as usize] {
            return t;
        }
        let t = self.define(64, |dst| Uop::Get { dst, reg });
        self.lanes.value[reg.0 as usize] = Some(t);
        t
    }

    fn set_lane(&mut self, reg: Reg, value: Tmp) {
        self.lanes.value[reg.0 as usize] = Some(value);
        self.lanes.written[reg.0 as usize] = true;
    }

    /// The 64-bit value a general register has after a write of `value`. A
    /// write of 32 bits clears the upper half. A narrower one keeps the rest.
    fn merged(&mut self, reg: Reg, value: Tmp) -> Tmp {
        match self.width(value) {
            64 => value,
            32 => self.zext(value, 64),
            w => {
                let old = self.lane(reg);
                let rest = self.extract(old, w, 64 - w);
                self.concat(rest, value)
            }
        }
    }

    fn write_reg(&mut self, reg: Reg, value: Tmp) {
        let value = self.merged(reg, value);
        self.set_lane(reg, value);
    }

    /// The low `w` bits of a register, a SMIR temporary or an immediate.
    fn read(&mut self, v: VReg, w: u8) -> Result<Tmp, LiftError> {
        Ok(match v {
            VReg::Imm(value) => self.constant(w, value as u64 & mask(w)),
            VReg::Virtual(id) => match self.virtuals.iter().find(|x| x.0 == id.0) {
                Some(&(_, t)) => self.resize(t, w),
                None => return unsupported("a SMIR temporary is used before it is set"),
            },
            VReg::Arch(ArchReg::X86(reg)) => {
                let lane = self.lane(general(reg)?);
                self.extract(lane, 0, w)
            }
            VReg::Arch(reg) => return unsupported(format!("register {reg:?}")),
        })
    }

    fn write(&mut self, dst: VReg, value: Tmp) -> Result<(), LiftError> {
        match dst {
            VReg::Virtual(id) => match self.virtuals.iter_mut().find(|x| x.0 == id.0) {
                Some(slot) => slot.1 = value,
                None => self.virtuals.push((id.0, value)),
            },
            VReg::Arch(ArchReg::X86(reg)) => self.write_reg(general(reg)?, value),
            VReg::Arch(_) | VReg::Imm(_) => return unsupported(format!("write to {dst:?}")),
        }
        Ok(())
    }

    fn source(&mut self, src: &SrcOperand, w: u8) -> Result<Tmp, LiftError> {
        match *src {
            SrcOperand::Reg(v) => self.read(v, w),
            SrcOperand::Imm(value) | SrcOperand::Imm64(value) => {
                Ok(self.constant(w, value as u64 & mask(w)))
            }
            _ => unsupported(format!("operand {src:?}")),
        }
    }

    /// An operand of XADD, which can be a byte in the middle of a register.
    fn read_part(&mut self, part: X86GprOperand, w: u8) -> Result<Tmp, LiftError> {
        let lane = self.lane(general(part.reg)?);
        Ok(self.extract(lane, if part.high_byte { 8 } else { 0 }, w))
    }

    fn write_part(&mut self, part: X86GprOperand, value: Tmp) -> Result<(), LiftError> {
        let reg = general(part.reg)?;
        if !part.high_byte {
            self.write_reg(reg, value);
            return Ok(());
        }
        let old = self.lane(reg);
        let (above, below) = (self.extract(old, 16, 48), self.extract(old, 0, 8));
        let low = self.concat(value, below);
        let value = self.concat(above, low);
        self.set_lane(reg, value);
        Ok(())
    }

    fn flag(&mut self, flag: Flag) -> Result<Tmp, LiftError> {
        match self.flags[flag as usize] {
            FlagNow::Old => Ok(self.pure(1, |dst| Uop::GetFlag { dst, flag })),
            FlagNow::New { rule, a, .. } => self.rule_value(rule, a),
        }
    }

    /// Value of a flag that depends on one word.
    fn rule_value(&mut self, rule: FlagRule, a: Tmp) -> Result<Tmp, LiftError> {
        Ok(match rule {
            FlagRule::Bit => a,
            FlagRule::Zero => self.eq_const(a, 0),
            FlagRule::Sign => self.top(a),
            FlagRule::Parity => self.un(UnOp::ParityEven, a),
            _ => return unsupported("a flag that the same instruction defines and uses"),
        })
    }

    /// Most significant bit.
    fn top(&mut self, a: Tmp) -> Tmp {
        self.extract(a, self.width(a) - 1, 1)
    }

    fn set_flag(&mut self, flag: Flag, rule: FlagRule, a: Tmp) {
        self.set_flag3(flag, rule, a, 0, 0);
    }

    fn set_flag3(&mut self, flag: Flag, rule: FlagRule, a: Tmp, b: Tmp, c: Tmp) {
        let w = self.width(a);
        self.flags[flag as usize] = FlagNow::New { rule, w, a, b, c };
    }

    fn set_flag_const(&mut self, flag: Flag, value: bool) {
        let t = self.constant(1, value as u64);
        self.set_flag(flag, FlagRule::Bit, t);
    }

    fn undef_flag(&mut self, flag: Flag) -> Tmp {
        self.undef(1, Place::Flag(flag))
    }

    fn set_undefined(&mut self, flags: &[Flag]) {
        for &flag in flags {
            let t = self.undef_flag(flag);
            self.set_flag(flag, FlagRule::Bit, t);
        }
    }

    /// Change a flag only if the bit `when` is set.
    fn set_flag_when(
        &mut self,
        when: Tmp,
        flag: Flag,
        rule: FlagRule,
        a: Tmp,
    ) -> Result<(), LiftError> {
        match self.const_of(when) {
            Some(0) => {}
            Some(_) => self.set_flag(flag, rule, a),
            None => {
                let new = self.rule_value(rule, a)?;
                let old = self.flag(flag)?;
                let value = self.ter(TerOp::Ite, when, new, old);
                self.set_flag(flag, FlagRule::Bit, value);
            }
        }
        Ok(())
    }

    fn set_result_flags(&mut self, r: Tmp) {
        self.set_flag(Flag::Zf, FlagRule::Zero, r);
        self.set_flag(Flag::Sf, FlagRule::Sign, r);
        self.set_flag(Flag::Pf, FlagRule::Parity, r);
    }

    fn set_logic_flags(&mut self, r: Tmp) {
        self.set_result_flags(r);
        self.set_flag_const(Flag::Cf, false);
        self.set_flag_const(Flag::Of, false);
        self.set_undefined(&[Flag::Af]);
    }

    /// Flags of `a + b + carry` or `a - b - carry` with result `r`.
    fn set_sum_flags(&mut self, op: BinOp, a: Tmp, b: Tmp, carry: Tmp, r: Tmp, cf: Carry) {
        let (carry_rule, overflow_rule) = match op {
            BinOp::Add => (FlagRule::AddCarry, FlagRule::AddOverflow),
            BinOp::Sub => (FlagRule::SubBorrow, FlagRule::SubOverflow),
            _ => unreachable!("only sums have these flags"),
        };
        self.set_result_flags(r);
        self.set_flag3(Flag::Af, FlagRule::HalfCarry, a, b, r);
        self.set_flag3(Flag::Of, overflow_rule, a, b, r);
        if cf == Carry::Define {
            self.set_flag3(Flag::Cf, carry_rule, a, b, carry);
        }
    }

    fn condition(&mut self, cond: Condition) -> Result<Tmp, LiftError> {
        use Condition::*;
        let base = match cond {
            Eq | Ne => self.flag(Flag::Zf)?,
            Ult | Uge => self.flag(Flag::Cf)?,
            Ule | Ugt => {
                let (c, z) = (self.flag(Flag::Cf)?, self.flag(Flag::Zf)?);
                self.bin(BinOp::Or, c, z)
            }
            Slt | Sge | Sle | Sgt => {
                let (s, o) = (self.flag(Flag::Sf)?, self.flag(Flag::Of)?);
                let less = self.bin(BinOp::Xor, s, o);
                if matches!(cond, Slt | Sge) {
                    less
                } else {
                    let z = self.flag(Flag::Zf)?;
                    self.bin(BinOp::Or, less, z)
                }
            }
            Negative | Positive => self.flag(Flag::Sf)?,
            Overflow | NoOverflow => self.flag(Flag::Of)?,
            Parity | NoParity => self.flag(Flag::Pf)?,
            _ => return unsupported(format!("condition {cond:?}")),
        };
        Ok(match cond {
            Ne | Uge | Ugt | Sge | Sgt | Positive | NoOverflow | NoParity => self.not(base),
            _ => base,
        })
    }

    /// RFLAGS as one word. Of the bits that are not tracked one by one, only
    /// those in `system` are kept.
    fn flags_image(&mut self, system: u64) -> Result<Tmp, LiftError> {
        let rest = self.lane(Reg::SYSTEM_FLAGS);
        let keep = self.constant(64, system);
        let rest = self.bin(BinOp::And, rest, keep);
        let mut image: Option<Tmp> = None;
        let mut at = 0;
        while at < 64 {
            let field = match Flag::X86.iter().find(|f| f.bit() == at) {
                Some(&flag) => self.flag(flag)?,
                None => {
                    let next = Flag::X86.iter().map(|f| f.bit()).filter(|&b| b > at).min();
                    self.extract(rest, at, next.unwrap_or(64) - at)
                }
            };
            at += self.width(field);
            image = Some(match image {
                None => field,
                Some(low) => self.concat(field, low),
            });
        }
        Ok(image.unwrap())
    }
}

/// The general register that RAX means. Everything else, such as the APX
/// registers, is not supported.
fn general(reg: X86Reg) -> Result<Reg, LiftError> {
    match reg.gpr_index() {
        Some(n) if n < 16 => Ok(Reg::gpr(n)),
        _ => unsupported(format!("register {reg:?}")),
    }
}

fn xmm(v: VReg) -> Result<u8, LiftError> {
    match v {
        VReg::Arch(ArchReg::X86(X86Reg::Xmm(n))) if n < 16 => Ok(n),
        _ => unsupported(format!("vector register {v:?}")),
    }
}

fn bits(w: OpWidth) -> Result<u8, LiftError> {
    match w {
        OpWidth::W8 => Ok(8),
        OpWidth::W16 => Ok(16),
        OpWidth::W32 => Ok(32),
        OpWidth::W64 => Ok(64),
        _ => unsupported(format!("operand width {w:?}")),
    }
}

fn size(w: MemWidth) -> Result<u8, LiftError> {
    match w {
        MemWidth::B1 => Ok(1),
        MemWidth::B2 => Ok(2),
        MemWidth::B4 => Ok(4),
        MemWidth::B8 => Ok(8),
        _ => unsupported(format!("memory width {w:?}")),
    }
}

/// Whether an operation updates its flags. `usual` is the one set that SMIR may
/// name instead of all flags; it is only a reminder, because the flags of each
/// operation are fixed here.
fn updates(flags: FlagUpdate, usual: Option<FlagSet>) -> Result<bool, LiftError> {
    match flags {
        FlagUpdate::None => Ok(false),
        FlagUpdate::All => Ok(true),
        FlagUpdate::Specific(set) if Some(set) == usual => Ok(true),
        FlagUpdate::Specific(set) => unsupported(format!("a flag update of {set:?}")),
    }
}

/// The operations of SMIR.
impl Build {
    fn op(&mut self, op: &SmirOp) -> Result<(), LiftError> {
        use OpKind as K;
        let high_byte = match op.x86_hint {
            Some(X86OpHint::LegacyHighByteReg) => true,
            None
            | Some(
                X86OpHint::AluEncoding(_)
                | X86OpHint::MovImmModRm
                | X86OpHint::PushImm8
                | X86OpHint::PushImm16
                | X86OpHint::PushImm32
                | X86OpHint::ImulImm8
                | X86OpHint::ImulImm32
                // Shift group 2, /6 is SHL again.
                | X86OpHint::ShiftGroup6
                | X86OpHint::RexByteReg
                | X86OpHint::SseMov { .. },
            ) => false,
            Some(hint) => return unsupported(format!("encoding hint {hint:?}")),
        };
        if high_byte && !matches!(op.kind, K::ZeroExtend { .. } | K::SignExtend { .. }) {
            return unsupported("a high-byte hint on an operation other than an extension");
        }
        let none = Carry::Define;
        match &op.kind {
            K::Nop => {}

            K::Add {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.sum(BinOp::Add, Some(*dst), *src1, src2, *width, *flags, false)?,
            K::Sub {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.sum(BinOp::Sub, Some(*dst), *src1, src2, *width, *flags, false)?,
            K::Adc {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.sum(BinOp::Add, Some(*dst), *src1, src2, *width, *flags, true)?,
            K::Sbb {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.sum(BinOp::Sub, Some(*dst), *src1, src2, *width, *flags, true)?,
            K::Cmp { src1, src2, width } => {
                let flags = FlagUpdate::All;
                self.sum(BinOp::Sub, None, *src1, src2, *width, flags, false)?;
            }
            K::Neg {
                dst,
                src,
                width,
                flags,
            } => {
                let w = bits(*width)?;
                let (zero, a) = (self.constant(w, 0), self.read(*src, w)?);
                let r = self.un(UnOp::Neg, a);
                self.write(*dst, r)?;
                if updates(*flags, None)? {
                    let borrow = self.constant(1, 0);
                    self.set_sum_flags(BinOp::Sub, zero, a, borrow, r, none);
                }
            }
            K::Inc {
                dst,
                src,
                width,
                flags,
            } => self.step(BinOp::Add, *dst, *src, *width, *flags)?,
            K::Dec {
                dst,
                src,
                width,
                flags,
            } => self.step(BinOp::Sub, *dst, *src, *width, *flags)?,

            K::And {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.logic(BinOp::And, Some(*dst), *src1, src2, *width, *flags)?,
            K::Or {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.logic(BinOp::Or, Some(*dst), *src1, src2, *width, *flags)?,
            K::Xor {
                dst,
                src1,
                src2,
                width,
                flags,
            } => self.logic(BinOp::Xor, Some(*dst), *src1, src2, *width, *flags)?,
            K::Test { src1, src2, width } => {
                self.logic(BinOp::And, None, *src1, src2, *width, FlagUpdate::All)?;
            }
            K::Not { dst, src, width } => {
                let a = self.read(*src, bits(*width)?)?;
                let r = self.not(a);
                self.write(*dst, r)?;
            }

            K::MulU {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.mul(false, *dst_lo, *dst_hi, *src1, src2, *width, *flags)?,
            K::MulS {
                dst_lo,
                dst_hi,
                src1,
                src2,
                width,
                flags,
            } => self.mul(true, *dst_lo, *dst_hi, *src1, src2, *width, *flags)?,
            K::DivU {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            } => self.div(false, *quot, *rem, *src1, src2, *width, *flags)?,
            K::DivS {
                quot,
                rem,
                src1,
                src2,
                width,
                flags,
            } => self.div(true, *quot, *rem, *src1, src2, *width, *flags)?,

            K::Shl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Left, *dst, *src, amount, *width, *flags)?,
            K::Shr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Logical, *dst, *src, amount, *width, *flags)?,
            K::Sar {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.shift(Shift::Arithmetic, *dst, *src, amount, *width, *flags)?,
            K::Shld {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.double_shift(true, *dst, *src, amount, *width, *flags)?,
            K::Shrd {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.double_shift(false, *dst, *src, amount, *width, *flags)?,
            K::Rol {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.rotate(Rotate::Left, *dst, *src, amount, *width, *flags)?,
            K::Ror {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.rotate(Rotate::Right, *dst, *src, amount, *width, *flags)?,
            K::Rcl {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.rotate(Rotate::CarryLeft, *dst, *src, amount, *width, *flags)?,
            K::Rcr {
                dst,
                src,
                amount,
                width,
                flags,
            } => self.rotate(Rotate::CarryRight, *dst, *src, amount, *width, *flags)?,

            K::Bt { src, index, width } => {
                self.bit_test(BitTest::Keep, None, *src, index, *width)?;
            }
            K::Bts {
                dst,
                src,
                index,
                width,
            } => self.bit_test(BitTest::Set, Some(*dst), *src, index, *width)?,
            K::Btr {
                dst,
                src,
                index,
                width,
            } => self.bit_test(BitTest::Reset, Some(*dst), *src, index, *width)?,
            K::Btc {
                dst,
                src,
                index,
                width,
            } => self.bit_test(BitTest::Complement, Some(*dst), *src, index, *width)?,
            K::Bsf {
                dst,
                src,
                width,
                flags,
            } => self.bit_scan(UnOp::Ctz, *dst, *src, *width, *flags)?,
            K::Bsr {
                dst,
                src,
                width,
                flags,
            } => self.bit_scan(UnOp::Clz, *dst, *src, *width, *flags)?,
            K::Bswap { dst, src, width } => {
                let w = bits(*width)?;
                if w < 32 {
                    return unsupported("a byte swap of less than 32 bits");
                }
                let a = self.read(*src, w)?;
                let r = self.swap_bytes(a);
                self.write(*dst, r)?;
            }

            K::Mov { dst, src, width } => {
                let value = self.source(src, bits(*width)?)?;
                self.write(*dst, value)?;
            }
            K::CMove {
                dst,
                src,
                cond,
                width,
            } => self.conditional_move(*dst, *src, *cond, *width)?,
            K::ZeroExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let a = self.extended_operand(*src, *from_width, high_byte)?;
                let r = self.resize(a, bits(*to_width)?);
                self.write(*dst, r)?;
            }
            K::SignExtend {
                dst,
                src,
                from_width,
                to_width,
            } => {
                let a = self.extended_operand(*src, *from_width, high_byte)?;
                let to = bits(*to_width)?;
                if to < self.width(a) {
                    return unsupported("a sign extension that narrows");
                }
                let r = self.sext(a, to);
                self.write(*dst, r)?;
            }
            K::Cwd { dst, src, width } => {
                let w = bits(*width)?;
                let a = self.read(*src, w)?;
                let sign = self.top(a);
                let r = self.sext(sign, w);
                self.write(*dst, r)?;
            }
            K::Lea { dst, addr } => {
                let r = self.address(addr)?;
                self.write(*dst, r)?;
            }
            K::X86Lea { dst, addr, width } => {
                let addr = self.address(addr)?;
                let r = self.resize(addr, bits(*width)?);
                self.write(*dst, r)?;
            }
            K::Xchg { reg1, reg2, width } => {
                let w = bits(*width)?;
                let (a, b) = (self.read(*reg1, w)?, self.read(*reg2, w)?);
                self.write(*reg1, b)?;
                self.write(*reg2, a)?;
            }
            K::X86Xadd(x) => {
                let w = bits(x.width)?;
                let (a, b) = (self.read_part(x.dst, w)?, self.read_part(x.src, w)?);
                let r = self.bin(BinOp::Add, a, b);
                // If both operands are the same register, the sum stays.
                self.write_part(x.src, a)?;
                self.write_part(x.dst, r)?;
                if updates(x.flags, None)? {
                    let carry = self.constant(1, 0);
                    self.set_sum_flags(BinOp::Add, a, b, carry, r, none);
                }
            }

            K::Load {
                dst,
                addr,
                width,
                sign,
            } => {
                let addr = self.address(addr)?;
                let mut value = self.load(addr, size(*width)?);
                if *sign == SignExtend::Sign {
                    value = self.sext(value, 64);
                }
                self.write(*dst, value)?;
            }
            K::Store { src, addr, width } => {
                let value = self.read(*src, 8 * size(*width)?)?;
                let addr = self.address(addr)?;
                self.store(addr, value);
            }

            K::VInsertLane {
                dst,
                vec,
                scalar,
                lane,
                elem,
            } => {
                let (dst, vec) = (xmm(*dst)?, xmm(*vec)?);
                if !is_word(*elem) || *lane > 1 || dst != vec {
                    return unsupported(format!("lane insertion {:?}", op.kind));
                }
                let value = self.read(*scalar, 64)?;
                self.set_lane(Reg::xmm(dst, *lane), value);
            }
            K::VExtractLane {
                dst,
                vec,
                lane,
                elem,
                ..
            } => {
                if !is_word(*elem) || *lane > 1 {
                    return unsupported(format!("lane extraction {:?}", op.kind));
                }
                let value = self.lane(Reg::xmm(xmm(*vec)?, *lane));
                self.write(*dst, value)?;
            }

            K::SetCF { value } => self.set_flag_const(Flag::Cf, *value),
            K::SetDF { value } => self.set_flag_const(Flag::Df, *value),
            K::CmcCF => {
                let old = self.flag(Flag::Cf)?;
                let new = self.not(old);
                self.set_flag(Flag::Cf, FlagRule::Bit, new);
            }
            K::SetCC { dst, cond, width } => {
                let bit = self.condition(*cond)?;
                let r = self.zext(bit, bits(*width)?);
                self.write(*dst, r)?;
            }
            K::ReadFlags { dst } => {
                let image = self.flags_image(ALIGNMENT_CHECK | 2)?;
                self.write(*dst, image)?;
            }
            K::X86StackFlags(x) => {
                if x.requires_apx || x.width != OpWidth::W64 {
                    return unsupported(format!("{x:?}"));
                }
                let rsp = self.lane(Reg::RSP);
                let eight = self.constant(64, 8);
                match x.kind {
                    X86StackFlagsKind::Push => {
                        let image = self.flags_image(!RESUME_AND_VM)?;
                        let rsp = self.bin(BinOp::Sub, rsp, eight);
                        self.store(rsp, image);
                        self.set_lane(Reg::RSP, rsp);
                    }
                    X86StackFlagsKind::Pop => {
                        let image = self.load(rsp, 8);
                        for (bit, fault) in [
                            (TRAP, Fault::SingleStep),
                            (ALIGNMENT_CHECK, Fault::AlignmentCheck),
                        ] {
                            let set = self.extract(image, bit.trailing_zeros() as u8, 1);
                            let clear = self.un(UnOp::Not, set);
                            self.require(clear, fault);
                        }
                        let rsp = self.bin(BinOp::Add, rsp, eight);
                        self.set_lane(Reg::RSP, rsp);
                        for flag in Flag::X86 {
                            let bit = self.extract(image, flag.bit(), 1);
                            self.set_flag(flag, FlagRule::Bit, bit);
                        }
                        let old = self.lane(Reg::SYSTEM_FLAGS);
                        let (keep, take) = (!USER_FLAGS & !RESUME, USER_FLAGS);
                        let (keep, take) = (self.constant(64, keep), self.constant(64, take));
                        let kept = self.bin(BinOp::And, old, keep);
                        let taken = self.bin(BinOp::And, image, take);
                        let new = self.bin(BinOp::Or, kept, taken);
                        self.set_lane(Reg::SYSTEM_FLAGS, new);
                    }
                }
            }

            K::X86ReadTsc(x) => {
                if x.dst_aux.is_some() {
                    return unsupported("RDTSCP");
                }
                self.external(x.dst_lo, External::TscLo)?;
                self.external(x.dst_hi, External::TscHi)?;
            }
            K::X86Cpuid {
                dst_eax,
                dst_ebx,
                dst_ecx,
                dst_edx,
                leaf,
                subleaf,
            } => {
                for v in [leaf, subleaf] {
                    let src = self.read(*v, 32)?;
                    self.ops.push(Uop::Pin { src, w: 32 });
                }
                self.external(*dst_eax, External::CpuidEax)?;
                self.external(*dst_ebx, External::CpuidEbx)?;
                self.external(*dst_ecx, External::CpuidEcx)?;
                self.external(*dst_edx, External::CpuidEdx)?;
            }

            other => return unsupported(format!("SMIR operation {}", operation_name(other))),
        }
        Ok(())
    }

    fn external(&mut self, dst: VReg, what: External) -> Result<(), LiftError> {
        let VReg::Arch(ArchReg::X86(reg)) = dst else {
            return unsupported(format!("{what:?} into {dst:?}"));
        };
        if general(reg)? != what.register() {
            return unsupported(format!("{what:?} into {reg:?}"));
        }
        let value = self.pure(32, |dst| Uop::External { dst, what });
        self.write(dst, value)
    }

    /// Addition and subtraction. Without `dst` only the flags are set.
    #[allow(clippy::too_many_arguments)]
    fn sum(
        &mut self,
        op: BinOp,
        dst: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
        with_carry: bool,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let (a, b) = (self.read(src1, w)?, self.source(src2, w)?);
        let mut r = self.bin(op, a, b);
        let mut carry = self.constant(1, 0);
        if with_carry {
            carry = self.flag(Flag::Cf)?;
            let word = self.zext(carry, w);
            r = self.bin(op, r, word);
        }
        if let Some(dst) = dst {
            self.write(dst, r)?;
        }
        if updates(flags, None)? {
            self.set_sum_flags(op, a, b, carry, r, Carry::Define);
        }
        Ok(())
    }

    /// INC and DEC, which keep the carry flag.
    fn step(
        &mut self,
        op: BinOp,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let (a, one) = (self.read(src, w)?, self.constant(w, 1));
        let r = self.bin(op, a, one);
        self.write(dst, r)?;
        if updates(flags, None)? {
            let carry = self.constant(1, 0);
            self.set_sum_flags(op, a, one, carry, r, Carry::Keep);
        }
        Ok(())
    }

    fn logic(
        &mut self,
        op: BinOp,
        dst: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let (a, b) = (self.read(src1, w)?, self.source(src2, w)?);
        let r = self.bin(op, a, b);
        if let Some(dst) = dst {
            self.write(dst, r)?;
        }
        if updates(flags, None)? {
            self.set_logic_flags(r);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn mul(
        &mut self,
        signed: bool,
        dst_lo: VReg,
        dst_hi: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let (a, b) = (self.read(src1, w)?, self.source(src2, w)?);
        let lo = self.bin(BinOp::Mul, a, b);
        let hi_op = if signed { BinOp::MulHiS } else { BinOp::MulHiU };
        let hi = self.bin(hi_op, a, b);
        match (w, dst_hi) {
            // The product of two bytes goes to AX as a whole.
            (8, None) => {
                let whole = self.concat(hi, lo);
                self.write(dst_lo, whole)?;
            }
            (8, Some(_)) => return unsupported("a byte product in two registers"),
            _ => {
                self.write(dst_lo, lo)?;
                if let Some(dst) = dst_hi {
                    self.write(dst, hi)?;
                }
            }
        }
        if updates(flags, None)? {
            // Set if the low half does not represent the product.
            let expected = if signed {
                let sign = self.top(lo);
                self.sext(sign, w)
            } else {
                self.constant(w, 0)
            };
            let fits = self.bin(BinOp::Eq, hi, expected);
            let lost = self.not(fits);
            self.set_flag(Flag::Cf, FlagRule::Bit, lost);
            self.set_flag(Flag::Of, FlagRule::Bit, lost);
            self.set_undefined(&[Flag::Sf, Flag::Zf, Flag::Af, Flag::Pf]);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn div(
        &mut self,
        signed: bool,
        quot: VReg,
        rem: Option<VReg>,
        src1: VReg,
        src2: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let reg = |r| VReg::Arch(ArchReg::X86(r));
        let expected = if w == 8 { None } else { Some(reg(X86Reg::Rdx)) };
        if quot != reg(X86Reg::Rax) || src1 != quot || rem != expected || !updates(flags, None)? {
            return unsupported("a division that is not DIV or IDIV");
        }
        let d = self.source(src2, w)?;
        let rax = self.lane(Reg::RAX);
        let lo = self.extract(rax, 0, w);
        let hi = if w == 8 {
            self.extract(rax, 8, 8)
        } else {
            let rdx = self.lane(Reg::RDX);
            self.extract(rdx, 0, w)
        };
        let (div, rem_op) = if signed {
            (TerOp::DivQS, TerOp::DivRS)
        } else {
            (TerOp::DivQU, TerOp::DivRU)
        };
        let q = self.ter(div, hi, lo, d);
        let r = self.ter(rem_op, hi, lo, d);
        // The quotient fits exactly if d is not 0 and q * d + r gives back the
        // dividend. For unsigned operands that is hi < d.
        let fits = if signed {
            let zero = self.eq_const(d, 0);
            let nonzero = self.not(zero);
            let product_lo = self.bin(BinOp::Mul, q, d);
            let product_hi = self.bin(BinOp::MulHiS, q, d);
            let sum_lo = self.bin(BinOp::Add, product_lo, r);
            let carry = self.bin(BinOp::Ult, sum_lo, product_lo);
            let carry = self.zext(carry, w);
            let sign = self.top(r);
            let sign = self.sext(sign, w);
            let sum_hi = self.bin(BinOp::Add, product_hi, sign);
            let sum_hi = self.bin(BinOp::Add, sum_hi, carry);
            let same_lo = self.bin(BinOp::Eq, sum_lo, lo);
            let same_hi = self.bin(BinOp::Eq, sum_hi, hi);
            let same = self.bin(BinOp::And, same_lo, same_hi);
            self.bin(BinOp::And, nonzero, same)
        } else {
            self.bin(BinOp::Ult, hi, d)
        };
        self.require(fits, Fault::DivideError);
        if w == 8 {
            let both = self.concat(r, q);
            self.write_reg(Reg::RAX, both);
        } else {
            self.write_reg(Reg::RAX, q);
            self.write_reg(Reg::RDX, r);
        }
        self.set_undefined(&[Flag::Cf, Flag::Pf, Flag::Af, Flag::Zf, Flag::Sf, Flag::Of]);
        Ok(())
    }

    /// A shift count as the processor uses it, 8 bits wide, and the bit that
    /// tells whether it is not zero.
    fn count(&mut self, amount: &SrcOperand, w: u8) -> Result<(Tmp, Tmp), LiftError> {
        let raw = self.source(amount, 8)?;
        let used = self.constant(8, if w == 64 { 0x3f } else { 0x1f });
        let n = self.bin(BinOp::And, raw, used);
        let zero = self.eq_const(n, 0);
        Ok((n, self.not(zero)))
    }

    /// OF after a shift or rotation by `n`: `defined` for a count of 1 and
    /// undefined for any other count except 0, which changes nothing.
    fn set_overflow_of_shift(
        &mut self,
        n: Tmp,
        nonzero: Tmp,
        defined: Tmp,
    ) -> Result<(), LiftError> {
        let one = self.eq_const(n, 1);
        let undefined = self.undef_flag(Flag::Of);
        let value = self.ter(TerOp::Ite, one, defined, undefined);
        self.set_flag_when(nonzero, Flag::Of, FlagRule::Bit, value)
    }

    fn shift(
        &mut self,
        kind: Shift,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let a = self.read(src, w)?;
        let (n, nonzero) = self.count(amount, w)?;
        let op = match kind {
            Shift::Left => BinOp::Shl,
            Shift::Logical => BinOp::Lshr,
            Shift::Arithmetic => BinOp::Ashr,
        };
        let by = self.resize(n, w);
        let r = self.bin(op, a, by);
        self.write(dst, r)?;
        if !updates(flags, None)? {
            return Ok(());
        }
        for (flag, rule) in [
            (Flag::Zf, FlagRule::Zero),
            (Flag::Sf, FlagRule::Sign),
            (Flag::Pf, FlagRule::Parity),
        ] {
            self.set_flag_when(nonzero, flag, rule, r)?;
        }
        let af = self.undef_flag(Flag::Af);
        self.set_flag_when(nonzero, Flag::Af, FlagRule::Bit, af)?;

        // The last bit shifted out.
        let one = self.constant(w, 1);
        let less = self.bin(BinOp::Sub, by, one);
        let before = self.bin(op, a, less);
        let out = match kind {
            Shift::Left => self.top(before),
            _ => self.extract(before, 0, 1),
        };
        // Shifting all bits of a byte or word out leaves CF undefined, unless
        // copies of the sign are shifted out.
        let carry = if w < 32 && kind != Shift::Arithmetic {
            let limit = self.constant(8, w as u64);
            let inside = self.bin(BinOp::Ult, n, limit);
            let undefined = self.undef_flag(Flag::Cf);
            self.ter(TerOp::Ite, inside, out, undefined)
        } else {
            out
        };
        self.set_flag_when(nonzero, Flag::Cf, FlagRule::Bit, carry)?;

        let sign = self.top(a);
        let overflow = match kind {
            Shift::Left => {
                let new = self.top(r);
                self.bin(BinOp::Xor, new, sign)
            }
            Shift::Logical => sign,
            Shift::Arithmetic => self.constant(1, 0),
        };
        self.set_overflow_of_shift(n, nonzero, overflow)
    }

    fn double_shift(
        &mut self,
        left: bool,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        if w == 8 {
            return unsupported("a double shift of bytes");
        }
        let (a, b) = (self.read(dst, w)?, self.read(src, w)?);
        let (n, nonzero) = self.count(amount, w)?;
        let limit = self.constant(8, w as u64);
        let over = self.bin(BinOp::Ult, limit, n);
        let by = self.resize(n, w);
        let whole = self.constant(w, w as u64);
        let rest = self.bin(BinOp::Sub, whole, by);
        let (op, back) = if left {
            (BinOp::Shl, BinOp::Lshr)
        } else {
            (BinOp::Lshr, BinOp::Shl)
        };
        let (kept, filled) = (self.bin(op, a, by), self.bin(back, b, rest));
        let mut r = self.bin(BinOp::Or, kept, filled);
        // Only a count for 16 bits can exceed the width. Then nothing about the
        // result is defined.
        let maybe_over = w == 16 && self.const_of(over) != Some(0);
        if maybe_over {
            let VReg::Arch(ArchReg::X86(reg)) = dst else {
                return unsupported("a double shift by more than 16 of a word in memory");
            };
            let reg = general(reg)?;
            let undefined = self.undef(16, Place::Reg { reg, lo: 0 });
            r = self.ter(TerOp::Ite, over, undefined, r);
        }
        self.write(dst, r)?;
        if !updates(flags, None)? {
            return Ok(());
        }
        let one = self.constant(w, 1);
        let less = self.bin(BinOp::Sub, by, one);
        let before = self.bin(op, a, less);
        let carry = if left {
            self.top(before)
        } else {
            self.extract(before, 0, 1)
        };
        let (zero, sign, parity) = (
            self.eq_const(r, 0),
            self.top(r),
            self.un(UnOp::ParityEven, r),
        );
        for (flag, value) in [
            (Flag::Zf, zero),
            (Flag::Sf, sign),
            (Flag::Pf, parity),
            (Flag::Cf, carry),
        ] {
            let undefined = self.undef_flag(flag);
            let value = self.ter(TerOp::Ite, over, undefined, value);
            self.set_flag_when(nonzero, flag, FlagRule::Bit, value)?;
        }
        let af = self.undef_flag(Flag::Af);
        self.set_flag_when(nonzero, Flag::Af, FlagRule::Bit, af)?;
        let old_sign = self.top(a);
        let changed = self.bin(BinOp::Xor, old_sign, sign);
        self.set_overflow_of_shift(n, nonzero, changed)
    }

    fn rotate(
        &mut self,
        kind: Rotate,
        dst: VReg,
        src: VReg,
        amount: &SrcOperand,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let a = self.read(src, w)?;
        let (n, nonzero) = self.count(amount, w)?;
        let through_carry = matches!(kind, Rotate::CarryLeft | Rotate::CarryRight);
        // Rotating by the number of bits that take part changes nothing.
        let turn = w + through_carry as u8;
        let by = if w >= 32 {
            n
        } else {
            let (zero, turn) = (self.constant(8, 0), self.constant(8, turn as u64));
            self.ter(TerOp::DivRU, zero, n, turn)
        };
        let old_carry = self.flag(Flag::Cf)?;
        let left = matches!(kind, Rotate::Left | Rotate::CarryLeft);
        let (op, back) = if left {
            (BinOp::Shl, BinOp::Lshr)
        } else {
            (BinOp::Lshr, BinOp::Shl)
        };
        // Counts up to `turn` fit 8 bits. All shifts are done at the width of
        // the operand, where 65 fits as well.
        let count = self.resize(by, w);
        let whole = self.constant(w, turn as u64);
        let rest = self.bin(BinOp::Sub, whole, count);
        let (one, moving) = (self.bin(op, a, count), self.bin(back, a, rest));
        let mut r = self.bin(BinOp::Or, one, moving);
        let unit = self.constant(w, 1);
        let less = self.bin(BinOp::Sub, count, unit);
        let mut carry = None;
        if through_carry {
            // The old carry enters behind the last bit. A count of 0 makes
            // `less` too large for a shift, so nothing enters.
            let c = self.zext(old_carry, w);
            let c = if left {
                c
            } else {
                let end = self.constant(w, w as u64 - 1);
                self.bin(BinOp::Shl, c, end)
            };
            let entering = self.bin(op, c, less);
            r = self.bin(BinOp::Or, r, entering);
            let before = self.bin(op, a, less);
            let out = if left {
                self.top(before)
            } else {
                self.extract(before, 0, 1)
            };
            let still = self.eq_const(by, 0);
            carry = Some(self.ter(TerOp::Ite, still, old_carry, out));
        }
        self.write(dst, r)?;
        if !updates(flags, Some(FlagSet::CF.union(FlagSet::OF)))? {
            return Ok(());
        }
        let top = self.top(r);
        let carry = match (carry, left) {
            (Some(carry), _) => carry,
            (None, true) => self.extract(r, 0, 1),
            (None, false) => top,
        };
        self.set_flag_when(nonzero, Flag::Cf, FlagRule::Bit, carry)?;
        let overflow = if left {
            self.bin(BinOp::Xor, top, carry)
        } else {
            let next = self.extract(r, w - 2, 1);
            self.bin(BinOp::Xor, top, next)
        };
        self.set_overflow_of_shift(n, nonzero, overflow)
    }

    fn bit_test(
        &mut self,
        kind: BitTest,
        dst: Option<VReg>,
        src: VReg,
        index: &SrcOperand,
        width: OpWidth,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let (a, index) = (self.read(src, w)?, self.source(index, w)?);
        let used = self.constant(w, w as u64 - 1);
        let at = self.bin(BinOp::And, index, used);
        let moved = self.bin(BinOp::Lshr, a, at);
        let bit = self.extract(moved, 0, 1);
        if let Some(dst) = dst {
            let one = self.constant(w, 1);
            let place = self.bin(BinOp::Shl, one, at);
            let r = match kind {
                BitTest::Keep => a,
                BitTest::Set => self.bin(BinOp::Or, a, place),
                BitTest::Reset => {
                    let others = self.not(place);
                    self.bin(BinOp::And, a, others)
                }
                BitTest::Complement => self.bin(BinOp::Xor, a, place),
            };
            self.write(dst, r)?;
        }
        self.set_flag(Flag::Cf, FlagRule::Bit, bit);
        self.set_undefined(&[Flag::Of, Flag::Sf, Flag::Af, Flag::Pf]);
        Ok(())
    }

    fn bit_scan(
        &mut self,
        op: UnOp,
        dst: VReg,
        src: VReg,
        width: OpWidth,
        flags: FlagUpdate,
    ) -> Result<(), LiftError> {
        let w = bits(width)?;
        let VReg::Arch(ArchReg::X86(reg)) = dst else {
            return unsupported("a bit scan into something other than a register");
        };
        let reg = general(reg)?;
        let a = self.read(src, w)?;
        let zero = self.eq_const(a, 0);
        let mut found = self.un(op, a);
        if op == UnOp::Clz {
            let last = self.constant(w, w as u64 - 1);
            found = self.bin(BinOp::Sub, last, found);
        }
        // Without a set bit the destination is undefined, as far as it would
        // have been written.
        let r = if w == 16 {
            let undefined = self.undef(16, Place::Reg { reg, lo: 0 });
            self.ter(TerOp::Ite, zero, undefined, found)
        } else {
            let undefined = self.undef(64, Place::Reg { reg, lo: 0 });
            let found = self.zext(found, 64);
            self.ter(TerOp::Ite, zero, undefined, found)
        };
        self.write_reg(reg, r);
        if updates(flags, Some(FlagSet::ZF))? {
            self.set_flag(Flag::Zf, FlagRule::Zero, a);
            self.set_undefined(&[Flag::Cf, Flag::Of, Flag::Sf, Flag::Af, Flag::Pf]);
        }
        Ok(())
    }

    /// If the condition is false, nothing is written, not even the upper half
    /// of a 32-bit destination. RAX adds an extension where CMOV needs one.
    fn conditional_move(
        &mut self,
        dst: VReg,
        src: VReg,
        cond: Condition,
        width: OpWidth,
    ) -> Result<(), LiftError> {
        let VReg::Arch(ArchReg::X86(reg)) = dst else {
            return unsupported("a conditional move into something other than a register");
        };
        let reg = general(reg)?;
        let value = self.read(src, bits(width)?)?;
        let cond = self.condition(cond)?;
        let old = self.lane(reg);
        let new = self.merged(reg, value);
        let r = self.ter(TerOp::Ite, cond, new, old);
        self.set_lane(reg, r);
        Ok(())
    }

    fn extended_operand(
        &mut self,
        src: VReg,
        from: OpWidth,
        high_byte: bool,
    ) -> Result<Tmp, LiftError> {
        let w = bits(from)?;
        if !high_byte {
            return self.read(src, w);
        }
        if w != 8 {
            return unsupported("a high-byte operand wider than a byte");
        }
        let lane = self.read(src, 64)?;
        Ok(self.extract(lane, 8, 8))
    }
}

fn is_word(elem: VecElementType) -> bool {
    matches!(elem, VecElementType::F64 | VecElementType::I64)
}

const TRAP: u64 = 1 << 8;
const ALIGNMENT_CHECK: u64 = 1 << 18;
/// RF, which POPF clears.
const RESUME: u64 = 1 << 16;
/// RF and VM, which PUSHF does not show.
const RESUME_AND_VM: u64 = 3 << 16;
/// What a program can change with POPF besides the bits of [`Flag`]: TF, NT, AC
/// and ID.
const USER_FLAGS: u64 = TRAP | 1 << 14 | ALIGNMENT_CHECK | 1 << 21;

/// Addresses and control flow.
impl Build {
    /// A 64-bit linear address.
    fn address(&mut self, addr: &Address) -> Result<Tmp, LiftError> {
        match addr {
            // The offset wraps at 32 bits. A segment base is added after that.
            Address::X86Addr32(inner) => {
                let (segment, offset) = self.offset(inner)?;
                let low = self.extract(offset, 0, 32);
                let offset = self.zext(low, 64);
                self.in_segment(segment, offset)
            }
            _ => {
                let (segment, offset) = self.offset(addr)?;
                self.in_segment(segment, offset)
            }
        }
    }

    fn in_segment(&mut self, segment: Option<Reg>, offset: Tmp) -> Result<Tmp, LiftError> {
        Ok(match segment {
            None => offset,
            Some(base) => {
                let base = self.lane(base);
                self.bin(BinOp::Add, base, offset)
            }
        })
    }

    /// Segment base and 64-bit offset.
    fn offset(&mut self, addr: &Address) -> Result<(Option<Reg>, Tmp), LiftError> {
        Ok(match *addr {
            Address::Direct(base) => (None, self.read(base, 64)?),
            Address::BaseOffset { base, offset, .. } => {
                (None, self.sib(Some(base), None, 1, offset)?)
            }
            Address::BaseIndexScale {
                base,
                index,
                scale,
                disp,
                ..
            } => (None, self.sib(base, Some(index), scale, disp as i64)?),
            Address::PcRel { offset, base, .. } => {
                let base = base.unwrap_or(self.pc);
                (None, self.constant(64, base.wrapping_add(offset as u64)))
            }
            Address::Absolute(a) => (None, self.constant(64, a)),
            Address::SegmentRel {
                segment,
                base,
                index,
                scale,
                disp,
            } => {
                let segment = match segment {
                    VReg::Arch(ArchReg::X86(X86Reg::FsBase)) => Reg::FS_BASE,
                    VReg::Arch(ArchReg::X86(X86Reg::GsBase)) => Reg::GS_BASE,
                    _ => return unsupported(format!("segment {segment:?}")),
                };
                (Some(segment), self.sib(base, index, scale, disp)?)
            }
            _ => return unsupported(format!("address {addr:?}")),
        })
    }

    fn sib(
        &mut self,
        base: Option<VReg>,
        index: Option<VReg>,
        scale: u8,
        disp: i64,
    ) -> Result<Tmp, LiftError> {
        let mut sum = self.constant(64, 0);
        if let Some(base) = base {
            sum = self.read(base, 64)?;
        }
        if let Some(index) = index {
            if !matches!(scale, 1 | 2 | 4 | 8) {
                return unsupported(format!("address scale {scale}"));
            }
            let index = self.read(index, 64)?;
            let by = self.constant(64, scale.trailing_zeros() as u64);
            let index = self.bin(BinOp::Shl, index, by);
            sum = self.bin(BinOp::Add, sum, index);
        }
        let disp = self.constant(64, disp as u64);
        Ok(self.bin(BinOp::Add, sum, disp))
    }

    fn pointer_bytes(&self) -> u8 {
        match self.isa {
            Isa::I386 => 4,
            Isa::X86_64 | Isa::Aarch64 => 8,
        }
    }

    fn load_target(&mut self, addr: &Address) -> Result<Tmp, LiftError> {
        let address = self.address(addr)?;
        let target = self.load(address, self.pointer_bytes());

        Ok(self.zext(target, 64))
    }

    fn push_return_address(&mut self) {
        let bytes = self.pointer_bytes();
        let bits = bytes * 8;
        let stack = self.lane(Reg::RSP);
        let stack = self.resize(stack, bits);
        let delta = self.constant(bits, u64::from(bytes));
        let updated = self.bin(BinOp::Sub, stack, delta);
        let address = self.zext(updated, 64);
        let back = self.constant(bits, self.next & mask(bits));

        self.store(address, back);
        self.set_lane(Reg::RSP, address);
    }

    fn flow(&mut self, ops: &[SmirOp], flow: &ControlFlow) -> Result<(Flow, bool), LiftError> {
        let indirect = |target, kind| Flow::Indirect { target, kind };
        Ok(match flow {
            ControlFlow::Fallthrough | ControlFlow::NextInsn => (Flow::Next, false),
            ControlFlow::Branch { target } | ControlFlow::DirectBranch(target) => {
                (Flow::Jump { target: *target }, false)
            }
            ControlFlow::CondBranch {
                cond,
                target,
                fallthrough,
            } => {
                if *fallthrough != self.next {
                    return unsupported("a branch that does not fall through");
                }
                let cond = self.condition(*cond)?;
                (
                    Flow::Branch {
                        cond,
                        taken: *target,
                    },
                    false,
                )
            }
            ControlFlow::IndirectBranch { target } => {
                let target = self.read(*target, 64)?;
                (indirect(target, Transfer::Jump), false)
            }
            ControlFlow::IndirectBranchMem { addr } => {
                let target = self.load_target(addr)?;

                (indirect(target, Transfer::Jump), false)
            }
            ControlFlow::Call { target } => {
                let flow = match target {
                    CallTarget::GuestAddr(target) => Flow::Jump { target: *target },
                    CallTarget::Indirect(target) => {
                        let target = self.read(*target, 64)?;
                        indirect(target, Transfer::Call)
                    }
                    CallTarget::IndirectMem(addr) => {
                        let target = self.load_target(addr)?;

                        indirect(target, Transfer::Call)
                    }
                    _ => return unsupported(format!("call target {target:?}")),
                };
                // SMIR does not mention the return address.
                self.push_return_address();

                (flow, true)
            }
            ControlFlow::Return => {
                // The first operation loads the target.
                let Some(OpKind::Load {
                    dst: target @ VReg::Virtual(_),
                    width,
                    ..
                }) = ops.first().map(|op| &op.kind)
                else {
                    return unsupported("a return that does not load its target first");
                };

                if size(*width)? != self.pointer_bytes() {
                    return unsupported("return address width differs from execution mode");
                }

                let target = self.read(*target, 64)?;

                (indirect(target, Transfer::Return), false)
            }
            other => return unsupported(format!("control flow {}", operation_name(other))),
        })
    }

    /// Write the registers and flags, drop what nothing uses and number the
    /// temporaries without gaps.
    fn finish(mut self, bytes: [u8; 15], len: u8, flow: Flow, is_call: bool) -> Micro {
        for (n, written) in self.lanes.written.into_iter().enumerate() {
            if !written {
                continue;
            }
            let reg = Reg(n as u16);
            let src = self.lanes.value[n].expect("a written register has a value");
            if !matches!(self.def(src), Uop::Get { reg: same, .. } if same == reg) {
                self.ops.push(Uop::Set { reg, src });
            }
        }
        for flag in Flag::ALL {
            if let FlagNow::New { rule, w, a, b, c } = self.flags[flag as usize] {
                let w = if rule == FlagRule::Bit { 1 } else { w };
                self.ops.push(Uop::SetFlag {
                    flag,
                    rule,
                    w,
                    a,
                    b,
                    c,
                });
            }
        }
        let mut flow = flow;
        let mut used = vec![false; self.tmps.len()];
        match flow {
            Flow::Branch { cond: t, .. } | Flow::Indirect { target: t, .. } => {
                used[t as usize] = true;
            }
            Flow::Next | Flow::Jump { .. } => {}
        }
        let mut keep = vec![true; self.ops.len()];
        for (at, op) in self.ops.iter_mut().enumerate().rev() {
            let mut dst = None;
            visit(op, &mut |t, is_dst| {
                if is_dst {
                    dst = Some(*t);
                }
            });
            // A load is part of what the instruction does, used or not.
            if let (Some(t), false) = (dst, matches!(op, Uop::Load { .. }))
                && !used[t as usize]
            {
                keep[at] = false;
                continue;
            }
            visit(op, &mut |t, is_dst| {
                if !is_dst {
                    used[*t as usize] = true;
                }
            });
        }
        let mut number = vec![0; self.tmps.len()];
        let mut tmps = 0;
        let mut ops = Vec::with_capacity(self.ops.len());
        for (at, op) in self.ops.iter_mut().enumerate() {
            if !keep[at] {
                continue;
            }
            visit(op, &mut |t, is_dst| {
                if is_dst {
                    number[*t as usize] = tmps;
                    tmps += 1;
                }
                *t = number[*t as usize];
            });
            ops.push(*op);
        }
        match &mut flow {
            Flow::Branch { cond: t, .. } | Flow::Indirect { target: t, .. } => {
                *t = number[*t as usize];
            }
            Flow::Next | Flow::Jump { .. } => {}
        }
        Micro {
            pc: self.pc,
            bytes,
            len,
            ops: ops.into(),
            flow,
            tmps,
            is_call,
        }
    }
}

/// Call `f` on every temporary an operation uses and then on the one it
/// defines, which `f` is told. Flag operands that a rule does not use are 0 and
/// are left out.
fn visit(op: &mut Uop, f: &mut dyn FnMut(&mut Tmp, bool)) {
    match op {
        Uop::Const { dst, .. }
        | Uop::Get { dst, .. }
        | Uop::GetFlag { dst, .. }
        | Uop::Undef { dst, .. }
        | Uop::External { dst, .. } => f(dst, true),
        Uop::Set { src, .. } | Uop::Pin { src, .. } => f(src, false),
        Uop::SetFlag { rule, a, b, c, .. } => {
            f(a, false);
            match rule {
                FlagRule::Bit | FlagRule::Zero | FlagRule::Sign | FlagRule::Parity => {}
                FlagRule::AddCarry
                | FlagRule::SubBorrow
                | FlagRule::AddOverflow
                | FlagRule::SubOverflow
                | FlagRule::HalfCarry => {
                    f(b, false);
                    f(c, false);
                }
            }
        }
        Uop::Un { dst, a, .. }
        | Uop::Extract { dst, a, .. }
        | Uop::Zext { dst, a, .. }
        | Uop::Sext { dst, a, .. } => {
            f(a, false);
            f(dst, true);
        }
        Uop::Bin { dst, a, b, .. } | Uop::Polynomial { dst, a, b, .. } => {
            f(a, false);
            f(b, false);
            f(dst, true);
        }
        Uop::Ter { dst, a, b, c, .. } => {
            f(a, false);
            f(b, false);
            f(c, false);
            f(dst, true);
        }
        Uop::Concat { dst, hi, lo, .. } => {
            f(hi, false);
            f(lo, false);
            f(dst, true);
        }
        Uop::Sign {
            dst,
            data,
            modifier,
            ..
        } => {
            f(data, false);
            f(modifier, false);
            f(dst, true);
        }
        Uop::Float {
            dst,
            op,
            format,
            mode,
            a,
            b,
            c,
        }
        | Uop::Raised {
            dst,
            op,
            format,
            mode,
            a,
            b,
            c,
        } => {
            f(mode, false);

            for (operand, w) in [a, b, c].into_iter().zip(op.operand_widths(*format)) {
                if w > 0 {
                    f(operand, false);
                }
            }

            f(dst, true);
        }
        Uop::Load {
            dst, addr, active, ..
        } => {
            if let Some(bit) = active {
                f(bit, false);
            }
            f(addr, false);
            f(dst, true);
        }
        Uop::Store {
            addr, src, active, ..
        } => {
            if let Some(bit) = active {
                f(bit, false);
            }
            f(addr, false);
            f(src, false);
        }
        Uop::Require { cond, .. } => f(cond, false),
    }
}
