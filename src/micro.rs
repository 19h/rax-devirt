//! The closed instruction set that SMIR is translated into.
//!
//! SMIR operations leave part of an instruction's meaning to their reader: the
//! return address a CALL pushes, the target of a RET, the merge rule for
//! partial registers, the byte lane named by an encoding hint, the flags the
//! architecture leaves undefined. `lift` resolves all of that, so a [`Micro`]
//! program states every effect explicitly and has no other reading.
//!
//! Temporaries are assigned once. Architectural state is read with
//! [`Uop::Get`] and [`Uop::GetFlag`] and written with [`Uop::Set`],
//! [`Uop::SetFlag`] and [`Uop::Store`]. Operations execute in order, so a read
//! after a write sees the new value. An instruction that faults changes
//! nothing, so every [`Uop::Require`] comes before the first write.
//!
//! A result the architecture leaves undefined has one meaning everywhere: it
//! is an unknown value, made by [`Uop::Undef`]. A concrete run fills it with
//! the bits the executor happened to produce, so that the run can go on beside
//! the executor. A term never relies on those bits: there the value is a free
//! variable of kind [`crate::term::LeafKind::Undefined`]. Because it is an
//! ordinary operand, "undefined unless the shift count is zero" is written with
//! [`TerOp::Ite`] like any other condition.

use crate::environment::KeyName;
use crate::float::{FloatOp, Format};
use crate::polynomial::PolynomialOp;
use crate::word::{BinOp, FlagRule, TerOp, UnOp};
use serde::Serialize;
use std::ops::Range;

/// A temporary of one instruction, numbered from 0.
pub type Tmp = u16;

/// Bytes of the longest instruction of any family.
pub const LONGEST_INSTRUCTION: usize = 15;

/// Instruction sets with the same registers and flags.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Family {
    /// i386 and x86-64.
    #[default]
    X86,
    Aarch64,
}

impl Family {
    /// The name in texts for people.
    pub const fn name(self) -> &'static str {
        match self {
            Family::X86 => "x86",
            Family::Aarch64 => "AArch64",
        }
    }

    /// Bytes of the longest instruction.
    pub const fn longest_instruction(self) -> usize {
        match self {
            Family::X86 => LONGEST_INSTRUCTION,
            Family::Aarch64 => 4,
        }
    }

    /// End of the addresses that a program can have.
    pub const fn address_end(self) -> u64 {
        match self {
            Family::X86 => 1 << 47,
            Family::Aarch64 => 1 << 48,
        }
    }

    /// The register that points to the stack.
    pub const fn stack_pointer(self) -> Reg {
        match self {
            Family::X86 => Reg::RSP,
            Family::Aarch64 => Reg::SP,
        }
    }

    /// The flags that are tracked one by one.
    pub const fn flags(self) -> &'static [Flag] {
        match self {
            Family::X86 => &Flag::X86,
            Family::Aarch64 => &Flag::AARCH64,
        }
    }

    /// The numbers of the registers.
    pub const fn lanes(self) -> Range<usize> {
        let first_of_aarch64 = Reg::x(0).0 as usize;

        match self {
            Family::X86 => 0..first_of_aarch64,
            Family::Aarch64 => first_of_aarch64..Reg::COUNT,
        }
    }

    /// Every lane of the architectural state.
    pub fn registers(self) -> impl Iterator<Item = Reg> + Clone {
        self.lanes().map(|n| Reg(n as u16))
    }
}

/// A 64-bit lane of architectural state.
///
/// Of x86, general registers are 0 to 15 in encoding order, and XMM register
/// `n` occupies two lanes, low then high. The registers of AArch64 follow
/// after those of x86: X0 to X30, the stack pointer, two lanes for each SIMD
/// register, and the system registers that a program can see. A state has only
/// the lanes of its [`Family`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Reg(pub u16);

impl Reg {
    pub const RAX: Reg = Reg(0);
    pub const RCX: Reg = Reg(1);
    pub const RDX: Reg = Reg(2);
    pub const RBX: Reg = Reg(3);
    pub const RSP: Reg = Reg(4);
    pub const RBP: Reg = Reg(5);
    pub const RSI: Reg = Reg(6);
    pub const RDI: Reg = Reg(7);
    pub const FS_BASE: Reg = Reg(48);
    pub const GS_BASE: Reg = Reg(49);
    /// RFLAGS with the seven bits of [`Flag::X86`] cleared.
    pub const SYSTEM_FLAGS: Reg = Reg(50);
    pub const SP: Reg = Reg(82);
    pub const TPIDR_EL0: Reg = Reg(147);
    pub const FPCR: Reg = Reg(148);
    pub const FPSR: Reg = Reg(149);
    /// The thread pointer that a program can only read.
    pub const TPIDRRO_EL0: Reg = Reg(150);
    /// Bit 24, as MRS shows it, is set while the time that an instruction takes
    /// must not depend on data.
    pub const DIT: Reg = Reg(151);
    /// What an exclusive load has marked: its address, and its size in bytes
    /// from bit 56 up. 0 if nothing is marked.
    pub const EXCLUSIVE: Reg = Reg(152);
    pub const FFR: Reg = Reg(169);
    pub const SVCR: Reg = Reg(234);
    pub const MODE: Reg = Reg(267);
    pub const DAIF: Reg = Reg(268);
    pub const COUNT: usize = 291;

    /// Inactive stack. The current stack is always in SP.
    pub const fn stack(el: u8) -> Reg {
        assert!(el <= 3);

        Reg(269 + el as u16)
    }

    pub const fn bank(el: u8, index: u8) -> Reg {
        assert!(el >= 1 && el <= 3 && index < 6);

        Reg(273 + 6 * (el - 1) as u16 + index as u16)
    }

    /// Word of a scalable vector. Its first two words alias Vn.
    pub const fn z(n: u8, lane: u8) -> Reg {
        assert!(n < 32 && lane < 4);
        if lane < 2 {
            return Self::v(n, lane);
        }

        Reg(170 + 2 * n as u16 + (lane - 2) as u16)
    }

    /// One half of a 128-bit horizontal ZA row.
    pub const fn za(row: u8, half: u8) -> Reg {
        assert!(row < 16 && half < 2);

        Reg(235 + 2 * row as u16 + half as u16)
    }

    /// Predicate register, with one active bit per vector byte.
    pub const fn predicate(n: u8) -> Reg {
        assert!(n < 16);

        Reg(153 + n as u16)
    }

    pub const fn gpr(n: u8) -> Reg {
        assert!(n < 16);
        Reg(n as u16)
    }

    /// One of the general registers X0 to X30.
    pub const fn x(n: u8) -> Reg {
        assert!(n < 31);
        Reg(51 + n as u16)
    }

    /// Lane 0 or 1 of a SIMD register of AArch64.
    pub const fn v(n: u8, lane: u8) -> Reg {
        assert!(n < 32 && lane < 2);
        Reg(83 + 2 * n as u16 + lane as u16)
    }

    /// Lane 0 or 1 of an XMM register.
    pub const fn xmm(n: u8, lane: u8) -> Reg {
        assert!(n < 16 && lane < 2);
        Reg(16 + 2 * n as u16 + lane as u16)
    }

    /// True for a general register of x86.
    pub const fn is_gpr(self) -> bool {
        self.0 < 16
    }

    pub const fn family(self) -> Family {
        if self.0 < Reg::x(0).0 {
            Family::X86
        } else {
            Family::Aarch64
        }
    }

    pub fn from_name(name: &str) -> Option<Reg> {
        if let Some(vector) = name.strip_prefix(['z', 'Z'])
            && vector.starts_with(|c: char| c.is_ascii_digit())
            && (vector.ends_with(".0") || vector.ends_with(".1"))
        {
            return Self::from_name(&format!("v{vector}"));
        }

        (0..Reg::COUNT as u16)
            .map(Reg)
            .find(|r| r.to_string().eq_ignore_ascii_case(name))
    }
}

const GPR: [&str; 16] = [
    "rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13",
    "r14", "r15",
];

impl std::fmt::Display for Reg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self.0 {
            n @ 0..=15 => f.write_str(GPR[n as usize]),
            n @ 16..=47 => write!(f, "xmm{}.{}", (n - 16) / 2, (n - 16) % 2),
            48 => f.write_str("fs_base"),
            49 => f.write_str("gs_base"),
            50 => f.write_str("system_flags"),
            n @ 51..=81 => write!(f, "x{}", n - 51),
            82 => f.write_str("sp"),
            n @ 83..=146 => write!(f, "v{}.{}", (n - 83) / 2, (n - 83) % 2),
            147 => f.write_str("tpidr_el0"),
            148 => f.write_str("fpcr"),
            149 => f.write_str("fpsr"),
            150 => f.write_str("tpidrro_el0"),
            151 => f.write_str("dit"),
            152 => f.write_str("exclusive"),
            n @ 153..=168 => write!(f, "p{}", n - 153),
            169 => f.write_str("ffr"),
            n @ 170..=233 => write!(f, "z{}.{}", (n - 170) / 2, 2 + (n - 170) % 2),
            234 => f.write_str("svcr"),
            n @ 235..=266 => write!(f, "za{}.{}", (n - 235) / 2, (n - 235) % 2),
            267 => f.write_str("mode"),
            268 => f.write_str("daif"),
            n @ 269..=272 => write!(f, "sp_el{}", n - 269),
            n @ 273..=290 => {
                let names = ["elr", "spsr", "esr", "vbar", "far", "tpidr"];
                let name = names[usize::from(n - 273) % 6];

                write!(f, "{name}_el{}", 1 + (n - 273) / 6)
            }
            n => write!(f, "reg{n}"),
        }
    }
}

impl std::fmt::Debug for Reg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

/// A flag that is tracked on its own. The last four are those of AArch64.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[repr(u8)]
pub enum Flag {
    Cf,
    Pf,
    Af,
    Zf,
    Sf,
    Df,
    Of,
    N,
    Z,
    /// Set by a subtraction that does not borrow, unlike `Cf`.
    C,
    V,
}

impl Flag {
    /// The flags of every family.
    pub const ALL: [Flag; 11] = [
        Flag::Cf,
        Flag::Pf,
        Flag::Af,
        Flag::Zf,
        Flag::Sf,
        Flag::Df,
        Flag::Of,
        Flag::N,
        Flag::Z,
        Flag::C,
        Flag::V,
    ];

    pub const X86: [Flag; 7] = [
        Flag::Cf,
        Flag::Pf,
        Flag::Af,
        Flag::Zf,
        Flag::Sf,
        Flag::Df,
        Flag::Of,
    ];

    pub const AARCH64: [Flag; 4] = [Flag::N, Flag::Z, Flag::C, Flag::V];

    /// Position in RFLAGS, or in PSTATE for a flag of AArch64.
    pub const fn bit(self) -> u8 {
        match self {
            Flag::Cf => 0,
            Flag::Pf => 2,
            Flag::Af => 4,
            Flag::Zf => 6,
            Flag::Sf => 7,
            Flag::Df => 10,
            Flag::Of => 11,
            Flag::N => 31,
            Flag::Z => 30,
            Flag::C => 29,
            Flag::V => 28,
        }
    }

    /// The seven tracked bits of RFLAGS.
    pub const RFLAGS_MASK: u64 = 0xcd5;

    /// The condition flags of PSTATE.
    pub const NZCV_MASK: u64 = 0xf000_0000;
}

/// A value the instruction takes from outside the modelled state.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum External {
    /// Low half of the time-stamp counter.
    TscLo,
    /// High half of the time-stamp counter.
    TscHi,
    CpuidEax,
    CpuidEbx,
    CpuidEcx,
    CpuidEdx,
    /// The system counter of AArch64, read into this register.
    Counter(Reg),
}

impl External {
    /// Register that holds the value after the instruction has executed.
    pub const fn register(self) -> Reg {
        match self {
            External::TscLo | External::CpuidEax => Reg::RAX,
            External::TscHi | External::CpuidEdx => Reg::RDX,
            External::CpuidEbx => Reg::RBX,
            External::CpuidEcx => Reg::RCX,
            External::Counter(register) => register,
        }
    }

    /// Bits of the value.
    pub const fn width(self) -> u8 {
        match self {
            External::Counter(_) => 64,
            _ => 32,
        }
    }

    /// True for a clock, which has another value at every read.
    pub const fn is_time(self) -> bool {
        matches!(
            self,
            External::TscLo | External::TscHi | External::Counter(_)
        )
    }
}

/// The part of the state after an instruction that an undefined value ends up
/// in. A concrete run reads the executor's choice from there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Place {
    /// One bit wide.
    Flag(Flag),
    /// The lane from bit `lo` up.
    Reg { reg: Reg, lo: u8 },
}

/// Why an instruction would fault instead of completing.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Fault {
    /// Division by zero, or a quotient that does not fit.
    DivideError,
    /// A memory operand that must be aligned is not.
    Misaligned,
    /// A near transfer to an address whose upper 17 bits differ. The processor
    /// leaves everything as it was, RAX fails one instruction later.
    NonCanonical,
    /// POPF sets AC. That is no fault, but every misaligned access after it
    /// would be one, which neither RAX nor a translation models.
    AlignmentCheck,
    /// POPF sets TF. That is no fault either, but the program is interrupted
    /// after the instruction that follows.
    SingleStep,
    /// An AArch64 load or store starts from a stack pointer that 16 does not
    /// divide.
    StackAlignment,
    /// A branch of AArch64 to an address that 4 does not divide. RAX fails one
    /// instruction later.
    PcAlignment,
    /// An exclusive store of AArch64 to other bytes than the exclusive load
    /// before it has marked. Whether it stores is up to the processor.
    ExclusiveMismatch,
    /// A pointer of AArch64 that is authenticated does not carry the signature
    /// that belongs to it.
    BadSignature,
    /// Logical and allocation tags differ on a data access.
    TagMismatch,
    /// A matrix instruction requires ZA or streaming mode.
    StreamingState,
    ExceptionLevel,
}

/// One operation. Widths are in bits, memory sizes in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Uop {
    /// `dst = value`, a canonical word of width `w`.
    Const {
        dst: Tmp,
        w: u8,
        value: u64,
    },
    /// `dst` = the full 64-bit lane.
    Get {
        dst: Tmp,
        reg: Reg,
    },
    /// Replace the full 64-bit lane.
    Set {
        reg: Reg,
        src: Tmp,
    },
    /// `dst` = the flag, width 1.
    GetFlag {
        dst: Tmp,
        flag: Flag,
    },
    /// Define a flag by rule. Operands a rule does not use are 0.
    SetFlag {
        flag: Flag,
        rule: FlagRule,
        w: u8,
        a: Tmp,
        b: Tmp,
        c: Tmp,
    },
    /// `dst` = a `w`-bit value that the architecture leaves undefined.
    ///
    /// `place` names where the executor left its own choice. If the value is
    /// used under a condition and the condition is false, `place` holds
    /// something else, and nothing depends on `dst`.
    Undef {
        dst: Tmp,
        w: u8,
        place: Place,
    },
    Un {
        op: UnOp,
        w: u8,
        dst: Tmp,
        a: Tmp,
    },
    Bin {
        op: BinOp,
        w: u8,
        dst: Tmp,
        a: Tmp,
        b: Tmp,
    },
    Ter {
        op: TerOp,
        w: u8,
        dst: Tmp,
        a: Tmp,
        b: Tmp,
        c: Tmp,
    },
    /// Bits `lo .. lo + w` of the `from`-bit word `a`.
    Extract {
        dst: Tmp,
        a: Tmp,
        from: u8,
        lo: u8,
        w: u8,
    },
    /// `hi_w`-bit word `hi` above `lo_w`-bit word `lo`; total at most 64 bits.
    Concat {
        dst: Tmp,
        hi: Tmp,
        hi_w: u8,
        lo: Tmp,
        lo_w: u8,
    },
    /// Zero-extend from `from` to `to` bits.
    Zext {
        dst: Tmp,
        a: Tmp,
        from: u8,
        to: u8,
    },
    /// Sign-extend from `from` to `to` bits.
    Sext {
        dst: Tmp,
        a: Tmp,
        from: u8,
        to: u8,
    },
    /// `dst` = the hash of two 64-bit words, which signatures are made of. The
    /// key with this name must be one that the image of the program has. See
    /// [`crate::signature`].
    Sign {
        dst: Tmp,
        key: KeyName,
        data: Tmp,
        modifier: Tmp,
    },
    /// `dst` = the word that a floating-point operation computes.
    ///
    /// `mode` has the eight bits of a [`Mode`](crate::float::Mode). A term is
    /// only for the mode of this run, so there is a [`Uop::Pin`] of it before.
    /// Operands that the operation does not use are 0.
    Float {
        dst: Tmp,
        op: FloatOp,
        format: Format,
        mode: Tmp,
        a: Tmp,
        b: Tmp,
        c: Tmp,
    },
    /// `dst` = the exceptions that the same operation notes in FPSR, eight bits
    /// wide.
    Raised {
        dst: Tmp,
        op: FloatOp,
        format: Format,
        mode: Tmp,
        a: Tmp,
        b: Tmp,
        c: Tmp,
    },
    /// Arithmetic without carries, or a step of AES. An operation on one word
    /// has it as both operands. See [`crate::polynomial`].
    Polynomial {
        op: PolynomialOp,
        w: u8,
        dst: Tmp,
        a: Tmp,
        b: Tmp,
    },
    /// Little-endian load of 1, 2, 4 or 8 bytes from a 64-bit linear address.
    Load {
        dst: Tmp,
        addr: Tmp,
        size: u8,
        /// A false predicate yields zero without inspecting memory.
        active: Option<Tmp>,
    },
    /// Little-endian store of 1, 2, 4 or 8 bytes.
    Store {
        addr: Tmp,
        src: Tmp,
        size: u8,
        /// A false predicate suppresses the entire access.
        active: Option<Tmp>,
    },
    /// The instruction completes only if the one-bit word `cond` is 1.
    Require {
        cond: Tmp,
        fault: Fault,
    },
    /// The rest of the instruction describes it only for the value that `src`
    /// has in this run. If `src` depends on an input, that is a constraint on
    /// the run and has to be recorded. CPUID pins the leaf it was asked for, and
    /// a floating-point instruction the way of rounding.
    Pin {
        src: Tmp,
        w: u8,
    },
    /// A word taken from the executor, as wide as [`External::width`] says.
    External {
        dst: Tmp,
        what: External,
    },
}

impl Uop {
    /// True if the operation changes architectural state.
    pub const fn writes(&self) -> bool {
        matches!(
            self,
            Uop::Set { .. } | Uop::SetFlag { .. } | Uop::Store { .. }
        )
    }
}

/// Where control goes after the instruction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Flow {
    /// To the next instruction.
    Next,
    /// To a fixed address.
    Jump { target: u64 },
    /// To `taken` if the one-bit word `cond` is 1, else to the next instruction.
    Branch { cond: Tmp, taken: u64 },
    /// To the address in a 64-bit temporary.
    Indirect { target: Tmp, kind: Transfer },
}

/// What kind of instruction performed an indirect transfer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Transfer {
    Jump,
    Call,
    Return,
}

/// One translated instruction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Micro {
    pub pc: u64,
    /// Instruction bytes; only the first `len` are part of the instruction.
    pub bytes: [u8; LONGEST_INSTRUCTION],
    pub len: u8,
    pub ops: Box<[Uop]>,
    pub flow: Flow,
    /// Number of temporaries used.
    pub tmps: u16,
    /// True for a call, direct or indirect.
    pub is_call: bool,
}

impl Micro {
    pub fn next_pc(&self) -> u64 {
        self.pc.wrapping_add(self.len as u64)
    }

    pub fn code(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }
}

/// A violation of the rules a [`Micro`] program must follow.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("operation {index}: {what}")]
pub struct Malformed {
    pub index: usize,
    pub what: &'static str,
}

impl Micro {
    /// Check widths, single assignment, definition before use, and that nothing
    /// can fault after a write.
    ///
    /// The translator calls this on everything it produces, so later stages
    /// can rely on it.
    pub fn check(&self) -> Result<(), Malformed> {
        let mut width: Vec<u8> = vec![0; self.tmps as usize];
        let mut pinned: Vec<Tmp> = Vec::new();
        let mut written = false;
        if !(1..=15).contains(&self.len) {
            return Err(Malformed {
                index: 0,
                what: "instruction length outside 1..=15",
            });
        }
        for (index, op) in self.ops.iter().enumerate() {
            let bad = |what| Malformed { index, what };
            let wants = |width: &[u8], t: Tmp, w: u8| match width.get(t as usize) {
                None => Err(bad("temporary out of range")),
                Some(0) => Err(bad("temporary used before it is defined")),
                Some(&have) if have != w => Err(bad("operand width mismatch")),
                Some(_) => Ok(()),
            };
            let valid = |w: u8| {
                if (1..=64).contains(&w) {
                    Ok(())
                } else {
                    Err(bad("width outside 1..=64"))
                }
            };
            let memory = |size: u8| {
                if matches!(size, 1 | 2 | 4 | 8) {
                    Ok(())
                } else {
                    Err(bad("memory size must be 1, 2, 4 or 8"))
                }
            };
            let def = match *op {
                Uop::Const { dst, w, value } => {
                    valid(w)?;
                    if value & !crate::word::mask(w) != 0 {
                        return Err(bad("constant wider than its width"));
                    }
                    Some((dst, w))
                }
                Uop::Get { dst, reg } => {
                    if reg.0 as usize >= Reg::COUNT {
                        return Err(bad("register out of range"));
                    }
                    Some((dst, 64))
                }
                Uop::Set { reg, src } => {
                    if reg.0 as usize >= Reg::COUNT {
                        return Err(bad("register out of range"));
                    }
                    wants(&width, src, 64)?;
                    None
                }
                Uop::GetFlag { dst, .. } => Some((dst, 1)),
                Uop::SetFlag {
                    rule, w, a, b, c, ..
                } => {
                    valid(w)?;
                    let (wa, wb, wc) = match rule {
                        FlagRule::Bit => (1, None, None),
                        FlagRule::Zero | FlagRule::Sign => (w, None, None),
                        FlagRule::Parity => {
                            if w < 8 {
                                return Err(bad("parity needs at least 8 bits"));
                            }
                            (w, None, None)
                        }
                        FlagRule::AddCarry | FlagRule::SubBorrow => (w, Some(w), Some(1)),
                        FlagRule::AddOverflow | FlagRule::SubOverflow => (w, Some(w), Some(w)),
                        FlagRule::HalfCarry => {
                            if w < 8 {
                                return Err(bad("half carry needs at least 8 bits"));
                            }
                            (w, Some(w), Some(w))
                        }
                    };
                    wants(&width, a, wa)?;
                    for (t, w) in [(b, wb), (c, wc)] {
                        match w {
                            Some(w) => wants(&width, t, w)?,
                            None if t != 0 => return Err(bad("unused flag operand is not 0")),
                            None => {}
                        }
                    }
                    None
                }
                Uop::Undef { dst, w, place } => {
                    valid(w)?;
                    let fits = match place {
                        Place::Flag(_) => w == 1,
                        Place::Reg { reg, lo } => {
                            (reg.0 as usize) < Reg::COUNT && lo as u32 + w as u32 <= 64
                        }
                    };
                    if !fits {
                        return Err(bad("undefined value does not fit its place"));
                    }
                    Some((dst, w))
                }
                Uop::Pin { src, w } => {
                    wants(&width, src, w)?;
                    pinned.push(src);
                    None
                }
                Uop::Un { op, w, dst, a } => {
                    valid(w)?;
                    if w < 8 && matches!(op, UnOp::Ctz | UnOp::Clz | UnOp::ParityEven) {
                        return Err(bad("operation needs at least 8 bits"));
                    }
                    wants(&width, a, w)?;
                    Some((dst, op.result_width(w)))
                }
                Uop::Bin { op, w, dst, a, b } => {
                    valid(w)?;
                    wants(&width, a, w)?;
                    wants(&width, b, w)?;
                    Some((dst, op.result_width(w)))
                }
                Uop::Ter {
                    op,
                    w,
                    dst,
                    a,
                    b,
                    c,
                } => {
                    valid(w)?;
                    wants(&width, a, if op == TerOp::Ite { 1 } else { w })?;
                    wants(&width, b, w)?;
                    wants(&width, c, w)?;
                    Some((dst, w))
                }
                Uop::Extract {
                    dst,
                    a,
                    from,
                    lo,
                    w,
                } => {
                    valid(w)?;
                    valid(from)?;
                    if lo as u32 + w as u32 > from as u32 {
                        return Err(bad("extract reaches past the operand"));
                    }
                    wants(&width, a, from)?;
                    Some((dst, w))
                }
                Uop::Concat {
                    dst,
                    hi,
                    hi_w,
                    lo,
                    lo_w,
                } => {
                    valid(hi_w)?;
                    valid(lo_w)?;
                    if hi_w as u32 + lo_w as u32 > 64 {
                        return Err(bad("concatenation wider than 64 bits"));
                    }
                    wants(&width, hi, hi_w)?;
                    wants(&width, lo, lo_w)?;
                    Some((dst, hi_w + lo_w))
                }
                Uop::Zext { dst, a, from, to } | Uop::Sext { dst, a, from, to } => {
                    valid(from)?;
                    valid(to)?;
                    if from >= to {
                        return Err(bad("extension does not widen"));
                    }
                    wants(&width, a, from)?;
                    Some((dst, to))
                }
                Uop::Sign {
                    dst,
                    data,
                    modifier,
                    ..
                } => {
                    wants(&width, data, 64)?;
                    wants(&width, modifier, 64)?;
                    Some((dst, 64))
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
                    wants(&width, mode, 8)?;

                    if !pinned.contains(&mode) {
                        return Err(bad("a floating-point mode that is not pinned"));
                    }

                    for (t, w) in [a, b, c].into_iter().zip(op.operand_widths(format)) {
                        if w > 0 {
                            wants(&width, t, w)?;
                        } else if t != 0 {
                            return Err(bad("unused floating-point operand is not 0"));
                        }
                    }

                    let is_value = matches!(self.ops[index], Uop::Float { .. });
                    let w = if is_value { op.result_width(format) } else { 8 };

                    Some((dst, w))
                }
                Uop::Polynomial { op, w, dst, a, b } => {
                    if !op.has_width(w) {
                        return Err(bad("no such polynomial operation of this width"));
                    }

                    if op.operands() == 1 && a != b {
                        return Err(bad("two operands of an operation on one word"));
                    }

                    wants(&width, a, w)?;
                    wants(&width, b, w)?;

                    Some((dst, w))
                }
                Uop::Load {
                    dst,
                    addr,
                    size,
                    active,
                } => {
                    if let Some(bit) = active {
                        wants(&width, bit, 1)?;
                    }
                    memory(size)?;
                    wants(&width, addr, 64)?;
                    Some((dst, size * 8))
                }
                Uop::Store {
                    addr,
                    src,
                    size,
                    active,
                } => {
                    if let Some(bit) = active {
                        wants(&width, bit, 1)?;
                    }
                    memory(size)?;
                    wants(&width, addr, 64)?;
                    wants(&width, src, size * 8)?;
                    None
                }
                Uop::Require { cond, .. } => {
                    if written {
                        return Err(bad("a fault after a write"));
                    }
                    wants(&width, cond, 1)?;
                    None
                }
                Uop::External { dst, what } => Some((dst, what.width())),
            };
            written |= op.writes();
            if let Some((dst, w)) = def {
                match width.get_mut(dst as usize) {
                    None => return Err(bad("temporary out of range")),
                    Some(slot) if *slot != 0 => return Err(bad("temporary assigned twice")),
                    Some(slot) => *slot = w,
                }
            }
        }
        let end = |what| Malformed {
            index: self.ops.len(),
            what,
        };
        let (t, w) = match self.flow {
            Flow::Next | Flow::Jump { .. } => return Ok(()),
            Flow::Branch { cond, .. } => (cond, 1),
            Flow::Indirect { target, .. } => (target, 64),
        };
        match width.get(t as usize) {
            Some(&have) if have == w => Ok(()),
            _ => Err(end("control flow names a missing or wrongly sized word")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn micro(tmps: u16, ops: Vec<Uop>) -> Micro {
        Micro {
            pc: 0,
            bytes: [0; 15],
            len: 1,
            ops: ops.into(),
            flow: Flow::Next,
            tmps,
            is_call: false,
        }
    }

    #[test]
    fn check_accepts_an_addition_and_rejects_broken_ones() {
        let get = |dst, reg| Uop::Get { dst, reg };
        let add = |w, a, b| Uop::Bin {
            op: BinOp::Add,
            w,
            dst: 2,
            a,
            b,
        };
        let ok = vec![get(0, Reg::RAX), get(1, Reg::RCX), add(64, 0, 1)];
        assert_eq!(micro(3, ok.clone()).check(), Ok(()));
        assert!(micro(2, ok).check().is_err(), "temporary out of range");
        let narrow = vec![get(0, Reg::RAX), get(1, Reg::RCX), add(32, 0, 1)];
        assert!(micro(3, narrow).check().is_err(), "width mismatch");
        let early = vec![get(0, Reg::RAX), add(64, 0, 1)];
        assert!(micro(3, early).check().is_err(), "use before definition");
        let twice = vec![get(0, Reg::RAX), get(0, Reg::RCX)];
        assert!(micro(1, twice).check().is_err(), "assigned twice");
        let mut long = micro(0, vec![]);
        long.len = 16;
        assert!(long.check().is_err(), "too long");
    }

    #[test]
    fn check_rejects_a_fault_after_a_write() {
        let set = Uop::Set {
            reg: Reg::RAX,
            src: 0,
        };
        let get = Uop::Get {
            dst: 0,
            reg: Reg::RCX,
        };
        let flag = Uop::GetFlag {
            dst: 1,
            flag: Flag::Cf,
        };
        let require = Uop::Require {
            cond: 1,
            fault: Fault::DivideError,
        };
        assert_eq!(micro(2, vec![get, flag, require, set]).check(), Ok(()));
        assert!(micro(2, vec![get, flag, set, require]).check().is_err());
    }

    #[test]
    fn undefined_values_must_fit_their_place() {
        let undef = |w, place| vec![Uop::Undef { dst: 0, w, place }];
        let ax = Place::Reg {
            reg: Reg::RAX,
            lo: 0,
        };
        let ah = Place::Reg {
            reg: Reg::RAX,
            lo: 57,
        };
        assert_eq!(micro(1, undef(16, ax)).check(), Ok(()));
        assert!(micro(1, undef(8, ah)).check().is_err());
        assert_eq!(micro(1, undef(1, Place::Flag(Flag::Af))).check(), Ok(()));
        assert!(micro(1, undef(8, Place::Flag(Flag::Af))).check().is_err());
    }

    #[test]
    fn flag_bits_and_register_names_agree_with_rflags() {
        let mask = |flags: &[Flag]| flags.iter().fold(0u64, |m, f| m | 1 << f.bit());
        assert_eq!(mask(&Flag::X86), Flag::RFLAGS_MASK);
        assert_eq!(mask(&Flag::AARCH64), Flag::NZCV_MASK);
        for n in 0..Reg::COUNT as u16 {
            assert_eq!(Reg::from_name(&Reg(n).to_string()), Some(Reg(n)));
        }
        assert_eq!(Reg::xmm(15, 1), Reg(47));
    }

    #[test]
    fn every_register_and_flag_belongs_to_one_family() {
        let families = [Family::X86, Family::Aarch64];
        let registers: Vec<Reg> = families.iter().flat_map(|f| f.registers()).collect();
        let all_registers: Vec<Reg> = (0..Reg::COUNT as u16).map(Reg).collect();
        let flags: Vec<Flag> = families.iter().flat_map(|f| f.flags()).copied().collect();

        assert_eq!(registers, all_registers);
        assert_eq!(flags, Flag::ALL);
        for family in families {
            assert!(family.registers().all(|reg| reg.family() == family));
            assert_eq!(family.stack_pointer().family(), family);
        }
        for (n, flag) in (0..).zip(Flag::ALL) {
            assert_eq!(flag as u8, n, "{flag:?} is where it is counted");
        }

        assert_eq!(Reg::x(30).0 + 1, Reg::SP.0);
        assert_eq!(Reg::v(0, 0).0, Reg::SP.0 + 1);
        assert_eq!(Reg::v(31, 1).0 + 1, Reg::TPIDR_EL0.0);
        assert_eq!(Reg::v(31, 1).to_string(), "v31.1");
    }
}
