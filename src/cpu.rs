//! The registers of one thread, as numbers.

use crate::micro::{Family, Flag, Reg};

/// Architectural state apart from memory.
#[derive(Clone)]
pub struct Cpu {
    /// Which registers and flags there are. The others are 0 and have no
    /// meaning.
    pub family: Family,
    pub pc: u64,
    /// Every 64-bit lane, by [`Reg`].
    pub lanes: [u64; Reg::COUNT],
    /// The bits of [`Flag`], each at its position in RFLAGS or PSTATE. The rest
    /// of RFLAGS is the lane [`Reg::SYSTEM_FLAGS`].
    pub flags: u64,
}

/// Bit 1 of RFLAGS, which is always set.
const FIXED: u64 = 2;

impl Default for Cpu {
    /// The state of an x86 processor from [`Cpu::new`].
    fn default() -> Cpu {
        Cpu::new(Family::X86)
    }
}

impl PartialEq for Cpu {
    fn eq(&self, other: &Cpu) -> bool {
        let lanes = self.family.lanes();

        self.family == other.family
            && self.pc == other.pc
            && self.flags == other.flags
            && self.lanes[lanes.clone()] == other.lanes[lanes]
    }
}

impl Eq for Cpu {}

impl Cpu {
    /// All zero, with the one bit of RFLAGS that is always set.
    pub fn new(family: Family) -> Cpu {
        let mut cpu = Cpu {
            family,
            pc: 0,
            lanes: [0; Reg::COUNT],
            flags: 0,
        };

        if family == Family::X86 {
            cpu.set_rflags(0);
        }

        cpu
    }

    #[inline(always)]
    pub fn reg(&self, r: Reg) -> u64 {
        self.lanes[r.0 as usize]
    }

    #[inline(always)]
    pub fn set(&mut self, r: Reg, value: u64) {
        debug_assert_eq!(r.family(), self.family, "{r} is of another processor");
        self.lanes[r.0 as usize] = value;
    }

    /// 0 or 1.
    #[inline(always)]
    pub fn flag(&self, f: Flag) -> u64 {
        self.flags >> f.bit() & 1
    }

    #[inline(always)]
    pub fn set_flag(&mut self, f: Flag, value: u64) {
        debug_assert!(value <= 1);
        self.flags = self.flags & !(1 << f.bit()) | value << f.bit();
    }

    pub fn rflags(&self) -> u64 {
        self.flags | self.reg(Reg::SYSTEM_FLAGS)
    }

    pub fn set_rflags(&mut self, value: u64) {
        self.flags = value & Flag::RFLAGS_MASK;
        self.set(Reg::SYSTEM_FLAGS, value & !Flag::RFLAGS_MASK | FIXED);
    }

    /// N, Z, C and V at their positions in PSTATE.
    pub fn nzcv(&self) -> u64 {
        self.flags & Flag::NZCV_MASK
    }

    /// Bits other than those of the four flags are ignored.
    pub fn set_nzcv(&mut self, value: u64) {
        self.flags = value & Flag::NZCV_MASK;
    }

    /// Everything in which two states of one family differ, for people.
    pub fn differences(&self, other: &Cpu) -> Vec<Difference> {
        let mut out = Vec::new();
        let mut add = |place: String, left: u64, right: u64| {
            if left != right {
                out.push(Difference { place, left, right });
            }
        };
        add(pc_name(self.family).into(), self.pc, other.pc);
        for r in self.family.registers() {
            add(r.to_string(), self.reg(r), other.reg(r));
        }
        for &f in self.family.flags() {
            add(format!("{f:?}"), self.flag(f), other.flag(f));
        }
        out
    }
}

fn pc_name(family: Family) -> &'static str {
    match family {
        Family::X86 => "rip",
        Family::Aarch64 => "pc",
    }
}

impl std::fmt::Debug for Cpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}={:#x} ", pc_name(self.family), self.pc)?;
        match self.family {
            Family::X86 => write!(f, "rflags={:#x}", self.rflags())?,
            Family::Aarch64 => write!(f, "nzcv={:#x}", self.nzcv())?,
        }
        for r in self.family.registers() {
            if self.reg(r) != 0 && r != Reg::SYSTEM_FLAGS {
                write!(f, " {r}={:#x}", self.reg(r))?;
            }
        }
        Ok(())
    }
}

/// One place where two states differ.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Difference {
    pub place: String,
    pub left: u64,
    pub right: u64,
}

impl std::fmt::Display for Difference {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {:#x} != {:#x}", self.place, self.left, self.right)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rflags_split_and_rejoin() {
        let mut cpu = Cpu::default();
        assert_eq!(cpu.rflags(), 2);
        cpu.set_rflags(0xffff_ffff);
        assert_eq!(cpu.rflags(), 0xffff_ffff);
        assert_eq!(cpu.reg(Reg::SYSTEM_FLAGS), 0xffff_f32a);
        for f in Flag::X86 {
            cpu.set_flag(f, 0);
            assert_eq!(cpu.flag(f), 0);
        }
        assert_eq!(cpu.rflags(), 0xffff_f32a);
        cpu.set_flag(Flag::Of, 1);
        assert_eq!(cpu.flags, 0x800);
    }

    #[test]
    fn an_aarch64_state_has_its_own_names() {
        let mut a = Cpu::new(Family::Aarch64);
        assert_ne!(a, Cpu::default(), "the families differ");
        a.set_nzcv(0x6123_4567);
        assert_eq!(a.nzcv(), 0x6000_0000);

        let mut b = a.clone();
        b.pc = 4;
        b.set(Reg::x(30), 7);
        b.set(Reg::SP, 16);
        b.set_flag(Flag::V, 1);

        let text: Vec<String> = a.differences(&b).iter().map(|d| d.to_string()).collect();
        let want = [
            "pc: 0x0 != 0x4",
            "x30: 0x0 != 0x7",
            "sp: 0x0 != 0x10",
            "V: 0x0 != 0x1",
        ];
        assert_eq!(text, want);
        assert_eq!(format!("{b:?}"), "pc=0x4 nzcv=0x70000000 x30=0x7 sp=0x10");
    }

    #[test]
    fn differences_name_the_place() {
        let a = Cpu::default();
        let mut b = a.clone();
        assert!(a.differences(&b).is_empty());
        b.set(Reg::xmm(3, 1), 5);
        b.set_flag(Flag::Zf, 1);
        b.pc = 9;
        let text: Vec<String> = a.differences(&b).iter().map(|d| d.to_string()).collect();
        let want = ["rip: 0x0 != 0x9", "xmm3.1: 0x0 != 0x5", "Zf: 0x0 != 0x1"];
        assert_eq!(text, want);
    }
}
