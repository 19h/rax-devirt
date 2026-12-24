//! The registers of one thread, as numbers.

use crate::micro::{Flag, Reg};

/// Architectural state apart from memory.
#[derive(Clone, PartialEq, Eq)]
pub struct Cpu {
    pub pc: u64,
    /// Every 64-bit lane, by [`Reg`].
    pub lanes: [u64; Reg::COUNT],
    /// The seven bits of [`Flag`], each at its position in RFLAGS. The rest of
    /// RFLAGS is the lane [`Reg::SYSTEM_FLAGS`].
    pub flags: u64,
}

/// Bit 1 of RFLAGS, which is always set.
const FIXED: u64 = 2;

impl Default for Cpu {
    /// All zero, with the one bit of RFLAGS that is always set.
    fn default() -> Cpu {
        let mut cpu = Cpu {
            pc: 0,
            lanes: [0; Reg::COUNT],
            flags: 0,
        };
        cpu.set_rflags(0);
        cpu
    }
}

impl Cpu {
    #[inline(always)]
    pub fn reg(&self, r: Reg) -> u64 {
        self.lanes[r.0 as usize]
    }

    #[inline(always)]
    pub fn set(&mut self, r: Reg, value: u64) {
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

    /// Everything in which two states differ, for people.
    pub fn differences(&self, other: &Cpu) -> Vec<Difference> {
        let mut out = Vec::new();
        let mut add = |place: String, left: u64, right: u64| {
            if left != right {
                out.push(Difference { place, left, right });
            }
        };
        add("rip".into(), self.pc, other.pc);
        for n in 0..Reg::COUNT as u8 {
            let r = Reg(n);
            add(r.to_string(), self.reg(r), other.reg(r));
        }
        for f in Flag::ALL {
            add(format!("{f:?}"), self.flag(f), other.flag(f));
        }
        out
    }
}

impl std::fmt::Debug for Cpu {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "rip={:#x} rflags={:#x}", self.pc, self.rflags())?;
        for n in 0..Reg::COUNT as u8 {
            if self.lanes[n as usize] != 0 && Reg(n) != Reg::SYSTEM_FLAGS {
                write!(f, " {}={:#x}", Reg(n), self.lanes[n as usize])?;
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
        for f in Flag::ALL {
            cpu.set_flag(f, 0);
            assert_eq!(cpu.flag(f), 0);
        }
        assert_eq!(cpu.rflags(), 0xffff_f32a);
        cpu.set_flag(Flag::Of, 1);
        assert_eq!(cpu.flags, 0x800);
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
