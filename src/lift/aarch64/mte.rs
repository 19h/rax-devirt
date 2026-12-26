//! Logical tags occupy bits 59:56. Address subtraction instead sign-extends
//! bit 55 and ignores the entire top byte.

use super::Arm;
use crate::lift::{LiftError, unsupported};
use crate::mem::TAG_SPACE;
use crate::micro::{Fault, Flag, Tmp, Uop};
use crate::word::{BinOp, FlagRule, UnOp};

impl Arm<'_> {
    fn tag_address(&mut self, address: Tmp) -> Tmp {
        let mask = self.build.constant(64, 0x00ff_ffff_ffff_fff0);
        let granule = self.build.bin(BinOp::And, address, mask);

        self.plus(granule, TAG_SPACE)
    }

    /// An access is at most eight bytes. Checking the first and last
    /// granules covers the entire span, including an unaligned access.
    pub(super) fn check_tags(&mut self, address: Tmp, bytes: u8) {
        if !self.environment.checked_tags {
            return;
        }

        let logical = self.build.extract(address, 56, 4);
        for offset in [0, bytes - 1] {
            let at = self.plus(address, offset.into());
            let shadow = self.tag_address(at);
            let byte = self.build.load(shadow, 1);
            let allocated = self.build.extract(byte, 0, 4);
            let equal = self.build.bin(BinOp::Eq, logical, allocated);
            self.build.require(equal, Fault::TagMismatch);
            if bytes == 1 {
                break;
            }
        }
    }

    pub(super) fn finish_tag_checks(&self) -> Result<(), LiftError> {
        let memory = self
            .build
            .ops
            .iter()
            .any(|op| matches!(op, Uop::Store { .. } | Uop::Load { .. }));
        if !memory {
            return Ok(());
        }

        // The flat RAX tag hook covers scalar transfers. Other classes
        // can use the atomic or block memory interfaces directly.
        let class = self.word & 0x3e00_0000;
        if !matches!(class, 0x1800_0000 | 0x2800_0000 | 0x3800_0000 | 0x3a00_0000)
            || self.word & 0x3f20_0c00 == 0x3820_0000
        {
            return unsupported("a transfer without scalar allocation tag checks");
        }

        Ok(())
    }

    pub(super) fn tag_memory(&mut self) -> Result<bool, LiftError> {
        let pair = self.word & 0xfe40_0000 == 0x6800_0000;
        if !pair && self.word & 0xff20_0000 != 0xd920_0000 {
            return Ok(false);
        }

        if !self.environment.checked_tags {
            return unsupported("an allocation tag access without checked_tags");
        }

        let (mode, displacement) = if pair {
            let offset = (self.field(15, 7) as i64) << 57 >> 57;

            (self.field(23, 2), offset * 16)
        } else {
            let offset = (self.field(12, 9) as i64) << 55 >> 55;

            (self.field(10, 2), offset * 16)
        };
        let opcode = self.field(22, 2);
        if mode == 0 && (pair || opcode != 1) {
            return unsupported("a reserved or bulk allocation tag transfer");
        }

        let base = Self::base(self.first_source());
        let register = self.destination();
        let other = self.field(10, 5) as u8;
        let writeback = mode == 1 || mode == 3;
        if writeback
            && self.first_source() != 31
            && (register == self.first_source() || pair && other == self.first_source())
        {
            return unsupported("a tag store that writes back to its source");
        }

        self.require_aligned_stack();
        let start = self.build.lane(base);
        let next = self.plus(start, displacement as u64);
        let address = if mode == 1 { start } else { next };
        let shadow = self.tag_address(address);
        if mode == 0 {
            let old = self.general(register);
            let byte = self.build.load(shadow, 1);
            let tag = self.build.extract(byte, 0, 4);
            let value = self.insert(old, tag, 56);
            self.set_general(register, value);

            return Ok(true);
        }

        self.require_multiple(address, 16, Fault::Misaligned);
        let data = self.data_address(address);
        let source = if pair {
            address
        } else {
            self.build.lane(Self::base(register))
        };
        let tag = self.build.extract(source, 56, 4);
        let byte = self.build.zext(tag, 8);
        let count = if !pair && opcode >= 2 { 2 } else { 1 };
        for granule in 0..count {
            let slot = self.plus(shadow, granule * 16);
            self.build.store(slot, byte);
            if pair || opcode & 1 != 0 {
                for (offset, reg) in [(0, register), (8, other)] {
                    let at = self.plus(data, granule * 16 + offset);
                    let value = if pair {
                        self.general(reg)
                    } else {
                        self.build.constant(64, 0)
                    };
                    self.build.store(at, value);
                }
            }
        }
        if writeback {
            self.build.set_lane(base, next);
        }

        Ok(true)
    }

    pub(super) fn tag_arithmetic(&mut self) -> bool {
        let word = self.word;
        if word & 0xbfc0_c000 == 0x9180_0000 {
            self.offset_tagged_pointer();

            return true;
        }

        let other = self.field(16, 5) as u8;
        match word & 0xffe0_fc00 {
            0x9ac0_0000 | 0xbac0_0000 => self.subtract_addresses(other),
            0x9ac0_1000 => self.insert_tag(other),
            0x9ac0_1400 => self.insert_mask_bit(other),
            _ => return false,
        }

        true
    }

    fn write_tag(&mut self, address: Tmp, tag: Tmp) {
        let upper = self.build.extract(address, 60, 4);
        let lower = self.build.extract(address, 0, 56);
        let byte = self.build.concat(upper, tag);
        let pointer = self.build.concat(byte, lower);
        self.build.set_lane(Self::base(self.destination()), pointer);
    }

    fn offset_tagged_pointer(&mut self) {
        let base = self.build.lane(Self::base(self.first_source()));
        let tag = self.build.extract(base, 56, 4);
        let increment = self.build.constant(4, u64::from(self.field(10, 4)));
        let next = self.build.bin(BinOp::Add, tag, increment);
        let offset = u64::from(self.field(16, 6)) * 16;
        let displacement = if self.field(30, 1) == 0 {
            offset
        } else {
            offset.wrapping_neg()
        };
        let address = self.plus(base, displacement);
        self.write_tag(address, next);
    }

    /// RAX chooses the first permitted tag. With no available tag CTZ
    /// returns 16, which becomes zero in the four-bit field.
    fn insert_tag(&mut self, other: u8) {
        let address = self.build.lane(Self::base(self.first_source()));
        let excluded = self.general(other);
        let mask = self.build.extract(excluded, 0, 16);
        let allowed = self.build.not(mask);
        let first = self.build.un(UnOp::Ctz, allowed);
        let tag = self.build.extract(first, 0, 4);
        self.write_tag(address, tag);
    }

    fn insert_mask_bit(&mut self, other: u8) {
        let pointer = self.build.lane(Self::base(self.first_source()));
        let tag = self.build.extract(pointer, 56, 4);
        let shift = self.build.zext(tag, 64);
        let one = self.build.constant(64, 1);
        let bit = self.build.bin(BinOp::Shl, one, shift);
        let mask = self.general(other);
        let result = self.build.bin(BinOp::Or, mask, bit);
        self.set_general(self.destination(), result);
    }

    fn subtract_addresses(&mut self, other: u8) {
        let [left, right] = [self.first_source(), other].map(|register| {
            let pointer = self.build.lane(Self::base(register));
            let address = self.build.extract(pointer, 0, 56);

            self.build.sext(address, 64)
        });
        let result = self.build.bin(BinOp::Sub, left, right);
        if self.field(29, 1) != 0 {
            let borrow = self.build.bin(BinOp::Ult, left, right);
            let carry = self.build.not(borrow);
            self.set_result_flags(result);
            self.build.set_flag(Flag::C, FlagRule::Bit, carry);
            self.build
                .set_flag3(Flag::V, FlagRule::SubOverflow, left, right, result);
        }

        self.set_general(self.destination(), result);
    }
}
