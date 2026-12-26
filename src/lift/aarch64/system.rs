//! Hints, system registers, cache maintenance and the instructions that change
//! single flags.
//!
//! A program can read the system registers that are decoded here without help
//! from an operating system. The two that describe the caches are constants of
//! RAX's processor. The system counter is a value from outside, like the time
//! stamp counter of x86.

use super::Arm;
use crate::lift::{LiftError, unsupported};
use crate::micro::{External, Flag, Reg, Tmp, Uop};
use crate::word::{BinOp, FlagRule};

/// CTR_EL0: lines of 64 bytes in all caches.
const CACHE_TYPE: u64 = 0x8444_c004;

/// DCZID_EL0: DC ZVA is allowed, and clears [`ZEROED_BYTES`].
const ZERO_BLOCK: u64 = 4;

const ZEROED_BYTES: u64 = 4 << ZERO_BLOCK;

/// The bit of the register DIT that means something.
const DIT_BIT: u8 = 24;

impl Arm<'_> {
    /// Translate a system instruction that is decoded here. Returns false if
    /// the instruction is something else.
    pub(super) fn system(&mut self) -> Result<bool, LiftError> {
        const RMIF: u32 = 0xba00_0400;
        const SETF8: u32 = 0x3a00_080d;
        const SETF16: u32 = 0x3a00_480d;

        let word = self.word;

        if word & 0xffe0_7c10 == RMIF {
            self.rotate_into_flags();

            return Ok(true);
        }

        match word & 0xffff_fc1f {
            SETF8 => self.set_flags_of_narrow(8),
            SETF16 => self.set_flags_of_narrow(16),
            _ if word >> 22 != 0b11_0101_0100 => return Ok(false),
            // PAuth aliases are handled first. Other HINT encodings retire
            // without a register write. The executor handles pending waits.
            _ if word & 0xffff_f01f == 0xd503_201f => return Ok(true),
            _ => return self.state_or_register(),
        }

        Ok(true)
    }

    /// Instructions without an operand, and those with one general register.
    fn state_or_register(&mut self) -> Result<bool, LiftError> {
        const CLREX: u32 = 0xd503_305f;
        const MSR_DIT_IMMEDIATE: u32 = 0xd503_405f;

        match self.word {
            // SB: nothing is executed speculatively here.
            0xd503_30ff => return Ok(true),
            0xd500_401f => self.invert_carry(),
            0xd500_403f => self.flags_from_external_format(),
            0xd500_405f => self.flags_to_external_format(),
            word if word & 0xffff_f0ff == CLREX => {
                let open = self.build.constant(64, 0);
                self.build.set_lane(Reg::EXCLUSIVE, open);
            }
            word if word & 0xffff_f0ff == MSR_DIT_IMMEDIATE => {
                let value = self.field(8, 4);

                if value > 1 {
                    return unsupported("a reserved value for DIT");
                }

                let value = self.build.constant(64, u64::from(value) << DIT_BIT);
                self.build.set_lane(Reg::DIT, value);
            }
            _ => return self.system_register(),
        }

        Ok(true)
    }

    /// MRS and MSR, and the operations on caches with an address.
    fn system_register(&mut self) -> Result<bool, LiftError> {
        let register = self.destination();

        match self.word & 0xffff_ffe0 {
            // WFET and WFIT retire on an immediate wake or timeout.
            0xd503_1000 | 0xd503_1020 => {}
            0xd53b_2400 | 0xd53b_2420 => {
                let replies = self.environment.random_replies.unwrap_or_default();
                let reply = replies[self.field(5, 1) as usize];
                self.set_general_constant(register, reply);
                self.build.set_flag_const(Flag::N, false);
                self.build.set_flag_const(Flag::Z, reply == 0);
                self.build.set_flag_const(Flag::C, false);
                self.build.set_flag_const(Flag::V, false);
            }
            // MSR and MRS of TPIDR_EL0
            0xd51b_d040 => {
                let value = self.general(register);
                self.build.set_lane(Reg::TPIDR_EL0, value);
            }
            0xd53b_d040 => {
                let value = self.build.lane(Reg::TPIDR_EL0);
                self.set_general(register, value);
            }
            // MRS of TPIDRRO_EL0
            0xd53b_d060 => {
                let value = self.build.lane(Reg::TPIDRRO_EL0);
                self.set_general(register, value);
            }
            // MSR and MRS of DIT
            0xd51b_42a0 => {
                let value = self.general(register);
                let used = self.build.constant(64, 1 << DIT_BIT);
                let value = self.build.bin(BinOp::And, value, used);
                self.build.set_lane(Reg::DIT, value);
            }
            0xd53b_42a0 => {
                let value = self.build.lane(Reg::DIT);
                self.set_general(register, value);
            }
            // MRS of CTR_EL0, DCZID_EL0 and CNTFRQ_EL0
            0xd53b_0020 => self.set_general_constant(register, CACHE_TYPE),
            0xd53b_00e0 => self.set_general_constant(register, ZERO_BLOCK),
            0xd53b_e000 => {
                self.set_general_constant(register, self.environment.counter_frequency);
            }
            // MRS of CNTVCT_EL0 and CNTVCTSS_EL0
            0xd53b_e040 | 0xd53b_e0c0 => self.read_counter(register),
            // DC ZVA
            0xd50b_7420 => self.clear_block(register),
            // DC CVAC, CVAP, CVADP and CIVAC need an address that can be read,
            // and change nothing.
            0xd50b_7a20 | 0xd50b_7c20 | 0xd50b_7d20 | 0xd50b_7e20 => {
                let address = self.general(register);
                self.load(address, 1);
            }
            // DC CVAU and IC IVAU: new code is seen at once. A processor would
            // fault for an address without memory, which RAX does not do.
            0xd50b_7b20 | 0xd50b_7520 => {}
            _ => return Ok(false),
        }

        Ok(true)
    }

    fn set_general_constant(&mut self, register: u8, value: u64) {
        let value = self.build.constant(64, value);
        self.set_general(register, value);
    }

    fn read_counter(&mut self, register: u8) {
        if register == 31 {
            return;
        }

        let what = External::Counter(Reg::x(register));
        let value = self.build.pure(64, |dst| Uop::External { dst, what });
        self.set_general(register, value);
    }

    /// Clear the aligned block of memory that an address is in.
    fn clear_block(&mut self, register: u8) {
        let address = self.general(register);
        let kept = self.build.constant(64, !(ZEROED_BYTES - 1));
        let start = self.build.bin(BinOp::And, address, kept);
        let zero = self.build.constant(64, 0);

        for offset in (0..ZEROED_BYTES).step_by(8) {
            let address = self.plus(start, offset);
            self.store(address, zero);
        }
    }
}

/// Changing single flags.
impl Arm<'_> {
    fn set_flag_bit(&mut self, flag: Flag, bit: Tmp) {
        self.build.set_flag(flag, FlagRule::Bit, bit);
    }

    /// RMIF: some flags become bits of a register.
    fn rotate_into_flags(&mut self) {
        let source = self.general(self.first_source());
        let distance = self.field(15, 6) as u8;
        let chosen = self.field(0, 4);

        for (at, flag) in (0..).zip([Flag::V, Flag::C, Flag::Z, Flag::N]) {
            if chosen >> at & 1 == 1 {
                let bit = self.build.extract(source, (at + distance) % 64, 1);
                self.set_flag_bit(flag, bit);
            }
        }
    }

    /// SETF8 and SETF16: the flags of an addition of `width` bits whose result
    /// is in a register with one bit more.
    fn set_flags_of_narrow(&mut self, width: u8) {
        let source = self.general(self.first_source());
        let result = self.build.extract(source, 0, width);
        let sign = self.build.top(result);
        let above = self.build.extract(source, width, 1);
        let overflow = self.build.bin(BinOp::Xor, above, sign);

        self.set_result_flags(result);
        self.set_flag_bit(Flag::V, overflow);
    }

    fn invert_carry(&mut self) {
        let carry = self.flag(Flag::C);
        let inverted = self.build.not(carry);

        self.set_flag_bit(Flag::C, inverted);
    }

    /// XAFLAG: from the flags of another processor's comparison of
    /// floating-point numbers to those of FCMP.
    fn flags_from_external_format(&mut self) {
        let (carry, zero) = (self.flag(Flag::C), self.flag(Flag::Z));
        let no_carry = self.build.not(carry);
        let not_zero = self.build.not(zero);
        let negative = self.build.bin(BinOp::And, no_carry, not_zero);
        let equal = self.build.bin(BinOp::And, zero, carry);
        let either = self.build.bin(BinOp::Or, carry, zero);
        let unordered = self.build.bin(BinOp::And, no_carry, zero);

        self.set_flag_bit(Flag::N, negative);
        self.set_flag_bit(Flag::Z, equal);
        self.set_flag_bit(Flag::C, either);
        self.set_flag_bit(Flag::V, unordered);
    }

    /// AXFLAG: the opposite of XAFLAG.
    fn flags_to_external_format(&mut self) {
        let carry = self.flag(Flag::C);
        let zero = self.flag(Flag::Z);
        let unordered = self.flag(Flag::V);
        let ordered = self.build.not(unordered);
        let equal = self.build.bin(BinOp::Or, zero, unordered);
        let not_below = self.build.bin(BinOp::And, carry, ordered);

        self.build.set_flag_const(Flag::N, false);
        self.set_flag_bit(Flag::Z, equal);
        self.set_flag_bit(Flag::C, not_below);
        self.build.set_flag_const(Flag::V, false);
    }
}
