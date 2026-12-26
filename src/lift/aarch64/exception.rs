//! Flat AArch64 exception vectors. The active stack lives in SP. Its
//! banked slot is zero until a transition saves SP there.

use super::Arm;
use crate::micro::{Fault, Flow, Reg, Tmp, Transfer};
use crate::word::{BinOp, TerOp};

const ELR: u8 = 0;
const SPSR: u8 = 1;
const ESR: u8 = 2;
const VBAR: u8 = 3;
const FAR: u8 = 4;
const TPIDR: u8 = 5;

impl Arm<'_> {
    pub(super) fn privileged(&mut self) -> Option<Flow> {
        if self.word == 0xd69f_03e0 {
            return Some(self.return_from_exception());
        }

        if matches!(self.word & 0xffe0_001f, 0xd400_0001..=0xd400_0003) {
            return Some(self.call_exception(self.field(0, 2) as u8));
        }

        let word = self.word & 0xffff_ffe0;
        if word == 0xd538_4240 || word == 0xd538_4200 {
            let mode = self.build.lane(Reg::MODE);
            self.require_level(mode, 1);
            let mask = if word == 0xd538_4240 { 12 } else { 1 };
            let value = self.masked_state(mode, mask);
            self.set_general(self.destination(), value);

            return Some(Flow::Next);
        }

        let (reg, level) = if word & 0xffdf_ffff == 0xd51b_4220 {
            (Reg::DAIF, 1)
        } else {
            let level = match self.field(16, 3) {
                0 => 1,
                4 => 2,
                6 => 3,
                _ => return None,
            };
            let index = match word & 0xffd8_ffff {
                0xd518_4020 => ELR,
                0xd518_4000 => SPSR,
                0xd518_5200 => ESR,
                0xd518_c000 => VBAR,
                0xd518_6000 => FAR,
                0xd518_d080 => TPIDR,
                0xd518_4100 if level == 1 => {
                    self.access_bank(Reg::stack(0), 1);

                    return Some(Flow::Next);
                }
                _ => return None,
            };

            (Reg::bank(level, index), level)
        };
        self.access_bank(reg, level);

        Some(Flow::Next)
    }

    fn access_bank(&mut self, reg: Reg, level: u8) {
        let mode = self.build.lane(Reg::MODE);
        self.require_level(mode, level);
        if self.field(21, 1) != 0 {
            let value = self.build.lane(reg);
            self.set_general(self.destination(), value);
        } else {
            let mut value = self.general(self.destination());
            if reg == Reg::DAIF {
                value = self.masked_state(value, 0x3c0);
            }
            self.build.set_lane(reg, value);
        }
    }

    fn masked_state(&mut self, value: Tmp, mask: u64) -> Tmp {
        let bits = self.build.constant(64, mask);

        self.build.bin(BinOp::And, value, bits)
    }

    fn require_level(&mut self, mode: Tmp, level: u8) {
        let minimum = self.build.constant(64, u64::from(level) << 2);
        let below = self.build.bin(BinOp::Ult, mode, minimum);
        let allowed = self.build.not(below);
        self.build.require(allowed, Fault::ExceptionLevel);
    }

    fn at_level(&mut self, mode: Tmp, el: u8) -> Tmp {
        let bits = if el == 0 { 0 } else { 4 * el + 1 };
        let expected = self.build.constant(64, bits.into());

        self.build.bin(BinOp::Eq, mode, expected)
    }

    fn change_level(&mut self, old: Tmp, next: Tmp) {
        let stack = self.build.lane(Reg::SP);
        let zero = self.build.constant(64, 0);
        let mut selected = zero;
        for el in 0..=3 {
            let slot = Reg::stack(el);
            let inactive = self.build.lane(slot);
            let leaving = self.at_level(old, el);
            let entering = self.at_level(next, el);
            let saved = self.build.ter(TerOp::Ite, leaving, stack, inactive);
            let bank = self.build.ter(TerOp::Ite, entering, zero, saved);
            self.build.set_lane(slot, bank);
            selected = self.build.ter(TerOp::Ite, entering, saved, selected);
        }
        self.build.set_lane(Reg::SP, selected);
        self.build.set_lane(Reg::MODE, next);
        self.build.set_lane(Reg::EXCLUSIVE, zero);
    }

    fn call_exception(&mut self, call: u8) -> Flow {
        let mode = self.build.lane(Reg::MODE);
        if call != 1 {
            self.require_level(mode, 1);
        }
        if call == 2 {
            let at_el3 = self.at_level(mode, 3);
            let allowed = self.build.not(at_el3);
            self.build.require(allowed, Fault::ExceptionLevel);
        }

        let minimum = self.build.constant(64, u64::from(4 * call + 1));
        let lower = self.build.bin(BinOp::Ult, mode, minimum);
        let next = self.build.ter(TerOp::Ite, lower, minimum, mode);
        let flags = self.nzcv();
        let mut saved = self.build.zext(flags, 64);
        for reg in [Reg::MODE, Reg::DAIF, Reg::DIT] {
            let bits = self.build.lane(reg);
            saved = self.build.bin(BinOp::Or, saved, bits);
        }

        let link = self.build.constant(64, self.build.next);
        let syndrome = (u64::from(0x14 + call) << 26) | (1 << 25) | u64::from(self.field(5, 16));
        let esr = self.build.constant(64, syndrome);
        let mut base = self.build.constant(64, 0);
        for el in 1..=3 {
            let chosen = self.at_level(next, el);
            for (index, value) in [(ELR, link), (SPSR, saved), (ESR, esr)] {
                let reg = Reg::bank(el, index);
                let old = self.build.lane(reg);
                let updated = self.build.ter(TerOp::Ite, chosen, value, old);
                self.build.set_lane(reg, updated);
            }
            let vector = self.build.lane(Reg::bank(el, VBAR));
            base = self.build.ter(TerOp::Ite, chosen, vector, base);
        }

        self.change_level(mode, next);
        let masked = self.build.constant(64, 0x3c0);
        self.build.set_lane(Reg::DAIF, masked);
        let from_lower = self.plus(base, 0x400);
        let local = self.plus(base, 0x200);
        let target = self.build.ter(TerOp::Ite, lower, from_lower, local);

        Flow::Indirect {
            target,
            kind: Transfer::Jump,
        }
    }

    fn return_from_exception(&mut self) -> Flow {
        let mode = self.build.lane(Reg::MODE);
        self.require_level(mode, 1);
        let mut saved = self.build.lane(Reg::bank(1, SPSR));
        let mut target = self.build.lane(Reg::bank(1, ELR));
        for el in 2..=3 {
            let chosen = self.at_level(mode, el);
            let status = self.build.lane(Reg::bank(el, SPSR));
            let link = self.build.lane(Reg::bank(el, ELR));
            saved = self.build.ter(TerOp::Ite, chosen, status, saved);
            target = self.build.ter(TerOp::Ite, chosen, link, target);
        }

        let next = self.masked_state(saved, 31);
        let mut legal = self.at_level(next, 0);
        for el in 1..=3 {
            let supported = self.at_level(next, el);
            legal = self.build.bin(BinOp::Or, legal, supported);
        }
        self.build.require(legal, Fault::ExceptionLevel);
        let higher = self.build.bin(BinOp::Ult, mode, next);
        let allowed = self.build.not(higher);
        self.build.require(allowed, Fault::ExceptionLevel);
        self.change_level(mode, next);
        self.set_nzcv(saved);
        for (reg, mask) in [(Reg::DAIF, 0x3c0), (Reg::DIT, 1 << 24)] {
            let value = self.masked_state(saved, mask);
            self.build.set_lane(reg, value);
        }

        Flow::Indirect {
            target,
            kind: Transfer::Return,
        }
    }
}
