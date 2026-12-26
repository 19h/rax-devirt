//! Integer SVE in 128-bit segments. P registers have one bit per byte.

use super::Arm;
use super::simd::Shape;
use crate::lift::{LiftError, unsupported};
use crate::micro::{Flag, Reg, Tmp};
use crate::word::{BinOp, FlagRule, TerOp};

impl Arm<'_> {
    fn vector_bytes(&self) -> u8 {
        if self.environment.wide_vectors {
            32
        } else {
            16
        }
    }

    pub(super) fn sve(&mut self) -> Result<bool, LiftError> {
        let word = self.word;
        if word >> 25 & 15 != 2 {
            return Ok(false);
        }

        let bytes = 1u8 << self.field(22, 2);
        let destination = self.destination();
        let source = self.field(16, 5) as u8;
        let length = if word & 0x800 != 0 {
            16
        } else {
            self.vector_bytes()
        };

        if matches!(word & 0xffc0_a000, 0x8580_0000 | 0xe580_0000) {
            self.scalable_transfer()?;
        } else if matches!(word & 0xfe10_e000, 0xa400_a000 | 0xe400_e000) {
            self.contiguous_transfer()?;
        } else if word & 0xff20_e400 == 0x2520_0400 {
            self.while_less(bytes);
        } else if word & 0xffff_fc00 == 0x0420_bc00 {
            for index in 0..self.vector_bytes() / 8 {
                let part = self.build.lane(Reg::z(self.first_source(), index));
                self.build.set_lane(Reg::z(destination, index), part);
            }
        } else if word & 0xff20_e000 == 0x0400_0000
            || word & 0xff20_f800 == 0x0420_0000
            || word & 0xff20_fc00 == 0x0420_3000
        {
            self.integer_segments(bytes, source)?;
        } else if word & 0xff30_fc00 == 0x0420_e000 {
            let count = self.pattern_count(bytes);
            let multiplier = self.field(16, 4) + 1;
            let total = u64::from(count) * u64::from(multiplier);
            let value = self.build.constant(64, total);
            self.set_general(destination, value);
        } else if word & 0xffff_f000 == 0x04bf_5000 {
            let offset = self.length_offset(length);
            let value = self.build.constant(64, offset);
            self.set_general(destination, value);
        } else if word & 0xffa0_f000 == 0x0420_5000 {
            let scale = if word & (1 << 22) == 0 {
                length
            } else {
                length / 8
            };
            let base = self.build.lane(Self::base(source));
            let result = self.plus(base, self.length_offset(scale));
            self.build.set_lane(Self::base(destination), result);
        } else if word & 0xff3f_fc10 == 0x2518_e000 {
            let mut active = 0;
            for lane in 0..self.pattern_count(bytes) {
                active |= 1u64 << (lane * bytes);
            }

            let bits = self.build.constant(64, active);
            self.build.set_lane(Reg::predicate(destination), bits);
        } else if word & 0xffff_fff0 == 0x2518_e400 {
            let clear = self.build.constant(64, 0);
            self.build.set_lane(Reg::predicate(destination), clear);
        } else if word == 0x252c_9000 {
            let full = self.build.constant(64, (1 << self.vector_bytes()) - 1);
            self.build.set_lane(Reg::FFR, full);
        } else if word & 0xffff_fff0 == 0x2519_f000 {
            let bits = self.build.lane(Reg::FFR);
            self.build.set_lane(Reg::predicate(destination), bits);
        } else {
            return unsupported(format!("SVE instruction {word:#010x}"));
        }

        Ok(true)
    }

    fn length_offset(&self, scale: u8) -> u64 {
        let immediate = (self.field(5, 6) as i64) << 58 >> 58;

        (immediate * i64::from(scale)) as u64
    }

    fn while_less(&mut self, bytes: u8) {
        let width = if self.field(12, 1) != 0 { 64 } else { 32 };
        let comparison = if self.field(11, 1) != 0 {
            BinOp::Ult
        } else {
            BinOp::Slt
        };
        let first = self.general(self.first_source());
        let second = self.general(self.field(16, 5) as u8);
        let mut current = self.build.extract(first, 0, width);
        let limit = self.build.extract(second, 0, width);
        let one = self.build.constant(width, 1);
        let mut active = self.build.constant(1, 1);
        let mut bits = Vec::new();
        for _ in 0..self.vector_bytes() / bytes {
            let within = if self.field(4, 1) == 0 {
                self.build.bin(comparison, current, limit)
            } else {
                let past = self.build.bin(comparison, limit, current);

                self.build.not(past)
            };
            active = self.build.bin(BinOp::And, active, within);
            bits.push(self.build.zext(active, bytes));
            current = self.build.bin(BinOp::Add, current, one);
        }

        let packed = self.pack(&bits);
        let mask = self.build.zext(packed, 64);
        let first = self.bit(mask, 0);
        let carry = self.build.not(active);
        self.build.set_flag(Flag::N, FlagRule::Bit, first);
        self.build.set_flag(Flag::Z, FlagRule::Zero, mask);
        self.build.set_flag(Flag::C, FlagRule::Bit, carry);
        self.build.set_flag_const(Flag::V, false);
        let predicate = Reg::predicate(self.destination() & 15);
        self.build.set_lane(predicate, mask);
    }

    /// LD1 and ST1 with an immediate scaled by the number of bytes
    /// transferred before predication, including narrowing and widening.
    fn contiguous_transfer(&mut self) -> Result<(), LiftError> {
        let store = self.field(30, 1) != 0;
        let memory = self.field(23, 2);
        let lane = self.field(21, 2);
        if store && lane < memory {
            return unsupported("a widening SVE store");
        }

        let signed = lane < memory;
        let (element, bytes) = if signed {
            (8u8 >> lane, 8u8 >> memory)
        } else {
            (1u8 << lane, 1u8 << memory)
        };
        let count = self.vector_bytes() / element;
        let immediate = (self.field(16, 4) as i64) << 60 >> 60;
        let offset = immediate * i64::from(count * bytes);
        self.require_aligned_stack();
        let base = self.build.lane(Self::base(self.first_source()));
        let start = self.plus(base, offset as u64);
        let mask = self.build.lane(Reg::predicate(self.field(10, 3) as u8));
        let mut loaded = Vec::new();
        for index in 0..count {
            let active = self.bit(mask, index * element);
            let address = self.plus(start, u64::from(index * bytes));
            let address = self.data_address(address);
            let reg = Reg::z(self.destination(), index * element / 8);
            if store {
                let word = self.build.lane(reg);
                let bit = (index * element % 8) * 8;
                let value = self.build.extract(word, bit, bytes * 8);
                self.build.store_if(address, value, Some(active));
            } else {
                let value = self.build.load_if(address, bytes, Some(active));
                let extended = if signed {
                    self.build.sext(value, element * 8)
                } else {
                    self.build.zext(value, element * 8)
                };
                loaded.push(extended);
                if loaded.len() * usize::from(element) == 8 {
                    let word = self.pack(&loaded);
                    self.build.set_lane(reg, word);
                    loaded.clear();
                }
            }
        }

        Ok(())
    }

    fn scalable_transfer(&mut self) -> Result<(), LiftError> {
        let vector = self.field(14, 1) != 0;
        let register = self.destination();
        if !vector && register >= 16 {
            return unsupported("a reserved predicate register transfer");
        }

        self.require_aligned_stack();
        let length = self.vector_bytes() / if vector { 1 } else { 8 };
        let high = (self.field(16, 6) as i64) << 58 >> 58;
        let offset = (high * 8 + i64::from(self.field(10, 3))) * i64::from(length);
        let base = self.build.lane(Self::base(self.first_source()));
        for index in 0..length.div_ceil(8) {
            let address = self.plus(base, (offset + i64::from(index) * 8) as u64);
            let reg = if vector {
                Reg::z(register, index)
            } else {
                Reg::predicate(register)
            };
            let bytes = length.min(8);
            if self.field(30, 1) == 1 {
                let word = self.build.lane(reg);
                let value = self.build.extract(word, 0, bytes * 8);
                self.store(address, value);
            } else {
                let value = self.load(address, bytes);
                let word = self.build.zext(value, 64);
                self.build.set_lane(reg, word);
            }
        }

        Ok(())
    }

    fn pattern_count(&self, bytes: u8) -> u8 {
        let lanes = self.vector_bytes() / bytes;

        match self.field(5, 5) as u8 {
            0 | 31 => lanes,
            count @ 1..=8 if count <= lanes => count,
            9 if lanes >= 16 => 16,
            10 if lanes == 32 => 32,
            29 => lanes / 4 * 4,
            30 => lanes / 3 * 3,
            _ => 0,
        }
    }

    fn integer_segments(&mut self, bytes: u8, source: u8) -> Result<(), LiftError> {
        let dst = self.destination();
        let first = self.first_source();
        let predicated = self.field(21, 1) == 0;
        let shape = Shape::filling(bytes * 8, 128);
        for segment in 0..self.vector_bytes() / 16 {
            let words = [2 * segment, 2 * segment + 1];
            let left = words.map(|i| self.build.lane(Reg::z(first, i)));
            let result = if predicated {
                match source {
                    0 | 1 | 3 | 8..=13 | 16 | 18 | 19 | 24..=27 => {}
                    20..=23 if bytes >= 4 => {}
                    _ => return unsupported(format!("SVE integer operation {source}")),
                }

                let mask = self.build.lane(Reg::predicate(self.field(10, 3) as u8));
                let old = words.map(|i| self.build.lane(Reg::z(dst, i)));
                let mut lanes = self.lanes(old, shape);
                let others = self.lanes(left, shape);
                for (index, lane) in lanes.iter_mut().enumerate() {
                    let active = self.bit(mask, segment * 16 + index as u8 * bytes);
                    let updated = self.sve_integer(source, *lane, others[index]);
                    *lane = self.build.ter(TerOp::Ite, active, updated, *lane);
                }

                self.assemble(&lanes)
            } else {
                let right = words.map(|i| self.build.lane(Reg::z(source, i)));
                if self.word & 0x3000 == 0 {
                    let op = self.field(10, 1) as u8;

                    self.zip(shape, left, right, |arm, a, b| arm.sve_integer(op, a, b))
                } else {
                    let op = [26, 24, 25, 27][self.field(22, 2) as usize];

                    [0, 1].map(|i| self.sve_integer(op, left[i], right[i]))
                }
            };
            for (index, value) in words.into_iter().zip(result) {
                self.build.set_lane(Reg::z(dst, index), value);
            }
        }

        Ok(())
    }

    fn sve_integer(&mut self, op: u8, left: Tmp, right: Tmp) -> Tmp {
        let less = if op & 1 == 0 { BinOp::Slt } else { BinOp::Ult };

        match op {
            0 => self.build.bin(BinOp::Add, left, right),
            1 => self.build.bin(BinOp::Sub, left, right),
            3 => self.build.bin(BinOp::Sub, right, left),
            8..=11 => {
                let smaller = self.build.bin(less, left, right);
                let (yes, no) = if op < 10 {
                    (right, left)
                } else {
                    (left, right)
                };

                self.build.ter(TerOp::Ite, smaller, yes, no)
            }
            12 | 13 => self.distance(less, left, right),
            16 => self.build.bin(BinOp::Mul, left, right),
            18 => self.build.bin(BinOp::MulHiS, left, right),
            19 => self.build.bin(BinOp::MulHiU, left, right),
            20..=23 => {
                let (dividend, divisor) = if op < 22 {
                    (left, right)
                } else {
                    (right, left)
                };
                let width = self.build.width(dividend);
                if op & 1 == 0 {
                    let sign = self.build.top(dividend);
                    let high = self.build.sext(sign, width);

                    self.build.ter(TerOp::DivQS, high, dividend, divisor)
                } else {
                    let high = self.build.constant(width, 0);

                    self.build.ter(TerOp::DivQU, high, dividend, divisor)
                }
            }
            24 => self.build.bin(BinOp::Or, left, right),
            25 => self.build.bin(BinOp::Xor, left, right),
            26 => self.build.bin(BinOp::And, left, right),
            27 => {
                let inverted = self.build.not(right);

                self.build.bin(BinOp::And, left, inverted)
            }
            _ => unreachable!("validated SVE integer operation"),
        }
    }
}
