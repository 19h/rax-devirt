//! Streaming mode and ZA at SVL=128. A 32-bit tile uses every fourth row.

use super::Arm;
use super::simd::Shape;
use crate::lift::{LiftError, unsupported};
use crate::micro::{Fault, Reg, Tmp};
use crate::word::{BinOp, TerOp};

impl Arm<'_> {
    pub(super) fn sme(&mut self) -> Result<bool, LiftError> {
        let word = self.word;
        let immediate = word & 0xffff_f8ff == 0xd503_407f && word & 0x600 != 0;
        let access = word & 0xffdf_ffe0 == 0xd51b_4240;
        let zero = word & 0xffff_ff00 == 0xc008_0000;
        let product = word & 0xfec0_000c == 0xa080_0000;
        if !(access || immediate || zero || product) {
            return Ok(false);
        }

        if self.environment.wide_vectors {
            return unsupported("streaming mode with VL different from SVL");
        }

        let control = self.build.lane(Reg::SVCR);
        if access && self.field(21, 1) != 0 {
            self.set_general(self.destination(), control);
        } else if access || immediate {
            let next = if access {
                let source = self.general(self.destination());
                let bits = self.build.extract(source, 0, 2);

                self.build.zext(bits, 64)
            } else {
                let mask = u64::from(self.field(9, 2));
                if self.field(8, 1) == 1 {
                    let set = self.build.constant(64, mask);

                    self.build.bin(BinOp::Or, control, set)
                } else {
                    let keep = self.build.constant(64, !mask);

                    self.build.bin(BinOp::And, control, keep)
                }
            };
            self.switch_streaming(control, next);
        } else {
            let za = self.bit(control, 1);
            self.build.require(za, Fault::StreamingState);
            if zero {
                let clear = self.build.constant(64, 0);
                for row in 0..16 {
                    if word & (1 << (row % 8)) != 0 {
                        self.build.set_lane(Reg::za(row, 0), clear);
                        self.build.set_lane(Reg::za(row, 1), clear);
                    }
                }
            } else {
                let streaming = self.bit(control, 0);
                self.build.require(streaming, Fault::StreamingState);
                self.outer_product();
            }
        }

        Ok(true)
    }

    fn switch_streaming(&mut self, old: Tmp, next: Tmp) {
        let changed = self.build.bin(BinOp::Xor, old, next);
        let mode = self.bit(changed, 0);
        let za = self.bit(changed, 1);
        let clear = self.build.constant(64, 0);
        for reg in Reg::v(0, 0).0..=Reg::v(31, 1).0 {
            let before = self.build.lane(Reg(reg));
            let result = self.build.ter(TerOp::Ite, mode, clear, before);
            self.build.set_lane(Reg(reg), result);
        }
        for reg in Reg::predicate(0).0..=Reg::FFR.0 {
            let before = self.build.lane(Reg(reg));
            let result = self.build.ter(TerOp::Ite, mode, clear, before);
            self.build.set_lane(Reg(reg), result);
        }
        for reg in Reg::za(0, 0).0..=Reg::za(15, 1).0 {
            let before = self.build.lane(Reg(reg));
            let result = self.build.ter(TerOp::Ite, za, clear, before);
            self.build.set_lane(Reg(reg), result);
        }
        self.build.set_lane(Reg::SVCR, next);
    }

    fn matrix_operand(&mut self, vector: u8, predicate: u8, unsigned: bool) -> Vec<Tmp> {
        let bits = self.vector_register(vector);
        let mask = self.build.lane(Reg::predicate(predicate));
        let zero = self.build.constant(32, 0);
        let mut values = self.lanes(bits, Shape::new(8, 16));
        for (index, value) in (0..).zip(&mut values) {
            let active = self.bit(mask, index);
            let extended = if unsigned {
                self.build.zext(*value, 32)
            } else {
                self.build.sext(*value, 32)
            };
            *value = self.build.ter(TerOp::Ite, active, extended, zero);
        }

        values
    }

    fn outer_product(&mut self) {
        let tile = self.field(0, 2) as u8;
        let left = self.matrix_operand(
            self.first_source(),
            self.field(10, 3) as u8,
            self.field(24, 1) != 0,
        );
        let right = self.matrix_operand(
            self.field(16, 5) as u8,
            self.field(13, 3) as u8,
            self.field(21, 1) != 0,
        );
        let op = if self.field(4, 1) == 0 {
            BinOp::Add
        } else {
            BinOp::Sub
        };
        let (rows, _) = left.as_chunks::<4>();
        let (columns, _) = right.as_chunks::<4>();
        for (row, group) in (0..).zip(rows) {
            let registers = [0, 1].map(|half| Reg::za(4 * row + tile, half));
            let old = registers.map(|reg| self.build.lane(reg));
            let mut cells = self.lanes(old, Shape::new(32, 4));
            for (cell, column) in cells.iter_mut().zip(columns) {
                for (&a, &b) in group.iter().zip(column) {
                    let product = self.build.bin(BinOp::Mul, a, b);
                    *cell = self.build.bin(op, *cell, product);
                }
            }
            let result = self.assemble(&cells);
            for (reg, value) in registers.into_iter().zip(result) {
                self.build.set_lane(reg, value);
            }
        }
    }
}
