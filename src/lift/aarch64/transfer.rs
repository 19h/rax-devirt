//! Loads and stores of SIMD registers.
//!
//! RAX lifts them for 64 and 128 bits of one register and for pairs. All forms
//! of one register and the structures of LD1 to LD4 are decoded here.
//!
//! An instruction moves neighbouring bytes, whatever registers and lanes they
//! belong to. They are accessed from the lowest address up with as many bytes
//! at once as [`chunk`] says, which is what the executor reports as well.

use super::simd::Vector;
use super::{Arm, size};
use crate::exec::aarch64::chunk;
use crate::lift::{LiftError, unsupported};
use crate::micro::Tmp;
use crate::word::BinOp;
use rax::smir::MemWidth;

/// A lane of a SIMD register.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Lane {
    register: u8,
    index: u8,
}

/// What a load does with the lanes that it has no element for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Rest {
    Clear,
    Keep,
    /// The one element of a register goes to this many lanes.
    Repeat {
        count: u8,
    },
}

/// The elements that one instruction moves.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Elements {
    /// Bits of an element.
    width: u8,
    /// Where they are in registers, in the order they have in memory.
    lanes: Vec<Lane>,
    rest: Rest,
}

impl Elements {
    fn bytes(&self) -> usize {
        self.lanes.len() * usize::from(self.width / 8)
    }

    /// Whole registers one after the other, of which `bytes` bytes are moved.
    fn registers(numbers: &[u8], bytes: u8) -> Elements {
        let width = 8 * bytes.min(8);
        let count = bytes.div_ceil(8);
        let lanes = numbers
            .iter()
            .flat_map(|&register| (0..count).map(move |index| Lane { register, index }))
            .collect();

        Elements {
            width,
            lanes,
            rest: Rest::Clear,
        }
    }
}

/// Offset and size of each access to `total` neighbouring bytes.
fn chunks(total: usize) -> Vec<(usize, usize)> {
    let mut chunks = Vec::new();
    let mut at = 0;

    while at < total {
        let bytes = chunk(total - at);
        chunks.push((at, bytes));
        at += bytes;
    }

    chunks
}

/// Moving elements between registers and memory.
impl Arm<'_> {
    pub(super) fn load_vectors(
        &mut self,
        address: Tmp,
        registers: [u8; 2],
        width: MemWidth,
    ) -> Result<(), LiftError> {
        let elements = Elements::registers(&registers, vector_bytes(width)?);
        self.load_elements(address, &elements);

        Ok(())
    }

    pub(super) fn store_vectors(
        &mut self,
        address: Tmp,
        registers: [u8; 2],
        width: MemWidth,
    ) -> Result<(), LiftError> {
        let elements = Elements::registers(&registers, vector_bytes(width)?);
        self.store_elements(address, &elements);

        Ok(())
    }

    fn load_elements(&mut self, address: Tmp, elements: &Elements) {
        let bytes = usize::from(elements.width / 8);
        let mut values = Vec::new();

        for (at, size) in chunks(elements.bytes()) {
            let address = self.plus(address, at as u64);
            let loaded = self.load(address, size as u8);

            // An access never ends in the middle of an element.
            for part in 0..(size / bytes) as u8 {
                let lsb = part * elements.width;
                values.push(self.build.extract(loaded, lsb, elements.width));
            }
        }

        let mut registers: Vec<u8> = elements.lanes.iter().map(|lane| lane.register).collect();
        registers.sort_unstable();
        registers.dedup();

        for register in registers {
            let loaded: Vec<(u8, Tmp)> = elements
                .lanes
                .iter()
                .zip(&values)
                .filter(|(lane, _)| lane.register == register)
                .map(|(lane, &value)| (lane.index, value))
                .collect();
            let result = self.loaded_register(register, &loaded, elements.rest);
            self.set_vector_register(register, result);
        }
    }

    /// `register` after a load of these lanes, which are in ascending order.
    fn loaded_register(&mut self, register: u8, loaded: &[(u8, Tmp)], rest: Rest) -> Vector {
        match rest {
            Rest::Clear => {
                let lanes: Vec<Tmp> = loaded.iter().map(|&(_, value)| value).collect();

                self.assemble(&lanes)
            }
            Rest::Keep => {
                let mut vector = self.vector_register(register);

                for &(index, value) in loaded {
                    vector = self.with_lane(vector, index, value);
                }

                vector
            }
            Rest::Repeat { count } => self.repeat(loaded[0].1, count),
        }
    }

    fn store_elements(&mut self, address: Tmp, elements: &Elements) {
        let bytes = usize::from(elements.width / 8);
        let mut values = Vec::new();

        for lane in &elements.lanes {
            let vector = self.vector_register(lane.register);
            let at = lane.index * elements.width;
            let word = vector[usize::from(at / 64)];
            values.push(self.build.extract(word, at % 64, elements.width));
        }

        for (at, size) in chunks(elements.bytes()) {
            let address = self.plus(address, at as u64);
            let value = self.pack(&values[at / bytes..(at + size) / bytes]);
            self.store(address, value);
        }
    }
}

/// Bytes of one register of a pair.
fn vector_bytes(width: MemWidth) -> Result<u8, LiftError> {
    match width {
        MemWidth::B16 => Ok(16),
        _ => size(width),
    }
}

/// Decoding.
impl Arm<'_> {
    /// FEAT_LRCPC3 transfers overlap the SIMD structure encoding space.
    pub(super) fn ordered_transfer(&mut self) -> Result<bool, LiftError> {
        let word = self.word;
        let single = word & 0xbfbf_fc00 == 0x9980_0800;
        let pair = word & 0xbfa0_ec00 == 0x9900_0800;
        let lane = word & 0xbfbf_fc00 == 0x0d01_8400;
        let vector = word & 0x3f20_0c00 == 0x1d00_0800;
        if !(single || pair || lane || vector) {
            return Ok(false);
        }

        self.require_aligned_stack();
        let base = Self::base(self.first_source());
        let start = self.build.lane(base);
        let register = self.destination();
        let load = self.field(22, 1) != 0;
        let bytes = 1u8 << (word >> 30);
        if lane || vector {
            let (address, elements) = if lane {
                let index = self.field(30, 1) as u8;
                let elements = Elements {
                    width: 64,
                    lanes: vec![Lane { register, index }],
                    rest: Rest::Keep,
                };

                (start, elements)
            } else {
                let wide = self.field(23, 1) != 0;
                if wide && bytes != 1 {
                    return unsupported("a reserved ordered SIMD transfer");
                }

                let offset = ((word as i32) << 11) >> 23;
                let address = self.plus(start, offset as u64);
                let width = if wide { 16 } else { bytes };

                (address, Elements::registers(&[register], width))
            };

            self.require_atomic_alignment(address, elements.bytes() as u8);
            if load {
                self.load_elements(address, &elements);
            } else {
                self.store_elements(address, &elements);
            }

            return Ok(true);
        }

        let second = self.field(16, 5) as u8;
        let writeback = self.field(12, 1) == 0;
        let rn = self.first_source();
        if writeback && rn != 31 && (rn == register || pair && rn == second) {
            return unsupported("an ordered transfer that writes back to a data register");
        }

        if pair && load && register == second {
            return unsupported("an ordered pair that loads one register twice");
        }

        let total = u64::from(bytes) * if pair { 2 } else { 1 };
        let pre_index = writeback && !load;
        let first = if pre_index {
            self.plus(start, total.wrapping_neg())
        } else {
            start
        };
        self.require_atomic_alignment(first, bytes);
        if pair {
            let upper = self.plus(first, bytes.into());
            self.require_atomic_alignment(upper, bytes);
            if pre_index {
                self.ordered_register(upper, second, bytes, load);
            }
        }
        self.ordered_register(first, register, bytes, load);
        if pair && !pre_index {
            let upper = self.plus(first, bytes.into());
            self.ordered_register(upper, second, bytes, load);
        }
        if writeback {
            let updated = if load { self.plus(start, total) } else { first };
            self.build.set_lane(base, updated);
        }

        Ok(true)
    }

    fn ordered_register(&mut self, address: Tmp, register: u8, bytes: u8, load: bool) {
        if load {
            let value = self.load(address, bytes);
            self.set_general(register, value);
        } else {
            let value = self.general(register);
            let narrow = self.build.extract(value, 0, bytes * 8);
            self.store(address, narrow);
        }
    }

    /// Translate a load or store of SIMD registers other than a pair. Returns
    /// false if the instruction is something else.
    pub(super) fn vector_transfer(&mut self) -> Result<bool, LiftError> {
        let word = self.word;

        if word & 0x3f00_0000 == 0x1c00_0000 {
            return self.literal();
        }

        if word & 0x3e00_0000 == 0x3c00_0000 {
            return self.single_register();
        }

        let is_structure = word & 0xbe00_0000 == 0x0c00_0000;

        if !is_structure {
            return Ok(false);
        }

        let elements = if self.field(24, 1) == 1 {
            self.one_lane_of_each()?
        } else {
            self.whole_structures()?
        };

        self.structure(&elements)
    }

    /// The register that the lowest bits of the instruction name.
    fn moved_register(&self) -> u8 {
        self.field(0, 5) as u8
    }

    fn literal(&mut self) -> Result<bool, LiftError> {
        let bytes = match self.field(30, 2) {
            0b00 => 4,
            0b01 => 8,
            0b10 => 16,
            _ => return unsupported("a reserved SIMD load"),
        };
        let words = i64::from((self.field(5, 19) << 13) as i32 >> 13);
        let address = self.build.pc.wrapping_add_signed(4 * words);
        let address = self.build.constant(64, address);
        let elements = Elements::registers(&[self.moved_register()], bytes);
        self.load_elements(address, &elements);

        Ok(true)
    }

    /// LDR, STR, LDUR and STUR in all addressing modes.
    fn single_register(&mut self) -> Result<bool, LiftError> {
        let size = self.field(30, 2);
        let is_load = self.field(22, 1) == 1;
        let bytes = match (self.field(23, 1), size) {
            (0, _) => 1 << size,
            (_, 0) => 16,
            _ => return unsupported("a reserved SIMD load or store"),
        };

        self.require_aligned_stack();
        let base = Arm::base(self.field(5, 5) as u8);
        let start = self.build.lane(base);
        let (address, new_base) = self.single_address(start, bytes)?;
        let elements = Elements::registers(&[self.moved_register()], bytes);

        if is_load {
            self.load_elements(address, &elements);
        } else {
            self.store_elements(address, &elements);
        }
        if let Some(new_base) = new_base {
            self.build.set_lane(base, new_base);
        }

        Ok(true)
    }

    /// The address of an access through `start`, and what the base register
    /// becomes if the instruction changes it.
    fn single_address(&mut self, start: Tmp, bytes: u8) -> Result<(Tmp, Option<Tmp>), LiftError> {
        if self.field(24, 1) == 1 {
            let offset = u64::from(self.field(10, 12)) * u64::from(bytes);

            return Ok((self.plus(start, offset), None));
        }

        if self.field(21, 1) == 1 {
            let offset = self.index(bytes)?;

            return Ok((self.build.bin(BinOp::Add, start, offset), None));
        }

        let offset = i64::from((self.field(12, 9) << 23) as i32 >> 23);
        let moved = self.plus(start, offset as u64);

        match self.field(10, 2) {
            0b00 => Ok((moved, None)),
            0b01 => Ok((start, Some(moved))),
            0b11 => Ok((moved, Some(moved))),
            _ => unsupported("an unprivileged SIMD load or store"),
        }
    }

    /// The offset in a register, extended and scaled.
    fn index(&mut self, bytes: u8) -> Result<Tmp, LiftError> {
        if self.field(10, 2) != 0b10 {
            return unsupported("a reserved SIMD load or store");
        }

        let register = self.general(self.field(16, 5) as u8);
        let offset = match self.field(13, 3) {
            0b010 => {
                let low = self.build.extract(register, 0, 32);

                self.build.zext(low, 64)
            }
            0b110 => {
                let low = self.build.extract(register, 0, 32);

                self.build.sext(low, 64)
            }
            0b011 | 0b111 => register,
            _ => return unsupported("a reserved index of a SIMD load or store"),
        };
        let is_scaled = self.field(12, 1) == 1;
        let scale = if is_scaled { bytes.trailing_zeros() } else { 0 };
        let scale = self.build.constant(64, u64::from(scale));

        Ok(self.build.bin(BinOp::Shl, offset, scale))
    }

    /// The elements of LD1 to LD4 and ST1 to ST4 with whole registers.
    fn whole_structures(&self) -> Result<Elements, LiftError> {
        // Registers that take turns, and how often that repeats with others.
        let (count, repetitions) = match self.field(12, 4) {
            0b0000 => (4, 1),
            0b0010 => (1, 4),
            0b0100 => (3, 1),
            0b0110 => (1, 3),
            0b0111 => (1, 1),
            0b1000 => (2, 1),
            0b1010 => (1, 2),
            _ => return unsupported("a reserved load or store of structures"),
        };
        let width = 8 << self.field(10, 2);
        let bits = if self.field(30, 1) == 1 { 128 } else { 64 };
        let first = self.moved_register();

        if width == bits && count > 1 {
            return unsupported("structures of single 64-bit lanes");
        }

        if self.field(21, 1) == 1 {
            return unsupported("a reserved load or store of structures");
        }

        let mut lanes = Vec::new();

        for repetition in 0..repetitions {
            for index in 0..(bits / width) as u8 {
                for member in 0..count {
                    let register = (first + repetition + member) % 32;
                    lanes.push(Lane { register, index });
                }
            }
        }

        Ok(Elements {
            width: width as u8,
            lanes,
            rest: Rest::Clear,
        })
    }

    /// The elements of LD1 to LD4 and ST1 to ST4 with one lane of each
    /// register, and of LD1R to LD4R.
    fn one_lane_of_each(&self) -> Result<Elements, LiftError> {
        let opcode = self.field(13, 3);
        let size = self.field(10, 2);
        let is_upper_half = self.field(30, 1);
        let selected = self.field(12, 1);
        let count = ((opcode & 1) << 1 | self.field(21, 1)) as u8 + 1;
        let first = self.moved_register();
        let is_load = self.field(22, 1) == 1;
        // The number of the lane is in as many of these bits as it needs.
        let lane = is_upper_half << 3 | selected << 2 | size;
        let mut rest = Rest::Keep;

        let (width, index) = match (opcode >> 1, size) {
            (0b00, _) => (8, lane),
            (0b01, 0b00 | 0b10) => (16, lane >> 1),
            (0b10, 0b00) => (32, lane >> 2),
            (0b10, 0b01) if selected == 0 => (64, lane >> 3),
            (0b11, _) if is_load && selected == 0 => {
                let width = 8 << size;
                let bits = 64 << is_upper_half;
                rest = Rest::Repeat {
                    count: (bits / width) as u8,
                };

                (width as u8, 0)
            }
            _ => return unsupported("a reserved load or store of one lane"),
        };
        let index = index as u8;
        let lanes = (0..count)
            .map(|member| Lane {
                register: (first + member) % 32,
                index,
            })
            .collect();

        Ok(Elements { width, lanes, rest })
    }

    /// Move the elements and add to the base register if that is asked for.
    fn structure(&mut self, elements: &Elements) -> Result<bool, LiftError> {
        let is_load = self.field(22, 1) == 1;
        let changes_base = self.field(23, 1) == 1;
        let offset_register = self.field(16, 5) as u8;

        if !changes_base && offset_register != 0 {
            return unsupported("a reserved load or store of structures");
        }

        self.require_aligned_stack();
        let base = Arm::base(self.field(5, 5) as u8);
        let address = self.build.lane(base);
        let new_base = match (changes_base, offset_register) {
            (false, _) => None,
            (true, 31) => Some(self.plus(address, elements.bytes() as u64)),
            (true, register) => {
                let offset = self.general(register);

                Some(self.build.bin(BinOp::Add, address, offset))
            }
        };

        if is_load {
            self.load_elements(address, elements);
        } else {
            self.store_elements(address, elements);
        }
        if let Some(new_base) = new_base {
            self.build.set_lane(base, new_base);
        }

        Ok(true)
    }
}
