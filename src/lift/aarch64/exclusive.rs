//! Exclusive loads and stores, and CASP.
//!
//! An exclusive load marks the bytes it reads. An exclusive store of the same
//! bytes stores only if they are still marked, and says whether it did. The
//! mark is the lane [`Reg::EXCLUSIVE`].
//!
//! The architecture lets a processor clear the mark at any time. Here only an
//! exclusive store and CLREX do. Whether a store succeeds for a mark that is
//! somewhere else is open as well, so that is a fault.

use super::Arm;
use crate::lift::{LiftError, unsupported};
use crate::micro::{Fault, Reg, Tmp};
use crate::word::{BinOp, TerOp};

/// A number of neighbouring registers, each of `bytes` bytes, that one
/// instruction moves at once.
#[derive(Clone, Copy)]
struct Group {
    count: u8,
    bytes: u8,
}

impl Group {
    fn total(self) -> u8 {
        self.count * self.bytes
    }

    /// Bytes of each access to memory.
    fn access(self) -> u8 {
        self.total().min(8)
    }
}

impl Arm<'_> {
    /// Translate an instruction that is decoded here. Returns false if it is
    /// not one.
    pub(super) fn exclusive(&mut self) -> Result<bool, LiftError> {
        if self.word & 0x3f00_0000 != 0x0800_0000 {
            return Ok(false);
        }

        let is_pair = self.field(21, 1) == 1;
        let is_not_exclusive = self.field(23, 1) == 1;
        let is_load = self.field(22, 1) == 1;

        // Ordered accesses and CAS, which RAX lifts.
        if is_not_exclusive {
            return Ok(false);
        }

        if is_pair && self.field(31, 1) == 0 {
            let group = Group {
                count: 2,
                bytes: 4 << self.field(30, 1),
            };
            self.compare_and_swap(group)?;

            return Ok(true);
        }

        let group = Group {
            count: 1 + u8::from(is_pair),
            bytes: 1 << self.field(30, 2),
        };

        if !is_pair && self.field(10, 5) != 31 {
            return unsupported("a reserved exclusive load or store");
        }

        if is_load {
            self.load_exclusive(group)?;
        } else {
            self.store_exclusive(group)?;
        }

        Ok(true)
    }

    /// The registers that an exclusive access moves.
    fn moved_registers(&self, group: Group) -> Vec<u8> {
        let both = [self.destination(), self.field(10, 5) as u8];

        both[..usize::from(group.count)].to_vec()
    }

    /// The address of an exclusive access, which has to be aligned to its size.
    fn exclusive_address(&mut self, group: Group) -> Tmp {
        self.require_aligned_stack();
        let address = self.build.lane(Arm::base(self.first_source()));
        self.require_multiple(address, group.total(), Fault::Misaligned);

        address
    }

    /// The lane [`Reg::EXCLUSIVE`] with a mark on `group` at `address`.
    fn mark(&mut self, address: Tmp, group: Group) -> Tmp {
        let address = self.build.extract(address, 0, 56);
        let bytes = self.build.constant(8, u64::from(group.total()));

        self.build.concat(bytes, address)
    }

    fn load_exclusive(&mut self, group: Group) -> Result<(), LiftError> {
        let registers = self.moved_registers(group);

        if self.field(16, 5) != 31 {
            return unsupported("a reserved exclusive load");
        }

        if group.count == 2 && registers[0] == registers[1] {
            return unsupported("an exclusive load of two values into one register");
        }

        let address = self.exclusive_address(group);
        let words = self.load_group(address, group);
        let values = self.registers_of(&words, group);

        for (register, value) in registers.into_iter().zip(values) {
            self.set_general(register, value);
        }

        let mark = self.mark(address, group);
        self.build.set_lane(Reg::EXCLUSIVE, mark);

        Ok(())
    }

    fn store_exclusive(&mut self, group: Group) -> Result<(), LiftError> {
        let status = self.field(16, 5) as u8;
        let registers = self.moved_registers(group);
        let base = self.first_source();

        if registers.contains(&status) || status == base && base != 31 {
            return unsupported("an exclusive store with its result in an operand");
        }

        let address = self.exclusive_address(group);
        let needed = self.mark(address, group);
        let mark = self.build.lane(Reg::EXCLUSIVE);
        let is_marked = self.build.bin(BinOp::Eq, mark, needed);
        let is_open = self.build.eq_const(mark, 0);
        let is_decided = self.build.bin(BinOp::Or, is_marked, is_open);
        self.build.require(is_decided, Fault::ExclusiveMismatch);

        let new = self.words_of(&registers, group);
        self.replace_group(address, group, is_marked, &new);

        let has_failed = self.build.not(is_marked);
        self.set_general(status, has_failed);
        let open = self.build.constant(64, 0);
        self.build.set_lane(Reg::EXCLUSIVE, open);

        Ok(())
    }

    /// CASP and its ordered forms.
    fn compare_and_swap(&mut self, group: Group) -> Result<(), LiftError> {
        let (expected, new) = (self.field(16, 5) as u8, self.destination());

        if self.field(10, 5) != 31 || (expected | new) & 1 == 1 {
            return unsupported("a reserved compare and swap");
        }

        self.require_aligned_stack();
        let address = self.build.lane(Arm::base(self.first_source()));
        self.require_atomic_alignment(address, group.total());

        let expected_words = self.words_of(&[expected, expected + 1], group);
        let new_words = self.words_of(&[new, new + 1], group);
        let old = self.load_group(address, group);
        let mut is_equal = self.build.bin(BinOp::Eq, old[0], expected_words[0]);

        for (&old, &expected) in old.iter().zip(&expected_words).skip(1) {
            let is_same = self.build.bin(BinOp::Eq, old, expected);
            is_equal = self.build.bin(BinOp::And, is_equal, is_same);
        }

        self.store_group(address, group, is_equal, &old, &new_words);
        let values = self.registers_of(&old, group);
        self.set_general(expected, values[0]);
        self.set_general(expected + 1, values[1]);

        Ok(())
    }
}

/// Memory next to each other, in words of [`Group::access`] bytes.
impl Arm<'_> {
    fn load_group(&mut self, address: Tmp, group: Group) -> Vec<Tmp> {
        let bytes = group.access();

        (0..group.total() / bytes)
            .map(|n| {
                let address = self.plus(address, u64::from(n * bytes));

                self.load(address, bytes)
            })
            .collect()
    }

    /// Store `new` if `is_chosen`, and otherwise what is there already. The
    /// executor does the same, because an instruction of a translation either
    /// stores or does not.
    fn replace_group(&mut self, address: Tmp, group: Group, is_chosen: Tmp, new: &[Tmp]) {
        let old = self.load_group(address, group);

        self.store_group(address, group, is_chosen, &old, new);
    }

    fn store_group(
        &mut self,
        address: Tmp,
        group: Group,
        is_chosen: Tmp,
        old: &[Tmp],
        new: &[Tmp],
    ) {
        let bytes = group.access();

        for ((n, &old), &new) in (0..).zip(old).zip(new) {
            let address = self.plus(address, u64::from(n * bytes));
            let value = self.build.ter(TerOp::Ite, is_chosen, new, old);
            self.store(address, value);
        }
    }

    /// What general registers hold, as words for memory.
    fn words_of(&mut self, registers: &[u8], group: Group) -> Vec<Tmp> {
        let values: Vec<Tmp> = registers
            .iter()
            .map(|&register| {
                let value = self.general(register);

                self.build.extract(value, 0, 8 * group.bytes)
            })
            .collect();
        let per_word = usize::from(group.access() / group.bytes);

        values
            .chunks(per_word)
            .map(|parts| self.pack(parts))
            .collect()
    }

    /// The values for general registers in words from memory.
    fn registers_of(&mut self, words: &[Tmp], group: Group) -> Vec<Tmp> {
        let width = 8 * group.bytes;
        let per_word = group.access() / group.bytes;
        let mut values = Vec::new();

        for &word in words {
            for part in 0..per_word {
                values.push(self.build.extract(word, part * width, width));
            }
        }

        values
    }
}
