//! Signed pointers.
//!
//! An address has 48 bits, and the bits above are copies of one another. A
//! signature takes their place, except for bit 55, which still tells what they
//! were copies of. If the processor ignores the upper byte of an address, a
//! program can use it for a tag, but only in the lower half of the addresses. A
//! pointer to data keeps that tag and has a signature of 7 bits.
//!
//! The signature is the sum of the hash, which [`crate::signature`] computes
//! from the address and a second word, and the bits that were there. So an
//! authenticated pointer is the address again if the sum is undone correctly.
//! Otherwise the instruction faults, also one that goes on to use the pointer.
//!
//! An instruction that signs or authenticates with a key that is not in use
//! leaves the pointer alone. A Linux or Windows program has none here.

use super::Arm;
use crate::environment::KeyName;
use crate::lift::{LiftError, unsupported};
use crate::micro::{Fault, Flow, Reg, Tmp, Transfer, Uop};
use crate::word::{BinOp, TerOp};

/// Bits of an address.
const ADDRESS_BITS: u8 = 48;

/// The bit that a signature leaves as it is.
const HALF_BIT: u8 = 55;

/// The bits of a signature below [`HALF_BIT`], and those above.
const LOWER_BITS: u8 = HALF_BIT - ADDRESS_BITS;
const UPPER_BITS: u8 = 8;

const ZERO_REGISTER: u8 = 31;
const LINK_REGISTER: u8 = 30;

/// The register that the hints without a visible operand sign, and the one
/// that they take the second word from.
const HINT_POINTER: u8 = 17;
const HINT_MODIFIER: u8 = 16;

/// What is done to a pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Action {
    Sign,
    Authenticate,
}

/// The second word of a signature.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Modifier {
    Zero,
    /// A general register, or with 31 the stack pointer.
    Register(u8),
}

/// Decoding.
impl Arm<'_> {
    /// Translate an instruction that signs, authenticates or strips a pointer.
    /// Returns `None` if the instruction is something else.
    pub(super) fn signing(&mut self) -> Result<Option<(Flow, bool)>, LiftError> {
        let word = self.word;

        if word & 0xffff_0000 == 0xdac1_0000 {
            self.sign_register()?;
        } else if word & 0xffe0_fc00 == 0x9ac0_3000 {
            self.sign_data()?;
        } else if word & 0xffff_f01f == 0xd503_201f {
            if !self.signing_hint() {
                return Ok(None);
            }
        } else if word & 0xff20_0400 == 0xf820_0400 {
            self.authenticated_load()?;
        } else {
            return self.authenticated_branch();
        }

        Ok(Some((Flow::Next, false)))
    }

    /// PACIA to AUTDZB, XPACI and XPACD.
    fn sign_register(&mut self) -> Result<(), LiftError> {
        const KEYS: [KeyName; 4] = [KeyName::Ia, KeyName::Ib, KeyName::Da, KeyName::Db];

        let register = self.destination();
        let second = self.first_source();
        let operation = self.field(10, 6);
        let is_zero_form = operation & 0b1000 != 0;

        if operation > 0b1_0001 || is_zero_form && second != ZERO_REGISTER {
            return unsupported("a reserved operation on a pointer");
        }

        if operation >= 0b1_0000 {
            if second != ZERO_REGISTER {
                return unsupported("a reserved operation on a pointer");
            }

            let is_data = operation == 0b1_0001;
            let pointer = self.general(register);
            let stripped = self.stripped(pointer, is_data);
            self.set_general(register, stripped);

            return Ok(());
        }

        let key = KEYS[(operation & 0b11) as usize];
        let action = match operation & 0b100 {
            0 => Action::Sign,
            _ => Action::Authenticate,
        };
        let modifier = match is_zero_form {
            true => Modifier::Zero,
            false => Modifier::Register(second),
        };
        self.change_register(action, key, register, modifier);

        Ok(())
    }

    /// PACGA. There is no control that turns its key off, so without one the
    /// result is not known.
    fn sign_data(&mut self) -> Result<(), LiftError> {
        if self.environment.key(KeyName::Ga).is_none() {
            return unsupported("PACGA in a program without a key for it");
        }

        let data = self.general(self.first_source());
        let modifier = self.build.lane(Arm::base(self.field(16, 5) as u8));
        let hash = self.hash(KeyName::Ga, data, modifier);
        let upper = self.build.extract(hash, 32, 32);
        let zero = self.build.constant(32, 0);
        let result = self.build.concat(upper, zero);
        self.set_general(self.destination(), result);

        Ok(())
    }

    /// The instructions that do nothing on a processor without signatures.
    /// Returns false for another hint.
    fn signing_hint(&mut self) -> bool {
        const XPACLRI: u32 = 7;

        let hint = self.field(5, 7);

        if hint == XPACLRI {
            let pointer = self.general(LINK_REGISTER);
            let stripped = self.stripped(pointer, false);
            self.set_general(LINK_REGISTER, stripped);

            return true;
        }

        let is_1716 = matches!(hint, 8 | 10 | 12 | 14);

        if !is_1716 && !matches!(hint, 24..=31) {
            return false;
        }

        let key = match hint & 0b10 {
            0 => KeyName::Ia,
            _ => KeyName::Ib,
        };
        let action = match hint & 0b100 {
            0 => Action::Sign,
            _ => Action::Authenticate,
        };
        let (register, modifier) = match (is_1716, hint & 1) {
            (true, _) => (HINT_POINTER, Modifier::Register(HINT_MODIFIER)),
            (false, 0) => (LINK_REGISTER, Modifier::Zero),
            (false, _) => (LINK_REGISTER, Modifier::Register(ZERO_REGISTER)),
        };
        self.change_register(action, key, register, modifier);

        true
    }

    /// LDRAA and LDRAB. The address is a signed pointer plus an offset, and can
    /// go back into the register of the pointer.
    fn authenticated_load(&mut self) -> Result<(), LiftError> {
        let register = self.destination();
        let base = self.first_source();
        let writes_back = self.field(11, 1) == 1;

        if writes_back && register == base && base != ZERO_REGISTER {
            return unsupported("a load that changes its base and moves it as well");
        }

        let key = match self.field(23, 1) {
            0 => KeyName::Da,
            _ => KeyName::Db,
        };
        let sign = self.field(22, 1) as i64;
        let offset = 8 * (i64::from(self.field(12, 9)) - (sign << 9));

        self.require_aligned_stack();

        let pointer = self.build.lane(Arm::base(base));
        let zero = self.build.constant(64, 0);
        let pointer = self.authenticated(key, pointer, zero);
        let address = self.plus(pointer, offset as u64);
        let value = self.load(address, 8);
        self.set_general(register, value);

        if writes_back {
            self.build.set_lane(Arm::base(base), address);
        }

        Ok(())
    }

    /// BRAA, BLRAA, RETAA and their other forms.
    fn authenticated_branch(&mut self) -> Result<Option<(Flow, bool)>, LiftError> {
        let word = self.word;
        let key = match self.field(10, 1) {
            0 => KeyName::Ia,
            _ => KeyName::Ib,
        };
        let is_return = word & 0xffff_fbff == 0xd65f_0bff;
        let is_zero_form = word & 0xffdf_f81f == 0xd61f_081f;
        let has_register = word & 0xffdf_f800 == 0xd71f_0800;

        let (register, modifier) = if is_return {
            (LINK_REGISTER, Modifier::Register(ZERO_REGISTER))
        } else if is_zero_form {
            (self.first_source(), Modifier::Zero)
        } else if has_register {
            let second = self.destination();

            (self.first_source(), Modifier::Register(second))
        } else {
            return Ok(None);
        };
        let kind = if is_return {
            Transfer::Return
        } else if self.field(21, 1) == 1 {
            Transfer::Call
        } else {
            Transfer::Jump
        };

        let pointer = self.general(register);
        let modifier = self.modifier(modifier);
        let target = self.authenticated(key, pointer, modifier);

        if kind == Transfer::Call {
            let next = self.build.constant(64, self.build.next);
            self.build.set_lane(Reg::x(LINK_REGISTER), next);
        }

        let flow = Flow::Indirect { target, kind };

        Ok(Some((flow, kind == Transfer::Call)))
    }
}

/// What the instructions do.
impl Arm<'_> {
    fn change_register(&mut self, action: Action, key: KeyName, register: u8, modifier: Modifier) {
        let pointer = self.general(register);
        let modifier = self.modifier(modifier);
        let changed = match action {
            Action::Sign => self.signed(key, pointer, modifier),
            Action::Authenticate => self.authenticated(key, pointer, modifier),
        };
        self.set_general(register, changed);
    }

    fn modifier(&mut self, modifier: Modifier) -> Tmp {
        match modifier {
            Modifier::Zero => self.build.constant(64, 0),
            Modifier::Register(n) => self.build.lane(Arm::base(n)),
        }
    }

    fn hash(&mut self, key: KeyName, data: Tmp, modifier: Tmp) -> Tmp {
        self.build.pure(64, |dst| Uop::Sign {
            dst,
            key,
            data,
            modifier,
        })
    }

    /// `pointer` with a signature.
    fn signed(&mut self, key: KeyName, pointer: Tmp, modifier: Tmp) -> Tmp {
        if self.environment.key(key).is_none() {
            return pointer;
        }

        // Without a tag, the highest bit says what the others should be.
        let is_data = key.is_for_data();
        let mut half = self.build.extract(pointer, 63, 1);

        if self.can_have_tag(is_data) {
            let has_no_tag = self.build.extract(pointer, HALF_BIT, 1);
            half = self.build.bin(BinOp::And, half, has_no_tag);
        }

        let address = self.address_of(pointer, half, is_data);
        let hash = self.hash(key, address, modifier);

        let lower = self.changed_bits(pointer, hash, ADDRESS_BITS, LOWER_BITS);
        let mut upper = self.changed_bits(pointer, hash, HALF_BIT + 1, UPPER_BITS);

        if self.can_have_tag(is_data) {
            upper = self.tag_or(pointer, upper);
        }

        let low = self.build.extract(pointer, 0, ADDRESS_BITS);

        self.join([upper, half, lower, low])
    }

    /// The address in a signed `pointer`. The instruction faults unless the
    /// signature is right.
    fn authenticated(&mut self, key: KeyName, pointer: Tmp, modifier: Tmp) -> Tmp {
        if self.environment.key(key).is_none() {
            return pointer;
        }

        let is_data = key.is_for_data();
        let half = self.build.extract(pointer, HALF_BIT, 1);
        let address = self.address_of(pointer, half, is_data);
        let hash = self.hash(key, address, modifier);

        let lower = self.changed_bits(pointer, hash, ADDRESS_BITS, LOWER_BITS);
        let is_right = self.are_copies(lower, half);
        self.build.require(is_right, Fault::BadSignature);

        let upper = self.changed_bits(pointer, hash, HALF_BIT + 1, UPPER_BITS);
        let mut is_right = self.are_copies(upper, half);

        if self.can_have_tag(is_data) {
            let has_tag = self.build.not(half);
            is_right = self.build.bin(BinOp::Or, is_right, has_tag);
        }

        self.build.require(is_right, Fault::BadSignature);

        address
    }

    /// `pointer` without its signature, right or wrong.
    fn stripped(&mut self, pointer: Tmp, is_data: bool) -> Tmp {
        let half = self.build.extract(pointer, HALF_BIT, 1);

        self.address_of(pointer, half, is_data)
    }

    /// Whether the upper byte of a pointer in the lower half of the addresses
    /// has no part in a signature. The other half belongs to the system.
    fn can_have_tag(&self, is_data: bool) -> bool {
        is_data && self.environment.data_ignores_top_byte()
    }

    /// The upper byte of `pointer` if that is a tag, and otherwise `other`.
    fn tag_or(&mut self, pointer: Tmp, other: Tmp) -> Tmp {
        let has_no_tag = self.build.extract(pointer, HALF_BIT, 1);
        let tag = self.build.extract(pointer, HALF_BIT + 1, UPPER_BITS);

        self.build.ter(TerOp::Ite, has_no_tag, other, tag)
    }

    /// The low bits of `pointer` below copies of the bit `half`. A tag stays.
    fn address_of(&mut self, pointer: Tmp, half: Tmp, is_data: bool) -> Tmp {
        let low = self.build.extract(pointer, 0, ADDRESS_BITS);
        let mut upper = self.build.sext(half, UPPER_BITS);

        if self.can_have_tag(is_data) {
            upper = self.tag_or(pointer, upper);
        }

        let lower = self.build.sext(half, LOWER_BITS + 1);

        self.join([upper, lower, low])
    }

    /// A field of the sum of the pointer and the hash.
    fn changed_bits(&mut self, pointer: Tmp, hash: Tmp, lo: u8, count: u8) -> Tmp {
        let old = self.build.extract(pointer, lo, count);
        let sum = self.build.extract(hash, lo, count);

        self.build.bin(BinOp::Xor, old, sum)
    }

    /// Whether each of `bits` is the same as the bit `half`.
    fn are_copies(&mut self, bits: Tmp, half: Tmp) -> Tmp {
        let count = self.build.width(bits);
        let copies = self.build.sext(half, count);

        self.build.bin(BinOp::Eq, bits, copies)
    }

    /// One word from its parts, the highest first.
    fn join<const N: usize>(&mut self, parts: [Tmp; N]) -> Tmp {
        let joined = parts.into_iter().reduce(|hi, lo| self.build.concat(hi, lo));

        joined.expect("there is a part")
    }
}

/// The sweep compares every instruction with RAX. These are about what remains
/// of a signature in a formula, and about what is refused.
#[cfg(test)]
mod tests {
    use super::super::translate;
    use crate::cpu::Cpu;
    use crate::environment::{Environment, Signing};
    use crate::machine::Machine;
    use crate::mem::{Image, Isa};
    use crate::micro::{Family, Reg};
    use crate::show;
    use std::sync::Arc;

    const PACIBSP: u32 = 0xd503_237f;
    const AUTIBSP: u32 = 0xd503_23ff;
    const PACDZA_X0: u32 = 0xdac1_2be0;
    const AUTDZA_X0: u32 = 0xdac1_3be0;
    const XPACD_X0: u32 = 0xdac1_47e0;
    const PACGA_X0_X1_X2: u32 = 0x9ac2_3020;

    const RETURN_ADDRESS: u64 = 0x1_0000_4000;
    const TAGGED_DATA: u64 = 0x5a00_0001_0000_8000;
    const STACK: u64 = 0x1_6fdf_f000;

    /// A register with a value whose low bytes are a variable.
    struct Input {
        register: Reg,
        value: u64,
        unknown_bytes: u8,
    }

    const RETURN: Input = Input {
        register: Reg::x(30),
        value: RETURN_ADDRESS,
        unknown_bytes: 8,
    };

    /// The stack pointer goes into the signature of a return address.
    const STACK_POINTER: Input = Input {
        register: Reg::SP,
        value: STACK,
        unknown_bytes: 8,
    };

    /// If nothing were known about bit 55, this could be an address that does
    /// not exist, and those do not survive a signature.
    const DATA: Input = Input {
        register: Reg::x(0),
        value: TAGGED_DATA,
        unknown_bytes: 4,
    };

    /// Run some instructions of an arm64e program.
    fn run(words: &[u32], inputs: &[&Input]) -> Machine {
        let environment = Environment::apple(Signing::Arm64e);
        let mut image = Image::for_isa(Isa::Aarch64);
        image.set_environment(environment.clone());
        let mut cpu = Cpu::new(Family::Aarch64);

        for input in inputs {
            cpu.set(input.register, input.value);
        }

        let mut machine = Machine::new(Arc::new(image), cpu);

        for input in inputs {
            let register = input.register;
            machine
                .symbolize_regs(&register.to_string(), &[register], input.unknown_bytes)
                .unwrap();
        }

        for (word, pc) in words.iter().zip((0..).step_by(4)) {
            machine.cpu.pc = pc;
            let micro = translate(&environment, pc, &word.to_le_bytes()).unwrap();
            let after = machine.cpu.clone();
            machine.execute(&micro, &after).unwrap();
        }

        machine
    }

    #[test]
    fn an_authenticated_pointer_does_not_mention_its_signature() {
        for (words, pointer) in [
            ([PACIBSP, AUTIBSP], RETURN),
            ([PACDZA_X0, AUTDZA_X0], DATA),
            ([PACDZA_X0, XPACD_X0], DATA),
        ] {
            let machine = run(&words, &[&pointer, &STACK_POINTER]);

            assert_eq!(machine.cpu.reg(pointer.register), pointer.value);

            let conditions = machine.constraints().iter().map(|condition| condition.term);
            let result = machine.reg_term(pointer.register).unwrap();
            let text: Vec<String> = conditions
                .chain([result])
                .map(|root| show::line(&machine.graph, root))
                .collect();

            assert!(!text.concat().contains("hash_"), "{words:x?}: {text:#?}");
        }
    }

    /// A signature by itself is a function of the pointer and the second word.
    #[test]
    fn a_signed_pointer_mentions_its_signature() {
        let machine = run(&[PACIBSP], &[&RETURN, &STACK_POINTER]);
        let signed = machine.cpu.reg(RETURN.register);

        assert_ne!(signed, RETURN_ADDRESS);
        assert_eq!(signed << 16 >> 16, RETURN_ADDRESS);

        let result = machine.reg_term(RETURN.register).unwrap();
        let text = show::line(&machine.graph, result);

        assert!(text.contains("hash_ib("), "{text}");
        assert!(machine.constraints().is_empty());
    }

    #[test]
    fn data_is_only_signed_with_a_key() {
        let code = PACGA_X0_X1_X2.to_le_bytes();
        let error = translate(&Environment::default(), 0, &code).unwrap_err();

        assert!(error.to_string().contains("PACGA"), "{error}");
        translate(&Environment::apple(Signing::Arm64), 0, &code).unwrap();
        translate(&Environment::apple(Signing::Off), 0, &code).unwrap_err();
    }
}
