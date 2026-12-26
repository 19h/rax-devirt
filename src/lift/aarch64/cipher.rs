//! AES, SHA and products of polynomials.
//!
//! The steps of AES and products without carries are operations of their own,
//! see [`crate::polynomial`]. The hashes are made of sums, rotations and
//! operations on bits. RAX's lifter leaves all of them out. The names of the
//! functions are those of the standards FIPS 180 and 197.

use super::Arm;
use super::simd::{Shape, Vector};
use crate::lift::{LiftError, unsupported};
use crate::micro::{Tmp, Uop};
use crate::polynomial::PolynomialOp;
use crate::word::BinOp;

/// The function of three words that a round of SHA-1 uses.
#[derive(Clone, Copy)]
enum RoundFunction {
    Choose,
    Parity,
    Majority,
}

/// A register as four words of 32 bits, the lowest first.
type Words = [Tmp; 4];

/// Operations on words.
impl Arm<'_> {
    fn polynomial(&mut self, op: PolynomialOp, a: Tmp, b: Tmp) -> Tmp {
        let w = self.build.width(a);

        self.build
            .pure(w, |dst| Uop::Polynomial { op, w, dst, a, b })
    }

    fn all_added(&mut self, parts: &[Tmp]) -> Tmp {
        let mut sum = parts[0];

        for &part in &parts[1..] {
            sum = self.build.bin(BinOp::Add, sum, part);
        }

        sum
    }

    fn all_xored(&mut self, parts: &[Tmp]) -> Tmp {
        let mut sum = parts[0];

        for &part in &parts[1..] {
            sum = self.build.bin(BinOp::Xor, sum, part);
        }

        sum
    }

    /// A rotation to the right by less than the width.
    fn rotated(&mut self, value: Tmp, distance: u8) -> Tmp {
        if distance == 0 {
            return value;
        }

        let width = self.build.width(value);
        let high = self.build.extract(value, 0, distance);
        let low = self.build.extract(value, distance, width - distance);

        self.build.concat(high, low)
    }

    /// The function that FIPS 180 writes as a capital sigma.
    fn round_sigma(&mut self, value: Tmp, distances: [u8; 3]) -> Tmp {
        let turned = distances.map(|distance| self.rotated(value, distance));

        self.all_xored(&turned)
    }

    /// The function that FIPS 180 writes as a small sigma. The last part of it
    /// is a shift.
    fn schedule_sigma(&mut self, value: Tmp, distances: [u8; 2], shift: u8) -> Tmp {
        let [first, second] = distances.map(|distance| self.rotated(value, distance));
        let shift = self.build.constant(self.build.width(value), shift.into());
        let shifted = self.build.bin(BinOp::Lshr, value, shift);

        self.all_xored(&[first, second, shifted])
    }

    /// The bits of `y` where `x` is 1, and of `z` where it is 0.
    fn choose(&mut self, x: Tmp, y: Tmp, z: Tmp) -> Tmp {
        let differ = self.build.bin(BinOp::Xor, y, z);
        let chosen = self.build.bin(BinOp::And, differ, x);

        self.build.bin(BinOp::Xor, chosen, z)
    }

    /// The bits that at least two of the words have.
    fn majority(&mut self, x: Tmp, y: Tmp, z: Tmp) -> Tmp {
        let both = self.build.bin(BinOp::And, x, y);
        let either = self.build.bin(BinOp::Or, x, y);
        let with_third = self.build.bin(BinOp::And, either, z);

        self.build.bin(BinOp::Or, both, with_third)
    }

    fn words(&mut self, register: u8) -> Words {
        let [low, high] = self.vector_register(register);
        let mut half = |word, lsb| self.build.extract(word, lsb, 32);

        [half(low, 0), half(low, 32), half(high, 0), half(high, 32)]
    }

    fn set_words(&mut self, words: Words) {
        let result = self.assemble(&words);
        self.set_vector_register(self.destination(), result);
    }

    fn other_source(&self) -> u8 {
        self.field(16, 5) as u8
    }
}

/// Decoding.
impl Arm<'_> {
    /// Translate a cryptographic instruction. Returns false if it is not one.
    pub(super) fn cryptographic(&mut self) -> Result<bool, LiftError> {
        let word = self.word;

        match word & 0xffff_fc00 {
            0x4e28_4800 => self.aes_round(false),
            0x4e28_5800 => self.aes_round(true),
            0x4e28_6800 => self.aes_mix(PolynomialOp::AesMix),
            0x4e28_7800 => self.aes_mix(PolynomialOp::AesInverseMix),
            0x5e28_0800 => self.sha1_rotation(),
            0x5e28_1800 => self.sha1_schedule_end(),
            0x5e28_2800 => self.sha256_schedule_start(),
            0xcec0_8000 => self.sha512_schedule_start(),
            0xcec0_8400 => self.sm4_rounds(false),
            _ => return self.cryptographic_of_two(),
        }

        Ok(true)
    }

    /// Instructions with a second source register.
    fn cryptographic_of_two(&mut self) -> Result<bool, LiftError> {
        let word = self.word;

        match word & 0xffe0_fc00 {
            0x5e00_0000 => self.sha1_rounds(RoundFunction::Choose),
            0x5e00_1000 => self.sha1_rounds(RoundFunction::Parity),
            0x5e00_2000 => self.sha1_rounds(RoundFunction::Majority),
            0x5e00_3000 => self.sha1_schedule_start(),
            0x5e00_4000 => self.sha256_rounds(false),
            0x5e00_5000 => self.sha256_rounds(true),
            0x5e00_6000 => self.sha256_schedule_end(),
            0xce60_8000 => self.sha512_rounds_first(),
            0xce60_8400 => self.sha512_rounds_second(),
            0xce60_8800 => self.sha512_schedule_end(),
            0xce60_8c00 => self.xor_with_rotated(),
            0xce60_c000 => self.sm3_schedule(false),
            0xce60_c400 => self.sm3_schedule(true),
            0xce60_c800 => self.sm4_rounds(true),
            _ if word & 0xffe0_8000 == 0xce40_0000 => self.sm3_ss1(),
            _ if word & 0xffe0_c000 == 0xce40_8000 => self.sm3_round(),
            _ if word & 0xffe0_0000 == 0xce80_0000 => self.xor_and_rotate(),
            _ if word & 0xffc0_8000 == 0xce00_0000 => self.xor_of_three(),
            _ if word & 0xbfe0_fc00 == 0x2e20_9c00 => self.polynomial_product(),
            _ if word & 0xbf20_fc00 == 0x0e20_e000 => self.long_polynomial_product()?,
            _ => return Ok(false),
        }

        Ok(true)
    }

    fn sm3_ss1(&mut self) {
        let first = self.words(self.first_source())[3];
        let second = self.words(self.other_source())[3];
        let third = self.words(self.field(10, 5) as u8)[3];
        let rotated = self.rotated(first, 20);
        let sum = self.all_added(&[rotated, second, third]);
        let result = self.rotated(sum, 25);
        let zero = self.build.constant(32, 0);
        self.set_words([zero, zero, zero, result]);
    }

    fn sm3_round(&mut self) {
        let [last, third, second, first] = self.words(self.destination());
        let mut sum = self.words(self.first_source())[3];
        let message = self.words(self.other_source())[self.field(12, 2) as usize];
        let tt2 = self.field(11, 1) != 0;
        let mix = match self.field(10, 2) {
            1 => self.majority(first, second, third),
            3 => self.choose(first, second, third),
            _ => self.all_xored(&[first, second, third]),
        };

        if !tt2 {
            let rotated = self.rotated(first, 20);
            sum = self.build.bin(BinOp::Xor, sum, rotated);
        }

        let mut result = self.all_added(&[last, mix, sum, message]);
        if tt2 {
            result = self.round_sigma(result, [0, 23, 15]);
        }

        let moved = self.rotated(second, if tt2 { 13 } else { 23 });
        self.set_words([third, moved, first, result]);
    }

    fn sm3_schedule(&mut self, second_part: bool) {
        let mut result = self.words(self.destination());
        let first = self.words(self.first_source());
        let second = self.words(self.other_source());

        if second_part {
            let additions = [0, 1, 2, 3].map(|index| {
                let rotated = self.rotated(second[index], 25);

                self.build.bin(BinOp::Xor, first[index], rotated)
            });
            for index in 0..4 {
                result[index] = self.build.bin(BinOp::Xor, result[index], additions[index]);
            }

            let correction = self.round_sigma(additions[0], [17, 2, 26]);
            result[3] = self.build.bin(BinOp::Xor, result[3], correction);
        } else {
            // The final word depends on the newly expanded first word.
            for index in 0..4 {
                let next = second.get(index + 1).copied().unwrap_or(result[0]);
                let rotated = self.rotated(next, 17);
                let mixed = self.all_xored(&[result[index], first[index], rotated]);
                result[index] = self.round_sigma(mixed, [0, 17, 9]);
            }
        }

        self.set_words(result);
    }

    fn sm4_rounds(&mut self, key_schedule: bool) {
        let (mut state, keys) = if key_schedule {
            (
                self.words(self.first_source()),
                self.words(self.other_source()),
            )
        } else {
            (
                self.words(self.destination()),
                self.words(self.first_source()),
            )
        };
        let rotations: &[u8] = if key_schedule {
            &[19, 9]
        } else {
            &[30, 22, 14, 8]
        };

        for key in keys {
            let [oldest, second, third, last] = state;
            let input = self.all_xored(&[second, third, last, key]);
            let bytes = self.polynomial(PolynomialOp::Sm4Substitute, input, input);
            let mut next = self.build.bin(BinOp::Xor, oldest, bytes);
            for &distance in rotations {
                let rotated = self.rotated(bytes, distance);
                next = self.build.bin(BinOp::Xor, next, rotated);
            }

            state = [second, third, last, next];
        }

        self.set_words(state);
    }

    /// AESE and AESD: add the round key, move the bytes and replace them.
    fn aes_round(&mut self, is_inverse: bool) {
        let state = self.vector_register(self.destination());
        let key = self.vector_register(self.first_source());
        let sum = [0, 1].map(|n| self.build.bin(BinOp::Xor, state[n], key[n]));
        let bytes = self.lanes(sum, Shape::new(8, 16));
        let op = if is_inverse {
            PolynomialOp::AesInverseSubstitute
        } else {
            PolynomialOp::AesSubstitute
        };
        let mut columns = Vec::new();

        // A byte in row n comes from the column n places further on, or back.
        for column in 0..4 {
            let moved = [0, 1, 2, 3].map(|row| {
                let distance = if is_inverse { 4 - row } else { row };
                let from = (column + distance) % 4;

                bytes[4 * from + row]
            });
            let moved = self.pack(&moved);
            columns.push(self.polynomial(op, moved, moved));
        }

        let result = self.assemble(&columns);
        self.set_vector_register(self.destination(), result);
    }

    /// AESMC and AESIMC.
    fn aes_mix(&mut self, op: PolynomialOp) {
        let columns = self.words(self.first_source());
        let mixed = columns.map(|column| self.polynomial(op, column, column));
        self.set_words(mixed);
    }

    /// SHA1H.
    fn sha1_rotation(&mut self) {
        let [word, ..] = self.words(self.first_source());
        let turned = self.rotated(word, 2);
        let result = self.assemble(&[turned]);
        self.set_vector_register(self.destination(), result);
    }

    /// SHA1C, SHA1P and SHA1M: four rounds.
    fn sha1_rounds(&mut self, function: RoundFunction) {
        let [mut a, mut b, mut c, mut d] = self.words(self.destination());
        let [mut e, ..] = self.words(self.first_source());

        for word in self.words(self.other_source()) {
            let mixed = match function {
                RoundFunction::Choose => self.choose(b, c, d),
                RoundFunction::Parity => self.all_xored(&[b, c, d]),
                RoundFunction::Majority => self.majority(b, c, d),
            };
            let turned = self.rotated(a, 27);
            let next = self.all_added(&[e, turned, mixed, word]);

            (a, b, c, d, e) = (next, a, self.rotated(b, 2), c, d);
        }

        self.set_words([a, b, c, d]);
    }

    /// SHA1SU0.
    fn sha1_schedule_start(&mut self) {
        let first = self.words(self.destination());
        let second = self.words(self.first_source());
        let third = self.words(self.other_source());
        let next = [first[2], first[3], second[0], second[1]];
        let result = [0, 1, 2, 3].map(|n| self.all_xored(&[first[n], next[n], third[n]]));
        self.set_words(result);
    }

    /// SHA1SU1.
    fn sha1_schedule_end(&mut self) {
        let sums = self.words(self.destination());
        let last = self.words(self.first_source());
        let first = self.all_xored(&[sums[0], last[1]]);
        let second = self.all_xored(&[sums[1], last[2]]);
        let third = self.all_xored(&[sums[2], last[3]]);
        let [w0, w1, w2, w3] = [first, second, third, sums[3]].map(|word| self.rotated(word, 31));
        // The fourth word depends on the first one of the result.
        let turned = self.rotated(w0, 31);
        let w3 = self.all_xored(&[w3, turned]);
        self.set_words([w0, w1, w2, w3]);
    }

    /// SHA256H and SHA256H2: four rounds. The instructions return one half of
    /// the state each and have the halves in the opposite order.
    fn sha256_rounds(&mut self, returns_second: bool) {
        let [upper, lower] = if returns_second {
            [self.first_source(), self.destination()]
        } else {
            [self.destination(), self.first_source()]
        };
        let [mut a, mut b, mut c, mut d] = self.words(upper);
        let [mut e, mut f, mut g, mut h] = self.words(lower);

        for word in self.words(self.other_source()) {
            let sigma = self.round_sigma(e, [6, 11, 25]);
            let chosen = self.choose(e, f, g);
            let first = self.all_added(&[h, sigma, chosen, word]);
            let sigma = self.round_sigma(a, [2, 13, 22]);
            let most = self.majority(a, b, c);
            let next = self.all_added(&[first, sigma, most]);

            (h, g, f, e) = (g, f, e, self.build.bin(BinOp::Add, d, first));
            (d, c, b, a) = (c, b, a, next);
        }

        self.set_words(if returns_second {
            [e, f, g, h]
        } else {
            [a, b, c, d]
        });
    }

    /// SHA256SU0.
    fn sha256_schedule_start(&mut self) {
        let words = self.words(self.destination());
        let [fifth, ..] = self.words(self.first_source());
        let next = [words[1], words[2], words[3], fifth];
        let result = [0, 1, 2, 3].map(|n| {
            let sigma = self.schedule_sigma(next[n], [7, 18], 3);

            self.build.bin(BinOp::Add, words[n], sigma)
        });
        self.set_words(result);
    }

    /// SHA256SU1.
    fn sha256_schedule_end(&mut self) {
        let sums = self.words(self.destination());
        let middle = self.words(self.first_source());
        let last = self.words(self.other_source());
        let seventh = [middle[1], middle[2], middle[3], last[0]];
        let mut known = vec![last[2], last[3]];

        for n in 0..4 {
            let sigma = self.schedule_sigma(known[n], [17, 19], 10);
            known.push(self.all_added(&[sums[n], sigma, seventh[n]]));
        }

        self.set_words([known[2], known[3], known[4], known[5]]);
    }

    /// The destination and both sources.
    fn operands_as_vectors(&mut self) -> [Vector; 3] {
        [self.destination(), self.first_source(), self.other_source()]
            .map(|n| self.vector_register(n))
    }

    /// SHA512H: the first part of two rounds.
    fn sha512_rounds_first(&mut self) {
        let [sums, lower, upper] = self.operands_as_vectors();
        let sigma = self.round_sigma(upper[1], [14, 18, 41]);
        let chosen = self.choose(upper[1], lower[0], lower[1]);
        let first = self.all_added(&[sums[1], sigma, chosen]);

        let next = self.build.bin(BinOp::Add, first, upper[0]);
        let sigma = self.round_sigma(next, [14, 18, 41]);
        let chosen = self.choose(next, upper[1], lower[0]);
        let second = self.all_added(&[sums[0], sigma, chosen]);

        self.set_vector_register(self.destination(), [second, first]);
    }

    /// SHA512H2: the second part of two rounds.
    fn sha512_rounds_second(&mut self) {
        let [sums, third, state] = self.operands_as_vectors();
        let sigma = self.round_sigma(state[0], [28, 34, 39]);
        let most = self.majority(third[0], state[1], state[0]);
        let first = self.all_added(&[sums[1], sigma, most]);

        let sigma = self.round_sigma(first, [28, 34, 39]);
        let most = self.majority(first, state[0], state[1]);
        let second = self.all_added(&[sums[0], sigma, most]);

        self.set_vector_register(self.destination(), [second, first]);
    }

    /// SHA512SU0.
    fn sha512_schedule_start(&mut self) {
        let words = self.vector_register(self.destination());
        let [third, _] = self.vector_register(self.first_source());
        let next = [words[1], third];
        let result = [0, 1].map(|n| {
            let sigma = self.schedule_sigma(next[n], [1, 8], 7);

            self.build.bin(BinOp::Add, words[n], sigma)
        });
        self.set_vector_register(self.destination(), result);
    }

    /// SHA512SU1.
    fn sha512_schedule_end(&mut self) {
        let [sums, last, middle] = self.operands_as_vectors();
        let result = [0, 1].map(|n| {
            let sigma = self.schedule_sigma(last[n], [19, 61], 6);

            self.all_added(&[sums[n], sigma, middle[n]])
        });
        self.set_vector_register(self.destination(), result);
    }

    /// RAX1.
    fn xor_with_rotated(&mut self) {
        let [_, first, second] = self.operands_as_vectors();
        let result = [0, 1].map(|n| {
            let turned = self.rotated(second[n], 63);

            self.build.bin(BinOp::Xor, first[n], turned)
        });
        self.set_vector_register(self.destination(), result);
    }

    /// XAR.
    fn xor_and_rotate(&mut self) {
        let distance = self.field(10, 6) as u8;
        let [_, first, second] = self.operands_as_vectors();
        let result = [0, 1].map(|n| {
            let sum = self.build.bin(BinOp::Xor, first[n], second[n]);

            self.rotated(sum, distance)
        });
        self.set_vector_register(self.destination(), result);
    }

    /// EOR3, and BCAX, which clears bits of the second word by the third.
    fn xor_of_three(&mut self) {
        let clears_bits = self.field(21, 1) == 1;
        let [_, first, second] = self.operands_as_vectors();
        let third = self.vector_register(self.field(10, 5) as u8);
        let result = [0, 1].map(|n| {
            if !clears_bits {
                return self.all_xored(&[first[n], second[n], third[n]]);
            }

            let others = self.build.not(third[n]);
            let kept = self.build.bin(BinOp::And, second[n], others);

            self.build.bin(BinOp::Xor, first[n], kept)
        });
        self.set_vector_register(self.destination(), result);
    }

    /// PMUL: the lower halves of the products of bytes.
    fn polynomial_product(&mut self) {
        let shape = Shape::filling(8, self.vector_width());
        let first = self.vector_register(self.first_source());
        let second = self.vector_register(self.other_source());
        let result = self.zip(shape, first, second, |arm, a, b| {
            arm.polynomial(PolynomialOp::CarrylessProduct, a, b)
        });
        self.set_vector_register(self.destination(), result);
    }

    /// PMULL and PMULL2: whole products of bytes or 64-bit words in one half of
    /// both registers.
    fn long_polynomial_product(&mut self) -> Result<(), LiftError> {
        let is_upper = self.vector_width() == 128;
        let first = self.vector_register(self.first_source());
        let second = self.vector_register(self.other_source());
        let result = match self.field(22, 2) {
            0b00 => {
                let first = self.widened(first, 8, is_upper, false);
                let second = self.widened(second, 8, is_upper, false);
                let mut lanes = Vec::new();

                for (a, b) in first.into_iter().zip(second) {
                    lanes.push(self.polynomial(PolynomialOp::CarrylessProduct, a, b));
                }

                self.assemble(&lanes)
            }
            0b11 => {
                let half = usize::from(is_upper);
                let (a, b) = (first[half], second[half]);

                [
                    self.polynomial(PolynomialOp::CarrylessProduct, a, b),
                    self.polynomial(PolynomialOp::CarrylessProductHigh, a, b),
                ]
            }
            _ => return unsupported("a product of polynomials of this width"),
        };
        self.set_vector_register(self.destination(), result);

        Ok(())
    }
}
