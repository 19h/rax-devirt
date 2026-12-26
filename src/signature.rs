//! The keyed hash that signs pointers.
//!
//! This is QARMA5-64, the cipher that the Arm architecture names for pointer
//! authentication. It says nothing about where a signature goes in a pointer,
//! which is for the translation of an instruction to spell out.
//!
//! A state is a word of 16 cells with four bits each, cell 0 the lowest. They
//! form a square whose rows are the four halfwords.

const ROUNDS: usize = 5;

/// One for each round, from the digits of pi.
const ROUND_CONSTANTS: [u64; ROUNDS] = [
    0x0000_0000_0000_0000,
    0x1319_8a2e_0370_7344,
    0xa409_3822_299f_31d0,
    0x082e_fa98_ec4e_6c89,
    0x4528_21e6_38d0_1377,
];

/// What the rounds of the second half add besides.
const REFLECTION: u64 = 0xc0ac_29b7_c97c_50dd;

/// The cell that each cell comes from, and the same backwards.
const SHUFFLE: [u8; 16] = [13, 6, 11, 0, 7, 12, 1, 10, 8, 3, 14, 5, 2, 9, 4, 15];
const SHUFFLE_BACK: [u8; 16] = [3, 6, 12, 9, 14, 11, 1, 4, 8, 13, 7, 2, 5, 0, 10, 15];

/// The value that replaces each value of a cell, and the same backwards.
const REPLACE: [u8; 16] = [11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10];
const REPLACE_BACK: [u8; 16] = [5, 14, 13, 8, 10, 11, 1, 9, 2, 6, 15, 0, 4, 12, 7, 3];

/// The same as [`SHUFFLE`] for the modifier.
const SHUFFLE_MODIFIER: [u8; 16] = [4, 5, 6, 7, 11, 2, 3, 8, 12, 13, 14, 15, 0, 1, 10, 9];

/// Cells of the modifier that go through [`shift_cell`] in each round.
const SHIFTED_CELLS: [usize; 7] = [2, 4, 7, 11, 12, 14, 15];

/// The hash of `data` and `modifier` under the key with these two halves.
pub fn hash(data: u64, modifier: u64, key_high: u64, key_low: u64) -> u64 {
    let middle_key = key_high.rotate_right(1) ^ key_high >> 63;
    let mut modifiers = [modifier; ROUNDS + 1];

    for round in 0..ROUNDS {
        modifiers[round + 1] = next_modifier(modifiers[round]);
    }

    let mut state = data ^ key_high;

    for round in 0..ROUNDS {
        state ^= key_low ^ modifiers[round] ^ ROUND_CONSTANTS[round];

        if round > 0 {
            state = mix(shuffle(state, &SHUFFLE));
        }

        state = replace(state, &REPLACE);
    }

    state ^= middle_key ^ modifiers[ROUNDS];
    state = replace(mix(shuffle(state, &SHUFFLE)), &REPLACE);
    state = mix(shuffle(state, &SHUFFLE)) ^ key_low;
    state = replace(shuffle(state, &SHUFFLE_BACK), &REPLACE_BACK);
    state = shuffle(mix(state), &SHUFFLE_BACK) ^ key_high ^ modifiers[ROUNDS];

    for round in (0..ROUNDS).rev() {
        state = replace(state, &REPLACE_BACK);

        if round > 0 {
            state = shuffle(mix(state), &SHUFFLE_BACK);
        }

        state ^= key_low ^ modifiers[round] ^ ROUND_CONSTANTS[round] ^ REFLECTION;
    }

    state ^ middle_key
}

fn cell(state: u64, at: usize) -> u64 {
    state >> (4 * at) & 15
}

fn shuffle(state: u64, from: &[u8; 16]) -> u64 {
    let mut out = 0;

    for (at, &source) in from.iter().enumerate() {
        out |= cell(state, source as usize) << (4 * at);
    }

    out
}

fn replace(state: u64, by: &[u8; 16]) -> u64 {
    let mut out = 0;

    for at in 0..16 {
        out |= (by[cell(state, at) as usize] as u64) << (4 * at);
    }

    out
}

/// Each cell becomes the sum of the other three in its column. The bits of the
/// first and the last are turned by one place and those of the second by two.
fn mix(state: u64) -> u64 {
    turn_by_one(state.rotate_right(16))
        ^ turn_by_two(state.rotate_right(32))
        ^ turn_by_one(state.rotate_right(48))
}

fn turn_by_one(state: u64) -> u64 {
    state << 1 & 0xeeee_eeee_eeee_eeee | state >> 3 & 0x1111_1111_1111_1111
}

fn turn_by_two(state: u64) -> u64 {
    state << 2 & 0xcccc_cccc_cccc_cccc | state >> 2 & 0x3333_3333_3333_3333
}

fn next_modifier(modifier: u64) -> u64 {
    let mut out = shuffle(modifier, &SHUFFLE_MODIFIER);

    for at in SHIFTED_CELLS {
        let old = cell(out, at);

        out ^= (old ^ shift_cell(old)) << (4 * at);
    }

    out
}

/// Move the bits of a cell down. The two that were lowest make the new one.
fn shift_cell(cell: u64) -> u64 {
    cell >> 1 | ((cell ^ cell >> 1) & 1) << 3
}

#[cfg(test)]
mod tests {
    use super::*;
    use rax::arm::aarch64::pauth::{PauthAlgorithm, PauthKey};

    /// The example that comes with the definition of the cipher (Avanzi, "The
    /// QARMA Block Cipher Family"), for this number of rounds and these
    /// replacements.
    #[test]
    fn the_published_example() {
        let key = (0x84be_85ce_9804_e94b, 0xec28_02d4_e0a4_88e9);

        let result = hash(0xfb62_3599_da6e_8127, 0x477d_469d_ec0b_8762, key.0, key.1);

        assert_eq!(result, 0xc003_b939_99b3_3765);
    }

    /// RAX has its own implementation, which it compares with QEMU's.
    #[test]
    fn the_hash_agrees_with_rax() {
        let mut seed = 0x1234_5678_9abc_def1_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;

            seed
        };
        let few = [0, 1, u64::MAX, 1 << 63, 0x0123_4567_89ab_cdef];
        let mut words = few.to_vec();
        words.extend((0..200).map(|_| next()));

        for &data in &words {
            let [modifier, high, low] = [next(), next(), next()].map(|word| match word % 7 {
                0..=4 => few[(word % 5) as usize],
                _ => word,
            });
            let key = PauthKey { hi: high, lo: low };
            let theirs = PauthAlgorithm::Qarma5.compute(data, modifier, key);

            assert_eq!(hash(data, modifier, high, low), theirs, "{data:#x}");
        }
    }
}
