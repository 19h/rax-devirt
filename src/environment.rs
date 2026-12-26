//! What an AArch64 program depends on besides its registers and memory.
//!
//! Some instructions follow rules that an operating system sets and a program
//! cannot read: which keys sign pointers, whether the upper byte of an address
//! counts, and how an atomic access has to be aligned. They belong to the image
//! of a program and stay the same during a run.
//!
//! [`Environment::default`] is what an ELF or PE file gets: no pointer is
//! signed, and every rule is the strict one of ARMv8.2. [`Environment::apple`]
//! has the rules of macOS.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

/// Ticks of the system counter in a second, as RAX's processor has it.
const COUNTER_FREQUENCY: u64 = 62_500_000;

/// The same on a Mac.
const APPLE_COUNTER_FREQUENCY: u64 = 24_000_000;

/// The keys of a processor. The first four sign addresses of instructions and
/// of data. The last signs data of any kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
#[repr(u8)]
pub enum KeyName {
    Ia,
    Ib,
    Da,
    Db,
    Ga,
}

impl KeyName {
    pub const ALL: [KeyName; 5] = [
        KeyName::Ia,
        KeyName::Ib,
        KeyName::Da,
        KeyName::Db,
        KeyName::Ga,
    ];

    pub const fn name(self) -> &'static str {
        match self {
            KeyName::Ia => "ia",
            KeyName::Ib => "ib",
            KeyName::Da => "da",
            KeyName::Db => "db",
            KeyName::Ga => "ga",
        }
    }

    /// True for a key that signs addresses of data.
    pub const fn is_for_data(self) -> bool {
        matches!(self, KeyName::Da | KeyName::Db)
    }
}

impl std::fmt::Display for KeyName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// A key of 128 bits. Texts have it as 32 hexadecimal digits, the upper half
/// first.
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct Key {
    pub high: u64,
    pub low: u64,
}

impl Key {
    pub fn parse(text: &str) -> Option<Key> {
        let is_hexadecimal = text.bytes().all(|digit| digit.is_ascii_hexdigit());

        if text.len() != 32 || !is_hexadecimal {
            return None;
        }

        let number = u128::from_str_radix(text, 16).ok()?;

        Some(Key {
            high: (number >> 64) as u64,
            low: number as u64,
        })
    }

    /// The hash that a signature is made of. See [`crate::signature`].
    pub fn hash(self, data: u64, modifier: u64) -> u64 {
        crate::signature::hash(data, modifier, self.high, self.low)
    }

    /// The key that a file on its own gets: the start of the SHA-256 of
    /// `devirt ia` for the key IA, and so on. A real one is random and secret,
    /// so any fixed one is as good as another.
    fn fixed(name: KeyName) -> Key {
        let hash = Sha256::digest(format!("devirt {name}"));
        let half = |at: usize| {
            let bytes = hash[at..].first_chunk().expect("a hash has 32 bytes");

            u64::from_be_bytes(*bytes)
        };

        Key {
            high: half(0),
            low: half(8),
        }
    }
}

impl std::fmt::Display for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:016x}{:016x}", self.high, self.low)
    }
}

impl std::fmt::Debug for Key {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self, f)
    }
}

impl Serialize for Key {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_str(self)
    }
}

impl<'de> Deserialize<'de> for Key {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Key, D::Error> {
        let text = String::deserialize(deserializer)?;
        let wrong = || serde::de::Error::custom("a key has 32 hexadecimal digits");

        Key::parse(&text).ok_or_else(wrong)
    }
}

/// Which pointers a program signs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Signing {
    /// None. An instruction that signs or authenticates one leaves it as it is.
    Off,
    /// Return addresses only, as macOS lets an arm64 program do it.
    Arm64,
    /// Return addresses, pointers to code and pointers to data.
    Arm64e,
}

/// See the [module](self).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Environment {
    /// The keys in use. Signing with one that is not here changes nothing, and
    /// neither does authenticating.
    pub keys: BTreeMap<KeyName, Key>,
    /// A load or store does not look at bits 63 to 56 of its address. The
    /// address of an instruction always counts as a whole.
    pub ignores_top_byte: bool,
    /// Check logical tags against initially zero allocation tags. Implies
    /// top-byte ignore for data addresses.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub checked_tags: bool,
    /// Select VL=256 for the direct interpreter. Streaming mode uses SVL=128.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub wide_vectors: bool,
    /// Route synchronous calls through the corresponding exception vectors.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub exception_vectors: bool,
    /// An atomic or ordered access can have any address, as long as it stays
    /// within 16 bytes that are aligned. Otherwise it has to be aligned to its
    /// size. Exclusive accesses always do.
    pub atomics_within_16_bytes: bool,
    /// What CNTFRQ_EL0 holds.
    pub counter_frequency: u64,
    /// Fixed replies for RNDR and RNDRRS in an isolated replay. RAX uses
    /// zero to report an unavailable number.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub random_replies: Option<[u64; 2]>,
    /// If true, stop at a pending untimed wait until an event is supplied.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub suspend_on_wait: bool,
}

impl Default for Environment {
    fn default() -> Environment {
        Environment {
            keys: BTreeMap::new(),
            ignores_top_byte: false,
            checked_tags: false,
            wide_vectors: false,
            exception_vectors: false,
            atomics_within_16_bytes: false,
            counter_frequency: COUNTER_FREQUENCY,
            random_replies: None,
            suspend_on_wait: false,
        }
    }
}

impl Environment {
    /// The rules of macOS, with fixed keys for what a program signs.
    pub fn apple(signing: Signing) -> Environment {
        let signs = |name: KeyName| match signing {
            Signing::Off => false,
            Signing::Arm64 => matches!(name, KeyName::Ib | KeyName::Db | KeyName::Ga),
            Signing::Arm64e => true,
        };
        let keys = KeyName::ALL
            .into_iter()
            .filter(|&name| signs(name))
            .map(|name| (name, Key::fixed(name)))
            .collect();

        Environment {
            keys,
            ignores_top_byte: true,
            checked_tags: false,
            wide_vectors: false,
            exception_vectors: false,
            atomics_within_16_bytes: true,
            counter_frequency: APPLE_COUNTER_FREQUENCY,
            random_replies: None,
            suspend_on_wait: false,
        }
    }

    /// The same rules with the keys that `signing` needs. Those in use keep
    /// their value.
    pub fn with_signing(&self, signing: Signing) -> Environment {
        let mut keys = Environment::apple(signing).keys;

        for (name, key) in &mut keys {
            *key = self.key(*name).unwrap_or(*key);
        }

        Environment {
            keys,
            ..self.clone()
        }
    }

    /// The key with this name, if it is in use.
    pub fn key(&self, name: KeyName) -> Option<Key> {
        self.keys.get(&name).copied()
    }

    /// `address` with a signature, as the instruction for the key leaves it. The
    /// address is one of a program, without a tag. If the key is not in use,
    /// this is the address itself.
    pub(crate) fn signed(&self, name: KeyName, address: u64, modifier: u64) -> u64 {
        const UPPER_BYTE: u64 = 0xff << 56;
        const BELOW_BIT_55: u64 = 0x7f << 48;

        debug_assert_eq!(address >> 48, 0);

        let Some(key) = self.key(name) else {
            return address;
        };
        let holds_tag = name.is_for_data() && self.data_ignores_top_byte();
        let bits = if holds_tag {
            BELOW_BIT_55
        } else {
            UPPER_BYTE | BELOW_BIT_55
        };

        address | key.hash(address, modifier) & bits
    }

    pub(crate) fn data_ignores_top_byte(&self) -> bool {
        self.ignores_top_byte || self.checked_tags
    }

    /// The address that a load or store through `address` goes to.
    pub fn data_address(&self, address: u64) -> u64 {
        if self.data_ignores_top_byte() {
            address & crate::word::mask(56)
        } else {
            address
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_written_as_digits() {
        let key = Key {
            high: 0x0123_4567_89ab_cdef,
            low: 0x10,
        };
        let text = "0123456789abcdef0000000000000010";

        assert_eq!(key.to_string(), text);
        assert_eq!(Key::parse(text), Some(key));

        for bad in ["", "+123456789abcdef0000000000000010", &text[1..]] {
            assert_eq!(Key::parse(bad), None, "{bad:?}");
        }
    }

    /// The digits are from `printf 'devirt ia' | shasum -a 256`.
    #[test]
    fn the_fixed_keys_are_the_documented_ones() {
        let environment = Environment::apple(Signing::Arm64e);
        let key = |name| environment.key(name).unwrap().to_string();

        assert_eq!(key(KeyName::Ia), "5aacc66125f68b0ffde0a361433f85f3");
        assert_eq!(key(KeyName::Db), "e8cc26a6f72a9485cf0dbd4a4a2775ff");
    }

    #[test]
    fn plain_arm64_signs_with_the_b_keys_only() {
        let environment = Environment::apple(Signing::Arm64);
        let names: Vec<KeyName> = environment.keys.keys().copied().collect();

        assert_eq!(names, [KeyName::Ib, KeyName::Db, KeyName::Ga]);
        assert!(Environment::apple(Signing::Off).keys.is_empty());
        assert!(Environment::default().keys.is_empty());
    }

    /// This is for addresses in files. The instructions have a test of their
    /// own.
    #[test]
    fn signed_addresses_are_those_of_rax() {
        use rax::arm::aarch64::pauth::{
            PauthAddressLayout, PauthAlgorithm, PauthKey, PauthProfile,
        };

        let addresses = [0, 0x1_0000_4000, 0x7fff_ffff_fff8, 0xffff_ffff_ffff];
        let modifiers = [0, 0x1234, 0xd9b2 << 48 | 0x1_0000_8010];

        for (ignores_top_byte, checked_tags) in [(false, false), (true, false), (false, true)] {
            let environment = Environment {
                ignores_top_byte,
                checked_tags,
                ..Environment::apple(Signing::Arm64e)
            };

            for name in [KeyName::Ia, KeyName::Ib, KeyName::Da, KeyName::Db] {
                let has_tag = name.is_for_data() && (ignores_top_byte || checked_tags);
                let layout = PauthAddressLayout::new(48, has_tag).unwrap();
                let Key { high, low } = environment.key(name).unwrap();
                let key = PauthKey { hi: high, lo: low };

                for (address, modifier) in addresses
                    .into_iter()
                    .flat_map(|address| modifiers.map(|modifier| (address, modifier)))
                {
                    let expected = layout.sign(
                        PauthAlgorithm::Qarma5,
                        PauthProfile::FpacCombine,
                        address,
                        modifier,
                        key,
                    );
                    let signed = environment.signed(name, address, modifier);

                    assert_eq!(signed, expected, "{name} {address:#x} {modifier:#x}");
                }
            }
        }

        let plain = Environment::apple(Signing::Off);
        assert_eq!(plain.signed(KeyName::Ia, 0x4000, 7), 0x4000);
    }

    #[test]
    fn an_environment_survives_a_manifest() {
        for environment in [
            Environment::default(),
            Environment::apple(Signing::Arm64),
            Environment::apple(Signing::Arm64e),
        ] {
            let text = toml::to_string(&environment).unwrap();
            assert_eq!(toml::from_str::<Environment>(&text).unwrap(), environment);

            let text = serde_json::to_string(&environment).unwrap();
            assert_eq!(
                serde_json::from_str::<Environment>(&text).unwrap(),
                environment
            );
        }

        let partial: Environment = toml::from_str("ignores_top_byte = true").unwrap();
        assert!(partial.ignores_top_byte);
        assert_eq!(partial.counter_frequency, COUNTER_FREQUENCY);

        for bad in ["[keys]\nic = \"00\"", "[keys]\nia = \"00\"", "speed = 1"] {
            assert!(toml::from_str::<Environment>(bad).is_err(), "{bad}");
        }
    }
}
