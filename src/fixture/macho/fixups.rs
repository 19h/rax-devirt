//! The pointers that dyld sets before a Mach-O program starts.
//!
//! A linker leaves each of them encoded: what it should point to, whether it
//! needs a signature, and how far it is to the next one. So those of a page
//! form a chain. A table in the file has the start of each chain and the names
//! of what the program imports. Apple describes the table in
//! `mach-o/fixup-chains.h`.
//!
//! Here a pointer gets the value that dyld would give it if the file were at
//! its preferred address, signed with the keys of the image. No library is
//! loaded, so what a program imports has no address. It gets a page that is not
//! mapped, and [`Image::import`] knows its name.

use super::Segment;
use crate::environment::KeyName;
use crate::mem::{Image, PAGE};
use crate::word::mask;

/// The page of the first import. The others follow. No program or library of
/// macOS is that far up.
pub(super) const IMPORTS: u64 = 0x6000_0000_0000;

const CUT_OFF: &str = "the Mach-O table of chained fixups is cut off";

/// What the start of a chain is on a page without pointers.
const NO_POINTERS: u16 = 0xffff;

/// The bit for a page with several chains, which only 32-bit programs have.
const SEVERAL_CHAINS: u16 = 0x8000;

/// Decode every pointer in the segments of a file, which are all in `segments`
/// in the order of the file.
pub(super) fn apply(image: &mut Image, table: &[u8], segments: &[Segment]) -> Result<(), String> {
    let table = Table(table);
    let imports = table.imports()?;
    let environment = image.environment().clone();
    let header = segments.iter().find(|segment| segment.has_header);

    for (index, description) in table.described_segments()? {
        let segment = segments
            .get(index)
            .ok_or("the Mach-O table of chained fixups is for other segments")?;
        let base = header
            .map(|header| header.addresses.start)
            .ok_or("the Mach-O file has chained fixups and does not map its header")?;
        let chains = table.chains(description, segment, base)?;

        for (place, pointer) in chains.pointers(image, base)? {
            let address = pointer
                .address(&imports)
                .ok_or_else(|| format!("the pointer at {place:#x} is for no import"))?;
            let value = match pointer.signature {
                None => address,
                Some(_) if address >> 48 != 0 => {
                    return Err(format!("the signed pointer at {place:#x} is no address"));
                }
                Some(signature) => {
                    environment.signed(signature.key, address, signature.modifier(place))
                }
            };

            image
                .write(place, &value.to_le_bytes())
                .expect("the pointer was read from there");
        }
    }

    let is_in_the_way = |segment: &Segment| segment.addresses.end > IMPORTS;

    if !imports.is_empty() && segments.iter().any(is_in_the_way) {
        return Err(format!("the Mach-O file has a segment beyond {IMPORTS:#x}"));
    }

    let names = imports
        .into_iter()
        .enumerate()
        .map(|(index, import)| (import_address(index), import.name));
    image.set_imports(names.collect());

    Ok(())
}

fn import_address(index: usize) -> u64 {
    IMPORTS + index as u64 * PAGE as u64
}

/// Something that the program takes from a library.
struct Import {
    name: String,
    addend: u64,
}

/// The table. Reading past its end is an error.
struct Table<'a>(&'a [u8]);

impl Table<'_> {
    fn bytes<const N: usize>(&self, at: usize) -> Result<[u8; N], String> {
        let bytes = self.0.get(at..).and_then(|rest| rest.first_chunk());

        bytes.copied().ok_or_else(|| CUT_OFF.into())
    }

    fn half(&self, at: usize) -> Result<u16, String> {
        self.bytes(at).map(u16::from_le_bytes)
    }

    fn word(&self, at: usize) -> Result<u32, String> {
        self.bytes(at).map(u32::from_le_bytes)
    }

    fn long(&self, at: usize) -> Result<u64, String> {
        self.bytes(at).map(u64::from_le_bytes)
    }

    /// A word of the header, which says where the parts are and how large.
    fn header(&self, word: usize) -> Result<usize, String> {
        self.word(4 * word).map(|value| value as usize)
    }

    /// The segments with pointers, by number, and where each is described.
    fn described_segments(&self) -> Result<Vec<(usize, usize)>, String> {
        let list = self.header(1)?;
        let count = self.word(list)? as usize;
        let mut out = Vec::new();

        for index in 0..count {
            let distance = self.word(list + 4 + 4 * index)? as usize;

            if distance != 0 {
                out.push((index, list + distance));
            }
        }

        Ok(out)
    }

    fn imports(&self) -> Result<Vec<Import>, String> {
        let (list, names, count) = (self.header(2)?, self.header(3)?, self.header(4)?);

        if count == 0 {
            return Ok(Vec::new());
        }

        let (format, compression) = (self.header(5)?, self.header(6)?);

        if compression != 0 {
            return Err("the Mach-O file has compressed names for its imports".into());
        }

        let mut out = Vec::new();

        for index in 0..count {
            let (name, addend) = match format {
                1 => (self.word(list + 4 * index)? >> 9, 0),
                2 => {
                    let at = list + 8 * index;
                    let addend = self.word(at + 4)? as i32;

                    (self.word(at)? >> 9, addend as u64)
                }
                3 => {
                    let at = list + 16 * index;

                    (self.word(at + 4)?, self.long(at + 8)?)
                }
                other => return Err(format!("the list of imports has the format {other}")),
            };

            out.push(Import {
                name: self.name(names + name as usize)?,
                addend,
            });
        }

        Ok(out)
    }

    /// A text that ends with a zero.
    fn name(&self, at: usize) -> Result<String, String> {
        let rest = self.0.get(at..).ok_or(CUT_OFF)?;
        let length = rest.iter().position(|&byte| byte == 0).ok_or(CUT_OFF)?;

        Ok(String::from_utf8_lossy(&rest[..length]).into_owned())
    }

    /// The chains of a segment, which are described at `at`.
    fn chains(&self, at: usize, segment: &Segment, base: u64) -> Result<Chains, String> {
        let page_bytes = u64::from(self.half(at + 4)?);
        let format = Format::new(self.half(at + 6)?)?;
        let distance = self.long(at + 8)?;
        let count = usize::from(self.half(at + 20)?);
        let first = segment.addresses.start;

        if base.wrapping_add(distance) != first {
            return Err(format!(
                "the chained fixups for {first:#x} are for another address"
            ));
        }

        let mut starts = Vec::new();

        for index in 0..count {
            let start = self.half(at + 22 + 2 * index)?;

            if start == NO_POINTERS {
                continue;
            }

            if start & SEVERAL_CHAINS != 0 {
                return Err(format!("a page at {first:#x} has several chains"));
            }

            let page = first + index as u64 * page_bytes;
            starts.push((page + u64::from(start), page + page_bytes));
        }

        Ok(Chains {
            format,
            starts,
            end: segment.addresses.end,
        })
    }
}

/// Where the pointers of a segment are.
struct Chains {
    format: Format,
    /// The first pointer of a page, and the end of the page.
    starts: Vec<(u64, u64)>,
    /// The end of the segment.
    end: u64,
}

impl Chains {
    /// All pointers with their addresses. None is changed before the last one
    /// is found.
    fn pointers(&self, image: &Image, base: u64) -> Result<Vec<(u64, Pointer)>, String> {
        let mut out = Vec::new();

        for &(start, page_end) in &self.starts {
            let mut place = start;

            loop {
                let word = Some(place)
                    .filter(|&place| place < page_end && place + 8 <= self.end)
                    .and_then(|place| image.read(place, 8))
                    .ok_or_else(|| format!("a chain of pointers leaves its page at {place:#x}"))?;
                let word = u64::from_le_bytes(word.try_into().expect("eight bytes"));
                let pointer = self.format.decode(word, base);
                let distance = pointer.distance;
                out.push((place, pointer));

                if distance == 0 {
                    break;
                }

                place += distance;
            }
        }

        Ok(out)
    }
}

/// What an encoded pointer says.
struct Pointer {
    target: Target,
    signature: Option<Signature>,
    /// Bytes to the next one, or 0 at the end of the chain.
    distance: u64,
}

impl Pointer {
    /// What it points to. `None` for an import that is not in the list.
    fn address(&self, imports: &[Import]) -> Option<u64> {
        let (index, addend) = match self.target {
            Target::Address(address) => return Some(address),
            Target::Import { index, addend } => (index, addend),
        };
        let import = imports.get(index)?;
        let distance = import.addend.wrapping_add(addend);

        Some(import_address(index).wrapping_add(distance))
    }
}

enum Target {
    Address(u64),
    Import { index: usize, addend: u64 },
}

struct Signature {
    key: KeyName,
    number: u16,
    /// The address of the pointer is a part of the second word as well, so a
    /// copy elsewhere has another signature.
    has_place: bool,
}

impl Signature {
    /// The second word that the pointer at `place` is signed with.
    fn modifier(&self, place: u64) -> u64 {
        let number = u64::from(self.number);

        if self.has_place {
            number << 48 | place & mask(48)
        } else {
            number
        }
    }
}

/// How the pointers of a segment are encoded.
#[derive(Clone, Copy)]
struct Format {
    is_arm64e: bool,
    /// A target without a signature is a distance from the header, and not an
    /// address. One with a signature always is.
    is_from_header: bool,
    /// Size of the number of an import.
    import_bits: u8,
}

impl Format {
    fn new(number: u16) -> Result<Format, String> {
        let (is_arm64e, is_from_header, import_bits) = match number {
            1 => (true, false, 16),
            2 => (false, false, 24),
            6 => (false, true, 24),
            9 => (true, true, 16),
            12 => (true, true, 24),
            _ => {
                let owner = match number {
                    3..=5 => "of 32-bit programs",
                    7 | 8 | 11 => "of a kernel",
                    10 | 14 => "of firmware",
                    13 | 15 | 16 => "of the shared cache",
                    _ => "that is not known",
                };

                return Err(format!("the Mach-O file has chained fixups {owner}"));
            }
        };

        Ok(Format {
            is_arm64e,
            is_from_header,
            import_bits,
        })
    }

    fn decode(self, word: u64, base: u64) -> Pointer {
        if self.is_arm64e {
            self.decode_arm64e(word, base)
        } else {
            self.decode_arm64(word, base)
        }
    }

    fn decode_arm64(self, word: u64, base: u64) -> Pointer {
        let target = if field(word, 63, 1) == 1 {
            Target::Import {
                index: field(word, 0, self.import_bits) as usize,
                addend: field(word, 24, 8),
            }
        } else {
            self.plain_target(field(word, 0, 36), field(word, 36, 8), base)
        };

        Pointer {
            target,
            signature: None,
            distance: 4 * field(word, 51, 12),
        }
    }

    fn decode_arm64e(self, word: u64, base: u64) -> Pointer {
        let is_signed = field(word, 63, 1) == 1;
        let is_import = field(word, 62, 1) == 1;

        let target = if is_import {
            // The signature takes the place of the addend, which has a sign.
            let addend = if is_signed {
                0
            } else {
                (field(word, 32, 19) << 45) as i64 >> 45
            };

            Target::Import {
                index: field(word, 0, self.import_bits) as usize,
                addend: addend as u64,
            }
        } else if is_signed {
            Target::Address(base.wrapping_add(field(word, 0, 32)))
        } else {
            self.plain_target(field(word, 0, 43), field(word, 43, 8), base)
        };

        let signature = is_signed.then(|| Signature {
            key: KeyName::ALL[field(word, 49, 2) as usize],
            number: field(word, 32, 16) as u16,
            has_place: field(word, 48, 1) == 1,
        });

        Pointer {
            target,
            signature,
            distance: 8 * field(word, 51, 11),
        }
    }

    /// A target without a signature, which can have a tag in its upper byte.
    fn plain_target(self, target: u64, tag: u64, base: u64) -> Target {
        let start = if self.is_from_header { base } else { 0 };

        Target::Address(start.wrapping_add(target) | tag << 56)
    }
}

/// `count` bits of `word` from `low` up.
fn field(word: u64, low: u8, count: u8) -> u64 {
    word >> low & mask(count)
}
