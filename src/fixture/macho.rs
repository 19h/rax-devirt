//! Map an arm64 or arm64e Mach-O file at its preferred addresses for isolated
//! regions. The pointers of the file are set as dyld would do it. No libraries,
//! slide or initializers are implied.

mod fixups;

use crate::environment::{Environment, KeyName, Signing};
use crate::mem::{Image, Isa, Prot};
use goblin::container::Endian;
use goblin::mach::constants::cputype::{
    CPU_SUBTYPE_ARM64_ALL, CPU_SUBTYPE_ARM64_E, CPU_SUBTYPE_ARM64_V8, CPU_SUBTYPE_MASK,
    CPU_TYPE_ARM64,
};
use goblin::mach::constants::{VM_PROT_EXECUTE, VM_PROT_WRITE};
use goblin::mach::fat::FAT_MAGIC;
use goblin::mach::header::{
    MH_BUNDLE, MH_CIGAM, MH_CIGAM_64, MH_DYLIB, MH_EXECUTE, MH_MAGIC, MH_MAGIC_64, SIZEOF_HEADER_64,
};
use goblin::mach::load_command::{CommandVariant, LoadCommand, SegmentCommand64};
use std::ops::Range;

/// A universal file whose parts can lie beyond 4 GiB.
const FAT_MAGIC_64: u32 = FAT_MAGIC + 1;

/// dyld makes the segment read-only once its pointers are set.
const SG_READ_ONLY: u32 = 0x10;

/// Every load command starts with its kind and its size.
const SMALLEST_COMMAND: usize = 8;

/// Variants of arm64 and of arm64e for the M1 and later processors.
const CPU_SUBTYPE_ARM64_X1: u32 = 3;
const CPU_SUBTYPE_ARM64_E_X1: u32 = 12;

/// Whether the file starts like one for macOS, of whatever kind.
pub(crate) fn is_macho(bytes: &[u8]) -> bool {
    matches!(
        big_word(bytes, 0),
        Some(MH_MAGIC | MH_CIGAM | MH_MAGIC_64 | MH_CIGAM_64 | FAT_MAGIC | FAT_MAGIC_64)
    )
}

/// The two kinds of program for arm64.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Variant {
    Arm64,
    /// Its pointers are signed.
    Arm64e,
}

impl Variant {
    fn new(cpu_subtype: u32) -> Result<Variant, String> {
        match cpu_subtype & !CPU_SUBTYPE_MASK {
            CPU_SUBTYPE_ARM64_ALL | CPU_SUBTYPE_ARM64_V8 | CPU_SUBTYPE_ARM64_X1 => {
                Ok(Variant::Arm64)
            }
            CPU_SUBTYPE_ARM64_E | CPU_SUBTYPE_ARM64_E_X1 => Ok(Variant::Arm64e),
            other => Err(format!("variant {other} of arm64 is not known")),
        }
    }

    /// The variant that signs with the keys of this environment.
    fn for_environment(environment: &Environment) -> Variant {
        if environment.keys.contains_key(&KeyName::Ia) {
            Variant::Arm64e
        } else {
            Variant::Arm64
        }
    }

    fn environment(self) -> Environment {
        match self {
            Variant::Arm64 => Environment::apple(Signing::Arm64),
            Variant::Arm64e => Environment::apple(Signing::Arm64e),
        }
    }
}

/// Where a segment is in memory.
struct Segment {
    addresses: Range<u64>,
    /// It starts with the header of the file. Distances count from there.
    has_header: bool,
}

/// Load the segments of an arm64 or arm64e executable, library or bundle, or of
/// that part of a universal file. With both parts, this is the one for arm64.
///
/// Pointers get the values that they have at the preferred address of the file.
/// Those of an arm64e file are signed with the fixed keys of
/// [`Environment::apple`]. What the file imports has an address that is not
/// mapped, see [`Image::import`].
///
/// Refuse encrypted contents, object files, files of a kernel or of the shared
/// cache, and segments that overlap.
pub fn load_macho(bytes: &[u8]) -> Result<Image, String> {
    let part = arm64_part(bytes, Variant::Arm64)?;

    load(part, &environment(part))
}

/// Load a file like [`load_macho`], but for a program with this environment,
/// whose keys sign the pointers. If they are those of arm64e and the file has
/// that part, load it instead of the one for arm64.
pub fn load_macho_for(bytes: &[u8], environment: &Environment) -> Result<Image, String> {
    let part = arm64_part(bytes, Variant::for_environment(environment))?;

    load(part, environment)
}

/// The rules of macOS for the program that [`load_macho`] finds in a file. If it
/// refuses the file, these are the ones for arm64.
pub(super) fn environment(bytes: &[u8]) -> Environment {
    let variant = arm64_part(bytes, Variant::Arm64)
        .ok()
        .and_then(|part| little_word(part, 8))
        .and_then(|cpu_subtype| Variant::new(cpu_subtype).ok());

    variant.unwrap_or(Variant::Arm64).environment()
}

fn load(bytes: &[u8], environment: &Environment) -> Result<Image, String> {
    let mut image = Image::for_isa(Isa::Aarch64);
    image.set_environment(environment.clone());

    let mut segments = Vec::new();
    let mut mapped: Vec<Range<u64>> = Vec::new();
    let mut fixups = None;
    let (variant, commands) = commands(bytes)?;

    for command in commands {
        match command.command {
            CommandVariant::Segment64(segment) => {
                let start = segment.vmaddr;
                let addresses = start..start.saturating_add(segment.vmsize);
                segments.push(Segment {
                    addresses: addresses.clone(),
                    has_header: segment.fileoff == 0 && segment.filesize > 0,
                });

                if !map(&mut image, bytes, &segment)? {
                    continue;
                }

                let overlaps =
                    |other: &Range<u64>| start < other.end && other.start < addresses.end;

                if mapped.iter().any(overlaps) {
                    return Err(format!("the Mach-O segment at {start:#x} overlaps another"));
                }

                mapped.push(addresses);
            }
            CommandVariant::EncryptionInfo64(info) if info.cryptid != 0 => {
                return Err("the Mach-O file is encrypted".into());
            }
            CommandVariant::DyldInfo(info) | CommandVariant::DyldInfoOnly(info) => {
                let has_pointers = info.rebase_size > 0 || info.bind_size > 0;

                // The first arm64e linkers also made chains, in another way.
                if variant == Variant::Arm64e && has_pointers {
                    return Err("the arm64e file has no table of chained fixups".into());
                }
            }
            CommandVariant::DyldChainedFixups(table) => {
                let table = part(bytes, table.dataoff.into(), table.datasize.into())
                    .ok_or("the Mach-O table of chained fixups is cut off")?;
                fixups = Some(table);
            }
            _ => {}
        }
    }

    if mapped.is_empty() {
        return Err("the Mach-O file has no segments".into());
    }

    if let Some(table) = fixups {
        fixups::apply(&mut image, table, &segments)?;
    }

    Ok(image)
}

/// The file itself, or the part of a universal file for arm64. If it has one
/// for each variant, the `wanted` one.
fn arm64_part(bytes: &[u8], wanted: Variant) -> Result<&[u8], String> {
    let entry_size = match big_word(bytes, 0) {
        Some(FAT_MAGIC) => 20,
        Some(FAT_MAGIC_64) => 32,
        _ => return Ok(bytes),
    };
    let count = big_word(bytes, 4).ok_or("the universal file is cut off")? as usize;
    let entries = bytes[8..].chunks_exact(entry_size).take(count);
    let mut found = None;
    let mut refusal = None;

    for entry in entries {
        let word = |n: usize| big_word(entry, 4 * n).expect("inside the entry");
        let long = |n: usize| u64::from(word(n)) << 32 | u64::from(word(n + 1));
        let (processor, cpu_subtype) = (word(0), word(1));

        if processor != CPU_TYPE_ARM64 {
            continue;
        }

        let variant = match Variant::new(cpu_subtype) {
            Ok(variant) => variant,
            Err(reason) => {
                refusal.get_or_insert(reason);
                continue;
            }
        };
        let extent: (u64, u64) = if entry_size == 20 {
            (word(2).into(), word(3).into())
        } else {
            (long(2), long(4))
        };

        if variant == wanted {
            found = Some(extent);
            break;
        }

        found.get_or_insert(extent);
    }

    let Some((offset, size)) = found else {
        return Err(refusal.unwrap_or("the universal file has no part for arm64".into()));
    };

    part(bytes, offset, size).ok_or("the arm64 part reaches past the file".into())
}

/// The variant and the load commands of a file that can be mapped.
fn commands(bytes: &[u8]) -> Result<(Variant, Vec<LoadCommand>), String> {
    if little_word(bytes, 0) != Some(MH_MAGIC_64) || bytes.len() < SIZEOF_HEADER_64 {
        return Err("expected a 64-bit little-endian Mach-O file".into());
    }

    let header = |n: usize| little_word(bytes, 4 * n).expect("inside the header");
    let (processor, cpu_subtype, kind) = (header(1), header(2), header(3));
    let (count, size) = (header(4) as usize, header(5) as usize);

    if processor != CPU_TYPE_ARM64 {
        return Err("expected an arm64 Mach-O file".into());
    }

    let variant = Variant::new(cpu_subtype)?;

    if !matches!(kind, MH_EXECUTE | MH_DYLIB | MH_BUNDLE) {
        return Err("expected a linked Mach-O program, library or bundle".into());
    }

    let mut offset = SIZEOF_HEADER_64;
    let end = offset + size;

    if end > bytes.len() || count > size / SMALLEST_COMMAND {
        return Err("the Mach-O load commands are cut off".into());
    }

    let mut commands = Vec::with_capacity(count);

    for _ in 0..count {
        let command = LoadCommand::parse(&bytes[..end], &mut offset, Endian::Little)
            .map_err(|error| error.to_string())?;

        commands.push(command);
    }

    Ok((variant, commands))
}

/// Map a segment. Returns false if a program cannot use it, as with the page at
/// zero.
fn map(image: &mut Image, bytes: &[u8], segment: &SegmentCommand64) -> Result<bool, String> {
    let start = segment.vmaddr;

    if segment.vmsize == 0 || segment.initprot == 0 {
        return Ok(false);
    }

    let contents = part(bytes, segment.fileoff, segment.filesize)
        .filter(|_| segment.filesize <= segment.vmsize)
        .ok_or_else(|| format!("the Mach-O segment at {start:#x} reaches past its contents"))?;
    let stays_writable = segment.flags & SG_READ_ONLY == 0;
    let protection = Prot {
        write: segment.initprot & VM_PROT_WRITE != 0 && stays_writable,
        exec: segment.initprot & VM_PROT_EXECUTE != 0,
    };

    image
        .try_map_zero(start, segment.vmsize, protection)
        .map_err(|error| format!("bad Mach-O segment: {error}"))?;
    image.write(start, contents).expect("mapped above");

    Ok(true)
}

fn part(bytes: &[u8], offset: u64, size: u64) -> Option<&[u8]> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(usize::try_from(size).ok()?)?;

    bytes.get(start..end)
}

fn big_word(bytes: &[u8], at: usize) -> Option<u32> {
    let word = bytes.get(at..)?.first_chunk()?;

    Some(u32::from_be_bytes(*word))
}

fn little_word(bytes: &[u8], at: usize) -> Option<u32> {
    let word = bytes.get(at..)?.first_chunk()?;

    Some(u32::from_le_bytes(*word))
}

#[cfg(test)]
mod tests;
