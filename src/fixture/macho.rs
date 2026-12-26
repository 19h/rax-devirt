//! Map an arm64 Mach-O file at its preferred addresses for isolated regions.
//! No dyld, imports, slide or initializers are implied.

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
use goblin::mach::load_command::{
    CommandVariant, LinkeditDataCommand, LoadCommand, SegmentCommand64,
};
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

pub(super) fn is_macho(bytes: &[u8]) -> bool {
    matches!(
        big_word(bytes, 0),
        Some(MH_MAGIC | MH_CIGAM | MH_MAGIC_64 | MH_CIGAM_64 | FAT_MAGIC | FAT_MAGIC_64)
    )
}

/// Load the segments of an arm64 executable, library or bundle, or of the arm64
/// part of a universal file.
///
/// Pointers keep the values that the file has for its preferred address.
/// Refuse arm64e, which signs them, chained fixups, which encode them,
/// encrypted contents, object files and segments that overlap.
pub fn load_macho(bytes: &[u8]) -> Result<Image, String> {
    let bytes = arm64_part(bytes)?;
    let mut image = Image::for_isa(Isa::Aarch64);
    let mut mapped: Vec<Range<u64>> = Vec::new();

    for command in commands(bytes)? {
        match command.command {
            CommandVariant::Segment64(segment) => {
                let Some(extent) = map(&mut image, bytes, &segment)? else {
                    continue;
                };
                let overlaps =
                    |other: &Range<u64>| extent.start < other.end && other.start < extent.end;

                if mapped.iter().any(overlaps) {
                    let start = extent.start;

                    return Err(format!("the Mach-O segment at {start:#x} overlaps another"));
                }

                mapped.push(extent);
            }
            CommandVariant::EncryptionInfo64(info) if info.cryptid != 0 => {
                return Err("the Mach-O file is encrypted".into());
            }
            CommandVariant::DyldChainedFixups(table) if has_fixups(bytes, &table)? => {
                let hint = "Link it with -no_fixup_chains.";

                return Err(format!(
                    "the Mach-O file has chained fixups, so its pointers are encoded. {hint}"
                ));
            }
            _ => {}
        }
    }

    if mapped.is_empty() {
        return Err("the Mach-O file has no segments".into());
    }

    Ok(image)
}

/// The file itself, or the part of a universal file for arm64.
fn arm64_part(bytes: &[u8]) -> Result<&[u8], String> {
    let entry_size = match big_word(bytes, 0) {
        Some(FAT_MAGIC) => 20,
        Some(FAT_MAGIC_64) => 32,
        _ => return Ok(bytes),
    };
    let count = big_word(bytes, 4).ok_or("the universal file is cut off")? as usize;
    let entries = bytes[8..].chunks_exact(entry_size).take(count);
    let mut refusal = None;

    for entry in entries {
        let word = |n: usize| big_word(entry, 4 * n).expect("inside the entry");
        let long = |n: usize| u64::from(word(n)) << 32 | u64::from(word(n + 1));
        let (processor, variant) = (word(0), word(1));

        if processor != CPU_TYPE_ARM64 {
            continue;
        }

        if let Err(reason) = check_variant(variant) {
            refusal.get_or_insert(reason);
            continue;
        }

        let (offset, size) = if entry_size == 20 {
            (word(2).into(), word(3).into())
        } else {
            (long(2), long(4))
        };

        return part(bytes, offset, size).ok_or("the arm64 part reaches past the file".into());
    }

    Err(refusal.unwrap_or("the universal file has no part for arm64".into()))
}

/// Refuse the variants of arm64 that sign pointers and those that are not
/// known.
fn check_variant(variant: u32) -> Result<(), String> {
    match variant & !CPU_SUBTYPE_MASK {
        CPU_SUBTYPE_ARM64_ALL | CPU_SUBTYPE_ARM64_V8 | CPU_SUBTYPE_ARM64_X1 => Ok(()),
        CPU_SUBTYPE_ARM64_E | CPU_SUBTYPE_ARM64_E_X1 => {
            Err("arm64e is not supported, its pointers are signed".into())
        }
        other => Err(format!("variant {other} of arm64 is not known")),
    }
}

/// The load commands of a file that can be mapped.
fn commands(bytes: &[u8]) -> Result<Vec<LoadCommand>, String> {
    if little_word(bytes, 0) != Some(MH_MAGIC_64) || bytes.len() < SIZEOF_HEADER_64 {
        return Err("expected a 64-bit little-endian Mach-O file".into());
    }

    let header = |n: usize| little_word(bytes, 4 * n).expect("inside the header");
    let (processor, variant, kind) = (header(1), header(2), header(3));
    let (count, size) = (header(4) as usize, header(5) as usize);

    if processor != CPU_TYPE_ARM64 {
        return Err("expected an arm64 Mach-O file".into());
    }

    check_variant(variant)?;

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

    Ok(commands)
}

/// Map a segment. Returns the addresses it takes, or nothing if a program
/// cannot use it, as with the page at zero.
fn map(
    image: &mut Image,
    bytes: &[u8],
    segment: &SegmentCommand64,
) -> Result<Option<Range<u64>>, String> {
    let start = segment.vmaddr;

    if segment.vmsize == 0 || segment.initprot == 0 {
        return Ok(None);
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

    Ok(Some(start..start + segment.vmsize))
}

/// Whether any page has a chain of encoded pointers. A file without pointers
/// can have the table too, with no segment in it.
fn has_fixups(bytes: &[u8], command: &LinkeditDataCommand) -> Result<bool, String> {
    let cut_off = "the Mach-O table of chained fixups is cut off";
    let table = part(bytes, command.dataoff.into(), command.datasize.into()).ok_or(cut_off)?;

    // The second word of the header is where the segments are described: a
    // count, and for each segment an offset that is 0 if it has no fixups.
    let segments = little_word(table, 4).ok_or(cut_off)? as usize;
    let count = little_word(table, segments).ok_or(cut_off)? as usize;
    let offsets = table[segments + 4..].get(..4 * count).ok_or(cut_off)?;

    Ok(offsets.iter().any(|&byte| byte != 0))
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
