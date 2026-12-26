//! Mach-O files that are put together here, so that each can have one thing
//! that is wrong with it.

use super::*;
use crate::fixture::processor;
use crate::mem::PAGE;
use crate::micro::Family;

const BASE: u64 = 0x1_0000_0000;

/// Where the contents of the segments start in the file.
const CONTENTS: usize = 0x1000;

const READ: u32 = 1;
const READ_WRITE: u32 = 3;
const READ_EXECUTE: u32 = 5;

/// Universal files keep their numbers with the highest byte first.
fn big(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_be_bytes()).collect()
}

fn little(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Where a segment is in memory and in the file, each with a start and a size.
#[derive(Clone, Copy)]
struct Segment {
    memory: [u64; 2],
    file: [u64; 2],
    protection: u32,
    flags: u32,
}

impl Segment {
    fn command(&self) -> Vec<u8> {
        const LC_SEGMENT_64: u32 = 0x19;
        const SIZE: u32 = 72;
        let numbers = [self.memory, self.file].concat();
        let mut command = little(&[LC_SEGMENT_64, SIZE]);
        command.extend([0; 16]);
        command.extend(numbers.iter().flat_map(|number| number.to_le_bytes()));
        command.extend(little(&[self.protection, self.protection, 0, self.flags]));
        assert_eq!(command.len(), SIZE as usize);

        command
    }
}

/// One page of code that is all in the file.
const CODE: Segment = Segment {
    memory: [BASE, PAGE as u64],
    file: [CONTENTS as u64, PAGE as u64],
    protection: READ_EXECUTE,
    flags: 0,
};

/// The description of the encoded pointers in part of the file.
fn chained_fixups(start: usize, size: u32) -> Vec<u8> {
    const LC_DYLD_CHAINED_FIXUPS: u32 = 0x8000_0034;

    little(&[LC_DYLD_CHAINED_FIXUPS, 16, start as u32, size])
}

fn encryption(kind: u32) -> Vec<u8> {
    const LC_ENCRYPTION_INFO_64: u32 = 0x2c;

    little(&[LC_ENCRYPTION_INFO_64, 24, CONTENTS as u32, 16, kind, 0])
}

/// A program with these load commands and two pages of contents, in which each
/// byte is the lower half of its offset.
fn file(commands: &[Vec<u8>]) -> Vec<u8> {
    let count = commands.len() as u32;
    let commands = commands.concat();
    let size = commands.len() as u32;
    let mut file = little(&[
        MH_MAGIC_64,
        CPU_TYPE_ARM64,
        0,
        MH_EXECUTE,
        count,
        size,
        0,
        0,
    ]);
    file.extend(commands);
    file.resize(CONTENTS, 0);
    file.extend((0..2 * PAGE).map(|offset| offset as u8));

    file
}

/// Change a word of the header.
fn with_header(mut file: Vec<u8>, word: usize, value: u32) -> Vec<u8> {
    file[4 * word..][..4].copy_from_slice(&value.to_le_bytes());

    file
}

/// A universal file of parts for processors. Each has a type and a variant.
fn universal(is_large: bool, parts: &[([u32; 2], &[u8])]) -> Vec<u8> {
    let magic = if is_large { FAT_MAGIC_64 } else { FAT_MAGIC };
    let mut header = big(&[magic, parts.len() as u32]);
    let mut contents = Vec::new();

    for ([processor, variant], part) in parts {
        let offset = (PAGE + contents.len()) as u32;
        let size = part.len() as u32;
        let alignment = 12;
        header.extend(big(&[*processor, *variant]));

        if is_large {
            header.extend(big(&[0, offset, 0, size, alignment, 0]));
        } else {
            header.extend(big(&[offset, size, alignment]));
        }

        contents.extend_from_slice(part);
        contents.resize(contents.len().next_multiple_of(PAGE), 0);
    }

    header.resize(PAGE, 0);
    header.extend(contents);

    header
}

fn refused(file: &[u8], reason: &str) {
    let Err(error) = load_macho(file) else {
        panic!("not refused: {reason}");
    };

    assert!(error.contains(reason), "{error}, and not {reason}");
}

#[test]
fn segments_are_mapped_with_their_protection() {
    let nothing_at_zero = Segment {
        memory: [0, BASE],
        file: [0, 0],
        protection: 0,
        flags: 0,
    };
    let second = BASE + PAGE as u64;
    let data = Segment {
        memory: [second, 2 * PAGE as u64],
        file: [(CONTENTS + PAGE) as u64, 16],
        protection: READ_WRITE,
        flags: 0,
    };
    let constants = Segment {
        memory: [second + 2 * PAGE as u64, PAGE as u64],
        flags: SG_READ_ONLY,
        ..data
    };
    let symbols = Segment {
        memory: [second + 3 * PAGE as u64, PAGE as u64],
        protection: READ,
        ..data
    };
    let segments = [nothing_at_zero, CODE, data, constants, symbols];
    let file = file(&segments.map(|segment| segment.command()));

    let image = load_macho(&file).unwrap();

    assert!(is_macho(&file));
    assert_eq!(processor(&file), Some(Family::Aarch64));
    assert_eq!(image.isa(), Isa::Aarch64);
    assert_eq!(image.pages().len(), 1 + 2 + 1 + 1);
    assert_eq!(image.prot(0), None);
    let protections = [
        (BASE, Prot::CODE),
        (second, Prot::DATA),
        (constants.memory[0], Prot::READ),
        (symbols.memory[0], Prot::READ),
    ];
    for (address, protection) in protections {
        assert_eq!(image.prot(address), Some(protection), "{address:#x}");
    }
    assert_eq!(image.read(BASE + 7, 2), Some(vec![7, 8]));
    // What the file does not have is zero.
    assert_eq!(image.read(second + 14, 4), Some(vec![14, 15, 0, 0]));
    assert_eq!(image.read(second + PAGE as u64, 2), Some(vec![0, 0]));
}

#[test]
fn a_universal_file_has_a_part_for_arm64() {
    const X86_64: [u32; 2] = [0x100_0007, 3];
    const ARM64: [u32; 2] = [CPU_TYPE_ARM64, 0];
    const ARM64E: [u32; 2] = [CPU_TYPE_ARM64, 0x8000_0000 | CPU_SUBTYPE_ARM64_E];
    let good = file(&[CODE.command()]);
    let other = [0x90; 64];

    for is_large in [false, true] {
        let all = universal(
            is_large,
            &[(X86_64, &other), (ARM64E, &other), (ARM64, &good)],
        );

        let image = load_macho(&all).unwrap();

        assert!(is_macho(&all));
        assert!(image.pages() == load_macho(&good).unwrap().pages());

        let signed = universal(is_large, &[(X86_64, &other), (ARM64E, &good)]);
        refused(&signed, "arm64e");
        let unknown = universal(is_large, &[([CPU_TYPE_ARM64, 20], &good)]);
        refused(&unknown, "variant 20");
        let none = universal(is_large, &[(X86_64, &other)]);
        refused(&none, "no part for arm64");
        refused(&all[..all.len() - PAGE], "reaches past the file");
        refused(&all[..6], "cut off");
    }
}

#[test]
fn a_file_of_another_kind_is_refused() {
    const MH_OBJECT: u32 = 1;
    const X86_64: u32 = 0x100_0007;
    let good = file(&[CODE.command()]);

    for kind in [MH_EXECUTE, MH_DYLIB, MH_BUNDLE] {
        load_macho(&with_header(good.clone(), 3, kind)).unwrap();
    }
    refused(&with_header(good.clone(), 3, MH_OBJECT), "linked");
    refused(&with_header(good.clone(), 1, X86_64), "arm64 Mach-O");

    for variant in [0, 1, CPU_SUBTYPE_ARM64_X1] {
        load_macho(&with_header(good.clone(), 2, variant)).unwrap();
    }
    for variant in [CPU_SUBTYPE_ARM64_E, CPU_SUBTYPE_ARM64_E_X1] {
        refused(&with_header(good.clone(), 2, variant), "arm64e");
        let with_version = 0x8000_0000 | variant;
        refused(&with_header(good.clone(), 2, with_version), "arm64e");
    }
    refused(&with_header(good.clone(), 2, 4), "variant 4");

    for magic in [MH_MAGIC, MH_CIGAM, MH_CIGAM_64] {
        let other = with_header(good.clone(), 0, magic);
        assert!(is_macho(&other));
        refused(&other, "64-bit little-endian");
    }
}

#[test]
fn encrypted_contents_are_refused() {
    let with_kind = |kind| file(&[CODE.command(), encryption(kind)]);

    load_macho(&with_kind(0)).unwrap();
    refused(&with_kind(1), "encrypted");
}

/// The linker writes the table for each program, and it can be empty.
#[test]
fn encoded_pointers_are_refused() {
    // The header of the table, which says that the segments follow it, then
    // their number and for each the offset of its description.
    let table = |offsets: [u32; 2]| {
        let mut words = vec![0, 28, 0, 0, 0, 0, 0, 2];
        words.extend(offsets);

        little(&words)
    };
    let size = table([0, 0]).len() as u32;
    let with_table = |offsets, start: usize, size| {
        let mut file = file(&[CODE.command(), chained_fixups(start, size)]);
        let table = table(offsets);
        file[CONTENTS..][..table.len()].copy_from_slice(&table);

        file
    };

    load_macho(&with_table([0, 0], CONTENTS, size)).unwrap();
    refused(&with_table([0, 12], CONTENTS, size), "-no_fixup_chains");

    let end = CONTENTS + 2 * PAGE;
    for (start, size) in [(end, size), (CONTENTS, size - 1), (CONTENTS, 6)] {
        refused(&with_table([0, 0], start, size), "is cut off");
    }
}

#[test]
fn malformed_segments_are_refused() {
    let page = PAGE as u64;
    let end = CONTENTS as u64 + 2 * page;
    let [start, size] = CODE.memory;
    let changed = |memory, file_start| {
        let segment = Segment {
            memory,
            file: [file_start, page],
            ..CODE
        };

        file(&[segment.command()])
    };

    load_macho(&changed([start, size], end - page)).unwrap();
    refused(&changed([start, size], end - page + 1), "past its contents");
    refused(&changed([start, size], u64::MAX), "past its contents");
    refused(&changed([start, size - 1], end - page), "past its contents");
    refused(&changed([u64::MAX - 7, size], 0), "bad Mach-O segment");
    refused(&changed([start, 1 << 40], 0), "bad Mach-O segment");

    let unusable = Segment {
        protection: 0,
        ..CODE
    };
    refused(&file(&[unusable.command()]), "no segments");

    let beside = Segment {
        memory: [BASE + page, page],
        ..CODE
    };
    let across = Segment {
        memory: [BASE + page - 1, page],
        ..CODE
    };
    load_macho(&file(&[CODE.command(), beside.command()])).unwrap();
    refused(&file(&[CODE.command(), across.command()]), "overlaps");
    refused(&file(&[across.command(), CODE.command()]), "overlaps");
}

#[test]
fn malformed_load_commands_are_refused() {
    let good = file(&[CODE.command()]);

    refused(&good[..MH_EXECUTE as usize + 20], "64-bit little-endian");
    refused(&good[..64], "cut off");
    refused(&with_header(good.clone(), 4, 10), "cut off");
    refused(&with_header(good.clone(), 5, u32::MAX), "cut off");
    refused(&file(&[]), "no segments");

    // The command says that it is longer than all of them.
    let mut long = CODE.command();
    long[4..8].copy_from_slice(&0x100u32.to_le_bytes());
    assert!(load_macho(&file(&[long])).is_err());
}
