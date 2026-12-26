//! Every way to encode a pointer, and tables that no linker writes.

use super::super::fixups::IMPORTS;
use super::*;

/// The distance of the pointers from the header.
const DISTANCE: u64 = 0x4000;

/// The first segment has the header, as a linker does it.
const HEADER: Segment = Segment {
    memory: [BASE, PAGE as u64],
    file: [0, PAGE as u64],
    protection: READ_EXECUTE,
    flags: 0,
};

/// Two pages for pointers.
const POINTERS: Segment = Segment {
    memory: [BASE + DISTANCE, 2 * PAGE as u64],
    file: [CONTENTS as u64, 2 * PAGE as u64],
    protection: READ_WRITE,
    flags: 0,
};

const NONE: u16 = 0xffff;

/// The offset of the second import's name.
const SECOND_NAME: u32 = 8;
const NAMES: &[u8] = b"_first\0\0_second\0";

/// What a table says. Each test changes something about it.
#[derive(Clone)]
struct Table {
    format: u16,
    /// Distance of the described segment from the header.
    distance: u64,
    /// Where the chain of each page starts.
    starts: Vec<u16>,
    import_format: u32,
    /// The imports as they are in the file.
    imports: Vec<u8>,
    import_count: u32,
    name_format: u32,
}

impl Table {
    /// One chain at the start of the segment, and two imports.
    fn new(format: u16) -> Table {
        Table {
            format,
            distance: DISTANCE,
            starts: vec![0, NONE],
            import_format: 1,
            imports: little(&[1, SECOND_NAME << 9 | 2]),
            import_count: 2,
            name_format: 0,
        }
    }

    fn bytes(&self) -> Vec<u8> {
        const HEADER_SIZE: u32 = 28;
        const LIST_SIZE: u32 = 12;

        let mut segment = Vec::new();
        segment.extend((22 + 2 * self.starts.len() as u32).to_le_bytes());
        segment.extend((PAGE as u16).to_le_bytes());
        segment.extend(self.format.to_le_bytes());
        segment.extend(self.distance.to_le_bytes());
        segment.extend(0u32.to_le_bytes());
        segment.extend((self.starts.len() as u16).to_le_bytes());
        segment.extend(self.starts.iter().flat_map(|start| start.to_le_bytes()));

        let imports = HEADER_SIZE + LIST_SIZE + segment.len() as u32;
        let names = imports + self.imports.len() as u32;
        let mut table = little(&[
            0,
            HEADER_SIZE,
            imports,
            names,
            self.import_count,
            self.import_format,
            self.name_format,
        ]);
        // Two segments, of which only the second has pointers.
        table.extend(little(&[2, 0, LIST_SIZE]));
        table.extend(segment);
        table.extend(&self.imports);
        table.extend(NAMES);

        table
    }

    /// A file for arm64e with this table and these words in its data.
    fn file(&self, words: &[u64]) -> Vec<u8> {
        self.file_of(&[HEADER, POINTERS], words)
    }

    fn file_of(&self, segments: &[Segment], words: &[u64]) -> Vec<u8> {
        let table = self.bytes();
        let place = CONTENTS + 2 * PAGE;
        let mut commands = vec![chained_fixups(place, table.len() as u32)];
        commands.extend(segments.iter().map(Segment::command));
        let mut file = with_header(file(&commands), 2, CPU_SUBTYPE_ARM64_E);
        file.extend(table);

        for (word, at) in words.iter().zip((CONTENTS..).step_by(8)) {
            file[at..][..8].copy_from_slice(&word.to_le_bytes());
        }

        file
    }
}

/// A word with these numbers at these bits.
fn fields(all: &[(u64, u32)]) -> u64 {
    all.iter().map(|&(number, low)| number << low).sum()
}

const IS_SIGNED: (u64, u32) = (1, 63);
const IS_ARM64E_IMPORT: (u64, u32) = (1, 62);
const IS_ARM64_IMPORT: (u64, u32) = (1, 63);

fn environment_of_arm64e() -> Environment {
    Environment::apple(Signing::Arm64e)
}

/// Plain pointers and imports in each format. The first two of a file are a
/// chain, and the third is none of it.
#[test]
fn plain_pointers_get_their_targets() {
    let target = BASE + 0x123;
    let second_import = IMPORTS + PAGE as u64;
    let next_arm64e = (1, 51);
    let next_arm64 = (2, 51);
    let addend = 3 << 32;
    let negative_addend = 0x7_fffd << 32;
    let tag = 0x5a << 56;

    for (format, words, expected) in [
        (
            1,
            [
                fields(&[(target, 0), (0x5a, 43), next_arm64e]),
                fields(&[(1, 0), (addend, 0), IS_ARM64E_IMPORT]),
            ],
            [tag | target, second_import + 3],
        ),
        (
            9,
            [
                fields(&[(0x123, 0), (0x5a, 43), next_arm64e]),
                fields(&[(1, 0), (negative_addend, 0), IS_ARM64E_IMPORT]),
            ],
            [tag | target, second_import - 3],
        ),
        (
            12,
            [
                fields(&[(0x123, 0), next_arm64e]),
                fields(&[(1, 0), (addend, 0), IS_ARM64E_IMPORT]),
            ],
            [target, second_import + 3],
        ),
        (
            2,
            [
                fields(&[(target, 0), (0x5a, 36), next_arm64]),
                fields(&[(1, 0), (3, 24), IS_ARM64_IMPORT]),
            ],
            [tag | target, second_import + 3],
        ),
        (
            6,
            [
                fields(&[(0x123, 0), next_arm64]),
                fields(&[(1, 0), IS_ARM64_IMPORT]),
            ],
            [target, second_import],
        ),
    ] {
        let untouched = 0x1234_5678_9abc_def0;
        let words = [words[0], words[1], untouched];
        let expected = [expected[0], expected[1], untouched];

        let image = load_macho(&Table::new(format).file(&words)).unwrap();

        for (n, expected) in expected.into_iter().enumerate() {
            let place = POINTERS.memory[0] + 8 * n as u64;
            let value = image.read(place, 8).unwrap();
            assert_eq!(value, expected.to_le_bytes(), "format {format}, {n}");
        }
        assert_eq!(image.import(IMPORTS), Some("_first"));
        assert_eq!(image.import(second_import + 3), Some("_second"));
        assert_eq!(image.import(second_import + PAGE as u64), None);
        assert!(!image.is_mapped(second_import));
    }
}

/// The second word has the number from the file in its upper part, or is just
/// this number.
#[test]
fn signed_pointers_get_signatures() {
    let place = POINTERS.memory[0];
    let number = 0xd9b2;
    let by_place = number << 48 | place;
    let keys = [KeyName::Ia, KeyName::Ib, KeyName::Da, KeyName::Db];
    let environment = environment_of_arm64e();

    for format in [1, 9, 12] {
        for (n, key) in keys.into_iter().enumerate() {
            let common = [(number, 32), (n as u64, 49), IS_SIGNED];
            let to_itself = fields(&common) | 0x123;
            let to_import = fields(&common) | fields(&[(1, 0), IS_ARM64E_IMPORT]);
            let has_place = 1 << 48;

            for (word, address, modifier) in [
                (to_itself, BASE + 0x123, number),
                (to_itself | has_place, BASE + 0x123, by_place),
                (to_import, IMPORTS + PAGE as u64, number),
                (to_import | has_place, IMPORTS + PAGE as u64, by_place),
            ] {
                let file = Table::new(format).file(&[word]);
                let read = |image: Image| image.read(place, 8).unwrap();
                let signed = environment.signed(key, address, modifier);
                assert_ne!(signed, address);

                let image = load_macho(&file).unwrap();
                assert_eq!(read(image), signed.to_le_bytes(), "{format} {key}");

                let plain = Environment::apple(Signing::Off);
                let image = load_macho_for(&file, &plain).unwrap();
                assert_eq!(read(image), address.to_le_bytes(), "{format} {key}");
            }
        }
    }
}

#[test]
fn imports_have_three_formats() {
    let index = fields(&[(1, 0), IS_ARM64_IMPORT]);
    let expected = |addend: u64| (IMPORTS + PAGE as u64).wrapping_add(addend).to_le_bytes();
    let with_addend = Table {
        import_format: 2,
        imports: little(&[1, 0, SECOND_NAME << 9 | 2, -5i32 as u32]),
        ..Table::new(6)
    };
    let with_long_addend = Table {
        import_format: 3,
        imports: little(&[1, 0, 0, 0, 2, SECOND_NAME, 7, 1]),
        ..Table::new(6)
    };

    for (table, addend) in [
        (with_addend.clone(), -5i64 as u64),
        (with_long_addend, 1 << 32 | 7),
    ] {
        let image = load_macho(&table.file(&[index])).unwrap();

        assert_eq!(
            image.read(POINTERS.memory[0], 8).unwrap(),
            expected(addend),
            "format {}",
            table.import_format
        );
        assert_eq!(image.import(IMPORTS + PAGE as u64), Some("_second"));
    }

    let refuse = |change: fn(&mut Table), reason: &str| {
        let mut table = with_addend.clone();
        change(&mut table);
        refused(&table.file(&[index]), reason);
    };
    refuse(|table| table.import_format = 4, "format 4");
    refuse(|table| table.name_format = 1, "compressed");
    refuse(|table| table.import_count = 1, "for no import");
    refuse(|table| table.import_count = 0, "for no import");
    refuse(|table| table.import_count = u32::MAX, "cut off");
    refuse(|table| table.imports[9] = 0xff, "cut off");
}

/// A chain for each page, some of them without any.
#[test]
fn every_page_has_its_own_chain() {
    let second_page = 0x10;
    let table = Table {
        starts: vec![NONE, second_page],
        ..Table::new(6)
    };
    let mut words = vec![0; 2 * PAGE / 8];
    let at = (PAGE + usize::from(second_page)) / 8;
    words[0] = 0x1111;
    words[at] = 0x123;

    let image = load_macho(&table.file(&words)).unwrap();

    let place = POINTERS.memory[0];
    let in_second_page = place + 8 * at as u64;
    assert_eq!(image.read(place, 2), Some(vec![0x11, 0x11]));
    let value = image.read(in_second_page, 8).unwrap();
    assert_eq!(value, (BASE + 0x123).to_le_bytes());
}

#[test]
fn malformed_chains_are_refused() {
    let refuse = |change: fn(&mut Table), words: &[u64], reason: &str| {
        let mut table = Table::new(6);
        change(&mut table);
        refused(&table.file(words), reason);
    };

    for (format, owner) in [
        (3, "32-bit"),
        (4, "32-bit"),
        (5, "32-bit"),
        (7, "a kernel"),
        (8, "a kernel"),
        (11, "a kernel"),
        (10, "firmware"),
        (14, "firmware"),
        (13, "shared cache"),
        (15, "shared cache"),
        (16, "shared cache"),
        (17, "not known"),
    ] {
        refused(&Table::new(format).file(&[0]), owner);
    }

    refuse(|table| table.distance = 0, &[0], "another address");
    refuse(|table| table.starts[0] = 0x8000, &[0], "several chains");
    refuse(|table| table.starts[0] = 0x1000, &[0], "leaves its page");
    refuse(|table| table.starts.push(0), &[0], "leaves its page");
    // The next pointer is in the second page.
    refuse(|_| {}, &[0x400 << 51], "leaves its page");
    // Half of this one is behind the segment.
    refuse(|table| table.starts[1] = 0xffc, &[0], "leaves its page");

    let beside_the_header = Segment {
        file: [8, PAGE as u64 - 8],
        ..HEADER
    };
    let table = Table::new(6);
    let without_header = table.file_of(&[beside_the_header, POINTERS], &[0]);
    refused(&without_header, "does not map its header");
    refused(&table.file_of(&[HEADER], &[0]), "for other segments");

    let far_away = Segment {
        memory: [IMPORTS, 2 * PAGE as u64],
        ..POINTERS
    };
    let in_the_way = table.file_of(&[HEADER, POINTERS, far_away], &[0]);
    refused(&in_the_way, "beyond");
}

/// The linker writes the table for each program, and it can be empty.
#[test]
fn a_table_that_is_cut_off_is_refused() {
    let whole = Table::new(6).bytes();
    // The header of the table, the number of the segments and an entry for
    // each, which is 0 without pointers.
    let empty = little(&[0, 28, 0, 0, 0, 0, 0, 2, 0, 0]);
    let with_table = |table: &[u8], start: usize, size: usize| {
        let mut file = file(&[
            HEADER.command(),
            POINTERS.command(),
            chained_fixups(start, size as u32),
        ]);
        // The first pointer is to the header, and there is no other.
        file[CONTENTS..][..8].fill(0);
        file.extend(table);

        file
    };
    let end = CONTENTS + 2 * PAGE;

    load_macho(&with_table(&empty, end, empty.len())).unwrap();
    load_macho(&with_table(&whole, end, whole.len())).unwrap();

    refused(&with_table(&empty, end + 1, empty.len()), "is cut off");

    for table in [&empty, &whole] {
        for size in 0..table.len() {
            refused(&with_table(table, end, size), "is cut off");
        }
    }
}
