//! Map a PE at its preferred base for isolated, self-contained regions.
//! No Windows loader, imports, relocations or TLS initialization are implied.

use crate::mem::{Image, Isa, Prot};
use goblin::pe::data_directories::DataDirectory;
use goblin::pe::header::{
    COFF_MACHINE_ARM64, COFF_MACHINE_X86, COFF_MACHINE_X86_64, Header, PE_MAGIC,
    SIZEOF_COFF_HEADER, SIZEOF_PE_MAGIC,
};
use goblin::pe::optional_header::{MAGIC_32, MAGIC_64};
use goblin::pe::section_table::{IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_WRITE, SectionTable};

/// Where the 64-bit load configuration points to the description of an image
/// with code for two processors. The configuration starts with its own size.
const HYBRID_METADATA: u64 = 0xc8;

/// Load the headers and non-overlapping sections of an x86 PE32 or PE32+ image
/// or an ARM64 PE32+ image. Uninitialized virtual tails are zero. Refuse
/// truncated contents, a section that extends outside the declared image, and
/// ARM64EC and ARM64X, which mix two instruction sets.
pub fn load_pe(bytes: &[u8]) -> Result<Image, String> {
    let header = Header::parse(bytes).map_err(|error| error.to_string())?;
    let coff = header.coff_header;
    let optional = header.optional_header.ok_or("missing PE optional header")?;

    if header.signature != PE_MAGIC {
        return Err("invalid PE signature".into());
    }

    let isa = match (coff.machine, optional.standard_fields.magic) {
        (COFF_MACHINE_X86, MAGIC_32) => Isa::I386,
        (COFF_MACHINE_X86_64, MAGIC_64) => Isa::X86_64,
        (COFF_MACHINE_ARM64, MAGIC_64) => Isa::Aarch64,
        _ => {
            let expected = "i386 PE32, x86-64 PE32+ or ARM64 PE32+";

            return Err(format!("expected {expected} with matching headers"));
        }
    };

    let fields = optional.windows_fields;
    let base = fields.image_base;
    let headers = fields.size_of_headers as usize;
    let size = u64::from(fields.size_of_image);

    if isa == Isa::I386 && base + size > 1 << 32 {
        return Err("PE32 image exceeds i386 address space".into());
    }

    if headers > bytes.len() || headers as u64 > size || base.checked_add(size).is_none() {
        return Err("invalid PE header or image size".into());
    }

    let mut offset = header.dos_header.pe_pointer as usize
        + SIZEOF_PE_MAGIC
        + SIZEOF_COFF_HEADER
        + usize::from(coff.size_of_optional_header);
    let mut sections = coff
        .sections(bytes, &mut offset)
        .map_err(|error| error.to_string())?;

    if offset > headers {
        return Err("PE section table extends beyond the headers".into());
    }

    let mut image = Image::for_isa(isa);
    image.try_map_zero(base, headers as u64, Prot::READ)?;
    image
        .write(base, &bytes[..headers])
        .expect("mapped headers");

    sections.sort_unstable_by_key(|section| section.virtual_address);
    let mut previous_end = headers as u64;

    for section in sections {
        let start = u64::from(section.virtual_address);
        let length = match section.virtual_size {
            0 => u64::from(section.size_of_raw_data),
            virtual_size => u64::from(virtual_size),
        };

        if length == 0 {
            continue;
        }

        if start < previous_end || start + length > size {
            return Err(format!("invalid PE section extent at RVA {start:#x}"));
        }

        let address = base + start;
        let protection = Prot {
            write: section.characteristics & IMAGE_SCN_MEM_WRITE != 0,
            exec: section.characteristics & IMAGE_SCN_MEM_EXECUTE != 0,
        };
        let contents = contents(bytes, &section, length as usize)?;
        image.try_map_zero(address, length, protection)?;
        image.write(address, contents).expect("mapped section");
        previous_end = start + length;
    }

    let configuration = optional.data_directories.get_load_config_table();

    if isa != Isa::I386 && configuration.is_some_and(|table| is_hybrid(&image, base, table)) {
        return Err("ARM64EC and ARM64X images are not supported".into());
    }

    Ok(image)
}

/// Whether a mapped 64-bit image has code for ARM64 beside x86-64.
fn is_hybrid(image: &Image, base: u64, configuration: &DataDirectory) -> bool {
    let start = base + u64::from(configuration.virtual_address);
    let number = |at: u64, size: usize| {
        let bytes = image.read(at, size)?;

        Some(
            bytes
                .iter()
                .rev()
                .fold(0, |n, &byte| n << 8 | u64::from(byte)),
        )
    };
    let has_field = number(start, 4).is_some_and(|size| size >= HYBRID_METADATA + 8);

    has_field && number(start + HYBRID_METADATA, 8).is_some_and(|metadata| metadata != 0)
}

fn contents<'a>(
    bytes: &'a [u8],
    section: &SectionTable,
    virtual_size: usize,
) -> Result<&'a [u8], String> {
    let size = section.size_of_raw_data as usize;

    if size == 0 {
        return Ok(&[]);
    }

    let start = section.pointer_to_raw_data as usize;
    let data = bytes
        .get(start..)
        .and_then(|tail| tail.get(..size))
        .ok_or("PE section reaches past the file")?;

    Ok(&data[..size.min(virtual_size)])
}
