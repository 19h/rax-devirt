//! Map a PE at its preferred base for isolated, self-contained regions.
//! No Windows loader, imports, relocations or TLS initialization are implied.

use crate::mem::{Image, Prot, X86Mode};
use goblin::pe::header::{
    COFF_MACHINE_X86, COFF_MACHINE_X86_64, Header, PE_MAGIC, SIZEOF_COFF_HEADER, SIZEOF_PE_MAGIC,
};
use goblin::pe::optional_header::{MAGIC_32, MAGIC_64};
use goblin::pe::section_table::{IMAGE_SCN_MEM_EXECUTE, IMAGE_SCN_MEM_WRITE, SectionTable};

/// Load the headers and non-overlapping sections of an x86 PE32 or PE32+ image.
/// Uninitialized virtual tails are zero. Refuse truncated contents or a
/// section that extends outside the declared image.
pub fn load_pe(bytes: &[u8]) -> Result<Image, String> {
    let header = Header::parse(bytes).map_err(|error| error.to_string())?;
    let coff = header.coff_header;
    let optional = header.optional_header.ok_or("missing PE optional header")?;

    if header.signature != PE_MAGIC {
        return Err("invalid PE signature".into());
    }

    let mode = match (coff.machine, optional.standard_fields.magic) {
        (COFF_MACHINE_X86, MAGIC_32) => X86Mode::I386,
        (COFF_MACHINE_X86_64, MAGIC_64) => X86Mode::Long,
        _ => return Err("expected i386 PE32 or x86-64 PE32+ with matching headers".into()),
    };

    let fields = optional.windows_fields;
    let base = fields.image_base;
    let headers = fields.size_of_headers as usize;
    let size = u64::from(fields.size_of_image);

    if mode == X86Mode::I386 && base + size > 1 << 32 {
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

    let mut image = Image::with_mode(mode);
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

    Ok(image)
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
