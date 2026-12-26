//! Prepare a direct binary region or a live Linux snapshot without a temporary
//! manifest, snapshot file or second invocation.

use super::Error;
use super::args::{Architecture, Direct, Run};
use super::catalog;
use super::changes::Changes;
use devirt::Fixture;
use devirt::capture::{self, Capture};
use devirt::devirtualize::Options;
use devirt::fixture::{FixtureError, Manifest, hex, processor};
use devirt::mem::Isa;
use devirt::micro::{Family, Reg};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::fs;
use std::io::{self, Read};
use std::path::Path;

pub(super) struct Prepared {
    pub fixture: Fixture,
    pub startup: Option<Value>,
    pub cases: Vec<Vec<u64>>,
    pub checks: Vec<Vec<u64>>,
}

pub(super) fn prepare(args: &Run, options: &Options) -> Result<Prepared, Error> {
    let inputs = &args.program.inputs;
    let direct = &args.region;
    let target = &inputs.manifest;

    let (manifest, path) = if direct.start.is_some() || direct.layout.is_some() {
        (direct.declaration(target)?, None)
    } else {
        let path = catalog::resolve(target)?;

        let declaration = Manifest::read(&path).map_err(manifest_error)?;

        (declaration, Some(path))
    };

    options.input_schema(&manifest)?;
    let hint = path.as_deref().or(direct.layout.as_deref());
    let seed = Changes::read(&manifest, &inputs.set, hint)?;
    let cases = Changes::cases(&manifest, &args.cases, hint, "--case")?;
    let checks = Changes::cases(&manifest, &args.checks, hint, "--check")?;

    let (mut fixture, startup) = match path {
        Some(path) => (Fixture::new(manifest, &path)?, None),
        None => direct.load(target, manifest)?,
    };
    seed.apply(&mut fixture)?;

    Ok(Prepared {
        cases: Changes::variations(&fixture, &cases)?,
        checks: Changes::variations(&fixture, &checks)?,
        fixture,
        startup,
    })
}

fn manifest_error(error: FixtureError) -> Error {
    if matches!(error, FixtureError::Invalid { .. }) {
        let hint = "For a binary, supply --start, --stop and --output or use --layout.";

        return format!("{error}. {hint}").into();
    }

    error.into()
}

impl Direct {
    fn load(&self, path: &Path, mut manifest: Manifest) -> Result<(Fixture, Option<Value>), Error> {
        let (bytes, startup) = if self.capture {
            let (bytes, startup) = self.snapshot(path, &mut manifest)?;

            (bytes, Some(startup))
        } else {
            (read(path)?, None)
        };

        manifest.sha256 = hex(&Sha256::digest(&bytes));

        if manifest.family().is_none() {
            // A file that no loader takes is refused below.
            set_default_flags(&mut manifest, processor(&bytes).unwrap_or_default());
        }

        let fixture = match self.raw_base {
            Some(base) => Fixture::from_flat_in(self.raw_isa(), manifest, path, &bytes, base)?,
            None => Fixture::from_bytes(manifest, path, &bytes)?,
        };

        Ok((fixture, startup))
    }

    /// The instruction set of code without a header.
    fn raw_isa(&self) -> Isa {
        match self.arch {
            None | Some(Architecture::X86_64) => Isa::X86_64,
            Some(Architecture::Aarch64) => Isa::Aarch64,
        }
    }

    fn declaration(&self, path: &Path) -> Result<Manifest, Error> {
        let (start, stop, input, output) = if let Some(layout) = &self.layout {
            let schema = Manifest::read(&catalog::resolve(layout)?)?;

            (schema.start, schema.stop, schema.input, schema.output)
        } else {
            let start = self.start.ok_or("missing --start")?;
            let stop = self.stop.ok_or("missing --stop")?;

            (start, stop, self.input.clone(), self.output.clone())
        };

        let file = path.file_name().ok_or("expected a program image")?;

        let mut manifest = Manifest {
            name: file.to_string_lossy().into_owned(),
            about: String::new(),
            elf: file.into(),
            sha256: String::new(),
            start,
            stop,
            input,
            output,
            rflags: self.rflags,
            nzcv: self.nzcv,
            registers: self.register.iter().cloned().collect(),
            map: self.map.clone(),
            patch: self.data.clone(),
        };

        // The header of any other image names the processor when it is read.
        if manifest.family().is_none() && self.raw_base.is_some() {
            set_default_flags(&mut manifest, self.raw_isa().family());
        }

        Ok(manifest)
    }

    fn snapshot(&self, path: &Path, manifest: &mut Manifest) -> Result<(Vec<u8>, Value), Error> {
        let stdin = match &self.stdin {
            Some(path) => read(path)?,
            None => Vec::new(),
        };
        let input_hash = hex(&Sha256::digest(&stdin));
        let limit = self.capture_limit.unwrap_or(10_000_000_000);
        let bytes = read(path)?;
        let capture = Capture::from_bytes(path, bytes, stdin, manifest.start, limit)?;

        match capture.cpu.family {
            Family::X86 => manifest.rflags = Some(capture.cpu.rflags()),
            Family::Aarch64 => manifest.nzcv = Some(capture.cpu.nzcv()),
        }

        for register in capture.cpu.family.registers() {
            let value = capture.cpu.reg(register);

            if register != Reg::SYSTEM_FLAGS && value != 0 {
                manifest.registers.insert(register.to_string(), value);
            }
        }

        let bytes = capture::to_elf(&capture.image, manifest.start);
        let startup = json!({
            "program": path.to_string_lossy(),
            "program_sha256": capture.program_sha256,
            "stdin_sha256": input_hash,
            "instructions": capture.instructions,
            "limit": limit,
        });

        Ok((bytes, startup))
    }
}

/// The flags of a region that starts with none of them set.
fn set_default_flags(manifest: &mut Manifest, family: Family) {
    match family {
        // Bit 1 is always set.
        Family::X86 => manifest.rflags = Some(2),
        Family::Aarch64 => manifest.nzcv = Some(0),
    }
}

fn read(path: &Path) -> Result<Vec<u8>, Error> {
    if path.as_os_str() == "-" {
        let mut bytes = Vec::new();
        io::stdin()
            .lock()
            .read_to_end(&mut bytes)
            .map_err(|error| format!("standard input: {error}"))?;

        return Ok(bytes);
    }

    let bytes = fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;

    Ok(bytes)
}
