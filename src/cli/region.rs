//! Prepare a direct binary region or a live Linux snapshot without a temporary
//! manifest, snapshot file or second invocation.

use super::Error;
use super::args::{Direct, Run};
use super::catalog;
use super::changes::Changes;
use devirt::Fixture;
use devirt::capture::{self, Capture};
use devirt::devirtualize::Options;
use devirt::fixture::{FixtureError, Manifest, hex};
use devirt::micro::Reg;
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
        let fixture = match self.raw_base {
            Some(base) => Fixture::from_flat(manifest, path, &bytes, base)?,
            None => Fixture::from_bytes(manifest, path, &bytes)?,
        };

        Ok((fixture, startup))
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

        Ok(Manifest {
            name: file.to_string_lossy().into_owned(),
            about: String::new(),
            elf: file.into(),
            sha256: String::new(),
            start,
            stop,
            input,
            output,
            rflags: self.rflags.unwrap_or(2),
            registers: self.register.iter().cloned().collect(),
            map: self.map.clone(),
            patch: self.data.clone(),
        })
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

        manifest.rflags = capture.cpu.rflags();

        for index in 0..Reg::COUNT as u8 {
            let register = Reg(index);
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
