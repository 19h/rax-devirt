//! Fixture discovery and input preparation shared by all fixture commands.

use super::Error;
use super::args::Inputs;
use super::changes::Changes;
use devirt::capture::Access;
use devirt::decimal;
use devirt::environment::Environment;
use devirt::fixture::{Fixture, Manifest, Place, Word};
use devirt::micro::Family;
use serde_json::{Map, Value, json};
use std::fs;
use std::path::{Component, Path, PathBuf};

fn directory() -> PathBuf {
    std::env::var_os("DEVIRT_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("fixtures"))
}

/// An explicit path always wins. Only a bare, extensionless name is a
/// candidate for lookup. Never hide a bad file behind another manifest.
pub(super) fn resolve(path: &Path) -> Result<PathBuf, Error> {
    let mut parts = path.components();
    let bare = matches!(parts.next(), Some(Component::Normal(_))) && parts.next().is_none();
    if !bare || path.extension().is_some() || path.try_exists()? {
        return Ok(path.into());
    }
    let file = directory().join(path).with_extension("toml");
    if !file.try_exists()? {
        return Err(format!(
            "no fixture {:?} at {}. Run `devirt list` or pass a TOML path.",
            path,
            file.display()
        )
        .into());
    }
    Ok(file)
}

pub(super) fn list(dir: Option<&Path>) -> Result<Value, Error> {
    let root = dir.map(Path::to_owned).unwrap_or_else(directory);
    let entries = fs::read_dir(&root).map_err(|e| format!("{}: {e}", root.display()))?;
    let mut paths = Vec::new();
    for entry in entries {
        let path = entry?.path();
        if path.extension().is_some_and(|ext| ext == "toml") && !path.is_dir() {
            paths.push(path);
        }
    }
    paths.sort();
    let mut rows = Vec::new();
    let mut invalid = 0;
    for path in paths {
        let mut row = json!({
            "manifest": path.to_string_lossy(),
            "id": path.file_stem().unwrap_or_default().to_string_lossy(),
        });
        match Fixture::load(&path) {
            Ok(fixture) => {
                let names =
                    |places: &[Place]| places.iter().map(|p| p.name.clone()).collect::<Vec<_>>();
                row["name"] = json!(fixture.manifest.name);
                row["inputs"] = json!(names(&fixture.manifest.input));
                row["outputs"] = json!(names(&fixture.manifest.output));
            }
            Err(e) => {
                invalid += 1;
                row["error"] = json!(e.to_string());
            }
        }
        rows.push(row);
    }
    Ok(json!({"directory": root.to_string_lossy(), "fixtures": rows, "invalid": invalid}))
}

impl Inputs {
    fn prepare(&self, path: &Path) -> Result<Fixture, Error> {
        let mut fixture = Fixture::load(path)?;
        let changes = Changes::read(&fixture.manifest, &self.set, Some(path))?;
        changes.apply(&mut fixture)?;

        Ok(fixture)
    }

    pub(super) fn load(&self) -> Result<Fixture, Error> {
        self.prepare(&resolve(&self.manifest)?)
    }

    pub(super) fn inspect(&self) -> Result<Value, Error> {
        let path = resolve(&self.manifest)?;
        let fixture = self.prepare(&path)?;
        let m = &fixture.manifest;
        let mut values = fixture.values().into_iter();
        let inputs: Vec<_> = m.input.iter().map(|p| describe(p, &mut values)).collect();
        let outputs: Vec<_> = m
            .output
            .iter()
            .map(|p| describe(p, &mut std::iter::empty()))
            .collect();
        let elf = path.parent().unwrap_or(Path::new(".")).join(&m.elf);
        let mut report = json!({
            "fixture": m.name, "about": m.about.trim(), "manifest": path.to_string_lossy(),
            "elf": elf.to_string_lossy(), "sha256": m.sha256,
            "start": format!("{:#x}", m.start), "stop": format!("{:#x}", m.stop),
            "inputs": inputs, "outputs": outputs,
            "patches": patches(m),
            "maps": maps(m),
        });
        name_architecture(&mut report, fixture.cpu.family);
        describe_environment(&mut report, fixture.image.environment());

        Ok(report)
    }
}

/// Say which processor a report is about, unless it is x86.
fn name_architecture(report: &mut Value, family: Family) {
    if family != Family::X86 {
        report["architecture"] = json!(family);
    }
}

/// Add the flags of a state, and its processor unless that is x86.
pub(super) fn describe_flags(report: &mut Value, family: Family, flags: u64) {
    let name = match family {
        Family::X86 => "rflags",
        Family::Aarch64 => "nzcv",
    };

    name_architecture(report, family);
    report[name] = json!(format!("{flags:#x}"));
}

/// Add the rules that a program runs by, in the form that a manifest takes them.
/// The default ones are left out. A program for x86 never has others.
pub(super) fn describe_environment(report: &mut Value, environment: &Environment) {
    if *environment != Environment::default() {
        report["environment"] = json!(environment);
    }
}

/// Say what a captured program could reach, unless it was in a sandbox.
pub(super) fn describe_access(report: &mut Value, access: Access) {
    match access {
        Access::Closed => {}
        Access::Host => report["access"] = "host".into(),
    }
}

pub(super) fn patches(manifest: &Manifest) -> Vec<Value> {
    manifest
        .patch
        .iter()
        .map(|patch| {
            json!({
                "at": format!("{:#x}", patch.at),
                "bytes": patch.bytes,
                "why": patch.why,
            })
        })
        .collect()
}

pub(super) fn maps(manifest: &Manifest) -> Vec<Value> {
    manifest
        .map
        .iter()
        .map(|region| {
            json!({
                "start": format!("{:#x}", region.start),
                "bytes": region.len,
                "why": region.why,
            })
        })
        .collect()
}

/// Add the format of a word that holds a floating-point number.
pub(super) fn describe_format(report: &mut Value, word: &Word) {
    if let Some(format) = word.format {
        report["format"] = decimal::format_name(format).into();
    }
}

/// Add the formats of the outputs that are floating-point numbers, by name.
pub(super) fn describe_formats(report: &mut Value, outputs: &[Word]) {
    let formats: Map<String, Value> = outputs
        .iter()
        .filter_map(|word| {
            let format = decimal::format_name(word.format?);

            Some((word.name.clone(), format.into()))
        })
        .collect();

    if !formats.is_empty() {
        report["formats"] = formats.into();
    }
}

fn describe(place: &Place, values: &mut impl Iterator<Item = u64>) -> Value {
    let mut offset = 0;
    let mut words = Vec::new();
    for w in place.words() {
        let mut word = json!({
            "name": w.name, "bits": w.width, "offset": offset, "min": w.min, "max": w.max,
        });
        describe_format(&mut word, &w);
        if let Some(value) = values.next() {
            word["value"] = json!(value);
        }
        offset += u64::from(w.width / 8);
        words.push(word);
    }
    json!({
        "name": place.name, "bytes": place.size, "registers": place.reg,
        "address": place.mem.map(|at| format!("{at:#x}")), "words": words,
    })
}
