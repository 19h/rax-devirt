//! Fixture discovery and input preparation shared by all fixture commands.

use super::Error;
use super::args::{InputValue, Inputs};
use devirt::fixture::{Fixture, Place};
use serde_json::{Value, json};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};

fn directory() -> PathBuf {
    std::env::var_os("DEVIRT_FIXTURES")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("fixtures"))
}

/// An explicit path always wins. Only a bare, extensionless name is a
/// candidate for lookup. Never hide a bad file behind another manifest.
fn resolve(path: &Path) -> Result<PathBuf, Error> {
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
        for (name, value) in &self.set {
            match value {
                InputValue::File(file) => {
                    let place = fixture.input(name).ok_or_else(|| {
                        format!(
                            "no whole input {name:?} for @FILE. Run `devirt inspect {}`.",
                            path.display()
                        )
                    })?;
                    let mut bytes = Vec::new();
                    // A wrong file should never require reading more than size + 1.
                    let input = fs::File::open(file).map_err(|e| format!("{file}: {e}"))?;
                    input
                        .take(place.size + 1)
                        .read_to_end(&mut bytes)
                        .map_err(|e| format!("{file}: {e}"))?;
                    if bytes.len() as u64 > place.size {
                        return Err(format!(
                            "{file}: input {name:?} takes exactly {} bytes, file is longer",
                            place.size
                        )
                        .into());
                    }
                    fixture
                        .set_bytes(name, &bytes)
                        .map_err(|e| format!("{file}: {e}"))?;
                }
                InputValue::Number(number) => fixture.set_word(name, *number).map_err(|e| {
                    format!(
                        "{e}. Run `devirt inspect {}` to see the inputs.",
                        path.display()
                    )
                })?,
            }
        }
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
        Ok(json!({
            "fixture": m.name, "about": m.about.trim(), "manifest": path.to_string_lossy(),
            "elf": elf.to_string_lossy(), "sha256": m.sha256,
            "start": format!("{:#x}", m.start), "stop": format!("{:#x}", m.stop),
            "inputs": inputs, "outputs": outputs,
            "patches": m.patch.iter().map(|p| json!({
                "at": format!("{:#x}", p.at), "bytes": p.bytes, "why": p.why,
            })).collect::<Vec<_>>(),
            "maps": m.map.iter().map(|r| json!({
                "start": format!("{:#x}", r.start), "bytes": r.len, "why": r.why,
            })).collect::<Vec<_>>(),
        }))
    }
}

fn describe(place: &Place, values: &mut impl Iterator<Item = u64>) -> Value {
    let mut offset = 0;
    let mut words = Vec::new();
    for w in place.words() {
        let mut word = json!({
            "name": w.name, "bits": w.width, "offset": offset, "min": w.min, "max": w.max,
        });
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
