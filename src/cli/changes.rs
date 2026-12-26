//! Read input files once and check assignments before an expensive startup.
//! The seed and each variation still apply their changes in argument order.

use super::Error;
use super::args::{Case, InputValue};
use devirt::decimal;
use devirt::fixture::{Fixture, Manifest, Place};
use std::fs::File;
use std::io::Read;
use std::path::Path;

pub(super) struct Changes<'a> {
    assignments: Vec<Assignment<'a>>,
}

enum Assignment<'a> {
    Number(&'a str, u64),
    Bytes(&'a str, Vec<u8>),
}

impl<'a> Changes<'a> {
    pub fn read(
        manifest: &Manifest,
        values: &'a [(String, InputValue)],
        path: Option<&Path>,
    ) -> Result<Self, Error> {
        let mut assignments = Vec::new();

        for (name, value) in values {
            let assignment = match value {
                InputValue::Number(number) => {
                    manifest
                        .check_word(name, *number)
                        .map_err(|error| hint(error, path))?;

                    Assignment::Number(name, *number)
                }
                InputValue::Decimal(text) => {
                    let number =
                        floating_point(manifest, name, text).map_err(|error| hint(error, path))?;

                    Assignment::Number(name, number)
                }
                InputValue::File(file) => {
                    let place = manifest.input.iter().find(|input| input.name == *name);
                    let Some(place) = place else {
                        let error = format!("no whole input {name:?} for @FILE");

                        return Err(hint(error, path));
                    };

                    let bytes = read_input(file, place)?;

                    Assignment::Bytes(name, bytes)
                }
            };

            assignments.push(assignment);
        }

        Ok(Self { assignments })
    }

    pub fn apply(&self, fixture: &mut Fixture) -> Result<(), Error> {
        for assignment in &self.assignments {
            match assignment {
                Assignment::Number(name, value) => fixture.set_word(name, *value)?,
                Assignment::Bytes(name, bytes) => fixture.set_bytes(name, bytes)?,
            }
        }

        Ok(())
    }

    pub fn cases(
        manifest: &Manifest,
        cases: &'a [Case],
        path: Option<&Path>,
        option: &str,
    ) -> Result<Vec<Self>, Error> {
        let mut prepared = Vec::with_capacity(cases.len());

        for (index, case) in cases.iter().enumerate() {
            let number = index + 1;
            let changes = Self::read(manifest, &case.0, path)
                .map_err(|error| format!("{option} {number}: {error}"))?;

            prepared.push(changes);
        }

        Ok(prepared)
    }

    pub fn variations(seed: &Fixture, cases: &[Self]) -> Result<Vec<Vec<u64>>, Error> {
        let mut values = Vec::with_capacity(cases.len());

        for changes in cases {
            let mut fixture = seed.clone();
            changes.apply(&mut fixture)?;

            values.push(fixture.values());
        }

        Ok(values)
    }
}

/// The bits of a decimal number in the format of an input.
fn floating_point(manifest: &Manifest, name: &str, text: &str) -> Result<u64, String> {
    // Say first if there is no such input, or if it has several words.
    manifest.check_word(name, 0)?;

    let Some(format) = manifest.word_format(name) else {
        return Err(format!(
            "input {name:?} is an integer, so it cannot be {text}"
        ));
    };

    decimal::parse(format, text).ok_or(format!("{text:?} is no number"))
}

fn hint(error: String, path: Option<&Path>) -> Error {
    match path {
        Some(path) => format!(
            "{error}. Run `devirt inspect {}` to see the inputs.",
            path.display()
        )
        .into(),
        None => format!("{error}. Check the --input declarations.").into(),
    }
}

fn read_input(file: &str, place: &Place) -> Result<Vec<u8>, Error> {
    let input = File::open(file).map_err(|error| format!("{file}: {error}"))?;
    let name = &place.name;
    let size = place.size;
    let mut bytes = Vec::new();

    // Read one byte past the declared size to distinguish an exact file
    // from a longer one without loading an arbitrarily large file.
    input
        .take(size + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| format!("{file}: {error}"))?;

    if bytes.len() as u64 > size {
        return Err(
            format!("{file}: input {name:?} takes exactly {size} bytes, file is longer").into(),
        );
    }

    if bytes.len() as u64 != size {
        let received = bytes.len();

        return Err(format!("{file}: input {name:?} takes {size} bytes, not {received}").into());
    }

    Ok(bytes)
}
