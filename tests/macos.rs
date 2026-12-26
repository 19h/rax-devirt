//! What only a Mac can show: programs that Apple's tools have built.
//!
//! These tests are ignored by default. They need the command line tools of
//! Xcode and read programs of the system.
//!
//! `cargo test --test macos -- --ignored --nocapture`
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]

#[path = "macos/captures.rs"]
mod captures;

use devirt::devirtualize::{Options, Strategy, devirtualize};
use devirt::environment::{Environment, KeyName, Signing};
use devirt::fixture::{Fixture, hex, load_macho_for};
use devirt::mem::Image;
use devirt::{ReplayOptions, replay};
use goblin::mach::MachO;
use rax::arm::aarch64::pauth::{PauthAddressLayout, PauthAlgorithm, PauthKey, PauthProfile};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::thread;

/// One line of `dyld_info -fixups`.
struct Pointer<'a> {
    place: u64,
    /// The rest of the line: a target, and perhaps how it is signed.
    text: &'a str,
}

impl Pointer<'_> {
    fn parse(line: &str) -> Option<Pointer<'_>> {
        let is_pointer = line.contains("rebase ") || line.contains("bind ");
        let at = line.find(" 0x").filter(|_| is_pointer)?;
        let (place, text) = line[at + 1..].split_once(' ')?;

        Some(Pointer {
            place: hexadecimal(place),
            text: text.trim_start(),
        })
    }

    /// The address that the pointer should hold.
    fn expected(&self, image: &Image, found: u64) -> Result<u64, String> {
        let (kind, rest) = self.text.split_once(' ').ok_or("a line without target")?;
        let (target, signature) = match rest.split_once(" (div=") {
            Some((target, signature)) => (target.trim(), Some(signature)),
            None => (rest.trim(), None),
        };

        let address = if kind.ends_with("rebase") {
            hexadecimal(target)
        } else {
            imported(image, target, found & 0xffff_ffff_ffff)?
        };

        Ok(match signature {
            Some(signature) => sign(address, self.place, signature),
            None => address,
        })
    }
}

/// The address of an import. Nothing says where it is except the image, so the
/// name for what was `found` has to be the right one.
fn imported(image: &Image, target: &str, found: u64) -> Result<u64, String> {
    let (_, name) = target.split_once('/').ok_or("an import without library")?;
    let name = name.trim_end_matches("[weak-import]").trim_end();
    let (name, addend) = match name.split_once(" + ") {
        Some((name, addend)) => (name, hexadecimal(addend)),
        None => (name, 0),
    };
    let start = found.wrapping_sub(addend);

    match image.import(start) {
        Some(other) if other == name && start.is_multiple_of(4096) => Ok(found),
        other => Err(format!("{found:#x} is {other:?} and not {name}")),
    }
}

/// Sign like RAX, from a text like `0x1234 ad=1 key=IA)`.
fn sign(address: u64, place: u64, text: &str) -> u64 {
    let parts: Vec<&str> = text.trim_end_matches(')').split(' ').collect();
    let [number, has_place, key] = parts[..] else {
        panic!("{text}");
    };
    let number = hexadecimal(number);
    let modifier = match has_place {
        "ad=1" => number << 48 | place,
        _ => number,
    };
    let name = match key {
        "key=IA" => KeyName::Ia,
        "key=IB" => KeyName::Ib,
        "key=DA" => KeyName::Da,
        "key=DB" => KeyName::Db,
        _ => panic!("{text}"),
    };
    let key = Environment::apple(Signing::Arm64e).key(name).unwrap();
    let key = PauthKey {
        hi: key.high,
        lo: key.low,
    };
    let layout = PauthAddressLayout::new(48, name.is_for_data()).unwrap();

    layout.sign(
        PauthAlgorithm::Qarma5,
        PauthProfile::FpacCombine,
        address,
        modifier,
        key,
    )
}

fn hexadecimal(text: &str) -> u64 {
    u64::from_str_radix(text.trim_start_matches("0x"), 16).unwrap()
}

/// Compare all pointers of the arm64e part. Returns how many there are.
fn compare(path: &Path) -> Result<usize, String> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        // As for `sudo`.
        Err(error) if error.kind() == ErrorKind::PermissionDenied => return Ok(0),
        Err(error) => return Err(error.to_string()),
    };
    let output = Command::new("dyld_info")
        .args(["-arch", "arm64e", "-fixups"])
        .arg(path)
        .output()
        .map_err(|error| error.to_string())?;
    let text = String::from_utf8_lossy(&output.stdout);
    let pointers: Vec<Pointer> = text.lines().filter_map(Pointer::parse).collect();

    if pointers.is_empty() {
        return Ok(0);
    }

    // Some of the files have a part for arm64 as well.
    let image = load_macho_for(&bytes, &Environment::apple(Signing::Arm64e))?;

    for pointer in &pointers {
        let place = pointer.place;
        let bytes = image.read(place, 8).ok_or("a pointer outside the image")?;
        let found = u64::from_le_bytes(bytes.try_into().unwrap());
        let expected = pointer.expected(&image, found)?;

        if found != expected {
            let text = pointer.text;

            return Err(format!("{place:#x}: {found:#x}, not {expected:#x}: {text}"));
        }
    }

    Ok(pointers.len())
}

fn programs_of_the_system() -> Vec<PathBuf> {
    let mut all = Vec::new();

    for directory in ["/bin", "/sbin", "/usr/bin", "/usr/sbin", "/usr/libexec"] {
        for entry in fs::read_dir(directory).unwrap() {
            let path = entry.unwrap().path();

            if path.is_file() && !path.is_symlink() {
                all.push(path);
            }
        }
    }

    all
}

/// Apple's own tool decodes the pointers of every arm64e program in the system
/// like the loader does.
#[test]
#[ignore = "needs dyld_info and the programs of a Mac"]
fn pointers_are_those_of_dyld_info() {
    const WORKERS: usize = 6;

    let programs = programs_of_the_system();
    let next = AtomicUsize::new(0);
    let work = || {
        let mut results = Vec::new();

        while let Some(path) = programs.get(next.fetch_add(1, Ordering::Relaxed)) {
            results.push((path, compare(path)));
        }

        results
    };

    let results: Vec<_> = thread::scope(|scope| {
        let workers: Vec<_> = (0..WORKERS).map(|_| scope.spawn(work)).collect();

        workers
            .into_iter()
            .flat_map(|worker| worker.join().unwrap())
            .collect()
    });

    let mut files = 0;
    let mut pointers = 0;
    let mut failures = Vec::new();

    for (path, result) in results {
        match result {
            Ok(0) => {}
            Ok(count) => {
                files += 1;
                pointers += count;
            }
            Err(error) => failures.push(format!("{}: {error}", path.display())),
        }
    }

    println!("{files} files with {pointers} pointers");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
    assert!(files > 500 && pointers > 100_000);
}

/// A program built from a source file in `tests/macos`.
struct Built {
    path: PathBuf,
    bytes: Vec<u8>,
    symbols: BTreeMap<String, u64>,
}

impl Built {
    fn new(name: &str, architecture: &str) -> Built {
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/macos")
            .join(name)
            .with_extension("c");
        let path = Path::new(env!("CARGO_TARGET_TMPDIR")).join(format!("{name}-{architecture}"));
        let status = Command::new("xcrun")
            .args(["--sdk", "macosx", "clang", "-O2"])
            .args(["-arch", architecture, "-o"])
            .args([&path, &source])
            .status()
            .unwrap();
        assert!(status.success(), "{name} for {architecture}");

        let bytes = fs::read(&path).unwrap();
        let file = MachO::parse(&bytes, 0).unwrap();
        let symbols = file
            .symbols()
            .map(|symbol| symbol.unwrap())
            .map(|(name, entry)| (name.trim_start_matches('_').to_owned(), entry.n_value))
            .collect();

        Built {
            path,
            bytes,
            symbols,
        }
    }

    /// The region that starts with a function and ends when it returns, which
    /// is at the function `landing`.
    fn region(&self, function: &str, rest: &str) -> Fixture {
        let hash = hex(&Sha256::digest(&self.bytes));
        let [start, stop] = [function, "landing"].map(|name| self.symbols[name]);
        let text = format!(
            "name = \"{function}\"\nabout = \"\"\nimage = \"none\"\nsha256 = \"{hash}\"\n\
             start = {start}\nstop = {stop}\nnzcv = 0\n\
             [registers]\nsp = 0x16fdff000\nx30 = {stop}\n\
             [[map]]\nstart = 0x16fdf0000\nlen = 0x10000\nwhy = \"stack\"\n{rest}"
        );
        let manifest = toml::from_str(&text).unwrap();

        Fixture::from_bytes(manifest, Path::new("none.toml"), &self.bytes).unwrap()
    }

    /// What the program prints on this Mac.
    fn output(&self, argument: u64) -> String {
        let output = Command::new(&self.path)
            .arg(argument.to_string())
            .output()
            .unwrap();
        assert!(output.status.success(), "{:?}", output.status);

        String::from_utf8(output.stdout).unwrap().trim().into()
    }
}

const VALUE_AND_RESULT: &str = r#"
[[input]]
name = "value"
reg = ["x0"]
size = 8

[[output]]
name = "result"
reg = ["x0"]
size = 8
"#;

/// The pointers to the handlers are signed in the file, so the region only
/// runs if their signatures are the ones that the code looks for.
#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_signed_program_is_recovered() {
    let values = [0, 5, 0x1234_5678_9abc_def0, u64::MAX];
    let options = Options {
        strategy: Strategy::Complete,
        ..Options::default()
    };

    for (architecture, signing) in [("arm64", Signing::Arm64), ("arm64e", Signing::Arm64e)] {
        let built = Built::new("signed", architecture);
        let mut fixture = built.region("interpret", VALUE_AND_RESULT);
        assert_eq!(fixture.image.environment(), &Environment::apple(signing));
        fixture.try_set_values(&[values[0]]).unwrap();

        let recovery = devirtualize(&fixture, &options).unwrap();

        // Every signature was checked, and none of them is a part of the result.
        assert!(recovery.program.keys().is_empty());

        for value in values {
            let result = recovery.program.evaluate(&[value]).unwrap();
            assert_eq!(result[0].to_string(), built.output(value), "{value:#x}");
        }
    }
}

#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_missing_library_function_is_named() {
    for architecture in ["arm64", "arm64e"] {
        let built = Built::new("signed", architecture);
        let fixture = built.region("main", "");

        let error = replay(&fixture, &ReplayOptions::default()).unwrap_err();
        let text = error.to_string();
        let expected = "the program needs _printf, which its file imports";

        assert!(text.contains(expected), "{text}");
    }
}
