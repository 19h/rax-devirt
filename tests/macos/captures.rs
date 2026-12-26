//! Captures of programs while they run. What a program prints on this Mac is
//! compared with what it prints after it was stopped in RAX.
//!
//! A program with access to the host can fork the process that it runs in. That
//! would be the one of the tests, so those programs are started by `devirt`.

use super::Built;
use devirt::capture::{Capture, CaptureError, End, Launch, to_elf};
use devirt::devirtualize::{Options, Strategy, devirtualize};
use devirt::environment::KeyName;
use devirt::fixture::{Fixture, Manifest, hex, load_elf};
use devirt::mem::Image;
use devirt::micro::Reg;
use devirt::{ReplayOptions, replay};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::thread;

const LIMIT: u64 = 10_000_000_000;

/// Where the program puts the code that it decodes.
const UNPACKED: u64 = 0x5_0000_0000;

const VALUE: u64 = 1_234_567;

/// `captured.c` for arm64 and for arm64e.
fn programs() -> &'static [Built; 2] {
    static PROGRAMS: OnceLock<[Built; 2]> = OnceLock::new();

    PROGRAMS.get_or_init(|| ["arm64", "arm64e"].map(|name| Built::new("captured", name)))
}

impl Built {
    fn launch(&self, case: &str, value: u64, at: u64) -> Launch {
        Launch {
            arguments: vec![case.into(), value.to_string()],
            ..Launch::new(Vec::new(), at, LIMIT)
        }
    }

    fn capture(&self, case: &str, at: u64) -> Result<Capture, CaptureError> {
        Capture::launch(&self.path, &self.launch(case, VALUE, at))
    }

    /// How the program ends without RAX.
    fn native(&self, case: &str, value: u64) -> End {
        let output = Command::new(&self.path)
            .args([case, &value.to_string()])
            .output()
            .unwrap();
        let code = output.status.code().expect("no signal ends it");

        End {
            status: format!("exit code {code}"),
            stdout: output.stdout,
            stderr: output.stderr,
        }
    }

    /// The number in the last line that the program prints.
    fn result(&self, case: &str, value: u64) -> String {
        let text = String::from_utf8(self.native(case, value).stdout).unwrap();

        text.lines().last().expect("a line").into()
    }
}

/// A region of a captured program. The image is the live one, or one that was
/// loaded from a file.
fn region(capture: &Capture, image: Image, stop: u64, places: &str) -> Fixture {
    let cpu = &capture.cpu;
    let hash = hex(&Sha256::digest(to_elf(&image, cpu.pc)));
    let start = cpu.pc;
    let flags = cpu.nzcv();
    let text = format!(
        "name = \"captured\"\nabout = \"\"\nimage = \"none\"\nsha256 = \"{hash}\"\n\
         start = {start}\nstop = {stop}\nnzcv = {flags}\n{places}"
    );
    let mut manifest: Manifest = toml::from_str(&text).unwrap();
    manifest.environment = Some(capture.image.environment().clone());
    manifest.registers = cpu
        .family
        .registers()
        .filter(|&register| cpu.reg(register) != 0)
        .map(|register| (register.to_string(), cpu.reg(register)))
        .collect();

    Fixture::from_image(manifest, Path::new("none.toml"), image).unwrap()
}

#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_program_arrives_and_goes_on_as_if_nothing_had_happened() {
    let check = |built: &Built, case: &str| {
        let at = match case {
            "unpack" => UNPACKED,
            _ => built.symbols["target"],
        };
        let capture = built.capture(case, at).unwrap();
        assert_eq!(capture.cpu.pc, at, "{case}");
        assert_eq!(capture.cpu.reg(Reg::x(0)), VALUE, "{case}");

        let native = built.native(case, VALUE);
        assert_eq!(capture.finish().unwrap(), native, "{case}");
    };

    thread::scope(|scope| {
        for built in programs() {
            scope.spawn(move || {
                for case in ["plain", "unpack", "threads", "timer"] {
                    check(built, case);
                }
            });
            scope.spawn(move || {
                for case in ["breakpoint", "forks", "spawns"] {
                    check(built, case);
                }
            });
        }
    });
}

/// The keys are those that the program signs with, so the region runs with the
/// pointers that are in its memory.
#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_captured_region_is_recovered() {
    let options = Options {
        strategy: Strategy::Complete,
        ..Options::default()
    };
    let places = super::VALUE_AND_RESULT;
    let [arm64, arm64e] = programs();

    for (built, signs_calls) in [(arm64, false), (arm64e, true)] {
        for case in ["plain", "unpack"] {
            let at = match case {
                "unpack" => UNPACKED,
                _ => built.symbols["target"],
            };
            let capture = built.capture(case, at).unwrap();
            let keys = &capture.image.environment().keys;
            assert_eq!(keys.contains_key(&KeyName::Ia), signs_calls);
            assert!(keys.contains_key(&KeyName::Ib));

            let image = capture.image.clone();
            let fixture = region(&capture, image, built.symbols["show"], places);
            let recovery = devirtualize(&fixture, &options).unwrap();

            for value in [0, 5, VALUE, u64::MAX] {
                let result = recovery.program.evaluate(&[value]).unwrap();
                assert_eq!(result[0].to_string(), built.result(case, value));
            }
        }
    }
}

/// The region goes through functions of the system that nothing has used before.
#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_snapshot_has_the_libraries_that_the_program_uses() {
    let options = ReplayOptions::default();

    for built in programs() {
        let [start, stop] = ["library", "show"].map(|name| built.symbols[name]);
        let mut capture = built.capture("libraries", start).unwrap();
        let run = |capture: &Capture, image: Image| {
            let fixture = region(capture, image, stop, super::VALUE_AND_RESULT);

            replay(&fixture, &options)
        };

        // The live image has everything.
        let live = run(&capture, capture.image.clone()).unwrap();
        assert_eq!(live.words["result"], VALUE);
        assert!(live.instructions > 50);

        // A file has only what the program had used by then.
        let early = to_elf(&capture.image, start);
        let image = load_elf(&early).unwrap();
        let error = run(&capture, image).unwrap_err().to_string();
        assert!(error.contains("the snapshot leaves out"), "{error}");
        assert!(error.contains("--include"), "{error}");

        // At the end it has what the program used later as well, and that is
        // the same as if it had been asked for.
        let mut asked = capture.image.clone();
        let native = built.native("libraries", VALUE);
        assert_eq!(capture.complete().unwrap(), native);

        for (at, _, _) in capture.image.pages() {
            asked.hold(at, 1).unwrap();
        }

        let late = to_elf(&capture.image, start);
        assert!(late.len() > early.len());
        assert!(late == to_elf(&asked, start));

        let replayed = run(&capture, load_elf(&late).unwrap()).unwrap();
        assert_eq!(replayed.words["result"], VALUE);
        assert_eq!(replayed.instructions, live.instructions);
    }
}

#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_program_can_miss_the_address() {
    let [_, built] = programs();
    let landing = built.symbols["target"];

    // It decodes something else.
    let error = built.capture("unpack", landing).err().unwrap();
    let CaptureError::Ended(why) = error else {
        panic!("{error}");
    };
    assert!(why.starts_with("exit code 0"), "{why}");

    // Between two instructions, and in memory that cannot be executed.
    for at in [landing + 2, 0x1_0000_8000] {
        let error = built.capture("plain", at).err().unwrap();
        assert!(matches!(error, CaptureError::Ended(_)), "{error}");
    }

    let launch = Launch {
        limit: 10_000,
        ..built.launch("plain", VALUE, landing)
    };
    let error = Capture::launch(&built.path, &launch).err().unwrap();
    assert!(matches!(error, CaptureError::Limit), "{error}");
}

/// A program for an Intel processor has no part that a capture could start.
#[test]
#[ignore = "needs the command line tools of Xcode"]
fn a_program_for_intel_is_refused() {
    let built = Built::new("signed", "x86_64");
    let error = built.capture("plain", 0x1_0000_0000).err().unwrap();

    assert!(matches!(error, CaptureError::Start(_)), "{error}");
}

/// Run `devirt capture` for the arm64e program. The results are the report and
/// what it says besides.
fn devirt(built: &Built, case: &str, more: &[&str]) -> (Value, String) {
    let name = format!("{case}-{}.elf", more.len());
    let out = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let at = format!("{:#x}", built.symbols["target"]);
    let output = Command::new(env!("CARGO_BIN_EXE_devirt"))
        .arg("capture")
        .arg(&built.path)
        .args(["--at", &at, "--arg", case, "--arg", &VALUE.to_string()])
        .arg("--out")
        .arg(out)
        .args(more)
        .output()
        .unwrap();
    let errors = String::from_utf8(output.stderr).unwrap();
    assert!(output.status.success(), "{case}: {errors}");

    (serde_json::from_slice(&output.stdout).unwrap(), errors)
}

/// The program really forks. There is one report all the same, and it has what
/// the children print.
#[test]
#[ignore = "needs the command line tools of Xcode, and lets a program use this Mac"]
fn a_program_with_access_to_the_host_has_real_children() {
    let [_, built] = programs();

    for case in ["forks", "spawns", "threads"] {
        let (report, errors) = devirt(built, case, &["--host-access"]);
        let native = built.native(case, VALUE);

        assert!(errors.contains("runs with access to this Mac"), "{errors}");
        assert_eq!(report["access"], "host");
        assert_eq!(report["end"]["status"], native.status);
        let printed = report["end"]["stdout"].as_str().unwrap();
        assert_eq!(printed.as_bytes(), native.stdout, "{case}");
    }
}

/// What the program sees of the world around it: nothing but what it is given,
/// unless it has access to all.
#[test]
#[ignore = "needs the command line tools of Xcode, and lets a program use this Mac"]
fn a_sandbox_has_what_it_is_given() {
    let [_, built] = programs();
    let number = Path::new(env!("CARGO_TARGET_TMPDIR")).join("number");
    std::fs::write(&number, "forty-two").unwrap();
    let file = format!("/data/number={}", number.display());
    let input = number.to_str().unwrap();
    let variable = ["--env", "DEVIRT_TEST=a value"];

    let (report, errors) = devirt(built, "surroundings", &[]);
    let nothing = "variable none, file 0 , input none, home hidden\n";
    let printed = report["end"]["stdout"].as_str().unwrap();
    assert!(printed.starts_with(nothing), "{printed}");
    assert!(errors.is_empty(), "{errors}");
    assert!(report["access"].is_null());

    let given = [&variable[..], &["--file", &file, "--input", input]].concat();
    let (report, _) = devirt(built, "surroundings", &given);
    let everything = "variable a value, file 9 forty-two, input forty-two, home hidden\n";
    let printed = report["end"]["stdout"].as_str().unwrap();
    assert!(printed.starts_with(everything), "{printed}");

    let access = [&variable[..], &["--input", input, "--host-access"]].concat();
    let (report, _) = devirt(built, "surroundings", &access);
    let outside = "variable a value, file 0 , input forty-two, home there\n";
    let printed = report["end"]["stdout"].as_str().unwrap();
    assert!(printed.starts_with(outside), "{printed}");
}

/// Apple's own programs are for arm64e and use all of the libraries.
#[test]
#[ignore = "needs the programs of a Mac"]
fn a_program_of_the_system_is_captured() {
    for (path, arguments, printed) in [
        ("/usr/bin/uname", vec![], "Darwin\n"),
        ("/bin/echo", vec!["one", "two"], "one two\n"),
    ] {
        let bytes = std::fs::read(path).unwrap();
        let at = entry(&bytes);
        let launch = Launch {
            arguments: arguments.into_iter().map(String::from).collect(),
            ..Launch::new(Vec::new(), at, LIMIT)
        };
        let capture = Capture::launch(Path::new(path), &launch).unwrap();
        assert_eq!(capture.cpu.pc, at);
        assert_eq!(capture.image.environment().keys.len(), 5);
        assert_eq!(capture.finish().unwrap().stdout, printed.as_bytes());
    }
}

/// The address of `main` in the arm64e part of a universal file.
fn entry(bytes: &[u8]) -> u64 {
    use goblin::mach::{MultiArch, SingleArch, constants::cputype};

    MultiArch::new(bytes)
        .unwrap()
        .into_iter()
        .filter_map(|part| match part.unwrap() {
            SingleArch::MachO(file) => Some(file),
            SingleArch::Archive(_) => None,
        })
        .find(|file| {
            let kind = file.header.cpusubtype() & 0xff_ffff;

            file.header.cputype() == cputype::CPU_TYPE_ARM64 && kind == 2
        })
        .expect("a part for arm64e")
        .entry
}
