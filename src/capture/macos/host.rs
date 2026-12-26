//! A macOS program that has access to the Mac it runs on.
//!
//! RAX passes on what the program asks from the system. So the program and this
//! process are one: when the program forks, there is a second process like this
//! one, and signals to this process are for the program.
//!
//! The program gets this process's input and outputs in place of real ones,
//! because the outputs belong to the reports. What it writes goes to two files
//! that have no name. Its children have them as well, so everything is there in
//! the order in which it was written.

use crate::capture::{CaptureError, End, Launch, written};
use rax::user::console::{CapturedConsole, OutputStream};
use rax::user::darwin::filesystem::Vfs;
use rax::user::darwin::loader::ImageFile;
use rax::user::darwin::signal::{self, host as signals};
use rax::user::darwin::{DarwinConfig, ExitStatus};
use rax::user::sched::UserThreadingMode;
use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::unix::ffi::OsStringExt;
use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::Duration;

/// What the program and its children have in common.
pub(super) struct Session {
    /// The number of this process, unless the program has made it just now.
    process: u32,
    /// Signals that this process does not listen to, one bit each.
    ignored: u32,
    stdout: File,
    stderr: File,
}

impl Session {
    /// Prepare a program that finds itself where it is on this Mac.
    pub(super) fn start(
        program: &Path,
        bytes: Vec<u8>,
        launch: &Launch,
    ) -> Result<(Session, DarwinConfig, ImageFile), CaptureError> {
        let failed = |error| CaptureError::Io(program.display().to_string(), error);
        let host_path = program.canonicalize().map_err(failed)?;
        let path = host_path.to_string_lossy().into_owned();
        let image = ImageFile::read(path.clone(), &host_path, &Vfs::new(None)).map_err(failed)?;

        if *image.bytes != *bytes {
            let why = format!("{path} is not the file that was given");

            return Err(CaptureError::Start(why));
        }

        let mut config =
            DarwinConfig::new(path.clone(), launch.command_line(&path), variables(launch));
        config.threading_mode = UserThreadingMode::Deterministic;
        // The state before there are handlers for the signals.
        let inherited = signals::inherited();
        config.inherited = Some(inherited);
        signals::forward()
            .map_err(|error| CaptureError::Start(format!("signals of this process: {error:?}")))?;

        let session = Session {
            process: std::process::id(),
            ignored: inherited.ignore,
            stdout: nameless_file("stdout")?,
            stderr: nameless_file("stderr")?,
        };

        Ok((session, config, image))
    }

    /// Whether the last turn has made this process, as a copy of the one that
    /// the program ran in.
    pub(super) fn is_child(&self) -> bool {
        std::process::id() != self.process
    }

    pub(super) fn enter_child(&mut self) {
        self.process = std::process::id();
    }

    /// Move what the program has written to the files.
    pub(super) fn pass_on(&self, console: &CapturedConsole) -> Result<(), CaptureError> {
        for (stream, mut file) in [
            (OutputStream::Stdout, &self.stdout),
            (OutputStream::Stderr, &self.stderr),
        ] {
            let (_, stdout, stderr) = console.pending().map_err(output_error)?;
            let is_empty = match stream {
                OutputStream::Stdout => stdout == 0,
                OutputStream::Stderr => stderr == 0,
            };

            if !is_empty {
                let bytes = written(console, stream)?;
                file.write_all(&bytes).map_err(output_error)?;
            }
        }

        Ok(())
    }

    /// Everything that the program and its children have written.
    pub(super) fn end(&self, status: String) -> Result<End, CaptureError> {
        Ok(End {
            status,
            stdout: read_all(&self.stdout)?,
            stderr: read_all(&self.stderr)?,
        })
    }

    /// End this process, which is a child, in a way that its parent takes for
    /// the end of the program.
    pub(super) fn exit_like(status: Result<ExitStatus, CaptureError>) -> ! {
        const FAILED: i32 = 125;

        let Ok(status) = status else {
            std::process::exit(FAILED);
        };

        if let ExitStatus::Signaled {
            signo, core: false, ..
        } = status
        {
            signal::die_by_signal(signo);
        }

        std::process::exit(status.shell_code())
    }
}

impl Drop for Session {
    /// Signals are for this process alone again. RAX's handlers for them only
    /// make a note, and stay.
    fn drop(&mut self) {
        const PERIOD: Duration = Duration::from_millis(100);

        let ignored = self.ignored;

        std::thread::spawn(move || {
            loop {
                for (signal, _) in signals::take() {
                    if signal::bit(signal) & ignored == 0 {
                        signal::die_by_signal(signal);
                    }
                }

                std::thread::sleep(PERIOD);
            }
        });
    }
}

/// The variables of this process, and those that the caller wants to add or to
/// replace.
fn variables(launch: &Launch) -> Vec<Vec<u8>> {
    let is_replaced = |name: &std::ffi::OsStr| {
        launch
            .variables
            .iter()
            .any(|(other, _)| name == other.as_str())
    };
    let inherited = std::env::vars_os()
        .filter(|(name, _)| !is_replaced(name))
        .map(|(name, value)| [name.into_vec(), vec![b'='], value.into_vec()].concat());

    inherited.chain(launch.environment()).collect()
}

/// A file that goes away with the last process that has it. Whoever writes to it
/// adds to its end.
fn nameless_file(what: &str) -> Result<File, CaptureError> {
    static NUMBER: AtomicU32 = AtomicU32::new(0);

    let number = NUMBER.fetch_add(1, Ordering::Relaxed);
    let name = format!("devirt-{}-{number}-{what}", std::process::id());
    let path = std::env::temp_dir().join(name);
    let failed = |error| CaptureError::Io(path.display().to_string(), error);

    let file = OpenOptions::new()
        .read(true)
        .append(true)
        .create_new(true)
        .open(&path)
        .map_err(failed)?;
    std::fs::remove_file(&path).map_err(failed)?;

    Ok(file)
}

fn read_all(mut file: &File) -> Result<Vec<u8>, CaptureError> {
    let mut bytes = Vec::new();
    file.seek(SeekFrom::Start(0)).map_err(output_error)?;
    file.read_to_end(&mut bytes).map_err(output_error)?;

    Ok(bytes)
}

fn output_error(error: std::io::Error) -> CaptureError {
    CaptureError::Io("output of the program".into(), error)
}
