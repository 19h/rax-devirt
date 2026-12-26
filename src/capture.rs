//! The state of a whole program at the moment it reaches an address.
//!
//! A packed program restores its code while it starts, so there is nothing in
//! the file to begin a replay with. Here RAX runs the program from its first
//! instruction, dynamic loader and all, until a thread is about to execute the
//! wanted address. All memory and the registers of that thread can then be
//! written to a file that a [fixture](crate::fixture) starts from.
//!
//! The format of the file says which system the program is for: a Mach-O file
//! is for [macOS](macos), and an ELF file is for [Linux](linux).
//!
//! Unless [`Access::Host`] is asked for, the guest is closed off. It sees the
//! installed libraries of this computer read-only, the files that it is given,
//! and its standard input, and has no other access to the host.

mod linux;
mod macos;

use crate::cpu::Cpu;
use crate::fixture::{PT_LEFT_OUT, hex, is_macho};
use crate::mem::{Image, PAGE, Prot};
use crate::micro::Family;
use goblin::elf::header::{EM_AARCH64, EM_X86_64, ET_EXEC};
use rax::user::console::{CapturedConsole, OutputStream};
use rax::user::mm::{AddressSpace, Perms, Vma};
use rax::user::supplied_fs::Files;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

#[derive(Debug, thiserror::Error)]
pub enum CaptureError {
    #[error("{0}: {1}")]
    Io(String, std::io::Error),
    #[error("RAX cannot start the program: {0}")]
    Start(String),
    #[error("the program ended before it reached the address: {0}")]
    Ended(String),
    #[error("the address is not reached within the limit")]
    Limit,
    #[error("the address is not reached after {0:.1?} of waiting")]
    Blocked(Duration),
    #[error("the program does not end after {0:.1?} of waiting")]
    Endless(Duration),
    #[error("guest memory: {0}")]
    Memory(String),
}

/// What a program can reach outside its own memory.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Access {
    /// Installed libraries, supplied files and its standard input.
    #[default]
    Closed,
    /// Everything that this process can reach. The program can read and change
    /// files, use the network and start processes, which go on after this one
    /// has ended. Only a program for macOS on a Mac can have it, and only one
    /// that is trusted should.
    ///
    /// The program is this process then. What it does to its working directory
    /// or its signals happens to this one. If it forks, this process does, and
    /// the child runs the program to its end and never returns from here.
    Host,
}

/// How to start a program, and where to stop it.
#[derive(Clone, Debug)]
pub struct Launch {
    /// Its standard input.
    pub input: Vec<u8>,
    /// What follows its name on the command line.
    pub arguments: Vec<String>,
    /// The variables of its environment. With [`Access::Host`] they are added
    /// to those of this process.
    pub variables: Vec<(String, String)>,
    /// Files that a closed program finds besides the installed ones, by their
    /// path there. They are read where the value says.
    pub files: BTreeMap<String, PathBuf>,
    pub access: Access,
    /// The address that the program is about to execute when it stops.
    pub at: u64,
    /// How many instructions it may execute before.
    pub limit: u64,
}

impl Launch {
    /// A closed program without arguments.
    pub fn new(input: Vec<u8>, at: u64, limit: u64) -> Launch {
        Launch {
            input,
            arguments: Vec::new(),
            variables: Vec::new(),
            files: BTreeMap::new(),
            access: Access::Closed,
            at,
            limit,
        }
    }

    /// `argv` of a program with this path.
    fn command_line(&self, path: &str) -> Vec<Vec<u8>> {
        std::iter::once(path)
            .chain(self.arguments.iter().map(String::as_str))
            .map(|argument| argument.as_bytes().to_vec())
            .collect()
    }

    /// `envp`, with the given variables only.
    fn environment(&self) -> Vec<Vec<u8>> {
        self.variables
            .iter()
            .map(|(name, value)| format!("{name}={value}").into_bytes())
            .collect()
    }

    fn files(&self) -> Result<Files, CaptureError> {
        Files::default()
            .with_host_files(self.files.clone())
            .map_err(|error| CaptureError::Io("supplied files".into(), error))
    }
}

/// A program that is about to execute an address.
pub struct Capture {
    guest: Guest,
    /// Hash of the original file handed to RAX, before startup.
    pub program_sha256: String,
    pub access: Access,
    pub cpu: Cpu,
    /// Everything that is mapped and can be read. The libraries of a Mac are
    /// read when something asks for them, and a file made of the image has only
    /// those parts that the program had used, or that [`Image::hold`] was
    /// called for.
    pub image: Image,
    /// How many instructions the program and its children had executed. For an
    /// AArch64 program that had children, ended threads or started itself
    /// again this is an upper bound.
    pub instructions: u64,
}

enum Guest {
    Linux(Box<linux::Guest>),
    Macos(Box<macos::Guest>),
}

/// What a thread and its memory look like when it arrives.
struct Arrival {
    cpu: Cpu,
    image: Image,
    instructions: u64,
}

/// How a program ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct End {
    pub status: String,
    pub stdout: Vec<u8>,
    pub stderr: Vec<u8>,
}

/// Instructions that a thread executes before the next one has its turn.
const SLICE: u64 = 1_000_000;

/// Bytes that the guest can write before someone reads them.
const CONSOLE: usize = 1 << 20;

/// How long the guest may wait in all before it reaches the address, and how
/// often to look whether it goes on. Its timeouts are those of the host.
const PATIENCE: Duration = Duration::from_secs(60);
const POLL: Duration = Duration::from_micros(200);

impl Capture {
    /// Run `program` without arguments until it is about to execute `at`, for
    /// `limit` instructions at most. It may also wait for a minute in all.
    pub fn new(
        program: &Path,
        input: Vec<u8>,
        at: u64,
        limit: u64,
    ) -> Result<Capture, CaptureError> {
        Self::launch(program, &Launch::new(input, at, limit))
    }

    /// Run `program` until it arrives, with the same limits as [`Self::new`].
    pub fn launch(program: &Path, launch: &Launch) -> Result<Capture, CaptureError> {
        let bytes = std::fs::read(program)
            .map_err(|error| CaptureError::Io(program.display().to_string(), error))?;

        Self::launch_bytes(program, bytes, launch)
    }

    /// Start an ELF or Mach-O file already in memory, with the same limits as
    /// [`Self::new`]. The last component of `program` supplies the guest
    /// executable name and `argv[0]`. The host path is never opened.
    pub fn from_bytes(
        program: &Path,
        bytes: Vec<u8>,
        input: Vec<u8>,
        at: u64,
        limit: u64,
    ) -> Result<Capture, CaptureError> {
        Self::launch_bytes(program, bytes, &Launch::new(input, at, limit))
    }

    /// Like [`Self::from_bytes`]. A program with [`Access::Host`] is told that
    /// `program` is where it is, and can open that file itself.
    pub fn launch_bytes(
        program: &Path,
        bytes: Vec<u8>,
        launch: &Launch,
    ) -> Result<Capture, CaptureError> {
        Self::patient(program, bytes, launch, PATIENCE)
    }

    fn patient(
        program: &Path,
        bytes: Vec<u8>,
        launch: &Launch,
        patience: Duration,
    ) -> Result<Capture, CaptureError> {
        let program_sha256 = hex(&Sha256::digest(&bytes));

        let (guest, arrival) = if is_macho(&bytes) {
            let (guest, arrival) = macos::Guest::start(program, bytes, launch, patience)?;

            (Guest::Macos(Box::new(guest)), arrival)
        } else {
            let (guest, arrival) = linux::Guest::start(program, bytes, launch, patience)?;

            (Guest::Linux(Box::new(guest)), arrival)
        };

        let Arrival {
            cpu,
            image,
            instructions,
        } = arrival;

        Ok(Capture {
            guest,
            program_sha256,
            access: launch.access,
            cpu,
            image,
            instructions,
        })
    }

    /// Let the program run to its end. An AArch64 program may wait for a
    /// minute in all until then.
    pub fn finish(mut self) -> Result<End, CaptureError> {
        self.complete()
    }

    /// Like [`Self::finish`]. Afterwards the image also holds those parts of the
    /// libraries that the program has used since the capture, as they were then.
    /// So a file made of it has all that a replay needs, if the replay does what
    /// the program did.
    pub fn complete(&mut self) -> Result<End, CaptureError> {
        match &mut self.guest {
            Guest::Linux(guest) => guest.finish(),
            Guest::Macos(guest) => guest.finish(&mut self.image),
        }
    }
}

/// Where a closed guest finds itself.
fn path_in_guest(program: &Path) -> String {
    let name = program.file_name().unwrap_or_default().to_string_lossy();

    format!("/{name}")
}

/// Give what the guest waits for a little time. The result says how much.
fn pause() -> Duration {
    let begun = Instant::now();
    std::thread::sleep(POLL);

    begun.elapsed()
}

/// Copy an area of the memory of a program, unless it cannot be read. A page
/// whose contents the system does not give is left out. The program had not
/// touched it.
fn add_area(image: &mut Image, space: &AddressSpace, area: &Vma) -> Result<(), CaptureError> {
    if !area.perms.intersects(Perms::READ | Perms::EXEC) {
        return Ok(());
    }

    image
        .try_map_zero(area.start, area.len(), protection(area))
        .map_err(CaptureError::Memory)?;

    let mut page = [0; PAGE];

    for at in (area.start..area.end).step_by(PAGE) {
        // To read a page that the program has not touched through the
        // address space would take memory of the guest, which has little.
        let there = if space.is_resident(at) {
            space
                .read_raw(at, &mut page)
                .map_err(|error| CaptureError::Memory(error.to_string()))?;

            true
        } else if let Ok(there) = area.backing.fill_page(at - area.start, &mut page) {
            there
        } else {
            image.leave_out(at);
            false
        };

        // Nothing is there past the end of a mapped file.
        if there && page != [0; PAGE] {
            image.write(at, &page).expect("mapped above");
        }
    }

    Ok(())
}

fn protection(area: &Vma) -> Prot {
    Prot {
        write: area.perms.contains(Perms::WRITE),
        exec: area.perms.contains(Perms::EXEC),
    }
}

/// What a program has written, together with the status it ended with.
fn end(status: String, console: &CapturedConsole) -> Result<End, CaptureError> {
    Ok(End {
        status,
        stdout: written(console, OutputStream::Stdout)?,
        stderr: written(console, OutputStream::Stderr)?,
    })
}

/// What nobody has read yet of an output of a program.
fn written(console: &CapturedConsole, stream: OutputStream) -> Result<Vec<u8>, CaptureError> {
    let mut bytes = vec![0; CONSOLE];
    let count = console
        .drain(stream, &mut bytes)
        .map_err(|error| CaptureError::Io("console".into(), error))?;
    bytes.truncate(count);

    Ok(bytes)
}

/// The error for a program that has ended too early.
fn ended(end: &End) -> CaptureError {
    let text = String::from_utf8_lossy(&end.stderr);

    CaptureError::Ended(format!("{} {text}", end.status))
}

/// Pages that follow each other in memory: some with content, then some that
/// are zero, which a file leaves out.
struct Segment<'a> {
    start: u64,
    prot: Prot,
    content: Vec<&'a [u8; PAGE]>,
    zeros: u64,
}

impl Segment<'_> {
    fn end(&self) -> u64 {
        self.start + (self.content.len() as u64 + self.zeros) * PAGE as u64
    }
}

fn segments(image: &Image) -> Vec<Segment<'_>> {
    let mut segments: Vec<Segment> = Vec::new();

    for (at, prot, bytes) in image.pages() {
        let zero = bytes == &[0; PAGE];
        let follows = segments
            .last()
            .is_some_and(|last| last.end() == at && last.prot == prot && (zero || last.zeros == 0));

        if !follows {
            segments.push(Segment {
                start: at,
                prot,
                content: Vec::new(),
                zeros: 0,
            });
        }

        let segment = segments.last_mut().expect("there is one now");

        if zero {
            segment.zeros += 1;
        } else {
            segment.content.push(bytes);
        }
    }

    segments
}

/// An ELF file that [`load_elf`](crate::fixture::load_elf) turns back into the
/// same image. It is no program that an operating system could start.
///
/// The file has the pages that the image [holds](Image::hold), and notes where
/// the program had others, so that a replay can tell them from addresses that
/// nothing is at. The [environment](Image::environment) is not in it.
pub fn to_elf(image: &Image, entry: u64) -> Vec<u8> {
    const HEADER: usize = 64;
    const ENTRY: usize = 56;
    const PT_LOAD: u32 = 1;

    let segments = segments(image);
    let left_out = image.left_out();
    let count = segments.len() + left_out.len();
    let count_field = u16::try_from(count).expect("fewer than 65,536 segments");

    let mut file = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    let two = |file: &mut Vec<u8>, values: &[u16]| {
        file.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    };
    let four = |file: &mut Vec<u8>, values: &[u32]| {
        file.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    };
    let eight = |file: &mut Vec<u8>, values: &[u64]| {
        file.extend(values.iter().flat_map(|v| v.to_le_bytes()));
    };
    let machine = match image.isa().family() {
        Family::X86 => EM_X86_64,
        Family::Aarch64 => EM_AARCH64,
    };

    two(&mut file, &[ET_EXEC, machine]);
    four(&mut file, &[1]);
    eight(&mut file, &[entry, HEADER as u64, 0]);
    four(&mut file, &[0]);
    two(
        &mut file,
        &[HEADER as u16, ENTRY as u16, count_field, 64, 0, 0],
    );

    let mut offset = (HEADER + ENTRY * count).next_multiple_of(PAGE) as u64;

    for s in &segments {
        let in_file = (s.content.len() * PAGE) as u64;
        let in_memory = in_file + s.zeros * PAGE as u64;
        let flags = 4 | u32::from(s.prot.write) << 1 | u32::from(s.prot.exec);

        four(&mut file, &[PT_LOAD, flags]);
        eight(&mut file, &[offset, s.start, s.start]);
        eight(&mut file, &[in_file, in_memory, PAGE as u64]);
        offset += in_file;
    }

    for range in &left_out {
        four(&mut file, &[PT_LEFT_OUT, 0]);
        eight(&mut file, &[0, range.start, range.start]);
        eight(&mut file, &[0, range.end - range.start, PAGE as u64]);
    }

    file.resize(file.len().next_multiple_of(PAGE), 0);

    for page in segments.iter().flat_map(|segment| &segment.content) {
        file.extend_from_slice(&page[..]);
    }

    file
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::load_elf;
    use rax::user::mm::Backing;

    #[test]
    fn an_image_survives_the_file() {
        let mut image = Image::new();
        let page = PAGE as u64;
        image.map_zero(0, page, Prot::DATA);
        image.map_zero(0x40_0000, 9 * page, Prot::CODE);
        image.map_zero(0x40_9000, page, Prot::DATA);
        image.map_zero(0x7fff_ffff_e000, page, Prot::READ);
        for at in [0x40_0001, 0x40_1fff, 0x40_4000, 0x40_9000, 0x7fff_ffff_e123] {
            image.write(at, &[7]).unwrap();
        }
        let file = to_elf(&image, 0x40_0001);
        let again = load_elf(&file).unwrap();
        assert!(again.pages() == image.pages());
        // Two pages, one and one, the header, and the last one.
        assert_eq!(file.len(), 6 * PAGE);
        assert_eq!(goblin::elf::Elf::parse(&file).unwrap().entry, 0x40_0001);
    }

    /// Pages of zeros in front, alone between others, and at the end.
    #[test]
    fn single_pages_of_zeros_survive_the_file() {
        let mut image = Image::new();
        let page = PAGE as u64;
        image.map_zero(0x40_0000, 7 * page, Prot::DATA);
        for i in [1, 3, 4] {
            let at = 0x40_0000 + i * page;
            image.write(at + 5 * i, &[i as u8; 9]).unwrap();
        }
        let again = load_elf(&to_elf(&image, 0)).unwrap();
        assert!(again.pages() == image.pages());
    }

    /// The file has what the image holds and says where there was more.
    #[test]
    fn a_file_says_what_it_leaves_out() {
        let page = PAGE as u64;
        let start = 0x1_8000_0000;
        let mut image = Image::new();
        image.map_zero(0x40_0000, page, Prot::CODE);
        image
            .map_distant(start, 10 * page, Prot::READ, Backing::Anonymous)
            .unwrap();
        image.hold(start + 3 * page, 1).unwrap();
        image.write(start + 3 * page, &[7]).unwrap();

        let file = to_elf(&image, 0x40_0000);
        let again = load_elf(&file).unwrap();
        assert!(again.pages() == image.pages());

        let areas = again.left_out();
        assert_eq!(areas.len(), 1, "{areas:x?}");
        assert_eq!(areas[0], start..start + 10 * page);

        for (at, is_absent) in [
            (start - 1, false),
            (start, true),
            (start + 3 * page, false),
            (start + 10 * page - 1, true),
            (start + 10 * page, false),
        ] {
            assert_eq!(again.is_absent(at), is_absent, "{at:#x}");
        }

        // A second file is the same as the first.
        assert!(to_elf(&again, 0x40_0000) == file);

        // A page can be taken out later, too.
        let mut less = again.clone();
        less.leave_out(0x40_0000);
        assert!(!less.is_mapped(0x40_0000) && less.is_absent(0x40_0fff));
        assert_eq!(less.left_out()[0], 0x40_0000..0x40_1000);

        // The range is in the third program header, at 16 with its length at 40.
        let header = 64 + 2 * 56;

        for (field, value) in [(16, 1), (40, 0), (40, 5), (40, u64::MAX - 0xfff)] {
            let mut bad = file.clone();
            let at = header + field;
            bad[at..at + 8].copy_from_slice(&u64::to_le_bytes(value));
            assert!(load_elf(&bad).is_err(), "{value:#x} at {field}");
        }
    }

    #[test]
    fn a_missing_program_is_an_error() {
        let missing = Path::new("/nonexistent/program");
        let capture = Capture::new(missing, Vec::new(), 1, 1);
        assert!(matches!(capture, Err(CaptureError::Io(..))));

        let mut launch = Launch::new(Vec::new(), 1, 1);
        launch.files.insert("/library".into(), missing.into());
        let capture = Capture::launch_bytes(Path::new("other"), Vec::new(), &launch);
        assert!(matches!(capture, Err(CaptureError::Io(..))));
    }
}
