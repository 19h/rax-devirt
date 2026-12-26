//! Captures of macOS programs, in RAX's Darwin mode. Only a Mac has the dynamic
//! loader and the libraries that such a program needs.
//!
//! RAX places everything where the files say, without the random slide of a real
//! Mac. So the wanted address is the one that a disassembler shows. The random
//! numbers of the guest have a fixed seed. Its clocks are those of the host, and
//! the libraries read them while they start. So two captures of a program can
//! differ in such values.
//!
//! RAX's scheduler gives a thread its turn, handles what the thread wants from
//! the system, and could stop it at an address only with an exception that the
//! guest would see. So `Guest::run_threads` executes the instructions of the
//! program itself, on the same processors, and looks at each address before.
//! What is left for the scheduler are the instructions that need the system. A
//! thread arrives when the instruction at the address would be next, no signal
//! is left to deliver, and the page can be executed. Nothing in the guest is
//! different for it.
//!
//! Two things are missed. An address that a forked child reaches is not captured
//! there. And where the system itself sends a thread because of a signal or of
//! work in a queue, the scheduler executes the first instruction, so a capture
//! cannot stop at that one. It is in a system library, unless the program goes
//! around the libraries.
//!
//! All programs of a Mac have the same libraries in memory, several gigabytes in
//! one cache. The image of a capture refers to them, see
//! [`Image::hold`](crate::mem::Image::hold).

#[cfg(target_os = "macos")]
mod host;

/// The same for systems that have no such program.
#[cfg(not(target_os = "macos"))]
#[path = "macos/no_host.rs"]
mod host;

use super::{
    Access, Arrival, CONSOLE, CaptureError, End, Launch, PATIENCE, SLICE, add_area, end, ended,
    path_in_guest, pause, protection,
};
use crate::cpu::Cpu;
use crate::environment::{Environment, Signing};
use crate::exec::aarch64;
use crate::mem::{Image, Isa, PAGE};
use host::Session;
use rax::arm::ArmCpu;
use rax::user::console::CapturedConsole;
use rax::user::cpu::aarch64::A64Exit;
use rax::user::darwin::abi::DarwinAbi;
use rax::user::darwin::abi::tables::nr;
use rax::user::darwin::arch::DarwinCpu;
use rax::user::darwin::loader::ImageFile;
use rax::user::darwin::process::{Proc, Thread};
use rax::user::darwin::signal::timer;
use rax::user::darwin::{DarwinConfig, DarwinProcess, ExitStatus, RunStatus};
use rax::user::mm::{AddressSpace, Backing, Perms, Vma};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::time::{Duration, Instant};

/// Bytes of a page on a Mac.
const APPLE_PAGE: u64 = 4 * PAGE as u64;

/// A program that is about to execute the wanted address.
pub(super) struct Guest {
    process: DarwinProcess,
    /// The memory of the program that arrived. A process can start another
    /// program in its place, which has a memory of its own.
    space: AddressSpace,
    console: CapturedConsole,
    /// Threads that are about to execute an instruction that needs the system,
    /// each with the number of turns it had had by then.
    trapped: BTreeMap<u64, u64>,
    /// The thread that executed the last instruction.
    last: u64,
    executed: u64,
    /// Instructions that a child executes in a turn, or 0 if there is no child.
    child_slice: u64,
    /// What a program with access to the host needs besides.
    session: Option<Session>,
}

impl Guest {
    /// Start a program and let it run until it arrives.
    pub(super) fn start(
        program: &Path,
        bytes: Vec<u8>,
        launch: &Launch,
        patience: Duration,
    ) -> Result<(Guest, Arrival), CaptureError> {
        let mut guest = match launch.access {
            Access::Closed => Guest::closed(program, bytes, launch)?,
            Access::Host => Guest::open(program, bytes, launch)?,
        };
        let mut waited = Duration::ZERO;

        let cpu = loop {
            if guest.executed >= launch.limit {
                return Err(CaptureError::Limit);
            }

            if let Some(cpu) = guest.run_threads(launch.at, launch.limit) {
                break cpu;
            }

            let slice = guest.next_slice();

            match guest.turn(slice)? {
                RunStatus::BudgetExhausted => {}
                RunStatus::Complete(status) => return Err(ended(&guest.end(&status)?)),
                RunStatus::Blocked if waited < patience => waited += pause(),
                RunStatus::Blocked => return Err(CaptureError::Blocked(waited)),
                RunStatus::Cancelled => unreachable!("nothing cancels a turn"),
            }
        };

        guest.space = guest.process.proc.space.clone();
        let arrival = Arrival {
            cpu,
            image: guest.image()?,
            instructions: guest.executed,
        };

        Ok((guest, arrival))
    }

    fn closed(program: &Path, bytes: Vec<u8>, launch: &Launch) -> Result<Guest, CaptureError> {
        let path = path_in_guest(program);
        let console = console(launch)?;
        let files = launch.files()?;
        let mut config = DarwinConfig::embedded(
            path.clone(),
            launch.command_line(&path),
            launch.environment(),
            files.clone(),
            console.clone(),
        );
        config
            .select_native_runtime(&files)
            .map_err(|error| CaptureError::Start(format!("the libraries of this Mac: {error}")))?;

        Guest::new(config, ImageFile::new(bytes, path), console, None)
    }

    fn open(program: &Path, bytes: Vec<u8>, launch: &Launch) -> Result<Guest, CaptureError> {
        if !launch.files.is_empty() {
            let why = "a program with access to the host takes no supplied files";

            return Err(CaptureError::Start(why.into()));
        }

        let console = console(launch)?;
        let (session, mut config, image) = Session::start(program, bytes, launch)?;
        config.console = rax::user::console::Console::Captured(console.clone());

        Guest::new(config, image, console, Some(session))
    }

    fn new(
        mut config: DarwinConfig,
        image: ImageFile,
        console: CapturedConsole,
        session: Option<Session>,
    ) -> Result<Guest, CaptureError> {
        config.abi = Some(DarwinAbi::Arm64);

        let process = DarwinProcess::spawn(config, image)
            .map_err(|error| CaptureError::Start(error.to_string()))?;

        Ok(Guest {
            space: process.proc.space.clone(),
            process,
            console,
            trapped: BTreeMap::new(),
            last: 0,
            executed: 0,
            child_slice: 0,
            session,
        })
    }

    /// Let every thread execute the instructions of the program, one thread
    /// after the other. Each stops when it needs the system, when it has had its
    /// share, or when it arrives, which ends this with its registers.
    fn run_threads(&mut self, at: u64, limit: u64) -> Option<Cpu> {
        let proc = &self.process.proc;

        if proc.task.suspension.is_stopped() {
            return None;
        }

        // Only a system call changes the protection. Without permission to
        // execute, the program has a fault to come.
        let area = proc.space.vma_at(at);
        let can_arrive = area.is_some_and(|area| area.perms.contains(Perms::EXEC));
        let at = Some(at).filter(|at| can_arrive && at.is_multiple_of(4));

        let ready: Vec<u64> = proc
            .threads
            .values()
            .filter(|thread| is_in_program(proc, thread))
            .filter(|thread| self.trapped.get(&thread.tid) != Some(&thread.mach.csw))
            .map(|thread| thread.tid)
            .collect();

        for tid in ready {
            let threads = &mut self.process.proc.threads;
            let mut thread = threads.remove(&tid).expect("it was in the list");
            let budget = limit.saturating_sub(self.executed).min(SLICE);
            let found = self.run_thread(&mut thread, at, budget);
            self.process.proc.threads.insert(tid, thread);

            if found.is_some() {
                return found;
            }
        }

        None
    }

    fn run_thread(&mut self, thread: &mut Thread, at: Option<u64>, budget: u64) -> Option<Cpu> {
        let cpu = arm64(&mut thread.cpu);

        // Whatever ran in between can have written where this one looks.
        if self.last != thread.tid {
            cpu.core_mut().clear_exclusive_monitor();
        }

        self.last = thread.tid;

        let begun = Instant::now();
        let before = cpu.core().instruction_count();
        let mut arrived = false;
        let exit = cpu.run_observed_pc(budget, |_, pc, _| {
            arrived = at == Some(pc);

            if arrived {
                return Err("arrived".into());
            }

            Ok(())
        });
        self.executed += cpu.core().instruction_count() - before;

        if arrived {
            return Some(aarch64::state(cpu.core()));
        }

        match exit {
            // The next instruction can be the one, and nobody has looked.
            A64Exit::Yield if at == Some(cpu.pc()) => return Some(aarch64::state(cpu.core())),
            A64Exit::Yield => {}
            // The scheduler executes the instruction again, and counts it.
            A64Exit::Svc { pc, .. } => {
                cpu.core_mut().set_pc(pc);
                self.executed -= 1;
                self.trapped.insert(thread.tid, thread.mach.csw);
            }
            _ => {
                self.trapped.insert(thread.tid, thread.mach.csw);
            }
        }

        let nanoseconds = begun.elapsed().as_nanos() as u64;
        thread.mach.user_ns += nanoseconds;
        timer::charge(&mut self.process.proc, thread, nanoseconds, 0);

        None
    }

    /// How many instructions the scheduler may execute in its next turn. One is
    /// enough to enter the system, and no other is executed there that could be
    /// the wanted one.
    ///
    /// A child of the program inherits the number for all its turns. So for the
    /// call that makes one it is larger, if there is only this thread and no
    /// signal of a timer can come before the call.
    fn next_slice(&mut self) -> u64 {
        const NEW_PROCESS: [u32; 2] = [nr::FORK, nr::POSIX_SPAWN];

        let proc = &mut self.process.proc;
        let is_alone = proc.threads.len() == 1 && proc.itimers.real_at.is_none();
        let mut slice = 1;

        for (tid, thread) in &mut proc.threads {
            let number = arm64(&mut thread.cpu).core().get_x(16) as u32;
            let is_next = self.trapped.get(tid) == Some(&thread.mach.csw);

            if is_next && NEW_PROCESS.contains(&number) {
                slice = if is_alone { SLICE } else { 1 };
                self.child_slice = self.child_slice.max(slice);
            }
        }

        slice
    }

    /// Give the scheduler one turn, in which a thread executes `slice`
    /// instructions at most.
    fn turn(&mut self, slice: u64) -> Result<RunStatus, CaptureError> {
        let before = Turns::of(&mut self.process.proc);
        self.process.proc.config.slice_insns = slice;
        let status = self.process.run_slice(1, &AtomicBool::new(false));

        if self.session.as_ref().is_some_and(Session::is_child) {
            self.run_child();
        }

        if let Some(session) = &self.session {
            session.pass_on(&self.console)?;
        }

        if status == RunStatus::Blocked {
            return Ok(status);
        }

        let after = Turns::of(&mut self.process.proc);

        match before.progress(&after) {
            Some((tid, executed)) => {
                self.last = tid;
                self.executed += executed;
            }
            None => self.executed += self.child_slice,
        }

        Ok(status)
    }

    /// This process is one that the program has forked. Do what the program
    /// does from here on, and end like it.
    fn run_child(&mut self) -> ! {
        if let Some(session) = &mut self.session {
            session.enter_child();
        }

        let status = loop {
            match self.turn(SLICE) {
                Ok(RunStatus::Complete(status)) => break Ok(status),
                Ok(RunStatus::Blocked) => {
                    pause();
                }
                Ok(_) => {}
                Err(error) => break Err(error),
            }
        };

        Session::exit_like(status)
    }

    /// Let the program run to its end, for which it may wait for a minute in
    /// all. After that, `image` also has the parts of the libraries that the
    /// program has used.
    pub(super) fn finish(&mut self, image: &mut Image) -> Result<End, CaptureError> {
        let status = self.run_to_end();
        hold_used(image, &self.space);

        self.end(&status?)
    }

    fn run_to_end(&mut self) -> Result<ExitStatus, CaptureError> {
        let mut waited = Duration::ZERO;

        loop {
            match self.turn(SLICE)? {
                RunStatus::Complete(status) => return Ok(status),
                RunStatus::BudgetExhausted => {}
                RunStatus::Blocked if waited < PATIENCE => waited += pause(),
                RunStatus::Blocked => return Err(CaptureError::Endless(waited)),
                RunStatus::Cancelled => unreachable!("nothing cancels a turn"),
            }
        }
    }

    fn end(&self, status: &ExitStatus) -> Result<End, CaptureError> {
        let status = match status {
            // The program can give more bits than its parent sees.
            ExitStatus::Exited(code) => format!("exit code {}", code & 0xff),
            other => other.to_string(),
        };

        match &self.session {
            Some(session) => session.end(status),
            None => end(status, &self.console),
        }
    }

    /// The memory of the program and the rules that it runs by.
    fn image(&mut self) -> Result<Image, CaptureError> {
        let proc = &mut self.process.proc;
        let thread = proc.threads.get_mut(&self.last).expect("it has arrived");
        let keys = aarch64::keys(arm64(&mut thread.cpu).core());

        let mut image = Image::for_isa(Isa::Aarch64);
        image.set_environment(Environment {
            keys,
            ..Environment::apple(Signing::Off)
        });

        for area in proc.space.vma_snapshot() {
            if is_library(proc, &area) {
                add_library(&mut image, &proc.space, &area)?;
            } else {
                add_area(&mut image, &proc.space, &area)?;
            }
        }

        Ok(image)
    }
}

fn console(launch: &Launch) -> Result<CapturedConsole, CaptureError> {
    CapturedConsole::new(launch.input.clone(), CONSOLE)
        .map_err(|error| CaptureError::Io("console".into(), error))
}

/// The processor of a thread of a program for Apple's processors.
fn arm64(cpu: &mut DarwinCpu) -> &mut rax::user::cpu::aarch64::A64UserCpu {
    match cpu {
        DarwinCpu::Arm64(cpu) => cpu,
        DarwinCpu::X86_64(_) => unreachable!("only arm64 programs are started"),
    }
}

/// Whether a thread executes instructions of the program next. Otherwise it
/// waits, or the system has something to do for it first.
fn is_in_program(proc: &Proc, thread: &Thread) -> bool {
    let has_ended_or_waits = thread.exited || thread.woken || thread.wait.is_some();
    let is_stopped = thread.mach.suspend_count != 0 || thread.mach.exception.is_some();
    let has_signal = thread.sig.pending & !thread.sig.mask != 0;
    let is_guarded = thread.mach.guard_ast.is_some();
    let queue = proc.wq.threads.get(&thread.tid);
    let has_new_work = queue.is_some_and(|thread| thread.pending.is_some());

    !(has_ended_or_waits || is_stopped || has_signal || is_guarded || has_new_work)
}

/// For each thread, how many turns it has had and how many instructions it has
/// executed.
struct Turns(BTreeMap<u64, (u64, u64)>);

impl Turns {
    fn of(proc: &mut Proc) -> Turns {
        let counts = proc.threads.iter_mut().map(|(&tid, thread)| {
            let executed = arm64(&mut thread.cpu).core().instruction_count();

            (tid, (thread.mach.csw, executed))
        });

        Turns(counts.collect())
    }

    /// The thread that had the turn between the two, and what it has executed. A
    /// thread that has ended by then, or has started another program, has
    /// executed the instruction that did it. There is no answer if the turn was
    /// that of a child, or only work of the system.
    fn progress(&self, after: &Turns) -> Option<(u64, u64)> {
        self.0.iter().find_map(|(&tid, &(turns, executed))| {
            let Some(&(turns_after, executed_after)) = after.0.get(&tid) else {
                return Some((tid, 1));
            };

            (turns != turns_after).then(|| (tid, executed_after.saturating_sub(executed)))
        })
    }
}

/// Whether an area belongs to the libraries that all programs share, and will
/// not change behind the image.
fn is_library(proc: &Proc, area: &Vma) -> bool {
    let is_fixed = matches!(area.backing, Backing::Source { .. } | Backing::Anonymous);
    let is_readable = area.perms.intersects(Perms::READ | Perms::EXEC);
    let Some(region) = proc.shared_region.as_ref() else {
        return false;
    };
    let is_shared = region
        .mappings
        .iter()
        .any(|&(start, len)| start <= area.start && area.end <= start + len);

    is_fixed && is_readable && is_shared
}

/// Refer to an area of the libraries, and copy what the program has used of it.
fn add_library(image: &mut Image, space: &AddressSpace, area: &Vma) -> Result<(), CaptureError> {
    let backing = area.backing.clone();
    image
        .map_distant(area.start, area.len(), protection(area), backing)
        .map_err(CaptureError::Memory)?;

    let mut bytes = [0; PAGE];

    for at in used(space, area.start, area.end) {
        // Nothing is there past the end of the file.
        if image.hold(at, 1).is_err() || !space.is_resident(at) {
            continue;
        }

        space
            .read_raw(at, &mut bytes)
            .map_err(|error| CaptureError::Memory(error.to_string()))?;
        image.write(at, &bytes).expect("it is held");
    }

    Ok(())
}

/// Hold what the program has used of the libraries since the capture. The pages
/// are as they were then, because they were not used before.
fn hold_used(image: &mut Image, space: &AddressSpace) {
    let ranges: Vec<_> = image
        .distant_ranges()
        .iter()
        .map(|range| range.pages())
        .collect();

    for range in ranges {
        let (start, end) = (range.start * PAGE as u64, range.end * PAGE as u64);

        for at in used(space, start, end) {
            // Past the end of the file there is nothing to hold.
            let _nothing = image.hold(at, 1);
        }
    }
}

/// The addresses of the pages that a program has used in a range. If it has used
/// a part of what is one page on a Mac, all of that counts.
fn used(space: &AddressSpace, start: u64, end: u64) -> impl Iterator<Item = u64> {
    let parts = move |at: u64| (at..end.min(at + APPLE_PAGE)).step_by(PAGE);

    (start..end)
        .step_by(APPLE_PAGE as usize)
        .filter(move |&at| parts(at).any(|part| space.is_resident(part)))
        .flat_map(parts)
}
