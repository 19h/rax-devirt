//! The state of a whole Linux program at the moment it reaches an address.
//!
//! A packed program restores its code while it starts, so there is nothing in
//! the file to begin a replay with. Here RAX's Linux mode runs the program from
//! its first instruction, dynamic loader and all, until a thread is about to
//! execute the wanted address. All memory and the registers of that thread can
//! then be written to a file that a [fixture](crate::fixture) starts from.
//!
//! The guest is closed off: it sees the installed libraries of this computer
//! read-only and its standard input, and has no other access to the host. Its
//! time stamp counter advances with the instructions and its random numbers
//! have a fixed seed. So the same program, input and libraries give the same
//! capture, unless the program asks for the time of day or for the processor
//! time it has used, or sets a timeout. Those are the host's and differ each
//! time.
//!
//! A computer without Linux has no libraries for the guest. There a program
//! has to be linked statically.
//!
//! `Trap` stops a thread with the first debug register of the processor that
//! RAX emulates, and takes back the SIGTRAP that follows. So a thread arrives
//! when the instruction at the address would be next: its last system call has
//! returned, no signal is left to deliver, and the page can be executed. The
//! guest cannot notice, because a closed guest has no ptrace to look at the
//! register with. Two things are missed. Only the threads of the program itself
//! have the register, so an address that a forked child reaches is not
//! captured there. And as on a real processor it does not stop an x86 thread
//! that comes from an IRET that sets RF, or from an instruction that loads SS.
//!
//! RAX's AArch64 processor does not put what it executes on the clock, so
//! `Meter` does that after each turn. The counter of such a guest stands still
//! during a turn. What a forked child executes cannot be seen from here: each
//! turn of one is counted as if it had been as long as a turn can be.

use crate::cpu::Cpu;
use crate::exec::{aarch64, x86};
use crate::mem::{Image, Isa, PAGE, Prot};
use crate::micro::Family;
use goblin::elf::header::{EM_AARCH64, EM_X86_64, ET_EXEC};
use rax::arm::{AArch64Cpu, ArmCpu};
use rax::cpu::{CpuState, VCpu};
use rax::timing::{ClockMode, TimingContext};
use rax::user::console::{CapturedConsole, Console, OutputStream};
use rax::user::cpu::x86_64::X86UserCpu;
use rax::user::linux::arch::GuestCpu;
use rax::user::linux::loader::ImageFile;
use rax::user::linux::process::Thread;
use rax::user::linux::signal::SIGTRAP;
use rax::user::linux::signal::code::TRAP_HWBKPT;
use rax::user::linux::signal::deliver::recalc_sigpending;
use rax::user::linux::signal::frame::FaultState;
use rax::user::linux::{ExitStatus, LinuxConfig, LinuxProcess, RunStatus};
use rax::user::mm::{AddressSpace, Perms};
use rax::user::supplied_fs::Files;
use sha2::{Digest, Sha256};
use std::ops::ControlFlow;
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::AtomicBool;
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

/// A program that is about to execute an address.
pub struct Capture {
    process: LinuxProcess,
    meter: Meter,
    console: CapturedConsole,
    /// Hash of the original file handed to RAX, before startup.
    pub program_sha256: String,
    pub cpu: Cpu,
    /// Everything that is mapped and can be read.
    pub image: Image,
    /// How many instructions the program and its children had executed. For an
    /// AArch64 program that had children, ended threads or started itself
    /// again this is an upper bound.
    pub instructions: u64,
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
        let bytes = std::fs::read(program)
            .map_err(|error| CaptureError::Io(program.display().to_string(), error))?;

        Self::from_bytes(program, bytes, input, at, limit)
    }

    /// Start a Linux ELF already in memory, with the same limits as
    /// [`Self::new`]. The last component of `program` supplies the guest
    /// executable name and `argv[0]`. The host path is never opened.
    pub fn from_bytes(
        program: &Path,
        bytes: Vec<u8>,
        input: Vec<u8>,
        at: u64,
        limit: u64,
    ) -> Result<Capture, CaptureError> {
        Self::patient(program, bytes, input, at, limit, PATIENCE)
    }

    fn patient(
        program: &Path,
        bytes: Vec<u8>,
        input: Vec<u8>,
        at: u64,
        limit: u64,
        patience: Duration,
    ) -> Result<Capture, CaptureError> {
        let start = |e: &dyn std::fmt::Display| CaptureError::Start(e.to_string());
        let program_sha256 = crate::fixture::hex(&Sha256::digest(&bytes));
        let name = program.file_name().unwrap_or_default().to_string_lossy();
        let path = format!("/{name}");
        let argv = vec![path.clone().into_bytes()];

        let mut config = LinuxConfig::embedded(path.clone(), argv, Vec::new(), input, CONSOLE)
            .map_err(|e| start(&e))?;

        if cfg!(target_os = "linux") {
            config
                .select_native_runtime(&Files::default())
                .map_err(|e| start(&e))?;
        }

        let Console::Captured(console) = config.console.clone() else {
            unreachable!("a closed guest has a captured console");
        };

        let clock = Arc::new(TimingContext::with_mode(ClockMode::Retired));
        let mut guest = {
            let _clock = clock.enter();

            LinuxProcess::spawn(config, ImageFile::new(bytes, path)).map_err(|e| start(&e))?
        };

        let readable = matches!(
            guest.threads[0].cpu,
            GuestCpu::X86_64(_) | GuestCpu::Aarch64(_)
        );

        if !readable {
            return Err(start(&"it is not for x86-64, i386 or AArch64"));
        }

        let trap = Trap { at };
        let mut meter = Meter::new(Arc::clone(&clock));
        let mut waited = Duration::ZERO;
        let cpu = loop {
            let left = limit.saturating_sub(meter.executed());

            if left == 0 {
                return Err(CaptureError::Limit);
            }

            let _clock = clock.enter();
            let status = match trap.turn(&mut guest, &mut meter, left.min(SLICE)) {
                ControlFlow::Break(cpu) => break cpu,
                ControlFlow::Continue(status) => status,
            };

            match status {
                RunStatus::BudgetExhausted => {}
                RunStatus::Complete(status) => {
                    let end = end(&status, &console)?;
                    let text = String::from_utf8_lossy(&end.stderr).into_owned();

                    return Err(CaptureError::Ended(format!("{} {text}", end.status)));
                }
                RunStatus::Blocked if waited < patience => waited += pause(),
                RunStatus::Blocked => return Err(CaptureError::Blocked(waited)),
                RunStatus::Cancelled => unreachable!("nothing cancels a turn"),
            }
        };

        let instructions = meter.executed();
        trap.set(&mut guest, false);
        guest.state.config.slice_insns = SLICE;
        let image = image(guest.space(), cpu.family)?;

        Ok(Capture {
            program_sha256,
            process: guest,
            meter,
            console,
            cpu,
            image,
            instructions,
        })
    }

    /// Let the program run to its end. An AArch64 program may wait for a
    /// minute in all until then.
    pub fn finish(mut self) -> Result<End, CaptureError> {
        let clock = Arc::clone(&self.meter.clock);
        let _clock = clock.enter();
        let status = match self.cpu.family {
            Family::X86 => self.process.run(),
            Family::Aarch64 => self.meter.run_to_end(&mut self.process, PATIENCE)?,
        };

        end(&status, &self.console)
    }
}

/// Give what the guest waits for a little time. The result says how much.
fn pause() -> Duration {
    let begun = Instant::now();
    std::thread::sleep(POLL);

    begun.elapsed()
}

/// Keeps the clock of the guest, which tells how much it has executed.
struct Meter {
    clock: Arc<TimingContext>,
    /// The program has had a child, which may take turns that nothing in the
    /// program itself shows.
    forked: bool,
}

impl Meter {
    fn new(clock: Arc<TimingContext>) -> Meter {
        Meter {
            clock,
            forked: false,
        }
    }

    fn executed(&self) -> u64 {
        self.clock.retirement_count().expect("a clock that counts")
    }

    /// Give the guest one turn. The clock then has what it executed.
    fn turn(&mut self, guest: &mut LinuxProcess) -> RunStatus {
        let before = counts(guest);
        let status = guest.run_slice(1, &AtomicBool::new(false));
        self.forked |= !guest.state.children.list.is_empty();

        // RAX's x86 processor has advanced the clock itself.
        if before.is_empty() || status == RunStatus::Blocked {
            return status;
        }

        let after = counts(guest);
        let executed = self.progress(&before, &after).unwrap_or(SLICE);
        self.clock
            .advance_retired(executed)
            .expect("a clock that counts");

        status
    }

    /// What the threads of the program have executed between two counts. There
    /// is no answer if a thread has ended or has begun another program, or if
    /// the turn may have been a child's.
    fn progress(&self, before: &[(i32, u64)], after: &[(i32, u64)]) -> Option<u64> {
        let mut executed = 0;

        for (tid, count) in before {
            let (_, now) = after.iter().find(|(other, _)| other == tid)?;
            executed += now.checked_sub(*count)?;
        }

        let elsewhere = self.forked && executed == 0;

        (!elsewhere).then_some(executed)
    }

    /// Let an AArch64 program run to its end, turn by turn for the clock.
    fn run_to_end(
        &mut self,
        guest: &mut LinuxProcess,
        patience: Duration,
    ) -> Result<ExitStatus, CaptureError> {
        let mut waited = Duration::ZERO;

        loop {
            match self.turn(guest) {
                RunStatus::Complete(status) => return Ok(status),
                RunStatus::BudgetExhausted => {}
                RunStatus::Blocked if waited < patience => waited += pause(),
                RunStatus::Blocked => return Err(CaptureError::Endless(waited)),
                RunStatus::Cancelled => unreachable!("nothing cancels a turn"),
            }
        }
    }
}

/// How many instructions each AArch64 thread has executed, by its number.
fn counts(guest: &LinuxProcess) -> Vec<(i32, u64)> {
    let count = |thread: &Thread| match &thread.cpu {
        GuestCpu::Aarch64(cpu) => Some((thread.tid, cpu.core().instruction_count())),
        _ => None,
    };

    guest.threads.iter().filter_map(count).collect()
}

/// Stops a thread that is about to execute an address, with debug register 0
/// of an x86 processor or breakpoint register 0 of an AArch64 one.
struct Trap {
    at: u64,
}

/// What the stop changes in a thread, as it was before the turn.
struct Before {
    tid: i32,
    fault: FaultState,
    sigmask: u64,
    /// A SIGTRAP of the program's own was waiting.
    pending: bool,
}

/// RFLAGS.RF. The processor sets it with a fault, and the debug register does
/// not stop a thread that has it. The next instruction clears it.
const RESUME: u64 = 1 << 16;

/// The control register of an AArch64 breakpoint that is on, for all four
/// bytes of an instruction of a program (E, PMC = EL0 and BAS).
const BREAKPOINT: u64 = 0x1e5;

/// SIGTRAP in a set of signals.
const TRAP: u64 = 1 << (SIGTRAP - 1);

impl Trap {
    /// Set the debug register in every thread, or clear it. New threads and
    /// a program that execve starts do not have it yet.
    fn set(&self, guest: &mut LinuxProcess, on: bool) {
        for thread in &mut guest.threads {
            match &mut thread.cpu {
                GuestCpu::X86_64(cpu) => self.set_x86(cpu, on),
                GuestCpu::Aarch64(cpu) => self.set_aarch64(cpu.core_mut(), on),
                _ => {}
            }
        }
    }

    fn set_x86(&self, cpu: &mut X86UserCpu, on: bool) {
        let vcpu = cpu.vcpu_mut();
        // The return from the handler of a fault sets RF.
        if on && vcpu.user_regs().rip == self.at {
            vcpu.set_user_rflags(vcpu.user_rflags() & !RESUME);
        }
        let Ok(CpuState::X86_64(mut state)) = vcpu.get_state() else {
            unreachable!("an x86-64 processor has such a state");
        };
        let want = (self.at, state.sregs.dr7 & !1 | u64::from(on));
        if (state.sregs.dr0, state.sregs.dr7) != want {
            (state.sregs.dr0, state.sregs.dr7) = want;
            let state = CpuState::X86_64(state);
            vcpu.set_state(&state).expect("its own state");
        }
    }

    fn set_aarch64(&self, core: &mut AArch64Cpu, on: bool) {
        // No instruction is between two multiples of four, and the register
        // would stop a thread at the one before the address.
        let on = on && self.at.is_multiple_of(4);
        let mut registers = core.user_debug_registers();
        let value = &mut registers.breakpoint_value[0];
        let control = &mut registers.breakpoint_control[0];
        let want = (self.at, if on { BREAKPOINT } else { 0 });

        if (*value, *control) != want {
            (*value, *control) = want;
            core.set_user_debug_registers(registers);
        }
    }

    /// Give the guest one turn, which ends with a system call or after `slice`
    /// instructions. If a thread arrives, the result breaks with its registers,
    /// and nothing is left of the stop.
    fn turn(
        &self,
        guest: &mut LinuxProcess,
        meter: &mut Meter,
        slice: u64,
    ) -> ControlFlow<Cpu, RunStatus> {
        // Only a system call changes the protection, and it ends the turn.
        // Without permission to execute, the program has a fault to come.
        let area = guest.space().vma_at(self.at);
        let on = area.is_some_and(|area| area.perms.contains(Perms::EXEC));
        self.set(guest, on);
        // A handler starts in a turn of its own, because it changes the mask
        // that `Before` keeps. The turn would begin with the signals of timers
        // that have run out, so they are sent now.
        guest.collect_async(None);
        let mut awake = guest.threads.iter().filter(|t| t.blocked.is_none());
        let signal = awake.any(|t| t.sigpending);
        guest.state.config.slice_insns = if signal { 0 } else { slice };

        let before: Vec<Before> = guest.threads.iter().map(Before::new).collect();
        let action = guest.state.sigactions[SIGTRAP as usize - 1];
        let status = meter.turn(guest);
        // A new thread has not run yet.
        let stopped = guest.threads.iter_mut().find_map(|thread| {
            let was = before.iter().find(|b| b.tid == thread.tid)?;

            (on && self.stopped(thread, was)).then_some((thread, was))
        });
        let Some((thread, was)) = stopped else {
            return ControlFlow::Continue(status);
        };
        let found = registers(&mut thread.cpu);
        thread.fault = was.fault;
        thread.sigmask |= was.sigmask & TRAP;
        if !was.pending {
            thread.pending.flush(TRAP);
        }
        guest.state.sigactions[SIGTRAP as usize - 1] = action;
        thread.sigpending = recalc_sigpending(&guest.state, thread);
        ControlFlow::Break(found)
    }

    /// Whether the debug register has stopped the thread in the last turn.
    ///
    /// On x86 the SIGTRAP of a single step has the same number, but does not
    /// set RF. The return from a handler can set RF, but sends no SIGTRAP.
    fn stopped(&self, thread: &Thread, was: &Before) -> bool {
        const DEBUG: u64 = 1;

        if thread.cpu.pc() != self.at || !thread.pending.contains(SIGTRAP) {
            return false;
        }

        match &thread.cpu {
            GuestCpu::X86_64(cpu) => {
                cpu.vcpu().user_rflags() & RESUME != 0 && thread.fault.trap_nr == DEBUG
            }
            GuestCpu::Aarch64(_) => hit_breakpoint(thread, was),
            _ => false,
        }
    }
}

/// Whether the SIGTRAP that waits for an AArch64 thread is that of the
/// breakpoint and not one that the program has sent itself. After a system
/// call it is the program's, whatever the program has written into it.
///
/// If one of the program's own was waiting, blocked, there is no second one,
/// and the breakpoint only unblocks it. The return from a handler could do so
/// too. Then the program would be at the address and about to be killed, and is
/// captured there.
fn hit_breakpoint(thread: &Thread, was: &Before) -> bool {
    if thread.syscall.is_some() {
        return false;
    }

    if was.pending {
        return was.sigmask & TRAP != 0 && thread.sigmask & TRAP == 0;
    }

    thread
        .pending
        .records()
        .any(|info| info.signo == SIGTRAP && info.code == TRAP_HWBKPT)
}

/// The registers of a thread that was stopped, without a trace of the stop.
fn registers(cpu: &mut GuestCpu) -> Cpu {
    match cpu {
        GuestCpu::X86_64(cpu) => {
            let flags = cpu.vcpu().user_rflags() & !RESUME;
            cpu.vcpu_mut().set_user_rflags(flags);

            x86::state(cpu)
        }
        GuestCpu::Aarch64(cpu) => aarch64::state(cpu.core()),
        _ => unreachable!("it was stopped by its debug register"),
    }
}

impl Before {
    fn new(thread: &Thread) -> Before {
        Before {
            tid: thread.tid,
            fault: thread.fault,
            sigmask: thread.sigmask,
            pending: thread.pending.contains(SIGTRAP),
        }
    }
}

fn image(space: &AddressSpace, family: Family) -> Result<Image, CaptureError> {
    let mut image = match family {
        Family::X86 => Image::new(),
        Family::Aarch64 => Image::for_isa(Isa::Aarch64),
    };
    let mut page = [0; PAGE];
    for area in space.vma_snapshot() {
        if !area.perms.intersects(Perms::READ | Perms::EXEC) {
            continue;
        }
        let prot = Prot {
            write: area.perms.contains(Perms::WRITE),
            exec: area.perms.contains(Perms::EXEC),
        };
        image
            .try_map_zero(area.start, area.len(), prot)
            .map_err(CaptureError::Memory)?;
        for at in (area.start..area.end).step_by(PAGE) {
            let failed = |e: &dyn std::fmt::Display| CaptureError::Memory(e.to_string());
            // To read a page that the program has not touched through the
            // address space would take memory of the guest, which has little.
            let there = if space.is_resident(at) {
                space.read_raw(at, &mut page).map_err(|e| failed(&e))?;
                true
            } else {
                let source = area.backing.fill_page(at - area.start, &mut page);
                source.map_err(|e| failed(&e))?
            };
            // Nothing is there past the end of a mapped file.
            if there && page != [0; PAGE] {
                image.write(at, &page).expect("mapped above");
            }
        }
    }
    Ok(image)
}

fn end(status: &ExitStatus, console: &CapturedConsole) -> Result<End, CaptureError> {
    let read = |stream| {
        let mut bytes = vec![0; CONSOLE];
        let n = console
            .drain(stream, &mut bytes)
            .map_err(|e| CaptureError::Io("console".into(), e))?;
        bytes.truncate(n);
        Ok(bytes)
    };
    Ok(End {
        status: match status {
            // The program can give more bits than its parent sees.
            ExitStatus::Exited(code) => format!("exit code {}", code & 0xff),
            other => other.to_string(),
        },
        stdout: read(OutputStream::Stdout)?,
        stderr: read(OutputStream::Stderr)?,
    })
}

/// An ELF file that [`load_elf`](crate::fixture::load_elf) turns back into the
/// same image. It is no program that an operating system could start.
pub fn to_elf(image: &Image, entry: u64) -> Vec<u8> {
    /// Pages that follow each other in memory: some with content, then some
    /// that are zero, which the file leaves out.
    struct Segment<'a> {
        start: u64,
        prot: Prot,
        content: Vec<&'a [u8; PAGE]>,
        zeros: u64,
    }
    let mut segments: Vec<Segment> = Vec::new();
    for (at, prot, bytes) in image.pages() {
        let zero = bytes == &[0; PAGE];
        let follows = segments.last_mut().filter(|s| {
            s.start + (s.content.len() as u64 + s.zeros) * PAGE as u64 == at
                && s.prot == prot
                && (zero || s.zeros == 0)
        });
        let segment = match follows {
            Some(segment) => segment,
            None => {
                segments.push(Segment {
                    start: at,
                    prot,
                    content: Vec::new(),
                    zeros: 0,
                });
                segments.last_mut().unwrap()
            }
        };
        match zero {
            true => segment.zeros += 1,
            false => segment.content.push(bytes),
        }
    }
    const HEADER: usize = 64;
    const ENTRY: usize = 56;
    let count = u16::try_from(segments.len()).expect("fewer than 65,536 segments");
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
    two(&mut file, &[HEADER as u16, ENTRY as u16, count, 64, 0, 0]);
    let mut offset = (HEADER + ENTRY * segments.len()).next_multiple_of(PAGE) as u64;
    for s in &segments {
        let in_file = (s.content.len() * PAGE) as u64;
        let in_memory = in_file + s.zeros * PAGE as u64;
        let flags = 4 | u32::from(s.prot.write) << 1 | u32::from(s.prot.exec);
        four(&mut file, &[1, flags]); // to be loaded
        eight(&mut file, &[offset, s.start, s.start]);
        eight(&mut file, &[in_file, in_memory, PAGE as u64]);
        offset += in_file;
    }
    file.resize(file.len().next_multiple_of(PAGE), 0);
    for s in &segments {
        for page in &s.content {
            file.extend_from_slice(&page[..]);
        }
    }
    file
}

#[cfg(test)]
mod aarch64_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::load_elf;
    use crate::micro::Reg;
    use rax::user::linux::embedding::PID;
    use rax::user::linux::signal::{SIGALRM, SIGSEGV, SIGUSR1};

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

    #[test]
    fn a_missing_program_is_an_error() {
        let missing = Path::new("/nonexistent/program");
        let capture = Capture::new(missing, Vec::new(), 1, 1);
        assert!(matches!(capture, Err(CaptureError::Io(..))));
    }

    /// RAX can also run programs for processors that devirt has no state for.
    #[test]
    fn a_program_for_another_processor_is_refused() {
        const EM_RISCV: u8 = 243;
        let mut image = Image::new();
        image.map_zero(ENTRY, PAGE as u64, Prot::CODE);
        let mut file = to_elf(&image, ENTRY);
        file[18] = EM_RISCV;

        let capture = Capture::from_bytes(Path::new("other"), file, Vec::new(), ENTRY, SLICE);

        assert!(matches!(capture, Err(CaptureError::Start(_))));
    }

    /// Where the first instruction of every program below is.
    pub(super) const ENTRY: u64 = 0x40_0000;

    /// Capture a program that consists of pieces of code at addresses. All its
    /// memory can be read, written and executed.
    fn capture<Code: AsRef<[u8]>>(
        name: &str,
        code: &[(u64, Code)],
        at: u64,
    ) -> Result<Capture, CaptureError> {
        impatient(name, code, at, PATIENCE)
    }

    fn impatient<Code: AsRef<[u8]>>(
        name: &str,
        code: &[(u64, Code)],
        at: u64,
        patience: Duration,
    ) -> Result<Capture, CaptureError> {
        capture_in(Isa::X86_64, name, code, at, patience)
    }

    pub(super) fn capture_in<Code: AsRef<[u8]>>(
        isa: Isa,
        name: &str,
        code: &[(u64, Code)],
        at: u64,
        patience: Duration,
    ) -> Result<Capture, CaptureError> {
        let mut image = Image::for_isa(isa);
        let all = Prot {
            write: true,
            exec: true,
        };
        image.map_zero(ENTRY, 3 * PAGE as u64, all);

        for (at, bytes) in code {
            image.write(*at, bytes.as_ref()).unwrap();
        }

        let file = format!("devirt-capture-{}-{name}-{at:x}", std::process::id());
        let program = Path::new(&file);
        let bytes = to_elf(&image, ENTRY);

        Capture::patient(program, bytes, Vec::new(), at, 10 * SLICE, patience)
    }

    /// Calls 0x401010 three times, which calls 0x401000. They add 2 and 5 to
    /// the exit code.
    const CALLS: [(u64, &[u8]); 3] = [
        (
            ENTRY,
            &[
                0xb9, 3, 0, 0, 0, // mov ecx, 3
                0x31, 0xdb, // xor ebx, ebx
                0xe8, 0x04, 0x10, 0, 0, // call 0x401010
                0xff, 0xc9, // dec ecx
                0x75, 0xf7, // jnz to the call
                0x89, 0xdf, // mov edi, ebx
                0xb8, 0xe7, 0, 0, 0, // mov eax, 231 (exit_group)
                0x0f, 0x05, // syscall
            ],
        ),
        (0x40_1000, &[0x83, 0xc3, 5, 0xc3]), // add ebx, 5; ret
        (
            0x40_1010,
            &[
                0xe8, 0xeb, 0xff, 0xff, 0xff, // call 0x401000
                0x83, 0xc3, 2,    // add ebx, 2
                0xc3, // ret
            ],
        ),
    ];

    #[test]
    fn the_first_visit_is_captured_and_the_program_goes_on() {
        // The address, and rbx, rcx and the top of the stack there.
        for (at, rbx, rcx, top) in [
            (0x40_0007, 0, 3, None),
            (0x40_1000, 0, 3, Some(0x40_1015)),
            (0x40_1010, 0, 3, Some(0x40_000c)),
            (0x40_1015, 5, 3, Some(0x40_000c)),
            (0x40_000c, 7, 3, None),
            (0x40_0010, 21, 0, None),
        ] {
            let capture = capture("calls", &CALLS, at).unwrap();
            let cpu = &capture.cpu;
            assert_eq!(cpu.pc, at);
            let [b, c, rsp] = [Reg::RBX, Reg::RCX, Reg::RSP].map(|r| cpu.reg(r));
            assert_eq!((b, c), (rbx, rcx), "{at:#x}");
            let word = capture.image.read(rsp, 8).unwrap();
            let word = u64::from_le_bytes(word.try_into().unwrap());
            assert!(top.is_none_or(|top| word == top), "{at:#x}: {word:#x}");
            // The protection is the guest's own again.
            let prot = capture.image.prot(at).unwrap();
            assert!(prot.write && prot.exec);
            assert_eq!(capture.cpu.rflags() & RESUME, 0);
            // Nothing is left of the stop.
            let thread = &capture.process.threads[0];
            assert_eq!(thread.fault, FaultState::default());
            assert!(!thread.sigpending);
            assert_eq!(capture.finish().unwrap().status, "exit code 21");
        }
    }

    /// A system call after `mov` of its arguments and its number.
    fn call(number: u32, args: &[u32]) -> Vec<u8> {
        // To edi, esi, edx, r10d, r8d and r9d.
        let to: [&[u8]; 6] = [
            &[0xbf],
            &[0xbe],
            &[0xba],
            &[0x41, 0xba],
            &[0x41, 0xb8],
            &[0x41, 0xb9],
        ];
        let mut code = Vec::new();
        for (to, value) in to.iter().zip(args) {
            code.extend(*to);
            code.extend(value.to_le_bytes());
        }
        code.push(0xb8);
        code.extend(number.to_le_bytes());
        code.extend(SYSCALL);
        code
    }
    const SYSCALL: [u8; 2] = [0x0f, 0x05];

    fn protect(page: u32, protection: u32) -> Vec<u8> {
        call(10, &[page, PAGE as u32, protection])
    }

    fn exit(code: u32) -> Vec<u8> {
        call(231, &[code])
    }

    /// `exit_group(eax)`.
    fn exit_eax() -> Vec<u8> {
        [vec![0x89, 0xc7], call(231, &[])].concat()
    }

    /// `push to; ret`.
    fn jump(to: u32) -> Vec<u8> {
        [&[0x68][..], &to.to_le_bytes(), &[0xc3]].concat()
    }

    /// The program sends itself a signal.
    fn send(signal: i32) -> Vec<u8> {
        let me = PID as u32;
        call(234, &[me, me, signal as u32])
    }

    /// Calls [`handler`] for a signal from now on.
    fn handle(signal: i32) -> Vec<u8> {
        call(13, &[signal as u32, 0x40_0800, 0, 8])
    }

    /// What `sigaction` reads at 0x400800, and the code that a handler returns
    /// to. While the handler runs, the signals in `mask` are blocked.
    fn handler(at: u64, mask: u64) -> [(u64, Vec<u8>); 2] {
        let words = [at, 0x400_0000, 0x40_0700, mask];
        let action = words.map(u64::to_le_bytes).concat();
        [(0x40_0800, action), (0x40_0700, call(15, &[]))]
    }

    /// `inc dword [0x400900]; ret`.
    const COUNT: [u8; 8] = [0xff, 0x04, 0x25, 0, 9, 0x40, 0, 0xc3];

    /// `exit_group` with the number that [`COUNT`] counts.
    fn exit_count() -> Vec<u8> {
        [vec![0x8b, 0x3c, 0x25, 0, 9, 0x40, 0], call(231, &[])].concat()
    }

    /// Where the captures below stop, unless they say something else.
    const AT: u64 = 0x40_1800;

    #[test]
    fn both_outputs_are_kept_apart() {
        // write(1, 0x400900, 3) before the capture, write(2, 0x400903, 4) after.
        let start = [call(1, &[1, 0x40_0900, 3]), jump(AT as u32)].concat();
        let there = [call(1, &[2, 0x40_0903, 4]), exit(0)].concat();
        let text = (0x40_0900, b"onetwo!".to_vec());
        let code = [(ENTRY, start), text, (AT, there)];
        let end = capture("prints", &code, AT).unwrap().finish().unwrap();
        assert_eq!(end.status, "exit code 0");
        let outputs = (&end.stdout[..], &end.stderr[..]);
        assert_eq!(outputs, (&b"one"[..], &b"two!"[..]));
    }

    #[test]
    fn a_signal_is_delivered_once() {
        // The handler is in the page of the address.
        let [action, back] = handler(0x40_1000, 0);
        let start = [handle(SIGUSR1), send(SIGUSR1), jump(AT as u32)].concat();
        let count = (0x40_1000, COUNT.to_vec());
        let code = [(ENTRY, start), action, back, count, (AT, exit_count())];
        let capture = capture("signal", &code, AT).unwrap();
        assert_eq!(capture.image.read(0x40_0900, 1).unwrap(), [1]);
        assert_eq!(capture.finish().unwrap().status, "exit code 1");
    }

    #[test]
    fn a_pending_signal_comes_first() {
        // The system call right before the address sends it, and the handler
        // changes the instruction at the address: `mov byte [0x401801], 42`.
        let [action, back] = handler(0x40_0600, 0);
        let change = vec![0xc6, 0x04, 0x25, 1, 0x18, 0x40, 0, 42, 0xc3];
        let mut send = send(SIGUSR1);
        send.truncate(send.len() - SYSCALL.len());
        let start = [handle(SIGUSR1), send, jump(AT as u32 - 2)].concat();
        let there = (AT - 2, [SYSCALL.to_vec(), exit(99)].concat());
        let code = [(ENTRY, start), action, back, (0x40_0600, change), there];
        let capture = capture("pending", &code, AT).unwrap();
        assert_eq!(capture.image.read(AT, 2).unwrap(), [0xbf, 42]);
        assert_eq!(capture.finish().unwrap().status, "exit code 42");
    }

    #[test]
    fn sigtrap_stays_what_the_program_made_it() {
        // Blocked in a handler, in which the capture is made.
        let [action, back] = handler(AT, TRAP);
        let start = [handle(SIGUSR1), send(SIGUSR1)].concat();
        let there = (AT, [send(SIGTRAP), exit(5)].concat());
        let masked = [(ENTRY, start), action, back, there];
        // Ignored.
        let [action, back] = handler(1, 0);
        let start = [handle(SIGTRAP), jump(AT as u32)].concat();
        let there = (AT, [send(SIGTRAP), exit(5)].concat());
        let ignored = [(ENTRY, start), action, back, there];
        // Blocked in the handler of a timer, for which the program waits in a
        // loop: setitimer(ITIMER_REAL, 0x400a00, 0), and jmp to itself.
        let [action, back] = handler(AT, TRAP);
        let timer = [0, 0, 0, 1000].map(u64::to_le_bytes).concat();
        let start = [
            handle(SIGALRM),
            call(38, &[0, 0x40_0a00, 0]),
            vec![0xeb, 0xfe],
        ];
        let there = (AT, [send(SIGTRAP), exit(5)].concat());
        let timed = [
            (ENTRY, start.concat()),
            (0x40_0a00, timer),
            action,
            back,
            there,
        ];
        // Blocked, as is SIGSEGV, and one of each is waiting.
        let both = TRAP | 1 << (SIGSEGV - 1);
        let block = call(14, &[0, 0x40_0800, 0, 8]);
        let start = [block, send(SIGSEGV), send(SIGTRAP), jump(AT as u32)].concat();
        let set = (0x40_0800, both.to_le_bytes().to_vec());
        // rt_sigpending(0x400900, 8); mov edi, [0x400900]; shr edi, 4
        let mut there = call(127, &[0x40_0900, 8]);
        there.extend([0x8b, 0x3c, 0x25, 0, 9, 0x40, 0, 0xc1, 0xef, 4]);
        there.extend(call(231, &[]));
        let waiting = [(ENTRY, start), set, (AT, there)];
        for (name, code, status) in [
            ("masked", &masked[..], 5),
            ("ignored", &ignored, 5),
            ("timed", &timed, 5),
            ("waiting", &waiting, both >> 4),
        ] {
            let capture = capture(name, code, AT).unwrap();
            let status = format!("exit code {status}");
            assert_eq!(capture.finish().unwrap().status, status, "{name}");
        }
    }

    #[test]
    fn a_program_can_single_step() {
        // Its handler of SIGTRAP counts the steps.
        let [action, back] = handler(0x40_0600, 0);
        let start = [
            handle(SIGTRAP),
            // pushf; or dword [rsp], 0x100; popf; nop; nop
            vec![0x9c, 0x81, 0x0c, 0x24, 0, 1, 0, 0, 0x9d, 0x90, 0x90],
            jump(AT as u32),
        ];
        // pushf; and dword [rsp], ~0x100; popf
        let stop = vec![0x9c, 0x81, 0x24, 0x24, 0xff, 0xfe, 0xff, 0xff, 0x9d];
        let code = [
            (ENTRY, start.concat()),
            action,
            back,
            (0x40_0600, COUNT.to_vec()),
            (AT, [stop, exit_count()].concat()),
        ];
        // The first capture is made before anything can be disturbed.
        for (at, steps, flags) in [(ENTRY, 0, 0), (AT, 4, 0x100)] {
            let capture = capture("steps", &code, at).unwrap();
            assert_eq!(capture.image.read(0x40_0900, 1).unwrap(), [steps]);
            assert_eq!(capture.cpu.rflags() & (RESUME | 0x100), flags);
            assert_eq!(capture.finish().unwrap().status, "exit code 7");
        }
    }

    /// Writes `add ebx, 7; ret` to 0x402000, protects the page and calls it.
    fn unpacks(protections: &[u32]) -> Vec<u8> {
        let mut code = vec![0xc7, 0x04, 0x25, 0, 0x20, 0x40, 0]; // mov dword [0x402000],
        code.extend([0x83, 0xc3, 7, 0xc3]);
        for &protection in protections {
            code.extend(protect(0x40_2000, protection));
        }
        let next = code.len() as u32 + 5;
        code.push(0xe8); // call 0x402000
        code.extend((0x2000 - next).to_le_bytes());
        code.extend([0x89, 0xd8]); // mov eax, ebx
        code.extend(exit_eax());
        code
    }

    #[test]
    fn code_that_the_program_writes_is_captured() {
        let code = unpacks(&[5]);
        let capture = capture("unpacks", &[(ENTRY, &code)], 0x40_2000).unwrap();
        let written = capture.image.read(0x40_2000, 4).unwrap();
        assert_eq!(written, [0x83, 0xc3, 7, 0xc3]);
        assert_eq!(capture.image.prot(0x40_2000), Some(Prot::CODE));
        assert_eq!(capture.finish().unwrap().status, "exit code 7");
    }

    #[test]
    fn a_fault_of_the_program_stays_one() {
        // The page can only be read when it is called, from the beginning or
        // after it could be executed for a while.
        for protections in [&[1][..], &[5, 1]] {
            let code = unpacks(protections);
            let ended = capture("faults", &[(ENTRY, &code)], 0x40_2000).map(|c| c.cpu.pc);
            let Err(CaptureError::Ended(why)) = ended else {
                panic!("{ended:x?}");
            };
            assert!(why.starts_with("killed by SIGSEGV"), "{why}");
        }
    }

    #[test]
    fn a_handler_can_return_to_the_address() {
        // With RF set, and with a SIGUSR1 that the handler has sent. That one
        // comes first, to the same handler.
        let at = 0x40_2000;
        let handler = |does: Vec<u8>| {
            let does = [does, send(SIGUSR1)].concat();
            let [action, back] = handler(0x40_0600, 1 << (SIGUSR1 - 1));
            // cmp edi, SIGUSR1; je to the last part
            let mut code = vec![0x83, 0xff, SIGUSR1 as u8, 0x74, does.len() as u8];
            code.extend(does);
            code.extend(COUNT);
            [action, back, (0x40_0600, code), (at, exit_count())]
        };
        // The jump to the page is a fault, and the handler lets the page be
        // executed. A SIGTRAP of the program's own is blocked and waiting.
        let block = call(14, &[0, 0x40_0a00, 0, 8]);
        let start = [
            block,
            send(SIGTRAP),
            handle(SIGSEGV),
            handle(SIGUSR1),
            protect(at as u32, 1),
            jump(at as u32),
        ];
        let set = (0x40_0a00, TRAP.to_le_bytes().to_vec());
        let mut unlocks = vec![(ENTRY, start.concat()), set];
        unlocks.extend(handler(protect(at as u32, 5)));
        // A single step, and the handler changes where the program goes on:
        // mov dword [rdx + 168], 0x402000; mov dword [rdx + 176], 0x10202
        let mut redirect = vec![0xc7, 0x82, 168, 0, 0, 0, 0, 0x20, 0x40, 0];
        redirect.extend([0xc7, 0x82, 176, 0, 0, 0, 2, 2, 1, 0]);
        // pushf; or dword [rsp], 0x100; popf; nop
        let step = vec![0x9c, 0x81, 0x0c, 0x24, 0, 1, 0, 0, 0x9d, 0x90];
        let start = [handle(SIGTRAP), handle(SIGUSR1), step].concat();
        let mut redirects = vec![(ENTRY, start)];
        redirects.extend(handler(redirect));
        for (name, code) in [("unlocks", unlocks), ("redirects", redirects)] {
            let capture = capture(name, &code, at).unwrap();
            let count = capture.image.read(0x40_0900, 1).unwrap();
            assert_eq!((name, count), (name, vec![2]));
            assert_eq!(capture.cpu.rflags() & RESUME, 0);
            assert_eq!(capture.finish().unwrap().status, "exit code 2", "{name}");
        }
    }

    #[test]
    fn a_program_can_sleep() {
        // For a millisecond, and then again right before the address, where
        // the result of the call has to be there.
        let sleep = call(35, &[0x40_0800, 0]);
        let number = vec![0xb8, 35, 0, 0, 0];
        let time = [0u64, 1_000_000].map(u64::to_le_bytes).concat();
        let code = [
            (ENTRY, [sleep, number, jump(AT as u32 - 2)].concat()),
            (0x40_0800, time),
            (AT - 2, [SYSCALL.to_vec(), exit_eax()].concat()),
        ];
        let capture = capture("sleeps", &code, AT).unwrap();
        assert_eq!(capture.cpu.reg(Reg::RAX), 0);
        assert_eq!(capture.finish().unwrap().status, "exit code 0");
    }

    #[test]
    fn a_program_that_waits_forever() {
        let code = [(ENTRY, call(34, &[]))]; // pause
        let patience = Duration::from_millis(20);
        let ended = impatient("waits", &code, AT, patience).map(|c| c.cpu.pc);
        let waited = matches!(&ended, Err(CaptureError::Blocked(t)) if *t >= patience);
        assert!(waited, "{ended:?}");
    }

    #[test]
    fn a_child_is_not_disturbed() {
        for (name, fork) in [("fork", 57), ("vfork", 58)] {
            // The child exits with what the function at 0x401000 gives. Then
            // the parent calls the function and exits with that status.
            let child = [&[0xe8, 0xf0, 0x0f, 0, 0, 0x89, 0xc7][..], &call(60, &[])].concat();
            let mut start = call(fork, &[]);
            start.extend([0x85, 0xc0, 0x75, child.len() as u8]); // test eax, eax; jnz
            start.extend(child);
            start.extend([0x89, 0xc7]); // mov edi, eax
            // wait4 without the first argument
            start.extend(&call(61, &[0, 0x40_0900, 0, 0])[5..]);
            let next = start.len() as u32 + 5;
            start.push(0xe8);
            start.extend((0x1000 - next).to_le_bytes());
            start.extend([0x0f, 0xb6, 0x04, 0x25, 1, 9, 0x40, 0]); // movzx eax, byte [0x400901]
            start.extend(exit_eax());
            let seven = (0x40_1000, vec![0xb8, 7, 0, 0, 0, 0xc3]);
            let capture = capture(name, &[(ENTRY, start), seven], 0x40_1000).unwrap();
            assert_eq!(capture.image.read(0x40_0900, 4).unwrap(), [0, 7, 0, 0]);
            assert_eq!(capture.finish().unwrap().status, "exit code 7", "{name}");
        }
    }

    #[test]
    fn a_new_thread_is_captured() {
        // clone with a stack and its number at 0x400900, which the system
        // clears when the thread ends.
        let mut start = call(56, &[0x135_0f00, 0x40_2800, 0x40_0900, 0x40_0900, 0]);
        start.extend([0x85, 0xc0, 0x75, 6]); // test eax, eax; jnz over the jump
        start.extend(jump(AT as u32));
        start.extend([0x89, 0xc2]); // mov edx, eax
        // futex(0x400900, FUTEX_WAIT, edx, 0)
        start.extend([0x45, 0x31, 0xd2]); // xor r10d, r10d
        start.extend(call(202, &[0x40_0900, 0]));
        start.extend([0x8b, 0x04, 0x25, 4, 9, 0x40, 0]); // mov eax, [0x400904]
        start.extend(exit_eax());
        // mov dword [0x400904], 8
        let mut thread = vec![0xc7, 0x04, 0x25, 4, 9, 0x40, 0, 8, 0, 0, 0];
        thread.extend(call(60, &[0]));
        let capture = capture("thread", &[(ENTRY, start), (AT, thread)], AT).unwrap();
        let [rax, rsp] = [Reg::RAX, Reg::RSP].map(|r| capture.cpu.reg(r));
        assert_eq!((rax, rsp), (0, 0x40_2800));
        assert_ne!(capture.image.read(0x40_0900, 4).unwrap(), [0; 4]);
        assert_eq!(capture.finish().unwrap().status, "exit code 8");
    }

    #[test]
    fn a_program_that_starts_itself_again() {
        // Only with a second argument does it go to the address.
        let mut start = vec![0x48, 0x8b, 0x1c, 0x24]; // mov rbx, [rsp]
        start.extend([0x83, 0xfb, 1, 0x74, 6]); // cmp ebx, 1; jz over the jump
        start.extend(jump(AT as u32));
        start.extend([0x48, 0x8b, 0x7c, 0x24, 8]); // mov rdi, [rsp + 8]
        start.extend([0x48, 0x89, 0x3c, 0x25, 0, 9, 0x40, 0]); // mov [0x400900], rdi
        start.extend([0x48, 0x89, 0x3c, 0x25, 8, 9, 0x40, 0]); // mov [0x400908], rdi
        start.extend(&call(59, &[0, 0x40_0900, 0])[5..]); // execve
        let capture = capture("again", &[(ENTRY, start), (AT, exit(4))], AT).unwrap();
        assert_eq!(capture.cpu.reg(Reg::RBX), 2);
        assert_eq!(capture.finish().unwrap().status, "exit code 4");
    }

    #[test]
    fn time_passes_as_without_the_trap() {
        let code: [(u64, &[u8]); 3] = [
            (
                ENTRY,
                &[
                    0x0f, 0x31, // rdtsc
                    0x89, 0xc3, // mov ebx, eax
                    0xe8, 0xf7, 0x0f, 0, 0, // call 0x401000
                    0x0f, 0x31, // rdtsc
                    0x29, 0xd8, // sub eax, ebx
                    0xe9, 0xee, 0x17, 0, 0, // jmp 0x401800
                ],
            ),
            (
                0x40_1000,
                &[
                    0xb9, 0xe8, 3, 0, 0, // mov ecx, 1000
                    0xff, 0xc9, // dec ecx
                    0x75, 0xfc, // jnz to the dec
                    0xc3, // ret
                ],
            ),
            (AT, &[0x90]),
        ];
        let capture = capture("clock", &code, AT).unwrap();
        assert_eq!(capture.cpu.reg(Reg::RAX), 2005);
        assert_eq!(capture.instructions, 2008);
    }

    #[test]
    fn a_capture_can_be_repeated() {
        // getrandom(0x400900, 16, 0); rdtsc
        let mut start = call(318, &[0x40_0900, 16, 0]);
        start.extend([0x0f, 0x31]);
        start.extend(jump(AT as u32));
        let code = [(ENTRY, start)];
        let [one, two] = [(); 2].map(|()| capture("repeated", &code, AT).unwrap());
        assert_ne!(one.image.read(0x40_0900, 16).unwrap(), [0; 16]);
        assert_eq!(one.cpu.differences(&two.cpu), []);
        assert!(one.image.pages() == two.image.pages());
    }

    /// `mmap` at an address with a protection.
    fn map(at: u32, len: u32, protection: u32, flags: u32) -> Vec<u8> {
        call(9, &[at, len, protection, flags])
    }

    #[test]
    fn memory_that_is_not_used_costs_nothing() {
        // 200 MiB, more than RAX gives the program. It uses the last page
        // after the capture.
        let [xor_r9d, mov_r8d] = [&[0x45, 0x31, 0xc9][..], &[0x41, 0xb8, 255, 255, 255, 255]];
        let mmap = map(0x1000_0000, 200 << 20, 3, 0x32);
        let start = [xor_r9d, mov_r8d, &mmap, &jump(AT as u32)].concat();
        // mov byte [0x1c7ff000], 1
        let mut there = vec![0xc6, 0x04, 0x25, 0, 0xf0, 0x7f, 0x1c, 1];
        there.extend(exit(3));
        let capture = capture("large", &[(ENTRY, start), (AT, there)], AT).unwrap();
        let untouched = capture.image.read(0x1c7f_f000, 8).unwrap();
        assert_eq!(untouched, [0; 8]);
        assert_eq!(capture.finish().unwrap().status, "exit code 3");
    }

    #[test]
    fn a_file_is_captured_up_to_its_end() {
        // Maps a megabyte of the program's own file, which is shorter, and
        // looks at nothing.
        let mut start = vec![0x48, 0x8b, 0x7c, 0x24, 8]; // mov rdi, [rsp + 8]
        start.extend([0x31, 0xf6, 0xb8, 2, 0, 0, 0]); // xor esi, esi; mov eax, 2 (open)
        start.extend(SYSCALL);
        start.extend([0x41, 0x89, 0xc0, 0x45, 0x31, 0xc9]); // mov r8d, eax; xor r9d, r9d
        start.extend(map(0x1000_0000, 1 << 20, 1, 0x12));
        start.extend(jump(AT as u32));
        let code = [(ENTRY, start.clone())];
        let capture = capture("file", &code, AT).unwrap();
        let read = |at, len| capture.image.read(at, len).unwrap();
        assert_eq!(read(0x1000_0000, 4), *b"\x7fELF");
        assert_eq!(read(0x1000_1000, start.len()), start);
        assert_eq!(read(0x100f_f000, 8), [0; 8]);
    }

    #[test]
    fn the_page_of_the_address_can_move() {
        // mremap to 0x500000, where the function gives 77.
        let mut start = call(25, &[0x40_1000, 0x1000, 0x1000, 3, 0x50_0000]);
        start.extend([0xff, 0xd0]); // call rax
        start.extend(exit_eax());
        let function = (0x40_1000, vec![0xb8, 77, 0, 0, 0, 0xc3]);
        let ended = capture("moves", &[(ENTRY, start), function], AT).map(|c| c.cpu.pc);
        let Err(CaptureError::Ended(why)) = ended else {
            panic!("{ended:x?}");
        };
        assert!(why.starts_with("exit code 77"), "{why}");
    }

    #[test]
    fn a_parent_sees_eight_bits_of_the_status() {
        let capture = capture("status", &[(ENTRY, exit(0x101))], ENTRY).unwrap();
        assert_eq!(capture.instructions, 0);
        assert_eq!(capture.finish().unwrap().status, "exit code 1");
    }

    #[test]
    fn an_address_that_is_never_reached() {
        let ended = capture("ends", &CALLS, 0x40_1800);
        assert!(matches!(ended, Err(CaptureError::Ended(why)) if why.contains("exit code 21")));
        // Jumps to itself.
        let ended = capture("loops", &[(ENTRY, &[0xeb, 0xfe])], 0x40_0002);
        assert!(matches!(ended, Err(CaptureError::Limit)));
    }
}
