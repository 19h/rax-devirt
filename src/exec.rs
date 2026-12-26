//! The executor: RAX's direct interpreters, one instruction at a time.
//!
//! This is what every translation is checked against. It reports the registers
//! after each step and every data access the step made. No code is compiled and
//! no operating system is present: a system call, an exception or an access
//! outside the mapped memory ends the run.
//!
//! RDTSC reads a clock that advances by one tick for each instruction, so two
//! runs from the same state are identical.

use crate::cpu::Cpu;
use crate::mem::{Image, Isa, PAGE, Prot};
use rax::timing::{ClockMode, TimingContext, TimingGuard};
use rax::user::cpu::x86_64::RESERVED_PHYS;
use rax::user::mm::{AddressSpace, Mapping, Perms, SpaceConfig};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

pub(crate) mod aarch64;
pub(crate) mod x86;

/// One data access of up to eight bytes. A wider one is reported in parts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Access {
    pub write: bool,
    pub size: u8,
    pub addr: u64,
    pub value: u64,
}

#[derive(Debug, thiserror::Error)]
pub enum ExecError {
    #[error("suspended after {instruction} at {pc:#x}")]
    Suspended { pc: u64, instruction: &'static str },
    #[error("cannot set up guest memory: {0}")]
    Memory(String),
    #[error("RAX stopped at {pc:#x}: {why}")]
    Stopped { pc: u64, why: String },
    #[error("RAX reported a {size}-byte access at {addr:#x}, which is not checked")]
    WideAccess { addr: u64, size: u8 },
    #[error("RAX reported a vector access at {addr:#x} with missing or repeated bytes")]
    Scattered { addr: u64 },
    /// The state is of no use after this.
    #[error("RAX panicked at {pc:#x}")]
    Panicked { pc: u64 },
}

/// The processor that runs the thread.
enum Guest {
    X86(Box<x86::Guest>),
    Aarch64(Box<aarch64::Guest>),
}

impl Guest {
    fn new(space: &AddressSpace, image: &Image) -> Result<Guest, ExecError> {
        match image.isa() {
            isa @ (Isa::I386 | Isa::X86_64) => {
                Ok(Guest::X86(Box::new(x86::Guest::new(space, isa))))
            }
            Isa::Aarch64 => {
                let guest = aarch64::Guest::new(space, image.environment())?;

                Ok(Guest::Aarch64(Box::new(guest)))
            }
        }
    }

    #[inline(always)]
    fn pc(&self) -> u64 {
        match self {
            Guest::X86(guest) => guest.pc(),
            Guest::Aarch64(guest) => guest.pc(),
        }
    }

    fn set_state(&mut self, cpu: &Cpu) {
        match self {
            Guest::X86(guest) => guest.set_state(cpu),
            Guest::Aarch64(guest) => guest.set_state(cpu),
        }
    }

    fn state(&self) -> Cpu {
        match self {
            Guest::X86(guest) => guest.state(),
            Guest::Aarch64(guest) => guest.state(),
        }
    }

    #[inline(always)]
    fn step(&mut self, pc: u64) -> Result<(), ExecError> {
        match self {
            Guest::X86(guest) => guest.step(pc),
            Guest::Aarch64(guest) => guest.step(pc),
        }
    }

    #[inline(always)]
    fn report(&self, out: &mut Vec<Access>) -> Result<(), ExecError> {
        match self {
            Guest::X86(guest) => guest.report(out),
            Guest::Aarch64(guest) => guest.report(out),
        }
    }
}

/// A guest thread and its memory.
pub struct Executor {
    guest: Guest,
    space: AddressSpace,
    clock: Arc<TimingContext>,
    accesses: Vec<Access>,
}

/// Room for page frames that RAX may use besides those of the image.
const SPARE_FRAMES: u64 = 64;

/// Most frames for pages of distant memory, each of which gets one when RAX
/// first looks at it: 1 GiB.
const DISTANT_FRAMES: u64 = 1 << 18;

impl Executor {
    pub fn new(image: &Image, start: &Cpu) -> Result<Executor, ExecError> {
        let failed = |e: &dyn std::fmt::Display| ExecError::Memory(e.to_string());
        let pages = image.pages();
        let distant = image.distant_ranges();
        let distant_pages: u64 = distant
            .iter()
            .map(|range| range.pages().count() as u64)
            .sum();
        let frames = pages.len() as u64 + distant_pages.min(DISTANT_FRAMES) + SPARE_FRAMES;
        let space = AddressSpace::new(SpaceConfig {
            va_limit: image.isa().family().address_end(),
            arena_bytes: frames * PAGE as u64,
            reserved_phys: RESERVED_PHYS.to_vec(),
        })
        .map_err(|e| failed(&e))?;

        // The pages that the image holds then replace what is there.
        for range in distant {
            let mapping = Mapping {
                backing: range.backing().clone(),
                ..Mapping::anonymous(permissions(range.prot()))
            };
            let first = range.pages().start * PAGE as u64;
            let length = range.pages().count() as u64 * PAGE as u64;
            space.map(first, length, mapping).map_err(|e| failed(&e))?;
        }

        // One mapping for each run of neighbouring pages used alike.
        let mut at = 0;
        while at < pages.len() {
            let (first, prot, _) = pages[at];
            let mut n = 1;
            while at + n < pages.len()
                && pages[at + n].0 == first + (n * PAGE) as u64
                && pages[at + n].1 == prot
            {
                n += 1;
            }
            space
                .map(
                    first,
                    (n * PAGE) as u64,
                    Mapping::anonymous(permissions(prot)),
                )
                .map_err(|e| failed(&e))?;
            for (addr, _, bytes) in &pages[at..at + n] {
                if image.is_untouched(bytes) {
                    continue;
                }

                space
                    .write_raw(*addr, &bytes[..])
                    .map_err(|e| failed(&format!("{e:?}")))?;
            }
            at += n;
        }
        let mut exec = Executor {
            guest: Guest::new(&space, image)?,
            space,
            clock: Arc::new(TimingContext::with_mode(ClockMode::Retired)),
            accesses: Vec::new(),
        };
        exec.set_state(start);
        Ok(exec)
    }

    /// Replace every register.
    pub fn set_state(&mut self, cpu: &Cpu) {
        self.guest.set_state(cpu);
    }

    pub fn pc(&self) -> u64 {
        self.guest.pc()
    }

    /// Data accesses of the last step, in order.
    #[inline(always)]
    pub fn accesses(&self) -> &[Access] {
        &self.accesses
    }

    pub fn state(&self) -> Cpu {
        self.guest.state()
    }

    /// True if RAX has its own copy of the page that holds `addr`. It makes one
    /// of a distant page at the first access.
    pub(crate) fn has_page(&self, addr: u64) -> bool {
        self.space.is_resident(addr)
    }

    /// Include internal allocation tags in the final lockstep comparison.
    pub(crate) fn read_page(&self, addr: u64, out: &mut [u8]) -> Result<(), ExecError> {
        if addr >> 56 == crate::mem::TAG_SPACE >> 56
            && let Guest::Aarch64(guest) = &self.guest
        {
            guest.read_tags(addr, out);

            return Ok(());
        }

        self.read(addr, out)
    }

    /// Copy guest memory, whatever its protection.
    pub fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), ExecError> {
        self.space
            .read_raw(addr, out)
            .map_err(|e| ExecError::Memory(format!("{e:?}")))
    }

    /// Replace guest memory between steps, whatever its protection.
    pub fn write(&mut self, addr: u64, bytes: &[u8]) -> Result<(), ExecError> {
        self.space
            .write_raw(addr, bytes)
            .map_err(|e| ExecError::Memory(format!("{e:?}")))
    }

    /// Begin to execute. Only one session at a time can exist on a thread,
    /// because RAX finds the clock of the guest through the thread.
    pub fn start(&mut self) -> Session<'_> {
        ACTIVE.with(|active| {
            assert!(!active.replace(true), "a session is active on this thread");
        });
        let clock = self.clock.enter();
        Session {
            exec: self,
            _clock: clock,
        }
    }
}

fn permissions(prot: Prot) -> Perms {
    let mut permissions = Perms::READ;
    permissions.set(Perms::WRITE, prot.write);
    permissions.set(Perms::EXEC, prot.exec);

    permissions
}

thread_local! {
    static ACTIVE: Cell<bool> = const { Cell::new(false) };
}

/// The right to execute instructions on this thread.
pub struct Session<'a> {
    exec: &'a mut Executor,
    _clock: TimingGuard,
}

impl Drop for Session<'_> {
    fn drop(&mut self) {
        ACTIVE.with(|active| active.set(false));
    }
}

impl std::ops::Deref for Session<'_> {
    type Target = Executor;

    fn deref(&self) -> &Executor {
        self.exec
    }
}

impl std::ops::DerefMut for Session<'_> {
    fn deref_mut(&mut self) -> &mut Executor {
        self.exec
    }
}

impl Session<'_> {
    /// Execute one instruction and return its data accesses in order.
    pub fn step(&mut self) -> Result<&[Access], ExecError> {
        let exec = &mut *self.exec;
        let pc = exec.guest.pc();
        exec.accesses.clear();
        without_panic(pc, || exec.guest.step(pc))?;
        exec.clock
            .advance_retired(1)
            .expect("the clock counts instructions");
        exec.guest.report(&mut exec.accesses)?;

        Ok(&exec.accesses)
    }
}

/// Execute the instruction at `pc`. RAX can panic: arithmetic that overflows
/// for unusual operands does, in a build with overflow checks.
#[inline(always)]
fn without_panic(pc: u64, step: impl FnOnce() -> Result<(), ExecError>) -> Result<(), ExecError> {
    catch_unwind(AssertUnwindSafe(step)).map_err(|_| ExecError::Panicked { pc })?
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::micro::{Flag, Reg};

    const CODE: u64 = 0x40_0000;
    const DATA: u64 = 0x60_0000;

    fn guest(code: &[u8]) -> (Image, Cpu) {
        let mut image = Image::new();
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.map_zero(DATA, 0x2000, Prot::DATA);
        image.write(CODE, code).unwrap();
        let mut cpu = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        cpu.set(Reg::RSP, DATA + 0x1000);
        (image, cpu)
    }

    #[test]
    fn every_register_survives_a_round_trip() {
        let (image, mut cpu) = guest(&[]);
        for (n, lane) in cpu.lanes.iter_mut().enumerate().take(50) {
            *lane = 0x1234_5678_0000 + n as u64;
        }
        cpu.set_rflags(0x246 | 1 << 11);
        let exec = Executor::new(&image, &cpu).unwrap();
        assert_eq!(exec.state(), cpu);
    }

    /// push rbx; call +0; mov [rsp+0xff9], rbx crossing a page; ret.
    #[test]
    fn a_step_reports_its_accesses() {
        let code = [
            0x53, 0xe8, 0, 0, 0, 0, 0x48, 0x89, 0x9c, 0x24, 0xec, 0, 0, 0, 0xc3,
        ];
        let (image, mut cpu) = guest(&code);
        cpu.set(Reg::RBX, 0x1122_3344_5566_7788);
        let top = cpu.reg(Reg::RSP);
        let mut exec = Executor::new(&image, &cpu).unwrap();
        let mut run = exec.start();
        let write = |addr, value| Access {
            write: true,
            size: 8,
            addr,
            value,
        };
        let rbx = cpu.reg(Reg::RBX);
        assert_eq!(run.step().unwrap(), [write(top - 8, rbx)]);
        assert_eq!(run.step().unwrap(), [write(top - 16, CODE + 6)]);
        assert_eq!(run.step().unwrap(), [write(top - 16 + 0xec, rbx)]);
        assert_eq!(
            run.step().unwrap(),
            [Access {
                write: false,
                ..write(top - 16, CODE + 6)
            }]
        );
        assert_eq!(run.pc(), CODE + 6);
        let mut bytes = [0; 8];
        run.read(top - 16 + 0xec, &mut bytes).unwrap();
        assert_eq!(u64::from_le_bytes(bytes), rbx);
    }

    #[test]
    fn faults_and_system_calls_stop_the_run() {
        // mov [rcx], al to read-only code, to nothing; syscall; div ecx; ud2.
        for (code, rcx) in [
            (&[0x88u8, 0x01][..], CODE),
            (&[0x88, 0x01], 0x10),
            (&[0x0f, 0x05], 0),
            (&[0xf7, 0xf1], 0),
            (&[0x0f, 0x0b], 0),
        ] {
            let (image, mut cpu) = guest(code);
            cpu.set(Reg::RCX, rcx);
            let mut exec = Executor::new(&image, &cpu).unwrap();
            let stopped = exec.start().step().map(|a| a.to_vec());
            assert!(
                matches!(stopped, Err(ExecError::Stopped { pc: CODE, .. })),
                "{code:x?} {stopped:?}"
            );
        }
    }

    /// bts [rcx], rax with the smallest distance there is, which is no address.
    #[test]
    fn a_distance_outside_the_address_space_is_an_error() {
        let (image, mut cpu) = guest(&[0x48, 0x0f, 0xab, 0x01]);
        cpu.set(Reg::RAX, 1 << 63);
        cpu.set(Reg::RCX, CODE);
        let mut exec = Executor::new(&image, &cpu).unwrap();
        let stopped = exec.start().step().map(|a| a.to_vec());

        assert!(stopped.is_err(), "{stopped:?}");
    }

    #[test]
    fn a_panic_of_rax_is_an_error() {
        let stopped = without_panic(CODE, || panic!("as an instruction of RAX would"));

        let panicked = matches!(stopped, Err(ExecError::Panicked { pc: CODE }));
        assert!(panicked, "{stopped:?}");
    }

    /// rdtsc; mov ebx, eax; rdtsc: the clock counts instructions, whatever
    /// other executors on the thread did before.
    #[test]
    fn the_time_stamp_counter_is_reproducible() {
        let run = || {
            let (image, cpu) = guest(&[0x0f, 0x31, 0x89, 0xc3, 0x0f, 0x31]);
            let mut exec = Executor::new(&image, &cpu).unwrap();
            let mut run = exec.start();
            for _ in 0..3 {
                run.step().unwrap();
            }
            let s = run.state();
            (s.reg(Reg::RBX), s.reg(Reg::RAX))
        };
        let first = run();
        assert_eq!(first.1 - first.0, 2);
        assert_eq!(first, run());
    }

    /// Neighbouring pages that are used differently are mapped apart.
    #[test]
    fn neighbouring_pages_keep_their_protection() {
        // mov [rcx], al
        let mut image = Image::new();
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.map_zero(CODE + 0x1000, 0x1000, Prot::DATA);
        image.map_zero(CODE + 0x2000, 0x1000, Prot::READ);
        image.write(CODE, &[0x88, 0x01]).unwrap();
        for (page, writable) in [(0, false), (0x1000, true), (0x2000, false)] {
            let mut cpu = Cpu {
                pc: CODE,
                ..Cpu::default()
            };
            cpu.set(Reg::RCX, CODE + page + 0x800);
            let mut exec = Executor::new(&image, &cpu).unwrap();
            assert_eq!(exec.start().step().is_ok(), writable, "page {page:#x}");
        }
    }

    /// RAX reports the ten bytes of an x87 load at once and only eight of them.
    #[test]
    fn an_access_that_is_not_reported_in_full_is_an_error() {
        // movups xmm0, [rsi]; fld tbyte [rsi]
        let (image, mut cpu) = guest(&[0x0f, 0x10, 0x06, 0xdb, 0x2e]);
        cpu.set(Reg::RSI, DATA + 0x100);
        let mut exec = Executor::new(&image, &cpu).unwrap();
        let mut run = exec.start();
        assert_eq!(run.step().unwrap().len(), 2);
        let wide = run.step().map(|a| a.to_vec());
        assert!(
            matches!(wide, Err(ExecError::WideAccess { size: 10, .. })),
            "{wide:?}"
        );
    }

    /// xor eax, eax leaves lazily evaluated flags behind in RAX.
    #[test]
    fn flags_are_current_after_a_step() {
        let (image, mut cpu) = guest(&[0x31, 0xc0]);
        cpu.set_rflags(Flag::RFLAGS_MASK);
        let mut exec = Executor::new(&image, &cpu).unwrap();
        exec.start().step().unwrap();
        let s = exec.state();
        assert_eq!((s.flag(Flag::Zf), s.flag(Flag::Pf)), (1, 1));
        assert_eq!((s.flag(Flag::Cf), s.flag(Flag::Of)), (0, 0));
        assert_eq!((s.flag(Flag::Sf), s.flag(Flag::Df)), (0, 1));
    }
}
