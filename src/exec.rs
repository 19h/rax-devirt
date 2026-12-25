//! The executor: RAX's direct x86 interpreter, one instruction at a time.
//!
//! This is what every translation is checked against. It reports the registers
//! after each step and every data access the step made. No code is compiled and
//! no operating system is present: a system call, an exception or an access
//! outside the mapped memory ends the run.
//!
//! RDTSC reads a clock that advances by one tick for each instruction, so two
//! runs from the same state are identical.

use crate::cpu::Cpu;
use crate::mem::{Image, PAGE, X86Mode};
use crate::micro::Reg;
use rax::cpu::{MemAccess, MemRecord, Registers, VCpu};
use rax::timing::{ClockMode, TimingContext, TimingGuard};
use rax::user::cpu::x86_64::{RESERVED_PHYS, X86Exit, X86UserCpu};
use rax::user::mm::{AddressSpace, Mapping, Perms, SpaceConfig};
use std::cell::Cell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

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
    #[error("cannot set up guest memory: {0}")]
    Memory(String),
    #[error("RAX stopped at {pc:#x}: {why}")]
    Stopped { pc: u64, why: String },
    #[error("RAX reported a {size}-byte access at {addr:#x}, which is not checked")]
    WideAccess { addr: u64, size: u8 },
    /// The state is of no use after this.
    #[error("RAX panicked at {pc:#x}")]
    Panicked { pc: u64 },
}

/// A guest thread and its memory.
pub struct Executor {
    cpu: X86UserCpu,
    space: AddressSpace,
    clock: Arc<TimingContext>,
    records: Vec<MemRecord>,
    accesses: Vec<Access>,
}

/// Room for page frames that RAX may use besides those of the image.
const SPARE_FRAMES: u64 = 64;

impl Executor {
    pub fn new(image: &Image, start: &Cpu) -> Result<Executor, ExecError> {
        let failed = |e: &dyn std::fmt::Display| ExecError::Memory(e.to_string());
        let pages = image.pages();
        let space = AddressSpace::new(SpaceConfig {
            va_limit: 1 << 47,
            arena_bytes: (pages.len() as u64 + SPARE_FRAMES) * PAGE as u64,
            reserved_phys: RESERVED_PHYS.to_vec(),
        })
        .map_err(|e| failed(&e))?;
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
            let mut perms = Perms::READ;
            perms.set(Perms::WRITE, prot.write);
            perms.set(Perms::EXEC, prot.exec);
            space
                .map(first, (n * PAGE) as u64, Mapping::anonymous(perms))
                .map_err(|e| failed(&e))?;
            for (addr, _, bytes) in &pages[at..at + n] {
                space
                    .write_raw(*addr, &bytes[..])
                    .map_err(|e| failed(&format!("{e:?}")))?;
            }
            at += n;
        }
        let mut cpu = X86UserCpu::new(&space);
        cpu.set_compat(image.mode() == X86Mode::I386);
        cpu.vcpu_mut().set_mem_recording(true);
        let mut exec = Executor {
            cpu,
            space,
            clock: Arc::new(TimingContext::with_mode(ClockMode::Retired)),
            records: Vec::new(),
            accesses: Vec::new(),
        };
        exec.set_state(start);
        Ok(exec)
    }

    /// Replace every register.
    pub fn set_state(&mut self, cpu: &Cpu) {
        let vcpu = self.cpu.vcpu_mut();
        let r = vcpu.user_regs_mut();
        for (n, slot) in gprs(r).into_iter().enumerate() {
            *slot = cpu.lanes[n];
        }
        r.rip = cpu.pc;
        r.xmm.as_flattened_mut().copy_from_slice(xmm(cpu));
        vcpu.set_user_rflags(cpu.rflags());
        vcpu.set_fs_base(cpu.reg(Reg::FS_BASE));
        vcpu.set_gs_base(cpu.reg(Reg::GS_BASE));
    }

    pub fn pc(&self) -> u64 {
        self.cpu.pc()
    }

    /// Data accesses of the last step, in order.
    #[inline(always)]
    pub fn accesses(&self) -> &[Access] {
        &self.accesses
    }

    pub fn state(&self) -> Cpu {
        state(&self.cpu)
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
        let pc = exec.cpu.pc();
        exec.accesses.clear();
        exec.records.clear();
        // Some of RAX's arithmetic overflows for unusual operands, and in a
        // build with overflow checks that is a panic.
        let exit = catch_unwind(AssertUnwindSafe(|| exec.cpu.step()));
        let exit = exit.map_err(|_| ExecError::Panicked { pc })?;
        exec.cpu.vcpu_mut().drain_mem_records(&mut exec.records);
        match exit {
            X86Exit::Yield => {}
            other => {
                return Err(ExecError::Stopped {
                    pc,
                    why: format!("{other:x?}"),
                });
            }
        }
        exec.clock
            .advance_retired(1)
            .expect("the clock counts instructions");
        for r in &exec.records {
            let write = match r.access {
                MemAccess::Exec => continue,
                MemAccess::Read => false,
                MemAccess::Write => true,
            };
            // The record holds only the low eight bytes of a wider access.
            if r.size > 8 {
                return Err(ExecError::WideAccess {
                    addr: r.addr,
                    size: r.size,
                });
            }
            exec.accesses.push(Access {
                write,
                size: r.size,
                addr: r.addr,
                value: r.value,
            });
        }
        Ok(&exec.accesses)
    }
}

/// The registers of a thread, as far as [`Cpu`] has them.
pub(crate) fn state(thread: &X86UserCpu) -> Cpu {
    let vcpu = thread.vcpu();
    let r = vcpu.user_regs();
    let mut cpu = Cpu {
        pc: r.rip,
        ..Cpu::default()
    };
    cpu.lanes[..16].copy_from_slice(&[
        r.rax, r.rcx, r.rdx, r.rbx, r.rsp, r.rbp, r.rsi, r.rdi, r.r8, r.r9, r.r10, r.r11, r.r12,
        r.r13, r.r14, r.r15,
    ]);
    cpu.lanes[16..48].copy_from_slice(r.xmm.as_flattened());
    cpu.set(Reg::FS_BASE, vcpu.fs_base());
    cpu.set(Reg::GS_BASE, vcpu.gs_base());
    cpu.set_rflags(vcpu.user_rflags());
    cpu
}

/// General registers in the order of [`Reg`].
fn gprs(r: &mut Registers) -> [&mut u64; 16] {
    [
        &mut r.rax, &mut r.rcx, &mut r.rdx, &mut r.rbx, &mut r.rsp, &mut r.rbp, &mut r.rsi,
        &mut r.rdi, &mut r.r8, &mut r.r9, &mut r.r10, &mut r.r11, &mut r.r12, &mut r.r13,
        &mut r.r14, &mut r.r15,
    ]
}

fn xmm(cpu: &Cpu) -> &[u64] {
    &cpu.lanes[16..48]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mem::Prot;
    use crate::micro::Flag;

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

    /// bts [rcx], rax with the smallest distance there is. RAX computes with it
    /// in a way that overflows.
    #[test]
    fn a_panic_of_rax_is_an_error() {
        let (image, mut cpu) = guest(&[0x48, 0x0f, 0xab, 0x01]);
        cpu.set(Reg::RAX, 1 << 63);
        cpu.set(Reg::RCX, CODE);
        let mut exec = Executor::new(&image, &cpu).unwrap();
        let stopped = exec.start().step().map(|a| a.to_vec());
        if cfg!(debug_assertions) {
            let panicked = matches!(stopped, Err(ExecError::Panicked { pc: CODE }));
            assert!(panicked, "{stopped:?}");
        } else {
            assert!(stopped.is_err(), "{stopped:?}");
        }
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
