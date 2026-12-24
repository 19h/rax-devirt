//! Translations against the processor this runs on.
//!
//! Everything else in the crate compares a translation with RAX, which cannot
//! show a mistake that RAX's lifter and its interpreter share. Here a child
//! process executes single random instructions under ptrace, and the machine
//! that replays use executes their translations on the same state.
//!
//! The test is ignored by default because its result depends on the processor.
//!
//! `cargo test --test native -- --ignored --nocapture`
//!
//! `NATIVE_SECONDS` sets how long it runs, `NATIVE_SEED` what it tries.
#![cfg(all(target_os = "linux", target_arch = "x86_64"))]
#![allow(unsafe_code)]

use devirt::cpu::Cpu;
use devirt::lift::translate;
use devirt::machine::{Machine, Stop};
use devirt::mem::{Denied, Image, PAGE, Prot};
use devirt::micro::{Fault, Micro, Reg, Uop};
use std::collections::BTreeMap;
use std::ffi::{c_char, c_int, c_long, c_uint, c_void};
use std::sync::Arc;
use std::time::{Duration, Instant};

const CODE: u64 = 0x40_0000;
const CODE_LEN: u64 = 0x1000;
/// Where in the page the instruction is.
const AT: u64 = CODE + 0x100;
/// Data below 2 GiB, just below and just above 4 GiB. An address that should
/// wrap around at 32 bits and does not is found with the last one.
const REGIONS: [u64; 4] = [0x2_0000, 0x1000_0000, 0xf000_0000, 0x1_0002_0000];
const LEN: u64 = 0x1_0000;

const SIGFPE: c_int = 8;
const SIGBUS: c_int = 7;
const SIGSEGV: c_int = 11;
const SIGTRAP: c_int = 5;

unsafe extern "C" {
    fn fork() -> c_int;
    fn ptrace(request: c_long, pid: c_long, addr: *mut c_void, data: *mut c_void) -> c_long;
    fn waitpid(pid: c_int, status: *mut c_int, options: c_int) -> c_int;
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn memfd_create(name: *const c_char, flags: c_uint) -> c_int;
    fn ftruncate(fd: c_int, len: i64) -> c_int;
    fn raise(signal: c_int) -> c_int;
    fn kill(pid: c_int, signal: c_int) -> c_int;
}

/// `struct user_regs_struct`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Regs {
    r15: u64,
    r14: u64,
    r13: u64,
    r12: u64,
    rbp: u64,
    rbx: u64,
    r11: u64,
    r10: u64,
    r9: u64,
    r8: u64,
    rax: u64,
    rcx: u64,
    rdx: u64,
    rsi: u64,
    rdi: u64,
    orig_rax: u64,
    rip: u64,
    cs: u64,
    eflags: u64,
    rsp: u64,
    ss: u64,
    fs_base: u64,
    gs_base: u64,
    ds: u64,
    es: u64,
    fs: u64,
    gs: u64,
}

/// A process that executes one instruction at a time.
struct Native {
    pid: c_int,
    regs: Regs,
    /// Its x87 and SSE state, in the format of FXSAVE.
    fp: [u8; 512],
    /// This process's view of the memory they share: code, then data.
    code: *mut u8,
    data: [*mut u8; REGIONS.len()],
}

/// Map a part of a shared file, at `at` unless that is 0.
fn share(at: u64, len: u64, prot: c_int, fd: c_int, offset: u64) -> *mut u8 {
    const SHARED: c_int = 1;
    const FIXED_NOREPLACE: c_int = 0x10_0000;
    let flags = SHARED | if at == 0 { 0 } else { FIXED_NOREPLACE };
    // SAFETY: without an address this only adds a mapping, and with one it
    // fails rather than replace another.
    let p = unsafe {
        mmap(
            at as *mut c_void,
            len as usize,
            prot,
            flags,
            fd,
            offset as i64,
        )
    };
    assert_ne!(p as i64, -1, "cannot map {at:#x}");
    p.cast()
}

impl Native {
    fn start() -> Native {
        const READ_WRITE: c_int = 3;
        const READ_EXECUTE: c_int = 5;
        const TRACEME: c_long = 0;
        const SETOPTIONS: c_long = 0x4200;
        const EXITKILL: usize = 0x10_0000;
        const SIGSTOP: c_int = 19;
        let null = std::ptr::null_mut;
        let offset = |i: usize| CODE_LEN + i as u64 * LEN;
        // SAFETY: the file is new and has the size that is mapped. The child
        // only makes system calls between fork and the first stop, and after
        // that it only executes what the parent sets up.
        unsafe {
            let fd = memfd_create(c"devirt".as_ptr(), 0);
            assert!(fd >= 0);
            assert_eq!(ftruncate(fd, offset(REGIONS.len()) as i64), 0);
            let code = share(0, CODE_LEN, READ_WRITE, fd, 0);
            let data = [0, 1, 2, 3].map(|i| share(0, LEN, READ_WRITE, fd, offset(i)));
            let pid = fork();
            assert!(pid >= 0);
            if pid == 0 {
                share(CODE, CODE_LEN, READ_EXECUTE, fd, 0);
                for (i, &at) in REGIONS.iter().enumerate() {
                    share(at, LEN, READ_WRITE, fd, offset(i));
                }
                ptrace(TRACEME, 0, null(), null());
                raise(SIGSTOP);
                std::process::abort();
            }
            let mut native = Native {
                pid,
                regs: Regs::default(),
                fp: [0; 512],
                code,
                data,
            };
            assert_eq!(native.wait(), SIGSTOP);
            native.request(SETOPTIONS, EXITKILL as *mut c_void);
            let mut regs = Regs::default();
            native.request(GETREGS, (&raw mut regs).cast());
            native.regs = regs;
            let mut fp = [0; 512];
            native.request(GETFPREGS, (&raw mut fp).cast());
            native.fp = fp;
            native
        }
    }

    /// `data` must be what the request expects.
    fn request(&self, request: c_long, data: *mut c_void) {
        // SAFETY: the child is stopped, and the callers pass a buffer of the
        // right size or a number.
        let result = unsafe { ptrace(request, self.pid as c_long, std::ptr::null_mut(), data) };
        let error = std::io::Error::last_os_error();
        assert_ne!(result, -1, "ptrace request {request}: {error}");
    }

    /// The signal that stops the child next.
    fn wait(&self) -> c_int {
        let mut status = 0;
        // SAFETY: `status` is written and nothing else.
        let pid = unsafe { waitpid(self.pid, &mut status, 0) };
        assert_eq!((pid, status & 0xff), (self.pid, 0x7f), "the child is gone");
        status >> 8 & 0xff
    }

    fn set(&mut self, cpu: &Cpu, sse: bool) {
        let r = |n: u8| cpu.reg(Reg::gpr(n));
        let mut regs = Regs {
            rax: r(0),
            rcx: r(1),
            rdx: r(2),
            rbx: r(3),
            rsp: r(4),
            rbp: r(5),
            rsi: r(6),
            rdi: r(7),
            r8: r(8),
            r9: r(9),
            r10: r(10),
            r11: r(11),
            r12: r(12),
            r13: r(13),
            r14: r(14),
            r15: r(15),
            fs_base: cpu.reg(Reg::FS_BASE),
            gs_base: cpu.reg(Reg::GS_BASE),
            rip: cpu.pc,
            eflags: cpu.rflags(),
            // Not in a system call.
            orig_rax: u64::MAX,
            ..self.regs
        };
        self.request(SETREGS, (&raw mut regs).cast());
        if sse {
            for n in 0..32 {
                let at = XMM_IN_FXSAVE + 8 * n;
                let lane = cpu.lanes[FIRST_XMM_LANE + n];
                self.fp[at..at + 8].copy_from_slice(&lane.to_le_bytes());
            }
            let mut fp = self.fp;
            self.request(SETFPREGS, (&raw mut fp).cast());
        }
    }

    /// The state now. SSE registers are those of `before` unless `sse`.
    fn get(&mut self, before: &Cpu, sse: bool) -> Cpu {
        let mut r = Regs::default();
        self.request(GETREGS, (&raw mut r).cast());
        let mut cpu = before.clone();
        cpu.pc = r.rip;
        cpu.lanes[..16].copy_from_slice(&[
            r.rax, r.rcx, r.rdx, r.rbx, r.rsp, r.rbp, r.rsi, r.rdi, r.r8, r.r9, r.r10, r.r11,
            r.r12, r.r13, r.r14, r.r15,
        ]);
        cpu.set(Reg::FS_BASE, r.fs_base);
        cpu.set(Reg::GS_BASE, r.gs_base);
        cpu.set_rflags(r.eflags);
        if sse {
            let mut fp = [0u8; 512];
            self.request(GETFPREGS, (&raw mut fp).cast());
            for n in 0..32 {
                let at = XMM_IN_FXSAVE + 8 * n;
                let lane = fp[at..at + 8].try_into().unwrap();
                cpu.lanes[FIRST_XMM_LANE + n] = u64::from_le_bytes(lane);
            }
        }
        cpu
    }

    /// Execute one instruction. Returns the signal that it causes, if any.
    fn step(&mut self) -> Option<c_int> {
        const SINGLESTEP: c_long = 9;
        self.request(SINGLESTEP, std::ptr::null_mut());
        Some(self.wait()).filter(|&s| s != SIGTRAP)
    }

    fn write_code(&mut self, code: &[u8]) {
        assert!(code.len() <= 16);
        // SAFETY: the mapping has CODE_LEN bytes, and the child is stopped.
        unsafe {
            let at = self.code.add((AT - CODE) as usize);
            std::ptr::copy_nonoverlapping(code.as_ptr(), at, code.len());
        }
    }

    fn region(&self, i: usize) -> &[u8] {
        // SAFETY: the mapping has LEN bytes, and the child is stopped.
        unsafe { std::slice::from_raw_parts(self.data[i], LEN as usize) }
    }

    fn write_region(&mut self, i: usize, bytes: &[u8]) {
        assert_eq!(bytes.len() as u64, LEN);
        // SAFETY: as for `region`.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data[i], bytes.len()) }
    }

    /// True if the child can read its memory at `addr`.
    fn can_read(&self, addr: u64) -> bool {
        std::fs::File::open(format!("/proc/{}/mem", self.pid)).is_ok_and(|file| {
            std::os::unix::fs::FileExt::read_at(&file, &mut [0], addr).is_ok_and(|n| n == 1)
        })
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: the child is ours and has not been waited for.
        unsafe { kill(self.pid, 9) };
    }
}

const GETREGS: c_long = 12;
const SETREGS: c_long = 13;
const GETFPREGS: c_long = 14;
const SETFPREGS: c_long = 15;
const XMM_IN_FXSAVE: usize = 160;
/// Position of the lower half of xmm0 in [`Cpu::lanes`].
const FIRST_XMM_LANE: usize = 16;

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ z >> 30).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ z >> 27).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ z >> 31
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn one_in(&mut self, n: u64) -> bool {
        self.below(n) == 0
    }

    fn pick<T: Copy>(&mut self, from: &[T]) -> T {
        from[self.below(from.len() as u64) as usize]
    }

    /// Often close to a power of two or its complement.
    fn word(&mut self) -> u64 {
        match self.below(8) {
            0..=3 => {
                let edge = 1u64 << self.pick(&[0, 4, 7, 8, 15, 16, 31, 32, 63]);
                let near = edge.wrapping_add(self.below(3)).wrapping_sub(1);
                if self.one_in(3) { !near } else { near }
            }
            4 | 5 => self.next() >> self.below(64),
            _ => self.next(),
        }
    }

    /// An address in one of the regions, sometimes at its edge.
    fn pointer(&mut self) -> u64 {
        let around = match self.below(8) {
            0 => 0x1000 * (1 + self.below(14)) + self.below(17) - 8,
            1 => LEN - self.below(20),
            2 => self.below(16),
            _ => 0x100 + self.below(LEN - 0x400),
        };
        self.pick(&REGIONS) + around
    }
}

const PREFIXES: [u8; 11] = [
    0x66, 0x67, 0xf2, 0xf3, 0xf0, 0x2e, 0x3e, 0x26, 0x36, 0x64, 0x65,
];

/// Random bytes in the shape of an instruction.
struct Case {
    code: Vec<u8>,
    /// Offset of the opcode and number of its bytes.
    at: usize,
    opcode: usize,
    base: Option<u8>,
    index: Option<(u8, u8)>,
    disp: i64,
    /// The register field.
    reg: u8,
}

fn case(rng: &mut Rng) -> Case {
    let mut code: Vec<u8> = (0..rng.pick(&[0, 0, 0, 1, 1, 1, 2, 2, 3]))
        .map(|_| rng.pick(&PREFIXES))
        .collect();
    let mut rex = 0;
    if rng.one_in(2) {
        rex = 0x40 | rng.below(16) as u8;
        code.push(rex);
    } else if rng.one_in(10) {
        // One that is not the last prefix has no effect.
        code.insert(0, 0x40 | rng.below(16) as u8);
    }
    let at = code.len();
    let b = rng.next() as u8;
    match rng.below(10) {
        0..=4 => {
            if b == 0x0f || PREFIXES.contains(&b) || b >> 4 == 4 {
                return case(rng);
            }
            code.push(b);
        }
        5..=7 => code.extend([0x0f, b]),
        8 => code.extend([0x0f, 0x38, if rng.one_in(2) { b } else { b | 0xf0 }]),
        _ => code.extend([0x0f, 0x3a, if rng.one_in(2) { b } else { b & 0x3f }]),
    }
    let opcode = code.len() - at;
    let field = rng.below(8) as u8;
    let mut out = Case {
        code,
        at,
        opcode,
        base: None,
        index: None,
        disp: 0,
        reg: field | (rex & 4) << 1,
    };
    let rm = rng.below(8) as u8;
    let mode = rng.pick(&[0, 1, 2, 3, 3]);
    out.code.push(mode << 6 | field << 3 | rm);
    if mode != 3 {
        let mut absolute = mode == 0 && rm == 5;
        out.base = Some(rm | (rex & 1) << 3);
        if rm == 4 {
            let sib = rng.next() as u8;
            out.code.push(sib);
            let index = sib >> 3 & 7 | (rex & 2) << 2;
            out.index = (index != 4).then_some((index, sib >> 6));
            out.base = Some(sib & 7 | (rex & 1) << 3);
            absolute = mode == 0 && sib & 7 == 5;
        }
        let small = [0i64, 1, 8, 0x44, 0x7f, -0x80, -8, -1];
        if absolute {
            out.base = None;
            let mut target = rng.pointer();
            if rm == 5 {
                target = target.wrapping_sub(AT + 9);
            }
            out.code.extend((target as u32).to_le_bytes());
        } else if mode == 1 {
            out.disp = rng.pick(&small);
            out.code.push(out.disp as u8);
        } else if mode == 2 {
            out.disp = match rng.below(4) {
                0 => rng.next() as i32 as i64,
                1 => -(rng.below(0x8000) as i64),
                _ => rng.pick(&small),
            };
            out.code.extend((out.disp as u32).to_le_bytes());
        }
    }
    if matches!(out.code[at], 0xa0..=0xa3) && rng.one_in(2) {
        // MOV with an absolute address.
        out.code.truncate(at + 1);
        out.code.extend(rng.pointer().to_le_bytes());
    }
    while out.code.len() < 15 {
        let b = match rng.below(4) {
            0 => rng.pick(&[0, 0x80, 0xff, 1, 0x7f]),
            1 => rng.below(70) as u8,
            _ => rng.next() as u8,
        };
        out.code.push(b);
    }
    out.code.truncate(15);
    out
}

/// A state in which the operand of the instruction is mostly in a region.
fn state(rng: &mut Rng, case: &Case) -> Cpu {
    let mut cpu = Cpu {
        pc: AT,
        ..Cpu::default()
    };
    for lane in &mut cpu.lanes[..FIRST_XMM_LANE + 32] {
        *lane = if rng.one_in(6) {
            rng.pointer()
        } else {
            rng.word()
        };
    }
    if !rng.one_in(16) {
        cpu.set(Reg::RSP, rng.pointer());
    }
    if !rng.one_in(3) {
        // A shift count, often with something above the low byte.
        let high = (rng.next() << 8) * rng.below(2);
        cpu.set(Reg::RCX, high | rng.below(70));
    }
    let prefixes = &case.code[..case.at];
    let opcode = &case.code[case.at..case.at + case.opcode];
    if matches!(opcode, [0x0f, 0xa3 | 0xab | 0xb3 | 0xbb]) && !rng.one_in(4) {
        // An offset in bits.
        let offset = rng.next() as i64 >> rng.pick(&[46, 50, 58]);
        cpu.set(Reg::gpr(case.reg), offset as u64);
    }
    for base in [Reg::FS_BASE, Reg::GS_BASE] {
        let value = match rng.below(4) {
            0 => 0,
            1 => rng.pointer(),
            2 => rng.below(0x100),
            _ => rng.pick(&[1 << 32, 1 << 31, (1 << 47) - 0x2000]),
        };
        cpu.set(base, value);
    }
    if !rng.one_in(16) {
        let segment = if prefixes.contains(&0x64) {
            cpu.reg(Reg::FS_BASE)
        } else if prefixes.contains(&0x65) {
            cpu.reg(Reg::GS_BASE)
        } else {
            0
        };
        let short = prefixes.contains(&0x67);
        let above = |rng: &mut Rng, value: u64| {
            // With 32-bit addresses the upper half must not matter.
            if short && !rng.one_in(4) {
                value & 0xffff_ffff | rng.next() << 32
            } else {
                value
            }
        };
        let mut offset = 0;
        if let Some((index, scale)) = case.index.filter(|i| case.base != Some(i.0)) {
            let value = rng.below(64).wrapping_sub(32 * rng.below(2));
            offset = value << scale;
            let value = above(rng, value);
            cpu.set(Reg::gpr(index), value);
        }
        if let Some(base) = case.base {
            let value = rng.pointer().wrapping_sub(segment);
            let value = value.wrapping_sub(case.disp as u64).wrapping_sub(offset);
            let value = above(rng, value);
            cpu.set(Reg::gpr(base), value);
        }
    }
    // IF is always set for a user, and NT may be. TF is set because the
    // processor steps, and PUSHF shows it.
    cpu.set_rflags(rng.next() & 0x4cd5 | 1 << 9 | TRAP);
    cpu
}

const TRAP: u64 = 1 << 8;
const RESUME: u64 = 1 << 16;
const IDENTIFICATION: u64 = 1 << 21;

#[derive(Default)]
struct Tally {
    encodings: u64,
    steps: u64,
    faults: u64,
    opcodes: BTreeMap<Vec<u8>, u64>,
    /// How often each kind of difference was seen, and the first of its kind.
    differences: BTreeMap<String, (u64, String)>,
}

/// The program that both sides have in memory.
struct Sides {
    native: Native,
    machine: Machine,
    /// ID, which ptrace cannot change, so it is what the last POPF left.
    identification: u64,
}

impl Sides {
    fn new(rng: &mut Rng) -> Sides {
        let mut native = Native::start();
        let mut image = Image::new();
        for (i, &at) in REGIONS.iter().enumerate() {
            let mut bytes = Vec::new();
            while (bytes.len() as u64) < LEN {
                let word = if rng.one_in(4) {
                    rng.pointer()
                } else {
                    rng.word()
                };
                bytes.extend(word.to_le_bytes());
            }
            native.write_region(i, &bytes);
            image.map_zero(at, LEN, Prot::DATA);
            image.write(at, &bytes).unwrap();
        }
        Sides {
            native,
            machine: Machine::new(Arc::new(image), Cpu::default()),
            identification: 0,
        }
    }

    /// Execute on both sides. `Ok(false)` if both fault.
    fn step(&mut self, micro: &Micro, state: &Cpu, sse: bool) -> Result<bool, String> {
        let mut before = state.clone();
        before.set_rflags(state.rflags() | self.identification);
        self.native.set(&before, sse);
        let signal = self.native.step();
        let mut after = self.native.get(&before, sse);
        self.identification = after.rflags() & IDENTIFICATION;
        self.machine.set_cpu(&before);
        let result = self.machine.execute(micro, &after);
        match (result, signal) {
            (Ok(()), None) => {}
            (Ok(()), Some(signal)) => return Err(format!("only the processor stops: {signal}")),
            (Err(Stop::Fault(Fault::AlignmentCheck)), None) if after.rflags() >> 18 & 1 == 1 => {
                return Ok(false);
            }
            // The child is stepped, so its own TF is not to be seen.
            (Err(Stop::Fault(Fault::SingleStep)), None)
                if self.machine.accesses[0].value >> 8 & 1 == 1 =>
            {
                return Ok(false);
            }
            (Err(Stop::Memory(Denied::Unmapped { addr, .. })), None)
                if self.native.can_read(addr) =>
            {
                // The child has more memory than the machine.
                return Ok(false);
            }
            (Err(stop), None) => return Err(format!("only the translation stops: {stop}")),
            (Err(stop), Some(signal)) => {
                let right = match stop {
                    Stop::Fault(Fault::DivideError) => signal == SIGFPE,
                    Stop::Fault(Fault::AlignmentCheck | Fault::SingleStep) => false,
                    _ => signal == SIGSEGV || signal == SIGBUS,
                };
                return if right {
                    Ok(false)
                } else {
                    Err(format!("signal {signal}, the translation stops: {stop}"))
                };
            }
        }
        // RF and TF belong to stepping.
        let mut ours = self.machine.cpu.clone();
        for cpu in [&mut ours, &mut after] {
            cpu.set_rflags(cpu.rflags() & !(RESUME | TRAP));
        }
        let all = after.differences(&ours);
        if all.is_empty() {
            return Ok(true);
        }
        let text: Vec<String> = all.iter().map(|d| d.to_string()).collect();
        Err(format!("processor != translation: {}", text.join(", ")))
    }

    /// Compare the data and make it the same again. `everywhere`, or only
    /// around the last accesses.
    fn memory(&mut self, everywhere: bool) -> Result<(), String> {
        // An access has up to 8 bytes, so it can begin on the page before.
        let near = |page: u64, addr: u64| addr.wrapping_sub(page - 8) < PAGE as u64 + 8;
        let touched: Vec<u64> = self.machine.accesses.iter().map(|a| a.addr).collect();
        let mut result = Ok(());
        for (i, &start) in REGIONS.iter().enumerate() {
            for page in (0..LEN).step_by(PAGE) {
                let addr = start + page;
                if !everywhere && !touched.iter().any(|&a| near(addr, a)) {
                    continue;
                }
                let theirs = &self.native.region(i)[page as usize..][..PAGE];
                let ours = self.machine.mem.page_bytes(addr).unwrap();
                if ours == theirs {
                    continue;
                }
                let fixes: Vec<(u64, u8)> = (0..PAGE)
                    .filter(|&k| ours[k] != theirs[k])
                    .map(|k| (addr + k as u64, theirs[k]))
                    .collect();
                result = Err(format!("memory differs: at {:#x}", fixes[0].0));
                for (at, byte) in fixes {
                    self.machine.mem.store(at, 1, byte as u64).unwrap();
                }
            }
        }
        result
    }
}

fn hex(code: &[u8]) -> String {
    let all: Vec<String> = code.iter().map(|b| format!("{b:02x}")).collect();
    all.join(" ")
}

fn compare(seed: u64, time: Duration) -> Tally {
    let begun = Instant::now();
    let mut rng = Rng(seed);
    let mut sides = Sides::new(&mut rng);
    let mut tally = Tally::default();
    while begun.elapsed() < time {
        let case = case(&mut rng);
        let Ok(micro) = translate(AT, &case.code) else {
            continue;
        };
        tally.encodings += 1;
        let opcode = &case.code[case.at..case.at + case.opcode];
        *tally.opcodes.entry(opcode.to_vec()).or_default() += 1;
        sides.native.write_code(&case.code);
        let sse = micro.ops.iter().any(|op| {
            let (Uop::Get { reg, .. } | Uop::Set { reg, .. }) = op else {
                return false;
            };
            (FIRST_XMM_LANE..FIRST_XMM_LANE + 32).contains(&(reg.0 as usize))
        });
        for _ in 0..12 {
            let state = state(&mut rng, &case);
            tally.steps += 1;
            let mut result = sides.step(&micro, &state, sse);
            let stopped = !matches!(result, Ok(true));
            tally.faults += (result == Ok(false)) as u64;
            // What a translation did before it stopped does not count.
            let memory = sides.memory(tally.steps % 256 == 0);
            if !stopped {
                result = result.and(memory.map(|()| true));
            }
            if let Err(why) = result {
                let kind = why.split([':', '=']).next().unwrap();
                let key = format!("{} {kind}", hex(opcode));
                let text = format!("{} {state:x?}: {why}", hex(micro.code()));
                let entry = tally.differences.entry(key).or_insert((0, text));
                entry.0 += 1;
            }
        }
    }
    tally
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

#[test]
#[ignore = "depends on the processor and needs ptrace"]
fn translations_agree_with_the_processor() {
    let time = Duration::from_secs(setting("NATIVE_SECONDS", 20));
    let seed = setting("NATIVE_SEED", 1);
    let all: Vec<Tally> = std::thread::scope(|scope| {
        let threads: Vec<_> = (0..8)
            .map(|n| scope.spawn(move || compare(seed << 32 | n << 24, time)))
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    let sum = |f: fn(&Tally) -> u64| all.iter().map(f).sum::<u64>();
    let mut opcodes: BTreeMap<&[u8], u64> = BTreeMap::new();
    let mut differences: BTreeMap<&str, (u64, &str)> = BTreeMap::new();
    for tally in &all {
        for (opcode, n) in &tally.opcodes {
            *opcodes.entry(opcode).or_default() += n;
        }
        for (key, (n, text)) in &tally.differences {
            differences.entry(key).or_insert((0, text)).0 += n;
        }
    }
    println!(
        "{} encodings of {} opcodes, {} steps, {} stopped on both sides",
        sum(|t| t.encodings),
        opcodes.len(),
        sum(|t| t.steps),
        sum(|t| t.faults),
    );
    for (key, (n, text)) in &differences {
        println!("{key}, {n} times, e.g. {text}");
    }
    assert!(differences.is_empty(), "{} kinds differ", differences.len());
    assert!(sum(|t| t.steps) > 10_000);
}
