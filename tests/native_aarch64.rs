//! Translations of AArch64 instructions against the processor this runs on.
//!
//! As in `native.rs`, this finds the mistakes that RAX's lifter and its
//! interpreter share, which no other test can show. The words are those of the
//! sweep in `src/lift/aarch64/tests.rs`. Each is executed in this process, in
//! the middle of code that loads all registers before it and stores them
//! after it.
//!
//! That code needs a register for the address of the state. It is one that the
//! instruction does not name, and it takes no part in the comparison. Neither
//! does X18, which belongs to the system on macOS.
//!
//! The test is ignored by default because its result depends on the processor.
//!
//! `cargo test --test native_aarch64 -- --ignored --nocapture`
//!
//! `NATIVE_STATES` sets how many states each word is executed in, and
//! `NATIVE_SEED` which ones.
#![cfg(all(target_os = "macos", target_arch = "aarch64"))]
#![allow(unsafe_code)]

use devirt::cpu::Cpu;
use devirt::lift::translate_in;
use devirt::machine::{Machine, Stop};
use devirt::mem::{Denied, Image, Isa, PAGE, Prot};
use devirt::micro::{Family, Fault, Flow, Micro, Reg};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::ffi::{c_int, c_void};
use std::mem::offset_of;
use std::ptr::null_mut;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

const SIGILL: c_int = 4;
const SIGTRAP: c_int = 5;
const SIGBUS: c_int = 10;
const SIGSEGV: c_int = 11;

const PROT_NONE: c_int = 0;
const PROT_READ: c_int = 1;
const PROT_WRITE: c_int = 2;
const PROT_EXEC: c_int = 4;

/// `struct sigaction` of macOS.
#[repr(C)]
struct Action {
    handler: usize,
    mask: u32,
    flags: c_int,
}

/// `stack_t` of macOS.
#[repr(C)]
struct SignalStack {
    start: *mut c_void,
    size: usize,
    flags: c_int,
}

unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: c_int,
        flags: c_int,
        fd: c_int,
        offset: i64,
    ) -> *mut c_void;
    fn mprotect(addr: *mut c_void, len: usize, prot: c_int) -> c_int;
    fn munmap(addr: *mut c_void, len: usize) -> c_int;
    fn sigaction(signal: c_int, new: *const Action, old: *mut Action) -> c_int;
    fn sigaltstack(new: *const SignalStack, old: *mut SignalStack) -> c_int;
    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

/// The registers before and after an instruction, and those of the code that
/// called it.
#[repr(C, align(16))]
#[derive(Default)]
struct Context {
    v: [[u64; 2]; 32],
    x: [u64; 31],
    sp: u64,
    nzcv: u64,
    fpcr: u64,
    fpsr: u64,
    /// Which of the ways out of the code was taken.
    exit: u64,
    host_v: [[u64; 2]; 8],
    /// X19 to X30
    host_x: [u64; 12],
    host_sp: u64,
    host_fpcr: u64,
}

/// Instructions of the code around the one that is tested.
mod a64 {
    pub const RET: u32 = 0xd65f_03c0;
    pub const X1_FROM_SP: u32 = 0x9100_03e1;
    pub const SP_FROM_X1: u32 = 0x9100_003f;
    pub const X1_FROM_NZCV: u32 = 0xd53b_4201;
    pub const NZCV_FROM_X1: u32 = 0xd51b_4201;
    pub const X1_FROM_FPCR: u32 = 0xd53b_4401;
    pub const FPCR_FROM_X1: u32 = 0xd51b_4401;
    pub const X1_FROM_FPSR: u32 = 0xd53b_4421;
    pub const FPSR_FROM_X1: u32 = 0xd51b_4421;

    pub fn load_x(register: u32, base: u32, offset: usize) -> u32 {
        0xf940_0000 | (offset as u32 / 8) << 10 | base << 5 | register
    }

    pub fn store_x(register: u32, base: u32, offset: usize) -> u32 {
        0xf900_0000 | (offset as u32 / 8) << 10 | base << 5 | register
    }

    pub fn load_q(register: u32, base: u32, offset: usize) -> u32 {
        0x3dc0_0000 | (offset as u32 / 16) << 10 | base << 5 | register
    }

    pub fn store_q(register: u32, base: u32, offset: usize) -> u32 {
        0x3d80_0000 | (offset as u32 / 16) << 10 | base << 5 | register
    }

    pub fn copy(to: u32, from: u32) -> u32 {
        0xaa00_03e0 | from << 16 | to
    }

    pub fn x1_from_number(number: u32) -> u32 {
        0xd280_0001 | number << 5
    }
}

fn at_x(n: usize) -> usize {
    offset_of!(Context, x) + 8 * n
}

fn at_v(n: usize) -> usize {
    offset_of!(Context, v) + 16 * n
}

fn at_host_x(n: usize) -> usize {
    offset_of!(Context, host_x) + 8 * (n - 19)
}

fn at_host_v(n: usize) -> usize {
    offset_of!(Context, host_v) + 16 * (n - 8)
}

/// General registers that are compared if the code uses `scratch`.
fn tested_registers(scratch: u8) -> impl Iterator<Item = u8> {
    (0..31).filter(move |&n| n != 18 && n != scratch)
}

/// With the address of a [`Context`] in X0: save the registers of the caller,
/// and load those of the context. `scratch` keeps the address.
fn enter(scratch: u8) -> Vec<u32> {
    let mut code = Vec::new();

    for n in 19..31 {
        code.push(a64::store_x(n, 0, at_host_x(n as usize)));
    }
    for n in 8..16 {
        code.push(a64::store_q(n, 0, at_host_v(n as usize)));
    }
    code.push(a64::X1_FROM_SP);
    code.push(a64::store_x(1, 0, offset_of!(Context, host_sp)));
    code.push(a64::X1_FROM_FPCR);
    code.push(a64::store_x(1, 0, offset_of!(Context, host_fpcr)));

    for (offset, set) in [
        (offset_of!(Context, sp), a64::SP_FROM_X1),
        (offset_of!(Context, nzcv), a64::NZCV_FROM_X1),
        (offset_of!(Context, fpcr), a64::FPCR_FROM_X1),
        (offset_of!(Context, fpsr), a64::FPSR_FROM_X1),
    ] {
        code.push(a64::load_x(1, 0, offset));
        code.push(set);
    }
    for n in 0..32 {
        code.push(a64::load_q(n, 0, at_v(n as usize)));
    }

    let scratch_number = u32::from(scratch);
    code.push(a64::copy(scratch_number, 0));

    for n in tested_registers(scratch) {
        code.push(a64::load_x(n.into(), scratch_number, at_x(n.into())));
    }

    code
}

/// Store all registers in the context, with `exit` as the way that led here,
/// and return to the caller.
fn leave(scratch: u8, exit: u32) -> Vec<u32> {
    let scratch_number = u32::from(scratch);
    let mut code = Vec::new();

    for n in tested_registers(scratch) {
        code.push(a64::store_x(n.into(), scratch_number, at_x(n.into())));
    }

    code.push(a64::copy(0, scratch_number));

    for n in 0..32 {
        code.push(a64::store_q(n, 0, at_v(n as usize)));
    }
    for (get, offset) in [
        (a64::X1_FROM_SP, offset_of!(Context, sp)),
        (a64::X1_FROM_NZCV, offset_of!(Context, nzcv)),
        (a64::X1_FROM_FPCR, offset_of!(Context, fpcr)),
        (a64::X1_FROM_FPSR, offset_of!(Context, fpsr)),
        (a64::x1_from_number(exit), offset_of!(Context, exit)),
    ] {
        code.push(get);
        code.push(a64::store_x(1, 0, offset));
    }
    code.extend(return_to_caller());

    code
}

/// With the address of the context in X0.
fn return_to_caller() -> Vec<u32> {
    let mut code = vec![
        a64::load_x(1, 0, offset_of!(Context, host_sp)),
        a64::SP_FROM_X1,
        a64::load_x(1, 0, offset_of!(Context, host_fpcr)),
        a64::FPCR_FROM_X1,
    ];

    for n in 8..16 {
        code.push(a64::load_q(n, 0, at_host_v(n as usize)));
    }
    for n in 19..31 {
        code.push(a64::load_x(n, 0, at_host_x(n as usize)));
    }
    code.push(a64::RET);

    code
}

/// What the handler needs to end an instruction that faults.
#[derive(Clone, Copy)]
struct Running {
    context: *mut Context,
    /// Address of [`return_to_caller`].
    way_out: u64,
    signal: c_int,
}

const NOTHING: Running = Running {
    context: null_mut(),
    way_out: 0,
    signal: 0,
};

thread_local! {
    static RUNNING: Cell<Running> = const { Cell::new(NOTHING) };
}

/// Go on with [`return_to_caller`] after the instruction that faulted.
extern "C" fn on_signal(signal: c_int, _: *mut c_void, state: *mut c_void) {
    /// Offsets in `ucontext_t` and in the `mcontext_t` that it points to.
    const MACHINE_STATE: usize = 48;
    const X0: usize = 16;
    const PC: usize = 272;

    let running = RUNNING.get();

    if running.context.is_null() {
        // This is a mistake of the test. Without a handler it ends the process.
        catch_signals(0, 0);

        return;
    }

    RUNNING.set(Running { signal, ..running });

    // SAFETY: the system passes a valid `ucontext_t`, whose layout is fixed.
    unsafe {
        let registers: *mut u8 = state.byte_add(MACHINE_STATE).cast::<*mut u8>().read();
        let x0: *mut u64 = registers.add(X0).cast();
        let pc: *mut u64 = registers.add(PC).cast();
        x0.write(running.context as u64);
        pc.write(running.way_out);
    }
}

/// Let `handler` take the signals of faults.
fn catch_signals(handler: usize, flags: c_int) {
    let action = Action {
        handler,
        mask: 0,
        flags,
    };

    for signal in [SIGILL, SIGTRAP, SIGBUS, SIGSEGV] {
        // SAFETY: the action is valid, and the handler only changes what the
        // thread does next.
        let result = unsafe { sigaction(signal, &action, null_mut()) };
        assert_eq!(result, 0);
    }
}

/// The stack pointer can have any value when an instruction faults.
fn use_signal_stack() {
    const SIZE: usize = 1 << 17;
    let memory = Vec::leak(vec![0u8; SIZE]);
    let stack = SignalStack {
        start: memory.as_mut_ptr().cast(),
        size: SIZE,
        flags: 0,
    };

    // SAFETY: the memory is never freed.
    let result = unsafe { sigaltstack(&stack, null_mut()) };
    assert_eq!(result, 0);
}

/// Memory that faults at every access, between and around the others.
const GUARD: usize = 0x1_0000;
const DATA_LEN: usize = 0x1_0000;
/// Less than a load relative to the program counter can reach back.
const CODE_LEN: usize = 0xc_0000;
const ALL: usize = GUARD + DATA_LEN + GUARD + CODE_LEN;

/// Guard, data, guard and code, one after the other.
struct Native {
    start: *mut u8,
    context: Box<Context>,
}

impl Native {
    fn new() -> Native {
        const PRIVATE_ANONYMOUS: c_int = 0x1002;
        // SAFETY: this only adds a mapping, and then makes a part of it
        // accessible.
        let start = unsafe {
            let start = mmap(null_mut(), ALL, PROT_NONE, PRIVATE_ANONYMOUS, -1, 0);
            assert_ne!(start as i64, -1, "cannot map memory");
            let data = start.byte_add(GUARD);
            assert_eq!(mprotect(data, DATA_LEN, PROT_READ | PROT_WRITE), 0);

            start
        };

        Native {
            start: start.cast(),
            context: Box::default(),
        }
    }

    fn data(&self) -> u64 {
        self.start as u64 + GUARD as u64
    }

    fn code(&self) -> u64 {
        self.data() + (DATA_LEN + GUARD) as u64
    }

    /// Whether every access to this address faults, and those a few bytes away.
    fn is_guarded(&self, addr: u64) -> bool {
        let guards = [self.data() - GUARD as u64, self.data() + DATA_LEN as u64];

        guards
            .iter()
            .any(|&guard| addr.wrapping_sub(guard) < GUARD as u64)
    }

    fn write_code(&mut self, words: &[u32]) {
        let bytes = size_of_val(words);
        assert!(bytes <= CODE_LEN);
        let code = self.code() as *mut u32;

        // SAFETY: the mapping has CODE_LEN bytes there, and nothing executes
        // them now.
        unsafe {
            assert_eq!(mprotect(code.cast(), CODE_LEN, PROT_READ | PROT_WRITE), 0);
            code.copy_from_nonoverlapping(words.as_ptr(), words.len());
            assert_eq!(mprotect(code.cast(), CODE_LEN, PROT_READ | PROT_EXEC), 0);
            sys_icache_invalidate(code.cast(), bytes);
        }
    }

    fn data_bytes(&self) -> &[u8] {
        // SAFETY: the mapping has DATA_LEN bytes there. Instructions change
        // them only during `run`, which borrows all of `self`.
        unsafe { std::slice::from_raw_parts(self.data() as *const u8, DATA_LEN) }
    }

    fn write_data(&mut self, bytes: &[u8]) {
        assert_eq!(bytes.len(), DATA_LEN);
        // SAFETY: as for `data_bytes`.
        unsafe { (self.data() as *mut u8).copy_from_nonoverlapping(bytes.as_ptr(), DATA_LEN) }
    }

    /// Execute the instruction in `stub`. Returns the signal that it causes, or
    /// the state after it.
    fn run(&mut self, stub: &Stub, before: &Cpu) -> Result<Cpu, c_int> {
        let context = &mut *self.context;

        for n in 0..31 {
            context.x[usize::from(n)] = before.reg(Reg::x(n));
        }
        for n in 0..32 {
            context.v[usize::from(n)] = [0, 1].map(|half| before.reg(Reg::v(n, half)));
        }
        context.sp = before.reg(Reg::SP);
        context.nzcv = before.nzcv();
        context.fpcr = before.reg(Reg::FPCR);
        context.fpsr = before.reg(Reg::FPSR);

        RUNNING.set(Running {
            context,
            way_out: self.code(),
            signal: 0,
        });
        let entry = (self.code() + stub.entry) as *const ();
        // SAFETY: the code there keeps the calling convention, and `on_signal`
        // lets it return if the instruction faults. The instruction accesses
        // what its translation does, which is the data and what is around it.
        unsafe {
            let execute: extern "C" fn(*mut Context) = std::mem::transmute(entry);
            execute(RUNNING.get().context);
        }
        let signal = RUNNING.replace(NOTHING).signal;

        if signal != 0 {
            return Err(signal);
        }

        let context = &*self.context;
        let mut after = before.clone();

        for n in tested_registers(stub.scratch) {
            after.set(Reg::x(n), context.x[usize::from(n)]);
        }
        for n in 0..32 {
            let [low, high] = context.v[usize::from(n)];
            after.set(Reg::v(n, 0), low);
            after.set(Reg::v(n, 1), high);
        }
        after.set(Reg::SP, context.sp);
        after.set_nzcv(context.nzcv);
        after.set(Reg::FPCR, context.fpcr);
        after.set(Reg::FPSR, context.fpsr);
        after.pc = match context.exit {
            0 => stub.micro.next_pc(),
            _ => stub.taken,
        };

        Ok(after)
    }
}

impl Drop for Native {
    fn drop(&mut self) {
        // SAFETY: the mapping is ours, and nothing refers to it any more.
        unsafe { munmap(self.start.cast(), ALL) };
    }
}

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

    /// Two registers for bits 9 to 0. Some operations have a part there that
    /// has to be 0 or 31.
    fn registers(&mut self) -> u32 {
        let first = self.below(32) as u32;
        let second = match self.below(8) {
            0 => 31,
            1 => 0,
            2 => first,
            _ => self.below(32) as u32,
        };

        first << 5 | second
    }

    /// An address in the data at `start` or next to it.
    fn address(&mut self, start: u64) -> u64 {
        let length = DATA_LEN as u64;
        let around = match self.below(16) {
            0 => 0,
            1 => length,
            2 | 3 => 0x1000 * (1 + self.below(14)),
            _ => 0x200 + self.below(length - 0x800),
        };
        let address = start + around + self.below(17) - 8;

        if self.below(2) == 0 {
            address & !15
        } else {
            address
        }
    }

    /// A number like an index, a shift count or a distance.
    fn small(&mut self) -> u64 {
        let number = self.below(70);

        if self.below(3) == 0 {
            number.wrapping_neg()
        } else {
            number
        }
    }

    /// Eight bytes of elements of one size. Most are near a value at which an
    /// element overflows or changes sign.
    fn elements(&mut self) -> u64 {
        let width = 8 << self.below(4);
        let mut out = 0;

        for lsb in (0..64).step_by(width) {
            let element = match self.below(8) {
                0..=2 => self.below(3).wrapping_sub(1),
                3 | 4 => (1u64 << (width - 1))
                    .wrapping_add(self.below(3))
                    .wrapping_sub(1),
                5 => self.small(),
                _ => self.next(),
            };
            out |= (element & u64::MAX >> (64 - width)) << lsb;
        }

        out
    }

    /// A state in which to execute an instruction.
    fn state(&mut self, stub: &Stub, data: u64) -> Cpu {
        // Rounding mode, flushing to zero and default NaN
        const FPCR_BITS: u64 = 0x03c0_0000;
        const FPSR_BITS: u64 = 0x0800_009f;
        let mut cpu = Cpu::new(Family::Aarch64);
        cpu.pc = stub.micro.pc;

        for n in 0..31 {
            let value = match self.below(8) {
                0..=2 => self.address(data),
                3 | 4 => self.small(),
                _ => self.elements(),
            };
            cpu.set(Reg::x(n), value);
        }
        for n in 0..32 {
            cpu.set(Reg::v(n, 0), self.elements());
            cpu.set(Reg::v(n, 1), self.elements());
        }

        let is_transfer = stub.word >> 25 & 0b101 == 0b100;
        let base = (stub.word >> 5 & 31) as u8;

        if matches!(stub.micro.flow, Flow::Indirect { .. }) {
            cpu.set(Reg::x(base), stub.taken);
        } else if is_transfer && base < 31 && self.below(8) != 0 {
            let address = self.address(data);
            cpu.set(Reg::x(base), address);
        }

        let misalignment = if self.below(8) == 0 {
            self.below(16)
        } else {
            0
        };
        let stack = self.address(data) & !15 | misalignment;
        cpu.set(Reg::SP, stack);
        cpu.set(Reg::FPCR, self.next() & FPCR_BITS);
        cpu.set(Reg::FPSR, self.next() & FPSR_BITS);
        cpu.set_nzcv(self.next());

        cpu
    }
}

/// An instruction with the code around it.
struct Stub {
    word: u32,
    micro: Micro,
    /// Where the code starts, from the start of all code.
    entry: u64,
    /// Where a branch goes.
    taken: u64,
    scratch: u8,
}

/// True for an instruction whose effect the processor or the system chooses:
/// pointer authentication, the thread pointer and writes of FPCR and FPSR.
fn depends_on_the_system(word: u32) -> bool {
    let is_hint = word & 0xffff_f01f == 0xd503_201f;
    let hint = word >> 5 & 0x7f;
    let is_authentication = is_hint && matches!(hint, 7..=15 | 24..=31);
    let is_thread_pointer = word & 0xffdf_ffe0 == 0xd51b_d040;
    let sets_control = word & 0xffff_ffc0 == 0xd51b_4400;

    is_authentication || is_thread_pointer || sets_control
}

/// A register that is in none of the fields that can name one.
fn unnamed_register(word: u32) -> u8 {
    let fields = [0, 5, 10, 16].map(|lsb| word >> lsb & 31);

    (19..24)
        .find(|n| !fields.contains(n))
        .expect("four fields name four registers") as u8
}

/// The bits of a direct branch that hold its offset: the lowest one and how
/// many there are.
fn branch_field(word: u32) -> Option<(u32, u32)> {
    let is_unconditional = word & 0x7c00_0000 == 0x1400_0000;
    let is_conditional = word & 0xff00_0010 == 0x5400_0000;
    let compares = word & 0x7e00_0000 == 0x3400_0000;
    let tests_bit = word & 0x7e00_0000 == 0x3600_0000;

    if is_unconditional {
        return Some((0, 26));
    }

    if is_conditional || compares {
        return Some((5, 19));
    }

    tests_bit.then_some((5, 14))
}

/// `word` with an offset in bytes as a number of instructions in a field.
fn with_offset(word: u32, offset: i64, (lsb, count): (u32, u32)) -> u32 {
    let field = (1 << count) - 1;

    word & !(field << lsb) | ((offset / 4) as u32 & field) << lsb
}

/// The words of one unit, which all have the same bits 31 to 21.
fn words(top: u32, rng: &mut Rng) -> Vec<u32> {
    let base = top << 21;
    // Everything about a system instruction except its register is above bit 4.
    let is_system = base & 0xffc0_0000 == 0xd500_0000;

    if is_system {
        return (0..1 << 16)
            .map(|middle| base | middle << 5 | rng.registers() & 31)
            .collect();
    }

    let is_register_branch = base & 0xfe00_0000 == 0xd600_0000;
    let tries = if is_register_branch { 16 } else { 1 };

    (0..tries << 11)
        .map(|n| base | (n & 0x7ff) << 10 | rng.registers())
        .collect()
}

/// Instructions that are executed from one filling of the code.
struct Batch {
    code: Vec<u32>,
    stubs: Vec<Stub>,
}

/// Instructions before and after the one that is tested.
struct Lengths {
    enter: usize,
    leave: usize,
}

impl Batch {
    fn new() -> Batch {
        Batch {
            code: return_to_caller(),
            stubs: Vec::new(),
        }
    }

    /// Add an instruction if it translates and can be tested. The code is going
    /// to be at `code_start`. A load relative to the program counter gets
    /// `data` as its address.
    fn add(&mut self, word: u32, lengths: &Lengths, code_start: u64, data: u64) {
        let entry = 4 * self.code.len() as u64;
        let at = code_start + entry + 4 * lengths.enter as u64;
        let taken = at + 4 + 4 * lengths.leave as u64;
        let is_literal = word & 0x3b00_0000 == 0x1800_0000;
        let word = if let Some(field) = branch_field(word) {
            with_offset(word, (taken - at) as i64, field)
        } else if is_literal {
            with_offset(word, (data & !3) as i64 - at as i64, (5, 19))
        } else {
            word
        };

        let names_x18 = [0, 5, 10, 16].iter().any(|lsb| word >> lsb & 31 == 18);

        if names_x18 || depends_on_the_system(word) {
            return;
        }

        let Ok(micro) = translate_in(Isa::Aarch64, at, &word.to_le_bytes()) else {
            return;
        };
        let is_indirect = matches!(micro.flow, Flow::Indirect { .. });

        if is_indirect && word >> 5 & 31 == 31 {
            return;
        }

        let scratch = unnamed_register(word);
        self.code.extend(enter(scratch));
        self.code.push(word);
        self.code.extend(leave(scratch, 0));

        if micro.flow != Flow::Next {
            self.code.extend(leave(scratch, 1));
        }

        self.stubs.push(Stub {
            word,
            micro,
            entry,
            taken,
            scratch,
        });
    }
}

/// How an execution ended without a difference.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Outcome {
    Completed,
    /// Both sides fault.
    Stopped,
    /// The translation stops for a reason that this processor does not have, or
    /// at an address that is not ours to access.
    Skipped,
}

/// The processor and the machine with the same data in memory.
struct Sides {
    native: Native,
    machine: Machine,
}

impl Sides {
    fn new(rng: &mut Rng) -> Sides {
        let mut native = Native::new();
        let mut image = Image::for_isa(Isa::Aarch64);
        let bytes: Vec<u8> = (0..DATA_LEN / 8)
            .flat_map(|_| rng.elements().to_le_bytes())
            .collect();

        native.write_data(&bytes);
        image.map_zero(native.data(), DATA_LEN as u64, Prot::DATA);
        image.write(native.data(), &bytes).unwrap();

        Sides {
            native,
            machine: Machine::new(Arc::new(image), Cpu::new(Family::Aarch64)),
        }
    }

    fn step(&mut self, stub: &Stub, state: &Cpu) -> Result<Outcome, String> {
        self.machine.set_cpu(state);
        let stopped = self.machine.execute(&stub.micro, state).err();

        match stopped {
            // Processors since ARMv8.4 allow some of these.
            Some(Stop::Fault(Fault::Misaligned)) => return Ok(Outcome::Skipped),
            Some(Stop::Memory(Denied::Unmapped { addr, size })) => {
                let last = addr.wrapping_add(u64::from(size) - 1);

                if !self.native.is_guarded(addr) && !self.native.is_guarded(last) {
                    return Ok(Outcome::Skipped);
                }
            }
            _ => {}
        }

        let after = match (stopped, self.native.run(stub, state)) {
            (None, Ok(after)) => after,
            (None, Err(signal)) => return Err(format!("only the processor stops: {signal}")),
            (Some(stop), Ok(_)) => return Err(format!("only the translation stops: {stop}")),
            (Some(_), Err(SIGBUS | SIGSEGV)) => return Ok(Outcome::Stopped),
            (Some(stop), Err(signal)) => {
                return Err(format!("signal {signal}, the translation stops: {stop}"));
            }
        };
        let differences = after.differences(&self.machine.cpu);

        if differences.is_empty() {
            return Ok(Outcome::Completed);
        }

        let text: Vec<String> = differences.iter().map(|d| d.to_string()).collect();

        Err(format!("processor != translation: {}", text.join(", ")))
    }

    /// Compare the data and make it the same again. `everywhere`, or only
    /// around the last accesses.
    fn memory(&mut self, everywhere: bool) -> Result<(), String> {
        // An access has up to 8 bytes, so it can begin on the page before.
        let near = |page: u64, addr: u64| addr.wrapping_sub(page - 8) < PAGE as u64 + 8;
        let touched: Vec<u64> = self.machine.accesses.iter().map(|a| a.addr).collect();
        let mut result = Ok(());

        for offset in (0..DATA_LEN).step_by(PAGE) {
            let page = self.native.data() + offset as u64;

            if !everywhere && !touched.iter().any(|&addr| near(page, addr)) {
                continue;
            }

            let theirs = &self.native.data_bytes()[offset..][..PAGE];
            let ours = self.machine.mem.page_bytes(page).unwrap();

            if ours == theirs {
                continue;
            }

            let fixes: Vec<(u64, u8)> = (0..PAGE)
                .filter(|&n| ours[n] != theirs[n])
                .map(|n| (page + n as u64, theirs[n]))
                .collect();
            result = Err(format!("memory differs: at {:#x}", fixes[0].0));

            for (at, byte) in fixes {
                self.machine.mem.store(at, 1, byte.into()).unwrap();
            }
        }

        result
    }
}

#[derive(Default)]
struct Tally {
    words: u64,
    steps: u64,
    completed: u64,
    skipped: u64,
    /// How often each kind of difference was seen, and the first of its kind.
    differences: BTreeMap<String, (u64, String)>,
}

impl Tally {
    fn add(&mut self, other: Tally) {
        self.words += other.words;
        self.steps += other.steps;
        self.completed += other.completed;
        self.skipped += other.skipped;

        for (key, (count, text)) in other.differences {
            self.differences.entry(key).or_insert((0, text)).0 += count;
        }
    }

    /// Execute every instruction of a batch in `states` states.
    fn execute(&mut self, batch: &Batch, sides: &mut Sides, rng: &mut Rng, states: u64) {
        sides.native.write_code(&batch.code);
        self.words += batch.stubs.len() as u64;

        for stub in &batch.stubs {
            for _ in 0..states {
                let state = rng.state(stub, sides.native.data());
                self.steps += 1;
                let mut result = sides.step(stub, &state);
                let memory = sides.memory(self.steps.is_multiple_of(256));

                // What a translation did before it stopped does not count.
                if result == Ok(Outcome::Completed) {
                    result = memory.map(|()| Outcome::Completed);
                }

                match result {
                    Ok(Outcome::Completed) => self.completed += 1,
                    Ok(Outcome::Stopped) => {}
                    Ok(Outcome::Skipped) => self.skipped += 1,
                    Err(why) => self.note(stub.word, &state, &why),
                }
            }
        }
    }

    /// Differences of one operation and one kind are shown once.
    fn note(&mut self, word: u32, state: &Cpu, why: &str) {
        let kind = why.split([':', '=']).next().unwrap_or(why);
        let key = format!("{:#05x}/{:#04x} {kind}", word >> 21, word >> 10 & 63);
        let text = format!("{word:08x} {why} in {state:?}");

        self.differences.entry(key).or_insert((0, text)).0 += 1;
    }
}

/// Take units from `next` until none is left.
fn compare(next: &AtomicU32, seed: u64, states: u64) -> Tally {
    const UNITS: u32 = 1 << 11;
    /// Words of code that one more instruction needs at most.
    const LONGEST_STUB: usize = 400;

    use_signal_stack();
    let mut rng = Rng(seed);
    let mut sides = Sides::new(&mut rng);
    let mut tally = Tally::default();
    let lengths = Lengths {
        enter: enter(19).len(),
        leave: leave(19, 0).len(),
    };
    let (code_start, data) = (sides.native.code(), sides.native.data());

    loop {
        let top = next.fetch_add(1, Ordering::Relaxed);

        if top >= UNITS {
            return tally;
        }

        let mut batch = Batch::new();

        for word in words(top, &mut rng) {
            if batch.code.len() + LONGEST_STUB > CODE_LEN / 4 {
                tally.execute(&batch, &mut sides, &mut rng, states);
                batch = Batch::new();
            }

            batch.add(word, &lengths, code_start, rng.address(data));
        }

        tally.execute(&batch, &mut sides, &mut rng, states);
    }
}

fn setting(name: &str, default: u64) -> u64 {
    std::env::var(name).map_or(default, |v| v.parse().expect("a number"))
}

#[test]
#[ignore = "depends on the processor"]
fn translations_agree_with_the_processor() {
    const ON_ALTERNATE_STACK: c_int = 1;
    const WITH_CONTEXT: c_int = 0x40;
    let states = setting("NATIVE_STATES", 3);
    let seed = setting("NATIVE_SEED", 1);
    let next = AtomicU32::new(0);
    catch_signals(
        on_signal as *const () as usize,
        ON_ALTERNATE_STACK | WITH_CONTEXT,
    );

    let mut total = Tally::default();
    std::thread::scope(|scope| {
        let next = &next;
        let threads: Vec<_> = (0..8)
            .map(|n| scope.spawn(move || compare(next, seed << 32 | n << 24, states)))
            .collect();

        for thread in threads {
            total.add(thread.join().unwrap());
        }
    });

    println!(
        "{} words, {} steps, {} completed, {} skipped",
        total.words, total.steps, total.completed, total.skipped
    );
    for (key, (count, text)) in &total.differences {
        println!("{key}, {count} times, e.g. {text}");
    }
    let differences = total.differences.len();
    assert_eq!(differences, 0, "{differences} kinds differ");
    assert!(total.words > 500_000);
    assert!(total.completed * 2 > total.steps);
}
