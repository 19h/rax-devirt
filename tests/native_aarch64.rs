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
//! The translations are those for a Mac: addresses can have a tag, and atomic
//! accesses can be unaligned. This process is one for arm64, in which macOS 27
//! signs no address, so signing and authenticating one change nothing here.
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
use devirt::environment::{Environment, Signing};
use devirt::float::{FloatOp, Format};
use devirt::lift::translate_for;
use devirt::machine::{Machine, Stop};
use devirt::mem::{Denied, Image, Isa, PAGE, Prot};
use devirt::micro::{Family, Fault, Flow, Micro, Reg, Uop};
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
    dit: u64,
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
    pub const X1_FROM_DIT: u32 = 0xd53b_42a1;
    pub const DIT_FROM_X1: u32 = 0xd51b_42a1;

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
        (offset_of!(Context, dit), a64::DIT_FROM_X1),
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
        (a64::X1_FROM_DIT, offset_of!(Context, dit)),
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
        context.dit = before.reg(Reg::DIT);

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
        after.set(Reg::DIT, context.dit);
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

    /// [`Rng::address`], sometimes with a tag.
    fn tagged_address(&mut self, start: u64) -> u64 {
        let tag = match self.below(8) {
            0 => self.next() & 0xff << 56,
            _ => 0,
        };

        self.address(start) | tag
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

    /// Eight bytes of floating-point numbers in one of the formats.
    fn numbers(&mut self, layouts: &[Layout]) -> u64 {
        let layout = layouts[self.below(layouts.len() as u64) as usize];
        let mut out = 0;

        for lsb in (0..64).step_by(layout.width as usize) {
            out |= self.number(layout) << lsb;
        }

        out
    }

    /// A number whose exponent or fraction is often at an end or in the middle.
    fn number(&mut self, layout: Layout) -> u64 {
        let Layout {
            width,
            fraction_bits,
        } = layout;
        let sign = 1 << (width - 1);
        let largest = (sign - 1) >> fraction_bits;
        let middle = largest / 2;
        let near = self.below(5);
        let exponent = match self.below(8) {
            0 => 0,
            1 => 1 + near,
            2 => largest,
            3 => largest - 1 - near,
            4 | 5 => middle + near - 2,
            // As large as an integer.
            6 => largest.min(middle + self.below(66)),
            _ => self.below(largest + 1),
        };
        let all = (1 << fraction_bits) - 1;
        let fraction = match self.below(6) {
            0 => 0,
            1 => near,
            2 => all - near,
            3 => 1 << self.below(fraction_bits.into()),
            _ => self.next() & all,
        };

        let sign = sign * self.below(2);

        sign | exponent << fraction_bits | fraction
    }

    /// Fill the SIMD registers with integers or with numbers that the
    /// instruction calculates with.
    fn fill_vectors(&mut self, stub: &Stub, cpu: &mut Cpu) {
        let layouts = layouts(&stub.micro);

        for n in 0..32 {
            for half in 0..2 {
                let has_integers = layouts.is_empty() || self.below(16) == 0;
                let word = if has_integers {
                    self.elements()
                } else {
                    self.numbers(&layouts)
                };
                cpu.set(Reg::v(n, half), word);
            }
        }

        // Equal numbers, or some that only differ in their signs.
        if !layouts.is_empty() && self.below(4) == 0 {
            let [first, second] = [5, 16].map(|lsb| (stub.word >> lsb & 31) as u8);
            let signs = 0x8000_8000_8000_8000 * self.below(2);

            for half in 0..2 {
                let numbers = cpu.reg(Reg::v(first, half));
                cpu.set(Reg::v(second, half), numbers ^ signs);
            }
        }
    }

    /// A state in which to execute an instruction.
    fn state(&mut self, stub: &Stub, data: u64) -> Cpu {
        // How to round, flushing to zero, default NaN and the alternative half
        const FPCR_BITS: u64 = 0x07c8_0000;
        const FPSR_BITS: u64 = 0x0800_009f;
        let mut cpu = Cpu::new(Family::Aarch64);
        cpu.pc = stub.micro.pc;

        for n in 0..31 {
            let value = match self.below(8) {
                0..=2 => self.tagged_address(data),
                3 | 4 => self.small(),
                _ => self.elements(),
            };
            cpu.set(Reg::x(n), value);
        }
        self.fill_vectors(stub, &mut cpu);

        let is_transfer = stub.word >> 25 & 0b101 == 0b100;
        let base = (stub.word >> 5 & 31) as u8;

        if matches!(stub.micro.flow, Flow::Indirect { .. }) {
            cpu.set(Reg::x(base), stub.taken);
        } else if is_transfer && base < 31 && self.below(8) != 0 {
            let address = self.tagged_address(data);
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
        cpu.set(Reg::DIT, self.below(2) << 24);
        cpu.set_nzcv(self.next());

        if stub.has_mark {
            let address = match base {
                31 => stack,
                _ => cpu.reg(Reg::x(base)),
            };
            cpu.set(Reg::EXCLUSIVE, mark(stub.word, address));
        }

        cpu
    }
}

/// How many bits a floating-point number has, and its fraction.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Layout {
    width: u32,
    fraction_bits: u32,
}

impl Layout {
    fn of(format: Format) -> Layout {
        let fraction_bits = match format {
            Format::Half => 10,
            Format::Brain => 7,
            Format::Single => 23,
            Format::Double => 52,
        };

        Layout {
            width: format.width().into(),
            fraction_bits,
        }
    }
}

/// How the numbers look that an instruction calculates with.
fn layouts(micro: &Micro) -> Vec<Layout> {
    let mut all = Vec::new();

    for micro_op in &micro.ops {
        let Uop::Float { op, format, .. } = *micro_op else {
            continue;
        };
        let mut formats = vec![format];

        if op == FloatOp::AddProductOfHalves {
            formats.push(Format::Half);
        }

        // Some instructions take the halves of a word for `bfloat16` numbers.
        if format == Format::Single {
            formats.push(Format::Brain);
        }

        for layout in formats.into_iter().map(Layout::of) {
            if !all.contains(&layout) {
                all.push(layout);
            }
        }
    }

    all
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
    /// For an exclusive store: an exclusive load of the same address is
    /// executed before it.
    has_mark: bool,
}

/// True for an instruction whose effect the processor or the system chooses:
/// the thread pointers, the counters, a description of the caches, writes of
/// FPCR and FPSR, and removing a signature. An address has 47 bits below the
/// signature in macOS, and 48 in RAX.
fn depends_on_the_system(word: u32) -> bool {
    // The native stub saves only AdvSIMD state. These optional extensions
    // also require feature detection or an OS-configured tag environment.
    // The stub must also stay in non-streaming mode with ZA disabled.
    let scalable = word >> 25 & 15 == 2
        || word & 0xffff_f8ff == 0xd503_407f && word & 0x600 != 0
        || word & 0xffdf_ffe0 == 0xd51b_4240;
    let tagged = word & 0xbfc0_c000 == 0x9180_0000
        || matches!(word & 0xdfe0_fc00, 0x9ac0_0000 | 0x9ac0_1000 | 0x9ac0_1400);
    let optional_crypto = word & 0xffff_fc00 == 0xcec0_8400
        || word & 0xffe0_0000 == 0xce40_0000
        || matches!(word & 0xffe0_fc00, 0xce60_c000 | 0xce60_c400 | 0xce60_c800);
    let wait = matches!(word, 0xd503_205f | 0xd503_207f) || word & 0xffff_ffc0 == 0xd503_1000;
    let random = word & 0xffff_ffc0 == 0xd53b_2400;
    let ordered = word & 0xbfbf_fc00 == 0x9980_0800
        || word & 0xbfa0_ec00 == 0x9900_0800
        || word & 0x3f20_0c00 == 0x1d00_0800
        || word & 0xbfbf_fc00 == 0x0d01_8400;
    if scalable || tagged || optional_crypto || wait || random || ordered {
        return true;
    }

    let removes_signature = word == 0xd503_20ff || word & 0xffff_fbe0 == 0xdac1_43e0;
    let is_thread_pointer = word & 0xffdf_ffe0 == 0xd51b_d040;
    let sets_control = word & 0xffff_ffc0 == 0xd51b_4400;
    let is_known_register = matches!(
        word & 0xffff_ffe0,
        // CTR_EL0, which macOS reads for the program, and TPIDRRO_EL0
        0xd53b_0020 | 0xd53b_d060
        // CNTFRQ_EL0, CNTVCT_EL0 and CNTVCTSS_EL0
        | 0xd53b_e000 | 0xd53b_e040 | 0xd53b_e0c0
    );

    is_thread_pointer || sets_control || is_known_register || removes_signature
}

/// DC CVAU and IC IVAU. The processor faults for an address without memory,
/// which RAX and the translation do not.
fn cleans_code(word: u32) -> bool {
    matches!(word & 0xffff_ffe0, 0xd50b_7b20 | 0xd50b_7520)
}

/// True for an exclusive load or store.
fn is_exclusive(word: u32) -> bool {
    let is_in_group = word & 0x3f80_0000 == 0x0800_0000;
    let is_pair = word >> 21 & 1 == 1;
    let is_compare_and_swap = is_pair && word >> 31 == 0;

    is_in_group && !is_compare_and_swap
}

fn is_exclusive_store(word: u32) -> bool {
    is_exclusive(word) && word >> 22 & 1 == 0
}

/// An exclusive load of the first element that an exclusive store writes. The
/// result goes nowhere.
fn exclusive_load(store: u32) -> u32 {
    const LOAD: u32 = 1 << 22;
    const NO_REGISTERS: u32 = 31 << 16 | 31 << 10 | 31;
    let size_and_base = store & (3 << 30 | 31 << 5);

    0x0800_0000 | LOAD | NO_REGISTERS | size_and_base
}

/// What [`Reg::EXCLUSIVE`] holds if this exclusive store of `address` is going
/// to store.
fn mark(store: u32, address: u64) -> u64 {
    let is_pair = store >> 21 & 1;
    let bytes = 1u64 << (store >> 30) << is_pair;

    bytes << 56 | address & u64::MAX >> 8
}

/// A register that is in none of the fields that can name one. A field can also
/// stand for a pair, which has the register after it as well.
fn unnamed_register(word: u32) -> u8 {
    let fields = [0, 5, 10, 16].map(|lsb| word >> lsb & 31);

    (19..28)
        .find(|n| !fields.contains(n) && !fields.contains(&(n - 1)))
        .expect("four fields name eight registers at most") as u8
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
    /// `data` as its address. An exclusive store is there twice, without and
    /// with a load that lets it store.
    fn add(&mut self, word: u32, lengths: &Lengths, code_start: u64, data: u64) {
        self.add_one(word, None, lengths, code_start, data);

        if is_exclusive_store(word) {
            let load = exclusive_load(word);
            self.add_one(word, Some(load), lengths, code_start, data);
        }
    }

    /// `first` is an instruction that is executed before the one with `word`.
    fn add_one(
        &mut self,
        word: u32,
        first: Option<u32>,
        lengths: &Lengths,
        code_start: u64,
        data: u64,
    ) {
        let entry = 4 * self.code.len() as u64;
        let before = lengths.enter + usize::from(first.is_some());
        let at = code_start + entry + 4 * before as u64;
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

        let environment = Environment::apple(Signing::Off);
        let translation = translate_for(Isa::Aarch64, &environment, at, &word.to_le_bytes());
        let Ok(micro) = translation else {
            return;
        };
        let is_indirect = matches!(micro.flow, Flow::Indirect { .. });

        if is_indirect && word >> 5 & 31 == 31 {
            return;
        }

        let scratch = unnamed_register(word);
        self.code.extend(enter(scratch));
        self.code.extend(first);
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
            has_mark: first.is_some(),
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
    /// the instruction uses an address that is not ours to access.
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
            // This processor does not stop within 16 bytes, but RAX does.
            Some(Stop::Fault(Fault::Misaligned)) if is_exclusive(stub.word) => {
                return Ok(Outcome::Skipped);
            }
            Some(Stop::Memory(Denied::Unmapped { addr, size })) => {
                let last = addr.wrapping_add(u64::from(size) - 1);

                if !self.native.is_guarded(addr) && !self.native.is_guarded(last) {
                    return Ok(Outcome::Skipped);
                }
            }
            _ => {}
        }

        if cleans_code(stub.word) {
            let address = match stub.word & 31 {
                31 => 0,
                register => state.reg(Reg::x(register as u8)),
            };
            let offset = address.wrapping_sub(self.native.data());

            if offset >= DATA_LEN as u64 {
                return Ok(Outcome::Skipped);
            }
        }

        let after = match (stopped, self.run_native(stub, state)) {
            (None, Ok(after)) => after,
            (None, Err(signal)) => return Err(format!("only the processor stops: {signal}")),
            (Some(stop), Ok(_)) => return Err(format!("only the translation stops: {stop}")),
            (Some(Stop::Fault(Fault::StreamingState)), Err(signal)) => {
                if signal == SIGILL {
                    return Ok(Outcome::Stopped);
                }

                return Err(format!("streaming state fault delivered signal {signal}"));
            }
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

    /// Execute the instruction in `stub` on the processor. Nothing can read the
    /// mark for exclusive stores there, so the result has that of the machine.
    fn run_native(&mut self, stub: &Stub, state: &Cpu) -> Result<Cpu, c_int> {
        let status = Reg::x((stub.word >> 16 & 31) as u8 % 31);
        let is_discarded = stub.word >> 16 & 31 == 31;
        let mut after = self.native.run(stub, state)?;

        // An interrupt between the two instructions takes the mark away. Then
        // nothing was stored.
        for _ in 0..100 {
            if !stub.has_mark || is_discarded || after.reg(status) == 0 {
                break;
            }

            after = self.native.run(stub, state)?;
        }

        after.set(Reg::EXCLUSIVE, self.machine.cpu.reg(Reg::EXCLUSIVE));

        Ok(after)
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
