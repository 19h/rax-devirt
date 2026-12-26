//! RAX's AArch64 interpreter, set up as Linux sets up a processor for a program.
//!
//! RAX's own user-mode thread reports no data accesses and takes its counter
//! from the host. This drives the core below it directly. The memory of the
//! core is RAX's view of the address space with a record of every load and
//! store around it.
//!
//! The processor has ARMv8.2 with the dot products, and without pointer
//! authentication and branch target identification. The hints of those
//! extensions are no-operations on it.

use super::{Access, ExecError};
use crate::cpu::Cpu;
use crate::micro::{Family, Reg};
use rax::arm::{
    AArch64Config, AArch64Cpu, Aarch64SysRegEncoding, ArmCpu, ArmFeatures, ArmMemory, CpuExit,
    MemResult, MemoryError, MmioHandler,
};
use rax::memory::atomic_ram::RamAtomicOp;
use rax::user::cpu::aarch64::UserArmMemory;
use rax::user::mm::AddressSpace;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

const SCTLR_EL1: Aarch64SysRegEncoding = Aarch64SysRegEncoding::new(3, 0, 1, 0, 0);
/// SA0: an access through a misaligned stack pointer faults, as under Linux.
const CHECK_STACK_ALIGNMENT: u64 = 1 << 4;

/// What the core did with memory during one instruction.
#[derive(Debug, Default)]
struct Log {
    /// The last instruction word that was fetched.
    word: u32,
    accesses: Vec<Access>,
}

/// The two owners are the core and the [`Guest`] around it. They take turns, so
/// nobody ever waits for the lock. RAX requires it for its memories.
type SharedLog = Arc<Mutex<Log>>;

fn open(log: &SharedLog) -> MutexGuard<'_, Log> {
    log.lock().expect("nothing panics while it writes the log")
}

/// A thread that runs AArch64 instructions.
pub(super) struct Guest {
    core: AArch64Cpu,
    log: SharedLog,
}

impl Guest {
    pub(super) fn new(space: &AddressSpace) -> Result<Guest, ExecError> {
        let log = SharedLog::default();
        let memory = Recorder {
            memory: UserArmMemory::new(space.clone()),
            log: log.clone(),
        };
        let mut config = AArch64Config {
            gic_config: None,
            ..AArch64Config::v8_2()
        };
        config.features.insert(ArmFeatures::DOTPROD);
        let mut core = AArch64Cpu::new(config, Box::new(memory));

        // Only a privileged level can write the control register.
        core.write_sysreg(SCTLR_EL1, CHECK_STACK_ALIGNMENT)
            .map_err(|e| ExecError::Memory(format!("no stack alignment check: {e}")))?;
        core.enter_el0();

        Ok(Guest { core, log })
    }

    pub(super) fn pc(&self) -> u64 {
        self.core.get_pc()
    }

    pub(super) fn set_state(&mut self, cpu: &Cpu) {
        let core = &mut self.core;

        for n in 0..31 {
            core.set_x(n, cpu.reg(Reg::x(n)));
        }
        for n in 0..32 {
            let (low, high) = (cpu.reg(Reg::v(n, 0)), cpu.reg(Reg::v(n, 1)));
            core.set_simd(n, u128::from(high) << 64 | u128::from(low));
        }
        core.set_current_sp(cpu.reg(Reg::SP));
        core.set_tpidr_el0(cpu.reg(Reg::TPIDR_EL0));
        core.set_fpcr_value(cpu.reg(Reg::FPCR) as u32);
        core.set_fpsr_value(cpu.reg(Reg::FPSR) as u32);
        core.set_nzcv_bits((cpu.nzcv() >> 28) as u8);
        core.set_pc(cpu.pc);
    }

    pub(super) fn state(&self) -> Cpu {
        state(&self.core)
    }

    /// Execute the instruction at `pc`, which is where the core is.
    pub(super) fn step(&mut self, pc: u64) -> Result<(), ExecError> {
        open(&self.log).accesses.clear();

        let why = match self.core.step_user_pauth(false) {
            Ok(CpuExit::Continue) => return Ok(()),
            Ok(exit) => format!("{exit:x?}"),
            Err(error) => error.to_string(),
        };

        Err(ExecError::Stopped { pc, why })
    }

    /// Append the data accesses of the last step to `out`, in the form that
    /// translations have.
    pub(super) fn report(&self, out: &mut Vec<Access>) -> Result<(), ExecError> {
        let log = open(&self.log);

        if let Some(wide) = log.accesses.iter().find(|access| access.size > 8) {
            return Err(ExecError::WideAccess {
                addr: wide.addr,
                size: wide.size,
            });
        }

        if is_vector_transfer(log.word) {
            return join(&log.accesses, out);
        }

        out.extend(&log.accesses);

        Ok(())
    }
}

/// True for a load or store of SIMD registers.
fn is_vector_transfer(word: u32) -> bool {
    word >> 25 & 0b111 == 0b110
}

/// What has to divide the address of an access by the instruction `word`.
///
/// Before ARMv8.4 an atomic or ordered access has to be aligned to its size.
/// RAX does not check that for one that crosses a page.
fn required_alignment(word: u32) -> u64 {
    let class = word >> 24 & 0b11_1111;
    let is_exclusive_or_ordered = class == 0b00_1000;
    let is_ordered_unscaled = class == 0b01_1001 && word & 0x0020_0c00 == 0;
    let is_atomic_operation = class == 0b11_1000 && word & 0x0020_0c00 == 0x0020_0000;

    if is_exclusive_or_ordered || is_ordered_unscaled || is_atomic_operation {
        return 1 << (word >> 30);
    }

    1
}

/// Make one access of up to eight neighbouring bytes at a time.
///
/// RAX moves vectors byte by byte, and those of a pair in turns. A translation
/// goes from the lowest address up and moves as many bytes at once as it can.
fn join(bytes: &[Access], out: &mut Vec<Access>) -> Result<(), ExecError> {
    let mut sorted = bytes.to_vec();
    sorted.sort_by_key(|byte| byte.addr);

    let Some(&first) = sorted.first() else {
        return Ok(());
    };
    let expected = |i: usize| Access {
        value: sorted[i].value,
        addr: first.addr.wrapping_add(i as u64),
        ..first
    };
    let is_whole = (0..sorted.len()).all(|i| sorted[i] == expected(i));

    if first.size != 1 || !is_whole {
        return Err(ExecError::Scattered { addr: first.addr });
    }

    let mut rest = &sorted[..];

    while let Some(start) = rest.first() {
        let size = chunk(rest.len());
        let value = rest[..size]
            .iter()
            .rev()
            .fold(0, |value, byte| value << 8 | byte.value);

        out.push(Access {
            size: size as u8,
            value,
            ..*start
        });
        rest = &rest[size..];
    }

    Ok(())
}

/// Bytes that a vector transfer moves next when `left` of them are missing.
pub(crate) fn chunk(left: usize) -> usize {
    [8, 4, 2]
        .into_iter()
        .find(|&size| size <= left)
        .unwrap_or(1)
}

/// The registers of a thread, as far as [`Cpu`] has them.
pub(crate) fn state(core: &AArch64Cpu) -> Cpu {
    let mut cpu = Cpu::new(Family::Aarch64);
    cpu.pc = core.get_pc();

    for n in 0..31 {
        cpu.set(Reg::x(n), core.get_x(n));
    }
    for n in 0..32 {
        let vector = core.get_simd(n);
        cpu.set(Reg::v(n, 0), vector as u64);
        cpu.set(Reg::v(n, 1), (vector >> 64) as u64);
    }
    cpu.set(Reg::SP, core.current_sp());
    cpu.set(Reg::TPIDR_EL0, core.tpidr_el0());
    cpu.set(Reg::FPCR, u64::from(core.fpcr_value()));
    cpu.set(Reg::FPSR, u64::from(core.fpsr_value()));
    cpu.set_nzcv(u64::from(core.nzcv_bits()) << 28);

    cpu
}

/// The memory of a process with a record of what an instruction did to it.
#[derive(Debug)]
struct Recorder {
    memory: UserArmMemory,
    log: SharedLog,
}

impl Recorder {
    fn record(&self, write: bool, addr: u64, bytes: &[u8]) {
        let mut word = [0; 8];
        let kept = bytes.len().min(8);
        word[..kept].copy_from_slice(&bytes[..kept]);

        open(&self.log).accesses.push(Access {
            write,
            size: bytes.len().try_into().unwrap_or(u8::MAX),
            addr,
            value: u64::from_le_bytes(word),
        });
    }

    /// Fail if the instruction must not access this address.
    fn check_alignment(&self, addr: u64) -> MemResult<()> {
        let required = required_alignment(open(&self.log).word);

        if !addr.is_multiple_of(required) {
            return Err(MemoryError::Alignment {
                addr,
                required: required as usize,
            });
        }

        Ok(())
    }

    fn load(&self, addr: u64, width: usize) -> MemResult<u64> {
        let mut bytes = [0; 8];
        self.read(addr, &mut bytes[..width])?;

        Ok(u64::from_le_bytes(bytes))
    }

    fn store(&mut self, addr: u64, width: usize, value: u64) -> MemResult<()> {
        self.write(addr, &value.to_le_bytes()[..width])
    }
}

/// There is one thread, so an ordered or atomic access is a plain one with an
/// aligned address.
impl ArmMemory for Recorder {
    fn read(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.check_alignment(addr)?;
        self.memory.read(addr, buf)?;
        self.record(false, addr, buf);

        Ok(())
    }

    fn write(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        self.check_alignment(addr)?;
        self.memory.write(addr, data)?;
        self.record(true, addr, data);

        Ok(())
    }

    fn fetch(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        self.memory.fetch(addr, buf)?;

        if let Ok(word) = <[u8; 4]>::try_from(&*buf) {
            open(&self.log).word = u32::from_le_bytes(word);
        }

        Ok(())
    }

    fn atomic_load_le(&self, addr: u64, width: usize, _order: Ordering) -> MemResult<u64> {
        self.load(addr, width)
    }

    fn atomic_store_le(
        &mut self,
        addr: u64,
        width: usize,
        value: u64,
        _order: Ordering,
    ) -> MemResult<()> {
        self.store(addr, width, value)
    }

    fn atomic_rmw_le(
        &mut self,
        addr: u64,
        width: usize,
        op: RamAtomicOp,
        operand: u64,
        _order: Ordering,
    ) -> MemResult<u64> {
        let old = self.load(addr, width)?;
        self.store(addr, width, op.apply(old, operand, width))?;

        Ok(old)
    }

    /// The architecture lets a comparison that fails write the old value back.
    /// It is always written here, because an instruction of a translation
    /// either stores or does not.
    fn atomic_cas_le(
        &mut self,
        addr: u64,
        width: usize,
        expected: u64,
        replacement: u64,
        _order: Ordering,
    ) -> MemResult<(u64, bool)> {
        let old = self.load(addr, width)?;
        let same = old == expected & crate::word::mask(8 * width as u8);
        self.store(addr, width, if same { replacement } else { old })?;

        Ok((old, same))
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        self.memory.mark_exclusive(addr, size);
    }

    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        self.memory.check_exclusive(addr, size)
    }

    fn clear_exclusive(&mut self) {
        self.memory.clear_exclusive();
    }

    fn requires_alignment(&self) -> bool {
        false
    }

    fn register_mmio(&mut self, base: u64, size: u64, handler: Box<dyn MmioHandler>) {
        self.memory.register_mmio(base, size, handler);
    }

    fn unregister_mmio(&mut self, base: u64) {
        self.memory.unregister_mmio(base);
    }
}

#[cfg(test)]
mod tests {
    use super::super::Executor;
    use super::*;
    use crate::mem::{Image, Isa, Prot};

    const CODE: u64 = 0x40_0000;
    const DATA: u64 = 0x60_0000;

    fn guest(words: &[u32]) -> (Image, Cpu) {
        let mut image = Image::for_isa(Isa::Aarch64);
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.map_zero(DATA, 0x2000, Prot::DATA);
        let code: Vec<u8> = words.iter().flat_map(|word| word.to_le_bytes()).collect();
        image.write(CODE, &code).unwrap();
        let bytes: Vec<u8> = (0..64).map(|i| 0x10 + i).collect();
        image.write(DATA, &bytes).unwrap();

        let mut cpu = Cpu::new(Family::Aarch64);
        cpu.pc = CODE;
        cpu.set(Reg::SP, DATA + 0x1000);

        (image, cpu)
    }

    fn load(size: u8, addr: u64) -> Access {
        let byte = |i: u64| 0x10 + (addr - DATA) + i;
        let value = (0..u64::from(size)).rev().fold(0, |v, i| v << 8 | byte(i));

        Access {
            write: false,
            size,
            addr,
            value,
        }
    }

    #[test]
    fn every_register_survives_a_round_trip() {
        let (image, mut cpu) = guest(&[]);
        let control = [Reg::FPCR, Reg::FPSR];

        for (n, reg) in Family::Aarch64.registers().enumerate() {
            if !control.contains(&reg) {
                cpu.set(reg, 0x1234_5678_0000 + n as u64);
            }
        }
        cpu.set(Reg::FPCR, 0x0040_0000);
        cpu.set(Reg::FPSR, 0x0800_0001);
        cpu.set_nzcv(0xa000_0000);

        let exec = Executor::new(&image, &cpu).unwrap();
        assert_eq!(exec.state(), cpu);
    }

    /// Scalar pairs are two accesses in order, vectors come in chunks.
    #[test]
    fn a_step_reports_its_accesses() {
        let program = [
            (0xa940_2c0a, vec![load(8, DATA), load(8, DATA + 8)]), // ldp x10, x11, [x0]
            (0x3dc0_0400, vec![load(8, DATA + 16), load(8, DATA + 24)]), // ldr q0, [x0, #16]
            (
                0xad40_0400, // ldp q0, q1, [x0]
                (0..4).map(|i| load(8, DATA + 8 * i)).collect(),
            ),
            (0x2d40_0400, vec![load(8, DATA)]), // ldp s0, s1, [x0]
            (0x3d40_0400, vec![load(1, DATA + 1)]), // ldr b0, [x0, #1]
            (
                0x0d40_2000, // ld3 {v0.b, v1.b, v2.b}[0], [x0]
                vec![load(2, DATA), load(1, DATA + 2)],
            ),
        ];
        let words: Vec<u32> = program.iter().map(|(word, _)| *word).collect();
        let (image, mut cpu) = guest(&words);
        cpu.set(Reg::x(0), DATA);

        let mut exec = Executor::new(&image, &cpu).unwrap();
        let mut run = exec.start();

        for (word, expected) in &program {
            assert_eq!(run.step().unwrap(), expected, "{word:#x}");
        }
    }

    /// cas w1, w2, [x0]: once with another value in memory and once with the
    /// same.
    #[test]
    fn a_compare_and_swap_always_stores() {
        let (image, mut cpu) = guest(&[0x88a1_7c02; 2]);
        cpu.set(Reg::x(0), DATA);
        cpu.set(Reg::x(2), 0x5555_5555);
        let old = load(4, DATA);
        let store = |value| Access {
            write: true,
            value,
            ..old
        };

        let mut exec = Executor::new(&image, &cpu).unwrap();
        let mut run = exec.start();

        assert_eq!(run.step().unwrap(), [old, store(old.value)]);
        assert_eq!(run.step().unwrap(), [old, store(0x5555_5555)]);
    }

    #[test]
    fn faults_and_system_calls_stop_the_run() {
        for (what, word, address) in [
            ("svc #0", 0xd400_0001, DATA),
            ("brk #0", 0xd420_0000, DATA),
            ("udf #0", 0x0000_0000, DATA),
            ("wfi", 0xd503_207f, DATA),
            ("a store to code", 0xb900_0001, CODE),
            ("a store to nothing", 0xb900_0001, 0x10),
            ("ldar w1, [x0]", 0x88df_fc01, DATA + 2),
            ("ldadd w1, w1, [x0]", 0xb821_0001, DATA + 2),
            ("ldadd across pages", 0xb821_0001, DATA + 0xffe),
            ("cas w1, w1, [x0] across pages", 0x88a1_7c01, DATA + 0xffe),
            ("ldapur w1, [x0]", 0x9940_0001, DATA + 2),
        ] {
            let (image, mut cpu) = guest(&[word]);
            cpu.set(Reg::x(0), address);
            let mut exec = Executor::new(&image, &cpu).unwrap();

            let stopped = exec.start().step().map(|accesses| accesses.to_vec());

            assert!(
                matches!(stopped, Err(ExecError::Stopped { pc: CODE, .. })),
                "{what}: {stopped:?}"
            );
        }
    }

    /// ldr x1, [sp]
    #[test]
    fn a_misaligned_stack_pointer_faults() {
        for (offset, works) in [(0, true), (8, false)] {
            let (image, mut cpu) = guest(&[0xf940_03e1]);
            cpu.set(Reg::SP, DATA + offset);
            let mut exec = Executor::new(&image, &cpu).unwrap();

            assert_eq!(exec.start().step().is_ok(), works, "sp + {offset}");
        }
    }
}
