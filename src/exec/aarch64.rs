//! RAX's AArch64 interpreter, set up as an operating system sets up a processor
//! for a program.
//!
//! RAX's own user-mode thread reports no data accesses and takes its counter
//! from the host. This drives the core below it directly. The memory of the
//! core is RAX's view of the address space with a record of every load and
//! store around it. The counter advances by one tick for each instruction.
//!
//! The processor has what every Mac with an Apple processor has, and the
//! operations on matrices and `bfloat16` of later ones. It has no branch target
//! identification, whose hints are no-operations on it. The [`Environment`]
//! decides which pointers are signed and which addresses are allowed.

use super::{Access, ExecError};
use crate::cpu::Cpu;
use crate::environment::{Environment, Key, KeyName};
use crate::mem::TAG_SPACE;
use crate::micro::{Family, Reg};
use crate::word::mask;
use rax::arm::aarch64::pauth::{PauthKey, PauthKeys};
use rax::arm::{
    AArch64Config, AArch64Cpu, ArmCpu, ArmError, ArmFeatures, ArmMemory, ArmVersion, CpuExit,
    MemResult, MemoryError, MmioHandler,
};
use rax::error::MemoryAccessKind;
use rax::memory::atomic_ram::RamAtomicOp;
use rax::user::cpu::aarch64::UserArmMemory;
use rax::user::mm::AddressSpace;
use std::collections::BTreeMap;
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

/// SA0 of SCTLR_EL1: an access through a misaligned stack pointer faults.
const CHECK_STACK_ALIGNMENT: u64 = 1 << 4;

/// The bit of PSTATE, and of the register DIT, that is DIT.
const DIT_BIT: u64 = 1 << 24;

/// What the core did with memory during one instruction.
#[derive(Debug, Default)]
struct Log {
    /// The last instruction word that was fetched.
    word: u32,
    accesses: Vec<Access>,
    /// [`Reg::EXCLUSIVE`].
    mark: u64,
    tags: BTreeMap<u64, u8>,
}

/// The two owners are the core and the [`Guest`] around it. They take turns, so
/// nobody ever waits for the lock. RAX requires it for its memories.
type SharedLog = Arc<Mutex<Log>>;

fn open(log: &SharedLog) -> MutexGuard<'_, Log> {
    log.lock().expect("nothing panics while it writes the log")
}

/// The processor described at the top.
fn processor() -> AArch64Config {
    let features = ArmFeatures::armv8_4_base()
        | ArmFeatures::RCPC
        | ArmFeatures::RCPC3
        | ArmFeatures::SB
        | ArmFeatures::FRINTTS
        | ArmFeatures::BF16
        | ArmFeatures::I8MM
        | ArmFeatures::SVE
        | ArmFeatures::RNG
        | ArmFeatures::MTE
        | ArmFeatures::SME
        | ArmFeatures::CRYPTO_AES
        | ArmFeatures::CRYPTO_SM3
        | ArmFeatures::CRYPTO_SM4
        | ArmFeatures::CRYPTO_SHA1
        | ArmFeatures::CRYPTO_SHA256
        | ArmFeatures::CRYPTO_SHA512
        | ArmFeatures::CRYPTO_SHA3;

    AArch64Config {
        version: ArmVersion::V8_5A,
        features,
        gic_config: None,
        ..AArch64Config::v8_2()
    }
}

/// The bits of SCTLR_EL1 that put keys to use. A key that is off changes no
/// pointer. PACGA has no such bit.
const SWITCHES: [(KeyName, u64); 4] = [
    (KeyName::Ia, 1 << 31),
    (KeyName::Ib, 1 << 30),
    (KeyName::Da, 1 << 27),
    (KeyName::Db, 1 << 13),
];

/// The keys that a thread of a running program signs with.
pub(crate) fn keys(core: &AArch64Cpu) -> BTreeMap<KeyName, Key> {
    let PauthKeys { ia, ib, da, db, ga } = core.pauth_keys();
    let values = [
        (KeyName::Ia, ia),
        (KeyName::Ib, ib),
        (KeyName::Da, da),
        (KeyName::Db, db),
        (KeyName::Ga, ga),
    ];
    let controls = core.pauth_controls().sctlr[1];
    let is_off = |name| {
        SWITCHES
            .iter()
            .any(|&(other, switch)| other == name && controls & switch == 0)
    };

    values
        .into_iter()
        .filter(|&(name, _)| !is_off(name))
        .map(|(name, PauthKey { hi, lo })| (name, Key { high: hi, low: lo }))
        .collect()
}

/// Apply what an operating system decides before it starts a program.
fn configure(core: &mut AArch64Cpu, environment: &Environment) -> Result<(), ArmError> {
    let key = |name| {
        let Key { high, low } = environment.key(name).unwrap_or_default();

        PauthKey { hi: high, lo: low }
    };
    core.set_pauth_keys(PauthKeys {
        ia: key(KeyName::Ia),
        ib: key(KeyName::Ib),
        da: key(KeyName::Da),
        db: key(KeyName::Db),
        ga: key(KeyName::Ga),
    });

    let mut controls = core.pauth_controls();
    controls.sctlr[1] |= CHECK_STACK_ALIGNMENT;

    for (name, enable) in SWITCHES {
        if environment.keys.contains_key(&name) {
            controls.sctlr[1] |= enable;
        }
    }

    // No level above traps the use of a key.
    controls.hcr_el2 |= 1 << 40 | 1 << 41;
    controls.scr_el3 |= 1 << 16 | 1 << 17;
    core.set_pauth_controls(controls)?;

    // At EL0 the process has access to SVE and SME length arithmetic.
    let mut system = core.export_sregs();
    if let Some(state) = system.execution.as_mut() {
        if environment.exception_vectors {
            // EL2 and EL3 implemented, AArch64 lower levels, nonsecure EL2.
            let id = &mut state.sysregs.id_aa64pfr0_el1;
            *id = (*id & !0xff00) | 0x1100;
            state.sysregs.scr_el3 |= 1 | (1 << 10);
            state.sysregs.hcr_el2 |= 1 << 31;
        }
        state.sysregs.el1.cpacr |= (3 << 16) | (3 << 24);
        let [random, reseeded] = environment.random_replies.unwrap_or_default();
        state.sysregs.rndr = random;
        state.sysregs.rndrrs = reseeded;
        // CPTR_EL3 (S3_6_C1_C1_2) also gates these operations with EZ and ESM.
        let cptr = state.sysregs.impl_defined.entry(0xf08a).or_default();
        *cptr |= (1 << 8) | (1 << 12);
    }
    core.import_sregs(&system)?;

    // The upper byte of the address of an instruction always counts.
    let ignores_top_byte = environment.data_ignores_top_byte();
    core.set_el0_top_byte_ignore(ignores_top_byte, ignores_top_byte);
    core.set_counter_frequency(environment.counter_frequency);
    core.set_wide_vectors(environment.wide_vectors);

    Ok(())
}

/// A thread that runs AArch64 instructions.
pub(super) struct Guest {
    core: AArch64Cpu,
    suspend_on_wait: bool,
    exception_vectors: bool,
    invalid_mode: bool,
    log: SharedLog,
    /// Instructions executed, which the system counter shows.
    steps: u64,
}

impl Guest {
    pub(super) fn new(space: &AddressSpace, environment: &Environment) -> Result<Guest, ExecError> {
        let log = SharedLog::default();
        let memory = Recorder {
            tagged: environment.checked_tags.then(|| space.clone()),
            memory: UserArmMemory::new(space.clone()),
            log: log.clone(),
            atomics_within_16_bytes: environment.atomics_within_16_bytes,
        };
        let mut core = AArch64Cpu::new(processor(), Box::new(memory));

        // Only a privileged level can write the control registers.
        configure(&mut core, environment)
            .map_err(|e| ExecError::Memory(format!("RAX refused the environment: {e}")))?;
        core.enter_el0();

        Ok(Guest {
            core,
            suspend_on_wait: environment.suspend_on_wait,
            exception_vectors: environment.exception_vectors,
            invalid_mode: false,
            log,
            steps: 0,
        })
    }

    pub(super) fn pc(&self) -> u64 {
        self.core.get_pc()
    }

    pub(super) fn read_tags(&self, start: u64, out: &mut [u8]) {
        let log = open(&self.log);
        for (index, byte) in out.iter_mut().enumerate() {
            let address = start + index as u64;
            *byte = log.tags.get(&address).copied().unwrap_or_default();
        }
    }

    pub(super) fn set_state(&mut self, cpu: &Cpu) {
        let core = &mut self.core;

        for n in 0..31 {
            core.set_x(n, cpu.reg(Reg::x(n)));
        }
        for n in 0..32 {
            let (low, high) = (cpu.reg(Reg::v(n, 0)), cpu.reg(Reg::v(n, 1)));
            core.set_simd(n, u128::from(high) << 64 | u128::from(low));
            let low = cpu.reg(Reg::z(n, 2));
            let high = cpu.reg(Reg::z(n, 3));
            core.set_z_upper(n, u128::from(high) << 64 | u128::from(low));
        }
        core.set_current_sp(cpu.reg(Reg::SP));
        for n in 0..16 {
            core.set_sve_pred(usize::from(n), cpu.reg(Reg::predicate(n)) as u32);
        }
        core.set_sve_ffr(cpu.reg(Reg::FFR) as u32);
        let rows = std::array::from_fn(|row| {
            let low = cpu.reg(Reg::za(row as u8, 0));
            let high = cpu.reg(Reg::za(row as u8, 1));

            u128::from(high) << 64 | u128::from(low)
        });
        core.restore_streaming_state(cpu.reg(Reg::SVCR) as u8, rows);
        core.set_tpidr_el0(cpu.reg(Reg::TPIDR_EL0));
        core.set_tpidrro_el0(cpu.reg(Reg::TPIDRRO_EL0));
        core.set_fpcr_value(cpu.reg(Reg::FPCR) as u32);
        core.set_fpsr_value(cpu.reg(Reg::FPSR) as u32);

        let others = core.el0_spsr() & !DIT_BIT;
        let stays = core.set_el0_spsr(others | cpu.reg(Reg::DIT) & DIT_BIT);
        assert!(stays, "the core runs a program");

        core.set_nzcv_bits((cpu.nzcv() >> 28) as u8);
        if self.exception_vectors {
            let mode = cpu.reg(Reg::MODE);
            let mut stacks = std::array::from_fn(|el| cpu.reg(Reg::stack(el as u8)));
            stacks[(mode >> 2 & 3) as usize] = cpu.reg(Reg::SP);
            let pstate = cpu.nzcv() | cpu.reg(Reg::DIT) | cpu.reg(Reg::DAIF) | mode;
            self.invalid_mode = core.restore_exception_state(pstate, stacks).is_err();
            for el in 1..=3 {
                let values = std::array::from_fn(|i| cpu.reg(Reg::bank(el, i as u8)));
                core.restore_exception_bank(el, values);
            }
        }
        core.set_pc(cpu.pc);
        open(&self.log).mark = cpu.reg(Reg::EXCLUSIVE);
    }

    pub(super) fn state(&self) -> Cpu {
        let mut cpu = state(&self.core);
        cpu.set(Reg::EXCLUSIVE, open(&self.log).mark);
        if self.exception_vectors {
            let pstate = self.core.pstate_bits();
            cpu.set(Reg::MODE, pstate & 31);
            cpu.set(Reg::DAIF, pstate & 0x3c0);
            for (el, sp) in (0..).zip(self.core.banked_stacks()) {
                if el != (pstate >> 2 & 3) as u8 {
                    cpu.set(Reg::stack(el), sp);
                }
            }
            for el in 1..=3 {
                for (i, value) in (0..).zip(self.core.exception_bank(el)) {
                    cpu.set(Reg::bank(el, i), value);
                }
            }
        }

        cpu
    }

    /// Execute the instruction at `pc`, which is where the core is.
    pub(super) fn step(&mut self, pc: u64) -> Result<(), ExecError> {
        open(&self.log).accesses.clear();
        self.core.set_generic_counter(self.steps);
        self.steps += 1;

        if self.invalid_mode {
            return Err(ExecError::Stopped {
                pc,
                why: "unsupported exception mode".into(),
            });
        }
        let result = if self.exception_vectors {
            self.core.step_with_vectors()
        } else {
            self.core.step_user_pauth(false)
        };
        let why = match result {
            Ok(CpuExit::Continue) => return Ok(()),
            Ok(exit @ (CpuExit::Wfe | CpuExit::Wfi)) => {
                if self.suspend_on_wait {
                    let instruction = if exit == CpuExit::Wfe { "WFE" } else { "WFI" };

                    return Err(ExecError::Suspended { pc, instruction });
                }

                // The default single-thread replay supplies an immediate wake.
                self.core.clear_wait();

                return Ok(());
            }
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
    if matches!(word & 0xffc0_a000, 0x8580_0000 | 0xe580_0000) {
        return true;
    }

    word >> 25 & 0b111 == 0b110
        && word & 0xbfbf_fc00 != 0x0d01_8400
        && word & 0x3f20_0c00 != 0x1d00_0800
}

/// How the address of an access has to be aligned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Alignment {
    Any,
    /// To its size, which is this many bytes.
    Natural(u64),
    /// The same, or if the [`Environment`] allows it, so that these bytes are
    /// within 16 bytes that are aligned.
    Atomic(u64),
}

impl Alignment {
    /// What the instruction `word` needs. RAX does not check all of it.
    fn of(word: u32) -> Alignment {
        let class = word >> 24 & 0b11_1111;
        let bytes = 1 << (word >> 30);
        let bit = |n: u32| word >> n & 1 == 1;
        let (is_not_exclusive, is_pair) = (bit(23), bit(21));

        let is_ordered_unscaled = class == 0b01_1001 && word & 0x0020_0c00 == 0;
        let is_atomic_operation = class == 0b11_1000 && word & 0x0020_0c00 == 0x0020_0000;

        if word & 0xbfbf_fc00 == 0x0d01_8400 {
            return Alignment::Atomic(8);
        }

        if word & 0x3f20_0c00 == 0x1d00_0800 {
            return Alignment::Atomic(if bit(23) { 16 } else { bytes });
        }

        let indexed = word & 0xbfbf_fc00 == 0x9980_0800 || word & 0xbfa0_ec00 == 0x9900_0800;
        if indexed || is_ordered_unscaled || is_atomic_operation {
            return Alignment::Atomic(bytes);
        }

        if class != 0b00_1000 {
            return Alignment::Any;
        }

        let is_compare_and_swap = is_pair && !bit(31);

        if is_not_exclusive {
            Alignment::Atomic(bytes)
        } else if is_compare_and_swap {
            // Bit 30 alone is the size of each half.
            Alignment::Atomic(8 << (word >> 30))
        } else if is_pair {
            Alignment::Natural(2 * bytes)
        } else {
            Alignment::Natural(bytes)
        }
    }

    /// The error of an instruction that accesses `addr`.
    fn check(self, addr: u64, atomics_within_16_bytes: bool) -> MemResult<()> {
        let (bytes, is_atomic) = match self {
            Alignment::Any => return Ok(()),
            Alignment::Natural(bytes) => (bytes, false),
            Alignment::Atomic(bytes) => (bytes, true),
        };
        let is_within_16_bytes = addr % 16 + bytes <= 16;
        let is_multiple = addr.is_multiple_of(bytes);

        if is_multiple || is_atomic && atomics_within_16_bytes && is_within_16_bytes {
            return Ok(());
        }

        Err(MemoryError::Alignment {
            addr,
            required: bytes as usize,
        })
    }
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

/// The registers of a thread, as far as [`Cpu`] has them. No address is marked
/// for an exclusive store, because a thread that is stopped loses its mark.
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
        let upper = core.z_upper(n);
        cpu.set(Reg::z(n, 2), upper as u64);
        cpu.set(Reg::z(n, 3), (upper >> 64) as u64);
    }
    cpu.set(Reg::SP, core.current_sp());
    for n in 0..16 {
        let bits = core.sve_pred(usize::from(n));
        cpu.set(Reg::predicate(n), u64::from(bits));
    }
    cpu.set(Reg::FFR, u64::from(core.sve_ffr()));
    cpu.set(Reg::SVCR, core.svcr().into());
    for (row, &bits) in (0..).zip(core.za_rows()) {
        cpu.set(Reg::za(row, 0), bits as u64);
        cpu.set(Reg::za(row, 1), (bits >> 64) as u64);
    }
    cpu.set(Reg::TPIDR_EL0, core.tpidr_el0());
    cpu.set(Reg::TPIDRRO_EL0, core.tpidrro_el0());
    cpu.set(Reg::FPCR, u64::from(core.fpcr_value()));
    cpu.set(Reg::FPSR, u64::from(core.fpsr_value()));
    cpu.set(Reg::DIT, core.el0_spsr() & DIT_BIT);
    cpu.set_nzcv(u64::from(core.nzcv_bits()) << 28);

    cpu
}

/// What [`Reg::EXCLUSIVE`] holds after an exclusive load of `bytes` bytes.
fn mark_of(addr: u64, bytes: usize) -> u64 {
    (bytes as u64) << 56 | addr & mask(56)
}

/// The memory of a process with a record of what an instruction did to it.
#[derive(Debug)]
struct Recorder {
    tagged: Option<AddressSpace>,
    memory: UserArmMemory,
    log: SharedLog,
    atomics_within_16_bytes: bool,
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
        let log = open(&self.log);
        let word = log.word;
        if word & 0x3fa0_0c00 == 0x1d80_0800 && !log.accesses.is_empty() {
            return Ok(());
        }

        let alignment = Alignment::of(word);
        alignment.check(addr, self.atomics_within_16_bytes)?;
        if word & 0xbfa0_ec00 == 0x9900_0800 && log.accesses.is_empty() {
            // Validate both elements before the first store becomes visible.
            let bytes = 1 << (word >> 30);
            let highest_first = word & 0x0040_1000 == 0;
            let other = if highest_first {
                addr.wrapping_sub(bytes)
            } else {
                addr.wrapping_add(bytes)
            };
            alignment.check(other, self.atomics_within_16_bytes)?;
        }

        Ok(())
    }

    /// Read and record, in parts of up to eight bytes.
    fn load(&self, addr: u64, buf: &mut [u8]) -> MemResult<()> {
        for (n, part) in (0..).zip(buf.chunks_mut(8)) {
            let at = addr.wrapping_add(8 * n);
            self.memory.read(at, part)?;
            self.record(false, at, part);
        }

        Ok(())
    }

    /// Write and record, in parts of up to eight bytes.
    fn store(&mut self, addr: u64, data: &[u8]) -> MemResult<()> {
        for (n, part) in (0..).zip(data.chunks(8)) {
            let at = addr.wrapping_add(8 * n);
            self.memory.write(at, part)?;
            self.record(true, at, part);
        }

        Ok(())
    }

    fn load_word(&self, addr: u64, width: usize) -> MemResult<u64> {
        let mut bytes = [0; 8];
        self.check_alignment(addr)?;
        self.load(addr, &mut bytes[..width])?;

        Ok(u64::from_le_bytes(bytes))
    }

    fn store_word(&mut self, addr: u64, width: usize, value: u64) -> MemResult<()> {
        self.check_alignment(addr)?;

        self.store(addr, &value.to_le_bytes()[..width])
    }
}

/// The two numbers in 8 or 16 bytes.
fn halves(bytes: &[u8]) -> (u64, u64) {
    let number = |half: &[u8]| {
        half.iter()
            .rev()
            .fold(0, |number, &byte| number << 8 | u64::from(byte))
    };
    let (low, high) = bytes.split_at(bytes.len() / 2);

    (number(low), number(high))
}

fn tag_abort(write: bool, status: u32) -> ArmError {
    ArmError::ArchitecturalException {
        ec: 0x24,
        iss: status | (u32::from(write) << 6),
        target_el: Some(1),
    }
}

/// There is one thread, so an ordered or atomic access is a plain one with an
/// aligned address.
impl ArmMemory for Recorder {
    fn allocation_tag(&self, address: u64) -> Result<u8, ArmError> {
        let Some(space) = &self.tagged else {
            return Ok(0);
        };
        let data = address & 0x00ff_ffff_ffff_fff0;
        space
            .translate(data, MemoryAccessKind::Read)
            .map_err(|_| tag_abort(false, 4))?;
        let slot = TAG_SPACE | data;
        let tag = open(&self.log).tags.get(&slot).copied().unwrap_or_default();
        self.record(false, slot, &[tag]);

        Ok(tag)
    }

    fn set_allocation_tag(&mut self, address: u64, tag: u8) -> Result<(), ArmError> {
        let Some(space) = &self.tagged else {
            return Ok(());
        };
        if address & 15 != 0 {
            return Err(tag_abort(true, 0x21));
        }

        let data = address & 0x00ff_ffff_ffff_ffff;
        space
            .translate(data, MemoryAccessKind::Write)
            .map_err(|_| tag_abort(true, 0xf))?;
        let slot = TAG_SPACE | data;
        open(&self.log).tags.insert(slot, tag);
        self.record(true, slot, &[tag]);

        Ok(())
    }

    fn check_tags(&self, address: u64, bytes: usize, write: bool) -> Result<(), ArmError> {
        if self.tagged.is_none() {
            return Ok(());
        }

        let mut log = open(&self.log);
        let word = log.word;
        if word & 0xff20_0000 == 0xd920_0000 || word & 0xfe40_0000 == 0x6800_0000 {
            return Ok(());
        }

        let logical = (address >> 56) as u8 & 15;
        for offset in [0, bytes - 1] {
            let at = address.wrapping_add(offset as u64);
            let slot = TAG_SPACE | (at & 0x00ff_ffff_ffff_fff0);
            let tag = log.tags.get(&slot).copied().unwrap_or_default();
            if logical != tag {
                return Err(tag_abort(write, 0x11));
            }

            let read = Access {
                write: false,
                addr: slot,
                size: 1,
                value: tag.into(),
            };
            // Report the checks of both halves before the stores of a pair.
            let position = log.accesses.partition_point(|access| !access.write);
            log.accesses.insert(position, read);
            if bytes == 1 {
                break;
            }
        }

        Ok(())
    }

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
        self.load_word(addr, width)
    }

    fn atomic_store_le(
        &mut self,
        addr: u64,
        width: usize,
        value: u64,
        _order: Ordering,
    ) -> MemResult<()> {
        self.store_word(addr, width, value)
    }

    fn atomic_rmw_le(
        &mut self,
        addr: u64,
        width: usize,
        op: RamAtomicOp,
        operand: u64,
        _order: Ordering,
    ) -> MemResult<u64> {
        let old = self.load_word(addr, width)?;
        self.store_word(addr, width, op.apply(old, operand, width))?;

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
        let old = self.load_word(addr, width)?;
        let same = old == expected & mask(8 * width as u8);
        self.store_word(addr, width, if same { replacement } else { old })?;

        Ok((old, same))
    }

    /// Writes when the comparison fails too, like
    /// [`atomic_cas_le`](ArmMemory::atomic_cas_le).
    fn atomic_cas_pair_le(
        &mut self,
        addr: u64,
        elsize: usize,
        expected: (u64, u64),
        replacement: (u64, u64),
        _order: Ordering,
    ) -> MemResult<((u64, u64), bool)> {
        let used = mask(8 * elsize as u8);
        let mut bytes = [0; 16];
        let bytes = &mut bytes[..2 * elsize];
        self.check_alignment(addr)?;
        self.load(addr, bytes)?;

        let old = halves(bytes);
        let same = old == (expected.0 & used, expected.1 & used);

        if same {
            bytes[..elsize].copy_from_slice(&replacement.0.to_le_bytes()[..elsize]);
            bytes[elsize..].copy_from_slice(&replacement.1.to_le_bytes()[..elsize]);
        }

        self.store(addr, bytes)?;

        Ok((old, same))
    }

    fn read_exclusive(&mut self, addr: u64, size: usize) -> MemResult<Vec<u8>> {
        let mut bytes = vec![0; size];
        self.check_alignment(addr)?;
        self.load(addr, &mut bytes)?;
        open(&self.log).mark = mark_of(addr, size);

        Ok(bytes)
    }

    /// Writes what is there already if the address is not marked, like
    /// [`atomic_cas_le`](ArmMemory::atomic_cas_le). A mark on other bytes is an
    /// error, because the architecture leaves the outcome open.
    fn write_exclusive(&mut self, addr: u64, data: &[u8]) -> MemResult<bool> {
        self.check_alignment(addr)?;

        let mark = open(&self.log).mark;
        let is_marked = mark == mark_of(addr, data.len());

        if !is_marked && mark != 0 {
            return Err(MemoryError::ExclusiveFailed { addr });
        }

        let mut old = vec![0; data.len()];
        self.load(addr, &mut old)?;
        self.store(addr, if is_marked { data } else { &old })?;
        self.clear_exclusive();

        Ok(is_marked)
    }

    fn mark_exclusive(&mut self, addr: u64, size: u8) {
        open(&self.log).mark = mark_of(addr, usize::from(size));
    }

    fn check_exclusive(&mut self, addr: u64, size: u8) -> bool {
        let mark = std::mem::take(&mut open(&self.log).mark);

        mark == mark_of(addr, usize::from(size))
    }

    fn clear_exclusive(&mut self) {
        open(&self.log).mark = 0;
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
        let control = [Reg::FPCR, Reg::FPSR, Reg::DIT];

        for (n, reg) in Family::Aarch64.registers().enumerate() {
            if reg.0 >= Reg::MODE.0 {
                continue;
            }

            if reg == Reg::SVCR {
                cpu.set(reg, 3);
            } else if matches!(reg, Reg(153..=169)) {
                // At VL=128 each predicate and the FFR have 16 bits.
                cpu.set(reg, 0x8000 | n as u64);
            } else if !control.contains(&reg) {
                cpu.set(reg, 0x1234_5678_0000 + n as u64);
            }
        }
        cpu.set(Reg::FPCR, 0x0040_0000);
        cpu.set(Reg::FPSR, 0x0800_0001);
        cpu.set(Reg::DIT, DIT_BIT);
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
    fn pending_wait_suspends_at_the_instruction_boundary() {
        let (mut image, cpu) = guest(&[0xd503_207f]);
        image.set_environment(Environment {
            suspend_on_wait: true,
            ..Environment::default()
        });
        let mut executor = Executor::new(&image, &cpu).unwrap();

        let error = executor.start().step().unwrap_err();

        assert!(matches!(error, ExecError::Suspended { pc: CODE, .. }));
        assert_eq!(executor.pc(), CODE + 4);
    }

    #[test]
    fn fixed_random_replies_include_failure_flags() {
        let (mut image, cpu) = guest(&[0xd53b_2400, 0xd53b_2421]);
        image.set_environment(Environment {
            random_replies: Some([0x1234, 0]),
            ..Environment::default()
        });
        let mut executor = Executor::new(&image, &cpu).unwrap();
        let mut session = executor.start();

        session.step().unwrap();
        assert_eq!(session.state().reg(Reg::x(0)), 0x1234);
        assert_eq!(session.state().nzcv(), 0);

        session.step().unwrap();
        assert_eq!(session.state().reg(Reg::x(1)), 0);
        assert_eq!(session.state().nzcv(), 1 << 30);
    }

    #[test]
    fn faults_and_system_calls_stop_the_run() {
        for (what, word, address) in [
            ("svc #0", 0xd400_0001, DATA),
            ("brk #0", 0xd420_0000, DATA),
            ("udf #0", 0x0000_0000, DATA),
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
