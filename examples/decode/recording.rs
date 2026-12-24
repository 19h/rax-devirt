//! Record complete leaf calls. A gather can introduce a symbolic word at
//! the return boundary, before the caller executes its next instruction.

use super::{GATHER, LEAVES, Number, Result, SPREAD};
use devirt::exec::Access;
use devirt::fixture::Fixture;
use devirt::lockstep::Lockstep;
use devirt::machine::Machine;
use devirt::micro::Reg;
use std::collections::BTreeMap;

const STEP_LIMIT: u64 = 100_000_000;
const ARGUMENTS: [Reg; 4] = [Reg::RCX, Reg::RDX, Reg::gpr(8), Reg::gpr(9)];

#[derive(Clone, Copy)]
pub(super) enum GatherMode {
    Concrete,
    Symbolic,
}

/// One completed call of a leaf primitive.
#[derive(Clone, Debug)]
pub(super) struct Call {
    pub f: u64,

    /// RCX, RDX, R8 and R9 at entry.
    pub regs: [u64; 4],

    /// Operand snapshots at RCX and RDX. Unmapped dwords read as zero.
    pub a: Number,
    pub b: Number,

    /// Result bytes at R8, or at RCX for the spreading primitive.
    pub out: Number,
    pub rax: u64,
}

pub(super) struct Recording {
    pub calls: Vec<Call>,
    pub run: Lockstep,

    /// Call indices grouped by the first instruction after the gather.
    pub returns: BTreeMap<u64, Vec<usize>>,

    /// Caller PCs in execution order, including CALL and excluding the leaf body.
    pub caller_path: Vec<u64>,

    /// Data accesses from caller instructions, labelled by the number of
    /// completed primitive calls at the time of the instruction.
    pub accesses: Vec<(usize, Access)>,
}

/// Both the return address and the restored stack pointer must match.
struct OpenCall {
    resume_at: u64,
    caller_rsp: u64,
    call: Call,
}

impl OpenCall {
    fn enter(machine: &mut Machine) -> Result<Self> {
        let rsp = machine.cpu.reg(Reg::RSP);
        let resume_at = machine.mem.load(rsp, 8)?;
        let regs = ARGUMENTS.map(|reg| machine.cpu.reg(reg));

        let call = Call {
            f: machine.cpu.pc,
            regs,
            a: read_number(machine, regs[0]),
            b: read_number(machine, regs[1]),
            out: 0,
            rax: 0,
        };

        Ok(Self {
            resume_at,
            caller_rsp: rsp.wrapping_add(8),
            call,
        })
    }

    fn has_returned(&self, machine: &Machine) -> bool {
        machine.cpu.pc == self.resume_at && machine.cpu.reg(Reg::RSP) == self.caller_rsp
    }

    fn finish(self, machine: &mut Machine) -> Call {
        let mut call = self.call;
        let destination = if call.f == SPREAD {
            call.regs[0]
        } else {
            call.regs[2]
        };

        call.out = read_number(machine, destination);
        call.rax = machine.cpu.reg(Reg::RAX);

        call
    }
}

fn read_number(machine: &mut Machine, address: u64) -> Number {
    let mut number = 0;

    for index in 0..3 {
        let at = address.wrapping_add(4 * index);
        let dword = machine.mem.load(at, 4).unwrap_or(0);

        number |= Number::from(dword) << (32 * index);
    }

    number
}

/// The observer owns the incomplete call. Only completed calls enter the log.
#[derive(Default)]
struct Recorder {
    open: Option<OpenCall>,
    calls: Vec<Call>,
    returns: BTreeMap<u64, Vec<usize>>,
    caller_path: Vec<u64>,
    accesses: Vec<(usize, Access)>,
}

impl Recorder {
    fn observe(&mut self, machine: &mut Machine, mode: GatherMode) -> Result<()> {
        if let Some(frame) = &self.open {
            if !frame.has_returned(machine) {
                return Ok(());
            }

            let frame = self.open.take().expect("open frame checked above");
            let call = frame.finish(machine);

            if call.f == GATHER {
                self.gather(machine, mode)?;
            }

            self.calls.push(call);
        } else {
            self.caller_accesses(machine);
        }

        if LEAVES.contains(&machine.cpu.pc) {
            self.open = Some(OpenCall::enter(machine)?);
        } else {
            self.caller_path.push(machine.cpu.pc);
        }

        Ok(())
    }

    fn caller_accesses(&mut self, machine: &Machine) {
        for &access in &machine.accesses {
            self.accesses.push((self.calls.len(), access));
        }
    }

    fn gather(&mut self, machine: &mut Machine, mode: GatherMode) -> Result<()> {
        let index = self.calls.len();
        let caller = machine.cpu.pc;

        self.returns.entry(caller).or_default().push(index);

        if matches!(mode, GatherMode::Symbolic) {
            let name = format!("g{index}");

            machine.symbolize_regs(&name, &[Reg::RAX], 4)?;
        }

        Ok(())
    }
}

impl Recording {
    pub fn capture(fixture: &Fixture, mode: GatherMode) -> Result<Self> {
        Self::record(fixture, mode, |_, _| false)
    }

    /// Stop before the first different caller instruction or just after
    /// the specified comparison branch, whichever happens first.
    pub fn prefix(
        fixture: &Fixture,
        path: &[u64],
        last_gather: usize,
        last_branch: u64,
    ) -> Result<Self> {
        Self::record(fixture, GatherMode::Concrete, |calls, observed| {
            let Some((&current, previous)) = observed.split_last() else {
                return false;
            };

            let changed = path.get(previous.len()) != Some(&current);
            let finished = calls > last_gather && previous.last() == Some(&last_branch);

            changed || finished
        })
    }

    fn record(
        fixture: &Fixture,
        mode: GatherMode,
        mut stop: impl FnMut(usize, &[u64]) -> bool,
    ) -> Result<Self> {
        let mut run = Lockstep::of(fixture)?;
        let mut recorder = Recorder::default();
        let mut failure = None;

        let reached = run.run_with(STEP_LIMIT, |machine| {
            if machine.cpu.pc == fixture.manifest.stop {
                // Accesses belong to the preceding instruction, including
                // the final RET. The stop PC itself is never executed.
                recorder.caller_accesses(machine);

                return true;
            }

            if let Err(error) = recorder.observe(machine, mode) {
                failure = Some(error);

                return true;
            }

            recorder.open.is_none() && stop(recorder.calls.len(), &recorder.caller_path)
        })?;

        if let Some(error) = failure {
            return Err(error);
        }

        if !reached || recorder.open.is_some() {
            return Err("the round did not end".into());
        }

        Ok(Self {
            calls: recorder.calls,
            run,
            returns: recorder.returns,
            caller_path: recorder.caller_path,
            accesses: recorder.accesses,
        })
    }
}
