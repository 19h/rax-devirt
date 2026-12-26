//! RAX's x86 thread and the accesses it records.

use super::{Access, ExecError};
use crate::cpu::Cpu;
use crate::mem::Isa;
use crate::micro::Reg;
use rax::cpu::{MemAccess, MemRecord, Registers, VCpu};
use rax::user::cpu::x86_64::{X86Exit, X86UserCpu};
use rax::user::mm::AddressSpace;

/// A thread that runs x86-64 or i386 instructions.
pub(super) struct Guest {
    cpu: X86UserCpu,
    records: Vec<MemRecord>,
}

impl Guest {
    pub(super) fn new(space: &AddressSpace, isa: Isa) -> Guest {
        let mut cpu = X86UserCpu::new(space);
        cpu.set_compat(isa == Isa::I386);
        cpu.vcpu_mut().set_mem_recording(true);

        Guest {
            cpu,
            records: Vec::new(),
        }
    }

    pub(super) fn pc(&self) -> u64 {
        self.cpu.pc()
    }

    pub(super) fn set_state(&mut self, cpu: &Cpu) {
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

    pub(super) fn state(&self) -> Cpu {
        state(&self.cpu)
    }

    /// Execute the instruction at `pc`, which is where the thread is.
    pub(super) fn step(&mut self, pc: u64) -> Result<(), ExecError> {
        self.records.clear();
        let exit = self.cpu.step();
        self.cpu.vcpu_mut().drain_mem_records(&mut self.records);

        match exit {
            X86Exit::Yield => Ok(()),
            other => Err(ExecError::Stopped {
                pc,
                why: format!("{other:x?}"),
            }),
        }
    }

    /// Append the data accesses of the last step to `out`.
    pub(super) fn report(&self, out: &mut Vec<Access>) -> Result<(), ExecError> {
        for r in &self.records {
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
            out.push(Access {
                write,
                size: r.size,
                addr: r.addr,
                value: r.value,
            });
        }

        Ok(())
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
