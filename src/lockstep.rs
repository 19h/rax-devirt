//! Runs a translation beside RAX and compares the two after every instruction.
//!
//! Compared are the instruction pointer, all registers, all flags and the
//! address, size and value of every load and store. RAX's direct interpreter
//! shares no code with the lifter behind the translation, so a mistake on
//! either side shows up here as soon as it changes a value.
//!
//! Values that the architecture leaves undefined are the one exception: the
//! machine takes them from RAX, and marks them as unknown.

use crate::cpu::{Cpu, Difference};
use crate::exec::{Access, ExecError, Executor, Session};
use crate::fixture::Fixture;
use crate::lift::{self, LiftError};
use crate::machine::{Machine, Stage, Stop};
use crate::mem::{Denied, Image, Memory, PAGE};
use crate::micro::{Fault, Flow, LONGEST_INSTRUCTION, Micro, Uop};
use crate::term::TermId;
use rustc_hash::FxHashMap;
use std::collections::BTreeSet;
use std::sync::Arc;

#[derive(Debug, thiserror::Error)]
#[error("step {step}, {pc:#x} {}: {what}", hex(.code))]
pub struct Failure {
    /// Number of instructions that agreed.
    pub step: u64,
    pub pc: u64,
    pub code: Vec<u8>,
    pub what: What,
}

#[derive(Debug, thiserror::Error)]
pub enum What {
    #[error(transparent)]
    Lift(#[from] LiftError),
    #[error("the instruction bytes depend on an input")]
    SymbolicCode,
    #[error(transparent)]
    Exec(#[from] ExecError),
    /// The program calls, reads or writes something of a library that the
    /// image does not have.
    #[error("the program needs {name}, which its file imports, at {addr:#x}")]
    Import { name: String, addr: u64 },
    /// The program had memory there that its snapshot does not have.
    #[error(
        "the snapshot leaves out the memory at {0:#x}, which the program needs. \
         Capture it again with --include {page:#x}:{PAGE:#x}",
        page = .0 / PAGE as u64 * PAGE as u64
    )]
    Absent(u64),
    #[error("the translation stops where RAX does not: {0}")]
    Stop(#[from] Stop),
    #[error("RAX and the translation differ in {}", list(.0))]
    State(Vec<Difference>),
    #[error("RAX accessed {rax:x?}, the translation {ours:x?}")]
    Accesses { rax: Vec<Access>, ours: Vec<Access> },
    #[error("memory differs at {addr:#x}: RAX has {rax:#x}, the translation {ours:#x}")]
    Memory { addr: u64, rax: u8, ours: u8 },
    /// The run was cut and got another end, and has merged a branch over that
    /// one before.
    #[error("the run ends here, but may have ended before in a block that was merged")]
    Passed,
}

impl What {
    /// The program did something here that ends it, or that cannot be followed.
    /// Otherwise RAX and the translation differ, or this crate or the computer
    /// is to blame.
    pub(crate) fn is_about_the_program(&self) -> bool {
        match self {
            What::Exec(ExecError::Memory(_)) | What::Lift(LiftError::Malformed(_)) => false,
            What::Exec(_) | What::Lift(_) | What::SymbolicCode => true,
            What::Import { .. } | What::Absent(_) => true,
            // RAX executes these, and only what comes after goes wrong.
            What::Stop(Stop::Fault(fault)) => matches!(
                fault,
                Fault::NonCanonical
                    | Fault::PcAlignment
                    | Fault::AlignmentCheck
                    | Fault::SingleStep
            ),
            What::Stop(Stop::Memory(_)) | What::State(_) | What::Accesses { .. } => false,
            What::Memory { .. } | What::Passed => false,
        }
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn list(all: &[Difference]) -> String {
    let text: Vec<String> = all.iter().map(|d| d.to_string()).collect();
    text.join(", ")
}

/// Translations of the code that was executed, each made once.
#[derive(Default)]
pub struct Code {
    index: FxHashMap<u64, u32>,
    all: Vec<Micro>,
    /// Address and position in `all`, direct-mapped.
    recent: Vec<(u64, u32)>,
    /// Translations that were replaced on purpose.
    replaced: FxHashMap<u64, Micro>,
    /// Results of [`Code::block`].
    blocks: FxHashMap<(u64, u64), Option<Arc<[Micro]>>>,
}

const RECENT: usize = 1 << 14;

impl Code {
    /// The translation of the instruction at `pc`, for the memory as it is.
    #[inline(always)]
    fn get(&mut self, mem: &mut Memory, pc: u64) -> Result<&Micro, What> {
        if mem.take_code_change() {
            self.index.clear();
            self.all.clear();
            self.recent.clear();
            self.blocks.clear();
        }
        let slot = pc as usize % RECENT;
        match self.recent.get(slot) {
            Some(&(tag, at)) if tag == pc => Ok(&self.all[at as usize]),
            _ => self.get_slow(mem, pc),
        }
    }

    #[cold]
    fn get_slow(&mut self, mem: &mut Memory, pc: u64) -> Result<&Micro, What> {
        if self.recent.is_empty() {
            // An address that belongs in another entry never matches.
            let empty = |slot| (slot + 1, 0);
            self.recent = (0..RECENT as u64).map(empty).collect();
        }
        let at = match self.index.get(&pc) {
            Some(&at) => at,
            None => {
                let mut bytes = [0; LONGEST_INSTRUCTION];
                let n = mem.fetch(pc, &mut bytes);
                let image = mem.image();
                if let Some(what) = missing_at(image, pc) {
                    return Err(what);
                }
                let micro = lift::translate_for(image.isa(), image.environment(), pc, &bytes[..n])?;
                if mem.has_term(pc, micro.len as u64) {
                    return Err(What::SymbolicCode);
                }
                mem.mark_code(pc, micro.len as u64);
                let micro = self.replaced.get(&pc).cloned().unwrap_or(micro);
                let at = self.all.len() as u32;
                self.all.push(micro);
                self.index.insert(pc, at);
                at
            }
        };
        self.recent[pc as usize % RECENT] = (pc, at);
        Ok(&self.all[at as usize])
    }

    /// The instructions from `block.0` up to `block.1`, if there are at most
    /// `most` and each just goes on to the next. A block with an instruction
    /// that takes a value from outside is not one either, because only the
    /// executor could tell which.
    fn block(&mut self, mem: &mut Memory, block: (u64, u64), most: usize) -> Option<Arc<[Micro]>> {
        // An event sent by either arm could determine whether a later WFE
        // retires. Only the reference executor owns the pending event.
        if mem.image().environment().suspend_on_wait {
            return None;
        }

        if let Some(known) = self.blocks.get(&block) {
            return known.clone();
        }
        let mut found = Vec::new();
        let mut pc = block.0;
        while pc < block.1 && found.len() < most {
            // Nothing says that this code is ever executed, so it may be
            // anything. That is no error here. It is not kept, because nothing
            // tells when these bytes become an instruction.
            let Ok(micro) = self.get(mem, pc) else {
                return None;
            };
            let outside = |op: &Uop| matches!(op, Uop::External { .. });
            if micro.flow != Flow::Next || micro.ops.iter().any(outside) {
                break;
            }
            pc = micro.next_pc();
            found.push(micro.clone());
        }
        let found = (pc == block.1).then(|| found.into());
        self.blocks.insert(block, found.clone());
        found
    }

    /// Every translation made so far.
    pub fn translations(&self) -> &[Micro] {
        &self.all
    }

    /// Use another translation for an address. Tests plant mistakes with this
    /// to see that the comparison finds them.
    pub fn replace(&mut self, micro: Micro) {
        self.index.remove(&micro.pc);
        self.recent.clear();
        self.blocks.clear();
        self.replaced.insert(micro.pc, micro);
    }
}

/// A machine and an executor that run the same program.
pub struct Lockstep {
    pub machine: Machine,
    pub code: Code,
    exec: Executor,
}

impl Lockstep {
    pub fn new(image: Arc<Image>, cpu: Cpu) -> Result<Lockstep, ExecError> {
        Ok(Lockstep {
            exec: Executor::new(&image, &cpu)?,
            machine: Machine::new(image, cpu),
            code: Code::default(),
        })
    }

    /// Both sides at the start of a fixture, with its inputs as numbers.
    pub fn of(fixture: &Fixture) -> Result<Lockstep, ExecError> {
        Lockstep::new(Arc::new(fixture.image.clone()), fixture.cpu.clone())
    }

    /// Execute until the instruction at `stop` is next or `limit` more
    /// instructions have been executed. Returns true if `stop` was reached.
    /// Then every input that fulfills the constraints comes to `stop` with the
    /// state that the terms give. It is there for the first time since the run
    /// began or was last at an end.
    ///
    /// A run that `limit` has cut goes on with the next call. If that names
    /// another `stop`, the run may have been there before it was cut. Then all
    /// these inputs were there as often, and the state is the one of the next
    /// time. If it depends on the input how often, because a branch over `stop`
    /// was merged before the cut, the end is refused with [`What::Passed`],
    /// also when the caller asks again.
    ///
    /// After [`What::Exec`], [`What::Stop`], [`What::State`] and
    /// [`What::Accesses`] the two sides may differ, and no later call means
    /// anything.
    pub fn run(&mut self, stop: u64, limit: u64) -> Result<bool, Failure> {
        self.run_and_watch(stop, limit, |_, _| {})
    }

    /// The same, and show every instruction to `watch` after it was executed.
    pub fn run_and_watch(
        &mut self,
        stop: u64,
        limit: u64,
        watch: impl FnMut(&Micro, &Machine),
    ) -> Result<bool, Failure> {
        self.go(Some(stop), limit, |m| m.cpu.pc == stop, watch)
    }

    /// Execute until `done` says so, which is asked before every instruction.
    /// Returns false if `limit` instructions were executed first.
    ///
    /// No branch is merged, whatever the policy says. Another input could go
    /// through the block that this run skips, and nobody can tell whether
    /// `done` would end the run there. For the same reason a run that has
    /// merged a branch with [`Lockstep::run`] and was then cut cannot end in
    /// this way. That is [`What::Passed`], wherever `done` says so.
    pub fn run_with(
        &mut self,
        limit: u64,
        done: impl FnMut(&mut Machine) -> bool,
    ) -> Result<bool, Failure> {
        self.go(None, limit, done, |_, _| {})
    }

    /// `stop` is the only address at which `done` can say so, if there is one.
    fn go(
        &mut self,
        stop: Option<u64>,
        limit: u64,
        mut done: impl FnMut(&mut Machine) -> bool,
        mut watch: impl FnMut(&Micro, &Machine),
    ) -> Result<bool, Failure> {
        self.machine.stop = stop;
        let mut session = self.exec.start();
        let mut left = limit;
        loop {
            if self.machine.fork.is_some() {
                merge(&mut self.machine, &mut self.code);
            }
            let (step, pc) = (self.machine.step, self.machine.cpu.pc);
            let what = if done(&mut self.machine) {
                if self.machine.arrive() {
                    return Ok(true);
                }
                What::Passed
            } else if left == 0 {
                self.machine.settle();
                return Ok(false);
            } else {
                left -= 1;
                match one(&mut session, &mut self.machine, &mut self.code) {
                    Ok(micro) => {
                        watch(micro, &self.machine);
                        continue;
                    }
                    Err(what) => what,
                }
            };
            let mut code = [0; LONGEST_INSTRUCTION];
            let n = self.machine.mem.fetch(pc, &mut code);
            return Err(Failure {
                step,
                pc,
                code: code[..n].to_vec(),
                what,
            });
        }
    }

    /// Compare all of memory. The accesses are compared after every
    /// instruction, so this finds only what RAX did not report.
    pub fn compare_memory(&mut self) -> Result<(), Failure> {
        let fail = |step, what| Failure {
            step,
            pc: 0,
            code: Vec::new(),
            what,
        };
        let step = self.machine.step;
        let mut theirs = [0; PAGE];
        for addr in self.compared_pages() {
            self.exec
                .read_page(addr, &mut theirs)
                .map_err(|e| fail(step, e.into()))?;
            let ours = self.machine.mem.page_bytes(addr).expect("mapped");
            if let Some(i) = (0..PAGE).find(|&i| ours[i] != theirs[i]) {
                return Err(fail(
                    step,
                    What::Memory {
                        addr: addr + i as u64,
                        rax: theirs[i],
                        ours: ours[i],
                    },
                ));
            }
        }
        Ok(())
    }

    /// The pages that the image holds, those that the machine has stored to, and
    /// the distant ones that RAX could have written to. Both sides read any
    /// other distant page from the same place.
    fn compared_pages(&self) -> BTreeSet<u64> {
        let mut pages = self.machine.mem.changeable_pages();

        for range in self.machine.mem.image().distant_ranges() {
            if range.prot().write {
                let addresses = range.pages().map(|number| number * PAGE as u64);
                pages.extend(addresses.filter(|&address| self.exec.has_page(address)));
            }
        }

        pages
    }

    pub fn executor(&self) -> &Executor {
        &self.exec
    }

    /// The terms of the registers and flags that the next instruction reads.
    /// If it cannot be translated, those of its bytes.
    pub(crate) fn read_next(&mut self) -> Vec<TermId> {
        let machine = &mut self.machine;
        let pc = machine.cpu.pc;
        let mut terms = Vec::new();
        match self.code.get(&mut machine.mem, pc) {
            Ok(micro) => {
                for op in &micro.ops {
                    terms.extend(match *op {
                        Uop::Get { reg, .. } => machine.reg_term(reg),
                        Uop::GetFlag { flag, .. } => machine.flag_term(flag),
                        _ => None,
                    });
                }
            }
            Err(_) => {
                for i in 0..machine.cpu.family.longest_instruction() {
                    let addr = pc.wrapping_add(i as u64);
                    terms.extend(machine.mem.load_term(&mut machine.graph, addr, 1));
                }
            }
        }
        terms
    }
}

/// Go on with a branch that may be merged. A run that skips the block meets
/// the other way here, where only the machine executes it. The instructions
/// are translations like all others, but these values of their operands are
/// not compared with RAX.
#[cold]
fn merge(machine: &mut Machine, code: &mut Code) {
    let fork = machine.fork.as_ref().expect("a branch is open");
    let (stage, block) = (fork.stage, fork.block);
    match stage {
        Stage::Open => match code.block(&mut machine.mem, block, machine.policy.merge) {
            None => {
                machine.decide();
                machine.tidy();
            }
            Some(micros) if machine.skips() => machine.run_aside(&micros),
            Some(_) => machine.enter(),
        },
        // The rest of the block may be other code now, and lead out of it.
        Stage::Inside if machine.mem.log_has_code() => {
            machine.decide();
            machine.tidy();
        }
        Stage::Inside if machine.cpu.pc == block.1 => machine.leave(),
        Stage::Inside => {}
        Stage::Aside => unreachable!("it is done at once"),
    }
}

/// What the program would have at an address, if the image knows that it lacks
/// something there.
fn missing_at(image: &Image, addr: u64) -> Option<What> {
    if let Some(name) = image.import(addr) {
        let name = name.into();

        return Some(What::Import { name, addr });
    }

    image.is_absent(addr).then_some(What::Absent(addr))
}

/// What an instruction that RAX could not execute wanted from a library, or
/// from memory that a snapshot leaves out.
///
/// To find out, the machine executes it as well, which can add conditions
/// about the address. If the image lacks nothing, the machine stays as it is.
#[cold]
fn missing(machine: &mut Machine, micro: &Micro) -> Option<What> {
    let image = machine.mem.image().clone();

    if !image.has_imports() && !image.has_absent() {
        return None;
    }

    let before = machine.cpu.clone();
    let stop = machine.execute(micro, &before).err()?;

    let Stop::Memory(Denied::Unmapped { addr, size }) = stop else {
        return None;
    };
    let last = addr.wrapping_add(u64::from(size) - 1);

    missing_at(&image, addr).or_else(|| missing_at(&image, last))
}

#[inline(always)]
fn one<'a>(
    session: &mut Session,
    machine: &mut Machine,
    code: &'a mut Code,
) -> Result<&'a Micro, What> {
    let micro = code.get(&mut machine.mem, machine.cpu.pc)?;
    if let Err(error) = session.step() {
        return Err(missing(machine, micro).unwrap_or(error.into()));
    }
    let after = session.state();
    machine.execute(micro, &after)?;
    if machine.cpu != after {
        return Err(What::State(after.differences(&machine.cpu)));
    }
    if machine.accesses != session.accesses() {
        return Err(What::Accesses {
            rax: session.accesses().to_vec(),
            ours: machine.accesses.clone(),
        });
    }
    Ok(micro)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lift::tests::{Rng, break_it};
    use crate::mem::Prot;
    use crate::micro::Reg;
    use std::path::Path;

    const CODE: u64 = 0x40_0000;

    fn run(code: &[u8], prot: Prot, steps: u64) -> (Lockstep, Result<bool, Failure>) {
        let mut image = Image::new();
        image.map_zero(CODE, 0x1000, prot);
        image.write(CODE, code).unwrap();
        let mut cpu = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        cpu.set(Reg::RSI, CODE + 0x800);
        let mut lockstep = Lockstep::new(Arc::new(image), cpu).unwrap();
        let end = lockstep.run(0, steps);
        (lockstep, end)
    }

    /// A program that changes its next instruction runs the new one.
    #[test]
    fn code_that_changes_is_translated_again() {
        let code = [
            // l: mov al, 1; inc byte [l + 1]; jmp l
            0xb0, 0x01, 0xfe, 0x05, 0xf9, 0xff, 0xff, 0xff, 0xeb, 0xf6,
        ];
        let writable = Prot {
            write: true,
            exec: true,
        };
        let (lockstep, end) = run(&code, writable, 7);
        assert!(!end.unwrap());
        assert_eq!(lockstep.machine.cpu.reg(Reg::RAX), 3);
        // Of the last round only: jmp and mov.
        assert_eq!(lockstep.code.translations().len(), 2);
    }

    #[test]
    fn code_that_depends_on_an_input_is_refused() {
        let writable = Prot {
            write: true,
            exec: true,
        };
        let (mut lockstep, end) = run(&[0xb0, 0x01, 0xeb, 0xfc], writable, 0);
        assert!(!end.unwrap());
        lockstep.machine.symbolize_mem("k", CODE + 1, 1).unwrap();
        let failure = lockstep.run(0, 1).unwrap_err();
        assert!(matches!(failure.what, What::SymbolicCode), "{failure}");
    }

    /// A loop that copies a large input and compares every byte with 0. The
    /// copies become numbers, although not at once.
    #[test]
    fn many_decisions_about_a_large_input() {
        // l: mov al, [rsi]; mov [rdi], al; test al, al; jne l; inc rsi;
        // inc rdi; dec ecx; jnz l
        let code = [
            0x8a, 0x06, 0x88, 0x07, 0x84, 0xc0, 0x75, 0xf8, 0x48, 0xff, 0xc6, 0x48, 0xff, 0xc7,
            0xff, 0xc9, 0x75, 0xee,
        ];
        let (data, size) = (0x60_0000, 0x8000);
        let mut image = Image::new();
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.write(CODE, &code).unwrap();
        image.map_zero(data, 2 * size, Prot::DATA);
        let mut cpu = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        cpu.set(Reg::RSI, data);
        cpu.set(Reg::RDI, data + size);
        cpu.set(Reg::RCX, size);
        let mut lockstep = Lockstep::new(Arc::new(image), cpu).unwrap();
        lockstep.machine.symbolize_mem("m", data, size).unwrap();
        assert!(lockstep.run(CODE + code.len() as u64, u64::MAX).unwrap());
        let machine = &mut lockstep.machine;
        assert_eq!(machine.constraints().len(), size as usize);
        let unknown = machine.mem.symbolic_bytes();
        assert!(unknown.iter().all(|byte| byte.0 < data + size));
        machine.audit().unwrap();
    }

    /// The largest address is no translation that was made before.
    #[test]
    fn nothing_runs_at_the_end_of_the_address_space() {
        // jmp rax
        let mut image = Image::new();
        image.map_zero(CODE, 0x1000, Prot::CODE);
        image.write(CODE, &[0xff, 0xe0]).unwrap();
        let mut cpu = Cpu {
            pc: CODE,
            ..Cpu::default()
        };
        cpu.set(Reg::RAX, u64::MAX);
        let mut lockstep = Lockstep::new(Arc::new(image), cpu).unwrap();
        for step in [1, 1] {
            let failure = lockstep.run(0, 5).unwrap_err();
            assert!(matches!(failure.what, What::Lift(_)), "{failure}");
            assert_eq!((failure.step, failure.pc), (step, u64::MAX));
        }
    }

    /// Each part of the comparison finds a mistake that no other part shows.
    #[test]
    fn every_part_of_the_state_is_compared() {
        use crate::micro::Flag;
        use crate::word::FlagRule;
        // add [rsi], al
        let code = [0x00, 0x06];
        let run = |change: fn(&mut Uop)| {
            let mut image = Image::new();
            image.map_zero(CODE, 0x1000, Prot::CODE);
            image.map_zero(CODE + 0x1000, 0x1000, Prot::DATA);
            image.write(CODE, &code).unwrap();
            let mut cpu = Cpu {
                pc: CODE,
                ..Cpu::default()
            };
            // Both point to a 0, so that only the address tells them apart.
            cpu.set(Reg::RSI, CODE + 0x1800);
            cpu.set(Reg::RBX, CODE + 0x1801);
            cpu.set(Reg::RAX, 3);
            let mut lockstep = Lockstep::new(Arc::new(image), cpu).unwrap();
            let mut micro = lift::translate(CODE, &code).unwrap();
            micro.ops.iter_mut().for_each(change);
            micro.check().unwrap();
            lockstep.code.replace(micro);
            lockstep.run(CODE + 2, 1)
        };
        assert!(run(|_| {}).unwrap());
        let wrong_address = run(|op| match op {
            Uop::Get { reg, .. } if *reg == Reg::RSI => *reg = Reg::RBX,
            _ => {}
        });
        let what = wrong_address.unwrap_err().what;
        assert!(matches!(what, What::Accesses { .. }), "{what}");
        // The sum is 3, whose parity is even.
        let wrong_flag = run(|op| match op {
            Uop::SetFlag { flag, rule, .. } if *flag == Flag::Pf => *rule = FlagRule::Sign,
            _ => {}
        });
        let what = wrong_flag.unwrap_err().what;
        assert!(
            matches!(&what, What::State(d) if d.len() == 1 && d[0].place == "Pf"),
            "{what}"
        );
    }

    /// A difference in any byte is found, whether an access reported it or not.
    #[test]
    fn all_of_memory_is_compared() {
        for offset in [0, 1, 0x7ff, 0xffe, 0xfff] {
            let writable = Prot {
                write: true,
                exec: true,
            };
            let (mut lockstep, _) = run(&[0x90], writable, 0);
            lockstep.compare_memory().unwrap();
            let at = CODE + offset;
            let old = lockstep.machine.mem.load(at, 1).unwrap();
            lockstep.machine.mem.store(at, 1, old ^ 1).unwrap();
            let failure = lockstep.compare_memory().unwrap_err();
            assert!(
                matches!(failure.what, What::Memory { addr, .. } if addr == at),
                "{failure}"
            );
        }
    }

    /// The end counts if the last allowed instruction reaches it.
    #[test]
    fn a_run_can_end_with_its_last_instruction() {
        let (mut lockstep, end) = run(&[0x90, 0x90, 0x90], Prot::CODE, 0);
        assert!(!end.unwrap());
        assert!(!lockstep.run(CODE + 2, 1).unwrap());
        assert!(lockstep.run(CODE + 2, 1).unwrap());
        assert_eq!(lockstep.machine.step, 2);
    }

    #[test]
    fn what_cannot_be_translated_ends_the_run() {
        // nop; cmpxchg [rsi], cl
        let (_, end) = run(&[0x90, 0x0f, 0xb0, 0x0e], Prot::CODE, 5);
        let failure = end.unwrap_err();
        assert!(matches!(failure.what, What::Lift(_)), "{failure}");
        assert_eq!((failure.step, failure.pc), (1, CODE + 1));
        assert_eq!(failure.code[..3], [0x0f, 0xb0, 0x0e]);
    }

    /// Memory that the program had and its snapshot has not is something else
    /// than an address where nothing was: for a load, for one that begins in the
    /// page before, and for a jump.
    #[test]
    fn memory_that_a_snapshot_leaves_out_is_named() {
        const LEFT_OUT: u64 = 0x50_1000;
        const NOTHING: u64 = 0x60_0000;
        let load: &[u8] = &[0x48, 0x8b, 0x06];
        let jump: &[u8] = &[0xff, 0xe6];

        let run_with = |code: &[u8], address: u64| {
            let mut image = Image::new();
            image.map_zero(CODE, 0x1000, Prot::CODE);
            image.map_zero(LEFT_OUT - 0x1000, 0x2000, Prot::CODE);
            image.write(CODE, code).unwrap();
            image.leave_out(LEFT_OUT);

            let mut cpu = Cpu {
                pc: CODE,
                ..Cpu::default()
            };
            cpu.set(Reg::RSI, address);
            let mut lockstep = Lockstep::new(Arc::new(image), cpu).unwrap();

            lockstep.run(0, 2).unwrap_err()
        };

        for (code, address) in [(load, LEFT_OUT + 8), (load, LEFT_OUT - 4), (jump, LEFT_OUT)] {
            let failure = run_with(code, address);
            let is_in_page =
                |found: u64| (LEFT_OUT..LEFT_OUT + 0x1000).contains(&found) && found >= address;
            assert!(
                matches!(failure.what, What::Absent(found) if is_in_page(found)),
                "{address:#x}: {failure}"
            );
            assert!(failure.to_string().contains("--include 0x501000:0x1000"));
        }

        for code in [load, jump] {
            let failure = run_with(code, NOTHING);
            assert!(!matches!(failure.what, What::Absent(_)), "{failure}");
        }
    }

    /// Most mistakes planted in the translation of a protected program do not
    /// get past the comparison.
    ///
    /// About a quarter does, because a replay shows an instruction only the
    /// few values that occur in it: a flag that happens to keep its value, or
    /// one that is called undefined and is not. That is why every encoding is
    /// also tested on its own, in `lift::tests`.
    #[test]
    fn a_replay_finds_planted_mistakes() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/fibonacci.toml");
        let mut fixture = Fixture::load(&path).unwrap();
        fixture.set("n", 1).unwrap();
        let stop = fixture.manifest.stop;
        let mut first = Lockstep::of(&fixture).unwrap();
        assert!(first.run(stop, 1_000_000).unwrap());
        let code = first.code.translations();
        let work = |thread: u64| {
            let mut rng = Rng(thread);
            let (mut planted, mut missed) = (0, Vec::new());
            while planted < 40 {
                let micro = &code[rng.below(code.len() as u64) as usize];
                let Some((broken, what)) = break_it(micro, &mut rng) else {
                    continue;
                };
                planted += 1;
                let mut lockstep = Lockstep::of(&fixture).unwrap();
                lockstep.code.replace(broken);
                if lockstep.run(stop, 1_000_000).is_ok() {
                    missed.push(format!("{:02x?}: {what}", micro.code()));
                }
            }
            (planted, missed)
        };
        let results: Vec<_> = std::thread::scope(|s| {
            let threads: Vec<_> = (0..8).map(|n| s.spawn(move || work(n))).collect();
            threads.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let planted: usize = results.iter().map(|r| r.0).sum();
        let missed: Vec<_> = results.iter().flat_map(|r| &r.1).collect();
        println!("{planted} mistakes, {} not found", missed.len());
        for text in &missed {
            println!("{text}");
        }
        assert!(missed.len() * 3 < planted);
    }
}
