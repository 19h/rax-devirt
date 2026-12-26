//! Finds the parts of an engine that a reader names first: its primitives and
//! its dispatchers.
//!
//! The run is that of a [`Formula`](crate::formula::Formula): the inputs are
//! variables, loads from tables stay lookups and short branches are merged.
//!
//! A primitive is a leaf that computes through tables or merged branches. None
//! of its calls makes a call or adds a condition to the path, and in at least
//! one of them a value that depends on an input selects the entry of a table,
//! or whether a short block is executed that is merged. Whatever else it
//! computes from such values makes no difference. A leaf that only calculates
//! is not reported, and neither is one that only decides, because ordinary
//! functions do that. What was decided before a call is no condition of it.
//!
//! A dispatcher is a function with an indirect call that goes to many
//! different functions from the same place.
//!
//! On x86, calls are followed by their return addresses on the stack. A call
//! ends with the `ret` that goes where it came from and takes the address from
//! where the call put it, or from higher up if the function moved it. A call
//! whose address is off the stack when the next call is made does not come
//! back, like that of `call $+5; pop`. If it was taken off and stored to the
//! same place again before that, it is on the stack. So a function is not
//! followed if it keeps its return address elsewhere while it calls others, or
//! if it goes on with a stack at a higher address and makes calls there.
//!
//! AArch64 has the return address in a register, so a call is known by that
//! address and the stack pointer. It ends with the `ret` that goes where it
//! came from, and if several calls came from there, the one with the same stack
//! pointer ends. A call does not come back if the stack pointer is above its
//! own when the next call is made, or if it only goes to the next instruction,
//! as `bl .+4` does to get an address. A call that skips data to get an address
//! stays open until its caller returns.
//!
//! Nothing here knows the instructions or the addresses of a particular engine.

use crate::fixture::Fixture;
use crate::machine::{Machine, Policy};
use crate::micro::{Family, Flow, Micro, Transfer};
use crate::model::{ModelError, begin};
use crate::segment::SegmentError;
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// Instructions of the run.
    pub steps: u64,
    pub policy: Policy,
    /// Fewest calls of a primitive.
    pub calls: u64,
    /// Fewest functions that a dispatcher calls from one place.
    pub targets: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            steps: 100_000_000,
            policy: Policy {
                lookups: true,
                merge: 64,
            },
            calls: 2,
            targets: 8,
        }
    }
}

/// What the calls of one function did, all together. Of a call that never came
/// back, only `callers` and `conditions` know.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Function {
    /// Its first instruction.
    pub entry: u64,
    /// Calls that came back.
    pub calls: u64,
    /// Instructions of all calls, from the first of the function to the
    /// return, then those of the shortest and of the longest call.
    pub steps: u64,
    pub shortest: u64,
    pub longest: u64,
    /// Calls that called another function.
    pub callers: u64,
    /// Loads that stayed lookups, and branches that were merged.
    pub lookups: u64,
    pub merged: u64,
    /// Conditions of the path that came from its calls, or from the
    /// functions that they called. A call that never came back has those from
    /// before its return address was off the stack.
    pub conditions: u64,
}

impl Function {
    fn add(&mut self, call: &Function) {
        if self.calls == 0 {
            self.shortest = call.steps;
        }
        self.calls += 1;
        self.steps += call.steps;
        self.shortest = self.shortest.min(call.steps);
        self.longest = self.longest.max(call.steps);
        self.callers += call.callers;
        self.lookups += call.lookups;
        self.merged += call.merged;
        self.conditions += call.conditions;
    }

    /// Calls nothing, and computes through tables or merged branches.
    fn is_leaf_on_data(&self) -> bool {
        self.callers == 0 && self.lookups + self.merged > 0
    }
}

/// An indirect call to many functions from one place.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dispatcher {
    /// First instruction of the function that the call is in. If the run did
    /// not enter that function by a call, the first instruction of the run.
    pub function: u64,
    /// The call instruction.
    pub site: u64,
    pub calls: u64,
    pub targets: usize,
}

#[derive(Clone, Debug)]
pub struct Report {
    /// Instructions in the run.
    pub steps: u64,
    /// Every function that was called and came back, by first instruction.
    pub functions: Vec<Function>,
    pub primitives: Vec<Function>,
    /// What would be primitives if none of their calls had added a condition.
    pub but_for_conditions: Vec<Function>,
    pub dispatchers: Vec<Dispatcher>,
}

impl Report {
    /// Instructions that were executed in primitives.
    pub fn in_primitives(&self) -> u64 {
        self.primitives.iter().map(|p| p.steps).sum()
    }
}

/// A call that has not come back yet.
struct Frame {
    entry: u64,
    /// Where it returns to.
    back: u64,
    /// The stack pointer at the first instruction. On x86 that is where the
    /// call put the return address.
    slot: u64,
    /// Counts at the first instruction.
    step: u64,
    lookups: u64,
    merged: u64,
    calls: bool,
    /// Steps of the run when the return address went off the stack.
    gone: Option<u64>,
    /// It is not gone any more once the stack is back at its place. On x86
    /// that needs a store of the return address.
    again: bool,
}

struct Calls {
    family: Family,
    /// First instruction of the run.
    start: u64,
    /// None has a place above that of the call before, and on x86 each is
    /// below it.
    frames: Vec<Frame>,
    /// The lowest one that is still on the stack.
    lowest: u64,
    /// Some are off the stack.
    any_gone: bool,
    functions: FxHashMap<u64, Function>,
    /// By call instruction: the function it is in, how often it was executed
    /// and where it went.
    sites: FxHashMap<u64, (u64, u64, FxHashSet<u64>)>,
}

impl Calls {
    #[inline(always)]
    fn watch(&mut self, micro: &Micro, m: &Machine) {
        if micro.is_call {
            self.call(micro, m);
        } else if let Flow::Indirect {
            kind: Transfer::Return,
            ..
        } = micro.flow
        {
            self.back(m);
        } else if self.any_gone {
            self.put_back(m);
        }
        if self.stack_pointer(m) > self.lowest {
            self.passed(m);
        }
    }

    fn stack_pointer(&self, m: &Machine) -> u64 {
        m.cpu.reg(self.family.stack_pointer())
    }

    fn update(&mut self) {
        let last = self.frames.iter().rfind(|f| f.gone.is_none());
        self.lowest = last.map_or(u64::MAX, |f| f.slot);
        self.any_gone = self.frames.iter().any(|f| f.gone.is_some());
    }

    /// A return address is on the stack again if it was stored where it had
    /// been, as by `pop rax; push rax`. What is there without a store is only
    /// what was left behind.
    #[cold]
    fn put_back(&mut self, m: &Machine) {
        let stack = self.stack_pointer(m);
        let stores: &[_] = match self.family {
            Family::X86 => &m.accesses,
            Family::Aarch64 => &[],
        };
        for f in self.frames.iter_mut().filter(|f| f.gone.is_some()) {
            for a in stores.iter().filter(|a| a.write && a.addr == f.slot) {
                f.again = a.size == 8 && a.value == f.back;
            }
            if f.again && stack <= f.slot {
                (f.gone, f.again) = (None, false);
            }
        }
        self.update();
    }

    /// The stack pointer has gone above some of the return addresses.
    #[cold]
    fn passed(&mut self, m: &Machine) {
        let stack = self.stack_pointer(m);
        let is_in_register = self.family == Family::Aarch64;
        for f in self.frames.iter_mut().rev().take_while(|f| f.slot < stack) {
            if f.gone.is_none() {
                f.gone = Some(m.step);
                f.again = is_in_register;
            }
        }
        self.update();
    }

    fn function(&mut self, entry: u64) -> &mut Function {
        self.functions.entry(entry).or_insert(Function {
            entry,
            ..Function::default()
        })
    }

    /// Calls that do not come back. What they decided counts all the same.
    fn lose(&mut self, frames: Vec<Frame>, m: &Machine) {
        for f in frames {
            let function = self.function(f.entry);
            function.callers += f.calls as u64;
            function.conditions += conditions(m, f.step, f.gone.unwrap_or(m.step));
        }
    }

    #[cold]
    fn call(&mut self, micro: &Micro, m: &Machine) {
        let on_stack = self.frames.iter().rposition(|f| f.gone.is_none());
        let lost = self.frames.split_off(on_stack.map_or(0, |i| i + 1));
        self.lose(lost, m);
        let caller = self.frames.last_mut().map(|f| {
            f.calls = true;
            f.entry
        });
        if let Flow::Indirect { .. } = micro.flow {
            let site = self.sites.entry(micro.pc).or_insert_with(|| {
                let function = caller.unwrap_or(self.start);
                (function, 0, FxHashSet::default())
            });
            site.1 += 1;
            site.2.insert(m.cpu.pc);
        }
        let counts = m.counts();
        // On x86 the address of such a call is gone when it is popped.
        let only_gets_address = self.family == Family::Aarch64 && m.cpu.pc == micro.next_pc();
        self.frames.push(Frame {
            entry: m.cpu.pc,
            back: micro.next_pc(),
            slot: self.stack_pointer(m),
            step: m.step,
            lookups: counts.lookups,
            merged: counts.merged,
            calls: false,
            gone: only_gets_address.then_some(m.step),
            again: false,
        });
        self.update();
    }

    /// The call that ends with the return that was just executed.
    fn ended(&self, m: &Machine) -> Option<usize> {
        let from_here = |f: &Frame| f.back == m.cpu.pc;

        match self.family {
            Family::X86 => {
                // Of the calls from one place, it is the one whose address was
                // taken.
                let slot = m.accesses[0].addr;
                let first = self.frames.partition_point(|f| f.slot > slot);
                let at = self.frames[first..].iter().position(from_here)?;

                Some(first + at)
            }
            Family::Aarch64 => {
                let stack = self.stack_pointer(m);
                let has_stack = |f: &Frame| from_here(f) && f.slot == stack;
                let frames = self.frames.iter();

                // Code that saves registers for others leaves the stack lower.
                frames
                    .clone()
                    .rposition(has_stack)
                    .or_else(|| frames.clone().rposition(from_here))
            }
        }
    }

    /// A return to where a call came from ends that call, and those that it
    /// made and that are still open do not come back. A return to anywhere
    /// else is a jump.
    #[cold]
    fn back(&mut self, m: &Machine) {
        let Some(at) = self.ended(m) else {
            return;
        };
        let lost = self.frames.split_off(at + 1);
        self.lose(lost, m);
        let frame = self.frames.pop().unwrap();
        self.update();
        let counts = m.counts();
        let call = Function {
            entry: frame.entry,
            steps: m.step - frame.step,
            callers: frame.calls as u64,
            lookups: counts.lookups - frame.lookups,
            merged: counts.merged - frame.merged,
            conditions: conditions(m, frame.step, m.step),
            ..Function::default()
        };
        self.function(frame.entry).add(&call);
    }
}

/// Conditions of the path from the instructions with these numbers. They are in
/// that order.
fn conditions(m: &Machine, from: u64, to: u64) -> u64 {
    let before = |step| m.constraints().partition_point(|c| c.step < step);
    (before(to) - before(from)) as u64
}

/// Run a fixture and report its primitives and dispatchers.
pub fn detect(fixture: &Fixture, options: &Options) -> Result<Report, ModelError> {
    let mut lockstep = begin(fixture, &fixture.values())?;
    lockstep.machine.policy = options.policy;
    let mut calls = Calls {
        family: fixture.cpu.family,
        start: fixture.cpu.pc,
        frames: Vec::new(),
        lowest: u64::MAX,
        any_gone: false,
        functions: FxHashMap::default(),
        sites: FxHashMap::default(),
    };
    let stop = fixture.manifest.stop;
    let reached = lockstep.run_and_watch(stop, options.steps, |micro, m| calls.watch(micro, m))?;
    if !reached {
        return Err(SegmentError::NoEnd(options.steps).into());
    }
    let open = std::mem::take(&mut calls.frames);
    calls.lose(open, &lockstep.machine);
    let mut functions: Vec<Function> = calls.functions.into_values().collect();
    functions.retain(|f| f.calls > 0);
    functions.sort_by_key(|f| f.entry);
    let leaves = functions.iter().filter(|f| f.is_leaf_on_data());
    let (primitives, but_for_conditions) = leaves
        .filter(|f| f.calls >= options.calls)
        .partition(|f| f.conditions == 0);
    let mut dispatchers: Vec<Dispatcher> = calls
        .sites
        .into_iter()
        .filter(|(_, (_, _, targets))| targets.len() >= options.targets)
        .map(|(site, (function, calls, targets))| Dispatcher {
            function,
            site,
            calls,
            targets: targets.len(),
        })
        .collect();
    dispatchers.sort_by_key(|d| d.site);
    Ok(Report {
        steps: lockstep.machine.step,
        functions,
        primitives,
        but_for_conditions,
        dispatchers,
    })
}

#[cfg(test)]
mod aarch64_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::{CODE, DATA, program};

    /// Where the functions of the program below start.
    struct Entries {
        lookup: u64,
        bit: u64,
        decider: u64,
        outer: u64,
        dispatch: u64,
        site: u64,
        handlers: u64,
    }

    /// A small engine. The input is in rdi, and rsi points to data with a
    /// table of 256 bytes at 0x200 and the addresses of the handlers at 0x100.
    fn engine() -> (Vec<u8>, Entries) {
        let mut code = vec![0xe9, 0, 0, 0, 0];
        let call = |code: &mut Vec<u8>, to: usize| {
            let from = code.len() + 5;
            code.push(0xe8);
            code.extend((to as i32 - from as i32).to_le_bytes());
        };
        // movzx eax, dil; movzx eax, byte [rsi + rax + 0x200]
        let look = [0x40, 0x0f, 0xb6, 0xc7, 0x0f, 0xb6, 0x84, 0x06, 0, 2, 0, 0];
        let lookup = code.len();
        code.extend(look);
        code.push(0xc3);
        // xor eax, eax; test dil, 2; jz +2; inc eax; ret
        let bit = code.len();
        code.extend([0x31, 0xc0, 0x40, 0xf6, 0xc7, 2, 0x74, 2, 0xff, 0xc0, 0xc3]);
        // The lookup, then test dil, 1; jz +2; jmp +0; ret. A jump is no
        // instruction that a merged block may have.
        let decider = code.len();
        code.extend(look);
        code.extend([0x40, 0xf6, 0xc7, 1, 0x74, 2, 0xeb, 0, 0xc3]);
        let outer = code.len();
        call(&mut code, lookup);
        code.push(0xc3);
        // xor ecx, ecx; l: call [rsi + rcx*8 + 0x100]; inc ecx; cmp ecx, 8;
        // jne l; ret
        let dispatch = code.len();
        code.extend([0x31, 0xc9]);
        let site = code.len();
        code.extend([0xff, 0x94, 0xce, 0, 1, 0, 0, 0xff, 0xc1, 0x83, 0xf9, 8]);
        code.extend([0x75, (site as i32 - code.len() as i32 - 2) as u8, 0xc3]);
        let handlers = code.len();
        code.extend([0xc3; 8]);
        let main = code.len();
        code[1..5].copy_from_slice(&(main as i32 - 5).to_le_bytes());
        for to in [lookup, lookup, bit, bit, decider, decider, outer, dispatch] {
            call(&mut code, to);
        }
        code.push(0x90);
        let at = |offset: usize| CODE + offset as u64;
        let entries = Entries {
            lookup: at(lookup),
            bit: at(bit),
            decider: at(decider),
            outer: at(outer),
            dispatch: at(dispatch),
            site: at(site),
            handlers: at(handlers),
        };
        (code, entries)
    }

    /// The report for `code` with these handlers.
    fn report(code: &[u8], handlers: &[u64], options: &Options) -> Report {
        let mut fixture = program(code, 0x1234_5679);
        let addresses: Vec<u8> = handlers.iter().flat_map(|a| a.to_le_bytes()).collect();
        fixture.image.write(DATA + 0x100, &addresses).unwrap();
        detect(&fixture, options).unwrap()
    }

    fn entries(list: &[Function]) -> Vec<u64> {
        list.iter().map(|f| f.entry).collect()
    }

    #[test]
    fn a_small_engine() {
        let (code, e) = engine();
        let run = |handlers: &[u64], options: &Options| report(&code, handlers, options);
        let all: Vec<u64> = (0..8).map(|n| e.handlers + n).collect();
        let report = run(&all, &Options::default());
        assert_eq!(entries(&report.primitives), [e.lookup, e.bit]);
        let [lookup, bit] = [report.primitives[0], report.primitives[1]];
        assert_eq!((lookup.calls, lookup.lookups, lookup.merged), (3, 3, 0));
        assert_eq!((bit.calls, bit.lookups, bit.merged), (2, 0, 2));
        // Bit 1 of the input is 0, so the run skips the block.
        assert_eq!((lookup.shortest, lookup.longest, bit.steps), (3, 3, 2 * 4));
        assert_eq!(entries(&report.but_for_conditions), [e.decider]);
        // The second call asks the same about the same bit.
        assert_eq!(report.but_for_conditions[0].conditions, 1);
        let outer = report.functions.iter().find(|f| f.entry == e.outer);
        assert_eq!(outer.map(|f| (f.callers, f.lookups)), Some((1, 1)));
        let dispatcher = Dispatcher {
            function: e.dispatch,
            site: e.site,
            calls: 8,
            targets: 8,
        };
        assert_eq!(report.dispatchers, [dispatcher]);
        assert_eq!(report.functions.len(), 5 + 8);

        // The limits are where they are said to be.
        let fewer = Options {
            calls: 3,
            targets: 9,
            ..Options::default()
        };
        let report = run(&all, &fewer);
        assert_eq!(entries(&report.primitives), [e.lookup]);
        assert!(report.but_for_conditions.is_empty());
        assert!(report.dispatchers.is_empty());
        let mut seven = all.clone();
        seven[7] = seven[0];
        assert!(run(&seven, &Options::default()).dispatchers.is_empty());
        // Without lookups and merged branches, what the functions do with the
        // input is a condition.
        let none = Options {
            policy: Policy::default(),
            ..Options::default()
        };
        let report = run(&all, &none);
        assert!(report.primitives.is_empty() && report.but_for_conditions.is_empty());
    }

    /// A lookup, with something before and after it.
    fn with_lookup(before: &[u8], after: &[u8]) -> Vec<u8> {
        // movzx eax, dil; movzx eax, byte [rsi + rax + 0x200]
        let look = [0x40, 0x0f, 0xb6, 0xc7, 0x0f, 0xb6, 0x84, 0x06, 0, 2, 0, 0];
        [before, &look, after].concat()
    }

    /// The report for a program that calls `function` twice from one place,
    /// with ecx = 2 and 1, and executes `then` after each call. Also the entry
    /// of the function.
    fn call_twice(function: &[u8], then: &[u8]) -> (u64, Report) {
        // mov ecx, 2; l: call f; (then); dec ecx; jnz l; jmp end; f: ...; end:
        let mut code = vec![0xb9, 2, 0, 0, 0, 0xe8];
        code.extend((then.len() as i32 + 6).to_le_bytes());
        code.extend(then);
        code.extend([0xff, 0xc9, 0x75, (-9 - then.len() as i8) as u8]);
        code.extend([0xeb, function.len() as u8]);
        let entry = CODE + code.len() as u64;
        code.extend(function);
        code.push(0x90);
        (entry, report(&code, &[], &Options::default()))
    }

    /// A table or a merged branch makes a leaf worth reporting, and other
    /// arithmetic neither does so nor prevents it.
    #[test]
    fn a_leaf_needs_a_table_or_a_merged_branch() {
        // mov rax, rdi; rol rax, 13; xor rax, rdi; ret
        let calculates = [
            0x48, 0x89, 0xf8, 0x48, 0xc1, 0xc0, 13, 0x48, 0x31, 0xf8, 0xc3,
        ];
        // xor eax, eax; cmp dil, 7; jb +2; jmp +0; ret
        let decides = [0x31, 0xc0, 0x40, 0x80, 0xff, 7, 0x72, 2, 0xeb, 0, 0xc3];
        for (function, conditions) in [(calculates, 0), (decides, 1)] {
            let (entry, report) = call_twice(&function, &[]);
            assert!(report.primitives.is_empty(), "{report:?}");
            assert!(report.but_for_conditions.is_empty(), "{report:?}");
            let f = report.functions[0];
            assert_eq!((f.entry, f.calls, f.conditions), (entry, 2, conditions));
        }
        // imul eax, edi, 77; movzx eax, al; movzx eax, [rsi + rax + 0x200]; ret
        let both = [
            0x6b, 0xc7, 77, 0x0f, 0xb6, 0xc0, 0x0f, 0xb6, 0x84, 0x06, 0, 2, 0, 0, 0xc3,
        ];
        let (entry, report) = call_twice(&both, &[]);
        assert_eq!(entries(&report.primitives), [entry]);
    }

    /// A call that never comes back is a call all the same.
    #[test]
    fn a_function_that_asks_for_its_address_makes_a_call() {
        let (entry, report) = call_twice(&with_lookup(&[], &[0xc3]), &[]);
        assert_eq!(entries(&report.primitives), [entry]);
        // call +0; pop rdx
        let f = with_lookup(&[0xe8, 0, 0, 0, 0, 0x5a], &[0xc3]);
        let (entry, report) = call_twice(&f, &[]);
        assert!(report.primitives.is_empty(), "{report:?}");
        assert_eq!(report.functions.len(), 1);
        let f = report.functions[0];
        assert_eq!((f.entry, f.calls, f.callers), (entry, 2, 2));
    }

    /// What one call does counts, whatever the calls after it do.
    #[test]
    fn one_call_that_calls_is_enough() {
        // cmp ecx, 2; jne +5; call +12 (the ret); (the lookup); ret
        let f = with_lookup(&[0x83, 0xf9, 2, 0x75, 5, 0xe8, 12, 0, 0, 0], &[0xc3]);
        let (entry, report) = call_twice(&f, &[]);
        assert!(report.primitives.is_empty(), "{report:?}");
        let f = report.functions.iter().find(|f| f.entry == entry).unwrap();
        assert_eq!((f.calls, f.callers), (2, 1));
    }

    /// Only a return that takes the address of a call ends it.
    #[test]
    fn other_ways_back_are_no_returns() {
        // pop rdx; jmp rdx
        let (_, report) = call_twice(&with_lookup(&[], &[0x5a, 0xff, 0xe2]), &[]);
        assert!(report.functions.is_empty(), "{report:?}");
        // push [rsp]; ret, and then add rsp, 8
        let again = with_lookup(&[], &[0xff, 0x34, 0x24, 0xc3]);
        let (_, report) = call_twice(&again, &[0x48, 0x83, 0xc4, 8]);
        assert!(report.functions.is_empty(), "{report:?}");
    }

    /// A function may move its return address up, to drop what is above it.
    #[test]
    fn a_return_address_can_be_moved() {
        // pop rdx; add rsp, 8; push rdx; ret
        let f = with_lookup(&[], &[0x5a, 0x48, 0x83, 0xc4, 8, 0x52, 0xc3]);
        let (entry, report) = call_twice(&f, &[]);
        assert_eq!(entries(&report.primitives), [entry]);
        assert_eq!(report.functions[0].steps, 2 * 6);
    }

    /// A return belongs to the last call from there, not to an earlier one
    /// that never came back.
    #[test]
    fn a_return_ends_the_last_call_from_there() {
        // cmp ecx, 2; jne +3; pop rdx; jmp rdx
        let f = with_lookup(&[0x83, 0xf9, 2, 0x75, 3, 0x5a, 0xff, 0xe2], &[0xc3]);
        let (entry, report) = call_twice(&f, &[]);
        assert_eq!(report.functions.len(), 1);
        let f = report.functions[0];
        assert_eq!((f.entry, f.calls, f.steps), (entry, 1, 5));
    }

    /// Of two open calls from one place, the one ends whose return address is
    /// taken, though the other one is the later.
    #[test]
    fn a_return_ends_the_call_whose_address_it_takes() {
        // jmp main; dispatch: call [rsi + rcx*8 + 0x100]; ret;
        // outer: mov ecx, 1; call dispatch; o: movzx eax, dil;
        // movzx eax, [rsi + rax + 0x200]; ret; inner: add rsp, 16; jmp o;
        // main: twice xor ecx, ecx; call dispatch
        let code = [
            0xeb, 0x25, 0xff, 0x94, 0xce, 0, 1, 0, 0, 0xc3, 0xb9, 1, 0, 0, 0, 0xe8, 0xee, 0xff,
            0xff, 0xff, 0x40, 0x0f, 0xb6, 0xc7, 0x0f, 0xb6, 0x84, 0x06, 0, 2, 0, 0, 0xc3, 0x48,
            0x83, 0xc4, 0x10, 0xeb, 0xed, 0x31, 0xc9, 0xe8, 0xd4, 0xff, 0xff, 0xff, 0x31, 0xc9,
            0xe8, 0xcd, 0xff, 0xff, 0xff, 0x90,
        ];
        let handlers = [CODE + 0x0a, CODE + 0x21];
        let report = report(&code, &handlers, &Options::default());
        assert_eq!(entries(&report.functions), [CODE + 2, CODE + 0x0a]);
        assert!(report.primitives.is_empty(), "{:?}", report.primitives);
        let outer = report.functions[1];
        assert_eq!((outer.calls, outer.callers, outer.lookups), (2, 2, 2));
    }

    /// A function looks up in every call. In the third it also decides about
    /// the input, drops its return address and leaves. That is no condition
    /// less, wherever it goes: to the caller of its caller or not, and with or
    /// without another call after it. What is decided later is not its doing.
    #[test]
    fn what_is_decided_in_a_call_that_never_comes_back_counts() {
        for (through, another) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut code = vec![0xe9, 0, 0, 0, 0];
            let to = |code: &mut Vec<u8>, op: u8, to: usize| {
                let from = code.len() + 5;
                code.push(op);
                code.extend((to as i32 - from as i32).to_le_bytes());
            };
            // f: (the lookup); dec edx; jns r; test dil, 1; jz +2; jmp +0;
            // add rsp, 8; (ret or jmp next); r: ret
            let f = code.len();
            let decide = |bit: u8| [0x40, 0xf6, 0xc7, bit, 0x74, 2, 0xeb, 0];
            code.extend(with_lookup(&[], &[0xff, 0xca, 0x79, 17]));
            code.extend(decide(1));
            code.extend([0x48, 0x83, 0xc4, 8]);
            let leave = code.len();
            code.extend([0xc3; 6]);
            // outer: call f; ret
            let outer = code.len();
            to(&mut code, 0xe8, f);
            code.push(0xc3);
            // main: mov edx, 2; call f; call f; call (outer or f); next:
            // test dil, 4; jz +2; jmp +0; (call r)
            let main = code.len();
            code[1..5].copy_from_slice(&(main as i32 - 5).to_le_bytes());
            code.extend([0xba, 2, 0, 0, 0]);
            for function in [f, f, if through { outer } else { f }] {
                to(&mut code, 0xe8, function);
            }
            if !through {
                let next = code.len() - leave - 5;
                code[leave] = 0xe9;
                code[leave + 1..leave + 5].copy_from_slice(&(next as i32).to_le_bytes());
            }
            code.extend(decide(4));
            if another {
                to(&mut code, 0xe8, leave + 5);
            }
            code.push(0x90);
            let report = report(&code, &[], &Options::default());
            assert!(report.primitives.is_empty(), "{:?}", report.primitives);
            let f = CODE + f as u64;
            assert_eq!(entries(&report.but_for_conditions), [f]);
            let f = report.but_for_conditions[0];
            assert_eq!((f.calls, f.lookups, f.conditions), (2, 2, 1));
        }
    }

    /// A function that calls something and never comes back is not taken for a
    /// leaf because of its other calls.
    #[test]
    fn a_call_in_a_call_that_never_comes_back_counts() {
        // jmp main; f: (the lookup); dec edx; jns r; call r; add rsp, 8;
        // jmp end; r: ret; main: mov edx, 2; call f; call f; call f; end:
        let after = [
            0xff, 0xca, 0x79, 14, 0xe8, 9, 0, 0, 0, 0x48, 0x83, 0xc4, 8, 0xe9, 21, 0, 0, 0, 0xc3,
        ];
        let f = with_lookup(&[], &after);
        assert_eq!(f.len(), 31);
        let mut code = [&[0xe9, 31, 0, 0, 0][..], &f, &[0xba, 2, 0, 0, 0]].concat();
        for _ in 0..3 {
            code.push(0xe8);
            code.extend((1 - code.len() as i32).to_le_bytes());
        }
        code.push(0x90);
        let report = report(&code, &[], &Options::default());
        assert!(report.primitives.is_empty(), "{:?}", report.primitives);
        let f = report.functions[0];
        assert_eq!((f.entry, f.calls, f.callers), (CODE + 5, 2, 1));
    }

    /// The first instruction of a function belongs to it, and so does what it
    /// decides.
    #[test]
    fn a_function_can_decide_at_once() {
        // jmp main; f: jz +2; jmp +0; (the lookup); ret;
        // main: test edi, 1; call f; test edi, 2; call f
        let f = with_lookup(&[0x74, 2, 0xeb, 0], &[0xc3]);
        assert_eq!(f.len(), 17);
        let mut code = [&[0xeb, 17][..], &f].concat();
        for bit in [1, 2] {
            code.extend([0xf7, 0xc7, bit, 0, 0, 0, 0xe8]);
            code.extend((-2 - code.len() as i32).to_le_bytes());
        }
        code.push(0x90);
        let report = report(&code, &[], &Options::default());
        assert!(report.primitives.is_empty(), "{:?}", report.primitives);
        assert_eq!(entries(&report.but_for_conditions), [CODE + 2]);
        assert_eq!(report.but_for_conditions[0].conditions, 2);
    }

    /// The loop of an interpreter with eight handlers, with something before
    /// and after it.
    fn interpreter(before: &[u8], after: &[u8]) -> Vec<u8> {
        // xor ecx, ecx; l: call [rsi + rcx*8 + 0x100]; inc ecx; cmp ecx, 8;
        // jne l
        let all = [
            0x31, 0xc9, 0xff, 0x94, 0xce, 0, 1, 0, 0, 0xff, 0xc1, 0x83, 0xf9, 8, 0x75, 0xf2,
        ];
        [before, &all, after].concat()
    }

    /// The report for a program with eight handlers that calls `vm`, and the
    /// entry of `vm`.
    fn call_interpreter(vm: &[u8]) -> (u64, Report) {
        // jmp main; the handlers; vm: ...; ret; main: call vm
        let mut code = [&[0xeb, 9 + vm.len() as u8][..], &[0xc3; 8], vm, &[0xc3]].concat();
        code.push(0xe8);
        code.extend((-6 - vm.len() as i32).to_le_bytes());
        code.push(0x90);
        let handlers: Vec<u64> = (2..10).map(|n| CODE + n).collect();
        (CODE + 10, report(&code, &handlers, &Options::default()))
    }

    /// A return address that is taken off the stack and put back is that of
    /// the same call.
    #[test]
    fn a_return_address_can_be_put_back() {
        // pop r9; push r9
        let push = &[0x41, 0x59, 0x41, 0x51][..];
        // pop r9; mov [rsp - 8], r9; lea rsp, [rsp - 8]
        let store = &[
            0x41, 0x59, 0x4c, 0x89, 0x4c, 0x24, 0xf8, 0x48, 0x8d, 0x64, 0x24, 0xf8,
        ][..];
        for put in [push, store] {
            // (the lookup); cmp ecx, 2; jne r; ...; call r; r: ret
            let mut after = vec![0x83, 0xf9, 2, 0x75, put.len() as u8 + 5];
            after.extend(put);
            after.extend([0xe8, 0, 0, 0, 0, 0xc3]);
            let (entry, report) = call_twice(&with_lookup(&[], &after), &[]);
            assert!(report.primitives.is_empty(), "{report:?}");
            let f = report.functions.iter().find(|f| f.entry == entry).unwrap();
            assert_eq!((f.calls, f.callers), (2, 1));

            let (entry, report) = call_interpreter(&interpreter(put, &[]));
            assert_eq!(report.functions.len(), 9);
            assert_eq!(report.dispatchers.len(), 1);
            assert_eq!(report.dispatchers[0].function, entry);
        }
    }

    /// An address that was only left behind is not put back, even if the stack
    /// goes down past it.
    #[test]
    fn a_return_address_can_be_left_behind() {
        // mov [rsp - 8], rax; mov [rsp - 8], rcx
        let overwritten = &[0x48, 0x89, 0x44, 0x24, 0xf8, 0x48, 0x89, 0x4c, 0x24, 0xf8][..];
        for stored in [&[][..], overwritten] {
            // call +0; pop rax; ...; sub rsp, 16; (the loop); add rsp, 16
            let place = &[0xe8, 0, 0, 0, 0, 0x58][..];
            let before = [place, stored, &[0x48, 0x83, 0xec, 16]].concat();
            let vm = interpreter(&before, &[0x48, 0x83, 0xc4, 16]);
            let (entry, report) = call_interpreter(&vm);
            assert_eq!(report.dispatchers[0].function, entry);
        }
    }

    /// `call $+5; pop` in front of the loop of an interpreter is no function
    /// that the loop is in, even if the place of the return address is used
    /// again.
    #[test]
    fn a_dispatcher_that_asks_for_its_address() {
        for saved in [0, 2] {
            // call +0; pop rax; (push rbx); ...; (pop rbx)
            let before = [&[0xe8, 0, 0, 0, 0, 0x58][..], &vec![0x53; saved]].concat();
            let vm = interpreter(&before, &vec![0x5b; saved]);
            // The same in the function that the run starts in.
            let started = [&[0xeb, 8][..], &[0xc3; 8], &vm, &[0x90]].concat();
            let handlers: Vec<u64> = (2..10).map(|n| CODE + n).collect();
            let started = report(&started, &handlers, &Options::default());
            for (function, report) in [call_interpreter(&vm), (CODE, started)] {
                let [found] = &report.dispatchers[..] else {
                    panic!("{:?}", report.dispatchers)
                };
                assert_eq!((found.calls, found.targets), (8, 8));
                assert_eq!(found.function, function, "{saved} {found:#x?}");
            }
        }
    }
}
