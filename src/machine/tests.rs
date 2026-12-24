//! What the machine keeps about variables. The numbers beside them are compared
//! with RAX elsewhere, and a term that is missing or a constraint that was not
//! recorded changes no number.

use super::*;
use crate::lockstep::Lockstep;
use crate::mem::Prot;
use crate::term::LeafKind;

const CODE: u64 = 0x40_0000;
const DATA: u64 = 0x60_0000;
const RDI: Reg = Reg::gpr(7);

/// Both sides before the first instruction of `code`. RSI points to data.
fn start(code: &[u8], regs: &[(Reg, u64)]) -> Lockstep {
    let mut image = Image::new();
    image.map_zero(CODE, 0x1000, Prot::CODE);
    image.map_zero(DATA, 0x1000, Prot::DATA);
    image.write(CODE, code).unwrap();
    let mut cpu = Cpu {
        pc: CODE,
        ..Cpu::default()
    };
    cpu.set(Reg::RSI, DATA + 0x100);
    for &(reg, value) in regs {
        cpu.set(reg, value);
    }
    Lockstep::new(Arc::new(image), cpu).unwrap()
}

/// Make the lower `size` bytes of a register an input.
fn symbolize(machine: &mut Machine, reg: Reg, size: u8) -> TermId {
    machine.symbolize_regs("x", &[reg], size).unwrap()
}

fn steps(lockstep: &mut Lockstep, n: u64) {
    if let Err(failure) = lockstep.run(0, n) {
        panic!("{failure}");
    }
}

/// Value of a term if the variables had other values.
fn elsewhere(machine: &Machine, term: TermId, values: &[u64]) -> u64 {
    machine.graph.eval(&[term], values).unwrap()[0]
}

/// The results hold only for the address that this run used.
#[test]
fn every_address_that_depends_on_an_input_is_a_constraint() {
    for (code, why) in [
        // mov eax, [rsi + rdi]; mov [rsi + rdi], eax; jmp rdi
        (&[0x8b, 0x04, 0x3e][..], Why::LoadAddress),
        (&[0x89, 0x04, 0x3e], Why::StoreAddress),
        (&[0xff, 0xe7], Why::Target),
    ] {
        let mut lockstep = start(&[&[0x90], code].concat(), &[(RDI, 0x10)]);
        symbolize(&mut lockstep.machine, RDI, 8);
        steps(&mut lockstep, 2);
        let machine = &lockstep.machine;
        let all = machine.constraints();
        assert_eq!(all.len(), 1, "{why:?}: {all:?}");
        let c = all[0];
        assert_eq!((c.why, c.step, c.pc), (why, 1, CODE + 1));
        assert_eq!(elsewhere(machine, c.term, &[0x10]), c.value);
        assert_ne!(elsewhere(machine, c.term, &[0x18]), c.value);
    }
}

#[test]
fn terms_go_through_memory() {
    // mov [rsi], rdi; mov rax, [rsi]; movzx ecx, word [rsi + 3]; mov byte [rsi], 1;
    // mov rdx, [rsi]
    let code = [
        0x48, 0x89, 0x3e, 0x48, 0x8b, 0x06, 0x0f, 0xb7, 0x4e, 3, 0xc6, 0x06, 1, 0x48, 0x8b, 0x16,
    ];
    let mut lockstep = start(&code, &[(RDI, 0x1122_3344_5566_7788)]);
    let input = symbolize(&mut lockstep.machine, RDI, 8);
    steps(&mut lockstep, 5);
    let machine = &lockstep.machine;
    assert_eq!(machine.reg_term(Reg::RAX), Some(input));
    let other = [0xa1a2_a3a4_a5a6_a7a8];
    let field = machine.reg_term(Reg::RCX).unwrap();
    assert_eq!(elsewhere(machine, field, &other), 0xa4a5);
    let mixed = machine.reg_term(Reg::RDX).unwrap();
    assert_eq!(elsewhere(machine, mixed, &other), 0xa1a2_a3a4_a5a6_a701);
}

#[test]
fn a_choice_that_is_known_keeps_the_term_it_chooses() {
    // cmp rcx, rcx; cmove rax, rdi; cmovne rdi, rcx
    let code = [
        0x48, 0x39, 0xc9, 0x48, 0x0f, 0x44, 0xc7, 0x48, 0x0f, 0x45, 0xf9,
    ];
    let mut lockstep = start(&code, &[(RDI, 5), (Reg::RAX, 9)]);
    let input = symbolize(&mut lockstep.machine, RDI, 8);
    steps(&mut lockstep, 3);
    let machine = &lockstep.machine;
    assert_eq!(machine.reg_term(Reg::RAX), Some(input));
    assert_eq!(machine.reg_term(RDI), Some(input));
}

#[test]
fn a_number_replaces_a_term() {
    // mov eax, 5; add ecx, 1
    let mut lockstep = start(&[0xb8, 5, 0, 0, 0, 0x83, 0xc1, 1], &[(Reg::RAX, 7)]);
    symbolize(&mut lockstep.machine, Reg::RAX, 8);
    let bit = lockstep.machine.input("z", 1, 0);
    lockstep.machine.set_flag_term(Flag::Zf, Some(bit));
    steps(&mut lockstep, 2);
    assert_eq!(lockstep.machine.reg_term(Reg::RAX), None);
    assert!(lockstep.machine.flag_is_number(Flag::Zf));
}

/// The variable of an undefined flag is made when something reads it, and
/// belongs to the instruction that left the flag undefined.
#[test]
fn an_undefined_flag_remembers_its_instruction() {
    // nop; bt eax, 1; nop; seto cl
    let code = [0x90, 0x0f, 0xba, 0xe0, 1, 0x90, 0x0f, 0x90, 0xc1];
    let mut lockstep = start(&code, &[]);
    steps(&mut lockstep, 4);
    let leaves = lockstep.machine.graph.leaves();
    assert_eq!(leaves.len(), 1);
    let place = Place::Flag(Flag::Of);
    assert_eq!(leaves[0].kind, LeafKind::Undefined { step: 1, place });
}

/// The part of a register above an input keeps the term it had.
#[test]
fn an_input_in_part_of_a_register_keeps_the_rest() {
    let mut lockstep = start(&[], &[(RDI, 0x1111_2222_3333_4444)]);
    let machine = &mut lockstep.machine;
    symbolize(machine, RDI, 8);
    symbolize(machine, RDI, 2);
    assert_eq!(machine.audit(), Ok(1));
    let term = machine.reg_term(RDI).unwrap();
    let other = [0xa1a2_a3a4_a5a6_a7a8, 0xb7b8];
    assert_eq!(elsewhere(machine, term, &other), 0xa1a2_a3a4_a5a6_b7b8);
}

/// Dropping terms renumbers what is left, in registers, in flags that were not
/// computed yet, in memory and among the values of the variables.
#[test]
fn compact_keeps_what_the_state_needs() {
    // adc eax, edx; mov [rsi], eax
    let code = [0x11, 0xd0, 0x89, 0x06];
    let mut lockstep = start(&code, &[(Reg::RAX, 0xffff_ffff)]);
    let machine = &mut lockstep.machine;
    // Unused variables and terms before and after those that stay.
    let unused = machine.fresh(64, 0x5555);
    machine.graph.un(crate::word::UnOp::Not, unused);
    let carry = machine.input("carry", 1, 0);
    machine.set_flag_term(Flag::Cf, Some(carry));
    machine.fresh(64, 0x6666);
    let mut wanted = machine.fresh(8, 0x77);
    steps(&mut lockstep, 2);
    let machine = &mut lockstep.machine;
    let before = machine.graph.len();
    machine.compact(&mut [&mut wanted]);
    assert!(machine.graph.len() < before);
    assert_eq!(machine.values(), [0, 0x77]);
    assert_eq!(elsewhere(machine, wanted, &[0, 0x77]), 0x77);
    // RAX, five flags and four bytes. OF is 0 with and without a carry.
    assert_eq!(machine.audit(), Ok(1 + 5 + 4));
    // With a carry, the sum is 0 and carries.
    let flags = [Flag::Cf, Flag::Zf, Flag::Sf, Flag::Pf, Flag::Af];
    let bits = flags.map(|f| {
        let term = machine.flag_term(f).unwrap();
        elsewhere(machine, term, &[1, 0])
    });
    assert_eq!(bits, [1, 1, 0, 1, 1]);
}

/// Each term is a constraint once, also if it has a new number since.
#[test]
fn compact_keeps_track_of_constraints() {
    // mov rax, [rdi]; mov rcx, [rdi]; mov rax, [rdx]
    let code = [0x48, 0x8b, 0x07, 0x48, 0x8b, 0x0f, 0x48, 0x8b, 0x02];
    let mut lockstep = start(&code, &[(RDI, DATA), (Reg::RDX, DATA + 8)]);
    lockstep.machine.fresh(64, 1);
    symbolize(&mut lockstep.machine, RDI, 8);
    steps(&mut lockstep, 1);
    lockstep.machine.compact(&mut []);
    steps(&mut lockstep, 1);
    assert_eq!(lockstep.machine.constraints().len(), 1);
    // This one gets the number that the first had before.
    symbolize(&mut lockstep.machine, Reg::RDX, 8);
    steps(&mut lockstep, 1);
    let all = lockstep.machine.constraints().iter();
    let values: Vec<u64> = all.map(|c| c.value).collect();
    assert_eq!(values, [DATA, DATA + 8]);
}

fn empty() -> Machine {
    Machine::new(Arc::new(Image::new()), Cpu::default())
}

/// Terms get other ids when unused ones are dropped, and so do the facts about
/// them.
#[test]
fn compact_keeps_what_the_conditions_say() {
    let mut m = empty();
    for unused in 0..10 {
        m.graph.constant(64, unused);
    }
    let mut x = m.input("x", 64, 7);
    let mut y = m.input("y", 64, 9);
    let mut less = m.graph.bin(BinOp::Ult, y, x);
    let mut sum = m.graph.bin(BinOp::Add, x, y);
    m.constrain(Why::Branch, less, 0);
    m.apply_news();
    for _ in 0..2 {
        assert_eq!(m.simplest(less, 0), None);
        for (t, value) in [(x, 7), (y, 9), (sum, 16)] {
            assert_eq!(m.simplest(t, value), Some(t));
        }
        assert_eq!(m.facts, FxHashMap::from_iter([(less, 0)]));
        let before = less;
        m.compact(&mut [&mut x, &mut y, &mut less, &mut sum]);
        assert!(less <= before);
    }
}

/// Whichever side the constant is on, a condition on `x + c`, `x - c` or
/// `x ^ c` says which value x has.
#[test]
fn a_condition_on_a_sum_is_one_on_its_operand() {
    let (x, c) = (0x1234, 0xff00);
    for op in [BinOp::Add, BinOp::Sub, BinOp::Xor] {
        for constant_first in [false, true] {
            let mut m = empty();
            let var = m.input("x", 64, x);
            let k = m.graph.constant(64, c);
            let (a, b) = if constant_first { (k, var) } else { (var, k) };
            let (p, q) = if constant_first { (c, x) } else { (x, c) };
            let t = m.graph.bin(op, a, b);
            m.constrain(Why::Target, t, word::bin(op, 64, p, q));
            let got: Vec<_> = m.constraints().iter().map(|c| (c.term, c.value)).collect();
            assert_eq!(got, [(var, x)], "{op:?} {constant_first}");
            m.audit().unwrap();
        }
    }
}

/// Conditions are joined if that gives one comparison, not otherwise.
#[test]
fn two_decisions_are_two_conditions() {
    let mut m = empty();
    let [a, b, c, d] = [1, 2, 3, 4].map(|n| m.input(format!("v{n}"), 64, n));
    let first = m.graph.bin(BinOp::Ult, a, b);
    let second = m.graph.bin(BinOp::Ult, c, d);
    let both = m.graph.bin(BinOp::And, first, second);
    m.constrain(Why::Branch, both, 1);
    let mut got: Vec<_> = m.constraints().iter().map(|c| (c.term, c.value)).collect();
    got.sort();
    assert_eq!(got, [(first, 1), (second, 1)]);
}

/// `and r8d, 1; test r8d, r8d; jp a; nop; a: test r8d, r8d; jz b; nop; b:`:
/// the parity and the zero flag hang on the same bit.
#[test]
fn two_questions_about_one_bit_are_one_condition() {
    let code = [
        0x41, 0x83, 0xe0, 1, 0x45, 0x85, 0xc0, 0x7a, 1, 0x90, 0x45, 0x85, 0xc0, 0x74, 1, 0x90,
    ];
    for value in [0, 1] {
        let mut lockstep = start(&code, &[(Reg::gpr(8), value)]);
        symbolize(&mut lockstep.machine, Reg::gpr(8), 8);
        assert!(lockstep.run(CODE + code.len() as u64, 10).unwrap());
        let all = lockstep.machine.constraints();
        assert_eq!(all.len(), 1, "{all:?}");
        assert_eq!((all[0].step, all[0].value), (2, value));
    }
}

/// `body` in a loop with a counter in ecx, then `after`.
fn repeated(rounds: u32, body: &[u8], after: &[u8]) -> Lockstep {
    // mov ecx, rounds; l: body; dec ecx; jnz l; after
    let mut code = vec![0xb9];
    code.extend(rounds.to_le_bytes());
    code.extend(body);
    code.extend([0xff, 0xc9, 0x75, (-(body.len() as i8 + 4)) as u8]);
    code.extend(after);
    let regs = [
        (Reg::RAX, 0x1111_2222_3333_4448),
        (Reg::RBX, 0x9999_aaaa_bbbb_cccc),
    ];
    let mut lockstep = start(&code, &regs);
    for (reg, _) in regs {
        symbolize(&mut lockstep.machine, reg, 8);
    }
    let end = CODE + code.len() as u64;
    assert!(lockstep.run(end, u64::MAX).unwrap());
    lockstep.machine.audit().unwrap();
    lockstep
}

/// `xor rax, 0x1234567; add rax, 0x7654321` again and again does not become
/// shorter, and `cmp rax, 5; je +1; nop` asks about all of it.
#[test]
fn a_question_about_a_long_chain() {
    let round = [
        0x48, 0x35, 0x67, 0x45, 0x23, 0x01, 0x48, 0x05, 0x21, 0x43, 0x65, 7,
    ];
    let lockstep = repeated(20_000, &round, &[0x48, 0x83, 0xf8, 5, 0x74, 1, 0x90]);
    let machine = &lockstep.machine;
    let all = machine.constraints();
    let [c] = all else { panic!("{all:?}") };
    assert_eq!(c.value, 0);
    // The question is whether the variable has the one value that leads to 5.
    let mut start = 5u64;
    for _ in 0..20_000 {
        start = start.wrapping_sub(0x765_4321) ^ 0x123_4567;
    }
    assert_eq!(elsewhere(machine, c.term, &[start, 0]), 1);
    assert_eq!(machine.graph.support([c.term]).len(), 1);
    let node = machine.graph.node(c.term);
    let Node::Bin {
        op: BinOp::Eq, a, ..
    } = node
    else {
        panic!("{node:?}");
    };
    assert!(matches!(machine.graph.node(a), Node::Leaf { .. }));
}

/// `mov rdx, rbx; rol rdx, 2; and rdx, rax; mov rbx, rdx; mov rax, rdx;
/// rol rax, 57`: each round cuts the word at other places, and the number of
/// fields must not double with them.
#[test]
fn rotations_do_not_multiply() {
    let round = [
        0x48, 0x89, 0xda, 0x48, 0xc1, 0xc2, 2, 0x48, 0x21, 0xc2, 0x48, 0x89, 0xd3, 0x48, 0x89,
        0xd0, 0x48, 0xc1, 0xc0, 57,
    ];
    let nodes = [50, 100, 200].map(|n| repeated(n, &round, &[]).machine.graph.len());
    assert!(nodes[2] < 400_000, "{nodes:?}");
    let [first, second] = [nodes[1] - nodes[0], nodes[2] - nodes[1]];
    assert!(second < 3 * first, "{nodes:?}");
}

/// The audit only helps if it fails for a wrong number in every place.
#[test]
fn the_audit_finds_wrong_numbers() {
    let machine = || {
        let mut lockstep = start(&[], &[(RDI, 5)]);
        symbolize(&mut lockstep.machine, RDI, 8);
        lockstep.machine.symbolize_mem("m", DATA, 4).unwrap();
        let bit = lockstep.machine.input("c", 1, 0);
        lockstep.machine.set_flag_term(Flag::Cf, Some(bit));
        lockstep.machine
    };
    assert_eq!(machine().audit(), Ok(1 + 1 + 4));
    let refused = |change: fn(&mut Machine), place: &str| {
        let mut machine = machine();
        change(&mut machine);
        let error = machine.audit().unwrap_err();
        assert!(error.starts_with(place), "{error}");
    };
    refused(|m| m.cpu.set(RDI, 6), "rdi is 0x6");
    refused(|m| m.cpu.set_flag(Flag::Cf, 1), "Cf is 0x1");
    refused(
        |m| {
            let term = m.reg_term(RDI).unwrap();
            m.constrain(Why::Branch, term, 6);
        },
        "Branch at step 0 is 0x6",
    );
    refused(
        |m| {
            let term = m.input("y", 16, 0x1234);
            m.mem.store_term(DATA + 8, 2, 0x1134, term).unwrap();
        },
        "byte 0x600009 is 0x11",
    );
}
