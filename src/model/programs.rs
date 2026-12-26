//! Small programs, each with something that a recovery could get wrong.

use super::tests::{DATA, POPCOUNT, program, quick};
use super::*;
use crate::fixture::Place;
use crate::micro::Reg;
use crate::summary::summarize;

fn register(name: &str, reg: &str, size: u64) -> Place {
    Place {
        name: name.into(),
        reg: vec![reg.into()],
        mem: None,
        size,
        format: None,
        fields: Vec::new(),
    }
}

/// A program with a second input `y`, in the register `reg`.
fn program_of_two(code: &[u8], x: u64, reg: &str, y: u64) -> Fixture {
    let mut fixture = program(code, x);
    fixture.manifest.input.push(register("y", reg, 8));
    fixture.set("y", y).unwrap();
    fixture
}

fn state_of(m: &Model) -> Vec<&str> {
    m.state.iter().map(|v| v.name.as_str()).collect()
}

/// Compare the model with RAX for whole runs.
fn agree(m: &Model, fixture: &Fixture, inputs: &[&[u64]]) {
    for &values in inputs {
        let mut fixture = fixture.clone();
        fixture.set_values(values);
        let mut run = Lockstep::of(&fixture).unwrap();
        assert!(run.run(fixture.manifest.stop, 100_000).unwrap());
        let terms = fixture.results(&mut run.machine).unwrap();
        let outputs = run.machine.graph.eval(&terms, &[]).unwrap();
        let outcome = m.run(values, 10_000).unwrap();
        let got = (outcome.outputs, outcome.steps);
        assert_eq!(got, (outputs, run.machine.step), "{values:x?}");
    }
}

/// `cmp rdi, 100; jne n; mov byte [rsi], 7; mov edi, 2; n: xor eax, eax;
/// l: add rax, [rsi]; dec rdi; jnz l`: for 100 the registers at the head are
/// as in any other run, and only memory is not.
#[test]
fn memory_belongs_to_the_frame() {
    let code = [
        0x48, 0x83, 0xff, 0x64, 0x75, 0x08, 0xc6, 0x06, 0x07, 0xbf, 0x02, 0x00, 0x00, 0x00, 0x31,
        0xc0, 0x48, 0x03, 0x06, 0x48, 0xff, 0xcf, 0x75, 0xf8, 0x90,
    ];
    let m = recover(&program(&code, 5), &quick()).unwrap();
    for (x, result) in [(5, 0), (1, 0), (99, 0), (100, 14), (101, 0)] {
        assert_eq!(m.run(&[x], 200).unwrap().outputs, [result], "{x}");
    }
}

/// `l: adc rax, 0; dec rcx; js e; clc; jmp s; e: stc; s: dec rdi; jnz l`: only
/// the carry differs between the rounds before and after rcx becomes negative.
#[test]
fn flags_belong_to_the_frame() {
    let code = [
        0x48, 0x83, 0xd0, 0x00, 0x48, 0xff, 0xc9, 0x78, 0x03, 0xf8, 0xeb, 0x01, 0xf9, 0x48, 0xff,
        0xcf, 0x75, 0xee, 0x90,
    ];
    for sample in [100, 4, 0] {
        let fixture = program_of_two(&code, 9, "rcx", sample);
        let m = recover(&fixture, &quick()).unwrap();
        assert!(state_of(&m).contains(&"cf"));
        agree(&m, &fixture, &[&[1, 0], &[5, 3], &[9, 4]]);
        agree(&m, &fixture, &[&[20, 0], &[30, 30], &[30, 1 << 63]]);
    }
}

/// `l: add rax, rcx; dec rdi; jnz l`: no round changes rcx, but it is an input.
#[test]
fn an_input_that_no_round_changes() {
    let code = [0x48, 0x01, 0xc8, 0x48, 0xff, 0xcf, 0x75, 0xf8, 0x90];
    let fixture = program_of_two(&code, 9, "rcx", 100);
    let m = recover(&fixture, &quick()).unwrap();
    assert_eq!(state_of(&m), ["rax", "rcx", "rdi"]);
    agree(&m, &fixture, &[&[1, 7], &[9, 100], &[33, u64::MAX]]);
}

/// Rounds or starts that leave another number in a register that nothing uses.
#[test]
fn a_place_that_only_another_path_changes() {
    // xor eax, eax; l: test dil, 1; jz z; inc eax; jmp s; z: mov ecx, 1;
    // s: shr rdi, 1; jnz l
    let round = [
        0x31, 0xc0, 0x40, 0xf6, 0xc7, 0x01, 0x74, 0x04, 0xff, 0xc0, 0xeb, 0x05, 0xb9, 1, 0, 0, 0,
        0x48, 0xd1, 0xef, 0x75, 0xec, 0x90,
    ];
    // test dil, 1; jz s; mov ecx, 1; s: xor eax, eax; l: add rax, rdi;
    // dec rdi; jnz l
    let start = [
        0x40, 0xf6, 0xc7, 0x01, 0x74, 0x05, 0xb9, 1, 0, 0, 0, 0x31, 0xc0, 0x48, 0x01, 0xf8, 0x48,
        0xff, 0xcf, 0x75, 0xf8, 0x90,
    ];
    for (code, sample) in [
        (&round[..], 0xff),
        (&round, 0xf0),
        (&round, 0xaaaa),
        (&start, 9),
        (&start, 8),
    ] {
        let fixture = program(code, sample);
        let m = recover(&fixture, &quick()).unwrap();
        assert_eq!(state_of(&m), ["rax", "rdi"], "{sample:#x}");
        agree(&m, &fixture, &[&[1], &[2], &[9], &[0x70], &[0x1234]]);
    }
}

/// `l: test al, 1; jz e; mov ecx, 5; jmp s; e: mov rcx, rdi; s: inc eax;
/// cmp eax, 40; jb l`: with 5 in rdi the state in the middle of the two
/// rounds looks like the frame, in which rcx is 5.
#[test]
fn a_replay_goes_as_far_as_the_model() {
    let code = [
        0xa8, 0x01, 0x74, 0x07, 0xb9, 5, 0, 0, 0, 0xeb, 0x03, 0x48, 0x89, 0xf9, 0xff, 0xc0, 0x83,
        0xf8, 0x28, 0x72, 0xeb, 0x90,
    ];
    let mut fixture = program(&code, 9);
    fixture.manifest.output = vec![register("last", "rcx", 8), register("n", "rax", 4)];
    fixture.cpu.set(Reg::RCX, 5);
    let m = recover(&fixture, &quick()).unwrap();
    agree(&m, &fixture, &[&[5], &[9], &[6]]);
    for rdi in [5, 6] {
        for rax in [0, 1, 2, 38, 39] {
            let values: Vec<u64> = state_of(&m)
                .iter()
                .map(|&name| match name {
                    "rdi" => rdi,
                    "rax" => rax,
                    _ => 5,
                })
                .collect();
            let replayed = m.replay(Origin::Head, &values, |_| 0).unwrap();
            assert_eq!(replayed, m.follow(Origin::Head, &values), "{values:?}");
        }
    }
}

/// `xor eax, eax; xor ecx, ecx; xor edx, edx; l: test dil, 1; jz s;
/// add rax, rcx; add rcx, rdx; s: inc rdx; inc rcx; inc rax; shr rdi, 1; jz e;
/// xor ebx, ebx; jmp l; e:`: rdx matters only because a round in which the bit
/// is set adds it to rcx. The sample begins with others.
#[test]
fn a_place_that_matters_on_one_path_only() {
    let code = [
        0x31, 0xc0, 0x31, 0xc9, 0x31, 0xd2, 0x40, 0xf6, 0xc7, 0x01, 0x74, 0x06, 0x48, 0x01, 0xc8,
        0x48, 0x01, 0xd1, 0x48, 0xff, 0xc2, 0x48, 0xff, 0xc1, 0x48, 0xff, 0xc0, 0x48, 0xd1, 0xef,
        0x74, 0x04, 0x31, 0xdb, 0xeb, 0xe2, 0x90,
    ];
    let m = recover(&program(&code, 0x100), &quick()).unwrap();
    assert_eq!(state_of(&m), ["rax", "rcx", "rdx", "rdi"]);
    for x in [0u64, 1, 2, 7, 0x100, 0xaaaa, u64::MAX] {
        let (mut a, mut c) = (0, 0);
        for d in 0..(64 - x.leading_zeros() as u64).max(1) {
            if x >> d & 1 == 1 {
                a += c;
                c += d;
            }
            (a, c) = (a + 1, c + 1);
        }
        assert_eq!(m.run(&[x], 64).unwrap().outputs, [a], "{x:#x}");
    }
}

#[test]
fn no_answer_is_not_a_proof() {
    let mut options = quick();
    options.solver.work = 1;
    let error = recover(&program(&POPCOUNT, 0xff), &options).err();
    assert!(matches!(error, Some(ModelError::Unknown(_))), "{error:?}");
}

/// `test dil, 1; jz s; nop; s: xor eax, eax; l: add rax, rdx; dec rdi; jnz l`:
/// whether x is odd says nothing about y.
#[test]
fn what_does_not_matter_stays_as_in_the_sample() {
    let code = [
        0x40, 0xf6, 0xc7, 0x01, 0x74, 0x01, 0x90, 0x31, 0xc0, 0x48, 0x01, 0xd0, 0x48, 0xff, 0xcf,
        0x75, 0xf8, 0x90,
    ];
    let m = recover(&program_of_two(&code, 9, "rdx", 5), &quick()).unwrap();
    assert_eq!((m.from_start.len(), m.from_head.len()), (2, 2));
    for (x, y) in [(9, 5), (8, 5), (1, 0), (2, u64::MAX)] {
        let outcome = m.run(&[x, y], 10).unwrap();
        assert_eq!(outcome.outputs, [x.wrapping_mul(y)]);
    }
}

/// `mov ecx, 1; xor eax, eax; l: test dil, 0x40; jz s; dec rdi;
/// s: add rax, rdi; dec rdi; jz e; mov rcx, rdi; shr rcx, 3; xor edx, edx;
/// jmp l; e:` with x = 14 has 1 in rcx in the first rounds and 0 in the last.
#[test]
fn a_place_that_changes_late() {
    let code = [
        0xb9, 0x01, 0x00, 0x00, 0x00, 0x31, 0xc0, 0x40, 0xf6, 0xc7, 0x40, 0x74, 0x03, 0x48, 0xff,
        0xcf, 0x48, 0x01, 0xf8, 0x48, 0xff, 0xcf, 0x74, 0x0b, 0x48, 0x89, 0xf9, 0x48, 0xc1, 0xe9,
        0x03, 0x31, 0xd2, 0xeb, 0xe4, 0x90,
    ];
    let mut program = Program {
        fixture: program(&code, 14),
        head: None,
        path_steps: 1000,
        window: None,
    };
    let head = program.find_head(1000, false).unwrap().unwrap();

    assert!(head.vars.contains(&Loc::Reg(Reg::RCX)));
    program.head = Some(head);
    let m = recover(&program.fixture, &quick()).unwrap();
    for x in [1u64, 2, 14, 0x40, 0x41, 0x90, 200] {
        let (mut n, mut sum) = (x, 0);
        while n != 0 {
            n -= n >> 6 & 1;
            sum += n;
            n -= 1;
        }
        assert_eq!(m.run(&[x], 200).unwrap().outputs, [sum], "{x}");
    }
}

/// `l: xor ecx, 1; add rax, rcx; dec rdi; jnz l`: after an even number of
/// rounds rcx is what it was. It is part of the state all the same.
#[test]
fn a_place_that_changes_back() {
    let code = [
        0x83, 0xf1, 0x01, 0x48, 0x01, 0xc8, 0x48, 0xff, 0xcf, 0x75, 0xf5, 0x90,
    ];
    let mut m = recover(&program(&code, 6), &quick()).unwrap();
    assert_eq!(m.run(&[7], 10).unwrap().outputs, [4]);
    assert_eq!(m.from_head.len(), 2);
    let s = summarize(&mut m, &Limits::default()).unwrap();
    assert!(s.rounds.is_some());
}

/// No instruction gives such a term today, because the address of a load is
/// fixed by a condition.
#[test]
fn what_depends_on_a_table_is_not_a_result() {
    let mut lockstep = Lockstep::of(&program(&[0x90, 0x90], DATA)).unwrap();
    let machine = &mut lockstep.machine;
    let x = machine.symbolize_regs("x", &[Reg::gpr(7)], 8).unwrap();
    let entry = machine.graph.load(x, 8);
    machine.set_reg_term(Reg::RAX, Some(entry));
    let segment = Segment::run(lockstep, 1, |_| true).unwrap();
    let mut graph = Graph::new(Arc::new(NoRom));
    let leaf = graph.input("x", 64);
    let mut assumed = BTreeMap::new();
    let name = |i: usize| i.to_string();
    let terms = import(
        &mut graph,
        &segment,
        &[x, entry],
        &[leaf],
        &mut assumed,
        name,
    );
    assert!(matches!(&terms, Err(ModelError::Table(what)) if what == "1"));
}

/// `mov rdi, [rsi]; mov rdx, [rsi + 8]; l: add rax, rdx; dec rdi; jnz l`
#[test]
fn an_input_of_several_words() {
    let code = [
        0x48, 0x8b, 0x3e, 0x48, 0x8b, 0x56, 0x08, 0x48, 0x01, 0xd0, 0x48, 0xff, 0xcf, 0x75, 0xf8,
        0x90,
    ];
    let mut fixture = program(&code, 0);
    fixture.manifest.input = vec![Place {
        reg: Vec::new(),
        mem: Some(DATA),
        ..register("q", "", 16)
    }];
    let sample = [9u64, 5].map(u64::to_le_bytes).concat();
    fixture.set_bytes("q", &sample).unwrap();
    let m = recover(&fixture, &quick()).unwrap();
    let names: Vec<&str> = m.inputs.iter().map(|v| v.name.as_str()).collect();
    assert_eq!(names, ["q[0]", "q[8]"]);
    assert_eq!(m.run(&[7, 6], 10).unwrap().outputs, [42]);
}

/// A part of a register is one variable, also if it is no word of a usual size.
#[test]
fn odd_parts_of_registers() {
    // mov rax, rcx, where the input in rdi does not matter
    let mut fixture = program(&[0x48, 0x89, 0xc8, 0x90], 0);
    fixture.manifest.input = vec![register("x", "rdi", 5), register("y", "rcx", 1)];
    let m = recover(&fixture, &quick()).unwrap();
    agree(&m, &fixture, &[&[0x05_0403_0201, 0x77], &[0, 0xff]]);
    // mov rax, rdi
    for size in 1..=8 {
        let mut fixture = program(&[0x48, 0x89, 0xf8, 0x90], u64::MAX);
        fixture.manifest.input = vec![register("x", "rdi", size)];
        for bytes in [size, 8] {
            fixture.manifest.output = vec![register("result", "rax", bytes)];
            let m = recover(&fixture, &quick()).unwrap();
            assert_eq!((m.inputs.len(), m.outputs.len()), (1, 1));
            let x = 0x1122_3344_5566_7788 & crate::word::mask(8 * size as u8);
            agree(&m, &fixture, &[&[x], &[0]]);
        }
    }
}

/// `lea rax, [rdi + 1]`, then for each of ten bits `test edi, bit; jnz +0`.
#[test]
fn a_jump_to_the_next_instruction_makes_no_path() {
    let mut code = vec![0x48, 0x8d, 0x47, 0x01];
    for i in 0..10 {
        code.extend([0xf7, 0xc7, 1 << (i % 8), (1 << i >> 8) as u8, 0, 0, 0x75, 0]);
    }
    code.push(0x90);
    let m = recover(&program(&code, 5), &quick()).unwrap();
    assert_eq!(m.from_start.len(), 1);
    assert_eq!(m.from_start[0].conditions.len(), 0);
}

/// A replay sets the places that are said not to matter. If one of them does
/// matter, the result shows it.
#[test]
fn a_replay_sets_what_does_not_matter() {
    // l: add [rsi + 8], rdi; dec rdi; jnz l; mov rax, [rsi + 8]
    let code = [
        0x48, 0x01, 0x7e, 0x08, 0x48, 0xff, 0xcf, 0x75, 0xf7, 0x48, 0x8b, 0x46, 0x08, 0x90,
    ];
    let mut m = recover(&program(&code, 9), &quick()).unwrap();
    let outcome = m.run(&[4], 10).unwrap();
    assert_eq!((outcome.outputs, outcome.steps), (vec![10], 13));
    // Claim that the word in memory does not matter.
    let sum = Loc::Word(DATA + 8);
    let at = m.all_places.iter().position(|&l| l == sum).unwrap();
    let k = m.relevant.iter().position(|&i| i == at).unwrap();
    assert_eq!(k, m.relevant.len() - 1);
    m.relevant.pop();
    m.state.pop();
    for start in [0, 77] {
        let rest = |l| if l == sum { start } else { 0 };
        let reached = m.replay(Origin::Head, &[1], rest).unwrap();
        assert_eq!((reached.to, reached.values), (To::Stop, vec![start + 1]));
    }
}

/// A loop that begins with the first instruction is reached in no steps.
#[test]
fn a_program_that_starts_at_the_head() {
    // l: sub rdi, 2; jnz l
    let code = [0x48, 0x83, 0xef, 0x02, 0x75, 0xfa, 0x90];
    let m = recover(&program(&code, 8), &quick()).unwrap();
    assert_eq!((m.from_start.len(), m.from_start[0].steps), (1, 0));
    let outcome = m.run(&[8], 100).unwrap();
    assert_eq!((outcome.rounds, outcome.steps), (4, 8));
    assert_eq!(m.replay(Origin::Start, &[8], |_| 0).unwrap().steps, 0);
}

/// `l: dec rdi; cmp rdi, rsi; jae l` never ends for y = 0, although the
/// distance `x - y + 1` is less by one after each round.
#[test]
fn a_distance_that_wraps_is_not_a_number_of_rounds() {
    let code = [0x48, 0xff, 0xcf, 0x48, 0x39, 0xf7, 0x73, 0xf8, 0x90];
    let mut m = recover(&program_of_two(&code, 9, "rsi", 3), &quick()).unwrap();
    assert_eq!(m.run(&[9, 0], 1000), None);
    let s = summarize(&mut m, &Limits::default()).unwrap();
    assert_eq!(s.rounds, None);
}

/// `l: dec rdi; cmp rdi, 5; jae l`
#[test]
fn a_loop_that_ends_below_a_limit() {
    let code = [0x48, 0xff, 0xcf, 0x48, 0x83, 0xff, 0x05, 0x73, 0xf7, 0x90];
    let mut m = recover(&program(&code, 9), &quick()).unwrap();
    let s = summarize(&mut m, &Limits::default()).unwrap();
    let rounds = s.rounds.expect("the number of rounds was proved");
    let left = |x| {
        let all = m.assignment(Origin::Head, &[x]);
        m.graph.eval(&[rounds], &all).unwrap()[0]
    };
    assert_eq!([9, 6, 5, 0].map(left), [4, 1, 0, 0u64.wrapping_sub(5)]);
}

/// `l: add rax, rdi; imul rdi, rdi; dec rcx; jnz l`: rax is linear in rdi, and
/// rdi is not linear.
#[test]
fn what_depends_on_a_product_is_not_linear() {
    let code = [
        0x48, 0x01, 0xf8, 0x48, 0x0f, 0xaf, 0xff, 0x48, 0xff, 0xc9, 0x75, 0xf4, 0x90,
    ];
    let mut m = recover(&program_of_two(&code, 3, "rcx", 5), &quick()).unwrap();
    assert_eq!(state_of(&m), ["rax", "rcx", "rdi"]);
    let s = summarize(&mut m, &Limits::default()).unwrap();
    assert_eq!(s.linear, [1]);
    assert_eq!(s.round.matrix, [[1]]);
    assert_eq!(s.round.constant, [u64::MAX]);
}

/// `l: add rax, rcx; add rcx, rdx; add rdx, rbx; imul rbx, rbx; add r8, 3;
/// dec rdi; jnz l`: what is not linear spreads from one place to the next.
#[test]
fn what_depends_on_something_not_linear_is_not_either() {
    let code = [
        0x48, 0x01, 0xc8, 0x48, 0x01, 0xd1, 0x48, 0x01, 0xda, 0x48, 0x0f, 0xaf, 0xdb, 0x49, 0x83,
        0xc0, 0x03, 0x48, 0xff, 0xcf, 0x75, 0xea, 0x90,
    ];
    let mut fixture = program_of_two(&code, 9, "rbx", 3);
    fixture.manifest.output.push(register("count", "r8", 8));
    let mut m = recover(&fixture, &quick()).unwrap();
    let s = summarize(&mut m, &Limits::default()).unwrap();
    let names: Vec<&str> = s.linear.iter().map(|&k| state_of(&m)[k]).collect();
    assert_eq!(names, ["rdi", "r8"]);
}

/// `l: adc rax, rdx; dec rdi; jnz l`: the carry goes into the sum, and is not
/// a word.
#[test]
fn what_depends_on_a_flag_is_not_linear() {
    let code = [0x48, 0x11, 0xd0, 0x48, 0xff, 0xcf, 0x75, 0xf8, 0x90];
    let mut m = recover(&program_of_two(&code, 5, "rdx", 3), &quick()).unwrap();
    assert_eq!(state_of(&m), ["rax", "rdx", "rdi", "cf"]);
    let s = summarize(&mut m, &Limits::default()).unwrap();
    assert_eq!(s.linear, [1, 2]);
}

/// Asking again what a branch has decided gives a number.
#[test]
fn what_a_branch_has_decided_is_a_number() {
    // cmp rdi, 5; jb s; nop; s: cmp rdi, 5; setb al
    let again = [
        0x48, 0x83, 0xff, 0x05, 0x72, 0x01, 0x90, 0x48, 0x83, 0xff, 0x05, 0x0f, 0x92, 0xc0, 0x90,
    ];
    // cmp rdi, rsi; pushfq; pop rax; and eax, 0x41; jz e; nop;
    // e: cmp rsi, rdi; setb al; movzx eax, al
    let two_flags = [
        0x48, 0x39, 0xf7, 0x9c, 0x58, 0x25, 0x41, 0, 0, 0, 0x74, 0x01, 0x90, 0x48, 0x39, 0xfe,
        0x0f, 0x92, 0xc0, 0x0f, 0xb6, 0xc0, 0x90,
    ];
    for (code, x, wanted) in [(&again[..], 9, 0), (&two_flags, DATA + 1, 1)] {
        let m = recover(&program(code, x), &quick()).unwrap();
        // The path of the sample comes first.
        let result = m.from_start[0].values[0];
        assert_eq!(m.graph.as_const(result), Some(wanted));
    }
}
