//! What a [`Formula`] must report when it is wrong, and what may count as
//! proved.

use super::*;
use crate::exec::ExecError;
use crate::fixture::{Field, Place};
use crate::lift::LiftError;
use crate::lockstep::What;
use crate::machine::Stop;
use crate::mem::Prot;
use crate::micro::Fault;
use crate::model::tests::{CODE, DATA, program};

fn options(merge: usize) -> Options {
    Options {
        steps: 1000,
        policy: Policy {
            lookups: true,
            merge,
        },
        threads: 2,
    }
}

/// An input that takes the other way violates the assumption, and there the
/// output is wrong. A wrong term is noticed where every assumption holds.
#[test]
fn a_check_reports_what_is_wrong_and_what_is_violated() {
    // mov rax, rdi; cmp rdi, 100; jb +5; mov eax, 7
    let code = [
        0x48, 0x89, 0xf8, 0x48, 0x83, 0xff, 100, 0x72, 5, 0xb8, 7, 0, 0, 0, 0x90,
    ];
    let fixture = program(&code, 5);
    let cases = [5, 99, 100, u64::MAX].map(|x| vec![x]);
    let mut formula = Formula::of(&fixture, &options(0)).unwrap();
    assert_eq!(formula.assumptions.len(), 1);
    let checks = formula.check(&fixture, &cases, 2).unwrap();
    for (check, outside) in checks.iter().zip([false, false, true, true]) {
        let which = if outside { vec![0] } else { vec![] };
        assert_eq!((&check.wrong, &check.violated), (&which, &which));
        let x = check.inputs[0];
        assert_eq!(check.outputs, [if outside { 7 } else { x }]);
        assert_eq!((&check.failed, check.contradicts()), (&None, false));
        assert_eq!(formula.eval(&[x]), (vec![x], which));
    }

    formula.terms[0] = formula.graph.constant(64, 5);
    let checks = formula.check(&fixture, &cases, 2).unwrap();
    let wrong = |c: &Check| (c.wrong.len(), c.violated.len(), c.contradicts());
    let wrong: Vec<_> = checks.iter().map(wrong).collect();
    // The last two say nothing against the formula.
    let expected = [(0, 0, false), (1, 0, true), (1, 1, false), (1, 1, false)];
    assert_eq!(wrong, expected);

    // Merged, it is right for all of them and assumes nothing.
    let formula = Formula::of(&fixture, &options(4)).unwrap();
    assert!(formula.assumptions.is_empty());
    for check in formula.check(&fixture, &cases, 2).unwrap() {
        assert!(check.wrong.is_empty() && check.violated.is_empty());
    }
}

/// An input that makes the program fault, never end, or do what cannot be
/// translated has a result like any other, and does not hide those of the
/// others.
#[test]
fn a_run_that_fails_is_a_result() {
    // mov eax, 100; xor edx, edx; div edi; l: cmp edi, 3; je l;
    // cmp edi, 4; jne +2; fld1
    let code = [
        0xb8, 100, 0, 0, 0, 0x31, 0xd2, 0xf7, 0xf7, 0x83, 0xff, 3, 0x74, 0xfb, 0x83, 0xff, 4, 0x75,
        2, 0xd9, 0xe8, 0x90,
    ];
    let fixture = program(&code, 10);
    let mut formula = Formula::of(&fixture, &options(0)).unwrap();
    let cases = [11, 0, 3, 4, 12].map(|x| vec![x]);
    let checks = formula.check(&fixture, &cases, 2).unwrap();
    let violated: Vec<_> = checks.iter().map(|c| &c.violated[..]).collect();
    assert_eq!(violated, [&[][..], &[0], &[1], &[2], &[]]);
    let whys = [
        None,
        Some("RAX stopped"),
        Some("no end after 100000 instructions"),
        Some("not"),
        None,
    ];
    for (check, why) in checks.iter().zip(whys) {
        let failed = check.failed.as_deref();
        assert_eq!(failed.is_some(), why.is_some(), "{check:?}");
        let is_why = failed.unwrap_or("").contains(why.unwrap_or(""));
        assert!(is_why, "{check:?}");
        assert_eq!(check.outputs.is_empty(), why.is_some());
        assert!(check.wrong.is_empty() && !check.contradicts());
    }

    // Without the assumption, the same end is a contradiction.
    let all = formula.assumptions.clone();
    for n in 1..=3 {
        formula.assumptions = all.clone();
        formula.assumptions.remove(n - 1);
        let again = &formula.check(&fixture, &cases[n..=n], 1).unwrap()[0];
        assert_eq!(again.failed, checks[n].failed);
        assert!(again.contradicts(), "{again:?}");
    }
}

/// If RAX and the translation do not agree, nothing can be said about any
/// input.
#[test]
fn a_difference_from_rax_is_no_result() {
    let about = |what: What| what.is_about_the_program();
    let stop = |fault| What::Stop(Stop::Fault(fault));
    assert!(!about(stop(Fault::DivideError)) && !about(stop(Fault::Misaligned)));
    assert!(!about(What::State(Vec::new())));
    let (rax, ours) = (Vec::new(), Vec::new());
    assert!(!about(What::Accesses { rax, ours }));
    let (addr, rax, ours) = (0, 1, 2);
    assert!(!about(What::Memory { addr, rax, ours }));
    assert!(!about(What::Exec(ExecError::Memory(String::new()))));
    assert!(about(What::Lift(LiftError::NoCode)));
}

/// RAX goes on after a jump to an impossible address and after a POPF that
/// sets TF or AC, and the translation does not. That is what the program does
/// with this input, and no difference between the two.
#[test]
fn a_run_that_only_rax_goes_on_with_is_a_result() {
    let codes: [&[u8]; 3] = [
        // cmp rdi, 100; jb +2; jmp rdi; nop
        &[0x48, 0x83, 0xff, 100, 0x72, 2, 0xff, 0xe7, 0x90, 0x90],
        // cmp rdi, 100; jb +2; push rdi; ret; nop
        &[0x48, 0x83, 0xff, 100, 0x72, 2, 0x57, 0xc3, 0x90, 0x90],
        // push rdi; popf; nop
        &[0x57, 0x9d, 0x90, 0x90],
    ];
    let away = [1 << 63, 1 << 63 | 5];
    for (code, bad) in codes.into_iter().zip([away, away, [1 << 8, 1 << 18]]) {
        let fixture = program(code, 5);
        let formula = Formula::of(&fixture, &options(0)).unwrap();
        let cases = [4, bad[0], bad[1]].map(|x| vec![x]);
        let checks = formula.check(&fixture, &cases, 1).unwrap();
        assert_eq!(checks[0].failed, None);
        for check in &checks[1..] {
            assert!(check.failed.is_some(), "{check:?}");
            assert!(!check.violated.is_empty() && !check.contradicts());
        }
    }
}

/// If the instruction that fails is the first to look at something undefined,
/// that is named.
#[test]
fn a_failure_because_of_something_undefined_is_named() {
    // xor ecx, ecx; bsf ecx, edi; mov eax, 100; xor edx, edx; div ecx
    let divided = [
        0x31, 0xc9, 0x0f, 0xbc, 0xcf, 0xb8, 100, 0, 0, 0, 0x31, 0xd2, 0xf7, 0xf1, 0x90,
    ];
    let fixture = program(&divided, 256);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    let check = &formula.check(&fixture, &[vec![0]], 1).unwrap()[0];
    assert!(check.failed.is_some() && check.contradicts(), "{check:?}");
    let [other] = &check.others[..] else {
        panic!("{check:?}")
    };
    assert!(other.contains("undefined") && other.contains("rcx"));

    // bsf ecx, edi; adc eax, [rdi]
    let fixture = program(&[0x0f, 0xbc, 0xcf, 0x13, 0x07, 0x90], DATA);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    let check = &formula.check(&fixture, &[vec![0x10]], 1).unwrap()[0];
    assert!(check.failed.is_some() && check.violated == [0], "{check:?}");
    let [other] = &check.others[..] else {
        panic!("{check:?}")
    };
    assert!(
        other.contains("undefined") && other.contains("Cf"),
        "{other}"
    );

    // cmp edi, 0; jne +14; xor ecx, ecx; bsf ecx, edi; add cl, 0x90;
    // mov [rip], cl (the next instruction); nop
    let written = [
        0x83, 0xff, 0, 0x75, 14, 0x31, 0xc9, 0x0f, 0xbc, 0xcf, 0x80, 0xc1, 0x90, 0x88, 0x0d, 0, 0,
        0, 0, 0x90, 0x90,
    ];
    let mut fixture = program(&written, 1);
    let writable = Prot {
        write: true,
        exec: true,
    };
    fixture.image.map_zero(CODE, 1, writable);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    let checks = formula.check(&fixture, &[vec![1], vec![0]], 1).unwrap();
    assert_eq!((&checks[0].failed, checks[0].others.len()), (&None, 0));
    let check = &checks[1];
    assert!(check.failed.is_some() && check.violated == [0], "{check:?}");
    assert_eq!(check.others.len(), 1, "{:?}", check.others);
}

/// A loop that depends on something undefined gets a new condition in every
/// round. It must not go on until all instructions are used up.
#[test]
fn an_endless_loop_about_something_undefined_is_given_up() {
    // test edi, edi; jnz end; xor ecx, ecx; bsf ecx, edi; l: add ecx, 3; jne l
    let code = [
        0x85, 0xff, 0x75, 10, 0x31, 0xc9, 0x0f, 0xbc, 0xcf, 0x83, 0xc1, 3, 0x75, 0xfb, 0x90,
    ];
    let fixture = program(&code, 1);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    let check = &formula.check(&fixture, &[vec![0]], 1).unwrap()[0];
    let why = check.failed.as_deref().unwrap();
    assert!(why.contains("conditions"), "{why}");
    assert!(check.steps <= 40_000, "{}", check.steps);
    assert_eq!((&check.violated[..], check.others.len()), (&[0][..], 1));
}

/// An input that fulfills all assumptions has time enough, even if it executes
/// every block that the run of the formula has skipped.
#[test]
fn a_run_within_the_assumptions_is_never_given_up() {
    // mov ecx, 2000; l: test dil, 1; jz +64; (64 nops); dec ecx; jnz l
    let mut code = vec![0xb9, 0xd0, 7, 0, 0, 0x40, 0xf6, 0xc7, 1, 0x74, 64];
    code.extend([0x90; 64]);
    code.extend([0xff, 0xc9, 0x75, -74i8 as u8, 0x90]);
    let fixture = program(&code, 2);
    for merge in [64, usize::MAX] {
        let enough = Options {
            steps: 10_000,
            ..options(merge)
        };
        let formula = Formula::of(&fixture, &enough).unwrap();
        assert_eq!(formula.counts.merged, 2000);
        assert!(formula.assumptions.is_empty());
        let check = &formula.check(&fixture, &[vec![1]], 1).unwrap()[0];
        assert_eq!((&check.failed, check.contradicts()), (&None, false));
        let steps = (formula.steps, check.steps);
        assert_eq!(steps, (1 + 2000 * 4, 1 + 2000 * 68));
    }
}

/// The same if the loop decides about something undefined in every round,
/// which the run of the formula has merged.
#[test]
fn many_conditions_are_no_reason_to_give_up_early() {
    // xor eax, eax; bsf eax, edi; mov ecx, 12000; l: lea edx, [rax + rcx];
    // test edx, edx; jz +1; nop; dec ecx; jnz l
    let code = [
        0x31, 0xc0, 0x0f, 0xbc, 0xc7, 0xb9, 0xe0, 0x2e, 0, 0, 0x8d, 0x14, 0x08, 0x85, 0xd2, 0x74,
        1, 0x90, 0xff, 0xc9, 0x75, 0xf4, 0x90,
    ];
    let fixture = program(&code, 0);
    let enough = Options {
        steps: 100_000,
        ..options(4)
    };
    let formula = Formula::of(&fixture, &enough).unwrap();
    assert_eq!(formula.counts.merged, 12_000);
    let check = &formula.check(&fixture, &[vec![0]], 1).unwrap()[0];
    assert_eq!((&check.failed, check.contradicts()), (&None, false));
}

/// No answer is no proof, a counterexample is none either, and what was proved
/// once stays proved.
#[test]
fn only_what_holds_for_every_input_is_proved() {
    // mov rax, rdi; imul rax, rdi; test al, 2; jnz +1; nop; cmp rdi, 100;
    // jb +1; nop
    let code = [
        0x48, 0x89, 0xf8, 0x48, 0x0f, 0xaf, 0xc7, 0xa8, 2, 0x75, 1, 0x90, 0x48, 0x83, 0xff, 100,
        0x72, 1, 0x90, 0x90,
    ];
    let mut formula = Formula::of(&program(&code, 5), &options(0)).unwrap();
    // The square of a number is never 2 or 3 more than a multiple of 4.
    assert_eq!(formula.assumptions.len(), 2);
    let proved = |f: &Formula| f.assumptions.iter().map(|a| a.proved).collect::<Vec<_>>();
    let small = Limits {
        terms: 1,
        ..Limits::default()
    };
    assert_eq!(formula.prove(&small, 2), 0, "no question was put");
    assert_eq!(proved(&formula), [false, false]);
    assert_eq!(formula.prove(&Limits::default(), 2), 1);
    assert_eq!(proved(&formula), [true, false]);
    // Only the second one is asked about again.
    assert_eq!(formula.prove(&Limits::default(), 2), 0);
    assert_eq!(proved(&formula), [true, false]);
    assert_eq!(formula.kinds(), [(Why::Branch, 2, 1)]);
}

/// A value from outside is what it was in the run, for other inputs too. An
/// output may be nothing else.
#[test]
fn variables_that_are_no_inputs_keep_their_value() {
    // xor eax, eax; cpuid; mov eax, ebx; add rax, rdi
    let code = [0x31, 0xc0, 0x0f, 0xa2, 0x89, 0xd8, 0x48, 0x01, 0xf8, 0x90];
    let fixture = program(&code, 1);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    assert_eq!(formula.others().len(), 1, "{:?}", formula.others());
    let cases = [1, 1 << 32].map(|x| vec![x]);
    for check in formula.check(&fixture, &cases, 1).unwrap() {
        let x = check.inputs[0];
        assert!(check.outputs[0] > x, "EBX is not 0");
        assert_eq!(formula.eval(&[x]), (check.outputs.clone(), vec![]));
        assert_eq!(check.others, formula.others());
        assert!(!check.contradicts());
    }
}

/// An output can be undefined for an input that takes another path, though
/// the formula knows of nothing undefined.
#[test]
fn an_output_may_be_undefined_on_another_path() {
    // mov rax, rdi; test rdi, rdi; jnz +6; jmp +0; bsf rax, rdi
    let code = [
        0x48, 0x89, 0xf8, 0x48, 0x85, 0xff, 0x75, 6, 0xeb, 0, 0x48, 0x0f, 0xbc, 0xc7, 0x90,
    ];
    let fixture = program(&code, 5);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    assert!(formula.others().is_empty());
    let checks = formula.check(&fixture, &[vec![6], vec![0]], 1).unwrap();
    assert!(checks[0].others.is_empty() && checks[0].violated.is_empty());
    let check = &checks[1];
    assert_eq!((&check.violated[..], &check.failed), (&[0][..], &None));
    let [other] = &check.others[..] else {
        panic!("{check:?}")
    };
    assert!(other.contains("undefined"), "{other}");
}

/// A path that depends on something undefined is not described by the inputs,
/// even if no output shows it. If that is different for another input, the
/// input ends differently without a violation, and the reason is named.
#[test]
fn a_decision_about_something_undefined_is_named() {
    // mov rax, rdi; shl edi, 3; jo +1; nop
    let code = [0x48, 0x89, 0xf8, 0xc1, 0xe7, 3, 0x70, 1, 0x90, 0x90];
    let formula = Formula::of(&program(&code, 1), &options(0)).unwrap();
    assert_eq!(formula.assumptions.len(), 1);
    let others = formula.others();
    assert!(others.len() == 1 && others[0].contains("Of"), "{others:?}");

    // xor ecx, ecx; bsf ecx, edi; mov eax, 1; cmp ecx, 0; jne +7; mov eax, 2;
    // jmp +0. The processor may leave anything in ecx if edi is 0.
    let code = [
        0x31, 0xc9, 0x0f, 0xbc, 0xcf, 0xb8, 1, 0, 0, 0, 0x83, 0xf9, 0, 0x75, 7, 0xb8, 2, 0, 0, 0,
        0xeb, 0, 0x90,
    ];
    let fixture = program(&code, 8);
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    assert_eq!(formula.others().len(), 1, "{:?}", formula.others());
    let check = &formula.check(&fixture, &[vec![0]], 1).unwrap()[0];
    assert!(check.contradicts(), "{check:?}");
    assert_eq!((&check.outputs[..], &check.wrong[..]), (&[2][..], &[0][..]));
    assert_eq!(check.others.len(), 1, "{:?}", check.others);
}

/// Between the limits of the fixture, both included.
#[test]
fn random_inputs_stay_within_the_limits() {
    let mut fixture = program(&[0x90], 0);
    fixture.manifest.input.push(Place {
        name: "n".into(),
        reg: Vec::new(),
        mem: Some(DATA),
        size: 8,
        format: None,
        fields: vec![Field {
            name: "n".into(),
            at: 0,
            times: None,
            every: 0,
            min: 1000,
            max: 1003,
        }],
    });
    fixture.set("n", 1000).unwrap();
    let formula = Formula::of(&fixture, &options(0)).unwrap();
    let (mut state, mut high, mut seen) = (1, 0, [0; 4]);
    for _ in 0..200 {
        let inputs = formula.random_inputs(&mut state);
        high |= inputs[0];
        seen[inputs[1].checked_sub(1000).unwrap() as usize] += 1;
    }
    assert!(seen.iter().all(|&n| n > 0), "{seen:?}");
    assert_eq!(high, u64::MAX, "the other input has no limits");
}
