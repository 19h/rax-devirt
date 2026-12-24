mod export;

use super::*;
use crate::mem::PAGE;
use crate::model::tests::{DATA, program};

fn conditional() -> Fixture {
    // Copy the argument, then replace it with a constant on the high side.
    let code = [
        0x48, 0x89, 0xf8, 0x48, 0x83, 0xff, 19, 0x72, 5, 0xb8, 42, 0, 0, 0, 0x90,
    ];

    program(&code, 7)
}

fn separate_paths() -> Options {
    Options {
        strategy: Strategy::Guarded,
        policy: Policy::default(),
        ..Options::default()
    }
}

fn table() -> Fixture {
    // movzx edi, dil; movzx eax, byte ptr [rsi + rdi]
    let mut fixture = program(&[0x40, 0x0f, 0xb6, 0xff, 0x0f, 0xb6, 0x04, 0x3e, 0x90], 37);
    let bytes: Vec<_> = (0..=u8::MAX).map(u8::reverse_bits).collect();
    fixture.image.write(DATA, &bytes).unwrap();

    fixture
}

fn loop_fixture() -> Fixture {
    // Count right shifts until the argument is zero.
    let code = [0x31, 0xc0, 0xff, 0xc0, 0x48, 0xd1, 0xef, 0x75, 0xf9, 0x90];

    program(&code, 0xfff)
}

#[test]
fn the_structured_view_agrees_on_branches_loops_tables_and_access_guards() {
    let partial = Options {
        limits: model::Options {
            paths: 2,
            ..model::Options::default()
        },
        policy: Policy::default(),
        ..Options::default()
    };
    let cases = [
        (conditional(), Options::default()),
        (conditional(), separate_paths()),
        (loop_fixture(), Options::default()),
        (table(), Options::default()),
        (thresholds(1), partial),
        (indirect_store(), Options::default()),
    ];

    for (index, (fixture, options)) in cases.iter().enumerate() {
        let recovery = devirtualize(fixture, options).unwrap();
        let program = recovery.program;
        let flow = program.control_flow().unwrap();
        let boundaries = [DATA - 1, DATA, DATA + PAGE as u64 - 1, 1 << 63, u64::MAX];

        for value in (0..256).chain(boundaries) {
            let expected = program.evaluate(&[value]).ok();
            let actual = flow.execute(&[value]).ok().map(|run| run.outputs);

            assert_eq!(actual, expected, "program {index}, input {value:#x}");
        }
    }
}

#[test]
fn the_merged_program_survives_renaming_and_dropping_the_fixture() {
    let mut fixture = conditional();
    fixture.manifest.name = "arbitrary identity".into();
    fixture.manifest.input[0].name = "a strange name".into();
    fixture.manifest.output[0].name = "separate result".into();

    let recovery = devirtualize(&fixture, &Options::default()).unwrap();
    drop(fixture);
    let program = recovery.program;

    assert_eq!(program.size().guards, 0);
    assert_eq!(program.evaluate(&[18]).unwrap(), [18]);
    assert_eq!(program.evaluate(&[19]).unwrap(), [42]);
    assert_eq!(program.evaluate(&[u64::MAX]).unwrap(), [42]);
    assert_eq!(
        program.listing()[0].values[0].dependencies,
        ["a strange name"]
    );
    assert_eq!(program.listing()[0].values[0].name, "separate result");
}

#[test]
fn uncovered_checks_do_not_train_the_program() {
    let options = Options {
        checks: vec![vec![31]],
        ..separate_paths()
    };
    let result = devirtualize(&conditional(), &options);

    assert!(matches!(
        result,
        Err(Error::Evaluation {
            index: 1,
            source: EvalError::OutsideCoverage { .. },
        })
    ));
}

#[test]
fn additional_cases_lift_only_missing_paths() {
    let options = Options {
        cases: vec![vec![0], vec![21], vec![25]],
        checks: vec![vec![18], vec![19]],
        ..separate_paths()
    };

    let recovery = devirtualize(&conditional(), &options).unwrap();
    let listing = recovery.program.listing();

    assert_eq!(recovery.cases.len(), 3);
    assert_eq!(recovery.checks[0].outputs, [18]);
    assert_eq!(recovery.checks[1].outputs, [42]);
    assert_eq!(listing.len(), 2);
    assert!(listing[1].values[0].dependencies.is_empty());
    assert_eq!(listing[1].guards[0].dependencies, ["x"]);
}

#[test]
fn tables_are_owned_and_limited_to_reachable_bytes() {
    let recovery = devirtualize(&table(), &Options::default()).unwrap();
    let program = recovery.program;

    assert_eq!(program.size().lookups, 1);
    assert_eq!(program.size().table_bytes, 256);

    for byte in 0..=u8::MAX {
        let inputs = [0x100 | u64::from(byte)];
        let output = program.evaluate(&inputs).unwrap();

        assert_eq!(output, [u64::from(byte.reverse_bits())]);
    }
}

#[test]
fn listing_slots_resolve_against_the_exported_computation() {
    let options = Options::default();
    let fixtures = [table(), conditional(), indirect_store(), loop_fixture()];

    for fixture in fixtures {
        let recovery = devirtualize(&fixture, &options).unwrap();
        let program = recovery.program;
        let stored: usize = program.tables().map(|(_, data)| data.len()).sum();

        assert_eq!(stored, program.size().table_bytes);

        for transfer in program.listing() {
            let block = &program.blocks()[transfer.from];
            let route = &block.routes[transfer.path];

            assert_eq!(transfer.to, route.target);
            assert_eq!(transfer.values.len(), route.results.len());
            assert_eq!(transfer.guards.len(), route.guards.len());

            for (index, value) in transfer.values.iter().enumerate() {
                assert_eq!(route.results[index], value.slot);
                assert!((value.slot as usize) < route.code.len());
            }

            for (index, guard) in transfer.guards.iter().enumerate() {
                assert_eq!(route.guards[index].slot, guard.slot);
                assert!((guard.slot as usize) < route.code.len());
            }

            for (slot, operation) in route.code.iter().enumerate() {
                assert!(
                    operation
                        .operands()
                        .all(|operand| (operand as usize) < slot)
                );
            }
        }
    }
}

#[test]
fn the_loop_has_a_budget_and_reuses_state() {
    let options = Options {
        limits: model::Options {
            steps: 50,
            ..model::Options::default()
        },
        checks: vec![vec![0], vec![5]],
        ..Options::default()
    };

    let recovery = devirtualize(&loop_fixture(), &options).unwrap();
    let program = recovery.program;

    assert_eq!(recovery.strategy, Strategy::Complete);
    assert_eq!(program.size().blocks, 2);
    assert_eq!(program.evaluate(&[0]).unwrap(), [1]);
    assert_eq!(program.evaluate(&[5]).unwrap(), [3]);
    assert_eq!(program.evaluate(&[u64::MAX]), Err(EvalError::Limit(50)));

    let flow = program.control_flow().unwrap();
    let limit = flow::FlowError::Evaluation(EvalError::Limit(50));

    assert_eq!(flow.execute(&[u64::MAX]), Err(limit));
}

#[test]
fn checking_the_structured_view_compares_every_observation() {
    let options = Options {
        cases: vec![vec![3]],
        checks: vec![vec![7], vec![1]],
        ..Options::default()
    };
    let mut recovery = devirtualize(&loop_fixture(), &options).unwrap();
    let checked = recovery.checked_flow().unwrap().unwrap();

    assert_eq!(checked.counts.len(), 4);
    assert_ne!(checked.counts[0], checked.counts[3]);

    recovery.checks[1].outputs[0] ^= 1;
    let mismatch = recovery.checked_flow();

    assert!(matches!(mismatch, Err(Error::Mismatch { index: 3, .. })));
}

#[test]
fn invalid_inputs_fail_before_execution() {
    let mut fixture = conditional();
    fixture.manifest.input[0].size = 1;
    let options = Options {
        checks: vec![vec![256]],
        ..Options::default()
    };

    let invalid = devirtualize(&fixture, &options);
    let recovery = devirtualize(&fixture, &Options::default()).unwrap();
    let program = recovery.program;

    assert!(matches!(invalid, Err(Error::Input { index: 1, .. })));
    assert!(matches!(
        program.evaluate(&[]),
        Err(EvalError::Count { .. })
    ));
    assert!(matches!(
        program.evaluate(&[256]),
        Err(EvalError::Width { .. })
    ));
}

#[test]
fn mirrored_registers_must_agree_only_on_the_declared_bits() {
    let mut fixture = conditional();
    fixture.manifest.input[0].reg.push("rcx".into());
    fixture.manifest.input[0].size = 1;
    let other = fixture.manifest.input[0].registers()[1];
    fixture.cpu.set(other, 0x1211);
    let options = Options::default();

    let failed = devirtualize(&fixture, &options);

    assert!(matches!(failed, Err(Error::Analysis(ModelError::Input(_)))));

    fixture.set_word("x", 7).unwrap();
    let recovered = devirtualize(&fixture, &options).unwrap();

    assert_eq!(fixture.cpu.reg(other), 0x1207);
    assert_eq!(recovered.sample.outputs, [7]);
}

#[test]
fn empty_results_and_invalid_ranges_cannot_produce_a_program() {
    let mut fixture = conditional();
    fixture.manifest.input[0].size = 1;

    for (name, range) in [("unlisted", 1..=4), ("x", 1..=256)] {
        let options = Options {
            ranges: BTreeMap::from([(name.into(), range)]),
            ..Options::default()
        };
        let result = devirtualize(&fixture, &options);

        assert!(matches!(result, Err(Error::Options(_))));
    }

    fixture.manifest.output.clear();
    let result = devirtualize(&fixture, &Options::default());

    assert!(matches!(result, Err(Error::Options(_))));
}

#[test]
fn a_sufficient_range_does_not_replace_a_less_restrictive_guard() {
    let options = Options {
        strategy: Strategy::Join,
        ranges: BTreeMap::from([("x".into(), 0..=7)]),
        checks: vec![vec![0], vec![7], vec![18]],
        ..Options::default()
    };

    let recovered = devirtualize(&conditional(), &options).unwrap();
    let program = recovered.program;

    assert_eq!(program.coverage(), Coverage::DeclaredRanges);
    assert_eq!(program.size().guards, 1);
    assert_eq!(program.inputs()[0].max, 7);
    assert_eq!(program.evaluate(&[18]).unwrap(), [18]);
    assert!(matches!(
        program.evaluate(&[19]),
        Err(EvalError::OutsideCoverage { .. })
    ));
}

#[test]
fn all_destinations_of_an_indirect_jump_can_reach_a_join() {
    let mut code = vec![
        0x83, 0xe7, 3, // and edi, 3
        0xc1, 0xe7, 3, // shl edi, 3
        0x48, 0x8d, 0x05, 5, 0, 0, 0, // lea rax, [rip + 5]
        0x48, 0x01, 0xf8, // add rax, rdi
        0xff, 0xe0, // jmp rax
    ];
    let values = [11, 33, 8, 47];

    for (value, distance) in values.into_iter().zip([25, 17, 9, 1]) {
        code.extend([0xb8, value, 0, 0, 0]); // mov eax, value
        code.extend([0xeb, distance, 0x90]); // jmp end, padding
    }

    code.push(0x90);
    let mut fixture = program(&code, 0);
    fixture.manifest.input[0].size = 1;
    let mut options = Options {
        strategy: Strategy::Join,
        checks: vec![vec![1], vec![2], vec![255]],
        ..Options::default()
    };

    let recovery = devirtualize(&fixture, &options).unwrap();
    let program = recovery.program;

    assert_eq!(program.coverage(), Coverage::AllWords);
    assert_eq!(program.size().guards, 0);

    for index in 0..=255 {
        let expected = u64::from(values[index & 3]);
        let predicted = program.evaluate(&[index as u64]).unwrap();

        assert_eq!(predicted, [expected]);
    }

    options.limits.paths = 1;
    let strict = devirtualize(&fixture, &options);

    assert!(matches!(strict, Err(Error::DecisionLimit(1))));
}

#[test]
fn a_trap_excludes_its_own_branch_and_leaves_valid_siblings_available() {
    let code = [
        0x31, 0xc0, // xor eax, eax
        0x48, 0x85, 0xff, // test rdi, rdi
        0x74, 11, // je end
        0x83, 0xc0, 42, // add eax, 42
        0x48, 0x83, 0xff, 2, // cmp rdi, 2
        0x72, 2, // jb end
        0x0f, 0x0b, // ud2
        0x90,
    ];
    let fixture = program(&code, 0);
    let mut options = Options {
        policy: Policy::default(),
        checks: vec![vec![1]],
        ..Options::default()
    };
    let recovery = devirtualize(&fixture, &options).unwrap();
    let program = recovery.program;

    assert_eq!(program.coverage(), Coverage::Guarded);
    assert_eq!(program.evaluate(&[0]).unwrap(), [0]);
    assert_eq!(program.evaluate(&[1]).unwrap(), [42]);

    for rejected in [2, 31, u64::MAX] {
        let value = program.evaluate(&[rejected]);

        assert!(matches!(value, Err(EvalError::OutsideCoverage { .. })));
    }

    options.strategy = Strategy::Join;
    let Err(Error::Analysis(error)) = devirtualize(&fixture, &options) else {
        panic!("strict recovery should report the failed segment");
    };

    assert!(matches!(
        error,
        ModelError::Segment(SegmentError::Failure(_))
    ));
}

#[test]
fn a_small_table_controlling_a_branch_can_be_explored_automatically() {
    let code = [
        0x83, 0xe7, 3, // and edi, 3
        0x0f, 0xb6, 0x04, 0x3e, // movzx eax, byte ptr [rsi + rdi]
        0xa8, 1, // test al, 1
        0x74, 3, // je end
        0x83, 0xc0, 7, // add eax, 7
        0x90,
    ];
    let mut fixture = program(&code, 0);
    fixture.image.write(DATA, &[11, 33, 8, 47]).unwrap();
    let options = Options {
        policy: Policy {
            lookups: true,
            merge: 0,
        },
        checks: vec![vec![1], vec![2], vec![255]],
        ..Options::default()
    };
    let recovery = devirtualize(&fixture, &options).unwrap();

    assert_eq!(recovery.program.coverage(), Coverage::AllWords);
    assert_eq!(recovery.sample.outputs, [18]);
    assert_eq!(recovery.checks[0].outputs, [40]);
    assert_eq!(recovery.checks[1].outputs, [8]);
    assert_eq!(recovery.checks[2].outputs, [54]);
}

#[test]
fn joined_paths_keep_both_constant_and_symbolic_differences() {
    // Start with a constant. The low bit enables a store to the stack.
    // A separate bit selects whether to add the stored word to the result.
    let code = [
        0xb8, 5, 0, 0, 0, 0x40, 0xf6, 0xc7, 1, 0x74, 3, 0x48, 0x89, 0x3e, 0x40, 0xf6, 0xc7, 2,
        0x74, 3, 0x48, 0x03, 0x06, 0x90,
    ];
    let fixture = program(&code, 3);
    let options = Options {
        strategy: Strategy::Join,
        checks: (0..8).map(|input| vec![input]).collect(),
        ..Options::default()
    };

    let recovery = devirtualize(&fixture, &options).unwrap();
    let program = recovery.program;

    for input in 0..=255 {
        let expected = match input & 3 {
            3 => input + 5,
            _ => 5,
        };

        assert_eq!(program.evaluate(&[input]).unwrap(), [expected], "{input}");
    }
}

fn add_toggle(fixture: &mut Fixture) {
    let mut toggle = fixture.manifest.input[0].clone();
    toggle.name = "toggle".into();
    toggle.reg = vec!["rcx".into()];
    fixture.manifest.input.push(toggle);
}

#[test]
fn nested_exits_do_not_give_the_outer_result_an_inner_dependency() {
    let code = [
        0x31, 0xc0, // xor eax, eax
        0x31, 0xd2, // xor edx, edx
        0x48, 0x85, 0xff, // test rdi, rdi
        0x74, 12, // je end
        0x48, 0x89, 0xf8, // mov rax, rdi
        0x48, 0x85, 0xc9, // test rcx, rcx
        0x74, 4, // je end
        0x48, 0x83, 0xc2, 7, // add rdx, 7
        0x90,
    ];
    let mut fixture = program(&code, 0);
    add_toggle(&mut fixture);

    let mut output = fixture.manifest.output[0].clone();
    output.name = "flag".into();
    output.reg = vec!["rdx".into()];
    fixture.manifest.output.push(output);
    let options = Options {
        strategy: Strategy::Join,
        checks: vec![vec![0, 1], vec![33, 0], vec![33, 1]],
        ..Options::default()
    };

    let recovered = devirtualize(&fixture, &options).unwrap();
    let listing = recovered.program.listing();
    let outputs = &listing[0].values;

    assert_eq!(outputs[0].dependencies, ["x"]);
    assert_eq!(outputs[1].dependencies, ["x", "toggle"]);
    assert_eq!(recovered.checks[2].outputs, [33, 7]);
}

fn thresholds(seed: u64) -> Fixture {
    let code = [
        0x31, 0xc0, // xor eax, eax
        0x48, 0x85, 0xff, // test rdi, rdi
        0x74, 21, // je end
        0x83, 0xc0, 1, // add eax, 1
        0x48, 0x83, 0xff, 2, // cmp rdi, 2
        0x72, 12, // jb end
        0x83, 0xc0, 2, // add eax, 2
        0x48, 0x83, 0xff, 4, // cmp rdi, 4
        0x72, 3, // jb end
        0x83, 0xc0, 4, // add eax, 4
        0x90,
    ];

    program(&code, seed)
}

#[test]
fn a_partial_join_preserves_finished_exits_and_rejects_pending_inputs() {
    let mut options = Options {
        policy: Policy::default(),
        limits: model::Options {
            paths: 2,
            ..model::Options::default()
        },
        checks: vec![vec![0], vec![1]],
        ..Options::default()
    };

    for seed in [1, 3] {
        let recovery = devirtualize(&thresholds(seed), &options).unwrap();
        let program = recovery.program;

        assert_eq!(recovery.strategy, Strategy::Join);
        assert_eq!(program.coverage(), Coverage::Guarded);
        assert_eq!(program.evaluate(&[0]).unwrap(), [0]);
        assert_eq!(program.evaluate(&[1]).unwrap(), [1]);

        for input in 2..=255 {
            let result = program.evaluate(&[input]);

            if seed == 3 && input < 4 {
                assert_eq!(result.unwrap(), [3]);
            } else {
                assert!(matches!(result, Err(EvalError::OutsideCoverage { .. })));
            }
        }
    }

    options.strategy = Strategy::Join;
    let strict = devirtualize(&thresholds(1), &options);

    assert!(matches!(strict, Err(Error::DecisionLimit(2))));
}

#[test]
fn an_early_exit_on_a_wide_input_still_reaches_the_next_alternative() {
    let mut fixture = thresholds(0);
    add_toggle(&mut fixture);

    let options = Options {
        policy: Policy::default(),
        limits: model::Options {
            paths: 2,
            ..model::Options::default()
        },
        checks: vec![vec![1, 0], vec![1, 5]],
        ..Options::default()
    };
    let recovery = devirtualize(&fixture, &options).unwrap();
    let outside = recovery.program.evaluate(&[2, 0]);

    assert_eq!(recovery.sample.outputs, [0]);
    assert_eq!(recovery.checks[0].outputs, [1]);
    assert_eq!(recovery.checks[1].outputs, [1]);
    assert!(matches!(outside, Err(EvalError::OutsideCoverage { .. })));
}

#[test]
fn an_unbounded_detour_cannot_starve_the_remaining_branches() {
    let code = [
        0x31, 0xc0, // xor eax, eax
        0x48, 0x85, 0xff, // test rdi, rdi
        0x74, 7, // je after_loop
        0xff, 0xc0, // inc eax
        0x48, 0xff, 0xcf, // dec rdi
        0x75, 0xf9, // jne loop
        0x48, 0x85, 0xc9, // test rcx, rcx
        0x74, 3, // je end
        0x83, 0xc0, 17, // add eax, 17
        0x90,
    ];
    let mut fixture = program(&code, 0);
    add_toggle(&mut fixture);

    let options = Options {
        policy: Policy::default(),
        limits: model::Options {
            paths: 3,
            ..model::Options::default()
        },
        checks: vec![vec![0, 1], vec![1, 0], vec![1, 1]],
        ..Options::default()
    };
    let recovery = devirtualize(&fixture, &options).unwrap();
    let program = recovery.program;

    assert_eq!(recovery.strategy, Strategy::Join);
    assert_eq!(program.evaluate(&[0, 9]).unwrap(), [17]);
    assert_eq!(program.evaluate(&[1, 9]).unwrap(), [18]);
    assert!(matches!(
        program.evaluate(&[2, 0]),
        Err(EvalError::OutsideCoverage { .. })
    ));
}

#[test]
fn a_skipped_loop_can_be_found_on_an_alternate_entry_path() {
    // Test the argument and skip the counting loop if it is zero.
    let code = [
        0x31, 0xc0, 0x48, 0x85, 0xff, 0x74, 7, 0xff, 0xc0, 0x48, 0xff, 0xcf, 0x75, 0xf9, 0x90,
    ];
    let fixture = program(&code, 0);
    let options = Options {
        limits: model::Options {
            steps: 1_000,
            path_steps: 40,
            ..model::Options::default()
        },
        checks: vec![vec![12], vec![65]],
        ..Options::default()
    };

    let sample_only = model::recover(&fixture, &options.limits);
    let recovered = devirtualize(&fixture, &options).unwrap();

    assert!(matches!(
        sample_only,
        Err(ModelError::Segment(SegmentError::NoEnd(_)))
    ));
    assert_eq!(recovered.program.size().blocks, 2);
    assert_eq!(recovered.program.coverage(), Coverage::AllWords);
    assert_eq!(recovered.sample.outputs, [0]);
    assert_eq!(recovered.checks[1].outputs, [65]);
}

fn indirect_store() -> Fixture {
    // Store the low two bytes through an input pointer and read them back.
    let code = [0x66, 0x89, 0x3f, 0x0f, 0xb7, 0x07, 0x90];

    program(&code, DATA + 17)
}

#[test]
fn named_inputs_are_order_independent_and_must_be_complete() {
    // Load the second argument into an independent register and subtract.
    let mut fixture = program(&[0x48, 0x89, 0xf8, 0x48, 0x29, 0xc8, 0x90], 37);
    let mut second = fixture.manifest.input[0].clone();
    second.name = "amount".into();
    second.reg = vec!["rcx".into()];
    fixture.manifest.input.push(second);

    let recovered = devirtualize(&fixture, &Options::default()).unwrap();
    let program = recovered.program;
    let result = program.evaluate_named(&[("amount", 7), ("x", 26)]).unwrap();
    let duplicate = program.evaluate_named(&[("x", 5), ("x", 6)]);
    let missing = program.evaluate_named(&[("x", 5)]);
    let extra = program.evaluate_named(&[("x", 5), ("amount", 6), ("extra", 3)]);

    assert_eq!(result["result"], 19);
    assert_eq!(duplicate, Err(EvalError::Duplicate("x".into())));
    assert_eq!(missing, Err(EvalError::Missing("amount".into())));
    assert_eq!(extra, Err(EvalError::Unknown("extra".into())));
}

#[test]
fn a_movable_cell_keeps_the_access_width_and_both_page_boundaries() {
    let mut fixture = indirect_store();
    fixture.image.write(DATA, &[0x35; PAGE]).unwrap();
    let last = DATA + PAGE as u64 - 2;
    let options = Options {
        checks: vec![vec![DATA], vec![last]],
        ..Options::default()
    };

    let recovered = devirtualize(&fixture, &options).unwrap();
    let program = recovered.program;

    assert_eq!(program.coverage(), Coverage::Guarded);
    assert_eq!(program.size().guards, 1);
    assert_eq!(program.evaluate(&[last]).unwrap(), [last & 0xffff]);
    assert_eq!(program.evaluate(&[DATA]).unwrap(), [DATA & 0xffff]);

    for outside in [DATA - 1, last + 1, u64::MAX] {
        let result = program.evaluate(&[outside]);

        assert!(matches!(result, Err(EvalError::OutsideCoverage { .. })));
    }
}

#[test]
fn a_bounded_pointer_covers_interior_addresses_under_automatic_selection() {
    let fixture = indirect_store();
    let options = Options {
        ranges: BTreeMap::from([("x".into(), DATA..=DATA + 48)]),
        checks: vec![vec![DATA + 27], vec![DATA + 41]],
        ..Options::default()
    };

    let recovery = devirtualize(&fixture, &options).unwrap();
    let program = recovery.program;

    assert_eq!(program.coverage(), Coverage::DeclaredRanges);

    for address in DATA..=DATA + 48 {
        assert_eq!(program.evaluate(&[address]).unwrap(), [address & 0xffff]);
    }
}

fn refuses_to_move(fixture: &Fixture) {
    let recovered = devirtualize(fixture, &Options::default()).unwrap();
    let other = recovered.program.evaluate(&[DATA + 21]);

    assert!(matches!(other, Err(EvalError::OutsideCoverage { .. })));
}

#[test]
fn a_cell_cannot_move_across_distinguishable_memory() {
    let mut different = indirect_store();
    different.image.write(DATA, &[0xf1]).unwrap();
    refuses_to_move(&different);

    let mut observed = indirect_store();
    let output = &mut observed.manifest.output[0];
    output.reg.clear();
    output.mem = Some(DATA + 16);
    refuses_to_move(&observed);

    // The second load uses an independent, constant pointer on the page.
    let alias = [0x66, 0x89, 0x3f, 0x0f, 0xb6, 0x46, 0x15, 0x90];
    refuses_to_move(&program(&alias, DATA + 17));

    // One byte in the loop could read the result of the entry store.
    let head_alias = [
        0x66, 0x89, 0x3f, 0xb9, 8, 0, 0, 0, 0x0f, 0xb6, 0x46, 0x15, 0xff, 0xc9, 0x75, 0xf8, 0x90,
    ];
    refuses_to_move(&program(&head_alias, DATA + 17));
}
