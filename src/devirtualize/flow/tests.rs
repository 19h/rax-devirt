//! Synthetic programs exercise structuring without relying on fixture names,
//! addresses, known outputs or the host's file layout.

use super::{BinOp, Expression, FlowError, NodeKind, Program, Slot, TerOp, UnOp};
use crate::devirtualize::{Block, EvalError, Guard, Route};
use crate::fixture::Word;

fn word(name: &str) -> Word {
    Word {
        name: name.into(),
        width: 64,
        format: None,
        min: 0,
        max: u64::MAX,
    }
}

fn program(names: &[&str], code: Vec<Expression>, result: Slot) -> Program {
    let fixture = crate::model::tests::program(&[0x90], 0);
    let mut program = Program::empty(&fixture, 100);
    program.inputs = names.iter().map(|name| word(name)).collect();
    program.outputs = vec![word("total")];
    program.blocks.push(Block {
        parameters: names.iter().map(|name| name.to_string()).collect(),
        routes: vec![Route {
            code,
            guards: Vec::new(),
            results: vec![result],
            formulas: Vec::new(),
            target: None,
            cost: 0,
            assumed: Default::default(),
        }],
    });

    program
}

/// The last arm is the default even for indices below the first test.
fn prefix() -> Program {
    let names = ["length", "x[0]", "x[1]", "x[2]", "x[3]"];
    let mut code: Vec<_> = (0..5).map(Expression::Input).collect();
    code.push(Expression::Binary(BinOp::Add, 64, 1, 2));
    code.push(Expression::Binary(BinOp::Add, 64, 5, 3));
    code.push(Expression::Binary(BinOp::Add, 64, 6, 4));
    let mut result = 7;

    for (number, partial) in [(3, 6), (2, 5), (1, 1)] {
        let literal = code.len() as Slot;
        let test = literal + 1;
        code.push(Expression::Constant(number));
        code.push(Expression::Binary(BinOp::Eq, 64, 0, literal));
        code.push(Expression::Ternary(TerOp::Ite, 64, test, partial, result));
        result = test + 1;
    }

    program(&names, code, result)
}

#[test]
fn indexed_loop_preserves_the_default_and_reports_iterations() {
    let program = prefix();
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();
    let graph = flow.graph();
    let header = graph
        .nodes
        .iter()
        .find(|node| node.kind == NodeKind::Loop)
        .unwrap();
    let counter = header.decision.unwrap();

    assert!(code.contains("for i in 0.."), "{code}");
    assert!(code.contains("total += x[i]"), "{code}");
    assert!(graph.dot().contains("repeat"));

    for length in [0, 1, 2, 3, 4, 5, u64::MAX] {
        let inputs = [length, u64::MAX, 2, 4, 8];
        let execution = flow.execute(&inputs).unwrap();
        let iterations = match length {
            1..=3 => length,
            _ => 4,
        };

        assert_eq!(execution.outputs, program.evaluate(&inputs).unwrap());
        assert_eq!(execution.counts[counter], [1, iterations]);
    }
}

#[test]
fn a_different_first_update_prevents_the_full_fold() {
    let mut program = prefix();
    let route = &mut program.blocks[0].routes[0];
    route.code[5] = Expression::Binary(BinOp::Sub, 64, 1, 2);
    let flow = program.control_flow().unwrap();

    for length in 0..=6 {
        let inputs = [length, 9, 2, 4, 8];
        let execution = flow.execute(&inputs).unwrap();

        assert_eq!(execution.outputs, program.evaluate(&inputs).unwrap());
    }
}

#[test]
fn choices_with_a_shared_test_rejoin_before_the_consumer() {
    let code = vec![
        Expression::Input(0),
        Expression::Input(1),
        Expression::Constant(4),
        Expression::Constant(13),
        Expression::Binary(BinOp::Ult, 64, 0, 1),
        Expression::Ternary(TerOp::Ite, 64, 4, 0, 2),
        Expression::Ternary(TerOp::Ite, 64, 4, 3, 1),
        Expression::Binary(BinOp::Mul, 64, 5, 6),
    ];
    let program = program(&["left", "right"], code, 7);
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();

    assert_eq!(code.matches("if ").count(), 1, "{code}");
    assert_eq!(code.matches(" * ").count(), 1, "{code}");
    assert!(!code.contains("select("), "{code}");

    for pair in [[2, 1], [1, 2], [4, 4], [u64::MAX - 1, u64::MAX]] {
        let execution = flow.execute(&pair).unwrap();
        let expected = program.evaluate(&pair).unwrap();

        assert_eq!(execution.outputs, expected);
        assert_eq!(execution.counts.len(), 1);
    }
}

#[test]
fn narrow_and_wide_uses_share_one_choice_with_opposite_test_polarity() {
    let code = vec![
        Expression::Input(0),
        Expression::Constant(9),
        Expression::Constant(20),
        Expression::Binary(BinOp::Ult, 64, 0, 1),
        Expression::Unary(UnOp::Not, 1, 3),
        Expression::Ternary(TerOp::Ite, 8, 3, 1, 2),
        Expression::Ternary(TerOp::Ite, 64, 4, 2, 1),
        Expression::Binary(BinOp::Add, 64, 5, 6),
    ];
    let program = program(&["x"], code, 7);
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();

    assert_eq!(code.matches("if ").count(), 1, "{code}");
    assert_eq!(flow.execute(&[8]).unwrap().outputs, [18]);
    assert_eq!(flow.execute(&[9]).unwrap().outputs, [40]);
}

#[test]
fn adjacent_equality_guards_preserve_gaps_and_unrelated_conditions() {
    let points = [6, 5, 4, 9, u64::MAX - 1, u64::MAX, 0];

    for included in [true, false] {
        let join = if included { BinOp::Or } else { BinOp::And };
        let mut code = vec![
            Expression::Input(0),
            Expression::Input(1),
            Expression::Constant(6),
            Expression::Binary(BinOp::Eq, 64, 1, 2),
        ];
        let mut root = 3;

        for point in points {
            let literal = code.len() as Slot;
            code.push(Expression::Constant(point));
            code.push(Expression::Binary(BinOp::Eq, 64, 0, literal));
            let mut test = literal + 1;

            if !included {
                code.push(Expression::Unary(UnOp::Not, 1, test));
                test += 1;
            }

            code.push(Expression::Binary(join, 1, test, root));
            root = test + 1;
        }

        let program = program(&["selector", "other"], code, root);
        let flow = program.control_flow().unwrap();
        let code = flow.pseudocode();

        if included {
            assert!(code.contains("selector in 4..=6"), "{code}");
        }

        let highest = [u64::MAX - 2, u64::MAX - 1, u64::MAX];

        for selector in (0..256).chain(highest) {
            for other in [0, 6] {
                let expected = if included {
                    points.contains(&selector) || other == 6
                } else {
                    !points.contains(&selector) && other == 6
                };
                let result = flow.execute(&[selector, other]).unwrap();

                assert_eq!(result.outputs, [u64::from(expected)], "{code}");
            }
        }
    }
}

#[test]
fn a_long_sequence_of_shared_terms_does_not_hide_late_branches() {
    let mut code = vec![
        Expression::Input(0),
        Expression::Constant(0),
        Expression::Constant(1),
        Expression::Binary(BinOp::Eq, 64, 0, 1),
        Expression::Binary(BinOp::Eq, 64, 0, 2),
    ];
    let mut sum = 1;
    let mut parity = 1;

    for factor in 2..86 {
        let literal = code.len() as Slot;
        let product = literal + 1;
        code.push(Expression::Constant(factor));
        code.push(Expression::Binary(BinOp::Mul, 64, 0, literal));
        code.push(Expression::Binary(BinOp::Add, 64, sum, product));
        code.push(Expression::Binary(BinOp::Xor, 64, parity, product));
        sum = product + 1;
        parity = product + 2;
    }

    let result = code.len() as Slot;
    code.push(Expression::Ternary(TerOp::Ite, 64, 3, 1, sum));
    code.push(Expression::Ternary(TerOp::Ite, 64, 4, parity, 2));
    let mut program = program(&["data"], code, result);
    program.outputs.push(word("check"));
    program.blocks[0].routes[0].results.push(result + 1);
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();

    assert_eq!(code.matches("if ").count(), 2);
    assert!(!code.contains("select("));

    for data in [0, 1, 2, 55, u64::MAX] {
        let outputs = flow.execute(&[data]).unwrap().outputs;

        assert_eq!(outputs, program.evaluate(&[data]).unwrap());
    }
}

#[test]
fn a_selection_used_only_in_a_guard_is_visible_before_the_test() {
    let code = vec![
        Expression::Input(0),
        Expression::Constant(3),
        Expression::Constant(7),
        Expression::Binary(BinOp::Eq, 64, 0, 1),
        Expression::Ternary(TerOp::Ite, 64, 3, 2, 0),
    ];
    let mut program = program(&["index"], code, 0);
    program.blocks[0].routes[0].guards.push(Guard {
        slot: 4,
        expected: 7,
        pc: 12,
        step: 1,
        reason: "Branch".into(),
        condition: String::new(),
    });
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();

    assert!(code.find("if ").unwrap() < code.find("require ").unwrap());
    assert!(!code.contains("select("), "{code}");
    assert_eq!(flow.execute(&[3]).unwrap().outputs, [3]);
    assert_eq!(flow.execute(&[7]).unwrap().outputs, [7]);
    assert_eq!(flow.execute(&[5]), Err(FlowError::OutsideCoverage));
}

#[test]
fn a_choice_in_a_parallel_loop_update_reads_the_old_frame() {
    let initial: Vec<_> = (0..3).map(Expression::Input).collect();
    let mut program = program(&["left", "right", "rounds"], initial, 0);
    let entry = &mut program.blocks[0].routes[0];
    entry.results = vec![0, 1, 2];
    entry.target = Some(1);
    let head = vec![
        Expression::Input(0),
        Expression::Input(1),
        Expression::Input(2),
        Expression::Constant(0),
        Expression::Constant(1),
        Expression::Binary(BinOp::Eq, 64, 2, 3),
        Expression::Binary(BinOp::Ult, 64, 0, 1),
        Expression::Binary(BinOp::Add, 64, 0, 1),
        Expression::Binary(BinOp::Sub, 64, 0, 1),
        Expression::Ternary(TerOp::Ite, 64, 6, 7, 8),
        Expression::Binary(BinOp::Sub, 64, 2, 4),
    ];
    let arm = |expected, target, results| Route {
        code: head.clone(),
        guards: vec![Guard {
            slot: 5,
            expected,
            pc: 12,
            step: 1,
            reason: "Branch".into(),
            condition: String::new(),
        }],
        results,
        formulas: Vec::new(),
        target,
        cost: 1,
        assumed: Default::default(),
    };
    let repeat = arm(0, Some(1), vec![9, 0, 10]);
    let exit = arm(1, None, vec![1]);
    program.blocks.push(Block {
        parameters: vec!["a".into(), "b".into(), "time".into()],
        routes: vec![repeat, exit],
    });
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();

    assert!(code.contains("while "), "{code}");
    assert!(code.contains("if "), "{code}");
    assert!(!code.contains("select("), "{code}");

    for rounds in 0..=16 {
        let inputs = [5, 11, rounds];
        let execution = flow.execute(&inputs).unwrap();
        let expected = program.evaluate(&inputs).unwrap();

        assert_eq!(execution.outputs, expected, "{rounds} iterations");
    }
}

#[test]
fn coverage_checks_are_explicit_and_distinct_from_input_errors() {
    let mut program = program(&["label"], vec![Expression::Input(0)], 0);
    let route = &mut program.blocks[0].routes[0];
    route.guards.push(Guard {
        slot: 0,
        expected: 9,
        pc: 12,
        step: 1,
        reason: "Branch".into(),
        condition: String::new(),
    });

    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();
    let graph = flow.graph();

    assert!(code.contains("require label == 9"), "{code}");
    assert!(graph.nodes.iter().any(|node| node.kind == NodeKind::Reject));
    assert_eq!(flow.execute(&[9]).unwrap().outputs, [9]);
    assert_eq!(flow.execute(&[10]), Err(FlowError::OutsideCoverage));
    assert!(matches!(
        flow.execute(&[]),
        Err(FlowError::Evaluation(EvalError::Count { .. }))
    ));
}

#[test]
fn shared_predicates_do_not_expand_into_expression_trees() {
    let mut code = vec![Expression::Input(0)];

    for previous in 0..96 {
        code.push(Expression::Binary(BinOp::Mul, 64, previous, previous));
    }

    let mut program = program(&["data"], code, 0);
    program.blocks[0].routes[0].guards.push(Guard {
        slot: 96,
        expected: 1,
        pc: 12,
        step: 1,
        reason: "Branch".into(),
        condition: String::new(),
    });
    let flow = program.control_flow().unwrap();
    let (code, graph) = flow.listing();

    assert!(code.len() < 5000, "{} bytes", code.len());
    assert!(graph.dot().len() < 6000);
    assert_eq!(flow.execute(&[1]).unwrap().outputs, [1]);
    assert_eq!(flow.execute(&[2]), Err(FlowError::OutsideCoverage));
}

#[test]
fn names_can_change_without_affecting_the_reconstructed_loop() {
    let mut program = prefix();
    let labels = ["i", "for", "i_2", "a\nlabel", "value"];

    for (word, label) in program.inputs.iter_mut().zip(labels) {
        word.name = label.into();
    }

    let flow = program.control_flow().unwrap();
    let (code, graph) = flow.listing();
    let lines: Vec<_> = code.lines().collect();

    assert!(code.contains("for i_3 in"), "{code}");
    assert!(code.contains(r#"["a\nlabel"]"#), "{code}");
    assert_eq!(flow.execute(&[3, 5, 6, 7, 8]).unwrap().outputs, [18]);

    for node in &graph.nodes {
        if let Some(line) = node.line {
            let first = node.label.lines().next().unwrap();

            assert!(lines[line - 1].contains(first), "{node:?}\n{code}");
        }
    }
}

#[test]
fn a_table_fault_still_precedes_an_early_return() {
    let code = vec![
        Expression::Input(0),
        Expression::Constant(0),
        Expression::Lookup {
            address: 0,
            bytes: 1,
        },
        Expression::Binary(BinOp::Eq, 64, 0, 1),
        Expression::Ternary(TerOp::Ite, 64, 3, 1, 2),
    ];
    let mut program = program(&["address"], code, 4);
    program.tables.tables.insert(1, vec![61, 39]);
    let flow = program.control_flow().unwrap();
    let code = flow.pseudocode();

    assert!(code.find("load8").unwrap() < code.find("if ").unwrap());
    assert_eq!(flow.execute(&[1]).unwrap().outputs, [61]);

    for address in [0, 3, u64::MAX] {
        let expected = program.evaluate(&[address]).unwrap_err();

        assert_eq!(
            flow.execute(&[address]),
            Err(FlowError::Evaluation(expected))
        );
    }
}

#[test]
fn a_later_route_must_not_read_its_table_if_the_first_matched() {
    let mut program = program(&["address"], vec![Expression::Input(0)], 0);
    let routes = &mut program.blocks[0].routes;
    routes[0].guards.push(Guard {
        slot: 0,
        expected: 0,
        pc: 12,
        step: 1,
        reason: "Branch".into(),
        condition: String::new(),
    });
    routes.push(Route {
        code: vec![
            Expression::Input(0),
            Expression::Lookup {
                address: 0,
                bytes: 1,
            },
        ],
        guards: Vec::new(),
        results: vec![1],
        formulas: Vec::new(),
        target: None,
        cost: 0,
        assumed: Default::default(),
    });
    program.tables.tables.insert(1, vec![42]);
    let flow = program.control_flow().unwrap();

    assert_eq!(flow.execute(&[0]).unwrap().outputs, [0]);
    assert_eq!(flow.execute(&[1]).unwrap().outputs, [42]);
    assert!(flow.execute(&[2]).is_err());
}

#[test]
fn a_trace_prefix_keeps_loops_and_exact_words_in_execution_order() {
    let program = prefix();
    let flow = program.control_flow().unwrap();
    let inputs = [2, u64::MAX, 4, 8, 16];
    let full = flow.trace(&inputs, 100).unwrap();
    let short = flow.trace(&inputs, 2).unwrap();

    assert_eq!(short.outputs, [3]);
    assert_eq!(short.outputs, full.outputs);
    assert_eq!(short.trace.total, full.trace.total);
    assert_eq!(short.trace.steps, full.trace.steps[..2]);
    assert_eq!(full.trace.steps.last().unwrap().detail, "3");

    let sum = full
        .trace
        .steps
        .iter()
        .find(|step| step.detail == format!("total = {}", u64::MAX))
        .unwrap();
    let line = flow.pseudocode().lines().nth(sum.line - 1).unwrap();

    assert_eq!(line.trim(), "total += x[i]");
    assert_eq!(flow.graph().nodes[sum.node].kind, NodeKind::Assign);
}

#[test]
fn a_block_cannot_cross_the_end_of_an_else_arm() {
    use super::{Assignment, Graph, Statement, Values, print};

    let mut values = Values::default();
    let flag = values.variable("flag");
    let test = values.test(flag);
    let word = values.variable("answer");
    let zero = values.constant(0);
    let one = values.constant(1);
    let update = |value| {
        Statement::Assign(vec![Assignment {
            destination: word,
            value,
        }])
    };
    let body = vec![
        Statement::If {
            test,
            yes: vec![Statement::Return(vec![zero])],
            no: vec![update(one)],
        },
        update(zero),
        Statement::Return(vec![word]),
    ];
    let (code, lines) = print::listing(&values, &body);
    let graph = Graph::build(&values, &body, lines);
    let lines: Vec<_> = code.lines().map(str::trim).collect();

    for node in graph.nodes {
        if node.kind == NodeKind::Assign {
            let first = node.line.unwrap() - 1;
            let text = lines[first..first + node.lines].join("\n");

            assert_eq!(node.label, text);
        }
    }
}

#[test]
fn a_redirected_graph_edge_fails_the_independent_execution() {
    let program = prefix();
    let mut flow = program.control_flow().unwrap();
    let start = &mut flow.graph.nodes[0];
    start.edges[0].target = 0;
    let execution = flow.execute(&[2, 1, 2, 3, 4]);

    assert_eq!(execution, Err(FlowError::Graph { node: 0 }));
}
