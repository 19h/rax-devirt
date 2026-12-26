//! Compile the exact exported modules from stdin. Only the normal compiler
//! output under the Cargo build directory is written to disk.

use super::{conditional, indirect_store, loop_fixture, separate_paths, table};
use crate::devirtualize::{Block, Expression, Options, Program, Route, devirtualize};
use crate::environment::{Environment, KeyName, Signing};
use crate::fixture::Word;
use crate::float::Format;
use crate::float::tests::{calculations, number};
use crate::lift::tests::Rng;
use crate::mem::PAGE;
use crate::model::tests::DATA;
use crate::polynomial::PolynomialOp;
use crate::word::{BinOp, TerOp, UnOp};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::process::{Command, Stdio};

fn module(out: &mut String, name: &str, program: &Program, cases: &[&[u64]]) {
    writeln!(out, "pub mod {name} {{").unwrap();
    out.push_str(&program.rust_source());
    out.push_str(
        r#"
    #[test]
    fn check() {
        let verify = |inputs: &[u64], expected: Option<Vec<u64>>| {
            assert_eq!(evaluate(inputs), expected, "{inputs:x?}");

            let names = INPUTS.iter().map(|&(name, _)| name);
            let named: Vec<_> = names.zip(inputs.iter().copied()).rev().collect();
            let results = evaluate_named(&named);
            let outputs = OUTPUTS.iter().map(|&(name, _)| name);
            let by_name = expected.map(|values| outputs.zip(values).collect());

            assert_eq!(results, by_name, "{inputs:x?}");
        };
"#,
    );

    for &inputs in cases {
        let expected = match program.evaluate(inputs) {
            Ok(values) => format!("Some(vec!{values:?})"),
            Err(_) => "None".into(),
        };

        writeln!(out, "        verify(&{inputs:?}, {expected});").unwrap();
    }

    out.push_str("    }\n}\n");
}

/// Build the expected edges directly from the Rust graph, independently
/// of the operand compression and the JavaScript interpreter.
fn trace_links(program: &Program) -> serde_json::Value {
    let mut blocks = Vec::new();

    for block in program.blocks() {
        let mut paths = Vec::new();

        for route in &block.routes {
            let mut sources = Vec::new();

            for operation in &route.code {
                let operands: Vec<_> = operation.operands().collect();
                let source = match operation {
                    Expression::Input(index) => serde_json::json!(index),
                    _ => serde_json::json!(operands),
                };
                sources.push(source);
            }

            paths.push(serde_json::json!({
                "parameters": block.parameters,
                "sources": sources,
                "results": route.results,
            }));
        }

        blocks.push(paths);
    }

    serde_json::json!(blocks)
}

fn check_javascript(program: &Program, cases: &[&[u64]]) {
    let strings = |words: &[u64]| words.iter().map(u64::to_string).collect::<Vec<_>>();
    let mut tests = Vec::new();

    for &inputs in cases {
        let expected = program.evaluate(inputs).ok().map(|values| strings(&values));
        tests.push((strings(inputs), expected));
    }

    let mut source = program.javascript_source();
    let tests = serde_json::to_string(&tests).unwrap();
    writeln!(source, "\nconst tests = {tests};").unwrap();
    let blocks = trace_links(program);
    writeln!(source, "const links = {blocks};").unwrap();
    source.push_str(include_str!("javascript.mjs"));

    let mut child = Command::new("node")
        .arg("--input-type=module")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(source.as_bytes()).unwrap();
    drop(stdin);

    let checked = child.wait_with_output().unwrap();
    let errors = String::from_utf8_lossy(&checked.stderr);

    assert!(checked.status.success(), "{errors}");
}

#[test]
#[ignore = "requires Node.js with ES modules and BigInt"]
fn standalone_javascript_agrees_on_words_loops_guards_and_lookups() {
    let mut fixture = conditional();
    fixture.manifest.input[0].name = "__proto__".into();
    fixture.manifest.output[0].name = "constructor".into();
    let single = devirtualize(&fixture, &separate_paths()).unwrap();
    let repeated = devirtualize(&loop_fixture(), &Options::default()).unwrap();
    let words: &[&[u64]] = &[&[], &[0], &[1], &[18], &[19], &[255], &[u64::MAX]];

    check_javascript(&single.program, words);
    check_javascript(&repeated.program, words);
    check_javascript(&large_program(), words);
    check_javascript(&word_program(), BOUNDARIES);

    for format in FORMATS {
        let inputs = float_inputs(format);
        let inputs: Vec<&[u64]> = inputs.iter().map(<[u64; 3]>::as_slice).collect();
        check_javascript(&float_program(format), &inputs);
    }

    // Exercise step lookup on both sides of the trace's frame cache.
    let code = [
        0x31, 0xc0, // xor eax, eax
        0x48, 0xff, 0xc0, // inc rax
        0x48, 0xff, 0xcf, // dec rdi
        0x75, 0xf8, // jne loop
        0x90,
    ];
    let countdown = crate::model::tests::program(&code, 7);
    let recovered = devirtualize(&countdown, &Options::default()).unwrap();

    check_javascript(&recovered.program, &[&[4102]]);
}

fn compile_and_run(source: &str) {
    let test_binary = std::env::current_exe().unwrap();
    let directory = test_binary.parent().unwrap();
    let compiler = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let name = "devirt_export_checks";
    let mut child = Command::new(compiler)
        .args([
            "--edition=2024",
            "-Dwarnings",
            "--test",
            "--crate-name",
            name,
        ])
        .arg("--out-dir")
        .arg(directory)
        .arg("-")
        .stdin(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(source.as_bytes()).unwrap();
    drop(stdin);

    let compiled = child.wait_with_output().unwrap();
    let errors = String::from_utf8_lossy(&compiled.stderr);
    assert!(compiled.status.success(), "{errors}");

    let executable = directory.join(format!("{name}{}", std::env::consts::EXE_SUFFIX));
    let checked = Command::new(executable).output().unwrap();

    assert!(checked.status.success(), "{checked:?}");
}

/// Enlarge an actual lowered lookup into a deep computation with sharing.
/// Exercise operand deltas, sign extension, shifts and both ITE arms.
fn large_program() -> Program {
    let mut program = devirtualize(&table(), &Options::default()).unwrap().program;
    let route = &mut program.blocks[0].routes[0];
    let byte = route.results[0];
    let sign = route.code.len() as u32;
    route.code.push(Expression::ExtendSign {
        input: byte,
        from: 8,
        to: 64,
    });
    let count = route.code.len() as u32;
    route.code.push(Expression::Unary(UnOp::Ctz, 8, byte));
    let mut accumulator = sign;

    for operation in (0..768).map(|index| index % 3) {
        let op = match operation {
            0 => BinOp::Ashr,
            1 => BinOp::MulHiS,
            _ => BinOp::Add,
        };
        let next = route.code.len() as u32;
        let change = Expression::Binary(op, 64, accumulator, count);
        let below = Expression::Binary(BinOp::Slt, 64, accumulator, sign);
        let select = Expression::Ternary(TerOp::Ite, 64, next + 1, next, sign);
        route.code.extend([change, below, select]);
        accumulator = next + 2;
    }

    route.results[0] = route.code.len() as u32;
    route.code.push(Expression::Sign {
        key: KeyName::Db,
        data: accumulator,
        modifier: count,
    });
    program.tables.keys = Environment::apple(Signing::Arm64e).keys;

    program
}

/// Return every intermediate result. A bug in an operation cannot be hidden
/// by a later mask or a branch that skips the wrong value.
fn word_program() -> Program {
    let mut code: Vec<_> = (0..3).map(Expression::Input).collect();

    for width in [8, 23, 64] {
        let [left, right, divisor] = [0, 1, 2].map(|input| {
            if width == 64 {
                return input;
            }

            let slot = code.len() as u32;
            code.push(Expression::Extract {
                input,
                low: 0,
                width,
            });

            slot
        });

        for op in [UnOp::Neg, UnOp::Not, UnOp::Ctz, UnOp::Clz, UnOp::ParityEven] {
            code.push(Expression::Unary(op, width, left));
        }

        for op in [
            BinOp::Add,
            BinOp::Sub,
            BinOp::Mul,
            BinOp::MulHiU,
            BinOp::MulHiS,
            BinOp::And,
            BinOp::Or,
            BinOp::Xor,
            BinOp::Shl,
            BinOp::Lshr,
            BinOp::Ashr,
            BinOp::Eq,
            BinOp::Ult,
            BinOp::Slt,
        ] {
            code.push(Expression::Binary(op, width, left, right));
        }

        for op in [TerOp::DivQU, TerOp::DivRU, TerOp::DivQS, TerOp::DivRS] {
            code.push(Expression::Ternary(op, width, left, right, divisor));
        }

        if width < 64 {
            code.push(Expression::ExtendSign {
                input: left,
                from: width,
                to: 64,
            });
            code.push(Expression::Concat {
                high: left,
                low: right,
                shift: width,
            });
        }

        for op in [
            PolynomialOp::CarrylessProduct,
            PolynomialOp::CarrylessProductHigh,
        ] {
            code.push(Expression::Polynomial {
                op,
                width,
                operands: [left, right],
            });
        }
    }

    let column = code.len() as u32;
    code.push(Expression::Extract {
        input: 1,
        low: 16,
        width: 32,
    });

    for op in PolynomialOp::ALL.into_iter().filter(|op| !op.is_product()) {
        code.push(Expression::Polynomial {
            op,
            width: 32,
            operands: [column; 2],
        });
    }

    code.push(Expression::Divide {
        input: 0,
        divisor: (1 << 60) + 1,
    });

    code.extend(KeyName::ALL.map(|key| Expression::Sign {
        key,
        data: 0,
        modifier: 1,
    }));

    let mut program = straight_program(["left", "right", "divisor"], code);
    program.tables.keys = Environment::apple(Signing::Arm64e).keys;

    program
}

/// The results and exceptions of floating-point operations in `format`.
fn float_program(format: Format) -> Program {
    let mut code: Vec<_> = (0..3).map(Expression::Input).collect();
    let mut extracts = HashMap::new();

    for what in calculations() {
        if what.format != format {
            continue;
        }

        let widths = what.op.operand_widths(format);
        let mut operands = [0; 3];

        for n in 0..what.operands() {
            let input = n as u32;
            operands[n] = *extracts.entry((input, widths[n])).or_insert_with(|| {
                let slot = code.len() as u32;
                code.push(Expression::Extract {
                    input,
                    low: 0,
                    width: widths[n],
                });

                slot
            });
        }

        for n in what.operands()..3 {
            operands[n] = operands[0];
        }

        code.push(Expression::Float { what, operands });
        code.push(Expression::Raised { what, operands });
    }

    straight_program(["first", "second", "third"], code)
}

/// Numbers of `format`, with other bits above them.
fn float_inputs(format: Format) -> Vec<[u64; 3]> {
    let mut rng = Rng(0x5555 + format as u64);

    (0..60)
        .map(|_| {
            [(); 3].map(|()| {
                let number = number(format, &mut || rng.next());
                let above = rng.next();

                match format.width() {
                    64 => number,
                    width => above << width | number,
                }
            })
        })
        .collect()
}

const FORMATS: [Format; 4] = [Format::Half, Format::Brain, Format::Single, Format::Double];

/// One block that returns its inputs, which come first, and everything that it
/// computes from them.
fn straight_program(inputs: [&str; 3], code: Vec<Expression>) -> Program {
    let word = |name: String| Word {
        name,
        width: 64,
        format: None,
        min: 0,
        max: u64::MAX,
    };
    let mut program = Program::empty(&conditional(), 1);
    let parameters = inputs.map(String::from).to_vec();
    program.inputs = parameters.iter().cloned().map(word).collect();

    let results: Vec<_> = (0..code.len() as u32).collect();
    let formulas: Vec<_> = results.iter().map(|slot| format!("v{slot}")).collect();
    program.outputs = formulas.iter().cloned().map(word).collect();
    program.blocks.push(Block {
        parameters,
        routes: vec![Route {
            code,
            guards: Vec::new(),
            results,
            formulas,
            target: None,
            cost: 0,
            assumed: Default::default(),
        }],
    });

    program
}

const BOUNDARIES: &[&[u64]] = &[
    &[0, 0, 0],
    &[u64::MAX, 1, 1],
    &[0x80, 8, 0xff],
    &[0x7f, 64, 0x80],
    &[1 << 22, 23, 0],
    &[1 << 63, 0, u64::MAX],
    &[0x8000_0000_0000_0001, 63, 7],
    &[u64::MAX, u64::MAX, u64::MAX],
    &[0x0123_4567_89ab_cdef, 0xfedc_ba98_7654_3210, 0x1234_5678],
];

#[test]
fn structured_execution_agrees_on_every_intermediate_word() {
    let program = word_program();
    let flow = program.control_flow().unwrap();

    for &inputs in BOUNDARIES {
        let expected = program.evaluate(inputs).unwrap();
        let execution = flow.execute(inputs).unwrap();

        assert_eq!(execution.outputs, expected, "{inputs:x?}");
    }
}

#[test]
fn deep_expressions_stay_executable_outside_the_structuring_budget() {
    let program = large_program();

    assert!(program.control_flow().is_none());
    assert!(program.evaluate(&[0]).is_ok());
}

#[test]
fn standalone_rust_agrees_on_direct_loop_guarded_and_packed_paths() {
    let mut source = String::new();
    let mut fixture = conditional();
    fixture.manifest.input[0].name = "type\"\n& <input>".into();
    let conditional = devirtualize(&fixture, &Options::default()).unwrap();
    let single = devirtualize(&fixture, &separate_paths()).unwrap();
    let repeated = devirtualize(&loop_fixture(), &Options::default()).unwrap();
    let moving = devirtualize(&indirect_store(), &Options::default()).unwrap();
    let large = large_program();

    let words: &[&[u64]] = &[&[], &[0], &[1], &[18], &[19], &[255], &[u64::MAX]];
    let addresses: &[&[u64]] = &[
        &[DATA - 1],
        &[DATA],
        &[DATA + 21],
        &[DATA + PAGE as u64 - 1],
    ];
    module(&mut source, "branches", &conditional.program, words);
    module(&mut source, "guarded", &single.program, words);
    module(&mut source, "repeated", &repeated.program, words);
    module(&mut source, "addresses", &moving.program, addresses);
    module(&mut source, "packed", &large, words);
    module(&mut source, "operations", &word_program(), BOUNDARIES);

    for format in FORMATS {
        let name = format!("{format:?}").to_lowercase();
        let inputs = float_inputs(format);
        let inputs: Vec<&[u64]> = inputs.iter().map(<[u64; 3]>::as_slice).collect();
        module(&mut source, &name, &float_program(format), &inputs);
    }

    compile_and_run(&source);
}
