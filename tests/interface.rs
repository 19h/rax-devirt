//! Public entry points, including the actual CLI process and its output streams.

use devirt::{Fixture, ReplayError, ReplayOptions, replay};
use serde_json::{Value, json};
use std::path::Path;
use std::process::{Command, Output, Stdio};

fn cli() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_devirt"));
    command.env_remove("DEVIRT_FIXTURES").env("NO_COLOR", "1");
    command.current_dir(env!("CARGO_MANIFEST_DIR"));
    command
}

fn run(args: &[&str]) -> Output {
    cli().args(args).output().unwrap()
}

fn successful(output: Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success() && stderr.is_empty(), "{output:?}");
    String::from_utf8(output.stdout).unwrap()
}

fn json_output(args: &[&str]) -> Value {
    serde_json::from_str(&successful(run(args))).unwrap()
}

#[test]
fn help_and_validation_need_no_fixture() {
    let help = successful(run(&[]));
    assert!(help.contains("Start here"));
    assert!(help.contains("devirt inspect"));
    for (args, reason) in [
        (["slice", "missing", "--list", "bad"], "everything"),
        (["replay", "missing", "-s", "n=@"], "NAME=@FILE"),
        (["inspect", "missing", "-s", "=1"], "NAME=VALUE"),
        (["replay", "missing", "-s", "n=0x"], "hexadecimal"),
    ] {
        let o = run(&args);
        assert_eq!(o.status.code(), Some(2));
        assert!(o.stdout.is_empty());
        assert!(String::from_utf8_lossy(&o.stderr).contains(reason), "{o:?}");
    }
}

#[test]
fn default_pipe_keeps_the_json_contract() {
    let r = json_output(&[
        "replay",
        "factorial",
        "-s",
        "n=0X5",
        "-u",
        "n",
        "--conditions",
        "2",
    ]);
    assert_eq!(r["outputs"], json!({"result": 120}));
    assert_eq!(r["instructions"], 24);
    assert_eq!(r["path_conditions"], json!({"Branch": 6}));
    assert_eq!(r["first_conditions"].as_array().unwrap().len(), 2);
    assert_eq!(r["differences"], 0);
    assert_eq!(r.as_object().unwrap().len(), 11);
    assert!(r.get("words").is_none());
    let compact = successful(run(&[
        "--format",
        "compact",
        "replay",
        "fixtures/factorial.toml",
        "-s",
        "n=5",
        "--words",
    ]));
    assert_eq!(compact.lines().count(), 1);
    let other: Value = serde_json::from_str(&compact).unwrap();
    assert_eq!(other["words"], r["outputs"]);
    assert_eq!(other["outputs"], r["outputs"]);
}

#[test]
fn inspect_previews_overrides_in_argument_order() {
    let r = json_output(&[
        "inspect",
        "checkout-capture",
        "-s",
        "credit=5",
        "-s",
        "order=@../fulfillment/orders/mixed.bin",
        "-s",
        "credit=0x400",
        "-s",
        "price[1]=27",
    ]);
    let order = &r["inputs"][0];
    assert_eq!(order["bytes"], 520);
    let words = &order["words"];
    assert_eq!(words[4]["name"], "credit");
    assert_eq!(words[4]["value"], 1024);
    assert_eq!(words[5]["value"], 1499);
    assert_eq!(words[10]["value"], 27);
    assert_eq!(words[10]["offset"], 80);
    assert_eq!(r["outputs"][0]["words"][6]["name"], "due");
    assert!(r["outputs"][0]["words"][6].get("value").is_none());
}

#[test]
fn short_names_can_use_a_different_directory() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let o = cli()
        .current_dir(std::env::temp_dir())
        .env("DEVIRT_FIXTURES", dir)
        .args(["inspect", "factorial"])
        .output()
        .unwrap();
    let r: Value = serde_json::from_str(&successful(o)).unwrap();
    assert_eq!(r["fixture"], "factorial");
}

#[test]
fn one_broken_manifest_does_not_hide_the_others() {
    let dir = std::env::temp_dir().join(format!("devirt-list-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures");
    let good = std::fs::read_to_string(path.join("factorial.toml"))
        .unwrap()
        .replace(
            "../../experiment/factorial",
            &path.join("../../experiment/factorial").to_string_lossy(),
        );
    std::fs::write(dir.join("valid.toml"), good).unwrap();
    std::fs::write(dir.join("broken.toml"), "oops").unwrap();
    let o = cli().arg("list").arg(&dir).output().unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(o.status.code(), Some(1));
    let r: Value = serde_json::from_slice(&o.stdout).unwrap();
    assert_eq!(r["invalid"], 1);
    assert_eq!(r["fixtures"][0]["id"], "broken");
    assert!(r["fixtures"][0]["error"].is_string());
    assert_eq!(r["fixtures"][1]["name"], "factorial");
}

#[test]
fn report_errors_do_not_contaminate_stdout() {
    for (arg, value, reason) in [
        ("--limit", "1", "no end after"),
        ("-s", "unknown=2", "devirt inspect"),
        ("-s", "n=@Cargo.toml", "longer"),
        ("-u", "missing", "available inputs"),
    ] {
        let o = run(&["replay", "factorial", arg, value, "--format", "compact"]);
        assert_eq!(o.status.code(), Some(1));
        assert!(o.stdout.is_empty());
        let error: Value = serde_json::from_slice(&o.stderr).unwrap();
        assert!(error["error"].as_str().unwrap().contains(reason), "{error}");
    }
}

#[test]
fn human_reports_cover_each_analysis() {
    for (command, heading) in [
        ("replay", "Outputs"),
        ("recover", "From loop head"),
        ("explore", "Decisions"),
        ("slice", "Retained instructions"),
        ("detect", "Primitives"),
        ("formula", "Contradictions"),
    ] {
        let text = successful(run(&[
            command,
            "factorial",
            "-s",
            "n=3",
            "--format",
            "text",
        ]));
        assert!(text.contains(heading), "{text}");
        assert!(!text.contains('\x1b'));
    }
    let html = successful(run(&[
        "replay",
        "factorial",
        "-s",
        "n=5",
        "--format",
        "html",
    ]));
    assert!(html.starts_with("<!doctype html>"));
    assert!(html.contains("<td>result</td><td>120</td>"));
    assert!(html.contains("default-src 'none'"));
    assert!(!html.contains("<script src"));
}

#[test]
fn a_reader_can_close_a_pipe_early() {
    let mut child = cli()
        .args(["inspect", "checkout-capture"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdout.take());
    successful(child.wait_with_output().unwrap());
}

#[test]
fn capture_rejects_an_output_that_would_replace_an_input() {
    let path = std::env::temp_dir().join(format!("devirt-input-{}", std::process::id()));
    std::fs::File::create_new(&path).unwrap();
    let o = cli()
        .arg("capture")
        .arg(&path)
        .args(["--at", "0", "--out"])
        .arg(&path)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    assert_eq!(o.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&o.stderr).contains("would overwrite"));
}

#[test]
fn replay_returns_typed_errors_and_leaves_the_fixture_reusable() {
    let mut f = Fixture::load(Path::new("fixtures/factorial.toml")).unwrap();
    f.set_word("n", 5).unwrap();
    let mut options = ReplayOptions {
        limit: 23,
        ..Default::default()
    };
    assert!(matches!(
        replay(&f, &options),
        Err(ReplayError::Limit { limit: 23, .. })
    ));
    options.limit = 24;
    options.unknown = vec!["n".into(), "n".into()];
    assert!(matches!(
        replay(&f, &options),
        Err(ReplayError::DuplicateInput(_))
    ));
    options.unknown.pop();
    let report = replay(&f, &options).unwrap();
    assert_eq!(report.outputs["result"], 120_u64.to_le_bytes());
    assert_eq!(report.words["result"], 120);
    assert!(report.formulas.contains_key("result"));
    assert_eq!(f.values(), [5]);
}

#[test]
fn invalid_values_leave_all_inputs_unchanged() {
    let path = Path::new("fixtures/factorial.toml");
    let mut m = Fixture::load(path).unwrap().manifest;
    let mut extra = m.input[0].clone();
    extra.name = "other".into();
    extra.reg = vec!["rsi".into()];
    extra.size = 2;
    m.input.push(extra);
    let mut f = Fixture::new(m, path).unwrap();
    f.try_set_values(&[5, 6]).unwrap();
    for invalid in [&[1][..], &[2, 3, 4], &[9, 65536]] {
        assert!(f.try_set_values(invalid).is_err());
        assert_eq!(f.values(), [5, 6]);
    }
    assert!(f.set_word("other", 65536).is_err());
    assert_eq!(f.values(), [5, 6]);
}

#[test]
fn named_words_and_raw_outputs_agree() {
    let mut f = Fixture::load(Path::new("fixtures/checkout-capture.toml")).unwrap();
    let before = f.values();
    f.set_word("credit", 0).unwrap();
    let mut expected = before;
    expected[4] = 0;
    assert_eq!(f.values(), expected);
    let result = replay(&f, &ReplayOptions::default()).unwrap();
    assert_eq!(result.words["due"], 9365);
    assert_eq!(result.outputs["quote"][48..], 9365_u64.to_le_bytes());
    let cli = json_output(&["replay", "checkout-capture", "-s", "credit=0", "--words"]);
    assert_eq!(
        cli["outputs"]["quote"],
        devirt::fixture::hex(&result.outputs["quote"])
    );
    assert_eq!(cli["words"], json!(result.words));
}
