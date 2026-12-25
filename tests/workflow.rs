//! Public CLI checks using synthetic ELF, PE and raw regions supplied over a pipe.
//! No catalog, saved trace, manifest, native execution or temporary source.

use devirt::capture::to_elf;
use devirt::fixture::load_pe;
use devirt::mem::{Image, PAGE, Prot, X86Mode};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::io::Write;
use std::process::{Command, Output, Stdio};

const ADDRESS: u64 = 0x18_000;
const ADD: &[u8] = &[
    0x48, 0x89, 0xf8, // mov rax, rdi
    0x48, 0x01, 0xf0, // add rax, rsi
    0x48, 0x89, 0x02, // mov [rdx], rax
    0x90,
];

fn command() -> Command {
    let mut cli = Command::new(env!("CARGO_BIN_EXE_devirt"));
    cli.env("DEVIRT_FIXTURES", "nonexistent-catalog");
    cli.env("NO_COLOR", "1");

    cli
}

fn elf(code: &[u8]) -> Vec<u8> {
    let mut image = Image::new();
    image.map_zero(ADDRESS, PAGE as u64, Prot::CODE);
    image.write(ADDRESS, code).unwrap();

    to_elf(&image, ADDRESS)
}

fn region(code: &[u8], args: &[&str]) -> Output {
    let stop = ADDRESS + code.len() as u64 - 1;

    image(&elf(code), stop, args)
}

fn image(bytes: &[u8], stop: u64, args: &[&str]) -> Output {
    stream(bytes, ADDRESS, stop, args)
}

fn stream(bytes: &[u8], start: u64, stop: u64, args: &[&str]) -> Output {
    let mut child = command()
        .args(["devirtualize", "-", "--start"])
        .arg(format!("{start:#x}"))
        .arg("--stop")
        .arg(stop.to_string())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    input.write_all(bytes).unwrap();
    drop(input);

    child.wait_with_output().unwrap()
}

fn sum(output: &str, extra: &[&str]) -> String {
    let mut args = vec![
        "--input",
        "first=rdi+rcx",
        "--input",
        "second=rsi",
        "--map",
        "0x58000:4096",
        "--register",
        "rdx=0x58000",
        "--output",
        output,
        "--set",
        "first=0xffffffffffffffff",
    ];
    args.extend_from_slice(extra);
    let response = region(ADD, &args);

    assert!(response.status.success(), "{response:?}");
    assert!(response.stderr.is_empty(), "{response:?}");

    String::from_utf8(response.stdout).unwrap()
}

#[test]
fn a_streamed_linux_image_can_supply_the_region_state_without_a_file() {
    let code = [
        0xb8, 41, 0, 0, 0, // mov eax, 41
        0x48, 0xff, 0xc0, // inc rax
        0x90,
    ];
    let bytes = elf(&code);
    let args = [
        "--capture",
        "--input",
        "initial=rax",
        "--output",
        "total=rax",
        "--check",
        "initial=91",
    ];
    let response = stream(&bytes, ADDRESS + 5, ADDRESS + 8, &args);

    assert!(response.status.success(), "{response:?}");

    let result: Value = serde_json::from_slice(&response.stdout).unwrap();
    let digest = format!("{:x}", Sha256::digest(&bytes));

    assert_eq!(result["startup"]["program_sha256"], digest);
    assert_eq!(result["startup"]["instructions"], 1);
    assert_eq!(result["inputs"][0]["value"], 41);
    assert_eq!(result["outputs"][0]["value"], 42);
    assert_eq!(result["checks"][0]["outputs"], json!([92]));
}

#[test]
fn the_image_and_guest_cannot_consume_the_same_stream() {
    let response = command()
        .args([
            "run",
            "-",
            "--layout",
            "unavailable",
            "--capture",
            "--stdin",
            "-",
        ])
        .output()
        .unwrap();
    let diagnostic = String::from_utf8(response.stderr).unwrap();

    assert_eq!(response.status.code(), Some(2));
    assert!(response.stdout.is_empty());
    assert!(diagnostic.contains("standard input"), "{diagnostic}");
}

#[test]
fn direct_input_and_every_verification_keep_exact_words_and_order() {
    let checks = [
        "--case",
        "second=21, first=4",
        "--check",
        "second=1",
        "--check",
        "first=9",
        "--check",
        "first=0x10000000000001,second=0x7",
        "--threads",
        "3",
    ];

    let text = sum("total=@0x58000", &checks);
    let result: Value = serde_json::from_str(&text).unwrap();
    let digest = format!("{:x}", Sha256::digest(elf(ADD)));

    assert_eq!(result["sha256"], digest);
    assert_eq!(
        result["setup"]["inputs"][0]["registers"],
        json!(["rdi", "rcx"])
    );
    assert_eq!(result["setup"]["outputs"][0]["address"], "0x58000");
    assert_eq!(result["setup"]["registers"]["rdx"], "0x58000");
    assert_eq!(result["setup"]["maps"][0]["bytes"], 4096);
    assert_eq!(result["coverage"], "all_words");
    assert_eq!(result["verified_runs"], 5);
    assert_eq!(result["outputs"][0]["value"], u64::MAX);
    assert_eq!(result["cases"][0]["outputs"], json!([25]));
    assert_eq!(result["checks"][0]["outputs"], json!([0]));
    assert_eq!(result["checks"][1]["outputs"], json!([9]));
    assert_eq!(
        result["checks"][2]["outputs"],
        json!([0x10_0000_0000_0008u64])
    );
    assert_eq!(
        result["transfers"][0]["values"][0]["dependencies"],
        json!(["first", "second"])
    );
}

#[test]
fn bit_checks_are_ordered_and_distinguish_observed_changes_from_expressions() {
    let code = [
        0x48, 0x89, 0xf8, // mov rax, rdi
        0x83, 0xe0, 1, // and eax, 1
        0x90,
    ];
    let mut args = vec![
        "--input",
        "first=rdi:1",
        "--input",
        "second=rcx:1",
        "--output",
        "parity=rax",
        "-s",
        "first=2",
        "--case",
        "first=3",
        "--check",
        "first=2",
        "--check",
        "first=3,second=5",
        "--check-bits",
        "second",
        "--check-bits",
        "first",
    ];
    let response = region(&code, &args);

    assert!(response.status.success(), "{response:?}");

    let result: Value = serde_json::from_slice(&response.stdout).unwrap();
    let effects = json!([
        {"input": "first", "checks": 8, "outputs": ["parity"]},
        {"input": "second", "checks": 8, "outputs": []}
    ]);

    assert_eq!(result["verified_runs"], 20);
    assert_eq!(result["checks"][2]["inputs"], json!([2, 1]));
    assert_eq!(result["checks"][9]["inputs"], json!([2, 128]));
    assert_eq!(result["checks"][10]["inputs"], json!([3, 0]));
    assert_eq!(result["checks"][17]["inputs"], json!([130, 0]));
    assert_eq!(result["effects"], effects);

    args.extend(["--format", "text"]);
    let response = region(&code, &args);
    let text = String::from_utf8(response.stdout).unwrap();

    assert!(text.contains("Single-input checks"), "{text}");
}

#[test]
fn a_bit_that_leaves_coverage_names_the_word_and_stops_the_export() {
    let code = [
        0x40, 0xf6, 0xc7, 0x80, // test dil, 128
        0x74, 3, // je end
        0x48, 0x89, 0xf8, // mov rax, rdi
        0x90,
    ];
    let args = [
        "--input",
        "direction=rdi:1",
        "--output",
        "selected=rax",
        "--strategy",
        "guarded",
        "--merge",
        "0",
        "--source",
        "--check-bits",
        "direction",
    ];
    let response = region(&code, &args);
    let diagnostic = String::from_utf8(response.stderr).unwrap();

    assert_eq!(response.status.code(), Some(1));
    assert!(response.stdout.is_empty());
    assert!(diagnostic.contains("direction"), "{diagnostic}");
    assert!(diagnostic.contains("bit 7"), "{diagnostic}");
}

#[test]
fn module_output_is_clean_and_the_local_report_escapes_guest_names() {
    let name = "</template><script>bad()</script>=@0x58000";
    let rust = sum(name, &["--source"]);
    let javascript = sum(name, &["--source", "--language", "js"]);
    let html = sum(name, &["--format", "html"]);

    assert!(rust.starts_with("// Recovered with devirt"));
    assert!(rust.contains("pub fn evaluate_named("));
    assert!(javascript.contains("export const {"));
    assert!(javascript.contains("evaluateNamed"));
    assert!(javascript.contains("function trace(input)"));
    assert!(html.contains("default-src 'none'"));
    assert!(html.contains("id=\"control-flow\""));
    assert!(html.contains("id=\"listing\""));
    assert!(html.contains("id=\"diagram\""));
    assert!(html.contains("id=\"flow-run\""));
    assert!(html.contains("id=\"workbench\""));
    assert!(html.contains("id=\"inspector\""));
    assert!(html.contains("id=\"trace-operands\""));
    assert!(html.contains("&lt;/template&gt;&lt;script&gt;bad()"));
    assert!(!html.contains("</template><script>bad()"));
    assert!(!html.contains("<script src"));
}

#[test]
fn a_joined_decision_is_readable_in_text_code_graph_and_checked_runs() {
    let code = [
        0x48, 0x89, 0xf8, // mov rax, rdi
        0x48, 0x83, 0xff, 9, // cmp rdi, 9
        0x72, 5, // jb end
        0xb8, 41, 0, 0, 0, // mov eax, 41
        0x90,
    ];
    let run = |extra: &[&str]| {
        let mut args = vec![
            "--input",
            "sample=rdi",
            "--output",
            "answer=rax",
            "--set",
            "sample=3",
            "--check",
            "sample=29",
        ];
        args.extend_from_slice(extra);
        let response = region(&code, &args);

        assert!(response.status.success(), "{response:?}");

        String::from_utf8(response.stdout).unwrap()
    };

    let text = run(&["--format", "text"]);
    let full = run(&["--format", "text", "--full"]);
    let listing = run(&["--flow"]);
    let graph = run(&["--cfg"]);
    let guest = run(&["--guest-cfg"]);
    let trace = run(&["--trace"]);
    let limited = run(&["--trace=1"]);
    let json: Value = serde_json::from_str(&run(&[])).unwrap();
    let flow = &json["flow"];

    assert!(text.contains("Recovered control flow"));
    assert!(text.find("if ").unwrap() < text.find("Instructions").unwrap());
    assert!(!text.contains("Block 0"));
    assert!(full.contains("Block 0"));
    assert!(listing.contains("if sample"), "{listing}");
    assert!(listing.contains("return"), "{listing}");
    assert!(!listing.contains("Instructions"));
    assert!(graph.starts_with("digraph recovered"));
    assert!(graph.contains("label=\"yes\""));
    assert!(graph.contains("label=\"no\""));
    assert!(guest.starts_with("digraph observed"));
    assert!(guest.contains("taken · 1×"), "{guest}");
    assert!(!guest.contains("fallthrough"), "{guest}");
    assert!(trace.contains("if sample"), "{trace}");
    assert!(trace.contains("return sample  →  3"), "{trace}");
    assert!(limited.contains("more steps"), "{limited}");
    assert!(!limited.contains("return sample"), "{limited}");
    assert_eq!(flow["code"], listing);
    assert_ne!(flow["counts"][0], flow["counts"][1]);
    assert_eq!(json["checks"][0]["outputs"], json!([41]));
}

#[test]
fn a_branch_before_a_shared_calculation_has_an_explicit_join() {
    let bytes = [
        0x48, 0x89, 0xf8, // mov rax, rdi
        0x40, 0xf6, 0xc7, 1, // test dil, 1
        0x74, 3, // jz multiply
        0x48, 0x31, 0xf0, // xor rax, rsi
        0x48, 0x6b, 0xc0, 5, // multiply: imul rax, rax, 5
        0x90,
    ];
    let response = region(
        &bytes,
        &[
            "--input",
            "first=rdi",
            "--input",
            "second=rsi",
            "--output",
            "answer=rax",
            "--set",
            "first=5",
            "--set",
            "second=7",
            "--check",
            "first=4",
        ],
    );

    assert!(response.status.success(), "{response:?}");

    let result: Value = serde_json::from_slice(&response.stdout).unwrap();
    let flow = &result["flow"];
    let code = flow["code"].as_str().unwrap();
    let nodes = flow["graph"]["nodes"].as_array().unwrap();
    let branch = nodes.iter().find(|node| node["kind"] == "branch");

    assert_eq!(result["outputs"][0]["value"], 10);
    assert_eq!(result["checks"][0]["outputs"], json!([20]));
    assert!(code.contains("if bit(first, 0)"), "{code}");
    assert!(!code.contains("select("), "{code}");
    assert_eq!(code.matches("* 5").count(), 1);
    assert_eq!(flow["counts"], json!([[[0, 1]], [[1, 0]]]));

    let paths = branch.unwrap()["edges"].as_array().unwrap();
    let destination = |edge: &Value| {
        let block = edge["target"].as_u64().unwrap() as usize;

        nodes[block]["edges"][0]["target"].as_u64().unwrap() as usize
    };
    let join = destination(&paths[0]);

    assert_eq!(destination(&paths[1]), join);
    assert!(nodes[join]["label"].as_str().unwrap().contains("* 5"));
}

#[test]
fn a_deep_transfer_exposes_only_the_observed_guest_graph() {
    let mut code = vec![0x48, 0x89, 0xf8]; // mov rax, rdi

    for k in 0..240 {
        code.extend([0x48, 0x6b, 0xc0, 3]); // imul rax, rax, 3
        code.extend([0x48, 0x83, 0xf0, k + 1]); // xor rax, imm8
    }

    code.push(0x90);
    let run = |extra: &[&str]| {
        let mut args = vec!["--input", "sample=rdi", "--output", "answer=rax"];
        args.extend_from_slice(extra);

        region(&code, &args)
    };
    let success = |extra: &[&str]| {
        let output = run(extra);

        assert!(output.status.success(), "{output:?}");

        String::from_utf8(output.stdout).unwrap()
    };
    let json: Value = serde_json::from_str(&success(&[])).unwrap();
    let flow = &json["flow"];

    assert_eq!(json["instructions"], 481);
    assert_eq!(flow["kind"], "observed");
    assert_eq!(flow["graph"]["instructions"], json["instructions"]);
    assert_eq!(flow["graph"]["blocks"][0]["instructions"], 481);
    assert_eq!(flow["code"], success(&["--flow"]));
    assert_eq!(success(&["--cfg"]), success(&["--guest-cfg"]));

    let html = success(&["--format", "html"]);
    let trace = run(&["--trace"]);

    assert!(html.contains("id=\"guest-flow\" open"));
    assert!(!html.contains("id=\"control-flow\""));
    assert!(!trace.status.success());
    assert!(trace.stdout.is_empty());
    assert!(String::from_utf8_lossy(&trace.stderr).contains("structuring budget"));
}

#[test]
fn large_text_reports_offer_full_detail_without_truncating_json() {
    let output = "buffer=@0x58000:129";
    let brief = sum(output, &["--format", "text"]);
    let full = sum(output, &["--format", "text", "--full"]);
    let data = sum(output, &["--format", "compact"]);
    let json: Value = serde_json::from_str(&data).unwrap();

    assert!(brief.contains("--full"));
    assert!(!brief.contains("buffer[128]"));
    assert!(full.contains("buffer[128]"));
    assert_eq!(json["outputs"].as_array().unwrap().len(), 17);
    assert_eq!(data.lines().count(), 1);
}

#[test]
fn a_missed_holdout_rejects_the_export_before_writing_any_bytes() {
    // When the argument is zero, bypass the copy into the output.
    let code = [0x48, 0x85, 0xff, 0x74, 3, 0x48, 0x89, 0xf8, 0x90];
    let mut args = vec![
        "--input",
        "value=rdi",
        "--output",
        "answer=rax",
        "--strategy",
        "guarded",
        "--merge",
        "0",
        "--check",
        "value=3",
        "--source",
    ];

    let failed = region(&code, &args);
    let reason = String::from_utf8(failed.stderr).unwrap();
    assert_eq!(failed.status.code(), Some(1));
    assert!(failed.stdout.is_empty());
    assert!(reason.contains("no matching path"), "{reason}");
    assert!(reason.contains("--check 1"), "{reason}");
    assert!(reason.contains("--case"), "{reason}");

    args.extend(["--case", "value=1"]);
    let covered = region(&code, &args);

    assert!(covered.status.success(), "{covered:?}");
    assert!(
        String::from_utf8(covered.stdout)
            .unwrap()
            .contains("pub fn evaluate(")
    );
}

#[test]
fn an_unsupported_extra_path_identifies_the_case_and_preserves_the_failure() {
    let code = [
        0x48, 0x83, 0xff, 2, // cmp rdi, 2
        0x72, 2, // jb end
        0x0f, 0x0b, // ud2
        0x90,
    ];
    let args = [
        "--input",
        "index=rdi",
        "--output",
        "value=rax",
        "--strategy",
        "guarded",
        "--merge",
        "0",
        "--case",
        "index=1",
        "--case",
        "index=2",
        "--source",
    ];
    let response = region(&code, &args);
    let diagnostic = String::from_utf8(response.stderr).unwrap();
    let address = format!("{:#x}", ADDRESS + 6);

    assert_eq!(response.status.code(), Some(1));
    assert!(response.stdout.is_empty());
    assert!(diagnostic.contains("--case 2"), "{diagnostic}");
    assert!(diagnostic.contains(&address), "{diagnostic}");
    assert!(diagnostic.contains("Trap"), "{diagnostic}");
}

#[test]
fn bad_combinations_and_budgets_fail_before_reading_any_image() {
    let cases: &[&[&str]] = &[
        &["--start", "0x20"],
        &["--map", "0x20:2"],
        &["--data", "0x18000=0x100:1"],
        &["--raw-base", "12"],
        &["--capture"],
        &["--stdin", "unavailable"],
        &["--start", "0", "--stop", "4", "--output", "value=rax+rcx"],
        &["--start", "0", "--stop", "4", "--output", "value=rax:9"],
        &["--source", "--format", "json"],
        &["--flow", "--format", "html"],
        &["--flow", "--cfg"],
        &["--flow", "--source"],
        &["--cfg", "--full"],
        &["--guest-cfg", "--cfg"],
        &["--guest-cfg", "--source"],
        &["--trace", "--full"],
        &["--trace=0"],
        &["--language", "javascript"],
        &["--limit", "0"],
        &["--paths", "0"],
        &["--path-limit", "0"],
        &["--threads", "0"],
        &["--case", "x=4,"],
    ];

    for args in cases {
        let response = command()
            .args(["run", "missing"])
            .args(*args)
            .output()
            .unwrap();

        assert_eq!(response.status.code(), Some(2), "{args:?} {response:?}");
        assert!(response.stdout.is_empty(), "{args:?}");
    }
}

#[test]
fn malformed_inputs_are_diagnosed_before_startup() {
    let target = "missing-startup-image";
    let arguments = [
        "run",
        target,
        "--start",
        "0x10000",
        "--stop",
        "0x10004",
        "--input",
        "index=rdi:1",
        "--output",
        "value=rax",
        "--capture",
        "--format",
        "compact",
    ];

    for (option, value, reason) in [
        ("--set", "other=4", "no input"),
        ("--set", "index=@Cargo.toml", "longer"),
        ("--case", "index=0x100", "--case 1"),
        ("--check", "index=256", "--check 1"),
        ("--check-bits", "absent", "no input word"),
        ("--range", "index=2..=256", "8-bit range"),
        ("--range", "other=0..=1", "no input word"),
        ("--input", "copy=rdi", "an input twice"),
    ] {
        let output = command()
            .args(arguments)
            .args([option, value])
            .output()
            .unwrap();
        let report: Value = serde_json::from_slice(&output.stderr).unwrap();
        let message = report["error"].as_str().unwrap();

        assert_eq!(output.status.code(), Some(1), "{report}");
        assert!(output.stdout.is_empty());
        assert!(message.contains(reason), "{option} {value}: {message}");
        assert!(!message.contains(target), "{message}");
    }
}

/// One executable PE section with an uninitialized tail. Leave the data
/// directories empty because the region is independent of Windows startup.
fn pe(code: &[u8]) -> Vec<u8> {
    pe_image(code, X86Mode::Long)
}

fn pe_image(code: &[u8], mode: X86Mode) -> Vec<u8> {
    let (machine, magic, size): (u16, u16, u16) = match mode {
        X86Mode::I386 => (0x14c, 0x10b, 224),
        X86Mode::Long => (0x8664, 0x20b, 240),
    };
    let table = 0x98 + usize::from(size);
    let mut image = vec![0; 1024];
    image[..2].copy_from_slice(b"MZ");
    image[0x3c..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    image[0x80..0x84].copy_from_slice(b"PE\0\0");
    image[0x84..0x86].copy_from_slice(&machine.to_le_bytes());
    image[0x86..0x88].copy_from_slice(&1u16.to_le_bytes());
    image[0x94..0x96].copy_from_slice(&size.to_le_bytes());

    let optional = &mut image[0x98..table];
    optional[..2].copy_from_slice(&magic.to_le_bytes());
    optional[16..20].copy_from_slice(&0x8000u32.to_le_bytes());
    match mode {
        X86Mode::I386 => optional[28..32].copy_from_slice(&0x10000u32.to_le_bytes()),
        X86Mode::Long => optional[24..32].copy_from_slice(&0x10000u64.to_le_bytes()),
    }
    optional[32..36].copy_from_slice(&4096u32.to_le_bytes());
    optional[36..40].copy_from_slice(&512u32.to_le_bytes());
    optional[56..60].copy_from_slice(&0x9000u32.to_le_bytes());
    optional[60..64].copy_from_slice(&512u32.to_le_bytes());

    let section = &mut image[table..table + 40];
    section[..5].copy_from_slice(b".text");
    section[8..12].copy_from_slice(&872u32.to_le_bytes());
    section[12..16].copy_from_slice(&0x8000u32.to_le_bytes());
    section[16..20].copy_from_slice(&512u32.to_le_bytes());
    section[20..24].copy_from_slice(&512u32.to_le_bytes());
    section[36..40].copy_from_slice(&0x6000_0020u32.to_le_bytes());
    image[512..512 + code.len()].copy_from_slice(code);

    image
}

#[test]
fn pe32_loop_wraps_at_32_bits_and_reads_memory() {
    let code = [
        0x03, 0x06, // add eax, [esi]
        0x40, // inc eax
        0x49, // dec ecx
        0x75, 0xfc, // jnz inc
        0x90,
    ];
    let args = [
        "--map",
        "0x58000:4096",
        "--register",
        "esi=0x58010",
        "--register",
        "ecx=3",
        "--data",
        "0x58010=7:4",
        "--input",
        "x=eax",
        "--output",
        "sum=eax",
        "--check",
        "x=0xffffffff",
    ];
    let bytes = pe_image(&code, X86Mode::I386);
    let result = image(&bytes, ADDRESS + 6, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();

    assert_eq!(report["outputs"][0]["value"], 10);
    assert_eq!(report["checks"][0]["outputs"], json!([9]));
}

#[test]
fn pe32_call_pushes_four_bytes_and_restores_esp() {
    let code = [
        0xe8, 1, 0, 0, 0,    // call function
        0x90, // stop
        0x03, 0x04, 0x24, // add eax, [esp]
        0xc3, // ret
    ];
    let args = [
        "--map",
        "0x58000:4096",
        "--register",
        "rsp=0x59000",
        "--input",
        "x=rax:4",
        "--output",
        "sum=rax:4",
        "--output",
        "stack=rsp:4",
        "--check",
        "x=7",
    ];
    let bytes = pe_image(&code, X86Mode::I386);
    let result = image(&bytes, ADDRESS + 5, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();

    assert_eq!(
        report["checks"][0]["outputs"],
        json!([ADDRESS + 12, 0x59000])
    );
}

#[test]
fn pe32_pseudocode_uses_the_recovered_input() {
    let bytes = pe_image(&[0x40, 0x90], X86Mode::I386);
    let args = ["--input", "x=eax", "--output", "sum=eax", "--pseudocode"];
    let result = image(&bytes, ADDRESS + 1, &args);

    assert!(result.status.success(), "{result:?}");
    let code = String::from_utf8(result.stdout).unwrap();

    assert!(code.contains("return") && code.contains('x'), "{code}");
    assert!(!code.contains("Instructions"), "{code}");
}

#[test]
fn pe32_reports_invalid_registers_before_execution() {
    let bytes = pe_image(&[0x40, 0x90], X86Mode::I386);

    for (place, reason) in [
        ("y=eax:8", "at most 4 bytes"),
        ("y=rax", "at most 4 bytes"),
        ("y=r8:4", "unavailable"),
    ] {
        let result = image(&bytes, ADDRESS + 1, &["--output", place]);
        let error = String::from_utf8(result.stderr).unwrap();

        assert!(!result.status.success());
        assert!(error.contains(reason), "{error}");
    }
}

#[test]
fn pe32_rejects_mismatched_headers_and_address_overflow() {
    let mut bytes = pe_image(&[0x90], X86Mode::I386);
    let mut loaded = load_pe(&bytes).unwrap();

    assert_eq!(loaded.mode(), X86Mode::I386);
    assert!(loaded.try_map_zero(1 << 32, 1, Prot::DATA).is_err());

    bytes[0x98 + 28..0x98 + 32].copy_from_slice(&0xffff_f000u32.to_le_bytes());
    assert!(load_pe(&bytes).err().unwrap().contains("address space"));

    bytes[0x84..0x86].copy_from_slice(&0x8664u16.to_le_bytes());
    assert!(load_pe(&bytes).err().unwrap().contains("matching headers"));
}

#[test]
fn pe_and_headerless_code_share_the_elf_workflow() {
    // Load a word at a supplied pointer and add an argument.
    let code = [0x48, 0x8b, 0x06, 0x48, 0x01, 0xf8, 0x90];
    let mut args = vec![
        "--map",
        "0x58000:4096",
        "--register",
        "rsi=0x58010",
        "--data",
        "0x58010=0x2a:2",
        "--input",
        "offset=rdi",
        "--output",
        "total=rax",
        "--check",
        "offset=0x1234",
    ];
    let stop = ADDRESS + code.len() as u64 - 1;
    let native = region(&code, &args);
    let windows = image(&pe(&code), stop, &args);
    args.extend(["--raw-base", "0x18000"]);
    let flat = image(&code, stop, &args);

    for result in [native, windows, flat] {
        assert!(result.status.success(), "{result:?}");
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();

        assert_eq!(report["outputs"][0]["value"], 42);
        assert_eq!(report["checks"][0]["outputs"], json!([0x125e]));
        assert_eq!(report["setup"]["patches"][0]["bytes"], "2a00");
    }
}

#[test]
fn pe_sections_validate_extent_and_keep_their_own_permissions() {
    let mut bytes = pe(&[0x90]);
    let loaded = load_pe(&bytes).unwrap();

    assert_eq!(loaded.prot(0x10000), Some(Prot::READ));
    assert_eq!(loaded.prot(ADDRESS), Some(Prot::CODE));
    assert_eq!(loaded.read(ADDRESS + 516, 4), Some(vec![0; 4]));
    assert!(load_pe(&bytes[..1000]).is_err());

    let beyond_image = 0xa000u32;
    bytes[0x194..0x198].copy_from_slice(&beyond_image.to_le_bytes());

    assert!(load_pe(&bytes).is_err());
}
