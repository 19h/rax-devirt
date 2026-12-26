//! Public CLI checks using synthetic ELF, PE and raw regions supplied over a pipe.
//! No catalog, saved trace, manifest, native execution or temporary source.

use devirt::capture::to_elf;
use devirt::fixture::load_pe;
use devirt::mem::{Image, Isa, PAGE, Prot};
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
    pe_image(code, Isa::X86_64)
}

fn pe_image(code: &[u8], isa: Isa) -> Vec<u8> {
    let (machine, magic, size): (u16, u16, u16) = match isa {
        Isa::I386 => (0x14c, 0x10b, 224),
        Isa::X86_64 => (0x8664, 0x20b, 240),
        Isa::Aarch64 => (0xaa64, 0x20b, 240),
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
    match isa {
        Isa::I386 => optional[28..32].copy_from_slice(&0x10000u32.to_le_bytes()),
        Isa::X86_64 | Isa::Aarch64 => {
            optional[24..32].copy_from_slice(&0x10000u64.to_le_bytes());
        }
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
    let bytes = pe_image(&code, Isa::I386);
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
    let bytes = pe_image(&code, Isa::I386);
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
    let bytes = pe_image(&[0x40, 0x90], Isa::I386);
    let args = ["--input", "x=eax", "--output", "sum=eax", "--pseudocode"];
    let result = image(&bytes, ADDRESS + 1, &args);

    assert!(result.status.success(), "{result:?}");
    let code = String::from_utf8(result.stdout).unwrap();

    assert!(code.contains("return") && code.contains('x'), "{code}");
    assert!(!code.contains("Instructions"), "{code}");
}

#[test]
fn pe32_reports_invalid_registers_before_execution() {
    let bytes = pe_image(&[0x40, 0x90], Isa::I386);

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
    let mut bytes = pe_image(&[0x90], Isa::I386);
    let mut loaded = load_pe(&bytes).unwrap();

    assert_eq!(loaded.isa(), Isa::I386);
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

fn words(code: &[u32]) -> Vec<u8> {
    code.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// One executable arm64 segment at [`ADDRESS`].
fn macho(code: &[u8]) -> Vec<u8> {
    const CONTENTS: u64 = 0x1000;
    let page = PAGE as u64;
    // The header: magic, processor, variant, program, commands and their size.
    let mut image = words(&[0xfeed_facf, 0x100_000c, 0, 2, 1, 72, 0, 0]);
    // LC_SEGMENT_64 with an empty name.
    image.extend(words(&[0x19, 72, 0, 0, 0, 0]));
    for number in [ADDRESS, page, CONTENTS, page] {
        image.extend(number.to_le_bytes());
    }
    // Both protections allow to read and execute.
    image.extend(words(&[5, 5, 0, 0]));
    image.resize(CONTENTS as usize, 0);
    image.extend(code);
    image.resize((CONTENTS + page) as usize, 0);

    image
}

#[test]
fn aarch64_code_has_the_same_workflow_in_every_format() {
    // Load a word at a supplied pointer and add an argument.
    let code = words(&[
        0xf940_0022, // ldr x2, [x1]
        0x8b00_0040, // add x0, x2, x0
        0xd503_201f, // nop
    ]);
    let args = [
        "--map",
        "0x58000:4096",
        "--register",
        "x1=0x58010",
        "--data",
        "0x58010=0x2a:2",
        "--input",
        "offset=x0",
        "--output",
        "total=x0",
        "--check",
        "offset=0x1234",
    ];
    let flat_args = [&args[..], &["--raw-base", "0x18000", "--arch", "aarch64"]].concat();
    let mut linux = Image::for_isa(Isa::Aarch64);
    linux.map_zero(ADDRESS, PAGE as u64, Prot::CODE);
    linux.write(ADDRESS, &code).unwrap();

    for (format, bytes, args) in [
        ("ELF", to_elf(&linux, ADDRESS), &args[..]),
        ("PE", pe_image(&code, Isa::Aarch64), &args),
        ("Mach-O", macho(&code), &args),
        ("flat", code, &flat_args),
    ] {
        let result = image(&bytes, ADDRESS + 8, args);

        assert!(result.status.success(), "{format}: {result:?}");
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(report["outputs"][0]["value"], 42, "{format}");
        assert_eq!(report["checks"][0]["outputs"], json!([0x125e]), "{format}");
        assert_eq!(report["setup"]["architecture"], "aarch64", "{format}");
        assert_eq!(report["setup"]["nzcv"], "0x0", "{format}");
        assert!(report["setup"]["rflags"].is_null(), "{format}");
    }
}

/// The names for halves of registers and for x29 and x30, and the carry.
#[test]
fn aarch64_registers_and_flags_can_be_set() {
    let code = words(&[
        0x1a1e_0000, // adc w0, w0, w30
        0x8b00_03bd, // add x29, x29, x0
        0xd503_201f, // nop
    ]);
    let args = [
        "--raw-base",
        "0x18000",
        "--arch",
        "aarch64",
        "--nzcv",
        "0x20000000",
        "--register",
        "lr=5",
        "--register",
        "fp=0x100",
        "--input",
        "x=w0",
        "--output",
        "sum=w0",
        "--output",
        "frame=fp",
        "--check",
        "x=0xffffffff",
    ];

    let result = image(&code, ADDRESS + 8, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["outputs"][0]["value"], 6);
    assert_eq!(report["outputs"][0]["bits"], 32);
    assert_eq!(report["checks"][0]["outputs"], json!([5, 0x105]));
    let setup = &report["setup"];
    assert_eq!(setup["nzcv"], "0x20000000");
    assert_eq!(setup["registers"], json!({"x29": "0x100", "x30": "0x5"}));
}

#[test]
fn options_have_to_fit_the_processor() {
    let nop = words(&[0xd503_201f, 0xd503_201f]);
    let flat = ["--raw-base", "0x18000", "--arch", "aarch64"];
    let result = |args: &[&str]| image(&nop, ADDRESS + 4, args);

    for args in [
        &["--output", "y=x0", "--arch", "aarch64"][..],
        &["--output", "y=x0", "--rflags", "2", "--nzcv", "0"],
        &["--output", "y=x0", "--raw-base", "0", "--arch", "arm"],
        &["--output", "y=w31"],
    ] {
        assert_eq!(result(args).status.code(), Some(2), "{args:?}");
    }

    for (args, reason) in [
        (&["--output", "y=x0", "--rflags", "2"][..], "needs nzcv"),
        (&["--output", "y=x0", "--nzcv", "1"], "does not allow: 0x1"),
        (&["--output", "y=rax"], "rax is not a register of aarch64"),
        (
            &["--output", "y=x0", "--register", "rdi=1"],
            "rdi is not a register of aarch64",
        ),
    ] {
        let result = result(&[&flat, args].concat());
        let error = String::from_utf8(result.stderr).unwrap();

        assert_eq!(result.status.code(), Some(1), "{args:?}");
        assert!(error.contains(reason), "{error}");
    }

    // And x86 has none of what is for AArch64.
    for (args, reason) in [
        (["--output", "y=rax", "--nzcv", "0"], "needs rflags"),
        (
            ["--output", "y=x0", "--rflags", "2"],
            "x0 is not a register",
        ),
    ] {
        let result = region(&[0x90, 0x90], &args);
        let error = String::from_utf8(result.stderr).unwrap();

        assert_eq!(result.status.code(), Some(1), "{args:?}");
        assert!(error.contains(reason), "{error}");
    }
    let result = region(&[0x90, 0x90], &["--output", "y=rax"]);
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert!(report["setup"]["architecture"].is_null());
    assert_eq!(report["setup"]["rflags"], "0x2");
}

/// Run AArch64 code without a file format. It stops at its last instruction.
fn arm(code: &[u32], args: &[&str]) -> Output {
    let stop = ADDRESS + 4 * (code.len() as u64 - 1);
    let flat = ["--raw-base", "0x18000", "--arch", "aarch64"];

    image(&words(code), stop, &[&flat, args].concat())
}

/// A register or a place in memory can hold a floating-point number. JSON has
/// its bits, and text has both.
#[test]
fn floating_point_numbers_are_read_and_written() {
    let code = [
        0xfd40_0021, // ldr d1, [x1]
        0x1e61_0800, // fmul d0, d0, d1
        0x1e62_4002, // fcvt s2, d0
        0x1e63_c003, // fcvt h3, d0
        0xd503_201f, // nop
    ];
    let args = [
        "--map",
        "0x58000:4096",
        "--register",
        "x1=0x58010",
        "--data",
        "0x58010=1.25:f64",
        "--input",
        "price=d0",
        "--output",
        "total=d0",
        "--output",
        "narrow=s2",
        "--output",
        "half=h3",
        "--check",
        "price=-0.1",
        "--check",
        "price=0x4004000000000000",
    ];
    let result = arm(&code, &[&args[..], &["--set", "price=2.5"]].concat());

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let outputs = |total: f64, half: u16| {
        let narrow = (total as f32).to_bits();

        json!([total.to_bits(), narrow, half])
    };
    let seed: Vec<_> = (0..3)
        .map(|n| report["outputs"][n]["value"].clone())
        .collect();

    assert_eq!(json!(seed), outputs(3.125, 0x4240));
    assert_eq!(report["checks"][0]["outputs"], outputs(-0.125, 0xb000));
    assert_eq!(report["checks"][1]["outputs"], outputs(3.125, 0x4240));

    for (n, (bits, format)) in [(64, "f64"), (32, "f32"), (16, "f16")].iter().enumerate() {
        assert_eq!(report["outputs"][n]["bits"], *bits);
        assert_eq!(report["outputs"][n]["format"], *format);
    }

    let text_args = ["--set", "price=2.5", "--format", "text"];
    let result = arm(&code, &[&args[..], &text_args].concat());
    let text = String::from_utf8(result.stdout).unwrap();

    for part in [
        "total = f64_mul(price, 1.25)",
        &format!("{} = 3.125", 3.125f64.to_bits()),
        &format!("{} = 3.125", 3.125f32.to_bits()),
        "16960 = 3.125",
        &format!("price = {} = -0.1", (-0.1f64).to_bits()),
    ] {
        assert!(text.contains(part), "no {part:?} in {text}");
    }
}

/// A number with a point needs a place that holds a floating-point number.
#[test]
fn a_floating_point_number_needs_a_place_for_one() {
    let code = [
        0x1e61_0800, // fmul d0, d0, d1
        0xd503_201f, // nop
    ];
    let args = [
        "--input", "price=d0", "--input", "count=x0", "--output", "y=d0",
    ];
    let result = |more: &[&str]| arm(&code, &[&args, more].concat());

    for more in [
        ["--set", "price=1.5q"],
        ["--set", "price=nan"],
        ["--data", "0x58010=1.25"],
        ["--data", "0x58010=1.25:8"],
        ["--output", "z=s0:8"],
        ["--output", "z=d0:f80"],
    ] {
        assert_eq!(result(&more).status.code(), Some(2), "{more:?}");
    }

    let result = result(&["--set", "count=1.5"]);
    let error = String::from_utf8(result.stderr).unwrap();

    assert_eq!(result.status.code(), Some(1));
    assert!(error.contains("\"count\" is an integer"), "{error}");
}

/// The same instructions round as FPCR says, and FPSR has the exceptions.
#[test]
fn rounding_and_exceptions_are_part_of_the_state() {
    const INEXACT: u64 = 1 << 4;
    let code = [
        0x1e61_1800, // fdiv d0, d0, d1
        0xd53b_4420, // mrs x0, fpsr
        0xd503_201f, // nop
    ];
    let args = [
        "--input",
        "a=d0",
        "--input",
        "b=d1",
        "--output",
        "ratio=d0",
        "--output",
        "status=x0",
        "--set",
        "a=1.0",
        "--set",
        "b=3.0",
        "--check",
        "b=4.0",
    ];
    let third = (1.0f64 / 3.0).to_bits();

    for (control, ratio) in [("0x0", third), ("0x400000", third + 1), ("0x800000", third)] {
        let register = format!("fpcr={control}");
        let result = arm(&code, &[&args[..], &["--register", &register]].concat());

        assert!(result.status.success(), "{result:?}");
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        let exact = json!([0.25f64.to_bits(), 0]);

        assert_eq!(report["outputs"][0]["value"], ratio, "{control}");
        assert_eq!(report["outputs"][1]["value"], INEXACT, "{control}");
        assert_eq!(report["checks"][0]["outputs"], exact, "{control}");
        assert_eq!(report["coverage"], "all_words", "{control}");
    }
}

/// The exceptions of every turn go to FPSR. As nobody reads it, the loop is
/// about the numbers only.
#[test]
fn a_loop_with_floating_point_is_recovered() {
    let code = [
        0x9100_0408, // add x8, x0, #1
        0x1e6e_1001, // fmov d1, #1.0
        0x1e61_0801, // fmul d1, d0, d1
        0xd100_0508, // sub x8, x8, #1
        0xf100_051f, // cmp x8, #1
        0x54ff_ffac, // b.gt fmul
        0x4ea1_1c20, // mov v0.16b, v1.16b
        0xd503_201f, // nop
    ];
    let args = [
        "--input",
        "base=d0",
        "--input",
        "count=x0",
        "--output",
        "result=d0",
        "--set",
        "base=1.5",
        "--set",
        "count=3",
        "--check",
        "base=0.1,count=300",
    ];
    let result = arm(&code, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let power = (0..300).fold(1.0, |power, _| 0.1f64 * power);
    let code = report["flow"]["code"].as_str().unwrap();

    assert_eq!(report["coverage"], "all_words");
    assert_eq!(report["outputs"][0]["value"], 3.375f64.to_bits());
    assert_eq!(report["checks"][0]["outputs"], json!([power.to_bits()]));
    assert!(code.contains("while "), "{code}");
    assert!(code.contains("= f64_mul(base, "), "{code}");
}

/// The first round of the example in FIPS 197, appendix B, whose key is added
/// already.
#[test]
fn a_round_of_aes_is_shown_by_name() {
    let code = [
        0x4e28_4820, // aese v0.16b, v1.16b
        0x4e28_6800, // aesmc v0.16b, v0.16b
        0xd503_201f, // nop
    ];
    let args = [
        "--input",
        "low=v0.0",
        "--input",
        "high=v0.1",
        "--output",
        "low=v0.0",
        "--output",
        "high=v0.1",
        "--set",
        "low=0x2be2f4a0bee33d19",
        "--set",
        "high=0x0848f8e92a8dc69a",
    ];
    let result = arm(&code, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    let code = report["flow"]["code"].as_str().unwrap();

    assert_eq!(report["coverage"], "all_words");
    assert_eq!(report["outputs"][0]["value"], 0x9a19_cbe0_e581_6604_u64);
    assert_eq!(report["outputs"][1]["value"], 0x4c26_0628_7ad3_f848_u64);
    assert_eq!(code.matches("aes_mix(aes_substitute(").count(), 4, "{code}");
}

/// A sum that does not fit is the nearest number that does, and FPSR says so.
#[test]
fn saturation_is_part_of_the_state() {
    const SATURATED: u64 = 1 << 27;
    let code = [
        0x5ea1_0c00, // sqadd s0, s0, s1
        0xd53b_4420, // mrs x0, fpsr
        0xd503_201f, // nop
    ];
    let args = [
        "--input",
        "a=v0.0",
        "--input",
        "b=v1.0",
        "--output",
        "sum=v0.0",
        "--output",
        "status=x0",
        "--set",
        "a=0x7ffffff0",
        "--set",
        "b=15",
        "--check",
        "b=16",
        "--check",
        "a=0x80000000,b=0xffffffff",
    ];
    let result = arm(&code, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();

    assert_eq!(report["coverage"], "all_words");
    assert_eq!(report["outputs"][0]["value"], 0x7fff_ffff);
    assert_eq!(report["outputs"][1]["value"], 0);
    assert_eq!(
        report["checks"][0]["outputs"],
        json!([0x7fff_ffff, SATURATED])
    );
    assert_eq!(
        report["checks"][1]["outputs"],
        json!([0x8000_0000_u64, SATURATED])
    );
}

/// Both significands are arbitrary, but their numbers are in [1, 2).
/// The product followed by a square root used to exhaust the Z3 work limit.
#[test]
fn complete_search_bounds_double_arithmetic() {
    for (operation, threshold) in [
        (0x1e61_0802, "v3.0=0x3ff0000000000000"),
        (0x1e61_1802, "v3.0=0x3fe6a09e667f3bcc"),
    ] {
        let code = [
            0x9240_cc00, // and x0, x0, #0xfffffffffffff
            0xb24c_2400, // orr x0, x0, #0x3ff0000000000000
            0x9e67_0000, // fmov d0, x0
            0x9240_cc21, // and x1, x1, #0xfffffffffffff
            0xb24c_2421, // orr x1, x1, #0x3ff0000000000000
            0x9e67_0021, // fmov d1, x1
            operation,   // fmul or fdiv d2, d0, d1
            0x1e61_c042, // fsqrt d2, d2
            0x1e63_2040, // fcmp d2, d3
            0x5400_004a, // b.ge end
            0xd280_0025, // mov x5, #1
            0xd503_201f,
        ];
        let args = [
            "--input",
            "x=x0",
            "--input",
            "z=x1",
            "--register",
            threshold,
            "--output",
            "y=x5",
            "--merge",
            "0",
            "--strategy",
            "complete",
            "--check",
            "x=0,z=0xffffffffffffffff",
        ];

        let result = arm(&code, &args);

        assert!(result.status.success(), "{operation:#x}: {result:?}");
        let report: Value = serde_json::from_slice(&result.stdout).unwrap();
        assert_eq!(report["coverage"], "all_words");
        assert_eq!(report["checks"][0]["outputs"], json!([0]));
    }
}

#[test]
fn complete_search_bounds_widening_product_and_unsigned_quotient() {
    let code = [
        0x9ba1_7c04, // umull x4, w0, w1
        0xb200_0042, // orr x2, x2, #0x100000001
        0x9ac2_0884, // udiv x4, x4, x2
        0xeb03_009f, // cmp x4, x3
        0x5400_0049, // b.ls end
        0xd280_0025, // mov x5, #1
        0xd503_201f,
    ];
    let args = [
        "--input",
        "x=x0",
        "--input",
        "y=x1",
        "--input",
        "z=x2",
        "--register",
        "x3=0xfffffffd", // floor((2^32 - 1)^2 / (2^32 + 1))
        "--output",
        "flag=x5",
        "--merge",
        "0",
        "--strategy",
        "complete",
        "--check",
        "x=0xffffffff,y=0xffffffff,z=0",
    ];

    let result = arm(&code, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["coverage"], "all_words");
    assert_eq!(report["checks"][0]["outputs"], json!([0]));
}

#[test]
fn sve_predicates_merge_only_selected_lanes() {
    let code = [
        0x0480_0440, // add z0.s, p1/m, z0.s, z2.s
        0x04bf_5823, // rdsvl x3, #1
        0xd503_201f,
    ];
    let args = [
        "--input",
        "x=z0.0",
        "--register",
        "p1=1",
        "--register",
        "z2.0=0x100000002",
        "--output",
        "result=v0.0",
        "--output",
        "bytes=x3",
        "--check",
        "x=0x5ffffffff",
    ];

    let result = arm(&code, &args);

    assert!(result.status.success(), "{result:?}");
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["checks"][0]["outputs"], json!([0x500000001_u64, 16]));
}

/// Instructions that are not modelled stop the run and are named.
#[test]
fn unsupported_aarch64_instructions_are_refused() {
    for instruction in [
        0x0414_0000, // reserved byte-width SVE division
        0xcec0_8800, // reserved adjacent to SM4E
        0x9180_4000, // reserved ADDG field
        0x9ac2_3020, // pacga x0, x1, x2, without a key
        0xd503_21fe, // invalid HINT destination
        0xd400_0001, // svc #0
        0x0000_0000, // udf #0
    ] {
        let result = arm(&[instruction, 0xd503_201f], &["--output", "y=x0"]);
        let error = String::from_utf8(result.stderr).unwrap();

        assert_eq!(result.status.code(), Some(1), "{instruction:08x}");
        assert!(result.stdout.is_empty(), "{instruction:08x}");
        assert!(error.contains("0x18000"), "{error}");
    }
}

/// ARM64EC and ARM64X have code for two processors. The load configuration
/// points to where each part is.
#[test]
fn pe_images_for_two_processors_are_refused() {
    const DIRECTORIES: usize = 0x98 + 108;
    const LOAD_CONFIGURATION: usize = 10;
    const SECTION: usize = 512;
    const AT: usize = 0x40;
    let entry = DIRECTORIES + 4 + 8 * LOAD_CONFIGURATION;

    for isa in [Isa::X86_64, Isa::Aarch64] {
        let mut bytes = pe_image(&[], isa);
        let mut put = |at: usize, value: u32| {
            bytes[at..at + 4].copy_from_slice(&value.to_le_bytes());
        };
        put(DIRECTORIES, 16);
        put(entry, 0x8000 + AT as u32);
        put(entry + 4, 0x140);
        put(SECTION + AT, 0x140);

        assert_eq!(load_pe(&bytes).unwrap().isa(), isa);

        let metadata = SECTION + AT + 0xc8;
        bytes[metadata..metadata + 8].copy_from_slice(&0x1_8000u64.to_le_bytes());

        let error = load_pe(&bytes).err().unwrap();
        assert!(error.contains("ARM64EC"), "{error}");

        // An older, shorter configuration has something else there.
        bytes[SECTION + AT] = 0xc8;
        bytes[SECTION + AT + 1] = 0;
        assert_eq!(load_pe(&bytes).unwrap().isa(), isa);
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
