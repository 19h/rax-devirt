//! End-to-end regressions for the pinned round. Keep expected observations
//! here so the experiments must rediscover them from the guest on each run.

use super::{Experiment, Result, reference_round};
use serde_json::{Value, json};

#[test]
fn every_selector_boundary_reaches_the_predicted_branch() -> Result<()> {
    let fixture = reference_round()?;
    let report = Experiment::Routing.run(&fixture)?;
    let decisions = report["tests"].as_array().expect("selector decisions");
    let trials = report["trials"].as_array().expect("selector probes");

    let pivots: Vec<_> = decisions
        .iter()
        .filter(|test| test["relation"] == "unsigned_less")
        .map(|test| &test["pivot"])
        .collect();

    let expected = json!(["0x82dff2a8", "0x2e130080", "0x45fa3718"]);

    assert_eq!(json!(pivots), expected);
    assert_eq!(decisions.last().unwrap()["pivot"], "0x3497e2e9");
    assert_eq!(trials.len(), 14);

    for trial in trials {
        assert_eq!(trial["matched"], true, "{trial}");
        assert_eq!(trial["wrong_words"], json!([]), "{trial}");
        assert_eq!(trial["changed"], trial["selector"] != report["reference"]);
    }

    Ok(())
}

#[test]
fn guest_byte_choices_match_the_intermediate_stores() -> Result<()> {
    let fixture = reference_round()?;
    let live = Experiment::Live { checks: 4 }.run(&fixture)?;
    let masks = Experiment::Masks.run(&fixture)?;

    assert_eq!(live["gathered"], 405);
    assert_eq!(live["path_sources"], 404);
    assert_eq!(live["outside_path"], json!([3157]));
    assert_eq!(live["outputs"][1], json!(["word", "g3157"]));

    check_replays(&live["checks"]);
    check_comparisons(&masks);

    let high = relative_words(&masks, 1218);
    let low = relative_words(&masks, 1223);
    let choices: Vec<_> = high
        .iter()
        .zip(&low)
        .map(|(upper, lower)| 3 ^ upper ^ lower)
        .collect();

    assert_eq!(choices, [0, 1, 3, 2, 0, 1, 2, 3]);

    let models = live["checks"]["models"].as_array().unwrap();

    for (cell, input, order) in [(21135, "a4", &choices[..4]), (21151, "a5", &choices[4..])] {
        let row = models.iter().find(|row| row["cell"] == cell).unwrap();
        let stores = row["stores"].as_array().unwrap();
        let mut mask = 0u32;

        assert_eq!(row["model"]["formula"]["input"], input);
        assert_eq!(stores.len(), order.len());

        for (store, &byte) in stores.iter().zip(order) {
            mask |= 0xff << (byte * 8);

            assert_eq!(store["input_mask"], format!("{mask:#010x}"), "{cell}");
            assert_eq!(store["calibration_wrong"], 0, "{cell}");
            assert_eq!(store["held_out_wrong"], 0, "{cell}");
        }
    }

    Ok(())
}

fn check_replays(checks: &Value) {
    let runs = checks["runs"].as_array().unwrap();
    let models = checks["models"].as_array().unwrap();
    let loaders = models
        .iter()
        .filter(|row| row["loader"].is_number())
        .count();

    assert_eq!(runs.len(), 12);
    assert_eq!(checks["calibration_including_baseline"], 9);
    assert_eq!(checks["held_out"], 4);
    assert_eq!(checks["new_sites"], json!([]));
    assert_eq!(loaders, 13);
    assert_eq!(models.len(), 21);

    for run in runs {
        assert_eq!(run["same_caller_path"], true, "{run}");
        assert_eq!(run["same_caller_addresses"], true, "{run}");
        assert_eq!(run["same_functions"], true, "{run}");
        assert_eq!(run["same_gathers"], true, "{run}");
    }

    for row in models {
        assert!(row["model"].is_object(), "{row}");
        assert_eq!(row["wrong"], json!([]), "{row}");
    }
}

fn check_comparisons(report: &Value) {
    let mut equalities = 0;
    let mut carries = 0;

    for block in report["blocks"].as_array().unwrap() {
        let count = block["calls"].as_array().unwrap().len();
        let validation = if block["validation"].is_object() {
            equalities += count;

            assert_eq!(block["left_wrong"], json!([]), "{block}");
            assert_eq!(block["right_wrong"], json!([]), "{block}");

            &block["validation"]
        } else {
            carries += count;

            &block["carry"]
        };

        assert_eq!(validation["recorded_wrong"], json!([]), "{block}");
        assert_eq!(validation["fresh_wrong"], 0, "{block}");
    }

    assert_eq!(equalities, 197);
    assert_eq!(carries, 7);
}

fn relative_words(report: &Value, first: usize) -> Vec<u32> {
    let block = report["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .find(|row| row["calls"][0] == first)
        .expect("recorded equality block");

    block["validation"]["differences"]
        .as_array()
        .unwrap()
        .iter()
        .map(|word| {
            let digits = word.as_str().unwrap().trim_start_matches("0x");

            u32::from_str_radix(digits, 16).unwrap()
        })
        .collect()
}
