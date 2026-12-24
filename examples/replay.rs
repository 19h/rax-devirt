//! Run the same captured order twice with different credit.
//!
//! `cargo run --example replay -- fixtures/checkout-capture.toml`

use devirt::{Fixture, ReplayOptions, replay};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args_os().nth(1).ok_or("supply a manifest")?;
    let mut fixture = Fixture::load(Path::new(&path))?;
    let options = ReplayOptions::default();
    for credit in [1200, 0] {
        fixture.set_word("credit", credit)?;
        let result = replay(&fixture, &options)?;
        let due = result.words.get("due").ok_or("missing output 'due'")?;
        println!("credit={credit} due={due} steps={}", result.instructions);
    }
    Ok(())
}
