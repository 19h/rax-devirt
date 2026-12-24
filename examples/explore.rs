//! How to use the library: recover a program and print its paths.
//!
//! `cargo run --example explore -- fixtures/fibonacci-ret.toml n=10`

use devirt::fixture::Fixture;
use devirt::model::{Options, Origin, recover};
use devirt::show;
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [manifest, sample] = &args[..] else {
        return Err("usage: explore MANIFEST INPUT=VALUE".into());
    };
    let (name, value) = sample.split_once('=').ok_or("expected INPUT=VALUE")?;
    let mut fixture = Fixture::load(Path::new(manifest))?;
    fixture.set(name, value.parse()?)?;
    let model = recover(&fixture, &Options::default())?;
    for from in [Origin::Start, Origin::Head] {
        for path in model.paths(from) {
            println!("{from:?} to {:?}, {} instructions", path.to, path.steps);
            println!("  if {}", show::line(&model.graph, path.taken));
            for &value in &path.values {
                println!("  {}", show::line(&model.graph, value));
            }
        }
    }
    Ok(())
}
