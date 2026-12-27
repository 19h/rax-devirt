//! Recover computations from protected x86 and AArch64 code.
//!
//! This is the implementation supplement to the article [Devirtualization: Start
//! from the answer](https://stack.int.mov/start-from-the-answer/), which explains
//! the method.
//!
//! RAX executes the code and lifts each instruction to SMIR. This crate turns
//! SMIR into a small closed instruction set, runs that beside RAX to check it,
//! builds expressions from it and proves statements about them with z3.
//!
//! Start with [`Fixture`] and [`devirtualize()`] to recover, check and export a
//! reusable [`devirtualize::Program`]. Use [`replay()`] for one checked run,
//! [`lockstep::Lockstep`] for per-instruction access, [`model::recover`] for a
//! model of a loop, or [`formula::Formula`] to check a path on other inputs.
//! [`capture::Capture`] runs a Linux or macOS program to the start of a region,
//! for code that the program unpacks first.
//!
//! ```
//! use devirt::{Fixture, ReplayOptions, replay};
//! use std::path::Path;
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let mut fixture = Fixture::load(Path::new("fixtures/checkout-capture.toml"))?;
//! fixture.set_word("credit", 0)?;
//! let result = replay(&fixture, &ReplayOptions::default())?;
//! println!("Amount due: {}", result.words["due"]);
//! # Ok(())
//! # }
//! ```
//!
//! `DESIGN.md` states the contracts between the modules.

pub use devirtualize::devirtualize;
pub use fixture::Fixture;
pub use replay::{ReplayError, ReplayOptions, ReplayReport, replay};

pub mod capture;
pub mod cpu;
pub mod decimal;
pub mod detect;
pub mod devirtualize;
pub mod divide;
pub mod environment;
pub mod exec;
pub mod explore;
pub mod fixture;
pub mod float;
pub mod formula;
pub mod general;
pub mod lift;
pub mod lockstep;
pub mod loops;
pub mod machine;
pub mod mem;
pub mod micro;
pub mod model;
pub mod polynomial;
pub mod replay;
pub mod rules;
pub mod segment;
pub mod show;
pub mod signature;
pub mod slice;
pub mod smt;
pub mod summary;
pub mod term;
pub mod word;
