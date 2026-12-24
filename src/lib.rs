//! Recover computations from protected x86-64 code.
//!
//! RAX executes the code and lifts each instruction to SMIR. This crate turns
//! SMIR into a small closed instruction set, runs that beside RAX to check it,
//! builds expressions from it and proves statements about them with z3.
//!
//! `DESIGN.md` states the contracts between the modules.

pub mod capture;
pub mod cpu;
pub mod detect;
pub mod divide;
pub mod exec;
pub mod explore;
pub mod fixture;
pub mod formula;
pub mod general;
pub mod lift;
pub mod lockstep;
pub mod loops;
pub mod machine;
pub mod mem;
pub mod micro;
pub mod model;
pub mod rules;
pub mod segment;
pub mod show;
pub mod slice;
pub mod smt;
pub mod summary;
pub mod term;
pub mod word;
