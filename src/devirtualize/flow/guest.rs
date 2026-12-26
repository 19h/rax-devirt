//! Observed guest control flow for a concrete seed. Every edge records a
//! transition that actually ran. An unseen target says nothing about reachability.

mod record;
mod render;

use crate::devirtualize::{Error, Options, Recovery, recover_with};
use crate::micro::Family;
use crate::{Fixture, ReplayError, ReplayOptions, replay};
use record::Recorder;
use serde::Serialize;

/// Execution evidence for the prepared seed. Each basic block has a stable
/// index in order of first execution. An empty region has no blocks.
#[derive(Debug, Serialize)]
pub struct GuestGraph {
    /// Reports name it unless it is x86.
    #[serde(rename = "architecture", skip_serializing_if = "is_x86")]
    pub family: Family,
    pub start: u64,
    pub stop: u64,
    pub instructions: u64,
    pub blocks: Vec<BasicBlock>,
}

fn is_x86(family: &Family) -> bool {
    *family == Family::X86
}

/// A maximal single-entry run of consecutive instructions. A new branch
/// into the middle of an earlier run splits the block for every visit.
#[derive(Debug, Serialize)]
pub struct BasicBlock {
    pub first_pc: u64,
    pub last_pc: u64,
    pub instructions: usize,
    pub visits: u64,
    /// Flag predicate at the last instruction when available.
    pub predicate: Option<String>,
    pub exits: Vec<Transition>,
}

/// One observed exit. A missing target denotes the region's exclusive stop.
#[derive(Debug, Serialize)]
pub struct Transition {
    pub kind: Kind,
    pub target: Option<usize>,
    pub visits: u64,
}

/// A branch with identical destinations has no observable direction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Next,
    Jump,
    Taken,
    Fallthrough,
    SameTarget,
    Indirect,
    Call,
    Return,
}

/// When to record a graph during the seed's verification replay.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capture {
    /// Record every seed, including those with a structured representation.
    Always,
    /// Record only when the program exceeds the structuring budget.
    WhenLarge,
}

/// Recover a program and optionally collect its seed graph in the same
/// checked execution. Cases and checks never add edges to the seed graph.
pub fn recover(
    fixture: &Fixture,
    options: &Options,
    capture: Capture,
) -> Result<(Recovery, Option<GuestGraph>), Error> {
    let mut guest = None;
    let recovery = recover_with(fixture, options, |program| {
        if capture == Capture::WhenLarge && super::build::fits(program) {
            return program.check(fixture, 0);
        }

        let mut trace = Recorder::default();
        let sample = program.check_with(fixture, 0, |micro, machine| {
            trace.visit(micro, machine.cpu.pc);
        })?;
        guest = Some(trace.graph(fixture, sample.instructions));

        Ok(sample)
    })?;

    Ok((recovery, guest))
}

/// Collect a basic-block graph during checked replay. Only a complete,
/// audited run yields a graph. No untaken branch edges are added.
pub fn observe(fixture: &Fixture, limit: u64) -> Result<GuestGraph, ReplayError> {
    let options = ReplayOptions {
        limit,
        ..ReplayOptions::default()
    };
    let mut trace = Recorder::default();
    let report = replay::watch(fixture, &options, |micro, machine| {
        trace.visit(micro, machine.cpu.pc);
    })?;

    Ok(trace.graph(fixture, report.instructions))
}

impl Recorder {
    fn graph(self, fixture: &Fixture, instructions: u64) -> GuestGraph {
        GuestGraph {
            family: fixture.cpu.family,
            start: fixture.manifest.start,
            stop: fixture.manifest.stop,
            instructions,
            blocks: self.finish(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::tests::{CODE, program};

    #[test]
    fn a_late_back_edge_splits_the_first_run_and_counts_every_visit() {
        let bytes = [
            0x31, 0xc0, // xor eax, eax
            0xff, 0xc0, // inc eax
            0x48, 0xff, 0xcf, // dec rdi
            0x75, 0xf9, // jne inc
            0x90,
        ];
        let fixture = program(&bytes, 5);
        let graph = observe(&fixture, 16).unwrap();
        let body = &graph.blocks[1];
        let taken = &body.exits[0];
        let fallthrough = &body.exits[1];

        assert_eq!(graph.instructions, 16);
        assert_eq!(graph.blocks.len(), 2);
        assert_eq!(graph.blocks[0].instructions, 1);
        assert_eq!(body.first_pc, CODE + 2);
        assert_eq!(body.last_pc, CODE + 7);
        assert_eq!(body.instructions, 3);
        assert_eq!(body.visits, 5);
        assert_eq!(body.predicate.as_deref(), Some("!ZF"));
        assert_eq!(taken.kind, Kind::Taken);
        assert_eq!(taken.target, Some(1));
        assert_eq!(taken.visits, 4);
        assert_eq!(fallthrough.kind, Kind::Fallthrough);
        assert_eq!(fallthrough.target, None);
        assert_eq!(fallthrough.visits, 1);
        assert!(graph.dot().contains("b1 -> b1"));

        let short = observe(&fixture, 15);

        assert!(matches!(short, Err(ReplayError::Limit { .. })));
    }

    #[test]
    fn seed_capture_excludes_checks_and_keeps_code_versions_separate() {
        let bytes = [
            0x48, 0x85, 0xff, // test rdi, rdi
            0x74, 3, // je end
            0x48, 0x89, 0xf8, // mov rax, rdi
            0x90,
        ];
        let fixture = program(&bytes, 7);
        let options = Options {
            checks: vec![vec![0]],
            ..Options::default()
        };
        let (recovered, graph) = recover(&fixture, &options, Capture::Always).unwrap();
        let mut graph = graph.unwrap();

        assert_eq!(graph.instructions, recovered.sample.instructions);
        assert_eq!(graph.instructions, 3);
        assert_eq!(recovered.checks[0].instructions, 2);
        assert_eq!(graph.blocks[0].exits.len(), 1);
        assert_eq!(graph.blocks[0].exits[0].kind, Kind::Fallthrough);

        let (_, optional) = recover(&fixture, &options, Capture::WhenLarge).unwrap();

        assert!(optional.is_none());

        // A second version at the same PC does not imply a taken branch.
        graph.blocks.push(BasicBlock {
            first_pc: CODE + 5,
            last_pc: CODE + 5,
            instructions: 1,
            visits: 3,
            predicate: None,
            exits: Vec::new(),
        });
        graph.blocks[0].exits.push(Transition {
            kind: Kind::Fallthrough,
            target: Some(2),
            visits: 3,
        });
        let guarded = [CODE + 3].into_iter().collect();
        let overview = graph.overview(&guarded, 10);

        assert!(overview.contains("→ unseen"), "{overview}");
        assert!(overview.contains("B1 (1×)"), "{overview}");
        assert!(overview.contains("B2 (3×)"), "{overview}");
    }

    #[test]
    fn identical_branch_targets_have_no_observable_direction() {
        let bytes = [
            0x48, 0x85, 0xff, // test rdi, rdi
            0x74, 0, // je next
            0x90,
        ];
        let graph = observe(&program(&bytes, 0), 2).unwrap();
        let guarded = [CODE + 3].into_iter().collect();
        let overview = graph.overview(&guarded, 10);

        assert_eq!(graph.blocks[0].exits[0].kind, Kind::SameTarget);
        assert!(overview.contains("same target"));
        assert!(!overview.contains("if ZF"));
    }

    #[test]
    fn an_unobserved_edge_is_absent_and_a_call_keeps_its_return() {
        let bytes = [
            0x48, 0x85, 0xff, // test rdi, rdi
            0x74, 11, // je end
            0xe8, 2, 0, 0, 0, // call function
            0xeb, 4, // jmp end
            0x48, 0x89, 0xf8, // function: mov rax, rdi
            0xc3, // ret
            0x90,
        ];
        let skipped = observe(&program(&bytes, 0), 10).unwrap();
        let called = observe(&program(&bytes, 1), 10).unwrap();

        assert_eq!(skipped.blocks.len(), 1);
        assert_eq!(skipped.blocks[0].exits.len(), 1);
        assert_eq!(skipped.blocks[0].exits[0].kind, Kind::Taken);
        assert_eq!(called.blocks.len(), 4);
        assert_eq!(called.blocks[0].exits[0].kind, Kind::Fallthrough);
        assert_eq!(called.blocks[1].exits[0].kind, Kind::Call);
        assert_eq!(called.blocks[2].exits[0].kind, Kind::Return);
        assert_eq!(called.blocks[3].exits[0].kind, Kind::Jump);
    }
}
