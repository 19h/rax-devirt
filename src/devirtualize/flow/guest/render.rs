//! Report the concrete guest graph separately from the recovered algorithm.

use super::{BasicBlock, GuestGraph, Kind};
use std::fmt::Write;

impl Kind {
    fn name(self) -> &'static str {
        match self {
            Self::Next => "next",
            Self::Jump => "jump",
            Self::Taken => "taken",
            Self::Fallthrough => "fallthrough",
            Self::SameTarget => "same target",
            Self::Indirect => "indirect jump",
            Self::Call => "call",
            Self::Return => "return",
        }
    }

    fn color(self) -> &'static str {
        match self {
            Self::Taken => "#007669",
            Self::Fallthrough => "#b45309",
            Self::Call => "#165d99",
            Self::Return => "#6557ad",
            _ => "#475569",
        }
    }
}

impl BasicBlock {
    fn observed(&self, direction: Kind) -> bool {
        self.exits.iter().any(|edge| edge.kind == direction)
    }

    fn label(&self) -> String {
        let start = self.first_pc;
        let end = self.last_pc;
        let mut label = if start == end {
            format!("{start:#x}")
        } else {
            format!("{start:#x} – {end:#x}")
        };

        if let Some(predicate) = &self.predicate {
            write!(label, "\\nif {predicate}").expect("writing to a string");
        }

        let instructions = self.instructions;
        let visits = self.visits;
        write!(label, "\\n{instructions} insn · {visits}×").expect("writing to a string");

        label
    }
}

impl GuestGraph {
    /// Write every observed basic block as DOT, using distinct nodes for
    /// code versions even when they have the same guest address.
    pub fn dot(&self) -> String {
        let mut out = String::from(
            r##"digraph observed {
  graph [label="Guest control flow · seed only", labelloc=t, fontname="sans-serif"]
  node [shape=box, style="rounded,filled", fillcolor="#f1f5f9", fontname="monospace", fontsize=11]
  edge [fontname="sans-serif", fontsize=10]
"##,
        );
        let start = self.start;
        let stop = self.stop;
        let first = if self.blocks.is_empty() { "stop" } else { "b0" };
        writeln!(out, "  entry [shape=oval, label=\"Start {start:#x}\"]").unwrap();
        writeln!(out, "  stop [shape=oval, label=\"Stop {stop:#x}\"]").unwrap();
        writeln!(out, "  entry -> {first}").unwrap();

        for (index, block) in self.blocks.iter().enumerate() {
            let label = block.label();
            let color = match block.exits.len() {
                1 => "#f1f5f9",
                _ => "#fff1cc",
            };

            writeln!(out, "  b{index} [label=\"{label}\", fillcolor=\"{color}\"]").unwrap();

            for edge in &block.exits {
                let target = match edge.target {
                    Some(target) => format!("b{target}"),
                    None => "stop".into(),
                };
                let color = edge.kind.color();
                let action = edge.kind.name();
                let count = edge.visits;
                let label = format!("{action} · {count}×");

                writeln!(
                    out,
                    "  b{index} -> {target} [label=\"{label}\", color=\"{color}\", fontcolor=\"{color}\"]"
                )
                .unwrap();
            }
        }

        out.push_str("}\n");

        out
    }
}

impl GuestGraph {
    /// A complete label listing of the observed basic blocks, in order of
    /// first execution. Counts refer to traversals of an edge by the seed.
    pub fn listing(&self) -> String {
        let processor = self.family.name();
        let mut out = format!("# Observed {processor} control flow for the seed only\n");
        let start = self.start;
        let stop = self.stop;
        writeln!(out, "entry {start:#x}").unwrap();

        for (index, block) in self.blocks.iter().enumerate() {
            let from = block.first_pc;
            let to = block.last_pc;
            let count = block.visits;
            let range = if from == to {
                format!("{from:#x}")
            } else {
                format!("{from:#x} … {to:#x}")
            };
            writeln!(out, "\nB{index}  {range}  ({count}×)").unwrap();

            for edge in &block.exits {
                let target = match edge.target {
                    Some(target) => format!("B{target}"),
                    None => "stop".into(),
                };
                let action = match (&block.predicate, edge.kind) {
                    (Some(test), Kind::Taken) => format!("if {test}"),
                    (Some(test), Kind::Fallthrough) => format!("if !({test})"),
                    _ => edge.kind.name().to_owned(),
                };
                let visits = edge.visits;
                writeln!(out, "    {action} → {target}  ({visits}×)").unwrap();
            }
        }

        writeln!(out, "\nstop {stop:#x}").unwrap();

        out
    }

    /// Show the busiest conditional transfers with both outcomes recorded.
    /// Prioritize any branch whose address also appears in a recovered guard.
    pub fn overview(&self, guarded: &std::collections::BTreeSet<u64>, limit: usize) -> String {
        let mut decisions = Vec::new();

        for (index, block) in self.blocks.iter().enumerate() {
            let watched = guarded.contains(&block.last_pc);
            let taken = block.observed(Kind::Taken);
            let fell_through = block.observed(Kind::Fallthrough);

            if block.predicate.is_none() || !(taken || fell_through) {
                continue;
            }

            if watched || (taken && fell_through) {
                decisions.push((!watched, std::cmp::Reverse(block.visits), index));
            }
        }

        let start = self.start;
        let stop = self.stop;
        let total = self.blocks.len();
        let mut out = format!("entry {start:#x} → stop {stop:#x}  ·  {total} observed blocks\n");

        if decisions.is_empty() {
            out.push_str("\nFirst observed blocks\n");

            for (index, block) in self.blocks.iter().take(limit).enumerate() {
                let from = block.first_pc;

                for edge in block.exits.iter().take(3) {
                    let action = edge.kind.name();
                    let destination = self.destination(index, edge.target);
                    writeln!(out, "{from:#x}  {action} → {destination}").unwrap();
                }
            }

            return out;
        }

        decisions.sort_unstable();
        decisions.truncate(limit);
        decisions.sort_by_key(|&(_, _, index)| index);
        out.push_str("\nSelected branches in order of first execution\n");

        for (_, _, index) in decisions {
            let block = &self.blocks[index];
            let test = block.predicate.as_deref().expect("conditional site");
            let pc = block.last_pc;
            let yes = self.outcome(index, Kind::Taken);
            let no = self.outcome(index, Kind::Fallthrough);

            writeln!(out, "{pc:#x}  if {test} → {yes}  else → {no}").unwrap();
        }

        out
    }

    /// One arm can reach several code versions at the same address.
    fn outcome(&self, from: usize, direction: Kind) -> String {
        let edges: Vec<_> = self.blocks[from]
            .exits
            .iter()
            .filter(|edge| edge.kind == direction)
            .collect();

        if edges.is_empty() {
            return "unseen".into();
        }

        let mut choices = Vec::new();

        for edge in &edges {
            let mut target = self.destination(from, edge.target);

            if edges.len() > 1
                && let Some(id) = edge.target
            {
                write!(target, " B{id}").unwrap();
            }

            choices.push(format!("{target} ({}×)", edge.visits));
        }

        choices.join(", ")
    }

    fn destination(&self, from: usize, target: Option<usize>) -> String {
        match target {
            None => "stop".into(),
            Some(index) if index == from => "repeat".into(),
            Some(index) => format!("{:#x}", self.blocks[index].first_pc),
        }
    }
}
