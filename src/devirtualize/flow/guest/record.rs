//! Aggregate the trace as it executes. Memory depends on distinct instructions
//! and edges, independent of how often the seed takes a loop.

use super::{BasicBlock, Kind, Transition};
use crate::micro::{Flow, Micro, Transfer, Uop};
use crate::word::{BinOp, UnOp};
use rustc_hash::FxHashMap;

/// The same address can be executed with different bytes. The next visit,
/// rather than the previous instruction's predicted PC, identifies the target.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct Instruction {
    pc: u64,
    bytes: [u8; 15],
    length: u8,
}

#[derive(Default)]
struct Site {
    pc: u64,
    visits: u64,
    predicate: Option<String>,
    exits: Vec<Transition>,
}

#[derive(Default)]
pub(super) struct Recorder {
    indices: FxHashMap<Instruction, usize>,
    sites: Vec<Site>,
    previous: Option<(usize, Kind)>,
}

impl Kind {
    fn observed(micro: &Micro, next_pc: u64) -> Self {
        if micro.is_call {
            return Self::Call;
        }

        match micro.flow {
            Flow::Next => Self::Next,
            Flow::Jump { .. } => Self::Jump,
            Flow::Branch { taken, .. } if taken == micro.next_pc() => Self::SameTarget,
            Flow::Branch { taken, .. } if taken == next_pc => Self::Taken,
            Flow::Branch { .. } => Self::Fallthrough,
            Flow::Indirect { kind, .. } => match kind {
                Transfer::Call => Self::Call,
                Transfer::Return => Self::Return,
                Transfer::Jump => Self::Indirect,
            },
        }
    }
}

/// Read the already lifted flag operations. An unfamiliar predicate stays
/// unnamed even though the transition itself was observed.
fn predicate(micro: &Micro) -> Option<String> {
    let Flow::Branch { cond, .. } = micro.flow else {
        return None;
    };
    let mut terms = vec![None; micro.tmps as usize];

    for &operation in &micro.ops {
        let term = |index: u16| terms[index as usize].as_deref();
        let (output, text) = match operation {
            Uop::GetFlag { dst, flag } => (dst, format!("{flag:?}").to_ascii_uppercase()),
            Uop::Un {
                op: UnOp::Not,
                w: 1,
                dst,
                a,
            } => (dst, format!("!{}", term(a)?)),
            Uop::Bin {
                op,
                w: 1,
                dst,
                a,
                b,
            } => {
                let symbol = match op {
                    BinOp::And => "&&",
                    BinOp::Or => "||",
                    BinOp::Xor => "!=",
                    BinOp::Eq => "==",
                    _ => return None,
                };
                let left = term(a)?;
                let right = term(b)?;

                (dst, format!("({left} {symbol} {right})"))
            }
            _ => continue,
        };
        terms[output as usize] = Some(text);
    }

    terms[cond as usize].take()
}

impl Recorder {
    pub fn visit(&mut self, micro: &Micro, next_pc: u64) {
        let mut bytes = [0; 15];
        bytes[..micro.code().len()].copy_from_slice(micro.code());
        let key = Instruction {
            pc: micro.pc,
            bytes,
            length: micro.len,
        };
        let index = *self.indices.entry(key).or_insert_with(|| {
            let index = self.sites.len();
            self.sites.push(Site {
                pc: micro.pc,
                predicate: predicate(micro),
                ..Site::default()
            });

            index
        });

        self.sites[index].visits += 1;
        self.connect(Some(index));
        self.previous = Some((index, Kind::observed(micro, next_pc)));
    }

    fn connect(&mut self, target: Option<usize>) {
        let Some((source, kind)) = self.previous else {
            return;
        };

        let exits = &mut self.sites[source].exits;
        let existing = exits
            .iter_mut()
            .find(|edge| edge.kind == kind && edge.target == target);

        if let Some(edge) = existing {
            edge.visits += 1;
        } else {
            exits.push(Transition {
                kind,
                target,
                visits: 1,
            });
        }
    }

    fn leaders(&self) -> Vec<bool> {
        let mut incoming = vec![0; self.sites.len()];
        let mut leaders = vec![false; self.sites.len()];

        if let Some(entry) = leaders.first_mut() {
            *entry = true;
        }

        for site in &self.sites {
            for edge in &site.exits {
                if let Some(target) = edge.target {
                    incoming[target] += 1;
                    leaders[target] |=
                        edge.kind != Kind::Next || site.exits.len() != 1 || incoming[target] > 1;
                }
            }
        }

        leaders
    }

    pub fn finish(mut self) -> Vec<BasicBlock> {
        self.connect(None);
        let leaders = self.leaders();
        let mut mapping = vec![usize::MAX; self.sites.len()];
        let mut blocks = Vec::new();

        for (start, &leader) in leaders.iter().enumerate() {
            if !leader {
                continue;
            }

            let mut last = start;
            let mut instructions = 1;
            mapping[start] = blocks.len();

            while let [edge] = self.sites[last].exits.as_slice()
                && edge.kind == Kind::Next
                && let Some(next) = edge.target
                && !leaders[next]
            {
                mapping[next] = blocks.len();
                instructions += 1;
                last = next;
            }

            blocks.push(BasicBlock {
                first_pc: self.sites[start].pc,
                last_pc: self.sites[last].pc,
                instructions,
                visits: self.sites[start].visits,
                predicate: self.sites[last].predicate.take(),
                exits: std::mem::take(&mut self.sites[last].exits),
            });
        }

        for block in &mut blocks {
            for exit in &mut block.exits {
                exit.target = exit.target.map(|site| mapping[site]);
            }
        }

        blocks
    }
}
