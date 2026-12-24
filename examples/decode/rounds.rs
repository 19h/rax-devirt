//! Compare complete guest executions with new arguments, including the table
//! behind the fixture's null pointers. Never substitute a recorded call.

use super::masks::Readers;
use super::reader::{Observation, Side};
use super::{
    Call, GATHER, GatherMode, Number, PAIR0, Rax, Recording, Result, Rng, SPREAD, WALK, in_rax,
    parallel,
};
use devirt::fixture::Fixture;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Inputs = [u32; 2];

struct Snapshot {
    inputs: Inputs,
    steps: u64,
    path: Vec<u64>,
    addresses: Vec<(bool, u64, u8)>,
    functions: Vec<u64>,
    gathers: Vec<u64>,
    loaders: BTreeMap<usize, Number>,
    cells: BTreeMap<usize, Number>,
    versions: BTreeMap<usize, Vec<Number>>,
}

impl Snapshot {
    fn capture(fixture: &Fixture, recording: &mut Recording, inputs: Inputs) -> Result<Self> {
        let table = fixture
            .manifest
            .map
            .iter()
            .find(|region| region.start == 0)
            .ok_or("missing low table mapping")?;

        let memory = recording.run.machine.mem.read(0, table.len as usize)?;
        let mut cells = BTreeMap::new();

        let (entries, remainder) = memory.as_chunks::<12>();

        if !remainder.is_empty() {
            return Err("partial table entry at end of mapping".into());
        }

        for (index, cell) in entries.iter().enumerate() {
            if cell.iter().any(|&byte| byte != 0) {
                let mut bytes = [0; 16];
                bytes[..12].copy_from_slice(cell);

                cells.insert(index, Number::from_le_bytes(bytes));
            }
        }

        let addresses = recording
            .accesses
            .iter()
            .map(|(_, access)| (access.write, access.addr, access.size))
            .collect();

        let calls = &recording.calls;
        let mut loaders = BTreeMap::new();

        for (index, [spread, encode, walk]) in calls.array_windows().enumerate() {
            if spread.f != SPREAD || encode.f != super::ENCODE || walk.f != WALK {
                continue;
            }

            if spread.out == encode.b && encode.out == walk.a {
                loaders.insert(index, walk.out);
            }
        }

        let gathers = calls
            .iter()
            .filter(|call| call.f == GATHER)
            .map(|call| call.rax)
            .collect();

        Ok(Self {
            inputs,
            steps: recording.run.machine.step,
            path: recording.caller_path.clone(),
            addresses,
            functions: calls.iter().map(|call| call.f).collect(),
            gathers,
            loaders,
            cells,
            versions: versions(recording, table.len),
        })
    }

    fn replay(fixture: &Fixture, inputs: Inputs) -> Result<Self> {
        let mut variant = fixture.clone();

        for ((name, _), value) in PAIR0.into_iter().zip(inputs) {
            variant.set_word(name, u64::from(value))?;
        }

        let mut recording = Recording::capture(&variant, GatherMode::Concrete)?;
        recording.run.compare_memory()?;

        Self::capture(&variant, &mut recording, inputs)
    }

    fn compare(&self, baseline: &Self) -> Value {
        json!({
            "inputs": self.inputs,
            "steps": self.steps,
            "same_caller_path": self.path == baseline.path,
            "same_caller_addresses": self.addresses == baseline.addresses,
            "same_functions": self.functions == baseline.functions,
            "same_gathers": self.gathers == baseline.gathers,
            "changed_cells": changed(&self.cells, &baseline.cells),
            "changed_loaders": changed(&self.loaders, &baseline.loaders),
        })
    }
}

/// Join the partial stores of a single guest copy at a primitive boundary.
/// The low mapping starts zeroed. Leave a separate version after every copy.
fn versions(recording: &Recording, limit: u64) -> BTreeMap<usize, Vec<Number>> {
    let mut history = BTreeMap::<usize, Vec<Number>>::new();
    let mut latest = BTreeMap::new();

    for &(completed, access) in &recording.accesses {
        if !access.write || access.addr >= limit {
            continue;
        }

        let bytes = access.value.to_le_bytes();

        for (offset, &byte) in bytes[..access.size as usize].iter().enumerate() {
            let address = access.addr as usize + offset;
            let index = address / 12;
            let shift = 8 * (address % 12);
            let versions = history.entry(index).or_default();

            if latest.insert(index, completed) != Some(completed) {
                let previous = versions.last().copied().unwrap_or_default();

                versions.push(previous);
            }

            let word = versions.last_mut().expect("store has a version");

            *word = (*word & !(0xff << shift)) | (Number::from(byte) << shift);
        }
    }

    history
}

fn changed(now: &BTreeMap<usize, Number>, baseline: &BTreeMap<usize, Number>) -> BTreeSet<usize> {
    now.keys()
        .chain(baseline.keys())
        .copied()
        .filter(|index| now.get(index) != baseline.get(index))
        .collect()
}

/// The first two cases isolate the inputs. The alternating patterns help
/// distinguish where a carry crosses each bit of an unknown addend.
fn calibration([a4, a5]: Inputs) -> [Inputs; 8] {
    [
        [0, a5],
        [a4, 0],
        [u32::MAX, 1],
        [1, u32::MAX],
        [0x5555_5555, 0xaaaa_aaaa],
        [0xaaaa_aaaa, 0x5555_5555],
        [0x8000_0000, 0x7fff_ffff],
        [0x7fff_ffff, 0x8000_0000],
    ]
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Site {
    Loader(usize),
    Cell(usize),
}

impl Site {
    fn number(self, snapshot: &Snapshot) -> Result<Number> {
        match self {
            Self::Cell(index) => Ok(snapshot.cells.get(&index).copied().unwrap_or_default()),
            Self::Loader(index) => snapshot
                .loaders
                .get(&index)
                .copied()
                .ok_or_else(|| format!("loader {index} missing from replay").into()),
        }
    }

    fn describe(self, recording: &Recording) -> Value {
        match self {
            Self::Loader(index) => {
                let destination = recording.calls[index + 2].regs[2];

                json!({
                    "loader": index,
                    "destination": format!("{destination:#x}"),
                })
            }
            Self::Cell(index) => {
                let start = 12 * index as u64;
                let mut reads = BTreeSet::new();
                let mut writes = BTreeSet::new();

                for &(completed, access) in &recording.accesses {
                    let end = access.addr + u64::from(access.size);

                    if access.addr >= start + 12 || end <= start {
                        continue;
                    }

                    if access.write {
                        writes.insert(completed);
                    } else {
                        reads.insert(completed);
                    }
                }

                json!({
                    "cell": index,
                    "written_after": writes,
                    "read_after": reads,
                })
            }
        }
    }
}

fn changed_sites(baseline: &Snapshot, runs: &[Snapshot]) -> BTreeSet<Site> {
    let mut sites = BTreeSet::new();

    for run in runs {
        let cells = changed(&run.cells, &baseline.cells);
        let loaders = changed(&run.loaders, &baseline.loaders);

        sites.extend(cells.into_iter().map(Site::Cell));
        sites.extend(loaders.into_iter().map(Site::Loader));
    }

    sites
}

pub(super) fn verify(fixture: &Fixture, recording: &mut Recording, checks: usize) -> Result<Value> {
    if checks == 0 {
        return Ok(Value::Null);
    }

    let inputs = PAIR0.map(|(_, value)| value as u32);
    let baseline = Snapshot::capture(fixture, recording, inputs)?;
    let training = calibration(inputs);
    let mut rng = Rng(1337);
    let fresh = (0..checks).map(|_| [rng.next() as u32, rng.next() as u32]);
    let variants: Vec<_> = training.into_iter().chain(fresh).collect();

    let replay = |_: &mut (), &pair: &Inputs| Snapshot::replay(fixture, pair);
    let mut runs = parallel(&variants, || Ok(()), replay)?;

    let rows: Vec<_> = runs
        .iter()
        .map(|sample| sample.compare(&baseline))
        .collect();

    let sites = changed_sites(&baseline, &runs[..training.len()]);
    let observed = changed_sites(&baseline, &runs[training.len()..]);
    let new_sites: Vec<_> = observed
        .difference(&sites)
        .map(|site| site.describe(recording))
        .collect();

    runs.insert(0, baseline);

    let fit_count = training.len() + 1;
    let targets: Vec<_> = sites.into_iter().collect();
    let search = Search::new(fixture, &recording.calls)?;

    let models = in_rax(fixture, &targets, |rax, &site| {
        let mut row = site.describe(recording);
        let model = search.fit(rax, site, &runs[..fit_count])?;

        if let Some(model) = model {
            let failures = search.check(rax, site, &model, &runs[fit_count..])?;

            row["model"] = model.describe();
            row["wrong"] = json!(failures);

            if let Site::Cell(index) = site {
                let stores = search.stores(rax, index, &model, &runs, fit_count)?;

                row["stores"] = json!(stores);
            }
        } else {
            row["model"] = Value::Null;
        }

        Ok(row)
    })?;

    Ok(json!({
        "calibration_including_baseline": fit_count,
        "held_out": checks,
        "runs": rows,
        "models": models,
        "new_sites": new_sites,
    }))
}

struct Search {
    readers: Readers,
    blocks: BTreeSet<u64>,
}

impl Search {
    fn new(fixture: &Fixture, calls: &[Call]) -> Result<Self> {
        let blocks = calls
            .iter()
            .filter(|call| call.f == WALK)
            .map(|call| call.regs[3])
            .collect();

        let mut rax = Rax::new(fixture)?;
        let readers = Readers::train(&mut rax, calls)?;

        Ok(Self { readers, blocks })
    }

    /// Different consumers read a given encoding in different ways. Try only
    /// blocks seen in this round and keep the unused operand fixed at zero.
    fn read(&self, rax: &mut Rax, block: u64, side: Side, number: Number) -> Result<u32> {
        let (reader, left, right) = match side {
            Side::Left => (&self.readers.left, number, 0),
            Side::Right => (&self.readers.right, 0, number),
        };

        let observation = Observation::capture(rax, block, left, right)?;

        Ok(reader.word(&observation))
    }

    fn fit(&self, rax: &mut Rax, site: Site, runs: &[Snapshot]) -> Result<Option<Model>> {
        let mut constant = None;

        for &block in &self.blocks {
            for side in [Side::Left, Side::Right] {
                let mut words = Vec::with_capacity(runs.len());

                for run in runs {
                    let number = site.number(run)?;
                    let word = self.read(rax, block, side, number)?;

                    words.push(word);
                }

                if let Some(offset) = Offset::fit(runs, &words) {
                    return Ok(Some(Model {
                        block,
                        side,
                        offset,
                    }));
                }

                if words.iter().all(|&word| word == words[0]) {
                    constant = Some(Model {
                        block,
                        side,
                        offset: Offset::Constant(words[0]),
                    });
                }
            }
        }

        Ok(constant)
    }

    fn check(
        &self,
        rax: &mut Rax,
        site: Site,
        model: &Model,
        runs: &[Snapshot],
    ) -> Result<Vec<Inputs>> {
        let mut failures = Vec::new();

        for run in runs {
            let number = site.number(run)?;
            let word = self.read(rax, model.block, model.side, number)?;

            if model.offset.predict(run.inputs) != word {
                failures.push(run.inputs);
            }
        }

        Ok(failures)
    }

    fn stores(
        &self,
        rax: &mut Rax,
        index: usize,
        model: &Model,
        runs: &[Snapshot],
        fit_count: usize,
    ) -> Result<Vec<Value>> {
        let Offset::Input { slot, add: 0, .. } = model.offset else {
            return Ok(Vec::new());
        };

        let mut history = Vec::new();

        for run in runs {
            let versions = run.versions.get(&index).ok_or("missing store")?;

            if versions.last() != run.cells.get(&index) {
                return Err(format!("store reconstruction failed at cell {index}").into());
            }

            history.push((run.inputs[slot], versions));
        }

        let count = history[0].1.len();
        let mut rows = Vec::new();

        for version in 0..count {
            let mut pairs = Vec::new();

            for &(input, versions) in &history {
                let number = *versions.get(version).ok_or("missing intermediate store")?;
                let word = self.read(rax, model.block, model.side, number)?;

                pairs.push((input, word));
            }

            rows.push(store_mask(&pairs, fit_count)?);
        }

        Ok(rows)
    }
}

fn store_mask(pairs: &[(u32, u32)], fit_count: usize) -> Result<Value> {
    let (training, fresh) = pairs.split_at(fit_count);
    let read = |input| {
        training
            .iter()
            .find(|&&(value, _)| value == input)
            .map(|&(_, word)| word)
            .ok_or("missing boundary value")
    };

    let xor = read(0)?;
    let mask = read(u32::MAX)? ^ xor;
    let wrong = |&&(input, word): &&(u32, u32)| (input & mask) ^ xor != word;

    Ok(json!({
        "input_mask": format!("{mask:#010x}"),
        "xor": format!("{xor:#010x}"),
        "calibration_wrong": training.iter().filter(wrong).count(),
        "held_out_wrong": fresh.iter().filter(wrong).count(),
    }))
}

struct Model {
    block: u64,
    side: Side,
    offset: Offset,
}

impl Model {
    fn describe(&self) -> Value {
        let side = match self.side {
            Side::Left => "left",
            Side::Right => "right",
        };

        json!({
            "block": format!("{:#x}", self.block),
            "side": side,
            "formula": self.offset.describe(),
        })
    }
}

enum Offset {
    Constant(u32),
    Input { slot: usize, add: u32, xor: u32 },
}

impl Offset {
    fn fit(runs: &[Snapshot], words: &[u32]) -> Option<Self> {
        for slot in 0..PAIR0.len() {
            let pairs: Vec<_> = runs
                .iter()
                .zip(words)
                .map(|(run, &word)| (run.inputs[slot], word))
                .collect();

            if let Some((add, xor)) = fit_offset(&pairs) {
                return Some(Self::Input { slot, add, xor });
            }
        }

        None
    }

    fn predict(&self, inputs: Inputs) -> u32 {
        match *self {
            Self::Constant(word) => word,
            Self::Input { slot, add, xor } => inputs[slot].wrapping_add(add) ^ xor,
        }
    }

    fn describe(&self) -> Value {
        match *self {
            Self::Constant(word) => json!({ "constant": format!("{word:#010x}") }),
            Self::Input { slot, add, xor } => json!({
                "input": PAIR0[slot].0,
                "add": format!("{add:#010x}"),
                "xor": format!("{xor:#010x}"),
            }),
        }
    }
}

/// Fit word = (input + add) XOR xor. The sign of add can be absorbed
/// into xor, so only try bits 0 through 30. A bit of add becomes visible
/// in the carry into the next bit.
fn fit_offset(pairs: &[(u32, u32)]) -> Option<(u32, u32)> {
    let &(first, word) = pairs.first()?;
    let mut candidates = vec![0u32];

    for bit in 0..31 {
        let mask = u32::MAX >> (30 - bit);
        let mut next = Vec::new();

        for prefix in candidates {
            for add in [prefix, prefix | (1 << bit)] {
                let xor = word ^ first.wrapping_add(add);
                let fits = pairs.iter().all(|&(input, actual)| {
                    let expected = input.wrapping_add(add) ^ xor;

                    (expected ^ actual) & mask == 0
                });

                if fits {
                    next.push(add);
                }
            }
        }

        if next.is_empty() || next.len() > 1024 {
            return None;
        }

        candidates = next;
    }

    let add = candidates[0];

    Some((add, word ^ first.wrapping_add(add)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_wrap_and_conflicting_observations_are_rejected() {
        let add = 0xfe12_3456u32;
        let xor = 0x8888_7777;
        let inputs = calibration([17, 91]);
        let mut pairs: Vec<_> = inputs
            .into_iter()
            .map(|[input, _]| (input, input.wrapping_add(add) ^ xor))
            .collect();

        let fitted = fit_offset(&pairs);

        assert_eq!(fitted, Some((0x7e12_3456, 0x0888_7777)));

        let (input, word) = pairs[0];
        pairs.push((input, word ^ 1));

        assert!(fit_offset(&pairs).is_none());
    }

    #[test]
    fn store_validation_never_refits_on_a_held_out_word() -> Result<()> {
        let pairs = [(0, 0), (u32::MAX, 0xff), (0x1234, 0x34), (0x5678, 0x79)];
        let result = store_mask(&pairs, 3)?;

        assert_eq!(result["input_mask"], "0x000000ff");
        assert_eq!(result["calibration_wrong"], 0);
        assert_eq!(result["held_out_wrong"], 1);

        Ok(())
    }
}
