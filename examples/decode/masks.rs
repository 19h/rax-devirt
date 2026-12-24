//! Test a prefix comparison by putting its first difference at a chosen bit.
//! The probes run isolated primitive calls. They do not redirect guest branches.

use super::reader::{Observation, Reader, Side};
use super::{Call, DECODE, GATHER, Number, Rax, Result, Rng, WALK, below, carries, in_rax, spread};
use devirt::fixture::Fixture;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// One observed walk followed by a decoding block and its gather.
#[derive(Clone, Copy)]
struct Comparison {
    walk: u64,
    decode: u64,
    context: Number,
    left: Number,
    right: Number,
}

impl Comparison {
    fn observe(self, rax: &mut Rax) -> Result<Observation> {
        Observation::capture(rax, self.walk, self.left, self.right)
    }

    fn randomized(self, rng: &mut Rng) -> Self {
        Self {
            left: random_number(rng),
            right: random_number(rng),
            ..self
        }
    }

    fn at(calls: &[Call], index: usize) -> Option<Self> {
        let walk = &calls[index - 2];
        let decoder = &calls[index - 1];
        let gather = &calls[index];

        if walk.f != WALK || decoder.f != DECODE || gather.f != GATHER {
            return None;
        }

        if decoder.regs[3] != walk.regs[3] + 0x40 {
            return None;
        }

        if walk.out != decoder.a || decoder.out != gather.a {
            return None;
        }

        Some(Self {
            walk: walk.regs[3],
            decode: decoder.regs[3],
            context: decoder.b,
            left: walk.a,
            right: walk.b,
        })
    }

    fn evaluate(&self, rax: &mut Rax) -> Result<u32> {
        let (middle, _) = rax.call(WALK, self.walk, self.left, self.right)?;
        let (_, word) = rax.call(DECODE, self.decode, middle, self.context)?;

        Ok(word)
    }

    fn toggle(mut self, side: Side, bit: u32) -> Self {
        let change = spread(1 << bit);

        match side {
            Side::Left => self.left ^= change,
            Side::Right => self.right ^= change,
        }

        self
    }

    /// The zero-prefix output is the unique observed word whose XOR with
    /// every other output has only a contiguous run of low ones.
    fn bias(self, rax: &mut Rax) -> Result<Option<u32>> {
        let mut values = BTreeSet::new();

        for bits in 0..8 {
            let probe = Self {
                left: self.left ^ spread(bits),
                ..self
            };

            values.insert(probe.evaluate(rax)?);
        }

        let mut candidates = values.iter().copied().filter(|bias| {
            values.iter().all(|value| {
                let mask = bias ^ value;

                mask & mask.wrapping_add(1) == 0
            })
        });

        let first = candidates.next();

        Ok(first.filter(|_| candidates.next().is_none()))
    }

    /// Changing bit k must preserve the matching lower bits and extend the
    /// match. Stop on the first counterexample, including a non-prefix mask.
    fn matching(mut self, rax: &mut Rax, side: Side, bias: u32) -> Result<Option<Self>> {
        let mut mask = self.evaluate(rax)? ^ bias;

        while mask != u32::MAX {
            let bit = mask.trailing_ones();

            if mask != below(1 << bit) {
                return Ok(None);
            }

            self = self.toggle(side, bit);
            mask = self.evaluate(rax)? ^ bias;

            if mask.trailing_ones() <= bit {
                return Ok(None);
            }
        }

        Ok(Some(self))
    }

    fn test_bits(self, rax: &mut Rax, side: Side, bias: u32) -> Result<Vec<u32>> {
        let mut wrong = Vec::new();

        for bit in 0..32 {
            let actual = self.toggle(side, bit).evaluate(rax)?;
            let expected = bias ^ below(1 << bit);

            if actual != expected {
                wrong.push(bit);
            }
        }

        Ok(wrong)
    }
}

pub(super) struct Readers {
    pub block: u64,
    pub left: Reader,
    pub right: Reader,
}

impl Readers {
    pub fn train(rax: &mut Rax, calls: &[Call]) -> Result<Self> {
        for index in 2..calls.len() {
            let Some(probe) = Comparison::at(calls, index) else {
                continue;
            };

            let Some(bias) = probe.bias(rax)? else {
                continue;
            };

            if probe.matching(rax, Side::Left, bias)?.is_some() {
                return Ok(Self {
                    block: probe.walk,
                    left: learn_reader(rax, probe, bias, Side::Left)?,
                    right: learn_reader(rax, probe, bias, Side::Right)?,
                });
            }
        }

        Err("no training comparison".into())
    }

    fn difference(&self, observation: &Observation) -> u32 {
        self.left.word(observation) ^ self.right.word(observation)
    }
}

/// Different encodings that compare equal to one fixed word give the same
/// logical bits. Varying the opposite operand must also preserve those bits.
fn learn_reader(rax: &mut Rax, probe: Comparison, bias: u32, side: Side) -> Result<Reader> {
    let mut rng = Rng(44);
    let mut examples = Vec::new();

    for _ in 0..24 {
        let mut candidate = probe;

        match side {
            Side::Left => candidate.left = random_number(&mut rng),
            Side::Right => candidate.right = random_number(&mut rng),
        }

        let matched = candidate
            .matching(rax, side, bias)?
            .ok_or("could not reconstruct a match")?;

        let mut alternate = matched;

        match side {
            Side::Left => alternate.right = random_number(&mut rng),
            Side::Right => alternate.left = random_number(&mut rng),
        }

        let first = matched.observe(rax)?;
        let second = alternate.observe(rax)?;

        examples.push((first, second));
    }

    Reader::learn(side, &examples)
}

fn random_number(rng: &mut Rng) -> Number {
    let low = Number::from(rng.next());
    let high = Number::from(rng.next() as u32);

    high << 64 | low
}

fn comparison_groups(calls: &[Call]) -> Vec<Vec<usize>> {
    let mut sites = BTreeMap::<u64, Vec<usize>>::new();

    for index in 2..calls.len() {
        if let Some(probe) = Comparison::at(calls, index) {
            sites.entry(probe.walk).or_default().push(index);
        }
    }

    sites.into_values().collect()
}

pub(super) fn report(fixture: &Fixture, calls: &[Call]) -> Result<Value> {
    let groups = comparison_groups(calls);
    let mut rax = Rax::new(fixture)?;
    let readers = Readers::train(&mut rax, calls)?;

    let rows = in_rax(fixture, &groups, |rax, indices| {
        let index = indices[0];
        let probe = Comparison::at(calls, index).expect("grouped comparison");

        let mut row = json!({
            "walk": format!("{:#x}", probe.walk),
            "calls": indices,
        });

        if let Some(bias) = probe.bias(rax)? {
            row["bias"] = json!(format!("{bias:#010x}"));

            if let Some(pair) = probe.matching(rax, Side::Left, bias)? {
                row["left_wrong"] = json!(pair.test_bits(rax, Side::Left, bias)?);
                row["right_wrong"] = json!(pair.test_bits(rax, Side::Right, bias)?);

                row["validation"] = validate(rax, &readers, calls, indices, pair, bias)?;
            }
        } else {
            row["carry"] = validate_carries(rax, &readers, calls, indices, probe)?;
        }

        Ok(row)
    })?;

    Ok(json!({
        "training_block": format!("{:#x}", readers.block),
        "left": readers.left.description(),
        "right": readers.right.description(),
        "blocks": rows,
    }))
}

fn validate(
    rax: &mut Rax,
    readers: &Readers,
    calls: &[Call],
    indices: &[usize],
    matched: Comparison,
    bias: u32,
) -> Result<Value> {
    let offset = readers.difference(&matched.observe(rax)?);
    let difference = |rax: &mut Rax, pair: Comparison| -> Result<u32> {
        let observation = pair.observe(rax)?;

        Ok(readers.difference(&observation) ^ offset)
    };

    let mut wrong = Vec::new();
    let mut differences = Vec::new();
    let mut right_words = BTreeSet::new();

    for &index in indices {
        let pair = Comparison::at(calls, index).expect("grouped comparison");
        let delta = difference(rax, pair)?;

        differences.push(format!("{delta:#010x}"));
        right_words.insert(pair.right);

        if bias ^ below(delta) != calls[index].rax as u32 {
            wrong.push(index);
        }
    }

    let mut rng = Rng(902 ^ matched.walk);
    let mut failures = 0;
    let trials = 128;

    for _ in 0..trials {
        let pair = matched.randomized(&mut rng);
        let delta = difference(rax, pair)?;

        if bias ^ below(delta) != pair.evaluate(rax)? {
            failures += 1;
        }
    }

    Ok(json!({
        "right_encodings": right_words.len(),
        "differences": differences,
        "recorded_wrong": wrong,
        "trials": trials,
        "fresh_wrong": failures,
    }))
}

#[derive(Clone, Copy, Default)]
struct CarryModel {
    left: u32,
    right: u32,
    bias: u32,
}

struct Sample {
    left: u32,
    right: u32,
    word: u32,
}

impl Sample {
    fn read(rax: &mut Rax, readers: &Readers, pair: Comparison, word: u32) -> Result<Self> {
        let observation = pair.observe(rax)?;

        Ok(Self {
            left: readers.left.word(&observation),
            right: readers.right.word(&observation),
            word,
        })
    }
}

impl CarryModel {
    fn predict(self, sample: &Sample) -> u32 {
        let left = self.left ^ sample.left;
        let right = self.right ^ sample.right;

        carries(left, right) ^ self.bias
    }

    /// Higher bits cannot affect a carry already observed. At each bit,
    /// keep only the extensions that reproduce that bit on every sample.
    fn fit(samples: &[Sample]) -> Option<Self> {
        let mut candidates = vec![Self::default()];

        for bit in 0..32 {
            let mask = 1 << bit;
            let mut next = Vec::new();

            for prefix in candidates {
                for choice in 0..8u32 {
                    let model = Self {
                        left: prefix.left | (choice & 1) << bit,
                        right: prefix.right | (choice >> 1 & 1) << bit,
                        bias: prefix.bias | (choice >> 2) << bit,
                    };

                    let fits = samples
                        .iter()
                        .all(|sample| (model.predict(sample) ^ sample.word) & mask == 0);

                    if fits {
                        next.push(model);
                    }
                }
            }

            if next.is_empty() || next.len() > 1024 {
                return None;
            }

            candidates = next;
        }

        candidates.into_iter().next()
    }
}

fn validate_carries(
    rax: &mut Rax,
    readers: &Readers,
    calls: &[Call],
    indices: &[usize],
    probe: Comparison,
) -> Result<Value> {
    let training = carry_samples(rax, readers, probe)?;
    let Some(model) = CarryModel::fit(&training) else {
        return Ok(Value::Null);
    };

    let mut operands = Vec::new();
    let mut wrong = Vec::new();

    for &index in indices {
        let pair = Comparison::at(calls, index).expect("grouped comparison");
        let sample = Sample::read(rax, readers, pair, calls[index].rax as u32)?;
        let left = model.left ^ sample.left;
        let right = model.right ^ sample.right;

        operands.push([format!("{left:#010x}"), format!("{right:#010x}")]);

        if model.predict(&sample) != sample.word {
            wrong.push(index);
        }
    }

    let mut rng = Rng(911 ^ probe.walk);
    let mut failures = 0;
    let trials = 128;

    for _ in 0..trials {
        let pair = probe.randomized(&mut rng);
        let word = pair.evaluate(rax)?;
        let sample = Sample::read(rax, readers, pair, word)?;

        if model.predict(&sample) != word {
            failures += 1;
        }
    }

    Ok(json!({
        "bias": format!("{:#010x}", model.bias),
        "left_xor": format!("{:#010x}", model.left),
        "right_xor": format!("{:#010x}", model.right),
        "operands": operands,
        "training": training.len(),
        "recorded_wrong": wrong,
        "trials": trials,
        "fresh_wrong": failures,
    }))
}

fn carry_samples(rax: &mut Rax, readers: &Readers, probe: Comparison) -> Result<Vec<Sample>> {
    let mut rng = Rng(910);
    let mut training = Vec::new();

    for _ in 0..64 {
        let pair = probe.randomized(&mut rng);
        let word = pair.evaluate(rax)?;

        training.push(Sample::read(rax, readers, pair, word)?);
    }

    Ok(training)
}

/// One equality or unsigned ordering test on the selector's observed path.
#[derive(Clone, Copy)]
pub(super) struct Decision {
    pub index: usize,
    pub pivot: u32,
    pub equality: bool,
    pub bias: u32,
}

impl Decision {
    pub fn predict(self, selector: u32) -> u32 {
        let bits = if self.equality {
            below(selector ^ self.pivot)
        } else {
            carries(!selector, self.pivot)
        };

        self.bias ^ bits
    }
}

/// An ordering comparison exposes both operands. Link it to the preceding
/// equality tests only when their full relative words agree with subtraction.
pub(super) fn decisions(rax: &mut Rax, calls: &[Call], selector: u32) -> Result<Vec<Decision>> {
    let readers = Readers::train(rax, calls)?;
    let mut equality = BTreeMap::new();
    let mut ordering = Vec::new();

    for indices in comparison_groups(calls) {
        let probe = Comparison::at(calls, indices[0]).expect("grouped comparison");
        let group = indices.into_iter().map(|index| {
            let pair = Comparison::at(calls, index).expect("grouped comparison");

            (index, pair)
        });

        if let Some(bias) = probe.bias(rax)? {
            let matched = probe
                .matching(rax, Side::Left, bias)?
                .ok_or("inconsistent equality block")?;
            let offset = readers.difference(&matched.observe(rax)?);

            for (at, pair) in group {
                let delta = readers.difference(&pair.observe(rax)?) ^ offset;

                equality.insert(at, (delta, bias));
            }
        } else {
            let samples = carry_samples(rax, &readers, probe)?;
            let model = CarryModel::fit(&samples).ok_or("unclassified comparison")?;

            for (at, pair) in group {
                let observation = pair.observe(rax)?;
                let left = readers.left.word(&observation) ^ model.left;
                let pivot = readers.right.word(&observation) ^ model.right;

                if left == !selector {
                    ordering.push(Decision {
                        index: at,
                        pivot,
                        equality: false,
                        bias: model.bias,
                    });
                }
            }
        }
    }

    ordering.sort_by_key(|test| test.index);

    pair_decisions(selector, &equality, &ordering)
}

fn pair_decisions(
    selector: u32,
    equality: &BTreeMap<usize, (u32, u32)>,
    ordering: &[Decision],
) -> Result<Vec<Decision>> {
    let mut decisions = Vec::new();
    let mut start = 0;

    for &test in ordering {
        let expected = selector.wrapping_sub(test.pivot);
        let mut matched = false;

        for (&index, &(delta, bias)) in equality.range(start..test.index) {
            if delta == expected {
                matched = true;
                decisions.push(Decision {
                    index,
                    pivot: test.pivot,
                    equality: true,
                    bias,
                });
            }
        }

        if !matched {
            return Err(format!("unpaired ordering at gather {}", test.index).into());
        }

        decisions.push(test);
        start = test.index + 1;
    }

    let family = decisions.first().ok_or("no selector comparisons")?.bias;
    let (&index, _) = equality
        .range(start..)
        .find(|&(_, &pair)| pair == (0, family))
        .ok_or("no final equality in the selector family")?;

    decisions.push(Decision {
        index,
        pivot: selector,
        equality: true,
        bias: family,
    });

    Ok(decisions)
}
