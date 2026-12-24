//! Loops in the trace of a program.

/// A stretch of a trace that repeats itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Repetition {
    /// First step that belongs to it. The trace is not periodic before.
    pub start: usize,
    /// Number of steps after which the same instructions follow again.
    pub period: usize,
    /// First step that differs from the one a period earlier.
    pub end: usize,
}

impl Repetition {
    pub fn len(&self) -> usize {
        self.end - self.start
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// First step of the last round, the one in which the trace leaves the
    /// pattern.
    pub fn last_round(&self) -> usize {
        self.end - self.len() % self.period
    }

    /// How often the first instruction of a round is reached.
    pub fn rounds(&self) -> usize {
        self.len().div_ceil(self.period)
    }
}

/// The longest stretch of `trace` that repeats at least once, and among
/// equally long ones the one with the shortest period.
///
/// A loop whose rounds all take the same path is one such stretch. Code that
/// runs once per round shows its length: the distance between two executions
/// of the same address. The most frequent distances are tried.
pub fn repetition(trace: &[u32]) -> Option<Repetition> {
    let count = trace.iter().max().map_or(0, |&m| m as usize + 1);
    let mut last = vec![usize::MAX; count];
    let mut distances: rustc_hash::FxHashMap<usize, usize> = Default::default();
    for (i, &pc) in trace.iter().enumerate() {
        let before = std::mem::replace(&mut last[pc as usize], i);
        if before != usize::MAX {
            *distances.entry(i - before).or_default() += 1;
        }
    }
    let mut candidates: Vec<(usize, usize)> = distances.into_iter().collect();
    candidates.sort_unstable_by_key(|&(period, n)| (std::cmp::Reverse(n), period));
    candidates.truncate(64);
    let mut best: Option<Repetition> = None;
    for (period, _) in candidates {
        let mut start = 0;
        for i in 0..=trace.len() - period {
            if i + period < trace.len() && trace[i] == trace[i + period] {
                continue;
            }
            // trace[start .. i] equals what follows it one period later.
            let found = Repetition {
                start,
                period,
                end: i + period,
            };
            let better = best.is_none_or(|b| {
                (b.len(), std::cmp::Reverse(b.period))
                    < (found.len(), std::cmp::Reverse(found.period))
            });
            if i - start >= period && better {
                best = Some(found);
            }
            start = i + 1;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetitions_are_found_with_their_ends() {
        let found = |text: &str| {
            let trace: Vec<u32> = text.bytes().map(u32::from).collect();
            repetition(&trace).map(|r| (r.start, r.period, r.end))
        };
        assert_eq!(found("abcdef"), None);
        assert_eq!(found("xabcabcaby"), Some((1, 3, 9)));
        assert_eq!(found("abababab"), Some((0, 2, 8)));
        // The inner loop runs more often, the outer one covers more.
        assert_eq!(found("-abbbcabbbcabbbd"), Some((1, 5, 15)));
        assert_eq!(found("aaaaaaaaaaxbcbc"), Some((0, 1, 10)));
        assert_eq!(found(""), None);
        let r = Repetition {
            start: 1,
            period: 3,
            end: 9,
        };
        assert_eq!((r.last_round(), r.rounds()), (7, 3));
    }
}
