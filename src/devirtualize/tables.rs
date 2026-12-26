//! Copy only the byte ranges needed by live symbolic lookups. The lifter
//! checks that each complete range is mapped and untouched at the load.

use super::Error;
use crate::term::{Keys, Rom};
use std::collections::BTreeMap;

#[derive(Default)]
pub(super) struct Ranges {
    spans: BTreeMap<u64, u64>,
}

impl Ranges {
    pub fn include(&mut self, first: u64, last: u64) {
        let mut start = first;
        let mut end = last;

        if let Some((&previous, &until)) = self.spans.range(..=first).next_back() {
            if until >= last {
                return;
            }

            if until.saturating_add(1) >= first {
                start = previous;
            }
        }

        while let Some((&next, &until)) = self.spans.range(start..).next() {
            if next > end.saturating_add(1) {
                break;
            }

            end = end.max(until);
            self.spans.remove(&next);
        }

        self.spans.insert(start, end);
    }

    pub fn copy(self, rom: &dyn Rom) -> Result<Tables, Error> {
        let mut tables = BTreeMap::new();

        for (start, end) in self.spans {
            let mut data = Vec::new();

            for address in start..=end {
                let byte = rom.load(address, 1).ok_or(Error::MissingByte(address))?;

                data.push(byte as u8);
            }

            tables.insert(start, data);
        }

        Ok(Tables {
            tables,
            keys: rom.keys(),
        })
    }
}

/// What a program looks up besides its inputs.
#[derive(Default)]
pub(super) struct Tables {
    pub tables: BTreeMap<u64, Vec<u8>>,
    /// Every key of the guest, used or not.
    pub keys: Keys,
}

impl Tables {
    pub fn len(&self) -> usize {
        self.tables.values().map(Vec::len).sum()
    }

    pub fn read(&self, address: u64, size: u8) -> Option<u64> {
        let (&start, data) = self.tables.range(..=address).next_back()?;
        let offset = usize::try_from(address - start).ok()?;
        let count = usize::from(size);
        let source = data.get(offset..)?.get(..count)?;
        let mut bytes = [0; 8];
        bytes[..count].copy_from_slice(source);

        Some(u64::from_le_bytes(bytes))
    }
}
