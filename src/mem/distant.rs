//! Memory of a program that is read when something first looks at it.
//!
//! A Mac keeps all its libraries in one cache of several gigabytes. Every
//! program has it in memory and uses very little of it. So the image of such a
//! program refers to the cache, and has only the pages that were asked for.
//!
//! What is behind a range must not change. A page that the program has changed
//! is one that the image holds itself.

use super::{Bytes, PAGE, Prot};
use rax::user::mm::Backing;
use std::ops::Range;
use std::sync::OnceLock;

/// Pages of one table, which are 2 MiB.
const TABLE: usize = 512;

/// The contents of a page once they were read, or that they cannot be.
type Slot = OnceLock<Option<Box<Bytes>>>;
type Table = OnceLock<Box<[Slot]>>;

/// Pages that follow each other, all used alike.
pub(crate) struct Distant {
    /// Their numbers.
    pages: Range<u64>,
    prot: Prot,
    backing: Backing,
    tables: Box<[Table]>,
}

impl Distant {
    pub(super) fn new(pages: Range<u64>, prot: Prot, backing: Backing) -> Distant {
        let count = (pages.end - pages.start) as usize;
        let tables = (0..count.div_ceil(TABLE)).map(|_| Table::new()).collect();

        Distant {
            pages,
            prot,
            backing,
            tables,
        }
    }

    pub(crate) fn pages(&self) -> Range<u64> {
        self.pages.clone()
    }

    pub(crate) fn prot(&self) -> Prot {
        self.prot
    }

    /// Where the contents are. The first page of the range is at its beginning.
    pub(crate) fn backing(&self) -> &Backing {
        &self.backing
    }

    /// The contents of the page with this number. There are none for a page of
    /// another range, and none if the page cannot be read.
    pub(super) fn page(&self, number: u64) -> Option<&Bytes> {
        if !self.pages.contains(&number) {
            return None;
        }

        let index = (number - self.pages.start) as usize;
        let table =
            self.tables[index / TABLE].get_or_init(|| (0..TABLE).map(|_| Slot::new()).collect());

        table[index % TABLE]
            .get_or_init(|| self.read(index as u64))
            .as_deref()
    }

    fn read(&self, index: u64) -> Option<Box<Bytes>> {
        let mut bytes = Box::new([0; PAGE]);
        let is_there = self
            .backing
            .fill_page(index * PAGE as u64, &mut bytes[..])
            .unwrap_or(false);

        is_there.then_some(bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exec::Executor;
    use crate::lockstep::Lockstep;
    use crate::mem::{Image, Memory};
    use crate::micro::Reg;
    use crate::term::Rom;
    use rax::user::mm::PageSource;
    use std::io;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Every byte of a page is the number of the page. The one with number 6
    /// cannot be read.
    #[derive(Debug, Default)]
    struct Numbered {
        reads: AtomicUsize,
    }

    const LENGTH: u64 = 1000 * PAGE as u64;
    const START: u64 = 0x1_8000_0000;
    const BROKEN: u64 = 6;

    impl PageSource for Numbered {
        fn len(&self) -> u64 {
            LENGTH
        }

        fn read_at(&self, offset: u64, out: &mut [u8]) -> io::Result<usize> {
            let number = offset / PAGE as u64;
            self.reads.fetch_add(1, Ordering::Relaxed);

            if number == BROKEN {
                return Err(io::Error::other("a broken disk"));
            }

            out.fill(number as u8);

            Ok(out.len())
        }
    }

    fn image(prot: Prot) -> (Image, Arc<Numbered>) {
        let source = Arc::new(Numbered::default());
        let backing = Backing::Source {
            source: source.clone(),
            offset: 0,
        };
        let mut image = Image::new();
        image.map_distant(START, LENGTH, prot, backing).unwrap();

        (image, source)
    }

    fn page(number: u64) -> u64 {
        START + number * PAGE as u64
    }

    #[test]
    fn a_page_is_read_once_and_only_when_it_is_needed() {
        let (image, source) = image(Prot::READ);
        assert!(image.is_mapped(page(700)) && !image.is_mapped(page(1000)));
        assert_eq!(image.prot(page(700)), Some(Prot::READ));
        assert_eq!(source.reads.load(Ordering::Relaxed), 0);

        for _ in 0..3 {
            assert_eq!(image.load(page(7) + 8, 4), Some(0x0707_0707));
            assert_eq!(image.load(page(700) - 2, 4), Some(0xbcbc_bbbb));
        }

        assert_eq!(source.reads.load(Ordering::Relaxed), 3);
        assert!(image.pages().is_empty(), "none of them are held");
    }

    #[test]
    fn a_page_that_cannot_be_read_is_no_memory() {
        let (image, _) = image(Prot::READ);
        let broken = page(BROKEN);
        assert_eq!(image.load(broken, 1), None);
        assert_eq!(image.gap(broken, 1), (broken, broken));
        assert!(image.is_absent(broken));
        assert!(image.covers(page(7), page(9)));
        assert!(!image.covers(page(5), page(7)));
    }

    #[test]
    fn a_gap_ends_where_a_distant_range_begins() {
        let (mut image, _) = image(Prot::READ);
        image.map_zero(0x1000, 0x1000, Prot::READ);
        assert_eq!(image.gap(0x5000, 1), (0x2000, START - 1));
        assert_eq!(image.gap(page(1000), 1), (page(1000), u64::MAX));
    }

    /// What a run stores is in its own copy of the page, and in the image that
    /// is made of it.
    #[test]
    fn a_store_does_not_reach_the_source() {
        let (image, _) = image(Prot::DATA);
        let image = Arc::new(image);
        let mut memory = Memory::new(image.clone());
        memory.store(page(3) + 1, 1, 0xff).unwrap();

        let after = memory.to_image();
        assert_eq!(after.load(page(3), 4), Some(0x0303_ff03));
        assert_eq!(after.pages().len(), 1);
        assert_eq!(image.load(page(3), 4), Some(0x0303_0303));
    }

    #[test]
    fn pages_can_be_held() {
        let (mut image, _) = image(Prot::READ);
        image.map_zero(page(1000), PAGE as u64, Prot::DATA);
        assert_eq!(image.hold(page(998) + 5, PAGE as u64), Ok(()));
        assert_eq!(image.hold(page(999), 2 * PAGE as u64), Ok(()));
        assert_eq!(image.hold(page(5), 2 * PAGE as u64), Err(page(BROKEN)));
        assert_eq!(image.hold(0x5000, 1), Err(0x5000));

        let held: Vec<_> = image.pages().iter().map(|held| held.0).collect();
        assert_eq!(held, [page(998), page(999), page(1000)]);
    }

    /// `mov eax, [rcx]; mov [rdx], eax` with both sides, where the load is from
    /// a distant page and the store to another one.
    #[test]
    fn both_executions_see_the_same_distant_memory() {
        let (mut image, _) = image(Prot::DATA);
        image.map_zero(0x40_0000, 0x1000, Prot::CODE);
        image.write(0x40_0000, &[0x8b, 0x01, 0x89, 0x02]).unwrap();

        let mut cpu = crate::cpu::Cpu {
            pc: 0x40_0000,
            ..Default::default()
        };
        cpu.set(Reg::RCX, page(500));
        cpu.set(Reg::RDX, page(501));

        let mut both = Lockstep::new(Arc::new(image), cpu).unwrap();
        assert!(both.run(0x40_0004, 10).unwrap());
        both.compare_memory().unwrap();
        assert_eq!(both.machine.mem.load(page(501), 4), Ok(0xf4f4_f4f4));

        // A difference in a page that only the run has a copy of is found.
        both.machine.mem.store(page(502), 1, 0).unwrap();
        assert!(both.compare_memory().is_err());
    }

    /// A page that the image holds goes before the range it is in.
    #[test]
    fn rax_has_the_pages_that_the_image_holds() {
        let (mut image, _) = image(Prot::READ);
        image.hold(page(4), 1).unwrap();
        image.write(page(4), &[1, 2]).unwrap();

        let exec = Executor::new(&image, &Default::default()).unwrap();
        let mut found = [0; 3];
        exec.read(page(4), &mut found).unwrap();
        assert_eq!(found, [1, 2, 4]);
        exec.read(page(5), &mut found).unwrap();
        assert_eq!(found, [5; 3]);
    }
}
