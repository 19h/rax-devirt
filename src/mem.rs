//! Guest memory: sparse bytes, each with an optional symbolic value.
//!
//! An [`Image`] is the memory a run starts from and never changes. A
//! [`Memory`] is the state of one run on top of it. The two are kept apart
//! because a term may load from the *initial* image only, see
//! [`crate::term::Node::Load`]: [`Memory::is_initial`] says whether a range
//! still holds what the image gave it, and [`Memory::load_term`] is the way to
//! read anything else.
//!
//! An access to an address that nothing mapped is an error, never a zero. A
//! snapshot with a missing page is found at the first read of it. Writing to a
//! read-only page is an error too.

use crate::environment::Environment;
use crate::micro::{Family, LONGEST_INSTRUCTION};
use crate::term::{Graph, Keys, Rom, TermId};
use distant::Distant;
use rax::user::mm::Backing;
use rustc_hash::FxHashMap;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::Arc;

pub(crate) mod distant;

pub const PAGE: usize = 4096;
/// Internal byte addresses for MTE tags. Data pointers lose their top
/// byte before translation and cannot alias this space. Keeping the page
/// offset lets tags follow data permissions and the existing undo log.
pub(crate) const TAG_SPACE: u64 = 1 << 60;
const OFFSET: u64 = PAGE as u64 - 1;
/// Pages that an image from a file may have: 4 GiB.
const MOST_PAGES: u64 = 1 << 20;
/// Distant pages that are read to find out whether a range can be: 16 MiB.
const MOST_COVERED: u64 = 1 << 12;

type Bytes = [u8; PAGE];

/// Why an access would fault.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum Denied {
    #[error("{size}-byte access at {addr:#x} touches unmapped memory")]
    Unmapped { addr: u64, size: u8 },
    #[error("{size}-byte store at {addr:#x} touches read-only memory")]
    ReadOnly { addr: u64, size: u8 },
}

/// What a mapped page may be used for, apart from reading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Prot {
    pub write: bool,
    pub exec: bool,
}

impl Prot {
    pub const READ: Prot = Prot {
        write: false,
        exec: false,
    };
    pub const DATA: Prot = Prot {
        write: true,
        exec: false,
    };
    pub const CODE: Prot = Prot {
        write: false,
        exec: true,
    };
}

#[derive(Clone)]
struct ImagePage {
    bytes: Arc<Bytes>,
    prot: Prot,
}

/// The instruction set of a single image, which decides how its code is decoded
/// and which addresses it can have.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Isa {
    I386,
    #[default]
    X86_64,
    Aarch64,
}

impl Isa {
    /// The registers and flags that its instructions work on.
    pub const fn family(self) -> Family {
        match self {
            Isa::I386 | Isa::X86_64 => Family::X86,
            Isa::Aarch64 => Family::Aarch64,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Isa::I386 => "i386",
            Isa::X86_64 => "x86-64",
            Isa::Aarch64 => "aarch64",
        }
    }
}

/// The initial memory of a run, and the rules that its code is executed by.
#[derive(Clone)]
pub struct Image {
    isa: Isa,
    environment: Environment,
    pages: FxHashMap<u64, ImagePage>,
    zero: Arc<Bytes>,
    /// Ranges in address order, without overlap. A page above goes before what
    /// is here.
    distant: Arc<Vec<Distant>>,
    /// Names for pages that are not mapped.
    imports: Arc<BTreeMap<u64, String>>,
    /// Numbers of pages that the program had and that are not here, unless they
    /// are mapped.
    absent: Arc<Vec<Range<u64>>>,
}

impl Default for Image {
    fn default() -> Image {
        Image::new()
    }
}

impl Image {
    pub fn new() -> Image {
        Self::for_isa(Isa::X86_64)
    }

    pub fn for_isa(isa: Isa) -> Image {
        Image {
            isa,
            environment: Environment::default(),
            pages: FxHashMap::default(),
            zero: Arc::new([0; PAGE]),
            distant: Arc::default(),
            imports: Arc::default(),
            absent: Arc::default(),
        }
    }

    pub fn isa(&self) -> Isa {
        self.isa
    }

    pub fn environment(&self) -> &Environment {
        &self.environment
    }

    /// Only code for AArch64 looks at the environment.
    pub fn set_environment(&mut self, environment: Environment) {
        self.environment = environment;
    }

    /// Give names to pages that stay unmapped. Each stands for something that a
    /// file takes from a library, at the address that the file's pointers have.
    pub(crate) fn set_imports(&mut self, names: BTreeMap<u64, String>) {
        debug_assert!(names.keys().all(|address| address & OFFSET == 0));

        self.imports = Arc::new(names);
    }

    pub(crate) fn has_imports(&self) -> bool {
        !self.imports.is_empty()
    }

    /// The name of what an address stands for, if a file imports it and nothing
    /// provides it.
    pub fn import(&self, addr: u64) -> Option<&str> {
        if self.is_mapped(addr) {
            return None;
        }

        self.imports.get(&(addr & !OFFSET)).map(String::as_str)
    }

    /// Note ranges of whole pages that the program had in its memory and that a
    /// snapshot of it leaves out. A page that is mapped counts as mapped all the
    /// same.
    pub(crate) fn set_absent(&mut self, ranges: Vec<Range<u64>>) -> Result<(), String> {
        let mut numbers = Vec::new();

        for Range { start, end } in ranges {
            let is_whole = (start | end) & OFFSET == 0;

            if !is_whole || start >= end || end > self.isa.family().address_end() {
                return Err(format!("{start:#x}..{end:#x} are no pages of a program"));
            }

            numbers.push(start / PAGE as u64..end / PAGE as u64);
        }

        self.absent = Arc::new(numbers);

        Ok(())
    }

    /// Take the page at `addr` out again, and note that the program had it.
    pub(crate) fn leave_out(&mut self, addr: u64) {
        let n = addr / PAGE as u64;

        self.pages.remove(&n);
        Arc::make_mut(&mut self.absent).push(n..n + 1);
    }

    /// The addresses of [`Self::set_absent`] together with those of distant
    /// memory, in order. This is what a snapshot of the image leaves out, apart
    /// from the pages that the image holds.
    pub(crate) fn left_out(&self) -> Vec<Range<u64>> {
        let distant = self.distant.iter().map(Distant::pages);
        let mut all: Vec<Range<u64>> = self.absent.iter().cloned().chain(distant).collect();
        all.sort_unstable_by_key(|range| range.start);
        let mut joined: Vec<Range<u64>> = Vec::new();

        for range in all {
            match joined.last_mut().filter(|last| last.end >= range.start) {
                Some(last) => last.end = last.end.max(range.end),
                None => joined.push(range),
            }
        }

        joined
            .into_iter()
            .map(|range| range.start * PAGE as u64..range.end * PAGE as u64)
            .collect()
    }

    pub(crate) fn has_absent(&self) -> bool {
        !self.absent.is_empty() || !self.distant.is_empty()
    }

    /// True if the program had something at this address that the image lacks.
    pub fn is_absent(&self, addr: u64) -> bool {
        let n = addr / PAGE as u64;
        let noted = self.absent.iter().any(|range| range.contains(&n));

        // The rest of a distant range is mapped, unless it cannot be read.
        (noted || self.distant(n).is_some()) && self.page(n).is_none()
    }

    /// Map whole pages that stay where they are until something looks at them.
    /// What is behind them must not change. See [`distant`].
    pub(crate) fn map_distant(
        &mut self,
        start: u64,
        len: u64,
        prot: Prot,
        backing: Backing,
    ) -> Result<(), String> {
        Self::page_count(self.isa.family(), start, len)?;

        if (start | len) & OFFSET != 0 {
            return Err(format!("{len:#x} bytes at {start:#x} are no whole pages"));
        }

        let numbers = pages(start, len);
        let ranges = Arc::get_mut(&mut self.distant)
            .ok_or("memory cannot be added to an image that is in use")?;
        let at = ranges.partition_point(|range| range.pages().start < numbers.start);
        let below = at.checked_sub(1).map(|below| ranges[below].pages());
        let above = ranges.get(at).map(Distant::pages);
        let overlaps = below.is_some_and(|below| below.end > numbers.start)
            || above.is_some_and(|above| numbers.end > above.start);

        if overlaps {
            return Err(format!("{len:#x} bytes at {start:#x} are mapped already"));
        }

        ranges.insert(at, Distant::new(numbers, prot, backing));

        Ok(())
    }

    /// Hold the pages that `start .. start + len` touches, so that a snapshot
    /// has them. If there is an address that nothing can be read from, the
    /// error is the first one, and nothing changes.
    pub fn hold(&mut self, start: u64, len: u64) -> Result<(), u64> {
        if start.checked_add(len).is_none() {
            return Err(start);
        }

        let mut distant = Vec::new();

        for n in pages(start, len) {
            if self.pages.contains_key(&n) {
                continue;
            }

            let (bytes, prot) = self.distant_page(n).ok_or(start.max(n * PAGE as u64))?;
            let bytes = Arc::new(*bytes);
            distant.push((n, ImagePage { bytes, prot }));
        }

        self.pages.extend(distant);

        Ok(())
    }

    pub(crate) fn distant_ranges(&self) -> &[Distant] {
        &self.distant
    }

    /// The distant range that a page is in.
    fn distant(&self, n: u64) -> Option<&Distant> {
        let after = self
            .distant
            .partition_point(|range| range.pages().start <= n);

        self.distant[..after]
            .last()
            .filter(|range| range.pages().contains(&n))
    }

    /// The page with this number.
    #[inline(always)]
    fn page(&self, n: u64) -> Option<(&Bytes, Prot)> {
        match self.pages.get(&n) {
            Some(page) => Some((&page.bytes, page.prot)),
            None => self.distant_page(n),
        }
    }

    #[cold]
    fn distant_page(&self, n: u64) -> Option<(&Bytes, Prot)> {
        let range = self.distant(n)?;

        Some((range.page(n)?, range.prot()))
    }

    /// Validate a span before allocating either its pages or its word schema.
    pub(crate) fn page_count(family: Family, start: u64, len: u64) -> Result<u64, String> {
        let end = start
            .checked_add(len)
            .filter(|&end| end <= family.address_end());
        let Some(end) = end.filter(|_| len > 0) else {
            return Err(format!("{len:#x} bytes at {start:#x} are no user memory"));
        };

        let count = end.div_ceil(PAGE as u64) - start / PAGE as u64;

        if count > MOST_PAGES {
            return Err(format!("{len:#x} bytes at {start:#x} are too much memory"));
        }

        Ok(count)
    }

    /// Map every page that `start .. start + len` touches, if RAX can map them
    /// as well and there are not too many. Otherwise nothing is mapped, and the
    /// error says why.
    pub fn try_map_zero(&mut self, start: u64, len: u64, prot: Prot) -> Result<(), String> {
        let count = Self::page_count(self.isa.family(), start, len)?;

        if self.isa == Isa::I386 && start + len > 1 << 32 {
            return Err(format!(
                "{len:#x} bytes at {start:#x} exceed i386 address space"
            ));
        }

        if count + self.pages.len() as u64 > MOST_PAGES {
            return Err(format!("{len:#x} bytes at {start:#x} are too much memory"));
        }

        self.map_zero(start, len, prot);

        Ok(())
    }

    /// Map every page that `start .. start + len` touches. Pages that are
    /// mapped already keep their contents and may be used for `prot` as well.
    pub fn map_zero(&mut self, start: u64, len: u64, prot: Prot) {
        for n in pages(start, len) {
            if self.distant(n).is_some() {
                // A page that cannot be read becomes one of zeros.
                let _unreadable = self.hold(n * PAGE as u64, 1);
            }

            let page = self.pages.entry(n).or_insert_with(|| ImagePage {
                bytes: self.zero.clone(),
                prot,
            });
            page.prot.write |= prot.write;
            page.prot.exec |= prot.exec;
        }
    }

    /// Copy `bytes` to a mapped range, whatever its protection. Changes
    /// nothing and returns the first unmapped address if there is one. A range
    /// that wraps is not mapped.
    pub fn write(&mut self, start: u64, bytes: &[u8]) -> Result<(), u64> {
        self.hold(start, bytes.len() as u64)?;
        let mut addr = start;
        let mut rest = bytes;
        while !rest.is_empty() {
            let at = (addr & OFFSET) as usize;
            let n = rest.len().min(PAGE - at);
            let page = self.pages.get_mut(&(addr / PAGE as u64)).unwrap();
            Arc::make_mut(&mut page.bytes)[at..at + n].copy_from_slice(&rest[..n]);
            addr = addr.wrapping_add(n as u64);
            rest = &rest[n..];
        }
        Ok(())
    }

    /// Copy of a mapped range.
    pub fn read(&self, start: u64, len: usize) -> Option<Vec<u8>> {
        (0..len as u64)
            .map(|i| self.byte(start.wrapping_add(i)))
            .collect()
    }

    pub fn is_mapped(&self, addr: u64) -> bool {
        self.prot(addr).is_some()
    }

    /// Protection of the page that holds `addr`, if it is mapped.
    pub fn prot(&self, addr: u64) -> Option<Prot> {
        let n = addr / PAGE as u64;

        match self.pages.get(&n) {
            Some(page) => Some(page.prot),
            None => self.distant(n).map(Distant::prot),
        }
    }

    /// Contents of a page, by any address in it.
    pub(crate) fn page_bytes(&self, addr: u64) -> Option<&[u8; PAGE]> {
        Some(self.page(addr / PAGE as u64)?.0)
    }

    /// True if the page holds nothing but the zeros it was mapped with.
    pub(crate) fn is_untouched(&self, bytes: &[u8; PAGE]) -> bool {
        std::ptr::eq(bytes, &*self.zero)
    }

    /// The pages that the image holds, in address order, with their contents.
    /// These are all that are mapped, unless the image is that of a program
    /// that runs and shares its libraries with others.
    pub fn pages(&self) -> Vec<(u64, Prot, &[u8; PAGE])> {
        let mut all: Vec<_> = self
            .pages
            .iter()
            .map(|(n, p)| (n * PAGE as u64, p.prot, &*p.bytes))
            .collect();
        all.sort_unstable_by_key(|page| page.0);
        all
    }

    fn byte(&self, addr: u64) -> Option<u8> {
        let (bytes, _) = self.page(addr / PAGE as u64)?;

        Some(bytes[(addr & OFFSET) as usize])
    }
}

/// Page numbers that a range touches. The range must not wrap.
fn pages(start: u64, len: u64) -> std::ops::Range<u64> {
    if len == 0 {
        return 0..0;
    }
    let last = start.checked_add(len - 1).expect("range wraps");
    start / PAGE as u64..last / PAGE as u64 + 1
}

impl Rom for Image {
    fn load(&self, addr: u64, size: u8) -> Option<u64> {
        let at = (addr & OFFSET) as usize;
        if at + size as usize <= PAGE {
            let (bytes, _) = self.page(addr / PAGE as u64)?;

            return Some(get(bytes, at, size));
        }
        let mut value = 0;
        for i in 0..size as u64 {
            value |= (self.byte(addr.wrapping_add(i))? as u64) << (8 * i);
        }
        Some(value)
    }

    /// Everything between the mapped pages on either side.
    fn gap(&self, addr: u64, size: u8) -> (u64, u64) {
        let before = size as u64 - 1;
        let missing = (0..=before)
            .map(|i| addr.wrapping_add(i))
            .find(|&a| self.page(a / PAGE as u64).is_none())
            .expect("the load does not fail");
        let n = missing / PAGE as u64;

        // The access wraps around the end of the address space, or there is a
        // distant page that cannot be read.
        if missing < addr || self.distant(n).is_some() {
            return (addr, addr);
        }

        let distant = self.distant.iter().map(Distant::pages);
        let ends = distant.clone().map(|range| range.end - 1);
        let starts = distant.map(|range| range.start);
        let held = self.pages.keys().copied();
        let below = held.clone().chain(ends).filter(|&p| p < n).max();
        let above = held.chain(starts).filter(|&p| p > n).min();
        let first = below.map_or(0, |p| (p + 1) * PAGE as u64);
        let last = above.map_or(u64::MAX, |p| p * PAGE as u64 - 1);
        (first.saturating_sub(before), last)
    }

    fn covers(&self, first: u64, last: u64) -> bool {
        let (first, last) = (first / PAGE as u64, last / PAGE as u64);
        // A range with more pages than there are is not covered. To look at a
        // distant page takes time and memory, so there is an end to that too.
        let most = match self.distant.is_empty() {
            true => self.pages.len() as u64,
            false => MOST_COVERED,
        };

        last.checked_sub(first).is_some_and(|n| n < most)
            && (first..=last).all(|n| self.page(n).is_some())
    }

    fn keys(&self) -> Keys {
        self.environment().keys.clone()
    }
}

/// Little-endian word of 1, 2, 4 or 8 bytes inside a page.
#[inline(always)]
fn get(page: &Bytes, at: usize, size: u8) -> u64 {
    match size {
        1 => page[at] as u64,
        2 => u16::from_le_bytes(page[at..at + 2].try_into().unwrap()) as u64,
        4 => u32::from_le_bytes(page[at..at + 4].try_into().unwrap()) as u64,
        8 => u64::from_le_bytes(page[at..at + 8].try_into().unwrap()),
        _ => unreachable!("memory size must be 1, 2, 4 or 8"),
    }
}

/// Byte `lane` of a term, or a byte that is only a number.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Cell {
    term: Option<TermId>,
    lane: u8,
}

#[derive(Clone)]
struct Page {
    bytes: Bytes,
    writable: bool,
    executable: bool,
    /// One bit per byte that the run has stored to.
    stored: [u64; PAGE / 64],
    /// One bit per byte that belongs to a translated instruction.
    code: [u64; PAGE / 64],
    /// Present once a symbolic value has been stored to the page.
    cells: Option<Box<[Cell; PAGE]>>,
}

impl Page {
    fn is_stored(&self) -> bool {
        self.stored.iter().any(|&bits| bits != 0)
    }
}

/// A store, with what was there before.
#[derive(Clone)]
struct Replaced {
    addr: u64,
    size: u8,
    bytes: [u8; 8],
    cells: [Cell; 8],
    /// One bit per byte that nothing had been stored to.
    initial: u8,
}

/// The stores since some moment, enough to go back to it.
#[derive(Clone, Default)]
pub(crate) struct Log {
    stores: Vec<Replaced>,
    /// One of them went to a page that can be executed. What is there may be an
    /// instruction, even if none was translated yet.
    code: bool,
}

impl Log {
    /// Ranges without overlap that hold every stored byte, each as large as the
    /// store was if possible.
    pub(crate) fn ranges(&self) -> Vec<(u64, u8)> {
        let mut out: Vec<(u64, u8)> = Vec::new();
        for store in &self.stores {
            let near = |a: u64, b: u64, size: u8| a.wrapping_sub(b) < size as u64;
            let taken = |a: u64| out.iter().any(|&(b, size)| near(a, b, size));
            let bytes = (0..store.size as u64).map(|i| store.addr.wrapping_add(i));
            let free: Vec<u64> = bytes.filter(|&a| !taken(a)).collect();
            if free.len() == store.size as usize {
                out.push((store.addr, store.size));
            } else {
                out.extend(free.into_iter().map(|a| (a, 1)));
            }
        }
        out
    }
}

const TLB: usize = 256;

/// The memory of one run.
#[derive(Clone)]
pub struct Memory {
    image: Arc<Image>,
    /// Pages the run has touched, copied from the image at the first access.
    pages: Vec<Box<Page>>,
    index: FxHashMap<u64, u32>,
    /// Page number and position in `pages`, direct-mapped by page number.
    tlb: Box<[(u64, u32); TLB]>,
    code_changed: bool,
    /// Present while stores are noted.
    log: Option<Box<Log>>,
}

const NO_PAGE: u64 = u64::MAX;

impl Memory {
    pub fn new(image: Arc<Image>) -> Memory {
        Memory {
            image,
            pages: Vec::new(),
            index: FxHashMap::default(),
            tlb: Box::new([(NO_PAGE, 0); TLB]),
            code_changed: false,
            log: None,
        }
    }

    /// Note every store from now on.
    pub(crate) fn begin_log(&mut self) {
        self.log = Some(Box::default());
    }

    /// Note no more stores, and return those that were noted.
    pub(crate) fn take_log(&mut self) -> Log {
        self.log.take().map_or_else(Log::default, |log| *log)
    }

    /// True if a store that was noted may have changed an instruction.
    pub(crate) fn log_has_code(&self) -> bool {
        self.log.as_ref().is_some_and(|log| log.code)
    }

    /// Take back the stores in `log`, which must be the last ones. A byte that
    /// nothing else has stored to is initial again.
    pub(crate) fn undo(&mut self, log: &Log) {
        for store in log.stores.iter().rev() {
            for i in 0..store.size as usize {
                let a = store.addr.wrapping_add(i as u64);
                let at = (a & OFFSET) as usize;
                let page = self.page(a).expect("it was stored to");
                let page = &mut *self.pages[page];
                page.bytes[at] = store.bytes[i];
                if store.initial >> i & 1 != 0 {
                    page.stored[at / 64] &= !(1 << (at % 64));
                }
                if let Some(cells) = &mut page.cells {
                    cells[at] = store.cells[i];
                }
            }
        }
    }

    /// Copy the instruction bytes at `pc`: as many as the longest instruction
    /// has, fewer if the code ends before. Returns how many there are.
    pub fn fetch(&mut self, pc: u64, out: &mut [u8; LONGEST_INSTRUCTION]) -> usize {
        let most = self.image.isa.family().longest_instruction();
        let mut done = 0;
        while done < most {
            let a = pc.wrapping_add(done as u64);
            let Some(page) = self.page(a).filter(|&p| self.pages[p].executable) else {
                break;
            };
            let at = (a & OFFSET) as usize;
            let n = (PAGE - at).min(most - done);
            out[done..done + n].copy_from_slice(&self.pages[page].bytes[at..at + n]);
            done += n;
        }
        done
    }

    /// Note that a translation depends on the bytes of a range.
    pub fn mark_code(&mut self, addr: u64, len: u64) {
        for i in 0..len {
            let a = addr.wrapping_add(i);
            let at = (a & OFFSET) as usize;
            if let Some(page) = self.page(a) {
                self.pages[page].code[at / 64] |= 1 << (at % 64);
            }
        }
    }

    /// True once after a store to bytes marked with [`Memory::mark_code`].
    /// All marks are gone then, because every translation is out of date.
    #[inline(always)]
    pub fn take_code_change(&mut self) -> bool {
        if self.code_changed {
            self.forget_code();
            return true;
        }
        false
    }

    #[cold]
    fn forget_code(&mut self) {
        self.code_changed = false;
        for page in &mut self.pages {
            page.code = [0; PAGE / 64];
        }
    }

    pub fn image(&self) -> &Arc<Image> {
        &self.image
    }

    /// The numbers in memory now as the start of another run.
    pub fn to_image(&self) -> Image {
        let mut image = (*self.image).clone();
        for (n, &at) in &self.index {
            let page = &self.pages[at as usize];
            if page.is_stored() {
                let bytes = Arc::new(page.bytes);
                let prot = Prot {
                    write: page.writable,
                    exec: page.executable,
                };
                image.pages.insert(*n, ImagePage { bytes, prot });
            }
        }
        image
    }

    /// Addresses of the pages in which this memory can differ from another one
    /// that began with the same distant memory: those that the image holds, and
    /// those that the run has stored to.
    pub(crate) fn changeable_pages(&self) -> BTreeSet<u64> {
        let held = self.image.pages.keys().copied();
        let stored = self
            .index
            .iter()
            .filter(|&(_, &at)| self.pages[at as usize].is_stored())
            .map(|(&n, _)| n);

        held.chain(stored).map(|n| n * PAGE as u64).collect()
    }

    /// Position in `pages` of the page that holds `addr`.
    #[inline(always)]
    fn page(&mut self, addr: u64) -> Option<usize> {
        let n = addr / PAGE as u64;
        let (tag, at) = self.tlb[n as usize % TLB];
        if tag == n {
            return Some(at as usize);
        }
        self.page_slow(n)
    }

    #[cold]
    fn page_slow(&mut self, n: u64) -> Option<usize> {
        let at = match self.index.get(&n) {
            Some(&at) => at,
            None => {
                let tag_base = TAG_SPACE / PAGE as u64;
                let (bytes, prot) = if self.image.environment.checked_tags && n & tag_base != 0 {
                    let (_, mut prot) = self.image.page(n ^ tag_base)?;
                    prot.exec = false;

                    (&*self.image.zero, prot)
                } else {
                    self.image.page(n)?
                };
                let at = u32::try_from(self.pages.len()).expect("too many pages");
                self.pages.push(Box::new(Page {
                    bytes: *bytes,
                    writable: prot.write,
                    executable: prot.exec,
                    stored: [0; PAGE / 64],
                    code: [0; PAGE / 64],
                    cells: None,
                }));
                self.index.insert(n, at);
                at
            }
        };
        self.tlb[n as usize % TLB] = (n, at);
        Some(at as usize)
    }

    /// Concrete little-endian load of 1, 2, 4 or 8 bytes.
    #[inline(always)]
    pub fn load(&mut self, addr: u64, size: u8) -> Result<u64, Denied> {
        let at = (addr & OFFSET) as usize;
        if at + size as usize <= PAGE {
            let page = self.page(addr).ok_or(Denied::Unmapped { addr, size })?;
            return Ok(get(&self.pages[page].bytes, at, size));
        }
        let mut value = 0;
        for i in 0..size as u64 {
            let a = addr.wrapping_add(i);
            let page = self.page(a).ok_or(Denied::Unmapped { addr, size })?;
            value |= (self.pages[page].bytes[(a & OFFSET) as usize] as u64) << (8 * i);
        }
        Ok(value)
    }

    /// Store a value that is only a number.
    #[inline(always)]
    pub fn store(&mut self, addr: u64, size: u8, value: u64) -> Result<(), Denied> {
        let at = (addr & OFFSET) as usize;
        let end = at + size as usize;
        // One word of each bitmap covers the access unless it crosses 64 bytes.
        if end <= PAGE && at % 64 + size as usize <= 64 && self.log.is_none() {
            let page = self.page(addr).ok_or(Denied::Unmapped { addr, size })?;
            let page = &mut *self.pages[page];
            if !page.writable {
                return Err(Denied::ReadOnly { addr, size });
            }
            let mask = ((1u64 << size) - 1) << (at % 64);
            page.bytes[at..end].copy_from_slice(&value.to_le_bytes()[..size as usize]);
            page.stored[at / 64] |= mask;
            self.code_changed |= page.code[at / 64] & mask != 0;
            if let Some(cells) = &mut page.cells {
                cells[at..end].fill(Cell::default());
            }
            return Ok(());
        }
        self.store_bytes(addr, size, value, None)
    }

    /// Store a value together with the term it equals. The term is `size`
    /// bytes wide.
    pub fn store_term(
        &mut self,
        addr: u64,
        size: u8,
        value: u64,
        term: TermId,
    ) -> Result<(), Denied> {
        self.store_bytes(addr, size, value, Some(term))
    }

    fn store_bytes(
        &mut self,
        addr: u64,
        size: u8,
        value: u64,
        term: Option<TermId>,
    ) -> Result<(), Denied> {
        // Nothing is written unless all of it can be.
        for i in 0..size as u64 {
            match self.page(addr.wrapping_add(i)) {
                None => return Err(Denied::Unmapped { addr, size }),
                Some(page) if !self.pages[page].writable => {
                    return Err(Denied::ReadOnly { addr, size });
                }
                Some(_) => {}
            }
        }
        let mut old = Replaced {
            addr,
            size,
            bytes: [0; 8],
            cells: [Cell::default(); 8],
            initial: 0,
        };
        let (mut translated, mut executable) = (false, false);
        for i in 0..size {
            let a = addr.wrapping_add(i as u64);
            let at = (a & OFFSET) as usize;
            let page = self.page(a).unwrap();
            let page = &mut *self.pages[page];
            old.bytes[i as usize] = page.bytes[at];
            if let Some(cells) = &page.cells {
                old.cells[i as usize] = cells[at];
            }
            let stored = page.stored[at / 64] >> (at % 64) & 1 != 0;
            old.initial |= (!stored as u8) << i;
            page.bytes[at] = (value >> (8 * i)) as u8;
            page.stored[at / 64] |= 1 << (at % 64);
            translated |= page.code[at / 64] >> (at % 64) & 1 != 0;
            executable |= page.executable;
            match (&mut page.cells, term) {
                (None, None) => {}
                (cells, _) => {
                    let cells = cells.get_or_insert_with(|| Box::new([Cell::default(); PAGE]));
                    cells[at] = Cell {
                        term,
                        lane: if term.is_some() { i } else { 0 },
                    };
                }
            }
        }
        self.code_changed |= translated;
        if let Some(log) = &mut self.log {
            log.code |= executable;
            log.stores.push(old);
        }
        Ok(())
    }

    /// The term for a range, or `None` if every byte is only a number.
    /// The range must be mapped.
    ///
    /// Neighbouring bytes of one term are taken out together, so a value that
    /// was stored and is loaded again is the same term.
    #[inline(always)]
    pub fn load_term(&mut self, g: &mut Graph, addr: u64, size: u8) -> Option<TermId> {
        let at = (addr & OFFSET) as usize;
        if at + size as usize <= PAGE {
            let page = self.page(addr)?;
            let cells = self.pages[page].cells.as_ref()?;
            if cells[at..at + size as usize]
                .iter()
                .all(|c| c.term.is_none())
            {
                return None;
            }
        }
        self.gather(g, addr, size)
    }

    /// Keep only the numbers.
    pub fn forget_terms(&mut self) {
        for page in &mut self.pages {
            page.cells = None;
        }
    }

    /// True if a byte of the range has a term.
    pub fn has_term(&self, addr: u64, len: u64) -> bool {
        (0..len).any(|i| {
            let a = addr.wrapping_add(i);
            self.index
                .get(&(a / PAGE as u64))
                .and_then(|&page| self.pages[page as usize].cells.as_ref())
                .is_some_and(|cells| cells[(a & OFFSET) as usize].term.is_some())
        })
    }

    fn gather(&mut self, g: &mut Graph, addr: u64, size: u8) -> Option<TermId> {
        let mut cells = [Cell::default(); 8];
        let mut bytes = [0u8; 8];
        for i in 0..size as usize {
            let a = addr.wrapping_add(i as u64);
            let at = (a & OFFSET) as usize;
            let page = self.page(a)?;
            let page = &self.pages[page];
            bytes[i] = page.bytes[at];
            if let Some(c) = &page.cells {
                cells[i] = c[at];
            }
        }
        let cells = &cells[..size as usize];
        if cells.iter().all(|c| c.term.is_none()) {
            return None;
        }
        let mut whole: Option<TermId> = None;
        let mut i = 0;
        while i < cells.len() {
            let first = cells[i];
            let mut n = 1;
            while i + n < cells.len()
                && cells[i + n].term == first.term
                && (first.term.is_none() || cells[i + n].lane as usize == first.lane as usize + n)
            {
                n += 1;
            }
            let w = 8 * n as u8;
            let piece = match first.term {
                Some(t) => g.extract(t, 8 * first.lane, w),
                None => {
                    let mut word = [0u8; 8];
                    word[..n].copy_from_slice(&bytes[i..i + n]);
                    g.constant(w, u64::from_le_bytes(word))
                }
            };
            whole = Some(match whole {
                None => piece,
                Some(low) => g.concat(piece, low),
            });
            i += n;
        }
        whole
    }

    /// True if the run has stored to no byte of the range. The range must be
    /// mapped for the answer to mean anything.
    pub fn is_initial(&self, addr: u64, len: u64) -> bool {
        let mut done = 0;
        while done < len {
            let a = addr.wrapping_add(done);
            let from = (a & OFFSET) as usize;
            let n = (len - done).min((PAGE - from) as u64) as usize;
            done += n as u64;
            let Some(&page) = self.index.get(&(a / PAGE as u64)) else {
                continue;
            };
            let page = &self.pages[page as usize];
            // Nothing stores to a page that is not writable.
            if !page.writable {
                continue;
            }
            let to = from + n;
            let words = page.stored.iter().enumerate();
            for (i, word) in words.take(to.div_ceil(64)).skip(from / 64) {
                let skip = from.saturating_sub(64 * i);
                let end = (to - 64 * i).min(64);
                let mask = u64::MAX >> (64 - (end - skip)) << skip;
                if word & mask != 0 {
                    return false;
                }
            }
        }
        true
    }

    /// Copy of a range as it is now.
    pub fn read(&mut self, start: u64, len: usize) -> Result<Vec<u8>, Denied> {
        (0..len as u64)
            .map(|i| Ok(self.load(start.wrapping_add(i), 1)? as u8))
            .collect()
    }

    /// Contents of a page as they are now, by any address in it.
    pub fn page_bytes(&self, addr: u64) -> Option<&[u8; PAGE]> {
        let n = addr / PAGE as u64;
        match self.index.get(&n) {
            Some(&at) => Some(&self.pages[at as usize].bytes),
            None => Some(self.image.page(n)?.0),
        }
    }

    /// Call `f` on the term of every byte, always in the same order. `f` may
    /// change it to another term of the same width, or remove it.
    pub fn for_each_term(&mut self, mut f: impl FnMut(&mut Option<TermId>)) {
        for page in &mut self.pages {
            if let Some(cells) = &mut page.cells {
                for cell in cells.iter_mut() {
                    f(&mut cell.term);
                    if cell.term.is_none() {
                        cell.lane = 0;
                    }
                }
            }
        }
    }

    /// Address and term of every symbolic byte, in address order.
    pub fn symbolic_bytes(&self) -> Vec<(u64, TermId, u8)> {
        let mut out = Vec::new();
        for (&n, &at) in &self.index {
            if let Some(cells) = &self.pages[at as usize].cells {
                for (i, cell) in cells.iter().enumerate() {
                    if let Some(t) = cell.term {
                        out.push((n * PAGE as u64 + i as u64, t, cell.lane));
                    }
                }
            }
        }
        out.sort_unstable_by_key(|x| x.0);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lift::tests::Rng;
    use crate::word::{self, BinOp};

    fn memory() -> Memory {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x2000, Prot::DATA);
        image.write(0x1ffc, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        Memory::new(Arc::new(image))
    }

    #[test]
    fn protection_holds_across_pages_and_only_code_can_be_fetched() {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x1000, Prot::DATA);
        image.map_zero(0x2000, 0x1000, Prot::CODE);
        assert_eq!(image.write(0x2ffe, &[1, 2, 3]), Err(0x3000));
        assert_eq!(image.write(0x800, &[0; 0x1000]), Err(0x800));
        image.write(0x2ffd, &[1, 2, 3]).unwrap();
        let mut m = Memory::new(Arc::new(image));
        let denied = |addr, size| Err(Denied::ReadOnly { addr, size });
        assert_eq!(m.store(0x2000, 1, 7), denied(0x2000, 1));
        assert_eq!(m.store(0x1ffe, 4, u64::MAX), denied(0x1ffe, 4));
        assert_eq!(m.load(0x1ffe, 2), Ok(0), "a failed store writes nothing");
        let mut code = [0xcc; 15];
        assert_eq!(m.fetch(0x2ffd, &mut code), 3);
        assert_eq!(code[..4], [1, 2, 3, 0xcc]);
        assert_eq!(m.fetch(0x1000, &mut code), 0);
    }

    #[test]
    fn a_store_to_translated_bytes_is_noticed_once() {
        let mut m = memory();
        m.mark_code(0x1ffe, 4);
        m.store(0x2002, 8, 1).unwrap();
        m.store(0x1ff6, 8, 1).unwrap();
        assert!(!m.take_code_change());
        for (addr, size) in [(0x2001, 1), (0x1ffa, 8), (0x1ff7, 8)] {
            m.store(addr, size, 1).unwrap();
            assert!(m.take_code_change(), "{addr:#x}");
            m.store(addr, size, 1).unwrap();
            assert!(!m.take_code_change(), "marks are gone");
            m.mark_code(0x1ffe, 4);
        }
    }

    #[test]
    fn concrete_access_crosses_pages_and_stops_at_the_edge() {
        let mut m = memory();
        assert_eq!(m.load(0x1ffc, 8), Ok(0x0807_0605_0403_0201));
        m.store(0x1ffe, 4, 0xaabb_ccdd).unwrap();
        assert_eq!(m.load(0x1ffc, 8), Ok(0x0807_aabb_ccdd_0201));
        assert_eq!(
            m.load(0x2ffc, 8),
            Err(Denied::Unmapped {
                addr: 0x2ffc,
                size: 8
            })
        );
        assert!(m.store(0x2ffc, 8, u64::MAX).is_err());
        assert_eq!(m.load(0x2ffc, 4), Ok(0), "a failed store writes nothing");
        assert!(m.load(0xfff, 1).is_err());
        assert_eq!(
            m.image().load(0x1ffc, 8),
            Some(0x0807_0605_0403_0201),
            "the image does not change"
        );
    }

    /// The gap must hold the address asked for and only loads that fail, and
    /// the loads just outside it must not fail for the same reason.
    #[test]
    fn gaps_hold_only_failing_loads() {
        let mut image = Image::new();
        image.map_zero(0x3000, 0x1000, Prot::READ);
        image.map_zero(0x7000, 0x1000, Prot::READ);
        for size in [1u8, 2, 4, 8] {
            let before = size as u64 - 1;
            for (addr, first, last) in [
                (0x100, 0, 0x2fff),
                (0x2fff, 0, 0x2fff),
                (0x5000, 0x4000 - before, 0x6fff),
                (0x4000 - before, 0x4000 - before, 0x6fff),
                (0x9000, 0x8000 - before, u64::MAX),
                (u64::MAX, 0x8000 - before, u64::MAX),
            ] {
                if image.load(addr, size).is_some() {
                    continue;
                }
                assert_eq!(image.gap(addr, size), (first, last), "{addr:#x} {size}");
                for a in [first, addr, last] {
                    assert_eq!(image.load(a, size), None);
                }
                if first > 0 {
                    assert!(image.load(first - 1, size).is_some());
                }
                if last < u64::MAX {
                    assert!(image.load(last + 1, size).is_some());
                }
            }
        }
        // Only the wrapped part of this load is missing.
        image.map_zero(u64::MAX - 0xfff, 0x1000, Prot::READ);
        assert_eq!(image.gap(u64::MAX - 1, 4), (u64::MAX - 1, u64::MAX - 1));
    }

    #[test]
    fn stored_bytes_are_no_longer_initial() {
        let mut m = memory();
        for (addr, size) in [(0x1000, 8), (0x103c, 8), (0x1ffe, 4), (0x2100, 1)] {
            assert!(m.is_initial(addr, size as u64));
            m.store(addr, size, 0).unwrap();
            for i in 0..size as u64 {
                assert!(!m.is_initial(addr + i, 1));
            }
            assert!(m.is_initial(addr - 1, 1) && m.is_initial(addr + size as u64, 1));
        }
        let mut m = memory();
        let mut g = Graph::new(m.image().clone());
        let x = g.input("x", 64);
        for addr in [0x1100, 0x1ffd] {
            assert!(m.is_initial(addr, 8));
            m.store_term(addr, 8, 0, x).unwrap();
            for i in 0..8 {
                assert!(!m.is_initial(addr + i, 1));
            }
            assert!(m.is_initial(addr - 1, 1) && m.is_initial(addr + 8, 1));
        }
    }

    /// Against a list of the bytes that were stored to, for ranges of all
    /// lengths, with a page that was never touched and one that is read-only.
    #[test]
    fn ranges_that_are_still_initial() {
        let mut rng = Rng(7);
        let mut image = Image::new();
        image.map_zero(0x1000, 0x4000, Prot::DATA);
        image.map_zero(0x5000, 0x1000, Prot::READ);
        let image = Arc::new(image);
        let mut both = [0; 2];
        for _ in 0..200 {
            let mut m = Memory::new(image.clone());
            m.load(0x5000, 1).unwrap();
            let mut stored = std::collections::BTreeSet::new();
            for _ in 0..rng.below(12) {
                let size = 1 << rng.below(4);
                let near = [0x1000, 0x2000 - 4, 0x3000 - 64, 0x4000][rng.below(4) as usize];
                let addr = near + rng.below(200);
                m.store(addr, size, rng.next() & word::mask(8 * size))
                    .unwrap();
                stored.extend(addr..addr + size as u64);
            }
            for _ in 0..200 {
                let addr = 0x1000 + rng.below(0x5000);
                let most = (0x6000 - addr).min(1 << rng.below(15));
                let len = rng.below(most + 1);
                let want = stored.range(addr..addr + len).next().is_none();
                assert_eq!(m.is_initial(addr, len), want, "{addr:#x} {len:#x}");
                both[want as usize] += 1;
            }
        }
        assert!(both.iter().all(|&n| n > 2000), "{both:?}");
    }

    /// A page that cannot be stored to says nothing about those after it.
    #[test]
    fn a_range_goes_on_after_a_read_only_page() {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x2000, Prot::READ);
        image.map_zero(0x3000, 0x1000, Prot::DATA);
        let mut m = Memory::new(Arc::new(image));
        // Both of them were looked at.
        m.load(0x1fff, 2).unwrap();
        m.store(0x3010, 1, 0).unwrap();
        for first in [0x1fff, 0x2fff] {
            assert!(m.is_initial(first, 0x3010 - first));
            assert!(!m.is_initial(first, 0x3011 - first), "{first:#x}");
        }
    }

    #[test]
    fn a_range_is_covered_if_every_byte_is_mapped() {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x2000, Prot::READ);
        image.map_zero(0x4000, 0x1000, Prot::DATA);
        image.map_zero(u64::MAX - 0xfff, 0x1000, Prot::READ);
        let edges = [0, 0xfff, 0x1000, 0x1001, 0x2000, 0x2fff, 0x3000, 0x3fff];
        let more = [0x4000, 0x4fff, 0x5000];
        for &first in edges.iter().chain(&more) {
            for &last in edges.iter().chain(&more).filter(|&&last| last >= first) {
                let want = (first..=last).all(|a| image.load(a, 1).is_some());
                assert_eq!(image.covers(first, last), want, "{first:#x} {last:#x}");
            }
        }
        assert!(image.covers(u64::MAX - 0xfff, u64::MAX));
        assert!(!image.covers(0, u64::MAX));
        assert!(!image.covers(0x4000, u64::MAX));
        assert!(!image.covers(0x2000, 0x1fff), "no range");
    }

    /// A load of a table cannot fail if no index leads out of it.
    #[test]
    fn loads_that_cannot_fail() {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x2000, Prot::READ);
        let image = Arc::new(image);
        let mut both = [0; 2];
        for bits in 1..=8 {
            for scale in 0..4 {
                for size in [1, 2, 4, 8] {
                    let last = ((1u64 << bits) - 1) << scale;
                    let end = 0x3000 - last - size as u64;
                    for base in [0xfff, 0x1000, 0x1ff8, end - 1, end, end + 1, 0x2fff] {
                        let mut g = Graph::new(image.clone());
                        let x = g.input("x", bits);
                        let wide = g.zext(x, 64);
                        let scale = g.constant(64, scale);
                        let offset = g.bin(BinOp::Shl, wide, scale);
                        let base = g.constant(64, base);
                        let addr = g.bin(BinOp::Add, base, offset);
                        let t = g.load(addr, size);
                        let fails = (0..1 << bits).any(|x| g.eval(&[t], &[x]).is_err());
                        assert_eq!(g.can_fail(t), fails, "{bits} bits, {size} bytes");
                        both[fails as usize] += 1;
                    }
                }
            }
        }
        assert!(both.iter().all(|&n| n > 200), "{both:?}");
    }

    /// A lookup whose index is itself loaded fails where that load does.
    #[test]
    fn a_lookup_can_fail_because_of_its_index() {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x1000, Prot::READ);
        let mut g = Graph::new(Arc::new(image));
        let base = g.constant(64, 0x1000);
        let (p, x) = (g.input("p", 64), g.input("x", 8));
        let index = g.load(p, 1);
        for (index, fails) in [(index, true), (x, false)] {
            let wide = g.zext(index, 64);
            let addr = g.bin(BinOp::Add, base, wide);
            let entry = g.load(addr, 1);
            assert_eq!(g.can_fail(entry), fails);
            assert_eq!(g.eval(&[entry], &[0x9000, 1]).is_err(), fails);
        }
    }

    /// Every store since the start of the log can be taken back, and the
    /// ranges of the log are the bytes that were stored to.
    #[test]
    fn a_log_leads_back() {
        let mut rng = Rng(3);
        let mut g = Graph::new(memory().image().clone());
        let x = g.input("x", 64);
        let area = 0x1fe0..0x2020u64;
        let mut overlaps = 0;
        // Stored bytes that were written before the log began, and others.
        let mut both = [0; 2];
        for round in 0..2000 {
            let mut m = memory();
            let mut store = |m: &mut Memory, stored: &mut Vec<u64>| {
                let size = 1 << rng.below(4);
                let addr = area.start + rng.below(0x40 - size as u64 + 1);
                stored.extend(addr..addr + size as u64);
                let term = match rng.below(3) {
                    0 => g.extract(x, 0, 8 * size),
                    1 => {
                        let from = 8 * rng.below((9 - size) as u64) as u8;
                        g.extract(x, from, 8 * size)
                    }
                    _ => return m.store(addr, size, rng.next() & word::mask(8 * size)),
                };
                m.store_term(addr, size, rng.next() & word::mask(8 * size), term)
            };
            for _ in 0..3 {
                store(&mut m, &mut Vec::new()).unwrap();
            }
            let mut before = m.clone();
            m.begin_log();
            let mut stored = Vec::new();
            for _ in 0..round % 7 {
                store(&mut m, &mut stored).unwrap();
            }
            let count = stored.len();
            stored.sort();
            stored.dedup();
            overlaps += (stored.len() < count) as u32;
            let log = m.take_log();
            let ranges = log.ranges();
            let mut listed: Vec<u64> = ranges
                .iter()
                .flat_map(|&(addr, size)| addr..addr + size as u64)
                .collect();
            listed.sort();
            assert_eq!(listed, stored);
            for &a in &stored {
                assert!(!m.is_initial(a, 1));
                both[before.is_initial(a, 1) as usize] += 1;
            }
            m.undo(&log);
            for a in area.clone() {
                assert_eq!(m.load(a, 1), before.load(a, 1), "{a:#x}");
                let terms = [&mut m, &mut before].map(|m| m.load_term(&mut g, a, 1));
                assert_eq!(terms[0], terms[1], "{a:#x}");
                assert_eq!(m.is_initial(a, 1), before.is_initial(a, 1), "{a:#x}");
            }
            // Nothing is noted any more.
            m.store(0x1100, 1, 1).unwrap();
            assert!(m.take_log().ranges().is_empty());
        }
        assert!(overlaps > 300, "{overlaps}");
        assert!(both.iter().all(|&n| n > 2000), "{both:?}");
    }

    /// Every byte of a page that can be executed may be code, translated or not.
    #[test]
    fn a_log_knows_about_code() {
        let mut image = Image::new();
        image.map_zero(0x1000, 0x2000, Prot::DATA);
        image.map_zero(0x2000, 0x1000, Prot::CODE);
        let mut m = Memory::new(Arc::new(image));
        for (addr, size) in [(0x2100, 1), (0x1ff9, 8), (0x2ffc, 4)] {
            m.begin_log();
            assert!(!m.log_has_code());
            m.store(0x1ff8, 8, 1).unwrap();
            assert!(!m.log_has_code());
            m.store(addr, size, 1).unwrap();
            assert!(m.log_has_code(), "{addr:#x}");
            m.store(0x1100, 1, 1).unwrap();
            assert!(m.log_has_code(), "it stays so");
            m.take_log();
        }
        assert!(!m.take_code_change(), "nothing was translated");
        m.mark_code(0x2100, 1);
        m.begin_log();
        m.store(0x2100, 1, 1).unwrap();
        m.take_log();
        assert!(m.take_code_change(), "the translation is out of date");
    }

    /// Pages 0x1000 and 0x101000 share an entry in the table of recent pages.
    #[test]
    fn pages_are_told_apart() {
        let mut image = Image::new();
        for page in [1, 1 + TLB as u64] {
            image.map_zero(page * PAGE as u64, PAGE as u64, Prot::DATA);
        }
        let far = (1 + TLB) as u64 * PAGE as u64;
        image.write(far, &[0x77]).unwrap();
        let mut m = Memory::new(Arc::new(image));
        for _ in 0..2 {
            assert_eq!(m.load(0x1000, 1), Ok(0));
            assert_eq!(m.load(far, 1), Ok(0x77));
        }
        m.store(0x1000, 1, 5).unwrap();
        m.store(far, 1, 6).unwrap();
        assert_eq!((m.load(0x1000, 1), m.load(far, 1)), (Ok(5), Ok(6)));
    }

    #[test]
    fn loads_near_the_end_of_a_page() {
        let mut m = memory();
        assert_eq!(m.load(0x1fff, 2), Ok(0x0504));
        assert_eq!(m.load(0x1ffd, 4), Ok(0x0504_0302));
        assert_eq!(m.load(0x1ff9, 8), Ok(0x0504_0302_0100_0000));
        assert_eq!(m.load(0x1ff8, 8), Ok(0x0403_0201_0000_0000));
    }

    /// Memory holds the low half of one term twice. That is not the term.
    #[test]
    fn copies_of_a_term_that_overlap() {
        let mut m = memory();
        let mut g = Graph::new(m.image().clone());
        let x = g.input("x", 64);
        let v = 0x1122_3344_5566_7788u64;
        for step in 1..8 {
            m.store_term(0x1100, 8, v, x).unwrap();
            m.store_term(0x1100 + step, 8, v, x).unwrap();
            for at in 0x1100..0x1100 + step {
                let t = m.load_term(&mut g, at, 8).unwrap();
                let number = m.load(at, 8).unwrap();
                assert_eq!(g.eval(&[t], &[v]).unwrap()[0], number);
            }
        }
    }

    /// A stored term comes back as itself, in parts as extracts, and mixed
    /// with plain bytes as a concatenation with the right value.
    #[test]
    fn terms_survive_memory() {
        let mut m = memory();
        let mut g = Graph::new(m.image().clone());
        let x = g.input("x", 64);
        let v = 0x1122_3344_5566_7788u64;
        for addr in [0x1100, 0x1ffd] {
            m.store_term(addr, 8, v, x).unwrap();
            assert_eq!(m.load_term(&mut g, addr, 8), Some(x));
            assert_eq!(m.load(addr, 8), Ok(v));
            let mid = m.load_term(&mut g, addr + 2, 4).unwrap();
            assert_eq!(mid, g.extract(x, 16, 32));
            m.store(addr + 3, 1, 0xee).unwrap();
            let t = m.load_term(&mut g, addr, 8).unwrap();
            assert_eq!(g.eval(&[t], &[v]).unwrap()[0], 0x1122_3344_ee66_7788);
            assert_eq!(m.load_term(&mut g, addr + 3, 1), None);
            assert_eq!(m.load_term(&mut g, addr + 8, 1), None);
        }
        let y = g.bin(BinOp::Add, x, x);
        m.store_term(0x1200, 8, v.wrapping_mul(2), y).unwrap();
        m.store(0x1200, 8, 7).unwrap();
        assert_eq!(m.load_term(&mut g, 0x1200, 8), None, "overwritten");
    }
}
