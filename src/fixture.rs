//! A program region to replay, described by a TOML file.
//!
//! A manifest names a binary by hash and states everything a replay depends on
//! and the binary does not say: where to start and stop, the registers, extra
//! memory, patched bytes, and which places are inputs and outputs. Results are
//! not part of it. What a run should produce is known only to the tests.
//!
//! Paths in a manifest are relative to it.

mod macho;
mod pe;

pub(crate) use macho::is_macho;
pub use macho::{load_macho, load_macho_for};
pub use pe::load_pe;

use crate::cpu::Cpu;
use crate::decimal;
use crate::environment::Environment;
use crate::float::Format;
use crate::machine::{InputError, Machine};
use crate::mem::{Denied, Image, Isa, PAGE, Prot};
use crate::micro::{Family, Flag, Reg};
use crate::term::TermId;
use crate::word;
use goblin::elf::header::{EM_AARCH64, EM_X86_64};
use goblin::pe::header::{COFF_MACHINE_ARM64, COFF_MACHINE_X86, COFF_MACHINE_X86_64};
use serde::de::Error as _;
use serde::{Deserialize, Deserializer};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

#[derive(Debug, thiserror::Error)]
pub enum FixtureError {
    #[error("{path}: {source}")]
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    #[error("{path}: {what}")]
    Invalid { path: PathBuf, what: String },
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub name: String,
    /// What the region is and where the setup comes from.
    pub about: String,
    /// Path to a fixed-address image. Both `image` and `elf` are accepted in TOML.
    #[serde(alias = "image")]
    pub elf: PathBuf,
    /// SHA-256 of the binary, in hexadecimal.
    pub sha256: String,
    /// Address of the first instruction.
    pub start: u64,
    /// The run ends when it is about to execute this address.
    pub stop: u64,
    /// Initial RFLAGS. An x86 region needs them.
    pub rflags: Option<u64>,
    /// Initial N, Z, C and V at their positions in PSTATE, which are bits 31 to
    /// 28. An AArch64 region needs them.
    pub nzcv: Option<u64>,
    /// The rules that the system sets for an AArch64 program. Without them, the
    /// format of the image decides, see [`environment`].
    pub environment: Option<Environment>,
    /// Initial registers by name. Every other register is 0.
    #[serde(default)]
    pub registers: BTreeMap<String, u64>,
    /// Zeroed memory that the binary does not provide.
    #[serde(default)]
    pub map: Vec<Region>,
    /// Bytes that differ from the binary.
    #[serde(default)]
    pub patch: Vec<Patch>,
    #[serde(default)]
    pub input: Vec<Place>,
    #[serde(default)]
    pub output: Vec<Place>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Region {
    pub start: u64,
    pub len: u64,
    pub why: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    pub at: u64,
    /// Hexadecimal digits.
    pub bytes: String,
    pub why: String,
}

/// A named place in the state: a register or a range of memory. An input can
/// also be several registers that hold the same value.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Place {
    pub name: String,
    /// Registers by name, one byte or more from the low end.
    #[serde(default)]
    pub reg: Vec<String>,
    /// Address, if the place is in memory.
    pub mem: Option<u64>,
    /// Size in bytes. More than 8 is only possible in memory.
    pub size: u64,
    /// What the words of the place hold if they are floating-point numbers:
    /// `f16`, `bf16`, `f32` or `f64`. This only decides how they are written.
    #[serde(default, deserialize_with = "float_format")]
    pub format: Option<Format>,
    /// Names for words of a place in memory.
    #[serde(default, rename = "field")]
    pub fields: Vec<Field>,
}

fn float_format<'de, D: Deserializer<'de>>(source: D) -> Result<Option<Format>, D::Error> {
    let name = String::deserialize(source)?;
    let Some(format) = decimal::format_named(&name) else {
        return Err(D::Error::unknown_variant(&name, &decimal::FORMAT_NAMES));
    };

    Ok(Some(format))
}

/// A name for a word of eight bytes, or for several at equal distances. They
/// are called `name[0]`, `name[1]` and so on.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Field {
    pub name: String,
    /// Distance of the first one from the start of the place in bytes.
    pub at: u64,
    pub times: Option<u64>,
    /// Distance from one to the next.
    #[serde(default)]
    pub every: u64,
    /// The smallest and the largest value that the program around the region
    /// lets through. A replay does not look at them.
    #[serde(default)]
    pub min: u64,
    #[serde(default = "largest")]
    pub max: u64,
}

fn largest() -> u64 {
    u64::MAX
}

/// A part of a [`Place`] that is treated as one number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Word {
    pub name: String,
    /// Width in bits: 64, or less in a register or at the end of the place.
    pub width: u8,
    /// See [`Place::format`].
    pub format: Option<Format>,
    /// See [`Field::min`].
    pub min: u64,
    pub max: u64,
}

/// The bits of RFLAGS that can be set at the start: those of [`Flag`], the one
/// that always is, IF, IOPL, NT and ID.
///
/// A program can also set TF and AC. The first interrupts it after every
/// instruction and the second makes misaligned accesses fault, neither of
/// which is modelled. RF is never set between two instructions.
const POSSIBLE_FLAGS: u64 = Flag::RFLAGS_MASK | 1 << 1 | 1 << 9 | 3 << 12 | 1 << 14 | 1 << 21;

/// The bits of FPCR that RAX and the translations keep. Those that make
/// floating-point exceptions trap are not among them, and neither are those of
/// FEAT_AFP, which select other rules for NaNs and tiny numbers.
const FPCR_BITS: u64 = 0x07c8_0000;

/// The bits of FPSR that RAX and the translations keep.
const FPSR_BITS: u64 = 0xf800_009f;

/// The only bit of DIT.
const DIT_BITS: u64 = 1 << 24;

/// A fixture that is ready to run.
#[derive(Clone)]
pub struct Fixture {
    pub manifest: Manifest,
    pub image: Image,
    pub cpu: Cpu,
}

enum WordTarget {
    Whole { size: usize },
    Field { address: u64, size: usize },
}

impl Manifest {
    fn input_names(&self) -> String {
        let names: Vec<_> = self.input.iter().map(|p| p.name.as_str()).collect();

        if names.is_empty() {
            return "(none)".into();
        }

        names.join(", ")
    }

    /// Check a numeric assignment against a layout before an image exists.
    /// Call [`Self::validate_layout`] first when using a new declaration.
    pub fn check_word(&self, name: &str, value: u64) -> Result<(), String> {
        self.word_target(name, value).map(|_| ())
    }

    /// How the input or word with this name holds a floating-point number.
    /// `None` if it does not, or if there is none with the name.
    pub fn word_format(&self, name: &str) -> Option<Format> {
        self.input
            .iter()
            .flat_map(Place::words)
            .find(|word| word.name == name)?
            .format
    }

    fn word_target(&self, name: &str, value: u64) -> Result<WordTarget, String> {
        if let Some(place) = self.input.iter().find(|place| place.name == name) {
            let size = place.size;

            if size > 8 {
                return Err(format!(
                    "input {name:?} takes {size} bytes, use @FILE or a word name"
                ));
            }

            if size < 8 && value >> (8 * size) != 0 {
                let width = size * 8;

                return Err(format!(
                    "{value:#x} does not fit the {width}-bit input {name:?}"
                ));
            }

            return Ok(WordTarget::Whole {
                size: size as usize,
            });
        }

        for place in &self.input {
            let Some(mut address) = place.mem else {
                continue;
            };

            for word in place.words() {
                let size = usize::from(word.width / 8);

                if word.name == name {
                    word.check_value(value)?;

                    return Ok(WordTarget::Field { address, size });
                }

                address += size as u64;
            }
        }

        Err(format!(
            "no input or word {name:?}, inputs: {}",
            self.input_names()
        ))
    }

    /// Read the declaration alone, without opening the program image.
    pub fn read(path: &Path) -> Result<Self, FixtureError> {
        let text = String::from_utf8(read(path)?).map_err(|_| invalid(path, "not UTF-8"))?;
        let manifest: Self =
            toml::from_str(&text).map_err(|error| invalid(path, error.to_string()))?;

        if manifest.family().is_none() {
            return Err(invalid(path, "expected either rflags or nzcv"));
        }

        Ok(manifest)
    }

    /// The processor that the flags are for. `None` if there are none, or
    /// those of two processors.
    pub fn family(&self) -> Option<Family> {
        match (self.rflags, self.nzcv) {
            (Some(_), None) => Some(Family::X86),
            (None, Some(_)) => Some(Family::Aarch64),
            _ => None,
        }
    }

    /// Validate names, widths, fields and overlaps before a startup capture.
    /// Actual mappings are checked independently when the image is available.
    pub fn validate_layout(&self) -> Result<(), String> {
        self.check_places(None)
    }

    fn check_places(&self, image: Option<&Image>) -> Result<(), String> {
        for place in self.input.iter().chain(&self.output) {
            place.check(self.family(), image)?;
        }

        check_together(self)
    }

    /// The state at the first instruction, before the registers are set.
    fn initial_state(&self, isa: Isa) -> Result<Cpu, String> {
        let family = isa.family();
        let mut cpu = Cpu {
            pc: self.start,
            ..Cpu::new(family)
        };

        let (name, value, possible) = match (family, self.rflags, self.nzcv) {
            (Family::X86, Some(rflags), None) => ("rflags", rflags, POSSIBLE_FLAGS),
            (Family::Aarch64, None, Some(nzcv)) => ("nzcv", nzcv, Flag::NZCV_MASK),
            (Family::X86, ..) => return Err("an x86 region needs rflags and no nzcv".into()),
            (Family::Aarch64, ..) => {
                return Err("an AArch64 region needs nzcv and no rflags".into());
            }
        };
        let bad = value & !possible;

        if bad != 0 {
            return Err(format!(
                "{name} has bits that a replay does not allow: {bad:#x}"
            ));
        }

        match family {
            Family::X86 => cpu.set_rflags(value),
            Family::Aarch64 => cpu.set_nzcv(value),
        }

        Ok(cpu)
    }

    /// Whether a run can start and stop where the manifest says.
    fn check_boundaries(&self, isa: Isa) -> Result<(), String> {
        let last = self.start.max(self.stop);

        if isa == Isa::I386 && last > u32::MAX.into() {
            return Err("region boundaries exceed i386 address space".into());
        }

        if isa == Isa::Aarch64 && !(self.start | self.stop).is_multiple_of(4) {
            return Err("region boundaries are not multiples of 4".into());
        }

        Ok(())
    }
}

impl Fixture {
    pub fn load(path: &Path) -> Result<Fixture, FixtureError> {
        let manifest = Manifest::read(path)?;

        Fixture::new(manifest, path)
    }

    /// `path` is where the manifest is, or would be.
    pub fn new(manifest: Manifest, path: &Path) -> Result<Fixture, FixtureError> {
        let elf_path = path.parent().unwrap_or(Path::new(".")).join(&manifest.elf);
        let elf = read(&elf_path)?;

        Self::from_bytes(manifest, path, &elf)
    }

    /// Prepare a region from the bytes of an ELF file, a PE file or a Mach-O
    /// file, see [`load_elf`], [`load_pe`] and [`load_macho_for`]. This includes
    /// Linux captures held in memory. Hash and setup validation are the same as
    /// for a file-backed fixture. The path is used in diagnostics.
    pub fn from_bytes(manifest: Manifest, path: &Path, bytes: &[u8]) -> Result<Self, FixtureError> {
        let environment = manifest
            .environment
            .clone()
            .unwrap_or_else(|| environment(bytes));

        Self::prepare(manifest, path, bytes, |bytes| {
            if bytes.starts_with(b"MZ") {
                load_pe(bytes)
            } else if macho::is_macho(bytes) {
                load_macho_for(bytes, &environment)
            } else {
                load_elf(bytes)
            }
        })
    }

    /// Place raw, headerless x86-64 code at a caller-supplied address.
    /// Extra mappings and initial data come from the same manifest as usual.
    pub fn from_flat(
        manifest: Manifest,
        path: &Path,
        bytes: &[u8],
        base: u64,
    ) -> Result<Self, FixtureError> {
        Self::from_flat_in(Isa::X86_64, manifest, path, bytes, base)
    }

    /// Like [`Self::from_flat`] with code of the given instruction set.
    pub fn from_flat_in(
        isa: Isa,
        manifest: Manifest,
        path: &Path,
        bytes: &[u8],
        base: u64,
    ) -> Result<Self, FixtureError> {
        Self::prepare(manifest, path, bytes, |code| {
            let mut image = Image::for_isa(isa);
            image.try_map_zero(base, code.len() as u64, Prot::CODE)?;
            image.write(base, code).expect("mapped above");

            Ok(image)
        })
    }

    fn prepare(
        manifest: Manifest,
        path: &Path,
        bytes: &[u8],
        load: impl FnOnce(&[u8]) -> Result<Image, String>,
    ) -> Result<Self, FixtureError> {
        let image_path = path.parent().unwrap_or(Path::new(".")).join(&manifest.elf);
        let hash = hex(&Sha256::digest(bytes));

        if hash != manifest.sha256 {
            let what = format!("SHA-256 is {hash}, the manifest says {}", manifest.sha256);

            return Err(invalid(&image_path, what));
        }

        let image = load(bytes).map_err(|what| invalid(&image_path, what))?;

        Self::from_image(manifest, path, image)
    }

    /// Prepare a region in memory that is there already, such as that of a
    /// [capture](crate::capture). The memory can be more than a file would hold.
    /// So the hash in the manifest is not compared with anything, and only
    /// reports show it. The path is used in diagnostics.
    pub fn from_image(
        manifest: Manifest,
        path: &Path,
        mut image: Image,
    ) -> Result<Self, FixtureError> {
        let isa = image.isa();
        manifest
            .check_boundaries(isa)
            .map_err(|what| invalid(path, what))?;

        if let Some(environment) = &manifest.environment {
            if isa.family() != Family::Aarch64 {
                return Err(invalid(path, "only an AArch64 region has an environment"));
            }

            image.set_environment(environment.clone());
        }

        for region in &manifest.map {
            image
                .try_map_zero(region.start, region.len, Prot::DATA)
                .map_err(|e| invalid(path, format!("bad region: {e}")))?;
        }

        for patch in &manifest.patch {
            let bytes = unhex(&patch.bytes)
                .ok_or_else(|| invalid(path, format!("bad patch bytes {:?}", patch.bytes)))?;
            image
                .write(patch.at, &bytes)
                .map_err(|a| invalid(path, format!("patch of unmapped address {a:#x}")))?;
        }

        let mut cpu = manifest
            .initial_state(isa)
            .map_err(|what| invalid(path, what))?;

        for (name, &value) in &manifest.registers {
            let register = register(name).map_err(|error| invalid(path, error))?;
            let bytes = (64 - value.leading_zeros()).div_ceil(8);

            check_register(isa, register, u64::from(bytes))
                .and_then(|()| check_environment(&image, register))
                .and_then(|()| check_control_bits(register, value, image.environment()))
                .map_err(|error| invalid(path, error))?;

            cpu.set(register, value);
        }

        if image.environment().exception_vectors {
            let active = (cpu.reg(Reg::MODE) >> 2) as u8;
            if cpu.reg(Reg::stack(active)) != 0 {
                return Err(invalid(path, "use sp for the active stack pointer"));
            }
        }

        manifest
            .check_places(Some(&image))
            .map_err(|error| invalid(path, error))?;

        Ok(Fixture {
            manifest,
            image,
            cpu,
        })
    }

    pub fn input(&self, name: &str) -> Option<&Place> {
        self.manifest.input.iter().find(|p| p.name == name)
    }

    pub fn output(&self, name: &str) -> Option<&Place> {
        self.manifest.output.iter().find(|p| p.name == name)
    }

    pub(crate) fn input_names(&self) -> String {
        self.manifest.input_names()
    }

    /// Set a scalar input or one word of a larger input by its exact name
    /// from [`Self::input_words`]. Other bytes are unchanged. As with
    /// [`Self::set`], this checks the width. Field ranges guide exploration
    /// and do not restrict concrete runs.
    pub fn set_word(&mut self, name: &str, value: u64) -> Result<(), String> {
        match self.manifest.word_target(name, value)? {
            WordTarget::Whole { size } => self.set_bytes(name, &value.to_le_bytes()[..size]),
            WordTarget::Field { address, size } => self
                .image
                .write(address, &value.to_le_bytes()[..size])
                .map_err(|at| format!("input {name:?} covers unmapped address {at:#x}")),
        }
    }

    /// Give an input of up to eight bytes a value.
    pub fn set(&mut self, name: &str, value: u64) -> Result<(), String> {
        let size = self.input(name).ok_or(format!("no input {name:?}"))?.size;
        if size > 8 || size < 8 && value >> (8 * size) != 0 {
            return Err(format!("{value:#x} does not fit input {name:?}"));
        }
        self.set_bytes(name, &value.to_le_bytes()[..size as usize])
    }

    /// Give an input a value, byte by byte.
    pub fn set_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let place = self
            .input(name)
            .ok_or(format!("no input {name:?}"))?
            .clone();
        if place.size != bytes.len() as u64 {
            let have = bytes.len();
            let want = place.size;
            return Err(format!("input {name:?} takes {want} bytes, not {have}"));
        }
        if let Some(at) = place.mem {
            return self
                .image
                .write(at, bytes)
                .map_err(|a| format!("input {name:?} covers unmapped address {a:#x}"));
        }
        let keep = u64::MAX.checked_shl(8 * place.size as u32).unwrap_or(0);
        let mut word = [0; 8];
        word[..bytes.len()].copy_from_slice(bytes);
        for name in &place.reg {
            let r = register(name)?;
            let value = self.cpu.reg(r) & keep | u64::from_le_bytes(word);
            self.cpu.set(r, value);
        }
        Ok(())
    }

    /// The words of all inputs. Every list of input values has this order.
    pub fn input_words(&self) -> Vec<Word> {
        let inputs = &self.manifest.input;
        inputs.iter().flat_map(Place::words).collect()
    }

    /// The words of all outputs.
    pub fn output_words(&self) -> Vec<Word> {
        let outputs = &self.manifest.output;
        outputs.iter().flat_map(Place::words).collect()
    }

    /// Value of every word of the inputs.
    pub fn values(&self) -> Vec<u64> {
        let mut out = Vec::new();
        for place in &self.manifest.input {
            let mut at = 0;
            for word in place.words() {
                let n = word.width as usize / 8;
                let mut bytes = [0; 8];
                match place.mem {
                    None => {
                        let value = self.cpu.reg(place.registers()[0]).to_le_bytes();
                        bytes[..n].copy_from_slice(&value[..n]);
                    }
                    Some(start) => {
                        let value = self.image.read(start + at, n);
                        bytes[..n].copy_from_slice(&value.expect("checked with the manifest"));
                    }
                }
                out.push(u64::from_le_bytes(bytes));
                at += n as u64;
            }
        }
        out
    }

    /// Give every word a value in [`Self::input_words`] order. Panics on
    /// a wrong count or width. Use [`Self::try_set_values`] for external data.
    pub fn set_values(&mut self, values: &[u64]) {
        self.try_set_values(values)
            .expect("one value for each word");
    }

    /// Set all input words. Reject a wrong count or a value that does not
    /// fit before changing any register or byte.
    pub fn try_set_values(&mut self, values: &[u64]) -> Result<(), String> {
        let words = self.input_words();
        if words.len() != values.len() {
            return Err(format!(
                "expected {} input words, received {}",
                words.len(),
                values.len()
            ));
        }
        for (word, &value) in words.iter().zip(values) {
            word.check_value(value)?;
        }
        let mut pairs = words.iter().zip(values);
        for i in 0..self.manifest.input.len() {
            let place = &self.manifest.input[i];
            let name = place.name.clone();
            let mut bytes = Vec::new();
            while bytes.len() < place.size as usize {
                let (word, value) = pairs.next().expect("validated word count");
                bytes.extend(&value.to_le_bytes()[..word.width as usize / 8]);
            }
            self.set_bytes(&name, &bytes)?;
        }
        Ok(())
    }

    /// Turn all inputs into variables, in the order of [`Fixture::input_words`].
    pub fn symbolize(&self, machine: &mut Machine) -> Result<(), InputError> {
        for place in &self.manifest.input {
            place.symbolize(machine)?;
        }
        Ok(())
    }

    /// A term for every word of the outputs.
    pub fn results(&self, machine: &mut Machine) -> Result<Vec<TermId>, Denied> {
        let mut out = Vec::new();
        for place in &self.manifest.output {
            out.extend(place.terms(machine)?);
        }
        Ok(out)
    }
}

/// What a place cannot know by itself: names say which one is meant, no two
/// inputs share a byte, and an output is one register.
fn check_together(manifest: &Manifest) -> Result<(), String> {
    for places in [&manifest.input, &manifest.output] {
        let mut names = BTreeSet::new();
        for place in places {
            let mut own: Vec<String> = place.words().into_iter().map(|w| w.name).collect();
            // Only the single word of a place is the same thing as the place.
            if own.len() > 1 || own[0] != place.name {
                own.push(place.name.clone());
            }
            for name in own {
                if names.contains(&name) {
                    return Err(format!("two inputs or two outputs are called {name:?}"));
                }
                names.insert(name);
            }
        }
    }
    let mut registers = Vec::new();
    let mut memory = Vec::new();
    for place in &manifest.input {
        for (name, reg) in place.reg.iter().zip(place.registers()) {
            if registers.contains(&reg) {
                return Err(format!("{name} is an input twice"));
            }
            registers.push(reg);
        }
        memory.extend(place.mem.map(|at| (at, at + (place.size - 1), &place.name)));
    }
    memory.sort();
    if let Some(two) = memory.windows(2).find(|two| two[1].0 <= two[0].1) {
        let [a, b] = [two[0].2, two[1].2];
        return Err(format!("the inputs {a:?} and {b:?} overlap"));
    }
    match manifest.output.iter().find(|place| place.reg.len() > 1) {
        Some(place) => Err(format!("the output {:?} has two registers", place.name)),
        None => Ok(()),
    }
}

impl Word {
    fn check_value(&self, value: u64) -> Result<(), String> {
        if value & !word::mask(self.width) != 0 {
            return Err(format!(
                "{value:#x} does not fit the {}-bit word {:?}",
                self.width, self.name
            ));
        }
        Ok(())
    }
}

impl Place {
    /// `family` is what the manifest says about the processor. An image says
    /// it as well, and which memory there is.
    fn check(&self, family: Option<Family>, image: Option<&Image>) -> Result<(), String> {
        let name = &self.name;

        match (self.mem, self.reg.len()) {
            (Some(_), 0) => {}
            (None, 1..) if (1..=8).contains(&self.size) => {}
            _ => return Err(format!("{name:?} is neither registers nor memory")),
        }

        for reg in &self.reg {
            let register = register(reg)?;

            if let Some(image) = image {
                check_register(image.isa(), register, self.size)?;
                check_environment(image, register)?;
            }

            if possible_bits(register).is_some() || register == Reg::EXCLUSIVE {
                return Err(format!("{name:?} is in {register}, a control register"));
            }
        }

        // Every word has to be one number.
        if let Some(format) = self.format {
            let bytes = u64::from(format.width() / 8);
            let is_array = format == Format::Double && self.size.is_multiple_of(bytes);

            if self.size != bytes && !is_array {
                let format = decimal::format_name(format);
                let size = self.size;

                return Err(format!("{name:?} has {size} bytes, not one {format}"));
            }
        }

        if let Some(at) = self.mem {
            let last = self.size.checked_sub(1).and_then(|n| at.checked_add(n));
            let last = last.ok_or(format!("{name:?} has no size or wraps"))?;

            if let Some(image) = image {
                let mut pages = (at..=last).step_by(PAGE).chain([last]);

                if let Some(a) = pages.find(|&a| !image.is_mapped(a)) {
                    return Err(format!("{name:?} covers unmapped address {a:#x}"));
                }
            } else {
                // If nothing is known, the larger address space is allowed. The
                // image decides later.
                let family = family.unwrap_or(Family::Aarch64);
                Image::page_count(family, at, self.size)?;
            }
        }

        let mut named = BTreeSet::new();

        for field in &self.fields {
            let bad = |what: &str| Err(format!("field {:?} of {name:?} {what}", field.name));

            if self.mem.is_none() || field.min > field.max {
                return bad("is not in memory or accepts nothing");
            }

            let times = field.times.unwrap_or(1);

            if !(1..=self.size).contains(&times) || times > 1 && field.every == 0 {
                return bad("has no number or no distance");
            }

            for i in 0..times {
                let at = i
                    .checked_mul(field.every)
                    .and_then(|n| n.checked_add(field.at));

                match at {
                    Some(at) if at % 8 == 0 && at < self.size && self.size - at >= 8 => {
                        if !named.insert(at) {
                            return bad("covers a word that has a name");
                        }
                    }
                    _ => return bad("is not a word of it"),
                }
            }
        }

        Ok(())
    }

    /// The registers of the place.
    pub fn registers(&self) -> Vec<Reg> {
        let find = |name| Reg::from_name(name).expect("checked when the manifest was read");
        self.reg.iter().map(|name| find(name)).collect()
    }

    /// The bytes that a machine holds in the place.
    pub fn read(&self, machine: &mut Machine) -> Result<Vec<u8>, Denied> {
        if let Some(at) = self.mem {
            return machine.mem.read(at, self.size as usize);
        }
        let value = machine.cpu.reg(self.registers()[0]);
        Ok(value.to_le_bytes()[..self.size as usize].to_vec())
    }

    /// The words of the place, the lowest first. In memory they have eight
    /// bytes where possible, and those without a name are called after their
    /// distance from the start. A register is one word.
    pub fn words(&self) -> Vec<Word> {
        if self.mem.is_none() {
            let width = 8 * self.size as u8;
            return vec![Word {
                name: self.name.clone(),
                width,
                format: self.format,
                min: 0,
                max: word::mask(width),
            }];
        }
        let mut out = Vec::new();
        let mut at = 0;
        while at < self.size {
            let n = [8, 4, 2, 1].into_iter().find(|&n| at + n <= self.size);
            let n = n.expect("one byte fits");
            let name = if n == self.size {
                self.name.clone()
            } else {
                format!("{}[{at}]", self.name)
            };
            out.push(Word {
                name,
                width: 8 * n as u8,
                format: self.format,
                min: 0,
                max: word::mask(8 * n as u8),
            });
            at += n;
        }
        for field in &self.fields {
            for i in 0..field.times.unwrap_or(1) {
                let word = &mut out[((field.at + i * field.every) / 8) as usize];
                word.name = match field.times {
                    None => field.name.clone(),
                    Some(_) => format!("{}[{i}]", field.name),
                };
                (word.min, word.max) = (field.min, field.max);
            }
        }
        out
    }

    /// What a machine holds in the place, as one term for each word.
    pub fn terms(&self, machine: &mut Machine) -> Result<Vec<TermId>, Denied> {
        let Some(start) = self.mem else {
            let (reg, w) = (self.registers()[0], 8 * self.size as u8);
            let term = match machine.reg_term(reg) {
                Some(t) => t,
                None => machine.graph.constant(64, machine.cpu.reg(reg)),
            };
            return Ok(vec![machine.graph.extract(term, 0, w)]);
        };
        let mut at = start;
        let mut out = Vec::new();
        for w in self.words().iter().map(|word| word.width) {
            let value = machine.mem.load(at, w / 8)?;
            let term = machine.mem.load_term(&mut machine.graph, at, w / 8);
            out.push(term.unwrap_or_else(|| machine.graph.constant(w, value)));
            at += w as u64 / 8;
        }
        Ok(out)
    }

    /// Turn what a machine holds in the place into inputs, one for each of its
    /// [`Place::words`].
    pub fn symbolize(&self, machine: &mut Machine) -> Result<Vec<TermId>, InputError> {
        let Some(mut at) = self.mem else {
            let (regs, size) = (self.registers(), self.size as u8);
            return Ok(vec![machine.symbolize_regs(&self.name, &regs, size)?]);
        };
        let mut out = Vec::new();
        for word in self.words() {
            let size = word.width as u64 / 8;
            out.extend(machine.symbolize_mem(&word.name, at, size)?);
            at += size;
        }
        Ok(out)
    }
}

/// Whether a processor has a register and `bytes` fit into it.
fn check_register(isa: Isa, reg: Reg, bytes: u64) -> Result<(), String> {
    if reg.family() != isa.family() {
        return Err(format!("{reg} is not a register of {}", isa.name()));
    }

    match isa {
        Isa::I386 => check_i386_register(reg, bytes),
        Isa::X86_64 | Isa::Aarch64 => Ok(()),
    }
}

/// The bits of a register that decides how instructions work. It has no others,
/// so a program could not see them. `None` for a register with data.
fn possible_bits(reg: Reg) -> Option<u64> {
    match reg {
        Reg::FPCR => Some(FPCR_BITS),
        Reg::FPSR => Some(FPSR_BITS),
        Reg::DIT => Some(DIT_BITS),
        Reg(153..=169) => Some(0xffff),
        Reg::SVCR => Some(3),
        Reg::MODE => Some(13),
        Reg::DAIF => Some(0x3c0),
        Reg(269..=290) => Some(u64::MAX),
        _ => None,
    }
}

fn check_environment(image: &Image, reg: Reg) -> Result<(), String> {
    if reg.0 >= Reg::MODE.0 && !image.environment().exception_vectors {
        return Err(format!("{reg} requires exception_vectors"));
    }

    if matches!(reg, Reg(170..=233)) && !image.environment().wide_vectors {
        return Err(format!("{reg} requires wide_vectors"));
    }

    if matches!(reg, Reg(234..=266)) && image.environment().wide_vectors {
        return Err(format!("{reg} requires VL=SVL=128"));
    }

    Ok(())
}

fn check_control_bits(reg: Reg, value: u64, environment: &Environment) -> Result<(), String> {
    if reg == Reg::MODE && !matches!(value, 0 | 5 | 9 | 13) {
        return Err("mode must select EL0t, EL1h, EL2h or EL3h".into());
    }

    let Some(mut possible) = possible_bits(reg) else {
        return Ok(());
    };
    if environment.wide_vectors && matches!(reg, Reg(153..=169)) {
        possible = u64::from(u32::MAX);
    }
    let bad = value & !possible;

    if bad != 0 {
        return Err(format!(
            "{reg} has bits that a replay does not allow: {bad:#x}"
        ));
    }

    Ok(())
}

fn check_i386_register(reg: Reg, bytes: u64) -> Result<(), String> {
    let extended_gpr = reg.is_gpr() && reg.0 > Reg::RDI.0;
    let extended_vector = (Reg::xmm(8, 0).0..=Reg::xmm(15, 1).0).contains(&reg.0);

    if extended_gpr || extended_vector {
        return Err(format!("{reg} is unavailable in i386 mode"));
    }

    if bytes > 4 && (reg.is_gpr() || matches!(reg, Reg::FS_BASE | Reg::GS_BASE)) {
        return Err(format!("{reg} holds at most 4 bytes in i386 mode"));
    }

    Ok(())
}

fn register(name: &str) -> Result<Reg, String> {
    Reg::from_name(name)
        .filter(|&r| r != Reg::SYSTEM_FLAGS)
        .ok_or(format!("no register {name:?}"))
}

/// The processor that the header of an image names. `None` if it is no ELF, PE
/// or Mach-O file, or one for another processor. This looks at nothing else in
/// the file. Whether it can be loaded is for the loaders to say.
pub fn processor(bytes: &[u8]) -> Option<Family> {
    if macho::is_macho(bytes) {
        return Some(Family::Aarch64);
    }

    let half = |at: usize| {
        let bytes = bytes.get(at..)?.first_chunk()?;

        Some(u16::from_le_bytes(*bytes))
    };

    if bytes.starts_with(b"\x7fELF") {
        return match half(18)? {
            EM_X86_64 => Some(Family::X86),
            EM_AARCH64 => Some(Family::Aarch64),
            _ => None,
        };
    }

    if bytes.starts_with(b"MZ") {
        let header = usize::from(half(0x3e)?) << 16 | usize::from(half(0x3c)?);

        return match half(header + 4)? {
            COFF_MACHINE_X86 | COFF_MACHINE_X86_64 => Some(Family::X86),
            COFF_MACHINE_ARM64 => Some(Family::Aarch64),
            _ => None,
        };
    }

    None
}

/// The rules that a program in this image gets if its manifest has none: those
/// of macOS for a Mach-O file, and otherwise the default. The code of x86 has no
/// use for them.
pub fn environment(bytes: &[u8]) -> Environment {
    if macho::is_macho(bytes) {
        return macho::environment(bytes);
    }

    Environment::default()
}

/// The type of a program header that names memory which a snapshot of a program
/// leaves out, see [`to_elf`](crate::capture::to_elf). It is one of those that
/// ELF gives to operating systems, and no file but a snapshot has it.
pub(crate) const PT_LEFT_OUT: u32 = 0x6465_7669;

/// Map the loadable segments of an ELF file at their addresses.
///
/// The parts of a page that no segment covers read as 0. The dynamic section,
/// if there is one, has no effect.
pub fn load_elf(bytes: &[u8]) -> Result<Image, String> {
    let elf = goblin::elf::Elf::parse(bytes).map_err(|e| e.to_string())?;
    let isa = match elf.header.e_machine {
        EM_X86_64 if elf.is_64 => Isa::X86_64,
        EM_AARCH64 if elf.is_64 && elf.little_endian => Isa::Aarch64,
        _ => return Err("not an x86-64 or little-endian AArch64 ELF file".into()),
    };
    let mut image = Image::for_isa(isa);
    let mut absent = Vec::new();

    for ph in &elf.program_headers {
        if ph.p_type == PT_LEFT_OUT {
            let end = ph.p_vaddr.saturating_add(ph.p_memsz);
            absent.push(ph.p_vaddr..end);
        }
    }

    image
        .set_absent(absent)
        .map_err(|e| format!("bad range that is left out: {e}"))?;

    for ph in &elf.program_headers {
        if ph.p_type != goblin::elf::program_header::PT_LOAD || ph.p_memsz == 0 {
            continue;
        }
        let file = usize::try_from(ph.p_offset)
            .ok()
            .zip(usize::try_from(ph.p_filesz).ok())
            .and_then(|(at, len)| bytes.get(at..at.checked_add(len)?))
            .filter(|_| ph.p_filesz <= ph.p_memsz)
            .ok_or("a segment reaches past the end of the file")?;
        let prot = Prot {
            write: ph.is_write(),
            exec: ph.is_executable(),
        };
        image
            .try_map_zero(ph.p_vaddr, ph.p_memsz, prot)
            .map_err(|e| format!("bad segment: {e}"))?;
        image.write(ph.p_vaddr, file).expect("mapped above");
    }
    Ok(image)
}

fn read(path: &Path) -> Result<Vec<u8>, FixtureError> {
    std::fs::read(path).map_err(|source| FixtureError::Io {
        path: path.into(),
        source,
    })
}

fn invalid(path: &Path, what: impl Into<String>) -> FixtureError {
    FixtureError::Invalid {
        path: path.into(),
        what: what.into(),
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

fn unhex(text: &str) -> Option<Vec<u8>> {
    if !text.is_ascii() || !text.len().is_multiple_of(2) {
        return None;
    }
    let digit = |c: u8| (c as char).to_digit(16).map(|d| d as u8);
    text.as_bytes()
        .chunks(2)
        .map(|pair| Some(digit(pair[0])? << 4 | digit(pair[1])?))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An ELF file with one program header and four bytes of content.
    fn elf(vaddr: u64, offset: u64, filesz: u64, memsz: u64, flags: u32) -> Vec<u8> {
        let mut f = vec![0x7f, b'E', b'L', b'F', 2, 1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        f.extend([2u16, 62].iter().flat_map(|v| v.to_le_bytes()));
        f.extend(1u32.to_le_bytes());
        f.extend([vaddr, 64, 0].iter().flat_map(|v| v.to_le_bytes()));
        f.extend(0u32.to_le_bytes());
        let counts = [64u16, 56, 1, 64, 0, 0];
        f.extend(counts.iter().flat_map(|v| v.to_le_bytes()));
        f.extend([1u32, flags].iter().flat_map(|v| v.to_le_bytes()));
        let sizes = [offset, vaddr, vaddr, filesz, memsz, 0x1000];
        f.extend(sizes.iter().flat_map(|v| v.to_le_bytes()));
        assert_eq!(f.len(), 120);
        f.extend([1, 2, 3, 4]);
        f
    }

    #[test]
    fn segments_are_mapped_with_their_protection() {
        let image = load_elf(&elf(0x40_0ffe, 120, 4, 0x1004, 5)).unwrap();
        assert_eq!(image.read(0x40_0ffd, 6), Some(vec![0, 1, 2, 3, 4, 0]));
        assert_eq!(image.prot(0x40_0ffe), Some(Prot::CODE));
        assert!(image.is_mapped(0x40_2fff) && !image.is_mapped(0x40_3000));
        assert!(!image.is_mapped(0x3f_ffff));
        let image = load_elf(&elf(0x40_0000, 120, 4, 4, 6)).unwrap();
        assert_eq!(image.prot(0x40_0000), Some(Prot::DATA));
    }

    #[test]
    fn malformed_files_are_refused() {
        assert!(load_elf(b"MZ").is_err());
        for bad in [
            elf(0x40_0000, 120, 5, 5, 5),
            elf(0x40_0000, u64::MAX, 4, 4, 5),
            elf(0x40_0000, 120, 4, 3, 5),
            elf(u64::MAX - 2, 120, 4, 4, 5),
            elf((1 << 47) - 4, 120, 4, 5, 5),
            elf(0x40_0000, 120, 4, 1 << 40, 5),
        ] {
            assert!(load_elf(&bad).is_err());
        }
        // RISC-V.
        let mut other_machine = elf(0x40_0000, 120, 4, 4, 5);
        other_machine[18] = 0xf3;
        assert!(load_elf(&other_machine).is_err());
        assert_eq!(processor(&other_machine), None);
    }

    #[test]
    fn the_header_names_the_instruction_set() {
        let mut file = elf(0x40_0000, 120, 4, 4, 5);

        assert_eq!(load_elf(&file).unwrap().isa(), Isa::X86_64);
        assert_eq!(processor(&file), Some(Family::X86));

        file[18] = EM_AARCH64 as u8;

        assert_eq!(load_elf(&file).unwrap().isa(), Isa::Aarch64);
        assert_eq!(processor(&file), Some(Family::Aarch64));

        // Big-endian.
        file[5] = 2;
        assert!(load_elf(&file).is_err());
    }

    #[test]
    fn hexadecimal() {
        assert_eq!(unhex("00fFa1"), Some(vec![0, 0xff, 0xa1]));
        assert_eq!(unhex(""), Some(vec![]));
        for bad in ["0", "0g", "+1", "\u{e9}"] {
            assert_eq!(unhex(bad), None, "{bad}");
        }
        assert_eq!(hex(&[0, 0xff, 0xa1]), "00ffa1");
    }

    fn fixture() -> Fixture {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/engine-round.toml");
        Fixture::load(&path).unwrap()
    }

    #[test]
    fn inputs_reach_their_places() {
        let mut f = fixture();
        f.cpu.set(Reg::gpr(9), 0x1111_2222_3333_4444);
        f.set("a4", 0x8765_4321).unwrap();
        assert_eq!(f.cpu.reg(Reg::gpr(9)), 0x1111_2222_8765_4321);
        f.set("a5", 0xa1b2_c3d4).unwrap();
        let at = f.input("a5").unwrap().mem.unwrap();
        assert_eq!(f.image.read(at, 4), Some(vec![0xd4, 0xc3, 0xb2, 0xa1]));
        assert!(f.set("a4", 1 << 32).is_err());
        assert!(f.set("status", 1).is_err(), "an output");
        assert!(f.set_bytes("a5", &[0; 3]).is_err());
        let mut machine = Machine::new(std::sync::Arc::new(f.image.clone()), f.cpu.clone());
        for (name, want) in [("a4", 0x8765_4321u32), ("a5", 0xa1b2_c3d4)] {
            let place = f.input(name).unwrap();
            assert_eq!(place.read(&mut machine).unwrap(), want.to_le_bytes());
            let terms = place.symbolize(&mut machine).unwrap();
            assert_eq!(terms.len(), 1);
            assert_eq!(machine.graph.width(terms[0]), 32);
        }
    }

    #[test]
    fn places_are_checked() {
        let image = fixture().image;
        let place = |reg: &[&str], mem, size| Place {
            name: "p".into(),
            reg: reg.iter().map(|r| r.to_string()).collect(),
            mem,
            size,
            format: None,
            fields: Vec::new(),
        };
        for good in [
            place(&["rax", "r9"], None, 8),
            place(&[], Some(0x100_0000), 0x1000),
        ] {
            good.check(None, Some(&image)).unwrap();
        }
        for bad in [
            place(&[], None, 8),
            place(&["rax"], Some(0x100_0000), 8),
            place(&["rax"], None, 9),
            place(&["rax"], None, 0),
            place(&["rex"], None, 8),
            place(&[], Some(0x100_0000), 0x1001),
            place(&[], Some(0x100_0000), 0),
            place(&[], Some(u64::MAX), 2),
        ] {
            assert!(bad.check(None, Some(&image)).is_err(), "{bad:?}");
        }
    }

    /// A format has to fit every word. An array in memory consists of doubles,
    /// because its words have eight bytes.
    #[test]
    fn places_can_hold_floating_point_numbers() {
        let mut image = Image::for_isa(Isa::Aarch64);
        image.map_zero(0x100_0000, PAGE as u64, Prot::DATA);
        let place = |size: u64, format: &str| -> Result<Place, String> {
            let start = "name = \"p\"\nmem = 0x1000000";
            let text = format!("{start}\nsize = {size}\nformat = \"{format}\"");
            let place: Place = toml::from_str(&text).map_err(|e| e.to_string())?;
            place.check(None, Some(&image))?;

            Ok(place)
        };

        for (size, format, expected) in [
            (2, "f16", Format::Half),
            (2, "bf16", Format::Brain),
            (4, "f32", Format::Single),
            (8, "f64", Format::Double),
            (24, "f64", Format::Double),
        ] {
            let words = place(size, format).unwrap().words();
            assert!(words.iter().all(|word| word.format == Some(expected)));
        }

        for (size, format) in [(8, "f32"), (4, "f64"), (12, "f64"), (4, "f16"), (8, "f80")] {
            assert!(place(size, format).is_err(), "{size} bytes of {format}");
        }
    }

    #[test]
    fn words_have_names_and_limits() {
        let image = fixture().image;
        let place = |fields: &str| -> Place {
            let text = format!("name = \"p\"\nmem = 0x1000000\nsize = 44\n{fields}");
            toml::from_str(&text).unwrap()
        };
        let row = "[[field]]\nname = \"x\"\nat = 8\ntimes = 2\nevery = 16\nmin = 1\nmax = 9\n";
        let one = "[[field]]\nname = \"n\"\nat = 0\n";
        let good = place(&format!("{row}{one}"));
        good.check(None, Some(&image)).unwrap();
        let words = good.words();
        let names: Vec<&str> = words.iter().map(|w| &*w.name).collect();
        assert_eq!(names, ["n", "x[0]", "p[16]", "x[1]", "p[32]", "p[40]"]);
        assert_eq!((words[3].min, words[3].max), (1, 9));
        assert_eq!((words[2].min, words[2].max), (0, u64::MAX));
        assert_eq!((words[5].width, words[5].max), (32, 0xffff_ffff));
        for bad in [
            "[[field]]\nname = \"x\"\nat = 4",
            "[[field]]\nname = \"x\"\nat = 40",
            "[[field]]\nname = \"x\"\nat = 0\ntimes = 0",
            "[[field]]\nname = \"x\"\nat = 0\ntimes = 2",
            "[[field]]\nname = \"x\"\nat = 0\ntimes = 9\nevery = 8",
            "[[field]]\nname = \"x\"\nat = 0\nmin = 2\nmax = 1",
            "[[field]]\nname = \"x\"\nat = 0\n[[field]]\nname = \"y\"\nat = 0",
        ] {
            assert!(place(bad).check(None, Some(&image)).is_err(), "{bad}");
        }
        let mut register = place(one);
        (register.mem, register.size) = (None, 8);
        register.reg = vec!["rax".into()];
        assert!(register.check(None, Some(&image)).is_err());
    }

    #[test]
    fn wrong_manifests_are_refused() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/engine-round.toml");
        let good = fixture().manifest;
        Fixture::new(good.clone(), &path).unwrap();
        let refused = |change: fn(&mut Manifest), why: &str| {
            let mut manifest = good.clone();
            change(&mut manifest);
            let error = Fixture::new(manifest, &path).err().unwrap().to_string();
            assert!(error.contains(why), "{error}");
        };
        refused(|m| m.sha256 = "0".repeat(64), "SHA-256");
        refused(|m| m.elf = "missing".into(), "missing");
        refused(|m| m.map[0].len = 0, "bad region");
        refused(|m| m.map[0].start = u64::MAX, "bad region");
        refused(|m| m.map[0].len = 1 << 40, "too much memory");
        refused(|m| m.patch[0].at = u64::MAX, "unmapped");
        refused(|m| m.patch[0].bytes = "0".into(), "bad patch");
        refused(|m| m.patch[0].at = 1 << 40, "unmapped");
        refused(|m| m.input[0].reg[0] = "r99".into(), "r99");
        refused(|m| m.registers.extend([("eax".into(), 1)]), "eax");
        refused(|m| m.input[1].name = "a4".into(), "are called \"a4\"");
        refused(|m| m.output[1].name = "object".into(), "are called");
        refused(|m| m.input[0].reg.push("r9".into()), "twice");
        fn again(m: &mut Manifest, input: usize, later: u64) {
            let mut place = m.input[input].clone();
            place.name = "b".into();
            place.mem = place.mem.map(|at| at + later);
            m.input.push(place);
        }
        refused(|m| again(m, 0, 0), "twice");
        refused(|m| m.input[0].reg.push("R9".into()), "twice");
        refused(|m| again(m, 1, 3), "overlap");
        let mut beside = good.clone();
        again(&mut beside, 1, 4);
        Fixture::new(beside, &path).unwrap();
        refused(|m| m.output[1].reg.push("rbx".into()), "two registers");
        refused(|m| m.rflags = Some(1 << 18 | 2), "0x40000");
        refused(|m| m.rflags = Some(1 << 16 | 1 << 8 | 0x202), "0x10100");
        refused(|m| m.rflags = None, "needs rflags");
        refused(|m| m.nzcv = Some(0), "no nzcv");
        let unknown = toml::from_str::<Manifest>("name = \"x\"\nspeed = 1");
        assert!(unknown.is_err());
    }

    /// A region of four bytes in an image for this processor, with the rest of
    /// the manifest as text.
    fn region_for(machine: u16, [start, stop]: [u64; 2], rest: &str) -> Result<Fixture, String> {
        let mut file = elf(0x40_0000, 120, 4, 4, 5);
        file[18] = machine as u8;
        let hash = hex(&Sha256::digest(&file));
        let text = format!(
            "name = \"p\"\nabout = \"\"\nelf = \"p\"\nsha256 = \"{hash}\"\n\
             start = {start}\nstop = {stop}\n{rest}"
        );
        let manifest: Manifest = toml::from_str(&text).unwrap();

        Fixture::from_bytes(manifest, Path::new("p.toml"), &file).map_err(|e| e.to_string())
    }

    /// What a manifest for AArch64 can say, and what is only for x86.
    #[test]
    fn a_manifest_has_to_fit_the_processor() {
        const X86: &str = "rflags = 2";
        const AARCH64: &str = "nzcv = 0";
        const WHOLE: [u64; 2] = [0x40_0000, 0x40_0004];
        let prepare = |machine: u16, text: &str| region_for(machine, WHOLE, text);
        let refused = |machine: u16, text: &str, why: &str| {
            let error = prepare(machine, text).err();
            let error = error.unwrap_or_else(|| panic!("accepted: {text}"));
            assert!(error.contains(why), "{text}: {error}");
        };

        let text = "nzcv = 0x90000000\n[registers]\nx0 = 7\nsp = 16\n\"v31.1\" = 9\nfpcr = 0";
        let fixture = prepare(EM_AARCH64, text).unwrap();
        let cpu = &fixture.cpu;
        assert_eq!((cpu.family, cpu.pc), (Family::Aarch64, 0x40_0000));
        assert_eq!(cpu.nzcv(), 0x9000_0000);
        let registers = [Reg::x(0), Reg::SP, Reg::v(31, 1)].map(|r| cpu.reg(r));
        assert_eq!(registers, [7, 16, 9]);
        prepare(EM_X86_64, X86).unwrap();

        refused(EM_AARCH64, X86, "needs nzcv");
        refused(EM_AARCH64, "nzcv = 0\nrflags = 2", "needs nzcv");
        refused(EM_X86_64, AARCH64, "needs rflags");
        refused(EM_AARCH64, "nzcv = 0x10000001", "0x1");

        let place = |section: &str, reg: &str| {
            format!("[[{section}]]\nname = \"a\"\nreg = [\"{reg}\"]\nsize = 8")
        };
        for (machine, flags, reg) in [
            (EM_AARCH64, AARCH64, "rax"),
            (EM_AARCH64, AARCH64, "xmm0.0"),
            (EM_X86_64, X86, "x0"),
            (EM_X86_64, X86, "sp"),
        ] {
            let set = format!("{flags}\n[registers]\n\"{reg}\" = 1");
            refused(machine, &set, reg);
            for section in ["input", "output"] {
                let text = format!("{flags}\n{}", place(section, reg));
                refused(machine, &text, reg);
            }
        }
        // They decide how instructions work, so they are no data.
        for reg in ["fpcr", "fpsr", "dit", "exclusive"] {
            let text = format!("{AARCH64}\n{}", place("output", reg));
            refused(EM_AARCH64, &text, "control register");
        }
        for (reg, value) in [("fpcr", 1 << 8), ("fpsr", 1 << 5), ("dit", 1)] {
            let text = format!("{AARCH64}\n[registers]\n{reg} = {value}");
            refused(EM_AARCH64, &text, &format!("{value:#x}"));
        }

        let keys = "ia = \"00112233445566778899aabbccddeeff\"";
        let rules = format!("[environment]\nignores_top_byte = true\n[environment.keys]\n{keys}");
        let fixture = prepare(EM_AARCH64, &format!("{AARCH64}\n{rules}")).unwrap();
        let environment = fixture.image.environment();
        assert!(environment.ignores_top_byte);
        assert_eq!(environment.keys.len(), 1);
        assert_eq!(
            prepare(EM_AARCH64, AARCH64).unwrap().image.environment(),
            &Environment::default()
        );
        refused(EM_X86_64, &format!("{X86}\n{rules}"), "environment");

        for boundaries in [[0x40_0002, 0x40_0004], [0x40_0000, 0x40_0003]] {
            let error = region_for(EM_AARCH64, boundaries, AARCH64).err().unwrap();
            assert!(error.contains("multiples of 4"), "{error}");
            region_for(EM_X86_64, boundaries, X86).unwrap();
        }
    }

    /// The addresses of an AArch64 program can have a bit more.
    #[test]
    fn an_aarch64_image_has_its_own_address_space() {
        let high = 1 << 47;
        let mut file = elf(high, 120, 4, 4, 5);
        assert!(load_elf(&file).is_err());

        file[18] = EM_AARCH64 as u8;

        assert_eq!(load_elf(&file).unwrap().prot(high), Some(Prot::CODE));
        assert!(load_elf(&elf(1 << 48, 120, 4, 4, 5)).is_err());
    }

    /// A name means one word, or the place, and not both or two of them.
    #[test]
    fn a_word_does_not_have_the_name_of_a_larger_place() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/engine-round.toml");
        let good = fixture().manifest;
        let accepted = |size: u64, fields: &[(&str, u64)]| {
            let mut manifest = good.clone();
            let mut text = format!("name = \"p\"\nmem = 0x1000000\nsize = {size}\n");
            for (name, at) in fields {
                text += &format!("[[field]]\nname = \"{name}\"\nat = {at}\n");
            }
            manifest.output = Vec::new();
            manifest.input = vec![toml::from_str(&text).unwrap()];
            Fixture::new(manifest, &path).is_ok()
        };
        assert!(accepted(8, &[]) && accepted(8, &[("p", 0)]));
        assert!(accepted(16, &[("x", 0), ("y", 8)]));
        assert!(!accepted(16, &[("p", 0), ("p", 8)]));
        assert!(!accepted(16, &[("p", 8)]));
    }

    /// The word of a register input is the whole input, whatever its size.
    #[test]
    fn a_register_input_of_any_size_is_one_word() {
        let mut f = fixture();
        for size in 1..=8 {
            f.manifest.input[0].size = size;
            let place = f.manifest.input[0].clone();
            let mut machine = Machine::new(std::sync::Arc::new(f.image.clone()), f.cpu.clone());
            let terms = place.symbolize(&mut machine).unwrap();
            let words = place.words();
            assert_eq!((words.len(), terms.len()), (1, 1), "{size} bytes");
            assert_eq!(words[0].width, 8 * size as u8);
            assert_eq!(machine.graph.width(terms[0]), words[0].width);
        }
    }

    /// An input in two registers needs them to agree in the bytes it covers.
    #[test]
    fn registers_of_one_input_hold_the_same_value() {
        let mut f = fixture();
        let mut place = f.input("a4").unwrap().clone();
        place.reg = vec!["rax".into(), "rbx".into()];
        place.size = 2;
        f.cpu.set(Reg::RAX, 0x1_1234);
        f.cpu.set(Reg::RBX, 0x2_1234);
        let mut machine = Machine::new(std::sync::Arc::new(f.image.clone()), f.cpu.clone());
        assert_eq!(place.symbolize(&mut machine).unwrap().len(), 1);
        place.size = 3;
        let error = place.symbolize(&mut machine).unwrap_err().to_string();
        assert!(error.contains("rax") && error.contains("rbx"), "{error}");
    }
}
