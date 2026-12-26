//! A program is a set of guarded transfers. Each transfer computes its next
//! state in parallel. No guest registers, executor or solver survive lowering.

use super::tables::Tables;
use crate::environment::{Key, KeyName};
use crate::fixture::Word;
use crate::float::Calculation;
use crate::polynomial::{self, PolynomialOp};
use crate::word::{self, BinOp, TerOp, UnOp};
use std::collections::BTreeMap;

/// A recovered computation. Input and output positions are in manifest order.
/// A program has no dependency on the fixture files after recovery.
pub struct Program {
    pub(super) inputs: Vec<Word>,
    pub(super) outputs: Vec<Word>,
    pub(super) blocks: Vec<Block>,
    pub(super) tables: Tables,
    pub(super) limit: u64,
    pub(super) coverage: Coverage,
}

/// Entry and transition coverage under the initial machine assumptions.
/// A loop may still exceed its execution budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Coverage {
    /// There is a transition for every assignment of the input words.
    AllWords,
    /// The guards hold throughout the declared ranges. Inputs outside
    /// those ranges are accepted only if they also satisfy the guards.
    DeclaredRanges,
    /// Some inputs may take paths that were not recovered.
    Guarded,
}

impl Coverage {
    /// Stable spelling shared by the generated module and JSON reports.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::AllWords => "all_words",
            Self::DeclaredRanges => "declared_ranges",
            Self::Guarded => "guarded",
        }
    }
}

/// A control-flow block in a recovered program. Block zero receives the
/// input words. Other blocks receive the previous transfer's results.
pub struct Block {
    /// Positional names for this block's inputs.
    pub parameters: Vec<String>,
    /// In evaluation order. The first matching route is selected.
    pub routes: Vec<Route>,
}

/// A straight-line computation followed by a guarded parallel assignment.
/// All slots are local to this route. Read the slot values before replacing
/// any state. Use [`Program::tables`] to resolve lookup addresses.
pub struct Route {
    /// In dependency order. A slot is an index in this slice.
    pub code: Vec<Expression>,
    /// All tests must hold before taking this route.
    pub guards: Vec<Guard>,
    /// Slots in destination parameter order or program output order.
    pub results: Vec<Slot>,
    /// Bounded human-readable previews corresponding to `results`.
    pub formulas: Vec<String>,
    /// Next block index. `None` returns the results.
    pub target: Option<usize>,
    /// Instructions charged to the loop budget. Zero for a terminal
    /// computation whose instruction count can depend on merged decisions.
    pub cost: u64,
    /// External values fixed to the recorded machine profile.
    pub assumed: BTreeMap<String, u64>,
}

/// A route requires `values[slot] == expected`. The remaining fields locate
/// and describe the decision in the guest.
pub struct Guard {
    pub slot: Slot,
    pub expected: u64,
    pub pc: u64,
    pub step: u64,
    pub reason: String,
    pub condition: String,
}

/// Zero-based index of one expression in a [`Route`].
pub type Slot = u32;

/// One operation on unsigned, zero-extended slot values. The width on unary,
/// binary and ternary operations is the operand width in bits, with semantics
/// from [`crate::word`]. Every operand refers to an earlier slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Expression {
    /// Index in the current block's parameter list.
    Input(u32),
    Constant(u64),
    Unary(UnOp, u8, Slot),
    Binary(BinOp, u8, Slot, Slot),
    Ternary(TerOp, u8, Slot, Slot, Slot),
    Extract {
        input: Slot,
        low: u8,
        width: u8,
    },
    /// Shift the high part left by the width of the low part and combine.
    Concat {
        high: Slot,
        low: Slot,
        shift: u8,
    },
    ExtendSign {
        input: Slot,
        from: u8,
        to: u8,
    },
    /// Unsigned division by a proven nonzero constant.
    Divide {
        input: Slot,
        divisor: u64,
    },
    /// Little-endian read from an immutable region of the initial image.
    Lookup {
        address: Slot,
        bytes: u8,
    },
    /// The hash that a pointer signature is made of, under one of
    /// [`Program::keys`]. See [`crate::signature::hash`].
    Sign {
        key: KeyName,
        data: Slot,
        modifier: Slot,
    },
    /// The word that a floating-point operation computes. An operand that it
    /// does not use is the same as the first. See [`crate::float::value`].
    Float {
        what: Calculation,
        operands: [Slot; 3],
    },
    /// The exceptions that the same operation notes. See
    /// [`crate::float::raised`].
    Raised {
        what: Calculation,
        operands: [Slot; 3],
    },
    /// Arithmetic without carries, or a step of AES. An operation on one word
    /// has it as both operands. See [`crate::polynomial::value`].
    Polynomial {
        op: PolynomialOp,
        width: u8,
        operands: [Slot; 2],
    },
}

/// A failed evaluation never returns partially computed outputs.
#[derive(Debug, thiserror::Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum EvalError {
    #[error("expected {expected} inputs, got {actual}")]
    Count { expected: usize, actual: usize },
    #[error("missing input {0:?}")]
    Missing(String),
    #[error("input {0:?} was given more than once")]
    Duplicate(String),
    #[error("no input named {0:?}")]
    Unknown(String),
    #[error("{value:#x} does not fit the {width}-bit input {name:?}")]
    Width { name: String, width: u8, value: u64 },
    #[error("no matching path at block {block} (first mismatch at instruction {step}, {pc:#x})")]
    OutsideCoverage { block: usize, step: u64, pc: u64 },
    #[error("the recovered loop exceeded its budget of {0} instructions")]
    Limit(u64),
    #[error("missing {bytes}-byte table entry at {address:#x}")]
    Table { address: u64, bytes: u8 },
}

/// Static counts for the recovered program. Each shared expression counts
/// once within its transfer, independently of the number of loop iterations.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Size {
    pub blocks: usize,
    pub paths: usize,
    pub guards: usize,
    pub operations: usize,
    pub lookups: usize,
    pub table_bytes: usize,
}

impl Program {
    /// Scope of the transition coverage. All paths still check their guards.
    pub fn coverage(&self) -> Coverage {
        self.coverage
    }

    /// Maximum guest instructions available to a recovered loop.
    pub fn limit(&self) -> u64 {
        self.limit
    }

    /// Input schema in the positional order expected by [`Self::evaluate`].
    pub fn inputs(&self) -> &[Word] {
        &self.inputs
    }

    /// Output schema in the order returned by [`Self::evaluate`].
    pub fn outputs(&self) -> &[Word] {
        &self.outputs
    }

    /// Borrow the computation directly, for example to implement another
    /// backend or follow a value to its operands without parsing a listing.
    pub fn blocks(&self) -> &[Block] {
        &self.blocks
    }

    /// Initial addresses and stored bytes of lookup regions, in increasing
    /// address order. Regions do not overlap.
    pub fn tables(&self) -> impl Iterator<Item = (u64, &[u8])> {
        self.tables
            .tables
            .iter()
            .map(|(&address, bytes)| (address, bytes.as_slice()))
    }

    /// The keys that the computation signs or authenticates pointers with.
    pub fn keys(&self) -> BTreeMap<KeyName, Key> {
        let routes = self.blocks.iter().flat_map(|block| &block.routes);
        let mut used = BTreeMap::new();

        for expression in routes.flat_map(|route| &route.code) {
            if let Expression::Sign { key, .. } = expression {
                used.insert(*key, self.tables.keys[key]);
            }
        }

        used
    }

    /// Whether the computation has a floating-point operation.
    pub(super) fn uses_floats(&self) -> bool {
        self.has(|expression| {
            matches!(
                expression,
                Expression::Float { .. } | Expression::Raised { .. }
            )
        })
    }

    /// Whether the computation has an operation of [`crate::polynomial`].
    pub(super) fn uses_polynomials(&self) -> bool {
        self.has(|expression| matches!(expression, Expression::Polynomial { .. }))
    }

    fn has(&self, wanted: impl Fn(&Expression) -> bool) -> bool {
        let routes = self.blocks.iter().flat_map(|block| &block.routes);
        let mut code = routes.flat_map(|route| &route.code);

        code.any(wanted)
    }

    /// Count live operations, tables, guards and transfers.
    pub fn size(&self) -> Size {
        let mut size = Size {
            blocks: self.blocks.len(),
            table_bytes: self.tables.len(),
            ..Size::default()
        };

        for route in self.blocks.iter().flat_map(|block| &block.routes) {
            size.paths += 1;
            size.guards += route.guards.len();

            for expression in &route.code {
                match expression {
                    Expression::Input(_) | Expression::Constant(_) => {}
                    Expression::Lookup { .. } => size.lookups += 1,
                    _ => size.operations += 1,
                }
            }
        }

        size
    }

    /// Supply every input exactly once, in any order. The returned names
    /// borrow the output schema. All positional evaluation checks apply.
    pub fn evaluate_named(&self, inputs: &[(&str, u64)]) -> Result<BTreeMap<&str, u64>, EvalError> {
        let mut named = BTreeMap::new();

        for &(name, value) in inputs {
            if named.insert(name, value).is_some() {
                return Err(EvalError::Duplicate(name.into()));
            }
        }

        let mut values = Vec::with_capacity(self.inputs.len());

        for word in &self.inputs {
            let Some(value) = named.remove(word.name.as_str()) else {
                return Err(EvalError::Missing(word.name.clone()));
            };

            values.push(value);
        }

        if let Some((name, _)) = named.pop_first() {
            return Err(EvalError::Unknown(name.into()));
        }

        let outputs = self.evaluate(&values)?;
        let names = self.outputs.iter().map(|word| word.name.as_str());

        Ok(names.zip(outputs).collect())
    }

    /// Execute the recovered code without RAX. Reject malformed arguments,
    /// uncovered paths and loops exceeding the recovery instruction budget.
    pub fn evaluate(&self, inputs: &[u64]) -> Result<Vec<u64>, EvalError> {
        self.validate(inputs)?;

        let mut block = 0;
        let mut remaining = self.limit;
        let mut frame = inputs.to_vec();
        let mut scratch = Vec::new();

        loop {
            let route = self.blocks[block].select(block, &frame, &self.tables, &mut scratch)?;
            remaining = remaining
                .checked_sub(route.cost)
                .ok_or(EvalError::Limit(self.limit))?;

            frame.clear();
            frame.extend(route.results.iter().map(|&slot| scratch[slot as usize]));

            let Some(next) = route.target else {
                return Ok(frame);
            };

            block = next;
        }
    }

    pub(super) fn validate(&self, values: &[u64]) -> Result<(), EvalError> {
        if values.len() != self.inputs.len() {
            return Err(EvalError::Count {
                expected: self.inputs.len(),
                actual: values.len(),
            });
        }

        for (word, &value) in self.inputs.iter().zip(values) {
            if value > word::mask(word.width) {
                return Err(EvalError::Width {
                    name: word.name.clone(),
                    width: word.width,
                    value,
                });
            }
        }

        Ok(())
    }
}

impl Block {
    fn select(
        &self,
        block: usize,
        frame: &[u64],
        tables: &Tables,
        scratch: &mut Vec<u64>,
    ) -> Result<&Route, EvalError> {
        let mut first_mismatch = None;

        for route in &self.routes {
            scratch.clear();

            for expression in &route.code {
                let value = expression.evaluate(frame, scratch, tables)?;

                scratch.push(value);
            }

            let failed = route
                .guards
                .iter()
                .find(|guard| scratch[guard.slot as usize] != guard.expected);

            let Some(guard) = failed else {
                return Ok(route);
            };

            first_mismatch.get_or_insert(guard);
        }

        let guard = first_mismatch.expect("every block has at least one route");

        Err(EvalError::OutsideCoverage {
            block,
            step: guard.step,
            pc: guard.pc,
        })
    }
}

impl Expression {
    /// Operand slots in evaluation order. Inputs and constants have none.
    pub fn operands(&self) -> impl Iterator<Item = Slot> {
        let (slots, count) = match *self {
            Self::Input(_) | Self::Constant(_) => ([0; 3], 0),
            Self::Unary(_, _, input)
            | Self::Extract { input, .. }
            | Self::ExtendSign { input, .. }
            | Self::Divide { input, .. }
            | Self::Lookup { address: input, .. } => ([input, 0, 0], 1),
            Self::Binary(_, _, left, right) => ([left, right, 0], 2),
            Self::Concat { high, low, .. } => ([high, low, 0], 2),
            Self::Sign { data, modifier, .. } => ([data, modifier, 0], 2),
            Self::Float { what, operands } | Self::Raised { what, operands } => {
                (operands, what.operands())
            }
            Self::Polynomial { op, operands, .. } => {
                let [left, right] = operands;

                ([left, right, 0], op.operands())
            }
            Self::Ternary(_, _, first, second, third) => ([first, second, third], 3),
        };

        slots.into_iter().take(count)
    }

    pub(super) fn evaluate(
        self,
        frame: &[u64],
        values: &[u64],
        tables: &Tables,
    ) -> Result<u64, EvalError> {
        let at = |slot: Slot| values[slot as usize];

        let result = match self {
            Self::Input(index) => frame[index as usize],
            Self::Constant(value) => value,
            Self::Unary(op, width, input) => word::un(op, width, at(input)),
            Self::Binary(op, width, left, right) => word::bin(op, width, at(left), at(right)),
            Self::Ternary(op, width, first, second, third) => {
                word::ter(op, width, at(first), at(second), at(third))
            }
            Self::Extract { input, low, width } => word::extract(at(input), low, width),
            Self::Concat { high, low, shift } => word::concat(at(high), at(low), shift),
            Self::ExtendSign { input, from, to } => {
                word::sext64(at(input), from) as u64 & word::mask(to)
            }
            Self::Divide { input, divisor } => at(input) / divisor,
            Self::Lookup { address, bytes } => {
                let address = at(address);

                tables
                    .read(address, bytes)
                    .ok_or(EvalError::Table { address, bytes })?
            }
            Self::Sign {
                key,
                data,
                modifier,
            } => tables.keys[&key].hash(at(data), at(modifier)),
            Self::Float { what, operands } => what.value(operands.map(at)),
            Self::Raised { what, operands } => what.raised(operands.map(at)).into(),
            Self::Polynomial {
                op,
                width,
                operands,
            } => {
                let [left, right] = operands.map(at);

                polynomial::value(op, width, left, right)
            }
        };

        Ok(result)
    }
}
