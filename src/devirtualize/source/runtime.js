// Standalone devirt evaluator. The immutable plans contain only word
// operations, constants and table bytes. Guest data is never executed as JS.
function unpack(hex, size) {
  const packed = new Uint8Array(hex.length / 2);
  const bytes = new Uint8Array(size);
  const fields = new DataView(packed.buffer);

  for (let i = 0; i < packed.length; i++) {
    packed[i] = Number.parseInt(hex.slice(2 * i, 2 * i + 2), 16);
  }

  let source = 0;
  let target = 0;

  function field() {
    const value = fields.getUint32(source, true);
    source += 4;

    return value;
  }

  while (source < packed.length) {
    const header = packed[source++];

    if (header < 128) {
      const length = header + 1;
      bytes.set(packed.subarray(source, source + length), target);
      source += length;
      target += length;
      continue;
    }

    const length = header === 255 ? field() : (header & 127) + 4;
    const distance = field();

    // A copy may overlap itself when a short pattern is repeated.
    for (let end = target + length; target < end; target++) {
      bytes[target] = bytes[target - distance];
    }
  }

  return bytes;
}

function makeLookup(tables) {
  const regions = tables.map(([address, size, data]) => ({
    first: BigInt(address),
    end: BigInt(address) + BigInt(size),
    size,
    data
  }));

  return function lookup(address, length) {
    let low = 0;
    let high = regions.length;

    while (low < high) {
      const index = Math.floor((low + high) / 2);
      const region = regions[index];

      if (address < region.first) {
        high = index;
        continue;
      }

      if (address >= region.end) {
        low = index + 1;
        continue;
      }

      const offset = Number(address - region.first);

      if (offset + length > region.size) {
        break;
      }

      region.bytes ??= unpack(region.data, region.size);
      let value = 0n;

      for (let i = offset + length - 1; i >= offset; i--) {
        value = (value << 8n) | BigInt(region.bytes[i]);
      }

      return value;
    }

    throw new RangeError('Table address outside the recovered image');
  };
}

function parityEven(value) {
  let bits = value & 255n;
  bits ^= bits >> 4n;
  bits ^= bits >> 2n;
  bits ^= bits >> 1n;

  return (bits & 1n) ^ 1n;
}

function divide(kind, width) {
  const signed = kind === 'DivQS' || kind === 'DivRS';
  const remainder = kind === 'DivRU' || kind === 'DivRS';
  const shift = BigInt(width);

  return (high, low, denominator) => {
    if (denominator === 0n) {
      return remainder ? low : 0n;
    }

    const top = signed ? BigInt.asIntN(width, high) : high;
    const divisor = signed ? BigInt.asIntN(width, denominator) : denominator;
    const dividend = (top << shift) | low;
    const value = remainder ? dividend % divisor : dividend / divisor;

    return BigInt.asUintN(width, value);
  };
}

// Specialize one function per distinct operation. Only indices, counts
// and bit widths use Number. All guest arithmetic uses BigInt.
function operator([kind, width, extra, format], lookup) {
  if (kind === 'Input' || kind === 'Constant') {
    return kind;
  }

  const bits = BigInt(width);
  const unsigned = value => BigInt.asUintN(width, value);
  const signed = value => BigInt.asIntN(width, value);

  switch (kind) {
    case 'Not': return value => unsigned(~value);
    case 'Neg': return value => unsigned(-value);
    case 'ParityEven': return parityEven;
    case 'Ctz':
      return value => value === 0n ? bits : BigInt((value & -value).toString(2).length - 1);
    case 'Clz':
      return value => value === 0n ? bits : bits - BigInt(value.toString(2).length);
    case 'Extract': return value => unsigned(value >> BigInt(extra));
    case 'Concat': return (high, low) => (high << bits) | low;
    case 'ExtendSign': return value => unsigned(BigInt.asIntN(extra, value));
    case 'Divide': return value => value / bits;
    case 'Lookup': return address => lookup(address, width);
    case 'Add': return (a, b) => unsigned(a + b);
    case 'Sub': return (a, b) => unsigned(a - b);
    case 'Mul': return (a, b) => unsigned(a * b);
    case 'MulHiU': return (a, b) => (a * b) >> bits;
    case 'MulHiS': return (a, b) => unsigned((signed(a) * signed(b)) >> bits);
    case 'And': return (a, b) => a & b;
    case 'Or': return (a, b) => a | b;
    case 'Xor': return (a, b) => a ^ b;
    case 'Shl': return (a, b) => b >= bits ? 0n : unsigned(a << b);
    case 'Lshr': return (a, b) => b >= bits ? 0n : a >> b;
    case 'Ashr': return (a, b) => unsigned(signed(a) >> (b >= bits ? bits - 1n : b));
    case 'Eq': return (a, b) => BigInt(a === b);
    case 'Ult': return (a, b) => BigInt(a < b);
    case 'Slt': return (a, b) => BigInt(signed(a) < signed(b));
    case 'Ite': return (condition, yes, no) => condition ? yes : no;
    case 'DivQU':
    case 'DivRU':
    case 'DivQS':
    case 'DivRS':
      return divide(kind, width);
    case 'Sign': return signature(bits, BigInt(extra));
    case 'Float': return floating(extra, format, width).value;
    case 'Raised': return floating(extra, format, width).raised;
    case 'Polynomial': return polynomial(extra, width);
    default:
      throw new Error('Unsupported word operation ' + kind);
  }
}

function makeTransfer(route, lookup) {
  const operations = route.operations.map(spec => operator(spec, lookup));
  const guards = route.guards.map(([slot, value]) => [slot, BigInt(value)]);
  const cost = BigInt(route.cost);
  let stream;
  let scratch;

  return function transfer(frame, inspection) {
    stream ??= unpack(route.code, route.bytes);
    scratch ??= new BigUint64Array(route.size);
    const values = inspection?.values ?? scratch;
    const previous = new Float64Array(operations.length * 3);
    let cursor = 0;

    // Indices and signed differences fit in 33 bits.
    function index() {
      let value = 0;
      let factor = 1;

      for (;;) {
        const byte = stream[cursor++];
        value += (byte & 127) * factor;

        if (byte < 128) {
          return value;
        }

        factor *= 128;
      }
    }

    function constant() {
      let value = 0n;

      for (let shift = 0n; shift < 64n; shift += 7n) {
        const byte = stream[cursor++];
        value |= BigInt(byte & 127) << shift;

        if (byte < 128) {
          return value;
        }
      }

      throw new RangeError('Invalid constant');
    }

    function operand(position) {
      const encoded = index();
      const change = encoded % 2 ? -(encoded + 1) / 2 : encoded / 2;
      previous[position] += change;

      return values[previous[position]];
    }

    for (let slot = 0; slot < route.size; slot++) {
      const opcode = index();
      const operation = operations[opcode];
      const first = opcode * 3;

      if (operation === 'Input') {
        const parameter = index();
        values[slot] = frame[parameter];

        if (inspection) {
          inspection.parameter(slot, parameter);
        }
      } else if (operation === 'Constant') {
        values[slot] = constant();
      } else if (operation.length === 1) {
        values[slot] = operation(operand(first));
      } else if (operation.length === 2) {
        values[slot] = operation(operand(first), operand(first + 1));
      } else {
        values[slot] = operation(operand(first), operand(first + 1), operand(first + 2));
      }

      if (inspection) {
        inspection.record(slot, opcode, operation, previous);
      }
    }

    for (const [slot, expected] of guards) {
      if (values[slot] !== expected) {
        return null;
      }
    }

    const results = route.results.map(slot => values[slot]);

    return { results, cost, target: route.target };
  };
}

function inputWord(value, word) {
  const integer = typeof value === 'bigint' || Number.isSafeInteger(value);
  const text = typeof value === 'string' && /^(?:[0-9]+|0x[0-9a-f]+)$/i.test(value);

  if (!integer && !text) {
    throw new RangeError('Supply ' + word.name + ' as a safe integer, BigInt or integer string');
  }

  const number = BigInt(value);

  if (number < 0n || number >> BigInt(word.bits)) {
    throw new RangeError(word.name + ' must fit in ' + word.bits + ' bits');
  }

  return number;
}

function createProgram(schema, plan) {
  const lookup = makeLookup(plan.tables);
  const blocks = plan.blocks.map(block => block.map(route => makeTransfer(route, lookup)));
  const limit = BigInt(schema.limit);
  const words = list => Object.freeze(list.map(word => Object.freeze({
    name: word.name,
    bits: word.bits,
    format: word.format,
    min: BigInt(word.min),
    max: BigInt(word.max)
  })));
  const inputs = words(schema.inputs);
  const outputs = words(schema.outputs);
  const assumptions = schema.assumptions.map(([block, path, name, value]) => (
    Object.freeze({ block, path, name, value: BigInt(value) })
  ));

  function argumentsFor(input) {
    if (!Array.isArray(input) || input.length !== inputs.length) {
      throw new RangeError('Expected ' + inputs.length + ' input words');
    }

    return inputs.map((word, i) => inputWord(input[i], word));
  }

  function execute(frame, visit) {
    let remaining = limit;
    let block = 0;

    for (;;) {
      const routes = blocks[block];
      let path = 0;
      let selected;

      for (; path < routes.length; path++) {
        selected = routes[path](frame);

        if (selected) {
          break;
        }
      }

      if (!selected) {
        throw new RangeError('No recovered path covers these inputs at block ' + block);
      }

      remaining -= selected.cost;

      if (remaining < 0n) {
        throw new RangeError('Loop instruction budget exceeded');
      }

      if (visit && !visit(block, path, frame)) {
        return;
      }

      if (selected.target === null) {
        return selected.results;
      }

      frame = selected.results;
      block = selected.target;
    }
  }

  function evaluate(input) {
    return execute(argumentsFor(input));
  }

  function trace(input) {
    return createTrace(argumentsFor(input), execute, blocks, plan);
  }

  function evaluateNamed(input) {
    if (!input || Object.keys(input).length !== inputs.length) {
      throw new RangeError('Supply every named input exactly once');
    }

    const values = inputs.map(({ name }) => {
      if (!Object.hasOwn(input, name)) {
        throw new RangeError('Missing input ' + name);
      }

      return input[name];
    });
    const results = evaluate(values);

    return Object.fromEntries(outputs.map(({ name }, i) => [name, results[i]]));
  }

  return {
    inputs,
    outputs,
    limit,
    coverage: schema.coverage,
    assumptions: Object.freeze(assumptions),
    evaluate,
    evaluateNamed,
    trace
  };
}
