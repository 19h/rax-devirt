// The trace describes the recovered computation, including its selected
// transfers. Its steps and slots are independent of guest instruction numbers.
function checkIndex(index, length, what) {
  if (!Number.isSafeInteger(index) || index < 0 || index >= length) {
    throw new RangeError('Invalid ' + what + ' index');
  }
}

// Keep the values of one selected transfer isolated from the evaluator's
// scratch space. One slot records an opcode and up to three operand slots.
// Reading the already decoded indices avoids a second instruction decoder.
function inspectTransfer(visit, run, parameters) {
  const { turn, block, path, frame, route, previous } = visit;
  const values = new BigUint64Array(route.size);
  const links = new Uint32Array(4 * route.size);
  const arities = new Uint8Array(route.operations.length);
  const inspection = {
    values,

    parameter(slot, position) {
      links[4 * slot + 1] = position;
    },

    record(slot, opcode, operation, positions) {
      links[4 * slot] = opcode;

      if (typeof operation === 'function') {
        arities[opcode] = operation.length;

        for (let i = 0; i < operation.length; i++) {
          links[4 * slot + 1 + i] = positions[3 * opcode + i];
        }
      }
    }
  };

  if (!run(frame, inspection)) {
    throw new Error('The selected transfer did not repeat');
  }

  return function read(slot) {
    const opcode = links[4 * slot];
    const [operation, ...args] = route.operations[opcode];
    const value = values[slot];
    const operands = [];
    let name;

    if (operation === 'Input') {
      const position = links[4 * slot + 1];
      name = parameters[position];

      // Parameters receive the previous transfer's results in parallel.
      if (previous) {
        operands.push({ turn: turn - 1, slot: previous[position], value });
      }
    }

    for (let i = 0; i < arities[opcode]; i++) {
      const source = links[4 * slot + 1 + i];

      operands.push({ turn, slot: source, value: values[source] });
    }

    return { turn, block, path, slot, value, operation, args, name, operands };
  };
}

function createTrace(initial, execute, blocks, plan) {
  // Retain a bounded window of incoming frames even on long loops. An older
  // request refills the window by running from the same immutable seed.
  let widest = 1;

  for (const names of plan.parameters) {
    widest = Math.max(widest, names.length);
  }

  const capacity = Math.max(1, Math.min(4096, Math.floor(65536 / widest)));
  const history = new Array(capacity);

  function replayThrough(last) {
    let count = 0;
    let previous;

    const values = execute(initial, (block, path, frame) => {
      const turn = count;
      const route = plan.blocks[block][path];
      history[turn % capacity] = { turn, block, path, frame, route, previous };
      previous = route.results;
      count++;

      return turn !== last;
    });

    return { count, values };
  }

  const { count, values } = replayThrough();
  let active;
  let read;

  function visit(turn) {
    checkIndex(turn, count, 'transfer');
    const entry = turn % capacity;

    if (history[entry]?.turn !== turn) {
      replayThrough(turn);
    }

    return history[entry];
  }

  function transfer(turn) {
    const { block, path, route } = visit(turn);
    const guards = route.guards.map(([slot, expected]) => ({
      slot,
      expected: BigInt(expected)
    }));

    return {
      turn,
      block,
      path,
      size: route.size,
      results: route.results.slice(),
      guards
    };
  }

  function at(turn, slot) {
    const selected = visit(turn);
    const { block, path, route } = selected;
    checkIndex(slot, route.size, 'slot');

    if (active !== turn) {
      read = inspectTransfer(selected, blocks[block][path], plan.parameters[block]);
      active = turn;
    }

    return read(slot);
  }

  function output(index) {
    checkIndex(index, values.length, 'output');
    const last = count - 1;
    const slot = visit(last).route.results[index];

    return at(last, slot);
  }

  return Object.freeze({
    length: count,
    values: Object.freeze(values),
    transfer,
    at,
    output
  });
}
