import assert from 'node:assert/strict';

function checkTransfer(history, turn, words) {
  const view = history.transfer(turn);
  const route = links[view.block][view.path];
  const previous = turn ? history.transfer(turn - 1) : null;

  assert.equal(view.size, route.sources.length);
  assert.deepEqual(view.results, route.results);
  assert.throws(() => history.at(turn, view.size), RangeError);

  for (const { slot, expected } of view.guards) {
    assert.equal(history.at(turn, slot).value, expected);
  }

  for (const [slot, sources] of route.sources.entries()) {
    const node = history.at(turn, slot);
    const positions = node.operands.map(ref => [ref.turn, ref.slot]);

    if (typeof sources === 'number') {
      assert.equal(node.operation, 'Input');
      assert.equal(node.name, route.parameters[sources]);

      if (previous) {
        assert.deepEqual(positions, [[turn - 1, previous.results[sources]]]);
      } else {
        assert.deepEqual(positions, []);
        assert.equal(node.value, BigInt(words[sources]));
      }
    } else {
      assert.deepEqual(positions, sources.map(source => [turn, source]));
    }

    for (const ref of node.operands) {
      assert.equal(history.at(ref.turn, ref.slot).value, ref.value);
    }
  }
}

function checkTrace(words, expected) {
  const input = words.slice();
  const history = trace(input);
  const last = history.length - 1;
  const turns = new Set([last, 0, Math.floor(last / 2), Math.max(0, last - 1)]);

  // Later calls reuse the module's scratch arrays. History must not.
  const snapshot = history.output(0);
  input.fill('0');

  for (const [other, result] of tests) {
    if (result) {
      evaluate(other);
    }
  }

  assert.deepEqual(history.output(0), snapshot);
  assert.deepEqual(history.values, expected);
  assert.throws(() => history.output(-1), RangeError);
  assert.throws(() => history.output(expected.length), RangeError);
  assert.throws(() => history.transfer(history.length), RangeError);
  assert.throws(() => history.at(0, 0.5), RangeError);

  for (const turn of turns) {
    checkTransfer(history, turn, words);
  }

  const end = history.transfer(last);

  for (const [index, value] of expected.entries()) {
    const node = history.output(index);

    assert.equal(node.value, value);
    assert.deepEqual(history.at(last, end.results[index]), node);
  }
}

for (const [words, reference] of tests) {
  if (!reference) {
    assert.throws(() => evaluate(words), RangeError);
    assert.throws(() => trace(words), RangeError);
    continue;
  }

  const expected = reference.map(BigInt);
  assert.deepEqual(evaluate(words), expected);
  checkTrace(words, expected);

  const pairs = inputs.map(({ name }, i) => [name, BigInt(words[i])]);
  const result = evaluateNamed(Object.fromEntries(pairs.reverse()));
  assert.deepEqual(outputs.map(({ name }) => result[name]), expected);
}

const rest = inputs.slice(1).map(() => 0n);

for (const invalid of [-1, 2 ** 53, 1n << 64n, '', null, {}, '1.2']) {
  assert.throws(() => evaluate([invalid, ...rest]), RangeError);
}

assert.throws(() => evaluateNamed({}), RangeError);
