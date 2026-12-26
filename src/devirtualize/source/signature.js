
// The keyed hash that signs pointers, QARMA5-64. A state has 16 cells with
// four bits each, the lowest first. See src/signature.rs of devirt.
const signatureTables = {
  constants: [
    0x0000000000000000n,
    0x13198a2e03707344n,
    0xa4093822299f31d0n,
    0x082efa98ec4e6c89n,
    0x452821e638d01377n
  ].map(toCells),
  reflection: toCells(0xc0ac29b7c97c50ddn),
  shuffle: [13, 6, 11, 0, 7, 12, 1, 10, 8, 3, 14, 5, 2, 9, 4, 15],
  shuffleBack: [3, 6, 12, 9, 14, 11, 1, 4, 8, 13, 7, 2, 5, 0, 10, 15],
  replace: [11, 6, 8, 15, 12, 0, 9, 14, 3, 7, 4, 5, 13, 2, 1, 10],
  replaceBack: [5, 14, 13, 8, 10, 11, 1, 9, 2, 6, 15, 0, 4, 12, 7, 3],
  shuffleModifier: [4, 5, 6, 7, 11, 2, 3, 8, 12, 13, 14, 15, 0, 1, 10, 9],
  shifted: [2, 4, 7, 11, 12, 14, 15]
};

function toCells(word) {
  return Array.from({ length: 16 }, (_, at) => Number(word >> BigInt(4 * at) & 15n));
}

function fromCells(cells) {
  return cells.reduceRight((word, cell) => word << 4n | BigInt(cell), 0n);
}

function addCells(...states) {
  return states[0].map((_, at) => states.reduce((sum, state) => sum ^ state[at], 0));
}

// Each cell becomes the sum of the other three in its column, with their bits
// turned by one, two and one place.
function mixCells(cells) {
  const turn = (cell, by) => (cell << by | cell >> (4 - by)) & 15;

  return cells.map((_, at) => (
    turn(cells[(at + 4) % 16], 1)
      ^ turn(cells[(at + 8) % 16], 2)
      ^ turn(cells[(at + 12) % 16], 1)
  ));
}

function nextModifier(modifier) {
  const { shuffleModifier, shifted } = signatureTables;
  const next = shuffleModifier.map(from => modifier[from]);

  for (const at of shifted) {
    const cell = next[at];
    next[at] = cell >> 1 | ((cell ^ cell >> 1) & 1) << 3;
  }

  return next;
}

function signature(keyHigh, keyLow) {
  const { constants, reflection } = signatureTables;
  const shuffle = cells => signatureTables.shuffle.map(from => cells[from]);
  const shuffleBack = cells => signatureTables.shuffleBack.map(from => cells[from]);
  const replace = cells => cells.map(cell => signatureTables.replace[cell]);
  const replaceBack = cells => cells.map(cell => signatureTables.replaceBack[cell]);
  const turned = BigInt.asUintN(64, keyHigh >> 1n | keyHigh << 63n);
  const middle = toCells(turned ^ keyHigh >> 63n);
  const high = toCells(keyHigh);
  const low = toCells(keyLow);

  return (data, modifier) => {
    const modifiers = [toCells(modifier)];
    let state = addCells(toCells(data), high);

    for (const [round, constant] of constants.entries()) {
      state = addCells(state, low, modifiers[round], constant);

      if (round > 0) {
        state = mixCells(shuffle(state));
      }

      state = replace(state);
      modifiers.push(nextModifier(modifiers[round]));
    }

    const last = modifiers[constants.length];
    state = addCells(state, middle, last);
    state = replace(mixCells(shuffle(state)));
    state = addCells(mixCells(shuffle(state)), low);
    state = replaceBack(shuffleBack(state));
    state = addCells(shuffleBack(mixCells(state)), high, last);

    for (let round = constants.length - 1; round >= 0; round--) {
      state = replaceBack(state);

      if (round > 0) {
        state = shuffleBack(mixCells(state));
      }

      state = addCells(state, low, modifiers[round], constants[round], reflection);
    }

    return fromCells(addCells(state, middle));
  };
}
