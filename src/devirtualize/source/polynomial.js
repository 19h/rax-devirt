
// Arithmetic on polynomials whose coefficients are bits, so that nothing
// carries. The operations of AES take a column of four bytes, the first one
// lowest. See src/polynomial.rs of devirt.
const aesTables = makeAesTables();

// Twice a byte. AES replaces a product by its remainder.
function doubleByte(byte) {
  const doubled = byte << 1;

  return doubled > 255 ? doubled ^ 0x11b : doubled;
}

// What SubBytes makes of each byte, and the same backwards. Every byte but 0 is
// a power of 3. Its inverse is the same power of 0xf6.
function makeAesTables() {
  const substitute = new Uint8Array(256).fill(0x63);
  const substituteBack = new Uint8Array(256);
  const powers = [1];

  while (powers.length < 255) {
    const last = powers[powers.length - 1];
    powers.push(last ^ doubleByte(last));
  }

  for (const [exponent, byte] of powers.entries()) {
    const inverse = powers[(255 - exponent) % 255];
    let replacement = 0x63;

    for (let turn = 0; turn < 5; turn++) {
      replacement ^= (inverse << turn | inverse >> (8 - turn)) & 255;
    }

    substitute[byte] = replacement;
    substituteBack[replacement] = byte;
  }

  return { substitute, substituteBack };
}

function carrylessProduct(a, b) {
  let sum = 0n;

  for (let shifted = a, rest = b; rest !== 0n; shifted <<= 1n, rest >>= 1n) {
    if (rest & 1n) {
      sum ^= shifted;
    }
  }

  return sum;
}

function eachByte(column, change) {
  const bytes = [0n, 8n, 16n, 24n].map(at => Number(column >> at & 255n));

  return bytes.map(change).reduceRight((word, byte) => word << 8n | BigInt(byte), 0n);
}

// Each byte becomes twice itself, three times the next one, and the others.
function mixColumn(column) {
  return eachByte(column, (byte, at, bytes) => {
    const [next, third, last] = [1, 2, 3].map(distance => bytes[(at + distance) % 4]);

    return doubleByte(byte ^ next) ^ next ^ third ^ last;
  });
}

function polynomial(kind, width) {
  switch (kind) {
    case 'CarrylessProduct': return (a, b) => BigInt.asUintN(width, carrylessProduct(a, b));
    case 'CarrylessProductHigh': return (a, b) => carrylessProduct(a, b) >> BigInt(width);
    case 'AesSubstitute': return column => eachByte(column, byte => aesTables.substitute[byte]);
    case 'AesInverseSubstitute':
      return column => eachByte(column, byte => aesTables.substituteBack[byte]);
    case 'AesMix': return mixColumn;
    // Four times is the same as not at all.
    case 'AesInverseMix': return column => mixColumn(mixColumn(mixColumn(column)));
    default:
      throw new Error('Unsupported polynomial operation ' + kind);
  }
}
