
// Floating-point arithmetic of AArch64. A number is a word that holds its
// bits. Every result is the exact one, rounded once. This follows src/float.rs
// of devirt, which explains the operations, the modes and the exceptions.
const floatFormats = {
  Half: floatFormat(16, 10),
  Brain: floatFormat(16, 7),
  Single: floatFormat(32, 23),
  Double: floatFormat(64, 52)
};

const floatModes = {
  flushHalf: 1,
  away: 1 << 1,
  odd: 1 << 2,
  up: 1 << 3,
  down: 2 << 3,
  toZero: 3 << 3,
  flush: 1 << 5,
  defaultNan: 1 << 6,
  alternativeHalf: 1 << 7
};
const floatRounding = floatModes.away | floatModes.odd | floatModes.toZero;

const floatExceptions = {
  invalid: 1,
  divisionByZero: 1 << 1,
  overflow: 1 << 2,
  underflow: 1 << 3,
  inexact: 1 << 4,
  tinyInput: 1 << 7
};

// How much was cut off, compared to one unit of what is left.
const floatRest = { nothing: 0, belowHalf: 1, half: 2, aboveHalf: 3 };

function floatFormat(width, fractionBits) {
  const sign = 1n << BigInt(width - 1);
  const largestField = (sign - 1n) >> BigInt(fractionBits);
  const infinity = largestField << BigInt(fractionBits);
  const quiet = 1n << BigInt(fractionBits - 1);

  return {
    width,
    fractionBits,
    places: BigInt(fractionBits),
    sign,
    largestField,
    bias: Number(largestField / 2n),
    infinity,
    quiet,
    defaultNan: infinity | quiet
  };
}

function bitLength(value) {
  return value.toString(2).length;
}

function integerRoot(square) {
  let root = 1n << BigInt(Math.ceil(bitLength(square) / 2));

  for (;;) {
    const next = (root + square / root) >> 1n;

    if (next >= root) {
      return root;
    }

    root = next;
  }
}

// Exact numbers are a significand times two to the power of an exponent.
// hasRest says that the magnitude is larger by less than one unit.
function exactNumber(isNegative, significand, exponent, hasRest = false) {
  return { isNegative, significand, exponent, hasRest };
}

function exactSum(x, y) {
  const exponent = Math.min(x.exponent, y.exponent);
  const signed = number => {
    const magnitude = number.significand << BigInt(number.exponent - exponent);

    return number.isNegative ? -magnitude : magnitude;
  };
  const sum = signed(x) + signed(y);
  const isNegative = sum < 0n;

  return exactNumber(isNegative, isNegative ? -sum : sum, exponent);
}

function exactProduct(x, y) {
  const isNegative = x.isNegative !== y.isNegative;

  return exactNumber(isNegative, x.significand * y.significand, x.exponent + y.exponent);
}

function exactQuotient(x, y) {
  // Far more bits than any format has.
  const shift = 128;
  const dividend = x.significand << BigInt(shift);
  const quotient = dividend / y.significand;
  const isNegative = x.isNegative !== y.isNegative;
  const hasRest = dividend % y.significand !== 0n;

  return exactNumber(isNegative, quotient, x.exponent - shift - y.exponent, hasRest);
}

function exactRoot(x) {
  // Half of the exponent has to be an integer.
  const shift = 128 + Math.abs(x.exponent % 2);
  const square = x.significand << BigInt(shift);
  const root = integerRoot(square);

  return exactNumber(false, root, (x.exponent - shift) / 2, root * root !== square);
}

// Cut off the lowest bits, or append zeros if the count is negative.
function cutNumber({ significand, hasRest }, count) {
  const { nothing, belowHalf, half, aboveHalf } = floatRest;

  if (count <= 0) {
    return [significand << BigInt(-count), hasRest ? belowHalf : nothing];
  }

  const places = BigInt(count);
  const kept = significand >> places;
  const dropped = significand - (kept << places);
  const middle = 1n << (places - 1n);

  if (dropped > middle || (dropped === middle && hasRest)) {
    return [kept, aboveHalf];
  }

  if (dropped === middle) {
    return [kept, half];
  }

  return [kept, dropped !== 0n || hasRest ? belowHalf : nothing];
}

function roundInteger(kept, rest, isNegative, rounding) {
  const isOdd = (kept & 1n) === 1n;
  const isExact = rest === floatRest.nothing;
  let goesUp;

  switch (rounding) {
    case floatModes.up:
      goesUp = !isExact && !isNegative;
      break;
    case floatModes.down:
      goesUp = !isExact && isNegative;
      break;
    case floatModes.away:
      goesUp = rest >= floatRest.half;
      break;
    case floatModes.odd:
      goesUp = !isExact && !isOdd;
      break;
    case floatModes.toZero:
      goesUp = false;
      break;
    default:
      goesUp = rest > floatRest.half || (rest === floatRest.half && isOdd);
  }

  return goesUp ? kept + 1n : kept;
}

// Estimates of a reciprocal and of that of a square root with eight bits.
function estimateReciprocal(value) {
  return Math.ceil(Math.floor(524288 / (2 * value + 1)) / 2);
}

function estimateReciprocalRoot(value) {
  const middle = value < 256 ? 2 * value + 1 : (value | 1) * 2;
  let estimate = 512;

  while (middle * (estimate + 1) ** 2 < 2 ** 28) {
    estimate++;
  }

  return Math.floor((estimate + 1) / 2);
}

function isSenselessProduct(x, y) {
  return (x.isInfinite && y.isZero) || (x.isZero && y.isInfinite);
}

// One operation while it is computed.
class FloatUnit {
  constructor(format, mode) {
    this.format = format;
    this.mode = mode;
    this.rounding = mode & floatRounding;
    this.raised = 0;
  }

  raise(...names) {
    for (const name of names) {
      this.raised |= floatExceptions[name];
    }
  }

  has(name) {
    return (this.mode & floatModes[name]) !== 0;
  }

  flushes(format) {
    return this.has(format === floatFormats.Half ? 'flushHalf' : 'flush');
  }

  hasNoInfinity(format) {
    return format === floatFormats.Half && this.has('alternativeHalf');
  }

  unpack(bits, format = this.format) {
    const fraction = bits & ((1n << format.places) - 1n);
    const field = bits >> format.places & format.largestField;
    const isSpecial = field === format.largestField && !this.hasNoInfinity(format);
    const isNan = isSpecial && fraction !== 0n;
    const isTiny = field === 0n && fraction !== 0n;
    const isFlushed = isTiny && this.flushes(format);

    if (isFlushed && format !== floatFormats.Half) {
      this.raise('tinyInput');
    }

    const hidden = field === 0n ? 0n : 1n << format.places;
    const significand = isFlushed ? 0n : hidden | fraction;
    const exponent = Math.max(Number(field), 1) - format.bias - format.fractionBits;
    const isNegative = (bits & format.sign) !== 0n;
    const isZero = !isSpecial && significand === 0n;

    return {
      bits,
      effectiveBits: isZero ? bits & format.sign : bits,
      format,
      isNegative,
      isNan,
      isSignaling: isNan && (bits & format.quiet) === 0n,
      isInfinite: isSpecial && !isNan,
      isZero,
      exact: exactNumber(isNegative, significand, exponent)
    };
  }

  negated(operand) {
    const exact = { ...operand.exact, isNegative: !operand.isNegative };

    return {
      ...operand,
      bits: operand.bits ^ operand.format.sign,
      effectiveBits: operand.effectiveBits ^ operand.format.sign,
      isNegative: !operand.isNegative,
      exact
    };
  }

  zero(isNegative, format = this.format) {
    return isNegative ? format.sign : 0n;
  }

  infinity(isNegative, format = this.format) {
    return this.zero(isNegative, format) | format.infinity;
  }

  // The nearest word of a format for a number other than zero.
  round(number, to = this.format) {
    const { isNegative, significand, exponent } = number;
    const sign = this.zero(isNegative, to);
    const power = bitLength(significand) - 1 + exponent;
    const smallestPower = 1 - to.bias;
    const isTiny = power < smallestPower;

    if (isTiny && this.flushes(to)) {
      this.raise('underflow');

      return sign;
    }

    const place = Math.max(power, smallestPower);
    const [kept, rest] = cutNumber(number, place - to.fractionBits - exponent);
    const fraction = roundInteger(kept, rest, isNegative, this.rounding);
    const isExact = rest === floatRest.nothing;

    // The hidden bit adds one to the field of the exponent. So does a carry.
    const bits = (BigInt(place - smallestPower) << to.places) + fraction;

    if (this.hasNoInfinity(to)) {
      if (bits >= to.sign) {
        this.raise('invalid');

        return sign | (to.sign - 1n);
      }
    } else if (bits >= to.infinity) {
      this.raise('overflow', 'inexact');

      return sign | (to.infinity - (this.staysFinite(isNegative) ? 1n : 0n));
    }

    if (!isExact) {
      this.raise('inexact');
    }

    if (!isExact && isTiny) {
      this.raise('underflow');
    }

    return sign | bits;
  }

  // Whether a number that is too large becomes the largest one.
  staysFinite(isNegative) {
    switch (this.rounding) {
      case floatModes.up: return isNegative;
      case floatModes.down: return !isNegative;
      case floatModes.toZero:
      case floatModes.odd:
        return true;
      default: return false;
    }
  }

  // The sign of a sum of zero depends on the way of rounding.
  roundSum(number) {
    if (number.significand === 0n) {
      return this.zero(this.rounding === floatModes.down);
    }

    return this.round(number);
  }

  invalid() {
    this.raise('invalid');

    return this.format.defaultNan;
  }

  quietNan(nan, to = this.format) {
    if (nan.isSignaling) {
      this.raise('invalid');
    }

    if (this.has('defaultNan')) {
      return to.defaultNan;
    }

    const fraction = nan.bits & (nan.format.quiet - 1n);
    const moved = fraction << to.places >> nan.format.places;

    return this.zero(nan.isNegative, to) | to.defaultNan | moved;
  }

  // The first signaling NaN, or else the first one, or else null.
  nanOf(...operands) {
    const nan = operands.find(operand => operand.isSignaling)
      ?? operands.find(operand => operand.isNan);

    return nan ? this.quietNan(nan) : null;
  }

  add(x, y) {
    if (x.isInfinite && y.isInfinite && x.isNegative !== y.isNegative) {
      return this.invalid();
    }

    if (x.isInfinite) {
      return x.bits;
    }

    if (y.isInfinite) {
      return y.bits;
    }

    if (x.isZero && y.isZero && x.isNegative === y.isNegative) {
      return this.zero(x.isNegative);
    }

    return this.roundSum(exactSum(x.exact, y.exact));
  }

  multiply(a, b, senseless) {
    const x = this.unpack(a);
    const y = this.unpack(b);
    const nan = this.nanOf(x, y);

    if (nan !== null) {
      return nan;
    }

    const isNegative = x.isNegative !== y.isNegative;

    if (isSenselessProduct(x, y)) {
      return senseless === null
        ? this.invalid()
        : this.round(exactNumber(isNegative, senseless, 0));
    }

    if (x.isInfinite || y.isInfinite) {
      return this.infinity(isNegative);
    }

    if (x.isZero || y.isZero) {
      return this.zero(isNegative);
    }

    return this.round(exactProduct(x.exact, y.exact));
  }

  divide(a, b) {
    const x = this.unpack(a);
    const y = this.unpack(b);
    const nan = this.nanOf(x, y);

    if (nan !== null) {
      return nan;
    }

    const isNegative = x.isNegative !== y.isNegative;

    if ((x.isZero && y.isZero) || (x.isInfinite && y.isInfinite)) {
      return this.invalid();
    }

    if (x.isInfinite) {
      return this.infinity(isNegative);
    }

    if (y.isZero) {
      this.raise('divisionByZero');

      return this.infinity(isNegative);
    }

    if (x.isZero || y.isInfinite) {
      return this.zero(isNegative);
    }

    return this.round(exactQuotient(x.exact, y.exact));
  }

  // a + b * c, with the last two in the format of the factors.
  multiplyAdd(a, b, c, factors) {
    const addend = this.unpack(a);
    const x = this.unpack(b, factors);
    const y = this.unpack(c, factors);

    // A quiet NaN that is added does not hide a product that is none.
    if (isSenselessProduct(x, y) && !addend.isSignaling) {
      return this.invalid();
    }

    const nan = this.nanOf(addend, x, y);

    if (nan !== null) {
      return nan;
    }

    const isNegative = x.isNegative !== y.isNegative;
    const isInfinite = x.isInfinite || y.isInfinite;

    if (isInfinite && addend.isInfinite && isNegative !== addend.isNegative) {
      return this.invalid();
    }

    if (addend.isInfinite) {
      return addend.bits;
    }

    if (isInfinite) {
      return this.infinity(isNegative);
    }

    const product = exactProduct(x.exact, y.exact);

    if (addend.isZero && product.significand === 0n && isNegative === addend.isNegative) {
      return this.zero(isNegative);
    }

    return this.roundSum(exactSum(addend.exact, product));
  }

  // constant - a * b, times two to the power of a number.
  step(a, b, constant, power) {
    const x = this.negated(this.unpack(a));
    const y = this.unpack(b);
    const nan = this.nanOf(x, y);

    if (nan !== null) {
      return nan;
    }

    const first = exactNumber(false, constant, 0);
    let sum = first;

    if (!isSenselessProduct(x, y)) {
      if (x.isInfinite || y.isInfinite) {
        return this.infinity(x.isNegative !== y.isNegative);
      }

      sum = exactSum(first, exactProduct(x.exact, y.exact));
    }

    return this.roundSum({ ...sum, exponent: sum.exponent + power });
  }

  squareRoot(a) {
    const x = this.unpack(a);
    const nan = this.nanOf(x);

    if (nan !== null) {
      return nan;
    }

    if (x.isZero) {
      return this.zero(x.isNegative);
    }

    if (x.isNegative) {
      return this.invalid();
    }

    return x.isInfinite ? x.bits : this.round(exactRoot(x.exact));
  }

  // An integer that is in the same order as the numbers are.
  rank(x) {
    const magnitude = x.effectiveBits & ~x.format.sign;

    return x.isNegative ? -magnitude : magnitude;
  }

  extreme(x, y, isLargest) {
    const nan = this.nanOf(x, y);

    if (nan !== null) {
      return nan;
    }

    if (x.isZero && y.isZero) {
      return this.zero(isLargest
        ? x.isNegative && y.isNegative
        : x.isNegative || y.isNegative);
    }

    const takesFirst = this.rank(x) > this.rank(y) === isLargest;

    return (takesFirst ? x : y).effectiveBits;
  }

  // A single quiet NaN counts as the infinity that any number is taken for.
  extremeNumber(a, b, isLargest) {
    const x = this.unpack(a);
    const y = this.unpack(b);
    const isQuiet = operand => operand.isNan && !operand.isSignaling;
    const neutral = this.unpack(this.infinity(isLargest));

    if (isQuiet(x) && !isQuiet(y)) {
      return this.extreme(neutral, y, isLargest);
    }

    if (isQuiet(y) && !isQuiet(x)) {
      return this.extreme(x, neutral, isLargest);
    }

    return this.extreme(x, y, isLargest);
  }

  // Null if the operands have no order.
  compare(a, b, quietIsInvalid) {
    const x = this.unpack(a);
    const y = this.unpack(b);

    if (!x.isNan && !y.isNan) {
      return this.rank(x) - this.rank(y);
    }

    if (quietIsInvalid || x.isSignaling || y.isSignaling) {
      this.raise('invalid');
    }

    return null;
  }

  convert(a, to) {
    const x = this.unpack(a);
    const sign = this.zero(x.isNegative, to);

    if (this.hasNoInfinity(to) && (x.isNan || x.isInfinite)) {
      this.raise('invalid');

      return x.isNan ? sign : sign | (to.sign - 1n);
    }

    if (x.isNan) {
      return this.quietNan(x, to);
    }

    if (x.isInfinite) {
      return sign | to.infinity;
    }

    return x.isZero ? sign : this.round(x.exact, to);
  }

  // The word for an integer that the format has.
  integer(significand, isNegative) {
    if (significand === 0n) {
      return this.zero(isNegative);
    }

    return this.round(exactNumber(isNegative, significand, 0));
  }

  // The magnitude as an integer, and what was cut off. Null if it is none.
  nearestInteger(x, power) {
    if (x.isNan || x.isInfinite) {
      return null;
    }

    const [kept, rest] = cutNumber(x.exact, -(x.exact.exponent + power));

    return [roundInteger(kept, rest, x.isNegative, this.rounding), rest];
  }

  roundToInteger(a, notesChange) {
    const x = this.unpack(a);
    const nan = this.nanOf(x);

    if (nan !== null) {
      return nan;
    }

    if (x.isInfinite || x.isZero) {
      return x.effectiveBits;
    }

    if (x.exact.exponent >= 0) {
      return x.bits;
    }

    const [integer, rest] = this.nearestInteger(x, 0);

    if (notesChange && rest !== floatRest.nothing) {
      this.raise('inexact');
    }

    return this.integer(integer, x.isNegative);
  }

  roundWithin(a, width) {
    const x = this.unpack(a);
    const limit = 1n << BigInt(width - 1);

    if (x.isZero) {
      return x.effectiveBits;
    }

    const nearest = this.nearestInteger(x, 0);

    if (nearest) {
      const [integer, rest] = nearest;
      const largest = x.isNegative ? limit : limit - 1n;

      if (integer <= largest) {
        if (rest !== floatRest.nothing) {
          this.raise('inexact');
        }

        return this.integer(integer, x.isNegative);
      }
    }

    this.raise('invalid');

    return this.integer(limit, true);
  }

  toInteger(a, power, width, isSigned) {
    const x = this.unpack(a);

    if (x.isNan) {
      this.raise('invalid');

      return 0n;
    }

    const half = 1n << BigInt(width - 1);
    const [least, most] = isSigned ? [half, half - 1n] : [0n, 2n * half - 1n];
    const largest = x.isNegative ? least : most;
    const nearest = this.nearestInteger(x, Number(power));
    let magnitude = largest;

    if (nearest && nearest[0] <= largest) {
      magnitude = nearest[0];

      if (nearest[1] !== floatRest.nothing) {
        this.raise('inexact');
      }
    } else {
      this.raise('invalid');
    }

    return BigInt.asUintN(width, x.isNegative ? -magnitude : magnitude);
  }

  // The lower bits of the integer, and whether it is the same number.
  toScript(a) {
    const x = this.unpack(a);

    if (x.isNan || x.isInfinite) {
      this.raise('invalid');

      return [0n, false];
    }

    const [magnitude, rest] = cutNumber(x.exact, -x.exact.exponent);
    const fits = magnitude <= (x.isNegative ? 0x80000000n : 0x7fffffffn);
    const isExact = rest === floatRest.nothing;

    if (!fits) {
      this.raise('invalid');
    } else if (!isExact) {
      this.raise('inexact');
    }

    const integer = BigInt.asUintN(32, x.isNegative ? -magnitude : magnitude);
    // Negative zero, or a tiny number that counts as zero.
    const isOtherZero = x.exact.significand === 0n && a !== 0n;

    return [integer, fits && isExact && !isOtherZero];
  }

  convertInteger(integer, power) {
    if (integer === 0n) {
      return 0n;
    }

    const isNegative = integer < 0n;
    const magnitude = isNegative ? -integer : integer;

    return this.round(exactNumber(isNegative, magnitude, -Number(power)));
  }

  // The field of the exponent and the fraction with 52 bits. Those of a tiny
  // number are as if it had a hidden bit.
  normalFields(bits) {
    const { places, largestField } = this.format;
    const field = Number(bits >> places & largestField);
    const fraction = BigInt.asUintN(52, bits << (52n - places));

    if (field !== 0) {
      return [field, fraction];
    }

    const shift = 53 - bitLength(fraction);

    return [1 - shift, BigInt.asUintN(52, fraction << BigInt(shift))];
  }

  reciprocal(a) {
    const x = this.unpack(a);
    const nan = this.nanOf(x);

    if (nan !== null) {
      return nan;
    }

    if (x.isInfinite) {
      return this.zero(x.isNegative);
    }

    if (x.isZero) {
      this.raise('divisionByZero');

      return this.infinity(x.isNegative);
    }

    const { bias, places } = this.format;
    const [field, fraction] = this.normalFields(a);

    if (field < -1) {
      this.raise('overflow', 'inexact');

      return this.infinity(x.isNegative) - (this.staysFinite(x.isNegative) ? 1n : 0n);
    }

    if (field >= 2 * bias - 1 && this.flushes(this.format)) {
      this.raise('underflow');

      return this.zero(x.isNegative);
    }

    const estimate = estimateReciprocal(256 | Number(fraction >> 44n));
    const significand = BigInt(estimate) << (places - 8n);
    const resultField = 2 * bias - 1 - field;
    const bits = resultField > 0
      ? (BigInt(resultField - 1) << places) + significand
      : significand >> BigInt(1 - resultField);

    return this.zero(x.isNegative) | bits;
  }

  reciprocalRoot(a) {
    const x = this.unpack(a);
    const nan = this.nanOf(x);

    if (nan !== null) {
      return nan;
    }

    if (x.isZero) {
      this.raise('divisionByZero');

      return this.infinity(x.isNegative);
    }

    if (x.isNegative) {
      return this.invalid();
    }

    if (x.isInfinite) {
      return 0n;
    }

    const { bias, places } = this.format;
    const [field, fraction] = this.normalFields(a);
    const scaled = field % 2 === 0
      ? 256 | Number(fraction >> 44n)
      : 128 | Number(fraction >> 45n);
    const resultField = Math.floor((3 * bias - 1 - field) / 2);
    const significand = BigInt(estimateReciprocalRoot(scaled)) << (places - 8n);

    return (BigInt(resultField - 1) << places) + significand;
  }

  reciprocalExponent(a) {
    const x = this.unpack(a);
    const nan = this.nanOf(x);

    if (nan !== null) {
      return nan;
    }

    const all = this.format.infinity;
    const field = a & all;
    const inverted = field === 0n ? all - (1n << this.format.places) : all - field;

    return this.zero(x.isNegative) | inverted;
  }
}

// By the names of FloatOp. The number of parameters after the first is that
// of the operands.
const floatOperations = {
  Add(unit, a, b) {
    const [x, y] = [unit.unpack(a), unit.unpack(b)];

    return unit.nanOf(x, y) ?? unit.add(x, y);
  },
  Sub(unit, a, b) {
    const [x, y] = [unit.unpack(a), unit.unpack(b)];

    return unit.nanOf(x, y) ?? unit.add(x, unit.negated(y));
  },
  Mul: (unit, a, b) => unit.multiply(a, b, null),
  MulExtended: (unit, a, b) => unit.multiply(a, b, 2n),
  Div: (unit, a, b) => unit.divide(a, b),
  AddProduct: (unit, a, b, c) => unit.multiplyAdd(a, b, c, unit.format),
  AddProductOfHalves: (unit, a, b, c) => unit.multiplyAdd(a, b, c, floatFormats.Half),
  ReciprocalStep: (unit, a, b) => unit.step(a, b, 2n, 0),
  RootStep: (unit, a, b) => unit.step(a, b, 3n, -1),
  Sqrt: (unit, a) => unit.squareRoot(a),
  Max: (unit, a, b) => unit.extreme(unit.unpack(a), unit.unpack(b), true),
  Min: (unit, a, b) => unit.extreme(unit.unpack(a), unit.unpack(b), false),
  MaxNumber: (unit, a, b) => unit.extremeNumber(a, b, true),
  MinNumber: (unit, a, b) => unit.extremeNumber(a, b, false),
  Round: (unit, a) => unit.roundToInteger(a, false),
  RoundExact: (unit, a) => unit.roundToInteger(a, true),
  RoundTo32: (unit, a) => unit.roundWithin(a, 32),
  RoundTo64: (unit, a) => unit.roundWithin(a, 64),
  Reciprocal: (unit, a) => unit.reciprocal(a),
  ReciprocalRoot: (unit, a) => unit.reciprocalRoot(a),
  ReciprocalExponent: (unit, a) => unit.reciprocalExponent(a),
  ReciprocalFixed(unit, a) {
    return a >> 31n === 0n
      ? 0xffffffffn
      : BigInt(estimateReciprocal(Number(a >> 23n))) << 23n;
  },
  ReciprocalRootFixed(unit, a) {
    return a >> 30n === 0n
      ? 0xffffffffn
      : BigInt(estimateReciprocalRoot(Number(a >> 23n))) << 23n;
  },
  ToHalf: (unit, a) => unit.convert(a, floatFormats.Half),
  ToBrain: (unit, a) => unit.convert(a, floatFormats.Brain),
  ToSingle: (unit, a) => unit.convert(a, floatFormats.Single),
  ToDouble: (unit, a) => unit.convert(a, floatFormats.Double),
  ToSigned16: (unit, a, power) => unit.toInteger(a, power, 16, true),
  ToSigned32: (unit, a, power) => unit.toInteger(a, power, 32, true),
  ToSigned64: (unit, a, power) => unit.toInteger(a, power, 64, true),
  ToUnsigned16: (unit, a, power) => unit.toInteger(a, power, 16, false),
  ToUnsigned32: (unit, a, power) => unit.toInteger(a, power, 32, false),
  ToUnsigned64: (unit, a, power) => unit.toInteger(a, power, 64, false),
  ToScript: (unit, a) => unit.toScript(a)[0],
  IsScriptInteger: (unit, a) => BigInt(unit.toScript(a)[1]),
  FromSigned: (unit, a, power) => unit.convertInteger(BigInt.asIntN(64, a), power),
  FromUnsigned: (unit, a, power) => unit.convertInteger(a, power),
  Equal: (unit, a, b) => BigInt(unit.compare(a, b, false) === 0n),
  Less(unit, a, b) {
    const order = unit.compare(a, b, true);

    return BigInt(order !== null && order < 0n);
  },
  LessEqual(unit, a, b) {
    const order = unit.compare(a, b, true);

    return BigInt(order !== null && order <= 0n);
  },
  Unordered: (unit, a, b) => BigInt(unit.compare(a, b, false) === null)
};

// The functions for the result of an operation and for its exceptions, with as
// many parameters as it has operands.
function floating(name, formatName, mode) {
  const operation = floatOperations[name];
  const isConversion = ['ToHalf', 'ToBrain', 'ToSingle', 'ToDouble'].includes(name);
  const ignored = isConversion ? floatModes.flushHalf : floatModes.alternativeHalf;

  function evaluate(operands) {
    const unit = new FloatUnit(floatFormats[formatName], mode & ~ignored);
    const value = operation(unit, ...operands);

    return { value, raised: BigInt(unit.raised) };
  }

  function select(result) {
    switch (operation.length - 1) {
      case 1: return a => evaluate([a])[result];
      case 2: return (a, b) => evaluate([a, b])[result];
      default: return (a, b, c) => evaluate([a, b, c])[result];
    }
  }

  return { value: select('value'), raised: select('raised') };
}
