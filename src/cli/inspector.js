// Inspect one recovered transfer at a time. All values and links come from
// the worker. A request number prevents an old response replacing a new run.
function createInspector(panel, send, format) {
  const section = panel.querySelector('#inspector');
  const field = name => section.querySelector('#trace-' + name);
  const title = field('title');
  const status = field('status');
  const detail = field('detail');
  const back = field('back');
  const result = field('return');
  const target = field('target');
  const guards = field('guards');
  const operands = field('operands');
  const history = [];
  let output;
  let current;
  let request = 0;

  const titles = {
    Not: 'Bitwise complement',
    Neg: 'Negate',
    ParityEven: 'Even parity of low byte',
    Clz: 'Count leading zeros',
    Ctz: 'Count trailing zeros',
    Add: 'Add',
    Sub: 'Subtract',
    Mul: 'Multiply',
    MulHiU: 'High half of unsigned product',
    MulHiS: 'High half of signed product',
    And: 'Bitwise AND',
    Or: 'Bitwise OR',
    Xor: 'Bitwise XOR',
    Shl: 'Shift left',
    Lshr: 'Logical shift right',
    Ashr: 'Arithmetic shift right',
    Eq: 'Equal',
    Ult: 'Unsigned less than',
    Slt: 'Signed less than',
    Ite: 'Select by condition',
    DivQU: 'Unsigned quotient',
    DivRU: 'Unsigned remainder',
    DivQS: 'Signed quotient',
    DivRS: 'Signed remainder'
  };

  // AddProduct on Double reads Floating-point add product · double.
  function floatTitle([mode, name, format]) {
    const words = name.replace(/([A-Z])/g, ' $1').toLowerCase();
    const special = mode === 0 ? '' : ' · mode ' + mode;

    return 'Floating-point' + words + ' · ' + format.toLowerCase() + special;
  }

  const polynomialTitles = {
    CarrylessProduct: 'Product without carries',
    CarrylessProductHigh: 'High half of product without carries',
    AesSubstitute: 'AES SubBytes',
    Sm4Substitute: 'SM4 byte substitution',
    AesInverseSubstitute: 'AES inverse SubBytes',
    AesMix: 'AES MixColumns',
    AesInverseMix: 'AES inverse MixColumns'
  };

  function operation(node) {
    const [width, extra] = node.args;

    switch (node.operation) {
      case 'Input':
        return (node.turn ? 'Parameter · ' : 'Input · ') + node.name;
      case 'Constant':
        return 'Constant';
      case 'Lookup':
        return 'Table read · ' + width + (width === 1 ? ' byte' : ' bytes');
      case 'Concat':
        return 'Concatenate · ' + width + ' low bits';
      case 'Extract':
        return width === 1 ? 'Bit ' + extra : 'Bits ' + (extra + width - 1) + ' to ' + extra;
      case 'ExtendSign':
        return 'Sign extend · ' + extra + ' to ' + width + ' bits';
      case 'Divide':
        return 'Divide by ' + format(BigInt(width));
      case 'Sign':
        return 'Signature hash · key ' + node.args[2];
      case 'Float':
        return floatTitle(node.args);
      case 'Raised':
        return 'Exceptions of ' + floatTitle(node.args);
      case 'Polynomial':
        return polynomialTitles[extra] + ' · ' + width + (width === 1 ? ' bit' : ' bits');
      default:
        return titles[node.operation] + ' · ' + width + (width === 1 ? ' bit' : ' bits');
    }
  }

  function labels(node) {
    switch (node.operation) {
      case 'Input':
        return ['Previous transfer'];
      case 'Lookup':
        return ['Address'];
      case 'Concat':
        return ['High', 'Low'];
      case 'Ite':
        return ['Condition', 'If true', 'If false'];
      case 'Shl':
      case 'Lshr':
      case 'Ashr':
        return ['Value', 'Shift count'];
      case 'DivQU':
      case 'DivRU':
      case 'DivQS':
      case 'DivRS':
        return ['High', 'Low', 'Divisor'];
      case 'Sign':
        return ['Data', 'Modifier'];
      case 'Float':
      case 'Raised':
        if (node.operands.length === 3) {
          return ['Addend', 'Factor', 'Factor'];
        }

        return node.operands.length === 1 ? ['Source'] : ['Left', 'Right'];
      default:
        return node.operands.length === 1 ? ['Source'] : ['Left', 'Right'];
    }
  }

  function follow(turn, slot) {
    const id = ++request;
    back.disabled = true;
    result.disabled = true;
    status.textContent = 'Reading the calculation…';
    section.setAttribute('aria-busy', 'true');
    send({ id, index: output.index, turn, slot });
  }

  function showOperands(node) {
    operands.replaceChildren();
    const names = labels(node);
    const choice = node.operation === 'Ite';
    const selected = choice && (node.operands[0].value ? 1 : 2);

    if (node.operands.length === 0) {
      const note = document.createElement('span');
      note.className = 'trace-leaf';
      note.textContent = node.operation === 'Input'
        ? 'Supplied by the displayed input.'
        : 'Fixed in this computation.';
      operands.append(note);

      return;
    }

    for (const [index, ref] of node.operands.entries()) {
      const card = document.createElement('button');
      const name = document.createElement('span');
      const slot = document.createElement('code');
      const value = document.createElement('code');
      card.type = 'button';
      name.textContent = names[index];
      slot.textContent = 'v' + ref.slot;
      value.textContent = format(ref.value);

      if (index === selected) {
        card.className = 'selected';
        name.textContent += ' · selected';
      }

      card.append(name, slot, value);
      card.addEventListener('click', () => follow(ref.turn, ref.slot));
      operands.append(card);
    }
  }

  function showGuards(conditions) {
    guards.hidden = conditions.length === 0;
    guards.replaceChildren(new Option('Inspect a guard', ''));

    for (const [index, guard] of conditions.entries()) {
      const label = 'Guard ' + (index + 1) + ' · v' + guard.slot + ' = ' + format(guard.expected);

      guards.add(new Option(label, String(guard.slot)));
    }
  }

  function render() {
    if (!current) {
      return;
    }

    const { node, conditions, count } = current;
    const transfer = 'Transfer ' + (node.turn + 1) + ' of ' + count;
    const place = 'Block ' + node.block + ' · Path ' + node.path;
    field('position').textContent = transfer + ' · ' + place;
    field('slot').textContent = 'v' + node.slot;
    field('operation').textContent = operation(node);
    field('value').textContent = format(node.value);
    target.value = 'v' + node.slot;
    back.disabled = history.length <= 1;
    result.disabled = back.disabled;
    showOperands(node);
    showGuards(conditions);
    detail.hidden = false;
  }

  function receive(response) {
    if (response.id !== request || section.hidden) {
      return;
    }

    section.removeAttribute('aria-busy');

    if (response.error || response.value !== output.value) {
      status.textContent = response.error || 'Trace disagrees with the displayed output.';

      return;
    }

    const { turn, slot } = response.node;
    const last = history.at(-1);

    if (!last || last.turn !== turn || last.slot !== slot) {
      history.push({ turn, slot });
    }

    current = response;
    render();
    status.textContent = response.node.operands.length
      ? 'Select an operand to follow its value.'
      : 'This value has no earlier operands.';
    title.focus({ preventScroll: true });
    section.scrollIntoView({ block: 'nearest' });
  }

  function open(index, name, value) {
    output = { index, value };
    current = null;
    history.length = 0;
    detail.hidden = true;
    back.disabled = true;
    result.disabled = true;
    field('word').textContent = name;
    section.hidden = false;
    section.scrollIntoView({ block: 'nearest' });
    follow();
  }

  function close() {
    if (section.hidden) {
      return;
    }

    request++;
    current = null;
    history.length = 0;
    section.hidden = true;
    section.removeAttribute('aria-busy');
    send(null);
  }

  function dismiss() {
    const trigger = panel.querySelectorAll('.trace-link')[output.index];
    close();
    trigger?.focus();
  }

  field('close').addEventListener('click', dismiss);
  section.addEventListener('keydown', event => {
    if (event.key === 'Escape') {
      dismiss();
    }
  });

  back.addEventListener('click', () => {
    history.pop();
    const previous = history.at(-1);

    follow(previous.turn, previous.slot);
  });

  result.addEventListener('click', () => {
    history.length = 1;
    follow();
  });

  guards.addEventListener('change', () => {
    if (guards.value !== '') {
      follow(current.node.turn, Number(guards.value));
    }
  });

  field('jump').addEventListener('submit', event => {
    event.preventDefault();
    const match = /^v?([0-9]+)$/i.exec(target.value.trim());

    if (!match || Number(match[1]) >= current.size) {
      status.textContent = 'Enter a slot from v0 through v' + (current.size - 1) + '.';
      target.select();

      return;
    }

    follow(current.node.turn, Number(match[1]));
  });

  return { open, close, render, receive };
}
