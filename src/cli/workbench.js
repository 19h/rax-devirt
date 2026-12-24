// Static reports and downloads stay usable even if a browser disables workers.
(() => {
  const panel = document.querySelector('#workbench');
  const downloads = document.querySelector('#downloads');
  let script;

  function download(name, source) {
    const file = new Blob([source], { type: 'text/plain;charset=utf-8' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(file);
    link.download = name;
    link.click();

    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  for (const section of document.querySelectorAll('.source')) {
    const preview = section.querySelector('code').textContent;
    const payload = section.querySelector('template').content.textContent;
    const source = preview + payload;
    const name = section.dataset.file;
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = 'Download ' + name.slice(name.lastIndexOf('.'));
    button.addEventListener('click', () => download(name, source));
    downloads.append(button);

    if (name.endsWith('.mjs')) {
      script = source;
    }
  }

  if (!script || !window.Worker || !window.BigInt) {
    return;
  }

  const find = id => panel.querySelector('#' + id);
  const form = find('evaluator');
  const status = find('bench-state');
  const message = find('bench-message');
  const evaluateButton = find('evaluate');
  const cancel = find('cancel');
  const reset = find('reset-inputs');
  const presets = find('presets');
  const search = find('input-search');
  const inputList = find('input-words');
  const outputList = find('result-words');
  const base = find('base');
  const changes = find('changed');
  const words = text => text ? text.split(',').map(BigInt) : [];
  const seed = words(panel.dataset.inputs);
  const reference = words(panel.dataset.outputs);
  const fields = [];
  let outputs = [];
  let worker;
  let url;
  let hexadecimal = false;
  let displayed = reference;

  function format(value) {
    return hexadecimal ? '0x' + value.toString(16) : value.toString();
  }

  function inputValues() {
    return fields.map(field => field.value.trim());
  }

  function inspect(request) {
    if (!worker) {
      return;
    }

    if (!request) {
      worker.postMessage({ release: true });

      return;
    }

    worker.postMessage({ inspect: request, values: inputValues() });
  }

  const inspector = createInspector(panel, inspect, format);

  function state(label, detail, kind) {
    status.textContent = label;
    status.dataset.kind = kind;
    message.textContent = detail;
  }

  function buildInputs(inputs) {
    search.hidden = inputs.length <= 8;

    for (const [index, word] of inputs.entries()) {
      const row = document.createElement('label');
      const name = document.createElement('span');
      const hint = document.createElement('span');
      const control = document.createElement('input');
      const full = (1n << BigInt(word.bits)) - 1n;
      const bounded = word.min > 0n || word.max < full;
      row.dataset.name = word.name.toLowerCase();
      name.textContent = word.name;
      hint.className = 'word-hint';
      hint.textContent = bounded ? word.min + ' – ' + word.max : word.bits + ' bits';
      name.append(hint);
      control.type = 'text';
      control.autocomplete = 'off';
      control.spellcheck = false;
      control.defaultValue = seed[index].toString();
      control.setAttribute('aria-label', word.name);
      control.addEventListener('input', () => {
        if (presets) {
          presets.value = 'custom';
        }

        control.removeAttribute('aria-invalid');
        row.classList.toggle('edited', control.value !== control.defaultValue);
        invalidate();
        state('Edited', 'Evaluate to update the outputs.', 'edited');
      });

      fields.push(control);
      row.append(name, control);
      inputList.append(row);
    }
  }

  function filterResults(enabled) {
    changes.setAttribute('aria-pressed', String(enabled));
    outputList.classList.toggle('changes-only', enabled);
  }

  function invalidate() {
    inspector.close();
    outputList.classList.add('previous');

    for (const link of outputList.querySelectorAll('.trace-link')) {
      link.disabled = true;
    }
  }

  function show(values) {
    displayed = values;
    outputList.classList.remove('previous');
    outputList.replaceChildren();
    let changed = 0;

    for (const [index, value] of values.entries()) {
      const row = document.createElement('div');
      const name = document.createElement('button');
      const number = document.createElement('span');
      const word = outputs[index].name;
      name.type = 'button';
      name.className = 'trace-link';
      name.textContent = word;
      name.setAttribute('aria-label', 'Trace ' + word);
      name.setAttribute('aria-controls', 'inspector');
      name.addEventListener('click', () => inspector.open(index, word, value));
      number.textContent = format(value);

      if (value !== reference[index]) {
        changed++;
        row.classList.add('edited');
        row.title = 'Checked seed returned ' + reference[index];
      }

      row.append(name, number);
      outputList.append(row);
    }

    changes.hidden = outputs.length <= 8;
    changes.disabled = changed === 0;

    if (!changed) {
      filterResults(false);
    }

    return changed;
  }

  function busy(running) {
    evaluateButton.disabled = running;
    cancel.hidden = !running;
    reset.disabled = running;

    if (presets) {
      presets.disabled = running;
    }

    for (const field of fields) {
      field.disabled = running;
    }
  }

  function stop() {
    worker?.terminate();
    worker = null;

    if (url) {
      URL.revokeObjectURL(url);
      url = null;
    }
  }

  function unavailable() {
    stop();
    inspector.close();
    form.hidden = true;
    state('Evaluator unavailable · Use the report or downloads below', '', 'error');
  }

  function matches(values, expected) {
    return values && values.length === expected.length
      && values.every((value, i) => value === expected[i]);
  }

  function received({ data, target }) {
    if (target !== worker) {
      return;
    }

    if (data.inspect) {
      inspector.receive(data.inspect);

      return;
    }

    busy(false);

    if (data.initial) {
      if (!matches(data.values, reference)) {
        unavailable();

        return;
      }

      outputs = data.outputs;

      if (!fields.length) {
        buildInputs(data.inputs);
      }

      show(reference);
      state('Checked seed', 'All outputs matched the recorded run.', 'verified');

      return;
    }

    if (data.error) {
      show([]);
      state('No prediction', data.error, 'error');

      if (data.invalid !== undefined) {
        const field = fields[data.invalid];
        field.closest('label').hidden = false;
        field.setAttribute('aria-invalid', 'true');
        field.focus();
      }

      return;
    }

    const preset = presets?.selectedOptions[0];
    const recorded = preset?.dataset.outputs;

    if (recorded && !matches(data.values, words(recorded))) {
      unavailable();

      return;
    }

    const changed = show(data.values);
    const suffix = changed === 1 ? ' output changed' : ' outputs changed';
    const detail = changed + suffix + ' from the checked seed.';

    if (recorded) {
      state('Checked run', 'Matched RAX. ' + detail, 'verified');
    } else {
      state('Prediction', detail, 'predicted');
    }
  }

  // This function runs inside the exported module's worker. Both control
  // messages and results travel as data, including the BigInt words.
  function bridge() {
    let history;

    function inspect(request, values) {
      const { id, index, turn, slot } = request;

      try {
        history ??= trace(values);
        const node = turn === undefined ? history.output(index) : history.at(turn, slot);
        const transfer = history.transfer(node.turn);

        return {
          id,
          node,
          count: history.length,
          size: transfer.size,
          conditions: transfer.guards,
          value: history.values[index]
        };
      } catch (error) {
        return { id, error: error.message };
      }
    }

    self.onmessage = ({ data }) => {
      if (data.inspect) {
        const result = inspect(data.inspect, data.values);
        self.postMessage({ inspect: result });

        return;
      }

      history = null;

      if (data.release) {
        return;
      }

      const response = { initial: data.initial };

      try {
        response.values = evaluate(data.values);

        if (data.initial) {
          response.inputs = inputs;
          response.outputs = outputs;
        }
      } catch (error) {
        response.error = error.message;

        for (const [index, word] of inputs.entries()) {
          try {
            inputWord(data.values[index], word);
          } catch {
            response.invalid = index;
            break;
          }
        }
      }

      self.postMessage(response);
    };
  }

  function start() {
    state('Checking the seed…', '', 'pending');
    busy(true);
    cancel.hidden = true;

    try {
      // Chromium rejects module workers created from a file URL. The
      // standalone module has no imports and one top-level export.
      const body = script.replace('\nexport const {', '\nconst {');
      const source = new Blob([body, '\n(', bridge.toString(), ')();'], {
        type: 'text/javascript'
      });
      url = URL.createObjectURL(source);
      worker = new Worker(url);
      worker.onmessage = received;
      worker.onerror = unavailable;
      worker.postMessage({ initial: true, values: seed });
    } catch {
      unavailable();
    }
  }

  function restore() {
    inspector.close();
    form.reset();

    for (const field of fields) {
      field.removeAttribute('aria-invalid');
    }

    for (const row of inputList.children) {
      row.classList.remove('edited');
      row.hidden = false;
    }

    show(reference);
    state('Checked seed', 'All outputs matched the recorded run.', 'verified');
  }

  presets?.addEventListener('change', () => {
    const option = presets.selectedOptions[0];
    restore();

    if (option.value === 'seed') {
      return;
    }

    presets.value = option.value;
    const values = words(option.dataset.inputs);

    for (const [index, field] of fields.entries()) {
      field.value = values[index].toString();
      field.closest('label').classList.toggle('edited', values[index] !== seed[index]);
    }

    form.requestSubmit();
  });

  search.addEventListener('input', () => {
    const query = search.value.toLowerCase().trim();

    for (const row of inputList.children) {
      row.hidden = !row.dataset.name.includes(query);
    }
  });

  base.addEventListener('click', () => {
    hexadecimal = !hexadecimal;
    base.setAttribute('aria-pressed', String(hexadecimal));
    const previous = outputList.classList.contains('previous');
    show(displayed);

    if (previous) {
      invalidate();
    } else {
      inspector.render();
    }
  });

  changes.addEventListener('click', () => {
    filterResults(changes.getAttribute('aria-pressed') !== 'true');
  });

  form.addEventListener('submit', event => {
    event.preventDefault();
    const values = inputValues();
    busy(true);
    invalidate();
    state('Evaluating…', '', 'pending');
    worker.postMessage({ initial: false, values });
  });

  reset.addEventListener('click', restore);
  cancel.addEventListener('click', () => {
    stop();
    restore();
    start();
  });

  panel.hidden = false;
  start();
})();
