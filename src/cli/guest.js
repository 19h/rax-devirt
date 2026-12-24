// The complete guest graph stays local. Only the current neighborhood needs
// DOM elements, even in a trace with many distinct dispatch targets.
(() => {
  const panel = document.querySelector('#guest-flow');
  const find = id => panel.querySelector('#guest-' + id);
  const { blocks, guards, stop } = JSON.parse(find('data').content.textContent);
  const list = find('list');
  const current = find('current');
  const group = find('group');
  const search = find('find');
  const back = find('back');
  const history = [];
  const incoming = blocks.map(() => []);
  const numbers = blocks.map((block, index) => index);
  let selected = 0;

  for (const [source, block] of blocks.entries()) {
    for (const edge of block.exits) {
      if (edge.target !== null) {
        incoming[edge.target].push({ ...edge, target: source });
      }
    }
  }

  function item(tag, text) {
    const element = document.createElement(tag);
    element.textContent = text;

    return element;
  }

  function match(id) {
    const block = blocks[id];

    switch (group.value) {
      case 'guard':
        return Object.hasOwn(guards, block.last_pc);
      case 'fork':
        return block.exits.length > 1;
      case 'all':
        return true;
      default:
        return block.exits.some(edge => edge.kind === group.value);
    }
  }

  function renderList() {
    const query = search.value.toLowerCase().trim();
    const results = document.createDocumentFragment();

    for (const id of numbers) {
      const block = blocks[id];
      const text = 'b' + id + ' ' + block.first_pc + ' ' + block.last_pc;

      if (!match(id) || !text.includes(query)) {
        continue;
      }

      const button = item('button', '');
      button.append(item('span', 'B' + id), item('code', block.first_pc));
      button.type = 'button';
      button.dataset.id = id;
      button.setAttribute('aria-current', String(id === selected));
      results.append(button);
    }

    if (!results.childElementCount) {
      results.append(item('p', 'No matching blocks'));
    }

    list.replaceChildren(results);
  }

  function neighbors(title, edges) {
    const section = item('section', '');
    section.append(item('h3', title + ' · ' + edges.length));

    for (const edge of edges) {
      const { target, visits, kind } = edge;
      const row = item(target === null ? 'div' : 'button', '');
      const address = target === null ? stop : blocks[target].first_pc;
      const label = target === null ? 'Stop' : 'B' + target;
      const detail = kind.replaceAll('_', ' ') + ' · ' + visits.toLocaleString() + '×';

      if (target !== null) {
        row.type = 'button';
        row.dataset.id = target;
      }

      row.className = 'guest-link';
      row.append(item('code', label + '  ' + address), item('span', detail));
      section.append(row);
    }

    return section;
  }

  function display(id) {
    selected = id;
    back.disabled = history.length === 0;
    const block = blocks[id];
    const range = block.first_pc === block.last_pc
      ? block.first_pc
      : block.first_pc + ' – ' + block.last_pc;
    const title = item('h3', 'B' + id + '  ·  ' + range);
    const size = block.instructions + (block.instructions === 1 ? ' instruction' : ' instructions');
    const visits = block.visits.toLocaleString() + (block.visits === 1 ? ' visit' : ' visits');
    current.replaceChildren(title, item('p', size + '  ·  ' + visits));

    if (block.predicate) {
      current.append(item('code', 'if ' + block.predicate));
    }

    const names = guards[block.last_pc];

    if (names?.length) {
      const why = 'A recovered control guard at this address reads ' + names.join(', ');
      current.append(item('p', why));
    }

    const columns = item('div', '');
    columns.className = 'guest-neighbors';
    columns.append(neighbors('Successors', block.exits), neighbors('Predecessors', incoming[id]));
    current.append(columns);
    current.scrollTop = 0;
    list.querySelector('[aria-current="true"]')?.setAttribute('aria-current', 'false');
    const match = list.querySelector('[data-id="' + id + '"]');

    if (match) {
      match.setAttribute('aria-current', 'true');
      list.scrollTop = match.offsetTop - (list.clientHeight - match.offsetHeight) / 2;
    }
  }

  function choose(id) {
    if (id !== selected) {
      history.push(selected);
    }

    display(id);
  }

  panel.addEventListener('click', event => {
    const button = event.target.closest('button[data-id]');

    if (button) {
      choose(Number(button.dataset.id));
    }
  });
  group.addEventListener('change', renderList);
  search.addEventListener('input', renderList);
  back.addEventListener('click', () => display(history.pop()));
  find('entry').addEventListener('click', () => {
    group.value = 'all';
    search.value = '';
    renderList();
    choose(0);
  });

  find('save').addEventListener('click', () => {
    const dot = find('dot').content.textContent;
    const blob = new Blob([dot], { type: 'text/plain;charset=utf-8' });
    const link = document.createElement('a');
    link.download = 'guest.dot';
    link.href = URL.createObjectURL(blob);
    link.click();

    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  });

  if (!blocks.length) {
    current.textContent = 'The entry is already at the exclusive stop.';
    panel.querySelector('.guest-browser').hidden = false;

    return;
  }

  function initialize() {
    if (!panel.open) {
      return;
    }

    const guard = numbers.find(id => Object.hasOwn(guards, blocks[id].last_pc));

    if (guard !== undefined) {
      group.value = 'guard';
      selected = guard;
    }

    panel.querySelector('.guest-tools').hidden = false;
    panel.querySelector('.guest-browser').hidden = false;
    renderList();
    display(selected);
    panel.removeEventListener('toggle', initialize);
  }

  panel.addEventListener('toggle', initialize);
  initialize();
})();
