// Layers follow program order. Only forward edges determine a layer.
// Loop continuations run up the left side, bypasses down the right.
function createFlowDiagram(panel, nodes, openLine) {
  const viewport = panel.querySelector('#diagram');
  const canvas = panel.querySelector('#diagram-canvas');
  const stage = document.createElement('div');
  stage.className = 'flow-stage';
  canvas.append(stage);

  const names = {
    assign: 'Block',
    require: 'Guard',
    branch: 'If',
    loop: 'Loop',
    return: 'Exit'
  };

  function element(tag, attributes = {}) {
    const item = document.createElementNS('http://www.w3.org/2000/svg', tag);

    for (const [attribute, value] of Object.entries(attributes)) {
      item.setAttribute(attribute, value);
    }

    return item;
  }

  const links = element('svg', { 'aria-hidden': 'true' });
  stage.append(links);

  function makeBlock(node) {
    const box = document.createElement(node.line ? 'button' : 'div');
    box.className = 'flow-node';
    box.dataset.kind = node.kind;
    box.dataset.node = node.id;

    if (node.line) {
      const header = document.createElement('span');
      const reference = document.createElement('i');
      reference.textContent = 'L' + node.line;
      header.append(names[node.kind], reference);
      box.append(header);
      box.type = 'button';
      box.title = 'Show line ' + node.line;
      box.addEventListener('click', () => openLine(node));
    }

    const text = document.createElement('code');
    const lines = node.label.split('\n');

    if (lines.length > 6 && node.line) {
      text.textContent = lines.slice(0, 5).join('\n') + '\n… ' + (lines.length - 5) + ' more lines';
    } else {
      text.textContent = node.label;
    }

    box.append(text);
    stage.append(box);

    return { node, box, rank: 0 };
  }

  const blocks = nodes.map(makeBlock);
  const rows = [];

  for (const block of blocks) {
    // Keep the post-loop calculation below the body of a multi-block
    // loop. Otherwise unrelated branches interleave on the same row.
    if (block.afterLoop) {
      block.rank = Math.max(block.rank, rows.length);
    }

    const { rank, node } = block;
    rows[rank] ??= [];
    rows[rank].push(block);

    for (const edge of node.edges) {
      if (edge.target > node.id) {
        const child = blocks[edge.target];
        child.rank = Math.max(child.rank, rank + 1);

        if (node.kind === 'loop' && !edge.outcome && edge.target > node.id + 2) {
          child.afterLoop = true;
        }
      }
    }
  }

  // Reuse a side lane once the previous edge in it has ended.
  const forward = [];
  const backward = [];
  const outgoing = rows.map(() => []);
  const incoming = rows.map(() => new Map());

  function lane(lanes, first, last) {
    let index = lanes.findIndex(end => end < first);

    if (index < 0) {
      index = lanes.length;
    }

    lanes[index] = last;

    return index;
  }

  function makeEdge(from, edge) {
    const to = blocks[edge.target];
    const back = to.rank <= from.rank;
    const skip = to.rank > from.rank + 1;
    const group = element('g');
    const path = element('path');
    const arrow = element('polygon');
    const text = element('text');
    group.append(path, arrow, text);
    links.append(group);
    const link = { from, to, edge, back, skip, group, path, arrow, text };

    if (back) {
      link.lane = lane(backward, to.rank, from.rank);
    } else if (skip) {
      link.lane = lane(forward, from.rank, to.rank);
    }

    if (skip || back) {
      outgoing[from.rank].push(link);

      // Edges converging on a common port may share the last segment.
      const ports = incoming[to.rank];
      const key = to.node.id + ':' + back;

      if (!ports.has(key)) {
        ports.set(key, ports.size);
      }

      link.arrival = ports.get(key);
    }

    return link;
  }

  const edges = blocks.flatMap(block => block.node.edges.map(edge => makeEdge(block, edge)));
  const gap = 66;
  const track = 22;
  const laneWidth = 39;
  const border = 36;

  // Route the longer crossings farther from their sources. Give each
  // label its own horizontal track, including on rows with short blocks.
  for (const links of outgoing) {
    const left = links.filter(link => link.back);
    const right = links.filter(link => !link.back).reverse();

    left.concat(right).forEach((link, index) => {
      link.departure = index;
    });
  }

  let width;
  let height;
  let zoom = 1;
  let autoFit = true;
  let overview = false;

  function positionBlocks() {
    let widest = 0;

    for (const row of rows) {
      row.width = (row.length - 1) * 44;
      row.height = 0;

      for (const block of row) {
        block.width = block.box.offsetWidth;
        block.height = block.box.offsetHeight;
        row.width += block.width;
        row.height = Math.max(row.height, block.height);
      }

      widest = Math.max(widest, row.width);
    }

    const left = border + backward.length * laneWidth;
    width = left + widest + forward.length * laneWidth + border;
    height = border;

    for (const [rank, row] of rows.entries()) {
      height += Math.max(0, incoming[rank].size - 1) * track;
      row.top = height;
      row.bottom = height + row.height;
      let x = left + (widest - row.width) / 2;

      for (const block of row) {
        block.center = x + block.width / 2;
        block.top = height + (row.height - block.height) / 2;
        block.bottom = block.top + block.height;
        block.box.style.left = x + 'px';
        block.box.style.top = block.top + 'px';
        x += block.width + 44;
      }

      const extra = Math.max(0, outgoing[rank].length - 1) * track;
      row.middle = row.bottom + extra + gap / 2;
      height = row.bottom + extra + gap;
    }

    height += border - gap;
    stage.style.width = width + 'px';
    stage.style.height = height + 'px';
    links.setAttribute('width', width);
    links.setAttribute('height', height);
  }

  function port(link) {
    const { from, to } = link;

    if (from.node.edges.length === 1) {
      return from.center;
    }

    const [first, second] = from.node.edges;
    const other = link.edge === first ? second : first;
    const position = target => {
      const block = blocks[target];

      if (block.rank <= from.rank) {
        return -1;
      }

      if (block.rank > from.rank + 1) {
        return width + 1;
      }

      return block.center;
    };
    const difference = position(to.node.id) - position(other.target);
    const left = difference < 0 || (difference === 0 && link.edge === first);
    const direction = left ? -1 : 1;

    return from.center + direction * from.width * .23;
  }

  function drawEdge(link) {
    const { path, arrow, text, from, to, back, skip } = link;
    const start = from.bottom;
    const end = to.top;
    const middle = rows[from.rank].middle;
    const x = port(link);
    let y = to.center;
    let captionX;
    let captionY;

    if (skip || back) {
      const distance = border + link.lane * laneWidth;
      const outside = back ? distance : width - distance;
      const direction = back ? -1 : 1;
      y += direction * to.width * .28;
      const out = rows[from.rank].bottom + 20 + link.departure * track;
      const into = rows[to.rank].top - 20 - link.arrival * track;
      const across = direction * 10;
      const down = back ? -10 : 10;
      const commands = [
        `M ${x} ${start} V ${out - 10}`,
        `Q ${x} ${out} ${x + across} ${out}`,
        `H ${outside - across} Q ${outside} ${out} ${outside} ${out + down}`,
        `V ${into - down} Q ${outside} ${into} ${outside - across} ${into}`,
        `H ${y + across} Q ${y} ${into} ${y} ${into + 10}`,
        `V ${end - 6}`
      ];
      path.setAttribute('d', commands.join(' '));
      captionX = (outside + x) / 2;
      captionY = out + 4;
    } else {
      const across = Math.sign(y - x);

      if (rows[from.rank].length > 1) {
        y -= across * to.width * .16;
      }

      path.setAttribute('d', `M ${x} ${start} C ${x} ${middle}, ${y} ${middle}, ${y} ${end - 6}`);
      captionX = (x + y) / 2;
      captionY = middle + 2;
    }

    arrow.setAttribute('points', `${y - 4},${end - 8} ${y},${end} ${y + 4},${end - 8}`);
    text.setAttribute('x', captionX);
    text.setAttribute('y', captionY);
  }

  function applyZoom(requested) {
    zoom = Math.max(.25, Math.min(2, requested));
    stage.style.transform = 'scale(' + zoom + ')';
    canvas.style.width = Math.ceil(width * zoom) + 'px';
    canvas.style.height = Math.ceil(height * zoom) + 'px';
  }

  function fit() {
    autoFit = true;
    const minimum = overview ? .25 : .85;
    applyZoom(Math.max(minimum, Math.min(1, viewport.clientWidth / width)));
    viewport.scrollLeft = blocks[0].center * zoom - viewport.clientWidth / 2;
  }

  function changeZoom(factor) {
    const centerX = (viewport.scrollLeft + viewport.clientWidth / 2) / zoom;
    const centerY = (viewport.scrollTop + viewport.clientHeight / 2) / zoom;
    autoFit = false;
    applyZoom(zoom * factor);
    viewport.scrollLeft = centerX * zoom - viewport.clientWidth / 2;
    viewport.scrollTop = centerY * zoom - viewport.clientHeight / 2;
  }

  function draw() {
    positionBlocks();
    edges.forEach(drawEdge);

    if (autoFit) {
      fit();
    } else {
      applyZoom(zoom);
    }
  }

  function edgeLabel(link, count) {
    const { back, from, edge } = link;
    let label = '';

    if (edge.outcome !== null) {
      if (from.node.kind === 'loop') {
        label = edge.outcome ? 'next' : 'done';
      } else {
        label = edge.outcome ? 'yes' : 'no';
      }
    } else if (back) {
      label = 'repeat';
    }

    if (label && count !== undefined) {
      label += ' · ' + count.toLocaleString();
    }

    return label;
  }

  function highlight(visits, counts) {
    for (const { node, box } of blocks) {
      const count = visits?.[node.id];
      box.classList.toggle('visited', count > 0);
      box.classList.toggle('idle', count === 0);
    }

    for (const link of edges) {
      const { from, edge, back, group, text } = link;
      const node = from.node;
      const count = edge.outcome === null
        ? visits?.[node.id]
        : counts?.[node.decision][Number(edge.outcome)];
      const kind = back ? 'back' : String(edge.outcome);
      group.setAttribute('class', 'flow-edge ' + kind);
      group.classList.toggle('idle', count === 0);
      text.textContent = edgeLabel(link, count);
    }
  }

  panel.querySelector('#zoom-fit').addEventListener('click', () => {
    overview = true;
    fit();
  });
  panel.querySelector('#zoom-in').addEventListener('click', () => changeZoom(1.25));
  panel.querySelector('#zoom-out').addEventListener('click', () => changeZoom(.8));
  window.addEventListener('resize', () => {
    if (!viewport.hidden && autoFit) {
      fit();
    }
  });

  function locate(step) {
    stage.querySelector('.active-step')?.classList.remove('active-step');

    if (!step || viewport.hidden) {
      return;
    }

    const block = blocks[step.node];
    block.box.classList.add('active-step');
    viewport.scrollTop = zoom * (block.top + block.height / 2) - viewport.clientHeight / 2;
    viewport.scrollLeft = zoom * block.center - viewport.clientWidth / 2;
  }

  return { draw, highlight, locate };
}
