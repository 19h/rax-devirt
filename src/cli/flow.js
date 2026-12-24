// The diagram and the code share the same node ids. Counts come from the
// checked execution of the structured program, never from browser estimates.
(() => {
  const panel = document.querySelector('#control-flow');
  const find = id => panel.querySelector('#' + id);
  const { nodes, counts, traces } = JSON.parse(find('flow-data').content.textContent);
  const code = find('listing');
  const lines = [...code.querySelectorAll('.code-line')];
  const diagram = find('diagram');
  const select = find('flow-run');
  const save = find('flow-save');
  const caption = find('flow-caption');
  const showCode = find('show-code');
  const showGraph = find('show-graph');
  const stepper = panel.querySelector('.flow-steps');
  const position = find('step-position');
  const previous = find('step-back');
  const next = find('step-next');
  let chart;

  function showStep() {
    const trace = traces[select.value];
    const index = Number(position.value);
    const step = trace?.steps[index - 1];
    code.querySelector('.active-step')?.classList.remove('active-step');
    chart?.locate(step);
    stepper.hidden = !trace?.steps.length;

    if (stepper.hidden) {
      return;
    }

    const length = trace.steps.length;
    const clipped = length < trace.total;
    position.max = length;
    previous.disabled = index === 0;
    next.disabled = index === length;
    find('step-count').textContent = index + ' / ' + length;
    const detail = find('step-detail');

    if (!step) {
      detail.textContent = clipped
        ? 'Showing the first ' + length + ' of ' + trace.total + ' steps.'
        : 'Step through this run or drag the slider.';

      return;
    }

    detail.textContent = 'L' + step.line + '   →   ' + step.detail;

    if (clipped && index === length) {
      detail.textContent += '  ·  Trace continues beyond the displayed steps.';
    }

    if (!code.hidden) {
      const line = lines[step.line - 1];
      line.classList.add('active-step');
      code.scrollTop = line.offsetTop - (code.clientHeight - line.offsetHeight) / 2;
    }
  }

  function jumpTo(value) {
    position.value = value;
    showStep();
  }

  function visitCounts(run) {
    if (!run) {
      return undefined;
    }

    // Only loop headers can receive backward edges. Their decision counters
    // already contain the complete visit count, including the final test.
    const visits = new Array(nodes.length).fill(0);
    visits[0] = 1;

    for (const node of nodes) {
      const pair = run[node.decision];

      if (pair) {
        visits[node.id] = pair[0] + pair[1];
      }

      for (const edge of node.edges) {
        if (edge.target > node.id) {
          const count = pair ? pair[Number(edge.outcome)] : visits[node.id];
          visits[edge.target] += count;
        }
      }
    }

    return visits;
  }

  function describe(node, run, visits) {
    const pair = run[node.decision];

    if (!visits[node.id]) {
      return 'skipped';
    }

    if (node.kind === 'loop') {
      const iterations = pair[1];

      return iterations.toLocaleString() + (iterations === 1 ? ' iteration' : ' iterations');
    }

    if (pair) {
      const [no, yes] = pair;
      const positive = node.kind === 'require' ? 'pass' : 'yes';
      const negative = node.kind === 'require' ? 'reject' : 'no';

      if (!yes || !no) {
        return yes ? positive : negative;
      }

      return yes.toLocaleString() + ' yes · ' + no.toLocaleString() + ' no';
    }

    return visits[node.id].toLocaleString() + '×';
  }

  function highlight() {
    const run = counts[select.value];
    const visits = visitCounts(run);

    for (const node of nodes) {
      if (!node.line) {
        continue;
      }

      const first = lines[node.line - 1];
      const length = node.lines;

      for (let offset = 0; offset < length; ++offset) {
        const line = lines[node.line - 1 + offset];
        line.classList.toggle('visited', visits?.[node.id] > 0);
        line.classList.remove('located');
      }

      if (run) {
        first.dataset.count = describe(node, run, visits);
      } else {
        delete first.dataset.count;
      }
    }

    chart?.highlight(visits, run);
    const notes = [];

    if (code.hidden) {
      notes.push('Select a block to see its code.');
    } else {
      if (nodes.some(node => node.kind === 'loop' && node.label.includes(' in '))) {
        notes.push('Loops stop before the upper bound.');
      }

      if (nodes.some(node => node.kind === 'require')) {
        notes.push('Failed requirements reject the input.');
      }
    }

    if (run) {
      notes.push('Counts follow the checked run through the recovered code.');
    } else if (!notes.length) {
      notes.push('Choose a checked run to follow its path.');
    }

    caption.textContent = notes.join(' ');
  }

  function switchView(graph) {
    diagram.hidden = !graph;
    code.hidden = graph;
    showGraph.setAttribute('aria-pressed', String(graph));
    showCode.setAttribute('aria-pressed', String(!graph));
    find('diagram-scale').hidden = !graph;
    save.querySelector('span').textContent = graph ? 'Save DOT' : 'Save code';

    if (graph) {
      chart ??= createFlowDiagram(panel, nodes, openLine);
      chart.draw();
    }

    highlight();
    showStep();
  }

  function openLine(node) {
    position.value = 0;
    switchView(false);
    const first = node.line - 1;
    const length = node.lines;

    for (const line of lines.slice(first, first + length)) {
      line.classList.add('located');
    }

    code.focus({ preventScroll: true });
    lines[first].scrollIntoView({ block: 'center', inline: 'nearest' });
  }

  function download() {
    const graph = !diagram.hidden;
    const text = graph ? find('flow-dot').content.textContent : code.querySelector('code').textContent;
    const link = document.createElement('a');
    const blob = new Blob([text], { type: 'text/plain;charset=utf-8' });
    link.download = graph ? 'control-flow.dot' : 'pseudocode.txt';
    link.href = URL.createObjectURL(blob);
    link.click();

    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  showCode.addEventListener('click', () => switchView(false));
  showGraph.addEventListener('click', () => switchView(true));
  save.addEventListener('click', download);
  position.addEventListener('input', showStep);
  previous.addEventListener('click', () => jumpTo(Number(position.value) - 1));
  next.addEventListener('click', () => jumpTo(Number(position.value) + 1));
  select.addEventListener('change', () => {
    highlight();
    jumpTo(0);
  });
  panel.querySelector('.flow-tools').hidden = false;
  highlight();
  showStep();
})();
