// The report is complete without JavaScript. Enhance it in place.
const bar = document.querySelector('.bar');
if (bar) {
  const filter = bar.querySelector('input');
  const output = bar.querySelector('output');
  const toggle = bar.querySelector('button');
  const sections = Array.from(document.querySelectorAll('.records'), element => ({
    element,
    title: element.querySelector('summary').firstChild.textContent.toLowerCase(),
    count: element.querySelector('summary span'),
    rows: Array.from(element.querySelectorAll('tbody tr')),
    open: element.open
  }));
  function button() {
    toggle.textContent = sections.some(s => !s.element.hidden && s.element.open)
      ? 'Collapse all' : 'Expand all';
  }
  let searching = false;
  function refresh() {
    const query = filter.value.trim().toLowerCase();
    let total = 0;
    for (const section of sections) {
      const match = section.title.includes(query);
      let shown = 0;
      for (const row of section.rows) {
        row.hidden = !match && !row.textContent.toLowerCase().includes(query);
        if (!row.hidden) shown++;
      }
      if (!searching) section.open = section.element.open;
      section.element.open = query ? true : section.open;
      section.element.hidden = shown === 0;
      section.count.textContent = shown;
      total += shown;
    }
    searching = Boolean(query);
    output.textContent = total ? total + (total === 1 ? ' row' : ' rows') : 'No matches';
    toggle.disabled = !total;
    button();
  }
  toggle.addEventListener('click', () => {
    const expand = !sections.some(s => !s.element.hidden && s.element.open);
    for (const section of sections) {
      if (!section.element.hidden) {
        section.element.open = expand;
      }
    }

    button();
  });

  for (const section of sections) {
    section.element.addEventListener('toggle', button);
  }

  filter.addEventListener('input', refresh);
  bar.hidden = false;
  refresh();
}
