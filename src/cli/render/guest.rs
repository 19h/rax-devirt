//! The observed graph can contain thousands of basic blocks. Serve just
//! the selected neighborhood in the browser, with all addresses intact.

use super::escape;
use devirt::micro::Family;
use serde_json::Value;
use std::io::{self, Write};

pub(super) fn html(out: &mut impl Write, flow: &Value, structured: bool) -> io::Result<()> {
    let guest = if structured { &flow["guest"] } else { flow };
    let graph = &guest["graph"];
    let mut blocks = graph["blocks"].clone();
    let rows = blocks
        .as_array_mut()
        .ok_or_else(|| io::Error::other("missing observed basic blocks"))?;

    for row in rows.iter_mut() {
        for key in ["first_pc", "last_pc"] {
            let address = row[key].as_u64().expect("guest address");
            row[key] = Value::String(format!("{address:#x}"));
        }
    }

    let total = rows.len();
    let stop = graph["stop"].as_u64().expect("guest stop");
    let payload = serde_json::json!({
        "blocks": blocks,
        "guards": flow["guard_sites"],
        "stop": format!("{stop:#x}"),
    });
    let expanded = if structured { "" } else { " open" };
    let dot = escape(guest["dot"].as_str().unwrap_or_default());
    let processor = if graph["architecture"].is_null() {
        Family::X86.name()
    } else {
        Family::Aarch64.name()
    };

    writeln!(
        out,
        r#"<details id="guest-flow"{expanded}>
  <summary>Guest blocks<span>{total} · Seed only</span></summary>
  <div class="guest-content">
    <p>These {processor} edges ran on the checked seed. Select an address to follow it.
      Other inputs can take different edges.</p>
    <div class="guest-tools" hidden>
      <button type="button" id="guest-back" disabled>‹ Back</button>
      <button type="button" id="guest-entry">Entry</button>
      <button type="button" id="guest-save">Save guest DOT</button>
    </div>
    <div class="guest-browser" hidden>
      <div class="guest-search">
        <select id="guest-group" aria-label="Filter guest blocks">
          <option value="all">All blocks</option>
          <option value="fork">Multiple exits</option>
          <option value="guard">Control guard sites</option>
          <option value="call">Calls</option>
          <option value="return">Returns</option>
        </select>
        <input type="search" id="guest-find" autocomplete="off"
            placeholder="Address or block" aria-label="Find a guest address or block">
        <div id="guest-list" role="group" aria-label="Matching guest blocks"></div>
      </div>
      <div id="guest-current" aria-live="polite"></div>
    </div>
    <noscript>Enable JavaScript to explore guest blocks offline.</noscript>
  </div>
  <template id="guest-data">{}</template>
  <template id="guest-dot">{dot}</template>
</details>"#,
        escape(&payload.to_string())
    )
}
