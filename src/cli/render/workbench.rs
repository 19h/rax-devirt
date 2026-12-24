//! Source previews and an optional offline evaluator. Keep large packed
//! constants inert until a download or a worker needs the complete module.

use super::escape;
use crate::cli::view::Seed;
use std::io::{self, Write};

pub(super) fn render(
    out: &mut impl Write,
    seed: &Seed,
    sources: &[(String, String)],
) -> io::Result<()> {
    writeln!(
        out,
        r#"<section id="workbench" aria-labelledby="try-title" hidden
    data-inputs="{}" data-outputs="{}">
  <div class="bench-heading">
    <h2 id="try-title">Try inputs</h2>
    <span id="bench-state" role="status">Checking the seed…</span>
  </div>
  <p>Enter decimal or 0x-prefixed values. Select an output to follow its calculation.
    Predictions run locally.</p>
  <form id="evaluator">
    <div class="bench-grid">
      <section>
        <div class="bench-heading">
          <h3>Inputs</h3>"#,
        escape(&seed.inputs),
        escape(&seed.outputs)
    )?;

    if !seed.presets.is_empty() {
        writeln!(
            out,
            r#"          <select id="presets" aria-label="Load a checked run">
            <option value="seed">Checked seed</option>
            <option value="custom" hidden>Manual inputs</option>"#
        )?;

        for (index, run) in seed.presets.iter().enumerate() {
            writeln!(
                out,
                r#"            <option value="{index}" data-inputs="{}" data-outputs="{}">{}</option>"#,
                escape(&run.inputs),
                escape(&run.outputs),
                escape(&run.label)
            )?;
        }

        writeln!(out, "          </select>")?;
    }

    writeln!(
        out,
        r#"          <button type="button" id="reset-inputs">Reset</button>
        </div>
        <input type="search" id="input-search" placeholder="Find an input" aria-label="Find an input" hidden>
        <div class="bench-list" id="input-words"></div>
      </section>
      <section>
        <div class="bench-heading">
          <h3>Outputs</h3>
          <div class="output-tools">
            <button type="button" id="changed" aria-pressed="false" hidden>Changed only</button>
            <button type="button" id="base" aria-pressed="false">Hex</button>
          </div>
        </div>
        <div class="bench-list" id="result-words" tabindex="0" aria-label="Computed words"></div>
      </section>
    </div>
    <div class="bench-actions">
      <button type="submit" id="evaluate" disabled>Evaluate</button>
      <button type="button" id="cancel" hidden>Cancel</button>
      <span id="bench-message" aria-live="polite"></span>
    </div>
  </form>
  {}
</section>
<section class="library" aria-label="Recovered source">
  <div class="library-tools">
    <h2>Standalone modules</h2>
    <div id="downloads"></div>
  </div>"#,
        include_str!("../inspector.html")
    )?;

    for (name, source) in sources {
        module(out, name, source)?;
    }

    writeln!(out, "</section>\n<h2>Checked runs and computation</h2>")
}

fn module(out: &mut impl Write, name: &str, source: &str) -> io::Result<()> {
    let split = source.find("\n// Packed data\n").unwrap_or(source.len());
    let (preview, payload) = source.split_at(split);
    let lines = source.lines().count();
    let name = escape(name);

    writeln!(
        out,
        r#"<details class="source" data-file="{name}">
  <summary>{name}<span>{lines} lines</span></summary>
  <pre tabindex="0"><code>{}</code></pre>
  <template>{}</template>"#,
        escape(preview),
        escape(payload)
    )?;

    if !payload.is_empty() {
        let bytes = payload.len();
        writeln!(
            out,
            r#"<p>Download includes {bytes} additional bytes of encoded data and module setup.</p>"#
        )?;
    }

    writeln!(out, "</details>")
}
