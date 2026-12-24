//! Syntax highlighting shared by terminal output and the offline viewer.

use super::{clean, escape};
use crate::cli::view::Seed;
use serde_json::Value;
use std::io::{self, Write};

#[derive(Clone, Copy)]
enum Token {
    Loop,
    Branch,
    Return,
    Require,
    Number,
    Other,
}

impl Token {
    fn classify(word: &str) -> Self {
        match word {
            "for" | "while" | "in" => Self::Loop,
            "if" | "else" => Self::Branch,
            "return" => Self::Return,
            "require" => Self::Require,
            _ if word.starts_with(|c: char| c.is_ascii_digit()) => Self::Number,
            _ => Self::Other,
        }
    }

    fn ansi(self) -> &'static str {
        match self {
            Self::Loop => "\x1b[1;35m",
            Self::Branch => "\x1b[1;36m",
            Self::Return => "\x1b[1;32m",
            Self::Require => "\x1b[1;33m",
            Self::Number => "\x1b[33m",
            Self::Other => "",
        }
    }

    fn class(self) -> Option<&'static str> {
        match self {
            Self::Loop => Some("loop"),
            Self::Branch => Some("branch"),
            Self::Return => Some("return"),
            Self::Require => Some("require"),
            Self::Number => Some("number"),
            Self::Other => None,
        }
    }
}

fn tokens(mut line: &str) -> impl Iterator<Item = (Token, &str)> {
    let is_word = |letter: char| letter.is_ascii_alphanumeric() || letter == '_';

    std::iter::from_fn(move || {
        let first = line.chars().next()?;
        let word = is_word(first);
        let boundary = line
            .find(|character| is_word(character) != word)
            .unwrap_or(line.len());
        let (part, rest) = line.split_at(boundary);
        line = rest;

        Some((Token::classify(part), part))
    })
}

pub(super) fn text(out: &mut impl Write, code: &str, color: bool) -> io::Result<()> {
    writeln!(out)?;

    for line in clean(code).lines() {
        if line.is_empty() {
            writeln!(out)?;
            continue;
        }

        write!(out, "  ")?;

        if color {
            for (token, part) in tokens(line) {
                let start = token.ansi();
                let end = if start.is_empty() { "" } else { "\x1b[0m" };

                write!(out, "{start}{part}{end}")?;
            }
        } else {
            write!(out, "{line}")?;
        }

        writeln!(out)?;
    }

    writeln!(out)
}

pub(super) fn html(out: &mut impl Write, flow: &Value, seed: &Seed) -> io::Result<()> {
    let code = flow["code"].as_str().unwrap_or_default();
    let data = serde_json::json!({
        "nodes": flow["graph"]["nodes"],
        "counts": flow["counts"],
        "traces": flow["traces"],
    });

    writeln!(
        out,
        r#"<section id="control-flow" aria-label="Recovered control flow">
  <div class="flow-tools" hidden>
    <div class="flow-switch" role="group" aria-label="Control flow view">
      <button id="show-code" type="button" aria-controls="listing" aria-pressed="true">
        <svg viewBox="0 0 20 20" aria-hidden="true">
          <path d="m6 5-5 5 5 5m8-10 5 5-5 5M12 2 8 18"/>
        </svg>
        Pseudocode
      </button>
      <button id="show-graph" type="button" aria-controls="diagram" aria-pressed="false">
        <svg viewBox="0 0 20 20" aria-hidden="true">
          <path d="M7 2h6v5H7zM1 13h6v5H1zm12 0h6v5h-6zM10 7v3m-6 3v-3h12v3"/>
        </svg>
        Graph
      </button>
    </div>
    <label class="flow-picker">Trace
      <select id="flow-run">
        <option value="">All paths</option>
        <option value="0">Checked seed</option>"#
    )?;

    for (number, preset) in seed.presets.iter().enumerate() {
        let index = number + 1;
        let label = escape(&preset.label);

        writeln!(out, r#"        <option value="{index}">{label}</option>"#)?;
    }

    write!(
        out,
        r#"      </select>
    </label>
    <button id="flow-save" type="button">
      <svg viewBox="0 0 20 20" aria-hidden="true">
        <path d="M10 2v10m-4-4 4 4 4-4M3 13v4h14v-4"/>
      </svg>
      <span>Save code</span>
    </button>
  </div>
  <div class="flow-steps" hidden>
    <div class="step-controls">
      <button id="step-back" type="button" aria-label="Previous step">‹</button>
      <button id="step-next" type="button" aria-label="Next step">›</button>
      <input id="step-position" type="range" min="0" value="0" aria-label="Executed step">
      <span id="step-count"></span>
    </div>
    <code id="step-detail" role="status"></code>
  </div>
  <div id="listing" class="flow-pane" tabindex="0" role="region" aria-label="Pseudocode">
    <pre><code>"#
    )?;

    for (index, line) in code.lines().enumerate() {
        let number = index + 1;
        write!(out, r#"<span class="code-line" data-line="{number}">"#)?;

        for (token, part) in tokens(line) {
            let text = escape(part);

            match token.class() {
                Some(class) => write!(out, r#"<b class="{class}">{text}</b>"#)?,
                None => write!(out, "{text}")?,
            }
        }

        writeln!(out, "</span>")?;
    }

    writeln!(
        out,
        r#"</code></pre>
  </div>
  <div id="diagram" class="flow-pane" tabindex="0" role="region" aria-label="Control-flow graph" hidden>
    <div id="diagram-canvas"></div>
  </div>
  <div class="flow-info">
    <span id="flow-caption" role="status">Reconstructed control flow</span>
    <div id="diagram-scale" role="group" aria-label="Graph zoom" hidden>
      <button type="button" id="zoom-out" aria-label="Zoom out">−</button>
      <button type="button" id="zoom-fit">Fit width</button>
      <button type="button" id="zoom-in" aria-label="Zoom in">+</button>
    </div>
  </div>
  <template id="flow-data">{}</template>
  <template id="flow-dot">{}</template>
</section>"#,
        escape(&data.to_string()),
        escape(flow["dot"].as_str().unwrap_or_default())
    )
}
