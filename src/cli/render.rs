//! Write a view to a terminal or a standalone document. All data from the
//! fixture and the guest is text, including control characters in guest output.

use super::view::{Section, View};
use std::io::{self, Write};

fn clean(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_control() && c != '\n' {
                '�'
            } else {
                c
            }
        })
        .collect()
}

fn wrap(s: &str, width: usize) -> Vec<String> {
    let mut lines = Vec::new();
    for mut line in s.split('\n') {
        while let Some((at, _)) = line.char_indices().nth(width) {
            let last = line[..at].rfind(' ').filter(|&n| n > at / 2);
            let cut = last.unwrap_or(at);
            lines.push(line[..cut].to_owned());
            line = &line[cut + usize::from(last.is_some())..];
        }
        lines.push(line.to_owned());
    }
    lines
}

fn table(out: &mut impl Write, section: &Section, width: usize, color: bool) -> io::Result<()> {
    let mut widths: Vec<_> = section.columns.iter().map(|name| name.len()).collect();
    for row in &section.rows {
        for (size, cell) in widths.iter_mut().zip(row) {
            for line in cell.lines() {
                *size = (*size).max(line.chars().count().min(width));
            }
        }
    }
    let available = width.saturating_sub(2 * widths.len());
    while widths.iter().sum::<usize>() > available {
        let Some(widest) = widths.iter_mut().max() else {
            break;
        };
        if *widest <= 8 {
            break;
        }
        *widest -= 1;
    }
    let last = widths.len() - 1;
    if last > 0 {
        if color {
            write!(out, "\x1b[2m")?;
        }
        for (i, label) in section.columns.iter().enumerate() {
            let w = if i == last { 0 } else { widths[i] };
            write!(out, "  {label:w$}")?;
        }
        writeln!(out, "{}", if color { "\x1b[0m" } else { "" })?;
    }
    for row in &section.rows {
        let cells: Vec<_> = row
            .iter()
            .zip(&widths)
            .map(|(s, &width)| wrap(if s.is_empty() { "—" } else { s }, width))
            .collect();
        let height = cells.iter().map(Vec::len).max().unwrap_or(0);
        for line in 0..height {
            for (i, cell) in cells.iter().enumerate() {
                let w = if i == last { 0 } else { widths[i] };
                let text = cell.get(line).map_or("", String::as_str);
                write!(out, "  {:w$}", clean(text))?;
            }
            writeln!(out)?;
        }
    }
    Ok(())
}

pub(super) fn text(out: &mut impl Write, view: &View, color: bool) -> io::Result<()> {
    let width = std::env::var("COLUMNS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(96)
        .clamp(56, 160);
    let (bold, accent, end) = if color {
        ("\x1b[1m", "\x1b[1;36m", "\x1b[0m")
    } else {
        ("", "", "")
    };
    writeln!(
        out,
        "{accent}{}{end}  /  {bold}{}{end}",
        view.kind,
        clean(&view.title)
    )?;
    let stats: Vec<_> = view
        .stats
        .iter()
        .map(|(key, value)| format!("{key} {}", clean(value)))
        .collect();
    let mut used = 0;
    for stat in stats {
        if used > 0 && used + 3 + stat.len() > width {
            writeln!(out)?;
            used = 0;
        }
        if used > 0 {
            write!(out, "   ")?;
            used += 3;
        }
        write!(out, "{stat}")?;
        used += stat.len();
    }
    if used > 0 {
        writeln!(out)?;
    }
    if !view.note.is_empty() {
        for line in wrap(&clean(&view.note), width) {
            writeln!(out, "{line}")?;
        }
    }
    for section in &view.sections {
        writeln!(out, "\n{accent}{}{end}", clean(&section.title))?;
        table(out, section, width, color)?;
    }
    Ok(())
}

fn escape(s: &str) -> String {
    clean(s)
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&#39;")
}

pub(super) fn html(out: &mut impl Write, v: &View) -> io::Result<()> {
    let title = escape(&v.title);
    let kind = v.kind;
    write!(
        out,
        r##"<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>{kind} · {title} · devirt</title>
<style>{}</style></head>
<body><main><header><div class="brand"><svg width="26" height="26" viewBox="0 0 26 26" aria-hidden="true"><rect width="26" height="26" rx="6" fill="currentColor"/><path d="M6 7h8l6 6-6 6H6M7 13h7" fill="none" stroke="white" stroke-width="2.2"/></svg>devirt <small>Analysis report</small></div>
<span>{kind}</span></header><h1>{title}</h1>"##,
        include_str!("report.css")
    )?;
    if !v.note.is_empty() {
        write!(out, "<p>{}</p>", escape(&v.note))?;
    }
    if !v.stats.is_empty() {
        write!(out, "<dl>")?;
        for (key, value) in &v.stats {
            write!(out, "<div><dt>{key}</dt><dd>{}</dd></div>", escape(value))?;
        }
        write!(out, "</dl>")?;
    }
    if !v.sections.is_empty() {
        write!(
            out,
            r#"<div class="bar" hidden><label for="filter">Find</label><input id="filter" type="search" placeholder="Filter sections and rows" autocomplete="off"><output aria-live="polite"></output><button type="button" id="toggle">Collapse all</button></div>"#
        )?;
    }
    for section in &v.sections {
        write!(
            out,
            "<details open><summary>{}<span>{}</span></summary><div class=\"scroll\"><table><thead><tr>",
            escape(&section.title),
            section.rows.len()
        )?;
        for name in &section.columns {
            write!(out, "<th scope=\"col\">{name}</th>")?;
        }
        write!(out, "</tr></thead><tbody>")?;
        for row in &section.rows {
            write!(out, "<tr>")?;
            for cell in row {
                write!(
                    out,
                    "<td>{}</td>",
                    if cell.is_empty() {
                        "—".into()
                    } else {
                        escape(cell)
                    }
                )?;
            }
            write!(out, "</tr>")?;
        }
        write!(out, "</tbody></table></div></details>")?;
    }
    writeln!(
        out,
        "<footer>devirt {} · Local report</footer></main><script>{}</script></body></html>",
        env!("CARGO_PKG_VERSION"),
        include_str!("report.js")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guest_text_stays_text_in_both_formats() {
        let untrusted = "<b>& \"'\x1b[31m".to_owned();
        let view = View {
            title: untrusted.clone(),
            sections: vec![Section {
                title: untrusted.clone(),
                columns: vec!["Text"],
                rows: vec![vec![untrusted]],
            }],
            ..View::default()
        };
        let mut page = Vec::new();
        html(&mut page, &view).unwrap();
        let html = String::from_utf8(page).unwrap();
        assert_eq!(html.matches("&lt;b&gt;&amp; &quot;&#39;").count(), 4);
        assert!(!html.contains("<b>"));
        let mut terminal = Vec::new();
        text(&mut terminal, &view, false).unwrap();
        assert!(!terminal.contains(&0x1b));
    }
}
