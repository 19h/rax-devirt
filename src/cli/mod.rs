//! Command line boundary. Analysis never writes to stdout.

mod args;
mod catalog;
mod changes;
mod commands;
mod region;
mod render;
mod view;
mod workflow;

use args::{Cli, Command, Format};
use clap::{CommandFactory, Parser};
use serde_json::{Value, json};
use std::io::{self, IsTerminal, Write};
use std::process::ExitCode;

type Error = Box<dyn std::error::Error>;

pub fn run() -> ExitCode {
    if std::env::args_os().len() == 1 {
        return finish(Cli::command().print_help().map(|()| true));
    }
    let cli = Cli::parse();
    let terminal = io::stdout().is_terminal();
    let format = match cli.format {
        Format::Auto if terminal => Format::Text,
        Format::Auto => Format::Json,
        other => other,
    };
    let report = match cli.command.run(format) {
        Ok(value) => value,
        Err(error) => {
            if cli.format == Format::Compact {
                let _ = writeln!(io::stderr(), "{}", json!({"error": error.to_string()}));
            } else {
                let _ = writeln!(io::stderr(), "devirt: {error}");
            }
            return ExitCode::FAILURE;
        }
    };
    let ok = match &cli.command {
        Command::List { .. } => report["invalid"] == 0,
        Command::Formula(_) => report["contradictions"]
            .as_array()
            .is_some_and(Vec::is_empty),
        _ => true,
    };
    let color = terminal
        && std::env::var_os("NO_COLOR").is_none()
        && std::env::var("TERM").as_deref() != Ok("dumb");
    let mut out = io::BufWriter::new(io::stdout().lock());
    let result = write_report(&mut out, &cli.command, &report, format, color)
        .and_then(|()| out.flush())
        .map(|()| ok);
    finish(result)
}

fn write_report(
    out: &mut impl Write,
    command: &Command,
    report: &Value,
    format: Format,
    color: bool,
) -> io::Result<()> {
    if let Command::Run(options) = command
        && options.source
    {
        return workflow::source(out, report);
    }

    match format {
        Format::Text | Format::Html => {
            let view = view::build(command, report);
            if format == Format::Html {
                render::html(out, &view)
            } else {
                render::text(out, &view, color)
            }
        }
        Format::Json | Format::Compact | Format::Auto => {
            let result = if format == Format::Compact {
                serde_json::to_writer(&mut *out, report)
            } else {
                serde_json::to_writer_pretty(&mut *out, report)
            };
            result.map_err(io::Error::from)?;
            writeln!(out)
        }
    }
}

fn finish(result: io::Result<bool>) -> ExitCode {
    match result {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::FAILURE,
        Err(e) if e.kind() == io::ErrorKind::BrokenPipe => ExitCode::SUCCESS,
        Err(e) => {
            let _ = writeln!(io::stderr(), "devirt: cannot write report: {e}");
            ExitCode::FAILURE
        }
    }
}
