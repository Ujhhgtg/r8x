//! CLI binary for `r8x`.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use anyhow::{Context, Result, bail};
use r8x_driver::{DriverOptions, check_rules, compile, phase1_bench, validate_request_file};
use r8x_protocol::{Diagnostic, DiagnosticLevel};
use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

enum Command {
    Compile(PathBuf),
    Validate { path: PathBuf, inspect: bool },
    Phase1Bench(PathBuf),
    CheckRules(PathBuf),
    Version,
    Help,
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            let msg = format!("{err:#}");
            if msg.starts_with("[r8x:") {
                eprintln!("{msg}");
            } else {
                let diag = Diagnostic {
                    level: DiagnosticLevel::Error,
                    origin: None,
                    line: None,
                    message: msg,
                };
                eprintln!("{diag}");
            }
            ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        print_help();
        bail!("missing required arguments (try --help)");
    }

    let mut threads: Option<usize> = None;
    let mut max_ids_per_dex: Option<usize> = None;
    let mut cmd: Option<Command> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                cmd = Some(Command::Help);
                i += 1;
            }
            "-V" | "--version" => {
                cmd = Some(Command::Version);
                i += 1;
            }
            "--threads" => {
                i += 1;
                let raw = args.get(i).context("--threads requires a value")?;
                let parsed: usize = raw
                    .parse()
                    .with_context(|| format!("invalid --threads value: {raw}"))?;
                if parsed == 0 {
                    bail!("--threads must be >= 1");
                }
                threads = Some(parsed);
                i += 1;
            }
            "--max-ids-per-dex" => {
                i += 1;
                let raw = args.get(i).context("--max-ids-per-dex requires a value")?;
                let parsed: usize = raw
                    .parse()
                    .with_context(|| format!("invalid --max-ids-per-dex value: {raw}"))?;
                if parsed == 0 {
                    bail!("--max-ids-per-dex must be >= 1");
                }
                max_ids_per_dex = Some(parsed);
                i += 1;
            }
            "--request" => {
                i += 1;
                let path = PathBuf::from(args.get(i).context("--request requires a file path")?);
                cmd = Some(Command::Compile(path));
                i += 1;
            }
            "--validate-request" => {
                i += 1;
                let path = PathBuf::from(
                    args.get(i)
                        .context("--validate-request requires a file path")?,
                );
                cmd = Some(Command::Validate {
                    path,
                    inspect: false,
                });
                i += 1;
            }
            "--inspect-request" => {
                i += 1;
                let path = PathBuf::from(
                    args.get(i)
                        .context("--inspect-request requires a file path")?,
                );
                cmd = Some(Command::Validate {
                    path,
                    inspect: true,
                });
                i += 1;
            }
            "--phase1-bench" => {
                i += 1;
                let path = PathBuf::from(
                    args.get(i)
                        .context("--phase1-bench requires a file path")?,
                );
                cmd = Some(Command::Phase1Bench(path));
                i += 1;
            }
            "--check-rules" => {
                i += 1;
                let path = PathBuf::from(
                    args.get(i)
                        .context("--check-rules requires a file path")?,
                );
                cmd = Some(Command::CheckRules(path));
                i += 1;
            }
            other => bail!("unknown argument: {other}"),
        }
    }

    let options = DriverOptions {
        threads,
        max_ids_per_dex,
    };
    match cmd.context(
        "no command specified (--request, --validate-request, --inspect-request, --phase1-bench, --check-rules, --version, or --help)",
    )? {
        Command::Help => {
            print_help();
            Ok(())
        }
        Command::Version => {
            println!("r8x {}", env!("CARGO_PKG_VERSION"));
            Ok(())
        }
        Command::Validate { path, inspect } => {
            let report = validate_request_file(&path, inspect, options)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Phase1Bench(path) => {
            let report = phase1_bench(&path, options)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::CheckRules(path) => {
            let report = check_rules(&path)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
            Ok(())
        }
        Command::Compile(path) => compile(&path, options),
    }
}

fn print_help() {
    println!(
        "r8x {} - Rust-native Android code shrinker\n\
         \n\
         USAGE:\n\
         \tr8x --request <path> [--threads <N>] [--max-ids-per-dex <N>]\n\
         \tr8x --validate-request <path> [--threads <N>]\n\
         \tr8x --inspect-request <path> [--threads <N>]\n\
         \tr8x --phase1-bench <path> [--threads <N>]\n\
         \tr8x --check-rules <path>\n\
         \tr8x --version | --help",
        env!("CARGO_PKG_VERSION")
    );
}
