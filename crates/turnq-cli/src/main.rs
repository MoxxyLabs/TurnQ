use std::env;
use std::process::ExitCode;

const HELP: &str = "\
TurnQ | On-device model harness

Usage: turnq [--help | --version]

  -h, --help     Show this help
  -V, --version  Print the CLI version

This starter contains the CLI entry point and a standalone tool-plugin example.
This version does not run models or interactive sessions.";

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let Some(command) = args.next() else {
        println!(
            "TurnQ starter. Inference and interactive sessions are planned. Use turnq --help."
        );
        return ExitCode::SUCCESS;
    };

    match (command.to_str(), args.next()) {
        (Some("--help" | "-h"), None) => println!("{HELP}"),
        (Some("--version" | "-V"), None) => println!("turnq {}", env!("CARGO_PKG_VERSION")),
        (Some("run"), _) => {
            eprintln!("turnq run is planned. This starter has no inference backend.");
            return ExitCode::from(2);
        }
        _ => {
            eprintln!("Unrecognized arguments. Use turnq --help.");
            return ExitCode::from(2);
        }
    }
    ExitCode::SUCCESS
}
