//! Embedded RustingStrata GGUF inference daemon for TurnQ.
//!
//! Uses RustingStrata by Vasyl Trefilov (RustingStrata License 1.0).

pub mod config;
pub mod http;
pub mod runner;

pub use config::{PleRowsMode, ServeConfig, normalize_kv_type, parse_cli_args};
pub use http::run_serve;

pub const ENGINE_NAME: &str = "turnq-strata";
pub const ATTRIBUTION: &str = "Uses RustingStrata by Vasyl Trefilov.";

/// Parses internal CLI arguments for `turnq __engine-serve` and starts the local server.
pub fn run_from_cli_args(args: &[std::ffi::OsString]) -> anyhow::Result<()> {
    let cfg = parse_cli_args(args)?;
    run_serve(cfg)
}
