#![forbid(unsafe_code)]

//! Entry point for the `v265` H.265/HEVC CLI tool created by **RORN (Neeraj Ror)**.

use std::process::ExitCode;

fn main() -> ExitCode {
    v265_cli::cli::run_env()
}
