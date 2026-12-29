//! `picgrep` CLI entrypoint.

use picgrep_engine::ExitCode;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!(
            "picgrep {} — deterministic, pluggable-model vision grep\n\nUsage:\n  picgrep [OPTIONS] <QUERY> [PATHS...]\n  picgrep <COMMAND>\n\nCommands:\n  search    Search available model packages\n  install   Install a model package or @bundle/<name>\n  remove    Remove an installed model package\n  models    List installed models\n  vocab     List queryable vocabulary from installed models\n  registry  Manage model registries\n  cache     Inspect or clear the local inference cache\n  mcp       Start the MCP stdio server for AI coding agents",
            env!("CARGO_PKG_VERSION")
        );
        std::process::exit(ExitCode::Match as i32);
    }

    if args.iter().any(|a| a == "-V" || a == "--version") {
        println!("picgrep {}", env!("CARGO_PKG_VERSION"));
        std::process::exit(ExitCode::Match as i32);
    }

    eprintln!("picgrep: command not yet implemented (see docs/ROADMAP.md)");
    std::process::exit(ExitCode::Error as i32);
}
