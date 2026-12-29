//! Model Context Protocol (MCP) stdio server (`picgrep mcp`) for AI coding agents.

use picgrep_core::PicgrepPaths;

/// Standard MCP tool names exposed by `picgrep mcp`.
pub const MCP_TOOLS: &[&str] = &[
    "picgrep_search",
    "picgrep_models",
    "picgrep_vocab",
    "picgrep_explain",
    "picgrep_contact_sheet",
];

/// Starts the MCP JSON-RPC 2.0 stdio server (implemented in Milestone 9).
pub fn run_stdio_server(_paths: PicgrepPaths) -> Result<(), String> {
    Err("MCP server will be completed in Milestone 9".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_exposes_core_tools() {
        assert!(MCP_TOOLS.contains(&"picgrep_search"));
        assert!(MCP_TOOLS.contains(&"picgrep_vocab"));
    }
}
