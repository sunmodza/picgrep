//! Model Context Protocol (MCP) stdio server (`picgrep mcp`) for AI coding agents.

/// Standard MCP tool names exposed by `picgrep mcp`.
pub const MCP_TOOLS: &[&str] = &[
    "picgrep_search",
    "picgrep_models",
    "picgrep_vocab",
    "picgrep_explain",
    "picgrep_contact_sheet",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mcp_exposes_core_tools() {
        assert!(MCP_TOOLS.contains(&"picgrep_search"));
        assert!(MCP_TOOLS.contains(&"picgrep_vocab"));
    }
}
