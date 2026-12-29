//! Manifest-driven interactive TUI (`picgrep -i`) with context-aware autocomplete.

use std::path::PathBuf;

use picgrep_core::PicgrepPaths;
pub use picgrep_core::{CostTier, Role};

/// Autocomplete suggestion rendered in interactive mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    pub label: String,
    pub badge: String,
    pub detail: Option<String>,
}

/// Interactive TUI entrypoint (implemented in Milestone 8).
pub fn run_interactive(
    _paths: PicgrepPaths,
    _initial_query: Option<String>,
    _search_paths: Vec<PathBuf>,
    _recursive: bool,
) -> Result<Option<String>, String> {
    Err("interactive TUI will be completed in Milestone 8".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suggestion_smoke_test() {
        let s = Suggestion {
            label: "cat".into(),
            badge: "[yolo/coco · detector · medium]".into(),
            detail: None,
        };
        assert_eq!(s.label, "cat");
    }
}
