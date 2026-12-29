//! Manifest-driven interactive TUI (`picgrep -i`) with context-aware autocomplete.

pub use picgrep_core::{CostTier, Role};

/// Autocomplete suggestion rendered in interactive mode.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Suggestion {
    pub label: String,
    pub badge: String,
    pub detail: Option<String>,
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
