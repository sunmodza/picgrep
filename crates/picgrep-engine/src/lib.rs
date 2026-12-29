//! Cost-based query planner, bounded-memory concurrent execution pipeline, explainability, and contact sheet generator.

pub use picgrep_core::{CostTier, InferenceOutput};

/// Standard Unix `grep`-compatible exit codes for `picgrep`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum ExitCode {
    Match = 0,
    NoMatch = 1,
    Error = 2,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_codes_follow_grep_convention() {
        assert_eq!(ExitCode::Match as i32, 0);
        assert_eq!(ExitCode::NoMatch as i32, 1);
        assert_eq!(ExitCode::Error as i32, 2);
    }
}
