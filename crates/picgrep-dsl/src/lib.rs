//! Scene query DSL lexer, AST parser, compiler-style diagnostics, static scope checker, and evaluator.

pub use picgrep_core::{BoundingBox, CostTier, InferenceOutput, Role};

/// Byte span in the original query string.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_smoke_test() {
        let s = Span { start: 0, end: 3 };
        assert_eq!(s.end - s.start, 3);
    }
}
