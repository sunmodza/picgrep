use std::fmt;

use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Byte span `[start, end)` into the original query string.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Span {
    pub start: usize,
    pub end: usize,
}

impl Span {
    pub fn new(start: usize, end: usize) -> Self {
        Self {
            start,
            end: end.max(start),
        }
    }

    pub fn merge(self, other: Self) -> Self {
        Self {
            start: self.start.min(other.start),
            end: self.end.max(other.end),
        }
    }
}

/// Rust-compiler-style diagnostic for syntax and static scope errors.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diagnostic {
    pub code: String,
    pub message: String,
    pub span: Span,
    pub label: String,
    pub help: Option<String>,
}

impl Diagnostic {
    pub fn new(
        code: impl Into<String>,
        message: impl Into<String>,
        span: Span,
        label: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
            span,
            label: label.into(),
            help: None,
        }
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.help = Some(help.into());
        self
    }

    /// Renders the diagnostic with line/column numbers, underlined carets, and help text.
    pub fn render(&self, source: &str) -> String {
        let len = source.len();
        let start = self.span.start.min(len);
        let end = self.span.end.min(len).max(start);

        let line_start = source[..start].rfind('\n').map(|i| i + 1).unwrap_or(0);
        let line_end = source[start..].find('\n').map(|i| start + i).unwrap_or(len);
        let line_num = source[..start].bytes().filter(|&b| b == b'\n').count() + 1;
        let col_num = source[line_start..start].chars().count() + 1;
        let line_text = &source[line_start..line_end];

        let caret_offset = source[line_start..start].chars().count();
        let caret_len = source[start..end].chars().count().max(1);
        let line_num_str = line_num.to_string();
        let pad = " ".repeat(line_num_str.len());

        let mut out = String::new();
        out.push_str(&format!("error[{}]: {}\n", self.code, self.message));
        out.push_str(&format!("{pad} --> query:{line_num}:{col_num}\n"));
        out.push_str(&format!("{pad} |\n"));
        out.push_str(&format!("{line_num_str} | {line_text}\n"));
        out.push_str(&format!(
            "{pad} | {}{} {}\n",
            " ".repeat(caret_offset),
            "^".repeat(caret_len),
            self.label
        ));
        if let Some(help) = &self.help {
            out.push_str(&format!("{pad} |\n"));
            out.push_str(&format!("{pad} = help: {help}\n"));
        }
        out
    }
}

/// Top-level error returned by DSL parsing or static scope checking.
#[derive(Debug, Error)]
pub struct DslError {
    pub source_query: String,
    pub diagnostics: Vec<Diagnostic>,
}

impl DslError {
    pub fn single(source_query: impl Into<String>, diagnostic: Diagnostic) -> Self {
        Self {
            source_query: source_query.into(),
            diagnostics: vec![diagnostic],
        }
    }

    pub fn multiple(source_query: impl Into<String>, diagnostics: Vec<Diagnostic>) -> Self {
        Self {
            source_query: source_query.into(),
            diagnostics,
        }
    }
}

impl fmt::Display for DslError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, diag) in self.diagnostics.iter().enumerate() {
            if i > 0 {
                writeln!(f)?;
            }
            write!(f, "{}", diag.render(&self.source_query))?;
        }
        Ok(())
    }
}
