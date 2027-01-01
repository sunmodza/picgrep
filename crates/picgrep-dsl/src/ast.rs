use std::fmt;

use picgrep_core::{FrameAnchor, SpatialRelation};
use serde::{Deserialize, Serialize};

use crate::error::Span;

/// Occurrence count constraint attached to a term or sub-expression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Quantifier {
    pub min: usize,
    pub max: Option<usize>,
}

impl Quantifier {
    pub const AT_LEAST_ONE: Self = Self { min: 1, max: None };
    pub const OPTIONAL: Self = Self {
        min: 0,
        max: Some(1),
    };
    pub const ANY: Self = Self { min: 0, max: None };

    pub fn exact(n: usize) -> Self {
        Self {
            min: n,
            max: Some(n),
        }
    }

    pub fn range(min: usize, max: Option<usize>) -> Self {
        Self { min, max }
    }

    pub fn matches(&self, count: usize) -> bool {
        if count < self.min {
            return false;
        }
        if let Some(max) = self.max {
            if count > max {
                return false;
            }
        }
        true
    }

    /// Verdict when `count` can still grow but never shrink, or `None` while it is open.
    pub fn decided_at_least(&self, count: usize) -> Option<bool> {
        match self.max {
            Some(max) if count > max => Some(false),
            None if count >= self.min => Some(true),
            _ => None,
        }
    }
}

impl Default for Quantifier {
    fn default() -> Self {
        Self::AT_LEAST_ONE
    }
}

impl fmt::Display for Quantifier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (self.min, self.max) {
            (0, Some(1)) => f.write_str("?"),
            (1, None) => f.write_str("+"),
            (0, None) => f.write_str("*"),
            (n, Some(m)) if n == m => write!(f, "{{{n}}}"),
            (m, Some(n)) => write!(f, "{{{m},{n}}}"),
            (m, None) => write!(f, "{{{m},}}"),
        }
    }
}

/// How two adjacent expressions in an AND conjunction were separated.
/// Whitespace allows attribute folding (`red mug`), whereas `,` or ` + ` explicitly separates predicates.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum AndSeparator {
    Whitespace,
    Explicit,
}

/// An object, attribute, or scene tag term before static scope resolution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TermExpr {
    /// Optional `prefix:` before the term name (either package namespace `factory:box` or attribute `smiling:person`).
    pub prefix: Option<String>,
    /// The primary identifier (e.g., `cat`, `blur`, `sofa`).
    pub name: String,
    /// `true` when `name` was written as a quoted prompt (`clip:"wild animals"`). Such text is never looked up or changed.
    #[serde(default)]
    pub quoted: bool,
    /// Additional attribute qualifiers folded onto this term (e.g., `red` in `red mug`).
    pub attrs: Vec<String>,
    /// Optional explicit confidence threshold (`cat~0.7`).
    pub confidence: Option<f32>,
    /// Optional explicit quantifier (`?`, `+`, `*`, `{n}`, `{m,n}`, `{m,}`).
    pub quantifier: Option<Quantifier>,
    /// Frame region anchors (`@top`, `@center`, etc.).
    pub anchors: Vec<FrameAnchor>,
    /// How many of `anchors`, counted from the first, were written before the term (`@center mug`).
    #[serde(default)]
    pub leading_anchors: usize,
    pub span: Span,
}

/// OCR text matching pattern.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum OcrPattern {
    Literal(String),
    Regex(String),
}

/// OCR predicate (`text:"Error 500"` or `text:/INV-\d+/`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OcrExpr {
    pub pattern: OcrPattern,
    pub confidence: Option<f32>,
    pub quantifier: Option<Quantifier>,
    pub anchors: Vec<FrameAnchor>,
    pub span: Span,
}

/// Spatial operand (either a detection term or an OCR span).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum SpatialOperand {
    Term(TermExpr),
    Ocr(OcrExpr),
}

impl SpatialOperand {
    pub fn span(&self) -> Span {
        match self {
            Self::Term(t) => t.span,
            Self::Ocr(o) => o.span,
        }
    }
}

/// Parsed Scene Query Abstract Syntax Tree (AST).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Expr {
    Or {
        branches: Vec<Expr>,
        span: Span,
    },
    And {
        items: Vec<Expr>,
        /// Separator between `items[i]` and `items[i + 1]` (length = `items.len().saturating_sub(1)`).
        separators: Vec<AndSeparator>,
        span: Span,
    },
    Not {
        inner: Box<Expr>,
        span: Span,
    },
    Spatial {
        lhs: SpatialOperand,
        relation: SpatialRelation,
        rhs: SpatialOperand,
        span: Span,
    },
    Term(TermExpr),
    Ocr(OcrExpr),
    Group {
        inner: Box<Expr>,
        quantifier: Option<Quantifier>,
        anchors: Vec<FrameAnchor>,
        span: Span,
    },
}

impl Expr {
    pub fn span(&self) -> Span {
        match self {
            Self::Or { span, .. }
            | Self::And { span, .. }
            | Self::Not { span, .. }
            | Self::Spatial { span, .. }
            | Self::Group { span, .. } => *span,
            Self::Term(t) => t.span,
            Self::Ocr(o) => o.span,
        }
    }
}
