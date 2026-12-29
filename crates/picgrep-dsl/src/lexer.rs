use crate::error::{Diagnostic, DslError, Span};

#[derive(Debug, Clone, PartialEq)]
pub enum TokenKind {
    Ident(String),
    StringLit(String),
    RegexLit(String),
    Number(String),
    Pipe,     // |
    Comma,    // ,
    Plus,     // +
    Minus,    // -
    Question, // ?
    Star,     // *
    Tilde,    // ~
    At,       // @
    Colon,    // :
    LParen,   // (
    RParen,   // )
    LBrace,   // {
    RBrace,   // }
    Eof,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub kind: TokenKind,
    pub span: Span,
    /// `true` if there was whitespace between the previous token and this token.
    pub preceded_by_ws: bool,
}

/// Tokenizes a `picgrep` scene query into tokens with exact byte spans.
pub fn tokenize(input: &str) -> Result<Vec<Token>, DslError> {
    let bytes = input.as_bytes();
    let mut pos = 0;
    let mut tokens = Vec::new();

    while pos < bytes.len() {
        let ws_start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
            pos += 1;
        }
        let preceded_by_ws = pos > ws_start;
        if pos >= bytes.len() {
            break;
        }

        let start = pos;
        let ch = bytes[pos];
        match ch {
            b'|' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Pipe,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b',' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'+' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'-' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'?' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Question,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'*' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Star,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'~' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Tilde,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'@' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::At,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b':' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::Colon,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'(' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b')' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'{' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'}' => {
                pos += 1;
                tokens.push(Token {
                    kind: TokenKind::RBrace,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'"' => {
                pos += 1;
                let mut val = String::new();
                let mut closed = false;
                while pos < bytes.len() {
                    if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                        pos += 1;
                        match bytes[pos] {
                            b'n' => val.push('\n'),
                            b't' => val.push('\t'),
                            b'"' => val.push('"'),
                            b'\\' => val.push('\\'),
                            other => {
                                val.push('\\');
                                val.push(other as char);
                            }
                        }
                        pos += 1;
                    } else if bytes[pos] == b'"' {
                        pos += 1;
                        closed = true;
                        break;
                    } else {
                        let c = input[pos..].chars().next().unwrap();
                        val.push(c);
                        pos += c.len_utf8();
                    }
                }
                if !closed {
                    return Err(DslError::single(
                        input,
                        Diagnostic::new(
                            "E001",
                            "unterminated string literal",
                            Span::new(start, pos),
                            "expected closing `\"`",
                        )
                        .with_help("close the string literal with `\"`, e.g. `text:\"Error 500\"`"),
                    ));
                }
                tokens.push(Token {
                    kind: TokenKind::StringLit(val),
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'/' => {
                pos += 1;
                let mut pattern = String::new();
                let mut closed = false;
                while pos < bytes.len() {
                    if bytes[pos] == b'\\' && pos + 1 < bytes.len() {
                        let next = bytes[pos + 1];
                        if next == b'/' {
                            pattern.push('/');
                        } else {
                            pattern.push('\\');
                            let c = input[pos + 1..].chars().next().unwrap();
                            pattern.push(c);
                            pos += 1 + c.len_utf8();
                            continue;
                        }
                        pos += 2;
                    } else if bytes[pos] == b'/' {
                        pos += 1;
                        closed = true;
                        break;
                    } else {
                        let c = input[pos..].chars().next().unwrap();
                        pattern.push(c);
                        pos += c.len_utf8();
                    }
                }
                if !closed {
                    return Err(DslError::single(
                        input,
                        Diagnostic::new(
                            "E001",
                            "unterminated regex literal",
                            Span::new(start, pos),
                            "expected closing `/`",
                        )
                        .with_help("close the regex literal with `/`, e.g. `text:/INV-\\d+/`"),
                    ));
                }
                tokens.push(Token {
                    kind: TokenKind::RegexLit(pattern),
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'0'..=b'9' => {
                while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
                    pos += 1;
                }
                let raw = input[start..pos].to_string();
                tokens.push(Token {
                    kind: TokenKind::Number(raw),
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                // Identifiers can include letters, digits, `_`, and internal `-` (e.g. `left-of`, `top-right`).
                // Never consume a trailing `-`.
                while pos < bytes.len() {
                    let b = bytes[pos];
                    let is_internal_hyphen = b == b'-'
                        && pos + 1 < bytes.len()
                        && (bytes[pos + 1].is_ascii_alphanumeric() || bytes[pos + 1] == b'_');
                    if b.is_ascii_alphanumeric() || b == b'_' || is_internal_hyphen {
                        pos += 1;
                    } else {
                        break;
                    }
                }
                let ident = input[start..pos].to_string();
                tokens.push(Token {
                    kind: TokenKind::Ident(ident),
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            _ => {
                let c = input[pos..].chars().next().unwrap();
                pos += c.len_utf8();
                return Err(DslError::single(
                    input,
                    Diagnostic::new(
                        "E001",
                        format!("unexpected character `{c}`"),
                        Span::new(start, pos),
                        "not a valid query token",
                    )
                    .with_help("use identifiers, quantifiers (`?`, `+`, `*`, `{n}`), operators (`|`, `-`), `@anchor`, or `text:\"...\"`"),
                ));
            }
        }
    }

    tokens.push(Token {
        kind: TokenKind::Eof,
        span: Span::new(input.len(), input.len()),
        preceded_by_ws: false,
    });
    Ok(tokens)
}
