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
    let mut tokens: Vec<Token> = Vec::new();
    let mut in_braces = false;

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
                in_braces = true;
                tokens.push(Token {
                    kind: TokenKind::LBrace,
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            b'}' => {
                pos += 1;
                in_braces = false;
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
                            _ => {
                                // Not an escape: keep the backslash and the whole character, which can be several bytes.
                                let c = input[pos..].chars().next().unwrap();
                                val.push('\\');
                                val.push(c);
                                pos += c.len_utf8();
                                continue;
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
                while pos < bytes.len() && bytes[pos].is_ascii_digit() {
                    pos += 1;
                }
                let is_word =
                    |b: Option<&u8>| b.is_some_and(|b| b.is_ascii_alphabetic() || *b == b'_');
                let after_tilde = matches!(tokens.last(), Some(t) if t.kind == TokenKind::Tilde);
                // Some tags start with a digit (`1girl`, `3d_printer`).
                if is_word(bytes.get(pos)) && !after_tilde && !in_braces {
                    pos = ident_end(bytes, pos);
                    tokens.push(Token {
                        kind: TokenKind::Ident(input[start..pos].to_string()),
                        span: Span::new(start, pos),
                        preceded_by_ws,
                    });
                    continue;
                }
                while pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
                    pos += 1;
                }
                if after_tilde && is_word(bytes.get(pos)) {
                    let end = ident_end(bytes, pos);
                    return Err(DslError::single(
                        input,
                        Diagnostic::new(
                            "E006",
                            format!("invalid confidence number `{}`", &input[start..end]),
                            Span::new(start, end),
                            "expected a plain decimal number between 0.0 and 1.0",
                        )
                        .with_help("write e.g. `cat~0.7`, and put a space before the next term: `cat~0.7 dog`"),
                    ));
                }
                let raw = input[start..pos].to_string();
                tokens.push(Token {
                    kind: TokenKind::Number(raw),
                    span: Span::new(start, pos),
                    preceded_by_ws,
                });
            }
            c if c.is_ascii_alphabetic() || c == b'_' => {
                pos = ident_end(bytes, pos);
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

/// Writes every `text:"..."` of a valid query as the `text:/regex/` with the same meaning, which has no double
/// quotes. Windows PowerShell 5.1 and later versions disagree about how to pass a double quote to a program.
pub fn text_literals_to_regex(query: &str) -> String {
    let Ok(tokens) = tokenize(query) else {
        return query.to_string();
    };
    let mut out = String::new();
    let mut copied = 0;
    for window in tokens.windows(3) {
        let literal = &window[2];
        let (TokenKind::Ident(keyword), TokenKind::Colon, TokenKind::StringLit(text)) =
            (&window[0].kind, &window[1].kind, &literal.kind)
        else {
            continue;
        };
        if keyword == "text" {
            let pattern = regex::escape(text)
                .replace('/', r"\/")
                .replace('"', r"\x22")
                .replace('\n', r"\n")
                .replace('\t', r"\t");
            out.push_str(&query[copied..literal.span.start]);
            out.push_str(&format!("/{pattern}/"));
            copied = literal.span.end;
        }
    }
    out.push_str(&query[copied..]);
    out
}

/// End of the identifier that continues at `pos`.
///
/// Identifiers can include letters, digits, `_`, and internal `-` (e.g. `left-of`, `top-right`), never a trailing `-`.
fn ident_end(bytes: &[u8], mut pos: usize) -> usize {
    let is_word = |b: &u8| b.is_ascii_alphanumeric() || *b == b'_';
    while let Some(b) = bytes.get(pos) {
        if is_word(b) || (*b == b'-' && bytes.get(pos + 1).is_some_and(is_word)) {
            pos += 1;
        } else {
            break;
        }
    }
    pos
}
