use picgrep_core::{FrameAnchor, SpatialRelation};
use regex::Regex;

use crate::ast::{AndSeparator, Expr, OcrExpr, OcrPattern, Quantifier, SpatialOperand, TermExpr};
use crate::error::{Diagnostic, DslError, Span};
use crate::lexer::{tokenize, Token, TokenKind};

/// Parses a `picgrep` scene query string into an AST.
pub fn parse_query(input: &str) -> Result<Expr, DslError> {
    if input.trim().is_empty() {
        return Err(DslError::single(
            input,
            Diagnostic::new(
                "E001",
                "empty query",
                Span::new(0, 0),
                "expected a scene query expression",
            )
            .with_help("try a query like `cat on sofa -dog` or `-blur person @center`"),
        ));
    }

    let tokens = tokenize(input)?;
    let mut parser = Parser {
        input,
        tokens,
        pos: 0,
        depth: 0,
    };
    let expr = parser.parse_or()?;

    if !parser.is_eof() {
        let tok = parser.peek();
        return Err(DslError::single(
            input,
            Diagnostic::new(
                "E002",
                "unexpected token in query",
                tok.span,
                "unexpected trailing token",
            )
            .with_help("check for unmatched parentheses `)` or stray operators"),
        ));
    }

    Ok(expr)
}

/// Deepest allowed nesting of parentheses. Parsing, resolving and evaluating all recurse once per level, and a
/// stack overflow would end the whole process (the MCP server too) instead of reporting an error.
const MAX_GROUP_DEPTH: usize = 32;

struct Parser<'a> {
    input: &'a str,
    tokens: Vec<Token>,
    pos: usize,
    /// Number of parentheses that are open at `pos`.
    depth: usize,
}

impl<'a> Parser<'a> {
    fn peek(&self) -> &Token {
        &self.tokens[self.pos]
    }

    fn peek_next(&self) -> Option<&Token> {
        self.tokens.get(self.pos + 1)
    }

    fn is_eof(&self) -> bool {
        matches!(self.peek().kind, TokenKind::Eof)
    }

    fn advance(&mut self) -> Token {
        let tok = self.tokens[self.pos].clone();
        if self.pos + 1 < self.tokens.len() {
            self.pos += 1;
        }
        tok
    }

    fn err(&self, diag: Diagnostic) -> DslError {
        DslError::single(self.input, diag)
    }

    fn parse_or(&mut self) -> Result<Expr, DslError> {
        let first = self.parse_and()?;
        let mut branches = vec![first];

        while matches!(self.peek().kind, TokenKind::Pipe) {
            let pipe_span = self.advance().span;
            if self.is_eof() || matches!(self.peek().kind, TokenKind::RParen | TokenKind::Pipe) {
                return Err(self.err(
                    Diagnostic::new(
                        "E002",
                        "expected expression after `|`",
                        pipe_span,
                        "missing right-hand branch of OR",
                    )
                    .with_help("provide an expression after `|`, e.g. `cat | dog`"),
                ));
            }
            branches.push(self.parse_and()?);
        }

        if branches.len() == 1 {
            Ok(branches.pop().unwrap())
        } else {
            let span = branches
                .first()
                .unwrap()
                .span()
                .merge(branches.last().unwrap().span());
            Ok(Expr::Or { branches, span })
        }
    }

    fn parse_and(&mut self) -> Result<Expr, DslError> {
        let first = self.parse_unary()?;
        let mut items = vec![first];
        let mut separators = Vec::new();

        loop {
            match &self.peek().kind {
                TokenKind::Eof | TokenKind::Pipe | TokenKind::RParen => break,
                TokenKind::Comma => {
                    let comma_span = self.advance().span;
                    if self.is_eof()
                        || matches!(self.peek().kind, TokenKind::RParen | TokenKind::Pipe)
                    {
                        return Err(self.err(
                            Diagnostic::new(
                                "E002",
                                "expected expression after `,`",
                                comma_span,
                                "trailing comma without following term",
                            )
                            .with_help("remove the trailing `,` or add another condition"),
                        ));
                    }
                    separators.push(AndSeparator::Explicit);
                    items.push(self.parse_unary()?);
                }
                // ` + ` with leading whitespace is an explicit AND conjunction
                TokenKind::Plus if self.peek().preceded_by_ws => {
                    let plus_span = self.advance().span;
                    if self.is_eof()
                        || matches!(self.peek().kind, TokenKind::RParen | TokenKind::Pipe)
                    {
                        return Err(self.err(
                            Diagnostic::new(
                                "E002",
                                "expected expression after `+`",
                                plus_span,
                                "missing right-hand operand of AND `+`",
                            )
                            .with_help("add a term after `+`, or attach `+` without spaces for a quantifier (`cat+`)"),
                        ));
                    }
                    separators.push(AndSeparator::Explicit);
                    items.push(self.parse_unary()?);
                }
                _ => {
                    separators.push(AndSeparator::Whitespace);
                    items.push(self.parse_unary()?);
                }
            }
        }

        if items.len() == 1 {
            Ok(items.pop().unwrap())
        } else {
            let span = items
                .first()
                .unwrap()
                .span()
                .merge(items.last().unwrap().span());
            Ok(Expr::And {
                items,
                separators,
                span,
            })
        }
    }

    fn parse_unary(&mut self) -> Result<Expr, DslError> {
        if matches!(self.peek().kind, TokenKind::Minus) {
            let minus_span = self.advance().span;
            if self.is_eof()
                || matches!(
                    self.peek().kind,
                    TokenKind::RParen | TokenKind::Pipe | TokenKind::Comma
                )
            {
                return Err(self.err(
                    Diagnostic::new(
                        "E002",
                        "expected expression after `-`",
                        minus_span,
                        "negation operator `-` must precede a term or group",
                    )
                    .with_help("write `-dog` or `-(cat | dog)`"),
                ));
            }
            let inner = self.parse_spatial_or_primary()?;
            let span = minus_span.merge(inner.span());
            Ok(Expr::Not {
                inner: Box::new(inner),
                span,
            })
        } else {
            self.parse_spatial_or_primary()
        }
    }

    fn parse_spatial_or_primary(&mut self) -> Result<Expr, DslError> {
        let lhs = self.parse_primary()?;

        // Check if next token is a spatial relation keyword (`on`, `in`, `inside`, `near`, `left-of`, `right-of`, `above`, `below`).
        if let TokenKind::Ident(word) = &self.peek().kind {
            if let Some(rel) = SpatialRelation::parse(word) {
                let rel_span = self.advance().span;
                let lhs_op = match lhs {
                    Expr::Term(t) => SpatialOperand::Term(t),
                    Expr::Ocr(o) => SpatialOperand::Ocr(o),
                    other => {
                        return Err(self.err(
                            Diagnostic::new(
                                "E003",
                                format!("spatial relation `{rel}` cannot be applied to this expression"),
                                other.span(),
                                "left-hand side of a spatial relation must be an object or OCR term",
                            )
                            .with_help("write e.g. `cat{2} on sofa` or `mug left-of laptop`"),
                        ));
                    }
                };

                if self.is_eof()
                    || matches!(
                        self.peek().kind,
                        TokenKind::RParen | TokenKind::Pipe | TokenKind::Comma
                    )
                {
                    return Err(self.err(
                        Diagnostic::new(
                            "E002",
                            format!("expected target object after spatial relation `{rel}`"),
                            rel_span,
                            "missing right-hand operand",
                        )
                        .with_help(format!(
                            "specify a target object after `{rel}`, e.g. `cat {rel} sofa`"
                        )),
                    ));
                }

                let rhs = self.parse_primary()?;
                let rhs_op = match rhs {
                    Expr::Term(t) => SpatialOperand::Term(t),
                    Expr::Ocr(o) => SpatialOperand::Ocr(o),
                    other => {
                        return Err(self.err(
                            Diagnostic::new(
                                "E003",
                                format!("spatial relation `{rel}` requires an object or OCR target"),
                                other.span(),
                                "right-hand side of a spatial relation must be an object or OCR term",
                            )
                            .with_help("write e.g. `cat on sofa`"),
                        ));
                    }
                };

                let span = lhs_op.span().merge(rhs_op.span());
                return Ok(Expr::Spatial {
                    lhs: lhs_op,
                    relation: rel,
                    rhs: rhs_op,
                    span,
                });
            }
        }

        Ok(lhs)
    }

    fn parse_primary(&mut self) -> Result<Expr, DslError> {
        match &self.peek().kind {
            TokenKind::LParen => {
                let open_span = self.advance().span;
                if matches!(self.peek().kind, TokenKind::RParen) {
                    let close_span = self.advance().span;
                    return Err(self.err(
                        Diagnostic::new(
                            "E002",
                            "empty parenthesized group `()`",
                            open_span.merge(close_span),
                            "expected an expression inside parentheses",
                        )
                        .with_help("write a condition inside `(...)`, e.g. `-(cat | dog)`"),
                    ));
                }
                if self.depth == MAX_GROUP_DEPTH {
                    return Err(self.err(
                        Diagnostic::new(
                            "E002",
                            "query is nested too deeply",
                            open_span,
                            format!("at most {MAX_GROUP_DEPTH} levels of parentheses are allowed"),
                        )
                        .with_help("remove parentheses that are not needed, or split the query"),
                    ));
                }
                self.depth += 1;
                let inner = self.parse_or()?;
                self.depth -= 1;
                if !matches!(self.peek().kind, TokenKind::RParen) {
                    return Err(self.err(
                        Diagnostic::new(
                            "E002",
                            "unclosed parenthesis `(`",
                            open_span,
                            "expected matching `)`",
                        )
                        .with_help("add a closing `)` to match this `(`"),
                    ));
                }
                let mut end_span = self.advance().span;
                let quantifier = self.parse_optional_quantifier()?;
                if quantifier.is_some() {
                    end_span = self.tokens[self.pos.saturating_sub(1)].span;
                }
                let anchors = self.parse_trailing_anchors()?;
                if !anchors.is_empty() {
                    end_span = self.tokens[self.pos.saturating_sub(1)].span;
                }
                Ok(Expr::Group {
                    inner: Box::new(inner),
                    quantifier,
                    anchors,
                    span: open_span.merge(end_span),
                })
            }
            TokenKind::Ident(ident)
                if ident == "text"
                    && matches!(self.peek_next().map(|t| &t.kind), Some(TokenKind::Colon)) =>
            {
                self.parse_ocr()
            }
            TokenKind::Ident(_) => self.parse_term(),
            TokenKind::At => {
                // Support leading `@anchor term` syntax as well as trailing `term @anchor`!
                let anchor_tok = self.parse_single_anchor()?;
                let (anchor, anchor_span) = anchor_tok;
                match &self.peek().kind {
                    TokenKind::Ident(ident)
                        if ident == "text"
                            && matches!(self.peek_next().map(|t| &t.kind), Some(TokenKind::Colon)) =>
                    {
                        let mut expr = self.parse_ocr()?;
                        if let Expr::Ocr(ref mut ocr) = expr {
                            ocr.anchors.insert(0, anchor);
                            ocr.span = anchor_span.merge(ocr.span);
                        }
                        Ok(expr)
                    }
                    TokenKind::Ident(_) => {
                        let mut expr = self.parse_term()?;
                        if let Expr::Term(ref mut term) = expr {
                            term.anchors.insert(0, anchor);
                            term.leading_anchors = 1;
                            term.span = anchor_span.merge(term.span);
                        }
                        Ok(expr)
                    }
                    _ => Err(self.err(
                        Diagnostic::new(
                            "E004",
                            format!("frame anchor `{anchor}` is not attached to any term"),
                            anchor_span,
                            "anchor must modify an object or OCR term",
                        )
                        .with_help(format!("attach `{anchor}` to a term, e.g. `person {anchor}` or `{anchor} person`")),
                    )),
                }
            }
            _ => {
                let tok = self.peek().clone();
                Err(self.err(
                    Diagnostic::new(
                        "E002",
                        "expected a term, `text:...`, or `(`",
                        tok.span,
                        "unexpected token here",
                    )
                    .with_help("start a condition with a class/tag name (e.g. `cat`), negation (`-dog`), or `text:\"...\"`"),
                ))
            }
        }
    }

    fn parse_ocr(&mut self) -> Result<Expr, DslError> {
        let kw = self.advance(); // "text"
        let colon = self.advance(); // ":"
        let (pattern, pat_span) = match &self.peek().kind {
            TokenKind::StringLit(_) => {
                let tok = self.advance();
                let TokenKind::StringLit(s) = tok.kind else {
                    unreachable!()
                };
                (OcrPattern::Literal(s), tok.span)
            }
            TokenKind::RegexLit(_) => {
                let tok = self.advance();
                let TokenKind::RegexLit(r) = tok.kind else {
                    unreachable!()
                };
                if let Err(err) = Regex::new(&r) {
                    return Err(self.err(
                        Diagnostic::new(
                            "E005",
                            format!("invalid OCR regular expression: {err}"),
                            tok.span,
                            "invalid regex syntax",
                        )
                        .with_help("check regex escaping, e.g. `text:/INV-\\d+/`"),
                    ));
                }
                (OcrPattern::Regex(r), tok.span)
            }
            _ => {
                return Err(self.err(
                    Diagnostic::new(
                        "E005",
                        "expected quoted string or `/regex/` after `text:`",
                        colon.span,
                        "missing OCR pattern",
                    )
                    .with_help("use `text:\"Error 500\"` for substring match or `text:/INV-\\d+/` for regex; if your shell removed the quotes, write `text:/Error 500/`"),
                ));
            }
        };

        let mut end_span = pat_span;
        let mut confidence = self.parse_optional_confidence()?;
        if confidence.is_some() {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }
        let quantifier = self.parse_optional_quantifier()?;
        if quantifier.is_some() {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }
        if confidence.is_none() {
            confidence = self.parse_optional_confidence()?;
            if confidence.is_some() {
                end_span = self.tokens[self.pos.saturating_sub(1)].span;
            }
        }
        let anchors = self.parse_trailing_anchors()?;
        if !anchors.is_empty() {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }

        Ok(Expr::Ocr(OcrExpr {
            pattern,
            confidence,
            quantifier,
            anchors,
            span: kw.span.merge(end_span),
        }))
    }

    fn parse_term(&mut self) -> Result<Expr, DslError> {
        let first = self.advance();
        let TokenKind::Ident(first_name) = first.kind else {
            unreachable!()
        };

        // Reject bare spatial relation keywords where a term is expected.
        if SpatialRelation::parse(&first_name).is_some()
            && !matches!(self.peek().kind, TokenKind::Colon)
        {
            return Err(self.err(
                Diagnostic::new(
                    "E002",
                    format!("unexpected spatial relation keyword `{first_name}`"),
                    first.span,
                    "spatial relation must appear between two object terms",
                )
                .with_help(format!(
                    "place an object before `{first_name}`, e.g. `cat {first_name} sofa`"
                )),
            ));
        }

        let mut quoted = false;
        let (prefix, name, mut end_span) = if matches!(self.peek().kind, TokenKind::Colon)
            && !self.peek().preceded_by_ws
        {
            let colon = self.advance();
            match &self.peek().kind {
                TokenKind::Ident(_) if !self.peek().preceded_by_ws => {
                    let second = self.advance();
                    let TokenKind::Ident(second_name) = second.kind else {
                        unreachable!()
                    };
                    (Some(first_name), second_name, second.span)
                }
                // A prompt for an open-vocabulary pack (`clip:"..."`, `vllm:"..."`). The scope checker knows which
                // namespaces accept one.
                TokenKind::StringLit(_) if !self.peek().preceded_by_ws => {
                    quoted = true;
                    let second = self.advance();
                    let TokenKind::StringLit(phrase) = second.kind else {
                        unreachable!()
                    };
                    (Some(first_name), phrase, second.span)
                }
                _ => {
                    return Err(self.err(
                            Diagnostic::new(
                                "E002",
                                "expected class or tag name after `:`",
                                colon.span,
                                "missing identifier after `:`",
                            )
                            .with_help("write `<namespace>:<class>` like `factory:box` or `<attr>:<class>` like `smiling:person`"),
                        ));
                }
            }
        } else {
            (None, first_name, first.span)
        };

        // Allow `cat~0.7{2}` or `cat{2}~0.7` in either order cleanly!
        let mut confidence = self.parse_optional_confidence()?;
        if confidence.is_some() {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }
        let quantifier = self.parse_optional_quantifier()?;
        if quantifier.is_some() {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }
        if confidence.is_none() {
            confidence = self.parse_optional_confidence()?;
            if confidence.is_some() {
                end_span = self.tokens[self.pos.saturating_sub(1)].span;
            }
        }
        let anchors = self.parse_trailing_anchors()?;
        if !anchors.is_empty() {
            end_span = self.tokens[self.pos.saturating_sub(1)].span;
        }

        Ok(Expr::Term(TermExpr {
            prefix,
            name,
            quoted,
            attrs: Vec::new(),
            confidence,
            quantifier,
            anchors,
            leading_anchors: 0,
            span: first.span.merge(end_span),
        }))
    }

    fn parse_optional_confidence(&mut self) -> Result<Option<f32>, DslError> {
        if !matches!(self.peek().kind, TokenKind::Tilde) || self.peek().preceded_by_ws {
            return Ok(None);
        }
        let tilde = self.advance();
        match &self.peek().kind {
            TokenKind::Number(_) if !self.peek().preceded_by_ws => {
                let num_tok = self.advance();
                let TokenKind::Number(raw) = num_tok.kind else {
                    unreachable!()
                };
                let val: f32 = raw.parse().map_err(|_| {
                    self.err(
                        Diagnostic::new(
                            "E006",
                            format!("invalid confidence number `{raw}`"),
                            num_tok.span,
                            "expected a floating-point number between 0.0 and 1.0",
                        )
                        .with_help("example: `cat~0.7`"),
                    )
                })?;
                if !(0.0..=1.0).contains(&val) {
                    return Err(self.err(
                        Diagnostic::new(
                            "E006",
                            format!("confidence `{val}` out of range [0.0, 1.0]"),
                            num_tok.span,
                            "confidence must be between 0.0 and 1.0",
                        )
                        .with_help("try a value like `~0.5` or `~0.75`"),
                    ));
                }
                Ok(Some(val))
            }
            _ => Err(self.err(
                Diagnostic::new(
                    "E006",
                    "expected confidence threshold after `~`",
                    tilde.span,
                    "missing number after `~`",
                )
                .with_help("specify a threshold between 0.0 and 1.0, e.g. `cat~0.7`"),
            )),
        }
    }

    fn parse_optional_quantifier(&mut self) -> Result<Option<Quantifier>, DslError> {
        if self.peek().preceded_by_ws {
            return Ok(None);
        }
        match self.peek().kind {
            TokenKind::Question => {
                self.advance();
                Ok(Some(Quantifier::OPTIONAL))
            }
            TokenKind::Plus => {
                self.advance();
                Ok(Some(Quantifier::AT_LEAST_ONE))
            }
            TokenKind::Star => {
                self.advance();
                Ok(Some(Quantifier::ANY))
            }
            TokenKind::LBrace => {
                let open = self.advance();
                let min_tok = self.advance();
                let min: usize = match &min_tok.kind {
                    TokenKind::Number(s) => s.parse().map_err(|_| {
                        self.err(
                            Diagnostic::new(
                                "E007",
                                format!("invalid quantifier count `{s}`"),
                                min_tok.span,
                                "expected a non-negative integer",
                            )
                            .with_help("use `{2}`, `{1,3}`, or `{2,}`"),
                        )
                    })?,
                    _ => {
                        return Err(self.err(
                            Diagnostic::new(
                                "E007",
                                "expected integer inside `{...}` quantifier",
                                min_tok.span,
                                "expected non-negative integer",
                            )
                            .with_help("use `{2}`, `{1,3}`, or `{2,}`"),
                        ));
                    }
                };

                if matches!(self.peek().kind, TokenKind::RBrace) {
                    self.advance();
                    return Ok(Some(Quantifier::exact(min)));
                }

                if matches!(self.peek().kind, TokenKind::Comma) {
                    self.advance();
                    if matches!(self.peek().kind, TokenKind::RBrace) {
                        self.advance();
                        return Ok(Some(Quantifier::range(min, None)));
                    }
                    let max_tok = self.advance();
                    let max: usize = match &max_tok.kind {
                        TokenKind::Number(s) => s.parse().map_err(|_| {
                            self.err(
                                Diagnostic::new(
                                    "E007",
                                    format!("invalid upper bound `{s}` in quantifier"),
                                    max_tok.span,
                                    "expected a non-negative integer",
                                )
                                .with_help("use `{m,n}` where both m and n are integers"),
                            )
                        })?,
                        _ => {
                            return Err(self.err(
                                Diagnostic::new(
                                    "E007",
                                    "expected integer or `}` after `,` in quantifier",
                                    max_tok.span,
                                    "expected upper bound or `}`",
                                )
                                .with_help("use `{m,n}` or `{m,}`"),
                            ));
                        }
                    };
                    if !matches!(self.peek().kind, TokenKind::RBrace) {
                        return Err(self.err(
                            Diagnostic::new(
                                "E007",
                                "unclosed quantifier `{`",
                                open.span.merge(max_tok.span),
                                "expected closing `}`",
                            )
                            .with_help("close the quantifier with `}`"),
                        ));
                    }
                    let close = self.advance();
                    if min > max {
                        return Err(self.err(
                            Diagnostic::new(
                                "E007",
                                format!("invalid quantifier range `{{{min},{max}}}` (min {min} > max {max})"),
                                open.span.merge(close.span),
                                "minimum count must be <= maximum count",
                            )
                            .with_help(format!("try `{{{max},{min}}}` instead")),
                        ));
                    }
                    return Ok(Some(Quantifier::range(min, Some(max))));
                }

                Err(self.err(
                    Diagnostic::new(
                        "E007",
                        "expected `}` or `,` inside quantifier",
                        self.peek().span,
                        "expected `}` or `,`",
                    )
                    .with_help("valid quantifier forms are `{n}`, `{m,n}`, and `{m,}`"),
                ))
            }
            _ => Ok(None),
        }
    }

    fn parse_trailing_anchors(&mut self) -> Result<Vec<FrameAnchor>, DslError> {
        let mut anchors = Vec::new();
        // A trailing anchor always binds to the term before it, also in `cat @top dog` and `-blur @center person`.
        // Write `-blur person @center` or `-blur, @center person` to put it on the person.
        while matches!(self.peek().kind, TokenKind::At) {
            let (anchor, _) = self.parse_single_anchor()?;
            anchors.push(anchor);
        }
        Ok(anchors)
    }

    fn parse_single_anchor(&mut self) -> Result<(FrameAnchor, Span), DslError> {
        let at_tok = self.advance();
        match &self.peek().kind {
            TokenKind::Ident(_) if !self.peek().preceded_by_ws => {
                let name_tok = self.advance();
                let TokenKind::Ident(region) = name_tok.kind else { unreachable!() };
                let full_span = at_tok.span.merge(name_tok.span);
                let Some(anchor) = FrameAnchor::parse(&region) else {
                    let valid = FrameAnchor::ALL
                        .iter()
                        .map(|a| format!("@{}", a.as_str()))
                        .collect::<Vec<_>>()
                        .join(", ");
                    return Err(self.err(
                        Diagnostic::new(
                            "E004",
                            format!("unknown frame anchor `@{region}`"),
                            full_span,
                            "unrecognized anchor region",
                        )
                        .with_help(format!("valid anchors are: {valid}")),
                    ));
                };
                Ok((anchor, full_span))
            }
            _ => Err(self.err(
                Diagnostic::new(
                    "E004",
                    "expected anchor region name after `@`",
                    at_tok.span,
                    "missing region name after `@`",
                )
                .with_help("try `@top`, `@bottom`, `@left`, `@right`, `@center`, `@top-left`, `@top-right`, `@bottom-left`, or `@bottom-right`"),
            )),
        }
    }
}
