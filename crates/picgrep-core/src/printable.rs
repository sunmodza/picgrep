//! File names and manifests can hold any character. On a terminal some of them would move the cursor, change colors
//! or hide lines, so messages for people replace them.

use std::borrow::Cow;

/// Replaces control characters, but keeps line breaks.
pub fn without_controls(text: &str) -> Cow<'_, str> {
    replace_controls(text, |c| c == '\n')
}

/// The text on one line, so that a file name or a manifest cannot pretend to be another message.
pub fn one_line(text: &str) -> Cow<'_, str> {
    replace_controls(text.trim_end(), |_| false)
}

fn replace_controls(text: &str, keep: impl Fn(char) -> bool) -> Cow<'_, str> {
    if !text.chars().any(|c| c.is_control() && !keep(c)) {
        return Cow::Borrowed(text);
    }
    let replace = |c: char| match c {
        c if !c.is_control() || keep(c) => c,
        '\n' | '\r' | '\t' => ' ',
        _ => char::REPLACEMENT_CHARACTER,
    };
    Cow::Owned(text.chars().map(replace).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn manifest_text_cannot_control_the_terminal() {
        let hostile = "red\x1b]0;TITLE\x07\x1b[31m\u{9b}2J\x7f\nfake/pack v1.0.0\n";
        let shown = one_line(hostile);
        assert!(!shown.chars().any(char::is_control), "{shown:?}");
        assert!(shown.starts_with("red\u{fffd}]0;TITLE"));
        assert!(shown.ends_with("fake/pack v1.0.0"));
        assert_eq!(without_controls("a\x1b[2J\nb"), "a\u{fffd}[2J\nb");
        assert!(matches!(one_line("Grün und blau"), Cow::Borrowed(_)));
    }
}
