//! Checks for names that end up in a file path: package ids, registry names and pack files.

use crate::error::CoreError;

const MAX_SEGMENT_LEN: usize = 64;

/// Checks a package id (`yolo/coco`) or bundle id (`bundle/starter`): exactly two segments that
/// each pass [`validate_name_segment`]. Call it before an id is used to read, write or delete files.
pub fn validate_package_id(id: &str) -> Result<(), CoreError> {
    let reason = match id.split_once('/') {
        Some((namespace, name)) if !name.contains('/') => {
            segment_problem(namespace).or_else(|| segment_problem(name))
        }
        _ => Some("expected exactly two parts, `<namespace>/<name>`"),
    };
    match reason {
        Some(reason) => Err(CoreError::InvalidName(format!(
            "invalid package id `{}`: {reason}",
            id.escape_debug()
        ))),
        None => Ok(()),
    }
}

/// Checks one path segment chosen by a user or a manifest, such as a registry name.
pub fn validate_name_segment(name: &str) -> Result<(), CoreError> {
    match segment_problem(name) {
        Some(reason) => Err(CoreError::InvalidName(format!(
            "invalid name `{}`: {reason}",
            name.escape_debug()
        ))),
        None => Ok(()),
    }
}

/// Checks that `name` is a plain file name on every platform, so joining it to a folder stays there.
pub fn validate_file_name(name: &str) -> Result<(), CoreError> {
    let problem = component_problem(name).or_else(|| {
        name.contains("..")
            .then_some("`..` is not allowed in a name")
    });
    match problem {
        Some(reason) => Err(CoreError::InvalidName(format!(
            "invalid file name `{}`: {reason}",
            name.escape_debug()
        ))),
        None => Ok(()),
    }
}

/// Releases up to v0.3.6 accepted ids with spaces, other scripts or more segments. They are not
/// valid any more, but their folders are safe to name and must stay removable.
pub(crate) fn stays_inside_packages_dir(id: &str) -> bool {
    names_nested_folder(id, cfg!(windows))
}

/// Names such as `aux` or `v1:2` are special on Windows only. Elsewhere they are ordinary folders
/// that an old release may have created.
fn names_nested_folder(id: &str, windows: bool) -> bool {
    let is_safe = |part: &str| {
        if windows {
            component_problem(part).is_none()
        } else {
            !matches!(part, "" | "." | "..")
                && !part.contains(|c: char| c == '\\' || c.is_control())
        }
    };
    id.contains('/') && id.split('/').all(is_safe)
}

fn segment_problem(segment: &str) -> Option<&'static str> {
    component_problem(segment).or_else(|| {
        let allowed = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-');
        if segment.len() > MAX_SEGMENT_LEN {
            Some("each part may have at most 64 characters")
        } else if !segment.chars().all(allowed) {
            Some("only ASCII letters, digits, `.`, `_` and `-` are allowed")
        } else if !segment.starts_with(|c: char| c.is_ascii_alphanumeric()) {
            Some("each part must start with a letter or a digit")
        } else if segment.contains("..") {
            Some("`..` is not allowed in a name")
        } else {
            None
        }
    })
}

/// The rules every path component must meet to name something directly inside its parent folder.
/// Windows resolves `C:x` against another folder, drops trailing dots and spaces, and opens devices
/// for names such as `NUL.txt`. A pack is shared between platforms, so the rules apply on all of them.
fn component_problem(component: &str) -> Option<&'static str> {
    if component.is_empty() {
        Some("a name must not be empty")
    } else if component.contains(['/', '\\', ':']) {
        Some("`/`, `\\` and `:` are not allowed in a name")
    } else if component.chars().any(char::is_control) {
        Some("control characters are not allowed in a name")
    } else if component.ends_with(['.', ' ']) {
        Some("a name must not end with a dot or a space")
    } else if is_windows_device(component) {
        Some("this name is reserved on Windows")
    } else {
        None
    }
}

fn is_windows_device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end();
    let stem = stem.to_ascii_uppercase();
    if matches!(
        stem.as_str(),
        "CON" | "PRN" | "AUX" | "NUL" | "CONIN$" | "CONOUT$"
    ) {
        return true;
    }
    let port = stem.strip_prefix("COM").or(stem.strip_prefix("LPT"));
    port.is_some_and(|n| {
        let mut chars = n.chars();
        let digit = matches!(
            chars.next(),
            Some('0'..='9' | '\u{b9}' | '\u{b2}' | '\u{b3}')
        );
        digit && chars.next().is_none()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn package_ids_that_could_leave_their_folder_are_rejected() {
        let long = format!("a/{}", "b".repeat(65));
        for id in [
            "",
            "a",
            "/",
            "/a",
            "a/",
            "a//b",
            "/a/b",
            "a/b/c",
            "../..",
            "../x",
            "../../x",
            "a/..",
            "a/../b",
            "a/.",
            "./.",
            "a/...",
            "C:/x",
            "C:/x/y",
            "a/C:",
            "a\\b/c",
            "a\\..\\b",
            "a/b.",
            "a/b ",
            "a/ b",
            "a/.b",
            "a/-b",
            "a/b..c",
            "a/my helmet",
            "a/b\n",
            "a/b\0",
            "a/NUL",
            "con/a",
            "a/com1.v2",
            "a/é",
            &long,
        ] {
            let err = validate_package_id(id).expect_err(id);
            assert!(matches!(err, CoreError::InvalidName(_)), "{id:?}");
        }
    }

    #[test]
    fn an_id_with_the_wrong_number_of_parts_says_so() {
        for id in ["a", "my/a/b", "/a/b"] {
            let message = validate_package_id(id).unwrap_err().to_string();
            assert!(
                message.contains("exactly two parts, `<namespace>/<name>`"),
                "{message}"
            );
        }
    }

    #[test]
    fn old_folders_stay_removable_where_their_name_is_harmless() {
        for id in ["my/Hard Hat", "my/a/b", "yolo/coco"] {
            assert!(names_nested_folder(id, true), "{id:?}");
            assert!(names_nested_folder(id, false), "{id:?}");
        }
        for id in ["my/aux", "my/con", "my/v1:2", "C:/x", "a/...", "a/b "] {
            assert!(!names_nested_folder(id, true), "{id:?}");
            assert!(names_nested_folder(id, false), "{id:?}");
        }
        for id in [
            "", "a", "/a", "a/", "a//b", "a/.", "a/..", "../a", "a/../b", "a/b\\c", "a/b\0",
        ] {
            assert!(!names_nested_folder(id, true), "{id:?}");
            assert!(!names_nested_folder(id, false), "{id:?}");
        }
    }

    #[test]
    fn ordinary_package_ids_are_accepted() {
        let longest = format!("a/{}", "b".repeat(64));
        for id in [
            "yolo/coco",
            "yolo/coco-nano",
            "my/helmet_v2.1",
            "bundle/vision-pro",
            "A/1",
            "my/console",
            "my/com10",
            &longest,
        ] {
            validate_package_id(id).unwrap();
        }
    }

    #[test]
    fn registry_names_are_single_segments() {
        for name in ["acme", "my-registry_2"] {
            validate_name_segment(name).unwrap();
        }
        for name in ["", ".", "..", "C:", "a/b", "a\\b", "nul"] {
            assert!(validate_name_segment(name).is_err(), "{name:?}");
        }
    }

    #[test]
    fn file_names_must_be_plain() {
        for name in [
            "model.onnx",
            "my model (1).onnx",
            "หมวก.onnx",
            ".vocab",
            "a?b",
        ] {
            validate_file_name(name).unwrap();
        }
        for name in [
            "",
            ".",
            "..",
            "a..b",
            "a/b",
            "a\\b",
            "C:x",
            "file:stream",
            "x.",
            "x ",
            "a\tb",
            "NUL",
            "nul.txt",
            "Lpt1 .bin",
            "COM\u{b9}",
            "conin$",
        ] {
            assert!(validate_file_name(name).is_err(), "{name:?}");
        }
    }
}
