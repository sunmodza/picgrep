//! Advice that the MCP server and the CLI give in the same way: which pack a failed query needs, and why a preferred
//! pack is not used.

use std::fs;

use picgrep_core::{Manifest, PicgrepConfig, PicgrepPaths, Role};
use picgrep_dsl::DslError;
use picgrep_engine::{advise_search, pack_for_term, pack_preferences, QueryPlanReport};
use picgrep_registry::PackageManager;

/// Words that no installed pack knows, a prefix that none has, and `text:` without an OCR pack.
const MISSING_PACK_CODES: [&str; 3] = ["E102", "E103", "E105"];

/// The message for a query that cannot be answered. If packs of a registry know what is missing, it names them
/// and not the much larger and less reliable `clip/open`. `install` is how the reader installs the pack with this id.
pub fn describe_query_error(
    error: &DslError,
    pm: &PackageManager,
    commercial_only: bool,
    install: impl Fn(&str) -> String,
) -> String {
    let lacks_pack = |code: &str| MISSING_PACK_CODES.contains(&code);
    if !error.diagnostics.iter().any(|d| lacks_pack(&d.code)) {
        return error.to_string();
    }
    let mut installed = pm.list_installed().unwrap_or_default();
    let mut available = pm.available_manifests().unwrap_or_default();
    // Plugins are templates that need a program of the user.
    available.retain(|m| !m.is_tier2());
    if commercial_only {
        installed.retain(|m| m.is_commercial_friendly());
        available.retain(|m| m.is_commercial_friendly());
    }

    let mut diagnostics = error.diagnostics.clone();
    for diagnostic in &mut diagnostics {
        let word = diagnostic.message.strip_prefix("unknown term `");
        let word = word.and_then(|rest| rest.split('`').next());
        if word.is_some_and(|word| pack_for_term(word, &available).is_some()) {
            diagnostic.help = None;
        }
    }
    let mut message = DslError::multiple(&error.source_query, diagnostics).to_string();
    let preferences = pack_preferences(&pm.load_config().unwrap_or_default());
    let report = advise_search(
        &error.source_query,
        &installed,
        &available,
        &[],
        &preferences,
    );
    for pack in report.map_or(Vec::new(), |report| report.missing_packs_to_install) {
        let how = install(&pack.id);
        // The diagnostic may say the same already.
        if !message.contains(&how) {
            let words = pack.matched_terms.join("`, `");
            message.push_str(&format!("help: `{}` knows `{words}`; {how}\n", pack.id));
        }
    }
    message
}

/// A line of `config.toml` about preferred packs that changes nothing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IgnoredPreference {
    /// What the line is about.
    role: Role,
    /// The pack that the user wants.
    wanted: String,
    pub message: String,
}

impl IgnoredPreference {
    /// Whether a search that uses these packs, given as role and id, would have used another one.
    pub fn matters_for<'a>(&self, used: impl IntoIterator<Item = (Role, &'a str)>) -> bool {
        let mut used = used.into_iter();
        used.any(|(role, id)| role == self.role && id != self.wanted)
    }
}

/// The settings `preferred_ocr` and `preferred_open_vocab` that have no effect: misspelled ones, those that stand below
/// a `[table]` and so belong to it, and those that name no pack in `usable`, given as role and id.
pub fn ignored_preferences<'a>(
    paths: &PicgrepPaths,
    config: &PicgrepConfig,
    usable: impl IntoIterator<Item = (Role, &'a str)>,
) -> Vec<IgnoredPreference> {
    let text = fs::read_to_string(paths.config_file()).unwrap_or_default();
    let mut ignored = ignored_lines(&text);
    let usable: Vec<(Role, &str)> = usable.into_iter().collect();
    for role in [Role::Ocr, Role::OpenVocab] {
        let Some(wanted) = config.preferred_package(role) else {
            continue;
        };
        if usable.contains(&(role, wanted)) {
            continue;
        }
        let others = usable.iter().filter(|(r, _)| *r == role);
        let ids: Vec<&str> = others.map(|(_, id)| *id).collect();
        let choice = match ids.as_slice() {
            [] => "there is none".to_string(),
            ids => format!("there is `{}`", ids.join("`, `")),
        };
        ignored.push(IgnoredPreference {
            role,
            wanted: wanted.to_string(),
            message: format!(
                "`{}` names `{wanted}`, which is not an installed {role} package ({choice}), so it has no effect",
                config_key(role)
            ),
        });
    }
    ignored
}

/// Adds the ignored settings that matter for a plan to its notes.
pub fn add_ignored_preferences(
    report: &mut QueryPlanReport,
    paths: &PicgrepPaths,
    config: &PicgrepConfig,
    usable: &[Manifest],
) {
    let usable = usable.iter().map(|m| (m.role, m.id.as_str()));
    for ignored in ignored_preferences(paths, config, usable) {
        let used = report.installed_packs_used.iter();
        let is_known = |note: &String| note.contains(&format!("names `{}`,", ignored.wanted));
        if ignored.matters_for(used.map(|pack| (pack.role, pack.id.as_str())))
            && !report.notes.iter().any(is_known)
        {
            report.notes.push(ignored.message);
        }
    }
}

fn config_key(role: Role) -> &'static str {
    match role {
        Role::Ocr => "preferred_ocr",
        _ => "preferred_open_vocab",
    }
}

/// Reads the lines themselves, because the parsed configuration drops unknown keys.
fn ignored_lines(config: &str) -> Vec<IgnoredPreference> {
    let mut ignored = Vec::new();
    let mut table = None;
    for (number, line) in config.lines().enumerate() {
        let line = line.trim_start_matches('\u{feff}').trim();
        if line.starts_with('[') {
            table = Some(line.split('#').next().unwrap_or(line).trim());
            continue;
        }
        let Some((key, value)) = line.split_once('=') else {
            continue;
        };
        let quotes = |c: char| c.is_whitespace() || c == '"' || c == '\'';
        let key = key.trim_matches(quotes);
        let lower = key.to_ascii_lowercase();
        if !lower.starts_with("prefer") {
            continue;
        }
        let role = if lower.contains("ocr") {
            Role::Ocr
        } else {
            Role::OpenVocab
        };
        let number = number + 1;
        let problem = match table {
            _ if key != config_key(role) => "is not a setting; the settings are `preferred_ocr` and `preferred_open_vocab`".to_string(),
            Some(table) => format!("has no effect below `{table}`; move the line to the top of the file, above the first `[`"),
            None => continue,
        };
        let value = value.split('#').next().unwrap_or_default();
        ignored.push(IgnoredPreference {
            role,
            wanted: value.trim_matches(quotes).to_string(),
            message: format!("`{key}` in line {number} of config.toml {problem}"),
        });
    }
    ignored
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ignored(config: &str, usable: &[(Role, &str)]) -> Vec<String> {
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path());
        fs::write(paths.config_file(), config).unwrap();
        let parsed = PicgrepConfig::load(&paths.config_file()).unwrap();
        let ignored = ignored_preferences(&paths, &parsed, usable.iter().copied());
        ignored.into_iter().map(|i| i.message).collect()
    }

    const PACKS: [(Role, &str); 3] = [
        (Role::Ocr, "ocr/english"),
        (Role::Ocr, "ocr/rapid"),
        (Role::OpenVocab, "clip/siglip2"),
    ];

    #[test]
    fn preferences_that_work_give_no_message() {
        for config in [
            "",
            "batch_size = 4\n",
            "# preferred_ocr = \"x/y\"\npreferred_ocr = \"ocr/rapid\" # fast\n\n[trusted_plugins]\n",
            "preferred_open_vocab = 'clip/siglip2'\n[[registries]]\nname = \"a\"\nurl = \"b\"\n",
            "preferred_ocr = \"\"\n",
        ] {
            assert_eq!(ignored(config, &PACKS), [""; 0], "{config}");
        }
    }

    #[test]
    fn preferences_without_effect_are_explained() {
        let misplaced = "[[registries]] # mine\nname = \"a\"\nurl = \"b\"\npreferred_open_vocab = \"clip/siglip2\"\n\n[trusted_plugins]\npreferred_ocr = \"ocr/rapid\"\n";
        let found = ignored(misplaced, &PACKS);
        assert_eq!(found.len(), 2, "{found:?}");
        assert!(found[0].contains("line 4") && found[0].contains("`[[registries]]`"));
        assert!(found[1].contains("line 7") && found[1].contains("`[trusted_plugins]`"));

        for (config, expected) in [
            (
                "preferred_open_vocb = \"clip/siglip2\"\n",
                "`preferred_open_vocb` in line 1",
            ),
            (
                "preferred-ocr = \"ocr/rapid\"\n",
                "`preferred-ocr` in line 1",
            ),
            (
                "preferred_ocr = \"ocr/rapd\"\n",
                "`ocr/english`, `ocr/rapid`",
            ),
            // The role does not fit.
            (
                "preferred_ocr = \"clip/siglip2\"\n",
                "`ocr/english`, `ocr/rapid`",
            ),
        ] {
            let found = ignored(config, &PACKS);
            assert_eq!(found.len(), 1, "{found:?}");
            assert!(found[0].contains(expected), "{found:?}");
        }
        let found = ignored("preferred_ocr = \"ocr/rapid\"\n", &[]);
        assert!(found[0].contains("there is none"), "{found:?}");
    }

    #[test]
    fn a_preference_matters_only_for_searches_that_use_another_pack() {
        let ignored = ignored_lines("[trusted_plugins]\npreferred_ocr = \"ocr/rapid\"\n");
        assert!(ignored[0].matters_for([(Role::Ocr, "ocr/english")]));
        assert!(!ignored[0].matters_for([(Role::Ocr, "ocr/rapid")]));
        assert!(!ignored[0].matters_for([(Role::Detector, "yolo/coco")]));
    }
}
