//! Advice that the MCP server and the CLI give in the same way: which pack a failed query needs, and why a preferred
//! pack is not used.

use std::fs;

use picgrep_core::{Manifest, PicgrepConfig, PicgrepPaths, Role};
use picgrep_dsl::{enriches_crops, Diagnostic, DslError};
use picgrep_engine::{advise_search, pack_for_term, pack_preferences, QueryPlanReport};
use picgrep_registry::PackageManager;

/// The message for a query that cannot be answered. If packs of a registry know what is missing, it names them
/// and not the much larger and less reliable `clip/open`. `install` is how the reader installs the pack with this id.
pub fn describe_query_error(
    error: &DslError,
    pm: &PackageManager,
    commercial_only: bool,
    install: impl Fn(&str) -> String,
) -> String {
    let mut installed = pm.list_installed().unwrap_or_default();
    let mut available = pm.available_manifests().unwrap_or_default();
    // Plugins are templates that need a program of the user.
    available.retain(|m| !m.is_tier2());
    if commercial_only {
        installed.retain(|m| m.is_commercial_friendly());
        available.retain(|m| m.is_commercial_friendly());
    }
    let gaps = error.diagnostics.iter();
    let gaps = gaps.map(|d| Gap::of(d, &error.source_query, &available));
    let gaps: Vec<Option<Gap>> = gaps.collect();
    if gaps.iter().all(Option::is_none) {
        return error.to_string();
    }

    let preferences = pack_preferences(&pm.load_config().unwrap_or_default());
    let report = advise_search(
        &error.source_query,
        &installed,
        &available,
        &[],
        &preferences,
    );
    let needed = report.map_or(Vec::new(), |report| report.missing_packs_to_install);
    let needed = needed.iter().map(|pack| pack.id.as_str());

    let mut diagnostics = error.diagnostics.clone();
    let mut advice = String::new();
    for pack in needed.filter_map(|id| available.iter().find(|m| m.id == id)) {
        let mut words: Vec<String> = Vec::new();
        for (gap, diagnostic) in gaps.iter().zip(&mut diagnostics) {
            let closed = gap.as_ref().map_or(Vec::new(), |gap| gap.closed_by(pack));
            if !closed.is_empty() {
                // This pack is the better advice.
                diagnostic.help = None;
            }
            for word in closed {
                if !words.contains(&word) {
                    words.push(word);
                }
            }
        }
        // The advisor also looks for words behind a prefix that no pack has. They would not help.
        if !words.is_empty() {
            let is_prefix = words.iter().all(|word| word.ends_with(':'));
            let verb = if is_prefix { "provides" } else { "knows" };
            let (words, how) = (words.join("`, `"), install(&pack.id));
            advice.push_str(&format!("help: `{}` {verb} `{words}`; {how}\n", pack.id));
        }
    }
    DslError::multiple(&error.source_query, diagnostics).to_string() + &advice
}

/// What a query needs and no installed pack has.
enum Gap {
    /// `text:` or `clip:`, which any pack of this role can answer.
    Role(Role, &'static str),
    Word(String),
    /// The namespace of a pack and the words behind it.
    InNamespace(String, Vec<String>),
    /// A term whose prefix is an attribute such as `smiling`.
    WithAttribute(Vec<String>),
}

impl Gap {
    /// `None` if none of the `available` packs can help.
    fn of(diagnostic: &Diagnostic, query: &str, available: &[Manifest]) -> Option<Self> {
        let message = &diagnostic.message;
        let quoted = |start: &str| message.strip_prefix(start)?.split('`').next();
        match diagnostic.code.as_str() {
            "E102" => Some(Self::Role(Role::Ocr, "text:")),
            "E105" if message.starts_with("open-vocabulary query") => {
                Some(Self::Role(Role::OpenVocab, "clip:"))
            }
            "E105" if message.starts_with("unknown term") => {
                Some(Self::Word(quoted("unknown term `")?.to_string()))
            }
            "E103" | "E105" => {
                let prefix = quoted("unknown namespace or attribute `")
                    .or_else(|| quoted("package namespace `"))?;
                let words = words_of(diagnostic, query);
                if available.iter().any(|m| is_in_namespace(m, prefix)) {
                    let words = words.into_iter().filter(|word| word != prefix);
                    Some(Self::InNamespace(prefix.to_string(), words.collect()))
                } else if available
                    .iter()
                    .any(|m| enriches_crops(m) && knows(m, prefix))
                {
                    Some(Self::WithAttribute(words))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// The words of the query that `pack` adds. None if the query would fail in the same way with it.
    fn closed_by(&self, pack: &Manifest) -> Vec<String> {
        let known = |words: &[String]| -> Vec<String> {
            words.iter().filter(|w| knows(pack, w)).cloned().collect()
        };
        match self {
            Self::Role(role, prefix) if pack.role == *role => vec![prefix.to_string()],
            Self::Word(word) => known(std::slice::from_ref(word)),
            Self::InNamespace(prefix, words) if is_in_namespace(pack, prefix) => {
                let words = known(words).into_iter();
                words.map(|word| format!("{prefix}:{word}")).collect()
            }
            Self::WithAttribute(words) => known(words),
            _ => Vec::new(),
        }
    }
}

fn knows(pack: &Manifest, word: &str) -> bool {
    pack_for_term(word, std::slice::from_ref(pack)).is_some()
}

fn is_in_namespace(pack: &Manifest, prefix: &str) -> bool {
    pack.namespace().eq_ignore_ascii_case(prefix) || pack.id == prefix
}

/// The words of a term such as `smiling:person~0.5`.
fn words_of(diagnostic: &Diagnostic, query: &str) -> Vec<String> {
    let term = query.get(diagnostic.span.start..diagnostic.span.end);
    let is_word = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-');
    let words = term.unwrap_or_default().split(':').map(str::trim_start);
    let words = words.map(|w| w.split(|c| !is_word(c)).next().unwrap_or_default());
    words
        .filter(|w| !w.is_empty())
        .map(str::to_string)
        .collect()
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
/// a `[table]` and so belong to it, and those that name no pack in `installed`, or with `commercial_only` one whose
/// license does not allow commercial use.
pub fn ignored_preferences(
    paths: &PicgrepPaths,
    config: &PicgrepConfig,
    installed: &[Manifest],
    commercial_only: bool,
) -> Vec<IgnoredPreference> {
    let text = fs::read_to_string(paths.config_file()).unwrap_or_default();
    let mut ignored = ignored_lines(&text);
    let is_usable = |m: &Manifest| !commercial_only || m.is_commercial_friendly();
    for role in [Role::Ocr, Role::OpenVocab] {
        let Some(wanted) = config.preferred_package(role) else {
            continue;
        };
        let packs = installed.iter().filter(|m| m.role == role);
        let problem = match packs.clone().find(|m| m.id == wanted) {
            Some(pack) if is_usable(pack) => continue,
            Some(pack) => format!(
                "whose license {} `--commercial-only` leaves out",
                pack.license
            ),
            None => format!("which is not an installed {role} package"),
        };
        let ids: Vec<&str> = packs
            .filter(|m| is_usable(m))
            .map(|m| m.id.as_str())
            .collect();
        let choice = match ids.as_slice() {
            [] => "there is none".to_string(),
            ids => format!("there is `{}`", ids.join("`, `")),
        };
        ignored.push(IgnoredPreference {
            role,
            wanted: wanted.to_string(),
            message: format!(
                "`{}` names `{wanted}`, {problem} ({choice}), so it has no effect",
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
    installed: &[Manifest],
    commercial_only: bool,
) {
    for ignored in ignored_preferences(paths, config, installed, commercial_only) {
        let used = report.installed_packs_used.iter();
        if ignored.matters_for(used.map(|pack| (pack.role, pack.id.as_str()))) {
            // The planner only sees the packs that it may use, so it can have a less exact note.
            let same = format!("` names `{}`, ", ignored.wanted);
            report.notes.retain(|note| !note.contains(&same));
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
    use picgrep_dsl::compile_query_with;
    use picgrep_registry::starter::load_embedded_manifests;

    use super::*;

    fn packs(ids: &[&str]) -> Vec<Manifest> {
        let mut packs = load_embedded_manifests();
        packs.retain(|pack| ids.contains(&pack.id.as_str()));
        packs
    }

    fn ignored(config: &str, installed: &[&str]) -> Vec<String> {
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path());
        fs::write(paths.config_file(), config).unwrap();
        let parsed = PicgrepConfig::load(&paths.config_file()).unwrap();
        let ignored = ignored_preferences(&paths, &parsed, &packs(installed), false);
        ignored.into_iter().map(|i| i.message).collect()
    }

    #[test]
    fn only_packs_that_solve_the_problem_are_named_and_each_once() {
        let tmp = tempfile::tempdir().unwrap();
        let pm = PackageManager::new(PicgrepPaths::from_root(tmp.path())).unwrap();
        for (query, expected) in [
            ("cat", &["`yolo/coco` knows `cat`; get yolo/coco"][..]),
            (
                "text:\"hi\"",
                &["`ocr/rapid` provides `text:`; get ocr/rapid"],
            ),
            (
                "clip:\"hi\"",
                &["`clip/open` provides `clip:`; get clip/open"],
            ),
            // The words as they stand in the query.
            (
                "smiling:person~0.5",
                &[
                    "`yolo/coco` knows `person`; get yolo/coco",
                    "`face/emotion` knows `smiling`; get face/emotion",
                ],
            ),
            (
                "yolo:cat on sofa",
                &["`yolo/coco` knows `yolo:cat`, `sofa`; get yolo/coco"],
            ),
            // `cat` is known, but these queries would fail with its pack, too.
            ("nope:cat", &[]),
            ("nope:\"a cat\"", &[]),
            ("ocr:cat", &[]),
            ("nope:cat dog", &["`yolo/coco` knows `dog`; get yolo/coco"]),
        ] {
            let error = compile_query_with(query, &[], &Default::default()).unwrap_err();
            let text = describe_query_error(&error, &pm, false, |id| format!("get {id}"));
            let advice = text.lines().filter_map(|line| line.strip_prefix("help: "));
            let advice: Vec<&str> = advice.collect();
            assert_eq!(advice, expected, "{text}");
            let others = text.matches("= help: ").count();
            let unsolved = error.diagnostics.iter();
            let unsolved =
                unsolved.filter(|d| d.message.contains("`nope`") || d.message.contains("`ocr`"));
            assert_eq!(others, unsolved.count(), "{text}");
        }
    }

    const PACKS: [&str; 3] = ["ocr/english", "ocr/rapid", "clip/siglip2"];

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
    fn a_preferred_pack_that_the_license_excludes_is_not_called_missing() {
        let tmp = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(tmp.path());
        let config = PicgrepConfig {
            preferred_ocr: Some("ocr/english".into()),
            ..Default::default()
        };
        let mut installed = packs(&PACKS);
        let preferred = installed.iter_mut().find(|m| m.id == "ocr/english");
        let preferred = preferred.unwrap();
        preferred.license = "CC-BY-NC-4.0".into();
        preferred.commercial_use = Some(false);

        let ignored = |commercial_only| {
            let ignored = ignored_preferences(&paths, &config, &installed, commercial_only);
            ignored.into_iter().map(|i| i.message).collect::<Vec<_>>()
        };
        assert_eq!(ignored(false), [""; 0]);
        assert_eq!(
            ignored(true),
            ["`preferred_ocr` names `ocr/english`, whose license CC-BY-NC-4.0 `--commercial-only` leaves out (there is `ocr/rapid`), so it has no effect"]
        );
    }

    #[test]
    fn a_preference_matters_only_for_searches_that_use_another_pack() {
        let ignored = ignored_lines("[trusted_plugins]\npreferred_ocr = \"ocr/rapid\"\n");
        assert!(ignored[0].matters_for([(Role::Ocr, "ocr/english")]));
        assert!(!ignored[0].matters_for([(Role::Ocr, "ocr/rapid")]));
        assert!(!ignored[0].matters_for([(Role::Detector, "yolo/coco")]));
    }
}
