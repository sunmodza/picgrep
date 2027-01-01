//! `picgrep <QUERY> [PATHS]` and `picgrep --similar <IMAGE>`.

use std::io::{self, IsTerminal, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{offline_mode, Manifest, PicgrepPaths};
use picgrep_dsl::{compile_query_with, PackPreferences, ScopeNote};
use picgrep_engine::{
    check_contact_sheet, generate_contact_sheet, guessed_words, missing_paths, needed_built_in,
    needed_packs, pack_for_term, pack_preferences, rank_records, ContactSheetOptions, EngineError,
    ExitCode, MatchRecord, SearchEngine, SearchOptions, STARTER_PACKS,
};
use picgrep_mcp::advice::{describe_query_error, ignored_preferences};
use picgrep_registry::starter::{built_in_packs, load_embedded_manifests, BUILT_IN_PACKS};
use picgrep_registry::{InstallOptions, PackageManager, PackageSource, RegistryError};
use picgrep_runners::{compute_visual_embedding, decode_image_file_with_limit};
use picgrep_tui::InteractiveOptions;

use crate::input::{self, FirstArgument};
use crate::output::{self, errln, outln};
use crate::Cli;

/// How many results `--similar` lists without `--top` and `--limit`.
const DEFAULT_TOP: usize = 10;

fn failed(e: impl std::fmt::Display) -> String {
    format!("picgrep: {e}")
}

/// An error is the complete message for stderr.
pub fn run(cli: &Cli, paths: &PicgrepPaths) -> Result<ExitCode, String> {
    let mut opts = search_options(cli)?;
    if let Some(sheet) = &cli.contact_sheet {
        check_contact_sheet(sheet, &ContactSheetOptions::default()).map_err(failed)?;
        opts.output_path = Some(sheet.clone());
    }
    if let (Some(sheet), Some(reference)) = (&cli.contact_sheet, &cli.similar) {
        // The engine protects only the searched photos, and this one can lie outside of them.
        if is_same_file(sheet, reference) {
            return Err(failed(format!(
                "`{}` is the --similar reference image; choose another output file for --contact-sheet",
                sheet.display()
            )));
        }
    }
    let Some(reference) = &cli.similar else {
        let query = cli.query.as_deref().ok_or(
            "picgrep: missing <QUERY> (try `picgrep --help`, `picgrep --similar <img.jpg>`, or `picgrep -i`)",
        )?;
        return run_query(query, cli, opts, paths);
    };

    let image = decode_image_file_with_limit(reference, opts.max_megapixels).map_err(|e| {
        failed(format!(
            "cannot decode --similar reference image `{}`: {e}",
            reference.display()
        ))
    })?;
    opts.similarity_ref = Some(compute_visual_embedding(&image));

    let Some(first) = &cli.query else {
        return run_similar(Vec::new(), cli, opts, paths);
    };
    let is_known_query = || is_known_query(first, cli, paths);
    match input::classify_first_argument(first, !cli.paths.is_empty(), is_known_query) {
        FirstArgument::Path => {
            let mut all = vec![PathBuf::from(first)];
            all.extend(cli.paths.iter().cloned());
            run_similar(all, cli, opts, paths)
        }
        FirstArgument::Query => {
            if PathBuf::from(first).exists() {
                errln!("note: `{first}` is taken as the query; write `./{first}` to search the file or folder");
            }
            run_query(first, cli, opts, paths)
        }
    }
}

/// Whether both paths lead to one existing file, however they are written.
fn is_same_file(a: &Path, b: &Path) -> bool {
    matches!((a.canonicalize(), b.canonicalize()), (Ok(a), Ok(b)) if a == b)
}

/// `picgrep -i`. The TUI covers stderr, so a missing path has to be reported before it starts.
pub fn run_interactive(cli: &Cli, paths: PicgrepPaths) -> Result<ExitCode, String> {
    if let Some(missing) = missing_paths(&cli.paths).first() {
        return Err(failed(format!(
            "{}: No such file or directory",
            missing.display()
        )));
    }
    let options = InteractiveOptions {
        query: cli.query.clone(),
        paths: cli.paths.clone(),
        commercial_only: cli.commercial_only,
        search: SearchOptions {
            limit: cli.limit,
            ..search_options(cli)?
        },
    };
    warn_about_preferences(&paths, cli.commercial_only);
    picgrep_tui::run_interactive_with(paths, options).map_err(failed)?;
    Ok(ExitCode::Match)
}

/// The screen of the interactive mode has no place for these, so they stay in the terminal behind it.
fn warn_about_preferences(paths: &PicgrepPaths, commercial_only: bool) {
    // The interactive mode reports what fails here.
    let Ok(pm) = PackageManager::new(paths.clone()) else {
        return;
    };
    if let (Ok(config), Ok(installed)) = (pm.load_config(), pm.list_installed()) {
        for ignored in ignored_preferences(paths, &config, &installed, commercial_only) {
            errln!("warning: {}", ignored.message);
        }
    }
}

/// The options that apply to every kind of search.
fn search_options(cli: &Cli) -> Result<SearchOptions, String> {
    Ok(SearchOptions {
        recursive: cli.recursive,
        invert_match: cli.invert_match,
        no_cache: cli.no_cache,
        explain: cli.explain,
        exclude_patterns: cli.exclude.clone(),
        max_megapixels: parse_max_megapixels(&cli.max_image_megapixels).map_err(failed)?,
        ..Default::default()
    })
}

pub fn parse_max_megapixels(raw: &str) -> Result<Option<f64>, String> {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() || trimmed == "none" || trimmed == "off" || trimmed == "0" {
        return Ok(None);
    }
    let val: f64 = trimmed.parse().map_err(|_| {
        format!("invalid --max-image-megapixels value `{raw}` (use a number or `none`)")
    })?;
    if !val.is_finite() || val < 0.0 {
        return Err(format!("invalid --max-image-megapixels value `{raw}`"));
    }
    if val == 0.0 {
        Ok(None)
    } else {
        Ok(Some(val))
    }
}

/// Image-to-image search without a query. It needs no packs.
fn run_similar(
    search_paths: Vec<PathBuf>,
    cli: &Cli,
    mut opts: SearchOptions,
    paths: &PicgrepPaths,
) -> Result<ExitCode, String> {
    if cli.invert_match {
        return Err(failed(
            "`-v` needs a query; `--similar` alone ranks every image",
        ));
    }
    let reference = opts.similarity_ref.take().unwrap_or_default();
    let keep = ranked_count(cli, cli.top.into_iter().chain(cli.limit).min());
    opts.limit = (keep == 0).then_some(0);
    let input = input::search_input(&search_paths).map_err(failed)?;
    let (mut records, scanned, skipped) = SearchEngine::for_similarity(paths, opts.no_cache)
        .and_then(|engine| engine.execute_similarity_only(&reference, input, &opts))
        .map_err(failed)?;
    rank_records(&mut records, keep);
    show_ranked(&records, cli);
    if cli.explain {
        errln!("Execution Summary:\n  scanned: {scanned} | corrupt skipped: {skipped}");
    }
    write_contact_sheet(&records, cli)?;
    Ok(search_exit_code(!records.is_empty(), &opts))
}

/// How many ranked results to keep. `-c` alone counts all of them.
fn ranked_count(cli: &Cli, requested: Option<usize>) -> usize {
    if cli.count && cli.top.is_none() && cli.limit.is_none() {
        usize::MAX
    } else {
        requested.unwrap_or(DEFAULT_TOP)
    }
}

fn run_query(
    query: &str,
    cli: &Cli,
    mut opts: SearchOptions,
    paths: &PicgrepPaths,
) -> Result<ExitCode, String> {
    let pm = PackageManager::new(paths.clone()).map_err(failed)?;
    let mut config = pm.load_config().map_err(failed)?;
    let preferences = pack_preferences(&config);

    // In a home that cannot be written, searches still work.
    let _ = pm.set_up_new_home();
    let mut manifests = installed_manifests(&pm, cli)?;
    if !auto_install_disabled(cli) {
        let needed = missing_starter_packs(query, &manifests, &preferences);
        if auto_install(&needed, cli, &pm) {
            manifests = installed_manifests(&pm, cli)?;
        }
    }

    let cache = if cli.no_cache {
        CacheStore::open_in_memory()
    } else {
        CacheStore::open_or_recreate(&paths.cache_db())
    };
    let cache = Arc::new(cache.map_err(failed)?);
    // All of them: a pack that `--commercial-only` leaves out is not missing.
    let installed = pm.list_installed().map_err(failed)?;
    let ignored_preferences = ignored_preferences(paths, &config, &installed, cli.commercial_only);
    if cli.commercial_only {
        // The engine does not see this pack and would call it missing.
        let is_left_out = |id: &mut String| {
            let mut packs = installed.iter();
            packs.any(|m| m.id == id.trim() && !m.is_commercial_friendly())
        };
        config.preferred_ocr.take_if(is_left_out);
        config.preferred_open_vocab.take_if(is_left_out);
    }
    let engine = SearchEngine::from_installed(manifests, paths, &config, cache).map_err(failed)?;
    // Before stdin is read: a mistake in the query should not wait for the paths.
    let (resolved, plan) = engine
        .plan_query(query)
        .map_err(|e| query_error(&e, cli, &pm))?;
    suggest_packs(&resolved.notes, cli, &pm);
    for ignored in ignored_preferences {
        let used = resolved.requirements.iter();
        if ignored.matters_for(used.map(|pack| (pack.role, pack.package_id.as_str()))) {
            errln!("warning: {}", ignored.message);
        }
    }

    // `--explain` without paths on a terminal only shows the plan.
    if cli.explain && cli.paths.is_empty() && !input::reads_stdin(&cli.paths) {
        outln!("{}", plan.format_dry_run().trim_end_matches('\n'));
        return Ok(ExitCode::Match);
    }
    let input = input::search_input(&cli.paths).map_err(failed)?;

    let keep = opts
        .set_result_limits(&resolved, cli.top, cli.limit)
        .map(|keep| ranked_count(cli, Some(keep)));
    let collects = cli.json || cli.contact_sheet.is_some() || keep.is_some();
    let prints_at_once = keep.is_none() && !cli.count && !cli.json;
    let is_terminal = io::stdout().is_terminal();
    let nobody_reads = Arc::new(AtomicBool::new(false));
    opts.cancel = Some(Arc::clone(&nobody_reads));
    let mut records: Vec<MatchRecord> = Vec::new();
    let searched = engine.execute(query, input, &opts, |record| {
        if collects {
            records.push(record.clone());
        }
        if prints_at_once {
            output::print_with(|out| write_record(out, record, cli, is_terminal));
            // A contact sheet needs the other matches.
            let stops = !output::is_open() && cli.contact_sheet.is_none();
            nobody_reads.store(stops, Ordering::Relaxed);
        }
    });
    let summary = match searched {
        // Something was found, or nothing would have been printed.
        Err(EngineError::Cancelled) => return Ok(search_exit_code(true, &opts)),
        searched => searched.map_err(|e| query_error(&e, cli, &pm))?,
    };

    let has_matches = match keep {
        Some(keep) => {
            rank_records(&mut records, keep);
            show_ranked(&records, cli);
            !records.is_empty()
        }
        None => {
            if cli.count {
                outln!("{}", summary.total_matched);
            } else if cli.json {
                output::print_json(&records);
            }
            summary.total_matched > 0
        }
    };
    if cli.explain {
        errln!("{}", summary.format_explain().trim_end_matches('\n'));
    }
    write_contact_sheet(&records, cli)?;
    Ok(search_exit_code(has_matches, &opts))
}

/// A path that does not exist is an error, although the others were searched. Its message is already on stderr.
fn search_exit_code(has_matches: bool, opts: &SearchOptions) -> ExitCode {
    if !opts.warnings.missing_paths().is_empty() {
        ExitCode::Error
    } else if has_matches {
        ExitCode::Match
    } else {
        ExitCode::NoMatch
    }
}

fn query_error(e: &EngineError, cli: &Cli, pm: &PackageManager) -> String {
    let EngineError::Dsl(dsl) = e else {
        return failed(e);
    };
    let install = |id: &str| format!("install it with `picgrep install {id}`");
    let mut message = describe_query_error(dsl, pm, cli.commercial_only, install);
    if auto_install_disabled(cli) && (message.contains("E102") || message.contains("E105")) {
        message.push_str(
            "\npicgrep: offline/sandbox note: automatic model downloads are disabled (`PICGREP_OFFLINE=1` / `--no-auto-install`). Run `picgrep setup` once with network access to preload weights, or use zero-ML offline filters (`-blur`, `-dark`, `red`/`blue`, `landscape`, `hd`, `--similar <img.jpg>`).",
        );
    }
    message
}

fn show_ranked(records: &[MatchRecord], cli: &Cli) {
    if cli.count {
        outln!("{}", records.len());
    } else if cli.json {
        output::print_json(records);
    } else {
        let is_terminal = io::stdout().is_terminal();
        for record in records {
            output::print_with(|out| write_record(out, record, cli, is_terminal));
        }
    }
}

/// One result in the chosen format. Ranked results have a score, which `-l` and `-0` leave out.
fn write_record(
    out: &mut impl Write,
    record: &MatchRecord,
    cli: &Cli,
    is_terminal: bool,
) -> io::Result<()> {
    if cli.jsonl {
        return writeln!(out, "{}", serde_json::to_string(record)?);
    }
    if cli.null_terminated {
        output::write_path(out, &record.path, false)?;
        return out.write_all(b"\0");
    }
    if cli.preview {
        crate::preview::render_kitty_preview(
            &record.path,
            &record.matched_boxes,
            cli.preview_height,
            out,
        )?;
    }
    if let (Some(score), false) = (record.similarity_score, cli.files_with_matches) {
        write!(out, "{score:.3}\t")?;
    }
    output::write_path(out, &record.path, is_terminal)?;
    writeln!(out)
}

fn write_contact_sheet(records: &[MatchRecord], cli: &Cli) -> Result<(), String> {
    match &cli.contact_sheet {
        Some(sheet) if !records.is_empty() => {
            generate_contact_sheet(records, sheet, &ContactSheetOptions::default())
                .map(drop)
                .map_err(failed)
        }
        _ => Ok(()),
    }
}

fn installed_manifests(pm: &PackageManager, cli: &Cli) -> Result<Vec<Manifest>, String> {
    let mut manifests = pm.list_installed().map_err(failed)?;
    if cli.commercial_only {
        manifests.retain(Manifest::is_commercial_friendly);
    }
    Ok(manifests)
}

/// Whether a search for `text` would find packs that know it.
fn is_known_query(text: &str, cli: &Cli, paths: &PicgrepPaths) -> bool {
    let installed = PackageManager::new(paths.clone()).and_then(|pm| pm.list_installed());
    knows_every_word(
        text,
        installed.unwrap_or_default(),
        !auto_install_disabled(cli),
        cli.commercial_only,
    )
}

/// Takes the packs into account that the search itself would add. A word that an open-vocabulary model would
/// only guess is not known, because such a model accepts any word.
fn knows_every_word(
    text: &str,
    mut packs: Vec<Manifest>,
    may_install: bool,
    commercial_only: bool,
) -> bool {
    let preferences = PackPreferences::default();
    let is_allowed = |pack: &Manifest| !commercial_only || pack.is_commercial_friendly();
    packs.retain(is_allowed);
    if may_install {
        let needed = missing_starter_packs(text, &packs, &preferences);
        let mut added = load_embedded_manifests();
        added.retain(|pack| needed.contains(&pack.id) && is_allowed(pack));
        packs.extend(added);
    }
    packs.extend(needed_built_in(
        text,
        &packs,
        &built_in_packs(),
        &preferences,
    ));
    can_answer(text, &packs, &preferences)
}

/// Whether the packs can answer the query without a guess.
fn can_answer(query: &str, packs: &[Manifest], preferences: &PackPreferences) -> bool {
    compile_query_with(query, packs, preferences)
        .is_ok_and(|resolved| guessed_words(&resolved.notes).next().is_none())
}

fn auto_install_disabled(cli: &Cli) -> bool {
    let is_set = |value: String| {
        let value = value.trim();
        !(value.is_empty() || value == "0" || value.eq_ignore_ascii_case("false"))
    };
    cli.no_auto_install
        || offline_mode()
        || std::env::var("PICGREP_NO_AUTO_INSTALL").is_ok_and(is_set)
}

/// The starter packs that have to be installed for `query`. The built-in ones work without that.
fn missing_starter_packs(
    query: &str,
    installed: &[Manifest],
    preferences: &PackPreferences,
) -> Vec<String> {
    if can_answer(query, installed, preferences) {
        return Vec::new();
    }
    // Only the official ones: an added registry must not decide what is installed without a question.
    let official = load_embedded_manifests();
    let mut needed = needed_packs(query, installed, &official, preferences);
    needed.retain(|id| {
        let id = id.as_str();
        STARTER_PACKS.contains(&id) && !BUILT_IN_PACKS.contains(&id)
    });
    needed
}

/// Names a pack that knows a guessed word. The search itself warns that the word is guessed.
fn suggest_packs(notes: &[ScopeNote], cli: &Cli, pm: &PackageManager) {
    let mut words: Vec<&str> = guessed_words(notes).collect();
    words.dedup();
    if words.is_empty() {
        return;
    }
    let mut available = pm.available_manifests().unwrap_or_default();
    if cli.commercial_only {
        available.retain(Manifest::is_commercial_friendly);
    }
    for word in words {
        if let Some(pack) = pack_for_term(word, &available) {
            errln!(
                "note: `{}` knows `{word}`; install it with `picgrep install {}`",
                pack.id,
                pack.id
            );
        }
    }
}

/// Installs starter packs on first use. Returns `true` if at least one is new.
fn auto_install(needed: &[String], cli: &Cli, pm: &PackageManager) -> bool {
    let opts = InstallOptions {
        commercial_only: cli.commercial_only,
        keep_local: true,
        ..Default::default()
    };
    let mut installed_any = false;
    for pkg_id in needed {
        errln!(
            "picgrep: auto-installing starter pack `{pkg_id}` for this query (disable with --no-auto-install)..."
        );
        match pm.install_from(&PackageSource::BuiltIn, pkg_id, &opts) {
            Ok(reports) => {
                for rep in reports {
                    errln!(
                        "picgrep: ready `{}`@{} [{} · {}] ({})",
                        rep.package_id,
                        rep.version,
                        rep.role,
                        rep.cost,
                        rep.license
                    );
                }
                installed_any = true;
            }
            // `--commercial-only` leaves it out, so it counted as missing.
            Err(err @ RegistryError::LocalPackage(_)) => {
                errln!("picgrep: warning: `{pkg_id}` was not installed: {err}");
            }
            Err(err) => {
                errln!("picgrep: warning: auto-install of `{pkg_id}` failed (offline or sandboxed network?): {err}");
                errln!(
                    "picgrep: self-healing hint: run `picgrep setup` (or `picgrep install {pkg_id}`) once outside the sandbox to cache SHA-256 verified weights. Inside an offline sandbox right now, zero-ML filters (`-blur`, `-dark`, `red`/`blue`/colors, `landscape`, `hd`, `--similar <img.jpg>`) work with zero downloads."
                );
            }
        }
    }
    installed_any
}

#[cfg(test)]
mod tests {
    use super::*;

    fn official(ids: &[&str]) -> Vec<Manifest> {
        let mut packs = load_embedded_manifests();
        packs.retain(|m| ids.contains(&m.id.as_str()));
        packs
    }

    fn needed(query: &str, installed: &[&str]) -> Vec<String> {
        missing_starter_packs(query, &official(installed), &PackPreferences::default())
    }

    #[test]
    fn a_query_installs_only_the_starter_packs_it_needs() {
        let core = ["core/quality", "core/color"];
        assert_eq!(needed("-blur red", &core), [""; 0]);
        assert_eq!(needed("-blur cat on sofa", &core), ["yolo/coco"]);
        assert_eq!(
            needed(r#"text:"INVOICE" dog"#, &core),
            ["ocr/rapid", "yolo/coco"]
        );
        // The built-in packs work without an installation.
        assert_eq!(needed("-blur red", &[]), [""; 0]);
        assert_eq!(needed("orange", &["ocr/rapid"]), [""; 0]);
        assert_eq!(needed("red cat", &["ocr/rapid"]), ["yolo/coco"]);
        // Known, but not a starter pack.
        assert_eq!(needed("hands_up", &core), [""; 0]);
        assert_eq!(
            needed("cat", &["core/quality", "core/color", "yolo/coco"]),
            [""; 0]
        );
    }

    #[test]
    fn a_guess_by_an_open_vocabulary_model_does_not_replace_a_starter_pack() {
        let with_clip = ["core/quality", "core/color", "clip/open"];
        assert_eq!(needed("laptop", &with_clip), ["yolo/coco"]);
        assert_eq!(needed("-blur", &["clip/open"]), [""; 0]);
        assert_eq!(needed("unicorn", &with_clip), [""; 0]);
        assert_eq!(needed(r#"clip:"a laptop""#, &with_clip), [""; 0]);
    }

    #[test]
    fn a_word_is_known_only_if_the_search_would_have_a_pack_for_it() {
        let knows = |text: &str, installed: &[&str], may_install| {
            knows_every_word(text, official(installed), may_install, false)
        };
        let core = ["core/quality", "core/color"];
        let with_clip = ["core/quality", "core/color", "clip/open"];
        let with_detector = ["core/quality", "core/color", "yolo/coco"];
        for may_install in [true, false] {
            assert!(knows("red", &[], may_install));
            assert!(knows("red", &with_clip, may_install));
            assert!(knows("cat", &with_detector, may_install));
            // The built-in packs need not be installed.
            assert!(knows("red", &["yolo/coco"], may_install));
            assert!(knows("red", &["clip/open"], may_install));
            assert!(knows("orange", &["yolo/coco"], may_install));
            assert!(!knows("exc", &core, may_install));
            assert!(!knows("exc", &with_clip, may_install));
            // Only a pack that is not installed on its own knows it.
            assert!(!knows("sky", &core, may_install));
            assert!(!knows("sky", &with_clip, may_install));
            assert!(!knows("cat exc", &core, may_install));
            // The detector is a starter pack.
            assert_eq!(knows("cat", &core, may_install), may_install);
            assert_eq!(knows("cat", &with_clip, may_install), may_install);
        }
        assert!(knows("sky", &["seg/segformer"], false));
        assert!(!knows_every_word(
            "sky",
            official(&["seg/segformer"]),
            false,
            true
        ));
    }
}
