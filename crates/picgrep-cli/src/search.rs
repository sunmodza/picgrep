//! `picgrep <QUERY> [PATHS]` and `picgrep --similar <IMAGE>`.

use std::borrow::Cow;
use std::io::{self, IsTerminal, Write};
use std::path::PathBuf;
use std::process;
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{offline_mode, Manifest, PicgrepPaths};
use picgrep_dsl::{compile_query_with, PackPreferences, ScopeNote};
use picgrep_engine::{
    advise_query_with, check_contact_sheet, generate_contact_sheet, missing_paths, pack_for_term,
    pack_preferences, rank_records, ContactSheetOptions, EngineError, ExitCode, MatchRecord,
    SearchEngine, SearchOptions, STARTER_PACKS,
};
use picgrep_registry::starter::load_embedded_manifests;
use picgrep_registry::{InstallOptions, PackageManager, PackageSource};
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
    let is_known_query = || is_known_query(first, paths);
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
    picgrep_tui::run_interactive_with(paths, options).map_err(failed)?;
    Ok(ExitCode::Match)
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
    let config = pm.load_config().map_err(failed)?;
    let preferences = pack_preferences(&config);

    // Bootstrap zero-weight built-ins (`core/quality`, `core/color`) if nothing is installed yet.
    if pm.list_installed().is_ok_and(|m| m.is_empty()) {
        if let Err(e) = pm.ensure_builtins_installed() {
            errln!("picgrep: warning: cannot install the built-in packs: {e}");
        }
    }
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
    let engine = SearchEngine::from_installed(manifests, paths, &config, Arc::clone(&cache))
        .map_err(failed)?;
    // Before stdin is read: a mistake in the query should not wait for the paths.
    let (resolved, plan) = engine
        .plan_query(query)
        .map_err(|e| query_error(&e, auto_install_disabled(cli)))?;
    suggest_packs(&resolved.notes, cli, &pm);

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
    let mut records: Vec<MatchRecord> = Vec::new();
    let summary = engine
        .execute(query, input, &opts, |record| {
            if collects {
                records.push(record.clone());
            }
            if prints_at_once {
                output::print_with(|out| write_record(out, record, cli, is_terminal));
                if !output::is_open() {
                    // Nobody reads the rest, and the engine cannot be stopped from here.
                    let _ = cache.flush(&[]);
                    process::exit(output::exit_code(search_exit_code(true, &opts)) as i32);
                }
            }
        })
        .map_err(|e| query_error(&e, auto_install_disabled(cli)))?;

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
                print_json_records(&records);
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

fn query_error(e: &EngineError, auto_install_disabled: bool) -> String {
    let EngineError::Dsl(dsl) = e else {
        return failed(e);
    };
    let mut message = dsl.to_string();
    if auto_install_disabled && (message.contains("E102") || message.contains("E105")) {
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
        print_json_records(records);
    } else {
        let is_terminal = io::stdout().is_terminal();
        for record in records {
            output::print_with(|out| write_record(out, record, cli, is_terminal));
        }
    }
}

fn print_json_records(records: &[MatchRecord]) {
    let records: Vec<Cow<MatchRecord>> = records.iter().map(output::json_record).collect();
    output::print_json(&records);
}

/// One result in the chosen format. Ranked results have a score, which `-l` and `-0` leave out.
fn write_record(
    out: &mut impl Write,
    record: &MatchRecord,
    cli: &Cli,
    is_terminal: bool,
) -> io::Result<()> {
    if cli.jsonl {
        return writeln!(
            out,
            "{}",
            serde_json::to_string(&output::json_record(record))?
        );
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

/// Whether the installed or available packs give `text` a meaning as a query.
fn is_known_query(text: &str, paths: &PicgrepPaths) -> bool {
    let Ok(pm) = PackageManager::new(paths.clone()) else {
        return false;
    };
    let installed = pm.list_installed().unwrap_or_default();
    let available = pm.available_manifests().unwrap_or_default();
    let preferences = PackPreferences::default();
    compile_query_with(text, &installed, &preferences).is_ok()
        || advise_query_with(text, &installed, &available, &[], &preferences)
            .is_ok_and(|report| report.vlm_requirements.is_empty())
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

/// The starter packs that `query` needs and that are not installed yet. A word that would only be guessed by an
/// open-vocabulary model counts as well.
fn missing_starter_packs(
    query: &str,
    installed: &[Manifest],
    preferences: &PackPreferences,
) -> Vec<String> {
    let compiled = compile_query_with(query, installed, preferences);
    let guessed: Vec<&str> = match &compiled {
        Ok(resolved) => guessed_words(&resolved.notes).collect(),
        Err(_) => Vec::new(),
    };
    if compiled.is_ok() && guessed.is_empty() {
        return Vec::new();
    }
    // Only the official ones: an added registry must not decide what is installed without a question.
    let official = load_embedded_manifests();
    let mut needed: Vec<String> = if compiled.is_ok() {
        let packs = guessed.iter().filter_map(|w| pack_for_term(w, &official));
        packs.map(|pack| pack.id.clone()).collect()
    } else {
        match advise_query_with(query, installed, &official, &[], preferences) {
            Ok(report) => {
                let missing = report.missing_packs_to_install.into_iter();
                missing.map(|pack| pack.id).collect()
            }
            Err(_) => Vec::new(),
        }
    };
    needed.retain(|id| {
        STARTER_PACKS.contains(&id.as_str()) && !installed.iter().any(|pack| pack.id == *id)
    });
    needed.sort();
    needed.dedup();
    needed
}

/// Words that no fixed vocabulary knows, so that an open-vocabulary model scores them.
fn guessed_words(notes: &[ScopeNote]) -> impl Iterator<Item = &str> {
    let guessed = notes.iter().filter(|note| note.kind.always_shown());
    guessed.filter_map(|note| note.term.as_deref())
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
        assert_eq!(needed("-blur", &[]), ["core/quality"]);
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
        assert_eq!(needed("-blur", &["clip/open"]), ["core/quality"]);
        assert_eq!(needed("unicorn", &with_clip), [""; 0]);
        assert_eq!(needed(r#"clip:"a laptop""#, &with_clip), [""; 0]);
    }
}
