//! Unix-first CLI binary for `picgrep` (FR-5.1, FR-5.2, FR-5.3, FR-5.4, FR-2.1, FR-4.3).

mod doctor;
mod input;
mod output;
mod preview;
mod search;
mod update;

use std::path::PathBuf;

use clap::{Parser, Subcommand};
use picgrep_cache::{CacheStats, CacheStore};
use picgrep_core::{ColorOrder, InputScale, Manifest, PicgrepPaths, PreprocessSpec, Role};
use picgrep_engine::{advise_search, pack_preferences, ExitCode};
use picgrep_mcp::advice::add_ignored_preferences;
use picgrep_registry::{
    redact_manifest, redact_url, CustomPackSpec, InstallOptions, InstallReport, PackAddition,
    PackageManager, PackageSource, RegistryError,
};

use crate::output::{errln, one_line, outln};

#[derive(Debug, Clone, Parser)]
#[command(
    name = "picgrep",
    version,
    about = "ripgrep for images — fast, pluggable Vision Grep CLI in Rust",
    subcommand_negates_reqs = true,
    args_conflicts_with_subcommands = true
)]
struct Cli {
    /// Recursively scan directories
    #[arg(short = 'r', long = "recursive")]
    recursive: bool,

    /// Print only matching file paths
    #[arg(short = 'l', long = "files-with-matches")]
    files_with_matches: bool,

    /// Terminate output paths with a NUL byte instead of newline (safe for `xargs -0`)
    #[arg(short = '0', long = "null")]
    null_terminated: bool,

    /// Read paths from stdin separated by NUL bytes instead of newlines (for `find -print0`).
    /// Names may contain a line break
    #[arg(long = "stdin0")]
    stdin0: bool,

    /// Invert match (select images that do NOT match the query)
    #[arg(short = 'v', long = "invert-match")]
    invert_match: bool,

    /// Print only the count of matching images
    #[arg(short = 'c', long = "count")]
    count: bool,

    /// Output matches as a JSON array including boxes, tags, and scores
    #[arg(long = "json")]
    json: bool,

    /// Output matches as streaming newline-delimited JSON (JSONL)
    #[arg(long = "jsonl")]
    jsonl: bool,

    /// Stop after matching at most N images (0 prints nothing)
    #[arg(long = "limit")]
    limit: Option<usize>,

    /// List the N best matches, ranked by similarity (`--similar`, default 10) or by how well they fit a
    /// `clip:`/`semantic:` prompt; any other query stops after N matches, like `--limit`
    #[arg(short = 't', long = "top")]
    top: Option<usize>,

    /// Rank matches by visual similarity to a reference image, alone or combined with a query.
    /// Lists 10 images unless `--top` or `--limit` is given; `-c` counts all
    #[arg(long = "similar", value_name = "IMAGE")]
    similar: Option<PathBuf>,

    /// Display inline terminal image previews via Kitty Graphics Protocol (Kitty/Ghostty/iTerm2/WezTerm/Konsole)
    #[arg(short = 'p', long = "preview")]
    preview: bool,

    /// Preview thumbnail height in pixels when using `-p` / `--preview`
    #[arg(short = 'H', long = "preview-height", default_value_t = 240)]
    preview_height: u32,

    /// Exclude files or directories by a `.gitignore` pattern (repeatable, e.g. `--exclude '*.png'`; `!pattern` re-includes).
    /// For files named one by one, by the shell for `*.jpg` or on stdin, every folder in the given path counts:
    /// `--exclude tmp` drops `/home/me/tmp/a.jpg`, but not the images in a searched folder `/home/me/tmp`
    #[arg(long = "exclude", value_name = "PATTERN")]
    exclude: Vec<String>,

    /// Skip images larger than this many megapixels to guard against OOM (pass `none` or `0` to disable).
    /// Larger images are skipped even if a result is cached. A limit below 100 keeps its own cache entries, so the first
    /// search with it runs the models again
    #[arg(long = "max-image-megapixels", default_value = "100")]
    max_image_megapixels: String,

    /// Show the execution plan, cache hit ratio and per-image predicate trace on stderr. The search runs as usual;
    /// only without PATHS on a terminal is the plan all there is. `picgrep plan <QUERY>` never searches
    #[arg(long = "explain")]
    explain: bool,

    /// Render matched images with bounding boxes and numbered filenames into a contact sheet image.
    /// An earlier sheet at this path is replaced and not searched; one of the searched photos is refused
    #[arg(long = "contact-sheet")]
    contact_sheet: Option<PathBuf>,

    /// Bypass local inference cache and force fresh execution
    #[arg(long = "no-cache")]
    no_cache: bool,

    /// Restrict model packages to commercial-friendly licenses only
    #[arg(long = "commercial-only")]
    commercial_only: bool,

    /// Disable automatic installation of missing starter ONNX packs on first use
    #[arg(long = "no-auto-install")]
    no_auto_install: bool,

    /// Launch interactive manifest-driven TUI (`picgrep -i`). Needs a terminal. `-l`, `-p` and `-H` have no effect there
    #[arg(
        short = 'i',
        long = "interactive",
        conflicts_with_all = ["json", "jsonl", "null_terminated", "stdin0", "count", "contact_sheet", "similar", "explain", "top"]
    )]
    interactive: bool,

    /// Scene query DSL expression (e.g. `cat{2} on sofa -dog`, `-blur red`)
    #[arg(value_name = "QUERY", allow_hyphen_values = true)]
    query: Option<String>,

    /// Files or directories to scan. Without any, or with `-`, reads image file paths from stdin if it is piped;
    /// folders on stdin are not searched
    #[arg(value_name = "PATHS")]
    paths: Vec<PathBuf>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Clone, Subcommand)]
enum Commands {
    /// Search available model packages in configured registries
    Search {
        /// Optional search keyword
        #[arg(default_value = "")]
        query: String,
        /// Show only commercial-friendly packages
        #[arg(long = "commercial-only")]
        commercial_only: bool,
        /// Output as JSON
        #[arg(long = "json")]
        json: bool,
    },
    /// Install a model package (e.g. `yolo/coco`) or bundle (`@bundle/starter`)
    Install {
        /// Package ID, `@bundle/<name>` (or `@<name>`), or the path of a `manifest.yaml` file
        package: String,
        /// Refuse non-commercial licenses
        #[arg(long = "commercial-only")]
        commercial_only: bool,
        /// Install manifest metadata without downloading remote weights
        #[arg(long = "manifest-only")]
        manifest_only: bool,
        /// Re-download weights even if already present in store
        #[arg(long = "force")]
        force: bool,
        /// Take the package from this registry (`official` is the built-in one) when several offer it
        #[arg(long = "registry", value_name = "NAME")]
        registry: Option<String>,
    },
    /// Remove an installed model package
    Remove {
        /// Package ID to remove
        package: String,
    },
    /// List installed model packages
    Models {
        /// Output as JSON
        #[arg(long = "json")]
        json: bool,
    },
    /// List queryable vocabulary, aliases, and collisions from installed models
    Vocab {
        /// Output as JSON
        #[arg(long = "json")]
        json: bool,
    },
    /// Manage custom personal model packs (Hugging Face `.onnx` URLs or local `.onnx` files)
    Pack {
        #[command(subcommand)]
        action: Box<PackCommands>,
    },
    /// Manage model registries (central & private)
    Registry {
        #[command(subcommand)]
        action: RegistryCommands,
    },
    /// Inspect or clear the local version-pinned inference cache
    Cache {
        #[command(subcommand)]
        action: CacheCommands,
    },
    /// Approve the command or endpoint of an installed Tier-2 plugin, which must happen before its first execution
    Trust {
        /// Package ID of the installed plugin, optionally with its version (`<pkg>@<version>`)
        package: String,
        /// Refuse unless this version is installed (same as `<pkg>@<version>`)
        #[arg(long = "version")]
        version: Option<String>,
    },
    /// Pre-download and SHA-256 verify starter packs for 100% offline/sandboxed AI agent sessions
    Setup {
        /// Bundle or package to pre-load (defaults to `@bundle/starter`)
        #[arg(long = "bundle", default_value = "@bundle/starter")]
        bundle: String,
        /// Also pre-load `clip/open` (OpenAI CLIP ViT-B/32 Q8) for open-vocabulary `clip:"..."` queries
        #[arg(long = "with-clip")]
        with_clip: bool,
        /// Refuse non-commercial licenses
        #[arg(long = "commercial-only")]
        commercial_only: bool,
        /// Install manifests without downloading remote weights (for offline/test bootstrapping)
        #[arg(long = "manifest-only")]
        manifest_only: bool,
        /// Take the bundle from this registry (`official` is the built-in one) when several offer it
        #[arg(long = "registry", value_name = "NAME")]
        registry: Option<String>,
        /// Output structured JSON readiness report
        #[arg(long = "json")]
        json: bool,
    },
    /// Inspect ONNX Runtime library detection, execution providers, and the checksums of installed model files
    Doctor,
    /// Update picgrep (and bundled ONNX Runtime) to the latest GitHub release
    #[command(visible_alias = "self-update")]
    Update {
        /// Check for updates without downloading or replacing files
        #[arg(long = "check")]
        check: bool,
        /// Reinstall even if already on the latest version (or managed by Homebrew/Scoop)
        #[arg(long = "force")]
        force: bool,
        /// Install a specific release tag (e.g. `v0.2.1`)
        #[arg(long = "version")]
        version: Option<String>,
        /// Output structured JSON status
        #[arg(long = "json")]
        json: bool,
    },
    /// Analyze any query to show required packs, install commands, execution funnel, and where VLM/vLLM is needed
    Plan {
        /// Scene query DSL expression (e.g. `-blur red mug left-of laptop` or `-blur person wearing_helmet`)
        #[arg(value_name = "QUERY", allow_hyphen_values = true)]
        query: String,
        /// Output structured JSON plan
        #[arg(long = "json")]
        json: bool,
        /// Restrict pack recommendations to commercial-friendly licenses
        #[arg(long = "commercial-only")]
        commercial_only: bool,
    },
    /// Start the MCP JSON-RPC 2.0 stdio server for AI coding agents
    Mcp,
}

#[derive(Debug, Clone, Subcommand)]
#[allow(clippy::large_enum_variant)]
enum PackCommands {
    /// List all available packs & bundles with license and commercial-safety badges
    List {
        /// Optional keyword filter (e.g. `ocr`, `seg`, `pose`)
        query: Option<String>,
        /// Show only commercial-friendly (MIT/Apache-2.0/BSD) packs and bundles
        #[arg(long = "commercial-only")]
        commercial_only: bool,
        /// Output structured JSON
        #[arg(long = "json")]
        json: bool,
    },
    /// Show detailed manifest, SHA-256 weights, license, and commercial-safety info for a pack or `@bundle/<name>`
    Info {
        /// Pack ID (e.g. `seg/segformer`) or bundle (e.g. `@bundle/starter`)
        id: String,
        /// Output structured JSON
        #[arg(long = "json")]
        json: bool,
    },
    /// Register and install a personal ONNX model pack from Hugging Face (`hf://...`), HTTPS, or a local `.onnx` file
    Add {
        /// Pack ID in `namespace/name` format (e.g. `my/helmet` or `factory/defect`)
        id: String,
        /// Model source: `hf://owner/repo/model.onnx`, Hugging Face URL, HTTPS URL, or local `.onnx` path
        #[arg(long = "from", value_name = "SOURCE")]
        from: String,
        /// Capability role: `detector`, `classifier`, `enricher`, or `ocr`
        #[arg(long = "role", default_value = "detector")]
        role: String,
        /// Optional Tier-1 ONNX runner (`onnx-yolo`, `onnx-detr`, `onnx-classifier`, `onnx-enricher`, `onnx-seg`, `onnx-pose`, `onnx-ocr`, `onnx-embed`, `onnx-score`)
        #[arg(long = "runner")]
        runner: Option<String>,
        /// Comma-separated class names for detectors (auto-fetched from HF `config.json` if omitted)
        #[arg(long = "classes", value_delimiter = ',')]
        classes: Vec<String>,
        /// Comma-separated tag names for classifiers (auto-fetched from HF `config.json` if omitted)
        #[arg(long = "tags", value_delimiter = ',')]
        tags: Vec<String>,
        /// Optional expected SHA-256 hex digest (auto-computed and pinned if omitted)
        #[arg(long = "sha256")]
        sha256: Option<String>,
        /// License identifier (e.g. `MIT`, `Apache-2.0`, `custom`)
        #[arg(long = "license")]
        license: Option<String>,
        /// Human-readable pack description
        #[arg(long = "description")]
        description: Option<String>,
        /// Default confidence threshold (e.g. `0.35`)
        #[arg(long = "conf")]
        conf: Option<f32>,
        /// Square input size in pixels (e.g. `640` for YOLO, `224` for ViT)
        #[arg(long = "input-size", value_parser = clap::value_parser!(u32).range(1..=8192))]
        input_size: Option<u32>,
        /// Input channel order: `rgb` (default) or `bgr` (YOLOX)
        #[arg(long = "color-order", default_value = "rgb")]
        color_order: String,
        /// Input normalization: `unit` ([0,1], default), `raw255` (YOLOX), `symmetric` ([-1,1]), `imagenet`
        #[arg(long = "scale", default_value = "unit")]
        scale: String,
        /// Enable anchor-free stride grid decoding (for raw YOLOX outputs)
        #[arg(long = "decode-grid")]
        decode_grid: bool,
        /// Refuse non-commercial licenses
        #[arg(long = "commercial-only")]
        commercial_only: bool,
        /// Skip live ONNX Runtime compatibility dry-run validation before adding
        #[arg(long = "skip-validate")]
        skip_validate: bool,
        /// Output structured JSON report
        #[arg(long = "json")]
        json: bool,
    },
    /// Validate installed pack(s) with live ONNX Runtime load, tensor contract checks, and synthetic dry-run inference
    Validate {
        /// Installed pack ID (e.g. `my/helmet`) — omit with `--all` to validate every installed pack
        id: Option<String>,
        /// Validate all currently installed packs
        #[arg(long = "all")]
        all: bool,
        /// Output structured JSON report
        #[arg(long = "json")]
        json: bool,
    },
}

#[derive(Debug, Clone, Subcommand)]
enum RegistryCommands {
    /// Add and sync a private or third-party registry
    Add {
        /// Short registry name
        name: String,
        /// Local directory path, `file://`, or Git URL
        url: String,
    },
    /// List configured registries
    List,
}

#[derive(Debug, Clone, Subcommand)]
enum CacheCommands {
    /// Show cache entry counts, disk usage, and per-package breakdown
    Stats {
        #[arg(long = "json")]
        json: bool,
    },
    /// Clear all cached inference outputs (or only a specific package)
    Clear {
        #[arg(long = "package")]
        package: Option<String>,
    },
}

fn main() {
    let code = run();
    std::process::exit(output::exit_code(code) as i32);
}

fn run() -> ExitCode {
    let cli = match Cli::try_parse() {
        Ok(c) => c,
        Err(err) => {
            // `--help` and `--version` exit 0; invalid CLI flags exit 2 (standard grep convention).
            let exit_zero = matches!(
                err.kind(),
                clap::error::ErrorKind::DisplayHelp | clap::error::ErrorKind::DisplayVersion
            );
            let _ = err.print();
            return if exit_zero {
                ExitCode::Match
            } else {
                ExitCode::Error
            };
        }
    };

    let paths = match PicgrepPaths::resolve_default() {
        Ok(p) => p,
        Err(e) => {
            errln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };

    if let Some(cmd) = cli.command {
        return run_subcommand(cmd, paths);
    }
    if let Some(hint) = cli.query.as_deref().and_then(option_taken_as_query) {
        errln!("picgrep: {hint}");
        return ExitCode::Error;
    }

    let result = if cli.interactive {
        search::run_interactive(&cli, paths)
    } else {
        search::run(&cli, &paths)
    };
    result.unwrap_or_else(|message| {
        errln!("{message}");
        ExitCode::Error
    })
}

/// A query may start with `-`, so clap takes `-t3` in front of it for the query. No pack knows a word like `t3`, and
/// `-(t3)` still excludes one.
fn option_taken_as_query(query: &str) -> Option<String> {
    let flags = query.strip_prefix('-')?;
    let name = flags.trim_end_matches(|c: char| c.is_ascii_digit());
    let number = &flags[name.len()..];
    let option = name.chars().last().filter(|c| matches!(c, 't' | 'H'))?;
    let other_flags = &name[..name.len() - 1];
    if number.is_empty() || !other_flags.chars().all(|c| "rl0vcpi".contains(c)) {
        return None;
    }
    let other_flags = match other_flags {
        "" => String::new(),
        flags => format!("-{flags} "),
    };
    Some(format!(
        "`{query}` was read as the query; write `{other_flags}-{option} {number}`, or put it after the query"
    ))
}

/// The user names the package, so it may replace one of their own, but not without a word.
fn install(
    pm: &PackageManager,
    spec: &str,
    registry: Option<&str>,
    opts: &InstallOptions,
) -> Result<Vec<InstallReport>, RegistryError> {
    let attempt = |keep_local| {
        let opts = InstallOptions {
            keep_local,
            ..opts.clone()
        };
        match registry {
            Some(name) => pm.install_from(&PackageSource::from_registry_name(name), spec, &opts),
            None => pm.install(spec, &opts),
        }
    };
    match attempt(true) {
        Err(RegistryError::LocalPackage(ids)) => {
            // First, because a bundle can fail after it has replaced some of its members.
            errln!(
                "note: this replaces your own `{ids}`, which came from a file or `picgrep pack add`; to get it back, add it again, under another id to keep both"
            );
            attempt(false)
        }
        other => other,
    }
}

/// Approves an installed plugin, given as `<pkg>` or `<pkg>@<version>`. Changes nothing on an error.
fn trust(pm: &PackageManager, package: &str, version: Option<&str>) -> Result<Manifest, String> {
    let installed = pm.list_installed().map_err(|e| e.to_string())?;
    let (id, named_version) = match package.rsplit_once('@') {
        Some((id, version)) => (id, Some(version)),
        None => (package, None),
    };
    let manifest = installed
        .into_iter()
        .find(|m| m.id == id)
        .ok_or_else(|| format!("package `{id}` is not installed"))?;
    for wanted in [named_version, version].into_iter().flatten() {
        if wanted != manifest.version {
            return Err(format!(
                "version {wanted} of `{id}` is not installed, {} is; nothing was approved",
                manifest.version
            ));
        }
    }
    let mut cfg = pm.load_config().map_err(|e| e.to_string())?;
    cfg.trust(&manifest).map_err(|e| e.to_string())?;
    pm.save_config(&cfg).map_err(|e| e.to_string())?;
    Ok(manifest)
}

fn print_cache_stats(stats: &CacheStats, json: bool) {
    if json {
        output::print_json(stats);
        return;
    }
    let db_path = match &stats.db_path {
        Some(path) => path.display().to_string(),
        None => "<in-memory>".into(),
    };
    outln!("Cache DB: {db_path} ({} bytes)", stats.db_file_bytes);
    outln!(
        "Total entries: {} ({} payload bytes)",
        stats.total_entries,
        stats.total_payload_bytes
    );
    for p in &stats.packages {
        outln!(
            "  {}@{}: {} entries ({} bytes)",
            p.package_id,
            p.package_version,
            p.entries,
            p.payload_bytes
        );
    }
}

/// A row of `search --json`: the fields of the manifest, and where it comes from.
#[derive(serde::Serialize)]
struct FoundPackage<'a> {
    #[serde(flatten)]
    manifest: &'a Manifest,
    source: &'a PackageSource,
}

fn size_bytes(m: &Manifest) -> u64 {
    let files = m.weights.iter().chain(&m.assets);
    files.filter_map(|f| f.size_bytes).sum()
}

fn megabytes(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn run_subcommand(cmd: Commands, paths: PicgrepPaths) -> ExitCode {
    match cmd {
        Commands::Search {
            query,
            commercial_only,
            json,
        } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.search_packages(&query, commercial_only) {
                Ok(mut results) => {
                    for package in &mut results {
                        redact_manifest(&mut package.manifest);
                    }
                    if json {
                        let rows: Vec<FoundPackage> = results
                            .iter()
                            .map(|p| FoundPackage {
                                manifest: &p.manifest,
                                source: &p.source,
                            })
                            .collect();
                        output::print_json(&rows);
                    }
                    if results.is_empty() {
                        errln!("No packages found matching `{query}`.");
                        return ExitCode::NoMatch;
                    }
                    if !json {
                        for p in &results {
                            let m = &p.manifest;
                            let tier = if m.is_tier2() { "tier-2" } else { "tier-1" };
                            let source = match &p.source {
                                PackageSource::BuiltIn => String::new(),
                                other => format!("  [{other}]"),
                            };
                            outln!(
                                "{:<18} v{:<7} [{} · {} · {}]  license: {}  {}{source}",
                                m.id,
                                one_line(&m.version),
                                m.role,
                                m.cost,
                                tier,
                                one_line(&m.license),
                                one_line(&m.description)
                            );
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Install {
            package,
            commercial_only,
            manifest_only,
            force,
            registry,
        } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let opts = InstallOptions {
                commercial_only,
                manifest_only,
                force,
                ..Default::default()
            };
            match install(&pm, &package, registry.as_deref(), &opts) {
                Ok(reports) => {
                    for r in reports {
                        let commercial_tag = if r.commercial_friendly {
                            "commercial-ok"
                        } else {
                            "NON-COMMERCIAL"
                        };
                        outln!(
                            "Installed {}@{} [{} · {}] (license: {} [{}], weights verified: {}, reused: {}, source: {})",
                            r.package_id,
                            one_line(&r.version),
                            r.role,
                            r.cost,
                            one_line(&r.license),
                            commercial_tag,
                            r.weights_verified,
                            r.weights_reused_from_store,
                            r.source
                        );
                        if r.is_tier2 {
                            outln!(
                                "  note: Tier-2 external plugin; run `picgrep trust {}` before first execution",
                                r.package_id
                            );
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Remove { package } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.remove(&package) {
                Ok(()) => {
                    outln!("Removed package `{package}`.");
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Models { json } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.list_installed() {
                Ok(mut models) => {
                    if json {
                        models.iter_mut().for_each(redact_manifest);
                        output::print_json(&models);
                    } else if models.is_empty() {
                        outln!("No models installed. Run `picgrep install @bundle/starter` or `picgrep install core/quality`.");
                    } else {
                        for m in &models {
                            outln!(
                                "{:<18} v{:<7} [{} · {}]  runner: {:<16}  license: {}",
                                m.id,
                                one_line(&m.version),
                                m.role,
                                m.cost,
                                one_line(&m.runner),
                                one_line(&m.license)
                            );
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Vocab { json } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.vocab() {
                Ok(entries) => {
                    if json {
                        output::print_json(&entries);
                    } else {
                        for v in &entries {
                            let provs = v
                                .providers
                                .iter()
                                .map(|p| format!("[{} · {} · {}]", p.package_id, p.role, p.cost))
                                .collect::<Vec<_>>()
                                .join(" ");
                            let alias_str = if v.aliases.is_empty() {
                                String::new()
                            } else {
                                format!("  aliases: {}", one_line(&v.aliases.join(", ")))
                            };
                            let coll = if v.collision {
                                "  [COLLISION: use namespace:term]"
                            } else {
                                ""
                            };
                            outln!("{:<18} {}{}{}", one_line(&v.term), provs, alias_str, coll);
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Pack { action } => match *action {
            PackCommands::List {
                query,
                commercial_only,
                json,
            } => {
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        errln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let installed_ids: std::collections::BTreeSet<String> = pm
                    .list_installed()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|m| m.id)
                    .collect();
                let all_manifests = pm.available_manifests().unwrap_or_default();
                let filtered = match pm.search(query.as_deref().unwrap_or(""), commercial_only) {
                    Ok(m) => m,
                    Err(e) => {
                        errln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let bundles = pm.available_bundles().unwrap_or_default();
                let bundle_rows: Vec<serde_json::Value> = bundles
                    .iter()
                    .filter_map(|b| {
                        let restricted: Vec<String> = b
                            .packages
                            .iter()
                            .filter_map(|pid| match all_manifests.iter().find(|m| &m.id == pid) {
                                None => Some(format!("{pid} (MISSING)")),
                                Some(m) if !m.is_commercial_friendly() => {
                                    Some(format!("{} ({})", m.id, m.license))
                                }
                                Some(_) => None,
                            })
                            .collect();
                        let comm_safe = restricted.is_empty();
                        if commercial_only && !comm_safe {
                            return None;
                        }
                        if let Some(q) = &query {
                            let ql = q.to_ascii_lowercase();
                            if !b.name.to_ascii_lowercase().contains(&ql)
                                && !b.description.to_ascii_lowercase().contains(&ql)
                                && !b
                                    .packages
                                    .iter()
                                    .any(|p| p.to_ascii_lowercase().contains(&ql))
                            {
                                return None;
                            }
                        }
                        Some(serde_json::json!({
                            "id": format!("@bundle/{}", b.name),
                            "description": b.description,
                            "packages": b.packages,
                            "commercial_safe": comm_safe,
                            "non_commercial_members": restricted
                        }))
                    })
                    .collect();

                if json {
                    let pack_rows: Vec<serde_json::Value> = filtered
                        .iter()
                        .map(|m| {
                            serde_json::json!({
                                "id": m.id,
                                "version": m.version,
                                "role": m.role,
                                "runner": m.runner,
                                "cost": m.cost,
                                "license": m.license,
                                "commercial_safe": m.is_commercial_friendly(),
                                "installed": installed_ids.contains(&m.id),
                                "size_bytes": size_bytes(m),
                                "description": m.description
                            })
                        })
                        .collect();
                    output::print_json(&serde_json::json!({
                        "packs": pack_rows,
                        "bundles": bundle_rows
                    }));
                } else {
                    outln!("Packs ({}):", filtered.len());
                    for m in &filtered {
                        let status = if installed_ids.contains(&m.id) {
                            "installed"
                        } else {
                            "available"
                        };
                        let badge = if m.is_commercial_friendly() {
                            "COMMERCIAL-SAFE"
                        } else {
                            "NON-COMMERCIAL/RESTRICTED"
                        };
                        let mb = megabytes(size_bytes(m));
                        outln!(
                            "  {:<22} {:<15} {:<10} {:>6.1} MB  [{:<9}]  {} [{}]",
                            m.id,
                            one_line(&m.runner),
                            m.role,
                            mb,
                            status,
                            one_line(&m.license),
                            badge
                        );
                    }
                    outln!("\nBundles ({}):", bundle_rows.len());
                    for b in &bundle_rows {
                        let bid = b["id"].as_str().unwrap_or("");
                        let safe = b["commercial_safe"].as_bool().unwrap_or(false);
                        let restricted: Vec<&str> = b["non_commercial_members"]
                            .as_array()
                            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                            .unwrap_or_default();
                        if safe {
                            outln!(
                                "  {:<22} [COMMERCIAL-SAFE]  {}",
                                bid,
                                one_line(b["description"].as_str().unwrap_or(""))
                            );
                        } else {
                            outln!(
                                "  {:<22} [WARNING: includes non-commercial/copyleft: {}]  {}",
                                bid,
                                one_line(&restricted.join(", ")),
                                one_line(b["description"].as_str().unwrap_or(""))
                            );
                        }
                    }
                }
                if filtered.is_empty() && bundle_rows.is_empty() {
                    errln!("No packages found.");
                    return ExitCode::NoMatch;
                }
                ExitCode::Match
            }
            PackCommands::Info { id, json } => {
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        errln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let all_manifests = pm.available_manifests().unwrap_or_default();
                let installed_ids: std::collections::BTreeSet<String> = pm
                    .list_installed()
                    .unwrap_or_default()
                    .into_iter()
                    .map(|m| m.id)
                    .collect();

                if let Some(bname) = id.strip_prefix("@bundle/").or_else(|| id.strip_prefix('@')) {
                    let short = bname.trim_start_matches("bundle/");
                    let Some(bundle) = pm
                        .available_bundles()
                        .unwrap_or_default()
                        .into_iter()
                        .find(|b| b.name == short)
                    else {
                        errln!("picgrep: bundle `{id}` not found");
                        return ExitCode::Error;
                    };
                    let mut members = Vec::new();
                    let mut restricted = Vec::new();
                    let mut total_size = 0;
                    for pid in &bundle.packages {
                        if let Some(m) = all_manifests.iter().find(|m| &m.id == pid) {
                            if !m.is_commercial_friendly() {
                                restricted.push(format!("{} ({})", m.id, m.license));
                            }
                            total_size += size_bytes(m);
                            members.push(serde_json::json!({
                                "id": m.id,
                                "runner": m.runner,
                                "license": m.license,
                                "size_bytes": size_bytes(m),
                                "commercial_safe": m.is_commercial_friendly(),
                                "installed": installed_ids.contains(&m.id)
                            }));
                        } else {
                            restricted.push(format!("{pid} (MISSING)"));
                            members.push(serde_json::json!({"id": pid, "missing": true}));
                        }
                    }
                    let safe = restricted.is_empty();
                    if json {
                        output::print_json(&serde_json::json!({
                            "bundle": format!("@bundle/{}", bundle.name),
                            "description": bundle.description,
                            "commercial_safe": safe,
                            "non_commercial_members": restricted,
                            "total_size_bytes": total_size,
                            "members": members
                        }));
                    } else {
                        outln!("Bundle: @bundle/{}", bundle.name);
                        outln!("  Description: {}", one_line(&bundle.description));
                        outln!("  Total size:  {:.1} MB", megabytes(total_size));
                        if safe {
                            outln!(
                                "  Commercial Safety: COMMERCIAL-SAFE (all members MIT/Apache-2.0)"
                            );
                        } else {
                            outln!(
                                "  Commercial Safety: WARNING — contains non-commercial/copyleft pack(s): {}",
                                one_line(&restricted.join(", "))
                            );
                        }
                        outln!("  Packages ({}):", bundle.packages.len());
                        for m in &members {
                            outln!(
                                "    - {:<22} {:>6.1} MB  [{} · {}]",
                                m["id"].as_str().unwrap_or("?"),
                                megabytes(m["size_bytes"].as_u64().unwrap_or(0)),
                                one_line(m["license"].as_str().unwrap_or("?")),
                                if m["commercial_safe"].as_bool().unwrap_or(false) {
                                    "COMMERCIAL-SAFE"
                                } else {
                                    "NON-COMMERCIAL/RESTRICTED"
                                }
                            );
                        }
                    }
                    return ExitCode::Match;
                }

                let found = pm
                    .list_installed()
                    .unwrap_or_default()
                    .into_iter()
                    .find(|m| m.id == id)
                    .or_else(|| all_manifests.into_iter().find(|m| m.id == id));
                let Some(mut m) = found else {
                    errln!("picgrep: pack `{id}` not found");
                    return ExitCode::Error;
                };
                redact_manifest(&mut m);
                if json {
                    output::print_json(&serde_json::json!({
                        "manifest": m,
                        "installed": installed_ids.contains(&m.id),
                        "commercial_safe": m.is_commercial_friendly(),
                        "is_tier2": m.is_tier2()
                    }));
                } else {
                    let badge = if m.is_commercial_friendly() {
                        "COMMERCIAL-SAFE"
                    } else {
                        "NON-COMMERCIAL/RESTRICTED"
                    };
                    outln!("Pack: {}@{}", m.id, one_line(&m.version));
                    outln!(
                        "  Status:      {}",
                        if installed_ids.contains(&m.id) {
                            "installed"
                        } else {
                            "available"
                        }
                    );
                    outln!("  Role/Runner: {} / {}", m.role, one_line(&m.runner));
                    outln!("  Cost/Est:    {} (~{:.1} ms)", m.cost, m.default_est_ms());
                    outln!("  License:     {} [{}]", one_line(&m.license), badge);
                    outln!("  Description: {}", one_line(&m.description));
                    if let Some(plugin) = &m.plugin {
                        outln!("  Plugin:      {}", one_line(&plugin.target()));
                    }
                    outln!(
                        "  Classes/Tags: {} classes, {} tags",
                        m.classes.len(),
                        m.tags.len()
                    );
                    let weights = m.weights.iter().map(|f| ("Weight", f));
                    let assets = m.assets.iter().map(|f| ("Asset", f));
                    for (kind, file) in weights.chain(assets) {
                        outln!(
                            "  {:<12} {} ({:.2} MB) sha256={}",
                            format!("{kind}:"),
                            file.name,
                            megabytes(file.size_bytes.unwrap_or(0)),
                            file.sha256
                        );
                        outln!("               {}", one_line(&file.url));
                    }
                }
                ExitCode::Match
            }
            PackCommands::Add {
                id,
                from,
                role,
                runner,
                classes,
                tags,
                sha256,
                license,
                description,
                conf,
                input_size,
                color_order,
                scale,
                decode_grid,
                commercial_only,
                skip_validate,
                json,
            } => {
                let parsed_role = match role.to_ascii_lowercase().as_str() {
                    "detector" => Role::Detector,
                    "classifier" => Role::Classifier,
                    "enricher" => Role::Enricher,
                    "ocr" => Role::Ocr,
                    "open_vocab" | "open-vocab" | "clip" => Role::OpenVocab,
                    other => {
                        errln!("picgrep pack add: unknown role `{other}` (expected detector, classifier, enricher, ocr)");
                        return ExitCode::Error;
                    }
                };
                let parsed_color = match color_order.to_ascii_lowercase().as_str() {
                    "rgb" => ColorOrder::Rgb,
                    "bgr" => ColorOrder::Bgr,
                    other => {
                        errln!(
                            "picgrep pack add: unknown color-order `{other}` (expected rgb or bgr)"
                        );
                        return ExitCode::Error;
                    }
                };
                let parsed_scale = match scale.to_ascii_lowercase().as_str() {
                    "unit" => InputScale::Unit,
                    "raw255" => InputScale::Raw255,
                    "symmetric" => InputScale::Symmetric,
                    "imagenet" => InputScale::Imagenet,
                    other => {
                        errln!("picgrep pack add: unknown scale `{other}` (expected unit, raw255, symmetric, imagenet)");
                        return ExitCode::Error;
                    }
                };
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        errln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let spec = CustomPackSpec {
                    id,
                    from,
                    role: parsed_role,
                    runner,
                    classes,
                    tags,
                    sha256,
                    license,
                    description,
                    default_conf: conf,
                    input_size: input_size.map(|n| [n, n]),
                    cost: None,
                    preprocess: PreprocessSpec {
                        color_order: parsed_color,
                        scale: parsed_scale,
                        decode_grid,
                        ..PreprocessSpec::default()
                    },
                    commercial_only,
                };
                let added = if skip_validate {
                    pm.add_custom_pack(&spec).map(|report| PackAddition::Added {
                        report: Box::new(report),
                        check: None,
                    })
                } else {
                    let cfg = pm.load_config().unwrap_or_default();
                    pm.add_custom_pack_checked(&spec, |manifest| {
                        let report =
                            picgrep_runners::validate_pack_live(manifest, pm.paths(), &cfg);
                        let report = Box::new(report);
                        if report.supported {
                            Ok(Some(report))
                        } else {
                            Err(report)
                        }
                    })
                };
                let (rep, validation) = match added {
                    Ok(PackAddition::Added { report, check }) => (report, check),
                    Ok(PackAddition::Rejected(refused)) => {
                        if json {
                            output::print_json(&refused);
                        } else {
                            errln!(
                                "picgrep pack add: UNSUPPORTED model for `{}` (runner `{}`):",
                                refused.package_id,
                                one_line(&refused.runner)
                            );
                            for err in &refused.errors {
                                errln!("  ERROR: {err}");
                            }
                            for w in &refused.warnings {
                                errln!("  WARN:  {w}");
                            }
                            for n in &refused.notes {
                                errln!("  NOTE:  {n}");
                            }
                            errln!(
                                "  Nothing was installed or changed. Pass `--skip-validate` only for debugging."
                            );
                        }
                        return ExitCode::Error;
                    }
                    Err(e) => {
                        errln!("picgrep pack add: {e}");
                        return ExitCode::Error;
                    }
                };
                if json {
                    output::print_json(&serde_json::json!({
                        "added": rep,
                        "validation": validation,
                    }));
                    return ExitCode::Match;
                }
                outln!(
                    "Added custom pack `{}` [{} · {}] ({} labels{})",
                    rep.package_id,
                    rep.role,
                    rep.runner,
                    rep.labels_count,
                    if rep.labels_auto_discovered {
                        ", auto-discovered from Hugging Face config.json"
                    } else {
                        ""
                    }
                );
                outln!("  Source:   {}", rep.resolved_url);
                outln!("  SHA-256:  {}", rep.sha256);
                outln!("  Manifest: {}", rep.manifest_path);
                for (given, name) in &rep.renamed_labels {
                    outln!("  Label:    {} -> {name}", one_line(given));
                }
                if let Some(report) = validation {
                    outln!(
                        "  Verified: LIVE ONNX DRY-RUN OK ({:.1} ms)",
                        report.dry_run_ms.unwrap_or(0.0)
                    );
                    for w in &report.warnings {
                        outln!("  WARN:     {w}");
                    }
                    for n in &report.notes {
                        outln!("  NOTE:     {n}");
                    }
                }
                ExitCode::Match
            }
            PackCommands::Validate { id, all, json } => {
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        errln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let cfg = pm.load_config().unwrap_or_default();
                let manifests = if all {
                    match pm.list_installed() {
                        Ok(ms) => ms,
                        Err(e) => {
                            errln!("picgrep pack validate: {e}");
                            return ExitCode::Error;
                        }
                    }
                } else if let Some(ref pid) = id {
                    let installed = pm.list_installed().unwrap_or_default();
                    match installed.into_iter().find(|m| m.id == *pid) {
                        Some(m) => vec![m],
                        None => {
                            errln!("picgrep pack validate: `{pid}` is not installed. Run `picgrep install {pid}`, or `picgrep pack add` for a model of your own, first.");
                            return ExitCode::Error;
                        }
                    }
                } else {
                    errln!("picgrep pack validate: specify `<id>` or pass `--all`.");
                    return ExitCode::Error;
                };

                let mut reports = Vec::with_capacity(manifests.len());
                let mut all_ok = true;
                for m in &manifests {
                    let vrep = picgrep_runners::validate_pack_live(m, pm.paths(), &cfg);
                    if !vrep.supported {
                        all_ok = false;
                    }
                    reports.push(vrep);
                }

                if json {
                    output::print_json(&reports);
                } else {
                    for r in &reports {
                        let status = if r.supported { "OK" } else { "UNSUPPORTED" };
                        let ms = r
                            .dry_run_ms
                            .map(|v| format!(" ({v:.1} ms)"))
                            .unwrap_or_default();
                        let comm = if r.commercial_safe {
                            "COMMERCIAL-SAFE"
                        } else {
                            "NON-COMMERCIAL/RESTRICTED"
                        };
                        outln!(
                            "[{status}] {:<22} runner={:<16} license={} [{}]{ms}",
                            r.package_id,
                            one_line(&r.runner),
                            one_line(&r.license),
                            comm
                        );
                        for err in &r.errors {
                            outln!("    ERROR: {err}");
                        }
                        for w in &r.warnings {
                            outln!("    WARN:  {w}");
                        }
                    }
                }

                if all_ok {
                    ExitCode::Match
                } else {
                    ExitCode::Error
                }
            }
        },
        Commands::Registry { action } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match action {
                RegistryCommands::Add { name, url } => match pm.add_registry(&name, &url) {
                    Ok(synced) => {
                        outln!(
                            "Added registry `{name}` ({}); synced {synced} package manifests.",
                            redact_url(&url)
                        );
                        ExitCode::Match
                    }
                    Err(e) => {
                        errln!("picgrep: {e}");
                        ExitCode::Error
                    }
                },
                RegistryCommands::List => match pm.load_config() {
                    Ok(cfg) => {
                        for r in cfg.registries {
                            let is_built_in = PackageSource::from_registry_name(&r.name)
                                == PackageSource::BuiltIn;
                            let note = if is_built_in { " (built in)" } else { "" };
                            outln!("{:<16} {}", format!("{}{note}", r.name), redact_url(&r.url));
                        }
                        ExitCode::Match
                    }
                    Err(e) => {
                        errln!("picgrep: {e}");
                        ExitCode::Error
                    }
                },
            }
        }
        Commands::Cache { action } => {
            let db = paths.cache_db();
            let result = match action {
                CacheCommands::Stats { json } => CacheStore::open(&db)
                    .and_then(|store| store.stats())
                    .map(|stats| print_cache_stats(&stats, json)),
                CacheCommands::Clear { package } => match package {
                    Some(package) => {
                        CacheStore::open(&db).and_then(|store| store.clear_package(&package))
                    }
                    // Also repairs a file that cannot be opened.
                    None => CacheStore::clear_file(&db),
                }
                .map(|deleted| outln!("Cleared {deleted} cached entries.")),
            };
            match result {
                Ok(()) => ExitCode::Match,
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Trust { package, version } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match trust(&pm, &package, version.as_deref()) {
                Ok(m) => {
                    outln!("Trusted Tier-2 plugin `{}@{}`.", m.id, one_line(&m.version));
                    if let Some(plugin) = &m.plugin {
                        outln!("  {}", one_line(&plugin.target()));
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Setup {
            bundle,
            with_clip,
            commercial_only,
            manifest_only,
            registry,
            json,
        } => {
            let pm = match PackageManager::new(paths.clone()) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let opts = InstallOptions {
                commercial_only,
                manifest_only,
                ..Default::default()
            };
            let mut installed_reports = Vec::new();
            match install(&pm, &bundle, registry.as_deref(), &opts) {
                Ok(reps) => installed_reports.extend(reps),
                Err(e) => {
                    errln!("picgrep setup: failed to install `{bundle}`: {e}");
                    errln!(
                        "picgrep setup: hint: if you are inside an offline sandbox, zero-ML filters (-blur, -dark, red/blue, --similar) already work without setup; run `picgrep setup` once with internet access to cache ONNX weights."
                    );
                    return ExitCode::Error;
                }
            }
            if with_clip {
                match install(&pm, "clip/open", Some("official"), &opts) {
                    Ok(reps) => installed_reports.extend(reps),
                    Err(e) => {
                        errln!("picgrep setup: failed to install `clip/open`: {e}");
                        return ExitCode::Error;
                    }
                }
            }
            let cfg = pm.load_config().unwrap_or_default();
            let diag =
                picgrep_runners::probe_runtime_diagnostics(Some(&paths), cfg.execution_provider);
            if json {
                let payload = serde_json::json!({
                    "version": env!("CARGO_PKG_VERSION"),
                    "picgrep_home": paths.root().display().to_string(),
                    "offline_ready": diag.init_ok && !manifest_only,
                    "zero_ml_ready": true,
                    "onnx_runtime_ok": diag.init_ok,
                    "onnx_runtime_version": diag.ort_version,
                    "execution_providers": diag.available_providers,
                    "installed": installed_reports,
                });
                output::print_json(&payload);
            } else {
                outln!(
                    "picgrep setup complete (v{}, home: {})",
                    env!("CARGO_PKG_VERSION"),
                    paths.root().display()
                );
                for r in &installed_reports {
                    outln!(
                        "  [ok] {}@{} [{} · {}] ({}, weights verified: {}, reused: {})",
                        r.package_id,
                        one_line(&r.version),
                        r.role,
                        r.cost,
                        one_line(&r.license),
                        r.weights_verified,
                        r.weights_reused_from_store
                    );
                }
                outln!(
                    "  ONNX Runtime: {} | Providers: {}",
                    if diag.init_ok {
                        diag.ort_version.as_deref().unwrap_or("OK")
                    } else {
                        "NOT FOUND (zero-ML filters still work offline)"
                    },
                    if diag.available_providers.is_empty() {
                        "none".to_string()
                    } else {
                        diag.available_providers.join(", ")
                    }
                );
                outln!("  Sandbox ready: run with `PICGREP_OFFLINE=1` or `--no-auto-install` for air-gapped sessions.");
            }
            ExitCode::Match
        }
        Commands::Doctor => doctor::run(&paths),
        Commands::Update {
            check,
            force,
            version,
            json,
        } => {
            let opts = update::UpdateOptions {
                check,
                force,
                version,
                json,
            };
            match update::run_update(&paths, &opts) {
                Ok(()) => ExitCode::Match,
                Err(e) => {
                    errln!("picgrep update: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Plan {
            query,
            json,
            commercial_only,
        } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let installed = match pm.list_installed() {
                Ok(m) => m,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let mut usable = installed.clone();
            let mut available = match pm.available_manifests() {
                Ok(m) => m,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            if commercial_only {
                usable.retain(|m| m.is_commercial_friendly());
                available.retain(|m| m.is_commercial_friendly());
            }
            let bundles = pm.available_bundles().unwrap_or_default();
            let config = match pm.load_config() {
                Ok(config) => config,
                Err(e) => {
                    errln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let preferences = pack_preferences(&config);
            match advise_search(&query, &usable, &available, &bundles, &preferences) {
                Ok(mut report) => {
                    let paths = pm.paths();
                    add_ignored_preferences(
                        &mut report,
                        paths,
                        &config,
                        &installed,
                        commercial_only,
                    );
                    if json {
                        output::print_json(&report);
                    } else {
                        outln!("{}", report.format_human().trim_end_matches('\n'));
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    errln!("{e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Mcp => match picgrep_mcp::run_stdio_server(paths) {
            Ok(()) => ExitCode::Match,
            Err(e) => {
                errln!("picgrep: {e}");
                ExitCode::Error
            }
        },
    }
}
