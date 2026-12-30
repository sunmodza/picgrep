//! Unix-first CLI binary for `picgrep` (FR-5.1, FR-5.2, FR-5.3, FR-5.4, FR-2.1, FR-4.3).

mod preview;

mod update;

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;
use std::sync::Arc;

use clap::{Parser, Subcommand};
use picgrep_cache::CacheStore;
use picgrep_core::{ColorOrder, InputScale, PicgrepPaths, PreprocessSpec, Role};
use picgrep_engine::{
    advise_query, generate_contact_sheet, ContactSheetOptions, ExitCode, MatchRecord, SearchEngine,
    SearchInput, SearchOptions,
};
use picgrep_registry::{CustomPackSpec, InstallOptions, PackageManager};
use picgrep_runners::{compute_visual_embedding, decode_image_file_with_limit};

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

    /// Stop after matching at most N images
    #[arg(long = "limit")]
    limit: Option<usize>,

    /// Return Top-N highest-scoring matches (for `--similar`) or limit results
    #[arg(short = 't', long = "top")]
    top: Option<usize>,

    /// Rank matches by visual similarity to a reference image (standalone or combined with a DSL query)
    #[arg(long = "similar", value_name = "IMAGE")]
    similar: Option<PathBuf>,

    /// Display inline terminal image previews via Kitty Graphics Protocol (Kitty/Ghostty/iTerm2/WezTerm/Konsole)
    #[arg(short = 'p', long = "preview")]
    preview: bool,

    /// Preview thumbnail height in pixels when using `-p` / `--preview`
    #[arg(short = 'H', long = "preview-height", default_value_t = 240)]
    preview_height: u32,

    /// Exclude files or directories matching a glob/gitignore pattern (repeatable, e.g. `--exclude '*.png'`)
    #[arg(long = "exclude", value_name = "PATTERN")]
    exclude: Vec<String>,

    /// Skip images larger than this many megapixels to guard against OOM (pass `none` or `0` to disable)
    #[arg(long = "max-image-megapixels", default_value = "100")]
    max_image_megapixels: String,

    /// Show Dry-Run execution plan, cache hit ratio, and per-image predicate trace
    #[arg(long = "explain")]
    explain: bool,

    /// Render matched images (with bounding boxes & filenames) into a contact sheet image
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

    /// Launch interactive manifest-driven TUI (`picgrep -i`)
    #[arg(short = 'i', long = "interactive")]
    interactive: bool,

    /// Scene query DSL expression (e.g. `cat{2} on sofa -dog`, `-blur red`)
    #[arg(value_name = "QUERY", allow_hyphen_values = true)]
    query: Option<String>,

    /// Files or directories to scan (reads paths from stdin if piped or `-`)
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
        /// Package ID or `@bundle/<name>`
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
    /// Explicitly trust a Tier-2 external plugin package version before execution
    Trust {
        /// Package ID of the Tier-2 plugin
        package: String,
        /// Explicit version to trust (defaults to installed version)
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
        /// Output structured JSON readiness report
        #[arg(long = "json")]
        json: bool,
    },
    /// Inspect ONNX Runtime library detection, execution providers, and installed model weights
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
        /// Capability role: `detector`, `classifier`, `ocr`, or `open_vocab`
        #[arg(long = "role", default_value = "detector")]
        role: String,
        /// Optional Tier-1 ONNX runner (`onnx-yolo`, `onnx-detr`, `onnx-classifier`, `onnx-enricher`, `onnx-seg`, `onnx-pose`, `onnx-ocr`, `onnx-clip`, `onnx-siglip`, `onnx-embed`, `onnx-score`)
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
        #[arg(long = "input-size")]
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
        /// Skip live ONNX Runtime compatibility dry-run validation after adding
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
    std::process::exit(code as i32);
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
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };

    if let Some(cmd) = cli.command {
        return run_subcommand(cmd, paths);
    }

    if cli.interactive {
        match picgrep_tui::run_interactive(paths, cli.query, cli.paths, cli.recursive) {
            Ok(_) => return ExitCode::Match,
            Err(e) => {
                eprintln!("picgrep: {e}");
                return ExitCode::Error;
            }
        }
    }

    if cli.similar.is_some() {
        return run_similar_or_hybrid(&cli, paths);
    }

    let Some(ref query) = cli.query else {
        eprintln!(
            "picgrep: missing <QUERY> (try `picgrep --help`, `picgrep --similar <img.jpg>`, or `picgrep -i`)"
        );
        return ExitCode::Error;
    };

    run_query(query, &cli, paths)
}

fn parse_max_megapixels(raw: &str) -> Result<Option<f64>, String> {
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

fn run_similar_or_hybrid(cli: &Cli, paths: PicgrepPaths) -> ExitCode {
    let ref_path = cli.similar.as_ref().expect("checked is_some");
    let max_mp = match parse_max_megapixels(&cli.max_image_megapixels) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };
    let ref_img = match decode_image_file_with_limit(ref_path, max_mp) {
        Ok(img) => img,
        Err(e) => {
            eprintln!(
                "picgrep: cannot decode --similar reference image `{}`: {e}",
                ref_path.display()
            );
            return ExitCode::Error;
        }
    };
    let ref_embedding = compute_visual_embedding(&ref_img);

    // Disambiguate `picgrep --similar ref.jpg ./photos` (no DSL query) vs
    // `picgrep --similar ref.jpg "-blur -dog" ./photos` (hybrid DSL + similarity ranking).
    let mut effective_cli = cli.clone();
    let dsl_query: Option<String> = match (&cli.query, cli.paths.is_empty()) {
        (Some(q), true) if std::path::Path::new(q).exists() => {
            effective_cli.paths = vec![PathBuf::from(q)];
            effective_cli.query = None;
            None
        }
        (Some(q), _) => Some(q.clone()),
        (None, _) => None,
    };

    if let Some(q) = dsl_query {
        return run_query_with_similarity(&q, &effective_cli, paths, Some(ref_embedding));
    }

    // Standalone image-to-image visual search (zero ML packs required!)
    let read_stdin = (effective_cli.paths.len() == 1 && effective_cli.paths[0].as_os_str() == "-")
        || (effective_cli.paths.is_empty() && !io::stdin().is_terminal());
    let input = if read_stdin {
        let stdin = io::stdin();
        let stdin_paths: Vec<PathBuf> = stdin
            .lock()
            .lines()
            .map_while(Result::ok)
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .map(PathBuf::from)
            .collect();
        SearchInput::StdinPaths(stdin_paths)
    } else {
        SearchInput::Paths(effective_cli.paths.clone())
    };

    let opts = SearchOptions {
        recursive: effective_cli.recursive,
        invert_match: false,
        limit: None,
        no_cache: effective_cli.no_cache,
        explain: effective_cli.explain,
        exclude_patterns: effective_cli.exclude.clone(),
        max_megapixels: max_mp,
        similarity_ref: Some(ref_embedding.clone()),
        ..Default::default()
    };

    let cache = Arc::new(CacheStore::open_in_memory().expect("in-memory cache"));
    let engine = SearchEngine::with_runners(Vec::new(), std::collections::BTreeMap::new(), cache);
    let (mut records, _scanned, _corrupt) =
        match engine.execute_similarity_only(&ref_embedding, input, &opts) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("picgrep: {e}");
                return ExitCode::Error;
            }
        };

    let top_n = effective_cli.top.or(effective_cli.limit).unwrap_or(10);
    if records.len() > top_n {
        records.truncate(top_n);
    }
    emit_ranked_records(&records, &effective_cli)
}

fn emit_ranked_records(records: &[MatchRecord], cli: &Cli) -> ExitCode {
    if cli.count {
        println!("{}", records.len());
    } else if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(records).unwrap_or_default()
        );
    } else {
        let stdout = io::stdout();
        let mut out = stdout.lock();
        for rec in records {
            if cli.jsonl {
                if let Ok(line) = serde_json::to_string(rec) {
                    let _ = writeln!(out, "{line}");
                }
            } else if cli.null_terminated {
                let _ = write!(out, "{}\0", rec.path.display());
            } else {
                if cli.preview {
                    let _ = preview::render_kitty_preview(
                        &rec.path,
                        &rec.matched_boxes,
                        cli.preview_height,
                        &mut out,
                    );
                }
                if let Some(score) = rec.similarity_score {
                    if cli.files_with_matches {
                        let _ = writeln!(out, "{}", rec.path.display());
                    } else {
                        let _ = writeln!(out, "{score:.3}\t{}", rec.path.display());
                    }
                } else {
                    let _ = writeln!(out, "{}", rec.path.display());
                }
            }
        }
        let _ = out.flush();
    }

    if let Some(sheet_path) = &cli.contact_sheet {
        if !records.is_empty() {
            if let Err(e) =
                generate_contact_sheet(records, sheet_path, &ContactSheetOptions::default())
            {
                eprintln!("picgrep: {e}");
                return ExitCode::Error;
            }
        }
    }

    if records.is_empty() {
        ExitCode::NoMatch
    } else {
        ExitCode::Match
    }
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
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.search(&query, commercial_only) {
                Ok(results) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&results).unwrap_or_default()
                        );
                    } else if results.is_empty() {
                        println!("No packages found matching `{query}`.");
                        return ExitCode::NoMatch;
                    } else {
                        for m in &results {
                            let tier = if m.is_tier2() { "tier-2" } else { "tier-1" };
                            println!(
                                "{:<18} v{:<7} [{} · {} · {}]  license: {}  {}",
                                m.id, m.version, m.role, m.cost, tier, m.license, m.description
                            );
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Install {
            package,
            commercial_only,
            manifest_only,
            force,
        } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let opts = InstallOptions {
                commercial_only,
                manifest_only,
                force,
            };
            match pm.install(&package, &opts) {
                Ok(reports) => {
                    for r in reports {
                        let commercial_tag = if r.commercial_friendly {
                            "commercial-ok"
                        } else {
                            "NON-COMMERCIAL"
                        };
                        println!(
                            "Installed {}@{} [{} · {}] (license: {} [{}], weights verified: {}, reused: {})",
                            r.package_id,
                            r.version,
                            r.role,
                            r.cost,
                            r.license,
                            commercial_tag,
                            r.weights_verified,
                            r.weights_reused_from_store
                        );
                        if r.is_tier2 {
                            println!(
                                "  note: Tier-2 external plugin; run `picgrep trust {}` before first execution",
                                r.package_id
                            );
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Remove { package } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.remove(&package) {
                Ok(()) => {
                    println!("Removed package `{package}`.");
                    ExitCode::Match
                }
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Models { json } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.list_installed() {
                Ok(models) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&models).unwrap_or_default()
                        );
                    } else if models.is_empty() {
                        println!("No models installed. Run `picgrep install @bundle/starter` or `picgrep install core/quality`.");
                    } else {
                        for m in &models {
                            println!(
                                "{:<18} v{:<7} [{} · {}]  runner: {:<16}  license: {}",
                                m.id, m.version, m.role, m.cost, m.runner, m.license
                            );
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Vocab { json } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match pm.vocab() {
                Ok(entries) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&entries).unwrap_or_default()
                        );
                    } else if entries.is_empty() {
                        println!("No vocabulary available (no models installed).");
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
                                format!("  aliases: {}", v.aliases.join(", "))
                            };
                            let coll = if v.collision {
                                "  [COLLISION: use namespace:term]"
                            } else {
                                ""
                            };
                            println!("{:<18} {}{}{}", v.term, provs, alias_str, coll);
                        }
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    eprintln!("picgrep: {e}");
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
                        eprintln!("picgrep: {e}");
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
                        eprintln!("picgrep: {e}");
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
                            .filter_map(|pid| {
                                all_manifests.iter().find(|m| &m.id == pid).and_then(|m| {
                                    if !m.is_commercial_friendly() {
                                        Some(format!("{} ({})", m.id, m.license))
                                    } else {
                                        None
                                    }
                                })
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
                                "size_bytes": m.weights.iter().chain(m.assets.iter()).filter_map(|w| w.size_bytes).sum::<u64>(),
                                "description": m.description
                            })
                        })
                        .collect();
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "packs": pack_rows,
                            "bundles": bundle_rows
                        }))
                        .unwrap_or_default()
                    );
                } else {
                    println!("Packs ({}):", filtered.len());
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
                        let mb: f64 = m
                            .weights
                            .iter()
                            .chain(m.assets.iter())
                            .filter_map(|w| w.size_bytes)
                            .sum::<u64>() as f64
                            / (1024.0 * 1024.0);
                        println!(
                            "  {:<22} {:<15} {:<10} {:>6.1} MB  [{:<9}]  {} [{}]",
                            m.id, m.runner, m.role, mb, status, m.license, badge
                        );
                    }
                    println!("\nBundles ({}):", bundle_rows.len());
                    for b in &bundle_rows {
                        let bid = b["id"].as_str().unwrap_or("");
                        let safe = b["commercial_safe"].as_bool().unwrap_or(false);
                        let restricted: Vec<&str> = b["non_commercial_members"]
                            .as_array()
                            .map(|a| a.iter().filter_map(|v| v.as_str()).collect())
                            .unwrap_or_default();
                        if safe {
                            println!(
                                "  {:<22} [COMMERCIAL-SAFE]  {}",
                                bid,
                                b["description"].as_str().unwrap_or("")
                            );
                        } else {
                            println!(
                                "  {:<22} [WARNING: includes non-commercial/copyleft: {}]  {}",
                                bid,
                                restricted.join(", "),
                                b["description"].as_str().unwrap_or("")
                            );
                        }
                    }
                }
                ExitCode::Match
            }
            PackCommands::Info { id, json } => {
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        eprintln!("picgrep: {e}");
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
                        eprintln!("picgrep: bundle `{id}` not found");
                        return ExitCode::Error;
                    };
                    let mut members = Vec::new();
                    let mut restricted = Vec::new();
                    for pid in &bundle.packages {
                        if let Some(m) = all_manifests.iter().find(|m| &m.id == pid) {
                            if !m.is_commercial_friendly() {
                                restricted.push(format!("{} ({})", m.id, m.license));
                            }
                            members.push(serde_json::json!({
                                "id": m.id,
                                "runner": m.runner,
                                "license": m.license,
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
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&serde_json::json!({
                                "bundle": format!("@bundle/{}", bundle.name),
                                "description": bundle.description,
                                "commercial_safe": safe,
                                "non_commercial_members": restricted,
                                "members": members
                            }))
                            .unwrap_or_default()
                        );
                    } else {
                        println!("Bundle: @bundle/{}", bundle.name);
                        println!("  Description: {}", bundle.description);
                        if safe {
                            println!(
                                "  Commercial Safety: COMMERCIAL-SAFE (all members MIT/Apache-2.0)"
                            );
                        } else {
                            println!(
                                "  Commercial Safety: WARNING — contains non-commercial/copyleft pack(s): {}",
                                restricted.join(", ")
                            );
                        }
                        println!("  Packages ({}):", bundle.packages.len());
                        for m in &members {
                            println!(
                                "    - {:<22} [{} · {}]",
                                m["id"].as_str().unwrap_or("?"),
                                m["license"].as_str().unwrap_or("?"),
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
                let Some(m) = found else {
                    eprintln!("picgrep: pack `{id}` not found");
                    return ExitCode::Error;
                };
                if json {
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&serde_json::json!({
                            "manifest": m,
                            "installed": installed_ids.contains(&m.id),
                            "commercial_safe": m.is_commercial_friendly(),
                            "is_tier2": m.is_tier2()
                        }))
                        .unwrap_or_default()
                    );
                } else {
                    let badge = if m.is_commercial_friendly() {
                        "COMMERCIAL-SAFE"
                    } else {
                        "NON-COMMERCIAL/RESTRICTED"
                    };
                    println!("Pack: {}@{}", m.id, m.version);
                    println!(
                        "  Status:      {}",
                        if installed_ids.contains(&m.id) {
                            "installed"
                        } else {
                            "available"
                        }
                    );
                    println!("  Role/Runner: {} / {}", m.role, m.runner);
                    println!("  Cost/Est:    {} (~{:.1} ms)", m.cost, m.default_est_ms());
                    println!("  License:     {} [{}]", m.license, badge);
                    println!("  Description: {}", m.description);
                    println!(
                        "  Classes/Tags: {} classes, {} tags",
                        m.classes.len(),
                        m.tags.len()
                    );
                    for w in &m.weights {
                        let mb = w.size_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0);
                        println!(
                            "  Weight:      {} ({:.2} MB) sha256={}",
                            w.name, mb, w.sha256
                        );
                    }
                    for a in &m.assets {
                        let mb = a.size_bytes.unwrap_or(0) as f64 / (1024.0 * 1024.0);
                        println!(
                            "  Asset:       {} ({:.2} MB) sha256={}",
                            a.name, mb, a.sha256
                        );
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
                        eprintln!("picgrep pack add: unknown role `{other}` (expected detector, classifier, ocr, open_vocab)");
                        return ExitCode::Error;
                    }
                };
                let parsed_color = match color_order.to_ascii_lowercase().as_str() {
                    "rgb" => ColorOrder::Rgb,
                    "bgr" => ColorOrder::Bgr,
                    other => {
                        eprintln!(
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
                        eprintln!("picgrep pack add: unknown scale `{other}` (expected unit, raw255, symmetric, imagenet)");
                        return ExitCode::Error;
                    }
                };
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        eprintln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let spec = CustomPackSpec {
                    id,
                    from,
                    role: parsed_role,
                    runner,
                    classes: classes
                        .into_iter()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                    tags: tags
                        .into_iter()
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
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
                match pm.add_custom_pack(&spec) {
                    Ok(rep) => {
                        let mut validation_report = None;
                        if !skip_validate {
                            let cfg = pm.load_config().unwrap_or_default();
                            if let Ok(raw) = std::fs::read_to_string(&rep.manifest_path) {
                                if let Ok(manifest) = picgrep_core::Manifest::from_yaml(&raw) {
                                    let vrep = picgrep_runners::validate_pack_live(
                                        &manifest,
                                        pm.paths(),
                                        &cfg,
                                    );
                                    if !vrep.supported {
                                        // Roll back broken pack manifest so unsupported models never sit silently installed.
                                        let _ = std::fs::remove_dir_all(
                                            pm.paths().package_dir(&rep.package_id),
                                        );
                                        if json {
                                            println!(
                                                "{}",
                                                serde_json::to_string_pretty(&vrep)
                                                    .unwrap_or_default()
                                            );
                                        } else {
                                            eprintln!(
                                                "picgrep pack add: UNSUPPORTED model for `{}` (runner `{}`):",
                                                rep.package_id, rep.runner
                                            );
                                            for err in &vrep.errors {
                                                eprintln!("  ERROR: {err}");
                                            }
                                            for w in &vrep.warnings {
                                                eprintln!("  WARN:  {w}");
                                            }
                                            eprintln!(
                                                "  Rolled back `{}` so no broken pack remains installed. Pass `--skip-validate` only for debugging.",
                                                rep.package_id
                                            );
                                        }
                                        return ExitCode::Error;
                                    }
                                    validation_report = Some(vrep);
                                }
                            }
                        }
                        if json {
                            let payload = serde_json::json!({
                                "added": rep,
                                "validation": validation_report,
                            });
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&payload).unwrap_or_default()
                            );
                        } else {
                            println!(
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
                            println!("  Source:   {}", rep.resolved_url);
                            println!("  SHA-256:  {}", rep.sha256);
                            println!("  Manifest: {}", rep.manifest_path);
                            if let Some(ref vrep) = validation_report {
                                println!(
                                    "  Verified: LIVE ONNX DRY-RUN OK ({:.1} ms)",
                                    vrep.dry_run_ms.unwrap_or(0.0)
                                );
                                for w in &vrep.warnings {
                                    println!("  WARN:     {w}");
                                }
                            }
                        }
                        ExitCode::Match
                    }
                    Err(e) => {
                        eprintln!("picgrep pack add: {e}");
                        ExitCode::Error
                    }
                }
            }
            PackCommands::Validate { id, all, json } => {
                let pm = match PackageManager::new(paths) {
                    Ok(pm) => pm,
                    Err(e) => {
                        eprintln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                };
                let cfg = pm.load_config().unwrap_or_default();
                let manifests = if all {
                    match pm.list_installed() {
                        Ok(ms) => ms,
                        Err(e) => {
                            eprintln!("picgrep pack validate: {e}");
                            return ExitCode::Error;
                        }
                    }
                } else if let Some(ref pid) = id {
                    let installed = pm.list_installed().unwrap_or_default();
                    match installed.into_iter().find(|m| m.id == *pid) {
                        Some(m) => vec![m],
                        None => {
                            eprintln!("picgrep pack validate: `{pid}` is not installed. Run `picgrep install {pid}` first.");
                            return ExitCode::Error;
                        }
                    }
                } else {
                    eprintln!("picgrep pack validate: specify `<id>` or pass `--all`.");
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
                    println!(
                        "{}",
                        serde_json::to_string_pretty(&reports).unwrap_or_default()
                    );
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
                        println!(
                            "[{status}] {:<22} runner={:<16} license={} [{}]{ms}",
                            r.package_id, r.runner, r.license, comm
                        );
                        for err in &r.errors {
                            println!("    ERROR: {err}");
                        }
                        for w in &r.warnings {
                            println!("    WARN:  {w}");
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
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            match action {
                RegistryCommands::Add { name, url } => {
                    match pm.add_registry(&name, &url) {
                        Ok(synced) => {
                            println!("Added registry `{name}` ({url}); synced {synced} package manifests.");
                            ExitCode::Match
                        }
                        Err(e) => {
                            eprintln!("picgrep: {e}");
                            ExitCode::Error
                        }
                    }
                }
                RegistryCommands::List => match pm.load_config() {
                    Ok(cfg) => {
                        for r in cfg.registries {
                            println!("{:<16} {}", r.name, r.url);
                        }
                        ExitCode::Match
                    }
                    Err(e) => {
                        eprintln!("picgrep: {e}");
                        ExitCode::Error
                    }
                },
            }
        }
        Commands::Cache { action } => match CacheStore::open(&paths.cache_db()) {
            Ok(store) => match action {
                CacheCommands::Stats { json } => match store.stats() {
                    Ok(stats) => {
                        if json {
                            println!(
                                "{}",
                                serde_json::to_string_pretty(&stats).unwrap_or_default()
                            );
                        } else {
                            println!(
                                "Cache DB: {} ({} bytes)",
                                stats
                                    .db_path
                                    .as_ref()
                                    .map(|p| p.display().to_string())
                                    .unwrap_or_else(|| "<in-memory>".into()),
                                stats.db_file_bytes
                            );
                            println!(
                                "Total entries: {} ({} payload bytes)",
                                stats.total_entries, stats.total_payload_bytes
                            );
                            for p in stats.packages {
                                println!(
                                    "  {}@{}: {} entries ({} bytes)",
                                    p.package_id, p.package_version, p.entries, p.payload_bytes
                                );
                            }
                        }
                        ExitCode::Match
                    }
                    Err(e) => {
                        eprintln!("picgrep: {e}");
                        ExitCode::Error
                    }
                },
                CacheCommands::Clear { package } => {
                    let res = match package {
                        Some(pkg) => store.clear_package(&pkg),
                        None => store.clear_all(),
                    };
                    match res {
                        Ok(deleted) => {
                            println!("Cleared {deleted} cached entries.");
                            ExitCode::Match
                        }
                        Err(e) => {
                            eprintln!("picgrep: {e}");
                            ExitCode::Error
                        }
                    }
                }
            },
            Err(e) => {
                eprintln!("picgrep: {e}");
                ExitCode::Error
            }
        },
        Commands::Trust { package, version } => {
            let pm = match PackageManager::new(paths) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let ver = match version {
                Some(v) => v,
                None => match pm.list_installed() {
                    Ok(list) => match list.into_iter().find(|m| m.id == package) {
                        Some(m) => m.version,
                        None => {
                            eprintln!("picgrep: package `{package}` is not installed");
                            return ExitCode::Error;
                        }
                    },
                    Err(e) => {
                        eprintln!("picgrep: {e}");
                        return ExitCode::Error;
                    }
                },
            };
            let mut cfg = match pm.load_config() {
                Ok(c) => c,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            cfg.trust_plugin(&package, &ver);
            if let Err(e) = pm.save_config(&cfg) {
                eprintln!("picgrep: {e}");
                return ExitCode::Error;
            }
            println!("Trusted Tier-2 plugin `{package}@{ver}`.");
            ExitCode::Match
        }
        Commands::Setup {
            bundle,
            with_clip,
            commercial_only,
            manifest_only,
            json,
        } => {
            let pm = match PackageManager::new(paths.clone()) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let opts = InstallOptions {
                commercial_only,
                manifest_only,
                force: false,
            };
            let mut installed_reports = Vec::new();
            match pm.install(&bundle, &opts) {
                Ok(reps) => installed_reports.extend(reps),
                Err(e) => {
                    eprintln!("picgrep setup: failed to install `{bundle}`: {e}");
                    eprintln!(
                        "picgrep setup: hint: if you are inside an offline sandbox, zero-ML filters (-blur, -dark, red/blue, --similar) already work without setup; run `picgrep setup` once with internet access to cache ONNX weights."
                    );
                    return ExitCode::Error;
                }
            }
            if with_clip {
                match pm.install("clip/open", &opts) {
                    Ok(reps) => installed_reports.extend(reps),
                    Err(e) => {
                        eprintln!("picgrep setup: failed to install `clip/open`: {e}");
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
                println!(
                    "{}",
                    serde_json::to_string_pretty(&payload).unwrap_or_default()
                );
            } else {
                println!(
                    "picgrep setup complete (v{}, home: {})",
                    env!("CARGO_PKG_VERSION"),
                    paths.root().display()
                );
                for r in &installed_reports {
                    println!(
                        "  [ok] {}@{} [{} · {}] ({}, weights verified: {}, reused: {})",
                        r.package_id,
                        r.version,
                        r.role,
                        r.cost,
                        r.license,
                        r.weights_verified,
                        r.weights_reused_from_store
                    );
                }
                println!(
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
                println!("  Sandbox ready: run with `PICGREP_OFFLINE=1` or `--no-auto-install` for air-gapped sessions.");
            }
            ExitCode::Match
        }
        Commands::Doctor => {
            let pm = match PackageManager::new(paths.clone()) {
                Ok(pm) => pm,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let cfg = pm.load_config().unwrap_or_default();
            let diag =
                picgrep_runners::probe_runtime_diagnostics(Some(&paths), cfg.execution_provider);
            println!("picgrep doctor (v{})", env!("CARGO_PKG_VERSION"));
            println!("  PICGREP_HOME: {}", paths.root().display());
            println!(
                "  Execution provider pref: {}",
                cfg.execution_provider.as_str()
            );
            match &diag.info.dylib_path {
                Some(p) => println!("  ONNX Runtime library: FOUND ({})", p.display()),
                None => println!(
                    "  ONNX Runtime library: NOT FOUND (place `{}` in `{}` or set ORT_DYLIB_PATH)",
                    picgrep_runners::onnxruntime_lib_name(),
                    paths.root().join("runtime").display()
                ),
            }
            if diag.init_ok {
                println!("  ONNX Runtime init: OK");
            } else {
                println!(
                    "  ONNX Runtime init: FAILED ({})",
                    diag.init_error.as_deref().unwrap_or("unknown error")
                );
            }
            if let Some(ver) = &diag.ort_version {
                println!("  ONNX Runtime version: {ver}");
            }
            if let Some(info) = &diag.ort_build_info {
                println!("  ONNX Runtime build: {info}");
            }
            if !diag.available_providers.is_empty() {
                println!(
                    "  Available execution providers: {}",
                    diag.available_providers.join(", ")
                );
            }
            if diag.is_windows_system_v17 {
                println!(
                    "  Note: Using Windows inbox `C:\\Windows\\System32\\onnxruntime.dll` (v1.17) — CPU fallback only, supports ONNX opset <= 17. For DirectML/CUDA GPU acceleration or opset 18+, place a newer `onnxruntime.dll` in `{}` or set `ORT_DYLIB_PATH`.",
                    paths.root().join("runtime").display()
                );
            }
            match pm.list_installed() {
                Ok(models) => {
                    println!("  Installed models: {}", models.len());
                    for m in models {
                        let missing: usize = m
                            .weights
                            .iter()
                            .filter(|w| !paths.weight_file(&w.sha256).exists())
                            .count();
                        let status = if m.weights.is_empty() {
                            "ready (built-in)".to_string()
                        } else if missing == 0 {
                            let dict_note = match &m.preprocess.dict_file {
                                Some(df) => {
                                    let exists = paths.package_dir(&m.id).join(df).exists();
                                    if exists {
                                        format!(", dict `{df}` ready")
                                    } else {
                                        format!(", WARNING: dict `{df}` missing")
                                    }
                                }
                                None => String::new(),
                            };
                            format!("ready ({} weight(s) verified{dict_note})", m.weights.len())
                        } else {
                            format!("missing {missing}/{} weight file(s)", m.weights.len())
                        };
                        println!(
                            "    - {}@{} [{} · {}]: {}",
                            m.id, m.version, m.role, m.cost, status
                        );
                    }
                }
                Err(e) => println!("  Installed models: ERROR ({e})"),
            }
            ExitCode::Match
        }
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
                    eprintln!("picgrep update: {e}");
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
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let mut installed = match pm.list_installed() {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            let mut available = match pm.available_manifests() {
                Ok(m) => m,
                Err(e) => {
                    eprintln!("picgrep: {e}");
                    return ExitCode::Error;
                }
            };
            if commercial_only {
                installed.retain(|m| m.is_commercial_friendly());
                available.retain(|m| m.is_commercial_friendly());
            }
            let bundles = pm.available_bundles().unwrap_or_default();
            match advise_query(&query, &installed, &available, &bundles) {
                Ok(report) => {
                    if json {
                        println!(
                            "{}",
                            serde_json::to_string_pretty(&report).unwrap_or_default()
                        );
                    } else {
                        print!("{}", report.format_human());
                    }
                    ExitCode::Match
                }
                Err(e) => {
                    eprintln!("{e}");
                    ExitCode::Error
                }
            }
        }
        Commands::Mcp => match picgrep_mcp::run_stdio_server(paths) {
            Ok(()) => ExitCode::Match,
            Err(e) => {
                eprintln!("picgrep: {e}");
                ExitCode::Error
            }
        },
    }
}

fn run_query(query: &str, cli: &Cli, paths: PicgrepPaths) -> ExitCode {
    run_query_with_similarity(query, cli, paths, None)
}

fn run_query_with_similarity(
    query: &str,
    cli: &Cli,
    paths: PicgrepPaths,
    similarity_ref: Option<Vec<f32>>,
) -> ExitCode {
    let max_mp = match parse_max_megapixels(&cli.max_image_megapixels) {
        Ok(v) => v,
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };
    let pm = match PackageManager::new(paths.clone()) {
        Ok(pm) => pm,
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };

    // Bootstrap zero-weight built-ins (`core/quality`, `core/color`) if nothing is installed yet.
    if pm.list_installed().map(|m| m.is_empty()).unwrap_or(false) {
        let _ = pm.ensure_builtins_installed();
    }

    let mut manifests = match pm.list_installed() {
        Ok(m) => m,
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };
    if cli.commercial_only {
        manifests.retain(|m| m.is_commercial_friendly());
    }

    // Smart first-run auto-install: if the query needs a starter ONNX pack (`yolo/coco`, `ocr/rapid`,
    // `core/quality`, `core/color`) that isn't installed yet, install only the needed starter pack(s)
    // automatically unless disabled via `--no-auto-install`, `PICGREP_NO_AUTO_INSTALL`, or `PICGREP_OFFLINE`.
    maybe_auto_install_starter_packs(query, cli, &pm, &mut manifests);

    let config = match pm.load_config() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };

    let cache = match if cli.no_cache {
        CacheStore::open_in_memory()
    } else {
        CacheStore::open(&paths.cache_db())
    } {
        Ok(c) => Arc::new(c),
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };

    let engine = match SearchEngine::from_installed(manifests, &paths, &config, cache) {
        Ok(e) => e,
        Err(e) => {
            eprintln!("picgrep: {e}");
            return ExitCode::Error;
        }
    };

    // Pure dry-run `--explain` when no paths and terminal stdin
    let read_stdin = (cli.paths.len() == 1 && cli.paths[0].as_os_str() == "-")
        || (cli.paths.is_empty() && !io::stdin().is_terminal());

    if cli.explain && cli.paths.is_empty() && !read_stdin {
        return match engine.plan_query(query) {
            Ok((_resolved, plan)) => {
                print!("{}", plan.format_dry_run());
                ExitCode::Match
            }
            Err(e) => {
                eprintln!("{e}");
                ExitCode::Error
            }
        };
    }

    let input = if read_stdin {
        let stdin = io::stdin();
        let stdin_paths: Vec<PathBuf> = stdin
            .lock()
            .lines()
            .map_while(Result::ok)
            .map(|l| l.trim().to_string())
            .filter(|l| !l.is_empty())
            .map(PathBuf::from)
            .collect();
        SearchInput::StdinPaths(stdin_paths)
    } else {
        SearchInput::Paths(cli.paths.clone())
    };

    let has_open_vocab_stage = engine
        .plan_query(query)
        .map(|(_r, p)| p.stages.iter().any(|s| !s.open_vocab_prompts.is_empty()))
        .unwrap_or(false);
    let open_vocab_rank_mode =
        similarity_ref.is_none() && cli.top.is_some() && has_open_vocab_stage;
    let ranking_mode = similarity_ref.is_some() || open_vocab_rank_mode;
    let effective_limit = if ranking_mode {
        None
    } else {
        cli.limit.or(cli.top)
    };
    let opts = SearchOptions {
        recursive: cli.recursive,
        invert_match: cli.invert_match,
        limit: effective_limit,
        no_cache: cli.no_cache,
        explain: cli.explain,
        exclude_patterns: cli.exclude.clone(),
        max_megapixels: max_mp,
        similarity_ref,
        open_vocab_rank_mode,
        ..Default::default()
    };

    let mut collected_matches: Vec<MatchRecord> = Vec::new();
    let collect_needed = cli.json || cli.contact_sheet.is_some() || ranking_mode;
    let stdout = io::stdout();

    let summary = match engine.execute(query, input, &opts, |rec| {
        if collect_needed {
            collected_matches.push(rec.clone());
        }
        if !ranking_mode && !cli.count && !cli.json {
            let mut out = stdout.lock();
            if cli.jsonl {
                if let Ok(line) = serde_json::to_string(rec) {
                    let _ = writeln!(out, "{line}");
                }
            } else if cli.null_terminated {
                let _ = write!(out, "{}\0", rec.path.display());
            } else {
                if cli.preview {
                    let _ = preview::render_kitty_preview(
                        &rec.path,
                        &rec.matched_boxes,
                        cli.preview_height,
                        &mut out,
                    );
                }
                // Both default and `-l` stream matching paths immediately to stdout (FR-5.2)
                let _ = writeln!(out, "{}", rec.path.display());
            }
            let _ = out.flush();
        }
    }) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            let msg = e.to_string();
            if auto_install_disabled(cli) && (msg.contains("E102") || msg.contains("E105")) {
                eprintln!(
                    "picgrep: offline/sandbox note: automatic model downloads are disabled (`PICGREP_OFFLINE=1` / `--no-auto-install`). Run `picgrep setup` once with network access to preload weights, or use zero-ML offline filters (`-blur`, `-dark`, `red`/`blue`, `landscape`, `hd`, `--similar <img.jpg>`)."
                );
            }
            return ExitCode::Error;
        }
    };

    if ranking_mode {
        collected_matches.sort_by(|a, b| {
            let sb = b.similarity_score.unwrap_or(f32::NEG_INFINITY);
            let sa = a.similarity_score.unwrap_or(f32::NEG_INFINITY);
            sb.total_cmp(&sa).then_with(|| a.path.cmp(&b.path))
        });
        let top_n = cli.top.or(cli.limit).unwrap_or(10);
        if collected_matches.len() > top_n {
            collected_matches.truncate(top_n);
        }
        if cli.explain {
            eprint!("{}", summary.format_explain());
        }
        return emit_ranked_records(&collected_matches, cli);
    }

    if cli.count {
        println!("{}", summary.total_matched);
    } else if cli.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&collected_matches).unwrap_or_default()
        );
    }

    if let Some(sheet_path) = &cli.contact_sheet {
        if !collected_matches.is_empty() {
            if let Err(e) = generate_contact_sheet(
                &collected_matches,
                sheet_path,
                &ContactSheetOptions::default(),
            ) {
                eprintln!("picgrep: {e}");
                return ExitCode::Error;
            }
        }
    }

    if cli.explain {
        eprint!("{}", summary.format_explain());
    }

    if summary.total_matched > 0 {
        ExitCode::Match
    } else {
        ExitCode::NoMatch
    }
}

/// Starter pack IDs eligible for zero-friction first-run auto-installation.
/// All are Tier-1 zero-code ONNX/built-in packs under permissive MIT / Apache-2.0 licenses.
const AUTO_INSTALL_STARTER_IDS: &[&str] = &["core/quality", "core/color", "yolo/coco", "ocr/rapid"];

fn auto_install_disabled(cli: &Cli) -> bool {
    if cli.no_auto_install {
        return true;
    }
    for key in ["PICGREP_NO_AUTO_INSTALL", "PICGREP_OFFLINE"] {
        if let Ok(val) = std::env::var(key) {
            let trimmed = val.trim().to_ascii_lowercase();
            if !trimmed.is_empty() && trimmed != "0" && trimmed != "false" {
                return true;
            }
        }
    }
    false
}

fn maybe_auto_install_starter_packs(
    query: &str,
    cli: &Cli,
    pm: &PackageManager,
    manifests: &mut Vec<picgrep_core::Manifest>,
) {
    if auto_install_disabled(cli) {
        return;
    }
    // Check if the query already resolves cleanly with installed packs.
    if picgrep_dsl::compile_query(query, manifests).is_ok() {
        return;
    }

    // Consult the query advisor to see which starter packs would satisfy the missing terms.
    let Ok(available) = pm.available_manifests() else {
        return;
    };
    let bundles = pm.available_bundles().unwrap_or_default();
    let Ok(report) = advise_query(query, manifests, &available, &bundles) else {
        return;
    };

    let needed: Vec<String> = report
        .missing_packs_to_install
        .iter()
        .map(|p| p.id.clone())
        .filter(|id| AUTO_INSTALL_STARTER_IDS.contains(&id.as_str()))
        .collect();

    if needed.is_empty() {
        return;
    }

    let opts = InstallOptions {
        commercial_only: cli.commercial_only,
        manifest_only: false,
        force: false,
    };

    let mut installed_any = false;
    for pkg_id in &needed {
        eprintln!(
            "picgrep: auto-installing starter pack `{pkg_id}` for this query (disable with --no-auto-install)..."
        );
        match pm.install(pkg_id, &opts) {
            Ok(reports) => {
                for rep in reports {
                    eprintln!(
                        "picgrep: ready `{}`@{} [{} · {}] ({})",
                        rep.package_id, rep.version, rep.role, rep.cost, rep.license
                    );
                }
                installed_any = true;
            }
            Err(err) => {
                eprintln!("picgrep: warning: auto-install of `{pkg_id}` failed (offline or sandboxed network?): {err}");
                eprintln!(
                    "picgrep: self-healing hint: run `picgrep setup` (or `picgrep install {pkg_id}`) once outside the sandbox to cache SHA-256 verified weights. Inside an offline sandbox right now, zero-ML filters (`-blur`, `-dark`, `red`/`blue`/colors, `landscape`, `hd`, `--similar <img.jpg>`) work with zero downloads."
                );
            }
        }
    }

    if installed_any {
        if let Ok(mut refreshed) = pm.list_installed() {
            if cli.commercial_only {
                refreshed.retain(|m| m.is_commercial_friendly());
            }
            *manifests = refreshed;
        }
    }
}
