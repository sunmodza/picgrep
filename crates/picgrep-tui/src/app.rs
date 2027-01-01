use std::path::PathBuf;
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{Manifest, PicgrepConfig, PicgrepPaths};
use picgrep_dsl::{compile_query_with, PackPreferences};
use picgrep_engine::{
    pack_preferences, EngineError, SearchEngine, SearchInput, SearchOptions, WarningKind, Warnings,
};
use picgrep_registry::starter::built_in_packs;
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph, Wrap};
use ratatui::Frame;

use crate::autocomplete::{apply_suggestion, suggest_with, Suggestion};

/// Rows that PageUp and PageDown move the match list.
const MATCH_SCROLL_ROWS: usize = 10;

/// Lines for a warning in the scope box. Two hold a long path on an 80 column terminal.
const WARNING_LINES: u16 = 2;

/// What `picgrep -i` starts with.
#[derive(Debug, Clone, Default)]
pub struct InteractiveOptions {
    /// Query to start with. It is searched at once.
    pub query: Option<String>,
    /// Files and folders to search; empty means the current folder.
    pub paths: Vec<PathBuf>,
    /// Use and suggest only packs whose licence allows commercial use.
    pub commercial_only: bool,
    /// Options for every search. `no_cache` also keeps the cache file closed. `explain`, `similarity_ref` and
    /// `open_vocab_rank_mode` are ignored, because the match list is neither explained nor ranked. So is
    /// `warnings`: nothing may be printed over the screen, which shows the warnings itself.
    pub search: SearchOptions,
}

/// Live validation state of the current query in the TUI.
#[derive(Debug, Clone)]
pub enum DiagnosticState {
    Empty,
    Valid {
        plan_summary: String,
        notes: Vec<String>,
    },
    Invalid(String),
}

/// Interactive TUI application state (`picgrep -i`, FR-3.1, FR-3.2, FR-3.3).
pub struct TuiApp {
    pub query: String,
    pub cursor: usize,
    /// The packs whose words are suggested.
    pub manifests: Vec<Manifest>,
    pub suggestions: Vec<Suggestion>,
    pub selected_suggestion: usize,
    pub diagnostic: DiagnosticState,
    pub matched_paths: Vec<PathBuf>,
    /// First row of `matched_paths` that is shown.
    pub match_offset: usize,
    pub total_scanned: u64,
    pub skipped: u64,
    /// Other problems of the last search, e.g. a folder that does not exist.
    pub warnings: Vec<String>,
    pub elapsed_ms: u64,
    /// The query that produced `matched_paths`. They are marked as old when it differs from `query`.
    pub results_query: Option<String>,
    /// Why the last search failed, until the query is edited.
    pub search_error: Option<String>,
    pub search_paths: Vec<PathBuf>,
    pub search_options: SearchOptions,
    pub preferences: PackPreferences,
    pub engine: Option<SearchEngine>,
}

impl TuiApp {
    /// Starts with `manifests` and `engine` as they are: `commercial_only` is applied by [`Self::from_paths`].
    pub fn new(
        manifests: Vec<Manifest>,
        options: InteractiveOptions,
        preferences: PackPreferences,
        engine: Option<SearchEngine>,
    ) -> Self {
        let query = options.query.unwrap_or_default();
        let cursor = query.len();
        let mut app = Self {
            query,
            cursor,
            manifests,
            suggestions: Vec::new(),
            selected_suggestion: 0,
            diagnostic: DiagnosticState::Empty,
            matched_paths: Vec::new(),
            match_offset: 0,
            total_scanned: 0,
            skipped: 0,
            warnings: Vec::new(),
            elapsed_ms: 0,
            results_query: None,
            search_error: None,
            search_paths: options.paths,
            search_options: SearchOptions {
                explain: false,
                similarity_ref: None,
                open_vocab_rank_mode: false,
                ..options.search
            },
            preferences,
            engine,
        };
        app.refresh_analysis();
        app
    }

    pub fn from_paths(paths: PicgrepPaths, options: InteractiveOptions) -> Result<Self, String> {
        let pm = picgrep_registry::PackageManager::new(paths.clone()).map_err(|e| e.to_string())?;
        // In a home that cannot be written, searches still work.
        let _ = pm.set_up_new_home();
        let mut manifests = pm.list_installed().map_err(|e| e.to_string())?;
        if options.commercial_only {
            manifests.retain(Manifest::is_commercial_friendly);
        }
        let config = PicgrepConfig::load(&paths.config_file()).map_err(|e| e.to_string())?;
        let preferences = pack_preferences(&config);
        let cache = if options.search.no_cache {
            CacheStore::open_in_memory()
        } else {
            CacheStore::open_or_recreate(&paths.cache_db())
        };
        let cache = Arc::new(cache.map_err(|e| e.to_string())?);
        let engine = SearchEngine::from_installed(manifests.clone(), &paths, &config, cache)
            .map_err(|e| e.to_string())?;
        // Searches use the built-in packs too, so their words are suggested.
        let mut built_in = built_in_packs();
        built_in.retain(|pack| !manifests.iter().any(|m| m.id == pack.id));
        manifests.extend(built_in);
        Ok(Self::new(manifests, options, preferences, Some(engine)))
    }

    pub fn insert_char(&mut self, ch: char) {
        self.query.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
        self.refresh_analysis();
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = self.query[..self.cursor]
            .char_indices()
            .next_back()
            .map(|(i, _)| i)
            .unwrap_or(0);
        self.query.drain(prev..self.cursor);
        self.cursor = prev;
        self.refresh_analysis();
    }

    pub fn clear_query(&mut self) {
        self.query.clear();
        self.cursor = 0;
        self.refresh_analysis();
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = self.query[..self.cursor]
                .char_indices()
                .next_back()
                .map(|(i, _)| i)
                .unwrap_or(0);
            self.refresh_suggestions();
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.query.len() {
            if let Some(ch) = self.query[self.cursor..].chars().next() {
                self.cursor += ch.len_utf8();
            }
            self.refresh_suggestions();
        }
    }

    pub fn next_suggestion(&mut self) {
        if !self.suggestions.is_empty() {
            self.selected_suggestion = (self.selected_suggestion + 1) % self.suggestions.len();
        }
    }

    pub fn prev_suggestion(&mut self) {
        if !self.suggestions.is_empty() {
            self.selected_suggestion = if self.selected_suggestion == 0 {
                self.suggestions.len() - 1
            } else {
                self.selected_suggestion - 1
            };
        }
    }

    pub fn scroll_matches_down(&mut self) {
        let last = self.matched_paths.len().saturating_sub(1);
        self.match_offset = (self.match_offset + MATCH_SCROLL_ROWS).min(last);
    }

    pub fn scroll_matches_up(&mut self) {
        self.match_offset = self.match_offset.saturating_sub(MATCH_SCROLL_ROWS);
    }

    pub fn accept_suggestion(&mut self) {
        if let Some(s) = self.suggestions.get(self.selected_suggestion).cloned() {
            let (new_q, new_c) = apply_suggestion(&self.query, self.cursor, &s);
            self.query = new_q;
            self.cursor = new_c;
            self.refresh_analysis();
        }
    }

    pub fn refresh_suggestions(&mut self) {
        self.suggestions =
            suggest_with(&self.query, self.cursor, &self.manifests, &self.preferences);
        self.selected_suggestion = 0;
    }

    /// Recomputes autocomplete suggestions and static scope diagnostics on every edit.
    pub fn refresh_analysis(&mut self) {
        self.refresh_suggestions();
        self.search_error = None;
        if self.query.trim().is_empty() {
            self.diagnostic = DiagnosticState::Empty;
            self.clear_results();
            return;
        }
        let compiled = match &self.engine {
            Some(engine) => engine.compile(&self.query),
            None => compile_query_with(&self.query, &self.manifests, &self.preferences)
                .map_err(EngineError::from),
        };
        match compiled {
            Ok(mut rq) => {
                // The box has few lines, so the notes that matter on every run come first.
                rq.notes.sort_by_key(|n| !n.kind.always_shown());
                let stages = rq
                    .requirements
                    .iter()
                    .map(|r| format!("{} ({})", r.package_id, r.cost))
                    .collect::<Vec<_>>()
                    .join(" -> ");
                let notes = rq.notes.into_iter().map(|n| n.message).collect();
                self.diagnostic = DiagnosticState::Valid {
                    plan_summary: stages,
                    notes,
                };
            }
            Err(e) => {
                self.diagnostic = DiagnosticState::Invalid(e.to_string());
            }
        }
    }

    fn clear_results(&mut self) {
        self.matched_paths.clear();
        self.match_offset = 0;
        self.total_scanned = 0;
        self.skipped = 0;
        self.warnings.clear();
        self.elapsed_ms = 0;
        self.results_query = None;
    }

    /// Executes the currently valid query against `search_paths` and updates live matches.
    pub fn run_live_search(&mut self) {
        if !matches!(self.diagnostic, DiagnosticState::Valid { .. }) {
            return;
        }
        let Some(engine) = &self.engine else {
            return;
        };
        let mut found = Vec::new();
        let warnings = Warnings::silent();
        let options = SearchOptions {
            warnings: warnings.clone(),
            ..self.search_options.clone()
        };
        let result = engine.execute(
            &self.query,
            SearchInput::Paths(self.search_paths.clone()),
            &options,
            |rec| found.push(rec.path.clone()),
        );
        self.clear_results();
        match result {
            Ok(summary) => {
                self.matched_paths = found;
                self.total_scanned = summary.total_scanned;
                self.skipped = summary.corrupt_skipped;
                // The title counts the skipped images, and the scope check already shows the fallback.
                let mut warnings = warnings.all();
                warnings.retain(|w| {
                    !matches!(
                        w.kind,
                        WarningKind::SkippedImage | WarningKind::OpenVocabFallback
                    )
                });
                self.warnings = warnings.into_iter().map(|w| w.message).collect();
                self.elapsed_ms = summary.elapsed_ms;
                self.results_query = Some(self.query.clone());
                self.search_error = None;
            }
            Err(e) => self.search_error = Some(e.to_string()),
        }
    }

    /// Title of the match list, with the important part first: an 80 column terminal shows 38 characters of it.
    fn matches_title(&self) -> String {
        match &self.results_query {
            None => " Matches ".to_string(),
            Some(old) if *old != self.query => {
                format!(" Old matches (Enter): \"{old}\" ")
            }
            Some(_) => {
                let skipped = match self.skipped {
                    0 => String::new(),
                    n => format!(", {n} skipped"),
                };
                let time = match self.elapsed_ms {
                    ms @ 0..=999 => format!("{ms} ms"),
                    ms => format!("{:.1} s", ms as f64 / 1000.0),
                };
                format!(
                    " {} of {} match{skipped} ({time}) ",
                    self.matched_paths.len(),
                    self.total_scanned,
                )
            }
        }
    }

    /// The first warning of the last search, while its results belong to the current query.
    fn warning_text(&self) -> Option<String> {
        if self.results_query.as_ref() != Some(&self.query) {
            return None;
        }
        let (first, more) = self.warnings.split_first()?;
        let more = match more.len() {
            0 => String::new(),
            n => format!(" (and {n} more)"),
        };
        Some(format!("    warning{more}: {first}"))
    }

    /// Renders the full TUI layout onto a `ratatui::Frame`.
    pub fn render(&self, f: &mut Frame<'_>) {
        let warning = self.warning_text();
        // Extra lines, so that a warning does not push out the plan or a note.
        let warning_lines = if warning.is_some() { WARNING_LINES } else { 0 };
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3),                 // Query input bar
                Constraint::Length(5 + warning_lines), // Static scope diagnostic & plan banner
                Constraint::Min(8),                    // Split: Autocomplete | Live matches
                Constraint::Length(1),                 // Keybind footer
            ])
            .split(f.area());

        // 1. Query input bar
        let input_block = Block::default()
            .borders(Borders::ALL)
            .title(" picgrep -i  |  Scene Query ");
        let input_area = input_block.inner(chunks[0]);
        let (visible, cursor_column) = self.visible_query(input_area.width);
        let input = Paragraph::new(visible)
            .style(Style::default().fg(Color::White))
            .block(input_block);
        f.render_widget(input, chunks[0]);
        if !input_area.is_empty() {
            f.set_cursor_position((input_area.x + cursor_column, input_area.y));
        }

        // 2. Static diagnostic / execution plan bar
        let (diag_text, diag_color) = match (&self.search_error, &self.diagnostic) {
            (Some(err), _) => (format!("Search failed: {err}"), Color::Red),
            (None, DiagnosticState::Empty) => (
                "Type a scene query (e.g. `-blur red`, `cat{2} on sofa`, `text:\"Error\"`)."
                    .to_string(),
                Color::DarkGray,
            ),
            (
                None,
                DiagnosticState::Valid {
                    plan_summary,
                    notes,
                },
            ) => {
                let mut msg = format!("OK  Plan: {plan_summary}");
                for n in notes {
                    msg.push_str(&format!("\n    note: {n}"));
                }
                (msg, Color::Green)
            }
            (None, DiagnosticState::Invalid(err)) => (err.clone(), Color::Red),
        };
        let diag_block = Block::default()
            .borders(Borders::ALL)
            .title(" Static Scope Check ");
        let [diag_area, warning_area] =
            Layout::vertical([Constraint::Min(0), Constraint::Length(warning_lines)])
                .areas(diag_block.inner(chunks[1]));
        f.render_widget(diag_block, chunks[1]);
        let diag_widget = Paragraph::new(diag_text)
            .style(Style::default().fg(diag_color))
            .wrap(Wrap { trim: false });
        f.render_widget(diag_widget, diag_area);
        if let Some(warning) = warning {
            let warning_widget = Paragraph::new(warning)
                .style(Style::default().fg(Color::Yellow))
                .wrap(Wrap { trim: false });
            f.render_widget(warning_widget, warning_area);
        }

        // 3. Middle split: Autocomplete suggestions (left) & Live Matches (right)
        let mid = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(chunks[2]);

        // Both lists have a border above and below.
        let rows = usize::from(chunks[2].height.saturating_sub(2));
        let first_suggestion = (self.selected_suggestion + 1).saturating_sub(rows);
        let suggestion_items: Vec<ListItem<'_>> = self
            .suggestions
            .iter()
            .enumerate()
            .skip(first_suggestion)
            .take(rows)
            .map(|(idx, s)| {
                let style = if idx == self.selected_suggestion {
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Cyan)
                        .add_modifier(Modifier::BOLD)
                } else {
                    Style::default().fg(Color::White)
                };
                let mut spans = vec![
                    Span::styled(format!("{:<18} ", s.label), style),
                    Span::styled(s.badge.clone(), Style::default().fg(Color::Yellow)),
                ];
                if let Some(d) = &s.detail {
                    spans.push(Span::styled(
                        format!("  {d}"),
                        Style::default().fg(Color::DarkGray),
                    ));
                }
                ListItem::new(Line::from(spans))
            })
            .collect();
        let sugg_list = List::new(suggestion_items).block(
            Block::default()
                .borders(Borders::ALL)
                .title(format!(" Autocomplete ({}) ", self.suggestions.len())),
        );
        f.render_widget(sugg_list, mid[0]);

        let width = usize::from(mid[1].width.saturating_sub(2));
        let match_items: Vec<ListItem<'_>> = self
            .matched_paths
            .iter()
            .skip(self.match_offset)
            .take(rows)
            .map(|p| ListItem::new(end_of_path(p.display().to_string(), width)))
            .collect();
        let mut match_block = Block::default()
            .borders(Borders::ALL)
            .title(self.matches_title());
        if match_items.len() < self.matched_paths.len() {
            match_block = match_block.title_bottom(format!(
                " {}-{} of {} (PgUp/PgDn) ",
                self.match_offset + 1,
                self.match_offset + match_items.len(),
                self.matched_paths.len()
            ));
        }
        f.render_widget(List::new(match_items).block(match_block), mid[1]);

        // 4. Footer. It fits into 80 columns; the keys that scroll are named below a list that needs them.
        let footer = Paragraph::new(
            " Esc: quit | Enter: search | Tab: accept | Up/Down: select | Ctrl+U: clear ",
        )
        .style(Style::default().fg(Color::DarkGray));
        f.render_widget(footer, chunks[3]);
    }

    /// The part of the query that fits into `width` columns with the cursor in it, and the cursor's column there.
    /// Columns are display columns: a CJK character takes two and a Thai vowel sign none.
    fn visible_query(&self, width: u16) -> (&str, u16) {
        let last_column = usize::from(width.saturating_sub(1));
        let before = &self.query[..self.cursor];
        let column = |start: usize| Span::raw(&before[start..]).width();
        let start = before
            .char_indices()
            .map(|(i, _)| i)
            .find(|&i| column(i) <= last_column)
            .unwrap_or(self.cursor);
        (&self.query[start..], column(start) as u16)
    }
}

/// Cuts a path that is wider than `width` display columns at the front, because the file name is at its end.
fn end_of_path(path: String, width: usize) -> String {
    let fits = |text: &str, width: usize| Span::raw(text).width() <= width;
    if fits(&path, width) {
        return path;
    }
    let Some(width) = width.checked_sub(1) else {
        return String::new();
    };
    let start = path
        .char_indices()
        .map(|(at, _)| at)
        .find(|&at| fits(&path[at..], width))
        .unwrap_or(path.len());
    format!("…{}", &path[start..])
}
