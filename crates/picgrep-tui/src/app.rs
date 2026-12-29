use std::path::PathBuf;
use std::sync::Arc;

use picgrep_cache::CacheStore;
use picgrep_core::{Manifest, PicgrepConfig, PicgrepPaths};
use picgrep_dsl::compile_query;
use picgrep_engine::{SearchEngine, SearchInput, SearchOptions};
use ratatui::layout::{Constraint, Direction, Layout};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, List, ListItem, Paragraph, Wrap};
use ratatui::Frame;

use crate::autocomplete::{apply_suggestion, suggest, Suggestion};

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
    pub manifests: Vec<Manifest>,
    pub suggestions: Vec<Suggestion>,
    pub selected_suggestion: usize,
    pub diagnostic: DiagnosticState,
    pub matched_paths: Vec<PathBuf>,
    pub total_scanned: u64,
    pub elapsed_ms: u64,
    pub search_paths: Vec<PathBuf>,
    pub recursive: bool,
    pub engine: Option<SearchEngine>,
}

impl TuiApp {
    pub fn new(
        manifests: Vec<Manifest>,
        initial_query: Option<String>,
        search_paths: Vec<PathBuf>,
        recursive: bool,
        engine: Option<SearchEngine>,
    ) -> Self {
        let query = initial_query.unwrap_or_default();
        let cursor = query.len();
        let mut app = Self {
            query,
            cursor,
            manifests,
            suggestions: Vec::new(),
            selected_suggestion: 0,
            diagnostic: DiagnosticState::Empty,
            matched_paths: Vec::new(),
            total_scanned: 0,
            elapsed_ms: 0,
            search_paths,
            recursive,
            engine,
        };
        app.refresh_analysis();
        app
    }

    pub fn from_paths(
        paths: PicgrepPaths,
        initial_query: Option<String>,
        search_paths: Vec<PathBuf>,
        recursive: bool,
    ) -> Result<Self, String> {
        let pm = picgrep_registry::PackageManager::new(paths.clone()).map_err(|e| e.to_string())?;
        if pm.list_installed().map(|m| m.is_empty()).unwrap_or(false) {
            let _ = pm.ensure_builtins_installed();
        }
        let manifests = pm.list_installed().map_err(|e| e.to_string())?;
        let config = PicgrepConfig::load(&paths.config_file()).map_err(|e| e.to_string())?;
        let cache = Arc::new(CacheStore::open(&paths.cache_db()).map_err(|e| e.to_string())?);
        let engine = SearchEngine::from_installed(manifests.clone(), &paths, &config, cache)
            .map_err(|e| e.to_string())?;
        Ok(Self::new(
            manifests,
            initial_query,
            search_paths,
            recursive,
            Some(engine),
        ))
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

    pub fn accept_suggestion(&mut self) {
        if let Some(s) = self.suggestions.get(self.selected_suggestion).cloned() {
            let (new_q, new_c) = apply_suggestion(&self.query, self.cursor, &s);
            self.query = new_q;
            self.cursor = new_c;
            self.refresh_analysis();
        }
    }

    pub fn refresh_suggestions(&mut self) {
        self.suggestions = suggest(&self.query, self.cursor, &self.manifests);
        if self.selected_suggestion >= self.suggestions.len() {
            self.selected_suggestion = 0;
        }
    }

    /// Recomputes autocomplete suggestions and static scope diagnostics on every edit.
    pub fn refresh_analysis(&mut self) {
        self.refresh_suggestions();
        if self.query.trim().is_empty() {
            self.diagnostic = DiagnosticState::Empty;
            self.matched_paths.clear();
            self.total_scanned = 0;
            return;
        }
        match compile_query(&self.query, &self.manifests) {
            Ok(rq) => {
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

    /// Executes the currently valid query against `search_paths` and updates live matches.
    pub fn run_live_search(&mut self) {
        if !matches!(self.diagnostic, DiagnosticState::Valid { .. }) {
            return;
        }
        let Some(engine) = &self.engine else {
            return;
        };
        let mut found = Vec::new();
        let opts = SearchOptions {
            recursive: self.recursive,
            ..Default::default()
        };
        if let Ok(summary) = engine.execute(
            &self.query,
            SearchInput::Paths(self.search_paths.clone()),
            &opts,
            |rec| found.push(rec.path.clone()),
        ) {
            self.matched_paths = found;
            self.total_scanned = summary.total_scanned;
            self.elapsed_ms = summary.elapsed_ms;
        }
    }

    /// Renders the full TUI layout onto a `ratatui::Frame`.
    pub fn render(&self, f: &mut Frame<'_>) {
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(3), // Query input bar
                Constraint::Length(5), // Static scope diagnostic & plan banner
                Constraint::Min(8),    // Split: Autocomplete | Live matches
                Constraint::Length(1), // Keybind footer
            ])
            .split(f.area());

        // 1. Query input bar
        let input = Paragraph::new(self.query.as_str())
            .style(Style::default().fg(Color::White))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" picgrep -i  |  Scene Query "),
            );
        f.render_widget(input, chunks[0]);

        // 2. Static diagnostic / execution plan bar
        let (diag_text, diag_color) = match &self.diagnostic {
            DiagnosticState::Empty => (
                "Type a scene query (e.g. `-blur red`, `cat{2} on sofa`, `text:\"Error\"`)."
                    .to_string(),
                Color::DarkGray,
            ),
            DiagnosticState::Valid {
                plan_summary,
                notes,
            } => {
                let mut msg = format!("OK  Plan: {plan_summary}");
                for n in notes {
                    msg.push_str(&format!("\n    note: {n}"));
                }
                (msg, Color::Green)
            }
            DiagnosticState::Invalid(err) => (err.clone(), Color::Red),
        };
        let diag_widget = Paragraph::new(diag_text)
            .style(Style::default().fg(diag_color))
            .wrap(Wrap { trim: false })
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title(" Static Scope Check "),
            );
        f.render_widget(diag_widget, chunks[1]);

        // 3. Middle split: Autocomplete suggestions (left) & Live Matches (right)
        let mid = Layout::default()
            .direction(Direction::Horizontal)
            .constraints([Constraint::Percentage(50), Constraint::Percentage(50)])
            .split(chunks[2]);

        let suggestion_items: Vec<ListItem<'_>> = self
            .suggestions
            .iter()
            .enumerate()
            .take(20)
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

        let match_items: Vec<ListItem<'_>> = self
            .matched_paths
            .iter()
            .take(50)
            .map(|p| ListItem::new(p.display().to_string()))
            .collect();
        let matches_title = format!(
            " Matches: {} / {} scanned ({} ms) ",
            self.matched_paths.len(),
            self.total_scanned,
            self.elapsed_ms
        );
        let match_list = List::new(match_items)
            .block(Block::default().borders(Borders::ALL).title(matches_title));
        f.render_widget(match_list, mid[1]);

        // 4. Footer
        let footer = Paragraph::new(
            " Tab: accept suggestion | Up/Down: navigate | Enter: run search | Esc/Ctrl+C: quit ",
        )
        .style(Style::default().fg(Color::DarkGray));
        f.render_widget(footer, chunks[3]);
    }
}
