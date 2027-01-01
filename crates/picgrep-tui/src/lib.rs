//! Manifest-driven interactive TUI (`picgrep -i`) with context-aware autocomplete.

pub mod app;
pub mod autocomplete;
#[cfg(test)]
mod test_support;

use std::io::{self, IsTerminal};
use std::panic;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

pub use app::{DiagnosticState, InteractiveOptions, TuiApp};
pub use autocomplete::{apply_suggestion, suggest, suggest_with, Suggestion};
use crossterm::cursor::Show;
use crossterm::event::{self, Event, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use picgrep_core::PicgrepPaths;
pub use picgrep_core::{CostTier, Role};
use picgrep_engine::SearchOptions;
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

/// [`run_interactive_with`] with default search options.
pub fn run_interactive(
    paths: PicgrepPaths,
    initial_query: Option<String>,
    search_paths: Vec<PathBuf>,
    recursive: bool,
) -> Result<Option<String>, String> {
    let options = InteractiveOptions {
        query: initial_query,
        paths: search_paths,
        search: SearchOptions {
            recursive,
            ..Default::default()
        },
        ..Default::default()
    };
    run_interactive_with(paths, options)
}

/// Launches the interactive manifest-driven TUI (`picgrep -i`). Fails at once without a terminal.
pub fn run_interactive_with(
    paths: PicgrepPaths,
    options: InteractiveOptions,
) -> Result<Option<String>, String> {
    // Without a terminal no key ever arrives, and the loop below would wait for one forever.
    if !io::stdin().is_terminal() || !io::stdout().is_terminal() {
        return Err(
            "interactive mode (`-i`) needs a terminal, but stdin or stdout is redirected".into(),
        );
    }
    picgrep_runners::show_plugin_stderr(false);

    let mut app = TuiApp::from_paths(paths, options)?;
    if !app.query.trim().is_empty() {
        app.run_live_search();
    }

    let screen = AppScreen::new();
    screen.enter()?;
    let backend = CrosstermBackend::new(io::stdout());
    let mut terminal = Terminal::new(backend).map_err(|e| e.to_string())?;
    event_loop(&screen, &mut terminal, &mut app)
}

/// The alternate screen in raw mode. The terminal is given back in a usable state when this is dropped, also after
/// an error, and before a panic prints its message, which would vanish with the alternate screen otherwise.
struct AppScreen {
    active: Arc<AtomicBool>,
    /// Puts the panic hook back that was set before.
    restore_hook: Box<dyn Fn()>,
}

impl AppScreen {
    fn new() -> Self {
        let active = Arc::new(AtomicBool::new(false));
        let previous = Arc::new(panic::take_hook());
        let (flag, print) = (active.clone(), previous.clone());
        panic::set_hook(Box::new(move |info| {
            leave_screen(&flag);
            print(info);
        }));
        Self {
            active,
            restore_hook: Box::new(move || {
                let previous = previous.clone();
                panic::set_hook(Box::new(move |info| previous(info)));
            }),
        }
    }

    /// Does nothing if the screen is already active.
    fn enter(&self) -> Result<(), String> {
        if !self.active.swap(true, Ordering::SeqCst) {
            enable_raw_mode().map_err(|e| format!("failed to enable raw mode: {e}"))?;
            execute!(io::stdout(), EnterAlternateScreen).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

impl Drop for AppScreen {
    fn drop(&mut self) {
        leave_screen(&self.active);
        // A hook cannot be set while panicking. Ours does no harm then, as the screen is no longer active.
        if !std::thread::panicking() {
            (self.restore_hook)();
        }
    }
}

/// Acts once: leaving the alternate screen again could move the cursor back over a printed panic message.
fn leave_screen(active: &AtomicBool) {
    if active.swap(false, Ordering::SeqCst) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, Show);
    }
}

fn event_loop(
    screen: &AppScreen,
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
) -> Result<Option<String>, String> {
    loop {
        terminal
            .draw(|f| app.render(f))
            .map_err(|e| e.to_string())?;

        if event::poll(Duration::from_millis(100)).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                match handle_key(app, key) {
                    KeyAction::None => {}
                    KeyAction::Search => {
                        app.run_live_search();
                        // The engine survives a panic in its file walker, but the panic hook has left the screen.
                        screen.enter()?;
                        // A library may have written to stderr, and so over the screen.
                        terminal.clear().map_err(|e| e.to_string())?;
                    }
                    KeyAction::Quit => return Ok(None),
                }
            }
        }
    }
}

/// What the event loop has to do after a key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum KeyAction {
    None,
    Search,
    Quit,
}

fn handle_key(app: &mut TuiApp, key: KeyEvent) -> KeyAction {
    // Windows reports each key twice, when it goes down and when it comes up. Only Alt+numpad characters
    // arrive solely as a release; they are lost here.
    if key.kind == KeyEventKind::Release {
        return KeyAction::None;
    }
    let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
    let alt = key.modifiers.contains(KeyModifiers::ALT);
    match key.code {
        KeyCode::Esc => return KeyAction::Quit,
        KeyCode::Enter => return KeyAction::Search,
        KeyCode::Tab => app.accept_suggestion(),
        KeyCode::Down => app.next_suggestion(),
        KeyCode::Up => app.prev_suggestion(),
        KeyCode::PageDown => app.scroll_matches_down(),
        KeyCode::PageUp => app.scroll_matches_up(),
        KeyCode::Left => app.move_left(),
        KeyCode::Right => app.move_right(),
        KeyCode::Backspace => app.backspace(),
        // Windows reports AltGr as Ctrl+Alt, so a character with both is text (`@` on a German keyboard).
        KeyCode::Char(ch) if ctrl == alt => app.insert_char(ch),
        // On a non-Latin layout these letters arrive as other characters. Esc still quits there.
        KeyCode::Char('c' | 'C') if ctrl => return KeyAction::Quit,
        KeyCode::Char('u' | 'U') if ctrl => app.clear_query(),
        _ => {}
    }
    KeyAction::None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::path::Path;
    use std::process::{Command, Stdio};

    use picgrep_cache::CacheStore;
    use picgrep_core::{InferenceOutput, Manifest, PicgrepConfig, WeightSource};
    use picgrep_dsl::PackPreferences;
    use picgrep_engine::SearchEngine;
    use picgrep_registry::{InstallOptions, PackageManager};
    use picgrep_runners::{DecodedImage, Runner, RunnerError};
    use ratatui::backend::{Backend, TestBackend};

    use super::*;
    use crate::test_support::{pack, test_manifests};

    fn app_with(manifests: Vec<Manifest>, query: &str) -> TuiApp {
        let options = InteractiveOptions {
            query: Some(query.into()),
            ..Default::default()
        };
        TuiApp::new(manifests, options, PackPreferences::default(), None)
    }

    fn app(query: &str) -> TuiApp {
        app_with(test_manifests(), query)
    }

    /// Draws one frame and returns the text on the screen and the cursor position.
    fn draw(app: &TuiApp, width: u16, height: u16) -> (String, (u16, u16)) {
        let mut terminal = Terminal::new(TestBackend::new(width, height)).unwrap();
        terminal.draw(|f| app.render(f)).unwrap();
        let cursor = terminal.backend_mut().get_cursor_position().unwrap();
        let cells = terminal.backend().buffer().content();
        let lines: Vec<String> = cells
            .chunks(width.into())
            .map(|row| row.iter().map(|c| c.symbol()).collect())
            .collect();
        (lines.join("\n"), cursor.into())
    }

    /// Sends a key like a Windows console does: one press, then one release.
    fn tap(app: &mut TuiApp, code: KeyCode, modifiers: KeyModifiers) -> KeyAction {
        let action = handle_key(app, KeyEvent::new(code, modifiers));
        let release = KeyEvent::new_with_kind(code, modifiers, KeyEventKind::Release);
        assert_eq!(handle_key(app, release), KeyAction::None);
        action
    }

    fn type_text(app: &mut TuiApp, text: &str) {
        for c in text.chars() {
            tap(app, KeyCode::Char(c), KeyModifiers::NONE);
        }
    }

    #[test]
    fn each_key_acts_once() {
        let mut app = app("");
        type_text(&mut app, "cat");
        assert_eq!((app.query.as_str(), app.cursor), ("cat", 3));
        tap(&mut app, KeyCode::Backspace, KeyModifiers::NONE);
        assert_eq!(app.query, "ca");

        app.clear_query();
        assert!(app.suggestions.len() > 2);
        tap(&mut app, KeyCode::Down, KeyModifiers::NONE);
        assert_eq!(app.selected_suggestion, 1);
        tap(&mut app, KeyCode::Up, KeyModifiers::NONE);
        assert_eq!(app.selected_suggestion, 0);

        // A held key repeats.
        let held =
            KeyEvent::new_with_kind(KeyCode::Char('a'), KeyModifiers::NONE, KeyEventKind::Repeat);
        handle_key(&mut app, held);
        handle_key(&mut app, held);
        assert_eq!(app.query, "aa");

        // `tap` checks that the release does nothing.
        for (code, action) in [
            (KeyCode::Enter, KeyAction::Search),
            (KeyCode::Esc, KeyAction::Quit),
        ] {
            assert_eq!(tap(&mut app, code, KeyModifiers::NONE), action);
        }
    }

    #[test]
    fn control_and_alt_combinations_are_not_text() {
        let mut app = app("");
        type_text(&mut app, "red");
        for (c, modifiers) in [
            ('a', KeyModifiers::CONTROL),
            ('w', KeyModifiers::CONTROL),
            ('ี', KeyModifiers::CONTROL),
            ('x', KeyModifiers::ALT),
            ('c', KeyModifiers::ALT),
        ] {
            let action = tap(&mut app, KeyCode::Char(c), modifiers);
            assert_eq!((app.query.as_str(), action), ("red", KeyAction::None));
        }

        tap(&mut app, KeyCode::Char('u'), KeyModifiers::CONTROL);
        assert_eq!((app.query.as_str(), app.cursor), ("", 0));

        let alt_gr = KeyModifiers::CONTROL | KeyModifiers::ALT;
        tap(&mut app, KeyCode::Char('@'), alt_gr);
        tap(&mut app, KeyCode::Char('T'), KeyModifiers::SHIFT);
        assert_eq!(app.query, "@T");

        let action = tap(&mut app, KeyCode::Char('c'), KeyModifiers::CONTROL);
        assert_eq!(action, KeyAction::Quit);
    }

    #[test]
    fn editing_handles_multibyte_characters() {
        let mut app = app("");
        for c in ['é', '本', 'a'] {
            app.insert_char(c);
        }
        app.move_left();
        app.move_left();
        app.backspace();
        assert_eq!((app.query.as_str(), app.cursor), ("本a", 0));
        app.move_left();
        app.backspace();
        app.move_right();
        assert_eq!((app.query.as_str(), app.cursor), ("本a", 3));
    }

    #[test]
    fn the_selection_wraps_and_starts_over_after_an_edit() {
        let mut app = app("box");
        assert_eq!(app.suggestions.len(), 2);
        app.prev_suggestion();
        assert_eq!(app.selected_suggestion, 1);
        app.next_suggestion();
        assert_eq!(app.selected_suggestion, 0);
        app.prev_suggestion();
        app.backspace();
        assert_eq!(app.selected_suggestion, 0);

        let mut none = app_with(vec![], "box");
        none.prev_suggestion();
        none.next_suggestion();
        none.accept_suggestion();
        assert_eq!((none.selected_suggestion, none.query.as_str()), (0, "box"));
    }

    #[test]
    fn accepting_a_suggestion_completes_the_query() {
        let mut app = app("ca");
        tap(&mut app, KeyCode::Tab, KeyModifiers::NONE);
        assert_eq!((app.query.as_str(), app.cursor), ("cat", 3));
        assert!(matches!(app.diagnostic, DiagnosticState::Valid { .. }));
    }

    #[test]
    fn the_cursor_is_drawn_at_the_edit_position() {
        let mut app = app("cat");
        assert_eq!(draw(&app, 60, 20).1, (4, 1));
        app.move_left();
        assert_eq!(draw(&app, 60, 20).1, (3, 1));

        // The Thai vowel sign takes no column and each of the CJK characters two.
        app.clear_query();
        type_text(&mut app, "text:\"ที่日本");
        assert_eq!(draw(&app, 60, 20).1, (1 + 6 + 1 + 4, 1));
    }

    #[test]
    fn a_long_query_scrolls_with_the_cursor() {
        let mut app = app("");
        type_text(&mut app, "blur sharp cat sofa");
        let (screen, cursor) = draw(&app, 12, 20);
        // Ten columns inside the border, the last one for the cursor.
        assert!(screen.contains("│ cat sofa │"), "{screen}");
        assert_eq!(cursor, (10, 1));
        for _ in 0..19 {
            app.move_left();
        }
        let (screen, cursor) = draw(&app, 12, 20);
        assert!(screen.contains("│blur sharp│"), "{screen}");
        assert_eq!(cursor, (1, 1));
    }

    #[test]
    fn the_selected_suggestion_stays_visible_in_a_long_list() {
        let classes: Vec<String> = (0..30).map(|i| format!("thing{i:02}")).collect();
        let classes: Vec<&str> = classes.iter().map(String::as_str).collect();
        let mut app = app_with(vec![pack("yolo/things", "onnx-yolo", &classes)], "thing");
        assert!(!draw(&app, 80, 24).0.contains("thing25"));
        for _ in 0..25 {
            app.next_suggestion();
        }
        let screen = draw(&app, 80, 24).0;
        assert!(screen.contains("thing25"), "{screen}");
        assert!(!screen.contains("thing26"), "{screen}");
    }

    #[test]
    fn matches_can_be_scrolled() {
        let mut app = app("cat");
        app.matched_paths = (0..25).map(|i| format!("img{i:02}.jpg").into()).collect();
        app.results_query = Some("cat".into());
        let screen = draw(&app, 80, 24).0;
        assert!(screen.contains("1-13 of 25 (PgUp/PgDn)"), "{screen}");
        assert!(!screen.contains("img13.jpg"));

        tap(&mut app, KeyCode::PageDown, KeyModifiers::NONE);
        let screen = draw(&app, 80, 24).0;
        assert!(screen.contains("11-23 of 25"), "{screen}");
        assert!(screen.contains("img22.jpg") && !screen.contains("img09.jpg"));

        for _ in 0..5 {
            tap(&mut app, KeyCode::PageDown, KeyModifiers::NONE);
        }
        assert!(draw(&app, 80, 24).0.contains("img24.jpg"));
        for _ in 0..5 {
            tap(&mut app, KeyCode::PageUp, KeyModifiers::NONE);
        }
        assert!(draw(&app, 80, 24).0.contains("img00.jpg"));
    }

    #[test]
    fn a_long_path_is_shown_with_its_end() {
        let mut app = app("");
        // Columns are counted and not characters.
        for folder in ["x".repeat(60), "写真".repeat(20)] {
            app.matched_paths = ["a.jpg", "b.jpg"]
                .map(|name| format!("/{folder}/{name}").into())
                .to_vec();
            for width in [80, 100] {
                let (screen, _) = draw(&app, width, 24);
                assert!(
                    screen.contains("a.jpg") && screen.contains("b.jpg"),
                    "{screen}"
                );
                assert!(screen.contains('…'), "{screen}");
            }
            let (screen, _) = draw(&app, 200, 24);
            assert!(!screen.contains('…'), "{screen}");
        }
    }

    #[test]
    fn titles_and_keys_fit_into_80_columns() {
        let mut app = app("cat");
        app.matched_paths = vec!["a.jpg".into(); 118];
        (app.total_scanned, app.skipped, app.elapsed_ms) = (779, 12, 10_790);
        app.results_query = Some("cat".into());
        let screen = draw(&app, 80, 24).0;
        assert!(
            screen.contains(" 118 of 779 match, 12 skipped (10.8 s)"),
            "{screen}"
        );
        assert!(screen.contains("| Ctrl+U: clear "), "{screen}");

        app.elapsed_ms = 999;
        app.skipped = 0;
        let screen = draw(&app, 80, 24).0;
        assert!(screen.contains(" 118 of 779 match (999 ms) "), "{screen}");

        app.results_query = Some("landscape".into());
        let screen = draw(&app, 80, 24).0;
        let title = " Old matches (Enter): \"landscape\" ";
        assert!(screen.contains(title), "{screen}");
    }

    #[test]
    fn tiny_terminals_do_not_panic() {
        let mut app = app("cat on sofa");
        app.matched_paths = vec!["a.jpg".into(); 9];
        for (width, height) in [(20, 5), (1, 1), (2, 3), (3, 12), (200, 2)] {
            draw(&app, width, height);
        }
    }

    struct BrokenRunner;

    impl Runner for BrokenRunner {
        fn package_id(&self) -> &str {
            "yolo/coco"
        }

        fn infer_batch(
            &self,
            _batch: &[&DecodedImage],
            _conf_floor: f32,
            _prompts: &[String],
        ) -> Result<Vec<InferenceOutput>, RunnerError> {
            Err(RunnerError::Onnx("the model is broken".into()))
        }
    }

    /// Writes a gray PNM image: no encoder is needed for it.
    fn write_image(path: &Path, size: usize, pixel: impl Fn(usize, usize) -> u8) {
        let mut data = format!("P5 {size} {size} 255\n").into_bytes();
        data.extend((0..size * size).map(|i| pixel(i % size, i / size)));
        std::fs::write(path, data).unwrap();
    }

    fn write_flat_and_sharp(dir: &Path) {
        write_image(&dir.join("flat.pgm"), 64, |_, _| 128);
        write_image(&dir.join("sharp.pgm"), 64, |x, y| {
            if (x / 4 + y / 4) % 2 == 0 {
                0
            } else {
                255
            }
        });
    }

    fn app_from(root: &Path, images: &Path, query: &str, options: InteractiveOptions) -> TuiApp {
        let options = InteractiveOptions {
            query: Some(query.into()),
            paths: vec![images.to_path_buf()],
            ..options
        };
        TuiApp::from_paths(PicgrepPaths::from_root(root), options).unwrap()
    }

    #[test]
    fn a_search_shows_its_matches_and_marks_them_when_the_query_changes() {
        let dir = tempfile::tempdir().unwrap();
        let images = dir.path().join("img");
        std::fs::create_dir(&images).unwrap();
        write_flat_and_sharp(&images);
        std::fs::write(images.join("broken.png"), b"not an image").unwrap();

        let home = dir.path().join("home");
        let mut app = app_from(&home, &images, "blur", Default::default());
        assert!(draw(&app, 80, 24).0.contains(" Matches ─"));
        app.run_live_search();
        assert_eq!(app.matched_paths, [images.join("flat.pgm")]);
        assert_eq!((app.total_scanned, app.skipped), (3, 1));
        let screen = draw(&app, 120, 24).0;
        assert!(screen.contains(" 1 of 3 match, 1 skipped ("), "{screen}");

        // Old results stay, but under the query that found them, also while the new query is invalid.
        type_text(&mut app, "x");
        app.run_live_search();
        assert_eq!(app.matched_paths.len(), 1);
        let screen = draw(&app, 120, 24).0;
        assert!(
            screen.contains(" Old matches (Enter): \"blur\" "),
            "{screen}"
        );
        tap(&mut app, KeyCode::Backspace, KeyModifiers::NONE);
        assert!(draw(&app, 80, 24).0.contains(" 1 of 3 match"));

        app.clear_query();
        assert!(app.matched_paths.is_empty() && app.results_query.is_none());
    }

    /// Runs inside the process that the next test starts, because only there stderr can be read.
    #[test]
    fn warnings_child() {
        let Some(root) = std::env::var_os(CHILD_ROOT) else {
            return;
        };
        let root = Path::new(&root);
        write_flat_and_sharp(root);
        std::fs::write(root.join("broken.png"), b"not an image").unwrap();
        let options = InteractiveOptions {
            query: Some("blur".into()),
            paths: [".", "nowhere", "neither"].map(|p| root.join(p)).into(),
            ..Default::default()
        };
        let home = PicgrepPaths::from_root(root.join("home"));
        let mut app = TuiApp::from_paths(home, options).unwrap();
        for _ in 0..2 {
            app.run_live_search();
            assert_eq!((app.matched_paths.len(), app.skipped), (1, 1));
            assert_eq!(app.warnings.len(), 2);
        }
        let screen = draw(&app, 200, 24).0;
        assert!(screen.contains("warning (and 1 more): "), "{screen}");
        assert!(
            screen.contains("nowhere: No such file or directory"),
            "{screen}"
        );
        // They belong to the search, not to the next query.
        app.insert_char('x');
        assert!(!draw(&app, 200, 24).0.contains("warning"));
        app.clear_query();
        assert!(app.warnings.is_empty());
    }

    #[test]
    fn warnings_of_a_search_are_shown_on_the_screen_and_not_printed() {
        let dir = tempfile::tempdir().unwrap();
        let (_, stderr) = run_child_with_stderr("tests::warnings_child", dir.path());
        assert_eq!(stderr, "");
    }

    #[test]
    fn a_warning_hides_neither_the_plan_nor_the_fallback_note() {
        let mut manifests = test_manifests();
        let mut clip = pack("clip/open", "onnx-clip", &[]);
        clip.role = Role::OpenVocab;
        manifests.push(clip);
        let mut app = app_with(manifests, "unicorn");
        let before = draw(&app, 80, 24).0;
        assert!(before.contains("OK  Plan: clip/open"), "{before}");
        assert!(before.contains("note: term `unicorn` not in"), "{before}");

        app.results_query = Some("unicorn".into());
        let folder = "C:/Users/User/Pictures/holiday-2024/originals";
        app.warnings = vec![format!("{folder}: No such file or directory"), "x".into()];
        let after = draw(&app, 80, 24).0;
        for line in before.lines().skip(3).take(4) {
            assert!(after.contains(line), "{line}\n{after}");
        }
        for part in ["warning (and 1 more): ", folder, "directory"] {
            assert!(after.contains(part), "{after}");
        }
    }

    #[test]
    fn a_pack_that_cannot_be_used_is_shown_before_the_search() {
        let dir = tempfile::tempdir().unwrap();
        let manifests = vec![
            pack("core/quality", "builtin/quality", &["blur"]),
            pack("my/bad", "onnx-from-the-future", &["widget"]),
        ];
        let paths = PicgrepPaths::from_root(dir.path());
        let cache = Arc::new(CacheStore::open_in_memory().unwrap());
        let config = PicgrepConfig::default();
        let engine = SearchEngine::from_installed(manifests.clone(), &paths, &config, cache);
        let mut app = app_with(manifests, "blur");
        app.engine = Some(engine.unwrap());
        app.clear_query();
        type_text(&mut app, "widget");
        let screen = draw(&app, 100, 24).0;
        assert!(
            screen.contains("package `my/bad` cannot be used"),
            "{screen}"
        );
        app.clear_query();
        type_text(&mut app, "blur");
        assert!(draw(&app, 100, 24).0.contains("OK  Plan"));
    }

    #[test]
    fn a_failed_search_shows_the_reason_instead_of_old_matches() {
        let dir = tempfile::tempdir().unwrap();
        write_flat_and_sharp(dir.path());
        let manifests = test_manifests();
        let runner: Arc<dyn Runner> = Arc::new(BrokenRunner);
        let runners = BTreeMap::from([("yolo/coco".to_string(), runner)]);
        let cache = Arc::new(CacheStore::open_in_memory().unwrap());
        let mut app = app_with(manifests.clone(), "cat");
        app.engine = Some(SearchEngine::with_runners(manifests, runners, cache));
        app.search_paths = vec![dir.path().to_path_buf()];
        app.matched_paths = vec!["old.jpg".into()];
        app.results_query = Some("sofa".into());

        app.run_live_search();
        assert!(app.matched_paths.is_empty());
        assert_eq!((app.total_scanned, app.elapsed_ms), (0, 0));
        let screen = draw(&app, 100, 24).0;
        assert!(screen.contains("the model is broken"), "{screen}");
        assert!(!screen.contains("OK  Plan") && !screen.contains("old.jpg"));

        // The next edit returns to the scope check.
        type_text(&mut app, " ");
        let screen = draw(&app, 100, 24).0;
        assert!(screen.contains("OK  Plan"), "{screen}");
    }

    #[test]
    fn search_options_reach_the_search() {
        let dir = tempfile::tempdir().unwrap();
        let images = dir.path().join("img");
        std::fs::create_dir_all(images.join("sub")).unwrap();
        write_flat_and_sharp(&images);
        write_flat_and_sharp(&images.join("sub"));

        let home = dir.path().join("home");
        let found = |search: SearchOptions| {
            let options = InteractiveOptions {
                search,
                ..Default::default()
            };
            let mut app = app_from(&home, &images, "blur", options);
            app.run_live_search();
            assert_eq!(app.search_error, None);
            let names = app.matched_paths.iter().map(|p| {
                let name = p.strip_prefix(&images).unwrap();
                name.to_string_lossy().replace('\\', "/")
            });
            names.collect::<Vec<_>>()
        };
        let options = |change: fn(&mut SearchOptions)| {
            let mut options = SearchOptions {
                no_cache: true,
                ..Default::default()
            };
            change(&mut options);
            options
        };
        assert_eq!(found(options(|_| {})), ["flat.pgm"]);
        assert_eq!(found(options(|o| o.invert_match = true)), ["sharp.pgm"]);
        let all = found(options(|o| o.recursive = true));
        assert_eq!(all, ["flat.pgm", "sub/flat.pgm"]);
        let excluded = found(options(|o| {
            o.recursive = true;
            o.exclude_patterns = vec!["sub".into()];
        }));
        assert_eq!(excluded, ["flat.pgm"]);
        let limited = found(options(|o| {
            o.recursive = true;
            o.limit = Some(1);
        }));
        assert_eq!(limited, ["flat.pgm"]);
        assert!(found(options(|o| o.max_megapixels = Some(0.001))).is_empty());

        // `no_cache` does not even create the file.
        let cache_db = PicgrepPaths::from_root(&home).cache_db();
        assert!(!cache_db.exists());
        found(SearchOptions::default());
        assert!(cache_db.exists());
    }

    #[test]
    fn words_of_built_in_packs_are_suggested_when_only_other_packs_are_installed() {
        let dir = tempfile::tempdir().unwrap();
        let pm = PackageManager::new(PicgrepPaths::from_root(dir.path())).unwrap();
        let manifest_only = InstallOptions {
            manifest_only: true,
            ..Default::default()
        };
        pm.install("yolo/coco", &manifest_only).unwrap();
        for word in ["red", "blur", "orange"] {
            let mut app = app_from(dir.path(), dir.path(), word, Default::default());
            app.accept_suggestion();
            let is_valid = matches!(app.diagnostic, DiagnosticState::Valid { .. });
            assert!(is_valid, "{}: {:?}", app.query, app.diagnostic);
        }
        assert_eq!(pm.list_installed().unwrap().len(), 1);
    }

    #[test]
    fn commercial_only_removes_packs_from_search_and_suggestions() {
        let dir = tempfile::tempdir().unwrap();
        let pm = PackageManager::new(PicgrepPaths::from_root(dir.path())).unwrap();
        pm.set_up_new_home().unwrap();
        let mut agpl = pack("agpl/plates", "builtin/quality", &["plate"]);
        agpl.license = "AGPL-3.0".into();
        agpl.commercial_use = Some(false);
        let manifest_only = InstallOptions {
            manifest_only: true,
            ..Default::default()
        };
        pm.install_manifest(&agpl, &manifest_only).unwrap();

        let suggests_plate = |commercial_only| {
            let options = InteractiveOptions {
                commercial_only,
                ..Default::default()
            };
            let app = app_from(dir.path(), dir.path(), "plate", options);
            let usable = app.engine.as_ref().unwrap().plan_query("plate").is_ok();
            assert_eq!(usable, app.suggestions.iter().any(|s| s.label == "plate"));
            usable
        };
        assert!(suggests_plate(false));
        assert!(!suggests_plate(true));
    }

    #[test]
    fn the_config_chooses_the_preferred_packs() {
        let dir = tempfile::tempdir().unwrap();
        let paths = PicgrepPaths::from_root(dir.path());
        let pm = PackageManager::new(paths.clone()).unwrap();
        for id in ["ocr/one", "ocr/two"] {
            let mut ocr = pack(id, "onnx-ocr", &[]);
            ocr.role = Role::Ocr;
            ocr.weights = vec![WeightSource {
                name: "model.onnx".into(),
                url: "https://example.com/model.onnx".into(),
                sha256: "0".repeat(64),
                size_bytes: Some(1),
            }];
            let manifest_only = InstallOptions {
                manifest_only: true,
                ..Default::default()
            };
            pm.install_manifest(&ocr, &manifest_only).unwrap();
        }
        let plan = || {
            let app = app_from(dir.path(), dir.path(), "text:\"a\"", Default::default());
            draw(&app, 100, 24).0
        };
        assert!(plan().contains("Plan: ocr/one"));
        let config = PicgrepConfig {
            preferred_ocr: Some("ocr/two".into()),
            ..Default::default()
        };
        config.save(&paths.config_file()).unwrap();
        assert!(plan().contains("Plan: ocr/two"));
    }

    const CHILD_ROOT: &str = "PICGREP_TUI_TEST_ROOT";

    /// Runs one test of this file in its own process and returns what it wrote to stdout.
    fn run_child(test: &str, root: &Path) -> String {
        run_child_with_stderr(test, root).0
    }

    fn run_child_with_stderr(test: &str, root: &Path) -> (String, String) {
        let output = Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test, "--nocapture"])
            .env(CHILD_ROOT, root)
            // Makes crossterm write escape codes on Windows even without a console.
            .env("TERM", "xterm")
            .stdin(Stdio::null())
            .output()
            .unwrap();
        let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
        let (stdout, stderr) = (text(&output.stdout), text(&output.stderr));
        assert!(output.status.success(), "{stdout}{stderr}");
        (stdout, stderr)
    }

    /// Runs inside the process that the next test starts, because the panic hook is shared by all tests.
    #[test]
    fn panic_child() {
        if std::env::var_os(CHILD_ROOT).is_none() {
            return;
        }
        panic::set_hook(Box::new(|info| {
            let message = info.payload().downcast_ref::<&str>().unwrap();
            println!("<{message}>");
        }));
        let fail = |message: &'static str| {
            let result = panic::catch_unwind(|| panic::panic_any(message));
            assert!(result.is_err());
        };
        let active_screen = || {
            let screen = AppScreen::new();
            screen.active.store(true, Ordering::SeqCst);
            screen
        };

        drop(active_screen());
        fail("after a normal exit");

        let unwound = panic::catch_unwind(|| {
            let _screen = active_screen();
            panic::panic_any("on the screen");
        });
        assert!(unwound.is_err());
        fail("after a panic");
    }

    #[test]
    fn a_panic_message_is_printed_after_leaving_the_screen() {
        let dir = tempfile::tempdir().unwrap();
        let stdout = run_child("tests::panic_child", dir.path());
        // Each leave code and each printed message is one event.
        let marked = stdout.replace("\u{1b}[?1049l", "<left>");
        let events: Vec<&str> = marked
            .split('<')
            .skip(1)
            .filter_map(|part| part.split('>').next())
            .collect();
        let expected = [
            "left",
            "after a normal exit",
            "left",
            "on the screen",
            "after a panic",
        ];
        assert_eq!(events, expected, "{stdout}");
    }

    /// Runs inside the process that the next test starts.
    #[test]
    fn interactive_mode_child() {
        let Some(root) = std::env::var_os(CHILD_ROOT) else {
            return;
        };
        let paths = PicgrepPaths::from_root(root);
        let error = run_interactive(paths, Some("blur".into()), vec![], false).unwrap_err();
        println!("refused: {error}");
    }

    #[test]
    fn without_a_terminal_interactive_mode_fails_at_once() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("home");
        let stdout = run_child("tests::interactive_mode_child", &root);
        assert!(stdout.contains("refused: interactive mode (`-i`) needs a terminal"));
        assert!(!stdout.contains('\u{1b}'), "{stdout}");
        // It fails before it loads packs or searches.
        assert!(!root.exists());
    }

    #[test]
    fn autocomplete_anchors_relations_badges_aliases_collisions_and_open_vocab() {
        let manifests = test_manifests();

        // 1. After `@` -> region anchors
        let anchors = suggest("cat @top", 8, &manifests);
        assert!(anchors.iter().any(|s| s.label == "@top"));
        assert!(anchors.iter().any(|s| s.label == "@top-left"));
        assert!(anchors.iter().any(|s| s.label == "@top-right"));

        // 2. After detector noun + space -> spatial relations suggested!
        let after_cat = suggest("cat ", 4, &manifests);
        assert!(after_cat
            .iter()
            .any(|s| s.label == "on" && s.badge == "[spatial · relation]"));
        assert!(after_cat.iter().any(|s| s.label == "left-of"));

        // 3. After classifier tag + space -> spatial relations NOT suggested!
        let after_blur = suggest("blur ", 5, &manifests);
        assert!(!after_blur.iter().any(|s| s.badge == "[spatial · relation]"));

        // 4. Badge format `[package · role · cost]` and alias hint
        let couch = suggest("cou", 3, &manifests);
        assert!(couch
            .iter()
            .any(|s| s.label == "couch -> sofa" && s.badge == "[yolo/coco · detector · medium]"));

        // 5. Collision handling inserts namespaced `factory:box` / `yolo:box`
        let boxes = suggest("box", 3, &manifests);
        assert!(boxes.iter().any(|s| s.insert_text == "factory:box"));
        assert!(boxes.iter().any(|s| s.insert_text == "yolo:box"));

        // 6. Out-of-vocab term gets `[open-vocab · slower]`
        let ov = suggest("cyberpunk", 9, &manifests);
        assert_eq!(ov.len(), 1);
        assert_eq!(ov[0].badge, "[open-vocab · slower]");
    }

    #[test]
    fn tui_renders_valid_and_invalid_queries_on_test_backend() {
        let mut app = app("cat on sofa");
        assert!(matches!(app.diagnostic, DiagnosticState::Valid { .. }));

        let backend = TestBackend::new(100, 30);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| app.render(f)).unwrap();
        let buf = terminal.backend().buffer();
        let rendered: String = buf.content().iter().map(|c| c.symbol()).collect();
        assert!(rendered.contains("picgrep -i"));
        assert!(rendered.contains("cat on sofa"));
        assert!(rendered.contains("OK  Plan:"));

        // Edit to an invalid spatial query (`blur on sofa`) and verify live E101 diagnostic renders
        app.query = "blur on sofa".into();
        app.cursor = app.query.len();
        app.refresh_analysis();
        assert!(matches!(app.diagnostic, DiagnosticState::Invalid(_)));
        terminal.draw(|f| app.render(f)).unwrap();
        let rendered_err: String = terminal
            .backend()
            .buffer()
            .content()
            .iter()
            .map(|c| c.symbol())
            .collect();
        assert!(rendered_err.contains("E101"));
    }
}
