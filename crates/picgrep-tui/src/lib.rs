//! Manifest-driven interactive TUI (`picgrep -i`) with context-aware autocomplete.

pub mod app;
pub mod autocomplete;

use std::io;
use std::path::PathBuf;
use std::time::Duration;

pub use app::{DiagnosticState, TuiApp};
pub use autocomplete::{apply_suggestion, suggest, Suggestion};
use crossterm::event::{self, Event, KeyCode, KeyModifiers};
use crossterm::execute;
use crossterm::terminal::{
    disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen,
};
use picgrep_core::PicgrepPaths;
pub use picgrep_core::{CostTier, Role};
use ratatui::backend::CrosstermBackend;
use ratatui::Terminal;

/// Launches the interactive manifest-driven TUI (`picgrep -i`).
pub fn run_interactive(
    paths: PicgrepPaths,
    initial_query: Option<String>,
    search_paths: Vec<PathBuf>,
    recursive: bool,
) -> Result<Option<String>, String> {
    let mut app = TuiApp::from_paths(paths, initial_query, search_paths, recursive)?;
    if !app.query.trim().is_empty() {
        app.run_live_search();
    }

    enable_raw_mode().map_err(|e| format!("failed to enable raw mode: {e}"))?;
    let mut stdout = io::stdout();
    execute!(stdout, EnterAlternateScreen).map_err(|e| e.to_string())?;
    let backend = CrosstermBackend::new(stdout);
    let mut terminal = Terminal::new(backend).map_err(|e| e.to_string())?;

    let result = event_loop(&mut terminal, &mut app);

    let _ = disable_raw_mode();
    let _ = execute!(terminal.backend_mut(), LeaveAlternateScreen);
    let _ = terminal.show_cursor();

    result
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<io::Stdout>>,
    app: &mut TuiApp,
) -> Result<Option<String>, String> {
    loop {
        terminal
            .draw(|f| app.render(f))
            .map_err(|e| e.to_string())?;

        if event::poll(Duration::from_millis(100)).map_err(|e| e.to_string())? {
            if let Event::Key(key) = event::read().map_err(|e| e.to_string())? {
                match (key.code, key.modifiers) {
                    (KeyCode::Esc, _) => return Ok(None),
                    (KeyCode::Char('c'), m) if m.contains(KeyModifiers::CONTROL) => {
                        return Ok(None);
                    }
                    (KeyCode::Tab, _) => {
                        app.accept_suggestion();
                    }
                    (KeyCode::Down, _) => app.next_suggestion(),
                    (KeyCode::Up, _) => app.prev_suggestion(),
                    (KeyCode::Left, _) => app.move_left(),
                    (KeyCode::Right, _) => app.move_right(),
                    (KeyCode::Backspace, _) => app.backspace(),
                    (KeyCode::Enter, _) => {
                        app.run_live_search();
                    }
                    (KeyCode::Char(ch), _) => {
                        app.insert_char(ch);
                    }
                    _ => {}
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use picgrep_core::Manifest;
    use ratatui::backend::TestBackend;

    use super::*;

    fn test_manifests() -> Vec<Manifest> {
        let mut aliases = BTreeMap::new();
        aliases.insert("couch".into(), "sofa".into());
        vec![
            Manifest {
                id: "core/quality".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "quality".into(),
                role: Role::Classifier,
                cost: CostTier::VeryLow,
                runner: "builtin/quality".into(),
                default_conf: 0.5,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec!["blur".into(), "sharp".into()],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "yolo/coco".into(),
                version: "1.0.0".into(),
                license: "Apache-2.0".into(),
                commercial_use: Some(true),
                description: "coco".into(),
                role: Role::Detector,
                cost: CostTier::Medium,
                runner: "onnx-yolo".into(),
                default_conf: 0.35,
                cache_conf_floor: None,
                est_ms: None,
                input_size: Some([640, 640]),
                classes: vec!["cat".into(), "sofa".into(), "box".into()],
                tags: vec![],
                aliases,
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "factory/inspect".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "factory".into(),
                role: Role::Detector,
                cost: CostTier::Low,
                runner: "onnx-yolo".into(),
                default_conf: 0.4,
                cache_conf_floor: None,
                est_ms: None,
                input_size: Some([640, 640]),
                classes: vec!["box".into()],
                tags: vec![],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "ocr/rapid".into(),
                version: "1.0.0".into(),
                license: "Apache-2.0".into(),
                commercial_use: Some(true),
                description: "ocr".into(),
                role: Role::Ocr,
                cost: CostTier::Medium,
                runner: "onnx-ocr".into(),
                default_conf: 0.5,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec![],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
            Manifest {
                id: "clip/open".into(),
                version: "1.0.0".into(),
                license: "MIT".into(),
                commercial_use: Some(true),
                description: "clip".into(),
                role: Role::OpenVocab,
                cost: CostTier::High,
                runner: "onnx-clip".into(),
                default_conf: 0.25,
                cache_conf_floor: None,
                est_ms: None,
                input_size: None,
                classes: vec![],
                tags: vec!["indoor".into()],
                aliases: BTreeMap::new(),
                weights: vec![],
                assets: vec![],
                plugin: None,
                preprocess: Default::default(),
            },
        ]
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
        let manifests = test_manifests();
        let mut app = TuiApp::new(manifests, Some("cat on sofa".into()), vec![], false, None);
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
