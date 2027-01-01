//! Statements in the documents that only the code or the tools can prove wrong.

use std::fs;
use std::path::Path;
use std::process::Command;

fn read(file: &str) -> String {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let text = fs::read_to_string(root.join(file)).unwrap();
    text.replace('\r', "")
}

#[test]
fn the_contributor_guide_names_a_test_that_exists() {
    let guide = read("registry/CONTRIBUTING.md");
    let (_, step) = guide.split_once("count in the test `").unwrap();
    let (name, _) = step.split_once('`').unwrap();
    let tests = read("crates/picgrep-registry/src/lib.rs");
    assert!(tests.contains(&format!("fn {name}()")), "{name}");
}

/// The form of the website can only add the manifest.
#[test]
fn the_pack_form_says_what_is_missing_in_its_pull_request() {
    for file in ["registry/CONTRIBUTING.md", "website/submit.html"] {
        let text = read(file);
        assert!(text.contains("contains only the manifest"), "{file}");
        assert!(text.contains("#3-embed-the-pack-in-the-binary"), "{file}");
    }
    assert!(read("registry/CONTRIBUTING.md").contains("\n### 3. Embed the pack in the binary\n"));
}

/// Windows PowerShell 5.1 removes double quotes inside an argument.
#[test]
fn first_queries_work_in_windows_powershell_or_come_with_a_remark() {
    let readme = read("README.md");
    let (_, queries) = readme.split_once("Run your first queries").unwrap();
    let (queries, remark) = queries.split_once("\n```\n\n").unwrap();
    for query in queries.split('\'').skip(1).step_by(2) {
        assert!(!query.contains("text:\""), "{query}");
    }
    assert!(remark.starts_with("**Windows PowerShell 5.1**"));
}

#[test]
fn a_repeated_publish_accepts_the_same_version() {
    let workflow = read(".github/workflows/mcp-publish.yml");
    assert!(workflow.contains("mcp-publisher publish --skip-existing\n"));
}

#[test]
fn the_help_does_not_promise_cached_results_above_the_megapixel_limit() {
    let out = Command::new(env!("CARGO_BIN_EXE_picgrep"))
        .arg("--help")
        .output()
        .unwrap();
    let help = String::from_utf8(out.stdout).unwrap();
    assert!(
        help.contains("skipped even if a result is cached"),
        "{help}"
    );
    assert!(!help.contains("still used"), "{help}");
}
