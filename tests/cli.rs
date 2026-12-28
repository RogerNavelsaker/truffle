use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
};
use tempfile::TempDir;

fn run(root: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_truffle"))
        .current_dir(root)
        .args(args)
        .output()
        .expect("run truffle")
}

fn json(output: &Output) -> Value {
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("valid JSON envelope")
}

fn initialized() -> TempDir {
    let root = tempfile::tempdir().unwrap();
    let output = run(root.path(), &["--json", "init"]);
    assert_eq!(json(&output)["data"]["initialized"], true);
    root
}

fn fixture(root: &Path) -> String {
    let path = root.join("notes.md");
    fs::write(&path, "# Alpha\nThe sapphire comet appears in the northern sky.\n\n# Beta\nThe sapphire comet has a bright tail.").unwrap();
    path.to_string_lossy().to_string()
}

#[test]
fn init_creates_database_and_gitignore_entry() {
    let root = tempfile::tempdir().unwrap();
    fs::write(root.path().join(".gitignore"), "target/\n").unwrap();
    let output = run(root.path(), &["--json", "init"]);
    let data = json(&output)["data"].clone();
    assert_eq!(data["initialized"], true);
    assert!(root.path().join(".truffle/index.db").exists());
    let ignore = fs::read_to_string(root.path().join(".gitignore")).unwrap();
    assert!(ignore.contains("target/\n.truffle/index.db*"));
}

#[test]
fn index_then_lexical_search_and_get_return_documents() {
    let root = initialized();
    let source = fixture(root.path());
    let indexed = json(&run(root.path(), &["--json", "index", &source]));
    assert_eq!(indexed["data"]["indexed"], 1);

    let results = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "lexical"],
    ));
    assert_eq!(results["data"].as_array().unwrap().len(), 1);
    let id = results["data"][0]["id"].as_str().unwrap();
    assert!(
        results["data"][0]["content"]
            .as_str()
            .unwrap()
            .contains("sapphire")
    );

    let document = json(&run(root.path(), &["--json", "get", id]));
    assert_eq!(document["data"]["id"], id);
    assert!(
        document["data"]["content"]
            .as_str()
            .unwrap()
            .contains("northern sky")
    );
}

#[test]
fn hybrid_fuses_semantic_and_lexical_ranks_with_variable_k() {
    let root = initialized();
    let source = fixture(root.path());
    run(root.path(), &["--json", "index", &source]);
    fs::write(
        root.path().join(".truffle/embeddings.jsonl"),
        "{\"id\":\"semantic-only\",\"content\":\"sapphire comet sky northern\"}\n",
    )
    .unwrap();

    let lexical = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "lexical"],
    ));
    let hybrid = json(&run(
        root.path(),
        &[
            "--json", "search", "sapphire", "--mode", "hybrid", "--k", "7",
        ],
    ));
    let lexical_score = lexical["data"][0]["score"].as_f64().unwrap();
    let hybrid_score = hybrid["data"][0]["score"].as_f64().unwrap();
    assert!(hybrid_score > 0.0 && hybrid_score < lexical_score);
    assert!(
        hybrid["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|hit| hit["id"] == "semantic-only")
    );

    let lexical_default = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "lexical"],
    ));
    let hybrid_default = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "hybrid"],
    ));
    assert_ne!(
        hybrid_default["data"][0]["score"],
        hybrid["data"][0]["score"]
    );
    assert_eq!(
        lexical_default["data"][0]["score"],
        lexical["data"][0]["score"]
    );
}

#[test]
fn semantic_assets_missing_falls_back_to_lexical() {
    let root = initialized();
    let source = fixture(root.path());
    run(root.path(), &["--json", "index", &source]);
    let lexical = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "lexical"],
    ));
    let hybrid = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "hybrid"],
    ));
    let semantic = json(&run(
        root.path(),
        &["--json", "search", "sapphire", "--mode", "semantic"],
    ));
    assert_eq!(hybrid["data"], lexical["data"]);
    assert_eq!(semantic["data"], lexical["data"]);
}

#[test]
fn robot_and_json_flags_emit_success_envelopes() {
    let root = tempfile::tempdir().unwrap();
    let robot = json(&run(root.path(), &["--robot", "init"]));
    assert_eq!(robot["ok"], true);
    let status = json(&run(root.path(), &["--json", "status"]));
    assert_eq!(status["data"]["documents"], 0);
}

#[test]
fn toon_format_emits_toon_envelope() {
    let root = tempfile::tempdir().unwrap();
    let output = run(root.path(), &["--format", "toon", "init"]);
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.starts_with("ok: true\ndata:"));
    assert!(stdout.contains("initialized: true"));
}

#[test]
fn indexing_uses_rebuild_if_changed_for_unchanged_sources() {
    let root = initialized();
    let source = fixture(root.path());
    let first = json(&run(root.path(), &["--json", "index", &source]));
    let second = json(&run(root.path(), &["--json", "index", &source]));
    assert_eq!(first["data"]["rebuilt"], true);
    assert_eq!(second["data"]["rebuilt"], false);

    fs::write(&source, "changed contents").unwrap();
    let changed = json(&run(root.path(), &["--json", "index", &source]));
    assert_eq!(changed["data"]["rebuilt"], true);
}

#[test]
fn get_missing_document_returns_not_found_exit_code() {
    let root = initialized();
    let output = run(root.path(), &["--json", "get", "missing"]);
    assert_eq!(output.status.code(), Some(3));
    let envelope: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(envelope["error"]["code"], "not_found");
}
