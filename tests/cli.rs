use serde_json::Value;
use std::{
    fs,
    path::Path,
    process::{Command, Output},
    thread,
    time::Duration,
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
    let output = run(root.path(), &["--format", "json", "init"]);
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
    let output = run(root.path(), &["--format", "json", "init"]);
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
    let indexed = json(&run(root.path(), &["--format", "json", "index", &source]));
    assert_eq!(indexed["data"]["indexed"], 1);

    let results = json(&run(
        root.path(),
        &["--format", "json", "search", "sapphire", "--mode", "lexical"],
    ));
    assert_eq!(results["data"].as_array().unwrap().len(), 1);
    let id = results["data"][0]["id"].as_str().unwrap();
    assert!(
        results["data"][0]["content"]
            .as_str()
            .unwrap()
            .contains("sapphire")
    );

    let document = json(&run(root.path(), &["--format", "json", "get", id]));
    assert_eq!(document["data"]["id"], id);
    assert!(
        document["data"]["content"]
            .as_str()
            .unwrap()
            .contains("northern sky")
    );
}

#[test]
fn incompatible_vectors_fall_back_to_lexical_with_reason() {
    for (model, dimension, vector, reason) in [
        (
            "fastembed:AllMiniLML6V2",
            384,
            vec![1.0; 383],
            "dimension mismatch",
        ),
        (
            "other-model",
            384,
            vec![1.0; 384],
            "model is missing or incompatible",
        ),
        (
            "fastembed:AllMiniLML6V2",
            384,
            vec![1.0; 384],
            "compatible query encoder unavailable",
        ),
    ] {
        let root = initialized();
        let source = fixture(root.path());
        let record = serde_json::json!({"id": source, "model": model, "dimension": dimension, "embedding": vector});
        fs::write(
            root.path().join(".truffle/embeddings.jsonl"),
            format!("{record}\n"),
        )
        .unwrap();
        assert!(
            run(root.path(), &["--format", "json", "index", &source])
                .status
                .success()
        );
        let lexical = json(&run(
            root.path(),
            &["--format", "json", "search", "sapphire", "--mode", "lexical"],
        ));
        for mode in ["hybrid", "semantic"] {
            let mut result = json(&run(
                root.path(),
                &["--format", "json", "search", "sapphire", "--mode", mode, "--explain"],
            ));
            let hits = result["data"].as_array_mut().unwrap();
            assert_eq!(hits.len(), 1);
            assert!(
                hits[0]["explanation"]["semantic_disabled_reason"]
                    .as_str()
                    .unwrap()
                    .contains(reason)
            );
            hits[0].as_object_mut().unwrap().remove("explanation");
            assert_eq!(result["data"], lexical["data"]);
        }
    }
}

#[test]
fn semantic_assets_missing_falls_back_to_lexical() {
    let root = initialized();
    let source = fixture(root.path());
    run(root.path(), &["--format", "json", "index", &source]);
    let lexical = json(&run(
        root.path(),
        &["--format", "json", "search", "sapphire", "--mode", "lexical"],
    ));
    let hybrid = json(&run(
        root.path(),
        &["--format", "json", "search", "sapphire", "--mode", "hybrid"],
    ));
    let semantic = json(&run(
        root.path(),
        &["--format", "json", "search", "sapphire", "--mode", "semantic"],
    ));
    assert_eq!(hybrid["data"], lexical["data"]);
    assert_eq!(semantic["data"], lexical["data"]);
}

#[test]
fn robot_and_json_flags_emit_success_envelopes() {
    let root = tempfile::tempdir().unwrap();
    let robot = json(&run(root.path(), &["--robot", "init"]));
    assert_eq!(robot["ok"], true);
    let status = json(&run(root.path(), &["--format", "json", "status"]));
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
fn doctor_and_completions_are_wired() {
    let root = initialized();
    let doctor = json(&run(root.path(), &["--format", "json", "doctor"]));
    assert_eq!(doctor["data"]["store_root_exists"], true);
    assert_eq!(doctor["data"]["lock_writable"], true);
    let completions = run(root.path(), &["completions", "bash"]);
    assert!(completions.status.success());
    assert!(String::from_utf8_lossy(&completions.stdout).contains("truffle"));
}

#[test]
fn indexing_uses_rebuild_if_changed_for_unchanged_sources() {
    let root = initialized();
    let source = fixture(root.path());
    let first = json(&run(root.path(), &["--format", "json", "index", &source]));
    let second = json(&run(root.path(), &["--format", "json", "index", &source]));
    assert_eq!(first["data"]["rebuilt"], true);
    assert_eq!(second["data"]["rebuilt"], false);

    fs::write(&source, "changed contents").unwrap();
    let changed = json(&run(root.path(), &["--format", "json", "index", &source]));
    assert_eq!(changed["data"]["rebuilt"], true);
}

#[test]
fn get_missing_document_returns_not_found_exit_code() {
    let root = initialized();
    let output = run(root.path(), &["--format", "json", "get", "missing"]);
    assert_eq!(output.status.code(), Some(3));
    let envelope: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(envelope["error"]["code"], "not_found");
}

#[test]
fn indexing_recovers_from_a_corrupt_index_database() {
    let root = initialized();
    fs::write(root.path().join("notes.md"), "recoverable record").unwrap();
    fs::write(
        root.path().join(".truffle/index.db"),
        b"not a sqlite database",
    )
    .unwrap();

    let output = run(
        root.path(),
        &[
            "--format", "json",
            "index",
            root.path().join("notes.md").to_str().unwrap(),
        ],
    );
    assert_eq!(json(&output)["data"]["indexed"], 1);
    assert_eq!(
        json(&run(
            root.path(),
            &["--format", "json", "search", "recoverable", "--mode", "lexical"]
        ))["data"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
}

#[test]
fn indexing_waits_for_the_store_write_lock() {
    let root = initialized();
    let source = root.path().join("notes.md");
    fs::write(&source, "lock contention record").unwrap();
    let lock = rhizome::lock::FileLock::acquire(
        root.path().join(".truffle/write.lock"),
        rhizome::lock::LockMode::Exclusive,
        Duration::from_secs(30),
    )
    .unwrap();
    let root_path = root.path().to_path_buf();
    let source_path = source.to_string_lossy().to_string();
    let child = thread::spawn(move || run(&root_path, &["--format", "json", "index", &source_path]));
    thread::sleep(Duration::from_millis(150));
    drop(lock);
    assert_eq!(json(&child.join().unwrap())["data"]["indexed"], 1);
}

#[test]
fn search_discovers_documents_from_sibling_suite_stores() {
    let root = initialized();
    let seeds = root.path().join(".seeds");
    fs::create_dir_all(&seeds).unwrap();
    fs::write(
        seeds.join("issues.jsonl"),
        "{\"id\":\"seed-doc\",\"content\":\"a unique seedling phrase\"}\n",
    )
    .unwrap();
    let results = json(&run(
        root.path(),
        &["--format", "json", "search", "seedling", "--mode", "lexical"],
    ));
    assert_eq!(results["data"][0]["id"], "seed-doc");
}

#[test]
fn directory_reindex_prunes_deleted_files() {
    let root = initialized();
    let dir = root.path().join("docs");
    fs::create_dir(&dir).unwrap();
    fs::write(dir.join("one.md"), "first pineapple").unwrap();
    fs::write(dir.join("two.md"), "second papaya").unwrap();
    let path = dir.to_str().unwrap();
    json(&run(root.path(), &["index", path]));
    fs::remove_file(dir.join("two.md")).unwrap();
    json(&run(root.path(), &["index", path]));
    let result = json(&run(
        root.path(),
        &["search", "papaya", "--mode", "lexical"],
    ));
    assert!(result["data"].as_array().unwrap().is_empty());
    assert!(
        !fs::read_to_string(root.path().join(".truffle/documents.jsonl"))
            .unwrap()
            .contains("papaya")
    );
}

#[test]
fn human_output_ranges_and_query_operators() {
    let root = initialized();
    let path = root.path().join("a.md");
    fs::write(&path, "first line\nblue moon rises\nlast line").unwrap();
    let id = path.to_str().unwrap();
    json(&run(root.path(), &["index", id]));
    let output = run(
        root.path(),
        &["--format", "table", "search", "blue", "--mode", "lexical"],
    );
    assert!(String::from_utf8_lossy(&output.stdout).contains("blue moon"));
    let range = json(&run(root.path(), &["get", &format!("{id}:2:1")]));
    assert_eq!(range["data"]["content"], "blue moon rises");
    let matches = json(&run(
        root.path(),
        &["search", "\"blue moon\" -last", "--mode", "lexical"],
    ));
    assert!(matches["data"].as_array().unwrap().is_empty());
    let matches = json(&run(
        root.path(),
        &["search", "\"blue moon\"", "--mode", "lexical"],
    ));
    assert_eq!(matches["data"].as_array().unwrap().len(), 1);
}

#[test]
fn suite_store_and_nested_init() {
    let root = initialized();
    fs::create_dir(root.path().join(".seeds")).unwrap();
    fs::write(
        root.path().join(".seeds/issues.jsonl"),
        "{\"id\":\"issue-1\",\"title\":\"celestial kiwi\"}\n",
    )
    .unwrap();
    let hits = json(&run(root.path(), &["search", "kiwi", "--mode", "lexical"]));
    assert_eq!(hits["data"][0]["id"], "issue-1");
    let nested = root.path().join("nested");
    fs::create_dir(&nested).unwrap();
    json(&run(&nested, &["init"]));
    assert!(!nested.join(".truffle").exists());
}

#[test]
fn long_document_search_snippet_identifies_matching_line() {
    let root = initialized();
    let path = root.path().join("long.md");
    let mut content = (0..900).map(|_| "filler").collect::<Vec<_>>().join(" ");
    content.push_str("\nneedle on second line\nmore text");
    fs::write(&path, &content).unwrap();
    json(&run(root.path(), &["index", path.to_str().unwrap()]));
    let hits = json(&run(
        root.path(),
        &["search", "needle", "--mode", "lexical"],
    ));
    assert!(
        hits["data"][0]["content"]
            .as_str()
            .unwrap()
            .contains("2: needle")
    );
    let document = json(&run(root.path(), &["get", path.to_str().unwrap()]));
    assert_eq!(document["data"]["content"], content);
}

#[test]
fn command_errors_use_machine_envelopes() {
    let root = tempfile::tempdir().unwrap();
    let status_out = json(&run(root.path(), &["--format", "json", "status"]));
    assert_eq!(status_out["ok"], true);
    assert_eq!(status_out["data"]["initialized"], false);
    assert_eq!(status_out["data"]["documents"], 0);

    let output = run(root.path(), &["--format", "json", "search", "anything"]);
    assert!(!output.status.success());
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["ok"], false);
    assert!(
        result["error"]["message"]
            .as_str()
            .unwrap()
            .contains("not initialized")
    );
}

#[test]
fn federated_get_and_graph_expansion() {
    let root = initialized();
    let graph = root.path().join(".mycelium");
    fs::create_dir(&graph).unwrap();
    fs::write(graph.join("graph.jsonl"), concat!(
        "{\"id\":\"a\",\"title\":\"unique orchid\",\"description\":\"first note\",\"neighbors\":[{\"id\":\"b\"}]}\n",
        "{\"id\":\"b\",\"title\":\"neighbor note\",\"neighbors\":[]}\n"
    )).unwrap();
    let direct = json(&run(
        root.path(),
        &["search", "orchid", "--mode", "lexical"],
    ));
    assert_eq!(direct["data"].as_array().unwrap().len(), 1);
    assert_eq!(
        direct["data"][0]["content"],
        "1: unique orchid\n2: first note"
    );
    let doc = json(&run(root.path(), &["get", "mycelium:a"]));
    assert_eq!(doc["data"]["content"], "unique orchid\nfirst note");
    let expanded = json(&run(
        root.path(),
        &["search", "orchid", "--mode", "lexical", "--expand-graph"],
    ));
    assert_eq!(expanded["data"][0]["id"], "a");
    assert_eq!(expanded["data"][1]["id"], "b");
    assert_eq!(expanded["data"][1]["expanded_from"], "a");
}

#[test]
fn eval_and_capabilities_report_machine_readable_results() {
    let root = initialized();
    let source = fixture(root.path());
    json(&run(root.path(), &["index", &source]));
    let qrels = root.path().join("qrels.jsonl");
    fs::write(
        &qrels,
        format!(
            "{}\n",
            serde_json::json!({"query": "sapphire", "relevant_ids": [source, "missing"]})
        ),
    )
    .unwrap();
    let eval = json(&run(
        root.path(),
        &["eval", qrels.to_str().unwrap(), "--format", "json"],
    ));
    assert_eq!(eval["data"]["modes"]["lexical"]["recall@5"], 0.5);
    assert_eq!(eval["data"]["modes"]["hybrid"]["mrr"], 1.0);
    assert_eq!(
        eval["data"]["modes"]["hybrid"]["semantic_fallback_queries"],
        1
    );
    let caps = json(&run(root.path(), &["capabilities", "--format", "json"]));
    assert!(
        caps["data"]["commands"]
            .as_array()
            .unwrap()
            .iter()
            .any(|c| c["name"] == "eval")
    );
    assert_eq!(
        json(&run(root.path(), &["doctor", "--format", "json"]))["data"]["store_root_exists"],
        true
    );
}

#[test]
fn cleanup_and_index_across_working_directories() {
    let root = initialized();
    let docs_dir = root.path().join("docs");
    fs::create_dir(&docs_dir).unwrap();
    let file = docs_dir.join("note.md");
    fs::write(&file, "cross directory note").unwrap();

    // Index using a relative path from root
    json(&run(root.path(), &["index", "docs/note.md"]));

    // Run cleanup from a different working directory (a subdirectory)
    let sub = root.path().join("sub");
    fs::create_dir(&sub).unwrap();
    let cleaned = json(&run(&sub, &["cleanup", "--format", "json"]));
    assert_eq!(cleaned["data"]["removed"], 0);

    // Document should still be present
    let listed = json(&run(root.path(), &["ls", "--format", "json"]));
    assert_eq!(listed["data"].as_array().unwrap().len(), 1);
}

#[test]
fn get_missing_numeric_id_and_quiet_flag() {
    let root = initialized();
    let output = run(root.path(), &["get", "123", "--format", "json"]);
    assert_eq!(output.status.code(), Some(3));
    let parsed: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["ok"], false);
    assert_eq!(parsed["error"]["code"], "not_found");

    let quiet_out = run(root.path(), &["get", "missing", "--format", "json", "--quiet"]);
    assert_eq!(quiet_out.status.code(), Some(3));
    assert!(quiet_out.stdout.is_empty());
}

#[test]
fn blank_line_in_documents_jsonl_is_ignored() {
    let root = initialized();
    let source = fixture(root.path());
    json(&run(root.path(), &["index", &source]));

    let docs_path = root.path().join(".truffle").join("documents.jsonl");
    let mut contents = fs::read_to_string(&docs_path).unwrap();
    contents.push_str("\n   \n");
    fs::write(&docs_path, contents).unwrap();

    let listed = json(&run(root.path(), &["ls", "--format", "json"]));
    assert_eq!(listed["data"].as_array().unwrap().len(), 1);

    let hits = json(&run(
        root.path(),
        &["search", "sapphire", "--mode", "lexical", "--format", "json"],
    ));
    assert_eq!(hits["data"].as_array().unwrap().len(), 1);

    let doc = json(&run(root.path(), &["get", &source, "--format", "json"]));
    assert!(doc["data"]["content"].as_str().unwrap().contains("sapphire"));
}

#[test]
fn capabilities_does_not_duplicate_global_flags_into_subcommands() {
    let root = initialized();
    let caps = json(&run(root.path(), &["capabilities", "--format", "json"]));
    let commands = caps["data"]["commands"].as_array().unwrap();
    for cmd in commands {
        let Some(args) = cmd["args"].as_array() else {
            continue;
        };
        let names: Vec<&str> = args
            .iter()
            .filter_map(|a| a["name"].as_str())
            .collect();
        assert!(
            !names.contains(&"robot") && !names.contains(&"format") && !names.contains(&"quiet"),
            "subcommand {} unexpectedly duplicated global flags: {:?}",
            cmd["name"],
            names
        );
    }
}
