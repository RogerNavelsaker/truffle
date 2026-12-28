use anyhow::{Context, Result, bail};
use clap::{CommandFactory, Parser, Subcommand, ValueEnum};
use rhizome::{
    index::{Source, SourceRecord},
    lock::{FileLock, LockMode},
    output::{Envelope, ExitCode, OutputMode},
    ui,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
    time::Duration,
};
use turso::{Builder, Database};

const DEFAULT_K: usize = 60;
const SCHEMA_VERSION: u32 = 1;

fn lexical_score(query: &str, content: &str) -> f64 {
    let content = content.to_lowercase();
    query
        .to_lowercase()
        .split_whitespace()
        .map(|term| {
            content.match_indices(term).count() as f64
                / (1.0 + content.split_whitespace().count() as f64 / 100.0)
        })
        .sum()
}

#[derive(Parser)]
#[command(
    name = "truffle",
    about = "Rust rewrite of tobi/qmd: lexical + semantic search with variable-K RRF over turso and rhizome"
)]
struct Cli {
    #[arg(long, global = true, conflicts_with = "json")]
    robot: bool,
    #[arg(long, global = true)]
    json: bool,
    #[arg(long, global = true, value_name = "FORMAT", value_parser = ["human", "json", "robot", "toon"])]
    format: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    Init,
    Index {
        paths: Vec<PathBuf>,
    },
    Search {
        query: String,
        #[arg(long, value_enum, default_value_t = Mode::Hybrid)]
        mode: Mode,
        #[arg(long, default_value_t = DEFAULT_K)]
        k: usize,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    Get {
        id: String,
    },
    Status,
    Doctor,
    Completions {
        shell: String,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq, Eq)]
enum Mode {
    Hybrid,
    Lexical,
    Semantic,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct Document {
    id: String,
    content: String,
    source: String,
}

#[derive(Clone, Debug, Serialize)]
struct Hit {
    id: String,
    content: String,
    score: f64,
}

fn rrf_fuse(lexical: &[String], semantic: &[String], k: usize) -> HashMap<String, f64> {
    let mut scores = HashMap::new();
    for (rank, id) in lexical.iter().enumerate() {
        *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (k + rank + 1) as f64;
    }
    for (rank, id) in semantic.iter().enumerate() {
        *scores.entry(id.clone()).or_insert(0.0) += 1.0 / (k + rank + 1) as f64;
    }
    scores
}

fn encode_vector(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn decode_vector(bytes: &[u8]) -> Option<Vec<f32>> {
    let (chunks, remainder) = bytes.as_chunks::<4>();
    if !remainder.is_empty() {
        return None;
    }
    Some(
        chunks
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect(),
    )
}

fn cosine_similarity(left: &[f32], right: &[f32]) -> f64 {
    if left.is_empty() || left.len() != right.len() {
        return 0.0;
    }
    let (mut dot, mut left_norm, mut right_norm) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in left.iter().zip(right) {
        dot += f64::from(a) * f64::from(b);
        left_norm += f64::from(a) * f64::from(a);
        right_norm += f64::from(b) * f64::from(b);
    }
    if left_norm == 0.0 || right_norm == 0.0 {
        0.0
    } else {
        dot / (left_norm.sqrt() * right_norm.sqrt())
    }
}

fn text_vector_sized(text: &str, dimensions: usize) -> Vec<f32> {
    if dimensions == 0 {
        return Vec::new();
    }
    let mut vector = vec![0.0f32; dimensions];
    for term in text.to_lowercase().split_whitespace() {
        let hash = term.bytes().fold(2166136261u32, |hash, byte| {
            (hash ^ u32::from(byte)).wrapping_mul(16777619)
        });
        let index = (hash as usize) % vector.len();
        vector[index] += 1.0;
    }
    vector
}

fn store_root() -> PathBuf {
    let current = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    rhizome::StoreRef::discover(&current, "truffle", ".truffle").map_or(current, |store| store.root)
}

fn suite_documents() -> Vec<Document> {
    let current = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    rhizome::StoreRef::discover_all(current)
        .into_iter()
        .filter(|store| store.name != "truffle")
        .flat_map(|store| {
            let path = store.root.join(&store.marker).join("records.jsonl");
            let Ok(mut reader) = rhizome::jsonl::open_jsonl(path) else {
                return Vec::new();
            };
            let mut docs = Vec::new();
            while let Ok(Some(record)) = reader.read_next::<SourceRecord>() {
                docs.push(Document {
                    id: record.id,
                    content: record.content,
                    source: store.name.clone(),
                });
            }
            docs
        })
        .collect()
}

fn store_path(name: &str) -> PathBuf {
    store_root().join(".truffle").join(name)
}

fn db_path() -> PathBuf {
    store_path("index.db")
}

async fn open_db() -> Result<Database> {
    let path = db_path();
    if !path.exists() {
        bail!("index not initialized; run `truffle init` first");
    }
    Ok(Builder::new_local(path.to_string_lossy().as_ref())
        .build()
        .await?)
}

async fn remove_corrupt_database(path: &Path) -> Result<bool> {
    if !path.exists() {
        return Ok(false);
    }
    let healthy = async {
        let db = Builder::new_local(path.to_string_lossy().as_ref())
            .build()
            .await?;
        let conn = db.connect()?;
        conn.query("PRAGMA quick_check", ()).await?;
        Ok::<_, anyhow::Error>(())
    }
    .await
    .is_ok();
    if healthy {
        return Ok(false);
    }
    for suffix in ["", "-wal", "-shm"] {
        let mut candidate = path.as_os_str().to_owned();
        candidate.push(suffix);
        let candidate = PathBuf::from(candidate);
        if candidate.exists() {
            fs::remove_file(candidate)?;
        }
    }
    Ok(true)
}

async fn initialize() -> Result<serde_json::Value> {
    let root = std::env::current_dir()?;
    let store = root.join(".truffle");
    fs::create_dir_all(&store)?;
    let ignore = root.join(".gitignore");
    let entry = ".truffle/index.db*";
    let prior = fs::read_to_string(&ignore).unwrap_or_default();
    if !prior.lines().any(|line| line.trim() == entry) {
        let separator = if prior.is_empty() || prior.ends_with('\n') {
            ""
        } else {
            "\n"
        };
        fs::write(ignore, format!("{prior}{separator}{entry}\n"))?;
    }
    let _write_lock = FileLock::acquire(
        store.join("write.lock"),
        LockMode::Exclusive,
        Duration::from_secs(30),
    )?;
    let records_path = store_path("records.jsonl");
    if !records_path.exists() {
        rhizome::jsonl::atomic_write_jsonl(&records_path, &[] as &[SourceRecord])?;
    }
    let _ = remove_corrupt_database(&db_path()).await?;
    let (_, rebuilt) = rhizome::index::rebuild_if_changed_with_schema_version(
        db_path(),
        &[Source { path: records_path }],
        SCHEMA_VERSION,
    )
    .await?;
    ensure_vector_table().await?;
    Ok(serde_json::json!({"initialized": true, "rebuilt": rebuilt, "database": db_path()}))
}

fn read_documents(path: &Path) -> Result<Vec<Document>> {
    if path.is_dir() {
        let mut files = fs::read_dir(path)?
            .map(|e| e.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        files.sort();
        let mut docs = Vec::new();
        for file in files {
            if file.is_dir()
                || matches!(
                    file.extension().and_then(|x| x.to_str()),
                    Some("md" | "markdown" | "jsonl")
                )
            {
                docs.extend(read_documents(&file)?);
            }
        }
        return Ok(docs);
    }
    let source = path.to_string_lossy().to_string();
    if path.extension().and_then(|x| x.to_str()) == Some("jsonl") {
        let mut reader = rhizome::jsonl::open_jsonl(path)?;
        let mut docs = Vec::new();
        while let Some(value) = reader.read_next::<serde_json::Value>()? {
            let id = value
                .get("id")
                .and_then(|v| v.as_str())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("{}#{}", source, docs.len() + 1));
            let content = value
                .get("content")
                .or_else(|| value.get("text"))
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_owned();
            docs.push(Document {
                id,
                content,
                source: source.clone(),
            });
        }
        Ok(docs)
    } else {
        let content = fs::read_to_string(path)?;
        Ok(vec![Document {
            id: source.clone(),
            content,
            source,
        }])
    }
}

async fn index(paths: &[PathBuf]) -> Result<serde_json::Value> {
    if paths.is_empty() {
        bail!("index requires at least one path");
    }
    let _lock = FileLock::acquire(
        store_path("write.lock"),
        LockMode::Exclusive,
        Duration::from_secs(30),
    )?;
    let cold_path = store_path("documents.jsonl");
    let mut existing = if cold_path.exists() {
        fs::read_to_string(&cold_path)?
            .lines()
            .filter_map(|line| serde_json::from_str::<Document>(line).ok())
            .collect::<Vec<_>>()
    } else {
        Vec::new()
    };
    let mut total = 0;
    for path in paths {
        let docs = read_documents(path).with_context(|| format!("reading {}", path.display()))?;
        let source = path.to_string_lossy().to_string();
        existing.retain(|doc| doc.source != source);
        total += docs.len();
        existing.extend(docs);
    }
    rhizome::jsonl::atomic_write_jsonl(&cold_path, &existing)?;
    let records = existing
        .iter()
        .map(|document| SourceRecord {
            id: document.id.clone(),
            content: document.content.clone(),
        })
        .collect::<Vec<_>>();
    let records_path = store_path("records.jsonl");
    let records_unchanged = if records_path.exists() {
        let mut reader = rhizome::jsonl::open_jsonl(&records_path)?;
        let mut prior = Vec::new();
        while let Some(record) = reader.read_next::<SourceRecord>()? {
            prior.push(record);
        }
        prior.len() == records.len()
            && prior
                .iter()
                .zip(&records)
                .all(|(a, b)| a.id == b.id && a.content == b.content)
    } else {
        false
    };
    if !records_unchanged {
        rhizome::jsonl::atomic_write_jsonl(&records_path, &records)?;
    }
    drop(_lock);
    let _ = remove_corrupt_database(&db_path()).await?;
    let (_, rebuilt) = rhizome::index::rebuild_if_changed_with_schema_version(
        db_path(),
        &[Source { path: records_path }],
        SCHEMA_VERSION,
    )
    .await?;
    #[cfg(feature = "fastembed")]
    let _ = write_learned_vectors(&existing);
    ensure_vector_table().await?;
    import_vectors().await?;
    Ok(serde_json::json!({"indexed": total, "sources": paths.len(), "rebuilt": rebuilt}))
}

async fn search(query: &str, mode: Mode, k: usize, limit: usize) -> Result<Vec<Hit>> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn
        .query("SELECT id,content,source FROM records", ())
        .await?;
    let mut documents = Vec::new();
    while let Some(row) = rows.next().await? {
        documents.push(Document {
            id: row.get(0)?,
            content: row.get(1)?,
            source: row.get(2)?,
        });
    }
    for document in suite_documents() {
        if !documents.iter().any(|existing| existing.id == document.id) {
            documents.push(document);
        }
    }
    let mut lexical = documents
        .iter()
        .filter_map(|doc| {
            let score = lexical_score(query, &doc.content);
            (score > 0.0).then(|| (doc.clone(), score))
        })
        .collect::<Vec<_>>();
    lexical.sort_by(|(a, score_a), (b, score_b)| {
        score_b.total_cmp(score_a).then_with(|| a.id.cmp(&b.id))
    });
    let lexical_ids = lexical
        .iter()
        .map(|(doc, _)| doc.id.clone())
        .collect::<Vec<_>>();
    let semantic_scores = semantic_scores(query).await.unwrap_or_default();
    let mut semantic_ids = semantic_scores.keys().cloned().collect::<Vec<_>>();
    semantic_ids.sort_by(|a, b| {
        semantic_scores[b]
            .total_cmp(&semantic_scores[a])
            .then_with(|| a.cmp(b))
    });
    let semantic_available = !semantic_ids.is_empty();
    let scores = rrf_fuse(&lexical_ids, &semantic_ids, k);
    let mut candidates = HashMap::<String, Document>::new();
    for doc in documents {
        candidates.insert(doc.id.clone(), doc);
    }
    let ids = match mode {
        Mode::Lexical => lexical_ids.clone(),
        Mode::Semantic if semantic_available => semantic_ids.clone(),
        Mode::Semantic | Mode::Hybrid => {
            let mut ids = lexical_ids.clone();
            if mode == Mode::Hybrid {
                for id in semantic_ids {
                    if !ids.contains(&id) {
                        ids.push(id);
                    }
                }
            }
            ids
        }
    };
    let mut hits = ids
        .into_iter()
        .filter_map(|id| {
            let document = candidates.get(&id)?;
            let score = if mode == Mode::Lexical || !semantic_available {
                1.0 / (lexical.iter().position(|(doc, _)| doc.id == id)? + 1) as f64
            } else {
                scores.get(&id).copied().unwrap_or(0.0)
            };
            Some(Hit {
                id: document.id.clone(),
                content: document.content.clone(),
                score,
            })
        })
        .collect::<Vec<_>>();
    sort_hits_by_score(&mut hits);
    hits.truncate(limit);
    Ok(hits)
}

fn sort_hits_by_score(hits: &mut [Hit]) {
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
}

async fn ensure_vector_table() -> Result<()> {
    let db = open_db().await?;
    let conn = db.connect()?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, vector BLOB NOT NULL)",
    )
    .await?;
    Ok(())
}

async fn import_vectors() -> Result<()> {
    let path = store_path("embeddings.jsonl");
    let db = open_db().await?;
    let conn = db.connect()?;
    conn.execute("DELETE FROM embeddings", ()).await?;
    if !path.exists() {
        return Ok(());
    }
    let mut reader = rhizome::jsonl::open_jsonl(&path)?;
    while let Some(value) = reader.read_next::<serde_json::Value>()? {
        let (Some(id), Some(vector)) = (
            value.get("id").and_then(|v| v.as_str()),
            value
                .get("embedding")
                .or_else(|| value.get("vector"))
                .and_then(|v| v.as_array()),
        ) else {
            continue;
        };
        let vector = vector
            .iter()
            .filter_map(|v| v.as_f64().map(|n| n as f32))
            .collect::<Vec<_>>();
        if vector.is_empty() {
            continue;
        }
        conn.execute(
            "INSERT OR REPLACE INTO embeddings (id,vector) VALUES (?,?)",
            (id, encode_vector(&vector)),
        )
        .await?;
    }
    Ok(())
}

async fn semantic_scores(query: &str) -> Result<HashMap<String, f64>> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn.query("SELECT id,vector FROM embeddings", ()).await?;
    #[cfg(feature = "fastembed")]
    let learned_query = learned_embedding(query);
    #[cfg(not(feature = "fastembed"))]
    let learned_query: Option<Vec<f32>> = None;
    let mut scored = Vec::new();
    while let Some(row) = rows.next().await? {
        let id: String = row.get(0)?;
        let turso::Value::Blob(bytes) = row.get_value(1)? else {
            continue;
        };
        if let Some(vector) = decode_vector(&bytes) {
            let query_vector = learned_query
                .as_ref()
                .filter(|query_vector| query_vector.len() == vector.len())
                .cloned()
                .unwrap_or_else(|| text_vector_sized(query, vector.len()));
            scored.push((id, cosine_similarity(&query_vector, &vector)));
        }
    }
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(scored
        .into_iter()
        .filter(|(_, score)| *score > 0.0)
        .collect())
}

#[cfg(feature = "fastembed")]
fn learned_embedding(text: &str) -> Option<Vec<f32>> {
    use fastembed::{EmbeddingModel, InitOptions, TextEmbedding};
    let mut model = TextEmbedding::try_new(
        InitOptions::new(EmbeddingModel::AllMiniLML6V2).with_show_download_progress(false),
    )
    .ok()?;
    model.embed(vec![text], None).ok()?.into_iter().next()
}

#[cfg(feature = "fastembed")]
fn write_learned_vectors(documents: &[Document]) -> Result<()> {
    let Some(mut model) = fastembed::TextEmbedding::try_new(
        fastembed::InitOptions::new(fastembed::EmbeddingModel::AllMiniLML6V2)
            .with_show_download_progress(false),
    )
    .ok() else {
        return Ok(());
    };
    let texts = documents
        .iter()
        .map(|document| document.content.as_str())
        .collect::<Vec<_>>();
    let Ok(vectors) = model.embed(texts, None) else {
        return Ok(());
    };
    let path = store_path("embeddings.jsonl");
    let values = documents
        .iter()
        .zip(vectors)
        .map(|(document, embedding)| serde_json::json!({"id": document.id, "embedding": embedding}))
        .collect::<Vec<_>>();
    rhizome::jsonl::atomic_write_jsonl(path, &values)?;
    Ok(())
}

async fn get(id: &str) -> Result<Option<Document>> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn
        .query("SELECT id,content,source FROM records WHERE id = ?", [id])
        .await?;
    match rows.next().await? {
        Some(row) => {
            let records = fs::read_to_string(store_path("documents.jsonl"))?;
            let source = records
                .lines()
                .filter_map(|line| serde_json::from_str::<Document>(line).ok())
                .find(|doc| doc.id == id)
                .map_or_else(String::new, |doc| doc.source);
            Ok(Some(Document {
                id: row.get(0)?,
                content: row.get(1)?,
                source,
            }))
        }
        None => Ok(None),
    }
}

async fn status() -> Result<serde_json::Value> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn.query("SELECT count(*) FROM records", ()).await?;
    let row = rows.next().await?.context("count query returned no row")?;
    let count: i64 = row.get(0)?;
    Ok(serde_json::json!({"initialized": true, "documents": count, "database": db_path()}))
}

fn emit(mode: OutputMode, data: serde_json::Value) -> Result<()> {
    match mode {
        OutputMode::Json | OutputMode::Robot | OutputMode::Toon => {
            println!("{}", Envelope::success(data).serialize(mode)?)
        }
        OutputMode::Human => println!(
            "{}",
            ui::header(
                "truffle",
                env!("CARGO_PKG_VERSION"),
                ui::Style::for_stdout()
            )
        ),
    }
    Ok(())
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    match run().await {
        Ok(code) => std::process::ExitCode::from(code),
        Err(error) => {
            eprintln!("{error:#}");
            std::process::ExitCode::from(ExitCode::General as u8)
        }
    }
}

async fn run() -> Result<u8> {
    let cli = Cli::parse();
    let mode = if cli.robot {
        OutputMode::Robot
    } else if cli.json {
        OutputMode::Json
    } else {
        cli.format
            .as_deref()
            .map_or_else(
                || OutputMode::for_stdout(std::iter::empty::<&str>()),
                |f| OutputMode::resolve(["--format", f], io::stdout().is_terminal()),
            )
            .map_err(anyhow::Error::msg)?
    };
    let result = match cli.command {
        Command::Init => initialize().await?,
        Command::Index { paths } => index(&paths).await?,
        Command::Search {
            query,
            mode,
            k,
            limit,
        } => serde_json::to_value(search(&query, mode, k, limit).await?)?,
        Command::Get { id } => match get(&id).await? {
            Some(doc) => serde_json::to_value(doc)?,
            None => {
                let message = format!("document not found: {id}");
                match mode {
                    OutputMode::Json | OutputMode::Robot | OutputMode::Toon => {
                        println!(
                            "{}",
                            Envelope::<serde_json::Value>::failure("not_found", &message)
                                .serialize(mode)?
                        );
                    }
                    OutputMode::Human => eprintln!("{message}"),
                }
                return Ok(ExitCode::NotFound as u8);
            }
        },
        Command::Status => status().await?,
        Command::Doctor => {
            let root = store_root().join(".truffle");
            let report = rhizome::doctor::doctor(
                &root,
                root.join("write.lock"),
                db_path(),
                &[Source {
                    path: store_path("records.jsonl"),
                }],
                SCHEMA_VERSION,
            )
            .await?;
            serde_json::json!({"store_root_exists": report.store_root_exists, "lock_writable": report.lock_writable, "index_fresh": report.index_fresh, "schema_version": report.schema_version})
        }
        Command::Completions { shell } => {
            let shell = match shell.as_str() {
                "bash" => rhizome::completions::CompletionShell::Bash,
                "zsh" => rhizome::completions::CompletionShell::Zsh,
                "fish" => rhizome::completions::CompletionShell::Fish,
                "nushell" | "nu" => rhizome::completions::CompletionShell::Nushell,
                "powershell" => rhizome::completions::CompletionShell::PowerShell,
                _ => bail!("unsupported shell: {shell}"),
            };
            rhizome::completions::generate_completions(
                &mut Cli::command(),
                shell,
                &mut io::stdout(),
            );
            return Ok(ExitCode::Success as u8);
        }
    };
    emit(mode, result)?;
    Ok(ExitCode::Success as u8)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variable_k_rrf_score_changes_as_expected() {
        let scores = rrf_fuse(&["a".into(), "b".into()], &["b".into(), "c".into()], 10);
        assert_eq!(scores["b"], 1.0 / 12.0 + 1.0 / 11.0);
        let default = rrf_fuse(&["b".into()], &["b".into()], DEFAULT_K);
        assert_eq!(default["b"], 2.0 / 61.0);
    }

    #[test]
    fn little_endian_vector_blob_round_trips_and_cosine_ranks() {
        let bytes = encode_vector(&[1.0, 0.0, -0.5]);
        assert_eq!(decode_vector(&bytes).unwrap(), [1.0, 0.0, -0.5]);
        assert!(
            cosine_similarity(&[1.0, 0.0], &[1.0, 0.0])
                > cosine_similarity(&[1.0, 0.0], &[0.0, 1.0])
        );
    }

    #[test]
    fn malformed_vector_blob_is_ignored() {
        assert_eq!(decode_vector(&[1, 2, 3]), None);
    }

    #[test]
    fn hybrid_hits_sort_by_rrf_score_descending() {
        let scores = rrf_fuse(
            &["lexical-top".into(), "lexical-second".into()],
            &["semantic-top".into(), "lexical-second".into()],
            1,
        );
        let mut hits = ["lexical-top", "lexical-second", "semantic-top"]
            .into_iter()
            .map(|id| Hit {
                id: id.into(),
                content: String::new(),
                score: scores[id],
            })
            .collect::<Vec<_>>();
        sort_hits_by_score(&mut hits);
        assert_eq!(
            hits.iter().map(|hit| hit.id.as_str()).collect::<Vec<_>>(),
            ["lexical-second", "lexical-top", "semantic-top"]
        );
    }

    #[test]
    fn toon_format_resolves_and_serializes() {
        let mode = OutputMode::resolve(["--format", "toon"], false).unwrap();
        assert_eq!(mode, OutputMode::Toon);
        assert_eq!(
            Envelope::success(serde_json::json!({"ready": true}))
                .serialize(mode)
                .unwrap(),
            "ok: true\ndata:\n  ready: true\nerror: null"
        );
    }

    #[test]
    fn input_reader_accepts_markdown_and_jsonl() {
        let dir = std::env::temp_dir().join(format!("truffle-input-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("a.md"), "hello markdown").unwrap();
        fs::write(
            dir.join("b.jsonl"),
            "{\"id\":\"b\",\"content\":\"hello jsonl\"}\n",
        )
        .unwrap();
        assert_eq!(read_documents(&dir).unwrap().len(), 2);
        fs::remove_dir_all(dir).unwrap();
    }
}
