use anyhow::{Context, Result, bail};
use clap::{CommandFactory, FromArgMatches, Parser, Subcommand, ValueEnum};
use rhizome::{
    index::{Source, SourceRecord},
    lock::{FileLock, LockMode},
    output::{Envelope, ExitCode, OutputArgs, OutputMode},
    ui,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self},
    path::{Path, PathBuf},
    time::Duration,
};
use turso::{Builder, Database};

const DEFAULT_K: usize = 60;
const SCHEMA_VERSION: u32 = 1;
const EMBEDDING_MODEL: &str = "fastembed:AllMiniLML6V2";
const EMBEDDING_DIMENSION: usize = 384;

fn tokens(text: &str) -> Vec<String> {
    text.split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect()
}

fn query_parts(query: &str) -> (Vec<String>, Vec<String>, Vec<String>) {
    let mut positive = Vec::new();
    let mut negative = Vec::new();
    let mut phrases = Vec::new();
    let mut chars = query.chars().peekable();
    while chars.peek().is_some() {
        while chars.peek().is_some_and(|c| c.is_whitespace()) {
            chars.next();
        }
        let negated = chars.peek() == Some(&'-');
        if negated {
            chars.next();
        }
        let quoted = chars.peek() == Some(&'"');
        if quoted {
            chars.next();
        }
        let mut part = String::new();
        while let Some(&c) = chars.peek() {
            if (quoted && c == '"') || (!quoted && c.is_whitespace()) {
                break;
            }
            part.push(c);
            chars.next();
        }
        if quoted && chars.peek() == Some(&'"') {
            chars.next();
        }
        let part = tokens(&part).join(" ");
        if part.is_empty() {
            continue;
        }
        if negated {
            negative.push(part);
        } else if quoted {
            phrases.push(part);
        } else {
            positive.extend(tokens(&part));
        }
    }
    (positive, phrases, negative)
}

fn lexical_scores(query: &str, documents: &[Document]) -> Vec<f64> {
    let (mut terms, phrases, negative) = query_parts(query);
    for phrase in &phrases {
        terms.extend(tokens(phrase));
    }
    terms.sort();
    terms.dedup();
    let corpus: Vec<Vec<String>> = documents.iter().map(|d| tokens(&d.content)).collect();
    let average = corpus.iter().map(Vec::len).sum::<usize>() as f64 / corpus.len().max(1) as f64;
    corpus
        .iter()
        .map(|words| {
            let joined = format!(" {} ", words.join(" "));
            if phrases.iter().any(|p| !joined.contains(&format!(" {p} ")))
                || negative.iter().any(|p| joined.contains(&format!(" {p} ")))
            {
                return 0.0;
            }
            terms
                .iter()
                .map(|term| {
                    let frequency = words.iter().filter(|w| *w == term).count() as f64;
                    let df = corpus.iter().filter(|doc| doc.contains(term)).count() as f64;
                    let idf = (1.0 + (corpus.len() as f64 - df + 0.5) / (df + 0.5)).ln();
                    idf * frequency * 2.2
                        / (frequency + 1.2 * (0.25 + 0.75 * words.len() as f64 / average.max(1.0)))
                })
                .sum()
        })
        .collect()
}

#[derive(Parser)]
#[command(
    name = "truffle",
    version,
    about = "Rust rewrite of tobi/qmd: lexical + semantic search with variable-K RRF over turso and rhizome"
)]
struct Cli {
    #[command(flatten)]
    output: OutputArgs,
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
        #[arg(long, default_value_t = 0.0)]
        min_score: f64,
        #[arg(long)]
        explain: bool,
        #[arg(long)]
        full: bool,
        #[arg(long)]
        expand_graph: bool,
    },
    Eval {
        qrels: PathBuf,
    },
    Capabilities,
    Get {
        id: String,
        #[arg(long)]
        full: bool,
    },
    Ls,
    MultiGet {
        ids: Vec<String>,
    },
    Cleanup,
    Status,
    Doctor,
    Completions {
        shell: rhizome::completions::CompletionShell,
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
    #[serde(skip_serializing_if = "Option::is_none")]
    expanded_from: Option<String>,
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
            let root = store.root.join(&store.marker);
            let paths = match store.name.as_str() {
                "mycelium" => vec![root.join("graph.jsonl")],
                "seeds" => vec![root.join("issues.jsonl")],
                "canopy" => vec![root.join("prompts.jsonl")],
                "scion" => vec![root.join("handoffs.jsonl")],
                "espalier" => vec![root.join("specs.jsonl"), root.join("plans.jsonl")],
                "mulch" => fs::read_dir(root.join("expertise"))
                    .ok()
                    .into_iter()
                    .flatten()
                    .filter_map(Result::ok)
                    .map(|entry| entry.path())
                    .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
                    .collect(),
                _ => Vec::new(),
            };
            let mut docs = Vec::new();
            for path in paths {
                let Ok(mut reader) = rhizome::jsonl::open_jsonl(path) else {
                    continue;
                };
                while let Ok(Some(value)) = reader.read_next::<serde_json::Value>() {
                    if let Some(id) = value.get("id").and_then(|id| id.as_str()) {
                        docs.push(Document {
                            id: id.to_owned(),
                            content: [
                                "title",
                                "goal",
                                "description",
                                "body",
                                "content",
                                "objective",
                                "summary",
                            ]
                            .iter()
                            .filter_map(|field| value.get(field).and_then(|v| v.as_str()))
                            .collect::<Vec<_>>()
                            .join("\n"),
                            source: store.name.clone(),
                        });
                    }
                }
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
    let root = store_root();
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
        rhizome::jsonl::atomic_write(&ignore, format!("{prior}{separator}{entry}\n").as_bytes())?;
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

fn normalize_source_path(path: &Path) -> Result<String> {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()?.join(path)
    };
    let abs = fs::canonicalize(&abs).unwrap_or(abs);
    let root = store_root();
    let root = fs::canonicalize(&root).unwrap_or(root);
    let rel = abs.strip_prefix(&root).unwrap_or(&abs);
    Ok(rel.to_string_lossy().to_string())
}

fn resolve_source_path(source: &str) -> PathBuf {
    let path = Path::new(source);
    if path.is_absolute() {
        path.to_path_buf()
    } else {
        store_root().join(path)
    }
}

fn read_documents(path: &Path) -> Result<Vec<Document>> {
    if path.is_dir() {
        let mut files = fs::read_dir(path)?
            .map(|e| e.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        files.sort();
        let mut docs = Vec::new();
        for file in files {
            let is_symlink = fs::symlink_metadata(&file)?.file_type().is_symlink();
            if (file.is_dir() && !is_symlink)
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
    let source = normalize_source_path(path)?;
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

async fn index(paths: &[PathBuf], cleanup: bool) -> Result<serde_json::Value> {
    if paths.is_empty() && !cleanup {
        bail!("index requires at least one path");
    }
    let _lock = FileLock::acquire(
        store_path("write.lock"),
        LockMode::Exclusive,
        Duration::from_secs(30),
    )?;
    let cold_path = store_path("documents.jsonl");
    let (mut existing, _skipped) = if cold_path.exists() {
        rhizome::jsonl::read_jsonl_lenient::<Document>(&cold_path)?
    } else {
        (Vec::new(), Vec::new())
    };
    let before = existing.len();
    if cleanup {
        existing.retain(|doc| resolve_source_path(&doc.source).exists());
    }
    let removed = before - existing.len();
    let mut total = 0;
    for path in paths {
        let docs = read_documents(path).with_context(|| format!("reading {}", path.display()))?;
        let source = normalize_source_path(path)?;
        let source_path = Path::new(&source);
        existing.retain(|doc| {
            doc.source != source
                && !(path.is_dir() && Path::new(&doc.source).starts_with(source_path))
        });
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
    let _ = remove_corrupt_database(&db_path()).await?;
    let (_, rebuilt) = rhizome::index::rebuild_if_changed_with_schema_version(
        db_path(),
        &[Source { path: records_path }],
        SCHEMA_VERSION,
    )
    .await?;
    #[cfg(feature = "fastembed")]
    write_learned_vectors(&existing)?;
    ensure_vector_table().await?;
    import_vectors().await?;
    drop(_lock);
    Ok(
        serde_json::json!({"indexed": total, "sources": paths.len(), "rebuilt": rebuilt, "removed": removed}),
    )
}

async fn search(
    query: &str,
    mode: Mode,
    k: usize,
    limit: usize,
) -> Result<(Vec<Hit>, Option<String>)> {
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
    let stored = read_stored_documents()?
        .into_iter()
        .map(|document| (document.id.clone(), document))
        .collect::<HashMap<_, _>>();
    for document in &mut documents {
        if let Some(original) = stored.get(&document.id) {
            *document = original.clone();
        }
    }
    for document in suite_documents() {
        if !documents.iter().any(|existing| existing.id == document.id) {
            documents.push(document);
        }
    }
    let mut chunks = Vec::new();
    let mut chunk_owners = Vec::new();
    for (owner, doc) in documents.iter().enumerate() {
        let words: Vec<&str> = doc.content.split_whitespace().collect();
        for chunk in words.chunks(850) {
            chunks.push(Document {
                id: doc.id.clone(),
                content: chunk.join(" "),
                source: doc.source.clone(),
            });
            chunk_owners.push(owner);
        }
    }
    let mut lexical_values = vec![0.0_f64; documents.len()];
    for (score, owner) in lexical_scores(query, &chunks).into_iter().zip(chunk_owners) {
        lexical_values[owner] = lexical_values[owner].max(score);
    }
    let (_, _, negative) = query_parts(query);
    for (document, score) in documents.iter().zip(&mut lexical_values) {
        let content = format!(" {} ", tokens(&document.content).join(" "));
        if negative
            .iter()
            .any(|term| content.contains(&format!(" {term} ")))
        {
            *score = 0.0;
        }
    }
    let mut lexical = documents
        .iter()
        .zip(lexical_values)
        .filter(|(_, score)| *score > 0.0)
        .map(|(doc, score)| (doc.clone(), score))
        .collect::<Vec<_>>();
    lexical.sort_by(|(a, score_a), (b, score_b)| {
        score_b.total_cmp(score_a).then_with(|| a.id.cmp(&b.id))
    });
    let lexical_ids = lexical
        .iter()
        .map(|(doc, _)| doc.id.clone())
        .collect::<Vec<_>>();
    let (semantic_scores, semantic_reason) = if mode == Mode::Lexical {
        (HashMap::new(), None)
    } else {
        match semantic_scores(query).await {
            Ok(result) => result,
            Err(error) => (
                HashMap::new(),
                Some(format!("semantic vectors unavailable: {error}")),
            ),
        }
    };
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
            let (_, phrases, negative) = query_parts(query);
            let normalized = format!(" {} ", tokens(&document.content).join(" "));
            if phrases
                .iter()
                .any(|phrase| !normalized.contains(&format!(" {phrase} ")))
                || negative
                    .iter()
                    .any(|term| normalized.contains(&format!(" {term} ")))
            {
                return None;
            }
            let score = if mode == Mode::Lexical || !semantic_available {
                lexical.iter().find(|(doc, _)| doc.id == id)?.1
            } else {
                scores.get(&id).copied().unwrap_or(0.0)
            };
            Some(Hit {
                id: document.id.clone(),
                content: document.content.clone(),
                score,
                expanded_from: None,
            })
        })
        .collect::<Vec<_>>();
    sort_hits_by_score(&mut hits);
    hits.truncate(limit);
    Ok((hits, semantic_reason))
}

fn sort_hits_by_score(hits: &mut [Hit]) {
    hits.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
}

async fn ensure_vector_table() -> Result<()> {
    let db = open_db().await?;
    let conn = db.connect()?;
    conn.execute_batch(
        "CREATE TABLE IF NOT EXISTS embeddings (id TEXT PRIMARY KEY, vector BLOB NOT NULL, model TEXT, dimension INTEGER)",
    ).await?;
    let mut columns = conn.query("PRAGMA table_info(embeddings)", ()).await?;
    let mut names = Vec::new();
    while let Some(row) = columns.next().await? {
        names.push(row.get::<String>(1)?);
    }
    drop(columns);
    if !names.iter().any(|name| name == "model") {
        conn.execute("ALTER TABLE embeddings ADD COLUMN model TEXT", ())
            .await?;
    }
    if !names.iter().any(|name| name == "dimension") {
        conn.execute("ALTER TABLE embeddings ADD COLUMN dimension INTEGER", ())
            .await?;
    }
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
            "INSERT OR REPLACE INTO embeddings (id,vector,model,dimension) VALUES (?,?,?,?)",
            (
                id,
                encode_vector(&vector),
                value.get("model").and_then(|v| v.as_str()).unwrap_or(""),
                value.get("dimension").and_then(|v| v.as_i64()).unwrap_or(0),
            ),
        )
        .await?;
    }
    Ok(())
}

async fn semantic_scores(query: &str) -> Result<(HashMap<String, f64>, Option<String>)> {
    ensure_vector_table().await?;
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn
        .query("SELECT id,vector,model,dimension FROM embeddings", ())
        .await?;
    let mut vectors = Vec::new();
    while let Some(row) = rows.next().await? {
        let id: String = row.get(0)?;
        let turso::Value::Blob(bytes) = row.get_value(1)? else {
            return Ok((HashMap::new(), Some("invalid stored vector".into())));
        };
        let model = row.get::<String>(2).unwrap_or_default();
        let dimension = row.get::<i64>(3).unwrap_or_default();
        let Some(vector) = decode_vector(&bytes) else {
            return Ok((HashMap::new(), Some("invalid stored vector".into())));
        };
        if model != EMBEDDING_MODEL {
            return Ok((
                HashMap::new(),
                Some("stored vector model is missing or incompatible".into()),
            ));
        }
        if dimension != EMBEDDING_DIMENSION as i64 || vector.len() != EMBEDDING_DIMENSION {
            return Ok((
                HashMap::new(),
                Some("stored vector dimension mismatch".into()),
            ));
        }
        vectors.push((id, vector));
    }
    if vectors.is_empty() {
        return Ok((HashMap::new(), Some("no stored vectors".into())));
    }
    #[cfg(feature = "fastembed")]
    let learned_query = learned_embedding(query);
    #[cfg(not(feature = "fastembed"))]
    let learned_query: Option<Vec<f32>> = {
        let _ = query;
        None
    };
    let Some(query_vector) = learned_query else {
        return Ok((
            HashMap::new(),
            Some("compatible query encoder unavailable".into()),
        ));
    };
    if query_vector.len() != EMBEDDING_DIMENSION {
        return Ok((
            HashMap::new(),
            Some("query encoder dimension mismatch".into()),
        ));
    }
    Ok((
        vectors
            .into_iter()
            .filter_map(|(id, vector)| {
                let score = cosine_similarity(&query_vector, &vector);
                (score > 0.0).then_some((id, score))
            })
            .collect(),
        None,
    ))
}

#[cfg(feature = "fastembed")]
fn embedding_model() -> &'static std::sync::Mutex<Option<fastembed::TextEmbedding>> {
    static MODEL: std::sync::OnceLock<std::sync::Mutex<Option<fastembed::TextEmbedding>>> =
        std::sync::OnceLock::new();
    MODEL.get_or_init(|| {
        std::sync::Mutex::new(
            fastembed::TextEmbedding::try_new(
                fastembed::InitOptions::new(fastembed::EmbeddingModel::AllMiniLML6V2)
                    .with_show_download_progress(false),
            )
            .ok(),
        )
    })
}

#[cfg(feature = "fastembed")]
fn learned_embedding(text: &str) -> Option<Vec<f32>> {
    embedding_model()
        .lock()
        .ok()?
        .as_mut()?
        .embed(vec![text], None)
        .ok()?
        .into_iter()
        .next()
}

#[cfg(feature = "fastembed")]
fn write_learned_vectors(documents: &[Document]) -> Result<()> {
    let mut guard = embedding_model()
        .lock()
        .map_err(|_| anyhow::anyhow!("embedding model lock poisoned"))?;
    let Some(model) = guard.as_mut() else {
        return Ok(());
    };
    let texts = documents
        .iter()
        .map(|document| document.content.as_str())
        .collect::<Vec<_>>();
    let vectors = model.embed(texts, None)?;
    let values = documents
        .iter()
        .zip(vectors)
        .map(|(document, embedding)| serde_json::json!({"id": document.id, "model": EMBEDDING_MODEL, "dimension": embedding.len(), "embedding": embedding}))
        .collect::<Vec<_>>();
    rhizome::jsonl::atomic_write_jsonl(store_path("embeddings.jsonl"), &values)?;
    Ok(())
}

fn snippet(content: &str, query: &str) -> String {
    let (terms, phrases, _) = query_parts(query);
    let needle = phrases
        .first()
        .or_else(|| terms.first())
        .map(String::as_str)
        .unwrap_or("");
    let lines: Vec<&str> = content.lines().collect();
    let center = lines
        .iter()
        .position(|line| line.to_lowercase().contains(needle))
        .unwrap_or(0);
    let start = center.saturating_sub(2);
    let end = (center + 3).min(lines.len());
    lines[start..end]
        .iter()
        .enumerate()
        .map(|(i, line)| format!("{}: {}", start + i + 1, line))
        .collect::<Vec<_>>()
        .join("\n")
}

fn read_stored_documents() -> Result<Vec<Document>> {
    let path = store_path("documents.jsonl");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let (docs, _skipped) = rhizome::jsonl::read_jsonl_lenient::<Document>(&path)?;
    Ok(docs)
}

fn cli_command() -> clap::Command {
    ["robot", "format", "quiet"]
        .into_iter()
        .fold(Cli::command(), |cmd, name| {
            cmd.mut_arg(name, |arg| arg.global(true))
        })
}

fn expand_graph_hits(hits: &mut Vec<Hit>) -> Result<()> {
    let current = std::env::current_dir()?;
    let Some(store) = rhizome::StoreRef::discover(current, "mycelium", ".mycelium") else {
        return Ok(());
    };
    let path = store.root.join(store.marker).join("graph.jsonl");
    if !path.exists() {
        return Ok(());
    }
    let mut reader = rhizome::jsonl::open_jsonl(path)?;
    let mut graph = HashMap::new();
    while let Some(value) = reader.read_next::<serde_json::Value>()? {
        if let Some(id) = value.get("id").and_then(|v| v.as_str()) {
            graph.insert(id.to_owned(), value.clone());
        }
    }
    let docs: HashMap<_, _> = suite_documents()
        .into_iter()
        .filter(|d| d.source == "mycelium")
        .map(|d| (d.id.clone(), d))
        .collect();
    let mut seen: HashSet<String> = hits.iter().map(|h| h.id.clone()).collect();
    let mut expanded = Vec::new();
    for hit in hits.iter() {
        if let Some(neighbors) = graph
            .get(&hit.id)
            .and_then(|v| v.get("neighbors"))
            .and_then(|v| v.as_array())
        {
            for neighbor in neighbors {
                if let Some(id) = neighbor.get("id").and_then(|v| v.as_str())
                    && let Some(doc) = docs.get(id)
                    && seen.insert(id.to_owned())
                {
                    expanded.push(Hit {
                        id: id.to_owned(),
                        content: doc.content.clone(),
                        score: 0.0,
                        expanded_from: Some(hit.id.clone()),
                    });
                }
            }
        }
    }
    hits.extend(expanded);
    Ok(())
}

async fn evaluate(path: &Path) -> Result<serde_json::Value> {
    let mut queries: std::collections::BTreeMap<String, HashSet<String>> =
        std::collections::BTreeMap::new();
    for (line_no, line) in fs::read_to_string(path)?.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let value: serde_json::Value = serde_json::from_str(line)
            .with_context(|| format!("invalid qrels line {}", line_no + 1))?;
        let query = value
            .get("query")
            .and_then(|v| v.as_str())
            .context("qrels requires query")?;
        let ids = value
            .get("relevant_ids")
            .and_then(|v| v.as_array())
            .context("qrels requires relevant_ids array")?;
        let set = queries.entry(query.to_owned()).or_default();
        for id in ids {
            let raw = id.as_str().context("relevant_ids must contain strings")?;
            let normalized =
                normalize_source_path(Path::new(raw)).unwrap_or_else(|_| raw.to_owned());
            set.insert(normalized);
        }
    }
    if queries.is_empty() || queries.values().any(HashSet::is_empty) {
        bail!("qrels must contain queries with relevant_ids");
    }
    let mut results = serde_json::Map::new();
    for mode in [Mode::Lexical, Mode::Hybrid] {
        let (mut recall, mut mrr) = (0.0, 0.0);
        let mut fallback_queries = 0;
        for (query, relevant) in &queries {
            let (hits, reason) = search(query, mode, DEFAULT_K, usize::MAX).await?;
            if reason.is_some() {
                fallback_queries += 1;
            }
            recall += hits
                .iter()
                .take(5)
                .filter(|h| relevant.contains(&h.id))
                .count() as f64
                / relevant.len() as f64;
            if let Some(rank) = hits.iter().position(|h| relevant.contains(&h.id)) {
                mrr += 1.0 / (rank + 1) as f64;
            }
        }
        results.insert(format!("{mode:?}").to_lowercase(), serde_json::json!({"recall@5": recall / queries.len() as f64, "mrr": mrr / queries.len() as f64, "semantic_fallback_queries": fallback_queries}));
    }
    Ok(serde_json::json!({"queries": queries.len(), "modes": results}))
}

fn format_capabilities(mode: OutputMode) -> Result<String> {
    let mut caps = rhizome::capabilities::from_clap("truffle", &Cli::command());
    caps.extras = Some(serde_json::json!({
        "qrels": {
            "format": "jsonl",
            "fields": {
                "query": "string",
                "relevant_ids": "array of strings"
            }
        }
    }));
    Ok(rhizome::capabilities::format_capabilities(&caps, mode)?)
}

async fn get_range(spec: &str) -> Result<Option<Document>> {
    if let Some(doc) = get(spec).await? {
        return Ok(Some(doc));
    }
    let mut parts = spec.rsplitn(3, ':');
    let last = parts.next().unwrap_or(spec);
    let (id, from, count) = if let Ok(number) = last.parse::<usize>() {
        match parts.next() {
            Some(prefix) if !prefix.is_empty() => {
                if let Ok(start) = prefix.parse::<usize>() {
                    match parts.next() {
                        Some(doc_id) if !doc_id.is_empty() => (doc_id, start, Some(number)),
                        _ => (spec, 1, None),
                    }
                } else {
                    (prefix, number, None)
                }
            }
            _ => (spec, 1, None),
        }
    } else {
        (spec, 1, None)
    };
    if from == 0 {
        bail!("line numbers start at 1");
    }
    let mut doc = get(id).await?;
    if let Some(document) = &mut doc
        && (from != 1 || count.is_some())
    {
        document.content = document
            .content
            .lines()
            .skip(from - 1)
            .take(count.unwrap_or(usize::MAX))
            .collect::<Vec<_>>()
            .join("\n");
    }
    Ok(doc)
}

async fn get(id: &str) -> Result<Option<Document>> {
    if let Some((suite, item)) = id.split_once(':')
        && let Some(doc) = suite_documents()
            .into_iter()
            .find(|doc| doc.source == suite && doc.id == item)
    {
        return Ok(Some(doc));
    }
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn
        .query("SELECT id,content,source FROM records WHERE id = ?", [id])
        .await?;
    let mut row = rows.next().await?;
    let mut lookup_id = id.to_owned();
    if row.is_none()
        && let Ok(norm) = normalize_source_path(Path::new(id))
        && norm != id
    {
        let mut norm_rows = conn
            .query(
                "SELECT id,content,source FROM records WHERE id = ?",
                [norm.as_str()],
            )
            .await?;
        if let Some(found) = norm_rows.next().await? {
            row = Some(found);
            lookup_id = norm;
        }
    }
    match row {
        Some(row) => {
            if let Some(document) = read_stored_documents()?
                .into_iter()
                .find(|doc| doc.id == lookup_id)
            {
                return Ok(Some(document));
            }
            Ok(Some(Document {
                id: row.get(0)?,
                content: row.get(1)?,
                source: row.get(2)?,
            }))
        }
        None => Ok(None),
    }
}

async fn status() -> Result<serde_json::Value> {
    let path = db_path();
    if !path.exists() {
        return Ok(serde_json::json!({"initialized": false, "documents": 0, "database": path}));
    }
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn.query("SELECT count(*) FROM records", ()).await?;
    let row = rows.next().await?.context("count query returned no row")?;
    let count: i64 = row.get(0)?;
    Ok(serde_json::json!({"initialized": true, "documents": count, "database": path}))
}



fn emit(mode: OutputMode, data: serde_json::Value) -> Result<()> {
    match mode {
        OutputMode::Json | OutputMode::Robot | OutputMode::Toon => {
            println!("{}", Envelope::success(data).serialize(mode)?)
        }
        OutputMode::Table => {
            let rows = match data {
                serde_json::Value::Array(items) => items
                    .into_iter()
                    .map(|item| {
                        vec![
                            item.get("id")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned(),
                            item.get("content")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_owned(),
                        ]
                    })
                    .collect::<Vec<_>>(),
                serde_json::Value::Object(items) => items
                    .into_iter()
                    .map(|(key, value)| {
                        vec![
                            key,
                            value
                                .as_str()
                                .map(str::to_owned)
                                .unwrap_or_else(|| value.to_string()),
                        ]
                    })
                    .collect(),
                other => vec![vec![other.to_string(), String::new()]],
            };
            println!("{}", ui::table(&["Field", "Value"], &rows));
        }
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
    let matches = cli_command().get_matches();
    let quiet = matches.get_flag("quiet");
    let mode = OutputMode::for_stdout(std::env::args_os().map(|a| a.to_string_lossy().into_owned()))
        .unwrap_or(OutputMode::Table);
    let cli = match Cli::from_arg_matches(&matches) {
        Ok(cli) => cli,
        Err(error) => {
            let message = error.to_string();
            if mode == OutputMode::Table {
                eprintln!("{message}");
            } else {
                rhizome::output::emit_failure(
                    mode,
                    rhizome::output::ErrorCode::CommandFailed,
                    message,
                    quiet,
                )?;
            }
            return Ok(ExitCode::General as u8);
        }
    };
    let mode = cli.output.resolve();
    match execute(cli.command, mode, cli.output.quiet).await {
        Ok(code) => Ok(code),
        Err(error) => {
            let message = format!("{error:#}");
            if mode == OutputMode::Table {
                eprintln!("{message}");
            } else {
                rhizome::output::emit_failure(
                    mode,
                    rhizome::output::ErrorCode::CommandFailed,
                    message,
                    cli.output.quiet,
                )?;
            }
            Ok(ExitCode::General as u8)
        }
    }
}

async fn execute(command: Command, mode: OutputMode, quiet: bool) -> Result<u8> {
    let result = match command {
        Command::Init => initialize().await?,
        Command::Index { paths } => index(&paths, false).await?,
        Command::Search {
            query,
            mode,
            k,
            limit,
            min_score,
            explain,
            full,
            expand_graph,
        } => {
            let (mut hits, semantic_reason) = search(&query, mode, k, usize::MAX).await?;
            hits.retain(|hit| hit.score >= min_score);
            if expand_graph {
                expand_graph_hits(&mut hits)?;
            }
            hits.truncate(limit);
            if !full {
                for hit in &mut hits {
                    hit.content = snippet(&hit.content, &query);
                }
            }
            let mut value = serde_json::to_value(hits)?;
            if explain && let Some(items) = value.as_array_mut() {
                for item in items {
                    item["explanation"] = serde_json::json!({"mode": format!("{mode:?}"), "score": item["score"], "semantic_disabled_reason": semantic_reason});
                }
            }
            value
        }
        Command::Eval { qrels } => evaluate(&qrels).await?,
        Command::Capabilities => {
            println!("{}", format_capabilities(mode)?);
            return Ok(ExitCode::Success as u8);
        }
        Command::Get { id, full: _ } => match get_range(&id).await? {
            Some(doc) => serde_json::to_value(doc)?,
            None => {
                let message = format!("document not found: {id}");
                if mode == OutputMode::Table {
                    eprintln!("{message}");
                } else {
                    rhizome::output::emit_failure(
                        mode,
                        rhizome::output::ErrorCode::NotFound,
                        message,
                        quiet,
                    )?;
                }
                return Ok(ExitCode::NotFound as u8);
            }
        },
        Command::Ls => serde_json::to_value(read_stored_documents()?)?,
        Command::MultiGet { ids } => {
            let mut docs = Vec::new();
            for id in ids {
                if let Some(doc) = get_range(&id).await? {
                    docs.push(doc);
                }
            }
            serde_json::to_value(docs)?
        }
        Command::Cleanup => index(&[], true).await?,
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
            rhizome::completions::generate_completions(
                &mut cli_command(),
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
                expanded_from: None,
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
        let dir = tempfile::tempdir_in(".").unwrap();
        fs::write(dir.path().join("a.md"), "hello markdown").unwrap();
        fs::write(
            dir.path().join("b.jsonl"),
            "{\"id\":\"b\",\"content\":\"hello jsonl\"}\n",
        )
        .unwrap();
        assert_eq!(read_documents(dir.path()).unwrap().len(), 2);
    }

    #[test]
    fn read_jsonl_lenient_skips_malformed_lines() {
        let dir = tempfile::tempdir_in(".").unwrap();
        let path = dir.path().join("documents.jsonl");
        fs::write(
            &path,
            "{\"id\":\"a\",\"source\":\"a.md\",\"content\":\"hello\"}\n{not valid json}\n{\"id\":\"b\",\"source\":\"b.md\",\"content\":\"world\"}\n",
        )
        .unwrap();
        let (docs, skipped) = rhizome::jsonl::read_jsonl_lenient::<Document>(&path).unwrap();
        assert_eq!(docs.len(), 2);
        assert_eq!(skipped.len(), 1);
        assert_eq!(docs[0].id, "a");
        assert_eq!(docs[1].id, "b");
    }

    #[test]
    fn capabilities_human_renders_table_not_json_envelope() {
        let rendered = format_capabilities(OutputMode::Table).unwrap();
        assert!(!rendered.trim_start().starts_with('{'));
        assert!(rendered.contains("Command"));
        assert!(rendered.contains("Arguments"));
        assert!(rendered.contains("Required"));
        assert!(rendered.contains("search"));
        assert!(rendered.contains("capabilities"));
        assert!(rendered.contains("schema_version: 1"));
        assert!(rendered.contains("output: rhizome envelope"));
        assert!(rendered.contains("qrels"));
    }

    #[test]
    fn capabilities_json_and_toon_emit_envelope() {
        let json_out = format_capabilities(OutputMode::Json).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&json_out).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["data"]["schema_version"], 1);

        let toon_out = format_capabilities(OutputMode::Toon).unwrap();
        assert!(toon_out.starts_with("ok: true\n"));
        assert!(toon_out.contains("schema_version: 1"));
    }

    #[test]
    fn table_format_resolves_to_human() {
        let mode = OutputMode::resolve(["--format", "table"], false).unwrap();
        assert_eq!(mode, OutputMode::Table);
    }
}
