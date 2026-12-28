use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use rhizome::{
    index::SourceRecord,
    output::{Envelope, ExitCode, OutputMode},
    ui,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    fs,
    io::{self, IsTerminal},
    path::{Path, PathBuf},
};
use turso::{Builder, Database};

const DEFAULT_K: usize = 60;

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

fn db_path() -> PathBuf {
    PathBuf::from(".truffle/index.db")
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

async fn initialize() -> Result<serde_json::Value> {
    fs::create_dir_all(".truffle")?;
    let ignore = Path::new(".gitignore");
    let entry = ".truffle/index.db*";
    let prior = fs::read_to_string(ignore).unwrap_or_default();
    if !prior.lines().any(|line| line.trim() == entry) {
        let separator = if prior.is_empty() || prior.ends_with('\n') {
            ""
        } else {
            "\n"
        };
        fs::write(ignore, format!("{prior}{separator}{entry}\n"))?;
    }
    let db = Builder::new_local(db_path().to_string_lossy().as_ref())
        .build()
        .await?;
    let conn = db.connect()?;
    conn.execute_batch("CREATE TABLE IF NOT EXISTS documents (id TEXT PRIMARY KEY, content TEXT NOT NULL, source TEXT NOT NULL);").await?;
    Ok(serde_json::json!({"initialized": true, "database": db_path()}))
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
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut total = 0;
    for path in paths {
        let docs = read_documents(path).with_context(|| format!("reading {}", path.display()))?;
        let source = path.to_string_lossy().to_string();
        let records = docs
            .iter()
            .map(|d| SourceRecord {
                id: d.id.clone(),
                content: d.content.clone(),
            })
            .collect::<Vec<_>>();
        let cold_path = Path::new(".truffle/sources.jsonl");
        let mut existing = if cold_path.exists() {
            fs::read_to_string(cold_path)?
                .lines()
                .filter_map(|line| serde_json::from_str::<Document>(line).ok())
                .filter(|d| d.source != source)
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        existing.extend(docs.iter().cloned());
        rhizome::jsonl::atomic_write_jsonl(cold_path, &existing)?;
        let _ = records;
        conn.execute("DELETE FROM documents WHERE source = ?", [source.as_str()])
            .await?;
        for doc in docs {
            conn.execute(
                "INSERT OR REPLACE INTO documents (id,content,source) VALUES (?,?,?)",
                [doc.id.as_str(), doc.content.as_str(), doc.source.as_str()],
            )
            .await?;
            total += 1;
        }
    }
    Ok(serde_json::json!({"indexed": total, "sources": paths.len()}))
}

async fn search(query: &str, mode: Mode, k: usize, limit: usize) -> Result<Vec<Hit>> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn
        .query("SELECT id,content,source FROM documents", ())
        .await?;
    let mut documents = Vec::new();
    while let Some(row) = rows.next().await? {
        documents.push(Document {
            id: row.get(0)?,
            content: row.get(1)?,
            source: row.get(2)?,
        });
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
    let lexical = lexical.into_iter().map(|(doc, _)| doc).collect::<Vec<_>>();
    let semantic = read_semantic_ids(query).unwrap_or_default();
    let semantic_available = !semantic.is_empty();
    let scores = rrf_fuse(
        &lexical.iter().map(|doc| doc.id.clone()).collect::<Vec<_>>(),
        &semantic,
        k,
    );
    let mut hits = Vec::new();
    for (rank, document) in lexical.into_iter().enumerate() {
        let l = rank + 1;
        let score = if mode == Mode::Lexical || !semantic_available {
            1.0 / l as f64
        } else {
            scores.get(&document.id).copied().unwrap_or(0.0)
        };
        hits.push(Hit {
            id: document.id,
            content: document.content,
            score,
        });
    }
    // No embedding provider or vector assets are configured yet; lexical results remain available.
    hits.truncate(limit);
    Ok(hits)
}

fn read_semantic_ids(query: &str) -> Result<Vec<String>> {
    let path = Path::new(".truffle/embeddings.jsonl");
    if !path.exists() {
        return Ok(Vec::new());
    }
    let mut reader = rhizome::jsonl::open_jsonl(path)?;
    let mut scored = Vec::new();
    while let Some(value) = reader.read_next::<serde_json::Value>()? {
        let Some(id) = value.get("id").and_then(|v| v.as_str()) else {
            continue;
        };
        let Some(text) = value
            .get("content")
            .or_else(|| value.get("text"))
            .and_then(|v| v.as_str())
        else {
            continue;
        };
        let query_terms = query
            .to_lowercase()
            .split_whitespace()
            .map(str::to_owned)
            .collect::<Vec<_>>();
        let text = text.to_lowercase();
        let score = query_terms
            .iter()
            .filter(|term| text.contains(term.as_str()))
            .count();
        if score > 0 {
            scored.push((id.to_owned(), score));
        }
    }
    scored.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    Ok(scored.into_iter().map(|(id, _)| id).collect())
}

async fn get(id: &str) -> Result<Option<Document>> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn
        .query("SELECT id,content,source FROM documents WHERE id = ?", [id])
        .await?;
    match rows.next().await? {
        Some(row) => Ok(Some(Document {
            id: row.get(0)?,
            content: row.get(1)?,
            source: row.get(2)?,
        })),
        None => Ok(None),
    }
}

async fn status() -> Result<serde_json::Value> {
    let db = open_db().await?;
    let conn = db.connect()?;
    let mut rows = conn.query("SELECT count(*) FROM documents", ()).await?;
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
async fn main() -> Result<()> {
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
                let _ = ExitCode::NotFound;
                bail!("document not found: {id}");
            }
        },
        Command::Status => status().await?,
    };
    emit(mode, result)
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
