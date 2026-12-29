# truffle

Rust rewrite of tobi/qmd: lexical + semantic search with variable-K RRF over turso and rhizome

Vector records in `.truffle/embeddings.jsonl` include `id`, `embedding`, `model`, and `dimension`. The built-in learned encoder uses model `fastembed:AllMiniLML6V2` and dimension 384. Legacy vectors without metadata and vectors incompatible with the active encoder disable semantic search; hybrid and semantic modes fall back to lexical search. Use `search --explain` to see the reason on each result.
