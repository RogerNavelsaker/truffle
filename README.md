# truffle

Rust rewrite of tobi/qmd: lexical + semantic search with variable-K RRF over turso and rhizome

Vector records in `.truffle/embeddings.jsonl` include `id`, `embedding`, `model`, and `dimension`. The built-in learned encoder uses model `fastembed:AllMiniLML6V2` and dimension 384. Legacy vectors without metadata and vectors incompatible with the active encoder disable semantic search; hybrid and semantic modes fall back to lexical search. Use `search --explain` to see the reason on each result.

Search includes readable fields from discovered suite stores, including `.mycelium/graph.jsonl`. Retrieve a suite record with `truffle get <suite>:<id>`. Add `--expand-graph` to search to append one-hop Mycelium neighbors after direct hits; `expanded_from` identifies the direct hit. The result limit includes neighbors.

`truffle eval qrels.jsonl` compares lexical and hybrid search using mean recall@5 and mean reciprocal rank (over the full result list). Each JSONL line contains a `query` string and a `relevant_ids` array of document IDs. Repeated query lines are merged. The report counts hybrid queries that fell back to lexical search. `truffle capabilities` emits a machine-readable command, argument, and qrels schema summary. Output flags such as `--json` work before or after a subcommand.
