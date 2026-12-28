use clap::Parser;

#[derive(Parser)]
#[command(name = "truffle", about = "Rust rewrite of tobi/qmd: lexical + semantic search with variable-K RRF over turso and rhizome")]
struct Cli {}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let _cli = Cli::parse();
    Ok(())
}
