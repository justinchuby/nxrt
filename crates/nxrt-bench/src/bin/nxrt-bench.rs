//! Identical-source fusion ablation. Only compiled by explicit benchmark builds.
mod ablate;
use clap::Parser;

#[derive(Parser)]
enum Command {
    /// Compare provider plans with individual rules or a group disabled.
    Ablate(ablate::Args),
}
fn main() -> anyhow::Result<()> {
    match Command::parse() {
        Command::Ablate(args) => args.run(),
    }
}
