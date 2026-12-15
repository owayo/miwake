//! Read a JSON array of image paths from stdin and return one OCR document per image.

#[path = "../src/ocr_json.rs"]
mod ocr_json;

use clap::Parser;
use miwake::ocr::{Charset, Engine, Options};
use std::io::{self, Write};
use std::num::NonZeroUsize;
use std::path::PathBuf;

#[derive(Parser)]
struct Args {
    /// Directory of the installed models and their default set.
    model_dir: PathBuf,
    /// Number of worker threads for recognition.
    threads: NonZeroUsize,
    /// Character set for decoding.
    #[arg(long, default_value = Charset::default().name())]
    charset: String,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let paths: Vec<PathBuf> = serde_json::from_reader(io::stdin().lock())?;
    miwake_core::parallel::set_threads(args.threads.get())?;
    let engine = Engine::open_dir(args.model_dir)?;
    let options = Options {
        charset: Charset::parse(&args.charset)?,
        ..Options::default()
    };
    let mut documents = Vec::with_capacity(paths.len());
    for path in paths {
        let page = engine.recognize(&miwake::open(&path)?, &options)?;
        documents.push(ocr_json::document(&engine, &page));
    }
    let mut out = io::stdout().lock();
    serde_json::to_writer(&mut out, &documents)?;
    writeln!(out)?;
    Ok(())
}
