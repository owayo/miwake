//! Export the model inputs for each line and a JSON manifest.
//!
//! An entry of the list is an image path, whose lines are detected, or an object with the image
//! and the regions to read, in the form that `recognize --regions` takes:
//!
//! ```json
//! ["page.png",
//!  {"image": "screen.png",
//!   "regions": [{"bbox": {"x": 40, "y": 600, "width": 1200, "height": 48}}]}]
//! ```

#[path = "../src/regions/value.rs"]
mod regions;

use clap::Parser;
use miwake::ocr::{Engine, Options};
use serde_json::{Value, json};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

#[derive(Parser)]
struct Args {
    /// JSON array of image paths, or of {"image": PATH, "regions": [...]} objects. Paths are
    /// resolved from the working directory.
    paths: PathBuf,
    /// New directory to receive manifest.json and little-endian float32 tensors.
    output: PathBuf,
}

fn write_tensor(path: &Path, data: &[f32]) -> io::Result<()> {
    let mut out = BufWriter::new(File::create_new(path)?);
    for &value in data {
        out.write_all(&value.to_le_bytes())?;
    }
    out.flush()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    if args.output.try_exists()? {
        return Err(format!("output directory already exists: {}", args.output.display()).into());
    }
    let entries: Vec<Value> = serde_json::from_reader(BufReader::new(File::open(&args.paths)?))?;
    let engine = Engine::load_default()?;
    let options = Options::default();
    // Publish the complete directory in one rename. On an error, only scratch files are removed.
    let parent = args
        .output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let scratch = tempfile::tempdir_in(parent)?;
    let mut manifest = Vec::with_capacity(entries.len());
    for (image_index, entry) in entries.iter().enumerate() {
        let (image, given) = match entry {
            Value::String(image) => (image.as_str(), None),
            _ => {
                let image = entry["image"]
                    .as_str()
                    .ok_or_else(|| format!("entry {image_index} has no image path"))?;
                let regions = regions::from_value(&entry["regions"])
                    .map_err(|e| format!("entry {image_index} ({image}): {e}"))?;
                (image, Some(regions))
            }
        };
        let page = match &given {
            Some(regions) => engine.prepare_lines(&miwake::open(image)?, regions, &options)?,
            None => engine.prepare(&miwake::open(image)?, &options)?,
        };
        let mut lines = Vec::with_capacity(page.lines.len());
        for (line_index, line) in page.lines.iter().enumerate() {
            // Keep the original training input when a supplied line also has a
            // tentative reading with a small character moved inside the box.
            let (inputs, content_width) = match &line.unextended {
                Some(original) if given.is_some() && original.rect == line.rect => {
                    (&original.inputs, original.content_width)
                }
                _ => (&line.inputs, line.content_width),
            };
            let [tensor] = inputs.as_slice() else {
                return Err(
                    format!("expected one model input for line {line_index} of {image}").into(),
                );
            };
            let file = format!("{image_index:06}-{line_index:04}.f32");
            write_tensor(&scratch.path().join(&file), tensor.data())?;
            let r = line.rect;
            lines.push(json!({
                "file": file,
                "shape": tensor.shape(),
                "bbox": [r.x, r.y, r.right(), r.bottom()],
                "direction": line.direction.name(),
                "content_width": content_width,
            }));
        }
        manifest.push(json!({"image": image, "lines": lines}));
    }
    let mut out = BufWriter::new(File::create_new(scratch.path().join("manifest.json"))?);
    serde_json::to_writer(&mut out, &manifest)?;
    out.flush()?;
    drop(out);
    fs::rename(scratch.path(), &args.output)?;
    Ok(())
}
