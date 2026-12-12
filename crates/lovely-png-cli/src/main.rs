//! Headless local image analysis. Except for help and raw streams, stdout is one JSON object.
mod commands;
mod load;
mod report;
mod tools;

use serde_json::{json, Value};
use std::collections::HashMap;
use std::io::{self, Write};
use std::path::Path;
use std::process::ExitCode;

const VERSION: &str = env!("CARGO_PKG_VERSION");
const HELP: &str = "\
Usage: lovelypng-cli COMMAND [OPTIONS] IMAGE...
Local images: PNG, JPEG, WebP, BMP, GIF, TIFF. Outputs must be new files.

  scan [--deep] [--extract DIR] IMAGE...   Structure, hidden data, codes, authenticity
  decode [--deep] IMAGE...                 Read QR codes and barcodes
  lsb IMAGE [SPEC] [--max-bytes N] [--extract DIR | --raw [--out FILE]]
  planes --out DIR IMAGE                   Write R/G/B/A and combined RGB bit planes
  height [--out DIR] PNG                   List CRC/IDAT candidates; optionally write copies
  repair --out FILE PNG                    Repair a PNG into a new file
  qr-repair --out FILE IMAGE               Rebuild QR finders and try decoding
  report [--layout single|per-image] --out PATH [--title PREFIX] IMAGE...
                                            Single DOCX file (default) or per-image directory
  tools OPERATION [ARGS...] [--out FILE]   Local utilities (tools help for operations)

LSB SPEC: bN,CHANNELS[,PACK[,SCAN]] (default b1,rgb,lsb,xy)
  b1 = 1 lowest bit (bit 0), b2 = 2 lowest bits, through b8 (all low-byte bits).
  CHANNELS: distinct r/g/b/a in reading order. PACK: lsb (low bit first) or msb
  (high bit first), both within each selection and when filling the output byte.
  SCAN: xy, yx, xY, Yx, Xy, YX. First axis varies fastest; uppercase reverses it.
  --max-bytes 1..4194304 (default 4096). --raw emits bytes, not JSON, to stdout
  unless --out is given. --extract writes embedded files, never runs them.

--deep scans additional barcode variants, including channels and bit planes.
--en selects English analysis/report text. --compact prints single-line JSON.
-- ends options. -h/--help shows usage. --version prints the version.
Errors exit 1 with JSON (stderr for raw stdout). Earlier new files may remain.

Examples:
  lovelypng-cli decode --deep code.png
  lovelypng-cli lsb image.png b1,r,msb,xy --raw --out bits.bin
  lovelypng-cli report --layout per-image --out reports a.jpg b.png
";

fn main() -> ExitCode {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let Ok(args) = args
        .into_iter()
        .map(|s| s.into_string())
        .collect::<Result<Vec<_>, _>>()
    else {
        return fail("Arguments must be valid Unicode".into(), false);
    };
    let command = args.first().map(String::as_str).unwrap_or("help");
    if matches!(command, "help" | "--help" | "-h")
        || args
            .iter()
            .take_while(|a| *a != "--")
            .any(|a| a == "--help" || a == "-h")
    {
        return status(io::stdout().write_all(HELP.as_bytes()));
    }
    if matches!(command, "--version" | "-V") {
        return status(writeln!(io::stdout(), "lovelypng-cli {VERSION}"));
    }
    let flags = || args.iter().take_while(|a| *a != "--");
    let raw_stdout = command == "lsb"
        && flags().any(|a| a == "--raw")
        && !flags().any(|a| a == "--out" || a.starts_with("--out="));
    let options = match Options::parse(command, &args[1..]) {
        Ok(o) => o,
        Err(e) => return fail(e, raw_stdout),
    };
    match std::panic::catch_unwind(|| run(command, &options)) {
        Ok(Ok(Some(value))) => {
            let mut out = io::stdout().lock();
            let result = if options.has("compact") {
                serde_json::to_writer(&mut out, &value)
            } else {
                serde_json::to_writer_pretty(&mut out, &value)
            };
            if result.is_err() {
                return ExitCode::FAILURE;
            }
            status(writeln!(out).and_then(|_| out.flush()))
        }
        Ok(Ok(None)) => ExitCode::SUCCESS,
        Ok(Err(e)) => fail(e, raw_stdout),
        Err(_) => fail("Image analysis failed unexpectedly".into(), raw_stdout),
    }
}

fn run(command: &str, options: &Options) -> Result<Option<Value>, String> {
    match command {
        "scan" => commands::scan(options),
        "decode" => commands::decode(options),
        "lsb" => match commands::lsb(options)? {
            commands::LsbOutput::Raw(bytes) => {
                let mut out = io::stdout().lock();
                out.write_all(&bytes)
                    .and_then(|_| out.flush())
                    .map_err(|e| format!("Cannot write stdout: {e}"))?;
                return Ok(None);
            }
            commands::LsbOutput::Json(value) => Ok(value),
        },
        "planes" => commands::planes(options),
        "height" => commands::height(options),
        "repair" => commands::repair(options),
        "qr-repair" => commands::qr_repair(options),
        "report" => report::report(options),
        "tools" => tools::run(options),
        _ => Err(format!(
            "Unknown command `{command}`. Run lovelypng-cli --help"
        )),
    }
    .map(Some)
}

fn status(result: io::Result<()>) -> ExitCode {
    if result.is_ok() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    }
}

fn fail(message: String, raw_stdout: bool) -> ExitCode {
    let error = json!({"error": message});
    let _ = if raw_stdout {
        writeln!(io::stderr(), "{error}")
    } else {
        writeln!(io::stdout(), "{error}")
    };
    ExitCode::FAILURE
}

#[derive(Default)]
pub struct Options {
    values: HashMap<String, String>,
    positional: Vec<String>,
}

impl Options {
    fn parse(command: &str, args: &[String]) -> Result<Self, String> {
        let mut options = Self::default();
        let mut args = args.iter();
        while let Some(arg) = args.next() {
            if arg == "--" {
                options.positional.extend(args.cloned());
                break;
            }
            let Some(flag) = arg.strip_prefix("--") else {
                if arg.starts_with('-') && command != "tools" {
                    return Err(format!(
                        "Unknown option `{arg}`; use -- before filenames starting with -"
                    ));
                }
                options.positional.push(arg.clone());
                continue;
            };
            let (name, inline) = flag
                .split_once('=')
                .map_or((flag, None), |(n, v)| (n, Some(v)));
            let takes_value = match (command, name) {
                (_, "en" | "compact") | ("scan" | "decode", "deep") | ("lsb", "raw") => false,
                ("lsb" | "scan", "extract")
                | ("lsb", "max-bytes")
                | ("report", "layout" | "title")
                | (
                    "lsb" | "planes" | "height" | "repair" | "qr-repair" | "report" | "tools",
                    "out",
                ) => true,
                _ => return Err(format!("Unknown option --{name} for {command}")),
            };
            let value = if takes_value {
                inline
                    .or_else(|| {
                        args.next()
                            .map(String::as_str)
                            .filter(|v| !v.starts_with("--"))
                    })
                    .filter(|v| !v.trim().is_empty())
                    .ok_or_else(|| format!("--{name} needs a value"))?
            } else if inline.is_some() {
                return Err(format!("--{name} takes no value"));
            } else {
                ""
            };
            if options
                .values
                .insert(name.to_owned(), value.to_owned())
                .is_some()
            {
                return Err(format!("Repeated option --{name}"));
            }
        }
        Ok(options)
    }

    pub fn has(&self, name: &str) -> bool {
        self.values.contains_key(name)
    }
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }
    pub fn need(&self, name: &str) -> Result<&str, String> {
        self.get(name)
            .ok_or_else(|| format!("--{name} is required"))
    }
    pub fn positional(&self) -> &[String] {
        &self.positional
    }
    pub fn images(&self) -> Result<&[String], String> {
        if self.positional.is_empty() {
            Err("Expected at least one image".into())
        } else {
            Ok(&self.positional)
        }
    }
    pub fn one_image(&self, command: &str) -> Result<&str, String> {
        match self.positional.as_slice() {
            [image] => Ok(image),
            _ => Err(format!("`lovelypng-cli {command}` needs exactly one image")),
        }
    }
    pub fn chinese(&self) -> bool {
        !self.has("en")
    }
}

/// Exclusive creation is a single OS operation; never check existence then truncate.
pub fn write_file(path: impl AsRef<Path>, bytes: &[u8]) -> Result<(), String> {
    let path = path.as_ref();
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|e| {
            format!(
                "Cannot create new file {} (no overwrite): {e}",
                path.display()
            )
        })?;
    file.write_all(bytes)
        .and_then(|_| file.flush())
        .map_err(|e| format!("Cannot write {}: {e}", path.display()))
}
