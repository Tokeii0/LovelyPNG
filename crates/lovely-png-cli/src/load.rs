//! Loading images of every supported format with the core library's decoders.

use lovely_png_core::{
    auto_repair_png, decode_document, repair_raw_file_bytes, DecodeOutput, NativeSampleBuffer,
    PngDocument, PreviewOptions, RgbaImageBuffer,
};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

/// Largest image loaded, in pixels.
const MAX_PIXELS: u64 = 64_000_000;

/// The container formats the command line accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
    Webp,
    Gif,
    Bmp,
    Tiff,
}

impl Format {
    /// Names the format from the file's first bytes.
    pub fn detect(raw: &[u8]) -> Option<Format> {
        if raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
            Some(Format::Png)
        } else if raw.starts_with(&[0xFF, 0xD8, 0xFF]) {
            Some(Format::Jpeg)
        } else if raw.len() >= 12 && &raw[0..4] == b"RIFF" && &raw[8..12] == b"WEBP" {
            Some(Format::Webp)
        } else if raw.starts_with(b"GIF87a") || raw.starts_with(b"GIF89a") {
            Some(Format::Gif)
        } else if raw.starts_with(b"BM") {
            Some(Format::Bmp)
        } else if raw.starts_with(&[b'I', b'I', 0x2A, 0x00])
            || raw.starts_with(&[b'M', b'M', 0x00, 0x2A])
        {
            Some(Format::Tiff)
        } else {
            None
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg => "jpeg",
            Format::Webp => "webp",
            Format::Gif => "gif",
            Format::Bmp => "bmp",
            Format::Tiff => "tiff",
        }
    }
}

/// An image file ready for analysis.
pub struct LoadedImage {
    pub raw: Vec<u8>,
    pub format: Format,
    /// The parsed chunks, for PNG files.
    pub doc: Option<PngDocument>,
    pub rgba: RgbaImageBuffer,
    /// The file's own samples, for PNG files with more than 8 bits per channel or a palette.
    pub native: Option<NativeSampleBuffer>,
    /// Set when the file was damaged and had to be repaired before it could be decoded.
    pub repaired: bool,
}

/// Match the desktop batch limit, even for files that grow during the read.
pub fn read_input(path: &Path) -> Result<Vec<u8>, String> {
    use std::io::Read;
    const LIMIT: u64 = 128 * 1024 * 1024;
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    if !meta.is_file() || meta.len() > LIMIT {
        return Err("Expected a regular file up to 128 MiB".into());
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(LIMIT + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    if bytes.len() as u64 > LIMIT {
        return Err("Input exceeds 128 MiB".into());
    }
    Ok(bytes)
}

/// Reads and decodes an image. A damaged PNG is repaired first when that is possible.
pub fn load(path: &Path) -> Result<LoadedImage, String> {
    let raw = read_input(path)?;
    if raw.is_empty() {
        return Err(format!("{} is empty", path.display()));
    }
    catch_unwind(AssertUnwindSafe(|| decode(&raw)))
        .map_err(|_| "The decoder failed unexpectedly on this file".to_string())?
        .map(|(rgba, native, doc, repaired)| LoadedImage {
            format: Format::detect(&raw).unwrap_or(Format::Png),
            raw,
            doc,
            rgba,
            native,
            repaired,
        })
}

type Decoded = (
    RgbaImageBuffer,
    Option<NativeSampleBuffer>,
    Option<PngDocument>,
    bool,
);

fn decode(raw: &[u8]) -> Result<Decoded, String> {
    if looks_like_png(raw) {
        return decode_png(raw);
    }
    let reader = image::ImageReader::new(std::io::Cursor::new(raw))
        .with_guessed_format()
        .map_err(|err| format!("Could not identify the image format: {err}"))?;
    let (width, height) = reader
        .into_dimensions()
        .map_err(|err| format!("Could not read the image dimensions: {err}"))?;
    check_pixel_count(width, height)?;
    let decoded = image::load_from_memory(raw)
        .map_err(|err| format!("Could not decode the image: {err}"))?
        .to_rgba8();
    let (width, height) = decoded.dimensions();
    Ok((
        RgbaImageBuffer {
            width,
            height,
            pixels: decoded.into_raw(),
        },
        None,
        None,
        false,
    ))
}

pub fn looks_like_png(raw: &[u8]) -> bool {
    Format::detect(raw) == Some(Format::Png)
        || (Format::detect(raw).is_none() && raw.get(12..16) == Some(b"IHDR"))
}

fn decode_png(raw: &[u8]) -> Result<Decoded, String> {
    // A file whose signature or chunk structure is broken is rebuilt from its raw bytes.
    let (doc, repaired) = match PngDocument::from_bytes(raw) {
        Ok(doc) => (doc, false),
        Err(err) => (
            repair_raw_file_bytes(raw)
                .map_err(|repair_err| format!("Not a readable PNG: {err}; {repair_err}"))?
                .0,
            true,
        ),
    };
    if let Some(ihdr) = doc.parse_ihdr() {
        check_pixel_count(ihdr.width, ihdr.height)?;
    }
    if let Ok(DecodeOutput {
        image,
        native_samples,
        ..
    }) = decode_document(&doc, &PreviewOptions::default())
    {
        return Ok((image, native_samples, Some(doc), repaired));
    }
    let result = auto_repair_png(Some(raw), &doc)
        .map_err(|err| format!("The PNG could not be decoded or repaired: {err}"))?;
    let DecodeOutput {
        image,
        native_samples,
        ..
    } = decode_document(&result.repaired_doc, &PreviewOptions::default())
        .map_err(|err| format!("The repaired PNG could not be decoded: {err}"))?;
    Ok((image, native_samples, Some(result.repaired_doc), true))
}

fn check_pixel_count(width: u32, height: u32) -> Result<(), String> {
    if width as u64 * height as u64 > MAX_PIXELS {
        Err(format!(
            "The image is {width}×{height} pixels, which is larger than the {MAX_PIXELS} pixel limit"
        ))
    } else {
        Ok(())
    }
}
