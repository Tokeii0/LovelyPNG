//! Pillars 1 & 2 of LovelyPNG's Authenticity Forensics Engine:
//! - Pillar 1: File magic signature & extension spoofing validation, container boundary &
//!   polyglot trailing-payload inspection, and JPEG/PNG codec & encoding fingerprinting.
//! - Pillar 2: Deep EXIF / GPS / IFD1 embedded thumbnail / MakerNote parser, structured XMP
//!   metadata & `xmpMM:History` parser, and IPTC IIM / Photoshop `8BIM` resource parser.
//!
//! Pure Rust, zero external C dependencies, fully `serde`-serializable.

use crate::metadata::extract_text_entries;
use crate::types::{ChunkType, IhdrInfo, PngDocument, PNG_SIGNATURE};
use flate2::read::ZlibDecoder;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::Read;

// ============================================================================
// 1. Magic Bytes, Extension Spoofing & Container Boundary / Polyglot Inspector
// ============================================================================

/// Recognized container or file format identified strictly from binary magic bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DetectedFileFormat {
    Png,
    Apng,
    Jpeg,
    Webp,
    Gif87a,
    Gif89a,
    Bmp,
    TiffLe,
    TiffBe,
    Heic,
    Avif,
    Jxl,
    Psd,
    Ico,
    Cur,
    Svg,
    Pdf,
    Zip,
    Rar,
    SevenZip,
    Gzip,
    Mp4Mov,
    Unknown,
}

impl DetectedFileFormat {
    /// Human-readable short format label.
    pub fn label(self) -> &'static str {
        match self {
            Self::Png => "PNG",
            Self::Apng => "APNG",
            Self::Jpeg => "JPEG",
            Self::Webp => "WebP",
            Self::Gif87a => "GIF (87a)",
            Self::Gif89a => "GIF (89a)",
            Self::Bmp => "BMP",
            Self::TiffLe => "TIFF (Little-Endian)",
            Self::TiffBe => "TIFF (Big-Endian)",
            Self::Heic => "HEIC / HEIF",
            Self::Avif => "AVIF",
            Self::Jxl => "JPEG XL",
            Self::Psd => "Adobe PSD",
            Self::Ico => "ICO",
            Self::Cur => "CUR",
            Self::Svg => "SVG",
            Self::Pdf => "PDF",
            Self::Zip => "ZIP Archive",
            Self::Rar => "RAR Archive",
            Self::SevenZip => "7-Zip Archive",
            Self::Gzip => "GZIP Archive",
            Self::Mp4Mov => "MP4 / MOV",
            Self::Unknown => "Unknown",
        }
    }

    /// Standard MIME type for the detected format.
    pub fn mime_type(self) -> &'static str {
        match self {
            Self::Png => "image/png",
            Self::Apng => "image/apng",
            Self::Jpeg => "image/jpeg",
            Self::Webp => "image/webp",
            Self::Gif87a | Self::Gif89a => "image/gif",
            Self::Bmp => "image/bmp",
            Self::TiffLe | Self::TiffBe => "image/tiff",
            Self::Heic => "image/heic",
            Self::Avif => "image/avif",
            Self::Jxl => "image/jxl",
            Self::Psd => "image/vnd.adobe.photoshop",
            Self::Ico => "image/x-icon",
            Self::Cur => "image/x-win-bitmap",
            Self::Svg => "image/svg+xml",
            Self::Pdf => "application/pdf",
            Self::Zip => "application/zip",
            Self::Rar => "application/vnd.rar",
            Self::SevenZip => "application/x-7z-compressed",
            Self::Gzip => "application/gzip",
            Self::Mp4Mov => "video/mp4",
            Self::Unknown => "application/octet-stream",
        }
    }

    /// Canonical lowercase filename extensions accepted without triggering a spoofing warning.
    pub fn canonical_extensions(self) -> &'static [&'static str] {
        match self {
            Self::Png => &["png"],
            Self::Apng => &["apng", "png"],
            Self::Jpeg => &["jpg", "jpeg", "jpe", "jfif", "jif"],
            Self::Webp => &["webp"],
            Self::Gif87a | Self::Gif89a => &["gif"],
            Self::Bmp => &["bmp", "dib"],
            Self::TiffLe | Self::TiffBe => &["tif", "tiff", "dng"],
            Self::Heic => &["heic", "heif", "hif"],
            Self::Avif => &["avif", "avifs"],
            Self::Jxl => &["jxl"],
            Self::Psd => &["psd", "psb"],
            Self::Ico => &["ico"],
            Self::Cur => &["cur"],
            Self::Svg => &["svg"],
            Self::Pdf => &["pdf"],
            Self::Zip => &["zip", "docx", "xlsx", "pptx", "jar", "apk", "epub", "odt"],
            Self::Rar => &["rar"],
            Self::SevenZip => &["7z"],
            Self::Gzip => &["gz", "gzip", "tgz"],
            Self::Mp4Mov => &["mp4", "mov", "m4v", "m4a", "qt", "3gp"],
            Self::Unknown => &[],
        }
    }

    /// True if the detected format is an image container.
    pub fn is_image(self) -> bool {
        matches!(
            self,
            Self::Png
                | Self::Apng
                | Self::Jpeg
                | Self::Webp
                | Self::Gif87a
                | Self::Gif89a
                | Self::Bmp
                | Self::TiffLe
                | Self::TiffBe
                | Self::Heic
                | Self::Avif
                | Self::Jxl
                | Self::Psd
                | Self::Ico
                | Self::Cur
                | Self::Svg
        )
    }
}

/// Container boundary & appended trailing-data / polyglot diagnostic result.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PolyglotTrailingInfo {
    /// Expected byte offset where the primary container ends, if determinable.
    pub container_end_offset: Option<usize>,
    /// Actual length of the input file buffer in bytes.
    pub actual_file_size: usize,
    /// Number of bytes remaining after `container_end_offset` (`0` if clean or truncated).
    pub trailing_byte_count: usize,
    /// True if the declared container size exceeds `actual_file_size` (truncated container).
    pub container_truncated: bool,
    /// Detected secondary file format inside the trailing bytes, if any.
    pub trailing_magic_format: Option<DetectedFileFormat>,
    /// Offset relative to the start of the trailing payload where the secondary magic begins.
    pub trailing_magic_offset: Option<usize>,
    /// True if trailing data carries another recognized file signature (polyglot / appended archive).
    pub polyglot_detected: bool,
    pub boundary_note_zh: String,
    pub boundary_note_en: String,
}

/// Full magic-byte, extension spoofing, and container boundary inspection report.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MagicInspectionReport {
    pub detected_format: DetectedFileFormat,
    pub format_label: String,
    pub mime_type: String,
    pub magic_hex_preview: String,
    pub declared_extension: Option<String>,
    pub extension_matches_magic: bool,
    pub spoofing_detected: bool,
    pub spoofing_summary_zh: String,
    pub spoofing_summary_en: String,
    pub boundary: PolyglotTrailingInfo,
}

fn format_hex_preview(bytes: &[u8], max_len: usize) -> String {
    bytes
        .iter()
        .take(max_len)
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_extension(file_name: &str) -> Option<String> {
    let base = file_name.rsplit(['/', '\\']).next().unwrap_or(file_name);
    let dot = base.rfind('.')?;
    if dot == 0 || dot + 1 >= base.len() {
        return None;
    }
    let ext = base[dot + 1..].trim();
    if ext.is_empty() {
        None
    } else {
        Some(ext.to_ascii_lowercase())
    }
}

/// Checks if a PNG byte buffer contains an `acTL` animation control chunk before `IEND`.
fn png_bytes_have_actl(bytes: &[u8]) -> bool {
    if bytes.len() < 8 || bytes[..8] != PNG_SIGNATURE {
        return false;
    }
    let mut off = 8usize;
    while off + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        let ctype = &bytes[off + 4..off + 8];
        if ctype == b"acTL" {
            return true;
        }
        if ctype == b"IEND" || ctype == b"IDAT" {
            // Per APNG spec, acTL must appear before the first IDAT.
            return false;
        }
        let Some(next) = off.checked_add(12).and_then(|v| v.checked_add(len)) else {
            break;
        };
        if next > bytes.len() {
            break;
        }
        off = next;
    }
    false
}

/// Detects ISOBMFF (`ftyp`) subtype: AVIF, HEIC/HEIF, JXL, or MP4/MOV.
fn detect_isobmff_format(bytes: &[u8]) -> Option<DetectedFileFormat> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    let box_size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let end = if box_size >= 12 {
        box_size.min(bytes.len()).min(256)
    } else {
        bytes.len().min(64)
    };
    let major = &bytes[8..12];

    let mut brands: Vec<&[u8]> = vec![major];
    let mut off = 16usize;
    while off + 4 <= end {
        brands.push(&bytes[off..off + 4]);
        off += 4;
    }

    if brands.iter().any(|b| *b == b"avif" || *b == b"avis") {
        return Some(DetectedFileFormat::Avif);
    }
    if brands.iter().any(|b| *b == b"jxl ") {
        return Some(DetectedFileFormat::Jxl);
    }
    if brands.iter().any(|b| {
        matches!(
            *b,
            b"heic"
                | b"heix"
                | b"hevc"
                | b"hevx"
                | b"heim"
                | b"heis"
                | b"hevm"
                | b"hevs"
                | b"mif1"
                | b"msf1"
        )
    }) {
        return Some(DetectedFileFormat::Heic);
    }
    Some(DetectedFileFormat::Mp4Mov)
}

/// Detects SVG text documents (handling optional UTF-8 BOM, leading whitespace, and `<?xml` prolog).
fn is_svg_magic(bytes: &[u8]) -> bool {
    let mut slice = bytes;
    if slice.starts_with(&[0xEF, 0xBB, 0xBF]) {
        slice = &slice[3..];
    }
    let prefix_len = slice.len().min(4096);
    let prefix = &slice[..prefix_len];
    let Ok(text) = std::str::from_utf8(prefix) else {
        // Might have truncated a multi-byte UTF-8 sequence at 4096; try lossy only if mostly ASCII
        let ascii_prefix: String = prefix
            .iter()
            .take(512)
            .copied()
            .filter(|b| b.is_ascii())
            .map(|b| b as char)
            .collect();
        let trimmed = ascii_prefix.trim_start().to_ascii_lowercase();
        return trimmed.starts_with("<svg")
            || ((trimmed.starts_with("<?xml") || trimmed.starts_with("<!doctype svg"))
                && trimmed.contains("<svg"));
    };
    let trimmed = text.trim_start();
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("<svg")
        || ((lower.starts_with("<?xml") || lower.starts_with("<!doctype svg"))
            && lower.contains("<svg"))
}

/// Detects the primary file format strictly from leading magic bytes.
pub fn detect_format_magic(bytes: &[u8]) -> DetectedFileFormat {
    if bytes.is_empty() {
        return DetectedFileFormat::Unknown;
    }
    // PNG / APNG
    if bytes.len() >= 8 && bytes[..8] == PNG_SIGNATURE {
        return if png_bytes_have_actl(bytes) {
            DetectedFileFormat::Apng
        } else {
            DetectedFileFormat::Png
        };
    }
    // JPEG
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return DetectedFileFormat::Jpeg;
    }
    // WebP
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return DetectedFileFormat::Webp;
    }
    // GIF87a / GIF89a
    if bytes.len() >= 6 && &bytes[0..6] == b"GIF87a" {
        return DetectedFileFormat::Gif87a;
    }
    if bytes.len() >= 6 && &bytes[0..6] == b"GIF89a" {
        return DetectedFileFormat::Gif89a;
    }
    // JPEG XL ISOBMFF container signature
    if bytes.len() >= 12
        && bytes[..12] == [0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A]
    {
        return DetectedFileFormat::Jxl;
    }
    // ISOBMFF (AVIF / HEIC / JXL / MP4 / MOV)
    if let Some(iso) = detect_isobmff_format(bytes) {
        return iso;
    }
    // TIFF (LE / BE, standard 42 & BigTIFF 43)
    if bytes.len() >= 4 && (bytes[..4] == [b'I', b'I', 0x2A, 0x00] || bytes[..4] == [b'I', b'I', 0x2B, 0x00]) {
        return DetectedFileFormat::TiffLe;
    }
    if bytes.len() >= 4 && (bytes[..4] == [b'M', b'M', 0x00, 0x2A] || bytes[..4] == [b'M', b'M', 0x00, 0x2B]) {
        return DetectedFileFormat::TiffBe;
    }
    // PSD / PSB
    if bytes.len() >= 6
        && &bytes[0..4] == b"8BPS"
        && (bytes[4..6] == [0x00, 0x01] || bytes[4..6] == [0x00, 0x02])
    {
        return DetectedFileFormat::Psd;
    }
    // PDF
    if bytes.starts_with(b"%PDF-")
        || (bytes.starts_with(&[0xEF, 0xBB, 0xBF]) && bytes[3..].starts_with(b"%PDF-"))
    {
        return DetectedFileFormat::Pdf;
    }
    // ZIP
    if bytes.len() >= 4
        && (&bytes[..4] == b"PK\x03\x04"
            || &bytes[..4] == b"PK\x05\x06"
            || &bytes[..4] == b"PK\x07\x08")
    {
        return DetectedFileFormat::Zip;
    }
    // RAR (v4 & v5)
    if bytes.len() >= 6 && bytes[..6] == [b'R', b'a', b'r', b'!', 0x1A, 0x07] {
        return DetectedFileFormat::Rar;
    }
    // 7-Zip
    if bytes.len() >= 6 && bytes[..6] == [0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C] {
        return DetectedFileFormat::SevenZip;
    }
    // GZIP
    if bytes.len() >= 3 && bytes[0] == 0x1F && bytes[1] == 0x8B && bytes[2] == 0x08 {
        return DetectedFileFormat::Gzip;
    }
    // ICO / CUR
    if bytes.len() >= 6 && bytes[0] == 0x00 && bytes[1] == 0x00 && bytes[3] == 0x00 {
        let count = u16::from_le_bytes([bytes[4], bytes[5]]);
        if count > 0 {
            if bytes[2] == 0x01 {
                return DetectedFileFormat::Ico;
            }
            if bytes[2] == 0x02 {
                return DetectedFileFormat::Cur;
            }
        }
    }
    // BMP
    if bytes.len() >= 14 && &bytes[0..2] == b"BM" {
        let file_size = u32::from_le_bytes([bytes[2], bytes[3], bytes[4], bytes[5]]);
        if file_size >= 14 {
            return DetectedFileFormat::Bmp;
        }
    }
    // JPEG XL naked codestream (`FF 0A`)
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0x0A {
        return DetectedFileFormat::Jxl;
    }
    // SVG
    if is_svg_magic(bytes) {
        return DetectedFileFormat::Svg;
    }
    DetectedFileFormat::Unknown
}

/// Locates the exact byte offset immediately after the PNG `IEND` chunk.
fn find_png_container_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 8 || bytes[..8] != PNG_SIGNATURE {
        return None;
    }
    let mut off = 8usize;
    while off + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
            as usize;
        let ctype = &bytes[off + 4..off + 8];
        let end = off.checked_add(12)?.checked_add(len)?;
        if end > bytes.len() {
            return None;
        }
        if ctype == b"IEND" {
            return Some(end);
        }
        off = end;
    }
    None
}

/// Marker-aware JPEG container boundary scanner that skips APPn payloads (such as EXIF IFD1
/// thumbnails containing their own `FF D9`) and entropy-coded SOS byte-stuffing (`FF 00`)
/// to locate the true top-level `FF D9` EOI marker.
fn find_jpeg_container_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    while pos < bytes.len() {
        // Align to next 0xFF marker prefix
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return None;
        }
        let marker = bytes[pos];
        pos += 1;

        match marker {
            0xD9 => return Some(pos),                      // EOI
            0x00 | 0x01 | 0xD0..=0xD7 | 0xD8 => continue, // standalone / stuffing
            0xDA => {
                // Start of Scan (SOS): skip SOS header, then scan entropy-coded data
                if pos + 2 > bytes.len() {
                    return None;
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > bytes.len() {
                    return None;
                }
                pos += seg_len;
                // Entropy-coded scan loop: skip FF 00 stuffing and FF D0..D7 restart markers
                while pos < bytes.len() {
                    if bytes[pos] == 0xFF {
                        let mut next = pos + 1;
                        while next < bytes.len() && bytes[next] == 0xFF {
                            next += 1;
                        }
                        if next >= bytes.len() {
                            return None;
                        }
                        let m = bytes[next];
                        if m == 0x00 || (0xD0..=0xD7).contains(&m) {
                            pos = next + 1;
                            continue;
                        }
                        // Real marker encountered; rewind `pos` to the 0xFF so outer loop handles it
                        pos = next - 1;
                        break;
                    }
                    pos += 1;
                }
            }
            _ => {
                // Length-prefixed marker segment (APP0..APP15, DQT, DHT, SOFn, DRI, COM, etc.)
                if pos + 2 > bytes.len() {
                    return None;
                }
                let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
                if seg_len < 2 || pos + seg_len > bytes.len() {
                    return None;
                }
                pos += seg_len;
            }
        }
    }
    None
}

/// Locates the declared RIFF container end offset (`8 + riff_size`) for a WebP file.
fn find_webp_container_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return None;
    }
    let declared_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    declared_size.checked_add(8)
}

/// Block-aware GIF container scanner that walks color tables, image descriptors, extensions,
/// and sub-blocks to find the true `0x3B` GIF trailer.
fn find_gif_container_end(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return None;
    }
    let packed = bytes[10];
    let mut pos = 13usize;
    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        pos = pos.checked_add(gct_entries * 3)?;
        if pos > bytes.len() {
            return None;
        }
    }

    while pos < bytes.len() {
        match bytes[pos] {
            0x3B => return Some(pos + 1), // Trailer
            0x2C => {
                // Image Descriptor: 1 intro + 9 bytes
                if pos + 10 > bytes.len() {
                    return None;
                }
                let img_packed = bytes[pos + 9];
                pos += 10;
                if (img_packed & 0x80) != 0 {
                    let lct_entries = 1usize << ((img_packed & 0x07) + 1);
                    pos = pos.checked_add(lct_entries * 3)?;
                    if pos > bytes.len() {
                        return None;
                    }
                }
                // LZW Minimum Code Size
                if pos >= bytes.len() {
                    return None;
                }
                pos += 1;
                // Sub-blocks
                loop {
                    if pos >= bytes.len() {
                        return None;
                    }
                    let sub_len = bytes[pos] as usize;
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.checked_add(sub_len)?;
                    if pos > bytes.len() {
                        return None;
                    }
                }
            }
            0x21 => {
                // Extension Introducer + Label
                if pos + 2 > bytes.len() {
                    return None;
                }
                pos += 2;
                loop {
                    if pos >= bytes.len() {
                        return None;
                    }
                    let sub_len = bytes[pos] as usize;
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.checked_add(sub_len)?;
                    if pos > bytes.len() {
                        return None;
                    }
                }
            }
            0x00 => {
                // Stray zero padding between blocks
                pos += 1;
            }
            _ => return None,
        }
    }
    None
}

/// Scans trailing bytes for a known secondary file signature (offset 0 exact check,
/// plus strong multi-byte signature scan within the first 4096 bytes).
fn detect_trailing_magic(trailing: &[u8]) -> Option<(DetectedFileFormat, usize)> {
    if trailing.is_empty() {
        return None;
    }
    let at_zero = detect_format_magic(trailing);
    if at_zero != DetectedFileFormat::Unknown {
        return Some((at_zero, 0));
    }
    // Scan within first 4096 bytes for strong multi-byte signatures (no 2-byte ambiguous ones)
    let limit = trailing.len().min(4096);
    for off in 1..limit {
        let sub = &trailing[off..];
        if sub.len() >= 8 && sub[..8] == PNG_SIGNATURE {
            let fmt = if png_bytes_have_actl(sub) {
                DetectedFileFormat::Apng
            } else {
                DetectedFileFormat::Png
            };
            return Some((fmt, off));
        }
        if sub.len() >= 4 && &sub[..4] == b"PK\x03\x04" {
            return Some((DetectedFileFormat::Zip, off));
        }
        if sub.len() >= 6 && sub[..6] == [b'R', b'a', b'r', b'!', 0x1A, 0x07] {
            return Some((DetectedFileFormat::Rar, off));
        }
        if sub.len() >= 6 && sub[..6] == [0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C] {
            return Some((DetectedFileFormat::SevenZip, off));
        }
        if sub.len() >= 5 && &sub[..5] == b"%PDF-" {
            return Some((DetectedFileFormat::Pdf, off));
        }
        if sub.len() >= 4 && sub[..3] == [0xFF, 0xD8, 0xFF] && (0xE0..=0xFE).contains(&sub[3]) {
            return Some((DetectedFileFormat::Jpeg, off));
        }
        if sub.len() >= 12 && &sub[0..4] == b"RIFF" && &sub[8..12] == b"WEBP" {
            return Some((DetectedFileFormat::Webp, off));
        }
        if sub.len() >= 6 && &sub[..6] == b"GIF89a" {
            return Some((DetectedFileFormat::Gif89a, off));
        }
        if sub.len() >= 6 && &sub[..6] == b"GIF87a" {
            return Some((DetectedFileFormat::Gif87a, off));
        }
        if sub.len() >= 3 && sub[..3] == [0x1F, 0x8B, 0x08] {
            return Some((DetectedFileFormat::Gzip, off));
        }
    }
    None
}

/// Inspects file magic bytes, validates filename extension spoofing, and checks container
/// boundaries for appended trailing data or polyglot secondary files.
pub fn inspect_file_magic(raw_bytes: &[u8], file_name: Option<&str>) -> MagicInspectionReport {
    let detected_format = detect_format_magic(raw_bytes);
    let declared_extension = file_name.and_then(extract_extension);

    let (extension_matches_magic, spoofing_detected, spoofing_summary_zh, spoofing_summary_en) =
        match (&declared_extension, detected_format) {
            (None, fmt) => (
                true,
                false,
                format!("未提供文件扩展名，实际二进制魔数为 {}。", fmt.label()),
                format!(
                    "No filename extension provided; actual binary magic is {}.",
                    fmt.label()
                ),
            ),
            (Some(ext), DetectedFileFormat::Unknown) => (
                false,
                false,
                format!(
                    "扩展名为 .{}，但文件头部未匹配已知图像或常见容器魔数。",
                    ext
                ),
                format!(
                    "Extension is .{}, but header bytes did not match a known image or container magic signature.",
                    ext
                ),
            ),
            (Some(ext), fmt) => {
                let matches = fmt.canonical_extensions().contains(&ext.as_str());
                if matches {
                    (
                        true,
                        false,
                        format!("扩展名 .{} 与真实文件魔数 {} 一致。", ext, fmt.label()),
                        format!(
                            "Declared extension .{} matches actual binary magic {}.",
                            ext,
                            fmt.label()
                        ),
                    )
                } else {
                    (
                        false,
                        true,
                        format!(
                            "检测到扩展名伪造或错配：声明为 .{}，但实际魔数为 {}。",
                            ext,
                            fmt.label()
                        ),
                        format!(
                            "Extension mismatch or spoofing detected: declared .{} but actual magic is {}.",
                            ext,
                            fmt.label()
                        ),
                    )
                }
            }
        };

    // Container boundary & polyglot inspection
    let container_end_offset = match detected_format {
        DetectedFileFormat::Png | DetectedFileFormat::Apng => find_png_container_end(raw_bytes),
        DetectedFileFormat::Jpeg => find_jpeg_container_end(raw_bytes),
        DetectedFileFormat::Webp => find_webp_container_end(raw_bytes),
        DetectedFileFormat::Gif87a | DetectedFileFormat::Gif89a => {
            find_gif_container_end(raw_bytes)
        }
        _ => None,
    };

    let actual_file_size = raw_bytes.len();
    let (container_truncated, trailing_byte_count, trailing_slice) = match container_end_offset {
        Some(end) if end > actual_file_size => (true, 0usize, &[][..]),
        Some(end) => (false, actual_file_size - end, &raw_bytes[end..]),
        None => (false, 0usize, &[][..]),
    };

    let trailing_magic = detect_trailing_magic(trailing_slice);
    let (trailing_magic_format, trailing_magic_offset, polyglot_detected) = match trailing_magic {
        Some((fmt, off)) => (Some(fmt), Some(off), true),
        None => (None, None, false),
    };

    let (boundary_note_zh, boundary_note_en) = if container_truncated {
        let declared = container_end_offset.unwrap_or(0);
        (
            format!(
                "容器长度被截断：头部声明结束位置为 {} 字节，实际文件仅 {} 字节。",
                declared, actual_file_size
            ),
            format!(
                "Container appears truncated: declared end is {} bytes, actual file size is {} bytes.",
                declared, actual_file_size
            ),
        )
    } else if polyglot_detected {
        let tfmt = trailing_magic_format
            .map(DetectedFileFormat::label)
            .unwrap_or("Unknown");
        (
            format!(
                "检测到多态/附加文件风险：主容器结束后多出 {} 字节，且尾部包含 {} 文件头特征。",
                trailing_byte_count, tfmt
            ),
            format!(
                "Polyglot or appended file detected: {} trailing bytes after container end carrying {} signature.",
                trailing_byte_count, tfmt
            ),
        )
    } else if trailing_byte_count > 0 {
        let all_zero = trailing_slice.iter().all(|&b| b == 0);
        if all_zero {
            (
                format!(
                    "主容器结束后存在 {} 字节全零填充尾部数据。",
                    trailing_byte_count
                ),
                format!(
                    "{} trailing zero-padding bytes detected after container end.",
                    trailing_byte_count
                ),
            )
        } else {
            (
                format!(
                    "主容器结束后存在 {} 字节未声明的非零尾部附加数据。",
                    trailing_byte_count
                ),
                format!(
                    "{} undeclared non-zero trailing bytes detected after container end.",
                    trailing_byte_count
                ),
            )
        }
    } else if container_end_offset.is_some() {
        (
            "主容器结束边界完整，未发现尾部附加数据。".to_string(),
            "Container boundary is clean with no trailing bytes.".to_string(),
        )
    } else {
        (
            "当前格式未执行显式尾部边界校验或缺少结束标记。".to_string(),
            "Explicit end-of-container boundary check not applicable or end marker missing."
                .to_string(),
        )
    };

    MagicInspectionReport {
        detected_format,
        format_label: detected_format.label().to_string(),
        mime_type: detected_format.mime_type().to_string(),
        magic_hex_preview: format_hex_preview(raw_bytes, 16),
        declared_extension,
        extension_matches_magic,
        spoofing_detected,
        spoofing_summary_zh,
        spoofing_summary_en,
        boundary: PolyglotTrailingInfo {
            container_end_offset,
            actual_file_size,
            trailing_byte_count,
            container_truncated,
            trailing_magic_format,
            trailing_magic_offset,
            polyglot_detected,
            boundary_note_zh,
            boundary_note_en,
        },
    }
}

// ============================================================================
// 2. Deep EXIF / GPS / IFD1 Embedded Thumbnail / MakerNote Parser
// ============================================================================

/// Decoded GPS coordinates, altitude, and UTC timestamp from EXIF `GPSInfoIFD`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct GpsCoordinates {
    pub lat_ref: Option<String>,
    pub lat_deg: Option<f64>,
    pub lon_ref: Option<String>,
    pub lon_deg: Option<f64>,
    pub altitude_m: Option<f64>,
    pub gps_timestamp_utc: Option<String>,
}

/// Full structured EXIF/TIFF forensic extraction including IFD0, ExifIFD, GPSInfoIFD,
/// IFD1 embedded thumbnail, MakerNote vendor fingerprinting, and flat tag table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepExifInfo {
    pub byte_order: String,
    pub make: Option<String>,
    pub model: Option<String>,
    pub software: Option<String>,
    pub artist: Option<String>,
    pub copyright: Option<String>,
    pub image_description: Option<String>,
    pub user_comment: Option<String>,
    pub date_time: Option<String>,
    pub date_time_original: Option<String>,
    pub create_date: Option<String>,
    pub sub_sec_time_original: Option<String>,
    pub offset_time_original: Option<String>,
    pub lens_make: Option<String>,
    pub lens_model: Option<String>,
    pub body_serial_number: Option<String>,
    pub exif_image_width: Option<u32>,
    pub exif_image_height: Option<u32>,
    pub orientation: Option<u16>,
    pub color_space: Option<String>,
    pub exposure_time: Option<String>,
    pub f_number: Option<String>,
    pub iso: Option<u32>,
    pub focal_length: Option<String>,
    pub has_maker_note: bool,
    pub maker_note_len: usize,
    pub maker_note_vendor: Option<String>,
    pub gps: Option<GpsCoordinates>,
    pub has_ifd1_thumbnail: bool,
    pub embedded_thumbnail_jpeg: Option<Vec<u8>>,
    pub all_tags: Vec<(u16, String, String)>,
}

#[derive(Debug, Clone, Default)]
struct RawTiffExtras {
    xmp_bytes: Option<Vec<u8>>,
    photoshop_8bim_bytes: Option<Vec<u8>>,
    iptc_naa_bytes: Option<Vec<u8>>,
}

fn read_u16_end(buf: &[u8], off: usize, le: bool) -> Option<u16> {
    let s = buf.get(off..off + 2)?;
    Some(if le {
        u16::from_le_bytes([s[0], s[1]])
    } else {
        u16::from_be_bytes([s[0], s[1]])
    })
}

fn read_u32_end(buf: &[u8], off: usize, le: bool) -> Option<u32> {
    let s = buf.get(off..off + 4)?;
    Some(if le {
        u32::from_le_bytes([s[0], s[1], s[2], s[3]])
    } else {
        u32::from_be_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn read_i32_end(buf: &[u8], off: usize, le: bool) -> Option<i32> {
    read_u32_end(buf, off, le).map(|v| v as i32)
}

fn tiff_type_size(field_type: u16) -> Option<usize> {
    match field_type {
        1 | 2 | 6 | 7 => Some(1),
        3 | 8 => Some(2),
        4 | 9 | 11 => Some(4),
        5 | 10 | 12 => Some(8),
        _ => None,
    }
}

fn tiff_entry_value_slice(
    tiff: &[u8],
    entry_off: usize,
    field_type: u16,
    val_count: u32,
    le: bool,
    max_bytes: usize,
) -> Option<&[u8]> {
    let unit = tiff_type_size(field_type)?;
    let total = (val_count as usize).checked_mul(unit)?;
    let clamped = total.min(max_bytes);
    let val_field_off = entry_off + 8;
    if total <= 4 {
        tiff.get(val_field_off..val_field_off + clamped)
    } else {
        let data_off = read_u32_end(tiff, val_field_off, le)? as usize;
        let end = data_off.checked_add(clamped)?;
        tiff.get(data_off..end)
    }
}

fn decode_tiff_ascii(slice: &[u8]) -> String {
    let trimmed = slice.split(|&b| b == 0).next().unwrap_or(slice);
    String::from_utf8_lossy(trimmed).trim().to_owned()
}

fn read_rational_pair(slice: &[u8], idx: usize, le: bool) -> Option<(u32, u32)> {
    let off = idx.checked_mul(8)?;
    let num = read_u32_end(slice, off, le)?;
    let den = read_u32_end(slice, off + 4, le)?;
    Some((num, den))
}

fn read_srational_pair(slice: &[u8], idx: usize, le: bool) -> Option<(i32, i32)> {
    let off = idx.checked_mul(8)?;
    let num = read_i32_end(slice, off, le)?;
    let den = read_i32_end(slice, off + 4, le)?;
    Some((num, den))
}

fn read_u32_scalar(
    tiff: &[u8],
    entry_off: usize,
    field_type: u16,
    val_count: u32,
    le: bool,
) -> Option<u32> {
    if val_count == 0 {
        return None;
    }
    let val_off = entry_off + 8;
    match field_type {
        1 => tiff.get(val_off).map(|&b| u32::from(b)),
        3 => read_u16_end(tiff, val_off, le).map(u32::from),
        4 => read_u32_end(tiff, val_off, le),
        _ => None,
    }
}

fn decode_user_comment(raw: &[u8], tiff_le: bool) -> Option<String> {
    if raw.is_empty() {
        return None;
    }
    let decoded = if raw.starts_with(b"ASCII\0\0\0") {
        let body = &raw[8..];
        let trimmed = body.split(|&b| b == 0).next().unwrap_or(body);
        String::from_utf8_lossy(trimmed).trim().to_owned()
    } else if raw.starts_with(b"UNICODE\0") {
        let mut body = &raw[8..];
        let mut use_le = tiff_le;
        if body.len() >= 2 && body[0] == 0xFE && body[1] == 0xFF {
            use_le = false;
            body = &body[2..];
        } else if body.len() >= 2 && body[0] == 0xFF && body[1] == 0xFE {
            use_le = true;
            body = &body[2..];
        }
        let mut units = Vec::with_capacity(body.len() / 2);
        for pair in body.chunks_exact(2) {
            let u = if use_le {
                u16::from_le_bytes([pair[0], pair[1]])
            } else {
                u16::from_be_bytes([pair[0], pair[1]])
            };
            if u == 0 {
                break;
            }
            units.push(u);
        }
        let s: String = char::decode_utf16(units)
            .map(|r| r.unwrap_or('\u{FFFD}'))
            .collect();
        s.trim().to_owned()
    } else if raw.starts_with(b"JIS\0\0\0\0\0") || raw.starts_with(&[0u8; 8]) {
        let body = &raw[8..];
        let trimmed = body.split(|&b| b == 0).next().unwrap_or(body);
        String::from_utf8_lossy(trimmed).trim().to_owned()
    } else {
        let trimmed = raw.split(|&b| b == 0).next().unwrap_or(raw);
        String::from_utf8_lossy(trimmed).trim().to_owned()
    };

    if decoded.is_empty() {
        None
    } else {
        Some(decoded)
    }
}

fn detect_maker_note_vendor(note: Option<&[u8]>, make: Option<&str>) -> Option<String> {
    if let Some(bytes) = note {
        if bytes.starts_with(b"Apple iOS") || bytes.starts_with(b"Apple") {
            return Some("Apple iOS".to_string());
        }
        if bytes.starts_with(b"Nikon") {
            return Some("Nikon".to_string());
        }
        if bytes.starts_with(b"SONY") {
            return Some("Sony".to_string());
        }
        if bytes.starts_with(b"FUJIFILM") {
            return Some("Fujifilm".to_string());
        }
        if bytes.starts_with(b"OLYMP") {
            return Some("Olympus".to_string());
        }
        if bytes.starts_with(b"Panasonic") {
            return Some("Panasonic".to_string());
        }
        if bytes.starts_with(b"SAMSUNG") || bytes.starts_with(b"STMN") {
            return Some("Samsung".to_string());
        }
        if bytes.starts_with(b"HUAWEI") || bytes.starts_with(b"Huawei") {
            return Some("Huawei".to_string());
        }
        if bytes.starts_with(b"Xiaomi") || bytes.starts_with(b"XIAOMI") {
            return Some("Xiaomi".to_string());
        }
        if bytes.starts_with(b"DJI") {
            return Some("DJI".to_string());
        }
        if bytes.starts_with(b"Canon") {
            return Some("Canon".to_string());
        }
    }
    if let Some(m) = make {
        let lower = m.to_ascii_lowercase();
        let vendor = if lower.contains("apple") {
            Some("Apple iOS")
        } else if lower.contains("canon") {
            Some("Canon")
        } else if lower.contains("nikon") {
            Some("Nikon")
        } else if lower.contains("sony") {
            Some("Sony")
        } else if lower.contains("fuji") {
            Some("Fujifilm")
        } else if lower.contains("huawei") || lower.contains("honor") {
            Some("Huawei")
        } else if lower.contains("xiaomi") || lower.contains("redmi") {
            Some("Xiaomi")
        } else if lower.contains("samsung") {
            Some("Samsung")
        } else if lower.contains("dji") {
            Some("DJI")
        } else if lower.contains("panasonic") {
            Some("Panasonic")
        } else if lower.contains("olympus") || lower.contains("om digital") {
            Some("Olympus")
        } else if lower.contains("leica") {
            Some("Leica")
        } else if lower.contains("google") {
            Some("Google")
        } else if lower.contains("oppo") || lower.contains("oneplus") {
            Some("OPPO / OnePlus")
        } else if lower.contains("vivo") {
            Some("vivo")
        } else {
            None
        };
        if let Some(v) = vendor {
            return Some(v.to_string());
        }
    }
    None
}

fn exif_tag_label(tag_id: u16, is_gps: bool) -> String {
    if is_gps {
        return match tag_id {
            0x0000 => "GPSVersionID",
            0x0001 => "GPSLatitudeRef",
            0x0002 => "GPSLatitude",
            0x0003 => "GPSLongitudeRef",
            0x0004 => "GPSLongitude",
            0x0005 => "GPSAltitudeRef",
            0x0006 => "GPSAltitude",
            0x0007 => "GPSTimeStamp",
            0x001D => "GPSDateStamp",
            _ => return format!("GPSTag 0x{tag_id:04X}"),
        }
        .to_string();
    }
    match tag_id {
        0x0100 => "ImageWidth",
        0x0101 => "ImageLength",
        0x010E => "ImageDescription",
        0x010F => "Make",
        0x0110 => "Model",
        0x0112 => "Orientation",
        0x011A => "XResolution",
        0x011B => "YResolution",
        0x0131 => "Software",
        0x0132 => "DateTime",
        0x013B => "Artist",
        0x0201 => "JPEGInterchangeFormat",
        0x0202 => "JPEGInterchangeFormatLength",
        0x02BC => "XMLPacket (XMP)",
        0x8298 => "Copyright",
        0x829A => "ExposureTime",
        0x829D => "FNumber",
        0x83BB => "IPTC-NAA",
        0x8649 => "PhotoshopImageResources",
        0x8769 => "ExifIFDPointer",
        0x8825 => "GPSInfoIFDPointer",
        0x8827 => "ISOSpeedRatings",
        0x9000 => "ExifVersion",
        0x9003 => "DateTimeOriginal",
        0x9004 => "CreateDate",
        0x9010 => "OffsetTime",
        0x9011 => "OffsetTimeOriginal",
        0x9012 => "OffsetTimeDigitized",
        0x920A => "FocalLength",
        0x927C => "MakerNote",
        0x9286 => "UserComment",
        0x9290 => "SubSecTime",
        0x9291 => "SubSecTimeOriginal",
        0xA001 => "ColorSpace",
        0xA002 => "ExifImageWidth",
        0xA003 => "ExifImageHeight",
        0xA431 => "BodySerialNumber",
        0xA433 => "LensMake",
        0xA434 => "LensModel",
        _ => return format!("Tag 0x{tag_id:04X}"),
    }
    .to_string()
}

fn format_exposure_time(num: u32, den: u32) -> String {
    if den == 0 {
        return format!("{num}/0 s");
    }
    if num == 0 {
        return "0 s".to_string();
    }
    if num < den {
        if den.is_multiple_of(num) {
            format!("1/{} s", den / num)
        } else {
            let inv = (den as f64 / num as f64).round();
            format!("1/{inv:.0} s")
        }
    } else {
        let secs = num as f64 / den as f64;
        if (secs - secs.round()).abs() < 0.005 {
            format!("{:.0} s", secs.round())
        } else {
            format!("{secs:.2} s")
        }
    }
}

fn format_f_number(num: u32, den: u32) -> String {
    if den == 0 {
        return format!("f/{num}/0");
    }
    let val = num as f64 / den as f64;
    if (val - val.round()).abs() < 0.01 {
        format!("f/{:.0}", val.round())
    } else {
        format!("f/{val:.1}")
    }
}

fn format_focal_length(num: u32, den: u32) -> String {
    if den == 0 {
        return format!("{num}/0 mm");
    }
    let val = num as f64 / den as f64;
    if (val - val.round()).abs() < 0.05 {
        format!("{:.0} mm", val.round())
    } else {
        format!("{val:.1} mm")
    }
}

fn format_generic_tiff_value(
    tiff: &[u8],
    entry_off: usize,
    field_type: u16,
    val_count: u32,
    le: bool,
) -> Option<String> {
    let slice = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 512)?;
    match field_type {
        2 => {
            let s = decode_tiff_ascii(slice);
            (!s.is_empty()).then_some(s)
        }
        1 => {
            let vals: Vec<String> = slice.iter().take(8).map(|b| b.to_string()).collect();
            Some(vals.join(", "))
        }
        3 => {
            let count = (val_count as usize).min(8).min(slice.len() / 2);
            let mut vals = Vec::with_capacity(count);
            for i in 0..count {
                if let Some(v) = read_u16_end(slice, i * 2, le) {
                    vals.push(v.to_string());
                }
            }
            (!vals.is_empty()).then(|| vals.join(", "))
        }
        4 => {
            let count = (val_count as usize).min(8).min(slice.len() / 4);
            let mut vals = Vec::with_capacity(count);
            for i in 0..count {
                if let Some(v) = read_u32_end(slice, i * 4, le) {
                    vals.push(v.to_string());
                }
            }
            (!vals.is_empty()).then(|| vals.join(", "))
        }
        5 => {
            let count = (val_count as usize).min(4).min(slice.len() / 8);
            let mut vals = Vec::with_capacity(count);
            for i in 0..count {
                if let Some((n, d)) = read_rational_pair(slice, i, le) {
                    if d == 0 {
                        vals.push(format!("{n}/0"));
                    } else if n % d == 0 {
                        vals.push(format!("{}", n / d));
                    } else {
                        vals.push(format!("{n}/{d}"));
                    }
                }
            }
            (!vals.is_empty()).then(|| vals.join(", "))
        }
        10 => {
            let count = (val_count as usize).min(4).min(slice.len() / 8);
            let mut vals = Vec::with_capacity(count);
            for i in 0..count {
                if let Some((n, d)) = read_srational_pair(slice, i, le) {
                    if d == 0 {
                        vals.push(format!("{n}/0"));
                    } else {
                        vals.push(format!("{n}/{d}"));
                    }
                }
            }
            (!vals.is_empty()).then(|| vals.join(", "))
        }
        7 => {
            if slice.iter().all(|&b| (0x20..=0x7E).contains(&b)) && !slice.is_empty() {
                Some(String::from_utf8_lossy(slice).into_owned())
            } else {
                Some(format!("<{} bytes>", val_count))
            }
        }
        _ => None,
    }
}

fn parse_gps_ifd(
    tiff: &[u8],
    ifd_offset: usize,
    le: bool,
    all_tags: &mut Vec<(u16, String, String)>,
) -> Option<GpsCoordinates> {
    if ifd_offset + 2 > tiff.len() {
        return None;
    }
    let count = (read_u16_end(tiff, ifd_offset, le)? as usize).min(128);
    let mut gps = GpsCoordinates::default();
    let mut lat_abs: Option<f64> = None;
    let mut lon_abs: Option<f64> = None;
    let mut alt_ref: u8 = 0;
    let mut alt_abs: Option<f64> = None;
    let mut date_str: Option<String> = None;
    let mut time_str: Option<String> = None;
    let mut any_gps = false;

    for i in 0..count {
        let entry_off = ifd_offset + 2 + i * 12;
        if entry_off + 12 > tiff.len() {
            break;
        }
        let Some(tag_id) = read_u16_end(tiff, entry_off, le) else {
            break;
        };
        let Some(field_type) = read_u16_end(tiff, entry_off + 2, le) else {
            break;
        };
        let Some(val_count) = read_u32_end(tiff, entry_off + 4, le) else {
            break;
        };

        if let Some(val_s) = format_generic_tiff_value(tiff, entry_off, field_type, val_count, le) {
            all_tags.push((tag_id, exif_tag_label(tag_id, true), val_s));
        }

        match tag_id {
            0x0001 if field_type == 2 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 16) {
                    let ref_s = decode_tiff_ascii(s).to_ascii_uppercase();
                    if !ref_s.is_empty() {
                        gps.lat_ref = Some(ref_s);
                        any_gps = true;
                    }
                }
            }
            0x0002 if field_type == 5 && val_count >= 3 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 24) {
                    if let (Some((d_n, d_d)), Some((m_n, m_d)), Some((s_n, s_d))) = (
                        read_rational_pair(s, 0, le),
                        read_rational_pair(s, 1, le),
                        read_rational_pair(s, 2, le),
                    ) {
                        if d_d != 0 && m_d != 0 && s_d != 0 {
                            let deg = d_n as f64 / d_d as f64
                                + (m_n as f64 / m_d as f64) / 60.0
                                + (s_n as f64 / s_d as f64) / 3600.0;
                            lat_abs = Some(deg);
                            any_gps = true;
                        }
                    }
                }
            }
            0x0003 if field_type == 2 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 16) {
                    let ref_s = decode_tiff_ascii(s).to_ascii_uppercase();
                    if !ref_s.is_empty() {
                        gps.lon_ref = Some(ref_s);
                        any_gps = true;
                    }
                }
            }
            0x0004 if field_type == 5 && val_count >= 3 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 24) {
                    if let (Some((d_n, d_d)), Some((m_n, m_d)), Some((s_n, s_d))) = (
                        read_rational_pair(s, 0, le),
                        read_rational_pair(s, 1, le),
                        read_rational_pair(s, 2, le),
                    ) {
                        if d_d != 0 && m_d != 0 && s_d != 0 {
                            let deg = d_n as f64 / d_d as f64
                                + (m_n as f64 / m_d as f64) / 60.0
                                + (s_n as f64 / s_d as f64) / 3600.0;
                            lon_abs = Some(deg);
                            any_gps = true;
                        }
                    }
                }
            }
            0x0005 => {
                if let Some(v) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                    alt_ref = v as u8;
                }
            }
            0x0006 if field_type == 5 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 8) {
                    if let Some((n, d)) = read_rational_pair(s, 0, le) {
                        if d != 0 {
                            alt_abs = Some(n as f64 / d as f64);
                            any_gps = true;
                        }
                    }
                }
            }
            0x0007 if field_type == 5 && val_count >= 3 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 24) {
                    if let (Some((h_n, h_d)), Some((m_n, m_d)), Some((s_n, s_d))) = (
                        read_rational_pair(s, 0, le),
                        read_rational_pair(s, 1, le),
                        read_rational_pair(s, 2, le),
                    ) {
                        if h_d != 0 && m_d != 0 && s_d != 0 {
                            let hh = (h_n as f64 / h_d as f64).round() as u32;
                            let mm = (m_n as f64 / m_d as f64).round() as u32;
                            let ss = s_n as f64 / s_d as f64;
                            time_str = Some(if (ss - ss.round()).abs() < 0.01 {
                                format!("{hh:02}:{mm:02}:{:02}", ss.round() as u32)
                            } else {
                                format!("{hh:02}:{mm:02}:{ss:05.2}")
                            });
                            any_gps = true;
                        }
                    }
                }
            }
            0x001D if field_type == 2 => {
                if let Some(s) = tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 32) {
                    let d = decode_tiff_ascii(s).replace(':', "-");
                    if !d.is_empty() {
                        date_str = Some(d);
                        any_gps = true;
                    }
                }
            }
            _ => {}
        }
    }

    if let Some(lat) = lat_abs {
        let sign = if gps.lat_ref.as_deref() == Some("S") {
            -1.0
        } else {
            1.0
        };
        gps.lat_deg = Some(lat * sign);
    }
    if let Some(lon) = lon_abs {
        let sign = if gps.lon_ref.as_deref() == Some("W") {
            -1.0
        } else {
            1.0
        };
        gps.lon_deg = Some(lon * sign);
    }
    if let Some(alt) = alt_abs {
        gps.altitude_m = Some(if alt_ref == 1 { -alt } else { alt });
    }
    gps.gps_timestamp_utc = match (date_str, time_str) {
        (Some(d), Some(t)) => Some(format!("{d} {t} UTC")),
        (Some(d), None) => Some(format!("{d} UTC")),
        (None, Some(t)) => Some(format!("{t} UTC")),
        (None, None) => None,
    };

    any_gps.then_some(gps)
}

fn parse_deep_exif_with_extras(raw_bytes: &[u8]) -> Option<(DeepExifInfo, RawTiffExtras)> {
    let tiff = if raw_bytes.starts_with(b"Exif\0\0") {
        &raw_bytes[6..]
    } else {
        raw_bytes
    };
    if tiff.len() < 8 {
        return None;
    }
    let (le, byte_order) = match &tiff[0..2] {
        b"II" => (true, "Little-Endian (II)".to_string()),
        b"MM" => (false, "Big-Endian (MM)".to_string()),
        _ => return None,
    };
    if read_u16_end(tiff, 2, le) != Some(42) {
        return None;
    }
    let ifd0_offset = read_u32_end(tiff, 4, le)? as usize;
    if ifd0_offset + 2 > tiff.len() {
        return None;
    }

    let mut info = DeepExifInfo {
        byte_order,
        make: None,
        model: None,
        software: None,
        artist: None,
        copyright: None,
        image_description: None,
        user_comment: None,
        date_time: None,
        date_time_original: None,
        create_date: None,
        sub_sec_time_original: None,
        offset_time_original: None,
        lens_make: None,
        lens_model: None,
        body_serial_number: None,
        exif_image_width: None,
        exif_image_height: None,
        orientation: None,
        color_space: None,
        exposure_time: None,
        f_number: None,
        iso: None,
        focal_length: None,
        has_maker_note: false,
        maker_note_len: 0,
        maker_note_vendor: None,
        gps: None,
        has_ifd1_thumbnail: false,
        embedded_thumbnail_jpeg: None,
        all_tags: Vec::new(),
    };
    let mut extras = RawTiffExtras::default();
    let mut visited = HashSet::new();
    let mut maker_note_sample: Option<Vec<u8>> = None;

    let mut exif_ifd_offset: Option<usize> = None;
    let mut gps_ifd_offset: Option<usize> = None;
    let mut ifd1_offset: Option<usize> = None;

    // Helper closure to walk IFD0 or ExifIFD
    let mut walk_standard_ifd = |ifd_off: usize,
                                 is_ifd0: bool,
                                 info: &mut DeepExifInfo,
                                 extras: &mut RawTiffExtras,
                                 exif_ptr: &mut Option<usize>,
                                 gps_ptr: &mut Option<usize>,
                                 next_ifd_ptr: &mut Option<usize>,
                                 mn_sample: &mut Option<Vec<u8>>| {
        if !visited.insert(ifd_off) || ifd_off + 2 > tiff.len() {
            return;
        }
        let Some(raw_count) = read_u16_end(tiff, ifd_off, le) else {
            return;
        };
        let count = (raw_count as usize).min(256);

        for i in 0..count {
            let entry_off = ifd_off + 2 + i * 12;
            if entry_off + 12 > tiff.len() {
                break;
            }
            let Some(tag_id) = read_u16_end(tiff, entry_off, le) else {
                break;
            };
            let Some(field_type) = read_u16_end(tiff, entry_off + 2, le) else {
                break;
            };
            let Some(val_count) = read_u32_end(tiff, entry_off + 4, le) else {
                break;
            };

            match tag_id {
                0x8769 => {
                    if let Some(off) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        *exif_ptr = Some(off as usize);
                    }
                    continue;
                }
                0x8825 => {
                    if let Some(off) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        *gps_ptr = Some(off as usize);
                    }
                    continue;
                }
                0x02BC => {
                    // TIFF XMP XMLPacket
                    if let Some(s) = tiff_entry_value_slice(
                        tiff,
                        entry_off,
                        field_type,
                        val_count,
                        le,
                        2 * 1024 * 1024,
                    ) {
                        extras.xmp_bytes = Some(s.to_vec());
                    }
                }
                0x8649 => {
                    // TIFF Photoshop ImageResources (8BIM)
                    if let Some(s) = tiff_entry_value_slice(
                        tiff,
                        entry_off,
                        field_type,
                        val_count,
                        le,
                        2 * 1024 * 1024,
                    ) {
                        extras.photoshop_8bim_bytes = Some(s.to_vec());
                    }
                }
                0x83BB => {
                    // TIFF IPTC-NAA
                    if let Some(s) = tiff_entry_value_slice(
                        tiff,
                        entry_off,
                        field_type,
                        val_count,
                        le,
                        1024 * 1024,
                    ) {
                        extras.iptc_naa_bytes = Some(s.to_vec());
                    }
                }
                _ => {}
            }

            if let Some(val_s) = format_generic_tiff_value(tiff, entry_off, field_type, val_count, le)
            {
                if info.all_tags.len() < 512 {
                    info.all_tags
                        .push((tag_id, exif_tag_label(tag_id, false), val_s));
                }
            }

            match tag_id {
                0x010E if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 2048)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.image_description = Some(v);
                        }
                    }
                }
                0x010F if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 256)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.make = Some(v);
                        }
                    }
                }
                0x0110 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 256)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.model = Some(v);
                        }
                    }
                }
                0x0112 => {
                    if let Some(v) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        info.orientation = Some(v as u16);
                    }
                }
                0x0131 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 512)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.software = Some(v);
                        }
                    }
                }
                0x0132 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 64)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.date_time = Some(v);
                        }
                    }
                }
                0x013B if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 512)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.artist = Some(v);
                        }
                    }
                }
                0x8298 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 512)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.copyright = Some(v);
                        }
                    }
                }
                0x829A if field_type == 5 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 8)
                    {
                        if let Some((n, d)) = read_rational_pair(s, 0, le) {
                            info.exposure_time = Some(format_exposure_time(n, d));
                        }
                    }
                }
                0x829D if field_type == 5 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 8)
                    {
                        if let Some((n, d)) = read_rational_pair(s, 0, le) {
                            info.f_number = Some(format_f_number(n, d));
                        }
                    }
                }
                0x8827 => {
                    if let Some(v) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        info.iso = Some(v);
                    }
                }
                0x9003 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 64)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.date_time_original = Some(v);
                        }
                    }
                }
                0x9004 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 64)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.create_date = Some(v);
                        }
                    }
                }
                0x9011 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 32)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.offset_time_original = Some(v);
                        }
                    }
                }
                0x920A if field_type == 5 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 8)
                    {
                        if let Some((n, d)) = read_rational_pair(s, 0, le) {
                            info.focal_length = Some(format_focal_length(n, d));
                        }
                    }
                }
                0x927C => {
                    info.has_maker_note = true;
                    info.maker_note_len = val_count as usize;
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 64)
                    {
                        *mn_sample = Some(s.to_vec());
                    }
                }
                0x9286 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 4096)
                    {
                        if let Some(comment) = decode_user_comment(s, le) {
                            info.user_comment = Some(comment);
                        }
                    }
                }
                0x9291 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 32)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.sub_sec_time_original = Some(v);
                        }
                    }
                }
                0xA001 => {
                    if let Some(v) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        info.color_space = Some(match v {
                            1 => "sRGB".to_string(),
                            2 => "Adobe RGB".to_string(),
                            0xFFFF => "Uncalibrated".to_string(),
                            other => format!("ColorSpace({other})"),
                        });
                    }
                }
                0xA002 => {
                    if let Some(v) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        info.exif_image_width = Some(v);
                    }
                }
                0xA003 => {
                    if let Some(v) = read_u32_scalar(tiff, entry_off, field_type, val_count, le) {
                        info.exif_image_height = Some(v);
                    }
                }
                0xA431 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 128)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.body_serial_number = Some(v);
                        }
                    }
                }
                0xA433 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 256)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.lens_make = Some(v);
                        }
                    }
                }
                0xA434 if field_type == 2 => {
                    if let Some(s) =
                        tiff_entry_value_slice(tiff, entry_off, field_type, val_count, le, 256)
                    {
                        let v = decode_tiff_ascii(s);
                        if !v.is_empty() {
                            info.lens_model = Some(v);
                        }
                    }
                }
                _ => {}
            }
        }

        // Next-IFD offset right after IFD0's entry table points to IFD1 (embedded thumbnail)
        if is_ifd0 {
            let next_off_pos = ifd_off + 2 + (raw_count as usize).saturating_mul(12);
            if let Some(next_off) = read_u32_end(tiff, next_off_pos, le) {
                if next_off != 0 && (next_off as usize) < tiff.len() {
                    *next_ifd_ptr = Some(next_off as usize);
                }
            }
        }
    };

    // Walk IFD0
    walk_standard_ifd(
        ifd0_offset,
        true,
        &mut info,
        &mut extras,
        &mut exif_ifd_offset,
        &mut gps_ifd_offset,
        &mut ifd1_offset,
        &mut maker_note_sample,
    );

    // Walk ExifIFD (0x8769)
    if let Some(exif_off) = exif_ifd_offset {
        let mut dummy_exif = None;
        let mut dummy_gps = None;
        let mut dummy_next = None;
        walk_standard_ifd(
            exif_off,
            false,
            &mut info,
            &mut extras,
            &mut dummy_exif,
            &mut dummy_gps,
            &mut dummy_next,
            &mut maker_note_sample,
        );
    }

    // Walk GPSInfoIFD (0x8825)
    if let Some(gps_off) = gps_ifd_offset {
        if visited.insert(gps_off) {
            info.gps = parse_gps_ifd(tiff, gps_off, le, &mut info.all_tags);
        }
    }

    // Walk IFD1 for embedded JPEG thumbnail (0x0201 offset + 0x0202 length)
    if let Some(ifd1_off) = ifd1_offset {
        if visited.insert(ifd1_off) && ifd1_off + 2 <= tiff.len() {
            if let Some(raw_count) = read_u16_end(tiff, ifd1_off, le) {
                let count = (raw_count as usize).min(128);
                let mut thumb_offset: Option<usize> = None;
                let mut thumb_len: Option<usize> = None;
                for i in 0..count {
                    let entry_off = ifd1_off + 2 + i * 12;
                    if entry_off + 12 > tiff.len() {
                        break;
                    }
                    let Some(tag_id) = read_u16_end(tiff, entry_off, le) else {
                        break;
                    };
                    let Some(field_type) = read_u16_end(tiff, entry_off + 2, le) else {
                        break;
                    };
                    let Some(val_count) = read_u32_end(tiff, entry_off + 4, le) else {
                        break;
                    };
                    match tag_id {
                        0x0201 => {
                            if let Some(v) =
                                read_u32_scalar(tiff, entry_off, field_type, val_count, le)
                            {
                                thumb_offset = Some(v as usize);
                            }
                        }
                        0x0202 => {
                            if let Some(v) =
                                read_u32_scalar(tiff, entry_off, field_type, val_count, le)
                            {
                                thumb_len = Some(v as usize);
                            }
                        }
                        _ => {}
                    }
                }
                if let (Some(t_off), Some(t_len)) = (thumb_offset, thumb_len) {
                    const MAX_THUMB_BYTES: usize = 4 * 1024 * 1024;
                    if (4..=MAX_THUMB_BYTES).contains(&t_len) {
                        if let Some(t_end) = t_off.checked_add(t_len) {
                            if let Some(thumb_slice) = tiff.get(t_off..t_end) {
                                if thumb_slice.starts_with(&[0xFF, 0xD8]) {
                                    info.has_ifd1_thumbnail = true;
                                    info.embedded_thumbnail_jpeg = Some(thumb_slice.to_vec());
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if info.has_maker_note || info.make.is_some() {
        info.maker_note_vendor =
            detect_maker_note_vendor(maker_note_sample.as_deref(), info.make.as_deref());
    }

    Some((info, extras))
}

/// Parses raw TIFF or EXIF bytes (with or without leading `Exif\0\0`) across IFD0, ExifIFD,
/// GPSInfoIFD, and IFD1 embedded thumbnail.
pub fn parse_deep_exif(raw_bytes: &[u8]) -> Option<DeepExifInfo> {
    parse_deep_exif_with_extras(raw_bytes).map(|(info, _)| info)
}

// ============================================================================
// 3. Structured XMP Parser (Pure-Rust XML Tag & Attribute Extractor)
// ============================================================================

/// Single editing event parsed from `<xmpMM:History><rdf:Seq><rdf:li ...>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct XmpHistoryEntry {
    pub action: Option<String>,
    pub when: Option<String>,
    pub software_agent: Option<String>,
    pub changed: Option<String>,
    pub parameters: Option<String>,
    pub instance_id: Option<String>,
}

/// Structured XMP provenance, editing history, Camera Raw, and IPTC/AIGC metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct StructuredXmpInfo {
    pub raw_len: usize,
    pub creator_tool: Option<String>,
    pub create_date: Option<String>,
    pub modify_date: Option<String>,
    pub metadata_date: Option<String>,
    pub document_id: Option<String>,
    pub instance_id: Option<String>,
    pub original_document_id: Option<String>,
    pub derived_from_document_id: Option<String>,
    pub derived_from_instance_id: Option<String>,
    pub photoshop_history: Option<String>,
    pub has_camera_raw_edits: bool,
    pub crs_version: Option<String>,
    pub dc_creator: Vec<String>,
    pub dc_title: Option<String>,
    pub dc_description: Option<String>,
    pub dc_rights: Option<String>,
    pub dc_subjects: Vec<String>,
    pub iptc_digital_source_type: Option<String>,
    pub history: Vec<XmpHistoryEntry>,
    pub aigc_raw_fields: Vec<(String, String)>,
}

fn unescape_xml(input: &str) -> String {
    if !input.contains('&') {
        return input.trim().to_owned();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        rest = &rest[amp + 1..];
        if let Some(semi) = rest.find(';') {
            let entity = &rest[..semi];
            match entity {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                    if let Some(c) = u32::from_str_radix(&entity[2..], 16)
                        .ok()
                        .and_then(char::from_u32)
                    {
                        out.push(c);
                    }
                }
                _ if entity.starts_with('#') => {
                    if let Some(c) = entity[1..].parse::<u32>().ok().and_then(char::from_u32) {
                        out.push(c);
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(entity);
                    out.push(';');
                }
            }
            rest = &rest[semi + 1..];
        } else {
            out.push('&');
            break;
        }
    }
    out.push_str(rest);
    out.trim().to_owned()
}

/// Extracts all occurrences of XML attribute `attr_name="..."` or `attr_name='...'` with strict
/// leading-whitespace boundary checking so `DocumentID` never matches `OriginalDocumentID`.
fn find_xml_attr_values(xml: &str, attr_name: &str) -> Vec<String> {
    let mut results = Vec::new();
    let bytes = xml.as_bytes();
    let name_bytes = attr_name.as_bytes();
    let mut search_from = 0usize;

    while let Some(rel) = xml[search_from..].find(attr_name) {
        let start = search_from + rel;
        let after = start + name_bytes.len();
        search_from = after;

        // Require attribute boundary before `attr_name`
        if start > 0 {
            let prev = bytes[start - 1];
            if !prev.is_ascii_whitespace() {
                continue;
            }
        }
        // Skip optional spaces before '='
        let mut p = after;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p >= bytes.len() || bytes[p] != b'=' {
            continue;
        }
        p += 1;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p >= bytes.len() {
            break;
        }
        let quote = bytes[p];
        if quote != b'"' && quote != b'\'' {
            continue;
        }
        p += 1;
        let val_start = p;
        while p < bytes.len() && bytes[p] != quote {
            p += 1;
        }
        if p <= bytes.len() {
            let val = unescape_xml(&xml[val_start..p]);
            if !val.is_empty() {
                results.push(val);
            }
            search_from = (p + 1).min(bytes.len());
        }
    }
    results
}

/// Finds all `<tag_name ...>INNER</tag_name>` blocks (supporting nested tags of the same name).
fn find_xml_elements(xml: &str, tag_name: &str) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let open_pat = format!("<{tag_name}");
    let close_pat = format!("</{tag_name}");
    let bytes = xml.as_bytes();
    let mut pos = 0usize;

    while let Some(rel) = xml[pos..].find(&open_pat) {
        let start = pos + rel;
        let after_name = start + open_pat.len();
        if after_name >= bytes.len() {
            break;
        }
        // Verify tag name boundary: next char must be whitespace, '>', or '/'
        let next_b = bytes[after_name];
        if !next_b.is_ascii_whitespace() && next_b != b'>' && next_b != b'/' {
            pos = after_name;
            continue;
        }
        // Find end of opening tag '>' respecting quoted attributes
        let Some(gt_end) = find_tag_close_gt(xml, after_name) else {
            break;
        };
        let header = xml[start..=gt_end].to_string();
        // Check if self-closing `<tag ... />`
        let is_self_closing = gt_end > start && bytes[gt_end - 1] == b'/';
        if is_self_closing {
            out.push((header, String::new()));
            pos = gt_end + 1;
            continue;
        }
        // Find matching closing `</tag_name>` tracking nesting depth
        let mut depth = 1usize;
        let mut scan = gt_end + 1;
        let mut found_close = None;
        while scan < xml.len() {
            let next_open = xml[scan..].find(&open_pat).map(|i| scan + i);
            let next_close = xml[scan..].find(&close_pat).map(|i| scan + i);
            match (next_open, next_close) {
                (_, None) => break,
                (Some(o), Some(c)) if o < c => {
                    let an = o + open_pat.len();
                    if an < bytes.len()
                        && (bytes[an].is_ascii_whitespace() || bytes[an] == b'>' || bytes[an] == b'/')
                    {
                        if let Some(ogt) = find_tag_close_gt(xml, an) {
                            if bytes[ogt - 1] != b'/' {
                                depth += 1;
                            }
                            scan = ogt + 1;
                            continue;
                        }
                    }
                    scan = an;
                }
                (_, Some(c)) => {
                    let ac = c + close_pat.len();
                    if let Some(cgt) = find_tag_close_gt(xml, ac) {
                        depth -= 1;
                        if depth == 0 {
                            found_close = Some((c, cgt));
                            break;
                        }
                        scan = cgt + 1;
                    } else {
                        break;
                    }
                }
            }
        }
        if let Some((close_start, close_gt)) = found_close {
            let inner = xml[gt_end + 1..close_start].to_string();
            out.push((header, inner));
            pos = close_gt + 1;
        } else {
            pos = gt_end + 1;
        }
    }
    out
}

fn find_tag_close_gt(xml: &str, from: usize) -> Option<usize> {
    let bytes = xml.as_bytes();
    let mut i = from;
    let mut in_quote: Option<u8> = None;
    while i < bytes.len() {
        let b = bytes[i];
        match in_quote {
            Some(q) if b == q => in_quote = None,
            Some(_) => {}
            None if b == b'"' || b == b'\'' => in_quote = Some(b),
            None if b == b'>' => return Some(i),
            None => {}
        }
        i += 1;
    }
    None
}

fn strip_xml_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    unescape_xml(&out)
}

fn extract_rdf_li_texts(inner: &str) -> Vec<String> {
    let mut items = Vec::new();
    for (_hdr, body) in find_xml_elements(inner, "rdf:li") {
        let text = strip_xml_tags(&body);
        if !text.is_empty() {
            items.push(text);
        }
    }
    items
}

fn extract_xmp_scalar(xml: &str, prop: &str) -> Option<String> {
    if let Some(v) = find_xml_attr_values(xml, prop).into_iter().next() {
        return Some(v);
    }
    for (_hdr, body) in find_xml_elements(xml, prop) {
        if body.contains("<rdf:li") {
            if let Some(first) = extract_rdf_li_texts(&body).into_iter().next() {
                return Some(first);
            }
        }
        let text = strip_xml_tags(&body);
        if !text.is_empty() {
            return Some(text);
        }
    }
    None
}

fn extract_xmp_list(xml: &str, prop: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (_hdr, body) in find_xml_elements(xml, prop) {
        if body.contains("<rdf:li") {
            out.extend(extract_rdf_li_texts(&body));
        } else {
            let text = strip_xml_tags(&body);
            if !text.is_empty() {
                out.push(text);
            }
        }
    }
    if out.is_empty() {
        out.extend(find_xml_attr_values(xml, prop));
    }
    out
}

fn parse_xmp_history(xml: &str) -> Vec<XmpHistoryEntry> {
    let mut entries = Vec::new();
    for (_hdr, history_body) in find_xml_elements(xml, "xmpMM:History") {
        for (li_hdr, li_body) in find_xml_elements(&history_body, "rdf:li") {
            let combined = format!("{li_hdr}{li_body}");
            let entry = XmpHistoryEntry {
                action: extract_xmp_scalar(&combined, "stEvt:action"),
                when: extract_xmp_scalar(&combined, "stEvt:when"),
                software_agent: extract_xmp_scalar(&combined, "stEvt:softwareAgent"),
                changed: extract_xmp_scalar(&combined, "stEvt:changed"),
                parameters: extract_xmp_scalar(&combined, "stEvt:parameters"),
                instance_id: extract_xmp_scalar(&combined, "stEvt:instanceID"),
            };
            if entry.action.is_some()
                || entry.when.is_some()
                || entry.software_agent.is_some()
                || entry.changed.is_some()
                || entry.parameters.is_some()
            {
                entries.push(entry);
            }
        }
    }
    entries
}

fn has_camera_raw_properties(xml: &str) -> bool {
    if xml.contains("CameraRawSettings") {
        return true;
    }
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find("crs:") {
        let abs = pos + rel;
        // Skip namespace declaration `xmlns:crs=...` (byte-level check avoids UTF-8 boundary panic)
        let is_xmlns = abs >= 6 && &bytes[abs - 6..abs] == b"xmlns:";
        if !is_xmlns {
            return true;
        }
        pos = abs + 4;
    }
    false
}

fn collect_aigc_xmp_fields(xml: &str) -> Vec<(String, String)> {
    let mut fields = Vec::new();
    let candidate_props = [
        "iptcExt:DigitalSourceType",
        "plus:DigitalSourceType",
        "aigc:Label",
        "aigc:ContentProducer",
        "aigc:ProduceID",
        "aigc:ContentPropagator",
        "aigc:PropagateID",
        "aigc:ReservedCode1",
        "xmp:AIGC",
        "c2pa:claim_generator",
        "c2pa:manifest",
        "pdfaExtension:AIGC",
    ];
    for prop in candidate_props {
        if let Some(val) = extract_xmp_scalar(xml, prop) {
            fields.push((prop.to_string(), val));
        }
    }
    // Generic scan for any other `aigc:<Name>="..."` attribute not already listed
    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find("aigc:") {
        let abs = pos + rel;
        let is_xmlns = abs >= 6 && &bytes[abs - 6..abs] == b"xmlns:";
        if !is_xmlns {
            let tail = &xml[abs..];
            let name_len = tail
                .bytes()
                .take_while(|b| b.is_ascii_alphanumeric() || *b == b':' || *b == b'_' || *b == b'-')
                .count();
            let prop_name = &tail[..name_len];
            if !fields.iter().any(|(k, _)| k == prop_name) {
                if let Some(val) = extract_xmp_scalar(xml, prop_name) {
                    fields.push((prop_name.to_string(), val));
                }
            }
            pos = abs + name_len.max(5);
        } else {
            pos = abs + 5;
        }
    }
    fields
}

/// Parses an XMP XML packet string into structured provenance, editing history, Camera Raw,
/// Dublin Core, IPTC DigitalSourceType, and AIGC fields using pure Rust.
pub fn parse_structured_xmp(xmp_xml: &str) -> Option<StructuredXmpInfo> {
    if xmp_xml.trim().is_empty() {
        return None;
    }
    if !xmp_xml.contains('<') {
        return None;
    }

    let mut derived_from_document_id = None;
    let mut derived_from_instance_id = None;
    for (hdr, body) in find_xml_elements(xmp_xml, "xmpMM:DerivedFrom") {
        let combined = format!("{hdr}{body}");
        if derived_from_document_id.is_none() {
            derived_from_document_id = extract_xmp_scalar(&combined, "stRef:documentID");
        }
        if derived_from_instance_id.is_none() {
            derived_from_instance_id = extract_xmp_scalar(&combined, "stRef:instanceID");
        }
    }
    // Fallback if stRef:* appears directly on a description without wrapper
    if derived_from_document_id.is_none() {
        derived_from_document_id = extract_xmp_scalar(xmp_xml, "stRef:documentID");
    }
    if derived_from_instance_id.is_none() {
        derived_from_instance_id = extract_xmp_scalar(xmp_xml, "stRef:instanceID");
    }

    let iptc_digital_source_type = extract_xmp_scalar(xmp_xml, "iptcExt:DigitalSourceType")
        .or_else(|| extract_xmp_scalar(xmp_xml, "plus:DigitalSourceType"));

    let info = StructuredXmpInfo {
        raw_len: xmp_xml.len(),
        creator_tool: extract_xmp_scalar(xmp_xml, "xmp:CreatorTool"),
        create_date: extract_xmp_scalar(xmp_xml, "xmp:CreateDate"),
        modify_date: extract_xmp_scalar(xmp_xml, "xmp:ModifyDate"),
        metadata_date: extract_xmp_scalar(xmp_xml, "xmp:MetadataDate"),
        document_id: extract_xmp_scalar(xmp_xml, "xmpMM:DocumentID"),
        instance_id: extract_xmp_scalar(xmp_xml, "xmpMM:InstanceID"),
        original_document_id: extract_xmp_scalar(xmp_xml, "xmpMM:OriginalDocumentID"),
        derived_from_document_id,
        derived_from_instance_id,
        photoshop_history: extract_xmp_scalar(xmp_xml, "photoshop:History"),
        has_camera_raw_edits: has_camera_raw_properties(xmp_xml),
        crs_version: extract_xmp_scalar(xmp_xml, "crs:Version"),
        dc_creator: extract_xmp_list(xmp_xml, "dc:creator"),
        dc_title: extract_xmp_scalar(xmp_xml, "dc:title"),
        dc_description: extract_xmp_scalar(xmp_xml, "dc:description"),
        dc_rights: extract_xmp_scalar(xmp_xml, "dc:rights"),
        dc_subjects: extract_xmp_list(xmp_xml, "dc:subject"),
        iptc_digital_source_type,
        history: parse_xmp_history(xmp_xml),
        aigc_raw_fields: collect_aigc_xmp_fields(xmp_xml),
    };

    Some(info)
}

// ============================================================================
// 4. IPTC IIM & Photoshop 8BIM Resource Parser
// ============================================================================

/// Single Photoshop `8BIM` image resource block entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhotoshopResourceEntry {
    pub resource_id: u16,
    pub resource_name: String,
    pub kind_label: String,
    pub data_len: usize,
}

/// Structured IPTC IIM Record 2 metadata and Photoshop `8BIM` resource fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct Iptc8bimInfo {
    pub has_photoshop_8bim: bool,
    pub photoshop_resources: Vec<PhotoshopResourceEntry>,
    pub has_photoshop_thumbnail: bool,
    pub photoshop_thumbnail_jpeg: Option<Vec<u8>>,
    pub object_name: Option<String>,
    pub keywords: Vec<String>,
    pub date_created: Option<String>,
    pub time_created: Option<String>,
    pub originating_program: Option<String>,
    pub program_version: Option<String>,
    pub byline: Option<String>,
    pub byline_title: Option<String>,
    pub city: Option<String>,
    pub province_state: Option<String>,
    pub country: Option<String>,
    pub headline: Option<String>,
    pub credit: Option<String>,
    pub source: Option<String>,
    pub copyright_notice: Option<String>,
    pub caption: Option<String>,
    pub raw_datasets: Vec<(u8, String, String)>,
}

fn photoshop_resource_label(id: u16) -> String {
    match id {
        0x03ED => "Resolution Info",
        0x03F0 => "Alpha Channel Names",
        0x0404 => "IPTC-NAA Record",
        0x0406 => "Photoshop JPEG Quality",
        0x0409 => "Photoshop Thumbnail (v4)",
        0x040A => "Copyright Flag",
        0x040B => "URL",
        0x040C => "Photoshop Thumbnail (v5)",
        0x040D => "Global Angle",
        0x040F => "ICC Profile",
        0x0414 => "Document Specific IDs",
        0x041A => "Slices",
        0x0421 => "Version Info",
        0x0422 => "EXIF Data 1",
        0x0424 => "XMP Metadata",
        0x0425 => "Caption Digest (MD5)",
        0x0426 => "Print Scale",
        0x0428 => "Pixel Aspect Ratio",
        0x043A => "Print Information",
        _ => return format!("Resource 0x{id:04X}"),
    }
    .to_string()
}

fn iptc_dataset_label(dataset: u8) -> String {
    match dataset {
        5 => "ObjectName",
        25 => "Keywords",
        55 => "DateCreated",
        60 => "TimeCreated",
        65 => "OriginatingProgram",
        70 => "ProgramVersion",
        80 => "Byline",
        85 => "BylineTitle",
        90 => "City",
        95 => "ProvinceState",
        101 => "Country",
        105 => "Headline",
        110 => "Credit",
        115 => "Source",
        116 => "CopyrightNotice",
        120 => "Caption",
        _ => return format!("Dataset 2:{dataset}"),
    }
    .to_string()
}

fn decode_iptc_text(bytes: &[u8]) -> String {
    if let Ok(s) = std::str::from_utf8(bytes) {
        s.trim_matches('\0').trim().to_owned()
    } else {
        bytes
            .iter()
            .filter(|&&b| b != 0)
            .map(|&b| b as char)
            .collect::<String>()
            .trim()
            .to_owned()
    }
}

fn parse_iptc_iim_records(buf: &[u8], out: &mut Iptc8bimInfo) -> bool {
    let mut pos = 0usize;
    let mut parsed_any = false;
    while pos + 5 <= buf.len() {
        if buf[pos] != 0x1C {
            pos += 1;
            continue;
        }
        let record = buf[pos + 1];
        let dataset = buf[pos + 2];
        let len_word = u16::from_be_bytes([buf[pos + 3], buf[pos + 4]]);
        pos += 5;

        let data_len = if (len_word & 0x8000) == 0 {
            len_word as usize
        } else {
            let ext_bytes = (len_word & 0x7FFF) as usize;
            if ext_bytes == 0 || ext_bytes > 4 || pos + ext_bytes > buf.len() {
                break;
            }
            let mut v = 0usize;
            for &b in &buf[pos..pos + ext_bytes] {
                v = (v << 8) | (b as usize);
            }
            pos += ext_bytes;
            v
        };

        let Some(end) = pos.checked_add(data_len) else {
            break;
        };
        if end > buf.len() {
            break;
        }
        let payload = &buf[pos..end];
        pos = end;

        if record == 2 {
            let val = decode_iptc_text(payload);
            if !val.is_empty() {
                parsed_any = true;
                out.raw_datasets
                    .push((dataset, iptc_dataset_label(dataset), val.clone()));
                match dataset {
                    5 => out.object_name = Some(val),
                    25 => out.keywords.push(val),
                    55 => out.date_created = Some(val),
                    60 => out.time_created = Some(val),
                    65 => out.originating_program = Some(val),
                    70 => out.program_version = Some(val),
                    80 => out.byline = Some(val),
                    85 => out.byline_title = Some(val),
                    90 => out.city = Some(val),
                    95 => out.province_state = Some(val),
                    101 => out.country = Some(val),
                    105 => out.headline = Some(val),
                    110 => out.credit = Some(val),
                    115 => out.source = Some(val),
                    116 => out.copyright_notice = Some(val),
                    120 => out.caption = Some(val),
                    _ => {}
                }
            }
        }
    }
    parsed_any
}

/// Parses Photoshop `APP13` (`Photoshop 3.0\0`), raw `8BIM` image resource blocks,
/// or raw IPTC IIM (`0x1C 0x02 ...`) data into structured `Iptc8bimInfo`.
pub fn parse_iptc_and_8bim(data: &[u8]) -> Option<Iptc8bimInfo> {
    if data.len() < 5 {
        return None;
    }
    let slice = if data.starts_with(b"Photoshop 3.0\0") {
        &data[14..]
    } else {
        data
    };

    let mut info = Iptc8bimInfo::default();
    let mut pos = 0usize;
    let mut found_any = false;

    // Parse Photoshop 8BIM resource blocks if present
    if slice.len() >= 12 && (&slice[0..4] == b"8BIM" || &slice[0..4] == b"8B64") {
        info.has_photoshop_8bim = true;
        while pos + 12 <= slice.len() {
            let sig = &slice[pos..pos + 4];
            if sig != b"8BIM" && sig != b"8B64" {
                break;
            }
            let resource_id = u16::from_be_bytes([slice[pos + 4], slice[pos + 5]]);
            let name_len = slice[pos + 6] as usize;
            let name_start = pos + 7;
            let Some(name_end) = name_start.checked_add(name_len) else {
                break;
            };
            if name_end > slice.len() {
                break;
            }
            let resource_name = String::from_utf8_lossy(&slice[name_start..name_end]).into_owned();
            // Pascal string (1 + name_len) is padded to an even byte boundary
            let name_total = (1 + name_len) + ((1 + name_len) & 1);
            let size_pos = pos + 6 + name_total;
            if size_pos + 4 > slice.len() {
                break;
            }
            let data_len = u32::from_be_bytes([
                slice[size_pos],
                slice[size_pos + 1],
                slice[size_pos + 2],
                slice[size_pos + 3],
            ]) as usize;
            let data_start = size_pos + 4;
            let Some(data_end) = data_start.checked_add(data_len) else {
                break;
            };
            if data_end > slice.len() {
                break;
            }
            let payload = &slice[data_start..data_end];
            found_any = true;

            info.photoshop_resources.push(PhotoshopResourceEntry {
                resource_id,
                resource_name,
                kind_label: photoshop_resource_label(resource_id),
                data_len,
            });

            match resource_id {
                0x0404 => {
                    parse_iptc_iim_records(payload, &mut info);
                }
                0x040C | 0x0409 => {
                    // Photoshop thumbnail resource: 28-byte header + JPEG data
                    if payload.len() > 30 {
                        let thumb = &payload[28..];
                        if thumb.starts_with(&[0xFF, 0xD8]) {
                            info.has_photoshop_thumbnail = true;
                            info.photoshop_thumbnail_jpeg = Some(thumb.to_vec());
                        }
                    }
                }
                _ => {}
            }

            // Resource payload padded to even length
            pos = data_end + (data_len & 1);
        }
    } else if slice.starts_with(&[0x1C]) {
        // Direct raw IPTC IIM buffer
        found_any = parse_iptc_iim_records(slice, &mut info);
    }

    found_any.then_some(info)
}

/// Decodes an ImageMagick/Photoshop PNG `Raw profile type <kind>` hex-encoded text payload.
fn decode_imagemagick_hex_profile(text: &str) -> Option<Vec<u8>> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let _profile_kind = lines.next()?;
    let expected_len: usize = lines.next()?.parse().ok()?;
    if expected_len == 0 || expected_len > 8 * 1024 * 1024 {
        return None;
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut hi_nibble: Option<u8> = None;
    for line in lines {
        for b in line.bytes() {
            let nibble = match b {
                b'0'..=b'9' => b - b'0',
                b'a'..=b'f' => b - b'a' + 10,
                b'A'..=b'F' => b - b'A' + 10,
                b' ' | b'\t' | b'\r' | b'\n' => continue,
                _ => return None,
            };
            if let Some(hi) = hi_nibble.take() {
                out.push((hi << 4) | nibble);
                if out.len() >= expected_len {
                    return Some(out);
                }
            } else {
                hi_nibble = Some(nibble);
            }
        }
    }
    (!out.is_empty()).then_some(out)
}

// ============================================================================
// 5. Codec & Encoding Fingerprint Analyzer (JPEG & PNG)
// ============================================================================

/// De-zigzagged 8x8 JPEG quantization table (row-major natural spatial frequency order).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct JpegQuantTable {
    pub table_id: u8,
    pub precision_bits: u8,
    pub values_natural: Vec<u16>,
}

/// Detailed JPEG codec, DQT quality estimation, sampling, and encoder fingerprint report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct JpegCodecFingerprint {
    pub encoding_mode: String,
    pub is_progressive: bool,
    pub precision_bits: u8,
    pub width: u16,
    pub height: u16,
    pub components: u8,
    pub chroma_subsampling: String,
    pub jfif_version: Option<String>,
    pub jfif_dpi: Option<(u16, u16, String)>,
    pub adobe_color_transform: Option<String>,
    pub restart_interval: Option<u16>,
    pub quant_tables: Vec<JpegQuantTable>,
    pub estimated_ijg_quality: Option<u8>,
    pub ijg_table_match_error: Option<f32>,
    pub matched_encoder_profiles: Vec<String>,
    pub confidence_note_zh: String,
    pub confidence_note_en: String,
}

/// Detailed PNG structural, zlib, IDAT chunking, color profile, filter, and encoder fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PngCodecFingerprint {
    pub width: u32,
    pub height: u32,
    pub bit_depth: u8,
    pub color_type: String,
    pub interlaced: bool,
    pub chunk_sequence: Vec<String>,
    pub idat_chunk_count: usize,
    pub idat_chunk_sizes: Vec<usize>,
    pub idat_size_pattern: String,
    pub zlib_cmf_flg: Option<[u8; 2]>,
    pub zlib_window_bits: Option<u8>,
    pub zlib_flevel: Option<u8>,
    pub zlib_flevel_label: Option<String>,
    pub has_srgb: bool,
    pub has_iccp: bool,
    pub icc_profile_name: Option<String>,
    pub has_gama: bool,
    pub has_chrm: bool,
    pub has_phys: bool,
    pub phys_dpi: Option<(u32, u32)>,
    pub has_time: bool,
    pub has_exif: bool,
    pub has_cgbi: bool,
    pub has_idot: bool,
    pub dominant_filter: Option<String>,
    pub filter_counts: [usize; 6],
    pub inferred_encoders: Vec<String>,
    pub confidence_note_zh: String,
    pub confidence_note_en: String,
}

/// Unified codec & encoding fingerprint report across image formats.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CodecFingerprintReport {
    pub format: DetectedFileFormat,
    pub jpeg: Option<JpegCodecFingerprint>,
    pub png: Option<PngCodecFingerprint>,
    pub summary_zh: String,
    pub summary_en: String,
}

/// ITU-T T.81 JPEG zigzag scan order -> 8x8 natural row-major index.
const JPEG_ZIGZAG_TO_NATURAL: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

/// Standard Annex K / IJG luminance base quantization table (natural 8x8 order).
const IJG_LUMA_BASE: [u16; 64] = [
    16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57, 69, 56,
    14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55, 64, 81, 104, 113,
    92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100, 103, 99,
];

/// Standard Annex K / IJG chrominance base quantization table (natural 8x8 order).
const IJG_CHROMA_BASE: [u16; 64] = [
    17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99, 99, 99,
    47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
    99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
];

/// Representative Photoshop Standard Quality 10 luminance table (natural order).
const PHOTOSHOP_Q10_LUMA: [u16; 64] = [
    2, 2, 2, 3, 4, 6, 8, 9, 2, 2, 2, 3, 4, 8, 9, 8, 2, 2, 3, 4, 6, 8, 10, 8, 2, 3, 3, 4, 8, 13, 12,
    9, 3, 3, 5, 8, 10, 16, 15, 11, 4, 5, 8, 9, 12, 15, 17, 14, 7, 9, 11, 13, 15, 18, 18, 15, 11,
    14, 14, 14, 16, 15, 15, 15,
];

/// Representative Photoshop Standard Quality 8 luminance table (natural order).
const PHOTOSHOP_Q8_LUMA: [u16; 64] = [
    6, 4, 4, 6, 9, 11, 12, 16, 4, 5, 5, 6, 8, 10, 12, 12, 4, 5, 5, 6, 10, 12, 14, 19, 6, 6, 6, 11,
    12, 15, 19, 28, 9, 8, 10, 12, 16, 20, 27, 31, 11, 10, 12, 15, 20, 27, 31, 31, 12, 12, 14, 19,
    27, 31, 31, 31, 16, 12, 19, 28, 31, 31, 31, 31,
];

fn ijg_scaled_table(base: &[u16; 64], quality: u8) -> [u16; 64] {
    let q = u32::from(quality.clamp(1, 100));
    let scale = if q < 50 { 5000 / q } else { 200 - 2 * q };
    let mut out = [0u16; 64];
    for i in 0..64 {
        let v = ((u32::from(base[i]) * scale) + 50) / 100;
        out[i] = v.clamp(1, 255) as u16;
    }
    out
}

fn table_mae(a: &[u16], b: &[u16; 64]) -> f32 {
    if a.len() != 64 {
        return f32::MAX;
    }
    let sum: f32 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (f32::from(x) - f32::from(y)).abs())
        .sum();
    sum / 64.0
}

fn estimate_ijg_quality(luma_natural: &[u16]) -> (u8, f32) {
    let mut best_q = 75u8;
    let mut best_err = f32::MAX;
    for q in 1u8..=100 {
        let candidate = ijg_scaled_table(&IJG_LUMA_BASE, q);
        let err = table_mae(luma_natural, &candidate);
        if err < best_err {
            best_err = err;
            best_q = q;
        }
    }
    (best_q, best_err)
}

fn analyze_jpeg_codec(raw_bytes: &[u8]) -> Option<JpegCodecFingerprint> {
    if raw_bytes.len() < 4 || raw_bytes[0] != 0xFF || raw_bytes[1] != 0xD8 {
        return None;
    }

    let mut encoding_mode = "Unknown JPEG".to_string();
    let mut is_progressive = false;
    let mut precision_bits = 8u8;
    let mut width = 0u16;
    let mut height = 0u16;
    let mut components = 0u8;
    let mut chroma_subsampling = "Unknown".to_string();
    let mut jfif_version = None;
    let mut jfif_dpi = None;
    let mut adobe_color_transform = None;
    let mut restart_interval = None;
    let mut quant_tables: Vec<JpegQuantTable> = Vec::new();
    let mut has_exif = false;
    let mut has_8bim = false;
    let mut exif_is_apple = false;

    let mut pos = 2usize;
    while pos < raw_bytes.len() {
        if raw_bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < raw_bytes.len() && raw_bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= raw_bytes.len() {
            break;
        }
        let marker = raw_bytes[pos];
        pos += 1;

        if marker == 0xD9 {
            break;
        }
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD7 | 0xD8) {
            continue;
        }
        if pos + 2 > raw_bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([raw_bytes[pos], raw_bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > raw_bytes.len() {
            break;
        }
        let payload = &raw_bytes[pos + 2..pos + seg_len];

        match marker {
            0xDB => {
                // DQT (may contain multiple tables back-to-back)
                let mut qpos = 0usize;
                while qpos < payload.len() {
                    let info = payload[qpos];
                    qpos += 1;
                    let pq = info >> 4;
                    let tq = info & 0x0F;
                    let elem_size = if pq == 0 { 1usize } else { 2usize };
                    if qpos + 64 * elem_size > payload.len() {
                        break;
                    }
                    let mut natural = vec![0u16; 64];
                    for z in 0..64 {
                        let val = if pq == 0 {
                            u16::from(payload[qpos + z])
                        } else {
                            u16::from_be_bytes([payload[qpos + z * 2], payload[qpos + z * 2 + 1]])
                        };
                        natural[JPEG_ZIGZAG_TO_NATURAL[z]] = val;
                    }
                    qpos += 64 * elem_size;
                    quant_tables.push(JpegQuantTable {
                        table_id: tq,
                        precision_bits: if pq == 0 { 8 } else { 16 },
                        values_natural: natural,
                    });
                }
            }
            0xC0..=0xC3 => {
                encoding_mode = match marker {
                    0xC0 => "Baseline DCT (SOF0)",
                    0xC1 => "Extended Sequential DCT (SOF1)",
                    0xC2 => "Progressive DCT (SOF2)",
                    0xC3 => "Lossless (SOF3)",
                    _ => "JPEG SOF",
                }
                .to_string();
                is_progressive = marker == 0xC2;
                if payload.len() >= 6 {
                    precision_bits = payload[0];
                    height = u16::from_be_bytes([payload[1], payload[2]]);
                    width = u16::from_be_bytes([payload[3], payload[4]]);
                    components = payload[5];
                    if components == 1 {
                        chroma_subsampling = "Grayscale".to_string();
                    } else if components == 4 {
                        chroma_subsampling = "CMYK/YCCK".to_string();
                    } else if components == 3 && payload.len() >= 15 {
                        let s1 = payload[7];
                        let s2 = payload[10];
                        let s3 = payload[13];
                        let (h1, v1) = (s1 >> 4, s1 & 0x0F);
                        let (h2, v2) = (s2 >> 4, s2 & 0x0F);
                        let (h3, v3) = (s3 >> 4, s3 & 0x0F);
                        chroma_subsampling = match (h1, v1, h2, v2, h3, v3) {
                            (1, 1, 1, 1, 1, 1) => "4:4:4".to_string(),
                            (2, 1, 1, 1, 1, 1) => "4:2:2".to_string(),
                            (2, 2, 1, 1, 1, 1) => "4:2:0".to_string(),
                            (1, 2, 1, 1, 1, 1) => "4:4:0".to_string(),
                            (4, 1, 1, 1, 1, 1) => "4:1:1".to_string(),
                            _ => format!("{h1}x{v1}:{h2}x{v2}:{h3}x{v3}"),
                        };
                    }
                }
            }
            0xE0 => {
                // APP0 JFIF
                if payload.len() >= 12 && payload.starts_with(b"JFIF\0") {
                    jfif_version = Some(format!("{}.{:02}", payload[5], payload[6]));
                    let units = payload[7];
                    let x_den = u16::from_be_bytes([payload[8], payload[9]]);
                    let y_den = u16::from_be_bytes([payload[10], payload[11]]);
                    let unit_label = match units {
                        1 => "DPI",
                        2 => "DPC",
                        _ => "Aspect",
                    }
                    .to_string();
                    jfif_dpi = Some((x_den, y_den, unit_label));
                }
            }
            0xE1 => {
                if payload.starts_with(b"Exif\0\0") {
                    has_exif = true;
                    if payload.windows(5).any(|w| w == b"Apple") {
                        exif_is_apple = true;
                    }
                }
            }
            0xED => {
                if payload.starts_with(b"Photoshop 3.0\0") {
                    has_8bim = true;
                }
            }
            0xEE => {
                // APP14 Adobe
                if payload.len() >= 12 && payload.starts_with(b"Adobe") {
                    adobe_color_transform = Some(match payload[11] {
                        0 => "Unknown / RGB or CMYK (0)".to_string(),
                        1 => "YCbCr (1)".to_string(),
                        2 => "YCCK (2)".to_string(),
                        other => format!("Other ({other})"),
                    });
                }
            }
            0xDD => {
                if payload.len() >= 2 {
                    restart_interval = Some(u16::from_be_bytes([payload[0], payload[1]]));
                }
            }
            0xDA => {
                // Stop header scan once SOS is reached (all DQT/SOF/APPn appear before SOS in baseline;
                // progressive can have multiple SOS, so skip entropy scan to check any later DQT)
                pos += seg_len;
                while pos < raw_bytes.len() {
                    if raw_bytes[pos] == 0xFF {
                        let mut next = pos + 1;
                        while next < raw_bytes.len() && raw_bytes[next] == 0xFF {
                            next += 1;
                        }
                        if next >= raw_bytes.len() {
                            break;
                        }
                        let m = raw_bytes[next];
                        if m == 0x00 || (0xD0..=0xD7).contains(&m) {
                            pos = next + 1;
                            continue;
                        }
                        pos = next - 1;
                        break;
                    }
                    pos += 1;
                }
                continue;
            }
            _ => {}
        }

        pos += seg_len;
    }

    let luma_table = quant_tables
        .iter()
        .find(|t| t.table_id == 0)
        .or_else(|| quant_tables.first());
    let chroma_table = quant_tables.iter().find(|t| t.table_id == 1);

    let (estimated_ijg_quality, ijg_table_match_error) = match luma_table {
        Some(t) => {
            let (q, err) = estimate_ijg_quality(&t.values_natural);
            (Some(q), Some((err * 100.0).round() / 100.0))
        }
        None => (None, None),
    };

    let mut matched_encoder_profiles = Vec::new();
    if let Some(luma) = luma_table {
        let q = estimated_ijg_quality.unwrap_or(0);
        let err = ijg_table_match_error.unwrap_or(f32::MAX);
        let all_ones = luma.values_natural.iter().all(|&v| v == 1);

        let ps_q10_err = table_mae(&luma.values_natural, &PHOTOSHOP_Q10_LUMA);
        let ps_q8_err = table_mae(&luma.values_natural, &PHOTOSHOP_Q8_LUMA);
        let chroma_ijg_exact = chroma_table
            .map(|c| table_mae(&c.values_natural, &ijg_scaled_table(&IJG_CHROMA_BASE, q)) < 0.5)
            .unwrap_or(false);

        if adobe_color_transform.is_some()
            || has_8bim
            || ps_q10_err < 0.8
            || ps_q8_err < 0.8
            || (all_ones && adobe_color_transform.is_some())
        {
            if all_ones {
                matched_encoder_profiles.push("Adobe Photoshop (Quality 12 / Max)".to_string());
            } else if ps_q10_err < 0.8 {
                matched_encoder_profiles.push("Adobe Photoshop (Quality 10)".to_string());
            } else if ps_q8_err < 0.8 {
                matched_encoder_profiles.push("Adobe Photoshop (Quality 8)".to_string());
            } else {
                matched_encoder_profiles.push("Adobe Photoshop / Save For Web".to_string());
            }
        }

        if err < 0.05 {
            if is_progressive {
                matched_encoder_profiles.push(format!(
                    "MozJPEG / ImageMagick / Progressive IJG (Q≈{q})"
                ));
            } else {
                matched_encoder_profiles.push(format!("Standard IJG / libjpeg (Exact Q={q})"));
            }
            if !has_exif
                && chroma_subsampling == "4:2:0"
                && matches!(q, 70 | 72 | 75 | 78 | 80 | 82 | 85)
            {
                matched_encoder_profiles.push(format!(
                    "Social Media / Web Re-encoding Compatible (IJG Q={q}, 4:2:0, stripped EXIF)"
                ));
            }
            if jfif_version.is_some()
                && adobe_color_transform.is_none()
                && !is_progressive
                && chroma_subsampling == "4:2:0"
                && matches!(q, 80 | 85 | 90 | 92 | 95)
            {
                matched_encoder_profiles.push("Android / Skia / libjpeg-turbo Compatible".to_string());
            }
        } else if err < 1.5 && chroma_ijg_exact {
            matched_encoder_profiles.push(format!("Near-IJG Encoder Family (Q≈{q})"));
        } else if exif_is_apple || (jfif_version.is_none() && has_exif && err >= 0.5) {
            matched_encoder_profiles.push("Apple iOS / CoreGraphics / Camera Custom DQT".to_string());
        } else if matched_encoder_profiles.is_empty() {
            matched_encoder_profiles.push(format!(
                "Custom / Non-IJG Quantization Table (Approx. IJG Q≈{q})"
            ));
        }
    }

    let (confidence_note_zh, confidence_note_en) = if let Some(q) = estimated_ijg_quality {
        let err = ijg_table_match_error.unwrap_or(0.0);
        if err < 0.05 {
            (
                format!(
                    "亮度量化表与标准 IJG Q={} 完全一致（平均误差 {:.2}），编码器家族推断仅供参考，不能单独作为唯一来源证明。",
                    q, err
                ),
                format!(
                    "Luminance DQT matches standard IJG Q={} exactly (MAE {:.2}); encoder family inference is indicative rather than unique proof.",
                    q, err
                ),
            )
        } else {
            (
                format!(
                    "亮度量化表偏离标准 IJG 模板（近似 Q≈{}，平均误差 {:.2}），通常指向特定相机 ISP、Photoshop 或定制编码器。",
                    q, err
                ),
                format!(
                    "Luminance DQT deviates from standard IJG (approx. Q≈{}, MAE {:.2}), typical of camera ISPs, Photoshop, or custom encoders.",
                    q, err
                ),
            )
        }
    } else {
        (
            "未解析到有效的 DQT 量化表，无法估算 JPEG 压缩质量因子。".to_string(),
            "No valid DQT table parsed; JPEG quality factor could not be estimated.".to_string(),
        )
    };

    Some(JpegCodecFingerprint {
        encoding_mode,
        is_progressive,
        precision_bits,
        width,
        height,
        components,
        chroma_subsampling,
        jfif_version,
        jfif_dpi,
        adobe_color_transform,
        restart_interval,
        quant_tables,
        estimated_ijg_quality,
        ijg_table_match_error,
        matched_encoder_profiles,
        confidence_note_zh,
        confidence_note_en,
    })
}

fn zlib_decompress_capped(input: &[u8], max_bytes: usize) -> Option<Vec<u8>> {
    let decoder = ZlibDecoder::new(input);
    let mut out = Vec::new();
    let mut limited = decoder.take((max_bytes as u64).saturating_add(1));
    limited.read_to_end(&mut out).ok()?;
    if out.len() > max_bytes {
        out.truncate(max_bytes);
    }
    Some(out)
}

fn extract_png_scanline_filter_counts(doc: &PngDocument, ihdr: &IhdrInfo) -> [usize; 6] {
    let mut counts = [0usize; 6];
    if ihdr.width == 0 || ihdr.height == 0 || !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return counts;
    }
    let mut idat_bytes = Vec::new();
    for c in doc.chunks_of_type(ChunkType::IDAT) {
        idat_bytes.extend_from_slice(&c.data);
        if idat_bytes.len() > 32 * 1024 * 1024 {
            break;
        }
    }
    if idat_bytes.is_empty() {
        return counts;
    }

    // Cap inflated size to 32 MiB to keep forensic analysis instantaneous
    const MAX_INFLATE: usize = 32 * 1024 * 1024;
    let Some(raw) = zlib_decompress_capped(&idat_bytes, MAX_INFLATE) else {
        return counts;
    };

    let mut pos = 0usize;
    if ihdr.interlace == 0 {
        let stride = 1usize.saturating_add(ihdr.scanline_byte_len(ihdr.width));
        if stride == 0 {
            return counts;
        }
        for _ in 0..ihdr.height {
            if pos >= raw.len() {
                break;
            }
            let f = raw[pos];
            counts[usize::from(f.min(5))] += 1;
            pos = pos.saturating_add(stride);
        }
    } else if ihdr.interlace == 1 {
        const X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
        const X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
        const Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
        const Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];
        for pass in 0..7 {
            if ihdr.width <= X_START[pass] || ihdr.height <= Y_START[pass] {
                continue;
            }
            let pw = (ihdr.width - X_START[pass]).div_ceil(X_STEP[pass]);
            let ph = (ihdr.height - Y_START[pass]).div_ceil(Y_STEP[pass]);
            let stride = 1usize.saturating_add(ihdr.scanline_byte_len(pw));
            for _ in 0..ph {
                if pos >= raw.len() {
                    break;
                }
                let f = raw[pos];
                counts[usize::from(f.min(5))] += 1;
                pos = pos.saturating_add(stride);
            }
        }
    }
    counts
}

fn summarize_dominant_filter(counts: &[usize; 6]) -> Option<String> {
    let total: usize = counts.iter().sum();
    if total == 0 {
        return None;
    }
    let names = ["None (0)", "Sub (1)", "Up (2)", "Average (3)", "Paeth (4)", "Invalid (>=5)"];
    let (best_idx, &best_cnt) = counts
        .iter()
        .enumerate()
        .max_by_key(|&(_, &c)| c)
        .unwrap_or((0, &0));
    let ratio = best_cnt as f64 / total as f64;
    if ratio >= 0.99 {
        Some(format!("Uniform {}", names[best_idx]))
    } else if ratio >= 0.70 {
        Some(format!(
            "Mostly {} ({:.0}%)",
            names[best_idx],
            ratio * 100.0
        ))
    } else {
        Some(format!(
            "Adaptive / Mixed (top: {} {:.0}%)",
            names[best_idx],
            ratio * 100.0
        ))
    }
}

fn analyze_png_codec(doc: &PngDocument) -> Option<PngCodecFingerprint> {
    let ihdr_chunk = doc.first_chunk(ChunkType::IHDR)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data).ok()?;

    // Build compact chunk sequence (collapsing consecutive IDATs into `IDAT(xN)`)
    let mut chunk_sequence = Vec::new();
    let mut idat_run = 0usize;
    for c in &doc.chunks {
        if c.chunk_type == ChunkType::IDAT {
            idat_run += 1;
        } else {
            if idat_run > 0 {
                chunk_sequence.push(if idat_run == 1 {
                    "IDAT".to_string()
                } else {
                    format!("IDAT(x{idat_run})")
                });
                idat_run = 0;
            }
            if chunk_sequence.len() < 48 {
                chunk_sequence.push(c.chunk_type.display_string());
            }
        }
    }
    if idat_run > 0 {
        chunk_sequence.push(if idat_run == 1 {
            "IDAT".to_string()
        } else {
            format!("IDAT(x{idat_run})")
        });
    }

    let all_idat_sizes: Vec<usize> = doc
        .chunks_of_type(ChunkType::IDAT)
        .map(|c| c.data.len())
        .collect();
    let idat_chunk_count = all_idat_sizes.len();
    let idat_chunk_sizes: Vec<usize> = all_idat_sizes.iter().copied().take(16).collect();

    let idat_size_pattern = if idat_chunk_count == 0 {
        "No IDAT".to_string()
    } else if idat_chunk_count == 1 {
        format!("Single merged IDAT ({} B)", all_idat_sizes[0])
    } else {
        let prefix = &all_idat_sizes[..all_idat_sizes.len() - 1];
        let first = prefix[0];
        let uniform_prefix = prefix.iter().all(|&s| s == first);
        if uniform_prefix {
            match first {
                8192 => "8192 B (8 KiB libpng default)".to_string(),
                16384 => "16384 B (16 KiB)".to_string(),
                32768 => "32768 B (32 KiB)".to_string(),
                65536 => "65536 B (64 KiB Pillow/GDI+ common)".to_string(),
                other => format!("Uniform {other} B chunks"),
            }
        } else {
            "Variable IDAT chunk sizes".to_string()
        }
    };

    // Inspect RFC 1950 zlib header from the first non-empty IDAT chunk
    let first_two: Vec<u8> = doc
        .chunks_of_type(ChunkType::IDAT)
        .flat_map(|c| c.data.iter().copied())
        .take(2)
        .collect();
    let (zlib_cmf_flg, zlib_window_bits, zlib_flevel, zlib_flevel_label) = if first_two.len() == 2 {
        let cmf = first_two[0];
        let flg = first_two[1];
        let valid_check = ((u16::from(cmf) << 8) | u16::from(flg)) % 31 == 0;
        let cm = cmf & 0x0F;
        if valid_check && cm == 8 {
            let wbits = (cmf >> 4) + 8;
            let flevel = (flg >> 6) & 0x03;
            let flabel = match flevel {
                0 => "Fastest (0)",
                1 => "Fast (1)",
                2 => "Default (2)",
                3 => "Maximum / Slow (3)",
                _ => "Unknown",
            }
            .to_string();
            (Some([cmf, flg]), Some(wbits), Some(flevel), Some(flabel))
        } else {
            (Some([cmf, flg]), None, None, None)
        }
    } else {
        (None, None, None, None)
    };

    let has_srgb = doc.first_chunk(ChunkType::SRGB).is_some();
    let has_iccp = doc.first_chunk(ChunkType::ICCP).is_some();
    let icc_profile_name = doc.first_chunk(ChunkType::ICCP).and_then(|c| {
        let nul = c.data.iter().position(|&b| b == 0)?;
        let name = String::from_utf8_lossy(&c.data[..nul]).trim().to_owned();
        if !name.is_empty() {
            return Some(name);
        }
        // Fallback: try decompressing ICC profile payload and reading ASCII description if needed
        if nul + 2 < c.data.len() {
            let inflated = zlib_decompress_capped(&c.data[nul + 2..], 512 * 1024)?;
            if inflated.len() >= 128 && &inflated[36..40] == b"acsp" {
                return Some("Embedded ICC Profile".to_string());
            }
        }
        None
    });

    let has_gama = doc.first_chunk(ChunkType::GAMA).is_some();
    let has_chrm = doc.first_chunk(ChunkType::CHRM).is_some();
    let has_phys = doc.first_chunk(ChunkType::PHYS).is_some();
    let phys_dpi = doc.first_chunk(ChunkType::PHYS).and_then(|c| {
        if c.data.len() == 9 && c.data[8] == 1 {
            let ppu_x = u32::from_be_bytes([c.data[0], c.data[1], c.data[2], c.data[3]]);
            let ppu_y = u32::from_be_bytes([c.data[4], c.data[5], c.data[6], c.data[7]]);
            let dpi_x = (f64::from(ppu_x) * 0.0254).round() as u32;
            let dpi_y = (f64::from(ppu_y) * 0.0254).round() as u32;
            Some((dpi_x, dpi_y))
        } else {
            None
        }
    });
    let has_time = doc.first_chunk(ChunkType::TIME).is_some();
    let has_exif = doc.first_chunk(ChunkType::EXIF).is_some();
    let has_cgbi = doc.first_chunk(ChunkType::CGBI).is_some();
    let has_idot = doc.first_chunk(ChunkType::IDOT).is_some();

    let filter_counts = extract_png_scanline_filter_counts(doc, &ihdr);
    let dominant_filter = summarize_dominant_filter(&filter_counts);

    let text_entries = extract_text_entries(doc);
    let mut inferred_encoders = Vec::new();

    // Direct / structural encoder fingerprint rules
    if has_cgbi {
        inferred_encoders.push("Apple Xcode / iOS CgBI PNG".to_string());
    }
    if has_idot
        || icc_profile_name.as_deref().is_some_and(|n| {
            let l = n.to_ascii_lowercase();
            l.contains("display p3") || l.contains("apple") || l.contains("color lcd")
        })
    {
        inferred_encoders.push("macOS Screenshot / Apple CoreGraphics".to_string());
    }
    if text_entries.iter().any(|e| {
        e.keyword.eq_ignore_ascii_case("XML:com.adobe.xmp")
            && e.text.to_ascii_lowercase().contains("photoshop")
    }) || text_entries
        .iter()
        .any(|e| e.keyword.to_ascii_lowercase().contains("8bim"))
        || icc_profile_name
            .as_deref()
            .is_some_and(|n| n.to_ascii_lowercase().contains("photoshop"))
    {
        inferred_encoders.push("Adobe Photoshop".to_string());
    }
    if text_entries.iter().any(|e| {
        matches!(
            e.keyword.to_ascii_lowercase().as_str(),
            "parameters" | "workflow" | "prompt"
        )
    }) {
        inferred_encoders.push("Stable Diffusion WebUI (A1111) / ComfyUI".to_string());
    }
    if doc.first_chunk(ChunkType::VPAG).is_some()
        || text_entries.iter().any(|e| {
            e.keyword.starts_with("Raw profile type ")
                || e.keyword.starts_with("date:create")
                || e.text.to_ascii_lowercase().contains("imagemagick")
        })
    {
        inferred_encoders.push("ImageMagick".to_string());
    }
    if has_srgb
        && has_gama
        && has_phys
        && phys_dpi == Some((96, 96))
        && !has_iccp
        && !has_chrm
        && zlib_flevel == Some(2)
    {
        inferred_encoders.push("Windows Snipping Tool / GDI+".to_string());
    }
    if idat_chunk_count > 1 && all_idat_sizes[0] == 65536 {
        inferred_encoders.push("Pillow / PIL (64 KiB IDAT)".to_string());
    }
    if idat_chunk_count > 1 && all_idat_sizes[0] == 8192 && zlib_flevel == Some(2) {
        if has_srgb && !has_gama && !has_chrm && !has_phys && !has_time {
            inferred_encoders.push("Chromium / HTML5 Canvas / Skia (8 KiB IDAT)".to_string());
        } else if inferred_encoders.is_empty() {
            inferred_encoders.push("libpng Standard Encoder (8 KiB IDAT)".to_string());
        }
    }
    if idat_chunk_count == 1
        && zlib_flevel == Some(3)
        && text_entries.is_empty()
        && !has_time
        && !has_exif
    {
        inferred_encoders.push("OptiPNG / oxipng / zopflipng (Re-optimized)".to_string());
    }

    let (confidence_note_zh, confidence_note_en) = if inferred_encoders.is_empty() {
        (
            "PNG 块序列与 zlib 压缩参数未命中特定工具特征，可能为通用编码器或经过重打包。".to_string(),
            "PNG chunk layout and zlib parameters did not match a narrow tool fingerprint; may be a generic or repacked encoder.".to_string(),
        )
    } else {
        (
            format!(
                "根据 PNG 块序列、IDAT 分块模式（{}）与 zlib 头部参数推断可能工具：{}（启发式参考）。",
                idat_size_pattern,
                inferred_encoders.join(" / ")
            ),
            format!(
                "Heuristic encoder candidates from PNG chunk layout, IDAT sizing ({}), and zlib header: {}.",
                idat_size_pattern,
                inferred_encoders.join(" / ")
            ),
        )
    };

    Some(PngCodecFingerprint {
        width: ihdr.width,
        height: ihdr.height,
        bit_depth: ihdr.bit_depth,
        color_type: ihdr.color_type.label_en().to_string(),
        interlaced: ihdr.is_interlaced(),
        chunk_sequence,
        idat_chunk_count,
        idat_chunk_sizes,
        idat_size_pattern,
        zlib_cmf_flg,
        zlib_window_bits,
        zlib_flevel,
        zlib_flevel_label,
        has_srgb,
        has_iccp,
        icc_profile_name,
        has_gama,
        has_chrm,
        has_phys,
        phys_dpi,
        has_time,
        has_exif,
        has_cgbi,
        has_idot,
        dominant_filter,
        filter_counts,
        inferred_encoders,
        confidence_note_zh,
        confidence_note_en,
    })
}

/// Analyzes JPEG or PNG codec, quantization/zlib parameters, and encoder fingerprints.
pub fn analyze_codec_fingerprint(
    raw_bytes: &[u8],
    png_doc: Option<&PngDocument>,
) -> CodecFingerprintReport {
    let format = detect_format_magic(raw_bytes);
    match format {
        DetectedFileFormat::Jpeg => {
            let jpeg = analyze_jpeg_codec(raw_bytes);
            let (summary_zh, summary_en) = match &jpeg {
                Some(j) => (
                    format!(
                        "JPEG {}，{}x{}，色度采样 {}，估算 IJG 质量 {}。",
                        j.encoding_mode,
                        j.width,
                        j.height,
                        j.chroma_subsampling,
                        j.estimated_ijg_quality
                            .map(|q| format!("Q{q}"))
                            .unwrap_or_else(|| "未知".to_string())
                    ),
                    format!(
                        "JPEG {}, {}x{}, subsampling {}, estimated IJG quality {}.",
                        j.encoding_mode,
                        j.width,
                        j.height,
                        j.chroma_subsampling,
                        j.estimated_ijg_quality
                            .map(|q| format!("Q{q}"))
                            .unwrap_or_else(|| "unknown".to_string())
                    ),
                ),
                None => (
                    "JPEG 结构不完整，未能提取编码指纹。".to_string(),
                    "Incomplete JPEG structure; codec fingerprint unavailable.".to_string(),
                ),
            };
            CodecFingerprintReport {
                format,
                jpeg,
                png: None,
                summary_zh,
                summary_en,
            }
        }
        DetectedFileFormat::Png | DetectedFileFormat::Apng => {
            let owned_doc;
            let doc_ref = match png_doc {
                Some(d) => Some(d),
                None => {
                    owned_doc = PngDocument::from_bytes(raw_bytes).ok();
                    owned_doc.as_ref()
                }
            };
            let png = doc_ref.and_then(analyze_png_codec);
            let (summary_zh, summary_en) = match &png {
                Some(p) => (
                    format!(
                        "PNG {}x{} ({}-bit {})，{} 个 IDAT 块（{}）。",
                        p.width,
                        p.height,
                        p.bit_depth,
                        p.color_type,
                        p.idat_chunk_count,
                        p.idat_size_pattern
                    ),
                    format!(
                        "PNG {}x{} ({}-bit {}), {} IDAT chunk(s) ({}).",
                        p.width,
                        p.height,
                        p.bit_depth,
                        p.color_type,
                        p.idat_chunk_count,
                        p.idat_size_pattern
                    ),
                ),
                None => (
                    "PNG 结构不完整，未能提取编码指纹。".to_string(),
                    "Incomplete PNG structure; codec fingerprint unavailable.".to_string(),
                ),
            };
            CodecFingerprintReport {
                format,
                jpeg: None,
                png,
                summary_zh,
                summary_en,
            }
        }
        _ => CodecFingerprintReport {
            format,
            jpeg: None,
            png: None,
            summary_zh: format!("格式为 {}，暂无专用 JPEG/PNG 编码器指纹规则。", format.label()),
            summary_en: format!(
                "Format is {}; dedicated JPEG/PNG codec fingerprinting not applicable.",
                format.label()
            ),
        },
    }
}

// ============================================================================
// 6. Cross-Container Extraction & Unified Entry Point
// ============================================================================

/// Combined Pillars 1 & 2 forensics report covering magic/spoofing, container boundary,
/// deep EXIF/GPS/IFD1 thumbnail, structured XMP, IPTC/8BIM, and codec fingerprinting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContainerForensicsReport {
    pub magic: MagicInspectionReport,
    pub exif: Option<DeepExifInfo>,
    pub xmp: Option<StructuredXmpInfo>,
    pub iptc_8bim: Option<Iptc8bimInfo>,
    pub codec: CodecFingerprintReport,
    /// Flattened `(source_key, text_value)` blobs extracted across container text/comment/metadata
    /// segments for downstream provenance and AI platform signature scanners.
    pub extracted_text_blobs: Vec<(String, String)>,
    pub summary_zh: String,
    pub summary_en: String,
}

#[derive(Default)]
struct JpegMetadataSegments {
    exif_bytes: Option<Vec<u8>>,
    primary_xmp: Option<String>,
    extended_xmp_chunks: Vec<(u32, Vec<u8>)>,
    photoshop_8bim_concat: Vec<u8>,
    comments: Vec<String>,
}

fn extract_jpeg_metadata_segments(bytes: &[u8]) -> JpegMetadataSegments {
    let mut out = JpegMetadataSegments::default();
    if bytes.len() < 4 || bytes[0] != 0xFF || bytes[1] != 0xD8 {
        return out;
    }
    const XMP_STD_SIG: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
    const XMP_EXT_SIG: &[u8] = b"http://ns.adobe.com/xmp/extension/\0";

    let mut pos = 2usize;
    while pos < bytes.len() {
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 {
            break;
        }
        if matches!(marker, 0x00 | 0x01 | 0xD0..=0xD7 | 0xD8) {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            break;
        }
        let payload = &bytes[pos + 2..pos + seg_len];

        match marker {
            0xE1 => {
                if payload.starts_with(b"Exif\0\0") && out.exif_bytes.is_none() {
                    out.exif_bytes = Some(payload.to_vec());
                } else if payload.starts_with(XMP_STD_SIG) && out.primary_xmp.is_none() {
                    let xml = String::from_utf8_lossy(&payload[XMP_STD_SIG.len()..]).into_owned();
                    out.primary_xmp = Some(xml);
                } else if payload.starts_with(XMP_EXT_SIG)
                    && payload.len() > XMP_EXT_SIG.len() + 40
                {
                    let hdr = &payload[XMP_EXT_SIG.len()..];
                    // 32-byte GUID + 4-byte total_len + 4-byte offset
                    let chunk_offset = u32::from_be_bytes([hdr[36], hdr[37], hdr[38], hdr[39]]);
                    out.extended_xmp_chunks
                        .push((chunk_offset, hdr[40..].to_vec()));
                }
            }
            0xED => {
                if payload.starts_with(b"Photoshop 3.0\0") {
                    out.photoshop_8bim_concat.extend_from_slice(&payload[14..]);
                }
            }
            0xFE => {
                let text = String::from_utf8_lossy(payload).trim().to_owned();
                if !text.is_empty() {
                    out.comments.push(text);
                }
            }
            0xDA => {
                // Skip entropy-coded scan
                pos += seg_len;
                while pos < bytes.len() {
                    if bytes[pos] == 0xFF {
                        let mut next = pos + 1;
                        while next < bytes.len() && bytes[next] == 0xFF {
                            next += 1;
                        }
                        if next >= bytes.len() {
                            break;
                        }
                        let m = bytes[next];
                        if m == 0x00 || (0xD0..=0xD7).contains(&m) {
                            pos = next + 1;
                            continue;
                        }
                        pos = next - 1;
                        break;
                    }
                    pos += 1;
                }
                continue;
            }
            _ => {}
        }

        pos += seg_len;
    }
    out
}

fn extract_webp_metadata(bytes: &[u8]) -> (Option<Vec<u8>>, Option<String>) {
    let mut exif_bytes = None;
    let mut xmp_str = None;
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WEBP" {
        return (None, None);
    }
    let mut pos = 12usize;
    while pos + 8 <= bytes.len() {
        let fourcc = &bytes[pos..pos + 4];
        let chunk_len =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
        let data_start = pos + 8;
        let Some(data_end) = data_start.checked_add(chunk_len) else {
            break;
        };
        if data_end > bytes.len() {
            break;
        }
        let payload = &bytes[data_start..data_end];
        if fourcc == b"EXIF" && exif_bytes.is_none() {
            exif_bytes = Some(payload.to_vec());
        } else if fourcc == b"XMP " && xmp_str.is_none() {
            xmp_str = Some(String::from_utf8_lossy(payload).into_owned());
        }
        pos = data_end + (chunk_len & 1);
    }
    (exif_bytes, xmp_str)
}

fn extract_gif_metadata(bytes: &[u8]) -> (Option<String>, Vec<String>) {
    let mut xmp_str = None;
    let mut comments = Vec::new();
    if bytes.len() < 13 || (&bytes[0..6] != b"GIF87a" && &bytes[0..6] != b"GIF89a") {
        return (None, comments);
    }
    let packed = bytes[10];
    let mut pos = 13usize;
    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        pos = pos.saturating_add(gct_entries * 3);
        if pos > bytes.len() {
            return (None, comments);
        }
    }

    while pos < bytes.len() {
        match bytes[pos] {
            0x3B => break,
            0x2C => {
                if pos + 10 > bytes.len() {
                    break;
                }
                let img_packed = bytes[pos + 9];
                pos += 10;
                if (img_packed & 0x80) != 0 {
                    let lct_entries = 1usize << ((img_packed & 0x07) + 1);
                    pos = pos.saturating_add(lct_entries * 3);
                    if pos > bytes.len() {
                        break;
                    }
                }
                if pos >= bytes.len() {
                    break;
                }
                pos += 1; // LZW min code size
                while pos < bytes.len() {
                    let sub_len = bytes[pos] as usize;
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.saturating_add(sub_len);
                }
            }
            0x21 => {
                if pos + 2 > bytes.len() {
                    break;
                }
                let label = bytes[pos + 1];
                pos += 2;
                if label == 0xFF && pos + 12 <= bytes.len() && bytes[pos] == 11 {
                    let app_id = &bytes[pos + 1..pos + 12];
                    pos += 12;
                    if app_id == b"XMP DataXMP" && xmp_str.is_none() {
                        // GIF XMP extension stores raw XML bytes up to the 258-byte magic trailer
                        // (`0x01 0xFF 0xFE ... 0x01 0x00`) or standard sub-blocks.
                        if let Some(end_rel) =
                            bytes[pos..].windows(12).position(|w| w == b"</x:xmpmeta>")
                        {
                            let xml_end = pos + end_rel + 12;
                            xmp_str =
                                Some(String::from_utf8_lossy(&bytes[pos..xml_end]).into_owned());
                            // Advance past magic trailer ending in 0x01 0x00
                            pos = xml_end;
                            if let Some(term) = bytes[pos..]
                                .windows(4)
                                .position(|w| w == [0x03, 0x02, 0x01, 0x00])
                            {
                                pos += term + 4;
                                continue;
                            }
                        }
                    }
                    // Consume remaining sub-blocks
                    while pos < bytes.len() {
                        let sub_len = bytes[pos] as usize;
                        pos += 1;
                        if sub_len == 0 {
                            break;
                        }
                        pos = pos.saturating_add(sub_len);
                    }
                } else if label == 0xFE {
                    let mut comment_bytes = Vec::new();
                    while pos < bytes.len() {
                        let sub_len = bytes[pos] as usize;
                        pos += 1;
                        if sub_len == 0 {
                            break;
                        }
                        if pos + sub_len > bytes.len() {
                            pos = bytes.len();
                            break;
                        }
                        comment_bytes.extend_from_slice(&bytes[pos..pos + sub_len]);
                        pos += sub_len;
                    }
                    let text = String::from_utf8_lossy(&comment_bytes).trim().to_owned();
                    if !text.is_empty() {
                        comments.push(text);
                    }
                } else {
                    while pos < bytes.len() {
                        let sub_len = bytes[pos] as usize;
                        pos += 1;
                        if sub_len == 0 {
                            break;
                        }
                        pos = pos.saturating_add(sub_len);
                    }
                }
            }
            _ => pos += 1,
        }
    }
    (xmp_str, comments)
}

/// Unified Pillars 1 & 2 container forensics entry point across PNG, APNG, JPEG, WebP, GIF,
/// TIFF, BMP, and other file formats.
pub fn inspect_container_forensics(
    raw_bytes: &[u8],
    file_name: Option<&str>,
    png_doc: Option<&PngDocument>,
) -> ContainerForensicsReport {
    let magic = inspect_file_magic(raw_bytes, file_name);
    let codec = analyze_codec_fingerprint(raw_bytes, png_doc);

    let mut exif: Option<DeepExifInfo> = None;
    let mut xmp: Option<StructuredXmpInfo> = None;
    let mut iptc_8bim: Option<Iptc8bimInfo> = None;
    let mut extracted_text_blobs: Vec<(String, String)> = Vec::new();

    match magic.detected_format {
        DetectedFileFormat::Png | DetectedFileFormat::Apng => {
            let owned_doc;
            let doc_ref = match png_doc {
                Some(d) => Some(d),
                None => {
                    owned_doc = PngDocument::from_bytes(raw_bytes).ok();
                    owned_doc.as_ref()
                }
            };
            if let Some(doc) = doc_ref {
                if let Some(exif_chunk) = doc.first_chunk(ChunkType::EXIF) {
                    exif = parse_deep_exif(&exif_chunk.data);
                }
                let text_entries = extract_text_entries(doc);
                for entry in &text_entries {
                    extracted_text_blobs.push((
                        format!("PNG:{}:{}", entry.chunk_type, entry.keyword),
                        entry.text.clone(),
                    ));
                    let kw_lower = entry.keyword.to_ascii_lowercase();
                    if kw_lower == "xml:com.adobe.xmp" && xmp.is_none() {
                        xmp = parse_structured_xmp(&entry.text);
                    } else if kw_lower == "raw profile type iptc" || kw_lower == "raw profile type 8bim"
                    {
                        if iptc_8bim.is_none() {
                            if let Some(decoded) = decode_imagemagick_hex_profile(&entry.text) {
                                iptc_8bim = parse_iptc_and_8bim(&decoded);
                            }
                        }
                    } else if kw_lower == "raw profile type exif" && exif.is_none() {
                        if let Some(decoded) = decode_imagemagick_hex_profile(&entry.text) {
                            exif = parse_deep_exif(&decoded);
                        }
                    } else if kw_lower == "raw profile type xmp" && xmp.is_none() {
                        if let Some(decoded) = decode_imagemagick_hex_profile(&entry.text) {
                            let s = String::from_utf8_lossy(&decoded);
                            xmp = parse_structured_xmp(&s);
                        }
                    }
                }
            }
        }
        DetectedFileFormat::Jpeg => {
            let segs = extract_jpeg_metadata_segments(raw_bytes);
            if let Some(exif_raw) = segs.exif_bytes {
                exif = parse_deep_exif(&exif_raw);
            }
            let mut full_xmp = segs.primary_xmp.unwrap_or_default();
            if !segs.extended_xmp_chunks.is_empty() {
                let mut chunks = segs.extended_xmp_chunks;
                chunks.sort_by_key(|(off, _)| *off);
                let mut ext_bytes = Vec::new();
                for (_, data) in chunks {
                    ext_bytes.extend_from_slice(&data);
                }
                if !ext_bytes.is_empty() {
                    full_xmp.push('\n');
                    full_xmp.push_str(&String::from_utf8_lossy(&ext_bytes));
                }
            }
            if !full_xmp.is_empty() {
                extracted_text_blobs.push(("JPEG:XMP".to_string(), full_xmp.clone()));
                xmp = parse_structured_xmp(&full_xmp);
            }
            if !segs.photoshop_8bim_concat.is_empty() {
                iptc_8bim = parse_iptc_and_8bim(&segs.photoshop_8bim_concat);
            }
            for comment in segs.comments {
                extracted_text_blobs.push(("JPEG:COM".to_string(), comment));
            }
        }
        DetectedFileFormat::Webp => {
            let (exif_raw, xmp_raw) = extract_webp_metadata(raw_bytes);
            if let Some(eb) = exif_raw {
                exif = parse_deep_exif(&eb);
            }
            if let Some(xs) = xmp_raw {
                extracted_text_blobs.push(("WebP:XMP".to_string(), xs.clone()));
                xmp = parse_structured_xmp(&xs);
            }
        }
        DetectedFileFormat::Gif87a | DetectedFileFormat::Gif89a => {
            let (xmp_raw, comments) = extract_gif_metadata(raw_bytes);
            if let Some(xs) = xmp_raw {
                extracted_text_blobs.push(("GIF:XMP".to_string(), xs.clone()));
                xmp = parse_structured_xmp(&xs);
            }
            for c in comments {
                extracted_text_blobs.push(("GIF:Comment".to_string(), c));
            }
        }
        DetectedFileFormat::TiffLe | DetectedFileFormat::TiffBe => {
            if let Some((parsed_exif, extras)) = parse_deep_exif_with_extras(raw_bytes) {
                exif = Some(parsed_exif);
                if let Some(xb) = extras.xmp_bytes {
                    let xs = String::from_utf8_lossy(&xb).into_owned();
                    extracted_text_blobs.push(("TIFF:XMP".to_string(), xs.clone()));
                    xmp = parse_structured_xmp(&xs);
                }
                if let Some(ps) = extras.photoshop_8bim_bytes {
                    iptc_8bim = parse_iptc_and_8bim(&ps);
                } else if let Some(ip) = extras.iptc_naa_bytes {
                    iptc_8bim = parse_iptc_and_8bim(&ip);
                }
            }
        }
        _ => {}
    }

    // Add key EXIF & IPTC strings into `extracted_text_blobs` for unified downstream scanning
    if let Some(ref ex) = exif {
        if let Some(ref sw) = ex.software {
            extracted_text_blobs.push(("EXIF:Software".to_string(), sw.clone()));
        }
        if let Some(ref uc) = ex.user_comment {
            extracted_text_blobs.push(("EXIF:UserComment".to_string(), uc.clone()));
        }
        if let Some(ref desc) = ex.image_description {
            extracted_text_blobs.push(("EXIF:ImageDescription".to_string(), desc.clone()));
        }
        if let Some(ref artist) = ex.artist {
            extracted_text_blobs.push(("EXIF:Artist".to_string(), artist.clone()));
        }
    }
    if let Some(ref ip) = iptc_8bim {
        if let Some(ref prog) = ip.originating_program {
            extracted_text_blobs.push(("IPTC:OriginatingProgram".to_string(), prog.clone()));
        }
        if let Some(ref cap) = ip.caption {
            extracted_text_blobs.push(("IPTC:Caption".to_string(), cap.clone()));
        }
        if let Some(ref src) = ip.source {
            extracted_text_blobs.push(("IPTC:Source".to_string(), src.clone()));
        }
    }

    let mut highlights_zh = Vec::new();
    let mut highlights_en = Vec::new();
    highlights_zh.push(format!("真实格式：{}", magic.format_label));
    highlights_en.push(format!("Format: {}", magic.format_label));

    if magic.spoofing_detected {
        highlights_zh.push("存在扩展名伪造或错配".to_string());
        highlights_en.push("Extension mismatch detected".to_string());
    }
    if magic.boundary.polyglot_detected {
        highlights_zh.push("存在尾部多态附加文件".to_string());
        highlights_en.push("Polyglot trailing file detected".to_string());
    } else if magic.boundary.trailing_byte_count > 0 {
        highlights_zh.push(format!(
            "容器后多出 {} 字节尾部数据",
            magic.boundary.trailing_byte_count
        ));
        highlights_en.push(format!(
            "{} trailing bytes after container",
            magic.boundary.trailing_byte_count
        ));
    }
    if let Some(ref ex) = exif {
        highlights_zh.push(format!("已解析 EXIF（{} 项标签）", ex.all_tags.len()));
        highlights_en.push(format!("EXIF parsed ({} tags)", ex.all_tags.len()));
    }
    if let Some(ref xm) = xmp {
        highlights_zh.push(format!("已解析 XMP（{} 条编辑历史）", xm.history.len()));
        highlights_en.push(format!("XMP parsed ({} history entries)", xm.history.len()));
    }
    if let Some(ref ip) = iptc_8bim {
        if ip.has_photoshop_8bim {
            highlights_zh.push("包含 Photoshop 8BIM 资源块".to_string());
            highlights_en.push("Photoshop 8BIM resources present".to_string());
        } else if !ip.raw_datasets.is_empty() {
            highlights_zh.push("已解析 IPTC IIM 元数据".to_string());
            highlights_en.push("IPTC IIM metadata parsed".to_string());
        }
    }

    let summary_zh = format!("{}。", highlights_zh.join("；"));
    let summary_en = format!("{}.", highlights_en.join("; "));

    ContainerForensicsReport {
        magic,
        exif,
        xmp,
        iptc_8bim,
        codec,
        extracted_text_blobs,
        summary_zh,
        summary_en,
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ColorType;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write;

    fn make_png_chunk(ctype: [u8; 4], data: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(12 + data.len());
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        out.extend_from_slice(&ctype);
        out.extend_from_slice(data);
        let mut hasher = crc32fast::Hasher::new();
        hasher.update(&ctype);
        hasher.update(data);
        out.extend_from_slice(&hasher.finalize().to_be_bytes());
        out
    }

    fn compress_zlib(raw: &[u8], level: Compression) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), level);
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    fn build_minimal_png(extra_chunks: &[([u8; 4], Vec<u8>)], trailing: &[u8]) -> Vec<u8> {
        let ihdr = IhdrInfo {
            width: 4,
            height: 4,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut raw_scanlines = Vec::new();
        for _ in 0..4 {
            raw_scanlines.push(4); // Paeth filter
            raw_scanlines.extend_from_slice(&[10u8; 16]);
        }
        let idat = compress_zlib(&raw_scanlines, Compression::default());

        let mut bytes = PNG_SIGNATURE.to_vec();
        bytes.extend_from_slice(&make_png_chunk(*b"IHDR", &ihdr.to_bytes()));
        for (ctype, data) in extra_chunks {
            bytes.extend_from_slice(&make_png_chunk(*ctype, data));
        }
        bytes.extend_from_slice(&make_png_chunk(*b"IDAT", &idat));
        bytes.extend_from_slice(&make_png_chunk(*b"IEND", &[]));
        bytes.extend_from_slice(trailing);
        bytes
    }

    /// Helper to build a valid Little-Endian TIFF/EXIF payload with IFD0, ExifIFD, GPSInfoIFD,
    /// and IFD1 embedded JPEG thumbnail.
    fn build_synthetic_exif_tiff() -> Vec<u8> {
        // Layout:
        // 0..8: TIFF header ("II", 42, IFD0=8)
        // We'll assemble entries with a dynamic payload pool at the end.
        #[derive(Clone)]
        struct Entry {
            tag: u16,
            ftype: u16,
            count: u32,
            data: Vec<u8>,
        }

        fn ascii_entry(tag: u16, s: &str) -> Entry {
            let mut d = s.as_bytes().to_vec();
            d.push(0);
            Entry {
                tag,
                ftype: 2,
                count: d.len() as u32,
                data: d,
            }
        }
        fn short_entry(tag: u16, v: u16) -> Entry {
            Entry {
                tag,
                ftype: 3,
                count: 1,
                data: v.to_le_bytes().to_vec(),
            }
        }
        fn long_entry(tag: u16, v: u32) -> Entry {
            Entry {
                tag,
                ftype: 4,
                count: 1,
                data: v.to_le_bytes().to_vec(),
            }
        }
        fn rat_entry(tag: u16, pairs: &[(u32, u32)]) -> Entry {
            let mut d = Vec::with_capacity(pairs.len() * 8);
            for &(n, den) in pairs {
                d.extend_from_slice(&n.to_le_bytes());
                d.extend_from_slice(&den.to_le_bytes());
            }
            Entry {
                tag,
                ftype: 5,
                count: pairs.len() as u32,
                data: d,
            }
        }
        fn undef_entry(tag: u16, raw: &[u8]) -> Entry {
            Entry {
                tag,
                ftype: 7,
                count: raw.len() as u32,
                data: raw.to_vec(),
            }
        }

        let thumb_jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0xAA, 0xBB, 0xFF, 0xD9];

        // Build UTF-16LE UNICODE UserComment
        let mut uc = b"UNICODE\0".to_vec();
        for ch in "TestNote中文".encode_utf16() {
            uc.extend_from_slice(&ch.to_le_bytes());
        }

        let mut exif_entries = vec![
            rat_entry(0x829A, &[(1, 250)]),
            rat_entry(0x829D, &[(18, 10)]),
            short_entry(0x8827, 100),
            ascii_entry(0x9003, "2026:03:15 10:20:30"),
            ascii_entry(0x9004, "2026:03:15 10:20:30"),
            ascii_entry(0x9011, "+08:00"),
            rat_entry(0x920A, &[(26, 1)]),
            undef_entry(0x927C, b"Apple iOS\0\x00\x01\x4D\x4D"),
            undef_entry(0x9286, &uc),
            ascii_entry(0x9291, "456"),
            short_entry(0xA001, 1),
            long_entry(0xA002, 4032),
            long_entry(0xA003, 3024),
            ascii_entry(0xA431, "SN-998877"),
            ascii_entry(0xA433, "Apple"),
            ascii_entry(0xA434, "iPhone 16 Pro back triple camera 6.765mm f/1.78"),
        ];
        exif_entries.sort_by_key(|e| e.tag);

        let mut gps_entries = vec![
            ascii_entry(0x0001, "N"),
            rat_entry(0x0002, &[(31, 1), (13, 1), (4944, 100)]), // 31.2304 N
            ascii_entry(0x0003, "E"),
            rat_entry(0x0004, &[(121, 1), (28, 1), (2532, 100)]), // 121.4737 E
            Entry {
                tag: 0x0005,
                ftype: 1,
                count: 1,
                data: vec![0],
            },
            rat_entry(0x0006, &[(425, 10)]), // 42.5m
            rat_entry(0x0007, &[(2, 1), (20, 1), (30, 1)]),
            ascii_entry(0x001D, "2026:03:15"),
        ];
        gps_entries.sort_by_key(|e| e.tag);

        // Compute fixed IFD table offsets
        // IFD0: 9 entries (Make, Model, Orientation, Software, DateTime, Artist, Copyright, ExifPtr, GpsPtr)
        let ifd0_count = 9usize;
        let ifd0_off = 8usize;
        let ifd0_size = 2 + ifd0_count * 12 + 4;

        let exif_off = ifd0_off + ifd0_size;
        let exif_size = 2 + exif_entries.len() * 12 + 4;

        let gps_off = exif_off + exif_size;
        let gps_size = 2 + gps_entries.len() * 12 + 4;

        let ifd1_off = gps_off + gps_size;
        let ifd1_size = 2 + 2 * 12 + 4;

        let payload_start = ifd1_off + ifd1_size;

        let mut ifd0_entries = vec![
            ascii_entry(0x010F, "Apple"),
            ascii_entry(0x0110, "iPhone 16 Pro"),
            short_entry(0x0112, 1),
            ascii_entry(0x0131, "18.3.1"),
            ascii_entry(0x0132, "2026:03:15 10:20:30"),
            ascii_entry(0x013B, "Jane Photographer"),
            ascii_entry(0x8298, "Copyright 2026"),
            long_entry(0x8769, exif_off as u32),
            long_entry(0x8825, gps_off as u32),
        ];
        ifd0_entries.sort_by_key(|e| e.tag);

        let mut buf = vec![0u8; payload_start];
        buf[0..2].copy_from_slice(b"II");
        buf[2..4].copy_from_slice(&42u16.to_le_bytes());
        buf[4..8].copy_from_slice(&(ifd0_off as u32).to_le_bytes());

        let write_ifd = |buf: &mut Vec<u8>, off: usize, entries: &[Entry], next_ifd: u32| {
            buf[off..off + 2].copy_from_slice(&(entries.len() as u16).to_le_bytes());
            for (idx, e) in entries.iter().enumerate() {
                let eo = off + 2 + idx * 12;
                buf[eo..eo + 2].copy_from_slice(&e.tag.to_le_bytes());
                buf[eo + 2..eo + 4].copy_from_slice(&e.ftype.to_le_bytes());
                buf[eo + 4..eo + 8].copy_from_slice(&e.count.to_le_bytes());
                if e.data.len() <= 4 {
                    buf[eo + 8..eo + 8 + e.data.len()].copy_from_slice(&e.data);
                } else {
                    let data_off = buf.len() as u32;
                    buf.extend_from_slice(&e.data);
                    if buf.len() % 2 == 1 {
                        buf.push(0);
                    }
                    buf[eo + 8..eo + 12].copy_from_slice(&data_off.to_le_bytes());
                }
            }
            let next_pos = off + 2 + entries.len() * 12;
            buf[next_pos..next_pos + 4].copy_from_slice(&next_ifd.to_le_bytes());
        };

        write_ifd(&mut buf, ifd0_off, &ifd0_entries, ifd1_off as u32);
        write_ifd(&mut buf, exif_off, &exif_entries, 0);
        write_ifd(&mut buf, gps_off, &gps_entries, 0);

        let thumb_off = buf.len() as u32;
        buf.extend_from_slice(&thumb_jpeg);
        let ifd1_entries = vec![
            long_entry(0x0201, thumb_off),
            long_entry(0x0202, thumb_jpeg.len() as u32),
        ];
        write_ifd(&mut buf, ifd1_off, &ifd1_entries, 0);

        buf
    }

    fn build_synthetic_jpeg(
        luma_q: u8,
        progressive: bool,
        app1_exif: Option<&[u8]>,
        app1_xmp: Option<&str>,
        app13_8bim: Option<&[u8]>,
        trailing: &[u8],
    ) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        // APP0 JFIF 1.01, 72 DPI
        let jfif = [
            b'J', b'F', b'I', b'F', 0x00, 1, 1, 1, 0, 72, 0, 72, 0, 0,
        ];
        out.extend_from_slice(&[0xFF, 0xE0]);
        out.extend_from_slice(&((jfif.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&jfif);

        if let Some(exif) = app1_exif {
            let mut payload = b"Exif\0\0".to_vec();
            payload.extend_from_slice(exif);
            out.extend_from_slice(&[0xFF, 0xE1]);
            out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(&payload);
        }

        if let Some(xmp) = app1_xmp {
            let mut payload = b"http://ns.adobe.com/xap/1.0/\0".to_vec();
            payload.extend_from_slice(xmp.as_bytes());
            out.extend_from_slice(&[0xFF, 0xE1]);
            out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(&payload);
        }

        if let Some(ps) = app13_8bim {
            out.extend_from_slice(&[0xFF, 0xED]);
            out.extend_from_slice(&((ps.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(ps);
        }

        // DQT table 0 (luma) & table 1 (chroma) in zigzag order
        let luma_nat = ijg_scaled_table(&IJG_LUMA_BASE, luma_q);
        let chroma_nat = ijg_scaled_table(&IJG_CHROMA_BASE, luma_q);
        let mut dqt_payload = Vec::new();
        dqt_payload.push(0x00); // 8-bit, id 0
        for &nat_idx in &JPEG_ZIGZAG_TO_NATURAL {
            dqt_payload.push(luma_nat[nat_idx] as u8);
        }
        dqt_payload.push(0x01); // 8-bit, id 1
        for &nat_idx in &JPEG_ZIGZAG_TO_NATURAL {
            dqt_payload.push(chroma_nat[nat_idx] as u8);
        }
        out.extend_from_slice(&[0xFF, 0xDB]);
        out.extend_from_slice(&((dqt_payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&dqt_payload);

        // SOF0 or SOF2: 8-bit, 640x480, 3 components, 4:2:0
        let sof_marker = if progressive { 0xC2 } else { 0xC0 };
        let sof_payload = [
            8u8, // precision
            0x01, 0xE0, // height = 480
            0x02, 0x80, // width = 640
            3,    // 3 components
            1, 0x22, 0, // Y: 2x2, qt 0
            2, 0x11, 1, // Cb: 1x1, qt 1
            3, 0x11, 1, // Cr: 1x1, qt 1
        ];
        out.extend_from_slice(&[0xFF, sof_marker]);
        out.extend_from_slice(&((sof_payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&sof_payload);

        // Minimal SOS + byte-stuffed scan data + EOI
        let sos_payload = [3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0];
        out.extend_from_slice(&[0xFF, 0xDA]);
        out.extend_from_slice(&((sos_payload.len() + 2) as u16).to_be_bytes());
        out.extend_from_slice(&sos_payload);
        // Include FF 00 byte-stuffing inside entropy scan to verify scanner skips it
        out.extend_from_slice(&[0x12, 0xFF, 0x00, 0x34, 0xFF, 0xD0, 0x56]);
        // EOI
        out.extend_from_slice(&[0xFF, 0xD9]);
        out.extend_from_slice(trailing);
        out
    }

    fn build_8bim_with_iptc() -> Vec<u8> {
        let mut iptc = Vec::new();
        let mut push_ds = |ds: u8, text: &str| {
            let b = text.as_bytes();
            iptc.extend_from_slice(&[0x1C, 0x02, ds]);
            iptc.extend_from_slice(&(b.len() as u16).to_be_bytes());
            iptc.extend_from_slice(b);
        };
        push_ds(5, "Cityscape Dawn");
        push_ds(25, "architecture");
        push_ds(25, "sunrise");
        push_ds(55, "20260315");
        push_ds(60, "061500+0800");
        push_ds(65, "Adobe Photoshop");
        push_ds(70, "25.4");
        push_ds(80, "Alice Chen");
        push_ds(85, "Staff Photographer");
        push_ds(90, "Shanghai");
        push_ds(95, "Shanghai");
        push_ds(101, "China");
        push_ds(105, "Morning Skyline");
        push_ds(110, "Studio Credit");
        push_ds(115, "Agency X");
        push_ds(116, "Copyright 2026 Alice");
        push_ds(120, "View of skyline at dawn.");

        let mut out = b"Photoshop 3.0\0".to_vec();
        // Resource 0x0404 (IPTC-NAA)
        out.extend_from_slice(b"8BIM");
        out.extend_from_slice(&0x0404u16.to_be_bytes());
        out.extend_from_slice(&[0x00, 0x00]); // empty Pascal string padded to 2 bytes
        out.extend_from_slice(&(iptc.len() as u32).to_be_bytes());
        out.extend_from_slice(&iptc);
        if iptc.len() % 2 == 1 {
            out.push(0);
        }

        // Resource 0x040C (Photoshop Thumbnail v5)
        let mut thumb_res = vec![0u8; 28];
        thumb_res.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xDB, 0x00, 0x02, 0xFF, 0xD9]);
        out.extend_from_slice(b"8BIM");
        out.extend_from_slice(&0x040Cu16.to_be_bytes());
        out.extend_from_slice(&[0x00, 0x00]);
        out.extend_from_slice(&(thumb_res.len() as u32).to_be_bytes());
        out.extend_from_slice(&thumb_res);
        if thumb_res.len() % 2 == 1 {
            out.push(0);
        }

        // Resource 0x0425 (Caption Digest)
        let digest = [0x11u8; 16];
        out.extend_from_slice(b"8BIM");
        out.extend_from_slice(&0x0425u16.to_be_bytes());
        out.extend_from_slice(&[0x00, 0x00]);
        out.extend_from_slice(&(digest.len() as u32).to_be_bytes());
        out.extend_from_slice(&digest);

        out
    }

    #[test]
    fn magic_detects_all_major_formats_and_extension_spoofing() {
        let png = build_minimal_png(&[], &[]);
        let apng = build_minimal_png(&[(*b"acTL", vec![0, 0, 0, 2, 0, 0, 0, 0])], &[]);
        let jpeg = build_synthetic_jpeg(85, false, None, None, None, &[]);
        let webp = [
            b'R', b'I', b'F', b'F', 12, 0, 0, 0, b'W', b'E', b'B', b'P', b'V', b'P', b'8', b' ',
            0, 0, 0, 0,
        ];
        let gif87 = b"GIF87a\x01\x00\x01\x00\x00\x00\x00\x3B";
        let gif89 = b"GIF89a\x01\x00\x01\x00\x00\x00\x00\x3B";
        let bmp = [b'B', b'M', 54, 0, 0, 0, 0, 0, 0, 0, 54, 0, 0, 0];
        let tiff_le = [b'I', b'I', 0x2A, 0x00, 8, 0, 0, 0];
        let tiff_be = [b'M', b'M', 0x00, 0x2A, 0, 0, 0, 8];
        let heic = b"\x00\x00\x00\x18ftypheic\x00\x00\x00\x00mif1heic";
        let avif = b"\x00\x00\x00\x18ftypmif1\x00\x00\x00\x00mif1avif";
        let jxl_naked = [0xFF, 0x0A, 0x00, 0x00];
        let jxl_box = [
            0x00, 0x00, 0x00, 0x0C, b'J', b'X', b'L', b' ', 0x0D, 0x0A, 0x87, 0x0A,
        ];
        let psd = b"8BPS\x00\x01\x00\x00\x00\x00\x00\x00";
        let ico = [0x00, 0x00, 0x01, 0x00, 0x01, 0x00];
        let cur = [0x00, 0x00, 0x02, 0x00, 0x01, 0x00];
        let svg = b"<?xml version=\"1.0\"?><svg xmlns=\"http://www.w3.org/2000/svg\"></svg>";
        let pdf = b"%PDF-1.7\n";
        let zip = b"PK\x03\x04test";
        let rar = b"Rar!\x1A\x07\x01\x00";
        let sevenz = [0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C, 0x00, 0x04];
        let gzip = [0x1F, 0x8B, 0x08, 0x00];
        let mp4 = b"\x00\x00\x00\x14ftypisom\x00\x00\x02\x00isom";

        assert_eq!(detect_format_magic(&png), DetectedFileFormat::Png);
        assert_eq!(detect_format_magic(&apng), DetectedFileFormat::Apng);
        assert_eq!(detect_format_magic(&jpeg), DetectedFileFormat::Jpeg);
        assert_eq!(detect_format_magic(&webp), DetectedFileFormat::Webp);
        assert_eq!(detect_format_magic(gif87), DetectedFileFormat::Gif87a);
        assert_eq!(detect_format_magic(gif89), DetectedFileFormat::Gif89a);
        assert_eq!(detect_format_magic(&bmp), DetectedFileFormat::Bmp);
        assert_eq!(detect_format_magic(&tiff_le), DetectedFileFormat::TiffLe);
        assert_eq!(detect_format_magic(&tiff_be), DetectedFileFormat::TiffBe);
        assert_eq!(detect_format_magic(heic), DetectedFileFormat::Heic);
        assert_eq!(detect_format_magic(avif), DetectedFileFormat::Avif);
        assert_eq!(detect_format_magic(&jxl_naked), DetectedFileFormat::Jxl);
        assert_eq!(detect_format_magic(&jxl_box), DetectedFileFormat::Jxl);
        assert_eq!(detect_format_magic(psd), DetectedFileFormat::Psd);
        assert_eq!(detect_format_magic(&ico), DetectedFileFormat::Ico);
        assert_eq!(detect_format_magic(&cur), DetectedFileFormat::Cur);
        assert_eq!(detect_format_magic(svg), DetectedFileFormat::Svg);
        assert_eq!(detect_format_magic(pdf), DetectedFileFormat::Pdf);
        assert_eq!(detect_format_magic(zip), DetectedFileFormat::Zip);
        assert_eq!(detect_format_magic(rar), DetectedFileFormat::Rar);
        assert_eq!(detect_format_magic(&sevenz), DetectedFileFormat::SevenZip);
        assert_eq!(detect_format_magic(&gzip), DetectedFileFormat::Gzip);
        assert_eq!(detect_format_magic(mp4), DetectedFileFormat::Mp4Mov);

        // Matching extension
        let ok = inspect_file_magic(&jpeg, Some("photo.JPG"));
        assert!(ok.extension_matches_magic);
        assert!(!ok.spoofing_detected);

        // Spoofed extension: JPEG masquerading as PNG
        let spoof = inspect_file_magic(&jpeg, Some("evidence.png"));
        assert!(!spoof.extension_matches_magic);
        assert!(spoof.spoofing_detected);
        assert_eq!(spoof.declared_extension.as_deref(), Some("png"));
        assert!(!spoof.spoofing_summary_zh.contains('!'));
        assert!(!spoof.spoofing_summary_zh.contains('！'));
    }

    #[test]
    fn container_boundary_detects_polyglot_and_ignores_exif_thumbnail_eoi() {
        // 1. JPEG with embedded IFD1 thumbnail (containing its own FF D9 inside APP1) + clean end
        let exif = build_synthetic_exif_tiff();
        let clean_jpeg = build_synthetic_jpeg(90, false, Some(&exif), None, None, &[]);
        let r_clean = inspect_file_magic(&clean_jpeg, Some("cam.jpg"));
        assert_eq!(r_clean.boundary.trailing_byte_count, 0);
        assert!(!r_clean.boundary.polyglot_detected);
        assert_eq!(r_clean.boundary.container_end_offset, Some(clean_jpeg.len()));

        // 2. JPEG with appended ZIP archive after true EOI
        let trailing_zip = b"PK\x03\x04hidden_zip_body";
        let poly_jpeg = build_synthetic_jpeg(90, false, Some(&exif), None, None, trailing_zip);
        let r_poly = inspect_file_magic(&poly_jpeg, Some("cam.jpg"));
        assert_eq!(r_poly.boundary.trailing_byte_count, trailing_zip.len());
        assert!(r_poly.boundary.polyglot_detected);
        assert_eq!(
            r_poly.boundary.trailing_magic_format,
            Some(DetectedFileFormat::Zip)
        );

        // 3. PNG with appended RAR after IEND
        let poly_png = build_minimal_png(&[], b"Rar!\x1A\x07\x01\x00payload");
        let r_png = inspect_file_magic(&poly_png, Some("secret.png"));
        assert!(r_png.boundary.polyglot_detected);
        assert_eq!(
            r_png.boundary.trailing_magic_format,
            Some(DetectedFileFormat::Rar)
        );

        // 4. WebP with trailing PDF
        let mut webp = vec![
            b'R', b'I', b'F', b'F', 12, 0, 0, 0, b'W', b'E', b'B', b'P', b'V', b'P', b'8', b' ',
            0, 0, 0, 0,
        ];
        webp.extend_from_slice(b"%PDF-1.5\n");
        let r_webp = inspect_file_magic(&webp, Some("a.webp"));
        assert!(r_webp.boundary.polyglot_detected);
        assert_eq!(
            r_webp.boundary.trailing_magic_format,
            Some(DetectedFileFormat::Pdf)
        );

        // 5. GIF with trailing GZIP after 0x3B trailer
        let mut gif = b"GIF89a\x01\x00\x01\x00\x00\x00\x00\x3B".to_vec();
        gif.extend_from_slice(&[0x1F, 0x8B, 0x08, 0x00, 0x01]);
        let r_gif = inspect_file_magic(&gif, Some("a.gif"));
        assert!(r_gif.boundary.polyglot_detected);
        assert_eq!(
            r_gif.boundary.trailing_magic_format,
            Some(DetectedFileFormat::Gzip)
        );
    }

    #[test]
    fn deep_exif_parses_ifd0_exif_gps_ifd1_thumbnail_and_makernote() {
        let tiff = build_synthetic_exif_tiff();
        let mut app1 = b"Exif\0\0".to_vec();
        app1.extend_from_slice(&tiff);

        let exif = parse_deep_exif(&app1).expect("EXIF should parse");
        assert_eq!(exif.byte_order, "Little-Endian (II)");
        assert_eq!(exif.make.as_deref(), Some("Apple"));
        assert_eq!(exif.model.as_deref(), Some("iPhone 16 Pro"));
        assert_eq!(exif.software.as_deref(), Some("18.3.1"));
        assert_eq!(exif.artist.as_deref(), Some("Jane Photographer"));
        assert_eq!(exif.copyright.as_deref(), Some("Copyright 2026"));
        assert_eq!(exif.date_time_original.as_deref(), Some("2026:03:15 10:20:30"));
        assert_eq!(exif.sub_sec_time_original.as_deref(), Some("456"));
        assert_eq!(exif.offset_time_original.as_deref(), Some("+08:00"));
        assert_eq!(exif.exposure_time.as_deref(), Some("1/250 s"));
        assert_eq!(exif.f_number.as_deref(), Some("f/1.8"));
        assert_eq!(exif.iso, Some(100));
        assert_eq!(exif.focal_length.as_deref(), Some("26 mm"));
        assert_eq!(exif.exif_image_width, Some(4032));
        assert_eq!(exif.exif_image_height, Some(3024));
        assert_eq!(exif.color_space.as_deref(), Some("sRGB"));
        assert_eq!(exif.body_serial_number.as_deref(), Some("SN-998877"));
        assert_eq!(exif.lens_make.as_deref(), Some("Apple"));
        assert_eq!(exif.user_comment.as_deref(), Some("TestNote中文"));
        assert!(exif.has_maker_note);
        assert_eq!(exif.maker_note_vendor.as_deref(), Some("Apple iOS"));

        let gps = exif.gps.as_ref().expect("GPS must be present");
        assert_eq!(gps.lat_ref.as_deref(), Some("N"));
        assert!((gps.lat_deg.unwrap() - 31.2304).abs() < 0.001);
        assert_eq!(gps.lon_ref.as_deref(), Some("E"));
        assert!((gps.lon_deg.unwrap() - 121.4737).abs() < 0.001);
        assert!((gps.altitude_m.unwrap() - 42.5).abs() < 0.01);
        assert_eq!(
            gps.gps_timestamp_utc.as_deref(),
            Some("2026-03-15 02:20:30 UTC")
        );

        assert!(exif.has_ifd1_thumbnail);
        let thumb = exif
            .embedded_thumbnail_jpeg
            .as_ref()
            .expect("IFD1 thumbnail extracted");
        assert!(thumb.starts_with(&[0xFF, 0xD8]));
        assert!(thumb.ends_with(&[0xFF, 0xD9]));
        assert!(exif.all_tags.len() >= 15);
    }

    #[test]
    fn structured_xmp_parses_attributes_elements_history_crs_and_aigc() {
        let xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
  <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
    <rdf:Description rdf:about=""
      xmlns:xmp="http://ns.adobe.com/xap/1.0/"
      xmlns:xmpMM="http://ns.adobe.com/xap/1.0/mm/"
      xmlns:stEvt="http://ns.adobe.com/xap/1.0/sType/ResourceEvent#"
      xmlns:stRef="http://ns.adobe.com/xap/1.0/sType/ResourceRef#"
      xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/"
      xmlns:photoshop="http://ns.adobe.com/photoshop/1.0/"
      xmlns:iptcExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/"
      xmlns:aigc="http://example.org/aigc/1.0/"
      xmp:CreatorTool="Adobe Photoshop 25.4 (Windows)"
      xmp:CreateDate="2026-03-10T08:00:00+08:00"
      xmp:ModifyDate="2026-03-15T12:30:00+08:00"
      xmp:MetadataDate="2026-03-15T12:30:05+08:00"
      xmpMM:DocumentID="adobe:docid:photoshop:1111"
      xmpMM:InstanceID="xmp.iid:2222"
      xmpMM:OriginalDocumentID="xmp.did:0000"
      crs:Version="16.2"
      crs:Exposure2012="+0.45"
      iptcExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"
      aigc:ContentProducer="DemoGen">
      <xmpMM:DerivedFrom stRef:documentID="xmp.did:parent" stRef:instanceID="xmp.iid:parent-1"/>
      <photoshop:History>Levels &amp; Curves</photoshop:History>
      <dc:creator><rdf:Seq><rdf:li>Alice</rdf:li><rdf:li>Bob</rdf:li></rdf:Seq></dc:creator>
      <dc:title><rdf:Alt><rdf:li xml:lang="x-default">Sunset Harbor</rdf:li></rdf:Alt></dc:title>
      <dc:description><rdf:Alt><rdf:li xml:lang="x-default">Edited harbor scene</rdf:li></rdf:Alt></dc:description>
      <dc:rights><rdf:Alt><rdf:li xml:lang="x-default">CC-BY-4.0</rdf:li></rdf:Alt></dc:rights>
      <dc:subject><rdf:Bag><rdf:li>harbor</rdf:li><rdf:li>sunset</rdf:li></rdf:Bag></dc:subject>
      <xmpMM:History>
        <rdf:Seq>
          <rdf:li stEvt:action="created" stEvt:when="2026-03-10T08:00:00+08:00" stEvt:softwareAgent="Adobe Photoshop 25.4" stEvt:instanceID="xmp.iid:1"/>
          <rdf:li rdf:parseType="Resource">
            <stEvt:action>saved</stEvt:action>
            <stEvt:when>2026-03-15T12:30:00+08:00</stEvt:when>
            <stEvt:softwareAgent>Adobe Lightroom Classic 13.2</stEvt:softwareAgent>
            <stEvt:changed>/metadata</stEvt:changed>
            <stEvt:parameters>exported jpeg</stEvt:parameters>
          </rdf:li>
        </rdf:Seq>
      </xmpMM:History>
    </rdf:Description>
  </rdf:RDF>
</x:xmpmeta>"#;

        let parsed = parse_structured_xmp(xmp).expect("XMP should parse");
        assert_eq!(
            parsed.creator_tool.as_deref(),
            Some("Adobe Photoshop 25.4 (Windows)")
        );
        assert_eq!(
            parsed.document_id.as_deref(),
            Some("adobe:docid:photoshop:1111")
        );
        assert_eq!(parsed.instance_id.as_deref(), Some("xmp.iid:2222"));
        assert_eq!(
            parsed.original_document_id.as_deref(),
            Some("xmp.did:0000")
        );
        assert_eq!(
            parsed.derived_from_document_id.as_deref(),
            Some("xmp.did:parent")
        );
        assert_eq!(
            parsed.derived_from_instance_id.as_deref(),
            Some("xmp.iid:parent-1")
        );
        assert_eq!(
            parsed.photoshop_history.as_deref(),
            Some("Levels & Curves")
        );
        assert!(parsed.has_camera_raw_edits);
        assert_eq!(parsed.crs_version.as_deref(), Some("16.2"));
        assert_eq!(parsed.dc_creator, vec!["Alice", "Bob"]);
        assert_eq!(parsed.dc_title.as_deref(), Some("Sunset Harbor"));
        assert_eq!(parsed.dc_description.as_deref(), Some("Edited harbor scene"));
        assert_eq!(parsed.dc_rights.as_deref(), Some("CC-BY-4.0"));
        assert_eq!(parsed.dc_subjects, vec!["harbor", "sunset"]);
        assert!(parsed
            .iptc_digital_source_type
            .as_deref()
            .unwrap()
            .contains("trainedAlgorithmicMedia"));
        assert_eq!(parsed.history.len(), 2);
        assert_eq!(parsed.history[0].action.as_deref(), Some("created"));
        assert_eq!(
            parsed.history[1].software_agent.as_deref(),
            Some("Adobe Lightroom Classic 13.2")
        );
        assert_eq!(parsed.history[1].changed.as_deref(), Some("/metadata"));
        assert_eq!(parsed.history[1].parameters.as_deref(), Some("exported jpeg"));
        assert!(parsed
            .aigc_raw_fields
            .iter()
            .any(|(k, v)| k == "aigc:ContentProducer" && v == "DemoGen"));
    }

    #[test]
    fn iptc_and_8bim_parser_decodes_photoshop_resources_and_record2() {
        let app13 = build_8bim_with_iptc();
        let parsed = parse_iptc_and_8bim(&app13).expect("8BIM + IPTC should parse");
        assert!(parsed.has_photoshop_8bim);
        assert_eq!(parsed.photoshop_resources.len(), 3);
        assert!(parsed.has_photoshop_thumbnail);
        assert!(parsed.photoshop_thumbnail_jpeg.is_some());
        assert_eq!(parsed.object_name.as_deref(), Some("Cityscape Dawn"));
        assert_eq!(parsed.keywords, vec!["architecture", "sunrise"]);
        assert_eq!(parsed.date_created.as_deref(), Some("20260315"));
        assert_eq!(parsed.time_created.as_deref(), Some("061500+0800"));
        assert_eq!(parsed.originating_program.as_deref(), Some("Adobe Photoshop"));
        assert_eq!(parsed.program_version.as_deref(), Some("25.4"));
        assert_eq!(parsed.byline.as_deref(), Some("Alice Chen"));
        assert_eq!(parsed.byline_title.as_deref(), Some("Staff Photographer"));
        assert_eq!(parsed.city.as_deref(), Some("Shanghai"));
        assert_eq!(parsed.province_state.as_deref(), Some("Shanghai"));
        assert_eq!(parsed.country.as_deref(), Some("China"));
        assert_eq!(parsed.headline.as_deref(), Some("Morning Skyline"));
        assert_eq!(parsed.credit.as_deref(), Some("Studio Credit"));
        assert_eq!(parsed.source.as_deref(), Some("Agency X"));
        assert_eq!(
            parsed.copyright_notice.as_deref(),
            Some("Copyright 2026 Alice")
        );
        assert_eq!(
            parsed.caption.as_deref(),
            Some("View of skyline at dawn.")
        );
    }

    #[test]
    fn codec_fingerprint_estimates_jpeg_ijg_quality_and_png_encoder() {
        // 1. JPEG Baseline Q=82, 4:2:0, no EXIF -> exact IJG Q=82 + social media compatible note
        let jpg82 = build_synthetic_jpeg(82, false, None, None, None, &[]);
        let rep = analyze_codec_fingerprint(&jpg82, None);
        let j = rep.jpeg.expect("JPEG codec fingerprint");
        assert_eq!(j.estimated_ijg_quality, Some(82));
        assert!(j.ijg_table_match_error.unwrap() < 0.01);
        assert_eq!(j.width, 640);
        assert_eq!(j.height, 480);
        assert_eq!(j.chroma_subsampling, "4:2:0");
        assert!(!j.is_progressive);
        assert_eq!(j.jfif_version.as_deref(), Some("1.01"));
        assert!(j
            .matched_encoder_profiles
            .iter()
            .any(|p| p.contains("Standard IJG")));

        // 2. PNG with Display P3 iCCP + iDOT -> macOS Screenshot inference + Paeth filter detection
        let mut iccp = b"Display P3\0\0".to_vec();
        iccp.extend_from_slice(&compress_zlib(b"dummy icc", Compression::default()));
        let png = build_minimal_png(
            &[(*b"iCCP", iccp), (*b"iDOT", vec![0; 28])],
            &[],
        );
        let png_rep = analyze_codec_fingerprint(&png, None);
        let p = png_rep.png.expect("PNG codec fingerprint");
        assert_eq!(p.icc_profile_name.as_deref(), Some("Display P3"));
        assert!(p.has_idot);
        assert_eq!(p.filter_counts[4], 4);
        assert!(p
            .dominant_filter
            .as_deref()
            .unwrap()
            .contains("Paeth"));
        assert!(p
            .inferred_encoders
            .iter()
            .any(|e| e.contains("macOS Screenshot")));
    }

    #[test]
    fn unified_inspect_container_forensics_works_end_to_end_on_jpeg_and_png() {
        let exif = build_synthetic_exif_tiff();
        let xmp = r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="Adobe Photoshop 25.0"/></rdf:RDF></x:xmpmeta>"#;
        let app13 = build_8bim_with_iptc();
        let jpg = build_synthetic_jpeg(92, true, Some(&exif), Some(xmp), Some(&app13), &[]);

        let report = inspect_container_forensics(&jpg, Some("fake.png"), None);
        assert!(report.magic.spoofing_detected);
        assert_eq!(report.magic.detected_format, DetectedFileFormat::Jpeg);
        assert!(report.exif.as_ref().unwrap().has_ifd1_thumbnail);
        assert_eq!(
            report.xmp.as_ref().unwrap().creator_tool.as_deref(),
            Some("Adobe Photoshop 25.0")
        );
        assert!(report.iptc_8bim.as_ref().unwrap().has_photoshop_8bim);
        assert!(report.codec.jpeg.as_ref().unwrap().is_progressive);
        assert_eq!(report.codec.jpeg.as_ref().unwrap().estimated_ijg_quality, Some(92));

        // Also test PNG with ImageMagick hex-encoded 8BIM + eXIf + XMP iTXt
        let hex_8bim: String = app13.iter().map(|b| format!("{b:02x}")).collect();
        let raw_profile_text = format!("\n8bim\n{}\n{}\n", app13.len(), hex_8bim);
        let mut text_payload = b"Raw profile type 8bim\0".to_vec();
        text_payload.extend_from_slice(raw_profile_text.as_bytes());
        let mut xmp_itxt = b"XML:com.adobe.xmp\0\0\0\0\0".to_vec();
        xmp_itxt.extend_from_slice(xmp.as_bytes());

        let png = build_minimal_png(
            &[
                (*b"eXIf", exif.clone()),
                (*b"iTXt", xmp_itxt),
                (*b"tEXt", text_payload),
            ],
            &[],
        );
        let doc = PngDocument::from_bytes(&png).unwrap();
        let png_report = inspect_container_forensics(&png, Some("photo.png"), Some(&doc));
        assert!(!png_report.magic.spoofing_detected);
        assert!(png_report.exif.is_some());
        assert!(png_report.xmp.is_some());
        assert!(png_report.iptc_8bim.as_ref().unwrap().has_photoshop_8bim);
        assert_eq!(
            png_report.iptc_8bim.as_ref().unwrap().city.as_deref(),
            Some("Shanghai")
        );
        // Ensure zero exclamation marks in all user-facing Chinese strings
        assert!(!png_report.summary_zh.contains('!'));
        assert!(!png_report.summary_zh.contains('！'));
        assert!(!png_report.magic.boundary.boundary_note_zh.contains('!'));
        assert!(!png_report.magic.boundary.boundary_note_zh.contains('！'));

        // Verify serde JSON round-trip works cleanly
        let json = serde_json::to_string(&png_report).expect("serialize report");
        let roundtrip: ContainerForensicsReport =
            serde_json::from_str(&json).expect("deserialize report");
        assert_eq!(roundtrip.magic.detected_format, DetectedFileFormat::Png);
    }

    #[test]
    fn big_endian_exif_negative_gps_and_utf8_xmp_edge_cases() {
        // Big-Endian TIFF ("MM") with Make="Canon", GPS South/West below sea level, ASCII UserComment
        let mut tiff = vec![0u8; 256];
        tiff[0..2].copy_from_slice(b"MM");
        tiff[2..4].copy_from_slice(&42u16.to_be_bytes());
        tiff[4..8].copy_from_slice(&8u32.to_be_bytes());

        // IFD0 at 8: 2 entries (Make, GPSPtr)
        tiff[8..10].copy_from_slice(&2u16.to_be_bytes());
        // Entry 0: Make (0x010F), ASCII(2), len 6, off 100
        tiff[10..12].copy_from_slice(&0x010Fu16.to_be_bytes());
        tiff[12..14].copy_from_slice(&2u16.to_be_bytes());
        tiff[14..18].copy_from_slice(&6u32.to_be_bytes());
        tiff[18..22].copy_from_slice(&100u32.to_be_bytes());
        // Entry 1: GPSPtr (0x8825), LONG(4), count 1, val 40
        tiff[22..24].copy_from_slice(&0x8825u16.to_be_bytes());
        tiff[24..26].copy_from_slice(&4u16.to_be_bytes());
        tiff[26..30].copy_from_slice(&1u32.to_be_bytes());
        tiff[30..34].copy_from_slice(&40u32.to_be_bytes());
        // next IFD = 0
        tiff[34..38].copy_from_slice(&0u32.to_be_bytes());

        // GPS IFD at 40: 4 entries (LatRef='S', Lat=33°51'36", AltRef=1, Alt=15.0m)
        tiff[40..42].copy_from_slice(&4u16.to_be_bytes());
        // 0x0001 LatRef "S\0"
        tiff[42..44].copy_from_slice(&0x0001u16.to_be_bytes());
        tiff[44..46].copy_from_slice(&2u16.to_be_bytes());
        tiff[46..50].copy_from_slice(&2u32.to_be_bytes());
        tiff[50..52].copy_from_slice(b"S\0");
        // 0x0002 Lat (3 rationals at 120)
        tiff[54..56].copy_from_slice(&0x0002u16.to_be_bytes());
        tiff[56..58].copy_from_slice(&5u16.to_be_bytes());
        tiff[58..62].copy_from_slice(&3u32.to_be_bytes());
        tiff[62..66].copy_from_slice(&120u32.to_be_bytes());
        // 0x0005 AltRef = 1 (below sea level)
        tiff[66..68].copy_from_slice(&0x0005u16.to_be_bytes());
        tiff[68..70].copy_from_slice(&1u16.to_be_bytes());
        tiff[70..74].copy_from_slice(&1u32.to_be_bytes());
        tiff[74] = 1;
        // 0x0006 Alt (1 rational at 160)
        tiff[78..80].copy_from_slice(&0x0006u16.to_be_bytes());
        tiff[80..82].copy_from_slice(&5u16.to_be_bytes());
        tiff[82..86].copy_from_slice(&1u32.to_be_bytes());
        tiff[86..90].copy_from_slice(&160u32.to_be_bytes());

        tiff[100..106].copy_from_slice(b"Canon\0");
        // Lat rationals: 33/1, 51/1, 36/1
        tiff[120..124].copy_from_slice(&33u32.to_be_bytes());
        tiff[124..128].copy_from_slice(&1u32.to_be_bytes());
        tiff[128..132].copy_from_slice(&51u32.to_be_bytes());
        tiff[132..136].copy_from_slice(&1u32.to_be_bytes());
        tiff[136..140].copy_from_slice(&36u32.to_be_bytes());
        tiff[140..144].copy_from_slice(&1u32.to_be_bytes());
        // Alt rational: 150/10
        tiff[160..164].copy_from_slice(&150u32.to_be_bytes());
        tiff[164..168].copy_from_slice(&10u32.to_be_bytes());

        let exif = parse_deep_exif(&tiff).expect("BE TIFF should parse");
        assert_eq!(exif.byte_order, "Big-Endian (MM)");
        assert_eq!(exif.make.as_deref(), Some("Canon"));
        assert_eq!(exif.maker_note_vendor.as_deref(), Some("Canon"));
        let gps = exif.gps.expect("GPS parsed");
        assert!((gps.lat_deg.unwrap() + 33.86).abs() < 0.001);
        assert!((gps.altitude_m.unwrap() + 15.0).abs() < 0.01);

        // Multi-byte Chinese UTF-8 immediately preceding `crs:` and `aigc:` must never panic
        let utf8_xmp = "<rdf:Description xmlns:crs=\"http://ns.adobe.com/camera-raw-settings/1.0/\" xmp:CreatorTool=\"中文测试\" crs:Version=\"15.0\" aigc:Label=\"1\">中文aigc:Custom=\"ok\"</rdf:Description>";
        let parsed = parse_structured_xmp(utf8_xmp).expect("UTF-8 XMP should parse safely");
        assert!(parsed.has_camera_raw_edits);
        assert_eq!(parsed.crs_version.as_deref(), Some("15.0"));
    }

    #[test]
    fn webp_gif_and_malformed_inputs_never_panic() {
        // WebP with EXIF + XMP chunks
        let exif = build_synthetic_exif_tiff();
        let xmp = br#"<x:xmpmeta><rdf:Description xmp:CreatorTool="WebP Studio"/></x:xmpmeta>"#;
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        body.extend_from_slice(b"EXIF");
        body.extend_from_slice(&(exif.len() as u32).to_le_bytes());
        body.extend_from_slice(&exif);
        if exif.len() % 2 == 1 {
            body.push(0);
        }
        body.extend_from_slice(b"XMP ");
        body.extend_from_slice(&(xmp.len() as u32).to_le_bytes());
        body.extend_from_slice(xmp);
        if xmp.len() % 2 == 1 {
            body.push(0);
        }
        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&(body.len() as u32).to_le_bytes());
        webp.extend_from_slice(&body);

        let wrep = inspect_container_forensics(&webp, Some("pic.webp"), None);
        assert_eq!(wrep.magic.detected_format, DetectedFileFormat::Webp);
        assert_eq!(wrep.magic.boundary.trailing_byte_count, 0);
        assert_eq!(
            wrep.exif.as_ref().unwrap().model.as_deref(),
            Some("iPhone 16 Pro")
        );
        assert_eq!(
            wrep.xmp.as_ref().unwrap().creator_tool.as_deref(),
            Some("WebP Studio")
        );

        // GIF with XMP DataXMP + Comment Extension
        let mut gif = b"GIF89a\x01\x00\x01\x00\x00\x00\x00".to_vec();
        // Comment extension
        gif.extend_from_slice(&[0x21, 0xFE, 5]);
        gif.extend_from_slice(b"hello");
        gif.push(0x00);
        // XMP application extension
        gif.extend_from_slice(&[0x21, 0xFF, 11]);
        gif.extend_from_slice(b"XMP DataXMP");
        gif.extend_from_slice(
            br#"<x:xmpmeta><rdf:Description xmp:CreatorTool="GIF Tool"/></x:xmpmeta>"#,
        );
        gif.extend_from_slice(&[0x03, 0x02, 0x01, 0x00]);
        gif.push(0x3B);

        let grep = inspect_container_forensics(&gif, Some("anim.gif"), None);
        assert_eq!(grep.magic.detected_format, DetectedFileFormat::Gif89a);
        assert_eq!(
            grep.xmp.as_ref().unwrap().creator_tool.as_deref(),
            Some("GIF Tool")
        );
        assert!(grep
            .extracted_text_blobs
            .iter()
            .any(|(k, v)| k == "GIF:Comment" && v == "hello"));

        // Malformed / truncated / cyclic inputs must never panic
        for garbage in [
            &[][..],
            &[0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x01],
            b"\x89PNG\r\n\x1A\n\xFF\xFF\xFF\xFFIHDR",
            b"II\x2A\x00\x08\x00\x00\x00\x01\x00\x69\x87\x04\x00\x01\x00\x00\x00\x08\x00\x00\x00\x08\x00\x00\x00",
            b"Photoshop 3.0\08BIM\x04\x04\xFF\xFF",
            b"RIFF\xFF\xFF\xFF\xFFWEBP",
        ] {
            let _ = inspect_container_forensics(garbage, Some("bad.bin"), None);
            let _ = parse_deep_exif(garbage);
            let _ = parse_iptc_and_8bim(garbage);
        }
    }
}
