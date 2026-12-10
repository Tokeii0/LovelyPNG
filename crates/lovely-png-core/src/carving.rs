use crate::decoder::{decode_document, paeth_predictor};
use crate::parser::compute_crc;
use crate::types::{
    ChunkType, ColorType, IhdrInfo, PngDocument, PreviewOptions, RgbaImageBuffer, PNG_SIGNATURE,
};
use flate2::bufread::GzDecoder;
use flate2::{Decompress, FlushDecompress, Status};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::io::{self, Cursor, Read, Write};

const MAX_MAIN_IDAT_INFLATE: usize = 128 * 1024 * 1024;
const MAX_CARVE_ZLIB_INFLATE: usize = 32 * 1024 * 1024;
const MAX_CARVE_BZIP2_INFLATE: usize = 32 * 1024 * 1024;
const MAX_CARVE_LZMA_INFLATE: usize = 16 * 1024 * 1024;
const MAX_CARVE_GZIP_INFLATE: usize = 32 * 1024 * 1024;
const MAX_CANDIDATE_DIM: u32 = 16_384;
const MAX_CANDIDATE_PIXELS: u64 = 64_000_000;
const MAX_STRIDE_HITS: usize = 16;
const MAX_PIXEL_CARVE_ARTIFACTS: usize = 32;

const ADAM7_X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

/// Format category of a hidden payload carved from unused `IDAT` data, non-empty `IEND`,
/// or decoded pixel buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CarvedKind {
    PngImage,
    ZlibStream,
    Bzip2Archive,
    LzmaArchive,
    GzipArchive,
    ZipArchive,
    JpegImage,
    AsciiText,
    RawBinary,
}

impl CarvedKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::PngImage => "隐藏 PNG 图像",
            Self::ZlibStream => "隐藏 Zlib 数据流",
            Self::Bzip2Archive => "BZip2 压缩流",
            Self::LzmaArchive => "LZMA 压缩流",
            Self::GzipArchive => "GZIP 压缩流",
            Self::ZipArchive => "ZIP 压缩包",
            Self::JpegImage => "隐藏 JPEG 图像",
            Self::AsciiText => "可读文本片段",
            Self::RawBinary => "原始二进制流",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::PngImage => "Embedded PNG Image",
            Self::ZlibStream => "Zlib Stream",
            Self::Bzip2Archive => "BZip2 Archive",
            Self::LzmaArchive => "LZMA Archive",
            Self::GzipArchive => "GZIP Archive",
            Self::ZipArchive => "ZIP Archive",
            Self::JpegImage => "JPEG Image",
            Self::AsciiText => "Readable ASCII Text",
            Self::RawBinary => "Raw Binary Stream",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::PngImage => "png",
            Self::ZlibStream => "zlib",
            Self::Bzip2Archive => "bz2",
            Self::LzmaArchive => "lzma",
            Self::GzipArchive => "gz",
            Self::ZipArchive => "zip",
            Self::JpegImage => "jpg",
            Self::AsciiText => "txt",
            Self::RawBinary => "bin",
        }
    }
}

/// A single carved forensic artifact recovered from hidden streams or decoded pixel layouts.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CarvedArtifact {
    pub kind: CarvedKind,
    pub source_zh: String,
    pub source_en: String,
    pub offset: usize,
    pub byte_len: usize,
    pub preview: String,
    pub data: Vec<u8>,
    pub openable_png: Option<Vec<u8>>,
}

/// Complete forensic scan report for post-zlib unused `IDAT` bytes and non-empty `IEND` payloads.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct UnusedIdatReport {
    pub unused_bytes_len: usize,
    pub first_unused_idat_index: Option<usize>,
    pub iend_payload_len: usize,
    pub iend_offset_hint: Option<usize>,
    pub iend_offset_preview: Option<String>,
    pub stride_hits: Vec<(usize, String)>,
    pub artifacts: Vec<CarvedArtifact>,
}

/// Side-channel steganography mechanism detected in `IDAT` chunk metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ChunkStegoKind {
    IdatLengthsAscii,
    IdatCrcBytesAscii,
    IdatCrcValidityBits,
}

impl ChunkStegoKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::IdatLengthsAscii => "IDAT 块长度序列编码",
            Self::IdatCrcBytesAscii => "IDAT 校验码字节编码",
            Self::IdatCrcValidityBits => "IDAT CRC 有效性比特流",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::IdatLengthsAscii => "IDAT Chunk Length Sequence",
            Self::IdatCrcBytesAscii => "IDAT Stored CRC-32 Bytes",
            Self::IdatCrcValidityBits => "IDAT CRC Validity Bitstream",
        }
    }
}

/// Decoded side-channel steganography finding extracted from `IDAT` metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChunkStegoFinding {
    pub kind: ChunkStegoKind,
    pub title_zh: String,
    pub title_en: String,
    pub decoded_text: String,
    pub confidence: f32,
    pub affected_chunks: usize,
}

// ---------------------------------------------------------------------------
// Internal I/O, Flag, Text & Compression Helpers
// ---------------------------------------------------------------------------

struct CappedWriter {
    buf: Vec<u8>,
    limit: usize,
    exceeded: bool,
}

impl CappedWriter {
    fn new(limit: usize) -> Self {
        Self {
            buf: Vec::new(),
            limit,
            exceeded: false,
        }
    }
}

impl Write for CappedWriter {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        if self.buf.len().saturating_add(data.len()) > self.limit {
            self.exceeded = true;
            return Err(io::Error::other("decompressed output exceeded safety cap"));
        }
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn read_capped<R: Read>(reader: &mut R, limit: usize) -> Result<Vec<u8>, io::Error> {
    let mut out = Vec::new();
    let mut chunk = [0u8; 16 * 1024];
    loop {
        let remaining = limit.saturating_sub(out.len());
        if remaining == 0 {
            let mut probe = [0u8; 1];
            match reader.read(&mut probe) {
                Ok(0) => break,
                Ok(_) => {
                    return Err(io::Error::other("decompressed output exceeded safety cap"));
                }
                Err(e) => return Err(e),
            }
        }
        let to_read = chunk.len().min(remaining);
        match reader.read(&mut chunk[..to_read]) {
            Ok(0) => break,
            Ok(n) => out.extend_from_slice(&chunk[..n]),
            Err(e) => return Err(e),
        }
    }
    Ok(out)
}

#[inline]
fn is_printable_ascii_byte(b: u8) -> bool {
    (0x20..=0x7E).contains(&b) || matches!(b, b'\n' | b'\r' | b'\t')
}

fn contains_flag_marker(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("ctfshow{")
        || lower.contains("flag{")
        || lower.contains("ctf{")
        || lower.contains("fl4g{")
}

fn format_hex_preview(bytes: &[u8], max_bytes: usize) -> String {
    let take = bytes.len().min(max_bytes);
    let mut s = String::with_capacity(take * 3 + 4);
    for (i, &b) in bytes[..take].iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{b:02X}"));
    }
    if bytes.len() > take {
        s.push_str(" ...");
    }
    s
}

fn make_text_or_hex_preview(bytes: &[u8], max_chars: usize) -> String {
    let trimmed = trim_padding_bytes(bytes);
    if !trimmed.is_empty() {
        if let Ok(utf8) = std::str::from_utf8(trimmed) {
            let clean = utf8.trim();
            let printable_chars = clean
                .chars()
                .filter(|c| {
                    c.is_ascii_graphic()
                        || matches!(c, ' ' | '\n' | '\r' | '\t')
                        || (!c.is_ascii() && !c.is_control())
                })
                .count();
            let total_chars = clean.chars().count();
            if total_chars >= 4 && printable_chars * 100 >= total_chars * 80 {
                let mut preview: String = clean.chars().take(max_chars).collect();
                if total_chars > max_chars {
                    preview.push_str("...");
                }
                return preview;
            }
        }
    }
    let printable = bytes
        .iter()
        .take(256)
        .filter(|&&b| is_printable_ascii_byte(b))
        .count();
    let sample_len = bytes.len().min(256);
    if sample_len >= 6 && printable * 100 >= sample_len * 75 {
        let s: String = bytes
            .iter()
            .take(max_chars)
            .map(|&b| {
                if (0x20..=0x7E).contains(&b) {
                    b as char
                } else if matches!(b, b'\n' | b'\r' | b'\t') {
                    ' '
                } else {
                    '.'
                }
            })
            .collect();
        return s.trim().to_string();
    }
    format!("Hex: {}", format_hex_preview(bytes, 24))
}

fn trim_padding_bytes(bytes: &[u8]) -> &[u8] {
    let start = bytes
        .iter()
        .position(|&b| b != 0x00 && b != 0xFF)
        .unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|&b| b != 0x00 && b != 0xFF)
        .map(|i| i + 1)
        .unwrap_or(start);
    if start <= end {
        &bytes[start..end]
    } else {
        &[]
    }
}

fn has_valid_zlib_header(bytes: &[u8]) -> bool {
    if bytes.len() < 2 {
        return false;
    }
    let cmf = bytes[0];
    let flg = bytes[1];
    (cmf & 0x0F) == 8
        && (cmf >> 4) <= 7
        && (((cmf as u16) << 8) | (flg as u16)).is_multiple_of(31)
        && (flg & 0x20) == 0
}

/// Inflates a single RFC 1950 zlib stream starting at `slice[0]`, returning `(inflated, consumed_in)`
/// ONLY when `Status::StreamEnd` (valid Adler-32 checksum) is cleanly reached within `max_out`.
fn inflate_zlib_exact(slice: &[u8], max_out: usize) -> Option<(Vec<u8>, usize)> {
    if slice.len() < 6 || !has_valid_zlib_header(slice) {
        return None;
    }
    let mut decomp = Decompress::new(true);
    let mut in_pos = 0usize;
    let mut out = Vec::new();
    let mut scratch = [0u8; 32 * 1024];

    loop {
        let before_in = decomp.total_in();
        let before_out = decomp.total_out();
        let res = decomp.decompress(&slice[in_pos..], &mut scratch, FlushDecompress::None);
        let consumed = (decomp.total_in() - before_in) as usize;
        let produced = (decomp.total_out() - before_out) as usize;
        in_pos += consumed;

        if out.len().saturating_add(produced) > max_out {
            return None;
        }
        if produced > 0 {
            out.extend_from_slice(&scratch[..produced]);
        }

        match res {
            Ok(Status::StreamEnd) => return Some((out, decomp.total_in() as usize)),
            Ok(Status::Ok | Status::BufError) => {
                if consumed == 0 && produced == 0 {
                    return None;
                }
            }
            Err(_) => return None,
        }
    }
}

/// Extracts a valid PNG image starting at `buf[start..]` if `buf[start..]` begins with
/// `\x89PNG\r\n\x1a\n` and parses cleanly with a valid `IHDR`.
fn extract_png_at(buf: &[u8], start: usize) -> Option<(Vec<u8>, usize)> {
    if start + 20 > buf.len() || &buf[start..start + 8] != PNG_SIGNATURE.as_slice() {
        return None;
    }
    let mut pos = start + 8;
    let mut iend_end: Option<usize> = None;
    while pos + 12 <= buf.len() {
        let len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let Some(next) = pos
            .checked_add(12)
            .and_then(|v| v.checked_add(len))
            .filter(|&e| e <= buf.len())
        else {
            break;
        };
        let tag = &buf[pos + 4..pos + 8];
        pos = next;
        if tag.eq_ignore_ascii_case(b"IEND") {
            iend_end = Some(pos);
            break;
        }
    }
    let end = iend_end?;
    let slice = &buf[start..end];
    let parsed = PngDocument::from_bytes(slice).ok()?;
    let ihdr = parsed.parse_ihdr()?;
    if ihdr.width == 0 || ihdr.height == 0 {
        return None;
    }
    Some((slice.to_vec(), end))
}

fn extract_first_png(buf: &[u8]) -> Option<Vec<u8>> {
    if buf.len() < 20 {
        return None;
    }
    let mut cursor = 0usize;
    while cursor + 20 <= buf.len() {
        let rel = buf[cursor..].windows(8).position(|w| w == PNG_SIGNATURE)?;
        let start = cursor + rel;
        if let Some((png, _)) = extract_png_at(buf, start) {
            return Some(png);
        }
        cursor = start + 8;
    }
    None
}

fn describe_png_bytes(png: &[u8]) -> String {
    if let Ok(doc) = PngDocument::from_bytes(png) {
        if let Some(ihdr) = doc.parse_ihdr() {
            return format!(
                "PNG {}x{} ({:?} {}b, {} bytes)",
                ihdr.width,
                ihdr.height,
                ihdr.color_type,
                ihdr.bit_depth,
                png.len()
            );
        }
    }
    format!("PNG ({} bytes)", png.len())
}

#[inline]
fn scanline_bytes_for(color_type: ColorType, bit_depth: u8, width: u32) -> usize {
    let bpp_bits = color_type.channels().saturating_mul(bit_depth as usize);
    (width as usize).saturating_mul(bpp_bits).div_ceil(8)
}

#[inline]
fn filter_bpp_for(color_type: ColorType, bit_depth: u8) -> usize {
    let bpp_bits = color_type.channels().saturating_mul(bit_depth as usize);
    bpp_bits.div_ceil(8).max(1)
}

fn expected_raw_len_for(ihdr: &IhdrInfo) -> Option<usize> {
    if ihdr.width == 0 || ihdr.height == 0 || !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return None;
    }
    if !ihdr.is_interlaced() {
        let stride = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, ihdr.width).checked_add(1)?;
        (ihdr.height as usize).checked_mul(stride)
    } else {
        let mut sum = 0usize;
        for pass in 0..7 {
            if ihdr.width <= ADAM7_X_START[pass] || ihdr.height <= ADAM7_Y_START[pass] {
                continue;
            }
            let pass_w = (ihdr.width - ADAM7_X_START[pass]).div_ceil(ADAM7_X_STEP[pass]);
            let pass_h = (ihdr.height - ADAM7_Y_START[pass]).div_ceil(ADAM7_Y_STEP[pass]);
            let stride = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, pass_w).checked_add(1)?;
            let pass_bytes = (pass_h as usize).checked_mul(stride)?;
            sum = sum.checked_add(pass_bytes)?;
        }
        Some(sum)
    }
}

fn all_valid_filter_rows(raw: &[u8], stride: usize, rows: usize) -> bool {
    for y in 0..rows {
        let off = y * stride;
        if off >= raw.len() || raw[off] > 4 {
            return false;
        }
    }
    true
}

fn unfilter_row_simple(filter: u8, src: &[u8], prev: &[u8], dst: &mut [u8], bpp: usize) {
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(left);
            }
        }
        2 => {
            for i in 0..src.len() {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
        }
        3 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                dst[i] = src[i].wrapping_add(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..src.len() {
                let left = if i >= bpp { dst[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                dst[i] = src[i].wrapping_add(paeth_predictor(left, up, up_left));
            }
        }
        _ => dst.copy_from_slice(src),
    }
}

/// Lightweight spatial continuity score for ranking inner-zlib scanline dimension candidates.
fn quick_scanline_coherence(
    raw: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    bit_depth: u8,
) -> f32 {
    let row_len = scanline_bytes_for(color_type, bit_depth, width);
    let stride = row_len + 1;
    let bpp = filter_bpp_for(color_type, bit_depth);
    let h = (height as usize).min(raw.len() / stride);
    if h == 0 || row_len == 0 {
        return 0.0;
    }

    let sample_step_y = (h / 48).max(1);
    let sample_cols = row_len.min(192);
    let col_step = (row_len / sample_cols.max(1)).max(1);

    let mut prev = vec![0u8; row_len];
    let mut curr = vec![0u8; row_len];
    let mut diff_sum: u64 = 0;
    let mut diff_cnt: u64 = 0;

    let max_rows_to_unfilter = if h.saturating_mul(row_len) <= 4 * 1024 * 1024 {
        h
    } else {
        h.min(64)
    };

    for y in 0..max_rows_to_unfilter {
        let off = y * stride;
        let filter = raw[off];
        let src = &raw[off + 1..off + 1 + row_len];
        unfilter_row_simple(filter, src, &prev, &mut curr, bpp);
        if y > 0 && y.is_multiple_of(sample_step_y) {
            let mut c = 0usize;
            while c < row_len {
                diff_sum += prev[c].abs_diff(curr[c]) as u64;
                diff_cnt += 1;
                c += col_step;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let mean_diff = if diff_cnt > 0 {
        diff_sum as f32 / diff_cnt as f32
    } else {
        64.0
    };
    let continuity = (100.0 * (1.0 - (mean_diff / 128.0)).clamp(0.0, 1.0)).clamp(0.0, 100.0);
    let aspect = (width.max(height) as f32) / (width.min(height).max(1) as f32);
    let aspect_factor = if aspect <= 6.0 {
        1.0
    } else if aspect <= 12.0 {
        0.85
    } else {
        0.5
    };
    continuity * aspect_factor
}

fn build_png_bytes_from_idat(
    template_doc: &PngDocument,
    ihdr: IhdrInfo,
    zlib_idat: &[u8],
) -> Option<Vec<u8>> {
    let mut out = PngDocument::new_empty();
    out.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec())
        .ok()?;
    let mut insert_idx = 1usize;

    // Copy PLTE/tRNS from cover document when color type matches (essential for Indexed PNGs).
    let template_ct = template_doc.parse_ihdr().map(|i| i.color_type);
    if ihdr.color_type == ColorType::Indexed {
        if let Some(plte) = template_doc.first_chunk(ChunkType::PLTE) {
            out.insert_chunk(insert_idx, ChunkType::PLTE, plte.data.clone())
                .ok()?;
            insert_idx += 1;
        } else {
            return None;
        }
    }
    if template_ct == Some(ihdr.color_type) {
        if let Some(trns) = template_doc.first_chunk(ChunkType::TRNS) {
            out.insert_chunk(insert_idx, ChunkType::TRNS, trns.data.clone())
                .ok()?;
            insert_idx += 1;
        }
    }

    out.insert_chunk(insert_idx, ChunkType::IDAT, zlib_idat.to_vec())
        .ok()?;
    out.insert_chunk(insert_idx + 1, ChunkType::IEND, Vec::new())
        .ok()?;

    // Confirm our reconstructed PNG decodes cleanly without panicking or failing.
    decode_document(&out, &PreviewOptions::default()).ok()?;
    Some(out.to_bytes())
}

/// Checks if an inflated inner zlib stream represents a valid PNG scanline stream (first testing
/// the cover document's own `IHDR` dimensions, then solving divisors + filter-byte checks).
fn reconstruct_png_from_raw_scanlines(
    doc: &PngDocument,
    raw: &[u8],
    zlib_bytes: &[u8],
) -> Option<(Vec<u8>, IhdrInfo)> {
    if raw.len() < 4 {
        return None;
    }

    // 1. Fast exact match against cover PNG's own IHDR (solves misc12 immediately!).
    if let Some(ihdr) = doc.parse_ihdr() {
        if expected_raw_len_for(&ihdr) == Some(raw.len()) {
            let filters_ok = if ihdr.is_interlaced() {
                raw[0] <= 4
            } else {
                let stride = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, ihdr.width) + 1;
                all_valid_filter_rows(raw, stride, ihdr.height as usize)
            };
            if filters_ok {
                if let Some(png) = build_png_bytes_from_idat(doc, ihdr, zlib_bytes) {
                    return Some((png, ihdr));
                }
            }
        }
    }

    // 2. Fallback: solve_dimensions_from_idat-style divisor + filter-byte check!
    if raw[0] > 4 || raw.len() < 8 {
        return None;
    }

    let cover_ihdr = doc.parse_ihdr();
    let has_plte = doc.first_chunk(ChunkType::PLTE).is_some();
    let mut modes: Vec<(ColorType, u8)> = Vec::new();
    if let Some(ih) = cover_ihdr {
        if ih.color_type.is_valid_bit_depth(ih.bit_depth) {
            modes.push((ih.color_type, ih.bit_depth));
        }
    }
    for m in [
        // 8-bit standard modes
        (ColorType::Rgb, 8u8),
        (ColorType::Rgba, 8u8),
        (ColorType::Grayscale, 8u8),
        (ColorType::GrayscaleAlpha, 8u8),
        (ColorType::Indexed, 8u8),
        // 16-bit modes
        (ColorType::Rgb, 16u8),
        (ColorType::Rgba, 16u8),
        (ColorType::Grayscale, 16u8),
        (ColorType::GrayscaleAlpha, 16u8),
        // Sub-8-bit (1, 2, 4-bit) grayscale & indexed modes
        (ColorType::Grayscale, 4u8),
        (ColorType::Grayscale, 2u8),
        (ColorType::Grayscale, 1u8),
        (ColorType::Indexed, 4u8),
        (ColorType::Indexed, 2u8),
        (ColorType::Indexed, 1u8),
    ] {
        if m.0 == ColorType::Indexed && !has_plte {
            continue;
        }
        if !modes.contains(&m) {
            modes.push(m);
        }
    }

    let total_len = raw.len();
    let max_h = MAX_CANDIDATE_DIM.min(total_len as u32) as usize;

    // Precompute valid (height, stride) divisors once (filter bytes are independent of color_type/bit_depth).
    let mut valid_layouts: Vec<(u32, usize)> = Vec::new();
    let mut d = 1usize;
    while d.saturating_mul(d) <= total_len {
        if total_len.is_multiple_of(d) {
            for h_u in [d, total_len / d] {
                if (2..=max_h).contains(&h_u) {
                    let stride = total_len / h_u;
                    if stride >= 2 && all_valid_filter_rows(raw, stride, h_u) {
                        valid_layouts.push((h_u as u32, stride));
                    }
                }
            }
        }
        d += 1;
    }
    valid_layouts.sort_unstable();
    valid_layouts.dedup();

    if valid_layouts.is_empty() {
        return None;
    }

    let mut best: Option<(f32, IhdrInfo)> = None;

    for &(ct, bd) in &modes {
        let bpp_bits = ct.channels() * (bd as usize);
        if bpp_bits == 0 {
            continue;
        }

        for &(h, stride) in &valid_layouts {
            let row_payload = stride - 1;
            let mut candidate_widths = [0u32; 2];
            let mut cand_count = 0usize;

            if bpp_bits < 8 {
                let pixels_per_byte = 8 / bpp_bits;
                let w_full = row_payload.saturating_mul(pixels_per_byte);
                if let Some(ch) = cover_ihdr {
                    if ch.width >= 2
                        && ch.width <= MAX_CANDIDATE_DIM
                        && scanline_bytes_for(ct, bd, ch.width) == row_payload
                        && (ch.width as usize) != w_full
                    {
                        candidate_widths[cand_count] = ch.width;
                        cand_count += 1;
                    }
                }
                if (2..=MAX_CANDIDATE_DIM as usize).contains(&w_full) {
                    candidate_widths[cand_count] = w_full as u32;
                    cand_count += 1;
                }
            } else {
                let bpp_bytes = bpp_bits / 8;
                if !row_payload.is_multiple_of(bpp_bytes) {
                    continue;
                }
                let w_u = row_payload / bpp_bytes;
                if !(2..=MAX_CANDIDATE_DIM as usize).contains(&w_u) {
                    continue;
                }
                candidate_widths[0] = w_u as u32;
                cand_count = 1;
            }

            for &w in &candidate_widths[..cand_count] {
                if (w as u64).saturating_mul(h as u64) > MAX_CANDIDATE_PIXELS {
                    continue;
                }

                let mut score = quick_scanline_coherence(raw, w, h, ct, bd);
                if let Some(ch) = cover_ihdr {
                    if ct == ch.color_type && bd == ch.bit_depth {
                        score += 8.0;
                    }
                    if w == ch.width || h == ch.height {
                        score += 6.0;
                    }
                }
                let cand_ihdr = IhdrInfo {
                    width: w,
                    height: h,
                    bit_depth: bd,
                    color_type: ct,
                    compression: 0,
                    filter: 0,
                    interlace: 0,
                };
                if best.is_none_or(|(bs, _)| score > bs) {
                    best = Some((score, cand_ihdr));
                }
            }
        }
    }

    let (_, ihdr) = best?;
    let png = build_png_bytes_from_idat(doc, ihdr, zlib_bytes)?;
    Some((png, ihdr))
}

fn range_overlaps_any(ranges: &[(usize, usize)], pos: usize) -> bool {
    ranges.iter().any(|&(s, e)| pos >= s && pos < e)
}

/// Scans `buf` for single-member GZIP stream starting at `pos`.
/// Returns `(compressed_len, inflated_bytes, optional_filename)`.
fn try_carve_gzip_at(buf: &[u8], pos: usize) -> Option<(usize, Vec<u8>, Option<String>)> {
    if pos + 18 > buf.len() {
        return None;
    }
    if buf[pos] != 0x1F || buf[pos + 1] != 0x8B || buf[pos + 2] != 0x08 {
        return None;
    }
    // RFC 1952: top 3 flag bits are reserved and must be 0.
    if (buf[pos + 3] & 0xE0) != 0 {
        return None;
    }

    let mut decoder = GzDecoder::new(Cursor::new(&buf[pos..]));
    let filename = decoder
        .header()
        .and_then(|h| h.filename())
        .and_then(|f| std::str::from_utf8(f).ok())
        .map(str::to_string);

    let inflated = read_capped(&mut decoder, MAX_CARVE_GZIP_INFLATE).ok()?;
    if inflated.is_empty() {
        return None;
    }
    let consumed = decoder.into_inner().position() as usize;
    if consumed < 18 || pos + consumed > buf.len() {
        return None;
    }
    Some((consumed, inflated, filename))
}

/// Attempts pure-Rust BZip2 decompression starting at `buf[pos..]`.
/// Returns `Some(decompressed)` if valid and non-empty.
fn try_decompress_bzip2_at(buf: &[u8], pos: usize) -> Option<Vec<u8>> {
    if pos + 14 > buf.len() {
        return None;
    }
    if &buf[pos..pos + 3] != b"BZh" || !(b'1'..=b'9').contains(&buf[pos + 3]) {
        return None;
    }
    let mut reader = bzip2_rs::DecoderReader::new(&buf[pos..]);
    let out = read_capped(&mut reader, MAX_CARVE_BZIP2_INFLATE).ok()?;
    if out.is_empty() {
        return None;
    }
    Some(out)
}

fn has_bzip2_block_magic(buf: &[u8], pos: usize) -> bool {
    pos + 10 <= buf.len()
        && &buf[pos..pos + 3] == b"BZh"
        && (b'1'..=b'9').contains(&buf[pos + 3])
        && (&buf[pos + 4..pos + 10] == b"1AY&SY"
            || buf[pos + 4..pos + 10] == [0x17, 0x72, 0x45, 0x38, 0x50, 0x90])
}

/// Attempts pure-Rust LZMA decompression starting at `buf[pos..]`.
/// Returns `Some((consumed_in, decompressed))` if valid and non-empty.
fn try_decompress_lzma_at(buf: &[u8], pos: usize) -> Option<(usize, Vec<u8>)> {
    if pos + 14 > buf.len() {
        return None;
    }
    if buf[pos] != 0x5D || buf[pos + 1] != 0x00 || buf[pos + 2] != 0x00 {
        return None;
    }
    let dict_size = u32::from_le_bytes([buf[pos + 1], buf[pos + 2], buf[pos + 3], buf[pos + 4]]);
    if !(4096..=64 * 1024 * 1024).contains(&dict_size) {
        return None;
    }
    let unpacked_size = u64::from_le_bytes([
        buf[pos + 5],
        buf[pos + 6],
        buf[pos + 7],
        buf[pos + 8],
        buf[pos + 9],
        buf[pos + 10],
        buf[pos + 11],
        buf[pos + 12],
    ]);
    if unpacked_size != u64::MAX && (unpacked_size == 0 || unpacked_size > MAX_CARVE_LZMA_INFLATE as u64) {
        return None;
    }

    let mut cursor = Cursor::new(&buf[pos..]);
    let mut writer = CappedWriter::new(MAX_CARVE_LZMA_INFLATE);
    let opts = lzma_rs::decompress::Options {
        unpacked_size: lzma_rs::decompress::UnpackedSize::ReadFromHeader,
        memlimit: Some(MAX_CARVE_LZMA_INFLATE),
        allow_incomplete: false,
    };
    lzma_rs::lzma_decompress_with_options(&mut cursor, &mut writer, &opts).ok()?;
    if writer.exceeded || writer.buf.is_empty() {
        return None;
    }
    let consumed = (cursor.position() as usize).max(14).min(buf.len() - pos);
    Some((consumed, writer.buf))
}

/// Validates a ZIP local file header at `buf[pos..]` and returns `(end_offset, filename)`.
fn try_carve_zip_at(buf: &[u8], pos: usize) -> Option<(usize, String)> {
    if pos + 30 > buf.len() || &buf[pos..pos + 4] != b"PK\x03\x04" {
        return None;
    }
    let method = u16::from_le_bytes([buf[pos + 8], buf[pos + 9]]);
    if method != 0 && method != 8 {
        return None;
    }
    let name_len = u16::from_le_bytes([buf[pos + 26], buf[pos + 27]]) as usize;
    if name_len == 0 || name_len > 256 || pos + 30 + name_len > buf.len() {
        return None;
    }
    let name_bytes = &buf[pos + 30..pos + 30 + name_len];
    let name = std::str::from_utf8(name_bytes).ok()?;
    if !name
        .chars()
        .all(|c| !c.is_control() && (c.is_ascii_graphic() || c == ' ' || !c.is_ascii()))
    {
        return None;
    }

    // Locate End of Central Directory (PK\x05\x06) after start if present.
    let mut end = buf.len();
    if let Some(rel) = buf[pos + 30..].windows(4).position(|w| w == b"PK\x05\x06") {
        let eocd = pos + 30 + rel;
        if eocd + 22 <= buf.len() {
            let comment_len = u16::from_le_bytes([buf[eocd + 20], buf[eocd + 21]]) as usize;
            end = (eocd + 22 + comment_len).min(buf.len());
        }
    }
    Some((end, name.to_string()))
}

fn try_carve_jpeg_at(buf: &[u8], pos: usize) -> Option<usize> {
    if pos + 12 > buf.len() || buf[pos] != 0xFF || buf[pos + 1] != 0xD8 || buf[pos + 2] != 0xFF {
        return None;
    }
    let marker = buf[pos + 3];
    if !matches!(marker, 0xE0..=0xEF | 0xDB | 0xC0 | 0xC4 | 0xFE) {
        return None;
    }
    // Require EOI (FF D9) to avoid accidental 4-byte matches in compressed noise.
    let rel_eoi = buf[pos + 4..].windows(2).position(|w| w == [0xFF, 0xD9])?;
    let end = pos + 4 + rel_eoi + 2;
    if end - pos < 16 {
        return None;
    }
    Some(end)
}

fn scan_stride_hits(data: &[u8]) -> Vec<(usize, String)> {
    let mut hits: Vec<(usize, String, bool)> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    for stride in 1..=8usize {
        for phase in 0..stride {
            let mut run = String::new();
            let flush_run = |run: &mut String,
                             hits: &mut Vec<(usize, String, bool)>,
                             seen: &mut HashSet<String>| {
                if !run.is_empty() {
                    let trimmed = run.trim();
                    let is_flag = contains_flag_marker(trimmed);
                    let distinct = trimmed.bytes().collect::<HashSet<u8>>().len();
                    if (is_flag && trimmed.len() >= 6) || (trimmed.len() >= 16 && distinct >= 4) {
                        let candidate = if trimmed.len() > 256 {
                            trimmed[..256].to_string()
                        } else {
                            trimmed.to_string()
                        };
                        if seen.insert(candidate.clone()) {
                            hits.push((stride, candidate, is_flag));
                        }
                    }
                    run.clear();
                }
            };

            let mut idx = phase;
            while idx < data.len() {
                let b = data[idx];
                if (0x20..=0x7E).contains(&b) {
                    run.push(b as char);
                } else {
                    flush_run(&mut run, &mut hits, &mut seen);
                }
                idx += stride;
            }
            flush_run(&mut run, &mut hits, &mut seen);
        }
    }

    hits.sort_by(|a, b| {
        b.2.cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| b.1.len().cmp(&a.1.len()))
    });
    hits.truncate(MAX_STRIDE_HITS);
    hits.into_iter().map(|(s, text, _)| (s, text)).collect()
}

fn extract_leading_printable_run(slice: &[u8], stride: usize) -> String {
    let mut out = String::new();
    let mut idx = 0usize;
    while idx < slice.len() && out.len() < 160 {
        let b = slice[idx];
        if (0x20..=0x7E).contains(&b) {
            out.push(b as char);
        } else {
            break;
        }
        idx += stride;
    }
    out
}

// ---------------------------------------------------------------------------
// P0-1 — Unused IDAT Post-Zlib & Non-Empty IEND Carver
// ---------------------------------------------------------------------------

/// Inspects concatenated `IDAT` chunks for hidden post-zlib bytes beyond `Status::StreamEnd`
/// and inspects non-empty `IEND` chunks (including big-endian file-offset hints such as `misc13`).
///
/// Automatically carves and recovers:
/// - Inner RFC 1950 zlib streams (reconstructing hidden PNG scanline images like `misc12`)
/// - Embedded BZip2 (`BZh` -> `misc17`), LZMA (`5D 00 00` -> `misc16`), GZIP, ZIP, PNG, JPEG
/// - Stride-`1..=8` printable ASCII & flag runs (`misc13`)
/// - Non-empty `IEND` 2B/4B big-endian file offset pointers (`misc13`)
pub fn scan_idat_unused_and_iend(doc: &PngDocument) -> UnusedIdatReport {
    let mut report = UnusedIdatReport::default();

    // 1. Collect IDAT chunks (case-insensitive) and track per-chunk byte ranges.
    let mut all_idat = Vec::new();
    let mut idat_ranges: Vec<(usize, usize, usize)> = Vec::new();
    let mut idat_ordinal = 0usize;
    for chunk in &doc.chunks {
        if chunk.chunk_type.0.eq_ignore_ascii_case(b"IDAT") {
            let start = all_idat.len();
            all_idat.extend_from_slice(&chunk.data);
            let end = all_idat.len();
            idat_ranges.push((idat_ordinal, start, end));
            idat_ordinal += 1;
        }
    }

    // 2. Decompress primary zlib stream until Status::StreamEnd to isolate trailing unused IDAT bytes.
    if doc.first_chunk(ChunkType::CGBI).is_none() && all_idat.len() >= 6 && has_valid_zlib_header(&all_idat) {
        let mut decomp = Decompress::new(true);
        let mut in_pos = 0usize;
        let mut total_out = 0usize;
        let mut scratch = [0u8; 64 * 1024];
        let mut reached_stream_end = false;

        loop {
            let before_in = decomp.total_in();
            let before_out = decomp.total_out();
            let res = decomp.decompress(&all_idat[in_pos..], &mut scratch, FlushDecompress::None);
            let consumed = (decomp.total_in() - before_in) as usize;
            let produced = (decomp.total_out() - before_out) as usize;
            in_pos += consumed;
            total_out = total_out.saturating_add(produced);

            if total_out > MAX_MAIN_IDAT_INFLATE {
                break;
            }
            match res {
                Ok(Status::StreamEnd) => {
                    reached_stream_end = true;
                    break;
                }
                Ok(Status::Ok | Status::BufError) => {
                    if consumed == 0 && produced == 0 {
                        break;
                    }
                }
                Err(_) => break,
            }
        }

        if reached_stream_end {
            let consumed_total = decomp.total_in() as usize;
            if consumed_total < all_idat.len() {
                let unused = &all_idat[consumed_total..];
                report.unused_bytes_len = unused.len();
                report.first_unused_idat_index = idat_ranges
                    .iter()
                    .find(|&&(_, _, end)| end > consumed_total)
                    .map(|&(ord, _, _)| ord);

                let mut claimed_ranges: Vec<(usize, usize)> = Vec::new();

                // 2a. Embedded PNG images directly inside unused IDAT bytes.
                let mut cursor = 0usize;
                while cursor + 20 <= unused.len() {
                    let Some(rel) = unused[cursor..].windows(8).position(|w| w == PNG_SIGNATURE)
                    else {
                        break;
                    };
                    let pos = cursor + rel;
                    if let Some((png, end)) = extract_png_at(unused, pos) {
                        let preview = describe_png_bytes(&png);
                        report.artifacts.push(CarvedArtifact {
                            kind: CarvedKind::PngImage,
                            source_zh: format!("IDAT 尾部未使用流 @{pos}"),
                            source_en: format!("Unused IDAT stream @{pos}"),
                            offset: pos,
                            byte_len: png.len(),
                            preview,
                            data: png.clone(),
                            openable_png: Some(png),
                        });
                        claimed_ranges.push((pos, end));
                        cursor = end;
                    } else {
                        cursor = pos + 8;
                    }
                }

                // 2b. BZip2 archives (`BZh` + '1'..='9', e.g. misc17).
                let mut pos = 0usize;
                while pos + 10 <= unused.len() {
                    if range_overlaps_any(&claimed_ranges, pos) {
                        pos += 1;
                        continue;
                    }
                    if &unused[pos..pos + 3] == b"BZh" && (b'1'..=b'9').contains(&unused[pos + 3]) {
                        let has_magic = has_bzip2_block_magic(unused, pos);
                        let decomp_res = try_decompress_bzip2_at(unused, pos);
                        if decomp_res.is_some() || has_magic {
                            let stream_data = unused[pos..].to_vec();
                            let (preview, openable_png) = match decomp_res {
                                Some(inflated) => {
                                    let inner_png = extract_first_png(&inflated);
                                    let prev = if let Some(ref png) = inner_png {
                                        format!("BZip2 -> {}", describe_png_bytes(png))
                                    } else {
                                        format!(
                                            "BZip2 ({}B -> {}B): {}",
                                            stream_data.len(),
                                            inflated.len(),
                                            make_text_or_hex_preview(&inflated, 120)
                                        )
                                    };
                                    (prev, inner_png)
                                }
                                None => (
                                    format!(
                                        "BZip2 stream ({} bytes, decompression failed)",
                                        stream_data.len()
                                    ),
                                    None,
                                ),
                            };
                            let byte_len = stream_data.len();
                            report.artifacts.push(CarvedArtifact {
                                kind: CarvedKind::Bzip2Archive,
                                source_zh: format!("IDAT 尾部未使用流 @{pos} (BZip2)"),
                                source_en: format!("Unused IDAT stream @{pos} (BZip2)"),
                                offset: pos,
                                byte_len,
                                preview,
                                data: stream_data,
                                openable_png,
                            });
                            claimed_ranges.push((pos, unused.len()));
                            break;
                        }
                    }
                    pos += 1;
                }

                // 2c. LZMA archives (`5D 00 00`, e.g. misc16).
                let mut pos = 0usize;
                while pos + 14 <= unused.len() {
                    if range_overlaps_any(&claimed_ranges, pos) {
                        pos += 1;
                        continue;
                    }
                    if unused[pos] == 0x5D && unused[pos + 1] == 0x00 && unused[pos + 2] == 0x00 {
                        if let Some((consumed, inflated)) = try_decompress_lzma_at(unused, pos) {
                            let stream_data = unused[pos..pos + consumed].to_vec();
                            let inner_png = extract_first_png(&inflated);
                            let preview = if let Some(ref png) = inner_png {
                                format!("LZMA -> {}", describe_png_bytes(png))
                            } else {
                                make_text_or_hex_preview(&inflated, 160)
                            };
                            report.artifacts.push(CarvedArtifact {
                                kind: CarvedKind::LzmaArchive,
                                source_zh: format!("IDAT 尾部未使用流 @{pos} (LZMA)"),
                                source_en: format!("Unused IDAT stream @{pos} (LZMA)"),
                                offset: pos,
                                byte_len: stream_data.len(),
                                preview,
                                data: stream_data,
                                openable_png: inner_png,
                            });
                            claimed_ranges.push((pos, pos + consumed));
                            pos += consumed;
                            continue;
                        }
                    }
                    pos += 1;
                }

                // 2d. GZIP archives (`1F 8B 08`).
                let mut pos = 0usize;
                while pos + 18 <= unused.len() {
                    if range_overlaps_any(&claimed_ranges, pos) {
                        pos += 1;
                        continue;
                    }
                    if unused[pos] == 0x1F && unused[pos + 1] == 0x8B && unused[pos + 2] == 0x08 {
                        if let Some((gz_len, inflated, fname)) = try_carve_gzip_at(unused, pos) {
                            let inner_png = extract_first_png(&inflated);
                            let name_part = fname
                                .as_deref()
                                .map(|n| format!("[{n}] "))
                                .unwrap_or_default();
                            let preview = if let Some(ref png) = inner_png {
                                format!("GZIP {name_part}-> {}", describe_png_bytes(png))
                            } else {
                                format!(
                                    "GZIP {name_part}({}B): {}",
                                    inflated.len(),
                                    make_text_or_hex_preview(&inflated, 120)
                                )
                            };
                            report.artifacts.push(CarvedArtifact {
                                kind: CarvedKind::GzipArchive,
                                source_zh: format!("IDAT 尾部未使用流 @{pos} (GZIP)"),
                                source_en: format!("Unused IDAT stream @{pos} (GZIP)"),
                                offset: pos,
                                byte_len: gz_len,
                                preview,
                                data: unused[pos..pos + gz_len].to_vec(),
                                openable_png: inner_png,
                            });
                            claimed_ranges.push((pos, pos + gz_len));
                            pos += gz_len;
                            continue;
                        }
                    }
                    pos += 1;
                }

                // 2e. ZIP archives (`PK\x03\x04`).
                let mut pos = 0usize;
                while pos + 30 <= unused.len() {
                    if range_overlaps_any(&claimed_ranges, pos) {
                        pos += 1;
                        continue;
                    }
                    if &unused[pos..pos + 4] == b"PK\x03\x04" {
                        if let Some((end, fname)) = try_carve_zip_at(unused, pos) {
                            let slice = unused[pos..end].to_vec();
                            report.artifacts.push(CarvedArtifact {
                                kind: CarvedKind::ZipArchive,
                                source_zh: format!("IDAT 尾部未使用流 @{pos} (ZIP)"),
                                source_en: format!("Unused IDAT stream @{pos} (ZIP)"),
                                offset: pos,
                                byte_len: slice.len(),
                                preview: format!("ZIP archive entry: {fname} ({} bytes)", slice.len()),
                                data: slice,
                                openable_png: None,
                            });
                            claimed_ranges.push((pos, end));
                            pos = end;
                            continue;
                        }
                    }
                    pos += 1;
                }

                // 2f. JPEG images (`FF D8 FF`).
                let mut pos = 0usize;
                while pos + 16 <= unused.len() {
                    if range_overlaps_any(&claimed_ranges, pos) {
                        pos += 1;
                        continue;
                    }
                    if unused[pos] == 0xFF && unused[pos + 1] == 0xD8 && unused[pos + 2] == 0xFF {
                        if let Some(end) = try_carve_jpeg_at(unused, pos) {
                            let slice = unused[pos..end].to_vec();
                            report.artifacts.push(CarvedArtifact {
                                kind: CarvedKind::JpegImage,
                                source_zh: format!("IDAT 尾部未使用流 @{pos} (JPEG)"),
                                source_en: format!("Unused IDAT stream @{pos} (JPEG)"),
                                offset: pos,
                                byte_len: slice.len(),
                                preview: format!("JPEG image ({} bytes)", slice.len()),
                                data: slice,
                                openable_png: None,
                            });
                            claimed_ranges.push((pos, end));
                            pos = end;
                            continue;
                        }
                    }
                    pos += 1;
                }

                // 2g. Inner RFC 1950 Zlib streams + hidden PNG scanline recovery (e.g. misc12).
                let mut pos = 0usize;
                while pos + 6 <= unused.len() {
                    if range_overlaps_any(&claimed_ranges, pos) {
                        pos += 1;
                        continue;
                    }
                    let is_common_zlib = unused[pos] == 0x78
                        && matches!(unused[pos + 1], 0x01 | 0x5E | 0x9C | 0xDA);
                    if is_common_zlib || has_valid_zlib_header(&unused[pos..]) {
                        if let Some((inflated, consumed_in)) =
                            inflate_zlib_exact(&unused[pos..], MAX_CARVE_ZLIB_INFLATE)
                        {
                            if inflated.len() >= 4 && consumed_in >= 6 {
                                let zlib_slice = &unused[pos..pos + consumed_in];
                                let (openable_png, preview) =
                                    if let Some(inner_png) = extract_first_png(&inflated) {
                                        let desc = format!(
                                            "Zlib -> {}",
                                            describe_png_bytes(&inner_png)
                                        );
                                        (Some(inner_png), desc)
                                    } else if let Some((rebuilt_png, ihdr)) =
                                        reconstruct_png_from_raw_scanlines(doc, &inflated, zlib_slice)
                                    {
                                        let desc = format!(
                                            "Recovered hidden PNG {}x{} ({:?} {}b, {}B scanlines)",
                                            ihdr.width,
                                            ihdr.height,
                                            ihdr.color_type,
                                            ihdr.bit_depth,
                                            inflated.len()
                                        );
                                        (Some(rebuilt_png), desc)
                                    } else {
                                        (
                                            None,
                                            format!(
                                                "Zlib ({consumed_in}B -> {}B): {}",
                                                inflated.len(),
                                                make_text_or_hex_preview(&inflated, 120)
                                            ),
                                        )
                                    };

                                report.artifacts.push(CarvedArtifact {
                                    kind: CarvedKind::ZlibStream,
                                    source_zh: format!("IDAT 尾部未使用流 @{pos} (Zlib)"),
                                    source_en: format!("Unused IDAT stream @{pos} (Zlib)"),
                                    offset: pos,
                                    byte_len: consumed_in,
                                    preview,
                                    data: zlib_slice.to_vec(),
                                    openable_png,
                                });
                                claimed_ranges.push((pos, pos + consumed_in));
                                pos += consumed_in;
                                continue;
                            }
                        }
                    }
                    pos += 1;
                }

                // 2h. Stride-1..=8 printable ASCII & flag scanner (e.g. misc13).
                report.stride_hits = scan_stride_hits(unused);

                // 2i. If unused bytes exist but no binary archive/image was carved, surface raw/text artifact.
                if report.artifacts.is_empty() {
                    let stride1_text = report
                        .stride_hits
                        .iter()
                        .find(|(s, _)| *s == 1)
                        .map(|(_, t)| t.clone());
                    if let Some(text) = stride1_text {
                        report.artifacts.push(CarvedArtifact {
                            kind: CarvedKind::AsciiText,
                            source_zh: "IDAT 尾部未使用流 (文本)".to_string(),
                            source_en: "Unused IDAT stream (ASCII)".to_string(),
                            offset: 0,
                            byte_len: unused.len(),
                            preview: text,
                            data: unused.to_vec(),
                            openable_png: None,
                        });
                    } else {
                        let preview = if let Some((s, hit)) = report.stride_hits.first() {
                            format!("Stride-{s} hit: {hit}")
                        } else {
                            make_text_or_hex_preview(unused, 120)
                        };
                        report.artifacts.push(CarvedArtifact {
                            kind: CarvedKind::RawBinary,
                            source_zh: "IDAT 尾部未使用原始流".to_string(),
                            source_en: "Unused IDAT raw stream".to_string(),
                            offset: 0,
                            byte_len: unused.len(),
                            preview,
                            data: unused.to_vec(),
                            openable_png: None,
                        });
                    }
                }
            }
        }
    }

    // 3. Non-empty IEND payload analysis (e.g. misc13: 2-byte big-endian offset 0x0DE1 = 3553).
    if let Some(iend) = doc
        .chunks
        .iter()
        .find(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IEND"))
    {
        if !iend.data.is_empty() {
            report.iend_payload_len = iend.data.len();

            if iend.data.len() == 2 || iend.data.len() == 4 {
                let candidate_offset = if iend.data.len() == 2 {
                    u16::from_be_bytes([iend.data[0], iend.data[1]]) as usize
                } else {
                    u32::from_be_bytes([iend.data[0], iend.data[1], iend.data[2], iend.data[3]])
                        as usize
                };
                let raw_file = doc.to_bytes();
                if candidate_offset < raw_file.len() {
                    report.iend_offset_hint = Some(candidate_offset);
                    let slice = &raw_file[candidate_offset..raw_file.len().min(candidate_offset + 256)];
                    let s1 = extract_leading_printable_run(slice, 1);
                    let s2 = extract_leading_printable_run(slice, 2);

                    let preview = if contains_flag_marker(&s1) || s1.len() >= 12 {
                        format!("@0x{candidate_offset:04X} ({candidate_offset}): {s1}")
                    } else if contains_flag_marker(&s2) || s2.len() >= 8 {
                        format!("@0x{candidate_offset:04X} ({candidate_offset}) [stride=2]: {s2}")
                    } else {
                        format!(
                            "@0x{candidate_offset:04X} ({candidate_offset}): {}",
                            make_text_or_hex_preview(slice, 80)
                        )
                    };
                    report.iend_offset_preview = Some(preview);
                }
            } else if iend.data.len() >= 6 {
                let inner_png = extract_first_png(&iend.data);
                let kind = if inner_png.is_some() {
                    CarvedKind::PngImage
                } else if iend
                    .data
                    .iter()
                    .filter(|&&b| is_printable_ascii_byte(b))
                    .count()
                    * 100
                    >= iend.data.len() * 75
                {
                    CarvedKind::AsciiText
                } else {
                    CarvedKind::RawBinary
                };
                let preview = if let Some(ref png) = inner_png {
                    describe_png_bytes(png)
                } else {
                    make_text_or_hex_preview(&iend.data, 120)
                };
                report.artifacts.push(CarvedArtifact {
                    kind,
                    source_zh: "非空 IEND 块负载".to_string(),
                    source_en: "Non-empty IEND payload".to_string(),
                    offset: iend.original_offset,
                    byte_len: iend.data.len(),
                    preview,
                    data: iend.data.clone(),
                    openable_png: inner_png,
                });
            }
        }
    }

    report
}

// ---------------------------------------------------------------------------
// P0-2 — Chunk Metadata Side-Channel Stego Scanner (misc42, 43, 44)
// ---------------------------------------------------------------------------

/// Scores a candidate decoded byte sequence for readable UTF-8/ASCII text or CTF flags.
/// Returns `Some((cleaned_text, confidence_0_to_1))` if it passes strict anti-false-positive checks.
fn score_side_channel_bytes(
    raw: &[u8],
    min_printable_ratio: f32,
    min_len_no_flag: usize,
    require_alnum_hint: bool,
) -> Option<(String, f32)> {
    if raw.is_empty() {
        return None;
    }

    // Strip NUL bytes (common 4-byte CRC padding) and leading/trailing 0xFF padding bytes.
    let no_nul: Vec<u8> = raw.iter().copied().filter(|&b| b != 0x00).collect();
    if no_nul.is_empty() {
        return None;
    }
    let trimmed = trim_padding_bytes(&no_nul);
    if trimmed.is_empty() {
        return None;
    }
    // Reject if stripping 0x00/0xFF discarded almost the entire stream.
    if trimmed.len() * 4 < raw.len() && !contains_flag_marker(&String::from_utf8_lossy(trimmed)) {
        return None;
    }

    let ascii_printable = trimmed
        .iter()
        .filter(|&&b| is_printable_ascii_byte(b))
        .count();
    let ascii_ratio = ascii_printable as f32 / trimmed.len() as f32;
    let alnum_count = trimmed
        .iter()
        .filter(|&&b| b.is_ascii_alphanumeric() || matches!(b, b'{' | b'}' | b'_' | b'-'))
        .count();
    let alnum_ratio = alnum_count as f32 / trimmed.len() as f32;

    // 1. Valid UTF-8 path (handles Chinese + ASCII flags cleanly, e.g. misc42 "嘿嘿1ctfshow{...}", misc43 "哇哦.ctfshow{...}").
    if let Ok(utf8) = std::str::from_utf8(trimmed) {
        let total_chars = utf8.chars().count();
        let printable_chars = utf8
            .chars()
            .filter(|c| {
                c.is_ascii_graphic()
                    || matches!(c, ' ' | '\n' | '\r' | '\t')
                    || (!c.is_ascii() && !c.is_control())
            })
            .count();
        let char_ratio = if total_chars > 0 {
            printable_chars as f32 / total_chars as f32
        } else {
            0.0
        };
        let has_flag = contains_flag_marker(utf8);
        let distinct_chars = utf8.chars().collect::<HashSet<char>>().len();

        if has_flag && char_ratio >= 0.75 && total_chars >= 6 {
            let conf = (0.90 + 0.10 * char_ratio).clamp(0.0, 1.0);
            return Some((utf8.to_string(), conf));
        }

        if total_chars >= min_len_no_flag
            && distinct_chars >= 4
            && char_ratio >= min_printable_ratio
            && (ascii_ratio >= 0.65 || (char_ratio >= 0.98 && !utf8.chars().any(|c| c.is_control())))
            && (!require_alnum_hint || alnum_ratio >= 0.50)
        {
            let conf = (0.55 + 0.40 * char_ratio).clamp(0.0, 0.95);
            return Some((utf8.to_string(), conf));
        }
    }

    // 2. Partial/mixed ASCII fallback (e.g. a few non-UTF-8 prefix/suffix bytes around a flag).
    let lossy = String::from_utf8_lossy(trimmed);
    let has_flag = contains_flag_marker(&lossy);
    let distinct_bytes = trimmed.iter().copied().collect::<HashSet<u8>>().len();

    if has_flag && ascii_ratio >= 0.70 {
        let cleaned: String = trimmed
            .iter()
            .filter(|&&b| is_printable_ascii_byte(b))
            .map(|&b| b as char)
            .collect();
        let conf = (0.85 + 0.12 * ascii_ratio).clamp(0.0, 0.99);
        return Some((cleaned, conf));
    }

    if trimmed.len() >= min_len_no_flag
        && distinct_bytes >= 4
        && ascii_ratio >= min_printable_ratio
        && (!require_alnum_hint || alnum_ratio >= 0.50)
    {
        let cleaned: String = trimmed
            .iter()
            .map(|&b| {
                if is_printable_ascii_byte(b) {
                    b as char
                } else {
                    '.'
                }
            })
            .collect();
        let conf = (0.50 + 0.40 * ascii_ratio).clamp(0.0, 0.92);
        return Some((cleaned, conf));
    }

    None
}

/// Scans `IDAT` chunk sequences for metadata side-channel steganography:
/// 1. `IDAT` chunk lengths encoding UTF-8/ASCII bytes (`misc42`)
/// 2. Stored `IDAT` CRC-32 checksum bytes (BE/LE) encoding UTF-8/ASCII (`misc43`)
/// 3. `IDAT` CRC validity bitstream (`OK=1/BAD=0` or inverted, MSB/LSB, bit offset `0..8`) (`misc44`)
pub fn scan_chunk_metadata_stego(doc: &PngDocument) -> Vec<ChunkStegoFinding> {
    let mut findings = Vec::new();
    let idats: Vec<_> = doc
        .chunks
        .iter()
        .filter(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IDAT"))
        .collect();

    if idats.is_empty() {
        return findings;
    }

    // 1. IDAT Length Sequence (misc42).
    if idats.len() >= 8 {
        let small_bytes: Vec<u8> = idats
            .iter()
            .filter_map(|c| {
                let len = c.data.len();
                (1..=255).contains(&len).then_some(len as u8)
            })
            .collect();
        if small_bytes.len() >= 8 && small_bytes.len() * 4 >= idats.len() * 3 {
            if let Some((text, conf)) = score_side_channel_bytes(&small_bytes, 0.75, 8, false) {
                findings.push(ChunkStegoFinding {
                    kind: ChunkStegoKind::IdatLengthsAscii,
                    title_zh: format!(
                        "IDAT 块长度序列隐藏文本（{} 个 IDAT 块）",
                        small_bytes.len()
                    ),
                    title_en: format!(
                        "IDAT Chunk Length Sequence ({} IDAT chunks)",
                        small_bytes.len()
                    ),
                    decoded_text: text,
                    confidence: conf,
                    affected_chunks: small_bytes.len(),
                });
            }
        }
    }

    // Precompute actual CRC validity for every IDAT chunk.
    let validity: Vec<bool> = idats
        .iter()
        .map(|c| c.crc_valid && c.crc == compute_crc(&c.chunk_type.0, &c.data))
        .collect();
    let valid_count = validity.iter().filter(|&&v| v).count();
    let invalid_count = validity.len() - valid_count;

    // 2. Stored CRC-32 Byte Stream (misc43).
    if invalid_count >= 3 {
        let bad_crcs: Vec<u32> = idats
            .iter()
            .zip(validity.iter())
            .filter_map(|(c, &ok)| (!ok).then_some(c.crc))
            .collect();
        let all_crcs: Vec<u32> = idats.iter().map(|c| c.crc).collect();

        let mut candidates: Vec<(Vec<u8>, usize, &str, &str)> = Vec::new();
        let bad_be: Vec<u8> = bad_crcs.iter().flat_map(|c| c.to_be_bytes()).collect();
        let bad_le: Vec<u8> = bad_crcs.iter().flat_map(|c| c.to_le_bytes()).collect();
        candidates.push((bad_be, bad_crcs.len(), "异常 IDAT CRC 大端字节流", "Bad IDAT CRC Big-Endian"));
        candidates.push((bad_le, bad_crcs.len(), "异常 IDAT CRC 小端字节流", "Bad IDAT CRC Little-Endian"));

        if all_crcs.len() != bad_crcs.len() {
            let all_be: Vec<u8> = all_crcs.iter().flat_map(|c| c.to_be_bytes()).collect();
            let all_le: Vec<u8> = all_crcs.iter().flat_map(|c| c.to_le_bytes()).collect();
            candidates.push((all_be, all_crcs.len(), "全部 IDAT CRC 大端字节流", "All IDAT CRC Big-Endian"));
            candidates.push((all_le, all_crcs.len(), "全部 IDAT CRC 小端字节流", "All IDAT CRC Little-Endian"));
        }

        let mut best: Option<(f32, String, usize, &str, &str)> = None;
        for (bytes, count, label_zh, label_en) in candidates {
            if let Some((text, conf)) = score_side_channel_bytes(&bytes, 0.75, 10, false) {
                let better = match &best {
                    None => true,
                    Some((bc, bt, _, _, _)) => {
                        let flag_new = contains_flag_marker(&text);
                        let flag_old = contains_flag_marker(bt);
                        (flag_new && !flag_old) || (flag_new == flag_old && conf > *bc)
                    }
                };
                if better {
                    best = Some((conf, text, count, label_zh, label_en));
                }
            }
        }

        if let Some((conf, text, count, label_zh, label_en)) = best {
            findings.push(ChunkStegoFinding {
                kind: ChunkStegoKind::IdatCrcBytesAscii,
                title_zh: format!("{label_zh}（{count} 个块）"),
                title_en: format!("{label_en} ({count} chunks)"),
                decoded_text: text,
                confidence: conf,
                affected_chunks: count,
            });
        }
    }

    // 3. CRC Validity Bitstream (misc44).
    if validity.len() >= 16 && valid_count >= 4 && invalid_count >= 4 {
        let mut best: Option<(f32, String, bool, bool, usize)> = None;

        for ok_is_one in [true, false] {
            for msb_first in [true, false] {
                for bit_offset in 0..8usize {
                    if bit_offset + 8 > validity.len() {
                        continue;
                    }
                    let slice = &validity[bit_offset..];
                    let byte_count = slice.len() / 8;
                    if byte_count < 2 {
                        continue;
                    }
                    let mut packed = Vec::with_capacity(byte_count);
                    for chunk in slice.chunks_exact(8) {
                        let mut byte = 0u8;
                        for (bit_idx, &is_ok) in chunk.iter().enumerate() {
                            let bit = u8::from(if ok_is_one { is_ok } else { !is_ok });
                            if msb_first {
                                byte = (byte << 1) | bit;
                            } else {
                                byte |= bit << bit_idx;
                            }
                        }
                        packed.push(byte);
                    }

                    if let Some((text, conf)) =
                        score_side_channel_bytes(&packed, 0.80, 8, true)
                    {
                        let better = match &best {
                            None => true,
                            Some((bc, bt, _, _, _)) => {
                                let flag_new = contains_flag_marker(&text);
                                let flag_old = contains_flag_marker(bt);
                                (flag_new && !flag_old)
                                    || (flag_new == flag_old
                                        && (conf > *bc
                                            || ((conf - *bc).abs() < 0.001
                                                && text.len() > bt.len())))
                            }
                        };
                        if better {
                            best = Some((conf, text, ok_is_one, msb_first, bit_offset));
                        }
                    }
                }
            }
        }

        if let Some((conf, text, ok_is_one, msb_first, bit_offset)) = best {
            let pol = if ok_is_one { "OK=1/BAD=0" } else { "OK=0/BAD=1" };
            let ord = if msb_first { "MSB" } else { "LSB" };
            findings.push(ChunkStegoFinding {
                kind: ChunkStegoKind::IdatCrcValidityBits,
                title_zh: format!(
                    "IDAT CRC 有效性比特流（{pol}, {ord}, 偏移 {bit_offset}, 共 {} 块）",
                    validity.len()
                ),
                title_en: format!(
                    "IDAT CRC Validity Bitstream ({pol}, {ord}, shift {bit_offset}, {} chunks)",
                    validity.len()
                ),
                decoded_text: text,
                confidence: conf,
                affected_chunks: validity.len(),
            });
        }
    }

    findings
}

// ---------------------------------------------------------------------------
// P1-5 — Decoded Pixel-Buffer Signature Carver (misc45)
// ---------------------------------------------------------------------------

fn build_pixel_layout(
    img: &RgbaImageBuffer,
    bgr: bool,
    bottom_up: bool,
    bmp_pad4: bool,
) -> Vec<u8> {
    let w = img.width as usize;
    let h = img.height as usize;
    let row_bytes = w.saturating_mul(3);
    let pad = if bmp_pad4 {
        (4 - (row_bytes % 4)) % 4
    } else {
        0
    };
    let mut out = Vec::with_capacity(h.saturating_mul(row_bytes + pad));

    for row_i in 0..h {
        let y = if bottom_up { h - 1 - row_i } else { row_i };
        let row_start = y * w * 4;
        let row = &img.pixels[row_start..row_start + w * 4];
        if bgr {
            for px in row.chunks_exact(4) {
                out.push(px[2]);
                out.push(px[1]);
                out.push(px[0]);
            }
        } else {
            for px in row.chunks_exact(4) {
                out.push(px[0]);
                out.push(px[1]);
                out.push(px[2]);
            }
        }
        if pad > 0 {
            out.resize(out.len() + pad, 0);
        }
    }
    out
}

fn try_extract_flag_at(buf: &[u8], pos: usize) -> Option<String> {
    let prefixes: &[&[u8]] = &[b"ctfshow{", b"flag{", b"ctf{"];
    let matched_prefix = prefixes.iter().find(|p| {
        pos + p.len() < buf.len() && buf[pos..pos + p.len()].eq_ignore_ascii_case(p)
    })?;
    let max_end = (pos + 128).min(buf.len());
    let mut end = pos + matched_prefix.len();
    while end < max_end {
        let b = buf[end];
        if b == b'}' {
            let body_len = end - (pos + matched_prefix.len());
            if body_len >= 4 {
                return std::str::from_utf8(&buf[pos..=end]).ok().map(str::to_string);
            }
            return None;
        }
        if !(0x20..=0x7E).contains(&b) {
            return None;
        }
        end += 1;
    }
    None
}

fn scan_raw_buffer_for_signatures(
    buf: &[u8],
    layout_zh: &str,
    layout_en: &str,
    seen_payloads: &mut HashSet<(CarvedKind, Vec<u8>)>,
    out: &mut Vec<CarvedArtifact>,
) {
    let mut pos = 0usize;
    let len = buf.len();

    while pos < len && out.len() < MAX_PIXEL_CARVE_ARTIFACTS {
        match buf[pos] {
            0x1F if pos + 18 <= len && buf[pos + 1] == 0x8B && buf[pos + 2] == 0x08 => {
                if let Some((gz_len, inflated, fname)) = try_carve_gzip_at(buf, pos) {
                    let gz_bytes = buf[pos..pos + gz_len].to_vec();
                    if seen_payloads.insert((CarvedKind::GzipArchive, gz_bytes.clone())) {
                        let inner_png = extract_first_png(&inflated);
                        let name_part = fname
                            .as_deref()
                            .map(|n| format!("[{n}] "))
                            .unwrap_or_default();
                        let preview = if let Some(ref png) = inner_png {
                            format!("GZIP {name_part}-> {}", describe_png_bytes(png))
                        } else {
                            format!(
                                "GZIP {name_part}({}B): {}",
                                inflated.len(),
                                make_text_or_hex_preview(&inflated, 120)
                            )
                        };
                        out.push(CarvedArtifact {
                            kind: CarvedKind::GzipArchive,
                            source_zh: format!("像素缓冲区 ({layout_zh}) @{pos}"),
                            source_en: format!("Pixel buffer ({layout_en}) @{pos}"),
                            offset: pos,
                            byte_len: gz_len,
                            preview,
                            data: gz_bytes,
                            openable_png: inner_png,
                        });
                    }
                    pos += gz_len;
                    continue;
                }
            }
            0x89 if pos + 20 <= len && &buf[pos..pos + 8] == PNG_SIGNATURE.as_slice() => {
                if let Some((png, end)) = extract_png_at(buf, pos) {
                    if seen_payloads.insert((CarvedKind::PngImage, png.clone())) {
                        let preview = describe_png_bytes(&png);
                        out.push(CarvedArtifact {
                            kind: CarvedKind::PngImage,
                            source_zh: format!("像素缓冲区 ({layout_zh}) @{pos}"),
                            source_en: format!("Pixel buffer ({layout_en}) @{pos}"),
                            offset: pos,
                            byte_len: png.len(),
                            preview,
                            data: png.clone(),
                            openable_png: Some(png),
                        });
                    }
                    pos = end;
                    continue;
                }
            }
            b'P' if pos + 30 <= len && &buf[pos..pos + 4] == b"PK\x03\x04" => {
                if let Some((end, fname)) = try_carve_zip_at(buf, pos) {
                    let zip_bytes = buf[pos..end].to_vec();
                    if seen_payloads.insert((CarvedKind::ZipArchive, zip_bytes.clone())) {
                        out.push(CarvedArtifact {
                            kind: CarvedKind::ZipArchive,
                            source_zh: format!("像素缓冲区 ({layout_zh}) @{pos}"),
                            source_en: format!("Pixel buffer ({layout_en}) @{pos}"),
                            offset: pos,
                            byte_len: zip_bytes.len(),
                            preview: format!("ZIP archive entry: {fname} ({} bytes)", zip_bytes.len()),
                            data: zip_bytes,
                            openable_png: None,
                        });
                    }
                    pos = end;
                    continue;
                }
            }
            b'B' if has_bzip2_block_magic(buf, pos) => {
                if let Some(inflated) = try_decompress_bzip2_at(buf, pos) {
                    let stream = buf[pos..].to_vec();
                    if seen_payloads.insert((CarvedKind::Bzip2Archive, inflated.clone())) {
                        let inner_png = extract_first_png(&inflated);
                        let preview = if let Some(ref png) = inner_png {
                            format!("BZip2 -> {}", describe_png_bytes(png))
                        } else {
                            format!(
                                "BZip2 ({}B): {}",
                                inflated.len(),
                                make_text_or_hex_preview(&inflated, 120)
                            )
                        };
                        out.push(CarvedArtifact {
                            kind: CarvedKind::Bzip2Archive,
                            source_zh: format!("像素缓冲区 ({layout_zh}) @{pos}"),
                            source_en: format!("Pixel buffer ({layout_en}) @{pos}"),
                            offset: pos,
                            byte_len: stream.len(),
                            preview,
                            data: stream,
                            openable_png: inner_png,
                        });
                    }
                    break;
                }
            }
            b'f' | b'F' | b'c' | b'C' => {
                if let Some(flag_str) = try_extract_flag_at(buf, pos) {
                    let flag_bytes = flag_str.as_bytes().to_vec();
                    let advance = flag_bytes.len();
                    if seen_payloads.insert((CarvedKind::AsciiText, flag_bytes.clone())) {
                        out.push(CarvedArtifact {
                            kind: CarvedKind::AsciiText,
                            source_zh: format!("像素缓冲区 ({layout_zh}) @{pos}"),
                            source_en: format!("Pixel buffer ({layout_en}) @{pos}"),
                            offset: pos,
                            byte_len: flag_bytes.len(),
                            preview: flag_str,
                            data: flag_bytes,
                            openable_png: None,
                        });
                    }
                    pos += advance;
                    continue;
                }
            }
            _ => {}
        }
        pos += 1;
    }
}

/// Scans decoded pixel buffers across standard raw pixel & 24-bit BMP layouts
/// (`RGB top-down`, `BGR top-down`, `RGB bottom-up`, `BGR bottom-up` packed & 4-byte padded)
/// for embedded `GZIP` (`misc45` `flag.png.gz`!), `PNG`, `ZIP`, `BZip2`, and `flag{`/`ctfshow{`.
pub fn carve_pixel_buffer_signatures(img: &RgbaImageBuffer) -> Vec<CarvedArtifact> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 || img.pixels.len() < w.saturating_mul(h).saturating_mul(4) {
        return Vec::new();
    }

    let mut out = Vec::new();
    let mut seen: HashSet<(CarvedKind, Vec<u8>)> = HashSet::new();

    let mut layouts: Vec<(&str, &str, bool, bool, bool)> = vec![
        ("RGB 自顶向下", "RGB top-down", false, false, false),
        ("BGR 自顶向下", "BGR top-down", true, false, false),
        ("RGB 自底向上", "RGB bottom-up", false, true, false),
        ("BGR 自底向上 (24位 BMP)", "BGR bottom-up (24-bit BMP)", true, true, false),
    ];
    if !(w.saturating_mul(3)).is_multiple_of(4) {
        layouts.push((
            "BGR 自底向上 (BMP 4字节对齐)",
            "BGR bottom-up (BMP 4-byte padded)",
            true,
            true,
            true,
        ));
    }

    for (label_zh, label_en, bgr, bottom_up, pad4) in layouts {
        let buf = build_pixel_layout(img, bgr, bottom_up, pad4);
        scan_raw_buffer_for_signatures(&buf, label_zh, label_en, &mut seen, &mut out);
        if out.len() >= MAX_PIXEL_CARVE_ARTIFACTS {
            break;
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::repair::{auto_repair_png, diagnose_png_repair, RepairIssueKind};
    use crate::samples::{generate_sample_png, list_sample_presets};
    use flate2::read::DeflateDecoder;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::path::Path;

    fn compress_zlib(raw: &[u8]) -> Vec<u8> {
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    fn compress_gzip(raw: &[u8], filename: Option<&str>) -> Vec<u8> {
        let mut builder = flate2::GzBuilder::new();
        if let Some(name) = filename {
            builder = builder.filename(name);
        }
        let mut enc = builder.write(Vec::new(), Compression::default());
        enc.write_all(raw).unwrap();
        enc.finish().unwrap()
    }

    /// Minimal pure-Rust ZIP single-PNG extractor for read-only local CTFshow smoke verification.
    fn extract_first_png_from_zip(zip_bytes: &[u8]) -> Option<Vec<u8>> {
        let mut pos = 0usize;
        while pos + 30 <= zip_bytes.len() {
            if &zip_bytes[pos..pos + 4] != b"PK\x03\x04" {
                break;
            }
            let flags = u16::from_le_bytes([zip_bytes[pos + 6], zip_bytes[pos + 7]]);
            let method = u16::from_le_bytes([zip_bytes[pos + 8], zip_bytes[pos + 9]]);
            let mut comp_size = u32::from_le_bytes([
                zip_bytes[pos + 18],
                zip_bytes[pos + 19],
                zip_bytes[pos + 20],
                zip_bytes[pos + 21],
            ]) as usize;
            let name_len = u16::from_le_bytes([zip_bytes[pos + 26], zip_bytes[pos + 27]]) as usize;
            let extra_len = u16::from_le_bytes([zip_bytes[pos + 28], zip_bytes[pos + 29]]) as usize;
            let name_start = pos + 30;
            let data_start = name_start + name_len + extra_len;
            if data_start > zip_bytes.len() {
                break;
            }
            let name = std::str::from_utf8(&zip_bytes[name_start..name_start + name_len])
                .unwrap_or("");

            // Handle data descriptor (flag bit 3) by locating next PK signature when comp_size == 0.
            if comp_size == 0 && (flags & 0x08) != 0 {
                if let Some(rel) = zip_bytes[data_start..]
                    .windows(4)
                    .position(|w| w == b"PK\x07\x08" || w == b"PK\x01\x02" || w == b"PK\x03\x04")
                {
                    comp_size = rel;
                }
            }
            let data_end = (data_start + comp_size).min(zip_bytes.len());
            let compressed = &zip_bytes[data_start..data_end];
            if name.to_ascii_lowercase().ends_with(".png") {
                return match method {
                    0 => Some(compressed.to_vec()),
                    8 => {
                        let mut dec = DeflateDecoder::new(compressed);
                        let mut out = Vec::new();
                        dec.read_to_end(&mut out).ok()?;
                        Some(out)
                    }
                    _ => None,
                };
            }
            pos = data_end;
            if (flags & 0x08) != 0 && pos + 16 <= zip_bytes.len() && &zip_bytes[pos..pos + 4] == b"PK\x07\x08" {
                pos += 16;
            }
        }
        None
    }

    fn make_rgb_doc(w: u32, h: u32, seed: u8) -> PngDocument {
        let mut raw = Vec::with_capacity((h as usize) * (w as usize * 3 + 1));
        for y in 0..h {
            raw.push(0); // filter None
            for x in 0..w {
                raw.push(((x * 7 + y * 13 + seed as u32) & 0xFF) as u8);
                raw.push(((x * 11 + y * 5 + seed as u32) & 0xFF) as u8);
                raw.push(((x * 3 + y * 17 + seed as u32) & 0xFF) as u8);
            }
        }
        let ihdr = IhdrInfo {
            width: w,
            height: h,
            bit_depth: 8,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut doc = PngDocument::new_empty();
        doc.insert_chunk(0, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        doc.insert_chunk(1, ChunkType::IDAT, compress_zlib(&raw))
            .unwrap();
        doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();
        doc
    }

    #[test]
    fn unused_idat_recovers_hidden_zlib_png_same_and_different_dims() {
        // 1. Same dimensions as cover (misc12 pattern).
        let mut cover = make_rgb_doc(32, 24, 1);
        let secret = make_rgb_doc(32, 24, 99);
        let secret_idat = secret.first_chunk(ChunkType::IDAT).unwrap().data.clone();
        let secret_dec = decode_document(&secret, &PreviewOptions::default()).unwrap();

        let mut extra = vec![0xAA, 0xBB, 0xCC, 0xDD];
        extra.extend_from_slice(&secret_idat);
        cover.insert_chunk(2, ChunkType::IDAT, extra).unwrap();

        let report = scan_idat_unused_and_iend(&cover);
        assert_eq!(report.unused_bytes_len, 4 + secret_idat.len());
        assert_eq!(report.first_unused_idat_index, Some(1));

        let zlib_art = report
            .artifacts
            .iter()
            .find(|a| a.kind == CarvedKind::ZlibStream)
            .expect("should carve inner zlib stream");
        let recovered_png = zlib_art
            .openable_png
            .as_ref()
            .expect("should reconstruct valid openable PNG");
        let recovered_doc = PngDocument::from_bytes(recovered_png).unwrap();
        let recovered_dec = decode_document(&recovered_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(recovered_dec.image, secret_dec.image);

        // 2. Different dimensions from cover -> factor solver fallback recovers valid PNG.
        let mut cover2 = make_rgb_doc(32, 24, 1);
        let secret2 = make_rgb_doc(20, 14, 77);
        let secret2_idat = secret2.first_chunk(ChunkType::IDAT).unwrap().data.clone();
        cover2.insert_chunk(2, ChunkType::IDAT, secret2_idat).unwrap();
        let report2 = scan_idat_unused_and_iend(&cover2);
        let art2 = report2
            .artifacts
            .iter()
            .find(|a| a.kind == CarvedKind::ZlibStream)
            .expect("should carve different-dim inner zlib stream");
        let png2 = art2
            .openable_png
            .as_ref()
            .expect("should solve dimensions and reconstruct valid PNG");
        let doc2 = PngDocument::from_bytes(png2).unwrap();
        assert!(decode_document(&doc2, &PreviewOptions::default()).is_ok());
    }

    #[test]
    fn unused_idat_reconstructs_non_8bit_hidden_pngs() {
        let make_doc = |ihdr: IhdrInfo, plte: Option<Vec<u8>>, seed: u8| -> PngDocument {
            let row_bytes = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, ihdr.width);
            let mut raw = Vec::with_capacity((ihdr.height as usize) * (row_bytes + 1));
            for y in 0..ihdr.height {
                raw.push(0); // filter None
                for x in 0..row_bytes {
                    raw.push(((x as u32 * 5 + y * 3 + seed as u32) & 0xFF) as u8);
                }
            }
            let mut doc = PngDocument::new_empty();
            let mut idx = 0;
            doc.insert_chunk(idx, ChunkType::IHDR, ihdr.to_bytes().to_vec())
                .unwrap();
            idx += 1;
            if let Some(p) = plte {
                doc.insert_chunk(idx, ChunkType::PLTE, p).unwrap();
                idx += 1;
            }
            doc.insert_chunk(idx, ChunkType::IDAT, compress_zlib(&raw))
                .unwrap();
            idx += 1;
            doc.insert_chunk(idx, ChunkType::IEND, Vec::new()).unwrap();
            doc
        };

        // 1. 1-bit Grayscale cover hiding a different-dimension 1-bit Grayscale PNG
        {
            let cover_ihdr = IhdrInfo {
                width: 32,
                height: 24,
                bit_depth: 1,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let secret_ihdr = IhdrInfo {
                width: 24,
                height: 14,
                ..cover_ihdr
            };
            let mut cover = make_doc(cover_ihdr, None, 1);
            let secret = make_doc(secret_ihdr, None, 77);
            let secret_idat = secret.first_chunk(ChunkType::IDAT).unwrap().data.clone();
            cover.insert_chunk(2, ChunkType::IDAT, secret_idat).unwrap();

            let rep = scan_idat_unused_and_iend(&cover);
            let art = rep
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::ZlibStream && a.openable_png.is_some())
                .expect("should reconstruct 1-bit grayscale PNG");
            let recovered = PngDocument::from_bytes(art.openable_png.as_ref().unwrap()).unwrap();
            let rec_ihdr = recovered.parse_ihdr().unwrap();
            assert_eq!(rec_ihdr.color_type, ColorType::Grayscale);
            assert_eq!(rec_ihdr.bit_depth, 1);
            assert!(decode_document(&recovered, &PreviewOptions::default()).is_ok());
        }

        // 2. 4-bit Indexed cover hiding a different-dimension 4-bit Indexed PNG
        {
            let plte: Vec<u8> = (0u8..16).flat_map(|i| [i * 17, 255 - i * 17, i * 11]).collect();
            let cover_ihdr = IhdrInfo {
                width: 32,
                height: 24,
                bit_depth: 4,
                color_type: ColorType::Indexed,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let secret_ihdr = IhdrInfo {
                width: 20,
                height: 14,
                ..cover_ihdr
            };
            let mut cover = make_doc(cover_ihdr, Some(plte.clone()), 2);
            let secret = make_doc(secret_ihdr, Some(plte), 88);
            let secret_idat = secret.first_chunk(ChunkType::IDAT).unwrap().data.clone();
            cover.insert_chunk(3, ChunkType::IDAT, secret_idat).unwrap();

            let rep = scan_idat_unused_and_iend(&cover);
            let art = rep
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::ZlibStream && a.openable_png.is_some())
                .expect("should reconstruct 4-bit indexed PNG");
            let recovered = PngDocument::from_bytes(art.openable_png.as_ref().unwrap()).unwrap();
            let rec_ihdr = recovered.parse_ihdr().unwrap();
            assert_eq!(rec_ihdr.color_type, ColorType::Indexed);
            assert_eq!(rec_ihdr.bit_depth, 4);
            assert!(decode_document(&recovered, &PreviewOptions::default()).is_ok());
        }

        // 3. 16-bit RGBA cover hiding a different-dimension 16-bit RGBA PNG
        {
            let cover_ihdr = IhdrInfo {
                width: 20,
                height: 16,
                bit_depth: 16,
                color_type: ColorType::Rgba,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let secret_ihdr = IhdrInfo {
                width: 14,
                height: 10,
                ..cover_ihdr
            };
            let mut cover = make_doc(cover_ihdr, None, 3);
            let secret = make_doc(secret_ihdr, None, 99);
            let secret_idat = secret.first_chunk(ChunkType::IDAT).unwrap().data.clone();
            cover.insert_chunk(2, ChunkType::IDAT, secret_idat).unwrap();

            let rep = scan_idat_unused_and_iend(&cover);
            let art = rep
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::ZlibStream && a.openable_png.is_some())
                .expect("should reconstruct 16-bit RGBA PNG");
            let recovered = PngDocument::from_bytes(art.openable_png.as_ref().unwrap()).unwrap();
            let rec_ihdr = recovered.parse_ihdr().unwrap();
            assert_eq!(rec_ihdr.color_type, ColorType::Rgba);
            assert_eq!(rec_ihdr.bit_depth, 16);
            assert!(decode_document(&recovered, &PreviewOptions::default()).is_ok());
        }
    }

    #[test]
    fn unused_idat_carves_lzma_gzip_and_bzip2_payloads() {
        // 1. LZMA text flag (misc16 pattern)
        {
            let mut doc = make_rgb_doc(16, 16, 2);
            let secret_msg = b"ctfshow{synthetic_lzma_test_flag_1234}\n";
            let mut lzma_bytes = Vec::new();
            lzma_rs::lzma_compress(&mut Cursor::new(secret_msg), &mut lzma_bytes).unwrap();

            let mut extra = vec![0x11, 0x22, 0x33, 0x44, 0x55];
            extra.extend_from_slice(&lzma_bytes);
            doc.insert_chunk(2, ChunkType::IDAT, extra).unwrap();

            let report = scan_idat_unused_and_iend(&doc);
            let art = report
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::LzmaArchive)
                .expect("should carve LZMA archive");
            assert!(art.preview.contains("ctfshow{synthetic_lzma_test_flag_1234}"));
            assert!(!art.data.is_empty());
        }

        // 2. GZIP wrapping a hidden PNG inside unused IDAT
        {
            let mut doc = make_rgb_doc(16, 16, 3);
            let inner = make_rgb_doc(12, 10, 55).to_bytes();
            let gz = compress_gzip(&inner, Some("inner.png"));
            let mut extra = vec![0x01, 0x02, 0x03];
            extra.extend_from_slice(&gz);
            doc.insert_chunk(2, ChunkType::IDAT, extra).unwrap();

            let report = scan_idat_unused_and_iend(&doc);
            let art = report
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::GzipArchive)
                .expect("should carve GZIP archive");
            assert_eq!(art.openable_png.as_deref(), Some(inner.as_slice()));
            assert!(art.preview.contains("inner.png"));
        }

        // 3. BZip2 header fallback preserves raw stream even if truncated
        {
            let bz2_truncated: &[u8] = &[
                0x42, 0x5A, 0x68, 0x39, 0x31, 0x41, 0x59, 0x26, 0x53, 0x59, 0xAD, 0xF7, 0xA8,
                0x52, 0x00, 0x00, 0x03, 0x55,
            ];
            let mut doc = make_rgb_doc(16, 16, 4);
            let mut extra = vec![0x99, 0x88];
            extra.extend_from_slice(bz2_truncated);
            doc.insert_chunk(2, ChunkType::IDAT, extra).unwrap();

            let report = scan_idat_unused_and_iend(&doc);
            let art = report
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::Bzip2Archive)
                .expect("should detect BZip2 header and preserve raw stream");
            assert_eq!(art.offset, 2);
            assert!(art.data.starts_with(b"BZh91AY&SY"));
        }
    }

    #[test]
    fn unused_idat_stride2_and_non_empty_iend_offset_hint() {
        let mut doc = make_rgb_doc(16, 16, 4);
        let flag = b"ctfshow{stride2_and_iend_offset_ok}";
        let mut interleaved = vec![0x85, 0xD8, 0x7D, 0x4E];
        for (i, &b) in flag.iter().enumerate() {
            interleaved.push(b);
            interleaved.push((0xA0u8).wrapping_add(i as u8));
        }
        doc.insert_chunk(2, ChunkType::IDAT, interleaved).unwrap();

        let raw_before = doc.to_bytes();
        let needle_start = raw_before
            .windows(4)
            .position(|w| w == [b'c', 0xA0, b't', 0xA1])
            .expect("interleaved flag in file bytes");

        let iend_id = doc.first_chunk(ChunkType::IEND).unwrap().id;
        let off_be = (needle_start as u16).to_be_bytes().to_vec();
        doc.replace_chunk_data(iend_id, off_be, true).unwrap();

        let report = scan_idat_unused_and_iend(&doc);
        assert_eq!(report.iend_payload_len, 2);
        assert_eq!(report.iend_offset_hint, Some(needle_start));
        assert!(
            report
                .iend_offset_preview
                .as_deref()
                .is_some_and(|p| p.contains("ctfshow{stride2_and_iend_offset_ok}")),
            "preview was {:?}",
            report.iend_offset_preview
        );
        assert!(
            report
                .stride_hits
                .iter()
                .any(|(s, t)| *s == 2 && t.contains("ctfshow{stride2_and_iend_offset_ok}")),
            "stride_hits was {:?}",
            report.stride_hits
        );
    }

    #[test]
    fn chunk_metadata_stego_detects_lengths_crc_bytes_and_crc_bits_and_guard_preserves() {
        // 1. IDAT Lengths ASCII (misc42 style)
        {
            let msg = "嘿嘿ctfshow{idat_len_stego_test}".as_bytes();
            let mut doc = make_rgb_doc(16, 16, 5);
            doc.chunks.retain(|c| c.chunk_type != ChunkType::IDAT);
            for (idx, &b) in msg.iter().enumerate() {
                doc.insert_chunk(1 + idx, ChunkType::IDAT, vec![0x42; b as usize])
                    .unwrap();
            }
            let findings = scan_chunk_metadata_stego(&doc);
            let f = findings
                .iter()
                .find(|f| f.kind == ChunkStegoKind::IdatLengthsAscii)
                .expect("should detect IDAT length ASCII stego");
            assert_eq!(f.decoded_text, "嘿嘿ctfshow{idat_len_stego_test}");
        }

        // 2. IDAT Stored CRC-32 Bytes (BE & LE) + Repair Preservation Guard (misc43 style)
        for little_endian in [false, true] {
            let msg = b"ctfshow{crc_bytes_stego_1234567}"; // 32 bytes = 8 IDAT CRCs
            let mut doc = make_rgb_doc(64, 64, 6);
            doc.split_idat_chunks(32).unwrap();
            let idat_ids: Vec<_> = doc
                .chunks_of_type(ChunkType::IDAT)
                .map(|c| c.id)
                .collect();
            assert!(idat_ids.len() >= 8);
            for (i, chunk4) in msg.chunks_exact(4).enumerate() {
                let crc_val = if little_endian {
                    u32::from_le_bytes([chunk4[0], chunk4[1], chunk4[2], chunk4[3]])
                } else {
                    u32::from_be_bytes([chunk4[0], chunk4[1], chunk4[2], chunk4[3]])
                };
                doc.set_chunk_crc(idat_ids[i], crc_val).unwrap();
            }
            doc.signature[0] = 0x00;
            doc.signature_valid = false;

            let findings = scan_chunk_metadata_stego(&doc);
            assert!(findings.iter().any(|f| {
                f.kind == ChunkStegoKind::IdatCrcBytesAscii
                    && f.decoded_text.contains("ctfshow{crc_bytes_stego_1234567}")
            }));

            let diag = diagnose_png_repair(None, &doc);
            assert!(
                diag.issues
                    .iter()
                    .any(|i| i.kind == RepairIssueKind::ChunkSideChannelStego && !i.auto_fixable),
                "diagnose must emit ChunkSideChannelStego preservation warning"
            );

            let repaired = auto_repair_png(None, &doc).unwrap();
            assert!(
                repaired.repaired_doc.signature_valid,
                "non-IDAT signature should still be repaired"
            );
            assert!(
                repaired
                    .actions
                    .iter()
                    .any(|a| a.title_en.contains("Preserved")),
                "auto_repair must log IDAT CRC preservation"
            );
            let after_findings = scan_chunk_metadata_stego(&repaired.repaired_doc);
            assert!(
                after_findings.iter().any(|f| {
                    f.kind == ChunkStegoKind::IdatCrcBytesAscii
                        && f.decoded_text.contains("ctfshow{crc_bytes_stego_1234567}")
                }),
                "auto_repair_png must preserve CRC-stego flag!"
            );
        }

        // 3. IDAT CRC Validity Bitstream (OK=1 MSB + inverted OK=0 LSB shifted) + Guard (misc44 style)
        for (ok_is_one, msb_first, shift) in [(true, true, 0usize), (false, false, 3usize)] {
            let flag = b"\xff\xffctfshow{crc_bitstream_ok}";
            let mut bits = vec![true; shift];
            for &b in flag {
                for bit_idx in 0..8 {
                    let raw_bit = if msb_first {
                        ((b >> (7 - bit_idx)) & 1) == 1
                    } else {
                        ((b >> bit_idx) & 1) == 1
                    };
                    bits.push(if ok_is_one { raw_bit } else { !raw_bit });
                }
            }

            let mut doc = make_rgb_doc(128, 64, 7);
            let orig_idat = doc.first_chunk(ChunkType::IDAT).unwrap().data.clone();
            doc.chunks.retain(|c| c.chunk_type != ChunkType::IDAT);
            let total_chunks = bits.len();
            let base = orig_idat.len() / total_chunks;
            let rem = orig_idat.len() % total_chunks;
            let mut offset = 0usize;
            for (i, &is_ok) in bits.iter().enumerate() {
                let sz = base + usize::from(i < rem);
                let slice = orig_idat[offset..offset + sz].to_vec();
                offset += sz;
                let id = doc.insert_chunk(1 + i, ChunkType::IDAT, slice).unwrap();
                if !is_ok {
                    let bad_crc = doc.chunk_by_id(id).unwrap().crc ^ 0xDEAD_BEEF;
                    doc.set_chunk_crc(id, bad_crc).unwrap();
                }
            }

            let findings = scan_chunk_metadata_stego(&doc);
            let f = findings
                .iter()
                .find(|f| f.kind == ChunkStegoKind::IdatCrcValidityBits)
                .expect("should recover CRC validity bitstream flag");
            assert!(
                f.decoded_text.contains("ctfshow{crc_bitstream_ok}"),
                "got {:?}",
                f.decoded_text
            );

            let repaired = auto_repair_png(None, &doc).unwrap();
            let after = scan_chunk_metadata_stego(&repaired.repaired_doc);
            assert!(
                after
                    .iter()
                    .any(|x| x.decoded_text.contains("ctfshow{crc_bitstream_ok}")),
                "auto_repair_png must preserve CRC-validity bitstream flag!"
            );
        }
    }

    #[test]
    fn pixel_buffer_carver_recovers_bmp_bgr_bottom_up_packed_and_padded() {
        let secret_doc = make_rgb_doc(24, 16, 42);
        let secret_png_bytes = secret_doc.to_bytes();
        let gz_bytes = compress_gzip(&secret_png_bytes, Some("flag.png"));

        // Case A: Packed width (64*3 = 192, multiple of 4)
        for (w, h) in [(64usize, 32usize), (65usize, 32usize)] {
            let row_bytes = w * 3;
            let pad = (4 - (row_bytes % 4)) % 4;
            let stride = row_bytes + pad;
            let mut bmp_bgr_bottom_up = vec![0x37u8; h * stride];
            // Embed starting at offset 0 of row 2 so padding bytes inside rows match BMP 4-byte layout
            let embed_off = stride * 2;
            // For padded width (65), zero out padding bytes if we want valid padded stream —
            // wait: in a 24-bit BMP file, the embedded payload sits across the row bytes including
            // padding positions (if pad bytes are 0 in the payload or payload fits inside row_bytes).
            // Here place payload cleanly inside packed or padded layout!
            if pad == 0 {
                bmp_bgr_bottom_up[embed_off..embed_off + gz_bytes.len()].copy_from_slice(&gz_bytes);
            } else {
                // Embed flag string inside a single row (guaranteed no pad byte inside!)
                let flag = b"ctfshow{padded_bmp_row_ok}";
                bmp_bgr_bottom_up[embed_off..embed_off + flag.len()].copy_from_slice(flag);
            }

            let mut rgba = vec![255u8; w * h * 4];
            for bmp_y in 0..h {
                let img_y = h - 1 - bmp_y;
                for x in 0..w {
                    let s = bmp_y * stride + x * 3;
                    let d = (img_y * w + x) * 4;
                    rgba[d] = bmp_bgr_bottom_up[s + 2];
                    rgba[d + 1] = bmp_bgr_bottom_up[s + 1];
                    rgba[d + 2] = bmp_bgr_bottom_up[s];
                    rgba[d + 3] = 255;
                }
            }
            let img = RgbaImageBuffer {
                width: w as u32,
                height: h as u32,
                pixels: rgba,
            };

            let carved = carve_pixel_buffer_signatures(&img);
            if pad == 0 {
                let gz_art = carved
                    .iter()
                    .find(|a| a.kind == CarvedKind::GzipArchive)
                    .expect("should carve GZIP archive from BGR bottom-up pixel layout");
                assert_eq!(gz_art.offset, embed_off);
                assert_eq!(gz_art.byte_len, gz_bytes.len());
                assert!(gz_art.preview.contains("flag.png"));
                assert_eq!(
                    gz_art.openable_png.as_deref(),
                    Some(secret_png_bytes.as_slice())
                );
            } else {
                assert!(carved.iter().any(|a| {
                    a.kind == CarvedKind::AsciiText && a.preview == "ctfshow{padded_bmp_row_ok}"
                }));
            }
        }
    }

    #[test]
    fn clean_samples_trigger_zero_false_positives() {
        for preset in list_sample_presets() {
            let doc = generate_sample_png(preset.id).unwrap();
            let report = scan_idat_unused_and_iend(&doc);
            assert_eq!(report.unused_bytes_len, 0, "preset {} unused IDAT", preset.id);
            assert_eq!(report.iend_payload_len, 0, "preset {} IEND payload", preset.id);
            assert!(report.artifacts.is_empty(), "preset {} artifacts", preset.id);
            assert!(report.stride_hits.is_empty(), "preset {} stride hits", preset.id);

            let stego = scan_chunk_metadata_stego(&doc);
            assert!(stego.is_empty(), "preset {} false chunk stego: {:?}", preset.id, stego);

            if preset.id != "corrupted_demo" {
                let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
                let pixel_hits = carve_pixel_buffer_signatures(&dec.image);
                assert!(
                    pixel_hits.is_empty(),
                    "preset {} false pixel hits: {:?}",
                    preset.id,
                    pixel_hits
                );
            }
        }

        // Uniform IDAT splitting must also produce zero chunk-stego false positives.
        let mut split_doc = generate_sample_png("studio_demo").unwrap();
        split_doc.split_idat_chunks(64).unwrap();
        assert!(scan_chunk_metadata_stego(&split_doc).is_empty());
    }

    #[test]
    fn real_ctfshow_suite_misc_12_13_16_17_42_43_44_45() {
        let base = Path::new(r"E:\LovelyPNG\ctf_challenges\ctfshow");
        if !base.exists() {
            return;
        }

        let load_zip_png = |zip_name: &str| -> PngDocument {
            let zip_bytes = std::fs::read(base.join(zip_name)).expect(zip_name);
            let png_bytes = extract_first_png_from_zip(&zip_bytes).expect("PNG inside ZIP");
            PngDocument::from_bytes(&png_bytes).expect("parse PNG")
        };

        // misc12: unused IDAT post-zlib 2nd full 900x150 RGB PNG image
        {
            let doc = load_zip_png("misc12.zip");
            let cover_dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep = scan_idat_unused_and_iend(&doc);
            assert_eq!(rep.unused_bytes_len, 7870);
            assert_eq!(rep.first_unused_idat_index, Some(6));
            let art = rep
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::ZlibStream && a.openable_png.is_some())
                .expect("misc12 inner zlib PNG");
            let inner_doc = PngDocument::from_bytes(art.openable_png.as_ref().unwrap()).unwrap();
            let inner_dec = decode_document(&inner_doc, &PreviewOptions::default()).unwrap();
            assert_eq!((inner_dec.image.width, inner_dec.image.height), (900, 150));
            assert_ne!(inner_dec.image.pixels, cover_dec.image.pixels);
        }

        // misc13: unused IDAT stride-2 + non-empty 2B IEND offset 0x0DE1 = 3553
        {
            let doc = load_zip_png("misc13.zip");
            let rep = scan_idat_unused_and_iend(&doc);
            assert_eq!(rep.unused_bytes_len, 1141);
            assert_eq!(rep.iend_payload_len, 2);
            assert_eq!(rep.iend_offset_hint, Some(3553));
            assert!(
                rep.iend_offset_preview
                    .as_deref()
                    .is_some_and(|p| p.contains("ctfshow{ae6e3ea48f518b7e42d7de6f412f839a}")),
                "misc13 iend preview: {:?}",
                rep.iend_offset_preview
            );
            assert!(
                rep.stride_hits
                    .iter()
                    .any(|(s, t)| *s == 2 && t.contains("ctfshow{ae6e3ea48f518b7e42d7de6f412f839a}")),
                "misc13 stride_hits: {:?}",
                rep.stride_hits
            );
        }

        // misc16: unused IDAT LZMA flag
        {
            let doc = load_zip_png("misc16.zip");
            let rep = scan_idat_unused_and_iend(&doc);
            assert_eq!(rep.unused_bytes_len, 544);
            let art = rep
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::LzmaArchive)
                .expect("misc16 LZMA artifact");
            assert!(
                art.preview.contains("ctfshow{a7e32f131c011290a62476ae77190b52}"),
                "misc16 LZMA preview: {}",
                art.preview
            );
        }

        // misc17: unused IDAT BZip2 inner 900x150 PNG
        {
            let doc = load_zip_png("misc17.zip");
            let rep = scan_idat_unused_and_iend(&doc);
            assert_eq!(rep.unused_bytes_len, 3544);
            let art = rep
                .artifacts
                .iter()
                .find(|a| a.kind == CarvedKind::Bzip2Archive)
                .expect("misc17 BZip2 artifact");
            let inner_png = art
                .openable_png
                .as_ref()
                .expect("misc17 BZip2 should decompress inner PNG");
            assert_eq!(inner_png.len(), 2936);
            let inner_doc = PngDocument::from_bytes(inner_png).unwrap();
            let inner_dec = decode_document(&inner_doc, &PreviewOptions::default()).unwrap();
            assert_eq!((inner_dec.image.width, inner_dec.image.height), (900, 150));
        }

        // misc42: 48 IDAT lengths -> UTF-8 flag (and no false positives)
        {
            let doc = load_zip_png("misc42.zip");
            let findings = scan_chunk_metadata_stego(&doc);
            assert_eq!(findings.len(), 1, "misc42 findings: {findings:?}");
            assert_eq!(findings[0].kind, ChunkStegoKind::IdatLengthsAscii);
            assert_eq!(
                findings[0].decoded_text,
                "嘿嘿1ctfshow{078cbd0f9c8d3f2158e70529f8913c65}"
            );
        }

        // misc43: 12 bad IDAT CRCs -> BE UTF-8 flag + Repair Preservation Guard
        {
            let doc = load_zip_png("misc43.zip");
            let findings = scan_chunk_metadata_stego(&doc);
            assert_eq!(findings.len(), 1, "misc43 findings: {findings:?}");
            assert_eq!(findings[0].kind, ChunkStegoKind::IdatCrcBytesAscii);
            assert_eq!(
                findings[0].decoded_text,
                "哇哦.ctfshow{6eb2589ffff5e390fe6b87504dbc0892}"
            );
            let diag = diagnose_png_repair(None, &doc);
            assert!(diag
                .issues
                .iter()
                .any(|i| i.kind == RepairIssueKind::ChunkSideChannelStego && !i.auto_fixable));
            let repaired = auto_repair_png(None, &doc).unwrap();
            let after = scan_chunk_metadata_stego(&repaired.repaired_doc);
            assert!(after
                .iter()
                .any(|x| x.decoded_text == "哇哦.ctfshow{6eb2589ffff5e390fe6b87504dbc0892}"));
        }

        // misc44: 344 IDAT CRC OK=1/BAD=0 bitstream -> flag + Repair Preservation Guard
        {
            let doc = load_zip_png("misc44.zip");
            let findings = scan_chunk_metadata_stego(&doc);
            assert_eq!(findings.len(), 1, "misc44 findings: {findings:?}");
            assert_eq!(findings[0].kind, ChunkStegoKind::IdatCrcValidityBits);
            assert_eq!(
                findings[0].decoded_text,
                "ctfshow{cc1af32bf96308fc1263231be783f69e}"
            );
            let diag = diagnose_png_repair(None, &doc);
            assert!(diag
                .issues
                .iter()
                .any(|i| i.kind == RepairIssueKind::ChunkSideChannelStego && !i.auto_fixable));
            let repaired = auto_repair_png(None, &doc).unwrap();
            let after = scan_chunk_metadata_stego(&repaired.repaired_doc);
            assert!(after
                .iter()
                .any(|x| x.decoded_text == "ctfshow{cc1af32bf96308fc1263231be783f69e}"));
        }

        // misc45: Decoded BGR bottom-up BMP pixel layout -> GZIP flag.png.gz -> 900x150 PNG
        {
            let doc = load_zip_png("misc45.zip");
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let carved = carve_pixel_buffer_signatures(&dec.image);
            let art = carved
                .iter()
                .find(|a| a.kind == CarvedKind::GzipArchive)
                .expect("misc45 BMP BGR bottom-up GZIP");
            assert_eq!(art.offset, 65482);
            assert!(art.preview.contains("flag.png"));
            let inner_png = art
                .openable_png
                .as_ref()
                .expect("misc45 GZIP should inflate inner flag.png");
            assert_eq!(inner_png.len(), 4717);
            let inner_doc = PngDocument::from_bytes(inner_png).unwrap();
            let inner_dec = decode_document(&inner_doc, &PreviewOptions::default()).unwrap();
            assert_eq!((inner_dec.image.width, inner_dec.image.height), (900, 150));
        }

        // Cross-check other CTFshow PNGs for zero false positives on chunk stego & pixel carving.
        for zip_name in ["misc25.zip", "misc26.zip", "misc32.zip", "misc33.zip", "misc34.zip", "misc38.zip", "misc40.zip", "misc47.zip"] {
            let doc = load_zip_png(zip_name);
            let stego = scan_chunk_metadata_stego(&doc);
            assert!(stego.is_empty(), "{zip_name} unexpected chunk stego: {stego:?}");
            let rep = scan_idat_unused_and_iend(&doc);
            assert_eq!(rep.unused_bytes_len, 0, "{zip_name} unexpected unused IDAT");
            assert_eq!(rep.iend_payload_len, 0, "{zip_name} unexpected IEND payload");
        }
        for png_name in ["misc53.png", "misc54.png", "misc55.png", "misc56.png"] {
            let bytes = std::fs::read(base.join(png_name)).expect(png_name);
            let doc = PngDocument::from_bytes(&bytes).expect(png_name);
            let stego = scan_chunk_metadata_stego(&doc);
            assert!(stego.is_empty(), "{png_name} unexpected chunk stego: {stego:?}");
            let rep = scan_idat_unused_and_iend(&doc);
            assert_eq!(rep.unused_bytes_len, 0, "{png_name} unexpected unused IDAT");
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let carved = carve_pixel_buffer_signatures(&dec.image);
            assert!(carved.is_empty(), "{png_name} unexpected pixel carve: {carved:?}");
        }
    }
}
