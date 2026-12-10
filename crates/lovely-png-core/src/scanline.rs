use crate::decoder::{paeth_predictor, FilterStrategy};
use crate::parser::compute_crc;
use crate::types::{ChunkType, ColorType, CoreError, IhdrInfo, PngDocument};
use flate2::write::ZlibEncoder;
use flate2::{Compression, Decompress, FlushDecompress, Status};
use serde::{Deserialize, Serialize};
use std::io::Write;

const MAX_SCANLINE_RAW_BYTES: usize = 128 * 1024 * 1024; // 128 MiB memory-bomb guard

const ADAM7_X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

// ---------------------------------------------------------------------------
// Public Data Structures
// ---------------------------------------------------------------------------

/// Detailed forensic and filtering metrics for a single PNG scanline row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanlineRowInfo {
    /// 0-based visual/pass scanline index across the entire inflated `IDAT` stream.
    pub row_index: usize,
    /// `None` for non-interlaced PNGs, `Some(1..=7)` for Adam7 interlaced passes.
    pub pass: Option<u8>,
    /// 0-based row index within the image (non-interlaced) or within the current Adam7 pass.
    pub pass_row: u32,
    /// Pixel width of this scanline (`ihdr.width` for non-interlaced, or Adam7 pass width).
    pub width_pixels: u32,
    /// Raw leading PNG filter byte (`0..=4` standard, or invalid `>= 5`).
    pub filter_type: u8,
    /// Raw post-filter residual payload bytes (excluding the leading filter byte).
    pub filtered_bytes: Vec<u8>,
    /// Reconstructed pre-filter raw sample bytes.
    pub unfiltered_bytes: Vec<u8>,
    /// Sum of signed byte magnitudes `(b as i8).unsigned_abs() as u64` (classic PNG filter metric).
    pub residual_abs_sum: u64,
    /// Shannon entropy (`0.0..=8.0` bits/byte) computed over `filtered_bytes`.
    pub shannon_entropy: f32,
    /// Number of distinct byte values present in `filtered_bytes`.
    pub unique_byte_count: usize,
    /// Number of unused trailing padding bits in the final byte of this scanline (`0` for >= 8-bit).
    pub padding_bit_count: u8,
    /// Actual low unused bits in the final unfiltered byte (`0` in clean PNGs; non-zero = hidden data).
    pub trailing_padding_bits: u8,
}

/// Complete scanline, filter, zlib-header, anomaly, and padding-bit report for a PNG document.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScanlineReport {
    pub width: u32,
    pub height: u32,
    pub color_type: ColorType,
    pub bit_depth: u8,
    pub interlaced: bool,
    pub bpp: usize,
    /// For non-interlaced PNGs: `1 + raw_row_bytes` (full-width reference stride for Adam7).
    pub stride_bytes: usize,
    /// Total inflated `IDAT` stream length in bytes.
    pub raw_idat_len: usize,
    /// Total concatenated compressed `IDAT` payload length in bytes.
    pub compressed_idat_len: usize,
    /// First two bytes of concatenated `IDAT` (RFC 1950 CMF/FLG), if available.
    pub zlib_header: Option<[u8; 2]>,
    /// Human-readable description of the RFC 1950 zlib CMF/FLG header.
    pub zlib_cmf_flg_desc: String,
    pub rows: Vec<ScanlineRowInfo>,
    /// Histogram of scanline filter types: indices `0..=4` + index `5` for invalid `>= 5`.
    pub filter_counts: [usize; 6],
    /// Sorted, deduplicated row indices flagged as anomalous (invalid filter, outlier filter,
    /// entropy spike > 2.5σ, or non-zero trailing padding bits).
    pub anomalous_rows: Vec<usize>,
    /// Count of scanlines carrying non-zero trailing padding bits.
    pub nonzero_padding_rows: usize,
    /// Packed bytes extracted MSB-first from all scanlines' trailing padding bits (`padding_bit_count > 0`).
    pub padding_bitstream_bytes: Vec<u8>,
    /// Printable ASCII/UTF-8 preview recovered when non-zero trailing padding bits contain readable text.
    pub padding_ascii_preview: String,
}

/// Outcome of losslessly re-encoding `IDAT` with a chosen PNG scanline filter strategy.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FilterReencodeResult {
    pub doc: PngDocument,
    pub old_idat_bytes: usize,
    pub new_idat_bytes: usize,
    pub old_filter_counts: [usize; 6],
    pub new_filter_counts: [usize; 6],
}

// ---------------------------------------------------------------------------
// Internal Helpers
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct PassLayout {
    pass: Option<u8>,
    pass_w: u32,
    pass_h: u32,
    row_bytes: usize,
}

fn parse_and_validate_ihdr(doc: &PngDocument) -> Result<IhdrInfo, CoreError> {
    let ihdr_chunk = doc
        .first_chunk(ChunkType::IHDR)
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;
    if ihdr.width == 0 || ihdr.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Dimensions must be non-zero, got {}x{}",
            ihdr.width, ihdr.height
        )));
    }
    if !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return Err(CoreError::InvalidIhdr(format!(
            "Unsupported bit depth {} for color type {:?}",
            ihdr.bit_depth, ihdr.color_type
        )));
    }
    if ihdr.compression != 0 || ihdr.filter != 0 || ihdr.interlace > 1 {
        return Err(CoreError::InvalidIhdr(format!(
            "Unsupported IHDR flags (compression={}, filter={}, interlace={})",
            ihdr.compression, ihdr.filter, ihdr.interlace
        )));
    }
    Ok(ihdr)
}

fn build_pass_layouts(ihdr: &IhdrInfo) -> Result<(Vec<PassLayout>, usize), CoreError> {
    let mut layouts = Vec::new();
    let mut total_bytes = 0usize;

    if !ihdr.is_interlaced() {
        let row_bytes = ihdr.scanline_byte_len(ihdr.width);
        let stride = row_bytes.checked_add(1).ok_or(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        })?;
        total_bytes = (ihdr.height as usize)
            .checked_mul(stride)
            .ok_or(CoreError::ImageTooLarge {
                width: ihdr.width,
                height: ihdr.height,
            })?;
        layouts.push(PassLayout {
            pass: None,
            pass_w: ihdr.width,
            pass_h: ihdr.height,
            row_bytes,
        });
    } else {
        for pass_idx in 0..7 {
            let x_start = ADAM7_X_START[pass_idx];
            let y_start = ADAM7_Y_START[pass_idx];
            if ihdr.width <= x_start || ihdr.height <= y_start {
                continue;
            }
            let pass_w = (ihdr.width - x_start).div_ceil(ADAM7_X_STEP[pass_idx]);
            let pass_h = (ihdr.height - y_start).div_ceil(ADAM7_Y_STEP[pass_idx]);
            let row_bytes = ihdr.scanline_byte_len(pass_w);
            let stride = row_bytes.checked_add(1).ok_or(CoreError::ImageTooLarge {
                width: ihdr.width,
                height: ihdr.height,
            })?;
            let pass_bytes = (pass_h as usize)
                .checked_mul(stride)
                .ok_or(CoreError::ImageTooLarge {
                    width: ihdr.width,
                    height: ihdr.height,
                })?;
            total_bytes = total_bytes
                .checked_add(pass_bytes)
                .ok_or(CoreError::ImageTooLarge {
                    width: ihdr.width,
                    height: ihdr.height,
                })?;
            layouts.push(PassLayout {
                pass: Some((pass_idx + 1) as u8),
                pass_w,
                pass_h,
                row_bytes,
            });
        }
    }

    if total_bytes > MAX_SCANLINE_RAW_BYTES {
        return Err(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        });
    }

    Ok((layouts, total_bytes))
}

fn collect_idat_payload(doc: &PngDocument) -> Result<Vec<u8>, CoreError> {
    let mut slices: Vec<&[u8]> = Vec::new();
    let mut total = 0usize;
    for chunk in &doc.chunks {
        if chunk.chunk_type == ChunkType::IEND {
            break;
        }
        if chunk.chunk_type == ChunkType::IDAT {
            slices.push(&chunk.data);
            total = total.saturating_add(chunk.data.len());
        }
    }
    if slices.is_empty() {
        return Err(CoreError::MissingIdat);
    }
    let mut out = Vec::with_capacity(total);
    for s in slices {
        out.extend_from_slice(s);
    }
    Ok(out)
}

fn replace_doc_idat(doc: &PngDocument, new_idat: Vec<u8>) -> Result<PngDocument, CoreError> {
    let mut out = doc.clone();
    let mut first_idat_idx: Option<usize> = None;
    for (idx, chunk) in out.chunks.iter().enumerate() {
        if chunk.chunk_type == ChunkType::IEND {
            break;
        }
        if chunk.chunk_type == ChunkType::IDAT {
            first_idat_idx = Some(idx);
            break;
        }
    }
    let first_idx = first_idat_idx.ok_or(CoreError::MissingIdat)?;

    let new_crc = compute_crc(&ChunkType::IDAT.0, &new_idat);
    out.chunks[first_idx].data = new_idat;
    out.chunks[first_idx].crc = new_crc;
    out.chunks[first_idx].crc_valid = true;

    let mut seen_first = false;
    let mut seen_iend = false;
    out.chunks.retain(|chunk| {
        if chunk.chunk_type == ChunkType::IEND {
            seen_iend = true;
            return true;
        }
        if !seen_iend && chunk.chunk_type == ChunkType::IDAT {
            if !seen_first {
                seen_first = true;
                true
            } else {
                false
            }
        } else {
            true
        }
    });

    Ok(out)
}

fn inflate_idat_capped(compressed: &[u8]) -> Result<Vec<u8>, CoreError> {
    if compressed.is_empty() {
        return Err(CoreError::DecompressionFailed(
            "IDAT payload is empty".to_string(),
        ));
    }
    let mut decomp = Decompress::new(true);
    let mut out = Vec::new();
    let mut in_pos = 0usize;
    let mut scratch = [0u8; 32 * 1024];

    loop {
        let before_in = decomp.total_in();
        let before_out = decomp.total_out();
        let status = decomp
            .decompress(&compressed[in_pos..], &mut scratch, FlushDecompress::None)
            .map_err(|e| CoreError::DecompressionFailed(e.to_string()))?;
        let consumed = (decomp.total_in() - before_in) as usize;
        let produced = (decomp.total_out() - before_out) as usize;
        in_pos = in_pos.saturating_add(consumed);

        if out.len().saturating_add(produced) > MAX_SCANLINE_RAW_BYTES {
            return Err(CoreError::DecompressionFailed(format!(
                "Inflated IDAT stream exceeded {} MiB safety limit",
                MAX_SCANLINE_RAW_BYTES / (1024 * 1024)
            )));
        }
        if produced > 0 {
            out.extend_from_slice(&scratch[..produced]);
        }

        match status {
            Status::StreamEnd => break,
            Status::Ok | Status::BufError => {
                if consumed == 0 && produced == 0 {
                    return Err(CoreError::DecompressionFailed(
                        "Zlib stream truncated before StreamEnd".to_string(),
                    ));
                }
            }
        }
    }

    Ok(out)
}

fn compress_zlib(raw: &[u8], compression_level: u32) -> Result<Vec<u8>, CoreError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(compression_level.clamp(1, 9)));
    encoder
        .write_all(raw)
        .map_err(|e| CoreError::CompressionFailed(e.to_string()))?;
    encoder
        .finish()
        .map_err(|e| CoreError::CompressionFailed(e.to_string()))
}

fn describe_zlib_header(header: Option<[u8; 2]>) -> String {
    let Some([cmf, flg]) = header else {
        return "Missing or truncated zlib header (< 2 bytes)".to_string();
    };
    let cm = cmf & 0x0F;
    let cinfo = cmf >> 4;
    let fcheck_ok = (((cmf as u16) << 8) | (flg as u16)).is_multiple_of(31);
    let fdict = (flg & 0x20) != 0;
    let flevel = (flg >> 6) & 0x03;

    let method_str = if cm == 8 { "Deflate" } else { "Unknown" };
    let window_str = if cm == 8 && cinfo <= 7 {
        let win_bytes = 1usize << (cinfo as usize + 8);
        if win_bytes >= 1024 {
            format!("{} KiB window", win_bytes / 1024)
        } else {
            format!("{win_bytes} B window")
        }
    } else {
        format!("invalid CINFO={cinfo}")
    };
    let level_str = match flevel {
        0 => "Fastest",
        1 => "Fast",
        2 => "Default",
        _ => "Maximum",
    };
    let dict_str = if fdict { ", FDICT" } else { "" };
    let check_str = if fcheck_ok {
        "FCHECK OK"
    } else {
        "FCHECK BAD"
    };
    format!(
        "CMF=0x{cmf:02X} FLG=0x{flg:02X} ({method_str}, {window_str}, {level_str} level{dict_str}, {check_str})"
    )
}

#[inline]
fn padding_bit_count_for(ihdr: &IhdrInfo, width_pixels: u32) -> u8 {
    if ihdr.bit_depth >= 8 {
        return 0;
    }
    let used_bits = (width_pixels as usize).saturating_mul(ihdr.bits_per_pixel());
    ((8 - (used_bits % 8)) % 8) as u8
}

#[inline]
fn unfilter_row_tolerant(filter: u8, src: &[u8], prev: &[u8], dst: &mut [u8], bpp: usize) {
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

#[inline]
fn filter_row_exact(filter: u8, cur: &[u8], prev: &[u8], bpp: usize, out: &mut [u8]) {
    match filter {
        0 => out.copy_from_slice(cur),
        1 => {
            for i in 0..cur.len() {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                out[i] = cur[i].wrapping_sub(left);
            }
        }
        2 => {
            for i in 0..cur.len() {
                out[i] = cur[i].wrapping_sub(prev[i]);
            }
        }
        3 => {
            for i in 0..cur.len() {
                let left = if i >= bpp { cur[i - bpp] as u16 } else { 0 };
                let up = prev[i] as u16;
                out[i] = cur[i].wrapping_sub(((left + up) >> 1) as u8);
            }
        }
        4 => {
            for i in 0..cur.len() {
                let left = if i >= bpp { cur[i - bpp] } else { 0 };
                let up = prev[i];
                let up_left = if i >= bpp { prev[i - bpp] } else { 0 };
                out[i] = cur[i].wrapping_sub(paeth_predictor(left, up, up_left));
            }
        }
        _ => out.copy_from_slice(cur),
    }
}

#[inline]
fn filter_bucket(filter_type: u8) -> usize {
    if filter_type <= 4 {
        filter_type as usize
    } else {
        5
    }
}

fn scanline_stats(filtered: &[u8]) -> (u64, f32, usize) {
    if filtered.is_empty() {
        return (0, 0.0, 0);
    }
    let mut counts = [0usize; 256];
    let mut residual_abs_sum = 0u64;
    for &b in filtered {
        counts[b as usize] += 1;
        residual_abs_sum += (b as i8).unsigned_abs() as u64;
    }
    let total = filtered.len() as f64;
    let mut entropy = 0.0f64;
    let mut unique = 0usize;
    for &c in &counts {
        if c > 0 {
            unique += 1;
            let p = c as f64 / total;
            entropy -= p * p.log2();
        }
    }
    let shannon = (entropy as f32).clamp(0.0, 8.0);
    (residual_abs_sum, shannon, unique)
}

fn pack_bits_msb(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len().div_ceil(8));
    let mut acc = 0u8;
    let mut acc_bits = 0u8;
    for &bit in bits {
        acc = (acc << 1) | (bit & 1);
        acc_bits += 1;
        if acc_bits == 8 {
            out.push(acc);
            acc = 0;
            acc_bits = 0;
        }
    }
    if acc_bits > 0 && acc != 0 {
        out.push(acc << (8 - acc_bits));
    }
    out
}

fn try_extract_readable_text(bytes: &[u8], min_run: usize) -> Option<String> {
    if bytes.is_empty() {
        return None;
    }
    let start = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
    let end = bytes
        .iter()
        .rposition(|&b| b != 0)
        .map(|i| i + 1)
        .unwrap_or(start);
    let trimmed = if start <= end {
        &bytes[start..end]
    } else {
        &[]
    };

    if !trimmed.is_empty() {
        if let Ok(utf8) = std::str::from_utf8(trimmed) {
            let total_chars = utf8.chars().count();
            let printable_chars = utf8
                .chars()
                .filter(|c| {
                    c.is_ascii_graphic()
                        || matches!(c, ' ' | '\t' | '\r' | '\n')
                        || (!c.is_ascii() && !c.is_control())
                })
                .count();
            if total_chars >= 2 && printable_chars * 100 >= total_chars * 80 {
                let preview: String = utf8.chars().take(512).collect();
                return Some(preview);
            }
        }
    }

    let mut best_run: &[u8] = &[];
    let mut run_start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        let printable = (0x20..=0x7E).contains(&b) || matches!(b, b'\t' | b'\r' | b'\n');
        if printable {
            if run_start.is_none() {
                run_start = Some(i);
            }
        } else if let Some(s) = run_start.take() {
            if i - s > best_run.len() {
                best_run = &bytes[s..i];
            }
        }
    }
    if let Some(s) = run_start {
        if bytes.len() - s > best_run.len() {
            best_run = &bytes[s..];
        }
    }

    if best_run.len() >= min_run {
        let text = String::from_utf8_lossy(best_run);
        let trimmed_run = text.trim();
        if trimmed_run.len() >= min_run {
            return Some(trimmed_run.chars().take(512).collect());
        }
    }

    None
}

fn build_padding_ascii_preview(
    padding_bits_all: &[u8],
    packed_bytes: &[u8],
    nonzero_padding_rows: usize,
) -> String {
    if nonzero_padding_rows == 0 || padding_bits_all.is_empty() {
        return String::new();
    }
    if let Some(text) = try_extract_readable_text(packed_bytes, 4) {
        return text;
    }
    // Fallback: check bit-shifted alignments 1..8 in case hidden text starts at a non-byte-aligned row.
    for shift in 1..8usize {
        if shift + 16 > padding_bits_all.len() {
            break;
        }
        let shifted_bytes = pack_bits_msb(&padding_bits_all[shift..]);
        if let Some(text) = try_extract_readable_text(&shifted_bytes, 6) {
            return text;
        }
    }
    String::new()
}

fn detect_anomalous_rows(rows: &[ScanlineRowInfo], filter_counts: &[usize; 6]) -> Vec<usize> {
    let mut anomalous = Vec::new();
    let total_rows = rows.len();

    // 1. Invalid filter bytes (>= 5) and non-zero trailing padding bits.
    for row in rows {
        if row.filter_type >= 5 || row.trailing_padding_bits != 0 {
            anomalous.push(row.row_index);
        }
    }

    // 2. Rare outlier valid filter type when a single dominant filter covers >= 85% of rows.
    if total_rows >= 10 {
        let max_valid_count = filter_counts[0..5].iter().copied().max().unwrap_or(0);
        if max_valid_count * 100 >= total_rows * 85 {
            for row in rows {
                if row.filter_type <= 4 && row.pass_row > 0 {
                    let c = filter_counts[row.filter_type as usize];
                    if c > 0 && c <= 2 && c * 20 <= total_rows {
                        anomalous.push(row.row_index);
                    }
                }
            }
        }
    }

    // 3. Sharp Shannon entropy spike (> mean + 2.5 * sigma) over rows with >= 4 bytes.
    let eligible: Vec<&ScanlineRowInfo> = rows
        .iter()
        .filter(|r| r.filtered_bytes.len() >= 4)
        .collect();
    if eligible.len() >= 8 {
        let n = eligible.len() as f64;
        let mean = eligible
            .iter()
            .map(|r| r.shannon_entropy as f64)
            .sum::<f64>()
            / n;
        let variance = eligible
            .iter()
            .map(|r| {
                let d = r.shannon_entropy as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let sigma = variance.sqrt();
        if sigma > 0.15 {
            let threshold = mean + 2.5 * sigma;
            for row in eligible {
                if (row.shannon_entropy as f64) > threshold {
                    anomalous.push(row.row_index);
                }
            }
        }
    }

    anomalous.sort_unstable();
    anomalous.dedup();
    anomalous
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Inspects every scanline of a PNG document (all bit depths `1/2/4/8/16`, both non-interlaced
/// and Adam7 interlaced), returning filtered/unfiltered bytes, filter histogram, Shannon entropy,
/// residual cost, anomaly diagnostics, and trailing padding-bit steganography extraction.
pub fn inspect_scanlines(doc: &PngDocument) -> Result<ScanlineReport, CoreError> {
    let ihdr = parse_and_validate_ihdr(doc)?;
    let (layouts, expected_len) = build_pass_layouts(&ihdr)?;
    let compressed_idat = collect_idat_payload(doc)?;
    let compressed_idat_len = compressed_idat.len();

    let zlib_header = if compressed_idat.len() >= 2 {
        Some([compressed_idat[0], compressed_idat[1]])
    } else {
        None
    };
    let zlib_cmf_flg_desc = describe_zlib_header(zlib_header);

    let raw_idat = inflate_idat_capped(&compressed_idat)?;
    let raw_idat_len = raw_idat.len();
    if raw_idat_len < expected_len {
        return Err(CoreError::InvalidScanlineLength {
            expected: expected_len,
            actual: raw_idat_len,
        });
    }

    let bpp = ihdr.filter_bpp();
    let stride_bytes = ihdr.scanline_byte_len(ihdr.width).saturating_add(1);
    let total_row_count: usize = layouts.iter().map(|l| l.pass_h as usize).sum();

    let mut rows = Vec::with_capacity(total_row_count);
    let mut filter_counts = [0usize; 6];
    let mut nonzero_padding_rows = 0usize;
    let mut padding_bits_all: Vec<u8> = Vec::new();

    let mut cursor = 0usize;
    let mut global_row_idx = 0usize;

    for layout in &layouts {
        let mut prev_row = vec![0u8; layout.row_bytes];
        let mut curr_row = vec![0u8; layout.row_bytes];
        let pad_bits = padding_bit_count_for(&ihdr, layout.pass_w);
        let pad_mask = if pad_bits > 0 {
            (1u8 << pad_bits) - 1
        } else {
            0
        };

        for py in 0..layout.pass_h {
            let filter_type = raw_idat[cursor];
            cursor += 1;
            let filtered_slice = &raw_idat[cursor..cursor + layout.row_bytes];
            cursor += layout.row_bytes;

            filter_counts[filter_bucket(filter_type)] += 1;
            unfilter_row_tolerant(filter_type, filtered_slice, &prev_row, &mut curr_row, bpp);

            let (residual_abs_sum, shannon_entropy, unique_byte_count) =
                scanline_stats(filtered_slice);

            let trailing_padding_bits = if pad_bits > 0 {
                curr_row.last().copied().unwrap_or(0) & pad_mask
            } else {
                0
            };
            if pad_bits > 0 {
                if trailing_padding_bits != 0 {
                    nonzero_padding_rows += 1;
                }
                for bit_shift in (0..pad_bits).rev() {
                    padding_bits_all.push((trailing_padding_bits >> bit_shift) & 1);
                }
            }

            rows.push(ScanlineRowInfo {
                row_index: global_row_idx,
                pass: layout.pass,
                pass_row: py,
                width_pixels: layout.pass_w,
                filter_type,
                filtered_bytes: filtered_slice.to_vec(),
                unfiltered_bytes: curr_row.clone(),
                residual_abs_sum,
                shannon_entropy,
                unique_byte_count,
                padding_bit_count: pad_bits,
                trailing_padding_bits,
            });

            std::mem::swap(&mut prev_row, &mut curr_row);
            global_row_idx += 1;
        }
    }

    let padding_bitstream_bytes = pack_bits_msb(&padding_bits_all);
    let padding_ascii_preview =
        build_padding_ascii_preview(&padding_bits_all, &padding_bitstream_bytes, nonzero_padding_rows);
    let anomalous_rows = detect_anomalous_rows(&rows, &filter_counts);

    Ok(ScanlineReport {
        width: ihdr.width,
        height: ihdr.height,
        color_type: ihdr.color_type,
        bit_depth: ihdr.bit_depth,
        interlaced: ihdr.is_interlaced(),
        bpp,
        stride_bytes,
        raw_idat_len,
        compressed_idat_len,
        zlib_header,
        zlib_cmf_flg_desc,
        rows,
        filter_counts,
        anomalous_rows,
        nonzero_padding_rows,
        padding_bitstream_bytes,
        padding_ascii_preview,
    })
}

/// Losslessly unfilters all scanlines, re-filters them with `strategy` (`Fixed`, `AdaptiveMinSum`,
/// or `PerRow`, supporting both non-interlaced and Adam7 interlaced PNGs), re-compresses with zlib
/// at `compression_level.clamp(1, 9)`, and replaces `IDAT` while preserving all other chunks and
/// trailing data. Always applies the requested strategy even when the output is larger.
pub fn reencode_idat_with_filter(
    doc: &PngDocument,
    strategy: FilterStrategy,
    compression_level: u32,
) -> Result<FilterReencodeResult, CoreError> {
    if let FilterStrategy::Fixed(f) = strategy {
        if f > 4 {
            return Err(CoreError::InvalidFilterType { row: 0, filter: f });
        }
    }

    let ihdr = parse_and_validate_ihdr(doc)?;
    let (layouts, expected_len) = build_pass_layouts(&ihdr)?;
    let compressed_idat = collect_idat_payload(doc)?;
    let old_idat_bytes = compressed_idat.len();

    let raw_idat = inflate_idat_capped(&compressed_idat)?;
    if raw_idat.len() < expected_len {
        return Err(CoreError::InvalidScanlineLength {
            expected: expected_len,
            actual: raw_idat.len(),
        });
    }

    let bpp = ihdr.filter_bpp();
    let mut old_filter_counts = [0usize; 6];
    let mut new_filter_counts = [0usize; 6];
    let mut reencoded_raw = Vec::with_capacity(expected_len);

    let mut cursor = 0usize;
    let mut global_row_idx = 0usize;

    for layout in &layouts {
        let mut prev_unfiltered = vec![0u8; layout.row_bytes];
        let mut curr_unfiltered = vec![0u8; layout.row_bytes];
        let mut scratch = vec![0u8; layout.row_bytes];
        let mut best_buf = vec![0u8; layout.row_bytes];

        for _py in 0..layout.pass_h {
            let orig_filter = raw_idat[cursor];
            cursor += 1;
            let src = &raw_idat[cursor..cursor + layout.row_bytes];
            cursor += layout.row_bytes;

            if orig_filter > 4 {
                return Err(CoreError::InvalidFilterType {
                    row: global_row_idx,
                    filter: orig_filter,
                });
            }
            old_filter_counts[orig_filter as usize] += 1;

            unfilter_row_tolerant(orig_filter, src, &prev_unfiltered, &mut curr_unfiltered, bpp);

            let chosen_filter = match &strategy {
                FilterStrategy::Fixed(f) => {
                    filter_row_exact(*f, &curr_unfiltered, &prev_unfiltered, bpp, &mut scratch);
                    reencoded_raw.push(*f);
                    reencoded_raw.extend_from_slice(&scratch);
                    *f
                }
                FilterStrategy::PerRow(filters) => {
                    let f = filters.get(global_row_idx).copied().unwrap_or(0);
                    if f > 4 {
                        return Err(CoreError::InvalidFilterType {
                            row: global_row_idx,
                            filter: f,
                        });
                    }
                    filter_row_exact(f, &curr_unfiltered, &prev_unfiltered, bpp, &mut scratch);
                    reencoded_raw.push(f);
                    reencoded_raw.extend_from_slice(&scratch);
                    f
                }
                FilterStrategy::AdaptiveMinSum => {
                    let mut best_f = 0u8;
                    let mut best_sum = u64::MAX;
                    for f in 0u8..=4u8 {
                        filter_row_exact(f, &curr_unfiltered, &prev_unfiltered, bpp, &mut scratch);
                        let sum: u64 = scratch
                            .iter()
                            .map(|&b| (b as i8).unsigned_abs() as u64)
                            .sum();
                        if sum < best_sum {
                            best_sum = sum;
                            best_f = f;
                            best_buf.copy_from_slice(&scratch);
                            if best_sum == 0 {
                                break;
                            }
                        }
                    }
                    reencoded_raw.push(best_f);
                    reencoded_raw.extend_from_slice(&best_buf);
                    best_f
                }
            };

            new_filter_counts[chosen_filter as usize] += 1;
            std::mem::swap(&mut prev_unfiltered, &mut curr_unfiltered);
            global_row_idx += 1;
        }
    }

    let new_idat = compress_zlib(&reencoded_raw, compression_level)?;
    let new_idat_bytes = new_idat.len();
    let new_doc = replace_doc_idat(doc, new_idat)?;

    Ok(FilterReencodeResult {
        doc: new_doc,
        old_idat_bytes,
        new_idat_bytes,
        old_filter_counts,
        new_filter_counts,
    })
}

/// Destructive / experimental raw filter-byte patcher: inflates `IDAT`, directly overwrites ONLY
/// the leading filter byte(s) at the specified `(row_index, new_filter_byte)` pairs without
/// re-filtering any residual payload bytes, re-compresses with zlib, and replaces `IDAT`.
pub fn patch_scanline_filter_bytes(
    doc: &PngDocument,
    patches: &[(usize, u8)],
    compression_level: u32,
) -> Result<PngDocument, CoreError> {
    let ihdr = parse_and_validate_ihdr(doc)?;
    let (layouts, expected_len) = build_pass_layouts(&ihdr)?;
    let compressed_idat = collect_idat_payload(doc)?;

    let mut raw_idat = inflate_idat_capped(&compressed_idat)?;
    if raw_idat.len() < expected_len {
        return Err(CoreError::InvalidScanlineLength {
            expected: expected_len,
            actual: raw_idat.len(),
        });
    }

    let total_rows: usize = layouts.iter().map(|l| l.pass_h as usize).sum();
    let mut row_offsets = Vec::with_capacity(total_rows);
    let mut cursor = 0usize;
    for layout in &layouts {
        let stride = layout.row_bytes + 1;
        for _ in 0..layout.pass_h {
            row_offsets.push(cursor);
            cursor += stride;
        }
    }

    for &(row_idx, new_filter) in patches {
        let offset = *row_offsets
            .get(row_idx)
            .ok_or(CoreError::IndexOutOfBounds {
                index: row_idx,
                len: row_offsets.len(),
            })?;
        raw_idat[offset] = new_filter;
    }

    let new_idat = compress_zlib(&raw_idat, compression_level)?;
    replace_doc_idat(doc, new_idat)
}

/// Losslessly clears all non-zero trailing padding bits on 1/2/4-bit scanlines (keeping every
/// visible pixel 100% identical), re-encodes `IDAT` preserving original per-row filters, and
/// returns `(new_doc, cleared_row_count)`.
pub fn zero_scanline_padding_bits(
    doc: &PngDocument,
    compression_level: u32,
) -> Result<(PngDocument, usize), CoreError> {
    let ihdr = parse_and_validate_ihdr(doc)?;
    let (layouts, expected_len) = build_pass_layouts(&ihdr)?;
    let compressed_idat = collect_idat_payload(doc)?;

    if ihdr.bit_depth >= 8 {
        return Ok((doc.clone(), 0));
    }

    let raw_idat = inflate_idat_capped(&compressed_idat)?;
    if raw_idat.len() < expected_len {
        return Err(CoreError::InvalidScanlineLength {
            expected: expected_len,
            actual: raw_idat.len(),
        });
    }

    let bpp = ihdr.filter_bpp();
    let mut reencoded_raw = Vec::with_capacity(expected_len);
    let mut cleared_rows = 0usize;

    let mut cursor = 0usize;
    let mut global_row_idx = 0usize;

    for layout in &layouts {
        let mut prev_orig = vec![0u8; layout.row_bytes];
        let mut curr_orig = vec![0u8; layout.row_bytes];
        let mut prev_clean = vec![0u8; layout.row_bytes];
        let mut curr_clean = vec![0u8; layout.row_bytes];
        let mut filtered_buf = vec![0u8; layout.row_bytes];

        let pad_bits = padding_bit_count_for(&ihdr, layout.pass_w);
        let pad_mask = if pad_bits > 0 {
            (1u8 << pad_bits) - 1
        } else {
            0
        };

        for _py in 0..layout.pass_h {
            let orig_filter = raw_idat[cursor];
            cursor += 1;
            let src = &raw_idat[cursor..cursor + layout.row_bytes];
            cursor += layout.row_bytes;

            if orig_filter > 4 {
                return Err(CoreError::InvalidFilterType {
                    row: global_row_idx,
                    filter: orig_filter,
                });
            }

            // Unfilter using original previous row so pixel reconstruction is exact.
            unfilter_row_tolerant(orig_filter, src, &prev_orig, &mut curr_orig, bpp);

            curr_clean.copy_from_slice(&curr_orig);
            if pad_bits > 0 {
                if let Some(last) = curr_clean.last_mut() {
                    if (*last & pad_mask) != 0 {
                        *last &= !pad_mask;
                        cleared_rows += 1;
                    }
                }
            }

            // Re-filter the cleaned row against the cleaned previous row using the original filter!
            filter_row_exact(orig_filter, &curr_clean, &prev_clean, bpp, &mut filtered_buf);
            reencoded_raw.push(orig_filter);
            reencoded_raw.extend_from_slice(&filtered_buf);

            std::mem::swap(&mut prev_orig, &mut curr_orig);
            std::mem::swap(&mut prev_clean, &mut curr_clean);
            global_row_idx += 1;
        }
    }

    if cleared_rows == 0 {
        return Ok((doc.clone(), 0));
    }

    let new_idat = compress_zlib(&reencoded_raw, compression_level)?;
    let new_doc = replace_doc_idat(doc, new_idat)?;
    Ok((new_doc, cleared_rows))
}

/// Returns concatenated raw unfiltered scanline payload bytes (no leading filter bytes),
/// supporting all bit depths (`1/2/4/8/16`) and both non-interlaced and Adam7 interlaced PNGs.
pub fn export_raw_unfiltered_scanlines(doc: &PngDocument) -> Result<Vec<u8>, CoreError> {
    let ihdr = parse_and_validate_ihdr(doc)?;
    let (layouts, expected_len) = build_pass_layouts(&ihdr)?;
    let compressed_idat = collect_idat_payload(doc)?;

    let raw_idat = inflate_idat_capped(&compressed_idat)?;
    if raw_idat.len() < expected_len {
        return Err(CoreError::InvalidScanlineLength {
            expected: expected_len,
            actual: raw_idat.len(),
        });
    }

    let bpp = ihdr.filter_bpp();
    let payload_total: usize = layouts
        .iter()
        .map(|l| (l.pass_h as usize).saturating_mul(l.row_bytes))
        .sum();
    let mut out = Vec::with_capacity(payload_total);

    let mut cursor = 0usize;
    for layout in &layouts {
        let mut prev_row = vec![0u8; layout.row_bytes];
        let mut curr_row = vec![0u8; layout.row_bytes];

        for _py in 0..layout.pass_h {
            let filter_type = raw_idat[cursor];
            cursor += 1;
            let src = &raw_idat[cursor..cursor + layout.row_bytes];
            cursor += layout.row_bytes;

            unfilter_row_tolerant(filter_type, src, &prev_row, &mut curr_row, bpp);
            out.extend_from_slice(&curr_row);
            std::mem::swap(&mut prev_row, &mut curr_row);
        }
    }

    Ok(out)
}

/// Formats `bytes` (capped at `max_bytes`) into clean 16-byte-per-row hex + ASCII lines
/// suitable for dual-pane UI filtered vs unfiltered comparison.
pub fn format_scanline_hex_lines(bytes: &[u8], max_bytes: usize) -> Vec<String> {
    let take = bytes.len().min(max_bytes);
    if take == 0 {
        return Vec::new();
    }
    let slice = &bytes[..take];
    let mut lines = Vec::with_capacity(take.div_ceil(16));

    for (line_idx, chunk) in slice.chunks(16).enumerate() {
        let offset = line_idx * 16;
        let mut line = String::with_capacity(78);
        line.push_str(&format!("{offset:04X}: "));

        for i in 0..16 {
            if i == 8 {
                line.push(' ');
            }
            if i < chunk.len() {
                line.push_str(&format!("{:02X} ", chunk[i]));
            } else {
                line.push_str("   ");
            }
        }

        line.push_str(" |");
        for &b in chunk {
            if (0x20..=0x7E).contains(&b) {
                line.push(b as char);
            } else {
                line.push('.');
            }
        }
        line.push('|');
        lines.push(line);
    }

    lines
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_document;
    use crate::types::PreviewOptions;

    fn build_doc_from_raw_stream(
        ihdr: IhdrInfo,
        raw_stream: &[u8],
        plte: Option<Vec<u8>>,
        extra_text: Option<&[u8]>,
        trailing: Option<&[u8]>,
    ) -> PngDocument {
        let mut doc = PngDocument::new_empty();
        let mut idx = 0;
        doc.insert_chunk(idx, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        idx += 1;
        if let Some(p) = plte {
            doc.insert_chunk(idx, ChunkType::PLTE, p).unwrap();
            idx += 1;
        }
        if let Some(txt) = extra_text {
            doc.insert_chunk(idx, ChunkType::TEXT, txt.to_vec())
                .unwrap();
            idx += 1;
        }
        let idat = compress_zlib(raw_stream, 6).unwrap();
        doc.insert_chunk(idx, ChunkType::IDAT, idat).unwrap();
        idx += 1;
        doc.insert_chunk(idx, ChunkType::IEND, Vec::new()).unwrap();
        if let Some(t) = trailing {
            doc.trailing_data = t.to_vec();
        }
        doc
    }

    fn make_raw_filtered_stream(
        ihdr: &IhdrInfo,
        unfiltered_rows: &[Vec<u8>],
        filters: &[u8],
    ) -> Vec<u8> {
        let bpp = ihdr.filter_bpp();
        let row_bytes = ihdr.scanline_byte_len(ihdr.width);
        let mut out = Vec::with_capacity(unfiltered_rows.len() * (row_bytes + 1));
        let zero = vec![0u8; row_bytes];
        let mut scratch = vec![0u8; row_bytes];
        for (y, row) in unfiltered_rows.iter().enumerate() {
            let prev = if y == 0 {
                zero.as_slice()
            } else {
                unfiltered_rows[y - 1].as_slice()
            };
            let f = filters.get(y).copied().unwrap_or(0);
            filter_row_exact(f, row, prev, bpp, &mut scratch);
            out.push(f);
            out.extend_from_slice(&scratch);
        }
        out
    }

    #[test]
    fn inspect_scanlines_covers_1_2_4_8_16_bit_and_adam7() {
        // 1-bit Grayscale (width=5 => 3 padding bits/row, height=4)
        {
            let ihdr = IhdrInfo {
                width: 5,
                height: 4,
                bit_depth: 1,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let rows = vec![vec![0xA8], vec![0x50], vec![0xF8], vec![0x80]];
            let raw = make_raw_filtered_stream(&ihdr, &rows, &[0, 1, 2, 4]);
            let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);

            let rep = inspect_scanlines(&doc).unwrap();
            assert_eq!((rep.width, rep.height, rep.bit_depth), (5, 4, 1));
            assert!(!rep.interlaced);
            assert_eq!(rep.bpp, 1);
            assert_eq!(rep.stride_bytes, 2);
            assert_eq!(rep.rows.len(), 4);
            assert_eq!(rep.filter_counts, [1, 1, 1, 0, 1, 0]);
            assert_eq!(rep.nonzero_padding_rows, 0);
            assert!(rep.padding_ascii_preview.is_empty());
            assert!(rep.zlib_header.is_some());
            assert!(rep.zlib_cmf_flg_desc.contains("Deflate"));
            assert!(rep.zlib_cmf_flg_desc.contains("FCHECK OK"));
            for (y, r) in rep.rows.iter().enumerate() {
                assert_eq!(r.pass, None);
                assert_eq!(r.pass_row, y as u32);
                assert_eq!(r.padding_bit_count, 3);
                assert_eq!(r.trailing_padding_bits, 0);
                assert_eq!(r.unfiltered_bytes, rows[y]);
            }
        }

        // 2-bit Grayscale (width=5 => 10 bits => 2 bytes, 6 padding bits/row)
        {
            let ihdr = IhdrInfo {
                width: 5,
                height: 3,
                bit_depth: 2,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let rows = vec![vec![0x1B, 0xC0], vec![0xE4, 0x40], vec![0x6C, 0x80]];
            let raw = make_raw_filtered_stream(&ihdr, &rows, &[0, 3, 4]);
            let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);

            let rep = inspect_scanlines(&doc).unwrap();
            assert_eq!(rep.stride_bytes, 3);
            assert_eq!(rep.rows[0].padding_bit_count, 6);
            assert_eq!(rep.rows[1].unfiltered_bytes, rows[1]);
            assert_eq!(rep.rows[2].unfiltered_bytes, rows[2]);
            assert_eq!(rep.nonzero_padding_rows, 0);
        }

        // 4-bit Indexed (width=5 => 20 bits => 3 bytes, 4 padding bits/row)
        {
            let ihdr = IhdrInfo {
                width: 5,
                height: 3,
                bit_depth: 4,
                color_type: ColorType::Indexed,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let plte = vec![
                0, 0, 0, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 0, 255, 0, 255,
            ];
            let rows = vec![
                vec![0x01, 0x23, 0x40],
                vec![0x54, 0x32, 0x10],
                vec![0x12, 0x34, 0x50],
            ];
            let raw = make_raw_filtered_stream(&ihdr, &rows, &[1, 2, 4]);
            let doc = build_doc_from_raw_stream(ihdr, &raw, Some(plte), None, None);

            let rep = inspect_scanlines(&doc).unwrap();
            assert_eq!(rep.stride_bytes, 4);
            assert_eq!(rep.rows[0].padding_bit_count, 4);
            assert_eq!(rep.nonzero_padding_rows, 0);
            for (y, r) in rep.rows.iter().enumerate() {
                assert_eq!(r.unfiltered_bytes, rows[y]);
            }
        }

        // 8-bit RGB & 16-bit RGBA
        {
            let ihdr = IhdrInfo {
                width: 6,
                height: 4,
                bit_depth: 16,
                color_type: ColorType::Rgba,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let row_len = ihdr.scanline_byte_len(ihdr.width);
            assert_eq!(row_len, 48);
            let rows: Vec<Vec<u8>> = (0..4)
                .map(|y| {
                    (0..row_len)
                        .map(|i| ((y * 37 + i * 13) & 0xFF) as u8)
                        .collect()
                })
                .collect();
            let raw = make_raw_filtered_stream(&ihdr, &rows, &[0, 1, 3, 4]);
            let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);

            let rep = inspect_scanlines(&doc).unwrap();
            assert_eq!(rep.bpp, 8);
            assert_eq!(rep.stride_bytes, 49);
            assert_eq!(rep.rows.len(), 4);
            assert_eq!(rep.rows[0].padding_bit_count, 0);
            for (y, r) in rep.rows.iter().enumerate() {
                assert_eq!(r.unfiltered_bytes, rows[y]);
                assert!(r.shannon_entropy >= 0.0 && r.shannon_entropy <= 8.0);
                assert!(r.unique_byte_count > 0);
            }
            let exported = export_raw_unfiltered_scanlines(&doc).unwrap();
            let flat: Vec<u8> = rows.into_iter().flatten().collect();
            assert_eq!(exported, flat);
        }

        // Adam7 interlaced 13x11 RGBA 8-bit
        {
            let ihdr = IhdrInfo {
                width: 13,
                height: 11,
                bit_depth: 8,
                color_type: ColorType::Rgba,
                compression: 0,
                filter: 0,
                interlace: 1,
            };
            let (layouts, _) = build_pass_layouts(&ihdr).unwrap();
            let mut raw = Vec::new();
            let mut expected_unfiltered = Vec::new();
            for (p_idx, l) in layouts.iter().enumerate() {
                let mut prev = vec![0u8; l.row_bytes];
                let mut scratch = vec![0u8; l.row_bytes];
                for py in 0..l.pass_h {
                    let cur: Vec<u8> = (0..l.row_bytes)
                        .map(|i| ((p_idx * 41 + py as usize * 17 + i * 7) & 0xFF) as u8)
                        .collect();
                    let f = ((p_idx + py as usize) % 5) as u8;
                    filter_row_exact(f, &cur, &prev, ihdr.filter_bpp(), &mut scratch);
                    raw.push(f);
                    raw.extend_from_slice(&scratch);
                    expected_unfiltered.extend_from_slice(&cur);
                    prev = cur;
                }
            }
            let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);
            let rep = inspect_scanlines(&doc).unwrap();
            assert!(rep.interlaced);
            assert!(rep.rows.iter().all(|r| r.pass.is_some()));
            assert_eq!(rep.rows.first().unwrap().pass, Some(1));
            assert_eq!(rep.rows.last().unwrap().pass, Some(7));
            assert_eq!(export_raw_unfiltered_scanlines(&doc).unwrap(), expected_unfiltered);
        }
    }

    #[test]
    fn reencode_idat_all_strategies_zero_pixel_diff_non_interlaced_and_adam7() {
        // 1. Non-interlaced RGBA 8-bit with metadata & trailing bytes preserved
        let ihdr = IhdrInfo {
            width: 19,
            height: 13,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let row_bytes = ihdr.scanline_byte_len(ihdr.width);
        let rows: Vec<Vec<u8>> = (0..ihdr.height as usize)
            .map(|y| {
                (0..row_bytes)
                    .map(|x| ((x * 9 + y * 17 + (x ^ y)) & 0xFF) as u8)
                    .collect()
            })
            .collect();
        let raw = make_raw_filtered_stream(&ihdr, &rows, &vec![0; ihdr.height as usize]);
        let doc = build_doc_from_raw_stream(
            ihdr,
            &raw,
            None,
            Some(b"Author\0LovelyPNG"),
            Some(b"KEEP_TRAILING_DATA"),
        );
        let baseline = decode_document(&doc, &PreviewOptions::default()).unwrap();

        // All 5 fixed filters
        for f in 0u8..=4 {
            let res = reencode_idat_with_filter(&doc, FilterStrategy::Fixed(f), 6).unwrap();
            assert_eq!(res.new_filter_counts[f as usize], ihdr.height as usize);
            assert_eq!(res.doc.trailing_data, b"KEEP_TRAILING_DATA");
            assert_eq!(res.doc.chunks_of_type(ChunkType::TEXT).count(), 1);
            let dec = decode_document(&res.doc, &PreviewOptions::default()).unwrap();
            assert_eq!(dec.image, baseline.image, "pixel diff on Fixed({f})");
        }

        // AdaptiveMinSum
        let adaptive = reencode_idat_with_filter(&doc, FilterStrategy::AdaptiveMinSum, 6).unwrap();
        let dec_adapt = decode_document(&adaptive.doc, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_adapt.image, baseline.image);
        assert_eq!(
            adaptive.new_filter_counts.iter().sum::<usize>(),
            ihdr.height as usize
        );

        // PerRow
        let pattern: Vec<u8> = (0..ihdr.height as usize).map(|i| (i % 5) as u8).collect();
        let per_row =
            reencode_idat_with_filter(&doc, FilterStrategy::PerRow(pattern.clone()), 6).unwrap();
        let dec_pr = decode_document(&per_row.doc, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_pr.image, baseline.image);
        assert_eq!(dec_pr.raw_scanline_filters, pattern);

        // 2. Adam7 interlaced 15x11 RGB 16-bit lossless round-trip across Fixed & Adaptive
        let adam7_ihdr = IhdrInfo {
            width: 15,
            height: 11,
            bit_depth: 16,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 1,
        };
        let (layouts, _) = build_pass_layouts(&adam7_ihdr).unwrap();
        let mut adam7_raw = Vec::new();
        for (p_idx, l) in layouts.iter().enumerate() {
            for py in 0..l.pass_h {
                adam7_raw.push(0);
                for i in 0..l.row_bytes {
                    adam7_raw.push(((p_idx * 31 + py as usize * 19 + i * 5) & 0xFF) as u8);
                }
            }
        }
        let adam7_doc = build_doc_from_raw_stream(adam7_ihdr, &adam7_raw, None, None, None);
        let adam7_base = decode_document(&adam7_doc, &PreviewOptions::default()).unwrap();
        let adam7_raw_base = export_raw_unfiltered_scanlines(&adam7_doc).unwrap();

        for strat in [
            FilterStrategy::Fixed(1),
            FilterStrategy::Fixed(2),
            FilterStrategy::Fixed(3),
            FilterStrategy::Fixed(4),
            FilterStrategy::AdaptiveMinSum,
        ] {
            let res = reencode_idat_with_filter(&adam7_doc, strat, 6).unwrap();
            let dec = decode_document(&res.doc, &PreviewOptions::default()).unwrap();
            assert_eq!(dec.image, adam7_base.image);
            assert_eq!(
                export_raw_unfiltered_scanlines(&res.doc).unwrap(),
                adam7_raw_base
            );
        }
    }

    #[test]
    fn patch_scanline_filter_bytes_mutates_exact_raw_filter_bytes() {
        let ihdr = IhdrInfo {
            width: 8,
            height: 6,
            bit_depth: 8,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let rows: Vec<Vec<u8>> = (0..6)
            .map(|y| vec![(y * 20) as u8; ihdr.scanline_byte_len(ihdr.width)])
            .collect();
        let raw = make_raw_filtered_stream(&ihdr, &rows, &[0, 0, 0, 0, 0, 0]);
        let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);

        let before_rep = inspect_scanlines(&doc).unwrap();
        let patched = patch_scanline_filter_bytes(&doc, &[(1, 3), (4, 9)], 6).unwrap();
        let after_rep = inspect_scanlines(&patched).unwrap();

        assert_eq!(after_rep.rows[0].filter_type, 0);
        assert_eq!(after_rep.rows[1].filter_type, 3);
        assert_eq!(after_rep.rows[4].filter_type, 9);
        // Filtered payload bytes are NOT re-filtered (raw byte-exact preservation)
        assert_eq!(after_rep.rows[1].filtered_bytes, before_rep.rows[1].filtered_bytes);
        assert_eq!(after_rep.rows[4].filtered_bytes, before_rep.rows[4].filtered_bytes);
        // Invalid filter >= 5 is counted in bucket 5 and flagged as anomalous
        assert_eq!(after_rep.filter_counts[5], 1);
        assert!(after_rep.anomalous_rows.contains(&4));

        // Out-of-bounds patch returns clean IndexOutOfBounds error
        assert!(matches!(
            patch_scanline_filter_bytes(&doc, &[(99, 1)], 6),
            Err(CoreError::IndexOutOfBounds { index: 99, len: 6 })
        ));
    }

    #[test]
    fn padding_bit_stego_detection_and_lossless_zeroing_1bit_and_4bit() {
        // 1. 4-bit Grayscale (width=7 => 28 bits => 4 bytes, 4 trailing padding bits per row)
        {
            let secret = b"FLAG{pad4_stego_ok}";
            let height = (secret.len() * 2) as u32; // 4 bits per row => 2 rows per byte
            let ihdr = IhdrInfo {
                width: 7,
                height,
                bit_depth: 4,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let mut rows = Vec::with_capacity(height as usize);
            for (byte_idx, &b) in secret.iter().enumerate() {
                let hi_nib = (b >> 4) & 0x0F;
                let lo_nib = b & 0x0F;
                let base_px = ((byte_idx * 17) & 0xF0) as u8;
                rows.push(vec![0x12, 0x34, 0x56, base_px | hi_nib]);
                rows.push(vec![0x78, 0x9A, 0xBC, (base_px ^ 0x50) | lo_nib]);
            }
            let filters: Vec<u8> = (0..height as usize).map(|y| (y % 5) as u8).collect();
            let raw = make_raw_filtered_stream(&ihdr, &rows, &filters);
            let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);
            let before_dec = decode_document(&doc, &PreviewOptions::default()).unwrap();

            let rep = inspect_scanlines(&doc).unwrap();
            assert!(rep.nonzero_padding_rows > 0);
            assert_eq!(rep.padding_bitstream_bytes, secret);
            assert_eq!(rep.padding_ascii_preview, "FLAG{pad4_stego_ok}");

            let (cleaned, cleared_count) = zero_scanline_padding_bits(&doc, 6).unwrap();
            assert_eq!(cleared_count, rep.nonzero_padding_rows);

            let after_rep = inspect_scanlines(&cleaned).unwrap();
            assert_eq!(after_rep.nonzero_padding_rows, 0);
            assert!(after_rep.padding_ascii_preview.is_empty());
            // Original per-row filters preserved!
            let after_filters: Vec<u8> = after_rep.rows.iter().map(|r| r.filter_type).collect();
            assert_eq!(after_filters, filters);

            // 0 pixel diff!
            let after_dec = decode_document(&cleaned, &PreviewOptions::default()).unwrap();
            assert_eq!(after_dec.image, before_dec.image);
        }

        // 2. 1-bit Grayscale (width=7 => 7 bits => 1 byte, 1 trailing padding bit per row)
        {
            let secret = b"Hi1bit!";
            let height = (secret.len() * 8) as u32;
            let ihdr = IhdrInfo {
                width: 7,
                height,
                bit_depth: 1,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let mut rows = Vec::with_capacity(height as usize);
            for (bi, &b) in secret.iter().enumerate() {
                for bit_i in (0..8).rev() {
                    let bit = (b >> bit_i) & 1;
                    let visible = (((bi * 13 + bit_i * 7) as u8) & 0xFE) | bit;
                    rows.push(vec![visible]);
                }
            }
            let filters: Vec<u8> = (0..height as usize).map(|y| (y % 3) as u8).collect();
            let raw = make_raw_filtered_stream(&ihdr, &rows, &filters);
            let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);
            let before_dec = decode_document(&doc, &PreviewOptions::default()).unwrap();

            let rep = inspect_scanlines(&doc).unwrap();
            assert!(rep.nonzero_padding_rows > 0);
            assert_eq!(rep.padding_bitstream_bytes, secret);
            assert_eq!(rep.padding_ascii_preview, "Hi1bit!");

            let (cleaned, cleared) = zero_scanline_padding_bits(&doc, 6).unwrap();
            assert_eq!(cleared, rep.nonzero_padding_rows);

            let after_rep = inspect_scanlines(&cleaned).unwrap();
            assert_eq!(after_rep.nonzero_padding_rows, 0);
            assert!(after_rep.padding_ascii_preview.is_empty());
            let after_dec = decode_document(&cleaned, &PreviewOptions::default()).unwrap();
            assert_eq!(after_dec.image, before_dec.image);

            // Running zero_scanline_padding_bits a second time clears 0 rows
            let (_, cleared2) = zero_scanline_padding_bits(&cleaned, 6).unwrap();
            assert_eq!(cleared2, 0);
        }
    }

    #[test]
    fn format_scanline_hex_lines_formats_clean_16byte_rows() {
        let data: Vec<u8> = (0..20u8).map(|i| b'A' + i).collect();
        let lines = format_scanline_hex_lines(&data, 64);
        assert_eq!(lines.len(), 2);
        assert!(lines[0].starts_with("0000: 41 42 43 44 45 46 47 48  49 4A 4B 4C 4D 4E 4F 50"));
        assert!(lines[0].ends_with("|ABCDEFGHIJKLMNOP|"));
        assert!(lines[1].starts_with("0010: 51 52 53 54"));
        assert!(lines[1].ends_with("|QRST|"));

        // Truncated by max_bytes
        let trunc = format_scanline_hex_lines(&data, 16);
        assert_eq!(trunc.len(), 1);
        assert!(format_scanline_hex_lines(&[], 16).is_empty());
    }

    #[test]
    fn anomaly_detection_entropy_spike_outlier_filter_and_memory_bomb_guard() {
        // 1. Sharp entropy spike (> 2.5 sigma) + rare outlier valid filter
        let ihdr = IhdrInfo {
            width: 32,
            height: 20,
            bit_depth: 8,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut rows: Vec<Vec<u8>> = (0..20).map(|_| vec![0x42u8; 32]).collect();
        // Row 12 has 32 distinct bytes => entropy = 5.0 vs 0.0 on all other rows (> 2.5 sigma!)
        rows[12] = (0..32u8).map(|i| i.wrapping_mul(7)).collect();
        let mut filters = vec![0u8; 20];
        filters[5] = 2; // Single rare outlier filter on non-zero row 5

        let raw = make_raw_filtered_stream(&ihdr, &rows, &filters);
        let doc = build_doc_from_raw_stream(ihdr, &raw, None, None, None);

        let rep = inspect_scanlines(&doc).unwrap();
        assert!(
            rep.anomalous_rows.contains(&5),
            "rare outlier filter row 5 should be flagged: {:?}",
            rep.anomalous_rows
        );
        assert!(
            rep.anomalous_rows.contains(&12),
            "high-entropy spike row 12 should be flagged: {:?}",
            rep.anomalous_rows
        );

        // 2. Huge IHDR dimensions (> 128 MiB raw scanlines) rejected cleanly without OOM
        let huge_ihdr = IhdrInfo {
            width: 20_000,
            height: 20_000,
            bit_depth: 16,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut huge_doc = PngDocument::new_empty();
        huge_doc
            .insert_chunk(0, ChunkType::IHDR, huge_ihdr.to_bytes().to_vec())
            .unwrap();
        huge_doc
            .insert_chunk(1, ChunkType::IDAT, compress_zlib(&[0, 0], 1).unwrap())
            .unwrap();
        huge_doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();
        assert!(matches!(
            inspect_scanlines(&huge_doc),
            Err(CoreError::ImageTooLarge { .. })
        ));
    }

    #[test]
    fn reencode_preserves_apng_chunks_and_merges_split_idat() {
        let mut apng = crate::samples::generate_sample_png("bouncing_apng").unwrap();
        apng.split_idat_chunks(256).unwrap();
        assert!(apng.chunks_of_type(ChunkType::IDAT).count() > 1);
        let orig_fctl = apng.chunks_of_type(ChunkType::FCTL).count();
        let orig_fdat = apng.chunks_of_type(ChunkType::FDAT).count();
        let base_dec = decode_document(&apng, &PreviewOptions::default()).unwrap();

        let res = reencode_idat_with_filter(&apng, FilterStrategy::Fixed(4), 6).unwrap();
        assert_eq!(res.doc.chunks_of_type(ChunkType::IDAT).count(), 1);
        assert_eq!(res.doc.chunks_of_type(ChunkType::ACTL).count(), 1);
        assert_eq!(res.doc.chunks_of_type(ChunkType::FCTL).count(), orig_fctl);
        assert_eq!(res.doc.chunks_of_type(ChunkType::FDAT).count(), orig_fdat);
        assert_eq!(res.new_filter_counts[4], base_dec.ihdr.height as usize);
        let after_dec = decode_document(&res.doc, &PreviewOptions::default()).unwrap();
        assert_eq!(after_dec.image, base_dec.image);
    }
}
