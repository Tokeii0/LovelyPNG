use crate::types::{ChunkType, CoreError, IhdrInfo, PngChunk, PngDocument};
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

/// Complete byte-level breakdown of a `PngDocument`.
///
/// Invariant:
/// `signature_bytes + pixel_data_bytes + color_profile_bytes + palette_bytes + metadata_bytes
///  + animation_bytes + ancillary_other_bytes + trailing_bytes + chunk_overhead_bytes == total_bytes`.
#[derive(Debug, Clone, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct SizeBreakdown {
    pub total_bytes: usize,
    pub signature_bytes: usize,
    pub pixel_data_bytes: usize,
    pub color_profile_bytes: usize,
    pub palette_bytes: usize,
    pub metadata_bytes: usize,
    pub animation_bytes: usize,
    pub ancillary_other_bytes: usize,
    pub trailing_bytes: usize,
    pub chunk_overhead_bytes: usize,
}

/// Configuration for lossless PNG optimization.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizeOptions {
    pub strip_metadata: bool,
    pub strip_trailing: bool,
    pub strip_color_profiles: bool,
    pub merge_idat: bool,
    pub recompress_idat: bool,
    pub try_all_filters: bool,
    /// Zlib compression level (`1..=9`).
    pub compression_level: u32,
}

impl Default for OptimizeOptions {
    fn default() -> Self {
        Self {
            strip_metadata: true,
            strip_trailing: true,
            strip_color_profiles: false,
            merge_idat: true,
            recompress_idat: true,
            try_all_filters: true,
            compression_level: 6,
        }
    }
}

/// Outcome of running `optimize_png`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizeResult {
    pub optimized_doc: PngDocument,
    pub original_bytes: usize,
    pub optimized_bytes: usize,
    pub saved_bytes: isize,
    pub chosen_filter: String,
    pub removed_chunks: usize,
}

/// Fast, non-decompressing estimate for UI optimization badges.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OptimizationPreview {
    pub original_bytes: usize,
    pub removable_metadata_bytes: usize,
    pub removable_trailing_bytes: usize,
    pub removable_color_profile_bytes: usize,
    pub idat_overhead_bytes: usize,
    pub estimated_min_saved_bytes: usize,
    pub idat_chunk_count: usize,
    pub is_apng: bool,
    pub is_interlaced: bool,
}

// ---------------------------------------------------------------------------
// Shared internal helpers used across core-modules
// ---------------------------------------------------------------------------

/// Computes the IEEE CRC-32 checksum over `chunk_type` + `data`.
pub(crate) fn compute_crc(chunk_type: ChunkType, data: &[u8]) -> u32 {
    let mut hasher = crc32fast::Hasher::new();
    hasher.update(chunk_type.as_bytes());
    hasher.update(data);
    hasher.finalize()
}

/// Creates a new `PngChunk` with a fresh `ChunkId` from `doc` and a valid CRC.
pub(crate) fn build_chunk(doc: &mut PngDocument, chunk_type: ChunkType, data: Vec<u8>) -> PngChunk {
    let id = doc.alloc_chunk_id();
    let crc = compute_crc(chunk_type, &data);
    PngChunk {
        id,
        chunk_type,
        data,
        crc,
        crc_valid: true,
        original_offset: 0,
    }
}

/// Recomputes and updates `crc` and `crc_valid` on a mutated chunk.
pub(crate) fn refresh_chunk_crc(chunk: &mut PngChunk) {
    chunk.crc = compute_crc(chunk.chunk_type, &chunk.data);
    chunk.crc_valid = true;
}

/// Computes exact serialized PNG file size in bytes.
pub(crate) fn document_disk_bytes(doc: &PngDocument) -> usize {
    let chunks_bytes: usize = doc.chunks.iter().map(|c| c.total_disk_len()).sum();
    8 + chunks_bytes + doc.trailing_data.len()
}

/// Inflates a zlib-compressed byte stream with a safety cap against decompression bombs.
pub(crate) fn zlib_decompress(input: &[u8]) -> Result<Vec<u8>, CoreError> {
    const MAX_DECOMPRESSED_BYTES: u64 = 256 * 1024 * 1024;
    let decoder = ZlibDecoder::new(input);
    let mut limited = decoder.take(MAX_DECOMPRESSED_BYTES + 1);
    let mut out = Vec::new();
    limited
        .read_to_end(&mut out)
        .map_err(|e| CoreError::DecompressionFailed(e.to_string()))?;
    if (out.len() as u64) > MAX_DECOMPRESSED_BYTES {
        return Err(CoreError::DecompressionFailed(
            "Decompressed stream exceeded 256 MiB safety limit".to_string(),
        ));
    }
    Ok(out)
}

/// Deflates a byte slice into a zlib stream at the given compression level (`1..=9`).
pub(crate) fn zlib_compress(input: &[u8], level: u32) -> Result<Vec<u8>, CoreError> {
    let mut encoder = ZlibEncoder::new(Vec::new(), Compression::new(level.clamp(1, 9)));
    encoder
        .write_all(input)
        .map_err(|e| CoreError::CompressionFailed(e.to_string()))?;
    encoder
        .finish()
        .map_err(|e| CoreError::CompressionFailed(e.to_string()))
}

/// Standard PNG Paeth predictor.
#[inline]
pub(crate) fn paeth_predictor(a: u8, b: u8, c: u8) -> u8 {
    let a = a as i32;
    let b = b as i32;
    let c = c as i32;
    let p = a + b - c;
    let pa = (p - a).abs();
    let pb = (p - b).abs();
    let pc = (p - c).abs();
    if pa <= pb && pa <= pc {
        a as u8
    } else if pb <= pc {
        b as u8
    } else {
        c as u8
    }
}

/// Unfilters a contiguous block of `height` PNG scanlines (each `1 + row_len` bytes).
/// Returns `(unfiltered_rows_flat, original_filter_bytes)`.
pub(crate) fn unfilter_scanlines(
    filtered: &[u8],
    height: usize,
    row_len: usize,
    bpp: usize,
) -> Result<(Vec<u8>, Vec<u8>), CoreError> {
    let stride = row_len
        .checked_add(1)
        .ok_or(CoreError::InvalidScanlineLength {
            expected: usize::MAX,
            actual: filtered.len(),
        })?;
    let expected = stride
        .checked_mul(height)
        .ok_or(CoreError::InvalidScanlineLength {
            expected: usize::MAX,
            actual: filtered.len(),
        })?;
    if filtered.len() < expected {
        return Err(CoreError::InvalidScanlineLength {
            expected,
            actual: filtered.len(),
        });
    }

    let mut raw = vec![0u8; row_len.saturating_mul(height)];
    let mut filters = Vec::with_capacity(height);
    let zero_row = vec![0u8; row_len];

    for y in 0..height {
        let src_start = y * stride;
        let filter_byte = filtered[src_start];
        filters.push(filter_byte);
        let src = &filtered[src_start + 1..src_start + 1 + row_len];

        let dst_start = y * row_len;
        let (prev_slice, cur_slice) = if y == 0 {
            (
                zero_row.as_slice(),
                &mut raw[dst_start..dst_start + row_len],
            )
        } else {
            let (before, after) = raw.split_at_mut(dst_start);
            (&before[dst_start - row_len..dst_start], &mut after[..row_len])
        };

        match filter_byte {
            0 => {
                cur_slice.copy_from_slice(src);
            }
            1 => {
                for i in 0..row_len {
                    let a = if i >= bpp { cur_slice[i - bpp] } else { 0 };
                    cur_slice[i] = src[i].wrapping_add(a);
                }
            }
            2 => {
                for i in 0..row_len {
                    cur_slice[i] = src[i].wrapping_add(prev_slice[i]);
                }
            }
            3 => {
                for i in 0..row_len {
                    let a = if i >= bpp { cur_slice[i - bpp] } else { 0 };
                    let b = prev_slice[i];
                    let avg = ((a as u16 + b as u16) >> 1) as u8;
                    cur_slice[i] = src[i].wrapping_add(avg);
                }
            }
            4 => {
                for i in 0..row_len {
                    let a = if i >= bpp { cur_slice[i - bpp] } else { 0 };
                    let b = prev_slice[i];
                    let c = if i >= bpp { prev_slice[i - bpp] } else { 0 };
                    cur_slice[i] = src[i].wrapping_add(paeth_predictor(a, b, c));
                }
            }
            other => {
                return Err(CoreError::InvalidFilterType {
                    row: y,
                    filter: other,
                });
            }
        }
    }

    Ok((raw, filters))
}

/// Applies a single PNG scanline filter `filter_type` (`0..=4`) to `cur` given `prev`.
pub(crate) fn filter_row(
    filter_type: u8,
    cur: &[u8],
    prev: &[u8],
    bpp: usize,
    out: &mut [u8],
) {
    let row_len = cur.len();
    match filter_type {
        0 => out.copy_from_slice(cur),
        1 => {
            for i in 0..row_len {
                let a = if i >= bpp { cur[i - bpp] } else { 0 };
                out[i] = cur[i].wrapping_sub(a);
            }
        }
        2 => {
            for i in 0..row_len {
                out[i] = cur[i].wrapping_sub(prev[i]);
            }
        }
        3 => {
            for i in 0..row_len {
                let a = if i >= bpp { cur[i - bpp] } else { 0 };
                let b = prev[i];
                let avg = ((a as u16 + b as u16) >> 1) as u8;
                out[i] = cur[i].wrapping_sub(avg);
            }
        }
        _ => {
            for i in 0..row_len {
                let a = if i >= bpp { cur[i - bpp] } else { 0 };
                let b = prev[i];
                let c = if i >= bpp { prev[i - bpp] } else { 0 };
                out[i] = cur[i].wrapping_sub(paeth_predictor(a, b, c));
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
enum FilterStrategy {
    Fixed(u8),
    AdaptiveMinSum,
}

impl FilterStrategy {
    fn name(self) -> &'static str {
        match self {
            FilterStrategy::Fixed(0) => "None",
            FilterStrategy::Fixed(1) => "Sub",
            FilterStrategy::Fixed(2) => "Up",
            FilterStrategy::Fixed(3) => "Average",
            FilterStrategy::Fixed(4) => "Paeth",
            FilterStrategy::Fixed(_) => "Custom",
            FilterStrategy::AdaptiveMinSum => "AdaptiveMinSum",
        }
    }
}

/// Filters all raw scanlines using the chosen strategy.
pub(crate) fn filter_scanlines_adaptive(
    raw: &[u8],
    height: usize,
    row_len: usize,
    bpp: usize,
) -> Vec<u8> {
    filter_scanlines_with_strategy(raw, height, row_len, bpp, FilterStrategy::AdaptiveMinSum)
}

fn filter_scanlines_with_strategy(
    raw: &[u8],
    height: usize,
    row_len: usize,
    bpp: usize,
    strategy: FilterStrategy,
) -> Vec<u8> {
    let mut out = Vec::with_capacity((row_len + 1).saturating_mul(height));
    let zero_row = vec![0u8; row_len];
    let mut scratch = vec![0u8; row_len];
    let mut best_buf = vec![0u8; row_len];

    for y in 0..height {
        let cur = &raw[y * row_len..(y + 1) * row_len];
        let prev = if y == 0 {
            zero_row.as_slice()
        } else {
            &raw[(y - 1) * row_len..y * row_len]
        };

        match strategy {
            FilterStrategy::Fixed(f) => {
                out.push(f);
                filter_row(f, cur, prev, bpp, &mut scratch);
                out.extend_from_slice(&scratch);
            }
            FilterStrategy::AdaptiveMinSum => {
                let mut best_filter = 0u8;
                let mut best_score = u64::MAX;
                for f in 0u8..=4u8 {
                    filter_row(f, cur, prev, bpp, &mut scratch);
                    let score: u64 = scratch
                        .iter()
                        .map(|&b| (b as i8).unsigned_abs() as u64)
                        .sum();
                    if score < best_score {
                        best_score = score;
                        best_filter = f;
                        best_buf.copy_from_slice(&scratch);
                        if best_score == 0 {
                            break;
                        }
                    }
                }
                out.push(best_filter);
                out.extend_from_slice(&best_buf);
            }
        }
    }

    out
}

fn is_strippable_metadata_chunk(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::TEXT
            | ChunkType::ZTXT
            | ChunkType::ITXT
            | ChunkType::EXIF
            | ChunkType::TIME
            | ChunkType::IDOT
            | ChunkType::PRVW
    )
}

fn is_strippable_color_profile_chunk(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::ICCP
            | ChunkType::GAMA
            | ChunkType::CHRM
            | ChunkType::SRGB
            | ChunkType::SBIT
    )
}

fn is_apng_doc(doc: &PngDocument) -> bool {
    doc.chunks.iter().any(|c| {
        matches!(
            c.chunk_type,
            ChunkType::ACTL | ChunkType::FCTL | ChunkType::FDAT
        )
    })
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/// Computes a complete, additive byte breakdown of the PNG document.
pub fn analyze_size_breakdown(doc: &PngDocument) -> SizeBreakdown {
    let mut bd = SizeBreakdown {
        signature_bytes: 8,
        trailing_bytes: doc.trailing_data.len(),
        ..Default::default()
    };

    for chunk in &doc.chunks {
        bd.chunk_overhead_bytes += 12;
        let len = chunk.data.len();
        match chunk.chunk_type {
            ChunkType::IDAT => bd.pixel_data_bytes += len,
            ChunkType::ICCP
            | ChunkType::GAMA
            | ChunkType::CHRM
            | ChunkType::SRGB
            | ChunkType::CICP
            | ChunkType::MDCV
            | ChunkType::CLLI
            | ChunkType::SBIT => bd.color_profile_bytes += len,
            ChunkType::PLTE => bd.palette_bytes += len,
            ChunkType::TEXT
            | ChunkType::ZTXT
            | ChunkType::ITXT
            | ChunkType::EXIF
            | ChunkType::TIME => bd.metadata_bytes += len,
            ChunkType::ACTL | ChunkType::FCTL | ChunkType::FDAT => bd.animation_bytes += len,
            _ => bd.ancillary_other_bytes += len,
        }
    }

    bd.total_bytes = bd.signature_bytes
        + bd.pixel_data_bytes
        + bd.color_profile_bytes
        + bd.palette_bytes
        + bd.metadata_bytes
        + bd.animation_bytes
        + bd.ancillary_other_bytes
        + bd.trailing_bytes
        + bd.chunk_overhead_bytes;

    bd
}

/// Quickly estimates guaranteed savings (metadata, trailing bytes, extra IDAT headers)
/// without running full zlib decompression — suitable for instant UI badges.
pub fn estimate_optimization_preview(doc: &PngDocument) -> OptimizationPreview {
    let original_bytes = document_disk_bytes(doc);
    let mut removable_metadata_bytes = 0usize;
    let mut removable_color_profile_bytes = 0usize;
    let mut idat_chunk_count = 0usize;

    for chunk in &doc.chunks {
        if is_strippable_metadata_chunk(chunk.chunk_type) {
            removable_metadata_bytes += chunk.total_disk_len();
        } else if is_strippable_color_profile_chunk(chunk.chunk_type) {
            removable_color_profile_bytes += chunk.total_disk_len();
        } else if chunk.chunk_type == ChunkType::IDAT {
            idat_chunk_count += 1;
        }
    }

    let removable_trailing_bytes = doc.trailing_data.len();
    let idat_overhead_bytes = idat_chunk_count.saturating_sub(1) * 12;
    let estimated_min_saved_bytes =
        removable_metadata_bytes + removable_trailing_bytes + idat_overhead_bytes;

    let is_interlaced = doc
        .first_chunk(ChunkType::IHDR)
        .and_then(|c| IhdrInfo::from_bytes(&c.data).ok())
        .map(|h| h.is_interlaced())
        .unwrap_or(false);

    OptimizationPreview {
        original_bytes,
        removable_metadata_bytes,
        removable_trailing_bytes,
        removable_color_profile_bytes,
        idat_overhead_bytes,
        estimated_min_saved_bytes,
        idat_chunk_count,
        is_apng: is_apng_doc(doc),
        is_interlaced,
    }
}

/// Losslessly optimizes a PNG document according to `options`.
///
/// Guarantees:
/// - Pixel output is 100% lossless.
/// - `IDAT` is ONLY replaced if the recompressed stream is strictly smaller than the original.
/// - APNG and interlaced PNGs gracefully skip re-filtering while still performing safe chunk
///   stripping, IDAT merging, and lossless zlib recompression.
pub fn optimize_png(
    doc: &PngDocument,
    options: &OptimizeOptions,
) -> Result<OptimizeResult, CoreError> {
    let ihdr_chunk = doc
        .first_chunk(ChunkType::IHDR)
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;

    let original_bytes = document_disk_bytes(doc);
    let is_apng = is_apng_doc(doc);
    let is_interlaced = ihdr.is_interlaced();

    let mut out = doc.clone();
    let mut removed_chunks = 0usize;

    if options.strip_trailing {
        out.trailing_data.clear();
    }

    if options.strip_metadata || options.strip_color_profiles {
        let before = out.chunks.len();
        out.chunks.retain(|c| {
            if options.strip_metadata && is_strippable_metadata_chunk(c.chunk_type) {
                return false;
            }
            if options.strip_color_profiles && is_strippable_color_profile_chunk(c.chunk_type) {
                return false;
            }
            true
        });
        removed_chunks += before - out.chunks.len();
    }

    // Collect original IDAT bytes (for merging and/or recompression)
    let idat_positions: Vec<usize> = out
        .chunks
        .iter()
        .enumerate()
        .filter_map(|(i, c)| (c.chunk_type == ChunkType::IDAT).then_some(i))
        .collect();

    let mut chosen_filter = "Original (kept)".to_string();

    if !idat_positions.is_empty() && (options.merge_idat || options.recompress_idat) {
        let total_idat_len: usize = idat_positions
            .iter()
            .map(|&i| out.chunks[i].data.len())
            .sum();
        let mut combined_idat = Vec::with_capacity(total_idat_len);
        for &i in &idat_positions {
            combined_idat.extend_from_slice(&out.chunks[i].data);
        }

        let mut best_idat = combined_idat.clone();

        if options.recompress_idat && !combined_idat.is_empty() {
            let level = options.compression_level.clamp(1, 9);
            if let Ok(decompressed) = zlib_decompress(&combined_idat) {
                // Always try zlib-only recompression of the original scanline stream
                if let Ok(recomp_orig) = zlib_compress(&decompressed, level) {
                    if recomp_orig.len() < best_idat.len() {
                        best_idat = recomp_orig;
                        chosen_filter = if is_apng || is_interlaced {
                            "Original (zlib only)".to_string()
                        } else {
                            "Original Filters".to_string()
                        };
                    }
                }

                // For standard non-interlaced static PNGs, try scanline re-filtering
                if !is_apng
                    && !is_interlaced
                    && ihdr.width > 0
                    && ihdr.height > 0
                    && ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth)
                {
                    let row_len = ihdr.scanline_byte_len(ihdr.width);
                    let height = ihdr.height as usize;
                    let bpp = ihdr.filter_bpp();
                    let expected = row_len.checked_add(1).and_then(|s| s.checked_mul(height));

                    if expected == Some(decompressed.len()) {
                        if let Ok((raw_rows, _orig_filters)) =
                            unfilter_scanlines(&decompressed, height, row_len, bpp)
                        {
                            let strategies: &[FilterStrategy] = if options.try_all_filters {
                                &[
                                    FilterStrategy::Fixed(0),
                                    FilterStrategy::Fixed(1),
                                    FilterStrategy::Fixed(2),
                                    FilterStrategy::Fixed(3),
                                    FilterStrategy::Fixed(4),
                                    FilterStrategy::AdaptiveMinSum,
                                ]
                            } else {
                                &[FilterStrategy::AdaptiveMinSum]
                            };

                            for &strat in strategies {
                                let filtered = filter_scanlines_with_strategy(
                                    &raw_rows, height, row_len, bpp, strat,
                                );
                                if let Ok(compressed) = zlib_compress(&filtered, level) {
                                    if compressed.len() < best_idat.len() {
                                        best_idat = compressed;
                                        chosen_filter = strat.name().to_string();
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let should_merge = options.merge_idat && idat_positions.len() > 1;
        let replaced_payload = best_idat.len() < combined_idat.len();

        if should_merge || replaced_payload {
            let first_idx = idat_positions[0];
            out.chunks[first_idx].data = best_idat;
            refresh_chunk_crc(&mut out.chunks[first_idx]);

            if idat_positions.len() > 1 {
                let extra_count = idat_positions.len() - 1;
                let mut seen_first = false;
                out.chunks.retain(|c| {
                    if c.chunk_type == ChunkType::IDAT {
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
                removed_chunks += extra_count;
            }
        }
    }

    let optimized_bytes = document_disk_bytes(&out);
    let saved_bytes = original_bytes as isize - optimized_bytes as isize;

    Ok(OptimizeResult {
        optimized_doc: out,
        original_bytes,
        optimized_bytes,
        saved_bytes,
        chosen_filter,
        removed_chunks,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::ColorType;

    fn make_synthetic_rgba_doc(width: u32, height: u32, split_idat: bool) -> PngDocument {
        let mut doc = PngDocument::new_empty();
        let ihdr = IhdrInfo {
            width,
            height,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let ihdr_chunk = build_chunk(&mut doc, ChunkType::IHDR, ihdr.to_bytes().to_vec());
        doc.chunks.push(ihdr_chunk);

        let gama = build_chunk(&mut doc, ChunkType::GAMA, 45455u32.to_be_bytes().to_vec());
        doc.chunks.push(gama);

        // Create smooth gradient image (highly compressible with Sub/Up/Paeth, worse with None at level 1)
        let row_len = (width as usize) * 4;
        let mut unfiltered_with_none = Vec::with_capacity((row_len + 1) * height as usize);
        for y in 0..height {
            unfiltered_with_none.push(0u8); // Filter None
            for x in 0..width {
                let r = ((x * 4) % 256) as u8;
                let g = ((y * 4) % 256) as u8;
                let b = (((x + y) * 2) % 256) as u8;
                unfiltered_with_none.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let compressed = zlib_compress(&unfiltered_with_none, 1).unwrap();

        if split_idat && compressed.len() > 20 {
            let mid = compressed.len() / 2;
            let idat1 = build_chunk(&mut doc, ChunkType::IDAT, compressed[..mid].to_vec());
            let idat2 = build_chunk(&mut doc, ChunkType::IDAT, compressed[mid..].to_vec());
            doc.chunks.push(idat1);
            doc.chunks.push(idat2);
        } else {
            let idat = build_chunk(&mut doc, ChunkType::IDAT, compressed);
            doc.chunks.push(idat);
        }

        let mut text_data = b"Comment\0".to_vec();
        text_data.extend_from_slice(b"Synthetic test metadata payload to strip");
        let text_chunk = build_chunk(&mut doc, ChunkType::TEXT, text_data);
        doc.chunks.push(text_chunk);

        let iend = build_chunk(&mut doc, ChunkType::IEND, Vec::new());
        doc.chunks.push(iend);

        doc.trailing_data = b"TRAILING_JUNK_BYTES".to_vec();
        doc
    }

    #[test]
    fn size_breakdown_sums_to_total_bytes() {
        let doc = make_synthetic_rgba_doc(32, 32, true);
        let bd = analyze_size_breakdown(&doc);
        let sum = bd.signature_bytes
            + bd.pixel_data_bytes
            + bd.color_profile_bytes
            + bd.palette_bytes
            + bd.metadata_bytes
            + bd.animation_bytes
            + bd.ancillary_other_bytes
            + bd.trailing_bytes
            + bd.chunk_overhead_bytes;
        assert_eq!(sum, bd.total_bytes);
        assert_eq!(bd.total_bytes, document_disk_bytes(&doc));
        assert_eq!(bd.signature_bytes, 8);
        assert_eq!(bd.trailing_bytes, b"TRAILING_JUNK_BYTES".len());
        assert!(bd.metadata_bytes > 0);
        assert!(bd.color_profile_bytes == 4);
    }

    #[test]
    fn optimize_png_strips_merges_and_recompresses_losslessly() {
        let doc = make_synthetic_rgba_doc(64, 64, true);
        let orig_idat: Vec<u8> = doc
            .chunks_of_type(ChunkType::IDAT)
            .flat_map(|c| c.data.iter().copied())
            .collect();
        let orig_decompressed = zlib_decompress(&orig_idat).unwrap();
        let (orig_pixels, _) = unfilter_scanlines(&orig_decompressed, 64, 64 * 4, 4).unwrap();

        let opts = OptimizeOptions {
            strip_metadata: true,
            strip_trailing: true,
            strip_color_profiles: false,
            merge_idat: true,
            recompress_idat: true,
            try_all_filters: true,
            compression_level: 9,
        };
        let res = optimize_png(&doc, &opts).unwrap();

        assert!(res.saved_bytes > 0);
        assert!(res.optimized_bytes < res.original_bytes);
        assert!(res.optimized_doc.trailing_data.is_empty());
        assert_eq!(
            res.optimized_doc.chunks_of_type(ChunkType::IDAT).count(),
            1
        );
        assert_eq!(
            res.optimized_doc.chunks_of_type(ChunkType::TEXT).count(),
            0
        );
        // gAMA preserved when strip_color_profiles == false
        assert_eq!(
            res.optimized_doc.chunks_of_type(ChunkType::GAMA).count(),
            1
        );
        assert!(res.removed_chunks >= 2); // 1 TEXT + 1 merged IDAT

        // Verify 100% lossless pixel equality!
        let new_idat = &res
            .optimized_doc
            .first_chunk(ChunkType::IDAT)
            .unwrap()
            .data;
        let new_decompressed = zlib_decompress(new_idat).unwrap();
        let (new_pixels, _) = unfilter_scanlines(&new_decompressed, 64, 64 * 4, 4).unwrap();
        assert_eq!(orig_pixels, new_pixels);
    }

    #[test]
    fn optimize_never_inflates_already_optimal_idat() {
        let doc = make_synthetic_rgba_doc(32, 32, false);
        let first = optimize_png(
            &doc,
            &OptimizeOptions {
                strip_metadata: true,
                strip_trailing: true,
                strip_color_profiles: true,
                merge_idat: true,
                recompress_idat: true,
                try_all_filters: true,
                compression_level: 9,
            },
        )
        .unwrap();

        // Running again at low compression level must never inflate
        let second = optimize_png(
            &first.optimized_doc,
            &OptimizeOptions {
                strip_metadata: false,
                strip_trailing: false,
                strip_color_profiles: false,
                merge_idat: false,
                recompress_idat: true,
                try_all_filters: false,
                compression_level: 1,
            },
        )
        .unwrap();
        assert_eq!(second.saved_bytes, 0);
        assert_eq!(second.optimized_bytes, first.optimized_bytes);
    }

    #[test]
    fn estimate_preview_matches_actual_minimums() {
        let doc = make_synthetic_rgba_doc(32, 32, true);
        let preview = estimate_optimization_preview(&doc);
        assert_eq!(preview.idat_chunk_count, 2);
        assert_eq!(preview.idat_overhead_bytes, 12);
        assert!(preview.removable_metadata_bytes > 0);
        assert_eq!(preview.removable_trailing_bytes, b"TRAILING_JUNK_BYTES".len());
        assert!(!preview.is_apng);
        assert!(!preview.is_interlaced);
        assert!(preview.estimated_min_saved_bytes > 0);
    }

    #[test]
    fn all_filter_strategies_roundtrip_exactly() {
        let width = 19usize;
        let height = 13usize;
        let bpp = 3usize;
        let row_len = width * bpp;
        let mut raw = vec![0u8; row_len * height];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i * 73 + (i / row_len) * 19) % 256) as u8;
        }

        for strat in [
            FilterStrategy::Fixed(0),
            FilterStrategy::Fixed(1),
            FilterStrategy::Fixed(2),
            FilterStrategy::Fixed(3),
            FilterStrategy::Fixed(4),
            FilterStrategy::AdaptiveMinSum,
        ] {
            let filtered = filter_scanlines_with_strategy(&raw, height, row_len, bpp, strat);
            let (recovered, _) = unfilter_scanlines(&filtered, height, row_len, bpp).unwrap();
            assert_eq!(raw, recovered, "Failed roundtrip for {:?}", strat);
        }
    }

    #[test]
    fn optimize_all_builtin_samples_losslessly_including_apng() {
        for preset in crate::samples::list_sample_presets() {
            if preset.id == "corrupted_demo" {
                // Intentionally damaged sample for the Repair Lab; skip lossless-valid check.
                continue;
            }
            let doc = crate::samples::generate_sample_png(preset.id).unwrap();
            let before_dec =
                crate::decoder::decode_document(&doc, &crate::types::PreviewOptions::default())
                    .unwrap();
            let res = optimize_png(&doc, &OptimizeOptions::default()).unwrap();
            assert!(
                res.saved_bytes >= 0,
                "Optimizer inflated sample {}",
                preset.id
            );
            let after_dec = crate::decoder::decode_document(
                &res.optimized_doc,
                &crate::types::PreviewOptions::default(),
            )
            .unwrap();
            assert_eq!(
                before_dec.image.pixels, after_dec.image.pixels,
                "Optimizer changed pixels on sample {}",
                preset.id
            );
            let issues = crate::validator::validate_document(&res.optimized_doc);
            assert!(
                issues
                    .iter()
                    .all(|i| i.severity != crate::types::ValidationSeverity::Error),
                "Optimized sample {} has validation errors: {:?}",
                preset.id,
                issues
            );
        }
    }
}
