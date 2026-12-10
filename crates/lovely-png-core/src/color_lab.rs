use crate::optimize::{
    build_chunk, filter_scanlines_adaptive, refresh_chunk_crc, unfilter_scanlines, zlib_compress,
    zlib_decompress,
};
use crate::types::{
    ChrmInfo, ChunkType, ColorType, CoreError, IhdrInfo, PngDocument, RgbaImageBuffer,
};
use serde::{Deserialize, Serialize};

const ADAM7_X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

/// Single indexed-color palette entry combining `PLTE` RGB, `tRNS` alpha, and canvas usage count.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PaletteEntry {
    pub index: u8,
    pub rgb: [u8; 3],
    pub alpha: u8,
    pub pixel_count: usize,
}

// ---------------------------------------------------------------------------
// Internal spec-legal chunk placement helpers
// ---------------------------------------------------------------------------

/// Computes a spec-legal insertion index strictly after `IHDR` and strictly before `PLTE`,
/// `IDAT`, `fcTL`, and `IEND` (suitable for `gAMA`, `sRGB`, `iCCP`, `cHRM`, `pHYs`).
fn pre_plte_insertion_index(doc: &PngDocument) -> usize {
    let min_after_ihdr = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IHDR)
        .map(|i| i + 1)
        .unwrap_or(0);

    let limit = doc
        .chunks
        .iter()
        .position(|c| {
            matches!(
                c.chunk_type,
                ChunkType::PLTE | ChunkType::IDAT | ChunkType::FCTL | ChunkType::IEND
            )
        })
        .unwrap_or(doc.chunks.len());

    limit.max(min_after_ihdr).min(doc.chunks.len())
}

/// Computes a spec-legal insertion index strictly after `IHDR` and `PLTE` (if present),
/// and strictly before `IDAT`, `fcTL`, and `IEND` (suitable for `tRNS` and `bKGD`).
fn post_plte_pre_idat_insertion_index(doc: &PngDocument) -> usize {
    let after_ihdr = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IHDR)
        .map(|i| i + 1)
        .unwrap_or(0);

    if let Some(plte_idx) = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::PLTE)
    {
        return (plte_idx + 1).max(after_ihdr).min(doc.chunks.len());
    }

    let before_data = doc
        .chunks
        .iter()
        .position(|c| {
            matches!(
                c.chunk_type,
                ChunkType::IDAT | ChunkType::FCTL | ChunkType::IEND
            )
        })
        .unwrap_or(doc.chunks.len());

    before_data.max(after_ihdr).min(doc.chunks.len())
}

fn upsert_chunk_at(
    doc: &mut PngDocument,
    chunk_type: ChunkType,
    data: Vec<u8>,
    insert_index: usize,
) {
    if let Some(existing) = doc.chunks.iter_mut().find(|c| c.chunk_type == chunk_type) {
        existing.data = data;
        refresh_chunk_crc(existing);
        return;
    }
    let chunk = build_chunk(doc, chunk_type, data);
    let idx = insert_index.min(doc.chunks.len());
    doc.chunks.insert(idx, chunk);
}

fn remove_chunks_of_type(doc: &mut PngDocument, chunk_type: ChunkType) -> bool {
    let before = doc.chunks.len();
    doc.chunks.retain(|c| c.chunk_type != chunk_type);
    doc.chunks.len() < before
}

// ---------------------------------------------------------------------------
// Interactive Palette (PLTE / tRNS) APIs
// ---------------------------------------------------------------------------

/// Reads the `PLTE` palette merged with optional `tRNS` alpha values and optional per-pixel
/// usage counts from decoded `palette_indices`.
pub fn read_palette(doc: &PngDocument, palette_indices: Option<&[u8]>) -> Vec<PaletteEntry> {
    let Some(plte) = doc.first_chunk(ChunkType::PLTE) else {
        return Vec::new();
    };
    let count = (plte.data.len() / 3).min(256);
    let trns = doc.first_chunk(ChunkType::TRNS).map(|c| c.data.as_slice());

    let mut hist = [0usize; 256];
    if let Some(indices) = palette_indices {
        for &idx in indices {
            hist[idx as usize] += 1;
        }
    }

    let mut entries = Vec::with_capacity(count);
    for (i, &pixel_count) in hist.iter().enumerate().take(count) {
        let off = i * 3;
        let rgb = [plte.data[off], plte.data[off + 1], plte.data[off + 2]];
        let alpha = trns.and_then(|t| t.get(i).copied()).unwrap_or(255);
        entries.push(PaletteEntry {
            index: i as u8,
            rgb,
            alpha,
            pixel_count,
        });
    }
    entries
}

/// Sets the RGB color of palette slot `index` inside `PLTE` and updates CRC.
pub fn set_palette_color(
    doc: &mut PngDocument,
    index: u8,
    rgb: [u8; 3],
) -> Result<(), CoreError> {
    let plte = doc
        .chunks
        .iter_mut()
        .find(|c| c.chunk_type == ChunkType::PLTE)
        .ok_or(CoreError::MissingPlte)?;

    let count = plte.data.len() / 3;
    if (index as usize) >= count {
        return Err(CoreError::InvalidPlte(format!(
            "Palette index {} out of bounds (palette has {} entries)",
            index, count
        )));
    }

    let off = (index as usize) * 3;
    plte.data[off..off + 3].copy_from_slice(&rgb);
    refresh_chunk_crc(plte);
    Ok(())
}

/// Sets the alpha opacity (`0..=255`) of palette slot `index`, automatically creating
/// or resizing the `tRNS` chunk in spec-legal position (after `PLTE`, before `IDAT`).
pub fn set_palette_alpha(
    doc: &mut PngDocument,
    index: u8,
    alpha: u8,
) -> Result<(), CoreError> {
    let plte_count = doc
        .first_chunk(ChunkType::PLTE)
        .ok_or(CoreError::MissingPlte)?
        .data
        .len()
        / 3;

    if (index as usize) >= plte_count {
        return Err(CoreError::InvalidPlte(format!(
            "Palette index {} out of bounds (palette has {} entries)",
            index, plte_count
        )));
    }

    let idx = index as usize;
    if let Some(trns) = doc.chunks.iter_mut().find(|c| c.chunk_type == ChunkType::TRNS) {
        if trns.data.len() <= idx {
            trns.data.resize(idx + 1, 255);
        }
        trns.data[idx] = alpha;
        // Trim redundant trailing opaque (255) bytes for compact PNGs
        while trns.data.last() == Some(&255) {
            trns.data.pop();
        }
        if trns.data.is_empty() {
            remove_chunks_of_type(doc, ChunkType::TRNS);
        } else {
            refresh_chunk_crc(trns);
        }
    } else if alpha < 255 {
        let mut trns_data = vec![255u8; idx + 1];
        trns_data[idx] = alpha;
        let pos = post_plte_pre_idat_insertion_index(doc);
        let chunk = build_chunk(doc, ChunkType::TRNS, trns_data);
        doc.chunks.insert(pos, chunk);
    }

    Ok(())
}

fn remap_indexed_row(row: &mut [u8], width: u32, bit_depth: u8, idx_a: u8, idx_b: u8) {
    let swap_idx = |v: u8| -> u8 {
        if v == idx_a {
            idx_b
        } else if v == idx_b {
            idx_a
        } else {
            v
        }
    };

    match bit_depth {
        8 => {
            for b in row.iter_mut().take(width as usize) {
                *b = swap_idx(*b);
            }
        }
        4 => {
            for x in 0..(width as usize) {
                let byte_i = x / 2;
                let shift = if x % 2 == 0 { 4 } else { 0 };
                let cur = (row[byte_i] >> shift) & 0x0F;
                let next = swap_idx(cur) & 0x0F;
                row[byte_i] = (row[byte_i] & !(0x0F << shift)) | (next << shift);
            }
        }
        2 => {
            for x in 0..(width as usize) {
                let byte_i = x / 4;
                let shift = 6 - (x % 4) * 2;
                let cur = (row[byte_i] >> shift) & 0x03;
                let next = swap_idx(cur) & 0x03;
                row[byte_i] = (row[byte_i] & !(0x03 << shift)) | (next << shift);
            }
        }
        1 => {
            for x in 0..(width as usize) {
                let byte_i = x / 8;
                let shift = 7 - (x % 8);
                let cur = (row[byte_i] >> shift) & 0x01;
                let next = swap_idx(cur) & 0x01;
                row[byte_i] = (row[byte_i] & !(0x01 << shift)) | (next << shift);
            }
        }
        _ => {}
    }
}

fn remap_compressed_indexed_stream(
    ihdr: &IhdrInfo,
    compressed: &[u8],
    idx_a: u8,
    idx_b: u8,
) -> Result<Vec<u8>, CoreError> {
    let decompressed = zlib_decompress(compressed)?;
    let bpp = ihdr.filter_bpp();

    let refiltered = if !ihdr.is_interlaced() {
        let row_len = ihdr.scanline_byte_len(ihdr.width);
        let height = ihdr.height as usize;
        let (mut raw, _) = unfilter_scanlines(&decompressed, height, row_len, bpp)?;
        for y in 0..height {
            let row = &mut raw[y * row_len..(y + 1) * row_len];
            remap_indexed_row(row, ihdr.width, ihdr.bit_depth, idx_a, idx_b);
        }
        filter_scanlines_adaptive(&raw, height, row_len, bpp)
    } else {
        let mut cursor = 0usize;
        let mut out = Vec::with_capacity(decompressed.len());
        for pass in 0..7 {
            let xs = ADAM7_X_START[pass];
            let xstep = ADAM7_X_STEP[pass];
            let ys = ADAM7_Y_START[pass];
            let ystep = ADAM7_Y_STEP[pass];
            if ihdr.width <= xs || ihdr.height <= ys {
                continue;
            }
            let pass_w = (ihdr.width - xs).div_ceil(xstep);
            let pass_h = (ihdr.height - ys).div_ceil(ystep) as usize;
            let row_len = ihdr.scanline_byte_len(pass_w);
            let pass_bytes = row_len
                .checked_add(1)
                .and_then(|s| s.checked_mul(pass_h))
                .ok_or(CoreError::InvalidScanlineLength {
                    expected: usize::MAX,
                    actual: decompressed.len(),
                })?;
            let pass_end = cursor
                .checked_add(pass_bytes)
                .ok_or(CoreError::InvalidScanlineLength {
                    expected: usize::MAX,
                    actual: decompressed.len(),
                })?;
            if pass_end > decompressed.len() {
                return Err(CoreError::InvalidScanlineLength {
                    expected: pass_end,
                    actual: decompressed.len(),
                });
            }
            let (mut raw, _) =
                unfilter_scanlines(&decompressed[cursor..pass_end], pass_h, row_len, bpp)?;
            cursor = pass_end;

            for y in 0..pass_h {
                let row = &mut raw[y * row_len..(y + 1) * row_len];
                remap_indexed_row(row, pass_w, ihdr.bit_depth, idx_a, idx_b);
            }
            out.extend_from_slice(&filter_scanlines_adaptive(&raw, pass_h, row_len, bpp));
        }
        out
    };

    zlib_compress(&refiltered, 6)
}

/// Swaps two palette entries (`idx_a` and `idx_b`) in `PLTE` and `tRNS`.
///
/// - `remap_pixels = false`: **Creative palette swap** — swaps the RGB/alpha colors so the image
///   immediately changes colors without touching `IDAT`.
/// - `remap_pixels = true`: **Lossless palette reorder** — swaps `PLTE` + `tRNS` (and `bKGD`/`hIST`
///   if indexed) AND remaps every pixel index inside `IDAT` (and APNG `fdAT` frames if present)
///   so the rendered image remains 100% visually identical while palette slot order changes!
pub fn swap_palette_entries(
    doc: &mut PngDocument,
    idx_a: u8,
    idx_b: u8,
    remap_pixels: bool,
) -> Result<(), CoreError> {
    let plte_count = doc
        .first_chunk(ChunkType::PLTE)
        .ok_or(CoreError::MissingPlte)?
        .data
        .len()
        / 3;

    let a = idx_a as usize;
    let b = idx_b as usize;
    if a >= plte_count || b >= plte_count {
        return Err(CoreError::InvalidPlte(format!(
            "Palette swap indices ({idx_a}, {idx_b}) out of bounds for {plte_count} entries"
        )));
    }
    if idx_a == idx_b {
        return Ok(());
    }

    // If remapping pixels, prepare remapped IDAT (and any APNG fdAT frames) first so errors leave doc untouched!
    let mut remapped_fdat_frames: Vec<(Vec<crate::types::ChunkId>, Vec<u8>)> = Vec::new();
    let remapped_idat = if remap_pixels {
        let ihdr_chunk = doc
            .first_chunk(ChunkType::IHDR)
            .ok_or(CoreError::MissingIhdr)?;
        let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;
        if ihdr.color_type != ColorType::Indexed {
            return Err(CoreError::InvalidChunkData(
                "remap_pixels requires an Indexed (color type 3) PNG".to_string(),
            ));
        }
        if !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
            return Err(CoreError::InvalidIhdr(format!(
                "Invalid Indexed bit depth {}",
                ihdr.bit_depth
            )));
        }
        if ihdr.width == 0 || ihdr.height == 0 || ihdr.compression != 0 || ihdr.filter != 0 || ihdr.interlace > 1 {
            return Err(CoreError::InvalidIhdr(format!(
                "Invalid IHDR parameters for pixel remap ({}x{}, comp={}, filt={}, interlace={})",
                ihdr.width, ihdr.height, ihdr.compression, ihdr.filter, ihdr.interlace
            )));
        }
        if ihdr.bit_depth < 8 {
            let max_addressable = 1usize << ihdr.bit_depth;
            if a >= max_addressable || b >= max_addressable {
                return Err(CoreError::InvalidPlte(format!(
                    "Cannot losslessly remap indices ({idx_a}, {idx_b}) for {}-bit Indexed PNG (max index {})",
                    ihdr.bit_depth,
                    max_addressable - 1
                )));
            }
        }

        let combined_idat: Vec<u8> = doc
            .chunks_of_type(ChunkType::IDAT)
            .flat_map(|c| c.data.iter().copied())
            .collect();
        if combined_idat.is_empty() {
            return Err(CoreError::MissingIdat);
        }
        let new_idat = remap_compressed_indexed_stream(&ihdr, &combined_idat, idx_a, idx_b)?;

        // Also remap APNG fdAT frames if this is an indexed APNG
        let total_fdat_count = doc.chunks_of_type(ChunkType::FDAT).count();
        if total_fdat_count > 0 {
            let anim = crate::apng::parse_apng_info(doc).ok_or_else(|| {
                CoreError::InvalidChunkData(
                    "Cannot remap pixels on malformed APNG with fdAT chunks".to_string(),
                )
            })?;
            let mut matched_fdats = 0usize;
            for frame in &anim.frames {
                if frame.uses_idat {
                    continue;
                }
                matched_fdats += frame.data_chunk_ids.len();
                if frame.width == 0 || frame.height == 0 {
                    return Err(CoreError::InvalidChunkData(format!(
                        "APNG frame {} has zero dimension",
                        frame.frame_index
                    )));
                }
                let mut fdat_stream = Vec::with_capacity(frame.payload_bytes);
                for &cid in &frame.data_chunk_ids {
                    let c = doc
                        .chunk_by_id(cid)
                        .ok_or(CoreError::ChunkNotFound(cid))?;
                    if c.data.len() < 4 {
                        return Err(CoreError::InvalidChunkData(
                            "fdAT chunk shorter than 4-byte sequence number".to_string(),
                        ));
                    }
                    fdat_stream.extend_from_slice(&c.data[4..]);
                }
                let frame_ihdr = IhdrInfo {
                    width: frame.width,
                    height: frame.height,
                    ..ihdr
                };
                let remapped_stream =
                    remap_compressed_indexed_stream(&frame_ihdr, &fdat_stream, idx_a, idx_b)?;
                remapped_fdat_frames.push((frame.data_chunk_ids.clone(), remapped_stream));
            }
            if matched_fdats != total_fdat_count {
                return Err(CoreError::InvalidChunkData(
                    "Orphan fdAT chunks found outside APNG frames; aborting lossless pixel remap"
                        .to_string(),
                ));
            }
        }

        Some(new_idat)
    } else {
        None
    };

    // 1. Swap PLTE RGB entries
    if let Some(plte) = doc.chunks.iter_mut().find(|c| c.chunk_type == ChunkType::PLTE) {
        let off_a = a * 3;
        let off_b = b * 3;
        for ch in 0..3 {
            plte.data.swap(off_a + ch, off_b + ch);
        }
        refresh_chunk_crc(plte);
    }

    // 2. Swap tRNS alpha entries if present
    if let Some(trns) = doc.chunks.iter_mut().find(|c| c.chunk_type == ChunkType::TRNS) {
        let alpha_a = trns.data.get(a).copied().unwrap_or(255);
        let alpha_b = trns.data.get(b).copied().unwrap_or(255);
        if alpha_a != alpha_b {
            let needed = a.max(b) + 1;
            if trns.data.len() < needed {
                trns.data.resize(needed, 255);
            }
            trns.data[a] = alpha_b;
            trns.data[b] = alpha_a;
            while trns.data.last() == Some(&255) {
                trns.data.pop();
            }
            if trns.data.is_empty() {
                remove_chunks_of_type(doc, ChunkType::TRNS);
            } else {
                refresh_chunk_crc(trns);
            }
        }
    }

    // 3. Apply remapped IDAT (plus indexed bKGD and hIST if present)
    if let Some(new_idat) = remapped_idat {
        if let Some(bkgd) = doc.chunks.iter_mut().find(|c| c.chunk_type == ChunkType::BKGD) {
            if bkgd.data.len() == 1 {
                if bkgd.data[0] == idx_a {
                    bkgd.data[0] = idx_b;
                    refresh_chunk_crc(bkgd);
                } else if bkgd.data[0] == idx_b {
                    bkgd.data[0] = idx_a;
                    refresh_chunk_crc(bkgd);
                }
            }
        }

        if let Some(hist) = doc.chunks.iter_mut().find(|c| c.chunk_type == ChunkType::HIST) {
            if hist.data.len() >= (a.max(b) + 1) * 2 {
                hist.data.swap(a * 2, b * 2);
                hist.data.swap(a * 2 + 1, b * 2 + 1);
                refresh_chunk_crc(hist);
            }
        }

        let mut replaced = false;
        doc.chunks.retain_mut(|c| {
            if c.chunk_type == ChunkType::IDAT {
                if !replaced {
                    c.data = new_idat.clone();
                    refresh_chunk_crc(c);
                    replaced = true;
                    true
                } else {
                    false
                }
            } else {
                true
            }
        });

        // Apply remapped APNG fdAT frames (merging multi-chunk fdAT per frame & renumbering seqs)
        if !remapped_fdat_frames.is_empty() {
            let mut extra_fdat_ids = std::collections::HashSet::new();
            for (chunk_ids, new_stream) in &remapped_fdat_frames {
                if let Some(&first_id) = chunk_ids.first() {
                    if let Some(chunk) = doc.chunk_by_id_mut(first_id) {
                        let mut new_data = Vec::with_capacity(4 + new_stream.len());
                        new_data.extend_from_slice(&[0, 0, 0, 0]);
                        new_data.extend_from_slice(new_stream);
                        chunk.data = new_data;
                    }
                    for &extra_id in &chunk_ids[1..] {
                        extra_fdat_ids.insert(extra_id);
                    }
                }
            }
            if !extra_fdat_ids.is_empty() {
                doc.chunks.retain(|c| !extra_fdat_ids.contains(&c.id));
            }
            let mut seq = 0u32;
            for chunk in &mut doc.chunks {
                if matches!(chunk.chunk_type, ChunkType::FCTL | ChunkType::FDAT)
                    && chunk.data.len() >= 4
                {
                    chunk.data[0..4].copy_from_slice(&seq.to_be_bytes());
                    seq = seq.saturating_add(1);
                    refresh_chunk_crc(chunk);
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Friendly Color & Physical Chunk Upserters / Removers
// ---------------------------------------------------------------------------

/// Sets or inserts a `gAMA` chunk (`gamma` e.g. `0.45455` for standard 1/2.2) before `PLTE`/`IDAT`.
pub fn set_gamma(doc: &mut PngDocument, gamma: f32) {
    let clamped = gamma.clamp(0.01, 10.0);
    let encoded = (clamped * 100_000.0).round() as u32;
    let pos = pre_plte_insertion_index(doc);
    upsert_chunk_at(doc, ChunkType::GAMA, encoded.to_be_bytes().to_vec(), pos);
}

/// Removes any `gAMA` chunk from the document. Returns `true` if removed.
pub fn remove_gamma(doc: &mut PngDocument) -> bool {
    remove_chunks_of_type(doc, ChunkType::GAMA)
}

/// Sets or inserts an `sRGB` chunk (`intent`: `0=Perceptual`, `1=Relative`, `2=Saturation`, `3=Absolute`)
/// before `PLTE`/`IDAT`.
pub fn set_srgb(doc: &mut PngDocument, intent: u8) {
    let pos = pre_plte_insertion_index(doc);
    upsert_chunk_at(doc, ChunkType::SRGB, vec![intent.min(3)], pos);
}

/// Removes any `sRGB` chunk from the document. Returns `true` if removed.
pub fn remove_srgb(doc: &mut PngDocument) -> bool {
    remove_chunks_of_type(doc, ChunkType::SRGB)
}

/// Sets or inserts a spec-compliant `bKGD` chunk tailored to the document's `IHDR` color type
/// and bit depth, placed after `PLTE` (if any) and before `IDAT`.
pub fn set_bkgd_rgb(doc: &mut PngDocument, rgb: [u8; 3]) {
    let ihdr = doc
        .first_chunk(ChunkType::IHDR)
        .and_then(|c| IhdrInfo::from_bytes(&c.data).ok());

    let data = match ihdr {
        Some(h) if h.color_type == ColorType::Indexed => {
            // Pick closest palette entry in PLTE
            let palette = read_palette(doc, None);
            let best_idx = palette
                .iter()
                .min_by_key(|e| {
                    let dr = e.rgb[0] as i32 - rgb[0] as i32;
                    let dg = e.rgb[1] as i32 - rgb[1] as i32;
                    let db = e.rgb[2] as i32 - rgb[2] as i32;
                    dr * dr + dg * dg + db * db
                })
                .map(|e| e.index)
                .unwrap_or(0);
            vec![best_idx]
        }
        Some(h)
            if matches!(
                h.color_type,
                ColorType::Grayscale | ColorType::GrayscaleAlpha
            ) =>
        {
            let luma = (0.299 * rgb[0] as f32 + 0.587 * rgb[1] as f32 + 0.114 * rgb[2] as f32)
                .round()
                .clamp(0.0, 255.0) as u16;
            let scaled = match h.bit_depth {
                16 => luma * 257,
                8 => luma,
                4 => (luma * 15 + 127) / 255,
                2 => (luma * 3 + 127) / 255,
                1 => u16::from(luma >= 128),
                _ => luma,
            };
            scaled.to_be_bytes().to_vec()
        }
        Some(h) if h.bit_depth == 16 => {
            let mut out = Vec::with_capacity(6);
            for c in rgb {
                out.extend_from_slice(&((c as u16) * 257).to_be_bytes());
            }
            out
        }
        _ => {
            let mut out = Vec::with_capacity(6);
            for c in rgb {
                out.extend_from_slice(&(c as u16).to_be_bytes());
            }
            out
        }
    };

    let pos = post_plte_pre_idat_insertion_index(doc);
    upsert_chunk_at(doc, ChunkType::BKGD, data, pos);
}

/// Removes any `bKGD` chunk from the document. Returns `true` if removed.
pub fn remove_bkgd(doc: &mut PngDocument) -> bool {
    remove_chunks_of_type(doc, ChunkType::BKGD)
}

/// Sets or inserts a raw native-depth `bKGD` chunk (2-byte Grayscale or 6-byte RGB/RGBA
/// big-endian 16-bit sample values) in spec-legal pre-`IDAT` position.
///
/// - For `Grayscale` / `GrayscaleAlpha`: expects `values.len() == 1` (writes 2 bytes).
/// - For `Rgb` / `Rgba`: expects `values.len() == 3` (writes 6 bytes).
pub fn set_bkgd_raw16(doc: &PngDocument, values: &[u16]) -> Result<PngDocument, CoreError> {
    let ihdr_chunk = doc
        .first_chunk(ChunkType::IHDR)
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;

    let expected_len = match ihdr.color_type {
        ColorType::Grayscale | ColorType::GrayscaleAlpha => 1usize,
        ColorType::Rgb | ColorType::Rgba => 3usize,
        ColorType::Indexed => {
            return Err(CoreError::InvalidChunkData(
                "set_bkgd_raw16 supports Grayscale/GrayscaleAlpha (1 value) or RGB/RGBA (3 values), not Indexed PNGs".to_string(),
            ));
        }
    };

    if values.len() != expected_len {
        return Err(CoreError::InvalidChunkData(format!(
            "bKGD for {:?} requires {} u16 sample value(s), got {}",
            ihdr.color_type,
            expected_len,
            values.len()
        )));
    }

    if ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) && ihdr.bit_depth < 16 {
        let max_val = ((1u32 << ihdr.bit_depth) - 1) as u16;
        if let Some(&oob) = values.iter().find(|&&v| v > max_val) {
            return Err(CoreError::InvalidChunkData(format!(
                "bKGD sample value {oob} exceeds max {max_val} for {}-bit PNG",
                ihdr.bit_depth
            )));
        }
    }

    let mut data = Vec::with_capacity(expected_len * 2);
    for &v in values {
        data.extend_from_slice(&v.to_be_bytes());
    }

    let mut out = doc.clone();
    let pos = post_plte_pre_idat_insertion_index(&out);
    upsert_chunk_at(&mut out, ChunkType::BKGD, data, pos);
    Ok(out)
}

/// Sets or inserts a raw native-depth `tRNS` chunk (2-byte Grayscale or 6-byte RGB
/// big-endian 16-bit sample values) in spec-legal pre-`IDAT` position.
///
/// - For `Grayscale`: expects `values.len() == 1` (writes 2 bytes).
/// - For `Rgb`: expects `values.len() == 3` (writes 6 bytes).
pub fn set_trns_raw16(doc: &PngDocument, values: &[u16]) -> Result<PngDocument, CoreError> {
    let ihdr_chunk = doc
        .first_chunk(ChunkType::IHDR)
        .ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;

    let expected_len = match ihdr.color_type {
        ColorType::Grayscale => 1usize,
        ColorType::Rgb => 3usize,
        ColorType::GrayscaleAlpha | ColorType::Rgba => {
            return Err(CoreError::InvalidChunkData(
                "tRNS is forbidden for PNG color types that already include an alpha channel"
                    .to_string(),
            ));
        }
        ColorType::Indexed => {
            return Err(CoreError::InvalidChunkData(
                "set_trns_raw16 supports Grayscale (1 value / 2 bytes) or RGB (3 values / 6 bytes), not Indexed PNGs".to_string(),
            ));
        }
    };

    if values.len() != expected_len {
        return Err(CoreError::InvalidChunkData(format!(
            "tRNS for {:?} requires {} u16 sample value(s), got {}",
            ihdr.color_type,
            expected_len,
            values.len()
        )));
    }

    if ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) && ihdr.bit_depth < 16 {
        let max_val = ((1u32 << ihdr.bit_depth) - 1) as u16;
        if let Some(&oob) = values.iter().find(|&&v| v > max_val) {
            return Err(CoreError::InvalidChunkData(format!(
                "tRNS sample value {oob} exceeds max {max_val} for {}-bit PNG",
                ihdr.bit_depth
            )));
        }
    }

    let mut data = Vec::with_capacity(expected_len * 2);
    for &v in values {
        data.extend_from_slice(&v.to_be_bytes());
    }

    let mut out = doc.clone();
    let pos = post_plte_pre_idat_insertion_index(&out);
    upsert_chunk_at(&mut out, ChunkType::TRNS, data, pos);
    Ok(out)
}

/// Reads a structured `ChrmInfo` from the document's `cHRM` chunk, if present and valid (32 bytes).
pub fn read_chrm(doc: &PngDocument) -> Option<ChrmInfo> {
    let chunk = doc.first_chunk(ChunkType::CHRM)?;
    ChrmInfo::from_bytes(&chunk.data).ok()
}

/// Sets or inserts a 32-byte `cHRM` chunk in spec-legal pre-`PLTE`/pre-`IDAT` position.
pub fn set_chrm(doc: &mut PngDocument, chrm: ChrmInfo) {
    let pos = pre_plte_insertion_index(doc);
    upsert_chunk_at(doc, ChunkType::CHRM, chrm.to_bytes(), pos);
}

/// Removes any `cHRM` chunk from the document. Returns `true` if removed.
pub fn remove_chrm(doc: &mut PngDocument) -> bool {
    remove_chunks_of_type(doc, ChunkType::CHRM)
}

/// Sets or inserts a `pHYs` chunk from DPI values (converted to pixels-per-meter, unit = `1`).
pub fn set_phys_dpi(doc: &mut PngDocument, dpi_x: f32, dpi_y: f32) {
    let ppu_x = (dpi_x.max(1.0) / 0.0254).round() as u32;
    let ppu_y = (dpi_y.max(1.0) / 0.0254).round() as u32;
    set_phys_raw(doc, ppu_x, ppu_y, 1);
}

/// Sets or inserts a `pHYs` chunk from raw `ppu_x`, `ppu_y`, and `unit` (`0=unknown`, `1=meter`)
/// in a spec-legal pre-`IDAT` position.
pub fn set_phys_raw(doc: &mut PngDocument, ppu_x: u32, ppu_y: u32, unit: u8) {
    let mut data = Vec::with_capacity(9);
    data.extend_from_slice(&ppu_x.to_be_bytes());
    data.extend_from_slice(&ppu_y.to_be_bytes());
    data.push(if unit == 1 { 1 } else { 0 });
    let pos = pre_plte_insertion_index(doc);
    upsert_chunk_at(doc, ChunkType::PHYS, data, pos);
}

/// Removes any `pHYs` chunk from the document. Returns `true` if removed.
pub fn remove_phys(doc: &mut PngDocument) -> bool {
    remove_chunks_of_type(doc, ChunkType::PHYS)
}

/// Reads the embedded `iCCP` profile name and its decompressed ICC profile byte size.
pub fn read_iccp_info(doc: &PngDocument) -> Option<(String, usize)> {
    let chunk = doc.first_chunk(ChunkType::ICCP)?;
    let nul = chunk.data.iter().position(|&b| b == 0)?;
    if nul + 2 > chunk.data.len() {
        return None;
    }
    let name: String = chunk.data[..nul].iter().map(|&b| b as char).collect();
    let compressed = &chunk.data[nul + 2..];
    let decompressed_len = zlib_decompress(compressed).ok()?.len();
    Some((name, decompressed_len))
}

/// Removes any `iCCP` chunk from the document. Returns `true` if removed.
pub fn remove_iccp(doc: &mut PngDocument) -> bool {
    remove_chunks_of_type(doc, ChunkType::ICCP)
}

// ---------------------------------------------------------------------------
// Visual Highlight Mask Helpers
// ---------------------------------------------------------------------------

/// Builds a per-pixel boolean mask where `true` marks every pixel using `target_idx`.
pub fn create_highlight_mask_for_palette(palette_indices: &[u8], target_idx: u8) -> Vec<bool> {
    palette_indices
        .iter()
        .map(|&idx| idx == target_idx)
        .collect()
}

/// Builds a per-pixel boolean mask where `true` marks every semi- or fully-transparent pixel (`alpha < 255`).
pub fn create_highlight_mask_for_transparent(img: &RgbaImageBuffer) -> Vec<bool> {
    img.pixels
        .chunks_exact(4)
        .map(|px| px[3] < 255)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_document;
    use crate::samples::generate_sample_png;
    use crate::types::{PreviewOptions, ValidationSeverity};
    use crate::validator::validate_document;

    #[test]
    fn palette_read_color_alpha_and_highlight_masks() {
        let mut doc = generate_sample_png("pixel_palette").unwrap();
        let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let indices = dec.palette_indices.as_deref();

        let entries = read_palette(&doc, indices);
        assert_eq!(entries.len(), 16);
        assert_eq!(entries[0].alpha, 0);
        assert_eq!(entries[1].alpha, 72);
        assert_eq!(entries[15].alpha, 255);
        assert!(entries.iter().all(|e| e.pixel_count > 0));

        // Edit palette color and alpha
        set_palette_color(&mut doc, 5, [10, 200, 250]).unwrap();
        set_palette_alpha(&mut doc, 10, 128).unwrap();

        let updated = read_palette(&doc, None);
        assert_eq!(updated[5].rgb, [10, 200, 250]);
        assert_eq!(updated[10].alpha, 128);
        assert_eq!(updated[9].alpha, 255); // padded opaque slots

        // Must remain 100% PNG-spec valid
        let issues = validate_document(&doc);
        assert!(
            issues.iter().all(|i| i.severity != ValidationSeverity::Error),
            "Unexpected errors after palette edit: {:?}",
            issues
        );

        // Highlight masks
        let mask_pal = create_highlight_mask_for_palette(indices.unwrap(), 5);
        assert_eq!(mask_pal.iter().filter(|&&b| b).count(), entries[5].pixel_count);

        let mask_trans = create_highlight_mask_for_transparent(&dec.image);
        assert!(mask_trans.iter().any(|&b| b));
    }

    #[test]
    fn swap_palette_entries_creative_vs_lossless_remap() {
        let doc = generate_sample_png("pixel_palette").unwrap();
        let orig_dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let orig_pal = read_palette(&doc, None);

        // 1. Creative swap (remap_pixels = false): image visually changes!
        let mut creative = doc.clone();
        swap_palette_entries(&mut creative, 1, 8, false).unwrap();
        let creative_pal = read_palette(&creative, None);
        assert_eq!(creative_pal[1].rgb, orig_pal[8].rgb);
        assert_eq!(creative_pal[8].rgb, orig_pal[1].rgb);
        assert_eq!(creative_pal[1].alpha, orig_pal[8].alpha);
        assert_eq!(creative_pal[8].alpha, orig_pal[1].alpha);
        let creative_dec = decode_document(&creative, &PreviewOptions::default()).unwrap();
        assert_ne!(orig_dec.image.pixels, creative_dec.image.pixels);

        // 2. Lossless reorder (remap_pixels = true): palette order changes, pixels stay 100% IDENTICAL!
        let mut lossless = doc.clone();
        swap_palette_entries(&mut lossless, 1, 8, true).unwrap();
        let lossless_pal = read_palette(&lossless, None);
        assert_eq!(lossless_pal[1].rgb, orig_pal[8].rgb);
        assert_eq!(lossless_pal[8].rgb, orig_pal[1].rgb);
        assert_eq!(lossless_pal[1].alpha, orig_pal[8].alpha);
        assert_eq!(lossless_pal[8].alpha, orig_pal[1].alpha);
        let lossless_dec = decode_document(&lossless, &PreviewOptions::default()).unwrap();
        assert_eq!(orig_dec.image.pixels, lossless_dec.image.pixels);

        let issues = validate_document(&lossless);
        assert!(
            issues.iter().all(|i| i.severity != ValidationSeverity::Error),
            "Validation errors after lossless palette swap: {:?}",
            issues
        );
    }

    #[test]
    fn color_and_physical_chunk_upserters_keep_spec_valid_positions() {
        let mut doc = generate_sample_png("pixel_palette").unwrap();
        set_gamma(&mut doc, 0.45455);
        set_srgb(&mut doc, 1);
        set_bkgd_rgb(&mut doc, [255, 255, 255]);
        set_phys_dpi(&mut doc, 300.0, 300.0);

        let issues = validate_document(&doc);
        assert!(
            issues.iter().all(|i| i.severity != ValidationSeverity::Error),
            "Spec error after color/phys edits: {:?}",
            issues
        );

        let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        assert_eq!(dec.has_srgb, Some(1));
        assert!((dec.gamma.unwrap() - 0.45455).abs() < 0.0001);
        let (ppu_x, ppu_y, unit) = dec.phys.unwrap();
        assert_eq!(unit, 1);
        assert!((ppu_x as i32 - 11811).abs() <= 2);
        assert!((ppu_y as i32 - 11811).abs() <= 2);

        // Test iCCP reading & removal
        let mut iccp_payload = b"Display P3\0\0".to_vec();
        let raw_profile = vec![0x42u8; 512];
        iccp_payload.extend_from_slice(&zlib_compress(&raw_profile, 6).unwrap());
        let pos = pre_plte_insertion_index(&doc);
        let iccp_chunk = build_chunk(&mut doc, ChunkType::ICCP, iccp_payload);
        doc.chunks.insert(pos, iccp_chunk);

        assert_eq!(read_iccp_info(&doc), Some(("Display P3".to_string(), 512)));
        assert!(remove_iccp(&mut doc));
        assert!(read_iccp_info(&doc).is_none());

        assert!(remove_gamma(&mut doc));
        assert!(remove_srgb(&mut doc));
        assert!(remove_bkgd(&mut doc));
        assert!(remove_phys(&mut doc));
        assert!(!remove_gamma(&mut doc));
    }

    #[test]
    fn swap_palette_rejects_unaddressable_subbyte_index_and_remaps_indexed_apng() {
        // 1. 4-bit Indexed PNG with 20 PLTE entries: swapping index 0 <-> 16 with remap_pixels=true MUST fail cleanly!
        let mut doc4 = PngDocument::new_empty();
        let ihdr4 = IhdrInfo {
            width: 2,
            height: 1,
            bit_depth: 4,
            color_type: ColorType::Indexed,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut doc4, ChunkType::IHDR, ihdr4.to_bytes().to_vec());
        doc4.chunks.push(c);
        let mut plte = Vec::new();
        for i in 0u8..20 {
            plte.extend_from_slice(&[i * 12, 255 - i * 10, i * 5]);
        }
        let c = build_chunk(&mut doc4, ChunkType::PLTE, plte);
        doc4.chunks.push(c);
        let idat = zlib_compress(&[0, 0x01], 6).unwrap();
        let c = build_chunk(&mut doc4, ChunkType::IDAT, idat);
        doc4.chunks.push(c);
        let c = build_chunk(&mut doc4, ChunkType::IEND, Vec::new());
        doc4.chunks.push(c);

        let before_4 = doc4.clone();
        assert!(matches!(
            swap_palette_entries(&mut doc4, 0, 16, true),
            Err(CoreError::InvalidPlte(_))
        ));
        // Document must remain unmodified on error
        assert_eq!(doc4, before_4);

        // Swapping addressable 4-bit indices 0 <-> 1 MUST succeed losslessly
        let dec_before = decode_document(&doc4, &PreviewOptions::default()).unwrap();
        swap_palette_entries(&mut doc4, 0, 1, true).unwrap();
        let dec_after = decode_document(&doc4, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_before.image.pixels, dec_after.image.pixels);

        // 2. 2-frame Indexed APNG: remap_pixels=true remaps BOTH IDAT and fdAT losslessly!
        let mut apng = PngDocument::new_empty();
        let ihdr8 = IhdrInfo {
            width: 2,
            height: 1,
            bit_depth: 8,
            color_type: ColorType::Indexed,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut apng, ChunkType::IHDR, ihdr8.to_bytes().to_vec());
        apng.chunks.push(c);
        let c = build_chunk(&mut apng, ChunkType::PLTE, vec![255, 0, 0, 0, 255, 0, 0, 0, 255]);
        apng.chunks.push(c);
        let mut actl = Vec::new();
        actl.extend_from_slice(&2u32.to_be_bytes());
        actl.extend_from_slice(&0u32.to_be_bytes());
        let c = build_chunk(&mut apng, ChunkType::ACTL, actl);
        apng.chunks.push(c);

        let make_fctl = |seq: u32| -> Vec<u8> {
            let mut b = Vec::with_capacity(26);
            b.extend_from_slice(&seq.to_be_bytes());
            b.extend_from_slice(&2u32.to_be_bytes());
            b.extend_from_slice(&1u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&0u32.to_be_bytes());
            b.extend_from_slice(&100u16.to_be_bytes());
            b.extend_from_slice(&1000u16.to_be_bytes());
            b.push(0);
            b.push(0);
            b
        };
        let c = build_chunk(&mut apng, ChunkType::FCTL, make_fctl(0));
        apng.chunks.push(c);
        let c = build_chunk(&mut apng, ChunkType::IDAT, zlib_compress(&[0, 0, 1], 6).unwrap());
        apng.chunks.push(c);
        let c = build_chunk(&mut apng, ChunkType::FCTL, make_fctl(1));
        apng.chunks.push(c);
        let mut fdat = 2u32.to_be_bytes().to_vec();
        fdat.extend_from_slice(&zlib_compress(&[0, 1, 2], 6).unwrap());
        let c = build_chunk(&mut apng, ChunkType::FDAT, fdat);
        apng.chunks.push(c);
        let c = build_chunk(&mut apng, ChunkType::IEND, Vec::new());
        apng.chunks.push(c);

        let frames_before = crate::apng::decode_apng_frames(&apng).unwrap();
        swap_palette_entries(&mut apng, 0, 2, true).unwrap();
        let frames_after = crate::apng::decode_apng_frames(&apng).unwrap();
        assert_eq!(frames_before[0].0.pixels, frames_after[0].0.pixels);
        assert_eq!(frames_before[1].0.pixels, frames_after[1].0.pixels);
        assert!(validate_document(&apng)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
    }

    #[test]
    fn raw16_bkgd_trns_and_chrm_helpers_work_across_16bit_color_types() {
        // 1. 16-bit Grayscale PNG: set_bkgd_raw16 (2 bytes) & set_trns_raw16 (2 bytes)
        let mut g16_doc = PngDocument::new_empty();
        let g16_ihdr = IhdrInfo {
            width: 2,
            height: 1,
            bit_depth: 16,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(&mut g16_doc, ChunkType::IHDR, g16_ihdr.to_bytes().to_vec());
        g16_doc.chunks.push(c);
        // Pixel 0 = 0x1234, Pixel 1 = 0x1235 (same high byte, different low byte!)
        let c = build_chunk(
            &mut g16_doc,
            ChunkType::IDAT,
            zlib_compress(&[0, 0x12, 0x34, 0x12, 0x35], 6).unwrap(),
        );
        g16_doc.chunks.push(c);
        let c = build_chunk(&mut g16_doc, ChunkType::IEND, Vec::new());
        g16_doc.chunks.push(c);

        let g16_with_bkgd = set_bkgd_raw16(&g16_doc, &[0xABCD]).unwrap();
        assert_eq!(
            g16_with_bkgd.first_chunk(ChunkType::BKGD).unwrap().data,
            vec![0xAB, 0xCD]
        );
        let g16_with_both = set_trns_raw16(&g16_with_bkgd, &[0x1234]).unwrap();
        assert_eq!(
            g16_with_both.first_chunk(ChunkType::TRNS).unwrap().data,
            vec![0x12, 0x34]
        );
        assert!(validate_document(&g16_with_both)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        // Only exact 16-bit match 0x1234 becomes transparent; 0x1235 stays opaque!
        let dec_g16 = decode_document(&g16_with_both, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_g16.image.get_pixel(0, 0), Some([0x12, 0x12, 0x12, 0]));
        assert_eq!(dec_g16.image.get_pixel(1, 0), Some([0x12, 0x12, 0x12, 255]));
        // Wrong value count rejected
        assert!(set_bkgd_raw16(&g16_doc, &[1, 2, 3]).is_err());
        assert!(set_trns_raw16(&g16_doc, &[1, 2, 3]).is_err());

        // 2. 16-bit RGB PNG: set_bkgd_raw16 (6 bytes) & set_trns_raw16 (6 bytes)
        let mut rgb16_doc = PngDocument::new_empty();
        let rgb16_ihdr = IhdrInfo {
            width: 2,
            height: 1,
            bit_depth: 16,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let c = build_chunk(
            &mut rgb16_doc,
            ChunkType::IHDR,
            rgb16_ihdr.to_bytes().to_vec(),
        );
        rgb16_doc.chunks.push(c);
        let c = build_chunk(
            &mut rgb16_doc,
            ChunkType::IDAT,
            zlib_compress(
                &[
                    0, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, // pixel 0
                    0x11, 0x22, 0x33, 0x44, 0x55, 0x67, // pixel 1 (differs by 1 in low byte!)
                ],
                6,
            )
            .unwrap(),
        );
        rgb16_doc.chunks.push(c);
        let c = build_chunk(&mut rgb16_doc, ChunkType::IEND, Vec::new());
        rgb16_doc.chunks.push(c);

        let rgb16_doc = set_bkgd_raw16(&rgb16_doc, &[0x1020, 0x3040, 0x5060]).unwrap();
        assert_eq!(
            rgb16_doc.first_chunk(ChunkType::BKGD).unwrap().data,
            vec![0x10, 0x20, 0x30, 0x40, 0x50, 0x60]
        );
        let mut rgb16_doc = set_trns_raw16(&rgb16_doc, &[0x1122, 0x3344, 0x5566]).unwrap();
        assert_eq!(
            rgb16_doc.first_chunk(ChunkType::TRNS).unwrap().data,
            vec![0x11, 0x22, 0x33, 0x44, 0x55, 0x66]
        );
        let dec_rgb16 = decode_document(&rgb16_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(dec_rgb16.image.get_pixel(0, 0), Some([0x11, 0x33, 0x55, 0]));
        assert_eq!(
            dec_rgb16.image.get_pixel(1, 0),
            Some([0x11, 0x33, 0x55, 255])
        );

        // 3. cHRM helpers
        let srgb = ChrmInfo::srgb_default();
        set_chrm(&mut rgb16_doc, srgb);
        assert_eq!(read_chrm(&rgb16_doc), Some(srgb));
        assert!(validate_document(&rgb16_doc)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        assert!(remove_chrm(&mut rgb16_doc));
        assert_eq!(read_chrm(&rgb16_doc), None);

        // 4. Reject tRNS on RGBA PNG
        let rgba_doc = generate_sample_png("studio_demo").unwrap();
        assert!(set_trns_raw16(&rgba_doc, &[0, 0, 0]).is_err());
    }
}
