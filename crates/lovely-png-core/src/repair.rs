use crate::decoder::{encode_scanlines_to_idat, paeth_predictor, FilterStrategy};
use crate::parser::compute_crc;
use crate::types::{
    ChunkType, ColorType, CoreError, IhdrInfo, PngChunk, PngDocument, RgbaImageBuffer,
    ValidationSeverity, PNG_SIGNATURE,
};
use crate::validator::validate_document;
use flate2::read::{DeflateDecoder, ZlibDecoder};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::io::Read;

/// Hard memory safety cap (128 MiB) when inflating untrusted `IDAT` streams during repair.
pub const MAX_REPAIR_RAW_BYTES: usize = 128 * 1024 * 1024;

const MAX_CANDIDATE_DIM: u32 = 16_384;
const MAX_CANDIDATE_PIXELS: u64 = 64_000_000;
const DEFAULT_THUMB_DIM: u32 = 160;
const MAX_EMBEDDED_PNGS: usize = 64;

const ADAM7_X_START: [u32; 7] = [0, 4, 0, 2, 0, 1, 0];
const ADAM7_X_STEP: [u32; 7] = [8, 8, 4, 4, 2, 2, 1];
const ADAM7_Y_START: [u32; 7] = [0, 0, 4, 0, 2, 0, 1];
const ADAM7_Y_STEP: [u32; 7] = [8, 8, 8, 4, 4, 2, 2];

const KNOWN_CHUNK_TAGS: [[u8; 4]; 27] = [
    *b"IHDR", *b"PLTE", *b"IDAT", *b"IEND", *b"sRGB", *b"gAMA", *b"pHYs", *b"tRNS", *b"bKGD",
    *b"tEXt", *b"iTXt", *b"zTXt", *b"eXIf", *b"tIME", *b"cHRM", *b"iCCP", *b"cICP", *b"mDCV",
    *b"cLLI", *b"sBIT", *b"hIST", *b"sPLT", *b"acTL", *b"fcTL", *b"fdAT", *b"CgBI", *b"iDOT",
];

// ---------------------------------------------------------------------------
// Public Types
// ---------------------------------------------------------------------------

/// High-level category of PNG damage or forensic anomaly detected by the repair engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RepairIssueKind {
    BrokenSignature,
    LineEndingCorruption,
    AppleCgbi,
    TamperedDimensions,
    ZeroedIhdrCrc,
    BadChunkCrcs,
    CorruptedChunkNames,
    InvalidChunkOrder,
    MissingIend,
    CorruptedChunkLength,
    TruncatedIdatStream,
    ScrambledIdatOrder,
    EmbeddedTrailingPng,
    ChunkSideChannelStego,
    DecodeFailed,
}

/// Bilingual diagnostic finding emitted by `diagnose_png_repair`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairIssue {
    pub kind: RepairIssueKind,
    pub severity: ValidationSeverity,
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
    pub auto_fixable: bool,
}

/// Strategy that discovered a candidate `(width, height, color_type, bit_depth)` tuple.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CandidateSource {
    CrcBruteForce,
    IdatExactFactor,
    IdatCrossColorType,
    ManualOverride,
}

impl CandidateSource {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::CrcBruteForce => "IHDR CRC-32 反推",
            Self::IdatExactFactor => "IDAT 像素流精确分解",
            Self::IdatCrossColorType => "跨色彩模式 IDAT 分解",
            Self::ManualOverride => "手动对齐覆盖",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::CrcBruteForce => "IHDR CRC-32 Recovery",
            Self::IdatExactFactor => "IDAT Stream Factor Solver",
            Self::IdatCrossColorType => "Cross-ColorType IDAT Solver",
            Self::ManualOverride => "Manual Override",
        }
    }
}

/// Ranked dimension hypothesis produced by Engine A (CRC recovery) or Engine B (IDAT solver).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DimensionCandidate {
    pub width: u32,
    pub height: u32,
    pub color_type: ColorType,
    pub bit_depth: u8,
    pub confidence: f32,
    pub source: CandidateSource,
    pub valid_filter_rows: usize,
    pub total_rows: usize,
    pub coherence_score: f32,
    pub preview_thumb: Option<RgbaImageBuffer>,
}

/// Complete forensic health diagnosis of a PNG document and optional raw source bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepairDiagnosis {
    pub is_damaged: bool,
    pub issues: Vec<RepairIssue>,
    pub declared_dims: Option<(u32, u32)>,
    pub expected_idat_bytes: Option<usize>,
    pub actual_idat_bytes: Option<usize>,
    pub idat_truncated: bool,
    pub has_cgbi: bool,
    pub embedded_png_count: usize,
    pub bad_crc_count: usize,
    pub top_dimension_candidate: Option<DimensionCandidate>,
}

/// Human-readable bilingual log entry describing a concrete repair action taken.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RepairActionLog {
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
}

/// Strategy for handling missing trailing rows when salvaging a truncated `IDAT` stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SalvageMode {
    PadTransparent,
    CropToRecoveredRows,
}

/// Summary statistics returned by `salvage_truncated_png`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SalvageReport {
    pub recovered_rows: u32,
    pub declared_rows: u32,
    pub bytes_recovered: usize,
}

/// Output of the master one-click `auto_repair_png` pipeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoRepairResult {
    pub repaired_doc: PngDocument,
    pub actions: Vec<RepairActionLog>,
    pub dimension_candidates: Vec<DimensionCandidate>,
    pub remaining_errors: usize,
}

/// Inflated raw scanline byte stream retained for dimension solving, live alignment preview,
/// and truncated stream salvage.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DecompressedIdatStream {
    pub raw_bytes: Vec<u8>,
    pub truncated: bool,
    pub color_type: ColorType,
    pub bit_depth: u8,
}

// ---------------------------------------------------------------------------
// Precomputed IEEE 802.3 CRC-32 Forward & Inverse Tables (O(1) CRC Inversion)
// ---------------------------------------------------------------------------

const fn build_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let mut crc = i as u32;
        let mut bit = 0;
        while bit < 8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
            bit += 1;
        }
        table[i] = crc;
        i += 1;
    }
    table
}

const fn build_crc32_inv_top() -> [u8; 256] {
    let table = build_crc32_table();
    let mut inv = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        inv[(table[i] >> 24) as usize] = i as u8;
        i += 1;
    }
    inv
}

const CRC32_TABLE: [u32; 256] = build_crc32_table();
const CRC32_INV_TOP: [u8; 256] = build_crc32_inv_top();

#[inline]
fn crc32_step_forward(state: u32, byte: u8) -> u32 {
    let idx = ((state ^ (byte as u32)) & 0xFF) as usize;
    (state >> 8) ^ CRC32_TABLE[idx]
}

#[inline]
fn crc32_update_slice(mut state: u32, bytes: &[u8]) -> u32 {
    for &b in bytes {
        state = crc32_step_forward(state, b);
    }
    state
}

/// Reverses one known byte `byte` from CRC-32 register `after_state`.
#[inline]
fn crc32_step_backward(after_state: u32, byte: u8) -> u32 {
    let idx = CRC32_INV_TOP[(after_state >> 24) as usize];
    let prev_hi = (after_state ^ CRC32_TABLE[idx as usize]) << 8;
    let prev_lo = (idx ^ byte) as u32;
    prev_hi | prev_lo
}

/// Directly computes the unique 4 bytes `[b0, b1, b2, b3]` that transition IEEE CRC-32
/// register state `s0` to `s4` in O(1) time.
#[inline]
fn crc32_solve_4bytes(s0: u32, s4: u32) -> [u8; 4] {
    let i3 = CRC32_INV_TOP[(s4 >> 24) as usize];
    let s3_hi = (s4 ^ CRC32_TABLE[i3 as usize]) << 8;
    let i2 = CRC32_INV_TOP[(s3_hi >> 24) as usize];
    let s2_hi = (s3_hi ^ CRC32_TABLE[i2 as usize]) << 8;
    let i1 = CRC32_INV_TOP[(s2_hi >> 24) as usize];
    let s1_hi = (s2_hi ^ CRC32_TABLE[i1 as usize]) << 8;
    let i0 = CRC32_INV_TOP[(s1_hi >> 24) as usize];

    let b0 = ((s0 & 0xFF) as u8) ^ i0;
    let s1 = (s0 >> 8) ^ CRC32_TABLE[i0 as usize];
    let b1 = ((s1 & 0xFF) as u8) ^ i1;
    let s2 = (s1 >> 8) ^ CRC32_TABLE[i1 as usize];
    let b2 = ((s2 & 0xFF) as u8) ^ i2;
    let s3 = (s2 >> 8) ^ CRC32_TABLE[i2 as usize];
    let b3 = ((s3 & 0xFF) as u8) ^ i3;

    [b0, b1, b2, b3]
}

// ---------------------------------------------------------------------------
// Internal Chunk & Scanline Helpers
// ---------------------------------------------------------------------------

#[inline]
fn eq_chunk_ascii_ci(ct: ChunkType, expected: [u8; 4]) -> bool {
    ct.0.eq_ignore_ascii_case(&expected)
}

fn find_ihdr_ci(doc: &PngDocument) -> Option<(usize, &PngChunk)> {
    if let Some(pos) = doc
        .chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IHDR)
    {
        return Some((pos, &doc.chunks[pos]));
    }
    doc.chunks
        .iter()
        .enumerate()
        .find(|(_, c)| eq_chunk_ascii_ci(c.chunk_type, *b"IHDR"))
}

fn find_plte_ci(doc: &PngDocument) -> Option<Vec<[u8; 3]>> {
    let chunk = doc.first_chunk(ChunkType::PLTE).or_else(|| {
        doc.chunks
            .iter()
            .find(|c| eq_chunk_ascii_ci(c.chunk_type, *b"PLTE"))
    })?;
    Some(
        chunk
            .data
            .chunks_exact(3)
            .map(|c| [c[0], c[1], c[2]])
            .collect(),
    )
}

fn find_trns_ci(doc: &PngDocument) -> Option<&[u8]> {
    doc.first_chunk(ChunkType::TRNS)
        .or_else(|| {
            doc.chunks
                .iter()
                .find(|c| eq_chunk_ascii_ci(c.chunk_type, *b"tRNS"))
        })
        .map(|c| c.data.as_slice())
}

/// Detects a genuine raw-EOF truncated `IDAT` chunk sitting verbatim in `trailing`
/// (`[declared_len: 4B][IDAT/idat: 4B][partial_payload...]`, where `declared_len` exceeds
/// available payload or CRC bytes and no valid subsequent PNG chunk anchor follows).
fn extract_truncated_trailing_idat(trailing: &[u8]) -> Option<&[u8]> {
    if trailing.len() < 8 {
        return None;
    }
    if !trailing[4..8].eq_ignore_ascii_case(b"IDAT") {
        return None;
    }
    let declared_len =
        u32::from_be_bytes([trailing[0], trailing[1], trailing[2], trailing[3]]) as usize;
    let available = trailing.len() - 8;
    if available == 0 || declared_len == 0 {
        return None;
    }
    // Must actually be truncated (either payload or 4-byte CRC cut off before EOF).
    let full_needed = declared_len.checked_add(4);
    if full_needed.is_some_and(|need| available >= need) {
        return None;
    }
    // If a valid subsequent PNG chunk anchor (e.g. next IDAT, tEXt, IEND) exists after offset 12,
    // then this is a corrupted chunk-length field (Engine E), not a raw-EOF truncated IDAT!
    let has_subsequent_anchor = find_strong_anchors(trailing)
        .iter()
        .any(|a| a.header_start >= 12);
    if has_subsequent_anchor {
        return None;
    }
    let payload_len = available.min(declared_len);
    Some(&trailing[8..8 + payload_len])
}

fn truncated_trailing_idat_tag_and_payload(doc: &PngDocument) -> Option<([u8; 4], &[u8])> {
    let has_iend = doc
        .chunks
        .iter()
        .any(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IEND"));
    if has_iend {
        return None;
    }
    let payload = extract_truncated_trailing_idat(&doc.trailing_data)?;
    let tag = [
        doc.trailing_data[4],
        doc.trailing_data[5],
        doc.trailing_data[6],
        doc.trailing_data[7],
    ];
    Some((tag, payload))
}

fn truncated_trailing_idat_slice(doc: &PngDocument) -> Option<&[u8]> {
    truncated_trailing_idat_tag_and_payload(doc).map(|(_, payload)| payload)
}

fn collect_idat_bytes_ci(doc: &PngDocument) -> (Vec<u8>, usize, bool) {
    let mut out = Vec::new();
    let mut count = 0usize;
    for c in &doc.chunks {
        if eq_chunk_ascii_ci(c.chunk_type, *b"IDAT") {
            count += 1;
            out.extend_from_slice(&c.data);
        }
    }
    let mut had_truncated_trailing = false;
    if let Some(partial) = truncated_trailing_idat_slice(doc) {
        count += 1;
        out.extend_from_slice(partial);
        had_truncated_trailing = true;
    }
    (out, count, had_truncated_trailing)
}

#[inline]
fn scanline_bytes_for(color_type: ColorType, bit_depth: u8, width: u32) -> usize {
    let bpp_bits = color_type.channels().saturating_mul(bit_depth as usize);
    (width as usize).saturating_mul(bpp_bits).div_ceil(8)
}

/// Returns the total byte stride of one PNG scanline (`1` filter byte + raw pixel payload bytes)
/// for the given `color_type`, `bit_depth`, and `width`.
#[inline]
pub fn scanline_stride_bytes(color_type: ColorType, bit_depth: u8, width: u32) -> usize {
    scanline_bytes_for(color_type, bit_depth, width).saturating_add(1)
}

#[inline]
fn filter_bpp_for(color_type: ColorType, bit_depth: u8) -> usize {
    let bpp_bits = color_type.channels().saturating_mul(bit_depth as usize);
    bpp_bits.div_ceil(8).max(1)
}

fn expected_decompressed_size_for(ihdr: &IhdrInfo) -> Option<usize> {
    if ihdr.width == 0 || ihdr.height == 0 || !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return None;
    }
    if !ihdr.is_interlaced() {
        let row_len = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, ihdr.width);
        let stride = row_len.checked_add(1)?;
        (ihdr.height as usize).checked_mul(stride)
    } else {
        let mut sum = 0usize;
        for pass in 0..7 {
            if ihdr.width <= ADAM7_X_START[pass] || ihdr.height <= ADAM7_Y_START[pass] {
                continue;
            }
            let pass_w = (ihdr.width - ADAM7_X_START[pass]).div_ceil(ADAM7_X_STEP[pass]);
            let pass_h = (ihdr.height - ADAM7_Y_START[pass]).div_ceil(ADAM7_Y_STEP[pass]);
            let row_len = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, pass_w);
            let stride = row_len.checked_add(1)?;
            let pass_bytes = (pass_h as usize).checked_mul(stride)?;
            sum = sum.checked_add(pass_bytes)?;
        }
        Some(sum)
    }
}

fn unfilter_scanline_clamped(filter: u8, src: &[u8], prev: &[u8], dst: &mut [u8], bpp: usize) {
    let len = src.len();
    debug_assert_eq!(prev.len(), len);
    debug_assert_eq!(dst.len(), len);
    if len == 0 {
        return;
    }
    let lead = bpp.min(len);
    match filter {
        0 => dst.copy_from_slice(src),
        1 => {
            dst[..lead].copy_from_slice(&src[..lead]);
            if bpp == 4 && len >= 4 {
                let (mut a0, mut a1, mut a2, mut a3) = (dst[0], dst[1], dst[2], dst[3]);
                for (d_px, s_px) in dst[4..].chunks_exact_mut(4).zip(src[4..].chunks_exact(4)) {
                    a0 = s_px[0].wrapping_add(a0);
                    a1 = s_px[1].wrapping_add(a1);
                    a2 = s_px[2].wrapping_add(a2);
                    a3 = s_px[3].wrapping_add(a3);
                    d_px[0] = a0;
                    d_px[1] = a1;
                    d_px[2] = a2;
                    d_px[3] = a3;
                }
                let rem_start = len - ((len - 4) % 4);
                for i in rem_start..len {
                    dst[i] = src[i].wrapping_add(dst[i - 4]);
                }
            } else if bpp == 3 && len >= 3 {
                let (mut a0, mut a1, mut a2) = (dst[0], dst[1], dst[2]);
                for (d_px, s_px) in dst[3..].chunks_exact_mut(3).zip(src[3..].chunks_exact(3)) {
                    a0 = s_px[0].wrapping_add(a0);
                    a1 = s_px[1].wrapping_add(a1);
                    a2 = s_px[2].wrapping_add(a2);
                    d_px[0] = a0;
                    d_px[1] = a1;
                    d_px[2] = a2;
                }
                let rem_start = len - ((len - 3) % 3);
                for i in rem_start..len {
                    dst[i] = src[i].wrapping_add(dst[i - 3]);
                }
            } else {
                for i in lead..len {
                    dst[i] = src[i].wrapping_add(dst[i - bpp]);
                }
            }
        }
        2 => {
            for ((d, &s), &p) in dst.iter_mut().zip(src.iter()).zip(prev.iter()) {
                *d = s.wrapping_add(p);
            }
        }
        3 => {
            for i in 0..lead {
                dst[i] = src[i].wrapping_add(prev[i] >> 1);
            }
            if bpp == 4 && len >= 4 {
                let (mut a0, mut a1, mut a2, mut a3) = (dst[0], dst[1], dst[2], dst[3]);
                for ((d_px, s_px), p_px) in dst[4..]
                    .chunks_exact_mut(4)
                    .zip(src[4..].chunks_exact(4))
                    .zip(prev[4..].chunks_exact(4))
                {
                    a0 = s_px[0].wrapping_add(((a0 as u16 + p_px[0] as u16) >> 1) as u8);
                    a1 = s_px[1].wrapping_add(((a1 as u16 + p_px[1] as u16) >> 1) as u8);
                    a2 = s_px[2].wrapping_add(((a2 as u16 + p_px[2] as u16) >> 1) as u8);
                    a3 = s_px[3].wrapping_add(((a3 as u16 + p_px[3] as u16) >> 1) as u8);
                    d_px[0] = a0;
                    d_px[1] = a1;
                    d_px[2] = a2;
                    d_px[3] = a3;
                }
                let rem_start = len - ((len - 4) % 4);
                for i in rem_start..len {
                    let avg = ((dst[i - 4] as u16 + prev[i] as u16) >> 1) as u8;
                    dst[i] = src[i].wrapping_add(avg);
                }
            } else {
                for i in lead..len {
                    let avg = ((dst[i - bpp] as u16 + prev[i] as u16) >> 1) as u8;
                    dst[i] = src[i].wrapping_add(avg);
                }
            }
        }
        4 => {
            for i in 0..lead {
                dst[i] = src[i].wrapping_add(prev[i]);
            }
            if bpp == 4 && len >= 4 {
                let (mut a0, mut a1, mut a2, mut a3) = (dst[0], dst[1], dst[2], dst[3]);
                let (mut c0, mut c1, mut c2, mut c3) = (prev[0], prev[1], prev[2], prev[3]);
                for ((d_px, s_px), p_px) in dst[4..]
                    .chunks_exact_mut(4)
                    .zip(src[4..].chunks_exact(4))
                    .zip(prev[4..].chunks_exact(4))
                {
                    let (b0, b1, b2, b3) = (p_px[0], p_px[1], p_px[2], p_px[3]);
                    a0 = s_px[0].wrapping_add(paeth_predictor(a0, b0, c0));
                    a1 = s_px[1].wrapping_add(paeth_predictor(a1, b1, c1));
                    a2 = s_px[2].wrapping_add(paeth_predictor(a2, b2, c2));
                    a3 = s_px[3].wrapping_add(paeth_predictor(a3, b3, c3));
                    d_px[0] = a0;
                    d_px[1] = a1;
                    d_px[2] = a2;
                    d_px[3] = a3;
                    c0 = b0;
                    c1 = b1;
                    c2 = b2;
                    c3 = b3;
                }
                let rem_start = len - ((len - 4) % 4);
                for i in rem_start..len {
                    dst[i] = src[i].wrapping_add(paeth_predictor(dst[i - 4], prev[i], prev[i - 4]));
                }
            } else if bpp == 3 && len >= 3 {
                let (mut a0, mut a1, mut a2) = (dst[0], dst[1], dst[2]);
                let (mut c0, mut c1, mut c2) = (prev[0], prev[1], prev[2]);
                for ((d_px, s_px), p_px) in dst[3..]
                    .chunks_exact_mut(3)
                    .zip(src[3..].chunks_exact(3))
                    .zip(prev[3..].chunks_exact(3))
                {
                    let (b0, b1, b2) = (p_px[0], p_px[1], p_px[2]);
                    a0 = s_px[0].wrapping_add(paeth_predictor(a0, b0, c0));
                    a1 = s_px[1].wrapping_add(paeth_predictor(a1, b1, c1));
                    a2 = s_px[2].wrapping_add(paeth_predictor(a2, b2, c2));
                    d_px[0] = a0;
                    d_px[1] = a1;
                    d_px[2] = a2;
                    c0 = b0;
                    c1 = b1;
                    c2 = b2;
                }
                let rem_start = len - ((len - 3) % 3);
                for i in rem_start..len {
                    dst[i] = src[i].wrapping_add(paeth_predictor(dst[i - 3], prev[i], prev[i - 3]));
                }
            } else {
                for i in lead..len {
                    dst[i] =
                        src[i].wrapping_add(paeth_predictor(dst[i - bpp], prev[i], prev[i - bpp]));
                }
            }
        }
        _ => dst.copy_from_slice(src),
    }
}

fn sample_rgba_from_row(
    row: &[u8],
    x: usize,
    color_type: ColorType,
    bit_depth: u8,
    palette: Option<&[[u8; 3]]>,
    trns: Option<&[u8]>,
) -> [u8; 4] {
    match (color_type, bit_depth) {
        (ColorType::Rgba, 8) => {
            let off = x * 4;
            if off + 4 <= row.len() {
                [row[off], row[off + 1], row[off + 2], row[off + 3]]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Rgba, 16) => {
            let off = x * 8;
            if off + 8 <= row.len() {
                [row[off], row[off + 2], row[off + 4], row[off + 6]]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Rgb, 8) => {
            let off = x * 3;
            if off + 3 <= row.len() {
                let (r, g, b) = (row[off], row[off + 1], row[off + 2]);
                let a = match trns {
                    Some(t) if t.len() >= 6 => {
                        let tr = u16::from_be_bytes([t[0], t[1]]);
                        let tg = u16::from_be_bytes([t[2], t[3]]);
                        let tb = u16::from_be_bytes([t[4], t[5]]);
                        if tr == r as u16 && tg == g as u16 && tb == b as u16 {
                            0
                        } else {
                            255
                        }
                    }
                    _ => 255,
                };
                [r, g, b, a]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Rgb, 16) => {
            let off = x * 6;
            if off + 6 <= row.len() {
                let a = match trns {
                    Some(t) if t.len() >= 6 => {
                        let r16 = u16::from_be_bytes([row[off], row[off + 1]]);
                        let g16 = u16::from_be_bytes([row[off + 2], row[off + 3]]);
                        let b16 = u16::from_be_bytes([row[off + 4], row[off + 5]]);
                        let tr = u16::from_be_bytes([t[0], t[1]]);
                        let tg = u16::from_be_bytes([t[2], t[3]]);
                        let tb = u16::from_be_bytes([t[4], t[5]]);
                        if tr == r16 && tg == g16 && tb == b16 {
                            0
                        } else {
                            255
                        }
                    }
                    _ => 255,
                };
                [row[off], row[off + 2], row[off + 4], a]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Grayscale, 8) => {
            if let Some(&g) = row.get(x) {
                let a = match trns {
                    Some(t) if t.len() >= 2 && u16::from_be_bytes([t[0], t[1]]) == g as u16 => 0,
                    _ => 255,
                };
                [g, g, g, a]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Grayscale, 16) => {
            let off = x * 2;
            if off + 2 <= row.len() {
                let g = row[off];
                let g16 = u16::from_be_bytes([row[off], row[off + 1]]);
                let a = match trns {
                    Some(t) if t.len() >= 2 && u16::from_be_bytes([t[0], t[1]]) == g16 => 0,
                    _ => 255,
                };
                [g, g, g, a]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Grayscale, 1 | 2 | 4) => {
            let depth = bit_depth as usize;
            let per_byte = 8 / depth;
            let byte_idx = x / per_byte;
            if let Some(&byte) = row.get(byte_idx) {
                let shift = 8 - depth * (1 + (x % per_byte));
                let mask = (1u8 << depth) - 1;
                let sample = (byte >> shift) & mask;
                let scale = match depth {
                    1 => 255u8,
                    2 => 85u8,
                    4 => 17u8,
                    _ => 1u8,
                };
                let g = sample * scale;
                let a = match trns {
                    Some(t) if t.len() >= 2 && u16::from_be_bytes([t[0], t[1]]) == sample as u16 => {
                        0
                    }
                    _ => 255,
                };
                [g, g, g, a]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::GrayscaleAlpha, 8) => {
            let off = x * 2;
            if off + 2 <= row.len() {
                let g = row[off];
                [g, g, g, row[off + 1]]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::GrayscaleAlpha, 16) => {
            let off = x * 4;
            if off + 4 <= row.len() {
                let g = row[off];
                [g, g, g, row[off + 2]]
            } else {
                [0, 0, 0, 0]
            }
        }
        (ColorType::Indexed, 1 | 2 | 4 | 8) => {
            let depth = bit_depth as usize;
            let idx = if depth == 8 {
                row.get(x).copied().unwrap_or(0)
            } else {
                let per_byte = 8 / depth;
                let byte = row.get(x / per_byte).copied().unwrap_or(0);
                let shift = 8 - depth * (1 + (x % per_byte));
                let mask = (1u8 << depth) - 1;
                (byte >> shift) & mask
            };
            let rgb = palette
                .and_then(|p| p.get(idx as usize).copied())
                .unwrap_or([idx, idx, idx]);
            let a = trns
                .and_then(|t| t.get(idx as usize).copied())
                .unwrap_or(255);
            [rgb[0], rgb[1], rgb[2], a]
        }
        _ => [0, 0, 0, 0],
    }
}

fn fit_within_max_dim(width: u32, height: u32, max_dim: u32) -> (u32, u32) {
    let cap = max_dim.max(1);
    if width <= cap && height <= cap {
        return (width.max(1), height.max(1));
    }
    if width >= height {
        let out_w = cap;
        let w = width.max(1) as u64;
        let out_h = (((height as u64) * (cap as u64) + (w / 2)) / w)
            .clamp(1, height.min(cap) as u64) as u32;
        (out_w, out_h)
    } else {
        let out_h = cap;
        let h = height.max(1) as u64;
        let out_w = (((width as u64) * (cap as u64) + (h / 2)) / h)
            .clamp(1, width.min(cap) as u64) as u32;
        (out_w, out_h)
    }
}

fn canonical_chunk_name(ct: ChunkType) -> Option<ChunkType> {
    for &known in &KNOWN_CHUNK_TAGS {
        if ct.0.eq_ignore_ascii_case(&known) {
            return Some(ChunkType(known));
        }
    }
    None
}

fn is_known_chunk_tag_exact(bytes: &[u8]) -> bool {
    bytes.len() == 4 && KNOWN_CHUNK_TAGS.iter().any(|tag| tag == bytes)
}

fn is_known_chunk_tag_ci(bytes: &[u8]) -> bool {
    bytes.len() == 4
        && KNOWN_CHUNK_TAGS
            .iter()
            .any(|tag| tag.eq_ignore_ascii_case(bytes))
}

fn inflate_stream_capped<R: Read>(mut reader: R) -> Result<(Vec<u8>, bool), CoreError> {
    let mut raw_bytes = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    let mut truncated = false;

    loop {
        let remaining = MAX_REPAIR_RAW_BYTES.saturating_sub(raw_bytes.len());
        if remaining == 0 {
            let mut probe = [0u8; 1];
            if matches!(reader.read(&mut probe), Ok(n) if n > 0) {
                truncated = true;
            }
            break;
        }
        let to_read = buf.len().min(remaining);
        match reader.read(&mut buf[..to_read]) {
            Ok(0) => break,
            Ok(n) => raw_bytes.extend_from_slice(&buf[..n]),
            Err(err) => {
                if raw_bytes.is_empty() {
                    return Err(CoreError::DecompressionFailed(err.to_string()));
                }
                truncated = true;
                break;
            }
        }
    }

    Ok((raw_bytes, truncated))
}

// ---------------------------------------------------------------------------
// Safe Full-Stream Decompressor
// ---------------------------------------------------------------------------

/// Safely decompresses all `IDAT` chunks (matched case-insensitively) up to `MAX_REPAIR_RAW_BYTES`.
///
/// Unlike a strict decoder, this retains every byte successfully inflated prior to hitting an
/// unexpected EOF or corruption error on truncated PNGs (marking `truncated = true`) and handles
/// Apple `CgBI` raw deflate streams automatically.
pub fn decompress_idat_for_repair(doc: &PngDocument) -> Result<DecompressedIdatStream, CoreError> {
    let (idat_bytes, idat_count, had_truncated_trailing) = collect_idat_bytes_ci(doc);
    if idat_count == 0 || idat_bytes.is_empty() {
        return Err(CoreError::MissingIdat);
    }

    let (color_type, bit_depth) = find_ihdr_ci(doc)
        .and_then(|(_, c)| IhdrInfo::from_bytes(&c.data).ok())
        .map(|info| {
            let bd = if info.color_type.is_valid_bit_depth(info.bit_depth) {
                info.bit_depth
            } else {
                8
            };
            (info.color_type, bd)
        })
        .unwrap_or((ColorType::Rgba, 8));

    let has_cgbi = doc.first_chunk(ChunkType::CGBI).is_some();
    let (raw_bytes, inflate_truncated) = if has_cgbi {
        match inflate_stream_capped(DeflateDecoder::new(idat_bytes.as_slice())) {
            Ok(res) if !res.0.is_empty() => res,
            _ => inflate_stream_capped(ZlibDecoder::new(idat_bytes.as_slice()))?,
        }
    } else {
        inflate_stream_capped(ZlibDecoder::new(idat_bytes.as_slice()))?
    };

    Ok(DecompressedIdatStream {
        raw_bytes,
        truncated: inflate_truncated || had_truncated_trailing,
        color_type,
        bit_depth,
    })
}

// ---------------------------------------------------------------------------
// Engine A — CRC-32 Dimension Brute-Force (O(1) Invertible CRC Solver)
// ---------------------------------------------------------------------------

/// Recovers original `(width, height)` when `IHDR` has a **non-zero** invalid CRC-32.
///
/// Uses mathematically exact IEEE CRC-32 register inversion to search:
/// 1. Fixed `W`, solving unique `H` in `1..=16384`.
/// 2. Fixed `H`, solving unique `W` in `1..=16384`.
/// 3. Full 2D sweep `W in 1..=16384` solving unique `H in 1..=16384` in O(1) per `W` (< 0.5 ms).
pub fn recover_dimensions_by_crc(doc: &PngDocument) -> Option<DimensionCandidate> {
    let (_, ihdr_chunk) = find_ihdr_ci(doc)?;
    if ihdr_chunk.data.len() != 13 {
        return None;
    }
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data).ok()?;
    let target_crc = ihdr_chunk.crc;
    if target_crc == 0 {
        return None;
    }
    let current_crc = compute_crc(&ChunkType::IHDR.0, &ihdr_chunk.data);
    if target_crc == current_crc {
        return None;
    }

    let tail = &ihdr_chunk.data[8..13];
    // Reverse the 5 fixed tail bytes from `!target_crc` to obtain the required CRC state right after H.
    let mut required_after_h = !target_crc;
    for &b in tail.iter().rev() {
        required_after_h = crc32_step_backward(required_after_h, b);
    }

    let state_after_type = crc32_update_slice(0xFFFF_FFFF, b"IHDR");

    let verify_pair = |w: u32, h: u32| -> bool {
        if w == 0
            || h == 0
            || w > MAX_CANDIDATE_DIM
            || h > MAX_CANDIDATE_DIM
            || (w as u64).saturating_mul(h as u64) > MAX_CANDIDATE_PIXELS
        {
            return false;
        }
        let mut data = [0u8; 13];
        data[0..4].copy_from_slice(&w.to_be_bytes());
        data[4..8].copy_from_slice(&h.to_be_bytes());
        data[8..13].copy_from_slice(tail);
        compute_crc(&ChunkType::IHDR.0, &data) == target_crc
    };

    let mut matches: Vec<(u32, u32, bool)> = Vec::new(); // (w, h, single_axis)

    // 1. Keep declared W, directly solve H in O(1).
    if (1..=MAX_CANDIDATE_DIM).contains(&ihdr.width) {
        let s_after_w = crc32_update_slice(state_after_type, &ihdr.width.to_be_bytes());
        let h_bytes = crc32_solve_4bytes(s_after_w, required_after_h);
        let h = u32::from_be_bytes(h_bytes);
        if verify_pair(ihdr.width, h) {
            matches.push((ihdr.width, h, true));
        }
    }

    // 2. Keep declared H, reverse H and directly solve W in O(1).
    if (1..=MAX_CANDIDATE_DIM).contains(&ihdr.height) {
        let h_be = ihdr.height.to_be_bytes();
        let mut required_after_w = required_after_h;
        for &b in h_be.iter().rev() {
            required_after_w = crc32_step_backward(required_after_w, b);
        }
        let w_bytes = crc32_solve_4bytes(state_after_type, required_after_w);
        let w = u32::from_be_bytes(w_bytes);
        if verify_pair(w, ihdr.height) && !matches.iter().any(|&(mw, mh, _)| mw == w && mh == ihdr.height) {
            matches.push((w, ihdr.height, true));
        }
    }

    // 3. Full 2D sweep: W in 1..=MAX_CANDIDATE_DIM, directly solve unique H in O(1) per W!
    if matches.is_empty() {
        for w in 1..=MAX_CANDIDATE_DIM {
            let s_after_w = crc32_update_slice(state_after_type, &w.to_be_bytes());
            let h_bytes = crc32_solve_4bytes(s_after_w, required_after_h);
            let h = u32::from_be_bytes(h_bytes);
            if verify_pair(w, h) {
                matches.push((w, h, w == ihdr.width || h == ihdr.height));
            }
        }
    }

    if matches.is_empty() {
        return None;
    }

    // Optional cross-check against decompressed IDAT stream to break any rare CRC collision.
    let stream = decompress_idat_for_repair(doc).ok();
    let palette = find_plte_ci(doc);
    let trns = find_trns_ci(doc);

    let mut best: Option<DimensionCandidate> = None;
    for (w, h, single_axis) in matches {
        let mut test_ihdr = ihdr;
        test_ihdr.width = w;
        test_ihdr.height = h;
        let expected_len = expected_decompressed_size_for(&test_ihdr);

        let (valid_rows, total_rows, coherence, idat_exact) = if let Some(ref s) = stream {
            let exact = expected_len == Some(s.raw_bytes.len());
            if !test_ihdr.is_interlaced() {
                let row_len = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, w);
                let stride = row_len + 1;
                let max_rows = (s.raw_bytes.len() / stride).min(h as usize);
                let valid = count_valid_filter_rows(&s.raw_bytes, stride, max_rows);
                let coh = if max_rows >= 2 {
                    compute_coherence_score(
                        &s.raw_bytes,
                        w,
                        max_rows as u32,
                        ihdr.color_type,
                        ihdr.bit_depth,
                        palette.as_deref(),
                        trns,
                    )
                } else {
                    80.0
                };
                (valid, h as usize, coh, exact)
            } else {
                (h as usize, h as usize, 85.0, exact)
            }
        } else {
            (0, h as usize, 85.0, false)
        };

        let mut confidence: f32 = if idat_exact {
            100.0
        } else if single_axis {
            98.5
        } else {
            94.0
        };
        if !idat_exact && stream.as_ref().is_some_and(|s| !s.truncated) && valid_rows < total_rows {
            confidence -= 20.0;
        }
        let aspect = (w.max(h) as f32) / (w.min(h).max(1) as f32);
        if aspect > 20.0 {
            confidence -= 10.0;
        }

        let cand = DimensionCandidate {
            width: w,
            height: h,
            color_type: ihdr.color_type,
            bit_depth: ihdr.bit_depth,
            confidence: confidence.clamp(0.0, 100.0),
            source: CandidateSource::CrcBruteForce,
            valid_filter_rows: valid_rows,
            total_rows,
            coherence_score: coherence,
            preview_thumb: None,
        };

        let is_better = match &best {
            None => true,
            Some(prev) => cand.confidence > prev.confidence,
        };
        if is_better {
            best = Some(cand);
        }
    }

    best
}

// ---------------------------------------------------------------------------
// Engine B — IDAT Factor Solver + Filter Check + Visual Coherence
// ---------------------------------------------------------------------------

fn count_valid_filter_rows(raw: &[u8], stride: usize, rows: usize) -> usize {
    let mut valid = 0usize;
    for y in 0..rows {
        let off = y * stride;
        if off < raw.len() && raw[off] <= 4 {
            valid += 1;
        }
    }
    valid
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

/// Computes visual spatial coherence (`0.0..=100.0`, higher = smoother natural image continuity)
/// using exact sequential unfiltering on <= 4 MiB images or evenly-spaced multi-row strips on huge images.
fn compute_coherence_score(
    raw: &[u8],
    width: u32,
    height: u32,
    color_type: ColorType,
    bit_depth: u8,
    palette: Option<&[[u8; 3]]>,
    trns: Option<&[u8]>,
) -> f32 {
    if width == 0 || height == 0 {
        return 0.0;
    }
    let row_len = scanline_bytes_for(color_type, bit_depth, width);
    let stride = row_len + 1;
    let bpp = filter_bpp_for(color_type, bit_depth);
    let h = (height as usize).min(raw.len() / stride);
    if h == 0 {
        return 0.0;
    }
    let has_alpha = matches!(color_type, ColorType::Rgba | ColorType::GrayscaleAlpha);

    let sample_xs: Vec<usize> = {
        let w = width as usize;
        let max_cols = 256usize;
        if w <= max_cols {
            (0..w).collect()
        } else {
            (0..max_cols).map(|i| (i * (w - 1)) / (max_cols - 1)).collect()
        }
    };

    let mut v_diff_sum: u64 = 0;
    let mut v_diff_count: u64 = 0;
    let mut h_diff_sum: u64 = 0;
    let mut h_diff_count: u64 = 0;
    let mut h_alpha_diff_sum: u64 = 0;
    let mut h_alpha_diff_count: u64 = 0;
    let mut alpha_samples: u64 = 0;
    let mut mid_alpha_samples: u64 = 0;

    let mut measure_row_pair = |prev_u: &[u8], curr_u: &[u8]| {
        let mut prev_x_px: Option<[u8; 4]> = None;
        for &x in &sample_xs {
            let p0 = sample_rgba_from_row(prev_u, x, color_type, bit_depth, palette, trns);
            let p1 = sample_rgba_from_row(curr_u, x, color_type, bit_depth, palette, trns);
            if has_alpha {
                let dv = (p0[0].abs_diff(p1[0]) as u64)
                    + (p0[1].abs_diff(p1[1]) as u64)
                    + (p0[2].abs_diff(p1[2]) as u64)
                    + (p0[3].abs_diff(p1[3]) as u64);
                v_diff_sum += dv;
                v_diff_count += 4;

                alpha_samples += 1;
                if p1[3] > 0 && p1[3] < 255 {
                    mid_alpha_samples += 1;
                }

                if let Some(left_px) = prev_x_px {
                    let dh = (left_px[0].abs_diff(p1[0]) as u64)
                        + (left_px[1].abs_diff(p1[1]) as u64)
                        + (left_px[2].abs_diff(p1[2]) as u64)
                        + (left_px[3].abs_diff(p1[3]) as u64);
                    h_diff_sum += dh;
                    h_diff_count += 4;
                    h_alpha_diff_sum += left_px[3].abs_diff(p1[3]) as u64;
                    h_alpha_diff_count += 1;
                }
            } else {
                let dv = (p0[0].abs_diff(p1[0]) as u64)
                    + (p0[1].abs_diff(p1[1]) as u64)
                    + (p0[2].abs_diff(p1[2]) as u64);
                v_diff_sum += dv;
                v_diff_count += 3;

                if let Some(left_px) = prev_x_px {
                    let dh = (left_px[0].abs_diff(p1[0]) as u64)
                        + (left_px[1].abs_diff(p1[1]) as u64)
                        + (left_px[2].abs_diff(p1[2]) as u64);
                    h_diff_sum += dh;
                    h_diff_count += 3;
                }
            }
            prev_x_px = Some(p1);
        }
    };

    let total_payload = h.saturating_mul(row_len);
    if total_payload <= 4 * 1024 * 1024 {
        // Unfilter every row sequentially (100% exact!) and measure up to 96 evenly-spaced pairs.
        let mut prev_row = vec![0u8; row_len];
        let mut curr_row = vec![0u8; row_len];
        let step = (h / 96).max(1);
        for y in 0..h {
            let off = y * stride;
            let filter = raw[off];
            let src = &raw[off + 1..off + 1 + row_len];
            unfilter_scanline_clamped(filter, src, &prev_row, &mut curr_row, bpp);
            if y > 0 && y.is_multiple_of(step) {
                measure_row_pair(&prev_row, &curr_row);
            } else if h == 1 {
                measure_row_pair(&curr_row, &curr_row);
            }
            std::mem::swap(&mut prev_row, &mut curr_row);
        }
    } else {
        // Large image (> 4 MiB): unfilter 12 evenly spaced 8-row strips (<= 96 rows total -> < 10 ms).
        let num_strips = 12usize;
        let strip_len = 8usize;
        let mut prev_row = vec![0u8; row_len];
        let mut curr_row = vec![0u8; row_len];
        for s in 0..num_strips {
            let base_y = if num_strips == 1 || h <= strip_len {
                0
            } else {
                (s * (h - strip_len)) / (num_strips - 1)
            };
            // Prefer starting right on a filter-0 or filter-1 row near base_y for exact unfiltering.
            let mut start_y = base_y;
            if base_y > 0 {
                let search_end = (base_y + 16).min(h.saturating_sub(strip_len));
                for cand_y in base_y..=search_end {
                    if raw[cand_y * stride] <= 1 {
                        start_y = cand_y;
                        break;
                    }
                }
            }
            prev_row.fill(0);
            let end_y = (start_y + strip_len).min(h);
            for y in start_y..end_y {
                let off = y * stride;
                let filter = raw[off];
                let src = &raw[off + 1..off + 1 + row_len];
                unfilter_scanline_clamped(filter, src, &prev_row, &mut curr_row, bpp);
                if y > start_y {
                    measure_row_pair(&prev_row, &curr_row);
                }
                std::mem::swap(&mut prev_row, &mut curr_row);
            }
        }
    }

    let mean_v = if v_diff_count > 0 {
        v_diff_sum as f32 / v_diff_count as f32
    } else {
        128.0
    };
    let mean_h = if h_diff_count > 0 {
        h_diff_sum as f32 / h_diff_count as f32
    } else {
        mean_v
    };
    let combined_diff = if h == 1 {
        mean_h
    } else {
        0.50 * mean_v + 0.50 * mean_h
    };
    // Penalize chaotic non-opaque horizontal alpha noise (characteristic of an RGB stream
    // misread as RGBA or GrayscaleAlpha, where R/G/B bytes masquerade as wildly jumping alpha).
    let alpha_chaos_penalty = if has_alpha && h_alpha_diff_count > 0 && alpha_samples > 0 {
        let mean_h_alpha = h_alpha_diff_sum as f32 / h_alpha_diff_count as f32;
        let mid_alpha_ratio = mid_alpha_samples as f32 / alpha_samples as f32;
        if mean_h_alpha > 6.0 && mid_alpha_ratio > 0.20 {
            ((mean_h_alpha - 6.0) * 0.50 * mid_alpha_ratio).min(22.0)
        } else {
            0.0
        }
    } else {
        0.0
    };
    let continuity = (100.0 * (1.0 - (combined_diff / 128.0)).clamp(0.0, 1.0)
        - alpha_chaos_penalty)
        .clamp(0.0, 100.0);

    let aspect = (width.max(height) as f32) / (width.min(height).max(1) as f32);
    let aspect_factor = if aspect <= 4.0 {
        1.0
    } else if aspect <= 10.0 {
        0.85
    } else if aspect <= 30.0 {
        0.55
    } else {
        0.25
    };

    (continuity * aspect_factor).clamp(0.0, 100.0)
}

fn solve_dimensions_from_stream(
    doc: &PngDocument,
    stream: &DecompressedIdatStream,
    try_other_color_types: bool,
    with_thumbnails: bool,
    thumb_limit: usize,
) -> Vec<DimensionCandidate> {
    let raw = &stream.raw_bytes;
    let total_len = raw.len();
    if total_len < 2 {
        return Vec::new();
    }

    let ihdr_entry = find_ihdr_ci(doc);
    let orig_ihdr = ihdr_entry.and_then(|(_, c)| IhdrInfo::from_bytes(&c.data).ok());
    let ihdr_crc_valid = ihdr_entry.is_some_and(|(_, c)| {
        c.crc_valid && c.crc == compute_crc(&ChunkType::IHDR.0, &c.data)
    });
    let declared_len_matches = orig_ihdr
        .and_then(|i| expected_decompressed_size_for(&i))
        == Some(total_len);
    let orig_w = orig_ihdr.map(|i| i.width);
    let orig_h = orig_ihdr.map(|i| i.height);
    let declared_ct = stream.color_type;
    let declared_bd = if declared_ct.is_valid_bit_depth(stream.bit_depth) {
        stream.bit_depth
    } else {
        8
    };
    let palette = find_plte_ci(doc);
    let trns = find_trns_ci(doc);

    let mut modes: Vec<(ColorType, u8, CandidateSource)> =
        vec![(declared_ct, declared_bd, CandidateSource::IdatExactFactor)];

    let add_alt_modes = |list: &mut Vec<(ColorType, u8, CandidateSource)>| {
        let alts = [
            (ColorType::Rgba, 8u8),
            (ColorType::Rgb, 8u8),
            (ColorType::Grayscale, 8u8),
            (ColorType::GrayscaleAlpha, 8u8),
            (ColorType::Indexed, 8u8),
        ];
        for (ct, bd) in alts {
            if ct == declared_ct && bd == declared_bd {
                continue;
            }
            if ct == ColorType::Indexed && palette.is_none() && !try_other_color_types {
                continue;
            }
            list.push((ct, bd, CandidateSource::IdatCrossColorType));
        }
        if declared_bd == 16 {
            for ct in [
                ColorType::Rgba,
                ColorType::Rgb,
                ColorType::Grayscale,
                ColorType::GrayscaleAlpha,
            ] {
                if ct == declared_ct {
                    continue;
                }
                list.push((ct, 16, CandidateSource::IdatCrossColorType));
            }
        }
    };

    if try_other_color_types {
        add_alt_modes(&mut modes);
    }

    let collect_for_modes = |mode_list: &[(ColorType, u8, CandidateSource)],
                             strict_filters: bool|
     -> Vec<DimensionCandidate> {
        let mut found = Vec::new();
        let max_h = MAX_CANDIDATE_DIM.min(total_len as u32);

        for &(ct, bd, source) in mode_list {
            let bpp_bits = ct.channels() * (bd as usize);
            if bpp_bits == 0 {
                continue;
            }

            for h in 1..=max_h {
                let h_usize = h as usize;
                if !total_len.is_multiple_of(h_usize) {
                    continue;
                }
                let stride = total_len / h_usize;
                if stride < 2 {
                    continue;
                }
                let row_payload = stride - 1;

                // Determine exact candidate width(s) for this row_payload.
                let width_opt: Option<u32> = if bpp_bits >= 8 {
                    let bpp_bytes = bpp_bits / 8;
                    if !row_payload.is_multiple_of(bpp_bytes) {
                        None
                    } else {
                        let w = row_payload / bpp_bytes;
                        if w >= 1 && w <= MAX_CANDIDATE_DIM as usize {
                            Some(w as u32)
                        } else {
                            None
                        }
                    }
                } else {
                    let per_byte = 8 / bpp_bits;
                    let max_w = row_payload.saturating_mul(per_byte);
                    let min_w = (row_payload - 1).saturating_mul(per_byte) + 1;
                    let chosen = match orig_w {
                        Some(ow) if (min_w..=max_w).contains(&(ow as usize)) => ow as usize,
                        _ => max_w,
                    };
                    if chosen >= 1 && chosen <= MAX_CANDIDATE_DIM as usize {
                        Some(chosen as u32)
                    } else {
                        None
                    }
                };

                let Some(w) = width_opt else {
                    continue;
                };
                if (w as u64).saturating_mul(h as u64) > MAX_CANDIDATE_PIXELS {
                    continue;
                }

                // Filter-byte validation across EVERY scanline.
                let valid_filter_rows = if strict_filters {
                    if !all_valid_filter_rows(raw, stride, h_usize) {
                        continue;
                    }
                    h_usize
                } else {
                    let v = count_valid_filter_rows(raw, stride, h_usize);
                    if v.saturating_mul(100) < h_usize.saturating_mul(95) {
                        continue;
                    }
                    v
                };

                let coherence = compute_coherence_score(
                    raw,
                    w,
                    h,
                    ct,
                    bd,
                    palette.as_deref(),
                    trns,
                );

                let filter_ratio = valid_filter_rows as f32 / h_usize.max(1) as f32;
                let mut confidence = filter_ratio * 42.0 + coherence * 0.48;
                if source == CandidateSource::IdatExactFactor {
                    confidence += if ihdr_crc_valid { 2.0 } else { 0.5 };
                }
                let matches_w = orig_w == Some(w);
                let matches_h = orig_h == Some(h);
                if matches_w && matches_h {
                    // Matching BOTH W and H strongly signals that only color_type/bit_depth was tampered.
                    confidence += 8.0;
                } else if matches_w || matches_h {
                    confidence += 2.5;
                }
                if ct == ColorType::Indexed && palette.is_none() {
                    confidence -= 8.0;
                }
                if (w == 1 || h == 1) && total_len > 4096 {
                    confidence -= 25.0;
                }

                found.push(DimensionCandidate {
                    width: w,
                    height: h,
                    color_type: ct,
                    bit_depth: bd,
                    confidence: confidence.clamp(0.0, 100.0),
                    source,
                    valid_filter_rows,
                    total_rows: h_usize,
                    coherence_score: coherence,
                    preview_thumb: None,
                });
            }
        }
        found
    };

    let mut candidates = collect_for_modes(&modes, true);
    let best_primary_conf = candidates
        .iter()
        .map(|c| c.confidence)
        .fold(0.0f32, f32::max);
    // Always probe alternate standard color types when declared IHDR does not match raw_bytes.len()
    // (e.g., RGB tampered to RGBA with same stride divisor) instead of short-circuiting on high conf.
    if !try_other_color_types
        && (!declared_len_matches || candidates.is_empty() || best_primary_conf < 85.0)
    {
        let mut alt_modes = Vec::new();
        add_alt_modes(&mut alt_modes);
        candidates.extend(collect_for_modes(&alt_modes, true));
    }
    if candidates.is_empty() {
        let mut all_modes = modes.clone();
        if !try_other_color_types {
            add_alt_modes(&mut all_modes);
        }
        candidates = collect_for_modes(&all_modes, false);
    }

    // Deduplicate by (width, height, color_type, bit_depth), keeping highest confidence.
    let mut dedup: HashMap<(u32, u32, ColorType, u8), DimensionCandidate> = HashMap::new();
    for cand in candidates {
        let key = (cand.width, cand.height, cand.color_type, cand.bit_depth);
        match dedup.get(&key) {
            Some(existing) if existing.confidence >= cand.confidence => {}
            _ => {
                dedup.insert(key, cand);
            }
        }
    }

    let mut sorted: Vec<DimensionCandidate> = dedup.into_values().collect();
    sorted.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| b.coherence_score.total_cmp(&a.coherence_score))
            .then_with(|| b.valid_filter_rows.cmp(&a.valid_filter_rows))
    });
    sorted.truncate(24);

    if with_thumbnails {
        for cand in sorted.iter_mut().take(thumb_limit) {
            if let Ok(thumb) = render_alignment_preview_raw(
                &stream.raw_bytes,
                cand.color_type,
                cand.bit_depth,
                doc,
                cand.width,
                cand.height,
                DEFAULT_THUMB_DIM,
            ) {
                cand.preview_thumb = Some(thumb);
            }
        }
    }

    sorted
}

/// Solves exact integer `(width, height)` factorizations of the decompressed `IDAT` byte stream,
/// verifying every scanline's filter byte (`0..=4`) and ranking survivors by visual pixel coherence.
pub fn solve_dimensions_from_idat(
    doc: &PngDocument,
    try_other_color_types: bool,
    with_thumbnails: bool,
) -> Vec<DimensionCandidate> {
    let Ok(stream) = decompress_idat_for_repair(doc) else {
        return Vec::new();
    };
    solve_dimensions_from_stream(doc, &stream, try_other_color_types, with_thumbnails, 6)
}

/// Rewrites the document's `IHDR` dimensions, color type, and bit depth from `candidate`
/// and recalculates the `IHDR` CRC-32 checksum.
pub fn apply_dimension_candidate(
    doc: &PngDocument,
    candidate: &DimensionCandidate,
) -> Result<PngDocument, CoreError> {
    if candidate.width == 0 || candidate.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Candidate dimensions must be non-zero, got {}x{}",
            candidate.width, candidate.height
        )));
    }
    if !candidate.color_type.is_valid_bit_depth(candidate.bit_depth) {
        return Err(CoreError::InvalidIhdr(format!(
            "Invalid bit depth {} for color type {:?}",
            candidate.bit_depth, candidate.color_type
        )));
    }

    let mut out = doc.clone();
    let ihdr_idx = find_ihdr_ci(&out)
        .map(|(i, _)| i)
        .ok_or(CoreError::MissingIhdr)?;

    let existing = IhdrInfo::from_bytes(&out.chunks[ihdr_idx].data).ok();
    let interlace = match candidate.source {
        CandidateSource::CrcBruteForce => existing.map(|i| i.interlace).unwrap_or(0),
        _ => 0,
    };

    let new_ihdr = IhdrInfo {
        width: candidate.width,
        height: candidate.height,
        bit_depth: candidate.bit_depth,
        color_type: candidate.color_type,
        compression: 0,
        filter: 0,
        interlace,
    };

    out.chunks[ihdr_idx].chunk_type = ChunkType::IHDR;
    let id = out.chunks[ihdr_idx].id;
    out.replace_chunk_data(id, new_ihdr.to_bytes().to_vec(), true)?;
    Ok(out)
}

// ---------------------------------------------------------------------------
// Engine C — Interactive Live Width/Height Alignment Preview
// ---------------------------------------------------------------------------

/// Renders a fast live alignment preview interpreting `stream.raw_bytes` at arbitrary
/// `(test_width, test_height)`, clamping invalid filter bytes (`> 4`) to `0`, padding missing
/// rows transparently, and streaming through a 2-row rolling buffer downscaled to `max_preview_dim`.
pub fn render_dimension_alignment_preview(
    stream: &DecompressedIdatStream,
    doc: &PngDocument,
    test_width: u32,
    test_height: u32,
    max_preview_dim: u32,
) -> Result<RgbaImageBuffer, CoreError> {
    render_alignment_preview_raw(
        &stream.raw_bytes,
        stream.color_type,
        stream.bit_depth,
        doc,
        test_width,
        test_height,
        max_preview_dim,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_preview_row(
    curr_row: &[u8],
    dst_row: &mut [u8],
    x_map: &[usize],
    identity_x: bool,
    valid_pixels: Option<usize>,
    color_type: ColorType,
    bit_depth: u8,
    palette: Option<&[[u8; 3]]>,
    trns: Option<&[u8]>,
    indexed_lut: Option<&[[u8; 4]; 256]>,
) {
    // Fast paths when the full scanline is available (99.9%+ of rows).
    if valid_pixels.is_none() {
        match (color_type, bit_depth) {
            (ColorType::Rgba, 8) => {
                if identity_x && curr_row.len() >= dst_row.len() {
                    dst_row.copy_from_slice(&curr_row[..dst_row.len()]);
                } else if identity_x {
                    for (ox, dst_px) in dst_row.chunks_exact_mut(4).enumerate() {
                        let off = ox * 4;
                        if let Some(s) = curr_row.get(off..off + 4) {
                            dst_px.copy_from_slice(s);
                        }
                    }
                } else {
                    for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                        let off = sx * 4;
                        if let Some(s) = curr_row.get(off..off + 4) {
                            dst_px.copy_from_slice(s);
                        }
                    }
                }
                return;
            }
            (ColorType::Rgb, 8) => {
                let trns_rgb = trns.and_then(|t| {
                    if t.len() >= 6 {
                        let tr = u16::from_be_bytes([t[0], t[1]]);
                        let tg = u16::from_be_bytes([t[2], t[3]]);
                        let tb = u16::from_be_bytes([t[4], t[5]]);
                        if tr <= 255 && tg <= 255 && tb <= 255 {
                            Some((tr as u8, tg as u8, tb as u8))
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                });
                if identity_x {
                    match trns_rgb {
                        None => {
                            for (dst_px, s) in
                                dst_row.chunks_exact_mut(4).zip(curr_row.chunks_exact(3))
                            {
                                dst_px[0] = s[0];
                                dst_px[1] = s[1];
                                dst_px[2] = s[2];
                                dst_px[3] = 255;
                            }
                        }
                        Some((tr, tg, tb)) => {
                            for (dst_px, s) in
                                dst_row.chunks_exact_mut(4).zip(curr_row.chunks_exact(3))
                            {
                                dst_px[0] = s[0];
                                dst_px[1] = s[1];
                                dst_px[2] = s[2];
                                dst_px[3] = if s[0] == tr && s[1] == tg && s[2] == tb {
                                    0
                                } else {
                                    255
                                };
                            }
                        }
                    }
                } else {
                    match trns_rgb {
                        None => {
                            for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                                let off = sx * 3;
                                if let Some(s) = curr_row.get(off..off + 3) {
                                    dst_px[0] = s[0];
                                    dst_px[1] = s[1];
                                    dst_px[2] = s[2];
                                    dst_px[3] = 255;
                                }
                            }
                        }
                        Some((tr, tg, tb)) => {
                            for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                                let off = sx * 3;
                                if let Some(s) = curr_row.get(off..off + 3) {
                                    dst_px[0] = s[0];
                                    dst_px[1] = s[1];
                                    dst_px[2] = s[2];
                                    dst_px[3] = if s[0] == tr && s[1] == tg && s[2] == tb {
                                        0
                                    } else {
                                        255
                                    };
                                }
                            }
                        }
                    }
                }
                return;
            }
            (ColorType::Grayscale, 8) => {
                let trns_g = trns.and_then(|t| {
                    if t.len() >= 2 {
                        let tg = u16::from_be_bytes([t[0], t[1]]);
                        (tg <= 255).then_some(tg as u8)
                    } else {
                        None
                    }
                });
                if identity_x {
                    for (dst_px, &g) in dst_row.chunks_exact_mut(4).zip(curr_row.iter()) {
                        let a = if trns_g == Some(g) { 0 } else { 255 };
                        dst_px[0] = g;
                        dst_px[1] = g;
                        dst_px[2] = g;
                        dst_px[3] = a;
                    }
                } else {
                    for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                        if let Some(&g) = curr_row.get(sx) {
                            let a = if trns_g == Some(g) { 0 } else { 255 };
                            dst_px[0] = g;
                            dst_px[1] = g;
                            dst_px[2] = g;
                            dst_px[3] = a;
                        }
                    }
                }
                return;
            }
            (ColorType::GrayscaleAlpha, 8) => {
                if identity_x {
                    for (dst_px, s) in dst_row.chunks_exact_mut(4).zip(curr_row.chunks_exact(2)) {
                        let g = s[0];
                        dst_px[0] = g;
                        dst_px[1] = g;
                        dst_px[2] = g;
                        dst_px[3] = s[1];
                    }
                } else {
                    for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                        let off = sx * 2;
                        if let Some(s) = curr_row.get(off..off + 2) {
                            let g = s[0];
                            dst_px[0] = g;
                            dst_px[1] = g;
                            dst_px[2] = g;
                            dst_px[3] = s[1];
                        }
                    }
                }
                return;
            }
            (ColorType::Indexed, 8) => {
                if let Some(lut) = indexed_lut {
                    if identity_x {
                        for (dst_px, &idx) in dst_row.chunks_exact_mut(4).zip(curr_row.iter()) {
                            dst_px.copy_from_slice(&lut[idx as usize]);
                        }
                    } else {
                        for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                            let idx = curr_row.get(sx).copied().unwrap_or(0);
                            dst_px.copy_from_slice(&lut[idx as usize]);
                        }
                    }
                    return;
                }
            }
            (ColorType::Indexed, 1 | 2 | 4) => {
                if let Some(lut) = indexed_lut {
                    let depth = bit_depth as usize;
                    let per_byte = 8 / depth;
                    let mask = (1u8 << depth) - 1;
                    if identity_x {
                        for (sx, dst_px) in dst_row.chunks_exact_mut(4).enumerate() {
                            let byte = curr_row.get(sx / per_byte).copied().unwrap_or(0);
                            let shift = 8 - depth * (1 + (sx % per_byte));
                            let idx = (byte >> shift) & mask;
                            dst_px.copy_from_slice(&lut[idx as usize]);
                        }
                    } else {
                        for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
                            let byte = curr_row.get(sx / per_byte).copied().unwrap_or(0);
                            let shift = 8 - depth * (1 + (sx % per_byte));
                            let idx = (byte >> shift) & mask;
                            dst_px.copy_from_slice(&lut[idx as usize]);
                        }
                    }
                    return;
                }
            }
            _ => {}
        }
    }

    // General path for 1/2/4/16-bit formats and partial trailing scanlines.
    if identity_x {
        for (sx, dst_px) in dst_row.chunks_exact_mut(4).enumerate() {
            if valid_pixels.is_some_and(|vp| sx >= vp) {
                continue;
            }
            let rgba = sample_rgba_from_row(curr_row, sx, color_type, bit_depth, palette, trns);
            dst_px.copy_from_slice(&rgba);
        }
    } else {
        for (dst_px, &sx) in dst_row.chunks_exact_mut(4).zip(x_map.iter()) {
            if valid_pixels.is_some_and(|vp| sx >= vp) {
                continue;
            }
            let rgba = sample_rgba_from_row(curr_row, sx, color_type, bit_depth, palette, trns);
            dst_px.copy_from_slice(&rgba);
        }
    }
}

fn render_alignment_preview_raw(
    raw_bytes: &[u8],
    raw_color_type: ColorType,
    raw_bit_depth: u8,
    doc: &PngDocument,
    test_width: u32,
    test_height: u32,
    max_preview_dim: u32,
) -> Result<RgbaImageBuffer, CoreError> {
    if test_width == 0 || test_height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Preview dimensions must be non-zero, got {}x{}",
            test_width, test_height
        )));
    }
    if test_width > 32_768 || test_height > 32_768 {
        return Err(CoreError::ImageTooLarge {
            width: test_width,
            height: test_height,
        });
    }

    let (out_w, out_h) = fit_within_max_dim(test_width, test_height, max_preview_dim);
    if (out_w as u64).saturating_mul(out_h as u64) > MAX_CANDIDATE_PIXELS {
        return Err(CoreError::ImageTooLarge {
            width: out_w,
            height: out_h,
        });
    }

    let color_type = raw_color_type;
    let bit_depth = if color_type.is_valid_bit_depth(raw_bit_depth) {
        raw_bit_depth
    } else {
        8
    };
    let palette = find_plte_ci(doc);
    let trns = find_trns_ci(doc);

    let indexed_lut: Option<[[u8; 4]; 256]> = if color_type == ColorType::Indexed {
        let mut lut = [[0u8; 4]; 256];
        let pal = palette.as_deref();
        for (i, slot) in lut.iter_mut().enumerate() {
            let rgb = pal
                .and_then(|p| p.get(i).copied())
                .unwrap_or([i as u8, i as u8, i as u8]);
            let a = trns.and_then(|t| t.get(i).copied()).unwrap_or(255);
            *slot = [rgb[0], rgb[1], rgb[2], a];
        }
        Some(lut)
    } else {
        None
    };

    let row_len = scanline_bytes_for(color_type, bit_depth, test_width);
    let stride = row_len + 1;
    let bpp = filter_bpp_for(color_type, bit_depth);
    let bpp_bits = color_type.channels().saturating_mul(bit_depth as usize);
    let mut out = RgbaImageBuffer::new_transparent(out_w, out_h);

    let identity_x = out_w == test_width;
    let x_map: Vec<usize> = if identity_x {
        Vec::new()
    } else {
        (0..out_w as usize)
            .map(|ox| ((ox as u64 * test_width as u64) / out_w as u64) as usize)
            .collect()
    };

    let mut prev_row = vec![0u8; row_len];
    let mut curr_row = vec![0u8; row_len];
    let mut partial_src: Vec<u8> = Vec::new();
    let mut next_out_y = 0u32;
    let mut target_src_y = 0u32;
    let out_row_bytes = (out_w as usize) * 4;

    for src_y in 0..test_height {
        if next_out_y >= out_h {
            break;
        }
        let offset = (src_y as usize).saturating_mul(stride);
        let payload_start = offset.saturating_add(1);
        if payload_start >= raw_bytes.len() {
            // No pixel payload left for this or subsequent rows; trailing rows remain transparent.
            break;
        }

        // Exact lookahead skip: if this row is not sampled into `out` AND the next row either
        // does not exist or does not depend on `prev_row` (filter 0, 1, or invalid > 4 clamped
        // to 0), skip unfiltering this row with bit-identical output.
        if src_y != target_src_y {
            let next_y = src_y + 1;
            let next_needs_prev = if next_y < test_height {
                let next_off = (next_y as usize).saturating_mul(stride);
                next_off.saturating_add(1) < raw_bytes.len()
                    && matches!(raw_bytes[next_off], 2..=4)
            } else {
                false
            };
            if !next_needs_prev {
                continue;
            }
        }

        let filter = raw_bytes[offset];
        let (src_slice, valid_pixels): (&[u8], Option<usize>) =
            if payload_start + row_len <= raw_bytes.len() {
                (&raw_bytes[payload_start..payload_start + row_len], None)
            } else {
                partial_src.resize(row_len, 0);
                partial_src.fill(0);
                let avail = raw_bytes.len().saturating_sub(payload_start);
                partial_src[..avail].copy_from_slice(&raw_bytes[payload_start..]);
                let valid_px = if bpp_bits > 0 {
                    avail.saturating_mul(8) / bpp_bits
                } else {
                    0
                };
                (&partial_src, Some(valid_px))
            };

        unfilter_scanline_clamped(filter, src_slice, &prev_row, &mut curr_row, bpp);

        while next_out_y < out_h && src_y == target_src_y {
            let row_base = (next_out_y as usize) * out_row_bytes;
            let dst_row = &mut out.pixels[row_base..row_base + out_row_bytes];
            write_preview_row(
                &curr_row,
                dst_row,
                &x_map,
                identity_x,
                valid_pixels,
                color_type,
                bit_depth,
                palette.as_deref(),
                trns,
                indexed_lut.as_ref(),
            );
            next_out_y += 1;
            if next_out_y < out_h {
                target_src_y =
                    ((next_out_y as u64 * test_height as u64) / out_h as u64) as u32;
            }
        }

        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Engine D — Truncated / Partial IDAT Salvage
// ---------------------------------------------------------------------------

/// Salvages all recoverable scanlines from a truncated or partially corrupted `IDAT` stream,
/// either padding missing rows transparently (`PadTransparent`) or cropping `IHDR.height` to the
/// recovered row count (`CropToRecoveredRows`), then re-encodes valid zlib `IDAT`, `IEND`, and CRCs.
pub fn salvage_truncated_png(
    doc: &PngDocument,
    mode: SalvageMode,
) -> Result<(PngDocument, SalvageReport), CoreError> {
    let (_, ihdr_chunk) = find_ihdr_ci(doc).ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;
    if ihdr.width == 0 || ihdr.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Dimensions must be non-zero, got {}x{}",
            ihdr.width, ihdr.height
        )));
    }
    if !ihdr.color_type.is_valid_bit_depth(ihdr.bit_depth) {
        return Err(CoreError::InvalidIhdr(format!(
            "Unsupported bit depth {} for {:?}",
            ihdr.bit_depth, ihdr.color_type
        )));
    }
    if (ihdr.width as u64).saturating_mul(ihdr.height as u64) > MAX_CANDIDATE_PIXELS {
        return Err(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        });
    }

    let stream = decompress_idat_for_repair(doc)?;
    let bytes_recovered = stream.raw_bytes.len();
    if bytes_recovered == 0 {
        return Err(CoreError::DecompressionFailed(
            "No scanline bytes could be inflated from IDAT".to_string(),
        ));
    }

    let declared_rows = ihdr.height;
    let row_len = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, ihdr.width);
    let stride = row_len + 1;
    let bpp = filter_bpp_for(ihdr.color_type, ihdr.bit_depth);

    let full_rows = (bytes_recovered / stride).min(declared_rows as usize);
    let rem = bytes_recovered.saturating_sub(full_rows * stride);
    let has_partial = full_rows < declared_rows as usize && rem > 1;
    let recovered_rows_usize = (full_rows + usize::from(has_partial)).min(declared_rows as usize);
    let recovered_rows = recovered_rows_usize as u32;

    let mut prev_row = vec![0u8; row_len];
    let mut curr_row = vec![0u8; row_len];
    let mut partial_src = vec![0u8; row_len];
    let mut unfiltered_rows: Vec<Vec<u8>> = Vec::with_capacity(declared_rows as usize);

    for y in 0..recovered_rows_usize {
        let off = y * stride;
        let filter = stream.raw_bytes[off];
        let payload_start = off + 1;
        let src: &[u8] = if payload_start + row_len <= bytes_recovered {
            &stream.raw_bytes[payload_start..payload_start + row_len]
        } else {
            partial_src.fill(0);
            let avail = bytes_recovered.saturating_sub(payload_start);
            if avail > 0 {
                partial_src[..avail].copy_from_slice(&stream.raw_bytes[payload_start..]);
            }
            &partial_src
        };
        unfilter_scanline_clamped(filter, src, &prev_row, &mut curr_row, bpp);
        unfiltered_rows.push(curr_row.clone());
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    let mut out_ihdr = ihdr;
    out_ihdr.interlace = 0;

    match mode {
        SalvageMode::PadTransparent => {
            while unfiltered_rows.len() < declared_rows as usize {
                unfiltered_rows.push(vec![0u8; row_len]);
            }
        }
        SalvageMode::CropToRecoveredRows => {
            if unfiltered_rows.is_empty() {
                unfiltered_rows.push(vec![0u8; row_len]);
            }
            out_ihdr.height = unfiltered_rows.len() as u32;
        }
    }

    let new_idat =
        encode_scanlines_to_idat(&out_ihdr, &unfiltered_rows, 6, &FilterStrategy::AdaptiveMinSum)?;

    let had_trunc_trailing = truncated_trailing_idat_slice(doc).is_some();
    let (mut repaired, _) = fix_structure_without_crcs(doc);
    let ihdr_idx = find_ihdr_ci(&repaired)
        .map(|(i, _)| i)
        .ok_or(CoreError::MissingIhdr)?;
    repaired.chunks[ihdr_idx].chunk_type = ChunkType::IHDR;
    let ihdr_id = repaired.chunks[ihdr_idx].id;
    repaired.replace_chunk_data(ihdr_id, out_ihdr.to_bytes().to_vec(), true)?;

    // Replace all IDAT chunks with the newly encoded single valid IDAT chunk.
    let first_idat = repaired
        .chunks
        .iter()
        .position(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IDAT"))
        .unwrap_or_else(|| {
            repaired
                .chunks
                .iter()
                .position(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IEND"))
                .unwrap_or(repaired.chunks.len())
        });
    repaired
        .chunks
        .retain(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IDAT"));
    let insert_at = first_idat.min(repaired.chunks.len());
    repaired.insert_chunk(insert_at, ChunkType::IDAT, new_idat)?;

    // If original document lacked IEND (or held a raw-EOF truncated trailing IDAT), clear trailing fragment bytes.
    if had_trunc_trailing
        || doc
            .chunks
            .iter()
            .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IEND"))
    {
        repaired.trailing_data.clear();
    }

    repaired.recalc_all_crcs();

    Ok((
        repaired,
        SalvageReport {
            recovered_rows,
            declared_rows,
            bytes_recovered,
        },
    ))
}

// ---------------------------------------------------------------------------
// Engine E — Raw Byte Stream Resync & Line-Ending Repair
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LineEndingKind {
    CrlfToLf,         // 89 50 4E 47 0A 1A 0A (stripped \r)
    LfToCrlfDoubled,  // 89 50 4E 47 0D 0D 0A 1A 0D 0A (\n -> \r\n everywhere)
    BareLfToCrlf,     // 89 50 4E 47 0D 0A 1A 0D 0A (bare \n -> \r\n)
}

fn detect_line_ending_corruption(raw: &[u8]) -> Option<LineEndingKind> {
    if raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0D, 0x0A, 0x1A, 0x0D, 0x0A]) {
        Some(LineEndingKind::LfToCrlfDoubled)
    } else if raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0D, 0x0A]) {
        Some(LineEndingKind::BareLfToCrlf)
    } else if raw.starts_with(&[0x89, b'P', b'N', b'G', 0x0A, 0x1A, 0x0A]) {
        Some(LineEndingKind::CrlfToLf)
    } else {
        None
    }
}

fn replace_crlf_with_lf(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut i = 0usize;
    while i < data.len() {
        if i + 1 < data.len() && data[i] == 0x0D && data[i + 1] == 0x0A {
            out.push(0x0A);
            i += 2;
        } else {
            out.push(data[i]);
            i += 1;
        }
    }
    out
}

fn replace_lf_with_crlf(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() + data.len() / 32);
    for &b in data {
        if b == 0x0A {
            out.push(0x0D);
        }
        out.push(b);
    }
    out
}

fn score_parsed_document(doc: &PngDocument) -> usize {
    let mut score = 0usize;
    if doc.signature_valid {
        score += 10;
    }
    if doc.chunks.iter().any(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IHDR")) {
        score += 50;
    }
    if doc.chunks.iter().any(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IDAT")) {
        score += 50;
    }
    if doc.chunks.iter().any(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IEND")) {
        score += 40;
    }
    for c in &doc.chunks {
        if c.crc_valid {
            score += 20;
        }
        if c.chunk_type.is_valid_ascii_name() {
            score += 5;
        }
    }
    score
}

/// Attempts exact per-chunk restoration when `CRLF -> LF` stripped `0x0D` bytes before `0x0A`
/// inside one or more chunks (bounded combinatorial search verified by CRC-32).
fn repair_crlf_stripped_body(body: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(8 + body.len() + 32);
    out.extend_from_slice(&PNG_SIGNATURE);

    let mut offset = 0usize;
    while offset < body.len() {
        if offset + 12 > body.len() {
            out.extend_from_slice(&body[offset..]);
            break;
        }

        let len = u32::from_be_bytes([
            body[offset],
            body[offset + 1],
            body[offset + 2],
            body[offset + 3],
        ]) as usize;
        let tag = [
            body[offset + 4],
            body[offset + 5],
            body[offset + 6],
            body[offset + 7],
        ];
        if !is_known_chunk_tag_ci(&tag) {
            return None;
        }

        // Fast path: chunk fits and CRC matches untouched.
        if let Some(end) = offset.checked_add(12).and_then(|v| v.checked_add(len)) {
            if end <= body.len() {
                let data = &body[offset + 8..offset + 8 + len];
                let crc = u32::from_be_bytes([
                    body[end - 4],
                    body[end - 3],
                    body[end - 2],
                    body[end - 1],
                ]);
                if compute_crc(&tag, data) == crc {
                    out.extend_from_slice(&body[offset..end]);
                    offset = end;
                    if tag.eq_ignore_ascii_case(b"IEND") {
                        out.extend_from_slice(&body[offset..]);
                        break;
                    }
                    continue;
                }
            }
        }

        // Slow path: `missing` bytes of 0x0D were stripped inside [offset+8 .. next_header].
        // Locate the next known chunk header ahead.
        let search_start = offset + 8;
        let search_limit = (offset + 12 + len).min(body.len());
        let mut recovered_chunk: Option<(Vec<u8>, usize)> = None;

        for next_tag_pos in (search_start + 4)..=search_limit.saturating_sub(4) {
            if !is_known_chunk_tag_exact(&body[next_tag_pos..next_tag_pos + 4]) {
                continue;
            }
            let next_header = next_tag_pos - 4;
            if next_header < offset + 8 {
                continue;
            }
            let raw_body_and_crc = &body[offset + 8..next_header];
            let expected_payload_and_crc = len + 4;
            if raw_body_and_crc.len() > expected_payload_and_crc {
                continue;
            }
            let missing = expected_payload_and_crc - raw_body_and_crc.len();
            if missing == 0 {
                continue;
            }

            let lf_positions: Vec<usize> = raw_body_and_crc
                .iter()
                .enumerate()
                .filter_map(|(i, &b)| if b == 0x0A { Some(i) } else { None })
                .collect();

            if lf_positions.len() < missing {
                continue;
            }

            if lf_positions.len() == missing {
                let restored = restore_cr_at_positions(raw_body_and_crc, &lf_positions);
                if restored.len() == expected_payload_and_crc {
                    let data = &restored[..len];
                    let crc = u32::from_be_bytes([
                        restored[len],
                        restored[len + 1],
                        restored[len + 2],
                        restored[len + 3],
                    ]);
                    if compute_crc(&tag, data) == crc {
                        recovered_chunk = Some((restored, next_header));
                        break;
                    }
                }
            } else if missing <= 3 && lf_positions.len() <= 24 {
                if let Some(restored) =
                    find_matching_cr_insertions(&tag, raw_body_and_crc, &lf_positions, missing, len)
                {
                    recovered_chunk = Some((restored, next_header));
                    break;
                }
            }
        }

        if let Some((restored_body_and_crc, next_header)) = recovered_chunk {
            out.extend_from_slice(&(len as u32).to_be_bytes());
            out.extend_from_slice(&tag);
            out.extend_from_slice(&restored_body_and_crc);
            offset = next_header;
        } else {
            return None;
        }
    }

    Some(out)
}

fn restore_cr_at_positions(slice: &[u8], positions: &[usize]) -> Vec<u8> {
    let mut out = Vec::with_capacity(slice.len() + positions.len());
    let mut pos_iter = positions.iter().copied().peekable();
    for (idx, &b) in slice.iter().enumerate() {
        if pos_iter.peek() == Some(&idx) {
            out.push(0x0D);
            pos_iter.next();
        }
        out.push(b);
    }
    out
}

fn find_matching_cr_insertions(
    tag: &[u8; 4],
    raw: &[u8],
    lf_positions: &[usize],
    missing: usize,
    data_len: usize,
) -> Option<Vec<u8>> {
    let n = lf_positions.len();
    let check_choice = |chosen: &[usize]| -> Option<Vec<u8>> {
        let restored = restore_cr_at_positions(raw, chosen);
        if restored.len() != data_len + 4 {
            return None;
        }
        let crc = u32::from_be_bytes([
            restored[data_len],
            restored[data_len + 1],
            restored[data_len + 2],
            restored[data_len + 3],
        ]);
        if compute_crc(tag, &restored[..data_len]) == crc {
            Some(restored)
        } else {
            None
        }
    };

    match missing {
        1 => {
            for &p0 in lf_positions {
                if let Some(res) = check_choice(&[p0]) {
                    return Some(res);
                }
            }
        }
        2 => {
            for i in 0..n {
                for j in (i + 1)..n {
                    if let Some(res) = check_choice(&[lf_positions[i], lf_positions[j]]) {
                        return Some(res);
                    }
                }
            }
        }
        3 => {
            let mut attempts = 0usize;
            for i in 0..n {
                for j in (i + 1)..n {
                    for k in (j + 1)..n {
                        attempts += 1;
                        if attempts > 2048 {
                            return None;
                        }
                        if let Some(res) =
                            check_choice(&[lf_positions[i], lf_positions[j], lf_positions[k]])
                        {
                            return Some(res);
                        }
                    }
                }
            }
        }
        _ => {}
    }
    None
}

#[derive(Debug, Clone, Copy)]
struct StrongAnchor {
    header_start: usize,
    end: usize,
    chunk_type: ChunkType,
    crc: u32,
    crc_valid: bool,
}

fn find_strong_anchors(bytes: &[u8]) -> Vec<StrongAnchor> {
    let mut anchors = Vec::new();
    if bytes.len() < 12 {
        return anchors;
    }
    let start = if bytes.len() >= 12 { 4 } else { 0 };
    for pos in start..=bytes.len() - 8 {
        let tag_slice = &bytes[pos..pos + 4];
        if !is_known_chunk_tag_ci(tag_slice) {
            continue;
        }
        let header_start = pos - 4;
        let len = u32::from_be_bytes([
            bytes[header_start],
            bytes[header_start + 1],
            bytes[header_start + 2],
            bytes[header_start + 3],
        ]) as usize;
        let Some(end) = pos.checked_add(4).and_then(|v| v.checked_add(len)).and_then(|v| v.checked_add(4)) else {
            continue;
        };
        if end > bytes.len() {
            continue;
        }
        let tag = [tag_slice[0], tag_slice[1], tag_slice[2], tag_slice[3]];
        let data = &bytes[pos + 4..pos + 4 + len];
        let crc = u32::from_be_bytes([
            bytes[end - 4],
            bytes[end - 3],
            bytes[end - 2],
            bytes[end - 1],
        ]);
        let crc_valid = compute_crc(&tag, data) == crc;
        let is_ihdr_shape = tag.eq_ignore_ascii_case(b"IHDR") && len == 13;
        let is_iend_shape = tag.eq_ignore_ascii_case(b"IEND") && len == 0;
        if crc_valid || is_ihdr_shape || is_iend_shape {
            anchors.push(StrongAnchor {
                header_start,
                end,
                chunk_type: ChunkType(tag),
                crc,
                crc_valid,
            });
        }
    }
    anchors
}

fn contains_known_chunk_tag(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    bytes.windows(4).any(is_known_chunk_tag_exact)
}

fn resync_corrupted_chunks(bytes: &[u8]) -> Option<(PngDocument, usize)> {
    if bytes.len() < 20 {
        return None;
    }
    let anchors = find_strong_anchors(bytes);
    if anchors.is_empty() {
        return None;
    }

    let mut doc = PngDocument::new_empty();
    let mut sig = [0u8; 8];
    sig.copy_from_slice(&bytes[..8]);
    doc.signature = sig;
    doc.signature_valid = sig == PNG_SIGNATURE;

    let mut rescued_lengths = 0usize;
    let mut cursor = 8usize;
    let mut saw_iend = false;

    while cursor + 12 <= bytes.len() {
        // 1. Direct match with a verified strong anchor at `cursor`.
        if let Some(anchor) = anchors.iter().find(|a| a.header_start == cursor) {
            let id = doc.alloc_chunk_id();
            let data = bytes[anchor.header_start + 8..anchor.end - 4].to_vec();
            doc.chunks.push(PngChunk {
                id,
                chunk_type: anchor.chunk_type,
                data,
                crc: anchor.crc,
                crc_valid: anchor.crc_valid,
                original_offset: anchor.header_start,
            });
            cursor = anchor.end;
            if eq_chunk_ascii_ci(anchor.chunk_type, *b"IEND") {
                saw_iend = true;
                break;
            }
            continue;
        }

        // 2. Known chunk tag right at `cursor + 4`, but its 4-byte length field is corrupted!
        let tag_slice = &bytes[cursor + 4..cursor + 8];
        if is_known_chunk_tag_ci(tag_slice) {
            let tag = [tag_slice[0], tag_slice[1], tag_slice[2], tag_slice[3]];
            let next_anchors: Vec<&StrongAnchor> = anchors
                .iter()
                .filter(|a| a.header_start >= cursor + 12)
                .take(16)
                .collect();

            // First try to find a boundary where the chunk's stored CRC-32 matches verbatim!
            let mut matched: Option<(usize, u32, bool)> = None;
            for a in &next_anchors {
                let data_end = a.header_start - 4;
                let data = &bytes[cursor + 8..data_end];
                let stored_crc = u32::from_be_bytes([
                    bytes[data_end],
                    bytes[data_end + 1],
                    bytes[data_end + 2],
                    bytes[data_end + 3],
                ]);
                if compute_crc(&tag, data) == stored_crc {
                    matched = Some((a.header_start, stored_crc, true));
                    break;
                }
            }

            // Fallback: if CRC was also altered, span up to the nearest strong anchor.
            if matched.is_none() {
                if let Some(first_next) = next_anchors.first() {
                    let data_end = first_next.header_start - 4;
                    let data = &bytes[cursor + 8..data_end];
                    let recalc = compute_crc(&tag, data);
                    matched = Some((first_next.header_start, recalc, true));
                }
            }

            if let Some((next_header, crc, crc_valid)) = matched {
                let data = bytes[cursor + 8..next_header - 4].to_vec();
                let id = doc.alloc_chunk_id();
                doc.chunks.push(PngChunk {
                    id,
                    chunk_type: ChunkType(tag),
                    data,
                    crc,
                    crc_valid,
                    original_offset: cursor,
                });
                rescued_lengths += 1;
                cursor = next_header;
                continue;
            } else if next_anchors.is_empty()
                && extract_truncated_trailing_idat(&bytes[cursor..]).is_some()
            {
                // Preserve a genuine raw-EOF truncated IDAT chunk verbatim in trailing_data
                // so Engine D can salvage all complete scanlines.
                doc.trailing_data.extend_from_slice(&bytes[cursor..]);
                cursor = bytes.len();
                break;
            }
        }

        // 3. Otherwise advance to the next strong anchor after `cursor`.
        if let Some(next_a) = anchors.iter().find(|a| a.header_start > cursor) {
            cursor = next_a.header_start;
        } else {
            break;
        }
    }

    if cursor < bytes.len()
        && (saw_iend || extract_truncated_trailing_idat(&bytes[cursor..]).is_some())
    {
        doc.trailing_data.extend_from_slice(&bytes[cursor..]);
    }

    if doc.chunks.is_empty() {
        None
    } else {
        Some((doc, rescued_lengths))
    }
}

/// Returns `Some(pos)` if `bytes` has `pos > 0` leading junk bytes before a `\x89PNG`
/// signature, while ensuring we NEVER misidentify a cover PNG that has a corrupted 8-byte
/// signature + an embedded trailing PNG after `IEND`/`iend` as "leading junk".
fn find_leading_junk_len(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < 12 {
        return None;
    }
    if bytes.starts_with(&PNG_SIGNATURE)
        || detect_line_ending_corruption(bytes).is_some()
        || bytes.starts_with(&[0x09, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A])
    {
        return None;
    }
    // If offset 8 already starts a valid 13-byte IHDR/ihdr chunk, bytes 0..8 are a damaged
    // cover-PNG signature — NOT leading garbage before an embedded trailing PNG!
    if bytes.len() >= 16
        && u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) == 13
        && bytes[12..16].eq_ignore_ascii_case(b"IHDR")
    {
        return None;
    }

    let pos = bytes
        .windows(4)
        .position(|w| w == [0x89, b'P', b'N', b'G'])?;
    if pos == 0 {
        return None;
    }

    // Also guard non-standard pre-IHDR cover PNGs (e.g., CgBI before IHDR with damaged signature):
    // if fault-tolerant parsing already finds an IHDR/ihdr strictly before `pos`, keep cover intact!
    if let Ok(parsed) = PngDocument::from_bytes(bytes) {
        if parsed
            .chunks
            .iter()
            .any(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IHDR") && c.original_offset < pos)
        {
            return None;
        }
    }

    Some(pos)
}

/// Repairs raw file bytes before standard chunk-level parsing:
/// 1. Strips leading junk bytes preceding `\x89PNG`.
/// 2. Detects and reverses FTP/HTTP text-mode line-ending corruption (`CRLF <-> LF`).
/// 3. Resyncs chunk boundaries using known PNG tags and CRC-32 anchors when chunk length fields
///    are corrupted or out of bounds.
pub fn repair_raw_file_bytes(raw: &[u8]) -> Result<(PngDocument, Vec<RepairActionLog>), CoreError> {
    if raw.is_empty() {
        return Err(CoreError::EmptyInput);
    }
    if raw.len() < 8 {
        return Err(CoreError::TooShort {
            expected: 8,
            actual: raw.len(),
        });
    }

    let mut actions = Vec::new();
    let mut working = raw.to_vec();

    // Stage 1: Strip leading junk before `\x89PNG` if signature doesn't start at offset 0
    // and no cover PNG IHDR precedes that signature.
    if let Some(pos) = find_leading_junk_len(&working) {
        working = working[pos..].to_vec();
        actions.push(RepairActionLog {
            title_zh: "剥离文件头前导垃圾字节".to_string(),
            title_en: "Stripped leading junk bytes".to_string(),
            detail_zh: format!("已移除 PNG 签名之前的 {pos} 字节冗余前导数据。"),
            detail_en: format!("Removed {pos} leading garbage byte(s) before PNG signature."),
        });
    }

    // Stage 2: Detect and reverse FTP/HTTP text-mode line-ending corruption.
    if let Some(le_kind) = detect_line_ending_corruption(&working) {
        match le_kind {
            LineEndingKind::LfToCrlfDoubled => {
                working = replace_crlf_with_lf(&working);
                actions.push(RepairActionLog {
                    title_zh: "还原 LF→CRLF 文本传输损坏".to_string(),
                    title_en: "Reversed LF->CRLF text-mode corruption".to_string(),
                    detail_zh: "检测到文件被文本模式将所有 0x0A 替换为 0x0D 0x0A（出现双 \\r），已全局还原。".to_string(),
                    detail_en: "Detected LF->CRLF expansion (doubled \\r in signature); reversed 0x0D 0x0A -> 0x0A across stream.".to_string(),
                });
            }
            LineEndingKind::BareLfToCrlf => {
                let body_fixed = replace_crlf_with_lf(&working[9..]);
                let mut cand_a = Vec::with_capacity(8 + body_fixed.len());
                cand_a.extend_from_slice(&PNG_SIGNATURE);
                cand_a.extend_from_slice(&body_fixed);

                let mut cand_b = Vec::with_capacity(8 + working.len() - 9);
                cand_b.extend_from_slice(&PNG_SIGNATURE);
                cand_b.extend_from_slice(&working[9..]);

                let score_a = PngDocument::from_bytes(&cand_a)
                    .map(|d| score_parsed_document(&d))
                    .unwrap_or(0);
                let score_b = PngDocument::from_bytes(&cand_b)
                    .map(|d| score_parsed_document(&d))
                    .unwrap_or(0);
                working = if score_a >= score_b { cand_a } else { cand_b };
                actions.push(RepairActionLog {
                    title_zh: "还原单换行 LF→CRLF 传输损坏".to_string(),
                    title_en: "Reversed bare LF->CRLF corruption".to_string(),
                    detail_zh: "检测到文件头第 8 字节 0x0A 被扩展为 0x0D 0x0A，已还原标准签名与数据流。".to_string(),
                    detail_en: "Detected bare LF->CRLF expansion in PNG signature and body; restored binary framing.".to_string(),
                });
            }
            LineEndingKind::CrlfToLf => {
                let body = &working[7..];
                let mut cand_plain = Vec::with_capacity(8 + body.len());
                cand_plain.extend_from_slice(&PNG_SIGNATURE);
                cand_plain.extend_from_slice(body);

                let mut best_buf = cand_plain.clone();
                let mut best_score = PngDocument::from_bytes(&cand_plain)
                    .map(|d| score_parsed_document(&d))
                    .unwrap_or(0);

                // Also test smart per-chunk CRC-guided restoration of stripped 0x0D bytes.
                if let Some(smart) = repair_crlf_stripped_body(body) {
                    let s = PngDocument::from_bytes(&smart)
                        .map(|d| score_parsed_document(&d))
                        .unwrap_or(0);
                    if s > best_score {
                        best_score = s;
                        best_buf = smart;
                    }
                }

                // Also test global LF -> CRLF on body in case every 0x0A was originally CRLF.
                let body_crlf = replace_lf_with_crlf(body);
                let mut cand_all = Vec::with_capacity(8 + body_crlf.len());
                cand_all.extend_from_slice(&PNG_SIGNATURE);
                cand_all.extend_from_slice(&body_crlf);
                let s_all = PngDocument::from_bytes(&cand_all)
                    .map(|d| score_parsed_document(&d))
                    .unwrap_or(0);
                if s_all > best_score {
                    best_buf = cand_all;
                }

                working = best_buf;
                actions.push(RepairActionLog {
                    title_zh: "还原 CRLF→LF 缺失回车符损坏".to_string(),
                    title_en: "Reversed CRLF->LF corruption".to_string(),
                    detail_zh: "检测到文件头及数据流中的 0x0D 0x0A 被截断为 0x0A，已修复签名并重建数据块边界。".to_string(),
                    detail_en: "Detected stripped 0x0D bytes (CRLF->LF text-mode corruption); restored PNG signature and chunk framing.".to_string(),
                });
            }
        }
    }

    // Stage 3: Parse and resync chunk boundaries if chunk length fields were corrupted.
    let naive = PngDocument::from_bytes(&working)?;
    let has_eof_truncated_idat = truncated_trailing_idat_slice(&naive).is_some();
    let needs_resync = naive
        .chunks
        .iter()
        .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IHDR"))
        || (!has_eof_truncated_idat
            && naive
                .chunks
                .iter()
                .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IDAT")))
        || naive
            .chunks
            .iter()
            .any(|c| !c.chunk_type.is_valid_ascii_name())
        || (!has_eof_truncated_idat
            && naive
                .chunks
                .iter()
                .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IEND"))
            && contains_known_chunk_tag(&naive.trailing_data));

    if needs_resync {
        if let Some((resynced, rescued_count)) = resync_corrupted_chunks(&working) {
            if score_parsed_document(&resynced) > score_parsed_document(&naive) {
                actions.push(RepairActionLog {
                    title_zh: "数据块长度越界重同步".to_string(),
                    title_en: "Resynced corrupted chunk boundaries".to_string(),
                    detail_zh: format!(
                        "通过扫描标准块标签与 CRC-32 锚点，恢复了 {} 个数据块（修复 {} 处损坏的块长度字段）。",
                        resynced.chunks.len(),
                        rescued_count
                    ),
                    detail_en: format!(
                        "Recovered {} chunk(s) by scanning PNG tags and CRC-32 anchors (repaired {} corrupted length field(s)).",
                        resynced.chunks.len(),
                        rescued_count
                    ),
                });
                return Ok((resynced, actions));
            }
        }
    }

    Ok((naive, actions))
}

// ---------------------------------------------------------------------------
// Engine F — Apple iOS CgBI Uncrush
// ---------------------------------------------------------------------------

/// Converts a non-standard Apple iOS `CgBI` ("crushed") PNG back into a standard PNG:
/// strips `CgBI` (and stale `iDOT`), inflates raw-Deflate `IDAT`, unfilters scanlines,
/// swaps `B <-> R`, un-premultiplies alpha, and re-encodes standard zlib `IDAT` with valid CRCs.
pub fn uncrush_cgbi_png(doc: &PngDocument) -> Result<PngDocument, CoreError> {
    if doc.first_chunk(ChunkType::CGBI).is_none() {
        return Err(CoreError::InvalidChunkData(
            "Document does not contain an Apple CgBI chunk".to_string(),
        ));
    }

    let (_, ihdr_chunk) = find_ihdr_ci(doc).ok_or(CoreError::MissingIhdr)?;
    let ihdr = IhdrInfo::from_bytes(&ihdr_chunk.data)?;
    if ihdr.width == 0 || ihdr.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Dimensions must be non-zero, got {}x{}",
            ihdr.width, ihdr.height
        )));
    }
    if (ihdr.width as u64).saturating_mul(ihdr.height as u64) > MAX_CANDIDATE_PIXELS {
        return Err(CoreError::ImageTooLarge {
            width: ihdr.width,
            height: ihdr.height,
        });
    }

    let (idat_bytes, idat_count, _) = collect_idat_bytes_ci(doc);
    if idat_count == 0 || idat_bytes.is_empty() {
        return Err(CoreError::MissingIdat);
    }

    // Apple CgBI uses raw RFC-1951 deflate (no zlib header/Adler-32).
    let (raw_bytes, _) = match inflate_stream_capped(DeflateDecoder::new(idat_bytes.as_slice())) {
        Ok(res) if !res.0.is_empty() => res,
        _ => inflate_stream_capped(ZlibDecoder::new(idat_bytes.as_slice()))?,
    };

    let row_len = scanline_bytes_for(ihdr.color_type, ihdr.bit_depth, ihdr.width);
    let stride = row_len + 1;
    let expected = (ihdr.height as usize).saturating_mul(stride);
    if raw_bytes.len() < expected {
        return Err(CoreError::InvalidScanlineLength {
            expected,
            actual: raw_bytes.len(),
        });
    }

    let bpp = filter_bpp_for(ihdr.color_type, ihdr.bit_depth);
    let mut prev_row = vec![0u8; row_len];
    let mut curr_row = vec![0u8; row_len];
    let mut out_rows: Vec<Vec<u8>> = Vec::with_capacity(ihdr.height as usize);

    for y in 0..ihdr.height as usize {
        let off = y * stride;
        let filter = raw_bytes[off];
        let src = &raw_bytes[off + 1..off + 1 + row_len];
        unfilter_scanline_clamped(filter, src, &prev_row, &mut curr_row, bpp);

        let mut converted = curr_row.clone();
        match (ihdr.color_type, ihdr.bit_depth) {
            (ColorType::Rgba, 8) => {
                for px in converted.chunks_exact_mut(4) {
                    px.swap(0, 2); // BGRA -> RGBA
                    let a = px[3] as u32;
                    if a > 0 && a < 255 {
                        px[0] = (((px[0] as u32) * 255 + (a / 2)) / a).min(255) as u8;
                        px[1] = (((px[1] as u32) * 255 + (a / 2)) / a).min(255) as u8;
                        px[2] = (((px[2] as u32) * 255 + (a / 2)) / a).min(255) as u8;
                    } else if a == 0 {
                        px[0] = 0;
                        px[1] = 0;
                        px[2] = 0;
                    }
                }
            }
            (ColorType::Rgb, 8) => {
                for px in converted.chunks_exact_mut(3) {
                    px.swap(0, 2); // BGR -> RGB
                }
            }
            (ColorType::Rgba, 16) => {
                for px in converted.chunks_exact_mut(8) {
                    let b_hi = px[0];
                    let b_lo = px[1];
                    px[0] = px[4];
                    px[1] = px[5];
                    px[4] = b_hi;
                    px[5] = b_lo;
                    let a = u16::from_be_bytes([px[6], px[7]]) as u32;
                    if a > 0 && a < 65535 {
                        for ch in 0..3 {
                            let v = u16::from_be_bytes([px[ch * 2], px[ch * 2 + 1]]) as u32;
                            let un = ((v * 65535 + (a / 2)) / a).min(65535) as u16;
                            let be = un.to_be_bytes();
                            px[ch * 2] = be[0];
                            px[ch * 2 + 1] = be[1];
                        }
                    } else if a == 0 {
                        px[0..6].fill(0);
                    }
                }
            }
            (ColorType::Rgb, 16) => {
                for px in converted.chunks_exact_mut(6) {
                    let b_hi = px[0];
                    let b_lo = px[1];
                    px[0] = px[4];
                    px[1] = px[5];
                    px[4] = b_hi;
                    px[5] = b_lo;
                }
            }
            (ColorType::GrayscaleAlpha, 8) => {
                for px in converted.chunks_exact_mut(2) {
                    let a = px[1] as u32;
                    if a > 0 && a < 255 {
                        px[0] = (((px[0] as u32) * 255 + (a / 2)) / a).min(255) as u8;
                    } else if a == 0 {
                        px[0] = 0;
                    }
                }
            }
            (ColorType::GrayscaleAlpha, 16) => {
                for px in converted.chunks_exact_mut(4) {
                    let a = u16::from_be_bytes([px[2], px[3]]) as u32;
                    if a > 0 && a < 65535 {
                        let g = u16::from_be_bytes([px[0], px[1]]) as u32;
                        let un = ((g * 65535 + (a / 2)) / a).min(65535) as u16;
                        let be = un.to_be_bytes();
                        px[0] = be[0];
                        px[1] = be[1];
                    } else if a == 0 {
                        px[0] = 0;
                        px[1] = 0;
                    }
                }
            }
            _ => {}
        }

        out_rows.push(converted);
        std::mem::swap(&mut prev_row, &mut curr_row);
    }

    let std_idat = encode_scanlines_to_idat(&ihdr, &out_rows, 6, &FilterStrategy::AdaptiveMinSum)?;

    let mut out = doc.clone();
    out.fix_signature();
    out.chunks
        .retain(|c| c.chunk_type != ChunkType::CGBI && c.chunk_type != ChunkType::IDOT);

    let first_idat = out
        .chunks
        .iter()
        .position(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IDAT"))
        .unwrap_or_else(|| {
            find_ihdr_ci(&out)
                .map(|(i, _)| i + 1)
                .unwrap_or(out.chunks.len())
        });
    out.chunks
        .retain(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IDAT"));
    let insert_at = first_idat.min(out.chunks.len());
    out.insert_chunk(insert_at, ChunkType::IDAT, std_idat)?;

    let (mut normalized, _) = fix_structure_without_crcs(&out);
    normalized.recalc_all_crcs();
    Ok(normalized)
}

// ---------------------------------------------------------------------------
// Engine G — Chunk Name Case / Order / Missing IEND & CRC Fix
// ---------------------------------------------------------------------------

fn is_pre_plte_chunk(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::CHRM
            | ChunkType::GAMA
            | ChunkType::ICCP
            | ChunkType::SBIT
            | ChunkType::SRGB
            | ChunkType::CICP
            | ChunkType::MDCV
            | ChunkType::CLLI
    )
}

fn is_post_plte_pre_idat_chunk(ct: ChunkType) -> bool {
    matches!(
        ct,
        ChunkType::TRNS
            | ChunkType::BKGD
            | ChunkType::HIST
            | ChunkType::PHYS
            | ChunkType::SPLT
            | ChunkType::ACTL
    )
}

fn chunk_order_has_violations(doc: &PngDocument) -> bool {
    let issues = validate_document(doc);
    issues.iter().any(|i| {
        matches!(
            i.code.as_str(),
            "IHDR_NOT_FIRST"
                | "IEND_NOT_LAST"
                | "PLTE_AFTER_IDAT"
                | "NON_CONTIGUOUS_IDAT"
                | "CHUNK_MUST_PRECEDE_PLTE"
                | "CHUNK_MUST_PRECEDE_IDAT"
                | "CHUNK_MUST_FOLLOW_PLTE"
                | "FDAT_BEFORE_IDAT"
        )
    })
}

fn fix_structure_without_crcs(doc: &PngDocument) -> (PngDocument, Vec<RepairActionLog>) {
    let mut out = doc.clone();
    let mut actions = Vec::new();

    // 1. Fix PNG signature.
    if !out.signature_valid || out.signature != PNG_SIGNATURE {
        out.fix_signature();
        actions.push(RepairActionLog {
            title_zh: "修复 PNG 文件头签名".to_string(),
            title_en: "Repaired PNG file signature".to_string(),
            detail_zh: "已恢复标准 8 字节 PNG 签名（89 50 4E 47 0D 0A 1A 0A）。".to_string(),
            detail_en: "Restored standard 8-byte PNG signature (89 50 4E 47 0D 0A 1A 0A)."
                .to_string(),
        });
    }

    // 2. Fix corrupted chunk name casing (ihdr -> IHDR, iend -> IEND, etc.).
    let mut renamed_pairs = Vec::new();
    for chunk in &mut out.chunks {
        if let Some(canonical) = canonical_chunk_name(chunk.chunk_type) {
            if chunk.chunk_type != canonical {
                renamed_pairs.push(format!(
                    "{}→{}",
                    chunk.chunk_type.display_string(),
                    canonical.display_string()
                ));
                chunk.chunk_type = canonical;
                chunk.crc_valid = chunk.crc == compute_crc(&canonical.0, &chunk.data);
            }
        }
    }
    if !renamed_pairs.is_empty() {
        let joined = renamed_pairs.join(", ");
        actions.push(RepairActionLog {
            title_zh: "修复数据块类型名大小写".to_string(),
            title_en: "Normalized corrupted chunk names".to_string(),
            detail_zh: format!("已将异常块名还原为标准规范名称：{joined}。"),
            detail_en: format!("Restored standard PNG chunk names: {joined}."),
        });
    }

    // 3. Ensure IEND is empty and unique.
    let mut seen_iend = false;
    let mut fixed_iend_payload = false;
    let mut removed_dup_iend = false;
    out.chunks.retain_mut(|c| {
        if c.chunk_type == ChunkType::IEND {
            if seen_iend {
                removed_dup_iend = true;
                return false;
            }
            seen_iend = true;
            if !c.data.is_empty() {
                c.data.clear();
                c.crc_valid = false;
                fixed_iend_payload = true;
            }
        }
        true
    });
    if fixed_iend_payload || removed_dup_iend {
        actions.push(RepairActionLog {
            title_zh: "规范化 IEND 结束块".to_string(),
            title_en: "Normalized IEND chunk".to_string(),
            detail_zh: "已清理 IEND 多余负载/重复项，确保 IEND 唯一且为 0 字节。".to_string(),
            detail_en: "Cleaned extra IEND payload or duplicates so IEND is unique and 0 bytes."
                .to_string(),
        });
    }

    // 4. Reorder chunks into spec-valid canonical buckets if any ordering rule is violated.
    if chunk_order_has_violations(&out) {
        let first_idat_pos = out
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap_or(out.chunks.len());

        let old_ids: Vec<_> = out.chunks.iter().map(|c| c.id).collect();

        let mut b_ihdr = Vec::new();
        let mut b_pre_plte = Vec::new();
        let mut b_plte = Vec::new();
        let mut b_post_plte_pre_idat = Vec::new();
        let mut b_pre_idat_other = Vec::new();
        let mut b_idat = Vec::new();
        let mut b_post_idat = Vec::new();
        let mut b_iend = Vec::new();

        for (idx, chunk) in out.chunks.drain(..).enumerate() {
            match chunk.chunk_type {
                ChunkType::IHDR => b_ihdr.push(chunk),
                ChunkType::PLTE => b_plte.push(chunk),
                ChunkType::IDAT => b_idat.push(chunk),
                ChunkType::IEND => b_iend.push(chunk),
                ChunkType::FDAT => b_post_idat.push(chunk),
                ct if is_pre_plte_chunk(ct) => b_pre_plte.push(chunk),
                ct if is_post_plte_pre_idat_chunk(ct) => b_post_plte_pre_idat.push(chunk),
                _ => {
                    if idx < first_idat_pos {
                        b_pre_idat_other.push(chunk);
                    } else {
                        b_post_idat.push(chunk);
                    }
                }
            }
        }

        out.chunks.extend(b_ihdr);
        out.chunks.extend(b_pre_plte);
        out.chunks.extend(b_plte);
        out.chunks.extend(b_post_plte_pre_idat);
        out.chunks.extend(b_pre_idat_other);
        out.chunks.extend(b_idat);
        out.chunks.extend(b_post_idat);
        out.chunks.extend(b_iend);

        let new_ids: Vec<_> = out.chunks.iter().map(|c| c.id).collect();
        if old_ids != new_ids {
            actions.push(RepairActionLog {
                title_zh: "重排数据块顺序".to_string(),
                title_en: "Reordered chunks to PNG specification".to_string(),
                detail_zh: "已按 IHDR → 色彩/PLTE/透明块 → 连续 IDAT → 尾部块 → IEND 的规范顺序重排。".to_string(),
                detail_en: "Reordered chunks into spec-compliant order: IHDR -> Color/PLTE/tRNS -> contiguous IDAT -> trailing chunks -> IEND.".to_string(),
            });
        }
    }

    // 5. Append missing IEND.
    if out.first_chunk(ChunkType::IEND).is_none() {
        let iend = out.make_chunk(ChunkType::IEND, Vec::new());
        out.chunks.push(iend);
        actions.push(RepairActionLog {
            title_zh: "补全缺失的 IEND 结束块".to_string(),
            title_en: "Appended missing IEND chunk".to_string(),
            detail_zh: "文件末尾缺少标准 IEND 块，已自动补全 0 字节 IEND。".to_string(),
            detail_en: "Missing end-of-image IEND chunk; appended a valid 0-byte IEND chunk."
                .to_string(),
        });
    }

    (out, actions)
}

/// Repairs PNG signature, corrupted chunk name casing (`ihdr`/`idat`/`iend`/`plte`/etc.),
/// chunk ordering, missing `IEND`, and recalculates all bad CRC-32 checksums.
pub fn fix_structure_and_crcs(doc: &PngDocument) -> (PngDocument, Vec<RepairActionLog>) {
    let (mut out, mut actions) = fix_structure_without_crcs(doc);
    let fixed_crcs = out.recalc_all_crcs();
    if fixed_crcs > 0 {
        actions.push(RepairActionLog {
            title_zh: "重算 CRC-32 校验码".to_string(),
            title_en: "Recalculated chunk CRC-32 checksums".to_string(),
            detail_zh: format!("已重新计算并修复 {fixed_crcs} 个数据块的 CRC-32 校验码。"),
            detail_en: format!("Recalculated and repaired CRC-32 checksums for {fixed_crcs} chunk(s)."),
        });
    }
    (out, actions)
}

// ---------------------------------------------------------------------------
// Engine H — Embedded Trailing PNG Extractor
// ---------------------------------------------------------------------------

/// Scans `doc.trailing_data` for embedded `\x89PNG\r\n\x1a\n` images and extracts each valid PNG
/// slice (up through its `IEND` + 4-byte CRC, or up to the next signature / end of buffer).
pub fn extract_embedded_pngs(doc: &PngDocument) -> Vec<Vec<u8>> {
    let buf = &doc.trailing_data;
    if buf.len() < 20 {
        return Vec::new();
    }

    let mut extracted = Vec::new();
    let mut cursor = 0usize;

    while cursor + 8 <= buf.len() && extracted.len() < MAX_EMBEDDED_PNGS {
        let Some(rel) = buf[cursor..].windows(8).position(|w| w == PNG_SIGNATURE) else {
            break;
        };
        let start = cursor + rel;

        // Walk PNG chunk framing to locate this embedded image's `IEND` + 4-byte CRC.
        let mut pos = start + 8;
        let mut iend_end: Option<usize> = None;
        while pos + 12 <= buf.len() {
            let len = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]])
                as usize;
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

        let end = match iend_end {
            Some(e) => e,
            None => {
                // If truncated / missing IEND, end at the next PNG signature or end of buffer.
                buf[start + 8..]
                    .windows(8)
                    .position(|w| w == PNG_SIGNATURE)
                    .map(|p| start + 8 + p)
                    .unwrap_or(buf.len())
            }
        };

        let slice = &buf[start..end];
        if slice.len() >= 20 {
            if let Ok(parsed) = PngDocument::from_bytes(slice) {
                if !parsed.chunks.is_empty() {
                    extracted.push(slice.to_vec());
                }
            }
        }

        cursor = end.max(start + 8);
    }

    extracted
}

// ---------------------------------------------------------------------------
// Engine I — Multi-IDAT Chunk Permutation Unscrambler
// ---------------------------------------------------------------------------

/// Checks whether `bytes` begins with a valid 2-byte RFC 1950 zlib header
/// (DEFLATE method 8, window <= 32 KiB, FCHECK divisible by 31, no preset dictionary).
#[inline]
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

#[derive(Debug, PartialEq, Eq)]
enum ZlibPrefixStatus {
    Invalid,
    NeedsMore,
    StreamEnd { consumed_all: bool },
}

fn test_zlib_prefix(
    prefix: &[u8],
    finish: bool,
    collect_output: bool,
    scratch: &mut [u8],
    max_raw_bytes: usize,
) -> (ZlibPrefixStatus, Vec<u8>) {
    let mut decomp = flate2::Decompress::new(true);
    let mut in_pos = 0usize;
    let mut total_out = 0usize;
    let mut collected = Vec::new();

    loop {
        let flush = if finish && in_pos >= prefix.len() {
            flate2::FlushDecompress::Finish
        } else {
            flate2::FlushDecompress::None
        };
        let before_in = decomp.total_in();
        let before_out = decomp.total_out();
        let res = decomp.decompress(&prefix[in_pos..], scratch, flush);
        let consumed = (decomp.total_in() - before_in) as usize;
        let produced = (decomp.total_out() - before_out) as usize;
        in_pos += consumed;
        total_out += produced;

        if total_out > max_raw_bytes {
            return (ZlibPrefixStatus::Invalid, Vec::new());
        }
        if collect_output && produced > 0 {
            collected.extend_from_slice(&scratch[..produced]);
        }

        match res {
            Ok(flate2::Status::StreamEnd) => {
                return (
                    ZlibPrefixStatus::StreamEnd {
                        consumed_all: in_pos == prefix.len(),
                    },
                    collected,
                );
            }
            Ok(flate2::Status::Ok | flate2::Status::BufError) => {
                if consumed == 0 && produced == 0 {
                    if finish {
                        return (ZlibPrefixStatus::Invalid, Vec::new());
                    }
                    return (ZlibPrefixStatus::NeedsMore, collected);
                }
            }
            Err(_) => return (ZlibPrefixStatus::Invalid, Vec::new()),
        }
    }
}

fn inflated_matches_png_scanlines(raw: &[u8], ihdr: Option<IhdrInfo>) -> bool {
    if raw.is_empty() {
        return false;
    }
    if let Some(info) = ihdr {
        if let Some(expected) = expected_decompressed_size_for(&info) {
            if raw.len() == expected {
                if !info.is_interlaced() {
                    let stride =
                        scanline_bytes_for(info.color_type, info.bit_depth, info.width) + 1;
                    return all_valid_filter_rows(raw, stride, info.height as usize);
                }
                return true;
            }
        }
        // IHDR dimensions may also be tampered in a combo challenge: accept if raw stream
        // satisfies valid PNG scanline filter bytes (0..=4) for either declared stride or a factorization.
        if raw[0] <= 4 {
            let stride = scanline_bytes_for(info.color_type, info.bit_depth, info.width) + 1;
            if stride >= 2 && raw.len().is_multiple_of(stride) {
                let rows = raw.len() / stride;
                if rows > 0 && all_valid_filter_rows(raw, stride, rows) {
                    return true;
                }
            }
            let max_h = MAX_CANDIDATE_DIM.min(raw.len() as u32);
            for h in 1..=max_h {
                let h_u = h as usize;
                if !raw.len().is_multiple_of(h_u) {
                    continue;
                }
                let s = raw.len() / h_u;
                if s >= 2 && all_valid_filter_rows(raw, s, h_u) {
                    return true;
                }
            }
        }
        return false;
    }
    raw[0] <= 4
}

/// Engine I: Unscrambles `2..=8` out-of-order `IDAT` chunks when standard zlib decompression fails.
///
/// Prunes candidate leading chunks via the 2-byte RFC 1950 zlib header (`CMF`/`FLG`), then runs
/// bounded incremental streaming-inflate backtracking so bad prefixes fail in microseconds until
/// full zlib decompression reaches `StreamEnd` (valid Adler-32) with valid PNG scanline layout.
///
/// Returns `Ok(Some((reordered_doc, permutation)))` where `permutation[slot]` is the original
/// `IDAT` index placed into `slot`, or `Ok(None)` if `IDAT` order is already valid, chunk count
/// is outside `2..=8`, or no valid permutation exists.
pub fn unscramble_idat_chunks(
    doc: &PngDocument,
) -> Result<Option<(PngDocument, Vec<usize>)>, CoreError> {
    if doc.first_chunk(ChunkType::CGBI).is_some() {
        return Ok(None);
    }

    let idat_positions: Vec<usize> = doc
        .chunks
        .iter()
        .enumerate()
        .filter_map(|(idx, c)| eq_chunk_ascii_ci(c.chunk_type, *b"IDAT").then_some(idx))
        .collect();
    let n = idat_positions.len();
    if !(2..=8).contains(&n) {
        return Ok(None);
    }

    let slices: Vec<&[u8]> = idat_positions
        .iter()
        .map(|&idx| doc.chunks[idx].data.as_slice())
        .collect();
    let total_len: usize = slices.iter().map(|s| s.len()).sum();
    if total_len < 6 {
        return Ok(None);
    }

    let ihdr = find_ihdr_ci(doc).and_then(|(_, c)| IhdrInfo::from_bytes(&c.data).ok());
    let mut scratch = vec![0u8; 32 * 1024];

    // Fast path: if current IDAT order already decompresses cleanly with valid Adler-32, skip.
    let mut combined = Vec::with_capacity(total_len);
    for s in &slices {
        combined.extend_from_slice(s);
    }
    if has_valid_zlib_header(&combined) {
        let (status, _) =
            test_zlib_prefix(&combined, true, false, &mut scratch, MAX_REPAIR_RAW_BYTES);
        if matches!(status, ZlibPrefixStatus::StreamEnd { .. }) {
            return Ok(None);
        }
    }

    struct SearchCtx<'a> {
        slices: &'a [&'a [u8]],
        ihdr: Option<IhdrInfo>,
        scratch: &'a mut [u8],
        used: &'a mut [bool],
        perm: &'a mut Vec<usize>,
        prefix_buf: &'a mut Vec<u8>,
        nodes_visited: &'a mut usize,
        max_nodes: usize,
        found: &'a mut Option<Vec<usize>>,
    }

    fn dfs(ctx: &mut SearchCtx<'_>) {
        if ctx.found.is_some() || *ctx.nodes_visited >= ctx.max_nodes {
            return;
        }
        let n = ctx.slices.len();
        let depth = ctx.perm.len();
        let mut tried_payloads: Vec<&[u8]> = Vec::new();

        for cand in 0..n {
            if ctx.used[cand] {
                continue;
            }
            let chunk_data = ctx.slices[cand];
            if tried_payloads.contains(&chunk_data) {
                continue;
            }
            tried_payloads.push(chunk_data);

            let prev_len = ctx.prefix_buf.len();
            ctx.prefix_buf.extend_from_slice(chunk_data);

            // Prune leading chunk(s) by 2-byte RFC 1950 zlib header as soon as bytes arrive.
            if ctx.prefix_buf.len() >= 2 && !has_valid_zlib_header(ctx.prefix_buf) {
                ctx.prefix_buf.truncate(prev_len);
                continue;
            }
            if ctx.prefix_buf.len() == 1 {
                let cmf = ctx.prefix_buf[0];
                if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
                    ctx.prefix_buf.truncate(prev_len);
                    continue;
                }
            }

            *ctx.nodes_visited += 1;
            if *ctx.nodes_visited > ctx.max_nodes {
                ctx.prefix_buf.truncate(prev_len);
                return;
            }

            ctx.used[cand] = true;
            ctx.perm.push(cand);

            let is_final = depth + 1 == n;
            if is_final {
                if !ctx.perm.iter().enumerate().all(|(i, &p)| i == p) {
                    let (status, raw) = test_zlib_prefix(
                        ctx.prefix_buf,
                        true,
                        true,
                        ctx.scratch,
                        MAX_REPAIR_RAW_BYTES,
                    );
                    if matches!(
                        status,
                        ZlibPrefixStatus::StreamEnd {
                            consumed_all: true
                        }
                    ) && inflated_matches_png_scanlines(&raw, ctx.ihdr)
                    {
                        *ctx.found = Some(ctx.perm.clone());
                    }
                }
            } else if ctx.prefix_buf.len() < 2 {
                dfs(ctx);
            } else {
                let (status, _) = test_zlib_prefix(
                    ctx.prefix_buf,
                    false,
                    false,
                    ctx.scratch,
                    MAX_REPAIR_RAW_BYTES,
                );
                match status {
                    ZlibPrefixStatus::NeedsMore => dfs(ctx),
                    ZlibPrefixStatus::StreamEnd { consumed_all: true } => {
                        let remaining_empty =
                            (0..n).all(|i| ctx.used[i] || ctx.slices[i].is_empty());
                        if remaining_empty {
                            dfs(ctx);
                        }
                    }
                    ZlibPrefixStatus::Invalid | ZlibPrefixStatus::StreamEnd { .. } => {}
                }
            }

            ctx.perm.pop();
            ctx.used[cand] = false;
            ctx.prefix_buf.truncate(prev_len);

            if ctx.found.is_some() {
                return;
            }
        }
    }

    let mut used = vec![false; n];
    let mut perm = Vec::with_capacity(n);
    let mut prefix_buf = Vec::with_capacity(total_len);
    let mut nodes_visited = 0usize;
    let max_nodes = if total_len > 16 * 1024 * 1024 {
        512
    } else {
        4096
    };
    let mut found_perm: Option<Vec<usize>> = None;

    let mut ctx = SearchCtx {
        slices: &slices,
        ihdr,
        scratch: &mut scratch,
        used: &mut used,
        perm: &mut perm,
        prefix_buf: &mut prefix_buf,
        nodes_visited: &mut nodes_visited,
        max_nodes,
        found: &mut found_perm,
    };
    dfs(&mut ctx);

    let Some(best_perm) = found_perm else {
        return Ok(None);
    };

    let orig_idats: Vec<PngChunk> = idat_positions
        .iter()
        .map(|&idx| doc.chunks[idx].clone())
        .collect();
    let mut out = doc.clone();
    for (slot, &src_idx) in best_perm.iter().enumerate() {
        let mut chunk = orig_idats[src_idx].clone();
        let expected_crc = compute_crc(&chunk.chunk_type.0, &chunk.data);
        if chunk.crc != expected_crc || !chunk.crc_valid {
            chunk.crc = expected_crc;
            chunk.crc_valid = true;
        }
        out.chunks[idat_positions[slot]] = chunk;
    }

    Ok(Some((out, best_perm)))
}

// ---------------------------------------------------------------------------
// Diagnosis Engine
// ---------------------------------------------------------------------------

/// Runs a fast, comprehensive forensic health check on a `PngDocument` (and optional raw source
/// file bytes), detecting all major PNG corruption classes and computing the top dimension recovery
/// candidate with a 160px preview thumbnail whenever dimensions mismatch or `IHDR` CRC is broken.
pub fn diagnose_png_repair(raw_bytes: Option<&[u8]>, doc: &PngDocument) -> RepairDiagnosis {
    let mut issues = Vec::new();
    let mut has_line_ending_issue = false;
    let mut has_corrupted_length_issue = false;

    // 1. Raw-byte level checks (FTP line-ending corruption, leading junk, mangled chunk lengths).
    if let Some(raw) = raw_bytes {
        if let Some(le_kind) = detect_line_ending_corruption(raw) {
            has_line_ending_issue = true;
            let (desc_zh, desc_en) = match le_kind {
                LineEndingKind::CrlfToLf => (
                    "PNG 签名缺失 0x0D 回车字节（典型的 FTP/文本模式 CRLF→LF 损坏）。",
                    "PNG signature is missing 0x0D (classic FTP/text-mode CRLF->LF corruption).",
                ),
                LineEndingKind::LfToCrlfDoubled => (
                    "PNG 签名出现双 0x0D（文本模式将所有 LF 替换为 CRLF 导致全流偏移）。",
                    "PNG signature has doubled 0x0D (text-mode LF->CRLF expansion across file).",
                ),
                LineEndingKind::BareLfToCrlf => (
                    "PNG 签名末尾 LF 被扩展为 CRLF（文本模式换行转换损坏）。",
                    "PNG signature trailing LF was expanded to CRLF (text-mode line-ending corruption).",
                ),
            };
            issues.push(RepairIssue {
                kind: RepairIssueKind::LineEndingCorruption,
                severity: ValidationSeverity::Error,
                title_zh: "检测到文本模式换行符损坏".to_string(),
                title_en: "Line-Ending Transfer Corruption".to_string(),
                detail_zh: desc_zh.to_string(),
                detail_en: desc_en.to_string(),
                auto_fixable: true,
            });
        } else if find_leading_junk_len(raw).is_some() {
            issues.push(RepairIssue {
                kind: RepairIssueKind::BrokenSignature,
                severity: ValidationSeverity::Error,
                title_zh: "PNG 签名之前存在前导垃圾字节".to_string(),
                title_en: "Leading Garbage Before PNG Signature".to_string(),
                detail_zh: "文件并非以标准 \\x89PNG 开头，但在后方检测到有效 PNG 头部，可剥离前导字节恢复。".to_string(),
                detail_en: "File does not start with \\x89PNG, but a PNG header appears later and leading junk can be stripped.".to_string(),
                auto_fixable: true,
            });
        }

        // Detect corrupted chunk length causing parser derailment (excluding genuine raw-EOF truncated IDAT).
        let has_eof_truncated_idat = truncated_trailing_idat_slice(doc).is_some();
        let iend_missing = doc
            .chunks
            .iter()
            .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IEND"));
        let has_non_ascii_chunk = doc
            .chunks
            .iter()
            .any(|c| !c.chunk_type.is_valid_ascii_name());
        if !has_line_ending_issue
            && !has_eof_truncated_idat
            && ((iend_missing && contains_known_chunk_tag(&doc.trailing_data))
                || (has_non_ascii_chunk && contains_known_chunk_tag(raw)))
        {
            has_corrupted_length_issue = true;
            issues.push(RepairIssue {
                kind: RepairIssueKind::CorruptedChunkLength,
                severity: ValidationSeverity::Error,
                title_zh: "数据块长度字段损坏或越界".to_string(),
                title_en: "Corrupted Chunk Length Framing".to_string(),
                detail_zh: "标准解析在半途失步，但原始字节流中仍存在可重同步的 PNG 数据块标签。".to_string(),
                detail_en: "Standard chunk parsing derailed mid-stream, but valid PNG chunk tags remain recoverable via byte-stream resync.".to_string(),
                auto_fixable: true,
            });
        }
    }

    // 2. Signature check.
    if !doc.signature_valid
        && !issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::BrokenSignature)
    {
        issues.push(RepairIssue {
            kind: RepairIssueKind::BrokenSignature,
            severity: ValidationSeverity::Error,
            title_zh: "PNG 文件头签名损坏".to_string(),
            title_en: "Broken PNG File Signature".to_string(),
            detail_zh: "8 字节文件头不符合标准 PNG 签名 89 50 4E 47 0D 0A 1A 0A。".to_string(),
            detail_en: "8-byte file header does not match standard PNG signature 89 50 4E 47 0D 0A 1A 0A.".to_string(),
            auto_fixable: true,
        });
    }

    // 3. Apple CgBI check.
    let has_cgbi = doc.first_chunk(ChunkType::CGBI).is_some();
    if has_cgbi {
        issues.push(RepairIssue {
            kind: RepairIssueKind::AppleCgbi,
            severity: ValidationSeverity::Error,
            title_zh: "Apple iOS 私有 CgBI 压缩格式".to_string(),
            title_en: "Apple iOS Crushed PNG (CgBI)".to_string(),
            detail_zh: "检测到 Xcode 预处理块 CgBI（裸 Deflate + BGRA 预乘 Alpha），需反压转换为标准 PNG。".to_string(),
            detail_en: "Apple CgBI chunk detected (raw Deflate + premultiplied BGRA); must be uncrushed for standard viewers.".to_string(),
            auto_fixable: true,
        });
    }

    // 4. Corrupted chunk names (case mismatch or non-ASCII).
    let mut bad_names = Vec::new();
    for c in &doc.chunks {
        if let Some(canon) = canonical_chunk_name(c.chunk_type) {
            if c.chunk_type != canon {
                bad_names.push(format!(
                    "{}→{}",
                    c.chunk_type.display_string(),
                    canon.display_string()
                ));
            }
        } else if !c.chunk_type.is_valid_ascii_name() {
            bad_names.push(c.chunk_type.display_string());
        }
    }
    if !bad_names.is_empty() {
        let joined = bad_names.join(", ");
        issues.push(RepairIssue {
            kind: RepairIssueKind::CorruptedChunkNames,
            severity: ValidationSeverity::Error,
            title_zh: "数据块类型名异常".to_string(),
            title_en: "Corrupted Chunk Names".to_string(),
            detail_zh: format!("检测到大小写错误或非法数据块名：{joined}。"),
            detail_en: format!("Detected invalid or wrong-case chunk type names: {joined}."),
            auto_fixable: true,
        });
    }

    // 5. CRC checks, zeroed IHDR CRC check & chunk side-channel stego preservation guard.
    let mut bad_crc_count = 0usize;
    let mut non_idat_bad_crc_count = 0usize;
    let mut bad_crc_names = Vec::new();
    for c in &doc.chunks {
        let expected = compute_crc(&c.chunk_type.0, &c.data);
        if !c.crc_valid || c.crc != expected {
            bad_crc_count += 1;
            if !eq_chunk_ascii_ci(c.chunk_type, *b"IDAT") {
                non_idat_bad_crc_count += 1;
            }
            if bad_crc_names.len() < 5 {
                bad_crc_names.push(c.chunk_type.display_string());
            }
        }
    }

    let crc_stego_findings: Vec<_> = crate::carving::scan_chunk_metadata_stego(doc)
        .into_iter()
        .filter(|f| {
            matches!(
                f.kind,
                crate::carving::ChunkStegoKind::IdatCrcBytesAscii
                    | crate::carving::ChunkStegoKind::IdatCrcValidityBits
            )
        })
        .collect();
    let has_idat_crc_stego = !crc_stego_findings.is_empty();
    if has_idat_crc_stego {
        let summary_zh = crc_stego_findings
            .iter()
            .map(|f| {
                let preview: String = f.decoded_text.chars().take(64).collect();
                format!("{}：{}", f.kind.label_zh(), preview)
            })
            .collect::<Vec<_>>()
            .join("；");
        let summary_en = crc_stego_findings
            .iter()
            .map(|f| {
                let preview: String = f.decoded_text.chars().take(64).collect();
                format!("{}: {}", f.kind.label_en(), preview)
            })
            .collect::<Vec<_>>()
            .join("; ");
        issues.insert(
            0,
            RepairIssue {
                kind: RepairIssueKind::ChunkSideChannelStego,
                severity: ValidationSeverity::Warning,
                title_zh: "检测到异常 IDAT 校验码中隐藏了侧信道数据".to_string(),
                title_en: "Hidden Side-Channel Data in Invalid IDAT CRCs".to_string(),
                detail_zh: format!(
                    "检测到异常 IDAT 校验码中隐藏了可读数据（{summary_zh}），一键修复将自动保留这些校验码以防丢失隐藏信息。"
                ),
                detail_en: format!(
                    "Detected readable hidden data inside invalid IDAT CRCs ({summary_en}); one-click repair will automatically preserve these IDAT CRCs to prevent data loss."
                ),
                auto_fixable: false,
            },
        );
    }

    let ihdr_entry = find_ihdr_ci(doc);
    let mut ihdr_crc_zeroed = false;
    let mut ihdr_crc_bad = false;
    if let Some((_, ihdr_chunk)) = ihdr_entry {
        let expected = compute_crc(&ChunkType::IHDR.0, &ihdr_chunk.data);
        if ihdr_chunk.crc != expected || !ihdr_chunk.crc_valid {
            ihdr_crc_bad = true;
            if ihdr_chunk.crc == 0 {
                ihdr_crc_zeroed = true;
                issues.push(RepairIssue {
                    kind: RepairIssueKind::ZeroedIhdrCrc,
                    severity: ValidationSeverity::Error,
                    title_zh: "IHDR 校验码被归零 (0x00000000)".to_string(),
                    title_en: "Zeroed IHDR CRC-32 (0x00000000)".to_string(),
                    detail_zh: "IHDR 的 CRC-32 已被清零，传统 CRC 爆破无法反推宽高，将自动启用 IDAT 像素流分解引擎。".to_string(),
                    detail_en: "IHDR CRC-32 is zeroed out (0x00000000), defeating CRC brute-force; using IDAT stream factor solver instead.".to_string(),
                    auto_fixable: true,
                });
            }
        }
    }

    if bad_crc_count > usize::from(ihdr_crc_zeroed) {
        let list = bad_crc_names.join(", ");
        let can_auto_fix_crc =
            !has_idat_crc_stego || non_idat_bad_crc_count > usize::from(ihdr_crc_zeroed);
        issues.push(RepairIssue {
            kind: RepairIssueKind::BadChunkCrcs,
            severity: ValidationSeverity::Error,
            title_zh: format!("发现 {bad_crc_count} 个数据块 CRC-32 校验失败"),
            title_en: format!("{bad_crc_count} Chunk(s) Failed CRC-32"),
            detail_zh: if has_idat_crc_stego {
                format!(
                    "校验异常块：{list}。其中 IDAT 校验码含隐藏侧信道数据，将被修复保护机制保留。"
                )
            } else {
                format!("校验异常块：{list}。可重新计算或先用于反推原始宽高。")
            },
            detail_en: if has_idat_crc_stego {
                format!(
                    "Affected chunk(s): {list}. IDAT CRCs carry hidden side-channel data and will be preserved by auto-repair."
                )
            } else {
                format!("Affected chunk(s): {list}. Can be recalculated after recovery.")
            },
            auto_fixable: can_auto_fix_crc,
        });
    }

    // 6. Chunk ordering & missing IEND checks.
    if chunk_order_has_violations(doc) {
        issues.push(RepairIssue {
            kind: RepairIssueKind::InvalidChunkOrder,
            severity: ValidationSeverity::Error,
            title_zh: "数据块排列顺序违反规范".to_string(),
            title_en: "Invalid Chunk Ordering".to_string(),
            detail_zh: "检测到关键块或辅助块顺序错位（如 IHDR 不在首位、PLTE 位于 IDAT 之后或 IDAT 不连续）。".to_string(),
            detail_en: "One or more chunks violate PNG ordering constraints (IHDR/PLTE/IDAT/IEND sequence).".to_string(),
            auto_fixable: true,
        });
    }

    let has_any_iend = doc
        .chunks
        .iter()
        .any(|c| eq_chunk_ascii_ci(c.chunk_type, *b"IEND"));
    if !has_any_iend && !has_corrupted_length_issue && !has_line_ending_issue {
        issues.push(RepairIssue {
            kind: RepairIssueKind::MissingIend,
            severity: ValidationSeverity::Error,
            title_zh: "缺少文件结束块 IEND".to_string(),
            title_en: "Missing IEND Chunk".to_string(),
            detail_zh: "PNG 数据流未以标准 IEND 块正常收尾，可自动补全。".to_string(),
            detail_en: "PNG stream does not end with an IEND chunk; a valid IEND can be appended."
                .to_string(),
            auto_fixable: true,
        });
    }

    // 7. Embedded trailing PNG scan.
    let embedded_png_count = extract_embedded_pngs(doc).len();
    if embedded_png_count > 0 {
        issues.push(RepairIssue {
            kind: RepairIssueKind::EmbeddedTrailingPng,
            severity: ValidationSeverity::Warning,
            title_zh: format!("IEND 尾部隐藏 {embedded_png_count} 张嵌套 PNG"),
            title_en: format!("{embedded_png_count} Embedded Trailing PNG(s) Found"),
            detail_zh: format!(
                "在 IEND 之后的隐藏尾部数据中检测到 {embedded_png_count} 张完整 PNG 图像，可一键提取到新标签页。"
            ),
            detail_en: format!(
                "Detected {embedded_png_count} embedded PNG image(s) hidden after IEND; extractable into new tabs."
            ),
            auto_fixable: false,
        });
    }

    // 8. IDAT decompression, truncation, and dimension mismatch analysis (single inflate pass!).
    let parsed_ihdr = ihdr_entry.and_then(|(_, c)| IhdrInfo::from_bytes(&c.data).ok());
    let declared_dims = parsed_ihdr.map(|i| (i.width, i.height));
    let expected_idat_bytes = parsed_ihdr.and_then(|i| expected_decompressed_size_for(&i));

    let mut actual_idat_bytes = None;
    let mut idat_truncated = false;
    let mut top_dimension_candidate = None;

    if !has_cgbi && !has_line_ending_issue && !has_corrupted_length_issue {
        let mut unscrambled_doc_owned: Option<PngDocument> = None;
        let initial_stream = decompress_idat_for_repair(doc);
        let should_probe_unscramble = match &initial_stream {
            Err(_) => true,
            Ok(s) => s.truncated,
        };
        if should_probe_unscramble {
            if let Ok(Some((unscrambled_doc, perm))) = unscramble_idat_chunks(doc) {
                let order_str = perm
                    .iter()
                    .map(|i| format!("#{i}"))
                    .collect::<Vec<_>>()
                    .join(" → ");
                issues.push(RepairIssue {
                    kind: RepairIssueKind::ScrambledIdatOrder,
                    severity: ValidationSeverity::Error,
                    title_zh: format!("多段 IDAT 数据块顺序错乱（共 {} 段）", perm.len()),
                    title_en: format!("Scrambled Multi-IDAT Chunk Order ({} chunks)", perm.len()),
                    detail_zh: format!(
                        "检测到 {} 个 IDAT 块排列顺序错误导致 zlib 解压失败，已推导出正确顺序：{order_str}，可一键重排恢复。",
                        perm.len()
                    ),
                    detail_en: format!(
                        "Detected {} out-of-order IDAT chunks breaking zlib decompression; recovered valid sequence: {order_str}.",
                        perm.len()
                    ),
                    auto_fixable: true,
                });
                unscrambled_doc_owned = Some(unscrambled_doc);
            }
        }

        let analysis_doc = unscrambled_doc_owned.as_ref().unwrap_or(doc);
        let stream_res = if unscrambled_doc_owned.is_some() {
            decompress_idat_for_repair(analysis_doc)
        } else {
            initial_stream
        };

        match stream_res {
            Ok(stream) => {
                let actual_len = stream.raw_bytes.len();
                actual_idat_bytes = Some(actual_len);
                idat_truncated = stream.truncated;

                let dims_mismatch = expected_idat_bytes != Some(actual_len);

                if idat_truncated {
                    issues.push(RepairIssue {
                        kind: RepairIssueKind::TruncatedIdatStream,
                        severity: ValidationSeverity::Error,
                        title_zh: "IDAT 像素数据流被截断".to_string(),
                        title_en: "Truncated IDAT Pixel Stream".to_string(),
                        detail_zh: format!(
                            "已抢救解压 {actual_len} 字节像素流（期望 {} 字节），可选择透明填充或裁剪至有效行恢复图像。",
                            expected_idat_bytes.unwrap_or(0)
                        ),
                        detail_en: format!(
                            "Inflated {actual_len} bytes before premature EOF (expected {} bytes); salvageable via transparent padding or row cropping.",
                            expected_idat_bytes.unwrap_or(0)
                        ),
                        auto_fixable: true,
                    });
                }

                if (ihdr_crc_bad || dims_mismatch) && !idat_truncated {
                    // Try Engine A first (O(1) CRC inversion when IHDR CRC is non-zero & invalid).
                    let mut top_cand = if ihdr_crc_bad && !ihdr_crc_zeroed {
                        recover_dimensions_by_crc(analysis_doc).map(|mut c| {
                            if let Ok(thumb) = render_dimension_alignment_preview(
                                &stream,
                                analysis_doc,
                                c.width,
                                c.height,
                                DEFAULT_THUMB_DIM,
                            ) {
                                c.preview_thumb = Some(thumb);
                            }
                            c
                        })
                    } else {
                        None
                    };

                    // Otherwise run Engine B directly on our already-decompressed `stream` (1 thumb only -> fast!).
                    if top_cand.is_none() {
                        let solved =
                            solve_dimensions_from_stream(analysis_doc, &stream, false, true, 1);
                        top_cand = solved.into_iter().next();
                    }

                    if let Some(cand) = top_cand {
                        let differs = parsed_ihdr.is_none_or(|ih| {
                            cand.width != ih.width
                                || cand.height != ih.height
                                || cand.color_type != ih.color_type
                                || cand.bit_depth != ih.bit_depth
                        });
                        if differs {
                            let (dw, dh) = declared_dims.unwrap_or((0, 0));
                            issues.push(RepairIssue {
                                kind: RepairIssueKind::TamperedDimensions,
                                severity: ValidationSeverity::Error,
                                title_zh: format!(
                                    "声明尺寸 {dw}×{dh} 与实际像素流不符（实为 {}×{}）",
                                    cand.width, cand.height
                                ),
                                title_en: format!(
                                    "Tampered Dimensions: Declared {dw}x{dh}, Actual {}x{}",
                                    cand.width, cand.height
                                ),
                                detail_zh: format!(
                                    "IHDR 声明 {dw}×{dh}（期望 {} 字节），但 IDAT 解压得到 {actual_len} 字节；{} 推导真实分辨率为 {}×{}（有效滤波行 {}/{}，置信度 {:.0}%）。",
                                    expected_idat_bytes.unwrap_or(0),
                                    cand.source.label_zh(),
                                    cand.width,
                                    cand.height,
                                    cand.valid_filter_rows,
                                    cand.total_rows,
                                    cand.confidence
                                ),
                                detail_en: format!(
                                    "IHDR declares {dw}x{dh} (expected {} bytes), but IDAT inflates to {actual_len} bytes; {} inferred {}x{} ({}/{} valid filter rows, {:.0}% confidence).",
                                    expected_idat_bytes.unwrap_or(0),
                                    cand.source.label_en(),
                                    cand.width,
                                    cand.height,
                                    cand.valid_filter_rows,
                                    cand.total_rows,
                                    cand.confidence
                                ),
                                auto_fixable: true,
                            });
                            top_dimension_candidate = Some(cand);
                        }
                    } else if dims_mismatch
                        && expected_idat_bytes.is_some_and(|exp| actual_len < exp)
                    {
                        issues.push(RepairIssue {
                            kind: RepairIssueKind::TruncatedIdatStream,
                            severity: ValidationSeverity::Error,
                            title_zh: "像素数据不完整（短于声明尺寸）".to_string(),
                            title_en: "Incomplete IDAT Scanline Data".to_string(),
                            detail_zh: format!(
                                "IDAT 解压字节数 ({actual_len}) 小于声明尺寸所需 ({})，可抢救已解码扫描行。",
                                expected_idat_bytes.unwrap_or(0)
                            ),
                            detail_en: format!(
                                "Decompressed IDAT length ({actual_len}) is shorter than expected ({}); recoverable rows can be salvaged.",
                                expected_idat_bytes.unwrap_or(0)
                            ),
                            auto_fixable: true,
                        });
                    }
                } else if idat_truncated && ihdr_crc_bad && !ihdr_crc_zeroed {
                    // Even on a truncated file, non-zero IHDR CRC can still recover exact dimensions!
                    if let Some(mut cand) = recover_dimensions_by_crc(doc) {
                        if let Ok(thumb) = render_dimension_alignment_preview(
                            &stream,
                            doc,
                            cand.width,
                            cand.height,
                            DEFAULT_THUMB_DIM,
                        ) {
                            cand.preview_thumb = Some(thumb);
                        }
                        if parsed_ihdr.is_none_or(|ih| cand.width != ih.width || cand.height != ih.height) {
                            let (dw, dh) = declared_dims.unwrap_or((0, 0));
                            issues.push(RepairIssue {
                                kind: RepairIssueKind::TamperedDimensions,
                                severity: ValidationSeverity::Error,
                                title_zh: format!(
                                    "声明尺寸 {dw}×{dh} 与 IHDR CRC 不符（反推 {}×{}）",
                                    cand.width, cand.height
                                ),
                                title_en: format!(
                                    "Tampered Dimensions: Declared {dw}x{dh}, CRC Matches {}x{}",
                                    cand.width, cand.height
                                ),
                                detail_zh: format!(
                                    "通过 IHDR CRC-32 反推真实尺寸为 {}×{}。",
                                    cand.width, cand.height
                                ),
                                detail_en: format!(
                                    "IHDR CRC-32 recovery identified true dimensions {}x{}.",
                                    cand.width, cand.height
                                ),
                                auto_fixable: true,
                            });
                            top_dimension_candidate = Some(cand);
                        }
                    }
                }
            }
            Err(err) => {
                issues.push(RepairIssue {
                    kind: RepairIssueKind::DecodeFailed,
                    severity: ValidationSeverity::Error,
                    title_zh: "IDAT 像素流解压失败".to_string(),
                    title_en: "IDAT Decompression Failed".to_string(),
                    detail_zh: format!("无法解压 IDAT 像素数据：{err}"),
                    detail_en: format!("Unable to inflate IDAT pixel data: {err}"),
                    auto_fixable: false,
                });
            }
        }
    }

    let is_damaged = issues
        .iter()
        .any(|i| i.severity == ValidationSeverity::Error);

    RepairDiagnosis {
        is_damaged,
        issues,
        declared_dims,
        expected_idat_bytes,
        actual_idat_bytes,
        idat_truncated,
        has_cgbi,
        embedded_png_count,
        bad_crc_count,
        top_dimension_candidate,
    }
}

// ---------------------------------------------------------------------------
// Master One-Click Auto-Repair Pipeline
// ---------------------------------------------------------------------------

/// Runs the full one-click PNG repair pipeline:
/// Raw Resync & Line-Ending Repair -> Apple `CgBI` Uncrush -> Structure/Name/Order/IEND ->
/// Dimension Recovery (Engine A CRC + Engine B IDAT Solver) -> Truncated Stream Salvage ->
/// Recalculate Remaining CRCs -> Final Spec Validation.
pub fn auto_repair_png(
    raw_bytes: Option<&[u8]>,
    doc: &PngDocument,
) -> Result<AutoRepairResult, CoreError> {
    let mut current = doc.clone();
    let mut actions = Vec::new();
    let mut dimension_candidates: Vec<DimensionCandidate> = Vec::new();

    // Step 1: Raw Byte Stream Resync & Line-Ending Repair (Engine E).
    if let Some(raw) = raw_bytes {
        let has_eof_truncated_idat = truncated_trailing_idat_slice(&current).is_some();
        let needs_raw_fix = detect_line_ending_corruption(raw).is_some()
            || find_leading_junk_len(raw).is_some()
            || current
                .chunks
                .iter()
                .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IHDR"))
            || (!has_eof_truncated_idat
                && current
                    .chunks
                    .iter()
                    .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IDAT")))
            || current
                .chunks
                .iter()
                .any(|c| !c.chunk_type.is_valid_ascii_name())
            || (!has_eof_truncated_idat
                && current
                    .chunks
                    .iter()
                    .all(|c| !eq_chunk_ascii_ci(c.chunk_type, *b"IEND"))
                && contains_known_chunk_tag(&current.trailing_data));

        if needs_raw_fix {
            if let Ok((resynced, mut raw_actions)) = repair_raw_file_bytes(raw) {
                if !raw_actions.is_empty() {
                    current = resynced;
                    actions.append(&mut raw_actions);
                }
            }
        }
    }

    // If a genuine raw-EOF truncated IDAT sits in `trailing_data`, promote its partial payload
    // into `current.chunks` before Step 3 appends a synthetic `IEND` so Steps 4 & 5 salvage it cleanly.
    let mut promoted_truncated_idat = false;
    if let Some((tag, partial)) = truncated_trailing_idat_tag_and_payload(&current)
        .map(|(t, p)| (t, p.to_vec()))
    {
        let id = current.alloc_chunk_id();
        current.chunks.push(PngChunk {
            id,
            chunk_type: ChunkType(tag),
            data: partial,
            crc: 0,
            crc_valid: false,
            original_offset: 0,
        });
        current.trailing_data.clear();
        promoted_truncated_idat = true;
    }

    // Step 2: Apple iOS CgBI Uncrush (Engine F).
    if current.first_chunk(ChunkType::CGBI).is_some() {
        current = uncrush_cgbi_png(&current)?;
        actions.push(RepairActionLog {
            title_zh: "解除 Apple iOS CgBI 私有压缩".to_string(),
            title_en: "Uncrushed Apple iOS CgBI PNG".to_string(),
            detail_zh: "已移除 CgBI 块，将裸 Deflate 像素流转换回标准 zlib、RGBA 通道顺序与非预乘 Alpha。".to_string(),
            detail_en: "Stripped CgBI, inflated raw Deflate, swapped BGRA->RGBA, un-premultiplied alpha, and re-encoded standard zlib IDAT.".to_string(),
        });
    }

    // Step 3: Structure, Signature, Chunk Name Casing, Ordering & Missing IEND
    // (intentionally BEFORE recalculating IHDR CRC so Engine A can still inspect original CRC!).
    let (structured, mut struct_actions) = fix_structure_without_crcs(&current);
    current = structured;
    actions.append(&mut struct_actions);

    // Step 3.5: Multi-IDAT Chunk Permutation Unscrambling (Engine I).
    if let Ok(Some((unscrambled, perm))) = unscramble_idat_chunks(&current) {
        let order_str = perm
            .iter()
            .map(|i| format!("#{i}"))
            .collect::<Vec<_>>()
            .join(" → ");
        current = unscrambled;
        actions.push(RepairActionLog {
            title_zh: format!("重排乱序 IDAT 数据块（{} 段）", perm.len()),
            title_en: format!("Unscrambled {} out-of-order IDAT chunks", perm.len()),
            detail_zh: format!(
                "检测到多段 IDAT 顺序错乱导致 zlib 流解压失败，已通过流式解压回溯恢复正确顺序：{order_str}。"
            ),
            detail_en: format!(
                "Detected scrambled multi-IDAT order breaking zlib decompression; recovered valid chunk sequence: {order_str}."
            ),
        });
    }

    // Step 4: Dimension Recovery (Engine A CRC Brute-Force + Engine B IDAT Factor Solver).
    let ihdr_info = current.parse_ihdr();
    let ihdr_crc_bad = current.first_chunk(ChunkType::IHDR).is_some_and(|c| {
        !c.crc_valid || c.crc != compute_crc(&ChunkType::IHDR.0, &c.data)
    });

    if ihdr_crc_bad {
        if let Some(crc_cand) = recover_dimensions_by_crc(&current) {
            dimension_candidates.push(crc_cand);
        }
    }

    if let Ok(stream) = decompress_idat_for_repair(&current) {
        let expected_before = ihdr_info.and_then(|i| expected_decompressed_size_for(&i));
        let size_mismatch = expected_before != Some(stream.raw_bytes.len());

        // Populate thumbnail for CRC candidate if we found one.
        if let Some(first) = dimension_candidates.first_mut() {
            if first.preview_thumb.is_none() {
                if let Ok(thumb) = render_dimension_alignment_preview(
                    &stream,
                    &current,
                    first.width,
                    first.height,
                    DEFAULT_THUMB_DIM,
                ) {
                    first.preview_thumb = Some(thumb);
                }
            }
        }

        if (size_mismatch || ihdr_crc_bad) && !stream.truncated {
            let solved = solve_dimensions_from_stream(&current, &stream, false, true, 6);
            for cand in solved {
                let dup = dimension_candidates.iter().any(|existing| {
                    existing.width == cand.width
                        && existing.height == cand.height
                        && existing.color_type == cand.color_type
                        && existing.bit_depth == cand.bit_depth
                });
                if !dup {
                    dimension_candidates.push(cand);
                }
            }
            dimension_candidates.sort_by(|a, b| {
                b.confidence
                    .total_cmp(&a.confidence)
                    .then_with(|| b.coherence_score.total_cmp(&a.coherence_score))
            });
        }

        if let Some(best) = dimension_candidates.first().cloned() {
            let differs = ihdr_info.is_none_or(|ih| {
                best.width != ih.width
                    || best.height != ih.height
                    || best.color_type != ih.color_type
                    || best.bit_depth != ih.bit_depth
            });
            let trusted =
                best.source == CandidateSource::CrcBruteForce || best.confidence >= 50.0;
            if differs && trusted {
                let (old_w, old_h) = ihdr_info.map(|i| (i.width, i.height)).unwrap_or((0, 0));
                current = apply_dimension_candidate(&current, &best)?;
                actions.push(RepairActionLog {
                    title_zh: format!("恢复真实分辨率 {}×{}", best.width, best.height),
                    title_en: format!("Recovered true dimensions {}x{}", best.width, best.height),
                    detail_zh: format!(
                        "通过{}将 IHDR 分辨率从 {old_w}×{old_h} 修复为 {}×{}（置信度 {:.0}%）并重算 IHDR CRC。",
                        best.source.label_zh(),
                        best.width,
                        best.height,
                        best.confidence
                    ),
                    detail_en: format!(
                        "Updated IHDR dimensions from {old_w}x{old_h} to {}x{} via {} ({:.0}% confidence) and refreshed IHDR CRC.",
                        best.width,
                        best.height,
                        best.source.label_en(),
                        best.confidence
                    ),
                });
            }
        }

        // Step 5: Truncated IDAT Stream Salvage (Engine D).
        let expected_after = current
            .parse_ihdr()
            .and_then(|i| expected_decompressed_size_for(&i));
        let still_truncated = stream.truncated
            || promoted_truncated_idat
            || expected_after.is_some_and(|exp| stream.raw_bytes.len() < exp);
        if still_truncated {
            if let Ok((salvaged, report)) =
                salvage_truncated_png(&current, SalvageMode::PadTransparent)
            {
                current = salvaged;
                actions.push(RepairActionLog {
                    title_zh: format!(
                        "抢救截断像素流（恢复 {}/{} 行）",
                        report.recovered_rows, report.declared_rows
                    ),
                    title_en: format!(
                        "Salvaged truncated IDAT ({}/{} rows)",
                        report.recovered_rows, report.declared_rows
                    ),
                    detail_zh: format!(
                        "已解压抢救 {} 字节（{}/{} 行），缺失底部区域已透明填充并重新压缩为标准 IDAT。",
                        report.bytes_recovered, report.recovered_rows, report.declared_rows
                    ),
                    detail_en: format!(
                        "Recovered {} bytes ({}/{} scanlines), padded missing rows transparently, and re-encoded valid IDAT.",
                        report.bytes_recovered, report.recovered_rows, report.declared_rows
                    ),
                });
            }
        }
    }

    // Step 6: Recalculate any remaining bad CRCs (with P0-2 Preservation Guard for IDAT CRC stego).
    let crc_stego_hits: Vec<_> = crate::carving::scan_chunk_metadata_stego(&current)
        .into_iter()
        .filter(|f| {
            matches!(
                f.kind,
                crate::carving::ChunkStegoKind::IdatCrcBytesAscii
                    | crate::carving::ChunkStegoKind::IdatCrcValidityBits
            )
        })
        .collect();

    if !crc_stego_hits.is_empty() {
        let mut fixed_non_idat = 0usize;
        let mut preserved_idat = 0usize;
        for chunk in &mut current.chunks {
            let expected = compute_crc(&chunk.chunk_type.0, &chunk.data);
            if chunk.crc != expected || !chunk.crc_valid {
                if eq_chunk_ascii_ci(chunk.chunk_type, *b"IDAT") {
                    preserved_idat += 1;
                } else {
                    chunk.crc = expected;
                    chunk.crc_valid = true;
                    fixed_non_idat += 1;
                }
            }
        }
        if fixed_non_idat > 0 {
            actions.push(RepairActionLog {
                title_zh: format!("修复 {fixed_non_idat} 个非 IDAT 数据块 CRC-32"),
                title_en: format!("Recalculated {fixed_non_idat} non-IDAT chunk CRC-32 checksum(s)"),
                detail_zh: format!(
                    "已重新计算并写入 {fixed_non_idat} 个非 IDAT 数据块的正确 IEEE CRC-32 校验值。"
                ),
                detail_en: format!(
                    "Recomputed valid IEEE CRC-32 checksums for {fixed_non_idat} non-IDAT chunk(s)."
                ),
            });
        }
        if preserved_idat > 0 {
            let summary_zh = crc_stego_hits
                .iter()
                .map(|f| {
                    let preview: String = f.decoded_text.chars().take(64).collect();
                    format!("{}：{}", f.kind.label_zh(), preview)
                })
                .collect::<Vec<_>>()
                .join("；");
            let summary_en = crc_stego_hits
                .iter()
                .map(|f| {
                    let preview: String = f.decoded_text.chars().take(64).collect();
                    format!("{}: {}", f.kind.label_en(), preview)
                })
                .collect::<Vec<_>>()
                .join("; ");
            actions.push(RepairActionLog {
                title_zh: format!("已保护 {preserved_idat} 个 IDAT 隐藏数据校验码"),
                title_en: format!("Preserved {preserved_idat} IDAT CRC(s) with hidden data"),
                detail_zh: format!(
                    "检测到异常 IDAT 校验码中隐藏了可读数据（{summary_zh}），为防止丢失隐藏信息，已跳过覆盖这 {preserved_idat} 个 IDAT 块的 CRC-32。"
                ),
                detail_en: format!(
                    "Detected readable side-channel data in invalid IDAT CRCs ({summary_en}); skipped overwriting {preserved_idat} IDAT CRC-32 value(s) to preserve hidden data."
                ),
            });
        }
    } else {
        let fixed_crcs = current.recalc_all_crcs();
        if fixed_crcs > 0 {
            actions.push(RepairActionLog {
                title_zh: format!("修复 {fixed_crcs} 个数据块 CRC-32"),
                title_en: format!("Recalculated {fixed_crcs} chunk CRC-32 checksum(s)"),
                detail_zh: format!("已重新计算并写入 {fixed_crcs} 个数据块的正确 IEEE CRC-32 校验值。"),
                detail_en: format!("Recomputed valid IEEE CRC-32 checksums for {fixed_crcs} chunk(s)."),
            });
        }
    }

    // Step 7: Final spec validation.
    let remaining_errors = validate_document(&current)
        .iter()
        .filter(|i| i.severity == ValidationSeverity::Error)
        .count();

    Ok(AutoRepairResult {
        repaired_doc: current,
        actions,
        dimension_candidates,
        remaining_errors,
    })
}

// ---------------------------------------------------------------------------
// Comprehensive Unit & Real-World Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::{build_png_document_from_rgba, decode_document};
    use crate::samples::generate_sample_png;
    use crate::types::PreviewOptions;
    use flate2::write::DeflateEncoder;
    use flate2::Compression;
    use std::io::Write;
    use std::path::Path;

    fn make_test_rgba_doc(w: u32, h: u32) -> PngDocument {
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for y in 0..h {
            for x in 0..w {
                // Smooth diagonal gradient + soft circle so coherence is high.
                let r = ((x * 220 / w.max(1)) + 20) as u8;
                let g = ((y * 200 / h.max(1)) + 30) as u8;
                let dx = x as i32 - (w as i32 / 2);
                let dy = y as i32 - (h as i32 / 2);
                let b = if dx * dx + dy * dy < ((w.min(h) as i32) / 3).pow(2) {
                    230
                } else {
                    90
                };
                let a = if x < 4 || y < 4 { 128 } else { 255 };
                pixels.extend_from_slice(&[r, g, b, a]);
            }
        }
        build_png_document_from_rgba(w, h, &pixels, 6, None).unwrap()
    }

    #[test]
    fn crc32_inverse_table_is_bijective_and_roundtrips() {
        let mut seen = [false; 256];
        for &entry in &CRC32_TABLE {
            seen[(entry >> 24) as usize] = true;
        }
        assert!(seen.iter().all(|&b| b), "CRC32 top byte must be a bijection");

        let s0 = crc32_update_slice(0xFFFF_FFFF, b"IHDR");
        let payload = [0x00, 0x00, 0x0A, 0x00]; // 2560
        let s4 = crc32_update_slice(s0, &payload);
        assert_eq!(crc32_solve_4bytes(s0, s4), payload);
    }

    #[test]
    fn engine_a_recovers_tampered_height_and_width_from_nonzero_crc() {
        let orig = make_test_rgba_doc(192, 128);
        let orig_dec = decode_document(&orig, &PreviewOptions::default()).unwrap();
        let ihdr_id = orig.first_chunk(ChunkType::IHDR).unwrap().id;
        let orig_crc = orig.first_chunk(ChunkType::IHDR).unwrap().crc;

        // Case 1: Tamper height (128 -> 64), keep original non-zero CRC.
        let mut tampered_h = orig.clone();
        let mut data = tampered_h.first_chunk(ChunkType::IHDR).unwrap().data.clone();
        data[4..8].copy_from_slice(&64u32.to_be_bytes());
        tampered_h.replace_chunk_data(ihdr_id, data, false).unwrap();
        tampered_h.set_chunk_crc(ihdr_id, orig_crc).unwrap();

        let cand_h = recover_dimensions_by_crc(&tampered_h).expect("CRC height recovery");
        assert_eq!((cand_h.width, cand_h.height), (192, 128));
        assert_eq!(cand_h.source, CandidateSource::CrcBruteForce);
        assert!(cand_h.confidence >= 99.0);

        // Case 2: Tamper BOTH width & height (192x128 -> 100x50), keep original CRC.
        let mut tampered_wh = orig.clone();
        let mut data2 = tampered_wh.first_chunk(ChunkType::IHDR).unwrap().data.clone();
        data2[0..4].copy_from_slice(&100u32.to_be_bytes());
        data2[4..8].copy_from_slice(&50u32.to_be_bytes());
        tampered_wh.replace_chunk_data(ihdr_id, data2, false).unwrap();
        tampered_wh.set_chunk_crc(ihdr_id, orig_crc).unwrap();

        let cand_wh = recover_dimensions_by_crc(&tampered_wh).expect("2D CRC recovery");
        assert_eq!((cand_wh.width, cand_wh.height), (192, 128));

        // Full auto-repair restores pixel-identical image with 0 validation errors.
        let res = auto_repair_png(None, &tampered_wh).unwrap();
        assert_eq!(res.remaining_errors, 0);
        let rep_dec = decode_document(&res.repaired_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(rep_dec.image, orig_dec.image);
    }

    #[test]
    fn engine_b_solves_dimensions_with_zeroed_ihdr_crc_and_renders_thumbs() {
        let orig = make_test_rgba_doc(160, 112);
        let orig_dec = decode_document(&orig, &PreviewOptions::default()).unwrap();
        let ihdr_id = orig.first_chunk(ChunkType::IHDR).unwrap().id;

        let mut broken = orig.clone();
        let mut data = broken.first_chunk(ChunkType::IHDR).unwrap().data.clone();
        data[0..4].copy_from_slice(&96u32.to_be_bytes()); // tamper width 160 -> 96
        broken.replace_chunk_data(ihdr_id, data, false).unwrap();
        broken.set_chunk_crc(ihdr_id, 0x0000_0000).unwrap(); // zero out CRC!

        // Engine A must skip zeroed CRC.
        assert!(recover_dimensions_by_crc(&broken).is_none());

        // Diagnosis detects zeroed CRC + tampered dims + top candidate.
        let diag = diagnose_png_repair(None, &broken);
        assert!(diag.is_damaged);
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ZeroedIhdrCrc));
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TamperedDimensions));
        let top = diag.top_dimension_candidate.expect("top candidate");
        assert_eq!((top.width, top.height), (160, 112));
        assert!(top.preview_thumb.is_some());

        // Engine B lists (160, 112) first.
        let cands = solve_dimensions_from_idat(&broken, true, true);
        assert!(!cands.is_empty());
        assert_eq!((cands[0].width, cands[0].height), (160, 112));
        assert_eq!(cands[0].valid_filter_rows, 112);
        assert!(cands[0].preview_thumb.is_some());

        // Apply candidate restores exact pixels.
        let fixed = apply_dimension_candidate(&broken, &cands[0]).unwrap();
        let dec = decode_document(&fixed, &PreviewOptions::default()).unwrap();
        assert_eq!(dec.image, orig_dec.image);
    }

    #[test]
    fn engine_c_live_alignment_preview_handles_wrong_dims_and_downscaling() {
        let orig = make_test_rgba_doc(240, 180);
        let stream = decompress_idat_for_repair(&orig).unwrap();

        // Exact width downscaled to 120px max dim
        let exact = render_dimension_alignment_preview(&stream, &orig, 240, 180, 120).unwrap();
        assert_eq!((exact.width, exact.height), (120, 90));

        // Arbitrary wrong width & taller height (must never error or panic!)
        let sheared = render_dimension_alignment_preview(&stream, &orig, 137, 400, 160).unwrap();
        assert!(sheared.width <= 160 && sheared.height <= 160);
        assert!(sheared.width >= 1 && sheared.height >= 1);
    }

    #[test]
    fn engine_d_salvages_truncated_idat_in_pad_and_crop_modes() {
        let orig = make_test_rgba_doc(64, 64);
        let orig_dec = decode_document(&orig, &PreviewOptions::default()).unwrap();

        // Truncate compressed IDAT to 55% and strip IEND.
        let mut trunc = orig.clone();
        let idat_id = trunc.first_chunk(ChunkType::IDAT).unwrap().id;
        let idat_data = trunc.first_chunk(ChunkType::IDAT).unwrap().data.clone();
        let cut = (idat_data.len() * 55 / 100).max(32);
        trunc
            .replace_chunk_data(idat_id, idat_data[..cut].to_vec(), true)
            .unwrap();
        let iend_id = trunc.first_chunk(ChunkType::IEND).unwrap().id;
        trunc.remove_chunk(iend_id).unwrap();

        let diag = diagnose_png_repair(None, &trunc);
        assert!(diag.is_damaged);
        assert!(diag.idat_truncated);
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TruncatedIdatStream));

        // Mode 1: PadTransparent keeps declared height 64.
        let (padded, rep_pad) = salvage_truncated_png(&trunc, SalvageMode::PadTransparent).unwrap();
        assert!(rep_pad.recovered_rows > 0 && rep_pad.recovered_rows < 64);
        assert_eq!(rep_pad.declared_rows, 64);
        assert!(validate_document(&padded)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let pad_dec = decode_document(&padded, &PreviewOptions::default()).unwrap();
        assert_eq!((pad_dec.image.width, pad_dec.image.height), (64, 64));
        // Top recovered row matches original image pixel-exact!
        assert_eq!(
            pad_dec.image.get_pixel(10, 0),
            orig_dec.image.get_pixel(10, 0)
        );
        // Bottom padded row is transparent!
        assert_eq!(pad_dec.image.get_pixel(10, 63), Some([0, 0, 0, 0]));

        // Mode 2: CropToRecoveredRows trims height to recovered_rows.
        let (cropped, rep_crop) =
            salvage_truncated_png(&trunc, SalvageMode::CropToRecoveredRows).unwrap();
        assert_eq!(cropped.parse_ihdr().unwrap().height, rep_crop.recovered_rows);
        assert!(validate_document(&cropped)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let crop_dec = decode_document(&cropped, &PreviewOptions::default()).unwrap();
        assert_eq!(crop_dec.image.height, rep_crop.recovered_rows);
    }

    #[test]
    fn engine_e_repairs_leading_junk_line_endings_and_corrupted_chunk_length() {
        let orig = make_test_rgba_doc(48, 32);
        let orig_bytes = orig.to_bytes();
        let orig_dec = decode_document(&orig, &PreviewOptions::default()).unwrap();

        // 1. Leading garbage bytes before \x89PNG
        let mut with_junk = b"HTTP/1.1 200 OK\r\n\r\n".to_vec();
        with_junk.extend_from_slice(&orig_bytes);
        let (doc_junk, acts_junk) = repair_raw_file_bytes(&with_junk).unwrap();
        assert!(!acts_junk.is_empty());
        assert_eq!(
            decode_document(&doc_junk, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_dec.image
        );

        // 2. LF -> CRLF doubled \r corruption (every 0x0A replaced by 0x0D 0x0A)
        let lf_to_crlf = replace_lf_with_crlf(&orig_bytes);
        assert_ne!(lf_to_crlf, orig_bytes);
        let broken_doc_lf = PngDocument::from_bytes(&lf_to_crlf).unwrap();
        let diag_lf = diagnose_png_repair(Some(&lf_to_crlf), &broken_doc_lf);
        assert!(diag_lf
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::LineEndingCorruption));
        let rep_lf = auto_repair_png(Some(&lf_to_crlf), &broken_doc_lf).unwrap();
        assert_eq!(rep_lf.remaining_errors, 0);
        assert_eq!(
            decode_document(&rep_lf.repaired_doc, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_dec.image
        );

        // 3. CRLF -> LF corruption (strip every 0x0D before 0x0A)
        let crlf_to_lf = replace_crlf_with_lf(&orig_bytes);
        assert_ne!(crlf_to_lf, orig_bytes);
        let broken_doc_crlf = PngDocument::from_bytes(&crlf_to_lf).unwrap();
        let diag_crlf = diagnose_png_repair(Some(&crlf_to_lf), &broken_doc_crlf);
        assert!(diag_crlf
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::LineEndingCorruption));
        let rep_crlf = auto_repair_png(Some(&crlf_to_lf), &broken_doc_crlf).unwrap();
        assert_eq!(rep_crlf.remaining_errors, 0);
        assert_eq!(
            decode_document(&rep_crlf.repaired_doc, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_dec.image
        );

        // 4. Corrupted chunk length field on IDAT
        let mut bad_len = orig_bytes.clone();
        let idat_tag_pos = bad_len
            .windows(4)
            .position(|w| w == b"IDAT")
            .expect("IDAT tag");
        // Corrupt the 4-byte length immediately before "IDAT" to a huge bogus value
        bad_len[idat_tag_pos - 4..idat_tag_pos].copy_from_slice(&0x7FFF_1234u32.to_be_bytes());
        let broken_doc_len = PngDocument::from_bytes(&bad_len).unwrap();
        assert!(broken_doc_len.first_chunk(ChunkType::IDAT).is_none());
        let diag_len = diagnose_png_repair(Some(&bad_len), &broken_doc_len);
        assert!(diag_len
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::CorruptedChunkLength));

        let rep_len = auto_repair_png(Some(&bad_len), &broken_doc_len).unwrap();
        assert_eq!(rep_len.remaining_errors, 0);
        assert_eq!(
            decode_document(&rep_len.repaired_doc, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_dec.image
        );
    }

    #[test]
    fn engine_f_uncrushes_apple_cgbi_png_exact() {
        // Construct a synthetic Apple iOS CgBI PNG:
        // CgBI before IHDR, raw Deflate IDAT, premultiplied BGRA pixels.
        let w = 8u32;
        let h = 4u32;
        let ihdr = IhdrInfo {
            width: w,
            height: h,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };

        // True un-premultiplied RGBA test pixels (opaque + semi-transparent + transparent)
        let sample_pixels: [[u8; 4]; 4] = [
            [240, 80, 40, 255],
            [200, 100, 50, 128],
            [0, 0, 0, 0],
            [60, 180, 220, 200],
        ];
        let mut raw_crushed = Vec::new();
        for _y in 0..h {
            raw_crushed.push(0); // filter None
            for x in 0..w as usize {
                let [r, g, b, a] = sample_pixels[x % 4];
                // Premultiply and swap R <-> B -> BGRA
                let pr = ((r as u32 * a as u32 + 127) / 255) as u8;
                let pg = ((g as u32 * a as u32 + 127) / 255) as u8;
                let pb = ((b as u32 * a as u32 + 127) / 255) as u8;
                raw_crushed.extend_from_slice(&[pb, pg, pr, a]);
            }
        }

        let mut deflater = DeflateEncoder::new(Vec::new(), Compression::default());
        deflater.write_all(&raw_crushed).unwrap();
        let crushed_idat = deflater.finish().unwrap();

        let mut cgbi_doc = PngDocument::new_empty();
        cgbi_doc
            .insert_chunk(0, ChunkType::CGBI, vec![0x50, 0x00, 0x20, 0x02])
            .unwrap();
        cgbi_doc
            .insert_chunk(1, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        cgbi_doc.insert_chunk(2, ChunkType::IDAT, crushed_idat).unwrap();
        cgbi_doc.insert_chunk(3, ChunkType::IEND, Vec::new()).unwrap();

        let diag = diagnose_png_repair(None, &cgbi_doc);
        assert!(diag.has_cgbi);
        assert!(diag.issues.iter().any(|i| i.kind == RepairIssueKind::AppleCgbi));

        let res = auto_repair_png(None, &cgbi_doc).unwrap();
        assert_eq!(res.remaining_errors, 0);
        assert!(res.repaired_doc.first_chunk(ChunkType::CGBI).is_none());

        let dec = decode_document(&res.repaired_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(dec.image.get_pixel(0, 0), Some([240, 80, 40, 255]));
        // Semi-transparent pixel un-premultiplied within +/-1 rounding tolerance
        let p1 = dec.image.get_pixel(1, 0).unwrap();
        assert!(p1[0].abs_diff(200) <= 2 && p1[1].abs_diff(100) <= 2 && p1[2].abs_diff(50) <= 2 && p1[3] == 128);
        assert_eq!(dec.image.get_pixel(2, 0), Some([0, 0, 0, 0]));
        let p3 = dec.image.get_pixel(3, 0).unwrap();
        assert!(p3[0].abs_diff(60) <= 2 && p3[1].abs_diff(180) <= 2 && p3[2].abs_diff(220) <= 2 && p3[3] == 200);
    }

    #[test]
    fn engine_g_fixes_signature_chunk_casing_order_missing_iend_and_crcs() {
        let mut doc = generate_sample_png("pixel_palette").unwrap();
        let orig_dec = decode_document(&doc, &PreviewOptions::default()).unwrap();

        // Break signature
        doc.signature = *b"NOT_PNG!";
        doc.signature_valid = false;

        // Corrupt casing on IHDR, PLTE, IDAT
        for chunk in &mut doc.chunks {
            match chunk.chunk_type {
                ChunkType::IHDR => chunk.chunk_type = ChunkType(*b"ihdr"),
                ChunkType::PLTE => chunk.chunk_type = ChunkType(*b"plte"),
                ChunkType::IDAT => chunk.chunk_type = ChunkType(*b"idat"),
                _ => {}
            }
            chunk.crc_valid = false;
        }

        // Remove IEND and move PLTE after IDAT
        let iend_id = doc.first_chunk(ChunkType::IEND).unwrap().id;
        doc.remove_chunk(iend_id).unwrap();
        let plte_idx = doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType(*b"plte"))
            .unwrap();
        let last_idx = doc.chunks.len() - 1;
        doc.move_chunk(plte_idx, last_idx).unwrap();

        let (fixed, actions) = fix_structure_and_crcs(&doc);
        assert!(actions.len() >= 4);
        assert!(fixed.signature_valid);
        assert!(validate_document(&fixed)
            .iter()
            .all(|i| i.severity != ValidationSeverity::Error));
        let dec = decode_document(&fixed, &PreviewOptions::default()).unwrap();
        assert_eq!(dec.image, orig_dec.image);
    }

    #[test]
    fn engine_h_extracts_multiple_embedded_trailing_pngs() {
        let mut host = make_test_rgba_doc(32, 32);
        let hidden1 = make_test_rgba_doc(16, 12);
        let hidden2 = make_test_rgba_doc(20, 10);

        let mut trailer = b"SOME_PADDING_HEADER".to_vec();
        trailer.extend_from_slice(&hidden1.to_bytes());
        trailer.extend_from_slice(b"GAP");
        trailer.extend_from_slice(&hidden2.to_bytes());
        host.trailing_data = trailer;

        let diag = diagnose_png_repair(None, &host);
        assert_eq!(diag.embedded_png_count, 2);
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::EmbeddedTrailingPng));

        let extracted = extract_embedded_pngs(&host);
        assert_eq!(extracted.len(), 2);
        let p1 = PngDocument::from_bytes(&extracted[0]).unwrap();
        let p2 = PngDocument::from_bytes(&extracted[1]).unwrap();
        assert_eq!(p1.parse_ihdr().unwrap().width, 16);
        assert_eq!(p1.parse_ihdr().unwrap().height, 12);
        assert_eq!(p2.parse_ihdr().unwrap().width, 20);
        assert_eq!(p2.parse_ihdr().unwrap().height, 10);
    }

    #[test]
    fn corrupted_demo_sample_is_diagnosed_and_auto_repaired_to_256x256() {
        let demo = generate_sample_png("corrupted_demo").unwrap();
        let diag = diagnose_png_repair(None, &demo);
        assert!(diag.is_damaged);
        assert_eq!(diag.declared_dims, Some((144, 256)));
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ZeroedIhdrCrc));
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TamperedDimensions));
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::CorruptedChunkNames));
        let top = diag.top_dimension_candidate.expect("top candidate");
        assert_eq!((top.width, top.height), (256, 256));

        let repaired = auto_repair_png(None, &demo).unwrap();
        assert_eq!(repaired.remaining_errors, 0);
        let ihdr = repaired.repaired_doc.parse_ihdr().unwrap();
        assert_eq!((ihdr.width, ihdr.height), (256, 256));
        let dec = decode_document(&repaired.repaired_doc, &PreviewOptions::default()).unwrap();
        assert_eq!((dec.image.width, dec.image.height), (256, 256));
        assert!(dec.warnings.is_empty());
    }

    #[test]
    fn real_world_benchmark_fufu_png_recovers_2560x1524_cleanly() {
        let path = Path::new(r"C:\Users\woyouyuyuzheng\Downloads\fufu\芙.png");
        if !path.exists() {
            return;
        }
        let raw = std::fs::read(path).expect("read-only load of 芙.png");
        let doc = PngDocument::from_bytes(&raw).expect("fault-tolerant parse of 芙.png");

        let diag = diagnose_png_repair(Some(&raw), &doc);
        assert!(diag.is_damaged);
        assert_eq!(diag.declared_dims, Some((144, 1524)));
        assert_eq!(diag.actual_idat_bytes, Some(15_607_284));
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ZeroedIhdrCrc));
        assert!(diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TamperedDimensions));

        let top = diag
            .top_dimension_candidate
            .expect("must infer 2560x1524 candidate");
        assert_eq!((top.width, top.height), (2560, 1524));
        assert_eq!(top.valid_filter_rows, 1524);
        assert!(top.preview_thumb.is_some());

        let result = auto_repair_png(Some(&raw), &doc).expect("auto-repair 芙.png");
        assert_eq!(result.remaining_errors, 0);
        let fixed_ihdr = result.repaired_doc.parse_ihdr().unwrap();
        assert_eq!((fixed_ihdr.width, fixed_ihdr.height), (2560, 1524));

        let val_errors: Vec<_> = validate_document(&result.repaired_doc)
            .into_iter()
            .filter(|i| i.severity == ValidationSeverity::Error)
            .collect();
        assert!(val_errors.is_empty(), "Unexpected errors: {val_errors:?}");

        let dec = decode_document(&result.repaired_doc, &PreviewOptions::default())
            .expect("repaired 芙.png must decode cleanly");
        assert_eq!((dec.image.width, dec.image.height), (2560, 1524));
        assert!(dec.warnings.is_empty(), "Unexpected decode warnings: {:?}", dec.warnings);
    }

    #[test]
    fn healthy_samples_report_no_damage_and_untrusted_inputs_never_panic() {
        for id in [
            "studio_demo",
            "ai_artwork",
            "pixel_palette",
            "bouncing_apng",
            "forensics_lab",
        ] {
            let doc = generate_sample_png(id).unwrap();
            let raw = doc.to_bytes();
            let diag = diagnose_png_repair(Some(&raw), &doc);
            assert!(!diag.is_damaged, "healthy sample {id} flagged as damaged: {:?}", diag.issues);
            assert!(diag.top_dimension_candidate.is_none());
            let rep = auto_repair_png(Some(&raw), &doc).unwrap();
            assert_eq!(rep.remaining_errors, 0);
            assert!(rep.actions.is_empty(), "healthy sample {id} took unexpected actions: {:?}", rep.actions);
        }

        // Cross-color-type recovery: 65x48 RGB tampered to RGBA 40x48 + zeroed CRC
        let mut rgb_rows = Vec::with_capacity(48);
        for y in 0..48u32 {
            let mut row = Vec::with_capacity(65 * 3);
            for x in 0..65u32 {
                row.push((x * 3 + 20) as u8);
                row.push((y * 4 + 30) as u8);
                row.push(((x + y) * 2) as u8);
            }
            rgb_rows.push(row);
        }
        let rgb_ihdr = IhdrInfo {
            width: 65,
            height: 48,
            bit_depth: 8,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let rgb_idat =
            encode_scanlines_to_idat(&rgb_ihdr, &rgb_rows, 6, &FilterStrategy::AdaptiveMinSum)
                .unwrap();
        let mut rgb_doc = PngDocument::new_empty();
        let tampered = IhdrInfo {
            width: 40,
            height: 48,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let ihdr_id = rgb_doc
            .insert_chunk(0, ChunkType::IHDR, tampered.to_bytes().to_vec())
            .unwrap();
        rgb_doc.set_chunk_crc(ihdr_id, 0).unwrap();
        rgb_doc.insert_chunk(1, ChunkType::IDAT, rgb_idat).unwrap();
        rgb_doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();

        let repaired_rgb = auto_repair_png(None, &rgb_doc).unwrap();
        assert_eq!(repaired_rgb.remaining_errors, 0);
        let fixed_ihdr = repaired_rgb.repaired_doc.parse_ihdr().unwrap();
        assert_eq!((fixed_ihdr.width, fixed_ihdr.height), (65, 48));
        assert_eq!(fixed_ihdr.color_type, ColorType::Rgb);

        // Bare LF -> CRLF corruption (only standalone 0x0A expanded to 0x0D 0x0A)
        let orig = make_test_rgba_doc(32, 24);
        let orig_bytes = orig.to_bytes();
        let mut bare_lf = Vec::with_capacity(orig_bytes.len() + 32);
        for (i, &b) in orig_bytes.iter().enumerate() {
            if b == 0x0A && (i == 0 || orig_bytes[i - 1] != 0x0D) {
                bare_lf.push(0x0D);
            }
            bare_lf.push(b);
        }
        let bare_doc = PngDocument::from_bytes(&bare_lf).unwrap();
        let rep_bare = auto_repair_png(Some(&bare_lf), &bare_doc).unwrap();
        assert_eq!(rep_bare.remaining_errors, 0);

        // Too-small corrupted chunk length resync
        let mut small_len = orig_bytes.clone();
        let idat_pos = small_len.windows(4).position(|w| w == b"IDAT").unwrap();
        small_len[idat_pos - 4..idat_pos].copy_from_slice(&2u32.to_be_bytes());
        let small_doc = PngDocument::from_bytes(&small_len).unwrap();
        let rep_small = auto_repair_png(Some(&small_len), &small_doc).unwrap();
        assert_eq!(rep_small.remaining_errors, 0);

        // Malformed empty / garbage documents must never panic
        let empty_doc = PngDocument::new_empty();
        let diag_empty = diagnose_png_repair(Some(&[0, 1, 2]), &empty_doc);
        assert!(diag_empty.is_damaged);
        let rep_empty = auto_repair_png(Some(&[0, 1, 2]), &empty_doc).unwrap();
        assert!(rep_empty.remaining_errors > 0);
    }

    #[test]
    fn engine_i_unscrambles_multi_idat_permutations_and_combo_tampered_dims() {
        // Use a rich 96x64 textured image so compressed IDAT splits cleanly into 5 chunks.
        let mut pixels = Vec::with_capacity(96 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..96u32 {
                let r = ((x.wrapping_mul(17) ^ y.wrapping_mul(31)).wrapping_add(x * 3)) as u8;
                let g = ((x.wrapping_mul(23) + y.wrapping_mul(19)) ^ (x + y)) as u8;
                let b = ((y.wrapping_mul(29) ^ x.wrapping_mul(11)) + 40) as u8;
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let mut base = build_png_document_from_rgba(96, 64, &pixels, 6, None).unwrap();
        let orig_img = decode_document(&base, &PreviewOptions::default())
            .unwrap()
            .image;
        let total_idat = base.first_chunk(ChunkType::IDAT).unwrap().data.len();
        let part = total_idat.div_ceil(5);
        let split_ids = base.split_idat_chunks(part).unwrap();
        assert_eq!(split_ids.len(), 5);

        // 1. Valid multi-IDAT order must return Ok(None) (no false positives).
        assert!(unscramble_idat_chunks(&base).unwrap().is_none());

        // 2. 5-chunk scrambled order [2, 4, 0, 3, 1].
        let first_idat = base
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        let orig_five: Vec<PngChunk> = base.chunks[first_idat..first_idat + 5].to_vec();
        let mut scrambled5 = base.clone();
        let layout = [2usize, 4, 0, 3, 1];
        for (slot, &src) in layout.iter().enumerate() {
            scrambled5.chunks[first_idat + slot] = orig_five[src].clone();
        }

        let (unscrambled, perm) = unscramble_idat_chunks(&scrambled5)
            .unwrap()
            .expect("Engine I must unscramble 5-chunk permutation");
        assert_eq!(perm, vec![2, 4, 0, 3, 1]);
        assert_eq!(
            decode_document(&unscrambled, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_img
        );

        let diag5 = diagnose_png_repair(None, &scrambled5);
        assert!(diag5
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ScrambledIdatOrder));
        let rep5 = auto_repair_png(None, &scrambled5).unwrap();
        assert_eq!(rep5.remaining_errors, 0);
        assert_eq!(
            decode_document(&rep5.repaired_doc, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_img
        );

        // 3. First chunk intact, last two swapped ([0, 1, 2, 4, 3]) where naive inflate yields partial rows.
        let mut tail_swap = base.clone();
        tail_swap.chunks.swap(first_idat + 3, first_idat + 4);
        let diag_tail = diagnose_png_repair(None, &tail_swap);
        assert!(diag_tail
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ScrambledIdatOrder));
        assert!(!diag_tail.idat_truncated);
        let rep_tail = auto_repair_png(None, &tail_swap).unwrap();
        assert_eq!(rep_tail.remaining_errors, 0);
        assert_eq!(
            decode_document(&rep_tail.repaired_doc, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_img
        );

        // 4. Combo: scrambled 5-IDAT + tampered height (64 -> 32) + zeroed IHDR CRC.
        let mut combo = scrambled5.clone();
        let ihdr_id = combo.first_chunk(ChunkType::IHDR).unwrap().id;
        let mut ihdr_data = combo.first_chunk(ChunkType::IHDR).unwrap().data.clone();
        ihdr_data[4..8].copy_from_slice(&32u32.to_be_bytes());
        combo.replace_chunk_data(ihdr_id, ihdr_data, false).unwrap();
        combo.set_chunk_crc(ihdr_id, 0).unwrap();

        let rep_combo = auto_repair_png(None, &combo).unwrap();
        assert_eq!(rep_combo.remaining_errors, 0);
        assert_eq!(rep_combo.repaired_doc.parse_ihdr().unwrap().height, 64);
        assert_eq!(
            decode_document(&rep_combo.repaired_doc, &PreviewOptions::default())
                .unwrap()
                .image,
            orig_img
        );
    }

    #[test]
    fn raw_eof_truncated_second_idat_and_lowercase_iend_with_small_u32_trailer() {
        // Case A: 2-IDAT PNG truncated mid-way through the 2nd IDAT chunk.
        let mut doc2 = make_test_rgba_doc(64, 64);
        let orig_img = decode_document(&doc2, &PreviewOptions::default())
            .unwrap()
            .image;
        let idat_len = doc2.first_chunk(ChunkType::IDAT).unwrap().data.len();
        doc2.split_idat_chunks(idat_len.div_ceil(2)).unwrap();
        let full = doc2.to_bytes();
        // Cut inside the second IDAT payload.
        let cut = full.len() - 32;
        let truncated = &full[..cut];
        let parsed = PngDocument::from_bytes(truncated).unwrap();
        assert_eq!(parsed.chunks_of_type(ChunkType::IDAT).count(), 1);
        assert!(!parsed.trailing_data.is_empty());

        let diag = diagnose_png_repair(Some(truncated), &parsed);
        assert!(diag.idat_truncated);
        assert!(!diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::CorruptedChunkLength));

        let rep = auto_repair_png(Some(truncated), &parsed).unwrap();
        assert_eq!(rep.remaining_errors, 0);
        let rep_dec = decode_document(&rep.repaired_doc, &PreviewOptions::default()).unwrap();
        assert_eq!(rep_dec.image.get_pixel(16, 0), orig_img.get_pixel(16, 0));

        // Case B: Lowercase `iend` followed by trailer starting with small u32 length + embedded PNG.
        let mut cover = make_test_rgba_doc(40, 30);
        let hidden = make_test_rgba_doc(16, 16);
        let hidden_bytes = hidden.to_bytes();
        cover.signature = [0x89, b'P', b'N', b'J', 0x0D, 0x0A, 0x1A, 0x0A];
        cover.signature_valid = false;
        let iend_id = cover.first_chunk(ChunkType::IEND).unwrap().id;
        cover.chunk_by_id_mut(iend_id).unwrap().chunk_type = ChunkType(*b"iend");
        let mut trailer = vec![0x00, 0x00, 0x00, 0x04, b'J', b'U', b'N', b'K', 1, 2, 3, 4, 5, 6, 7, 8];
        trailer.extend_from_slice(&hidden_bytes);
        cover.trailing_data = trailer;
        let raw = cover.to_bytes();

        let reparsed = PngDocument::from_bytes(&raw).unwrap();
        assert_eq!(reparsed.to_bytes(), raw);
        assert_eq!(extract_embedded_pngs(&reparsed), vec![hidden_bytes.clone()]);

        let rep_boss = auto_repair_png(Some(&raw), &reparsed).unwrap();
        assert_eq!(rep_boss.remaining_errors, 0);
        assert_eq!(
            (
                rep_boss.repaired_doc.parse_ihdr().unwrap().width,
                rep_boss.repaired_doc.parse_ihdr().unwrap().height
            ),
            (40, 30)
        );
        assert_eq!(extract_embedded_pngs(&rep_boss.repaired_doc), vec![hidden_bytes]);
    }

    #[test]
    fn scanline_stride_bytes_matches_png_spec_across_color_types_and_bit_depths() {
        assert_eq!(scanline_stride_bytes(ColorType::Rgba, 8, 2560), 10_241);
        assert_eq!(scanline_stride_bytes(ColorType::Rgba, 16, 100), 801);
        assert_eq!(scanline_stride_bytes(ColorType::Rgb, 8, 65), 196);
        assert_eq!(scanline_stride_bytes(ColorType::GrayscaleAlpha, 8, 32), 65);
        assert_eq!(scanline_stride_bytes(ColorType::Grayscale, 8, 17), 18);
        assert_eq!(scanline_stride_bytes(ColorType::Grayscale, 1, 9), 3); // ceil(9/8) + 1
        assert_eq!(scanline_stride_bytes(ColorType::Indexed, 4, 3), 3); // ceil(12/8) + 1
        assert_eq!(scanline_stride_bytes(ColorType::Indexed, 8, 256), 257);
    }

    #[test]
    fn engine_c_high_res_1280_preview_aspect_ratios_color_types_and_oversized_height() {
        // 1. Large 2560x1524 synthetic RGBA stream using all 5 PNG filter types (None/Sub/Up/Avg/Paeth)
        let w = 2560u32;
        let h = 1524u32;
        let stride = scanline_stride_bytes(ColorType::Rgba, 8, w);
        let mut raw_2560 = Vec::with_capacity(stride * h as usize);
        let mut prev_u = vec![0u8; stride - 1];
        let mut curr_u = vec![0u8; stride - 1];
        for y in 0..h as usize {
            let filter = (y % 5) as u8;
            for x in 0..w as usize {
                let off = x * 4;
                curr_u[off] = ((x + y) & 0xFF) as u8;
                curr_u[off + 1] = ((x * 3 + y * 5) & 0xFF) as u8;
                curr_u[off + 2] = ((y * 7) & 0xFF) as u8;
                curr_u[off + 3] = 255;
            }
            raw_2560.push(filter);
            for i in 0..curr_u.len() {
                let left = if i >= 4 { curr_u[i - 4] } else { 0 };
                let up = prev_u[i];
                let up_left = if i >= 4 { prev_u[i - 4] } else { 0 };
                let enc = match filter {
                    0 => curr_u[i],
                    1 => curr_u[i].wrapping_sub(left),
                    2 => curr_u[i].wrapping_sub(up),
                    3 => curr_u[i].wrapping_sub(((left as u16 + up as u16) >> 1) as u8),
                    _ => curr_u[i].wrapping_sub(paeth_predictor(left, up, up_left)),
                };
                raw_2560.push(enc);
            }
            std::mem::swap(&mut prev_u, &mut curr_u);
        }
        let dummy_doc = PngDocument::new_empty();
        let stream_2560 = DecompressedIdatStream {
            raw_bytes: raw_2560,
            truncated: false,
            color_type: ColorType::Rgba,
            bit_depth: 8,
        };

        let preview_2560 =
            render_dimension_alignment_preview(&stream_2560, &dummy_doc, w, h, 1280).unwrap();
        assert_eq!((preview_2560.width, preview_2560.height), (1280, 762));
        // Verify downsampled pixels accurately match exact unfiltered source rows across Paeth/Sub/Up/Avg
        for (oy, ox) in [(0u32, 0u32), (100, 321), (761, 1279)] {
            let sx = ((ox as u64 * w as u64) / 1280) as usize;
            let sy = ((oy as u64 * h as u64) / 762) as usize;
            let expected = [
                ((sx + sy) & 0xFF) as u8,
                ((sx * 3 + sy * 5) & 0xFF) as u8,
                ((sy * 7) & 0xFF) as u8,
                255,
            ];
            assert_eq!(preview_2560.get_pixel(ox, oy), Some(expected));
        }

        // 2. Wide/narrow aspect ratios & oversized dimensions (> 64M test pixels) at max_edge = 1280
        let wide =
            render_dimension_alignment_preview(&stream_2560, &dummy_doc, 900, 150, 1280).unwrap();
        assert_eq!((wide.width, wide.height), (900, 150));

        let narrow =
            render_dimension_alignment_preview(&stream_2560, &dummy_doc, 144, 1524, 1280).unwrap();
        assert_eq!(narrow.height, 1280);
        assert!((120..=121).contains(&narrow.width));

        let huge_4k =
            render_dimension_alignment_preview(&stream_2560, &dummy_doc, 4096, 2048, 1280).unwrap();
        assert_eq!((huge_4k.width, huge_4k.height), (1280, 640));
        // 15.6 MiB / (4096*4+1) ≈ 952 rows -> bottom rows past available data must be transparent
        assert_eq!(huge_4k.get_pixel(640, 639), Some([0, 0, 0, 0]));

        // Extreme slider corner (4096x16384 = 67M > MAX_CANDIDATE_PIXELS) must still succeed!
        let oversized =
            render_dimension_alignment_preview(&stream_2560, &dummy_doc, 4096, 16_384, 1280)
                .unwrap();
        assert_eq!((oversized.width, oversized.height), (320, 1280));
        assert_eq!(oversized.get_pixel(160, 1279), Some([0, 0, 0, 0]));

        // 3. Oversized height + partial trailing scanline transparency check
        let partial_w = 16u32;
        let full_rows = 4usize;
        let p_stride = scanline_stride_bytes(ColorType::Rgb, 8, partial_w);
        let mut partial_raw = Vec::new();
        for y in 0..full_rows {
            partial_raw.push(0); // filter None
            let r = 200u8.saturating_add(y as u8);
            for _ in 0..partial_w {
                partial_raw.extend_from_slice(&[r, 100, 50]);
            }
        }
        // Add half a 5th row (filter None + 6 complete RGB pixels = 18 bytes)
        partial_raw.push(0);
        for _ in 0..6 {
            partial_raw.extend_from_slice(&[40, 180, 90]);
        }
        assert!(partial_raw.len() < (full_rows + 1) * p_stride);
        let partial_stream = DecompressedIdatStream {
            raw_bytes: partial_raw,
            truncated: true,
            color_type: ColorType::Rgb,
            bit_depth: 8,
        };
        let partial_preview = render_dimension_alignment_preview(
            &partial_stream,
            &dummy_doc,
            partial_w,
            10,
            1280,
        )
        .unwrap();
        assert_eq!((partial_preview.width, partial_preview.height), (16, 10));
        // Complete rows 0..4 are opaque and accurate
        assert_eq!(partial_preview.get_pixel(0, 0), Some([200, 100, 50, 255]));
        assert_eq!(partial_preview.get_pixel(15, 3), Some([203, 100, 50, 255]));
        // Row 4 has 6 valid pixels, pixels 6..16 are transparently padded
        assert_eq!(partial_preview.get_pixel(5, 4), Some([40, 180, 90, 255]));
        assert_eq!(partial_preview.get_pixel(6, 4), Some([0, 0, 0, 0]));
        assert_eq!(partial_preview.get_pixel(15, 4), Some([0, 0, 0, 0]));
        // Rows 5..10 exceed available stream bytes and stay completely transparent
        for y in 5..10 {
            assert_eq!(partial_preview.get_pixel(0, y), Some([0, 0, 0, 0]));
            assert_eq!(partial_preview.get_pixel(15, y), Some([0, 0, 0, 0]));
        }

        // 4. All PNG color types: Grayscale+tRNS, Rgb+tRNS, Indexed+PLTE+tRNS, GrayscaleAlpha
        let mut gray_doc = PngDocument::new_empty();
        gray_doc
            .insert_chunk(0, ChunkType::TRNS, vec![0x00, 0x10])
            .unwrap();
        let gray_stream = DecompressedIdatStream {
            raw_bytes: vec![0, 0x10, 0x80],
            truncated: false,
            color_type: ColorType::Grayscale,
            bit_depth: 8,
        };
        let gray_img =
            render_dimension_alignment_preview(&gray_stream, &gray_doc, 2, 1, 1280).unwrap();
        assert_eq!(gray_img.get_pixel(0, 0), Some([0x10, 0x10, 0x10, 0]));
        assert_eq!(gray_img.get_pixel(1, 0), Some([0x80, 0x80, 0x80, 255]));

        let mut rgb_doc = PngDocument::new_empty();
        rgb_doc
            .insert_chunk(0, ChunkType::TRNS, vec![0, 10, 0, 20, 0, 30])
            .unwrap();
        let rgb_stream = DecompressedIdatStream {
            raw_bytes: vec![0, 10, 20, 30, 90, 80, 70],
            truncated: false,
            color_type: ColorType::Rgb,
            bit_depth: 8,
        };
        let rgb_img =
            render_dimension_alignment_preview(&rgb_stream, &rgb_doc, 2, 1, 1280).unwrap();
        assert_eq!(rgb_img.get_pixel(0, 0), Some([10, 20, 30, 0]));
        assert_eq!(rgb_img.get_pixel(1, 0), Some([90, 80, 70, 255]));

        let mut idx_doc = PngDocument::new_empty();
        idx_doc
            .insert_chunk(0, ChunkType::PLTE, vec![255, 0, 0, 0, 255, 0])
            .unwrap();
        idx_doc.insert_chunk(1, ChunkType::TRNS, vec![64]).unwrap();
        let idx_stream = DecompressedIdatStream {
            raw_bytes: vec![0, 0, 1],
            truncated: false,
            color_type: ColorType::Indexed,
            bit_depth: 8,
        };
        let idx_img =
            render_dimension_alignment_preview(&idx_stream, &idx_doc, 2, 1, 1280).unwrap();
        assert_eq!(idx_img.get_pixel(0, 0), Some([255, 0, 0, 64]));
        assert_eq!(idx_img.get_pixel(1, 0), Some([0, 255, 0, 255]));

        let ga_stream = DecompressedIdatStream {
            raw_bytes: vec![0, 123, 200, 45, 0],
            truncated: false,
            color_type: ColorType::GrayscaleAlpha,
            bit_depth: 8,
        };
        let ga_img =
            render_dimension_alignment_preview(&ga_stream, &dummy_doc, 2, 1, 1280).unwrap();
        assert_eq!(ga_img.get_pixel(0, 0), Some([123, 123, 123, 200]));
        assert_eq!(ga_img.get_pixel(1, 0), Some([45, 45, 45, 0]));
    }

    #[test]
    fn engine_f_uncrushes_apple_cgbi_grayscale_alpha_16bit() {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        let ihdr = IhdrInfo {
            width: 3,
            height: 1,
            bit_depth: 16,
            color_type: ColorType::GrayscaleAlpha,
            compression: 0,
            filter: 0,
            interlace: 0,
        };

        // Original un-premultiplied 16-bit GrayscaleAlpha pixels:
        // px0: g=50000, a=65535 (opaque) -> premult g=50000
        // px1: g=40000, a=32768 (~50%)  -> premult g=(40000*32768 + 32767)/65535 = 20000
        // px2: g=12345, a=0     (trans) -> premult g=0 (or nonzero junk -> cleared to 0)
        let mut raw_crushed = vec![0u8]; // Filter None
        for (g, a) in [(50000u16, 65535u16), (20000u16, 32768u16), (999u16, 0u16)] {
            raw_crushed.extend_from_slice(&g.to_be_bytes());
            raw_crushed.extend_from_slice(&a.to_be_bytes());
        }
        let mut deflater = DeflateEncoder::new(Vec::new(), Compression::default());
        deflater.write_all(&raw_crushed).unwrap();
        let crushed_idat = deflater.finish().unwrap();

        let mut cgbi_doc = PngDocument::new_empty();
        cgbi_doc
            .insert_chunk(0, ChunkType::CGBI, vec![0x50, 0x00, 0x20, 0x02])
            .unwrap();
        cgbi_doc
            .insert_chunk(1, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        cgbi_doc
            .insert_chunk(2, ChunkType::IDAT, crushed_idat)
            .unwrap();
        cgbi_doc.insert_chunk(3, ChunkType::IEND, Vec::new()).unwrap();

        let uncrushed = uncrush_cgbi_png(&cgbi_doc).unwrap();
        assert!(uncrushed.first_chunk(ChunkType::CGBI).is_none());
        let dec =
            crate::decoder::decode_document(&uncrushed, &crate::types::PreviewOptions::default())
                .unwrap();
        let ns = dec.native_samples.as_ref().unwrap();
        assert_eq!(ns.pixel_samples(0, 0), Some(&[50000u16, 65535u16][..]));
        let px1 = ns.pixel_samples(1, 0).unwrap();
        assert!(
            px1[0].abs_diff(40000) <= 1,
            "expected de-premultiplied gray ~40000, got {}",
            px1[0]
        );
        assert_eq!(px1[1], 32768);
        assert_eq!(ns.pixel_samples(2, 0), Some(&[0u16, 0u16][..]));
    }
}
