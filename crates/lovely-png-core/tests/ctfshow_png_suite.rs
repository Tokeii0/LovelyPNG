//! Comprehensive, strictly read-only **20/20 Real CTFshow PNG Benchmark Integration Test Suite**.
//!
//! Covers all 20 real PNG challenges in `ctf_challenges/ctfshow/` across 9 forensic groups:
//! - Group A (4): Intact-CRC tampered dimensions (`misc25`, `misc26`, `misc32`, `misc33`)
//! - Group B (1): Valid-recalculated-CRC tampered dimensions (`misc34`)
//! - Group C (1): APNG outlier flash frames (`misc38`)
//! - Group D (1): Standard row-major RGB LSB (`misc53`)
//! - Group E (4): Unused `IDAT` post-zlib streams + non-empty `IEND` (`misc12`, `misc13`, `misc16`, `misc17`)
//! - Group F (3): Chunk side-channel stego + repair preservation guard (`misc42`, `misc43`, `misc44`)
//! - Group G (3): Advanced `zsteg` deep LSB + sparse bitmask + embedded ZIP (`misc54`, `misc55`, `misc56`)
//! - Group H (2): APNG metadata stego — `fcTL` delays & `(x_offset, y_offset)` scatter (`misc40`, `misc47`)
//! - Group I (1): Decoded pixel-buffer signature carving in BMP layout (`misc45`)
//!
//! **Strict Read-Only Guarantee**:
//! - Every challenge is loaded solely via `std::fs::read(...)` and ZIP archives are inflated
//!   purely in-memory (`method 0` Stored + `method 8` Deflate). Zero files are ever created,
//!   modified, or extracted onto disk.
//! - Portable CI builds without `ctf_challenges/ctfshow` skip gracefully so `cargo test` stays green.

use flate2::read::DeflateDecoder;
use lovely_png_core::apng::{
    analyze_apng_forensics, decode_apng_frames, render_apng_offset_plot,
};
use lovely_png_core::carving::{
    carve_pixel_buffer_signatures, scan_chunk_metadata_stego, scan_idat_unused_and_iend,
    CarvedKind, ChunkStegoKind,
};
use lovely_png_core::decoder::decode_document;
use lovely_png_core::forensics::{
    render_subtle_diff_overlay, scan_lsb_stego, scan_zsteg_deep, ZstegPayloadKind, ZstegScanOrder,
};
use lovely_png_core::repair::{
    auto_repair_png, diagnose_png_repair, CandidateSource, RepairIssueKind,
};
use lovely_png_core::types::{
    ChunkType, PngDocument, PreviewOptions, ValidationSeverity,
};
use lovely_png_core::validator::validate_document;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::Instant;

// ---------------------------------------------------------------------------
// Strictly Read-Only Dataset Path & Pure In-Memory ZIP Reader
// ---------------------------------------------------------------------------

fn ctfshow_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("crates dir")
        .parent()
        .expect("workspace root")
        .join("ctf_challenges")
        .join("ctfshow")
}

fn read_u16_le(buf: &[u8], offset: usize) -> Result<u16, String> {
    let bytes: [u8; 2] = buf
        .get(offset..offset + 2)
        .ok_or_else(|| format!("unexpected EOF reading u16 at offset {offset}"))?
        .try_into()
        .map_err(|_| "u16 slice error".to_string())?;
    Ok(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], offset: usize) -> Result<u32, String> {
    let bytes: [u8; 4] = buf
        .get(offset..offset + 4)
        .ok_or_else(|| format!("unexpected EOF reading u32 at offset {offset}"))?
        .try_into()
        .map_err(|_| "u32 slice error".to_string())?;
    Ok(u32::from_le_bytes(bytes))
}

/// Pure in-memory ZIP reader supporting Method 0 (Stored) and Method 8 (Deflate).
/// Parses EOCD + Central Directory + Local File Header and verifies CRC-32 without writing
/// any temporary files to disk.
fn extract_first_png_from_zip_bytes(zip_bytes: &[u8]) -> Result<(String, Vec<u8>), String> {
    if zip_bytes.len() < 22 {
        return Err("ZIP buffer shorter than 22-byte EOCD".to_string());
    }

    // Locate End of Central Directory (PK\x05\x06) scanning backwards within the max comment window.
    let search_start = zip_bytes.len().saturating_sub(22 + 65_535);
    let mut eocd_pos = None;
    for pos in (search_start..=zip_bytes.len() - 22).rev() {
        if &zip_bytes[pos..pos + 4] == b"PK\x05\x06" {
            let comment_len = read_u16_le(zip_bytes, pos + 20)? as usize;
            if pos + 22 + comment_len == zip_bytes.len() {
                eocd_pos = Some(pos);
                break;
            }
        }
    }
    let eocd = eocd_pos.ok_or_else(|| "ZIP End of Central Directory not found".to_string())?;

    let entry_count = read_u16_le(zip_bytes, eocd + 10)? as usize;
    let cd_size = read_u32_le(zip_bytes, eocd + 12)? as usize;
    let cd_offset = read_u32_le(zip_bytes, eocd + 16)? as usize;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .filter(|&end| end <= zip_bytes.len())
        .ok_or_else(|| "ZIP Central Directory bounds exceed buffer".to_string())?;

    let mut cursor = cd_offset;
    for _ in 0..entry_count {
        if cursor + 46 > cd_end {
            return Err("truncated Central Directory header".to_string());
        }
        if &zip_bytes[cursor..cursor + 4] != b"PK\x01\x02" {
            return Err(format!("invalid Central Directory magic at {cursor}"));
        }

        let method = read_u16_le(zip_bytes, cursor + 10)?;
        let expected_crc = read_u32_le(zip_bytes, cursor + 16)?;
        let comp_size = read_u32_le(zip_bytes, cursor + 20)? as usize;
        let uncomp_size = read_u32_le(zip_bytes, cursor + 24)? as usize;
        let name_len = read_u16_le(zip_bytes, cursor + 28)? as usize;
        let extra_len = read_u16_le(zip_bytes, cursor + 30)? as usize;
        let comment_len = read_u16_le(zip_bytes, cursor + 32)? as usize;
        let local_offset = read_u32_le(zip_bytes, cursor + 42)? as usize;

        let name_start = cursor + 46;
        let name_end = name_start + name_len;
        if name_end + extra_len + comment_len > cd_end {
            return Err("Central Directory entry overflows directory".to_string());
        }
        let name = String::from_utf8_lossy(&zip_bytes[name_start..name_end]).into_owned();
        cursor = name_end + extra_len + comment_len;

        if name.starts_with("__MACOSX/") || !name.to_ascii_lowercase().ends_with(".png") {
            continue;
        }

        // Parse Local File Header (PK\x03\x04) to find exact payload offset.
        if local_offset + 30 > zip_bytes.len()
            || &zip_bytes[local_offset..local_offset + 4] != b"PK\x03\x04"
        {
            return Err(format!(
                "invalid Local File Header for '{name}' at {local_offset}"
            ));
        }
        let lfh_name_len = read_u16_le(zip_bytes, local_offset + 26)? as usize;
        let lfh_extra_len = read_u16_le(zip_bytes, local_offset + 28)? as usize;
        let data_start = local_offset + 30 + lfh_name_len + lfh_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .filter(|&end| end <= zip_bytes.len())
            .ok_or_else(|| format!("compressed stream for '{name}' exceeds ZIP bounds"))?;
        let compressed = &zip_bytes[data_start..data_end];

        let inflated = match method {
            0 => compressed.to_vec(),
            8 => {
                let mut decoder = DeflateDecoder::new(compressed);
                let mut out = Vec::with_capacity(uncomp_size);
                decoder
                    .read_to_end(&mut out)
                    .map_err(|e| format!("deflate inflate failed for '{name}': {e}"))?;
                out
            }
            other => {
                return Err(format!(
                    "unsupported ZIP compression method {other} for '{name}'"
                ));
            }
        };

        if inflated.len() != uncomp_size {
            return Err(format!(
                "uncompressed size mismatch for '{name}': got {}, expected {uncomp_size}",
                inflated.len()
            ));
        }
        let actual_crc = crc32fast::hash(&inflated);
        if actual_crc != expected_crc {
            return Err(format!(
                "ZIP CRC-32 mismatch for '{name}': got 0x{actual_crc:08X}, expected 0x{expected_crc:08X}"
            ));
        }

        return Ok((name, inflated));
    }

    Err("no .png entry found inside ZIP archive".to_string())
}

/// Loads a CTFshow PNG entry strictly read-only into memory.
/// Returns `None` if the local `ctf_challenges/ctfshow` directory does not exist (portable CI skip).
fn load_ctfshow_zip_png(zip_filename: &str) -> Option<Vec<u8>> {
    let dir = ctfshow_dir();
    if !dir.exists() {
        eprintln!(
            "[SKIP] {} not found — skipping local CTFshow benchmark ({zip_filename})",
            dir.display()
        );
        return None;
    }
    let path = dir.join(zip_filename);
    let zip_bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    let (_entry_name, png_bytes) = extract_first_png_from_zip_bytes(&zip_bytes)
        .unwrap_or_else(|e| panic!("failed to read in-memory ZIP {}: {e}", path.display()));
    Some(png_bytes)
}

/// Loads a standalone CTFshow PNG file strictly read-only into memory.
/// Returns `None` if the local `ctf_challenges/ctfshow` directory does not exist (portable CI skip).
fn load_ctfshow_raw_png(png_filename: &str) -> Option<Vec<u8>> {
    let dir = ctfshow_dir();
    if !dir.exists() {
        eprintln!(
            "[SKIP] {} not found — skipping local CTFshow benchmark ({png_filename})",
            dir.display()
        );
        return None;
    }
    let path = dir.join(png_filename);
    let png_bytes = std::fs::read(&path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", path.display()));
    Some(png_bytes)
}

fn count_validation_errors(doc: &PngDocument) -> usize {
    validate_document(doc)
        .into_iter()
        .filter(|issue| issue.severity == ValidationSeverity::Error)
        .count()
}

fn assert_openable_png_with_dims(png_bytes: &[u8], expected_w: u32, expected_h: u32, label: &str) {
    let inner_doc = PngDocument::from_bytes(png_bytes)
        .unwrap_or_else(|e| panic!("{label}: failed to parse carved PNG: {e}"));
    let inner_ihdr = inner_doc
        .parse_ihdr()
        .unwrap_or_else(|| panic!("{label}: carved PNG missing IHDR"));
    assert_eq!(
        (inner_ihdr.width, inner_ihdr.height),
        (expected_w, expected_h),
        "{label}: unexpected carved PNG dimensions"
    );
    assert_eq!(
        count_validation_errors(&inner_doc),
        0,
        "{label}: carved PNG must have 0 validation errors"
    );
    let decoded = decode_document(&inner_doc, &PreviewOptions::default())
        .unwrap_or_else(|e| panic!("{label}: failed to decode carved PNG: {e}"));
    assert_eq!(
        (decoded.image.width, decoded.image.height),
        (expected_w, expected_h),
        "{label}: decoded carved PNG dimensions mismatch"
    );
    assert!(
        decoded.warnings.is_empty(),
        "{label}: carved PNG decoded with warnings: {:?}",
        decoded.warnings
    );
}

// ---------------------------------------------------------------------------
// Group A — Intact-CRC Tampered Dimensions (4/4): misc25, misc26, misc32, misc33
// ---------------------------------------------------------------------------

fn verify_intact_crc_dimension_repair(
    zip_filename: &str,
    expected_w: u32,
    expected_h: u32,
) {
    let Some(raw) = load_ctfshow_zip_png(zip_filename) else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse PNG");
    let ihdr_chunk = doc.first_chunk(ChunkType::IHDR).expect("IHDR present");
    assert!(
        !ihdr_chunk.crc_valid,
        "{zip_filename}: expected tampered IHDR with original intact CRC mismatch"
    );

    let diag = diagnose_png_repair(Some(&raw), &doc);
    assert!(
        diag.issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TamperedDimensions),
        "{zip_filename}: diagnose_png_repair must flag TamperedDimensions"
    );
    let top = diag
        .top_dimension_candidate
        .as_ref()
        .expect("top dimension candidate");
    assert_eq!(top.source, CandidateSource::CrcBruteForce);
    assert_eq!((top.width, top.height), (expected_w, expected_h));

    let repaired = auto_repair_png(Some(&raw), &doc).expect("auto_repair_png");
    assert_eq!(
        repaired.remaining_errors, 0,
        "{zip_filename}: auto_repair_png must leave 0 remaining errors"
    );
    assert_eq!(
        count_validation_errors(&repaired.repaired_doc),
        0,
        "{zip_filename}: repaired document must pass validation with 0 errors"
    );
    let fixed_ihdr = repaired.repaired_doc.parse_ihdr().expect("repaired IHDR");
    assert_eq!(
        (fixed_ihdr.width, fixed_ihdr.height),
        (expected_w, expected_h),
        "{zip_filename}: repaired IHDR dimensions mismatch"
    );

    let decoded = decode_document(&repaired.repaired_doc, &PreviewOptions::default())
        .expect("clean decode after repair");
    assert_eq!((decoded.image.width, decoded.image.height), (expected_w, expected_h));
    assert!(
        decoded.warnings.is_empty(),
        "{zip_filename}: unexpected decode warnings after repair: {:?}",
        decoded.warnings
    );

    println!(
        "[Group A] {zip_filename}: repaired -> {}x{} (0x{:x}x0x{:x}), 0 errors ({:.2}ms)",
        expected_w,
        expected_h,
        expected_w,
        expected_h,
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_01_group_a_misc25_intact_crc_height_250() {
    verify_intact_crc_dimension_repair("misc25.zip", 900, 250);
}

#[test]
fn ctfshow_02_group_a_misc26_intact_crc_height_606_hex_0x25e() {
    assert_eq!(606u32, 0x25e);
    verify_intact_crc_dimension_repair("misc26.zip", 900, 606);
}

#[test]
fn ctfshow_03_group_a_misc32_intact_crc_width_1044() {
    verify_intact_crc_dimension_repair("misc32.zip", 1044, 150);
}

#[test]
fn ctfshow_04_group_a_misc33_intact_crc_dims_978x142() {
    verify_intact_crc_dimension_repair("misc33.zip", 978, 142);
}

// ---------------------------------------------------------------------------
// Group B — Valid-Recalculated-CRC Tampered Dimensions (1/1): misc34
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_05_group_b_misc34_recalculated_crc_dims_1123x173() {
    let Some(raw) = load_ctfshow_zip_png("misc34.zip") else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc34.png");
    let ihdr_chunk = doc.first_chunk(ChunkType::IHDR).expect("IHDR present");
    assert!(
        ihdr_chunk.crc_valid,
        "misc34.png must have a valid recalculated IHDR CRC"
    );

    let diag = diagnose_png_repair(Some(&raw), &doc);
    assert!(
        diag.issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TamperedDimensions),
        "misc34.png: diagnose_png_repair must flag TamperedDimensions even when CRC is valid"
    );
    let top = diag
        .top_dimension_candidate
        .as_ref()
        .expect("misc34 top dimension candidate");
    assert_eq!(top.source, CandidateSource::IdatExactFactor);
    assert_eq!((top.width, top.height), (1123, 173));

    let repaired = auto_repair_png(Some(&raw), &doc).expect("auto_repair_png misc34");
    assert_eq!(repaired.remaining_errors, 0);
    assert_eq!(count_validation_errors(&repaired.repaired_doc), 0);
    let fixed_ihdr = repaired.repaired_doc.parse_ihdr().expect("repaired IHDR");
    assert_eq!((fixed_ihdr.width, fixed_ihdr.height), (1123, 173));

    let decoded = decode_document(&repaired.repaired_doc, &PreviewOptions::default())
        .expect("decode repaired misc34");
    assert_eq!((decoded.image.width, decoded.image.height), (1123, 173));
    assert!(
        decoded.warnings.is_empty(),
        "misc34 decode warnings: {:?}",
        decoded.warnings
    );

    println!(
        "[Group B] misc34.zip: valid-CRC IDAT solver -> 1123x173, 0 errors ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group C — APNG Flash Frames (1/1): misc38
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_06_group_c_misc38_apng_flash_frames_and_decode() {
    let Some(raw) = load_ctfshow_zip_png("misc38.zip") else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc38.png");

    let report = analyze_apng_forensics(&doc).expect("misc38 must be recognized as APNG");
    assert_eq!(report.frame_count, 44);
    assert_eq!(report.median_delay_ms, 20);
    assert!(report.has_any_finding());

    let outlier_indices: Vec<usize> = report
        .outlier_flash_frames
        .iter()
        .map(|f| f.frame_index)
        .collect();
    assert_eq!(
        outlier_indices,
        vec![8, 16, 35, 39],
        "misc38 must spot exact 4 flash frames"
    );
    assert!(
        report.outlier_flash_frames.iter().all(|f| f.delay_ms == 1),
        "all 4 misc38 flash frames must have 1ms delay"
    );
    assert!(report.decoded_delay_num_ascii.is_none());
    assert!(!report.has_varying_offsets);

    let frames = decode_apng_frames(&doc).expect("decode all 44 APNG frames of misc38");
    assert_eq!(frames.len(), 44);
    let ihdr = doc.parse_ihdr().expect("misc38 IHDR");
    for (idx, (frame_buf, _delay_ms)) in frames.iter().enumerate() {
        assert_eq!(
            (frame_buf.width, frame_buf.height),
            (ihdr.width, ihdr.height),
            "frame #{idx} canvas size mismatch"
        );
        assert_eq!(
            frame_buf.pixels.len(),
            (ihdr.width * ihdr.height * 4) as usize
        );
    }

    println!(
        "[Group C] misc38.zip: 44 frames decoded, flash frames={:?} ({:.2}ms)",
        outlier_indices,
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group D — Standard RGB LSB (1/1): misc53
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_07_group_d_misc53_standard_rgb_lsb() {
    let Some(raw) = load_ctfshow_raw_png("misc53.png") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{69830d5a3a3b5006f7b11193e9bc22a2}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc53.png");
    let decoded = decode_document(&doc, &PreviewOptions::default()).expect("decode misc53.png");

    let lsb_findings = scan_lsb_stego(&decoded.image);
    assert!(
        lsb_findings
            .iter()
            .any(|f| f.suspicious && f.ascii_preview.contains(EXPECTED_FLAG)),
        "scan_lsb_stego must extract {EXPECTED_FLAG}, got: {lsb_findings:?}"
    );

    let zsteg_findings = scan_zsteg_deep(&decoded.image, decoded.palette_indices.as_deref());
    assert!(
        zsteg_findings.iter().any(|f| {
            f.payload_kind == ZstegPayloadKind::FlagText && f.preview.contains(EXPECTED_FLAG)
        }),
        "scan_zsteg_deep must extract {EXPECTED_FLAG}, got: {zsteg_findings:?}"
    );

    println!(
        "[Group D] misc53.png: LSB + zsteg extracted {EXPECTED_FLAG} ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group E — Unused IDAT Post-Zlib + Non-Empty IEND (4/4): misc12, 13, 16, 17
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_08_group_e_misc12_unused_idat_reconstructs_inner_png() {
    let Some(raw) = load_ctfshow_zip_png("misc12.zip") else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc12.png");
    let report = scan_idat_unused_and_iend(&doc);

    assert!(
        report.unused_bytes_len > 0,
        "misc12 must report unused post-zlib IDAT bytes"
    );
    assert!(report.first_unused_idat_index.is_some());

    let inner_png = report
        .artifacts
        .iter()
        .find_map(|a| a.openable_png.as_deref())
        .expect("misc12 must reconstruct an openable inner PNG");
    assert_openable_png_with_dims(inner_png, 900, 150, "misc12 inner PNG");

    println!(
        "[Group E] misc12.zip: {}B unused IDAT -> openable 900x150 PNG ({}B) ({:.2}ms)",
        report.unused_bytes_len,
        inner_png.len(),
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_09_group_e_misc13_iend_offset_hint_and_stride2_flag() {
    let Some(raw) = load_ctfshow_zip_png("misc13.zip") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{ae6e3ea48f518b7e42d7de6f412f839a}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc13.png");
    let report = scan_idat_unused_and_iend(&doc);

    assert!(report.unused_bytes_len > 0);
    assert_eq!(report.iend_payload_len, 2);
    assert_eq!(
        report.iend_offset_hint,
        Some(3553),
        "misc13 non-empty IEND payload 0x0DE1 must report file offset hint 3553"
    );

    let found_in_iend_preview = report
        .iend_offset_preview
        .as_deref()
        .is_some_and(|p| p.contains(EXPECTED_FLAG));
    let found_in_stride = report
        .stride_hits
        .iter()
        .any(|(_, hit)| hit.contains(EXPECTED_FLAG));
    let found_in_artifacts = report
        .artifacts
        .iter()
        .any(|a| a.preview.contains(EXPECTED_FLAG));

    assert!(
        found_in_iend_preview || found_in_stride || found_in_artifacts,
        "misc13 must extract {EXPECTED_FLAG}; iend_preview={:?}, stride_hits={:?}",
        report.iend_offset_preview,
        report.stride_hits
    );

    println!(
        "[Group E] misc13.zip: IEND offset hint=3553, extracted {EXPECTED_FLAG} ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_10_group_e_misc16_unused_idat_lzma_flag() {
    let Some(raw) = load_ctfshow_zip_png("misc16.zip") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{a7e32f131c011290a62476ae77190b52}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc16.png");
    let report = scan_idat_unused_and_iend(&doc);

    assert!(report.unused_bytes_len > 0);
    let lzma_art = report
        .artifacts
        .iter()
        .find(|a| a.kind == CarvedKind::LzmaArchive)
        .expect("misc16 must carve an LZMA archive from unused IDAT bytes");
    let text = String::from_utf8_lossy(&lzma_art.data);
    assert!(
        text.contains(EXPECTED_FLAG) || lzma_art.preview.contains(EXPECTED_FLAG),
        "misc16 LZMA payload must contain {EXPECTED_FLAG}, preview={:?}",
        lzma_art.preview
    );

    println!(
        "[Group E] misc16.zip: {}B unused IDAT -> LZMA extracted {EXPECTED_FLAG} ({:.2}ms)",
        report.unused_bytes_len,
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_11_group_e_misc17_unused_idat_bzip2_inner_png() {
    let Some(raw) = load_ctfshow_zip_png("misc17.zip") else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc17.png");
    let report = scan_idat_unused_and_iend(&doc);

    assert!(report.unused_bytes_len > 0);
    let bz2_art = report
        .artifacts
        .iter()
        .find(|a| a.kind == CarvedKind::Bzip2Archive)
        .expect("misc17 must carve a BZip2 archive from unused IDAT bytes");
    let inner_png = bz2_art
        .openable_png
        .as_deref()
        .expect("misc17 BZip2 archive must yield an openable inner PNG");
    assert_openable_png_with_dims(inner_png, 900, 150, "misc17 BZip2 inner PNG");

    println!(
        "[Group E] misc17.zip: {}B unused IDAT -> BZip2 openable 900x150 PNG ({}B) ({:.2}ms)",
        report.unused_bytes_len,
        inner_png.len(),
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group F — Chunk Side-Channel Stego + Preservation Guard (3/3): misc42, 43, 44
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_12_group_f_misc42_idat_lengths_stego() {
    let Some(raw) = load_ctfshow_zip_png("misc42.zip") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{078cbd0f9c8d3f2158e70529f8913c65}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc42.png");
    let findings = scan_chunk_metadata_stego(&doc);

    assert!(
        findings.iter().any(|f| {
            f.kind == ChunkStegoKind::IdatLengthsAscii && f.decoded_text.contains(EXPECTED_FLAG)
        }),
        "misc42 must decode {EXPECTED_FLAG} from IDAT lengths, got: {findings:?}"
    );

    println!(
        "[Group F] misc42.zip: IDAT lengths extracted {EXPECTED_FLAG} ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_13_group_f_misc43_bad_idat_crc_stego_and_preservation_guard() {
    let Some(raw) = load_ctfshow_zip_png("misc43.zip") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{6eb2589ffff5e390fe6b87504dbc0892}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc43.png");

    let findings = scan_chunk_metadata_stego(&doc);
    assert!(
        findings.iter().any(|f| {
            f.kind == ChunkStegoKind::IdatCrcBytesAscii && f.decoded_text.contains(EXPECTED_FLAG)
        }),
        "misc43 must decode {EXPECTED_FLAG} from bad IDAT CRCs, got: {findings:?}"
    );

    let diag = diagnose_png_repair(Some(&raw), &doc);
    let stego_issue = diag
        .issues
        .iter()
        .find(|i| i.kind == RepairIssueKind::ChunkSideChannelStego)
        .expect("misc43 diagnose_png_repair must flag ChunkSideChannelStego");
    assert!(
        !stego_issue.auto_fixable,
        "ChunkSideChannelStego warning must not be blindly auto-overwritten"
    );

    // Preservation guard: auto_repair_png MUST preserve the CRC-encoded flag!
    let repaired = auto_repair_png(Some(&raw), &doc).expect("auto_repair_png misc43");
    let after_findings = scan_chunk_metadata_stego(&repaired.repaired_doc);
    assert!(
        after_findings.iter().any(|f| {
            f.kind == ChunkStegoKind::IdatCrcBytesAscii && f.decoded_text.contains(EXPECTED_FLAG)
        }),
        "auto_repair_png MUST preserve misc43 CRC-encoded flag, got: {after_findings:?}"
    );

    println!(
        "[Group F] misc43.zip: bad IDAT CRCs -> {EXPECTED_FLAG} + preservation guard OK ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_14_group_f_misc44_crc_validity_bits_preservation_and_zero_lsb_fp() {
    let Some(raw) = load_ctfshow_zip_png("misc44.zip") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{cc1af32bf96308fc1263231be783f69e}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc44.png");

    let findings = scan_chunk_metadata_stego(&doc);
    assert!(
        findings.iter().any(|f| {
            f.kind == ChunkStegoKind::IdatCrcValidityBits && f.decoded_text.contains(EXPECTED_FLAG)
        }),
        "misc44 must decode {EXPECTED_FLAG} from CRC validity bits, got: {findings:?}"
    );

    let diag = diagnose_png_repair(Some(&raw), &doc);
    assert!(
        diag.issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ChunkSideChannelStego),
        "misc44 diagnose_png_repair must flag ChunkSideChannelStego"
    );

    // Preservation guard: auto_repair_png MUST preserve the CRC-validity-encoded flag!
    let repaired = auto_repair_png(Some(&raw), &doc).expect("auto_repair_png misc44");
    let after_findings = scan_chunk_metadata_stego(&repaired.repaired_doc);
    assert!(
        after_findings.iter().any(|f| {
            f.kind == ChunkStegoKind::IdatCrcValidityBits && f.decoded_text.contains(EXPECTED_FLAG)
        }),
        "auto_repair_png MUST preserve misc44 CRC-validity flag, got: {after_findings:?}"
    );

    // False-positive guard on noisy image: both scan_lsb_stego and scan_zsteg_deep report 0 FPs!
    let decoded = decode_document(&doc, &PreviewOptions::default()).expect("decode misc44.png");
    let lsb_suspicious: Vec<_> = scan_lsb_stego(&decoded.image)
        .into_iter()
        .filter(|f| f.suspicious)
        .collect();
    assert!(
        lsb_suspicious.is_empty(),
        "misc44 scan_lsb_stego must report 0 false positives, got: {lsb_suspicious:?}"
    );

    let zsteg_findings = scan_zsteg_deep(&decoded.image, decoded.palette_indices.as_deref());
    assert!(
        zsteg_findings.is_empty(),
        "misc44 scan_zsteg_deep must report 0 false positives, got: {zsteg_findings:?}"
    );

    println!(
        "[Group F] misc44.zip: CRC validity bits -> {EXPECTED_FLAG} + preservation OK + 0 LSB/zsteg FPs ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group G — Advanced zsteg Deep LSB (3/3): misc54, misc55, misc56
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_15_group_g_misc54_zsteg_col_major_abg() {
    let Some(raw) = load_ctfshow_raw_png("misc54.png") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{b1f8ab24b8ca223d0affbf372ba0e4fa}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc54.png");
    let decoded = decode_document(&doc, &PreviewOptions::default()).expect("decode misc54.png");

    let findings = scan_zsteg_deep(&decoded.image, decoded.palette_indices.as_deref());
    assert!(
        findings.iter().any(|f| {
            f.payload_kind == ZstegPayloadKind::FlagText
                && f.scan_order == ZstegScanOrder::Yx
                && f.preview.contains(EXPECTED_FLAG)
        }),
        "misc54 scan_zsteg_deep must extract {EXPECTED_FLAG} via yx scan, got: {findings:?}"
    );

    println!(
        "[Group G] misc54.png: zsteg deep extracted {EXPECTED_FLAG} ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_16_group_g_misc55_zsteg_embedded_zip_and_subtle_diff() {
    let Some(raw) = load_ctfshow_raw_png("misc55.png") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{daf256838e19a19d9e7b0a69642ad5ee}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc55.png");
    let decoded = decode_document(&doc, &PreviewOptions::default()).expect("decode misc55.png");

    let findings = scan_zsteg_deep(&decoded.image, decoded.palette_indices.as_deref());
    let zip_finding = findings
        .iter()
        .find(|f| f.payload_kind == ZstegPayloadKind::ZipArchive)
        .expect("misc55 scan_zsteg_deep must carve an embedded ZIP archive");
    assert_eq!(zip_finding.scan_order, ZstegScanOrder::YxBottomUp);
    assert!(
        zip_finding
            .carved_bytes
            .as_deref()
            .is_some_and(|b| b.starts_with(b"PK\x03\x04")),
        "misc55 carved ZIP must start with PK\\x03\\x04"
    );
    let flag_entry = zip_finding
        .zip_entries
        .iter()
        .find(|(name, _)| name == "旗子")
        .unwrap_or_else(|| {
            panic!(
                "misc55 carved ZIP must contain UTF-8 entry '旗子', got: {:?}",
                zip_finding
                    .zip_entries
                    .iter()
                    .map(|(n, _)| n.as_str())
                    .collect::<Vec<_>>()
            )
        });
    let entry_text = String::from_utf8_lossy(&flag_entry.1);
    assert!(
        entry_text.contains(EXPECTED_FLAG),
        "misc55 ZIP entry '旗子' must contain {EXPECTED_FLAG}, got: {entry_text:?}"
    );

    let overlay = render_subtle_diff_overlay(&decoded.image);
    assert_eq!(
        (overlay.width, overlay.height),
        (decoded.image.width, decoded.image.height)
    );
    assert_eq!(
        overlay.pixels.len(),
        (decoded.image.width * decoded.image.height * 4) as usize
    );
    assert_ne!(
        overlay.pixels, decoded.image.pixels,
        "subtle-diff overlay must visibly highlight near-dominant stego pixels"
    );

    println!(
        "[Group G] misc55.png: zsteg carved ZIP ('旗子' -> {EXPECTED_FLAG}) + subtle-diff OK ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_17_group_g_misc56_zsteg_sparse_bitmask_4_2_1() {
    let Some(raw) = load_ctfshow_raw_png("misc56.png") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{1b30c28a5fca6cec5886b1d2cc8b1263}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc56.png");
    let decoded = decode_document(&doc, &PreviewOptions::default()).expect("decode misc56.png");

    let findings = scan_zsteg_deep(&decoded.image, decoded.palette_indices.as_deref());
    let hit = findings
        .iter()
        .find(|f| {
            f.payload_kind == ZstegPayloadKind::FlagText && f.preview.contains(EXPECTED_FLAG)
        })
        .unwrap_or_else(|| {
            panic!("misc56 scan_zsteg_deep must extract {EXPECTED_FLAG}, got: {findings:?}")
        });
    assert!(
        hit.bit_spec.contains("4,2,1") || hit.label.contains("4,2,1"),
        "misc56 finding must reflect auto-detected sparse bitmask [4,2,1], got bit_spec={:?}, label={:?}",
        hit.bit_spec,
        hit.label
    );

    println!(
        "[Group G] misc56.png: zsteg sparse bitmask {} -> {EXPECTED_FLAG} ({:.2}ms)",
        hit.bit_spec,
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group H — APNG Forensics (2/2): misc40, misc47
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_18_group_h_misc40_apng_fctl_delay_num_stego() {
    let Some(raw) = load_ctfshow_zip_png("misc40.zip") else {
        return;
    };
    const EXPECTED_FLAG: &str = "ctfshow{95ca0297dff0f6b1bdaca394a6fcb95b}";
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc40.png");

    let report = analyze_apng_forensics(&doc).expect("misc40 must be recognized as APNG");
    assert_eq!(report.frame_count, 68);
    assert!(report.has_any_finding());
    let decoded_text = report
        .decoded_delay_num_ascii
        .as_deref()
        .expect("misc40 must decode fcTL.delay_num text");
    assert!(
        decoded_text.contains(EXPECTED_FLAG),
        "misc40 fcTL.delay_num must contain {EXPECTED_FLAG}, got: {decoded_text:?}"
    );

    println!(
        "[Group H] misc40.zip: 68 frames fcTL.delay_num -> {EXPECTED_FLAG} ({:.2}ms)",
        start.elapsed().as_secs_f64() * 1000.0
    );
}

#[test]
fn ctfshow_19_group_h_misc47_apng_varying_offsets_scatter_plot() {
    let Some(raw) = load_ctfshow_zip_png("misc47.zip") else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc47.png");
    let ihdr = doc.parse_ihdr().expect("misc47 IHDR");

    let report = analyze_apng_forensics(&doc).expect("misc47 must be recognized as APNG");
    assert_eq!(report.frame_count, 563);
    assert!(report.has_any_finding());
    assert!(
        report.has_varying_offsets,
        "misc47 must detect has_varying_offsets == true"
    );
    assert_eq!(report.offset_points.len(), 563);
    let (min_x, min_y, max_x, max_y) = report
        .offset_bounds
        .expect("misc47 must compute offset_bounds");
    assert!(max_x > min_x && max_y > min_y);

    let plot = render_apng_offset_plot(&report, ihdr.width, ihdr.height, true);
    assert!(plot.width >= 100 && plot.height >= 40);
    assert_eq!(plot.pixels.len(), (plot.width * plot.height * 4) as usize);

    // Verify the rendered scatter plot contains background, sky-cyan halo, and white core pixels.
    let mut bg_pixels = 0usize;
    let mut halo_pixels = 0usize;
    let mut core_pixels = 0usize;
    for px in plot.pixels.chunks_exact(4) {
        match px {
            [0x0F, 0x14, 0x20, 0xFF] => bg_pixels += 1,
            [0x38, 0xBD, 0xF8, 0xFF] => halo_pixels += 1,
            [0xFF, 0xFF, 0xFF, 0xFF] => core_pixels += 1,
            _ => {}
        }
    }
    assert!(bg_pixels > 0, "scatter plot must have dark slate background");
    assert!(halo_pixels > 0, "scatter plot must render sky-cyan halos");
    assert!(
        core_pixels >= 100,
        "scatter plot must render crisp white marker cores, got {core_pixels}"
    );

    println!(
        "[Group H] misc47.zip: 563 frames varying offsets -> {}x{} scatter plot (cores={core_pixels}, halos={halo_pixels}) ({:.2}ms)",
        plot.width,
        plot.height,
        start.elapsed().as_secs_f64() * 1000.0
    );
}

// ---------------------------------------------------------------------------
// Group I — Decoded Pixel-Buffer Carving (1/1): misc45
// ---------------------------------------------------------------------------

#[test]
fn ctfshow_20_group_i_misc45_pixel_buffer_bmp_gzip_inner_png() {
    let Some(raw) = load_ctfshow_zip_png("misc45.zip") else {
        return;
    };
    let start = Instant::now();
    let doc = PngDocument::from_bytes(&raw).expect("parse misc45.png");
    let decoded = decode_document(&doc, &PreviewOptions::default()).expect("decode misc45.png");

    let carved = carve_pixel_buffer_signatures(&decoded.image);
    let gz_art = carved
        .iter()
        .find(|a| a.kind == CarvedKind::GzipArchive && a.openable_png.is_some())
        .unwrap_or_else(|| {
            panic!("misc45 must carve BMP-embedded GZIP yielding an openable PNG, got: {carved:?}")
        });
    let inner_png = gz_art
        .openable_png
        .as_deref()
        .expect("misc45 GZIP openable_png");
    assert_openable_png_with_dims(inner_png, 900, 150, "misc45 BMP-GZIP inner PNG");

    println!(
        "[Group I] misc45.zip: pixel-buffer BMP GZIP -> openable 900x150 PNG ({}B) ({:.2}ms)",
        inner_png.len(),
        start.elapsed().as_secs_f64() * 1000.0
    );
}
