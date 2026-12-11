//! Unified 8-Pillar Authenticity Forensics & Provenance Orchestrator.
//!
//! Coordinates all forensic sub-engines into a single structured `AuthenticityReport`:
//! - Pillar 1: True File Format & Magic / Polyglot Inspection (`authenticity_container`)
//! - Pillar 2: Deep EXIF / XMP / IPTC / 8BIM & Codec Fingerprinting (`authenticity_container`)
//! - Pillar 3: AI Generation Forensics, Stealth & DWT-DCT Invisible Watermarks (`ai_detect`, `authenticity_c2pa`)
//! - Pillar 4: Offline C2PA JUMBF/CBOR/X.509 & IPTC Credentials (`authenticity_c2pa`, `authenticity_container`)
//! - Pillar 5: Local Tampering & Deepfake Pixel Forensics — ELA, Block-Grid/Ghost, Copy-Move, EXIF Thumbnail (`authenticity_tamper`)
//! - Pillar 6: Tampering Timeline & Transmission Path Reconstruction (this module)
//! - Pillar 7: Creator Tool Fingerprints & Cross-Check Contradiction Engine (this module)
//! - Pillar 8: Unified AI & Processing Provenance Chain Graph (this module)
//!
//! Also provides neural fusion (`fuse_authenticity_neural`), live ELA parameter refresh
//! (`refresh_authenticity_ela`), compact JSON export (`export_authenticity_report_json`),
//! and a self-contained HTML5 visual forensic report exporter (`export_authenticity_report_html`).

use crate::ai_detect::{
    detect_ai_generic_image, detect_ai_image, fuse_neural_result, AiDetectionReport, AiVerdict,
    EnsembleRecommendationKind, ImageSourceFormat, NeuralEnsembleReport, NeuralModelResult,
};
use crate::authenticity_c2pa::{
    analyze_c2pa_full, detect_extended_platform_signatures, probe_invisible_watermark_dwtdct,
    C2paFullReport, C2paHashStatus, InvisibleWatermarkFinding, PlatformSignatureHit,
    SignatureStrength, WatermarkConfidenceTier,
};
use crate::authenticity_container::{
    inspect_container_forensics, ContainerForensicsReport, DetectedFileFormat,
};
use crate::authenticity_tamper::{
    analyze_ela, analyze_jpeg_block_grid, compare_exif_thumbnail, detect_copy_move,
    BlockGridReport, CopyMoveReport, ElaReport, ExifThumbnailReport,
};
use crate::decoder::decode_document;
use crate::metadata::parse_time_chunk;
use crate::similarity::{encode_rgba_to_png_bytes, resize_rgba_bilinear};
use crate::types::{CoreError, PngDocument, PreviewOptions, RgbaImageBuffer};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::time::{SystemTime, UNIX_EPOCH};

// ============================================================================
// 1. Core Input Context, Evidence Tiering & 8-Pillar Summary Types
// ============================================================================

/// Optional external filesystem metadata supplied by the host application.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileContextHint {
    pub file_name: Option<String>,
    pub file_size: Option<u64>,
    /// File creation timestamp in ISO-8601 UTC format (if available from OS).
    pub os_created_utc: Option<String>,
    /// File last-modified timestamp in ISO-8601 UTC format (if available from OS).
    pub os_modified_utc: Option<String>,
}

/// Evidentiary confidence tier separating verifiable cryptographic/binary facts
/// from strong structural fingerprints and probabilistic inferences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum EvidenceTier {
    HardEvidence,
    StrongFingerprint,
    ProbabilityInference,
}

impl EvidenceTier {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::HardEvidence => "硬证据（可核验）",
            Self::StrongFingerprint => "强指纹特征",
            Self::ProbabilityInference => "概率推断（需复核）",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::HardEvidence => "Hard Evidence (Verifiable)",
            Self::StrongFingerprint => "Strong Fingerprint",
            Self::ProbabilityInference => "Probability Inference (Review Advised)",
        }
    }
}

/// Diagnostic status severity for each of the 8 forensic pillars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum PillarStatus {
    Clean,
    Info,
    Warning,
    Alert,
}

impl PillarStatus {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Clean => "正常",
            Self::Info => "已记录",
            Self::Warning => "需复核",
            Self::Alert => "告警",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Clean => "Clean",
            Self::Info => "Info",
            Self::Warning => "Warning",
            Self::Alert => "Alert",
        }
    }
}

/// High-level summary card for one of the 8 forensics pillars.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PillarSummary {
    pub id: String,
    pub index: u8,
    pub title_zh: String,
    pub title_en: String,
    pub status: PillarStatus,
    pub tier: EvidenceTier,
    pub headline_zh: String,
    pub headline_en: String,
    pub detail_zh: String,
    pub detail_en: String,
    pub finding_count: usize,
}

// ============================================================================
// 2. Pillar 6 — Tampering Timeline & Transmission Path Reconstruction
// ============================================================================

/// Severity classification for cross-check contradictions and timeline anomalies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum ContradictionSeverity {
    Low,
    Medium,
    High,
}

impl ContradictionSeverity {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::High => "高危矛盾",
            Self::Medium => "中度矛盾",
            Self::Low => "提示核查",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::High => "High",
            Self::Medium => "Medium",
            Self::Low => "Low",
        }
    }
}

/// A single timestamped forensic event collected from EXIF, XMP, PNG tIME, C2PA, IPTC, or OS.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineEvent {
    pub timestamp_raw: String,
    pub timestamp_epoch_secs: Option<i64>,
    pub source_key: String,
    pub source_label_zh: String,
    pub source_label_en: String,
    pub action_zh: String,
    pub action_en: String,
    pub tool: Option<String>,
    pub is_anomaly: bool,
    pub anomaly_note_zh: Option<String>,
    pub anomaly_note_en: Option<String>,
}

/// Detected chronological contradiction or suspicious gap in the timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TimelineAnomaly {
    pub code: String,
    pub severity: ContradictionSeverity,
    pub tier: EvidenceTier,
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
}

/// Suspected social media / messaging platform or re-encoding hop in transmission history.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransmissionPlatformHint {
    pub name: String,
    /// Confidence percentage (`0.0..=100.0`).
    pub confidence: f32,
    pub tier: EvidenceTier,
    pub reasons_zh: Vec<String>,
    pub reasons_en: Vec<String>,
}

/// Reconstructed transmission and secondary-compression report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransmissionPathReport {
    pub likely_reencoded: bool,
    pub metadata_stripped: bool,
    pub inferred_hops_zh: Vec<String>,
    pub inferred_hops_en: Vec<String>,
    pub suspected_platforms: Vec<TransmissionPlatformHint>,
    pub summary_zh: String,
    pub summary_en: String,
}

// ============================================================================
// 3. Pillar 7 — Creator Tool Fingerprints & Cross-Check Contradiction Engine
// ============================================================================

/// Category of a detected camera, editor, AI generator, encoder, or platform fingerprint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ToolCategory {
    Camera,
    Editor,
    AiGenerator,
    Screenshot,
    Encoder,
    SocialPlatform,
}

impl ToolCategory {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Camera => "相机与拍摄设备",
            Self::Editor => "图像编辑软件",
            Self::AiGenerator => "AI 生成工具",
            Self::Screenshot => "系统截屏工具",
            Self::Encoder => "编码器指纹",
            Self::SocialPlatform => "社交与传输平台",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Camera => "Camera / Capture Device",
            Self::Editor => "Image Editor",
            Self::AiGenerator => "AI Generator",
            Self::Screenshot => "Screenshot Utility",
            Self::Encoder => "Codec / Encoder",
            Self::SocialPlatform => "Social / Transfer Platform",
        }
    }
}

/// Single identified creator device, software, AI model, or codec fingerprint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolFingerprint {
    pub name: String,
    pub category: ToolCategory,
    pub source: String,
    pub tier: EvidenceTier,
}

/// Cross-check contradiction detected between two or more independent forensic signals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ContradictionFinding {
    pub id: String,
    pub severity: ContradictionSeverity,
    pub tier: EvidenceTier,
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
    pub explain_zh: String,
    pub explain_en: String,
    pub involved_sources: Vec<String>,
}

// ============================================================================
// 4. Pillar 8 — Unified AI & Processing Provenance Chain Graph
// ============================================================================

/// Lifecycle stage of a node in the unified provenance chain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ProvenanceStageKind {
    Origin,
    AiWorkflow,
    EditStep,
    Encoding,
    Transmission,
    CurrentFile,
}

impl ProvenanceStageKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Origin => "初始来源",
            Self::AiWorkflow => "AI 生成管线",
            Self::EditStep => "编辑加工",
            Self::Encoding => "编码封装",
            Self::Transmission => "传输转发",
            Self::CurrentFile => "当前文件",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Origin => "Origin",
            Self::AiWorkflow => "AI Workflow",
            Self::EditStep => "Edit Step",
            Self::Encoding => "Encoding",
            Self::Transmission => "Transmission",
            Self::CurrentFile => "Current File",
        }
    }
}

/// Ordered node in the reconstructed AI & processing provenance chain.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProvenanceNode {
    pub step_index: usize,
    pub kind: ProvenanceStageKind,
    pub title_zh: String,
    pub title_en: String,
    pub actor_tool: String,
    pub timestamp: Option<String>,
    pub tier: EvidenceTier,
    pub detail_zh: String,
    pub detail_en: String,
    /// `Some(true)` if cryptographically verified, `Some(false)` if integrity broken/spoofed.
    pub verified: Option<bool>,
}

// ============================================================================
// 5. Unified Verdict & Top-Level AuthenticityReport
// ============================================================================

/// Overall synthesized verdict across all 8 authenticity forensics pillars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum AuthenticityVerdict {
    AuthenticConsistent,
    AiGeneratedConfirmed,
    TamperedOrContradictory,
    AiOrSyntheticSuspected,
    EditedOrReencoded,
    InsufficientMetadata,
}

impl AuthenticityVerdict {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::AuthenticConsistent => "来源一致 · 未见篡改",
            Self::AiGeneratedConfirmed => "确认 AI 生成",
            Self::TamperedOrContradictory => "检测到篡改或严重矛盾",
            Self::AiOrSyntheticSuspected => "疑似 AI 生成或深度伪造",
            Self::EditedOrReencoded => "存在编辑或二次转码痕迹",
            Self::InsufficientMetadata => "元数据已剥离 · 建议结合画布复核",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::AuthenticConsistent => "Authentic & Consistent",
            Self::AiGeneratedConfirmed => "Confirmed AI-Generated",
            Self::TamperedOrContradictory => "Tampering or Contradiction Detected",
            Self::AiOrSyntheticSuspected => "AI or Synthetic Content Suspected",
            Self::EditedOrReencoded => "Edited or Re-Encoded",
            Self::InsufficientMetadata => "Metadata Stripped · Visual Review Advised",
        }
    }
}

/// Complete 8-pillar authenticity, tampering, and provenance forensics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuthenticityReport {
    pub verdict: AuthenticityVerdict,
    /// Composite forensic risk / anomaly score (`0.0..=100.0`).
    pub overall_risk_score: f32,
    pub ai_report: AiDetectionReport,
    #[serde(default)]
    pub neural_ensemble: Option<NeuralEnsembleReport>,
    pub container: ContainerForensicsReport,
    pub c2pa_full: C2paFullReport,
    pub dwtdct_watermark: Option<InvisibleWatermarkFinding>,
    pub extended_platforms: Vec<PlatformSignatureHit>,
    pub ela: ElaReport,
    pub block_grid: BlockGridReport,
    pub copy_move: CopyMoveReport,
    pub exif_thumbnail: Option<ExifThumbnailReport>,
    pub timeline: Vec<TimelineEvent>,
    pub timeline_anomalies: Vec<TimelineAnomaly>,
    pub transmission: TransmissionPathReport,
    pub tool_fingerprints: Vec<ToolFingerprint>,
    pub contradictions: Vec<ContradictionFinding>,
    pub provenance_chain: Vec<ProvenanceNode>,
    pub pillars: Vec<PillarSummary>,
    pub summary_zh: String,
    pub summary_en: String,
    pub caveat_zh: String,
    pub caveat_en: String,
    pub file_context: FileContextHint,
    pub image_width: u32,
    pub image_height: u32,
}

// ============================================================================
// Pure-Rust Timestamp Parser (EXIF / ISO-8601 / PNG tIME / IPTC / C2PA)
// ============================================================================

fn is_leap_year(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap_year(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

/// Howard Hinnant's civil-from-days inverse: days since 1970-01-01.
fn days_from_civil(year: i32, month: u32, day: u32) -> i64 {
    let y = i64::from(year) - if month <= 2 { 1 } else { 0 };
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

fn current_year_utc() -> i32 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(1_767_225_600); // 2026-01-01 fallback
    let days = secs.div_euclid(86_400);
    // Approximate civil year accurately via Hinnant's civil_from_days
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }) as i32
}

fn epoch_to_year(epoch_secs: i64) -> i32 {
    let days = epoch_secs.div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }) as i32
}

/// Parses EXIF (`YYYY:MM:DD HH:MM:SS`), ISO-8601 (`YYYY-MM-DDTHH:MM:SS[Z|±HH:MM]`),
/// PNG `tIME` (`YYYY-MM-DD HH:MM:SS UTC`), and IPTC (`YYYYMMDD[ HHMMSS[±HHMM]]`) timestamps
/// into UTC Unix epoch seconds in pure Rust.
pub fn parse_timestamp_to_epoch_secs(raw: &str) -> Option<i64> {
    let s = raw.trim().trim_end_matches('\0').trim();
    if s.len() < 8 {
        return None;
    }

    let bytes = s.as_bytes();

    // Helper to parse exact ASCII decimal digits
    let parse_digits = |slice: &[u8]| -> Option<u32> {
        if slice.is_empty() || !slice.iter().all(|b| b.is_ascii_digit()) {
            return None;
        }
        std::str::from_utf8(slice).ok()?.parse::<u32>().ok()
    };

    let (year, month, day, mut pos) = if bytes.len() >= 10
        && (bytes[4] == b'-' || bytes[4] == b':' || bytes[4] == b'/')
        && (bytes[7] == b'-' || bytes[7] == b':' || bytes[7] == b'/')
    {
        let y = parse_digits(&bytes[0..4])? as i32;
        let m = parse_digits(&bytes[5..7])?;
        let d = parse_digits(&bytes[8..10])?;
        (y, m, d, 10usize)
    } else if bytes.len() >= 8 && bytes[0..8].iter().all(|b| b.is_ascii_digit()) {
        // IPTC YYYYMMDD or compact ISO YYYYMMDD
        let y = parse_digits(&bytes[0..4])? as i32;
        let m = parse_digits(&bytes[4..6])?;
        let d = parse_digits(&bytes[6..8])?;
        (y, m, d, 8usize)
    } else {
        return None;
    };

    if !(1900..=2200).contains(&year) || !(1..=12).contains(&month) {
        return None;
    }
    let max_day = days_in_month(year, month);
    if day == 0 || day > max_day {
        return None;
    }

    let mut hour = 0u32;
    let mut minute = 0u32;
    let mut second = 0u32;
    let mut tz_offset_secs = 0i64;

    // Skip separator between date and time ('T', 't', ' ', '_')
    while pos < bytes.len() && matches!(bytes[pos], b'T' | b't' | b' ' | b'_') {
        pos += 1;
    }

    if pos + 5 <= bytes.len() && bytes[pos + 2] == b':' {
        hour = parse_digits(&bytes[pos..pos + 2])?;
        minute = parse_digits(&bytes[pos + 3..pos + 5])?;
        pos += 5;
        if pos + 3 <= bytes.len() && bytes[pos] == b':' {
            second = parse_digits(&bytes[pos + 1..pos + 3])?;
            pos += 3;
        }
    } else if pos + 6 <= bytes.len() && bytes[pos..pos + 6].iter().all(|b| b.is_ascii_digit()) {
        // Compact HHMMSS (IPTC / ASN.1 GeneralizedTime)
        hour = parse_digits(&bytes[pos..pos + 2])?;
        minute = parse_digits(&bytes[pos + 2..pos + 4])?;
        second = parse_digits(&bytes[pos + 4..pos + 6])?;
        pos += 6;
    }

    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    let clamped_second = second.min(59);

    // Optional fractional seconds (.123456)
    if pos < bytes.len() && (bytes[pos] == b'.' || bytes[pos] == b',') {
        pos += 1;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() {
            pos += 1;
        }
    }

    // Skip optional spaces before timezone
    while pos < bytes.len() && bytes[pos] == b' ' {
        pos += 1;
    }

    // Optional timezone suffix: 'Z', 'UTC', '+HH:MM', '-HH:MM', '+HHMM', '-HHMM'
    if pos < bytes.len() && (bytes[pos] == b'+' || bytes[pos] == b'-') {
        let sign: i64 = if bytes[pos] == b'+' { 1 } else { -1 };
        pos += 1;
        if pos + 5 <= bytes.len() && bytes[pos + 2] == b':' {
            if let (Some(th), Some(tm)) = (
                parse_digits(&bytes[pos..pos + 2]),
                parse_digits(&bytes[pos + 3..pos + 5]),
            ) {
                if th <= 23 && tm <= 59 {
                    tz_offset_secs = sign * (i64::from(th) * 3600 + i64::from(tm) * 60);
                }
            }
        } else if pos + 4 <= bytes.len() && bytes[pos..pos + 4].iter().all(|b| b.is_ascii_digit()) {
            if let (Some(th), Some(tm)) = (
                parse_digits(&bytes[pos..pos + 2]),
                parse_digits(&bytes[pos + 2..pos + 4]),
            ) {
                if th <= 23 && tm <= 59 {
                    tz_offset_secs = sign * (i64::from(th) * 3600 + i64::from(tm) * 60);
                }
            }
        }
    }

    let days = days_from_civil(year, month, day);
    let utc_secs = days
        .checked_mul(86_400)?
        .checked_add(i64::from(hour) * 3600 + i64::from(minute) * 60 + i64::from(clamped_second))?
        .checked_sub(tz_offset_secs)?;
    Some(utc_secs)
}

fn format_duration_human_zh(delta_secs: i64) -> String {
    let abs = delta_secs.unsigned_abs();
    if abs >= 86_400 {
        format!("{} 天 {} 小时", abs / 86_400, (abs % 86_400) / 3600)
    } else if abs >= 3600 {
        format!("{} 小时 {} 分钟", abs / 3600, (abs % 3600) / 60)
    } else if abs >= 60 {
        format!("{} 分钟 {} 秒", abs / 60, abs % 60)
    } else {
        format!("{abs} 秒")
    }
}

fn format_duration_human_en(delta_secs: i64) -> String {
    let abs = delta_secs.unsigned_abs();
    if abs >= 86_400 {
        format!("{}d {}h", abs / 86_400, (abs % 86_400) / 3600)
    } else if abs >= 3600 {
        format!("{}h {}m", abs / 3600, (abs % 3600) / 60)
    } else if abs >= 60 {
        format!("{}m {}s", abs / 60, abs % 60)
    } else {
        format!("{abs}s")
    }
}

// ============================================================================
// Internal Knowledge Helpers (Camera Brands, Editor Suites, Format Conversion)
// ============================================================================

const CAMERA_BRAND_KEYWORDS: &[&str] = &[
    "canon",
    "nikon",
    "sony",
    "fujifilm",
    "fuji",
    "olympus",
    "om digital",
    "panasonic",
    "lumix",
    "leica",
    "hasselblad",
    "pentax",
    "ricoh",
    "sigma",
    "apple",
    "iphone",
    "ipad",
    "huawei",
    "xiaomi",
    "redmi",
    "oppo",
    "vivo",
    "samsung",
    "google",
    "pixel",
    "oneplus",
    "honor",
    "realme",
    "meizu",
    "motorola",
    "dji",
    "gopro",
    "insta360",
    "kodak",
    "casio",
    "phase one",
];

const EDITOR_SOFTWARE_KEYWORDS: &[&str] = &[
    "photoshop",
    "adobe",
    "lightroom",
    "gimp",
    "meitu",
    "xiuxiu",
    "snapseed",
    "pixelmator",
    "affinity",
    "pillow",
    "pil",
    "python imaging",
    "opencv",
    "imagemagick",
    "canva",
    "paint.net",
    "corel",
    "capture one",
    "darktable",
    "rawtherapee",
    "luminar",
    "procreate",
    "clip studio",
    "krita",
    "blender",
    "figma",
    "sketch",
    "jianying",
    "capcut",
    "xingtu",
    "醒图",
    "美图",
    "剪映",
    "vsco",
    "facetune",
    "picsart",
    "acdsee",
    "faststone",
    "xnview",
    "irfanview",
    "lovelypng",
];

const NON_CAMERA_CODEC_KEYWORDS: &[&str] = &[
    "photoshop",
    "adobe",
    "libjpeg",
    "ijg",
    "pillow",
    "imagemagick",
    "mozjpeg",
    "ffmpeg",
    "gimp",
    "chrome",
    "skia",
    "whatsapp",
    "wechat",
    "facebook",
];

fn looks_like_camera_claim(make: Option<&str>, model: Option<&str>) -> Option<String> {
    let combined = match (make.map(str::trim), model.map(str::trim)) {
        (Some(mk), Some(md)) if !mk.is_empty() && !md.is_empty() => {
            if md.to_ascii_lowercase().starts_with(&mk.to_ascii_lowercase()) {
                md.to_owned()
            } else {
                format!("{mk} {md}")
            }
        }
        (Some(mk), _) if !mk.is_empty() => mk.to_owned(),
        (_, Some(md)) if !md.is_empty() => md.to_owned(),
        _ => return None,
    };
    let lower = combined.to_ascii_lowercase();
    if CAMERA_BRAND_KEYWORDS.iter().any(|kw| lower.contains(kw)) {
        Some(combined)
    } else {
        None
    }
}

fn is_editor_software(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    EDITOR_SOFTWARE_KEYWORDS.iter().any(|kw| lower.contains(kw))
}

fn is_non_camera_encoder_profile(profile: &str) -> bool {
    let lower = profile.to_ascii_lowercase();
    NON_CAMERA_CODEC_KEYWORDS
        .iter()
        .any(|kw| lower.contains(kw))
}

fn detected_to_ai_source_format(
    detected: DetectedFileFormat,
    fallback: ImageSourceFormat,
) -> ImageSourceFormat {
    match detected {
        DetectedFileFormat::Png | DetectedFileFormat::Apng => ImageSourceFormat::Png,
        DetectedFileFormat::Jpeg => ImageSourceFormat::Jpeg,
        DetectedFileFormat::Webp => ImageSourceFormat::Webp,
        DetectedFileFormat::Bmp => ImageSourceFormat::Bmp,
        DetectedFileFormat::Gif87a | DetectedFileFormat::Gif89a => ImageSourceFormat::Gif,
        DetectedFileFormat::TiffLe | DetectedFileFormat::TiffBe => ImageSourceFormat::Tiff,
        _ => fallback,
    }
}

fn push_unique_str(vec: &mut Vec<String>, item: String) {
    let trimmed = item.trim();
    if trimmed.is_empty() {
        return;
    }
    if !vec.iter().any(|existing| existing.eq_ignore_ascii_case(trimmed)) {
        vec.push(trimmed.to_owned());
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for (i, ch) in s.chars().enumerate() {
        if i >= max_chars {
            out.push_str("...");
            break;
        }
        out.push(ch);
    }
    out
}

// ============================================================================
// Pillar 6 Builder — Timeline & Transmission Path Reconstruction
// ============================================================================

fn build_timeline(
    container: &ContainerForensicsReport,
    c2pa_full: &C2paFullReport,
    png_time_iso: Option<&str>,
    file_ctx: &FileContextHint,
) -> (Vec<TimelineEvent>, Vec<TimelineAnomaly>) {
    let mut events = Vec::new();
    let mut anomalies = Vec::new();

    // 1. Collect EXIF timestamps
    if let Some(exif) = &container.exif {
        let camera_tool = looks_like_camera_claim(exif.make.as_deref(), exif.model.as_deref())
            .or_else(|| exif.model.clone())
            .or_else(|| exif.make.clone());

        if let Some(dto) = &exif.date_time_original {
            let full = match &exif.offset_time_original {
                Some(off) if !dto.contains('+') && !dto.contains('-') => format!("{dto}{off}"),
                _ => dto.clone(),
            };
            events.push(TimelineEvent {
                timestamp_raw: dto.clone(),
                timestamp_epoch_secs: parse_timestamp_to_epoch_secs(&full),
                source_key: "exif_original".to_owned(),
                source_label_zh: "EXIF 拍摄时间".to_owned(),
                source_label_en: "EXIF DateTimeOriginal".to_owned(),
                action_zh: "快门拍摄或原始记录".to_owned(),
                action_en: "Original capture timestamp".to_owned(),
                tool: camera_tool.clone(),
                is_anomaly: false,
                anomaly_note_zh: None,
                anomaly_note_en: None,
            });
        }

        if let Some(cd) = &exif.create_date {
            if exif.date_time_original.as_deref() != Some(cd.as_str()) {
                events.push(TimelineEvent {
                    timestamp_raw: cd.clone(),
                    timestamp_epoch_secs: parse_timestamp_to_epoch_secs(cd),
                    source_key: "exif_create".to_owned(),
                    source_label_zh: "EXIF 数字化时间".to_owned(),
                    source_label_en: "EXIF CreateDate".to_owned(),
                    action_zh: "图像数字化写入".to_owned(),
                    action_en: "Image digitized".to_owned(),
                    tool: camera_tool.clone(),
                    is_anomaly: false,
                    anomaly_note_zh: None,
                    anomaly_note_en: None,
                });
            }
        }

        if let Some(dt) = &exif.date_time {
            events.push(TimelineEvent {
                timestamp_raw: dt.clone(),
                timestamp_epoch_secs: parse_timestamp_to_epoch_secs(dt),
                source_key: "exif_modify".to_owned(),
                source_label_zh: "EXIF 修改时间".to_owned(),
                source_label_en: "EXIF ModifyDate".to_owned(),
                action_zh: "EXIF 元数据或图像保存".to_owned(),
                action_en: "EXIF file modification".to_owned(),
                tool: exif.software.clone().or(camera_tool.clone()),
                is_anomaly: false,
                anomaly_note_zh: None,
                anomaly_note_en: None,
            });
        }

        if let Some(gps_ts) = exif
            .gps
            .as_ref()
            .and_then(|g| g.gps_timestamp_utc.as_deref())
        {
            events.push(TimelineEvent {
                timestamp_raw: gps_ts.to_owned(),
                timestamp_epoch_secs: parse_timestamp_to_epoch_secs(gps_ts),
                source_key: "exif_gps".to_owned(),
                source_label_zh: "EXIF GPS UTC 时间".to_owned(),
                source_label_en: "EXIF GPS UTC".to_owned(),
                action_zh: "卫星定位时间戳".to_owned(),
                action_en: "GPS satellite fix timestamp".to_owned(),
                tool: camera_tool,
                is_anomaly: false,
                anomaly_note_zh: None,
                anomaly_note_en: None,
            });
        }
    }

    // 2. Collect PNG tIME
    if let Some(ts) = png_time_iso {
        events.push(TimelineEvent {
            timestamp_raw: ts.to_owned(),
            timestamp_epoch_secs: parse_timestamp_to_epoch_secs(ts),
            source_key: "png_time".to_owned(),
            source_label_zh: "PNG tIME".to_owned(),
            source_label_en: "PNG tIME".to_owned(),
            action_zh: "PNG 文件最近一次写入".to_owned(),
            action_en: "PNG chunk last modification".to_owned(),
            tool: container
                .codec
                .png
                .as_ref()
                .and_then(|p| p.inferred_encoders.first().cloned()),
            is_anomaly: false,
            anomaly_note_zh: None,
            anomaly_note_en: None,
        });
    }

    // 3. Collect XMP timestamps & xmpMM:History
    if let Some(xmp) = &container.xmp {
        if let Some(cd) = &xmp.create_date {
            events.push(TimelineEvent {
                timestamp_raw: cd.clone(),
                timestamp_epoch_secs: parse_timestamp_to_epoch_secs(cd),
                source_key: "xmp_create".to_owned(),
                source_label_zh: "XMP 创建时间".to_owned(),
                source_label_en: "XMP CreateDate".to_owned(),
                action_zh: "XMP 文档创建".to_owned(),
                action_en: "XMP document created".to_owned(),
                tool: xmp.creator_tool.clone(),
                is_anomaly: false,
                anomaly_note_zh: None,
                anomaly_note_en: None,
            });
        }
        if let Some(md) = &xmp.modify_date {
            events.push(TimelineEvent {
                timestamp_raw: md.clone(),
                timestamp_epoch_secs: parse_timestamp_to_epoch_secs(md),
                source_key: "xmp_modify".to_owned(),
                source_label_zh: "XMP 修改时间".to_owned(),
                source_label_en: "XMP ModifyDate".to_owned(),
                action_zh: "XMP 文档修改".to_owned(),
                action_en: "XMP document modified".to_owned(),
                tool: xmp.creator_tool.clone(),
                is_anomaly: false,
                anomaly_note_zh: None,
                anomaly_note_en: None,
            });
        }
        if let Some(mtd) = &xmp.metadata_date {
            if xmp.modify_date.as_deref() != Some(mtd.as_str()) {
                events.push(TimelineEvent {
                    timestamp_raw: mtd.clone(),
                    timestamp_epoch_secs: parse_timestamp_to_epoch_secs(mtd),
                    source_key: "xmp_metadata".to_owned(),
                    source_label_zh: "XMP 元数据更新时间".to_owned(),
                    source_label_en: "XMP MetadataDate".to_owned(),
                    action_zh: "XMP 元数据块更新".to_owned(),
                    action_en: "XMP metadata updated".to_owned(),
                    tool: xmp.creator_tool.clone(),
                    is_anomaly: false,
                    anomaly_note_zh: None,
                    anomaly_note_en: None,
                });
            }
        }
        for (idx, h) in xmp.history.iter().enumerate() {
            if let Some(when) = &h.when {
                let act = h.action.as_deref().unwrap_or("edited");
                let changed = h
                    .changed
                    .as_deref()
                    .map(|c| format!(" ({c})"))
                    .unwrap_or_default();
                events.push(TimelineEvent {
                    timestamp_raw: when.clone(),
                    timestamp_epoch_secs: parse_timestamp_to_epoch_secs(when),
                    source_key: format!("xmp_history_{idx}"),
                    source_label_zh: "XMP History".to_owned(),
                    source_label_en: "XMP History".to_owned(),
                    action_zh: format!("历史记录步骤 #{}: {act}{changed}", idx + 1),
                    action_en: format!("History step #{}: {act}{changed}", idx + 1),
                    tool: h.software_agent.clone().or_else(|| xmp.creator_tool.clone()),
                    is_anomaly: false,
                    anomaly_note_zh: None,
                    anomaly_note_en: None,
                });
            }
        }
    }

    // 4. Collect C2PA actions
    if let Some(manifest) = &c2pa_full.active_manifest {
        for (idx, act) in manifest.actions.iter().enumerate() {
            if let Some(when) = &act.when {
                events.push(TimelineEvent {
                    timestamp_raw: when.clone(),
                    timestamp_epoch_secs: parse_timestamp_to_epoch_secs(when),
                    source_key: format!("c2pa_action_{idx}"),
                    source_label_zh: "C2PA 动作时间".to_owned(),
                    source_label_en: "C2PA Action".to_owned(),
                    action_zh: format!("C2PA 声明动作: {}", act.action),
                    action_en: format!("C2PA action: {}", act.action),
                    tool: act
                        .software_agent
                        .clone()
                        .or_else(|| manifest.claim_generator.clone()),
                    is_anomaly: false,
                    anomaly_note_zh: None,
                    anomaly_note_en: None,
                });
            }
        }
    }

    // 5. Collect IPTC creation date/time
    if let Some(iptc) = &container.iptc_8bim {
        if let Some(date_created) = &iptc.date_created {
            let combined = match &iptc.time_created {
                Some(tc) => format!("{date_created} {tc}"),
                None => date_created.clone(),
            };
            events.push(TimelineEvent {
                timestamp_raw: combined.clone(),
                timestamp_epoch_secs: parse_timestamp_to_epoch_secs(&combined),
                source_key: "iptc_created".to_owned(),
                source_label_zh: "IPTC 创建日期".to_owned(),
                source_label_en: "IPTC DateCreated".to_owned(),
                action_zh: "IPTC 编目创建记录".to_owned(),
                action_en: "IPTC catalog creation date".to_owned(),
                tool: iptc.originating_program.clone(),
                is_anomaly: false,
                anomaly_note_zh: None,
                anomaly_note_en: None,
            });
        }
    }

    // 6. Collect OS filesystem timestamps
    if let Some(os_c) = &file_ctx.os_created_utc {
        events.push(TimelineEvent {
            timestamp_raw: os_c.clone(),
            timestamp_epoch_secs: parse_timestamp_to_epoch_secs(os_c),
            source_key: "os_created".to_owned(),
            source_label_zh: "本地文件创建时间".to_owned(),
            source_label_en: "OS File Created".to_owned(),
            action_zh: "当前磁盘文件创建".to_owned(),
            action_en: "Local filesystem creation".to_owned(),
            tool: None,
            is_anomaly: false,
            anomaly_note_zh: None,
            anomaly_note_en: None,
        });
    }
    if let Some(os_m) = &file_ctx.os_modified_utc {
        events.push(TimelineEvent {
            timestamp_raw: os_m.clone(),
            timestamp_epoch_secs: parse_timestamp_to_epoch_secs(os_m),
            source_key: "os_modified".to_owned(),
            source_label_zh: "本地文件修改时间".to_owned(),
            source_label_en: "OS File Modified".to_owned(),
            action_zh: "当前磁盘文件最后修改".to_owned(),
            action_en: "Local filesystem last modified".to_owned(),
            tool: None,
            is_anomaly: false,
            anomaly_note_zh: None,
            anomaly_note_en: None,
        });
    }

    // 7. Anomaly detection rules
    let find_epoch = |events: &[TimelineEvent], key: &str| -> Option<(usize, i64, String)> {
        events
            .iter()
            .enumerate()
            .find(|(_, e)| e.source_key == key)
            .and_then(|(i, e)| e.timestamp_epoch_secs.map(|ts| (i, ts, e.timestamp_raw.clone())))
    };

    let mark_event_anomaly = |events: &mut [TimelineEvent], idx: usize, zh: &str, en: &str| {
        if let Some(ev) = events.get_mut(idx) {
            ev.is_anomaly = true;
            if ev.anomaly_note_zh.is_none() {
                ev.anomaly_note_zh = Some(zh.to_owned());
                ev.anomaly_note_en = Some(en.to_owned());
            }
        }
    };

    // Rule A: EXIF ModifyDate < DateTimeOriginal
    if let (Some((orig_i, orig_ts, orig_raw)), Some((mod_i, mod_ts, mod_raw))) =
        (find_epoch(&events, "exif_original"), find_epoch(&events, "exif_modify"))
    {
        if mod_ts + 60 < orig_ts {
            let gap_zh = format_duration_human_zh(orig_ts - mod_ts);
            let gap_en = format_duration_human_en(orig_ts - mod_ts);
            anomalies.push(TimelineAnomaly {
                code: "EXIF_MODIFY_BEFORE_ORIGINAL".to_owned(),
                severity: ContradictionSeverity::Medium,
                tier: EvidenceTier::StrongFingerprint,
                title_zh: "EXIF 修改时间早于拍摄时间".to_owned(),
                title_en: "EXIF ModifyDate Precedes DateTimeOriginal".to_owned(),
                detail_zh: format!(
                    "EXIF 修改时间（{mod_raw}）比原始拍摄时间（{orig_raw}）早 {gap_zh}，正常拍摄与编辑流程不会出现时间倒流。"
                ),
                detail_en: format!(
                    "EXIF ModifyDate ({mod_raw}) precedes DateTimeOriginal ({orig_raw}) by {gap_en}, indicating timestamp manipulation or clock reset."
                ),
            });
            mark_event_anomaly(
                &mut events,
                mod_i,
                "早于 EXIF 拍摄时间，存在时间倒流",
                "Earlier than EXIF DateTimeOriginal",
            );
            mark_event_anomaly(
                &mut events,
                orig_i,
                "晚于 EXIF 修改时间，存在时间倒流",
                "Later than EXIF ModifyDate",
            );
        }
    }

    // Rule B: XMP CreateDate < EXIF DateTimeOriginal
    if let (Some((orig_i, orig_ts, orig_raw)), Some((xmp_i, xmp_ts, xmp_raw))) =
        (find_epoch(&events, "exif_original"), find_epoch(&events, "xmp_create"))
    {
        if xmp_ts + 60 < orig_ts {
            let gap_zh = format_duration_human_zh(orig_ts - xmp_ts);
            let gap_en = format_duration_human_en(orig_ts - xmp_ts);
            anomalies.push(TimelineAnomaly {
                code: "XMP_CREATE_BEFORE_EXIF_ORIGINAL".to_owned(),
                severity: ContradictionSeverity::Medium,
                tier: EvidenceTier::StrongFingerprint,
                title_zh: "XMP 创建时间早于 EXIF 拍摄时间".to_owned(),
                title_en: "XMP CreateDate Precedes EXIF Capture".to_owned(),
                detail_zh: format!(
                    "XMP CreateDate（{xmp_raw}）早于 EXIF DateTimeOriginal（{orig_raw}）达 {gap_zh}，可能是跨文件套壳或篡改了拍摄时间。"
                ),
                detail_en: format!(
                    "XMP CreateDate ({xmp_raw}) is {gap_en} earlier than EXIF DateTimeOriginal ({orig_raw}), suggesting metadata splicing or backdating."
                ),
            });
            mark_event_anomaly(
                &mut events,
                xmp_i,
                "早于 EXIF 拍摄时间",
                "Earlier than EXIF DateTimeOriginal",
            );
            mark_event_anomaly(
                &mut events,
                orig_i,
                "晚于 XMP 创建时间",
                "Later than XMP CreateDate",
            );
        }
    }

    // Rule C: XMP ModifyDate < XMP CreateDate
    if let (Some((xc_i, xc_ts, xc_raw)), Some((xm_i, xm_ts, xm_raw))) =
        (find_epoch(&events, "xmp_create"), find_epoch(&events, "xmp_modify"))
    {
        if xm_ts + 60 < xc_ts {
            anomalies.push(TimelineAnomaly {
                code: "XMP_MODIFY_BEFORE_CREATE".to_owned(),
                severity: ContradictionSeverity::Medium,
                tier: EvidenceTier::StrongFingerprint,
                title_zh: "XMP 修改时间早于创建时间".to_owned(),
                title_en: "XMP ModifyDate Precedes CreateDate".to_owned(),
                detail_zh: format!(
                    "XMP ModifyDate（{xm_raw}）早于 XMP CreateDate（{xc_raw}），时间戳序列存在矛盾。"
                ),
                detail_en: format!(
                    "XMP ModifyDate ({xm_raw}) precedes XMP CreateDate ({xc_raw})."
                ),
            });
            mark_event_anomaly(&mut events, xm_i, "早于 XMP 创建时间", "Earlier than XMP CreateDate");
            mark_event_anomaly(&mut events, xc_i, "晚于 XMP 修改时间", "Later than XMP ModifyDate");
        }
    }

    // Rule D: XMP History chronological inversion
    let xmp_hist_indices: Vec<(usize, i64, String)> = events
        .iter()
        .enumerate()
        .filter(|(_, e)| e.source_key.starts_with("xmp_history_"))
        .filter_map(|(i, e)| e.timestamp_epoch_secs.map(|ts| (i, ts, e.timestamp_raw.clone())))
        .collect();
    for pair in xmp_hist_indices.windows(2) {
        let (prev_i, prev_ts, prev_raw) = &pair[0];
        let (curr_i, curr_ts, curr_raw) = &pair[1];
        if *curr_ts + 60 < *prev_ts {
            anomalies.push(TimelineAnomaly {
                code: "XMP_HISTORY_OUT_OF_ORDER".to_owned(),
                severity: ContradictionSeverity::Medium,
                tier: EvidenceTier::StrongFingerprint,
                title_zh: "XMP 编辑历史时间顺序倒置".to_owned(),
                title_en: "XMP History Timestamps Out of Order".to_owned(),
                detail_zh: format!(
                    "XMP History 后续步骤（{curr_raw}）的时间早于前序步骤（{prev_raw}）。"
                ),
                detail_en: format!(
                    "An XMP History step ({curr_raw}) has an earlier timestamp than the preceding step ({prev_raw})."
                ),
            });
            mark_event_anomaly(&mut events, *curr_i, "时间早于前序 XMP History 步骤", "Earlier than previous XMP History step");
            mark_event_anomaly(&mut events, *prev_i, "时间晚于后续 XMP History 步骤", "Later than subsequent XMP History step");
            break;
        }
    }

    // Rule E: C2PA action timestamp vs EXIF capture conflict
    if let Some((orig_i, orig_ts, orig_raw)) = find_epoch(&events, "exif_original") {
        let c2pa_first = events
            .iter()
            .enumerate()
            .filter(|(_, e)| e.source_key.starts_with("c2pa_action_"))
            .filter_map(|(i, e)| e.timestamp_epoch_secs.map(|ts| (i, ts, e.timestamp_raw.clone())))
            .min_by_key(|(_, ts, _)| *ts);
        if let Some((c_i, c_ts, c_raw)) = c2pa_first {
            if c_ts + 300 < orig_ts {
                anomalies.push(TimelineAnomaly {
                    code: "C2PA_BEFORE_EXIF_ORIGINAL".to_owned(),
                    severity: ContradictionSeverity::Medium,
                    tier: EvidenceTier::StrongFingerprint,
                    title_zh: "C2PA 动作时间早于 EXIF 拍摄时间".to_owned(),
                    title_en: "C2PA Action Precedes EXIF Capture".to_owned(),
                    detail_zh: format!(
                        "C2PA 凭据记录的动作时间（{c_raw}）早于 EXIF 拍摄时间（{orig_raw}），存在时间线冲突。"
                    ),
                    detail_en: format!(
                        "C2PA action timestamp ({c_raw}) precedes EXIF DateTimeOriginal ({orig_raw})."
                    ),
                });
                mark_event_anomaly(&mut events, c_i, "早于 EXIF 拍摄时间", "Earlier than EXIF DateTimeOriginal");
                mark_event_anomaly(&mut events, orig_i, "晚于 C2PA 动作时间", "Later than C2PA action");
            }
        }
    }

    // Rule F: OS Created vs OS Modified paradox (common on file copy, note as Low / ProbabilityInference)
    if let (Some((osc_i, osc_ts, osc_raw)), Some((_, osm_ts, osm_raw))) =
        (find_epoch(&events, "os_created"), find_epoch(&events, "os_modified"))
    {
        if osm_ts + 60 < osc_ts {
            anomalies.push(TimelineAnomaly {
                code: "OS_CREATED_AFTER_MODIFIED".to_owned(),
                severity: ContradictionSeverity::Low,
                tier: EvidenceTier::ProbabilityInference,
                title_zh: "本地文件创建时间晚于修改时间".to_owned(),
                title_en: "OS Created Time Later Than Modified Time".to_owned(),
                detail_zh: format!(
                    "磁盘创建时间（{osc_raw}）晚于修改时间（{osm_raw}），通常表明文件经历过跨设备复制、下载或解压。"
                ),
                detail_en: format!(
                    "Filesystem creation time ({osc_raw}) is later than modification time ({osm_raw}), typically caused by copying, downloading, or extracting the file."
                ),
            });
            mark_event_anomaly(
                &mut events,
                osc_i,
                "晚于本地修改时间（常见于复制或下载）",
                "Later than OS modified time (common after copy/download)",
            );
        }
    }

    // Rule G: Future timestamp (> current_year + 2)
    let max_plausible_year = current_year_utc() + 2;
    for idx in 0..events.len() {
        if let Some(ts) = events[idx].timestamp_epoch_secs {
            let y = epoch_to_year(ts);
            if y > max_plausible_year {
                let raw = events[idx].timestamp_raw.clone();
                let src_zh = events[idx].source_label_zh.clone();
                let src_en = events[idx].source_label_en.clone();
                anomalies.push(TimelineAnomaly {
                    code: "FUTURE_TIMESTAMP".to_owned(),
                    severity: ContradictionSeverity::Medium,
                    tier: EvidenceTier::StrongFingerprint,
                    title_zh: "检测到异常的未来时间戳".to_owned(),
                    title_en: "Implausible Future Timestamp Detected".to_owned(),
                    detail_zh: format!(
                        "{src_zh} 记录为 {raw}（年份 {y} 超过合理上限 {max_plausible_year}），疑似设备时钟异常或人工伪造。"
                    ),
                    detail_en: format!(
                        "{src_en} records {raw} (year {y} exceeds plausible bound {max_plausible_year})."
                    ),
                });
                mark_event_anomaly(
                    &mut events,
                    idx,
                    "年份处于未来，超出合理范围",
                    "Timestamp is in the future",
                );
            }
        }
    }

    // Rule H: Unlogged large modification gap (> 24h) with a different editor tool and no XMP/C2PA history
    if let (Some((_, orig_ts, orig_raw)), Some((mod_i, mod_ts, mod_raw))) =
        (find_epoch(&events, "exif_original"), find_epoch(&events, "exif_modify"))
    {
        let has_edit_log = container
            .xmp
            .as_ref()
            .is_some_and(|x| !x.history.is_empty())
            || c2pa_full
                .active_manifest
                .as_ref()
                .is_some_and(|m| !m.actions.is_empty());
        let editor_differs = container
            .exif
            .as_ref()
            .and_then(|e| e.software.as_deref())
            .is_some_and(is_editor_software);

        if mod_ts - orig_ts > 86_400 && editor_differs && !has_edit_log {
            let gap_zh = format_duration_human_zh(mod_ts - orig_ts);
            let gap_en = format_duration_human_en(mod_ts - orig_ts);
            anomalies.push(TimelineAnomaly {
                code: "UNLOGGED_EDIT_GAP".to_owned(),
                severity: ContradictionSeverity::Low,
                tier: EvidenceTier::ProbabilityInference,
                title_zh: "存在未记录明细的跨日编辑间隔".to_owned(),
                title_en: "Unlogged Multi-Day Editing Gap".to_owned(),
                detail_zh: format!(
                    "拍摄时间（{orig_raw}）至编辑保存时间（{mod_raw}）间隔 {gap_zh}，且编辑软件发生变更，但文件内无 XMP History 或 C2PA 操作日志。"
                ),
                detail_en: format!(
                    "Gap of {gap_en} between original capture ({orig_raw}) and editor save ({mod_raw}) without XMP History or C2PA action records."
                ),
            });
            mark_event_anomaly(
                &mut events,
                mod_i,
                "距拍摄间隔超过 24 小时且缺少编辑历史日志",
                "Edited >24h after capture with no edit history log",
            );
        }
    }

    // Chronological sort: parsed epochs first (ascending), unparsed at the end.
    events.sort_by(|a, b| match (a.timestamp_epoch_secs, b.timestamp_epoch_secs) {
        (Some(ta), Some(tb)) => ta.cmp(&tb).then_with(|| a.source_key.cmp(&b.source_key)),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => a.source_key.cmp(&b.source_key),
    });

    (events, anomalies)
}

fn build_transmission_path(
    container: &ContainerForensicsReport,
    file_ctx: &FileContextHint,
    image_width: u32,
    image_height: u32,
) -> TransmissionPathReport {
    let mut suspected_platforms: Vec<TransmissionPlatformHint> = Vec::new();
    let mut inferred_hops_zh = Vec::new();
    let mut inferred_hops_en = Vec::new();

    let has_exif = container.exif.is_some();
    let has_xmp = container.xmp.is_some();
    let has_iptc = container.iptc_8bim.is_some();
    let has_icc = container
        .codec
        .png
        .as_ref()
        .is_some_and(|p| p.has_iccp);
    let metadata_stripped = !has_exif && !has_xmp && !has_iptc;

    let fname_lower = file_ctx
        .file_name
        .as_deref()
        .map(|s| s.rsplit(['/', '\\']).next().unwrap_or(s).to_ascii_lowercase())
        .unwrap_or_default();

    let max_dim = image_width.max(image_height);
    let min_dim = image_width.min(image_height);

    // 1. Filename pattern heuristics (explicit platform prefixes => StrongFingerprint)
    if fname_lower.starts_with("mmexport")
        || fname_lower.starts_with("wx_camera_")
        || fname_lower.contains("micromsg")
        || fname_lower.contains("wechat")
    {
        let mut reasons_zh = vec![format!(
            "文件名符合微信客户端导出命名模式（{}）",
            file_ctx.file_name.as_deref().unwrap_or("")
        )];
        let mut reasons_en = vec![format!(
            "Filename matches WeChat client export convention ({})",
            file_ctx.file_name.as_deref().unwrap_or("")
        )];
        let mut conf = 82.0f32;
        if metadata_stripped {
            conf += 8.0;
            reasons_zh.push("EXIF 与 XMP 元数据已被剥离，符合微信传输特性".to_owned());
            reasons_en.push("EXIF and XMP metadata stripped, consistent with WeChat transfer".to_owned());
        }
        if let Some(jpg) = &container.codec.jpeg {
            if jpg.chroma_subsampling.contains("4:2:0") {
                conf += 5.0;
                reasons_zh.push(format!(
                    "JPEG 采用 {} 色度抽样，估算质量约为 Q{}",
                    jpg.chroma_subsampling,
                    jpg.estimated_ijg_quality.unwrap_or(0)
                ));
                reasons_en.push(format!(
                    "JPEG uses {} subsampling with estimated quality Q{}",
                    jpg.chroma_subsampling,
                    jpg.estimated_ijg_quality.unwrap_or(0)
                ));
            }
        }
        suspected_platforms.push(TransmissionPlatformHint {
            name: "WeChat / 微信".to_owned(),
            confidence: conf.min(96.0),
            tier: EvidenceTier::StrongFingerprint,
            reasons_zh,
            reasons_en,
        });
    }

    if fname_lower.starts_with("qq_")
        || fname_lower.contains("mobileqq")
        || fname_lower.starts_with("nt_qq")
        || fname_lower.starts_with("img_cmp_")
    {
        suspected_platforms.push(TransmissionPlatformHint {
            name: "QQ / 腾讯 QQ".to_owned(),
            confidence: 80.0,
            tier: EvidenceTier::StrongFingerprint,
            reasons_zh: vec!["文件名命中 QQ 客户端图片缓存或导出前缀".to_owned()],
            reasons_en: vec!["Filename matches QQ client export/cache prefix".to_owned()],
        });
    }

    if fname_lower.contains("discord") || fname_lower.starts_with("spoiler_") {
        suspected_platforms.push(TransmissionPlatformHint {
            name: "Discord".to_owned(),
            confidence: 78.0,
            tier: EvidenceTier::StrongFingerprint,
            reasons_zh: vec!["文件名包含 Discord 附件特征标识".to_owned()],
            reasons_en: vec!["Filename contains Discord attachment naming marker".to_owned()],
        });
    }

    if fname_lower.contains("telegram") || fname_lower.starts_with("photo_20") {
        suspected_platforms.push(TransmissionPlatformHint {
            name: "Telegram".to_owned(),
            confidence: 76.0,
            tier: EvidenceTier::StrongFingerprint,
            reasons_zh: vec!["文件名符合 Telegram 媒体导出命名规范".to_owned()],
            reasons_en: vec!["Filename matches Telegram media export pattern".to_owned()],
        });
    }

    if fname_lower.starts_with("comfyui_") || fname_lower.contains("comfyui") {
        suspected_platforms.push(TransmissionPlatformHint {
            name: "ComfyUI Local Export".to_owned(),
            confidence: 84.0,
            tier: EvidenceTier::StrongFingerprint,
            reasons_zh: vec!["文件名符合 ComfyUI 默认输出前缀 ComfyUI_".to_owned()],
            reasons_en: vec!["Filename matches default ComfyUI_ export prefix".to_owned()],
        });
    }

    if fname_lower.starts_with("screenshot_")
        || fname_lower.starts_with("screenshot ")
        || fname_lower.starts_with("snipaste")
        || fname_lower.contains("截屏")
        || fname_lower.contains("屏幕截图")
    {
        suspected_platforms.push(TransmissionPlatformHint {
            name: "System Screenshot / 系统截屏".to_owned(),
            confidence: 80.0,
            tier: EvidenceTier::StrongFingerprint,
            reasons_zh: vec!["文件名符合操作系统或截屏软件命名格式".to_owned()],
            reasons_en: vec!["Filename matches OS or screenshot capture convention".to_owned()],
        });
    }

    // 2. Probabilistic codec + resolution cap + stripped metadata inference
    let mut likely_reencoded = false;

    if let Some(jpg) = &container.codec.jpeg {
        let is_420 = jpg.chroma_subsampling.contains("4:2:0");
        let q = jpg.estimated_ijg_quality.unwrap_or(0);
        let matches_social_cap = matches!(max_dim, 690 | 1080 | 1280 | 1440 | 1920 | 2048)
            || matches!(min_dim, 690 | 1080 | 1280);

        if metadata_stripped && is_420 && (60..=88).contains(&q) {
            likely_reencoded = true;
            let already_has_wechat = suspected_platforms
                .iter()
                .any(|p| p.name.contains("WeChat"));
            if !already_has_wechat {
                let mut reasons_zh = vec![
                    "EXIF / XMP / IPTC 元数据全部剥离".to_owned(),
                    format!("JPEG 采用 4:2:0 抽样，估算质量 Q{q}（常见于社交平台二次压缩区间）"),
                ];
                let mut reasons_en = vec![
                    "EXIF, XMP, and IPTC metadata completely stripped".to_owned(),
                    format!("JPEG uses 4:2:0 subsampling with estimated quality Q{q} (typical social CDN range)"),
                ];
                let mut conf = 52.0f32;
                if matches_social_cap {
                    conf += 14.0;
                    reasons_zh.push(format!(
                        "分辨率 {image_width}x{image_height} 贴合常见社交平台长短边限幅（690/1080/1280/1440/2048）"
                    ));
                    reasons_en.push(format!(
                        "Dimensions {image_width}x{image_height} align with common social CDN dimension caps"
                    ));
                }
                let platform_label = if image_width == 690 {
                    "Weibo / 微博或网页图床（概率推断）"
                } else if matches!(max_dim, 1280 | 1440 | 1080) {
                    "WeChat / QQ / 即时通讯压缩传输（概率推断）"
                } else {
                    "Social CDN / 社交平台二次转码（概率推断）"
                };
                suspected_platforms.push(TransmissionPlatformHint {
                    name: platform_label.to_owned(),
                    confidence: conf.min(72.0),
                    tier: EvidenceTier::ProbabilityInference,
                    reasons_zh,
                    reasons_en,
                });
            }
        } else if !has_exif && jpg.matched_encoder_profiles.iter().any(|p| is_non_camera_encoder_profile(p)) {
            likely_reencoded = true;
        }
    }

    if let Some(png) = &container.codec.png {
        if png.has_idot && png.icc_profile_name.as_deref().is_some_and(|n| n.contains("Display P3")) {
            let already_ss = suspected_platforms.iter().any(|p| p.name.contains("Screenshot"));
            if !already_ss {
                suspected_platforms.push(TransmissionPlatformHint {
                    name: "Apple macOS / iOS Screenshot (Display P3)".to_owned(),
                    confidence: 74.0,
                    tier: EvidenceTier::StrongFingerprint,
                    reasons_zh: vec![
                        "包含 Apple 私有 iDOT 分块与 Display P3 色彩配置文件".to_owned(),
                    ],
                    reasons_en: vec![
                        "Contains Apple private iDOT chunk and Display P3 ICC profile".to_owned(),
                    ],
                });
            }
        } else if metadata_stripped && !has_icc && !png.has_time && png.idat_chunk_count > 0 {
            // Bare re-saved PNG without any metadata or color profile
            if png.inferred_encoders.iter().any(|e| {
                let l = e.to_ascii_lowercase();
                l.contains("pillow") || l.contains("canvas") || l.contains("chrome") || l.contains("sharp")
            }) {
                likely_reencoded = true;
            }
        }
    }

    if !suspected_platforms.is_empty() {
        likely_reencoded = likely_reencoded
            || suspected_platforms.iter().any(|p| {
                p.name.contains("WeChat")
                    || p.name.contains("QQ")
                    || p.name.contains("Discord")
                    || p.name.contains("Telegram")
                    || p.name.contains("Weibo")
                    || p.name.contains("Social CDN")
            });
    }

    // Build readable hop sequence
    if has_exif {
        inferred_hops_zh.push("保留 EXIF 元数据（尚未被社交平台彻底清洗）".to_owned());
        inferred_hops_en.push("EXIF metadata retained (not fully scrubbed by social CDN)".to_owned());
    } else {
        inferred_hops_zh.push("EXIF / XMP / IPTC 元数据缺失或已剥离".to_owned());
        inferred_hops_en.push("EXIF / XMP / IPTC metadata absent or stripped".to_owned());
    }
    if let Some(jpg) = &container.codec.jpeg {
        inferred_hops_zh.push(format!(
            "JPEG 编码层：{} · {} · 估算 Q{}",
            jpg.encoding_mode,
            jpg.chroma_subsampling,
            jpg.estimated_ijg_quality
                .map(|q| q.to_string())
                .unwrap_or_else(|| "未知".to_owned())
        ));
        inferred_hops_en.push(format!(
            "JPEG layer: {} · {} · est. Q{}",
            jpg.encoding_mode,
            jpg.chroma_subsampling,
            jpg.estimated_ijg_quality
                .map(|q| q.to_string())
                .unwrap_or_else(|| "N/A".to_owned())
        ));
    } else if let Some(png) = &container.codec.png {
        inferred_hops_zh.push(format!(
            "PNG 编码层：{}bit {} · {} 个 IDAT 分块",
            png.bit_depth, png.color_type, png.idat_chunk_count
        ));
        inferred_hops_en.push(format!(
            "PNG layer: {}bit {} · {} IDAT chunk(s)",
            png.bit_depth, png.color_type, png.idat_chunk_count
        ));
    }
    for plat in &suspected_platforms {
        inferred_hops_zh.push(format!(
            "疑似经由或导出自 {}（{}，参考置信度 {:.0}%）",
            plat.name,
            plat.tier.label_zh(),
            plat.confidence
        ));
        inferred_hops_en.push(format!(
            "Suspected platform/export: {} ({}, {:.0}% confidence)",
            plat.name,
            plat.tier.label_en(),
            plat.confidence
        ));
    }

    let (summary_zh, summary_en) = if let Some(top) = suspected_platforms.first() {
        (
            format!(
                "推断可能经由 {} 导出或传输（{}，参考置信度 {:.0}%）",
                top.name,
                top.tier.label_zh(),
                top.confidence
            ),
            format!(
                "Likely exported or transferred via {} ({}, {:.0}% confidence)",
                top.name,
                top.tier.label_en(),
                top.confidence
            ),
        )
    } else if metadata_stripped {
        (
            "元数据已剥离，可能经过网页另存、截屏或二次导出，但未命中特定社交平台命名指纹".to_owned(),
            "Metadata is stripped, suggesting web save, screenshot, or re-export without a specific platform marker".to_owned(),
        )
    } else {
        (
            "未见明显社交平台二次压缩特征，原始容器与元数据保存较完整".to_owned(),
            "No strong social-platform recompression pattern detected; container metadata appears intact".to_owned(),
        )
    };

    TransmissionPathReport {
        likely_reencoded,
        metadata_stripped,
        inferred_hops_zh,
        inferred_hops_en,
        suspected_platforms,
        summary_zh,
        summary_en,
    }
}

// ============================================================================
// Pillar 7 Builder — Creator Tool Fingerprints & Cross-Check Engine
// ============================================================================

fn collect_tool_fingerprints(
    container: &ContainerForensicsReport,
    ai_report: &AiDetectionReport,
    c2pa_full: &C2paFullReport,
    extended_platforms: &[PlatformSignatureHit],
    transmission: &TransmissionPathReport,
) -> Vec<ToolFingerprint> {
    let mut tools: Vec<ToolFingerprint> = Vec::new();
    let mut seen: HashSet<(String, String)> = HashSet::new();

    let mut push_tool = |name: String, category: ToolCategory, source: &str, tier: EvidenceTier| {
        let trimmed = name.trim();
        if trimmed.is_empty() {
            return;
        }
        let key = (trimmed.to_ascii_lowercase(), format!("{category:?}"));
        if seen.insert(key) {
            tools.push(ToolFingerprint {
                name: trimmed.to_owned(),
                category,
                source: source.to_owned(),
                tier,
            });
        }
    };

    // EXIF camera & software
    if let Some(exif) = &container.exif {
        if let Some(cam) = looks_like_camera_claim(exif.make.as_deref(), exif.model.as_deref()) {
            push_tool(cam, ToolCategory::Camera, "EXIF Make/Model", EvidenceTier::StrongFingerprint);
        } else if let Some(md) = &exif.model {
            push_tool(md.clone(), ToolCategory::Camera, "EXIF Model", EvidenceTier::StrongFingerprint);
        }
        if let Some(sw) = &exif.software {
            let cat = if is_editor_software(sw) {
                ToolCategory::Editor
            } else {
                ToolCategory::Encoder
            };
            push_tool(sw.clone(), cat, "EXIF Software", EvidenceTier::StrongFingerprint);
        }
        if exif.has_maker_note {
            if let Some(mv) = &exif.maker_note_vendor {
                push_tool(
                    format!("{mv} MakerNote"),
                    ToolCategory::Camera,
                    "EXIF MakerNote",
                    EvidenceTier::StrongFingerprint,
                );
            }
        }
    }

    // XMP creator & history software
    if let Some(xmp) = &container.xmp {
        if let Some(ct) = &xmp.creator_tool {
            let cat = if is_editor_software(ct) {
                ToolCategory::Editor
            } else {
                ToolCategory::Encoder
            };
            push_tool(ct.clone(), cat, "XMP CreatorTool", EvidenceTier::StrongFingerprint);
        }
        if xmp.has_camera_raw_edits {
            let crs_label = xmp
                .crs_version
                .as_deref()
                .map(|v| format!("Adobe Camera Raw / Lightroom ({v})"))
                .unwrap_or_else(|| "Adobe Camera Raw / Lightroom".to_owned());
            push_tool(crs_label, ToolCategory::Editor, "XMP CRS", EvidenceTier::StrongFingerprint);
        }
        for h in &xmp.history {
            if let Some(agent) = &h.software_agent {
                push_tool(
                    agent.clone(),
                    ToolCategory::Editor,
                    "XMP xmpMM:History",
                    EvidenceTier::StrongFingerprint,
                );
            }
        }
    }

    // IPTC / Photoshop 8BIM
    if let Some(iptc) = &container.iptc_8bim {
        if iptc.has_photoshop_8bim {
            push_tool(
                "Adobe Photoshop (8BIM Resource)".to_owned(),
                ToolCategory::Editor,
                "Photoshop 8BIM",
                EvidenceTier::StrongFingerprint,
            );
        }
        if let Some(prog) = &iptc.originating_program {
            push_tool(
                prog.clone(),
                ToolCategory::Editor,
                "IPTC OriginatingProgram",
                EvidenceTier::StrongFingerprint,
            );
        }
    }

    // C2PA generators & signing certificate
    for gen in &c2pa_full.detected_generators {
        let cat = if c2pa_full.has_ai_action {
            ToolCategory::AiGenerator
        } else if is_editor_software(gen) {
            ToolCategory::Editor
        } else {
            ToolCategory::Encoder
        };
        push_tool(gen.clone(), cat, "C2PA Claim Generator", EvidenceTier::HardEvidence);
    }

    // AI detection tools & extended platforms
    for t in &ai_report.detected_tools {
        push_tool(t.clone(), ToolCategory::AiGenerator, "AI Provenance", EvidenceTier::HardEvidence);
    }
    for hit in extended_platforms {
        let tier = if hit.strength == SignatureStrength::Strong {
            EvidenceTier::StrongFingerprint
        } else {
            EvidenceTier::ProbabilityInference
        };
        push_tool(
            format!("{} ({})", hit.platform_name_zh, hit.platform_name_en),
            ToolCategory::AiGenerator,
            &hit.source_field,
            tier,
        );
    }

    // Codec profiles
    if let Some(jpg) = &container.codec.jpeg {
        for prof in &jpg.matched_encoder_profiles {
            push_tool(prof.clone(), ToolCategory::Encoder, "JPEG DQT Fingerprint", EvidenceTier::StrongFingerprint);
        }
    }
    if let Some(png) = &container.codec.png {
        for enc in &png.inferred_encoders {
            let cat = if enc.to_ascii_lowercase().contains("screenshot")
                || enc.to_ascii_lowercase().contains("apple")
            {
                ToolCategory::Screenshot
            } else {
                ToolCategory::Encoder
            };
            push_tool(enc.clone(), cat, "PNG Codec Fingerprint", EvidenceTier::ProbabilityInference);
        }
    }

    // Suspected transmission platforms
    for plat in &transmission.suspected_platforms {
        let cat = if plat.name.contains("Screenshot") {
            ToolCategory::Screenshot
        } else if plat.name.contains("ComfyUI") {
            ToolCategory::AiGenerator
        } else {
            ToolCategory::SocialPlatform
        };
        push_tool(plat.name.clone(), cat, "Transmission Inference", plat.tier);
    }

    tools
}

#[allow(clippy::too_many_arguments)]
fn run_cross_check_engine(
    container: &ContainerForensicsReport,
    ai_report: &AiDetectionReport,
    neural_ensemble: Option<&NeuralEnsembleReport>,
    c2pa_full: &C2paFullReport,
    dwtdct_watermark: Option<&InvisibleWatermarkFinding>,
    extended_platforms: &[PlatformSignatureHit],
    ela: &ElaReport,
    block_grid: &BlockGridReport,
    copy_move: &CopyMoveReport,
    exif_thumbnail: Option<&ExifThumbnailReport>,
    timeline_anomalies: &[TimelineAnomaly],
    image_width: u32,
    image_height: u32,
) -> Vec<ContradictionFinding> {
    let mut findings = Vec::new();

    // Rule 1: Extension vs Magic Spoofing -> High / HardEvidence
    if container.magic.spoofing_detected {
        let decl = container
            .magic
            .declared_extension
            .as_deref()
            .unwrap_or("unknown");
        findings.push(ContradictionFinding {
            id: "MAGIC_EXTENSION_SPOOFING".to_owned(),
            severity: ContradictionSeverity::High,
            tier: EvidenceTier::HardEvidence,
            title_zh: "文件扩展名与真实二进制魔数不符".to_owned(),
            title_en: "File Extension Spoofs Actual Binary Magic".to_owned(),
            detail_zh: format!(
                "文件扩展名声称为 .{decl}，但二进制文件头（{}）实为 {}（{}）。",
                container.magic.magic_hex_preview,
                container.magic.format_label,
                container.magic.mime_type
            ),
            detail_en: format!(
                "Extension claims .{decl}, but binary header ({}) is actually {} ({}).",
                container.magic.magic_hex_preview,
                container.magic.format_label,
                container.magic.mime_type
            ),
            explain_zh: "有人仅修改了文件名后缀（例如把 JPG 改成 PNG），并未真正重新编码，常见于规避校验或混淆来源。".to_owned(),
            explain_en: "The filename extension was renamed without re-encoding the file (for example, renaming a JPEG to .png), which can obscure file origin.".to_owned(),
            involved_sources: vec!["Magic Bytes".to_owned(), "File Extension".to_owned()],
        });
    }

    // Rule 2: C2PA c2pa.hash.data Broken -> High / HardEvidence
    if let C2paHashStatus::Tampered {
        expected_hex,
        actual_hex,
    } = &c2pa_full.hash_status
    {
        findings.push(ContradictionFinding {
            id: "C2PA_DATA_HASH_BROKEN".to_owned(),
            severity: ContradictionSeverity::High,
            tier: EvidenceTier::HardEvidence,
            title_zh: "C2PA 内容凭据字节哈希校验失败（文件已被篡改）".to_owned(),
            title_en: "C2PA Data Hash Mismatch (File Tampered After Signing)".to_owned(),
            detail_zh: format!(
                "C2PA 清单声明摘要为 {}，当前文件实际计算摘要为 {}，表明签发后字节流遭到改动。",
                truncate_chars(expected_hex, 24),
                truncate_chars(actual_hex, 24)
            ),
            detail_en: format!(
                "C2PA manifest declares hash {}, whereas current bytes hash to {}, proving post-signing modification.",
                truncate_chars(expected_hex, 24),
                truncate_chars(actual_hex, 24)
            ),
            explain_zh: "C2PA 凭据就像加盖了防伪封条的快递箱，当前哈希对不上，说明图片内容在签名之后被修改过。".to_owned(),
            explain_en: "C2PA acts as a tamper-evident cryptographic seal; a hash mismatch proves bytes outside the manifest were altered after signing.".to_owned(),
            involved_sources: vec!["C2PA c2pa.hash.data".to_owned(), "Raw Container Bytes".to_owned()],
        });
    }

    // Rule 3: EXIF IFD1 Thumbnail vs Main Image Mismatch -> High / HardEvidence
    if let Some(thumb) = exif_thumbnail {
        if thumb.mismatch_detected {
            findings.push(ContradictionFinding {
                id: "EXIF_THUMBNAIL_MISMATCH".to_owned(),
                severity: ContradictionSeverity::High,
                tier: EvidenceTier::HardEvidence,
                title_zh: "EXIF 内嵌缩略图与主图内容严重不一致".to_owned(),
                title_en: "EXIF Embedded Thumbnail Mismatches Main Image".to_owned(),
                detail_zh: format!(
                    "已自动尝试 0/90/180/270 度旋转对齐（最佳 {} 度），结构相似度 SSIM 仅 {:.3}，感知哈希汉明距离达 {}。",
                    thumb.best_rotation_deg, thumb.ssim, thumb.phash_distance
                ),
                detail_en: format!(
                    "Across all 90-degree rotations (best {} deg), SSIM is only {:.3} with pHash Hamming distance {}.",
                    thumb.best_rotation_deg, thumb.ssim, thumb.phash_distance
                ),
                explain_zh: "图片内部保存着旧版本的 EXIF 缩略图，但主图画面已经被大幅修改或裁剪，而编辑工具没有同步刷新缩略图。".to_owned(),
                explain_en: "The embedded EXIF thumbnail still depicts an earlier version of the photo while the main image was altered or cropped without updating the thumbnail.".to_owned(),
                involved_sources: vec!["EXIF IFD1 Thumbnail".to_owned(), "Main Pixel Canvas".to_owned()],
            });
        }
    }

    // Helper: detect claimed camera brand in EXIF
    let claimed_camera = container
        .exif
        .as_ref()
        .and_then(|e| looks_like_camera_claim(e.make.as_deref(), e.model.as_deref()));

    // Rule 4: Camera EXIF Claim vs Missing MakerNote or Non-Camera Codec / Editor Software
    if let (Some(exif), Some(camera_name)) = (&container.exif, &claimed_camera) {
        let editor_sw = exif
            .software
            .as_deref()
            .filter(|s| is_editor_software(s))
            .map(str::to_owned)
            .or_else(|| {
                container
                    .xmp
                    .as_ref()
                    .and_then(|x| x.creator_tool.as_deref())
                    .filter(|s| is_editor_software(s))
                    .map(str::to_owned)
            })
            .or_else(|| {
                container
                    .iptc_8bim
                    .as_ref()
                    .filter(|i| i.has_photoshop_8bim)
                    .map(|_| "Adobe Photoshop (8BIM)".to_owned())
            });

        let non_camera_codec = container.codec.jpeg.as_ref().and_then(|jpg| {
            jpg.matched_encoder_profiles
                .iter()
                .find(|p| is_non_camera_encoder_profile(p))
                .cloned()
        });

        let missing_maker_note = !exif.has_maker_note;

        let mut reasons_zh = Vec::new();
        let mut reasons_en = Vec::new();
        let mut sources = vec!["EXIF Camera Make/Model".to_owned()];

        if let Some(ed) = &editor_sw {
            reasons_zh.push(format!("检测到后期编辑软件标识（{ed}）"));
            reasons_en.push(format!("Post-processing editor signature detected ({ed})"));
            sources.push("Software / XMP / 8BIM".to_owned());
        }
        if let Some(nc) = &non_camera_codec {
            reasons_zh.push(format!("JPEG 量化表匹配非相机编码器（{nc}）"));
            reasons_en.push(format!("JPEG quantization table matches non-camera encoder ({nc})"));
            sources.push("JPEG DQT".to_owned());
        }
        if missing_maker_note {
            reasons_zh.push("缺少厂商原厂 MakerNote 私有数据块".to_owned());
            reasons_en.push("Original manufacturer MakerNote block is absent".to_owned());
            sources.push("EXIF MakerNote".to_owned());
        }

        if editor_sw.is_some() || non_camera_codec.is_some() {
            let severity = if (editor_sw.is_some() && non_camera_codec.is_some())
                || (missing_maker_note && (editor_sw.is_some() || non_camera_codec.is_some()))
            {
                ContradictionSeverity::High
            } else {
                ContradictionSeverity::Medium
            };
            findings.push(ContradictionFinding {
                id: "CAMERA_EXIF_VS_EDITOR_OR_CODEC".to_owned(),
                severity,
                tier: EvidenceTier::StrongFingerprint,
                title_zh: "声称相机直出 EXIF，但编码器或软件指向后期编辑".to_owned(),
                title_en: "Camera EXIF Conflicts With Editor Software or Codec".to_owned(),
                detail_zh: format!(
                    "EXIF 声称由 {camera_name} 拍摄，但同时存在：{}。",
                    reasons_zh.join("；")
                ),
                detail_en: format!(
                    "EXIF claims capture by {camera_name}, yet {}.",
                    reasons_en.join("; ")
                ),
                explain_zh: "这张图保留了相机型号信息，但实际保存时经过了修图软件或第三方编码库重新导出，并非原机直出原片。".to_owned(),
                explain_en: "Camera tags remain in EXIF, but the file was re-saved through an image editor or software encoder rather than coming straight from the camera.".to_owned(),
                involved_sources: sources,
            });
        } else if missing_maker_note
            && matches!(
                container.magic.detected_format,
                DetectedFileFormat::Jpeg | DetectedFileFormat::Png | DetectedFileFormat::Apng
            )
        {
            findings.push(ContradictionFinding {
                id: "CAMERA_EXIF_MISSING_MAKERNOTE".to_owned(),
                severity: ContradictionSeverity::Medium,
                tier: EvidenceTier::StrongFingerprint,
                title_zh: "声称相机 EXIF 但缺失原厂 MakerNote".to_owned(),
                title_en: "Camera EXIF Present Without Manufacturer MakerNote".to_owned(),
                detail_zh: format!(
                    "EXIF 标注拍摄设备为 {camera_name}，但未包含厂商私有 MakerNote（常见于二次转存或人工写入 EXIF）。"
                ),
                detail_en: format!(
                    "EXIF declares {camera_name} but omits the proprietary MakerNote block (common after re-encoding or synthetic EXIF injection)."
                ),
                explain_zh: "主流手机和相机直出照片通常会附带厂商私有参数块（MakerNote），缺失该结构说明图片可能被转存过或 EXIF 为后期补写。".to_owned(),
                explain_en: "Genuine camera JPEGs normally include a proprietary MakerNote; its absence suggests re-saving or manually injected EXIF.".to_owned(),
                involved_sources: vec!["EXIF Make/Model".to_owned(), "EXIF MakerNote".to_owned()],
            });
        }
    }

    // Rule 5: EXIF PixelXDimension / PixelYDimension vs Actual Width / Height -> Medium / HardEvidence
    if let Some(exif) = &container.exif {
        if let (Some(ew), Some(eh)) = (exif.exif_image_width, exif.exif_image_height) {
            if ew > 0 && eh > 0 && image_width > 0 && image_height > 0 {
                let exact_match = ew == image_width && eh == image_height;
                let rotated_match = ew == image_height && eh == image_width;
                if !exact_match && !rotated_match {
                    findings.push(ContradictionFinding {
                        id: "EXIF_DIMENSIONS_MISMATCH".to_owned(),
                        severity: ContradictionSeverity::Medium,
                        tier: EvidenceTier::HardEvidence,
                        title_zh: "EXIF 记录尺寸与实际像素分辨率不一致".to_owned(),
                        title_en: "EXIF Pixel Dimensions Differ From Actual Image Size".to_owned(),
                        detail_zh: format!(
                            "EXIF 记录原始分辨率为 {ew}x{eh}，但当前图像实际尺寸为 {image_width}x{image_height}。"
                        ),
                        detail_en: format!(
                            "EXIF declares {ew}x{eh}, whereas the decoded canvas is {image_width}x{image_height}."
                        ),
                        explain_zh: "图像在保存后被裁剪或缩放过，但修改工具没有同步更新 EXIF 里的宽高字段。".to_owned(),
                        explain_en: "The image was cropped or resized without updating the EXIF PixelXDimension and PixelYDimension tags.".to_owned(),
                        involved_sources: vec!["EXIF Dimensions".to_owned(), "Image Header".to_owned()],
                    });
                }
            }
        }
    }

    // Rule 6: Camera EXIF Claim vs Hard AI Evidence / Stealth / C2PA AI / DWT-DCT / Strong Neural (>= 0.80)
    if let Some(camera_name) = &claimed_camera {
        let has_hard_ai = ai_report.has_hard_evidence
            || c2pa_full.has_ai_action
            || ai_report.national_aigc.is_some()
            || ai_report.stealth_watermark.is_some()
            || extended_platforms
                .iter()
                .any(|p| p.strength == SignatureStrength::Strong);
        let has_strong_dwtdct = dwtdct_watermark
            .is_some_and(|w| w.tier == WatermarkConfidenceTier::StrongFingerprint);
        let neural_high_ai = ai_report
            .neural_result
            .as_ref()
            .filter(|n| n.ai_probability >= 0.80);

        if has_hard_ai || has_strong_dwtdct || neural_high_ai.is_some() {
            let mut ai_clues_zh = Vec::new();
            let mut ai_clues_en = Vec::new();
            let mut sources = vec!["EXIF Camera Make/Model".to_owned()];

            if ai_report.has_hard_evidence || ai_report.national_aigc.is_some() {
                ai_clues_zh.push("命中硬性 AI 生成元数据或国标 AIGC 标识".to_owned());
                ai_clues_en.push("hard AI generation metadata or National AIGC marker".to_owned());
                sources.push("AI Hard Metadata".to_owned());
            }
            if c2pa_full.has_ai_action {
                ai_clues_zh.push("C2PA 清单声明为 AI 算法生成".to_owned());
                ai_clues_en.push("C2PA AI generation action".to_owned());
                sources.push("C2PA Manifest".to_owned());
            }
            if ai_report.stealth_watermark.is_some() {
                ai_clues_zh.push("检出 Stealth 隐形水印".to_owned());
                ai_clues_en.push("Stealth invisible watermark".to_owned());
                sources.push("Stealth Watermark".to_owned());
            }
            if has_strong_dwtdct {
                ai_clues_zh.push("检出 DWT-DCT 频域隐形水印".to_owned());
                ai_clues_en.push("DWT-DCT frequency invisible watermark".to_owned());
                sources.push("DWT-DCT Watermark".to_owned());
            }
            if let Some(n) = neural_high_ai {
                ai_clues_zh.push(format!(
                    "离线神经网络模型 {} 判定 AI 概率高达 {:.1}%",
                    n.model_name,
                    n.ai_probability * 100.0
                ));
                ai_clues_en.push(format!(
                    "offline neural detector {} predicts {:.1}% AI probability",
                    n.model_name,
                    n.ai_probability * 100.0
                ));
                sources.push("Neural AI Model".to_owned());
            }

            let tier = if has_hard_ai {
                EvidenceTier::HardEvidence
            } else {
                EvidenceTier::StrongFingerprint
            };
            findings.push(ContradictionFinding {
                id: "CAMERA_EXIF_VS_AI_EVIDENCE".to_owned(),
                severity: ContradictionSeverity::High,
                tier,
                title_zh: "声称相机实拍 EXIF，但检出强 AI 生成证据".to_owned(),
                title_en: "Camera EXIF Contradicts Strong AI Generation Evidence".to_owned(),
                detail_zh: format!(
                    "文件 EXIF 声称由 {camera_name} 拍摄，但同时存在：{}，疑似人工伪造相机 EXIF 以掩盖 AI 来源。",
                    ai_clues_zh.join("；")
                ),
                detail_en: format!(
                    "EXIF claims capture by {camera_name}, yet the file exhibits {}, suggesting spoofed camera metadata to disguise AI origin.",
                    ai_clues_en.join("; ")
                ),
                explain_zh: "真相机不会凭空写入 AI 生成参数或隐形水印，这种情况高度疑似把 AI 图套上了假相机信息。".to_owned(),
                explain_en: "Real cameras do not emit AI generation metadata or AI watermarks; this strongly suggests fake camera EXIF was grafted onto an AI image.".to_owned(),
                involved_sources: sources,
            });
        }
    }

    // Rule 7: Timeline Paradox -> Medium / StrongFingerprint
    let significant_time_anomalies: Vec<&TimelineAnomaly> = timeline_anomalies
        .iter()
        .filter(|a| a.severity >= ContradictionSeverity::Medium)
        .collect();
    if !significant_time_anomalies.is_empty() {
        let titles_zh: Vec<&str> = significant_time_anomalies
            .iter()
            .map(|a| a.title_zh.as_str())
            .collect();
        let titles_en: Vec<&str> = significant_time_anomalies
            .iter()
            .map(|a| a.title_en.as_str())
            .collect();
        findings.push(ContradictionFinding {
            id: "TIMELINE_PARADOX".to_owned(),
            severity: ContradictionSeverity::Medium,
            tier: EvidenceTier::StrongFingerprint,
            title_zh: "元数据时间戳存在先后倒置或异常冲突".to_owned(),
            title_en: "Chronological Paradox Across Metadata Timestamps".to_owned(),
            detail_zh: format!(
                "共检出 {} 处时间线悖论：{}。",
                significant_time_anomalies.len(),
                titles_zh.join("；")
            ),
            detail_en: format!(
                "Detected {} timeline contradiction(s): {}.",
                significant_time_anomalies.len(),
                titles_en.join("; ")
            ),
            explain_zh: "修改时间不可能早于拍摄时间，也不应出现不合理的未来年份，说明时间戳曾被篡改或跨文件拼接。".to_owned(),
            explain_en: "Modification timestamps should not precede original capture dates or lie in the future, indicating timestamp tampering or metadata splicing.".to_owned(),
            involved_sources: vec!["EXIF / XMP / C2PA Timeline".to_owned()],
        });
    }

    // Rule 8: Container Polyglot / Trailing Archive Data -> High or Medium / HardEvidence
    if container.magic.boundary.polyglot_detected {
        let trail_fmt = container
            .magic
            .boundary
            .trailing_magic_format
            .map(|f| f.label())
            .unwrap_or("Embedded Payload");
        findings.push(ContradictionFinding {
            id: "CONTAINER_POLYGLOT_TRAILING".to_owned(),
            severity: ContradictionSeverity::High,
            tier: EvidenceTier::HardEvidence,
            title_zh: "容器末尾夹带可识别的隐藏文件（图种 / 多态容器）".to_owned(),
            title_en: "Polyglot Trailing File Detected Beyond Image End".to_owned(),
            detail_zh: format!(
                "图像主容器结束后仍存在 {} 字节尾部数据，并识别出嵌套格式 {}。",
                container.magic.boundary.trailing_byte_count, trail_fmt
            ),
            detail_en: format!(
                "{} trailing bytes found after container EOF carrying a secondary {} signature.",
                container.magic.boundary.trailing_byte_count, trail_fmt
            ),
            explain_zh: "正常图片在结束标记之后不会再附加另一个压缩包或文件，这是典型的图种拼接或尾部隐写行为。".to_owned(),
            explain_en: "Standard images terminate cleanly at EOF; an embedded archive or secondary file signature after EOF indicates a polyglot payload.".to_owned(),
            involved_sources: vec!["Container Boundary".to_owned(), "Trailing Magic".to_owned()],
        });
    } else if container.magic.boundary.trailing_byte_count > 0 {
        findings.push(ContradictionFinding {
            id: "CONTAINER_TRAILING_BYTES".to_owned(),
            severity: ContradictionSeverity::Medium,
            tier: EvidenceTier::HardEvidence,
            title_zh: "图像结束标记后存在多余尾部数据".to_owned(),
            title_en: "Extra Trailing Data After Container EOF".to_owned(),
            detail_zh: format!(
                "主图像容器结束后残留 {} 字节非图像数据。",
                container.magic.boundary.trailing_byte_count
            ),
            detail_en: format!(
                "{} extra trailing bytes remain beyond the nominal image container boundary.",
                container.magic.boundary.trailing_byte_count
            ),
            explain_zh: "图片末尾附带了额外字节，可能是隐写载荷、未清理的缓存尾部或第三方工具附加信息。".to_owned(),
            explain_en: "Extra bytes appended after EOF may contain hidden payloads, proprietary metadata trailers, or truncated data.".to_owned(),
            involved_sources: vec!["Container Boundary".to_owned()],
        });
    }

    // Rule 9: Local Tamper Signal (Copy-Move OR Corroborated ELA + BlockGrid)
    let cm_max_sim = copy_move
        .matches
        .iter()
        .map(|m| m.similarity)
        .fold(0.0_f32, f32::max);
    let cm_is_exceptional = (copy_move.anomaly_score >= 78.0
        && copy_move.total_cloned_blocks >= 16
        && cm_max_sim >= 98.5)
        || ela.anomaly_score >= 55.0
        || block_grid.anomaly_score >= 55.0;

    if !copy_move.matches.is_empty() && copy_move.anomaly_score >= 30.0 {
        let (severity, tier) = if cm_is_exceptional {
            (ContradictionSeverity::High, EvidenceTier::StrongFingerprint)
        } else {
            (
                ContradictionSeverity::Medium,
                EvidenceTier::ProbabilityInference,
            )
        };
        findings.push(ContradictionFinding {
            id: "LOCAL_TAMPER_COPY_MOVE".to_owned(),
            severity,
            tier,
            title_zh: "检出疑似同图复制粘贴（Copy-Move）克隆区域".to_owned(),
            title_en: "Suspected Copy-Move Cloned Regions Detected".to_owned(),
            detail_zh: format!(
                "定位到 {} 组高相似克隆区块对（覆盖 {} 个验证块，最高相似度 {:.1}%，异常分 {:.1}/100）。",
                copy_move.matches.len(),
                copy_move.total_cloned_blocks,
                cm_max_sim,
                copy_move.anomaly_score
            ),
            detail_en: format!(
                "Located {} matched clone region pair(s) across {} verified blocks (peak similarity {:.1}%, score {:.1}/100).",
                copy_move.matches.len(),
                copy_move.total_cloned_blocks,
                cm_max_sim,
                copy_move.anomaly_score
            ),
            explain_zh: "画面中存在两处非周期纹理却高度相似的像素块，常见于仿制图章涂抹遮挡或物体复制，建议结合 Copy-Move 画布叠加视图人工复核。".to_owned(),
            explain_en: "Distinct non-periodic areas share highly similar textured patches, consistent with clone-stamp erasure or object duplication; inspect the Copy-Move canvas overlay to verify.".to_owned(),
            involved_sources: vec!["Copy-Move Clone Detector".to_owned()],
        });
    } else if ela.anomaly_score >= 60.0
        && block_grid.anomaly_score >= 55.0
        && block_grid.blockiness_score >= 16.0
    {
        let severity = if ela.anomaly_score >= 68.0
            && block_grid.anomaly_score >= 60.0
            && block_grid.blockiness_score >= 22.0
        {
            ContradictionSeverity::High
        } else {
            ContradictionSeverity::Medium
        };
        findings.push(ContradictionFinding {
            id: "LOCAL_TAMPER_ELA_BLOCKGRID".to_owned(),
            severity,
            tier: EvidenceTier::ProbabilityInference,
            title_zh: "ELA 误差级与 JPEG 块网格双重局部异常".to_owned(),
            title_en: "Corroborated ELA and JPEG Block-Grid Local Anomaly".to_owned(),
            detail_zh: format!(
                "ELA 局部异常分 {:.1}/100（{} 处热点）且 8x8 块网格/双压缩幽灵异常分 {:.1}/100，两项像素取证指标同时偏高。",
                ela.anomaly_score,
                ela.hotspot_rects.len(),
                block_grid.anomaly_score
            ),
            detail_en: format!(
                "Both ELA ({:.1}/100, {} hotspot(s)) and 8x8 Block-Grid/Ghost ({:.1}/100) flag localized compression inconsistencies.",
                ela.anomaly_score,
                ela.hotspot_rects.len(),
                block_grid.anomaly_score
            ),
            explain_zh: "画面局部区域的压缩误差和网格相位与周围背景明显不一致，建议在画布叠加 ELA 与块网格热力图逐块复核。".to_owned(),
            explain_en: "Localized compression error and 8x8 grid phase diverge from surrounding regions; inspect ELA and block-grid overlays on the canvas.".to_owned(),
            involved_sources: vec!["ELA Heatmap".to_owned(), "JPEG 8x8 Block-Grid".to_owned()],
        });
    } else if (ela.anomaly_score >= 70.0 && !ela.hotspot_rects.is_empty())
        || (block_grid.anomaly_score >= 65.0 && block_grid.blockiness_score >= 16.0)
    {
        findings.push(ContradictionFinding {
            id: "LOCAL_TAMPER_PIXEL_SIGNAL".to_owned(),
            severity: ContradictionSeverity::Medium,
            tier: EvidenceTier::ProbabilityInference,
            title_zh: "局部像素压缩误差或块网格分布异常".to_owned(),
            title_en: "Localized Compression or Block-Grid Anomaly".to_owned(),
            detail_zh: format!(
                "ELA 异常分 {:.1}/100（{} 处热点），块网格/双压缩异常分 {:.1}/100，局部区域压缩特征不均匀。",
                ela.anomaly_score,
                ela.hotspot_rects.len(),
                block_grid.anomaly_score
            ),
            detail_en: format!(
                "ELA score {:.1}/100 ({} hotspot(s)) and Block-Grid score {:.1}/100 show uneven local compression traits.",
                ela.anomaly_score,
                ela.hotspot_rects.len(),
                block_grid.anomaly_score
            ),
            explain_zh: "高对比边缘或局部贴图可能造成误差级差异，此项属于概率统计提示，请结合画布定位框人工复核。".to_owned(),
            explain_en: "Sharp edges or spliced overlays can cause elevated local compression error; treat as a probabilistic cue and verify visually.".to_owned(),
            involved_sources: vec!["ELA / Block-Grid".to_owned()],
        });
    }

    // Rule 10: Neural Local/Face vs Background Contrast (Suspected Local Face-Swap / AI Inpainting)
    if let Some(ens) = neural_ensemble {
        if ens.recommendation == EnsembleRecommendationKind::LocalFaceSwapOrInpaint {
            let agreeing_models = ens
                .model_entries
                .iter()
                .filter(|e| {
                    e.effective_prob >= 0.65
                        || e.face_max_prob.is_some_and(|p| p >= 0.65)
                        || e.three_class_face.is_some_and(|tc| tc.deepfake >= 0.55)
                })
                .count();
            let tier = if agreeing_models >= 2 || ens.effective_ai_probability >= 0.80 {
                EvidenceTier::StrongFingerprint
            } else {
                EvidenceTier::ProbabilityInference
            };
            let severity = if agreeing_models >= 2
                || (ens.effective_ai_probability >= 0.85 && ens.local_vs_bg_delta >= 0.45)
            {
                ContradictionSeverity::High
            } else {
                ContradictionSeverity::Medium
            };

            let focus_pct = ens
                .face_consensus_prob
                .unwrap_or(ens.local_peak_prob)
                .max(ens.effective_ai_probability)
                * 100.0;
            let bg_pct = ens.background_consensus_prob * 100.0;
            let delta_pct = ens.local_vs_bg_delta * 100.0;
            let face_count = ens.detected_faces.len();

            let top_model = ens
                .model_entries
                .iter()
                .max_by(|a, b| a.effective_prob.total_cmp(&b.effective_prob))
                .map(|m| m.model_name.as_str())
                .unwrap_or("多模型联合复核");

            let (detail_zh, detail_en) = if face_count > 0 || ens.face_consensus_prob.is_some() {
                (
                    format!(
                        "检测到 {} 处人脸区域，专精模型 {} 等给出人脸/局部伪造峰值 {:.0}%，而周围背景中位仅 {:.0}%（局部对比反差 {:.0}%，有效风险 {:.0}%）。",
                        face_count.max(1),
                        top_model,
                        focus_pct,
                        bg_pct,
                        delta_pct,
                        ens.effective_ai_probability * 100.0
                    ),
                    format!(
                        "Detected {} face region(s) where specialist {} peaked at {:.0}% fake probability versus {:.0}% background median (contrast delta {:.0}%, effective risk {:.0}%).",
                        face_count.max(1),
                        top_model,
                        focus_pct,
                        bg_pct,
                        delta_pct,
                        ens.effective_ai_probability * 100.0
                    ),
                )
            } else {
                (
                    format!(
                        "非人脸局部扫描区域峰值达 {:.0}%，而周围背景中位仅 {:.0}%（局部对比反差 {:.0}%，领衔模型 {}）。",
                        focus_pct, bg_pct, delta_pct, top_model
                    ),
                    format!(
                        "Non-face local tile peaked at {:.0}% versus {:.0}% background median (contrast delta {:.0}%, lead model {}).",
                        focus_pct, bg_pct, delta_pct, top_model
                    ),
                )
            };

            findings.push(ContradictionFinding {
                id: "LOCAL_NEURAL_FACESWAP_CONTRAST".to_owned(),
                severity,
                tier,
                title_zh: "神经局部/人脸对比异常：疑似局部换脸或 AI 重绘".to_owned(),
                title_en: "Neural Local/Face Contrast Anomaly: Suspected Face-Swap or AI Inpainting"
                    .to_owned(),
                detail_zh,
                detail_en,
                explain_zh: "真实照片若只替换了人脸或局部重绘，整图背景仍呈现自然实拍统计，但人脸裁剪与局部扫描块会出现极高的合成/换脸概率反差，建议结合神经局部热力图画布复核边界。".to_owned(),
                explain_en: "When an authentic photo undergoes local face-swapping or AI inpainting, the background stays organic while cropped face or local tiles spike sharply; inspect the neural local heatmap overlay to verify boundaries.".to_owned(),
                involved_sources: vec![
                    "Neural Ensemble Consensus".to_owned(),
                    "Face / Local Tile Contrast".to_owned(),
                ],
            });
        }
    }

    // Sort High -> Medium -> Low
    findings.sort_by(|a, b| b.severity.cmp(&a.severity).then_with(|| a.id.cmp(&b.id)));
    findings
}

// ============================================================================
// Pillar 8 Builder — Unified AI & Processing Provenance Chain Graph
// ============================================================================

fn extract_comfyui_workflow_summary(workflow_json: &str) -> Option<(String, String)> {
    let val: serde_json::Value = serde_json::from_str(workflow_json).ok()?;
    let mut checkpoints = Vec::new();
    let mut loras = Vec::new();
    let mut samplers = Vec::new();
    let mut upscalers = Vec::new();
    let mut node_count = 0usize;

    let mut inspect_node = |class_type: &str, inputs_or_widgets: Option<&serde_json::Value>| {
        node_count += 1;
        let lower = class_type.to_ascii_lowercase();
        let first_str = inputs_or_widgets.and_then(|v| match v {
            serde_json::Value::Array(arr) => arr.iter().find_map(|x| x.as_str()).map(str::to_owned),
            serde_json::Value::Object(map) => [
                "ckpt_name",
                "unet_name",
                "lora_name",
                "model_name",
                "sampler_name",
                "upscale_method",
            ]
            .iter()
            .find_map(|k| map.get(*k).and_then(|x| x.as_str()))
            .map(str::to_owned),
            _ => None,
        });

        if lower.contains("checkpoint") || lower.contains("unetloader") {
            push_unique_str(&mut checkpoints, first_str.unwrap_or_else(|| class_type.to_owned()));
        } else if lower.contains("lora") {
            push_unique_str(&mut loras, first_str.unwrap_or_else(|| class_type.to_owned()));
        } else if lower.contains("sampler") {
            push_unique_str(&mut samplers, first_str.unwrap_or_else(|| class_type.to_owned()));
        } else if lower.contains("upscale") || lower.contains("detailer") || lower.contains("inpaint") {
            push_unique_str(&mut upscalers, first_str.unwrap_or_else(|| class_type.to_owned()));
        }
    };

    if let Some(nodes) = val.get("nodes").and_then(|n| n.as_array()) {
        for n in nodes {
            if let Some(ct) = n.get("type").and_then(|t| t.as_str()) {
                inspect_node(ct, n.get("widgets_values"));
            }
        }
    } else if let Some(map) = val.as_object() {
        for (_id, node) in map {
            if let Some(ct) = node.get("class_type").and_then(|t| t.as_str()) {
                inspect_node(ct, node.get("inputs"));
            }
        }
    }

    if node_count == 0 {
        return None;
    }

    let mut parts_zh = vec![format!("共 {node_count} 个工作流节点")];
    let mut parts_en = vec![format!("{node_count} workflow node(s)")];
    if !checkpoints.is_empty() {
        parts_zh.push(format!("底模: {}", checkpoints.join(", ")));
        parts_en.push(format!("Base model: {}", checkpoints.join(", ")));
    }
    if !loras.is_empty() {
        parts_zh.push(format!("LoRA: {}", loras.join(", ")));
        parts_en.push(format!("LoRA: {}", loras.join(", ")));
    }
    if !samplers.is_empty() {
        parts_zh.push(format!("采样器: {}", samplers.join(", ")));
        parts_en.push(format!("Sampler: {}", samplers.join(", ")));
    }
    if !upscalers.is_empty() {
        parts_zh.push(format!("放大/重绘: {}", upscalers.join(", ")));
        parts_en.push(format!("Upscale/Refine: {}", upscalers.join(", ")));
    }

    Some((parts_zh.join(" · "), parts_en.join(" · ")))
}

#[allow(clippy::too_many_arguments)]
fn build_provenance_chain(
    container: &ContainerForensicsReport,
    ai_report: &AiDetectionReport,
    c2pa_full: &C2paFullReport,
    dwtdct_watermark: Option<&InvisibleWatermarkFinding>,
    extended_platforms: &[PlatformSignatureHit],
    transmission: &TransmissionPathReport,
    file_ctx: &FileContextHint,
    image_width: u32,
    image_height: u32,
) -> Vec<ProvenanceNode> {
    let mut nodes: Vec<ProvenanceNode> = Vec::new();
    let mut next_step = 1usize;

    let c2pa_verified = match c2pa_full.hash_status {
        C2paHashStatus::Verified => Some(true),
        C2paHashStatus::Tampered { .. } => Some(false),
        _ => None,
    };

    // 1. Optional C2PA parent ingredient origin
    if let Some(manifest) = &c2pa_full.active_manifest {
        for ing in &manifest.ingredients {
            let ing_title = ing
                .title
                .clone()
                .or_else(|| ing.claim_generator.clone())
                .unwrap_or_else(|| "Parent Ingredient".to_owned());
            let rel = ing.relationship.as_deref().unwrap_or("parentOf");
            nodes.push(ProvenanceNode {
                step_index: next_step,
                kind: ProvenanceStageKind::Origin,
                title_zh: "C2PA 上游原始素材".to_owned(),
                title_en: "C2PA Parent Ingredient".to_owned(),
                actor_tool: ing_title.clone(),
                timestamp: None,
                tier: EvidenceTier::HardEvidence,
                detail_zh: format!(
                    "C2PA 清单声明上游素材（关系: {rel}，格式: {}）。",
                    ing.format.as_deref().unwrap_or("未标注")
                ),
                detail_en: format!(
                    "C2PA manifest references parent ingredient (relationship: {rel}, format: {}).",
                    ing.format.as_deref().unwrap_or("unspecified")
                ),
                verified: c2pa_verified,
            });
            next_step += 1;
        }
    }

    // 2. Primary Origin Node (AI Generator vs Camera Capture vs Screenshot vs Unknown)
    let has_hard_ai_origin = ai_report.ai_metadata.is_some()
        || ai_report.national_aigc.is_some()
        || ai_report.stealth_watermark.is_some()
        || c2pa_full.has_ai_action
        || !extended_platforms.is_empty()
        || dwtdct_watermark.is_some();

    if has_hard_ai_origin {
        let mut tool_names = Vec::new();
        if let Some(ai_meta) = &ai_report.ai_metadata {
            push_unique_str(&mut tool_names, ai_meta.source.label().to_owned());
            if let Some(m) = &ai_meta.model {
                push_unique_str(&mut tool_names, format!("Model: {m}"));
            }
        }
        if let Some(aigc) = &ai_report.national_aigc {
            if let Some(prod) = &aigc.content_producer {
                push_unique_str(&mut tool_names, format!("国标 AIGC ({prod})"));
            } else {
                push_unique_str(&mut tool_names, "国标 AIGC 标识".to_owned());
            }
        }
        for hit in extended_platforms.iter().take(2) {
            push_unique_str(&mut tool_names, hit.platform_name_zh.clone());
        }
        if let Some(sw) = &ai_report.stealth_watermark {
            push_unique_str(&mut tool_names, format!("Stealth ({})", sw.mode));
        }
        if let Some(dw) = dwtdct_watermark {
            push_unique_str(
                &mut tool_names,
                dw.matched_signature
                    .clone()
                    .unwrap_or_else(|| dw.algorithm.clone()),
            );
        }
        if tool_names.is_empty() {
            if let Some(gen) = c2pa_full.detected_generators.first() {
                tool_names.push(gen.clone());
            } else {
                tool_names.push("AI Image Generator".to_owned());
            }
        }

        let tier = if ai_report.has_hard_evidence
            || ai_report.national_aigc.is_some()
            || c2pa_full.has_ai_action
            || ai_report.stealth_watermark.is_some()
        {
            EvidenceTier::HardEvidence
        } else if dwtdct_watermark.is_some_and(|w| w.tier == WatermarkConfidenceTier::StrongFingerprint)
            || extended_platforms.iter().any(|p| p.strength == SignatureStrength::Strong)
        {
            EvidenceTier::StrongFingerprint
        } else {
            EvidenceTier::ProbabilityInference
        };

        let mut detail_zh = Vec::new();
        let mut detail_en = Vec::new();
        if let Some(ai_meta) = &ai_report.ai_metadata {
            if let Some(seed) = &ai_meta.seed {
                detail_zh.push(format!("Seed: {seed}"));
                detail_en.push(format!("Seed: {seed}"));
            }
            if let Some(steps) = &ai_meta.steps {
                detail_zh.push(format!("Steps: {steps}"));
                detail_en.push(format!("Steps: {steps}"));
            }
            if let Some(prompt) = &ai_meta.positive_prompt {
                let snip = truncate_chars(prompt, 72);
                detail_zh.push(format!("Prompt: {snip}"));
                detail_en.push(format!("Prompt: {snip}"));
            }
        }
        if let Some(aigc) = &ai_report.national_aigc {
            detail_zh.push(format!(
                "国标 AIGC Label={} · 生产商={}",
                aigc.label.as_deref().unwrap_or("-"),
                aigc.content_producer.as_deref().unwrap_or("-")
            ));
            detail_en.push(format!(
                "National AIGC Label={} · Producer={}",
                aigc.label.as_deref().unwrap_or("-"),
                aigc.content_producer.as_deref().unwrap_or("-")
            ));
        }
        if detail_zh.is_empty() {
            detail_zh.push("检出 AI 生成平台指纹或隐形水印凭据。".to_owned());
            detail_en.push("AI generation platform signature or invisible watermark detected.".to_owned());
        }

        nodes.push(ProvenanceNode {
            step_index: next_step,
            kind: ProvenanceStageKind::Origin,
            title_zh: "AI 图像生成源头".to_owned(),
            title_en: "AI Image Generation Origin".to_owned(),
            actor_tool: tool_names.join(" / "),
            timestamp: c2pa_full
                .active_manifest
                .as_ref()
                .and_then(|m| m.actions.first().and_then(|a| a.when.clone())),
            tier,
            detail_zh: detail_zh.join(" · "),
            detail_en: detail_en.join(" · "),
            verified: if c2pa_full.has_ai_action { c2pa_verified } else { None },
        });
        next_step += 1;

        // 2B. AI Workflow sub-step (ComfyUI JSON or A1111 Hires/ControlNet params)
        if let Some(ai_meta) = &ai_report.ai_metadata {
            let comfy_summary = ai_meta
                .comfy_workflow_json
                .as_deref()
                .and_then(extract_comfyui_workflow_summary)
                .or_else(|| {
                    ai_meta
                        .comfy_prompt_json
                        .as_deref()
                        .and_then(extract_comfyui_workflow_summary)
                });
            if let Some((wf_zh, wf_en)) = comfy_summary {
                nodes.push(ProvenanceNode {
                    step_index: next_step,
                    kind: ProvenanceStageKind::AiWorkflow,
                    title_zh: "ComfyUI 节点工作流解析".to_owned(),
                    title_en: "ComfyUI Node Pipeline".to_owned(),
                    actor_tool: "ComfyUI Graph".to_owned(),
                    timestamp: None,
                    tier: EvidenceTier::HardEvidence,
                    detail_zh: wf_zh,
                    detail_en: wf_en,
                    verified: None,
                });
                next_step += 1;
            } else {
                let extra_highlights: Vec<String> = ai_meta
                    .extra_params
                    .iter()
                    .filter(|(k, _)| {
                        let l = k.to_ascii_lowercase();
                        l.contains("hires")
                            || l.contains("upscal")
                            || l.contains("lora")
                            || l.contains("controlnet")
                            || l.contains("adetailer")
                            || l.contains("denoising")
                    })
                    .take(5)
                    .map(|(k, v)| format!("{k}: {}", truncate_chars(v, 36)))
                    .collect();
                if !extra_highlights.is_empty() {
                    let joined = extra_highlights.join(" · ");
                    nodes.push(ProvenanceNode {
                        step_index: next_step,
                        kind: ProvenanceStageKind::AiWorkflow,
                        title_zh: "AI 后处理与增强参数".to_owned(),
                        title_en: "AI Post-Processing Pipeline".to_owned(),
                        actor_tool: ai_meta.source.label().to_owned(),
                        timestamp: None,
                        tier: EvidenceTier::HardEvidence,
                        detail_zh: joined.clone(),
                        detail_en: joined,
                        verified: None,
                    });
                    next_step += 1;
                }
            }
        }
    } else if let Some(exif) = &container.exif {
        let cam = looks_like_camera_claim(exif.make.as_deref(), exif.model.as_deref())
            .or_else(|| exif.model.clone())
            .or_else(|| exif.make.clone())
            .unwrap_or_else(|| "EXIF Capture Device".to_owned());
        let mut spec_parts = Vec::new();
        if let Some(lens) = &exif.lens_model {
            spec_parts.push(lens.clone());
        }
        if let Some(fl) = &exif.focal_length {
            spec_parts.push(fl.clone());
        }
        if let Some(fnm) = &exif.f_number {
            spec_parts.push(fnm.clone());
        }
        if let Some(exp) = &exif.exposure_time {
            spec_parts.push(exp.clone());
        }
        if let Some(iso) = exif.iso {
            spec_parts.push(format!("ISO {iso}"));
        }
        let detail_zh = if spec_parts.is_empty() {
            format!(
                "EXIF 记录拍摄设备（MakerNote: {}）。",
                if exif.has_maker_note { "存在" } else { "缺失" }
            )
        } else {
            format!(
                "拍摄参数：{}（MakerNote: {}）。",
                spec_parts.join(" · "),
                if exif.has_maker_note { "存在" } else { "缺失" }
            )
        };
        let detail_en = if spec_parts.is_empty() {
            format!(
                "EXIF camera record (MakerNote: {}).",
                if exif.has_maker_note { "present" } else { "absent" }
            )
        } else {
            format!(
                "Capture params: {} (MakerNote: {}).",
                spec_parts.join(" · "),
                if exif.has_maker_note { "present" } else { "absent" }
            )
        };
        nodes.push(ProvenanceNode {
            step_index: next_step,
            kind: ProvenanceStageKind::Origin,
            title_zh: "相机或移动设备拍摄".to_owned(),
            title_en: "Camera / Device Capture".to_owned(),
            actor_tool: cam,
            timestamp: exif.date_time_original.clone().or_else(|| exif.create_date.clone()),
            tier: if c2pa_verified == Some(true) {
                EvidenceTier::HardEvidence
            } else {
                EvidenceTier::StrongFingerprint
            },
            detail_zh,
            detail_en,
            verified: c2pa_verified,
        });
        next_step += 1;
    } else if nodes.is_empty() {
        nodes.push(ProvenanceNode {
            step_index: next_step,
            kind: ProvenanceStageKind::Origin,
            title_zh: "原始来源未知（元数据缺失）".to_owned(),
            title_en: "Unknown Origin (Metadata Absent)".to_owned(),
            actor_tool: "Unknown".to_owned(),
            timestamp: None,
            tier: EvidenceTier::ProbabilityInference,
            detail_zh: "文件不含 EXIF 相机记录、C2PA 源凭据或 AI 元数据块，无法仅靠头部确定最初来源。".to_owned(),
            detail_en: "No EXIF camera record, C2PA origin claim, or AI metadata chunk is present.".to_owned(),
            verified: None,
        });
        next_step += 1;
    }

    // 3. Editing Steps (C2PA actions + XMP History + Photoshop 8BIM / CRS / Editor Software)
    let mut recorded_edit_signatures: HashSet<String> = HashSet::new();

    if let Some(manifest) = &c2pa_full.active_manifest {
        for act in &manifest.actions {
            let tool = act
                .software_agent
                .clone()
                .or_else(|| manifest.claim_generator.clone())
                .unwrap_or_else(|| "C2PA Actor".to_owned());
            let sig = format!(
                "{}|{}",
                act.action.to_ascii_lowercase(),
                act.when.as_deref().unwrap_or("")
            );
            recorded_edit_signatures.insert(sig);
            nodes.push(ProvenanceNode {
                step_index: next_step,
                kind: ProvenanceStageKind::EditStep,
                title_zh: format!("C2PA 声明动作 · {}", act.action),
                title_en: format!("C2PA Action · {}", act.action),
                actor_tool: tool,
                timestamp: act.when.clone(),
                tier: EvidenceTier::HardEvidence,
                detail_zh: act
                    .description
                    .clone()
                    .or_else(|| act.digital_source_type.clone())
                    .unwrap_or_else(|| format!("由 C2PA 凭据记录的 {} 操作。", act.action)),
                detail_en: act
                    .description
                    .clone()
                    .or_else(|| act.digital_source_type.clone())
                    .unwrap_or_else(|| format!("C2PA recorded action: {}.", act.action)),
                verified: c2pa_verified,
            });
            next_step += 1;
        }
    }

    if let Some(xmp) = &container.xmp {
        for h in xmp.history.iter().take(8) {
            let act = h.action.as_deref().unwrap_or("edited");
            let sig = format!(
                "{}|{}",
                act.to_ascii_lowercase(),
                h.when.as_deref().unwrap_or("")
            );
            if !recorded_edit_signatures.insert(sig) {
                continue;
            }
            let tool = h
                .software_agent
                .clone()
                .or_else(|| xmp.creator_tool.clone())
                .unwrap_or_else(|| "XMP Editor".to_owned());
            let changed = h.changed.as_deref().unwrap_or("/");
            nodes.push(ProvenanceNode {
                step_index: next_step,
                kind: ProvenanceStageKind::EditStep,
                title_zh: format!("XMP 编辑历史 · {act}"),
                title_en: format!("XMP History · {act}"),
                actor_tool: tool,
                timestamp: h.when.clone(),
                tier: EvidenceTier::StrongFingerprint,
                detail_zh: format!("变更范围: {changed}"),
                detail_en: format!("Changed scope: {changed}"),
                verified: None,
            });
            next_step += 1;
        }

        if xmp.history.is_empty() && xmp.has_camera_raw_edits {
            nodes.push(ProvenanceNode {
                step_index: next_step,
                kind: ProvenanceStageKind::EditStep,
                title_zh: "Adobe Camera Raw / Lightroom 调色处理".to_owned(),
                title_en: "Adobe Camera Raw / Lightroom Edits".to_owned(),
                actor_tool: xmp
                    .creator_tool
                    .clone()
                    .unwrap_or_else(|| "Adobe Camera Raw".to_owned()),
                timestamp: xmp.modify_date.clone(),
                tier: EvidenceTier::StrongFingerprint,
                detail_zh: "检测到 XMP CRS 调色参数块。".to_owned(),
                detail_en: "XMP CRS adjustment settings detected.".to_owned(),
                verified: None,
            });
            next_step += 1;
        }
    }

    // Fallback editor node from Photoshop 8BIM or EXIF Software if no edit step added yet
    let has_edit_node = nodes
        .iter()
        .any(|n| n.kind == ProvenanceStageKind::EditStep);
    if !has_edit_node {
        let fallback_editor = container
            .iptc_8bim
            .as_ref()
            .filter(|i| i.has_photoshop_8bim)
            .map(|_| ("Adobe Photoshop (8BIM)".to_owned(), "Photoshop 8BIM 资源块".to_owned(), "Photoshop 8BIM resource block".to_owned()))
            .or_else(|| {
                container
                    .exif
                    .as_ref()
                    .and_then(|e| e.software.as_deref())
                    .filter(|s| is_editor_software(s))
                    .map(|s| (s.to_owned(), format!("EXIF Software 指向 {s}"), format!("EXIF Software indicates {s}")))
            })
            .or_else(|| {
                container
                    .xmp
                    .as_ref()
                    .and_then(|x| x.creator_tool.as_deref())
                    .filter(|s| is_editor_software(s))
                    .map(|s| (s.to_owned(), format!("XMP CreatorTool 指向 {s}"), format!("XMP CreatorTool indicates {s}")))
            });
        if let Some((actor, d_zh, d_en)) = fallback_editor {
            nodes.push(ProvenanceNode {
                step_index: next_step,
                kind: ProvenanceStageKind::EditStep,
                title_zh: "后期软件编辑保存".to_owned(),
                title_en: "Post-Processing Software Save".to_owned(),
                actor_tool: actor,
                timestamp: container
                    .exif
                    .as_ref()
                    .and_then(|e| e.date_time.clone())
                    .or_else(|| container.xmp.as_ref().and_then(|x| x.modify_date.clone())),
                tier: EvidenceTier::StrongFingerprint,
                detail_zh: d_zh,
                detail_en: d_en,
                verified: None,
            });
            next_step += 1;
        }
    }

    // 4. Encoding / Re-saving node
    if let Some(jpg) = &container.codec.jpeg {
        let actor = jpg
            .matched_encoder_profiles
            .first()
            .cloned()
            .unwrap_or_else(|| "JPEG Encoder".to_owned());
        nodes.push(ProvenanceNode {
            step_index: next_step,
            kind: ProvenanceStageKind::Encoding,
            title_zh: "JPEG 压缩编码封装".to_owned(),
            title_en: "JPEG Encoding & Quantization".to_owned(),
            actor_tool: actor,
            timestamp: None,
            tier: EvidenceTier::StrongFingerprint,
            detail_zh: format!(
                "{} · 色度抽样 {} · 估算质量 Q{}",
                jpg.encoding_mode,
                jpg.chroma_subsampling,
                jpg.estimated_ijg_quality
                    .map(|q| q.to_string())
                    .unwrap_or_else(|| "未知".to_owned())
            ),
            detail_en: format!(
                "{} · {} subsampling · est. Q{}",
                jpg.encoding_mode,
                jpg.chroma_subsampling,
                jpg.estimated_ijg_quality
                    .map(|q| q.to_string())
                    .unwrap_or_else(|| "N/A".to_owned())
            ),
            verified: None,
        });
        next_step += 1;
    } else if let Some(png) = &container.codec.png {
        let actor = png
            .inferred_encoders
            .first()
            .cloned()
            .unwrap_or_else(|| "PNG Encoder".to_owned());
        nodes.push(ProvenanceNode {
            step_index: next_step,
            kind: ProvenanceStageKind::Encoding,
            title_zh: "PNG 无损封装编码".to_owned(),
            title_en: "PNG Lossless Encoding".to_owned(),
            actor_tool: actor,
            timestamp: None,
            tier: EvidenceTier::StrongFingerprint,
            detail_zh: format!(
                "{}bit {} · {} 个 IDAT 分块 · 主滤镜 {}",
                png.bit_depth,
                png.color_type,
                png.idat_chunk_count,
                png.dominant_filter.as_deref().unwrap_or("未统计")
            ),
            detail_en: format!(
                "{}bit {} · {} IDAT chunk(s) · dominant filter {}",
                png.bit_depth,
                png.color_type,
                png.idat_chunk_count,
                png.dominant_filter.as_deref().unwrap_or("N/A")
            ),
            verified: None,
        });
        next_step += 1;
    }

    // 5. Transmission / Secondary Compression node
    if transmission.likely_reencoded || !transmission.suspected_platforms.is_empty() {
        let top = transmission.suspected_platforms.first();
        let actor = top
            .map(|p| p.name.clone())
            .unwrap_or_else(|| "Re-encoding / Transfer".to_owned());
        let tier = top
            .map(|p| p.tier)
            .unwrap_or(EvidenceTier::ProbabilityInference);
        nodes.push(ProvenanceNode {
            step_index: next_step,
            kind: ProvenanceStageKind::Transmission,
            title_zh: "传输转发与二次转码".to_owned(),
            title_en: "Transmission & Re-Encoding".to_owned(),
            actor_tool: actor,
            timestamp: None,
            tier,
            detail_zh: transmission.summary_zh.clone(),
            detail_en: transmission.summary_en.clone(),
            verified: None,
        });
        next_step += 1;
    }

    // 6. Current File node
    let file_verified = if container.magic.spoofing_detected
        || matches!(c2pa_full.hash_status, C2paHashStatus::Tampered { .. })
        || container.magic.boundary.polyglot_detected
    {
        Some(false)
    } else if matches!(c2pa_full.hash_status, C2paHashStatus::Verified) {
        Some(true)
    } else {
        None
    };

    let mut cur_notes_zh = vec![format!(
        "真实格式 {} · {}x{} · {} 字节",
        container.magic.format_label,
        image_width,
        image_height,
        file_ctx.file_size.unwrap_or(container.magic.boundary.actual_file_size as u64)
    )];
    let mut cur_notes_en = vec![format!(
        "True format {} · {}x{} · {} bytes",
        container.magic.format_label,
        image_width,
        image_height,
        file_ctx.file_size.unwrap_or(container.magic.boundary.actual_file_size as u64)
    )];
    if container.magic.spoofing_detected {
        cur_notes_zh.push("存在扩展名伪装".to_owned());
        cur_notes_en.push("extension spoofing detected".to_owned());
    }
    if container.magic.boundary.trailing_byte_count > 0 {
        cur_notes_zh.push(format!(
            "尾部多余 {} 字节",
            container.magic.boundary.trailing_byte_count
        ));
        cur_notes_en.push(format!(
            "{} trailing bytes",
            container.magic.boundary.trailing_byte_count
        ));
    }

    nodes.push(ProvenanceNode {
        step_index: next_step,
        kind: ProvenanceStageKind::CurrentFile,
        title_zh: "当前送检文件".to_owned(),
        title_en: "Current Inspected File".to_owned(),
        actor_tool: file_ctx
            .file_name
            .clone()
            .unwrap_or_else(|| container.magic.format_label.clone()),
        timestamp: file_ctx.os_modified_utc.clone(),
        tier: EvidenceTier::HardEvidence,
        detail_zh: cur_notes_zh.join(" · "),
        detail_en: cur_notes_en.join(" · "),
        verified: file_verified,
    });

    nodes
}

// ============================================================================
// 8-Pillar Summary & Overall Verdict Synthesizer
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_pillar_summaries(
    container: &ContainerForensicsReport,
    ai_report: &AiDetectionReport,
    neural_ensemble: Option<&NeuralEnsembleReport>,
    c2pa_full: &C2paFullReport,
    dwtdct_watermark: Option<&InvisibleWatermarkFinding>,
    extended_platforms: &[PlatformSignatureHit],
    ela: &ElaReport,
    block_grid: &BlockGridReport,
    copy_move: &CopyMoveReport,
    exif_thumbnail: Option<&ExifThumbnailReport>,
    timeline: &[TimelineEvent],
    timeline_anomalies: &[TimelineAnomaly],
    transmission: &TransmissionPathReport,
    tool_fingerprints: &[ToolFingerprint],
    contradictions: &[ContradictionFinding],
    provenance_chain: &[ProvenanceNode],
) -> Vec<PillarSummary> {
    // Pillar 1: magic_format
    let p1_status = if container.magic.spoofing_detected || container.magic.boundary.polyglot_detected
    {
        PillarStatus::Alert
    } else if container.magic.boundary.trailing_byte_count > 0
        || container.magic.boundary.container_truncated
    {
        PillarStatus::Warning
    } else {
        PillarStatus::Clean
    };
    let p1_count = usize::from(container.magic.spoofing_detected)
        + usize::from(container.magic.boundary.polyglot_detected)
        + usize::from(container.magic.boundary.trailing_byte_count > 0)
        + usize::from(container.magic.boundary.container_truncated);

    let p1 = PillarSummary {
        id: "magic_format".to_owned(),
        index: 1,
        title_zh: "文件真实格式与扩展名魔数校验".to_owned(),
        title_en: "True Format & Magic Spoofing Check".to_owned(),
        status: p1_status,
        tier: EvidenceTier::HardEvidence,
        headline_zh: container.magic.spoofing_summary_zh.clone(),
        headline_en: container.magic.spoofing_summary_en.clone(),
        detail_zh: container.magic.boundary.boundary_note_zh.clone(),
        detail_en: container.magic.boundary.boundary_note_en.clone(),
        finding_count: p1_count,
    };

    // Pillar 2: metadata_codec
    let meta_present_count = usize::from(container.exif.is_some())
        + usize::from(container.xmp.is_some())
        + usize::from(container.iptc_8bim.is_some());
    let p2_status = if meta_present_count == 0 {
        PillarStatus::Warning
    } else {
        PillarStatus::Info
    };
    let p2 = PillarSummary {
        id: "metadata_codec".to_owned(),
        index: 2,
        title_zh: "EXIF / XMP 元数据与编码格式判定".to_owned(),
        title_en: "EXIF / XMP Metadata & Codec Analysis".to_owned(),
        status: p2_status,
        tier: EvidenceTier::StrongFingerprint,
        headline_zh: if meta_present_count == 0 {
            "EXIF / XMP / IPTC 元数据均已缺失".to_owned()
        } else {
            format!("已解析 {meta_present_count} 类结构化元数据与编码器指纹")
        },
        headline_en: if meta_present_count == 0 {
            "EXIF / XMP / IPTC metadata absent".to_owned()
        } else {
            format!("Parsed {meta_present_count} structured metadata block(s) and codec fingerprint")
        },
        detail_zh: container.codec.summary_zh.clone(),
        detail_en: container.codec.summary_en.clone(),
        finding_count: meta_present_count,
    };

    // Pillar 3: ai_watermark
    let has_hard_ai = ai_report.has_hard_evidence
        || ai_report.national_aigc.is_some()
        || ai_report.stealth_watermark.is_some();
    let has_strong_wm = dwtdct_watermark
        .is_some_and(|w| w.tier == WatermarkConfidenceTier::StrongFingerprint);
    let has_strong_plat = extended_platforms
        .iter()
        .any(|p| p.strength == SignatureStrength::Strong);

    let ensemble_alert = neural_ensemble.is_some_and(|e| {
        matches!(
            e.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
                | EnsembleRecommendationKind::FullImageAiGenerated
        )
    });
    let ensemble_warn = neural_ensemble.is_some_and(|e| {
        matches!(
            e.recommendation,
            EnsembleRecommendationKind::ModelDisagreementReview
                | EnsembleRecommendationKind::SuspiciousSynthetic
        )
    });

    let p3_status = if has_hard_ai
        || has_strong_wm
        || has_strong_plat
        || ensemble_alert
        || matches!(ai_report.verdict, AiVerdict::ConfirmedAi | AiVerdict::LikelyAi)
    {
        PillarStatus::Alert
    } else if ai_report.verdict == AiVerdict::Suspicious
        || ensemble_warn
        || dwtdct_watermark.is_some()
        || !extended_platforms.is_empty()
    {
        PillarStatus::Warning
    } else {
        PillarStatus::Clean
    };
    let p3_tier = if has_hard_ai {
        EvidenceTier::HardEvidence
    } else if has_strong_wm
        || has_strong_plat
        || ai_report.neural_result.is_some()
        || neural_ensemble.is_some()
    {
        EvidenceTier::StrongFingerprint
    } else {
        EvidenceTier::ProbabilityInference
    };
    let p3_count = ai_report.evidence.len()
        + usize::from(dwtdct_watermark.is_some())
        + extended_platforms.len();

    let (p3_headline_zh, p3_headline_en) = if let Some(ens) =
        neural_ensemble.filter(|_| !has_hard_ai)
    {
        (
            format!(
                "{}（有效风险 {:.0}% · {} 模型）",
                ens.recommendation.label_zh(),
                ens.effective_ai_probability * 100.0,
                ens.model_entries.len()
            ),
            format!(
                "{} ({:.0}% effective · {} model(s))",
                ens.recommendation.label_en(),
                ens.effective_ai_probability * 100.0,
                ens.model_entries.len()
            ),
        )
    } else {
        (
            format!(
                "{}（综合倾向 {:.0}%）",
                ai_report.verdict.label_zh(),
                ai_report.confidence
            ),
            format!(
                "{} ({:.0}% confidence)",
                ai_report.verdict.label_en(),
                ai_report.confidence
            ),
        )
    };

    let p3 = PillarSummary {
        id: "ai_watermark".to_owned(),
        index: 3,
        title_zh: "AI 生成特征与隐形水印识别".to_owned(),
        title_en: "AI Generation & Invisible Watermark".to_owned(),
        status: p3_status,
        tier: p3_tier,
        headline_zh: p3_headline_zh,
        headline_en: p3_headline_en,
        detail_zh: if let Some(wm) = dwtdct_watermark {
            wm.summary_zh.clone()
        } else if let Some(hit) = extended_platforms.first() {
            format!("命中平台指纹：{}（{}）", hit.platform_name_zh, hit.source_field)
        } else if let Some(ens) = neural_ensemble.filter(|_| !has_hard_ai) {
            ens.reason_zh.clone()
        } else {
            ai_report.summary_zh.clone()
        },
        detail_en: if let Some(wm) = dwtdct_watermark {
            wm.summary_en.clone()
        } else if let Some(hit) = extended_platforms.first() {
            format!("Matched platform signature: {} ({})", hit.platform_name_en, hit.source_field)
        } else if let Some(ens) = neural_ensemble.filter(|_| !has_hard_ai) {
            ens.reason_en.clone()
        } else {
            ai_report.summary_en.clone()
        },
        finding_count: p3_count,
    };

    // Pillar 4: c2pa_iptc
    let has_iptc_data = container
        .iptc_8bim
        .as_ref()
        .is_some_and(|i| !i.raw_datasets.is_empty() || i.has_photoshop_8bim);
    let p4_status = match c2pa_full.hash_status {
        C2paHashStatus::Tampered { .. } => PillarStatus::Alert,
        C2paHashStatus::Verified => PillarStatus::Clean,
        _ if c2pa_full.has_jumbf || c2pa_full.has_xmp_c2pa || has_iptc_data => PillarStatus::Info,
        _ => PillarStatus::Info,
    };
    let p4_tier = if c2pa_full.has_jumbf {
        EvidenceTier::HardEvidence
    } else if c2pa_full.has_xmp_c2pa || has_iptc_data {
        EvidenceTier::StrongFingerprint
    } else {
        EvidenceTier::ProbabilityInference
    };
    let p4_count = c2pa_full.manifests.len()
        + container
            .iptc_8bim
            .as_ref()
            .map(|i| i.raw_datasets.len())
            .unwrap_or(0);

    let p4 = PillarSummary {
        id: "c2pa_iptc".to_owned(),
        index: 4,
        title_zh: "C2PA 与 IPTC 创作凭据还原".to_owned(),
        title_en: "C2PA & IPTC Content Credentials".to_owned(),
        status: p4_status,
        tier: p4_tier,
        headline_zh: if c2pa_full.has_jumbf {
            format!("C2PA 凭据：{}", c2pa_full.hash_status.label_zh())
        } else if has_iptc_data {
            "未含 C2PA 清单，已解析 IPTC / 8BIM 创作信息".to_owned()
        } else {
            "未检测到 C2PA 或 IPTC 创作凭据".to_owned()
        },
        headline_en: if c2pa_full.has_jumbf {
            format!("C2PA Credentials: {}", c2pa_full.hash_status.label_en())
        } else if has_iptc_data {
            "No C2PA manifest; IPTC / 8BIM creator records extracted".to_owned()
        } else {
            "No C2PA or IPTC content credentials found".to_owned()
        },
        detail_zh: c2pa_full.summary_zh.clone(),
        detail_en: c2pa_full.summary_en.clone(),
        finding_count: p4_count,
    };

    // Pillar 5: local_tamper
    let thumb_mismatch = exif_thumbnail.is_some_and(|t| t.mismatch_detected);
    let cm_hit = !copy_move.matches.is_empty() && copy_move.anomaly_score >= 30.0;
    let cm_max_sim = copy_move
        .matches
        .iter()
        .map(|m| m.similarity)
        .fold(0.0_f32, f32::max);
    let cm_strong = cm_hit
        && ((copy_move.anomaly_score >= 78.0
            && copy_move.total_cloned_blocks >= 16
            && cm_max_sim >= 98.5)
            || ela.anomaly_score >= 55.0
            || block_grid.anomaly_score >= 55.0);
    let ela_bg_strong = ela.anomaly_score >= 68.0
        && block_grid.anomaly_score >= 60.0
        && block_grid.blockiness_score >= 22.0;
    let local_faceswap = neural_ensemble
        .filter(|e| e.recommendation == EnsembleRecommendationKind::LocalFaceSwapOrInpaint);
    let local_faceswap_strong = local_faceswap.is_some_and(|e| {
        let agreeing = e
            .model_entries
            .iter()
            .filter(|m| {
                m.effective_prob >= 0.65
                    || m.face_max_prob.is_some_and(|p| p >= 0.65)
                    || m.three_class_face.is_some_and(|tc| tc.deepfake >= 0.55)
            })
            .count();
        agreeing >= 2 || e.effective_ai_probability >= 0.80
    });
    let p5_status = if thumb_mismatch || cm_strong || ela_bg_strong || local_faceswap_strong {
        PillarStatus::Alert
    } else if cm_hit
        || local_faceswap.is_some()
        || ela.anomaly_score >= 50.0
        || (block_grid.anomaly_score >= 50.0 && block_grid.blockiness_score >= 16.0)
        || block_grid.is_cropped_grid
    {
        PillarStatus::Warning
    } else {
        PillarStatus::Clean
    };
    let p5_tier = if thumb_mismatch {
        EvidenceTier::HardEvidence
    } else if cm_strong || local_faceswap_strong {
        EvidenceTier::StrongFingerprint
    } else {
        EvidenceTier::ProbabilityInference
    };
    let p5_count = ela.hotspot_rects.len()
        + block_grid.suspicious_regions.len()
        + copy_move.matches.len()
        + usize::from(thumb_mismatch)
        + local_faceswap.map_or(0, |e| {
            e.detected_faces
                .iter()
                .filter(|f| f.best_fake_prob >= 0.60)
                .count()
                .max(1)
        });

    let p5 = PillarSummary {
        id: "local_tamper".to_owned(),
        index: 5,
        title_zh: "深度伪造与局部篡改定位".to_owned(),
        title_en: "Deepfake & Local Tamper Localization".to_owned(),
        status: p5_status,
        tier: p5_tier,
        headline_zh: if thumb_mismatch {
            "EXIF 内嵌缩略图与主图存在严重不一致".to_owned()
        } else if cm_hit {
            format!("检出 {} 组同图复制粘贴克隆区域", copy_move.matches.len())
        } else if let Some(ens) = local_faceswap {
            format!(
                "神经局部/人脸对比异常：疑似局部换脸或重绘（局部 {:.0}% vs 背景 {:.0}%）",
                ens.effective_ai_probability * 100.0,
                ens.background_consensus_prob * 100.0
            )
        } else {
            format!(
                "ELA {:.0}/100 · 块网格 {:.0}/100 · 克隆 {:.0}/100",
                ela.anomaly_score, block_grid.anomaly_score, copy_move.anomaly_score
            )
        },
        headline_en: if thumb_mismatch {
            "EXIF thumbnail severely mismatches main image".to_owned()
        } else if cm_hit {
            format!("{} copy-move cloned region pair(s) detected", copy_move.matches.len())
        } else if let Some(ens) = local_faceswap {
            format!(
                "Neural local/face contrast: suspected face-swap or inpaint ({:.0}% local vs {:.0}% bg)",
                ens.effective_ai_probability * 100.0,
                ens.background_consensus_prob * 100.0
            )
        } else {
            format!(
                "ELA {:.0}/100 · Block-Grid {:.0}/100 · Clone {:.0}/100",
                ela.anomaly_score, block_grid.anomaly_score, copy_move.anomaly_score
            )
        },
        detail_zh: if thumb_mismatch {
            exif_thumbnail
                .map(|t| t.summary_zh.clone())
                .unwrap_or_default()
        } else if cm_hit {
            copy_move.summary_zh.clone()
        } else if let Some(ens) = local_faceswap {
            ens.reason_zh.clone()
        } else {
            ela.summary_zh.clone()
        },
        detail_en: if thumb_mismatch {
            exif_thumbnail
                .map(|t| t.summary_en.clone())
                .unwrap_or_default()
        } else if cm_hit {
            copy_move.summary_en.clone()
        } else if let Some(ens) = local_faceswap {
            ens.reason_en.clone()
        } else {
            ela.summary_en.clone()
        },
        finding_count: p5_count,
    };

    // Pillar 6: timeline_path
    let has_med_time_anom = timeline_anomalies
        .iter()
        .any(|a| a.severity >= ContradictionSeverity::Medium);
    let p6_status = if has_med_time_anom {
        PillarStatus::Alert
    } else if !timeline_anomalies.is_empty() || transmission.likely_reencoded {
        PillarStatus::Warning
    } else if !timeline.is_empty() {
        PillarStatus::Clean
    } else {
        PillarStatus::Info
    };
    let p6_tier = if has_med_time_anom {
        EvidenceTier::StrongFingerprint
    } else {
        EvidenceTier::ProbabilityInference
    };

    let p6 = PillarSummary {
        id: "timeline_path".to_owned(),
        index: 6,
        title_zh: "篡改时间线与传输路径还原".to_owned(),
        title_en: "Tamper Timeline & Transmission Path".to_owned(),
        status: p6_status,
        tier: p6_tier,
        headline_zh: if has_med_time_anom {
            format!("时间线存在 {} 处先后矛盾", timeline_anomalies.len())
        } else {
            format!("已重建 {} 条时间节点", timeline.len())
        },
        headline_en: if has_med_time_anom {
            format!("{} timeline contradiction(s) detected", timeline_anomalies.len())
        } else {
            format!("Reconstructed {} timestamp event(s)", timeline.len())
        },
        detail_zh: transmission.summary_zh.clone(),
        detail_en: transmission.summary_en.clone(),
        finding_count: timeline.len() + timeline_anomalies.len(),
    };

    // Pillar 7: cross_check
    let high_contradictions = contradictions
        .iter()
        .filter(|c| c.severity == ContradictionSeverity::High)
        .count();
    let p7_status = if high_contradictions > 0 {
        PillarStatus::Alert
    } else if !contradictions.is_empty() {
        PillarStatus::Warning
    } else {
        PillarStatus::Clean
    };
    let p7_tier = contradictions
        .iter()
        .map(|c| c.tier)
        .min()
        .unwrap_or(EvidenceTier::StrongFingerprint);

    let p7 = PillarSummary {
        id: "cross_check".to_owned(),
        index: 7,
        title_zh: "工具指纹与行为交叉印证".to_owned(),
        title_en: "Tool Fingerprints & Cross-Check".to_owned(),
        status: p7_status,
        tier: p7_tier,
        headline_zh: if contradictions.is_empty() {
            format!("识别 {} 项工具指纹 · 未见逻辑矛盾", tool_fingerprints.len())
        } else {
            format!(
                "检出 {} 项交叉矛盾（其中高危 {} 项）",
                contradictions.len(),
                high_contradictions
            )
        },
        headline_en: if contradictions.is_empty() {
            format!("{} tool fingerprint(s) · No contradictions", tool_fingerprints.len())
        } else {
            format!(
                "{} contradiction(s) detected ({} high)",
                contradictions.len(),
                high_contradictions
            )
        },
        detail_zh: contradictions
            .first()
            .map(|c| c.title_zh.clone())
            .unwrap_or_else(|| "已比对文件魔数、C2PA、EXIF/XMP、缩略图、编码指纹与像素取证信号。".to_owned()),
        detail_en: contradictions
            .first()
            .map(|c| c.title_en.clone())
            .unwrap_or_else(|| "Cross-checked magic bytes, C2PA, EXIF/XMP, thumbnail, codec fingerprint, and pixel forensics.".to_owned()),
        finding_count: contradictions.len(),
    };

    // Pillar 8: provenance_chain
    let any_broken = provenance_chain.iter().any(|n| n.verified == Some(false));
    let any_verified = provenance_chain.iter().any(|n| n.verified == Some(true));
    let p8_status = if any_broken {
        PillarStatus::Alert
    } else if any_verified {
        PillarStatus::Clean
    } else {
        PillarStatus::Info
    };
    let p8_tier = provenance_chain
        .iter()
        .map(|n| n.tier)
        .min()
        .unwrap_or(EvidenceTier::ProbabilityInference);

    let p8 = PillarSummary {
        id: "provenance_chain".to_owned(),
        index: 8,
        title_zh: "AI 生成与加工链路溯源".to_owned(),
        title_en: "AI & Processing Provenance Chain".to_owned(),
        status: p8_status,
        tier: p8_tier,
        headline_zh: format!("已还原 {} 个生命周期环节", provenance_chain.len()),
        headline_en: format!("Reconstructed {} provenance stage(s)", provenance_chain.len()),
        detail_zh: provenance_chain
            .iter()
            .map(|n| n.title_zh.as_str())
            .collect::<Vec<_>>()
            .join(" -> "),
        detail_en: provenance_chain
            .iter()
            .map(|n| n.title_en.as_str())
            .collect::<Vec<_>>()
            .join(" -> "),
        finding_count: provenance_chain.len(),
    };

    vec![p1, p2, p3, p4, p5, p6, p7, p8]
}

#[allow(clippy::too_many_arguments)]
fn compute_verdict_and_summary(
    container: &ContainerForensicsReport,
    ai_report: &AiDetectionReport,
    neural_ensemble: Option<&NeuralEnsembleReport>,
    c2pa_full: &C2paFullReport,
    dwtdct_watermark: Option<&InvisibleWatermarkFinding>,
    extended_platforms: &[PlatformSignatureHit],
    ela: &ElaReport,
    block_grid: &BlockGridReport,
    copy_move: &CopyMoveReport,
    transmission: &TransmissionPathReport,
    contradictions: &[ContradictionFinding],
) -> (AuthenticityVerdict, f32, String, String, String, String) {
    let high_count = contradictions
        .iter()
        .filter(|c| c.severity == ContradictionSeverity::High)
        .count();
    let med_count = contradictions
        .iter()
        .filter(|c| c.severity == ContradictionSeverity::Medium)
        .count();

    let has_timeline_paradox = contradictions.iter().any(|c| c.id == "TIMELINE_PARADOX");
    let has_high_local_tamper = contradictions
        .iter()
        .any(|c| c.id.starts_with("LOCAL_TAMPER_") && c.severity == ContradictionSeverity::High);

    let confirmed_ai = ai_report.verdict == AiVerdict::ConfirmedAi
        || c2pa_full.has_ai_action
        || ai_report.national_aigc.is_some()
        || ai_report.stealth_watermark.is_some()
        || dwtdct_watermark.is_some_and(|w| w.tier == WatermarkConfidenceTier::StrongFingerprint)
        || extended_platforms
            .iter()
            .any(|p| p.strength == SignatureStrength::Strong);

    let ensemble_suspected = neural_ensemble.is_some_and(|e| {
        matches!(
            e.recommendation,
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
                | EnsembleRecommendationKind::FullImageAiGenerated
                | EnsembleRecommendationKind::ModelDisagreementReview
                | EnsembleRecommendationKind::SuspiciousSynthetic
        )
    });

    let suspected_ai = matches!(ai_report.verdict, AiVerdict::LikelyAi | AiVerdict::Suspicious)
        || ensemble_suspected
        || dwtdct_watermark.is_some()
        || !extended_platforms.is_empty()
        || ai_report
            .neural_result
            .as_ref()
            .is_some_and(|n| n.ai_probability >= 0.65);

    let has_edits_or_reencode = transmission.likely_reencoded
        || container
            .xmp
            .as_ref()
            .is_some_and(|x| !x.history.is_empty() || x.has_camera_raw_edits)
        || container
            .iptc_8bim
            .as_ref()
            .is_some_and(|i| i.has_photoshop_8bim)
        || container
            .exif
            .as_ref()
            .and_then(|e| e.software.as_deref())
            .is_some_and(is_editor_software)
        || c2pa_full
            .active_manifest
            .as_ref()
            .is_some_and(|m| m.actions.iter().any(|a| !a.is_ai_action && a.action != "c2pa.created"));

    let has_authentic_provenance = matches!(c2pa_full.hash_status, C2paHashStatus::Verified)
        || container.exif.as_ref().is_some_and(|e| {
            looks_like_camera_claim(e.make.as_deref(), e.model.as_deref()).is_some()
                && e.has_maker_note
        });

    let verdict = if high_count > 0 || has_timeline_paradox || has_high_local_tamper || med_count >= 2
    {
        AuthenticityVerdict::TamperedOrContradictory
    } else if confirmed_ai {
        AuthenticityVerdict::AiGeneratedConfirmed
    } else if suspected_ai {
        AuthenticityVerdict::AiOrSyntheticSuspected
    } else if has_edits_or_reencode || med_count == 1 {
        AuthenticityVerdict::EditedOrReencoded
    } else if has_authentic_provenance {
        AuthenticityVerdict::AuthenticConsistent
    } else {
        AuthenticityVerdict::InsufficientMetadata
    };

    // Composite risk score (0..=100)
    let mut risk = 0.0f32;
    risk += (high_count as f32) * 34.0;
    risk += (med_count as f32) * 16.0;
    if confirmed_ai {
        risk = risk.max(68.0);
    } else if suspected_ai {
        risk = risk.max(ai_report.confidence * 0.72);
    }
    if let Some(ens) = neural_ensemble {
        match ens.recommendation {
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint => {
                risk = risk.max((ens.effective_ai_probability * 88.0).max(68.0));
            }
            EnsembleRecommendationKind::FullImageAiGenerated => {
                risk = risk.max(ens.effective_ai_probability * 82.0);
            }
            EnsembleRecommendationKind::ModelDisagreementReview => {
                risk = risk.max(ens.effective_ai_probability * 75.0);
            }
            EnsembleRecommendationKind::SuspiciousSynthetic => {
                risk = risk.max(ens.effective_ai_probability * 68.0);
            }
            EnsembleRecommendationKind::ConsistentAuthentic => {}
        }
    }
    if has_high_local_tamper {
        risk = risk.max(copy_move.anomaly_score * 0.90);
        risk = risk.max(ela.anomaly_score * 0.55 + block_grid.anomaly_score * 0.35);
    } else {
        if !copy_move.matches.is_empty() {
            risk = risk.max((copy_move.anomaly_score * 0.62).min(56.0));
        }
        let pixel_risk = if block_grid.blockiness_score >= 16.0 {
            ela.anomaly_score * 0.42 + block_grid.anomaly_score * 0.25
        } else {
            ela.anomaly_score * 0.38
        };
        risk = risk.max(pixel_risk.min(48.0));
    }
    if matches!(verdict, AuthenticityVerdict::EditedOrReencoded) {
        risk = risk.max(28.0);
    } else if matches!(verdict, AuthenticityVerdict::InsufficientMetadata) {
        risk = risk.max(20.0);
    } else if matches!(verdict, AuthenticityVerdict::AuthenticConsistent) {
        risk = risk.min(18.0);
    }
    let overall_risk_score = risk.clamp(0.0, 100.0);

    let local_faceswap_ens = neural_ensemble
        .filter(|e| e.recommendation == EnsembleRecommendationKind::LocalFaceSwapOrInpaint);

    let (summary_zh, summary_en) = if let Some(ens) = local_faceswap_ens {
        (
            format!(
                "多模型人脸/局部联合复核检出高度疑似局部换脸或局部 AI 重绘（局部/人脸有效风险 {:.0}% vs 背景共识 {:.0}%，对比反差 {:.0}%，综合风险分 {:.0}/100），建议优先查看神经局部热力图与交叉矛盾明细。",
                ens.effective_ai_probability * 100.0,
                ens.background_consensus_prob * 100.0,
                ens.local_vs_bg_delta * 100.0,
                overall_risk_score
            ),
            format!(
                "Multi-model face/local ensemble flagged suspected local face-swap or AI inpainting ({:.0}% local/face risk vs {:.0}% background, delta {:.0}%, overall risk {:.0}/100); inspect the neural local heatmap and cross-check findings.",
                ens.effective_ai_probability * 100.0,
                ens.background_consensus_prob * 100.0,
                ens.local_vs_bg_delta * 100.0,
                overall_risk_score
            ),
        )
    } else {
        match verdict {
            AuthenticityVerdict::TamperedOrContradictory => (
                format!(
                    "综合 8 维离线取证检出 {} 项高危矛盾与 {} 项中度异常，综合风险分 {:.0}/100，建议重点核查交叉矛盾列表与画布定位视图。",
                    high_count, med_count, overall_risk_score
                ),
                format!(
                    "8-pillar offline forensics flagged {} high and {} medium contradiction(s) (risk {:.0}/100); review the cross-check table and visual overlays.",
                    high_count, med_count, overall_risk_score
                ),
            ),
            AuthenticityVerdict::AiGeneratedConfirmed => (
                format!(
                    "命中可核验的 AI 生成硬证据或强指纹（AI 倾向 {:.0}%），且未发现伪装相机元数据的对抗矛盾。",
                    ai_report.confidence
                ),
                format!(
                    "Verifiable AI generation metadata, credentials, or strong watermark detected ({:.0}% AI confidence) with no conflicting camera spoofing.",
                    ai_report.confidence
                ),
            ),
            AuthenticityVerdict::AiOrSyntheticSuspected => {
                if let Some(ens) = neural_ensemble.filter(|e| {
                    e.recommendation == EnsembleRecommendationKind::ModelDisagreementReview
                }) {
                    (
                        format!(
                            "多模型神经联合复核存在显著架构或视角分歧（跨度 {:.0}%），高召回专精模型发出预警（有效风险 {:.0}%），建议结合画布热力图与逐模型明细人工复核。",
                            ens.max_model_spread * 100.0,
                            ens.effective_ai_probability * 100.0
                        ),
                        format!(
                            "Multi-model ensemble shows significant disagreement ({:.0}% spread) with a high-recall specialist alert ({:.0}% effective risk); inspect visual overlays and per-model results.",
                            ens.max_model_spread * 100.0,
                            ens.effective_ai_probability * 100.0
                        ),
                    )
                } else {
                    (
                        format!(
                            "虽未命中硬性生成凭据，但频谱、水印、平台特征或神经网络模型指向疑似 AI 合成（参考倾向 {:.0}%），建议结合画布进一步复核。",
                            ai_report.confidence
                        ),
                        format!(
                            "No hard AI credential found, yet spectral, watermark, platform, or neural signals indicate suspected AI/synthetic origin ({:.0}%).",
                            ai_report.confidence
                        ),
                    )
                }
            }
            AuthenticityVerdict::EditedOrReencoded => (
                "检测到后期修图软件记录、尺寸改动或二次转码特征，未发现恶意伪造级高危矛盾。".to_owned(),
                "Post-processing software traces, dimension edits, or re-encoding detected without high-severity tampering contradictions.".to_owned(),
            ),
            AuthenticityVerdict::AuthenticConsistent => (
                "文件魔数、元数据、编码指纹与局部像素分布相互一致，未检出明显篡改或 AI 合成特征。".to_owned(),
                "Magic bytes, metadata, codec fingerprint, and pixel forensics are mutually consistent with no tampering or AI indicators.".to_owned(),
            ),
            AuthenticityVerdict::InsufficientMetadata => (
                "文件缺少 EXIF、XMP 与 C2PA 溯源凭据，已基于编码与像素取证完成基础扫描，建议结合原图与画布热力图复核。".to_owned(),
                "EXIF, XMP, and C2PA provenance metadata are absent; baseline pixel and codec checks completed, visual review advised.".to_owned(),
            ),
        }
    };

    let caveat_zh = "本报告严格区分“硬证据（可核验）”“强指纹特征”与“概率推断（需复核）”。社交平台转发、二次压缩或主动清除元数据会弱化取证信号，概率类结果仅供辅助研判。".to_owned();
    let caveat_en = "This report separates verifiable hard evidence, strong fingerprints, and probabilistic inferences. Social re-compression or metadata stripping weakens forensic traces; probabilistic cues require human review.".to_owned();

    (
        verdict,
        overall_risk_score,
        summary_zh,
        summary_en,
        caveat_zh,
        caveat_en,
    )
}

fn empty_ela_report(quality: u8, scale: f32) -> ElaReport {
    ElaReport {
        quality,
        scale,
        mean_error: 0.0,
        std_error: 0.0,
        p95_error: 0.0,
        max_error: 0.0,
        anomaly_score: 0.0,
        grid_w: 0,
        grid_h: 0,
        grid_z_scores: Vec::new(),
        hotspot_rects: Vec::new(),
        summary_zh: "图像像素未能解码，已跳过 ELA 分析。".to_owned(),
        summary_en: "Pixels unavailable; ELA analysis skipped.".to_owned(),
    }
}

fn empty_block_grid_report() -> BlockGridReport {
    BlockGridReport {
        blockiness_score: 0.0,
        blockiness_ratio: 0.0,
        dominant_offset: (0, 0),
        is_cropped_grid: false,
        ghost_variance_score: 0.0,
        tile_grid_w: 0,
        tile_grid_h: 0,
        tile_anomaly_scores: Vec::new(),
        suspicious_regions: Vec::new(),
        anomaly_score: 0.0,
        summary_zh: "图像像素未能解码，已跳过 JPEG 块网格分析。".to_owned(),
        summary_en: "Pixels unavailable; JPEG block-grid analysis skipped.".to_owned(),
    }
}

fn empty_copy_move_report() -> CopyMoveReport {
    CopyMoveReport {
        matches: Vec::new(),
        total_cloned_blocks: 0,
        anomaly_score: 0.0,
        work_dims: (0, 0),
        summary_zh: "图像像素未能解码，已跳过复制粘贴克隆检测。".to_owned(),
        summary_en: "Pixels unavailable; copy-move clone detection skipped.".to_owned(),
    }
}

fn recompute_derived_layers(report: &mut AuthenticityReport) {
    report.tool_fingerprints = collect_tool_fingerprints(
        &report.container,
        &report.ai_report,
        &report.c2pa_full,
        &report.extended_platforms,
        &report.transmission,
    );
    report.contradictions = run_cross_check_engine(
        &report.container,
        &report.ai_report,
        report.neural_ensemble.as_ref(),
        &report.c2pa_full,
        report.dwtdct_watermark.as_ref(),
        &report.extended_platforms,
        &report.ela,
        &report.block_grid,
        &report.copy_move,
        report.exif_thumbnail.as_ref(),
        &report.timeline_anomalies,
        report.image_width,
        report.image_height,
    );
    report.provenance_chain = build_provenance_chain(
        &report.container,
        &report.ai_report,
        &report.c2pa_full,
        report.dwtdct_watermark.as_ref(),
        &report.extended_platforms,
        &report.transmission,
        &report.file_context,
        report.image_width,
        report.image_height,
    );
    report.pillars = build_pillar_summaries(
        &report.container,
        &report.ai_report,
        report.neural_ensemble.as_ref(),
        &report.c2pa_full,
        report.dwtdct_watermark.as_ref(),
        &report.extended_platforms,
        &report.ela,
        &report.block_grid,
        &report.copy_move,
        report.exif_thumbnail.as_ref(),
        &report.timeline,
        &report.timeline_anomalies,
        &report.transmission,
        &report.tool_fingerprints,
        &report.contradictions,
        &report.provenance_chain,
    );
    let (verdict, risk, sum_zh, sum_en, cav_zh, cav_en) = compute_verdict_and_summary(
        &report.container,
        &report.ai_report,
        report.neural_ensemble.as_ref(),
        &report.c2pa_full,
        report.dwtdct_watermark.as_ref(),
        &report.extended_platforms,
        &report.ela,
        &report.block_grid,
        &report.copy_move,
        &report.transmission,
        &report.contradictions,
    );
    report.verdict = verdict;
    report.overall_risk_score = risk;
    report.summary_zh = sum_zh;
    report.summary_en = sum_en;
    report.caveat_zh = cav_zh;
    report.caveat_en = cav_en;
}

#[allow(clippy::too_many_arguments)]
fn orchestrate_report(
    raw_bytes: &[u8],
    pixel_buf: Option<&RgbaImageBuffer>,
    png_doc: Option<&PngDocument>,
    ai_report: AiDetectionReport,
    mut file_ctx: FileContextHint,
    ela_quality: u8,
    ela_scale: f32,
) -> AuthenticityReport {
    if file_ctx.file_size.is_none() {
        file_ctx.file_size = Some(raw_bytes.len() as u64);
    }

    // Pillars 1 & 2: Container, Magic, Deep EXIF, XMP, IPTC/8BIM, Codec
    let container = inspect_container_forensics(raw_bytes, file_ctx.file_name.as_deref(), png_doc);

    // Pillar 4 & Pillar 3 extensions: C2PA JUMBF/CBOR/X.509, Extended AI Platforms, DWT-DCT Watermark
    let c2pa_full = analyze_c2pa_full(raw_bytes, &container.extracted_text_blobs);
    let extended_platforms = detect_extended_platform_signatures(&container.extracted_text_blobs);
    let dwtdct_watermark = pixel_buf.and_then(probe_invisible_watermark_dwtdct);

    // Pillar 5: Local Tampering & Deepfake Pixel Forensics
    let (ela, block_grid, copy_move, image_width, image_height) = match pixel_buf {
        Some(buf) => (
            analyze_ela(buf, ela_quality, ela_scale),
            analyze_jpeg_block_grid(buf),
            detect_copy_move(buf),
            buf.width,
            buf.height,
        ),
        None => {
            let (w, h) = container
                .codec
                .png
                .as_ref()
                .map(|p| (p.width, p.height))
                .or_else(|| {
                    container
                        .codec
                        .jpeg
                        .as_ref()
                        .map(|j| (u32::from(j.width), u32::from(j.height)))
                })
                .unwrap_or((0, 0));
            (
                empty_ela_report(ela_quality, ela_scale),
                empty_block_grid_report(),
                empty_copy_move_report(),
                w,
                h,
            )
        }
    };

    let embedded_thumb_bytes = container
        .exif
        .as_ref()
        .and_then(|e| e.embedded_thumbnail_jpeg.as_deref())
        .or_else(|| {
            container
                .iptc_8bim
                .as_ref()
                .and_then(|i| i.photoshop_thumbnail_jpeg.as_deref())
        });
    let exif_thumbnail = match (pixel_buf, embedded_thumb_bytes) {
        (Some(buf), Some(thumb_jpeg)) => compare_exif_thumbnail(buf, thumb_jpeg).ok(),
        _ => None,
    };

    // Pillar 6: Timeline & Transmission Path
    let png_time_iso = png_doc.and_then(parse_time_chunk).map(|t| t.format_iso());
    let (timeline, timeline_anomalies) =
        build_timeline(&container, &c2pa_full, png_time_iso.as_deref(), &file_ctx);
    let transmission = build_transmission_path(&container, &file_ctx, image_width, image_height);

    let mut report = AuthenticityReport {
        verdict: AuthenticityVerdict::InsufficientMetadata,
        overall_risk_score: 0.0,
        ai_report,
        neural_ensemble: None,
        container,
        c2pa_full,
        dwtdct_watermark,
        extended_platforms,
        ela,
        block_grid,
        copy_move,
        exif_thumbnail,
        timeline,
        timeline_anomalies,
        transmission,
        tool_fingerprints: Vec::new(),
        contradictions: Vec::new(),
        provenance_chain: Vec::new(),
        pillars: Vec::new(),
        summary_zh: String::new(),
        summary_en: String::new(),
        caveat_zh: String::new(),
        caveat_en: String::new(),
        file_context: file_ctx,
        image_width,
        image_height,
    };

    recompute_derived_layers(&mut report);
    report
}

// ============================================================================
// Public Orchestrator Entry Points
// ============================================================================

/// Runs the full 8-pillar authenticity forensics pipeline on a parsed PNG document.
///
/// If `decoded` is `None`, the document is decoded internally so pixel-level ELA,
/// Block-Grid, Copy-Move, DWT-DCT watermark, and EXIF thumbnail checks all execute.
pub fn analyze_authenticity_png(
    doc: &PngDocument,
    raw_bytes: &[u8],
    decoded: Option<&RgbaImageBuffer>,
    file_ctx: FileContextHint,
    ela_quality: u8,
    ela_scale: f32,
) -> AuthenticityReport {
    let owned_decoded;
    let pixel_buf = match decoded {
        Some(buf) => Some(buf),
        None => {
            owned_decoded = decode_document(doc, &PreviewOptions::default())
                .ok()
                .map(|d| d.image);
            owned_decoded.as_ref()
        }
    };

    let ai_report = detect_ai_image(doc, pixel_buf);
    orchestrate_report(
        raw_bytes,
        pixel_buf,
        Some(doc),
        ai_report,
        file_ctx,
        ela_quality,
        ela_scale,
    )
}

/// Runs the full 8-pillar authenticity forensics pipeline on any decoded image container
/// (JPEG, WebP, PNG, GIF, TIFF, BMP, or spoofed container formats).
pub fn analyze_authenticity_generic(
    raw_bytes: &[u8],
    decoded: &RgbaImageBuffer,
    format: ImageSourceFormat,
    file_ctx: FileContextHint,
    ela_quality: u8,
    ela_scale: f32,
) -> AuthenticityReport {
    let detected_magic = crate::authenticity_container::detect_format_magic(raw_bytes);
    let effective_format = detected_to_ai_source_format(detected_magic, format);

    if effective_format == ImageSourceFormat::Png {
        if let Ok(doc) = PngDocument::from_bytes(raw_bytes) {
            return analyze_authenticity_png(
                &doc,
                raw_bytes,
                Some(decoded),
                file_ctx,
                ela_quality,
                ela_scale,
            );
        }
    }

    let ai_report = detect_ai_generic_image(effective_format, raw_bytes, decoded);
    orchestrate_report(
        raw_bytes,
        Some(decoded),
        None,
        ai_report,
        file_ctx,
        ela_quality,
        ela_scale,
    )
}

/// Fuses an offline ONNX neural detector result into an existing `AuthenticityReport`
/// and refreshes cross-check contradictions, provenance chain, pillar statuses, and verdict.
pub fn fuse_authenticity_neural(report: &mut AuthenticityReport, neural: NeuralModelResult) {
    report.neural_ensemble = None;
    fuse_neural_result(&mut report.ai_report, neural);
    recompute_derived_layers(report);
}

/// Fuses a multi-model face-aware & local-patch `NeuralEnsembleReport` into an existing
/// `AuthenticityReport`, synchronizing the synthesized neural verdict, Pillar 3 & Pillar 5
/// statuses, local face-swap cross-check finding (`LOCAL_NEURAL_FACESWAP_CONTRAST`), and summary.
pub fn fuse_authenticity_ensemble(
    report: &mut AuthenticityReport,
    ensemble: NeuralEnsembleReport,
) {
    let (model_id, model_name) = if ensemble.model_entries.len() == 1 {
        (
            ensemble.model_entries[0].model_id.clone(),
            ensemble.model_entries[0].model_name.clone(),
        )
    } else {
        (
            "neural_ensemble".to_owned(),
            format!("多模型联合复核 ({} 模型)", ensemble.model_entries.len()),
        )
    };
    let ai_prob = if ensemble.effective_ai_probability.is_finite() {
        ensemble.effective_ai_probability.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let tta_crops = ensemble
        .model_entries
        .iter()
        .fold(0usize, |acc, e| acc.saturating_add(e.tta_views))
        .max(1);

    let synthesized = NeuralModelResult {
        model_id,
        model_name,
        ai_probability: ai_prob,
        real_probability: (1.0 - ai_prob).clamp(0.0, 1.0),
        tta_crops,
        inference_ms: ensemble.total_inference_ms,
    };

    fuse_authenticity_neural(report, synthesized);
    report.neural_ensemble = Some(ensemble);
    recompute_derived_layers(report);
}

/// Re-runs Error Level Analysis with updated quality/scale parameters and refreshes
/// dependent cross-checks, pillar summaries, and overall verdict without redoing full forensics.
pub fn refresh_authenticity_ela(
    report: &mut AuthenticityReport,
    decoded: &RgbaImageBuffer,
    quality: u8,
    scale: f32,
) {
    report.ela = analyze_ela(decoded, quality, scale);
    recompute_derived_layers(report);
}

// ============================================================================
// Compact JSON Exporter
// ============================================================================

#[derive(Serialize)]
struct ExifThumbnailJsonSummary<'a> {
    thumb_width: u32,
    thumb_height: u32,
    best_rotation_deg: u16,
    ssim: f32,
    phash_distance: u32,
    psnr_db: Option<f32>,
    mismatch_detected: bool,
    anomaly_score: f32,
    summary_zh: &'a str,
    summary_en: &'a str,
}

#[derive(Serialize)]
struct AiReportJsonSummary<'a> {
    verdict: AiVerdict,
    confidence: f32,
    has_hard_evidence: bool,
    detected_tools: &'a [String],
    summary_zh: &'a str,
    summary_en: &'a str,
    scores: &'a crate::ai_detect::AiSignalScores,
    evidence: &'a [crate::ai_detect::AiEvidenceItem],
    ai_metadata: Option<&'a crate::metadata::AiGenerationInfo>,
    c2pa: Option<&'a crate::ai_detect::C2paInfo>,
    national_aigc: Option<&'a crate::ai_detect::NationalAigcInfo>,
    stealth_watermark: Option<&'a crate::ai_detect::StealthWatermarkInfo>,
    neural_result: Option<&'a NeuralModelResult>,
    source_format: ImageSourceFormat,
}

#[derive(Serialize)]
struct DeepExifJsonSummary<'a> {
    byte_order: &'a str,
    make: Option<&'a str>,
    model: Option<&'a str>,
    software: Option<&'a str>,
    artist: Option<&'a str>,
    copyright: Option<&'a str>,
    date_time: Option<&'a str>,
    date_time_original: Option<&'a str>,
    create_date: Option<&'a str>,
    lens_make: Option<&'a str>,
    lens_model: Option<&'a str>,
    exif_image_width: Option<u32>,
    exif_image_height: Option<u32>,
    orientation: Option<u16>,
    exposure_time: Option<&'a str>,
    f_number: Option<&'a str>,
    iso: Option<u32>,
    focal_length: Option<&'a str>,
    has_maker_note: bool,
    maker_note_len: usize,
    maker_note_vendor: Option<&'a str>,
    gps: Option<&'a crate::authenticity_container::GpsCoordinates>,
    has_ifd1_thumbnail: bool,
    embedded_thumbnail_bytes: usize,
    all_tags: &'a [(u16, String, String)],
}

#[derive(Serialize)]
struct ContainerJsonSummary<'a> {
    magic: &'a crate::authenticity_container::MagicInspectionReport,
    exif: Option<DeepExifJsonSummary<'a>>,
    xmp: Option<&'a crate::authenticity_container::StructuredXmpInfo>,
    iptc_8bim_present: bool,
    iptc_datasets: Option<&'a [(u8, String, String)]>,
    photoshop_resources: Option<&'a [crate::authenticity_container::PhotoshopResourceEntry]>,
    codec: &'a crate::authenticity_container::CodecFingerprintReport,
    summary_zh: &'a str,
    summary_en: &'a str,
}

#[derive(Serialize)]
struct AuthenticityJsonExport<'a> {
    schema_version: &'static str,
    verdict: AuthenticityVerdict,
    verdict_label_zh: &'static str,
    verdict_label_en: &'static str,
    overall_risk_score: f32,
    file_context: &'a FileContextHint,
    image_width: u32,
    image_height: u32,
    summary_zh: &'a str,
    summary_en: &'a str,
    caveat_zh: &'a str,
    caveat_en: &'a str,
    pillars: &'a [PillarSummary],
    contradictions: &'a [ContradictionFinding],
    tool_fingerprints: &'a [ToolFingerprint],
    provenance_chain: &'a [ProvenanceNode],
    timeline: &'a [TimelineEvent],
    timeline_anomalies: &'a [TimelineAnomaly],
    transmission: &'a TransmissionPathReport,
    container: ContainerJsonSummary<'a>,
    c2pa_full: &'a C2paFullReport,
    ai_report: AiReportJsonSummary<'a>,
    neural_ensemble: Option<&'a NeuralEnsembleReport>,
    dwtdct_watermark: Option<&'a InvisibleWatermarkFinding>,
    extended_platforms: &'a [PlatformSignatureHit],
    ela: &'a ElaReport,
    block_grid: &'a BlockGridReport,
    copy_move: &'a CopyMoveReport,
    exif_thumbnail: Option<ExifThumbnailJsonSummary<'a>>,
}

/// Serializes an `AuthenticityReport` into clean, compact, human-readable JSON,
/// omitting bulky raw pixel buffers (`thumbnail_rgba`, `diff_rgba`, raw FFT matrices)
/// while preserving all forensic metadata, scores, coordinates, and provenance records.
pub fn export_authenticity_report_json(report: &AuthenticityReport) -> Result<String, CoreError> {
    let view = AuthenticityJsonExport {
        schema_version: "lovelypng.authenticity.v1",
        verdict: report.verdict,
        verdict_label_zh: report.verdict.label_zh(),
        verdict_label_en: report.verdict.label_en(),
        overall_risk_score: report.overall_risk_score,
        file_context: &report.file_context,
        image_width: report.image_width,
        image_height: report.image_height,
        summary_zh: &report.summary_zh,
        summary_en: &report.summary_en,
        caveat_zh: &report.caveat_zh,
        caveat_en: &report.caveat_en,
        pillars: &report.pillars,
        contradictions: &report.contradictions,
        tool_fingerprints: &report.tool_fingerprints,
        provenance_chain: &report.provenance_chain,
        timeline: &report.timeline,
        timeline_anomalies: &report.timeline_anomalies,
        transmission: &report.transmission,
        container: ContainerJsonSummary {
            magic: &report.container.magic,
            exif: report.container.exif.as_ref().map(|e| DeepExifJsonSummary {
                byte_order: &e.byte_order,
                make: e.make.as_deref(),
                model: e.model.as_deref(),
                software: e.software.as_deref(),
                artist: e.artist.as_deref(),
                copyright: e.copyright.as_deref(),
                date_time: e.date_time.as_deref(),
                date_time_original: e.date_time_original.as_deref(),
                create_date: e.create_date.as_deref(),
                lens_make: e.lens_make.as_deref(),
                lens_model: e.lens_model.as_deref(),
                exif_image_width: e.exif_image_width,
                exif_image_height: e.exif_image_height,
                orientation: e.orientation,
                exposure_time: e.exposure_time.as_deref(),
                f_number: e.f_number.as_deref(),
                iso: e.iso,
                focal_length: e.focal_length.as_deref(),
                has_maker_note: e.has_maker_note,
                maker_note_len: e.maker_note_len,
                maker_note_vendor: e.maker_note_vendor.as_deref(),
                gps: e.gps.as_ref(),
                has_ifd1_thumbnail: e.has_ifd1_thumbnail,
                embedded_thumbnail_bytes: e
                    .embedded_thumbnail_jpeg
                    .as_ref()
                    .map(|v| v.len())
                    .unwrap_or(0),
                all_tags: &e.all_tags,
            }),
            xmp: report.container.xmp.as_ref(),
            iptc_8bim_present: report.container.iptc_8bim.is_some(),
            iptc_datasets: report
                .container
                .iptc_8bim
                .as_ref()
                .map(|i| i.raw_datasets.as_slice()),
            photoshop_resources: report
                .container
                .iptc_8bim
                .as_ref()
                .map(|i| i.photoshop_resources.as_slice()),
            codec: &report.container.codec,
            summary_zh: &report.container.summary_zh,
            summary_en: &report.container.summary_en,
        },
        c2pa_full: &report.c2pa_full,
        ai_report: AiReportJsonSummary {
            verdict: report.ai_report.verdict,
            confidence: report.ai_report.confidence,
            has_hard_evidence: report.ai_report.has_hard_evidence,
            detected_tools: &report.ai_report.detected_tools,
            summary_zh: &report.ai_report.summary_zh,
            summary_en: &report.ai_report.summary_en,
            scores: &report.ai_report.scores,
            evidence: &report.ai_report.evidence,
            ai_metadata: report.ai_report.ai_metadata.as_ref(),
            c2pa: report.ai_report.c2pa.as_ref(),
            national_aigc: report.ai_report.national_aigc.as_ref(),
            stealth_watermark: report.ai_report.stealth_watermark.as_ref(),
            neural_result: report.ai_report.neural_result.as_ref(),
            source_format: report.ai_report.source_format,
        },
        neural_ensemble: report.neural_ensemble.as_ref(),
        dwtdct_watermark: report.dwtdct_watermark.as_ref(),
        extended_platforms: &report.extended_platforms,
        ela: &report.ela,
        block_grid: &report.block_grid,
        copy_move: &report.copy_move,
        exif_thumbnail: report.exif_thumbnail.as_ref().map(|t| ExifThumbnailJsonSummary {
            thumb_width: t.thumb_width,
            thumb_height: t.thumb_height,
            best_rotation_deg: t.best_rotation_deg,
            ssim: t.ssim,
            phash_distance: t.phash_distance,
            psnr_db: t.psnr_db,
            mismatch_detected: t.mismatch_detected,
            anomaly_score: t.anomaly_score,
            summary_zh: &t.summary_zh,
            summary_en: &t.summary_en,
        }),
    };

    serde_json::to_string_pretty(&view)
        .map_err(|e| CoreError::Io(format!("Failed to serialize authenticity report JSON: {e}")))
}

// ============================================================================
// Standalone HTML5 Forensic Report Exporter (Inline CSS + SVG + Base64 PNG)
// ============================================================================

fn html_escape(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut chunks = input.chunks_exact(3);
    for c in chunks.by_ref() {
        let n = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
    }
    let rem = chunks.remainder();
    match rem.len() {
        1 => {
            let n = (rem[0] as u32) << 16;
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push('=');
            out.push('=');
        }
        2 => {
            let n = ((rem[0] as u32) << 16) | ((rem[1] as u32) << 8);
            out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
            out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
            out.push('=');
        }
        _ => {}
    }
    out
}

fn rgba_to_data_uri(img: &RgbaImageBuffer, max_dim: u32) -> Option<String> {
    if img.width == 0 || img.height == 0 {
        return None;
    }
    let owned;
    let target = if img.width > max_dim || img.height > max_dim {
        let (nw, nh) = if img.width >= img.height {
            (
                max_dim,
                (((img.height as u64) * (max_dim as u64)) / (img.width as u64)).max(1) as u32,
            )
        } else {
            (
                (((img.width as u64) * (max_dim as u64)) / (img.height as u64)).max(1) as u32,
                max_dim,
            )
        };
        owned = resize_rgba_bilinear(img, nw, nh);
        &owned
    } else {
        img
    };
    let png_bytes = encode_rgba_to_png_bytes(target).ok()?;
    Some(format!("data:image/png;base64,{}", base64_encode(&png_bytes)))
}

fn render_provenance_svg(nodes: &[ProvenanceNode]) -> String {
    if nodes.is_empty() {
        return String::new();
    }
    let card_w = 188usize;
    let card_h = 92usize;
    let gap = 30usize;
    let pad = 18usize;
    let total_w = pad * 2 + nodes.len() * card_w + nodes.len().saturating_sub(1) * gap;
    let total_h = card_h + pad * 2;

    let mut svg = String::new();
    let _ = write!(
        svg,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {total_w} {total_h}\" width=\"100%\" style=\"max-width:{total_w}px;height:auto;display:block;\" role=\"img\" aria-label=\"Provenance Chain\">"
    );
    svg.push_str("<defs><marker id=\"arrow\" viewBox=\"0 0 10 10\" refX=\"9\" refY=\"5\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto-start-reverse\"><path d=\"M 0 1 L 10 5 L 0 9 z\" fill=\"#64748b\"/></marker></defs>");

    for (i, node) in nodes.iter().enumerate() {
        let x = pad + i * (card_w + gap);
        let y = pad;
        let (stroke, bg, badge_color) = match node.verified {
            Some(true) => ("#0f766e", "#f0fdfa", "#0f766e"),
            Some(false) => ("#be123c", "#fff1f2", "#be123c"),
            None => match node.tier {
                EvidenceTier::HardEvidence => ("#1d4ed8", "#eff6ff", "#1d4ed8"),
                EvidenceTier::StrongFingerprint => ("#b45309", "#fffbeb", "#b45309"),
                EvidenceTier::ProbabilityInference => ("#64748b", "#f8fafc", "#475569"),
            },
        };

        let _ = write!(
            svg,
            "<rect x=\"{x}\" y=\"{y}\" width=\"{card_w}\" height=\"{card_h}\" rx=\"10\" fill=\"{bg}\" stroke=\"{stroke}\" stroke-width=\"1.5\"/>"
        );
        let _ = write!(
            svg,
            "<text x=\"{}\" y=\"{}\" font-size=\"10\" font-weight=\"700\" fill=\"{badge_color}\">#{step} · {kind}</text>",
            x + 12,
            y + 20,
            step = node.step_index,
            kind = html_escape(node.kind.label_zh()),
        );
        let title_short = html_escape(&truncate_chars(&node.title_zh, 14));
        let actor_short = html_escape(&truncate_chars(&node.actor_tool, 19));
        let tier_short = html_escape(node.tier.label_zh());
        let _ = write!(
            svg,
            "<text x=\"{}\" y=\"{}\" font-size=\"12\" font-weight=\"700\" fill=\"#0f172a\">{title_short}</text>",
            x + 12,
            y + 40
        );
        let _ = write!(
            svg,
            "<text x=\"{}\" y=\"{}\" font-size=\"10.5\" fill=\"#334155\">{actor_short}</text>",
            x + 12,
            y + 58
        );
        let _ = write!(
            svg,
            "<text x=\"{}\" y=\"{}\" font-size=\"9.5\" fill=\"#64748b\">{tier_short}</text>",
            x + 12,
            y + 77
        );

        if i + 1 < nodes.len() {
            let x1 = x + card_w;
            let x2 = x1 + gap - 2;
            let ym = y + card_h / 2;
            let _ = write!(
                svg,
                "<line x1=\"{x1}\" y1=\"{ym}\" x2=\"{x2}\" y2=\"{ym}\" stroke=\"#64748b\" stroke-width=\"1.6\" marker-end=\"url(#arrow)\"/>"
            );
        }
    }

    svg.push_str("</svg>");
    svg
}

fn status_css_class(status: PillarStatus) -> &'static str {
    match status {
        PillarStatus::Clean => "badge-clean",
        PillarStatus::Info => "badge-info",
        PillarStatus::Warning => "badge-warn",
        PillarStatus::Alert => "badge-alert",
    }
}

fn severity_css_class(sev: ContradictionSeverity) -> &'static str {
    match sev {
        ContradictionSeverity::High => "sev-high",
        ContradictionSeverity::Medium => "sev-med",
        ContradictionSeverity::Low => "sev-low",
    }
}

/// Generates a 100% self-contained single-file HTML5 authenticity forensic report
/// with inline light-mode CSS, print-friendly styling, inline SVG provenance chain,
/// escaped metadata tables, and optional base64-encoded PNG image previews.
pub fn export_authenticity_report_html(
    report: &AuthenticityReport,
    main_preview_rgba: Option<&RgbaImageBuffer>,
    ela_overlay_rgba: Option<&RgbaImageBuffer>,
) -> String {
    let mut html = String::with_capacity(24 * 1024);

    let file_title = report
        .file_context
        .file_name
        .as_deref()
        .unwrap_or("未命名图像");
    let verdict_class = match report.verdict {
        AuthenticityVerdict::AuthenticConsistent => "verdict-clean",
        AuthenticityVerdict::TamperedOrContradictory => "verdict-alert",
        AuthenticityVerdict::AiGeneratedConfirmed | AuthenticityVerdict::AiOrSyntheticSuspected => {
            "verdict-ai"
        }
        AuthenticityVerdict::EditedOrReencoded | AuthenticityVerdict::InsufficientMetadata => {
            "verdict-warn"
        }
    };

    let _ = write!(
        html,
        r#"<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>LovelyPNG 真伪与溯源取证报告 - {title}</title>
<style>
:root {{
  --bg: #f8fafc;
  --card: #ffffff;
  --ink: #0f172a;
  --muted: #475569;
  --line: #e2e8f0;
  --clean: #0f766e;
  --clean-bg: #f0fdfa;
  --info: #1d4ed8;
  --info-bg: #eff6ff;
  --warn: #b45309;
  --warn-bg: #fffbeb;
  --alert: #be123c;
  --alert-bg: #fff1f2;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  padding: 28px 20px 56px;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
  background: var(--bg);
  color: var(--ink);
  line-height: 1.55;
}}
.wrap {{ max-width: 1120px; margin: 0 auto; }}
.hero {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 24px 28px;
  margin-bottom: 20px;
}}
.hero-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-start; gap: 16px; }}
.eyebrow {{ font-size: 12px; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); font-weight: 600; }}
h1 {{ margin: 6px 0 8px; font-size: 24px; line-height: 1.25; }}
h2 {{ margin: 0 0 14px; font-size: 17px; border-left: 4px solid #0f172a; padding-left: 10px; }}
.verdict-pill {{
  display: inline-block;
  padding: 8px 16px;
  border-radius: 999px;
  font-weight: 700;
  font-size: 14px;
}}
.verdict-clean {{ background: var(--clean-bg); color: var(--clean); border: 1px solid #99f6e4; }}
.verdict-alert {{ background: var(--alert-bg); color: var(--alert); border: 1px solid #fecdd3; }}
.verdict-ai {{ background: #fef3c7; color: #92400e; border: 1px solid #fde68a; }}
.verdict-warn {{ background: var(--warn-bg); color: var(--warn); border: 1px solid #fde68a; }}
.meta-strip {{ display: flex; flex-wrap: wrap; gap: 18px; margin-top: 14px; font-size: 13px; color: var(--muted); }}
.section {{
  background: var(--card);
  border: 1px solid var(--line);
  border-radius: 14px;
  padding: 20px 24px;
  margin-bottom: 18px;
}}
.pillar-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px; }}
.pillar-card {{
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 13px 14px;
  background: #fcfdff;
}}
.pillar-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 6px; }}
.pillar-title {{ font-weight: 700; font-size: 13.5px; }}
.badge {{
  display: inline-block;
  padding: 2px 8px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  white-space: nowrap;
}}
.badge-clean {{ background: var(--clean-bg); color: var(--clean); }}
.badge-info {{ background: var(--info-bg); color: var(--info); }}
.badge-warn {{ background: var(--warn-bg); color: var(--warn); }}
.badge-alert {{ background: var(--alert-bg); color: var(--alert); }}
.tier-tag {{ font-size: 11px; color: var(--muted); margin-bottom: 4px; }}
.small {{ font-size: 12.5px; color: var(--muted); }}
.callout {{
  border-radius: 10px;
  padding: 14px 16px;
  margin-bottom: 10px;
  border: 1px solid var(--line);
}}
.sev-high {{ background: var(--alert-bg); border-color: #fda4af; }}
.sev-med {{ background: var(--warn-bg); border-color: #fcd34d; }}
.sev-low {{ background: var(--info-bg); border-color: #bfdbfe; }}
.callout-title {{ font-weight: 700; font-size: 14px; margin-bottom: 4px; }}
.callout-explain {{ font-size: 12.5px; color: #334155; margin-top: 6px; }}
.gallery {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 14px; }}
.figure {{
  border: 1px solid var(--line);
  border-radius: 10px;
  padding: 10px;
  text-align: center;
  background: #f8fafc;
}}
.figure img {{ max-width: 100%; max-height: 280px; border-radius: 6px; border: 1px solid #cbd5e1; }}
.figure figcaption {{ font-size: 12px; color: var(--muted); margin-top: 8px; }}
.svg-scroll {{ overflow-x: auto; padding-bottom: 4px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; }}
th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ background: #f8fafc; color: #334155; font-weight: 700; }}
.row-anom {{ background: #fff1f2; }}
.caveat {{ font-size: 12px; color: var(--muted); border-top: 1px dashed var(--line); padding-top: 12px; margin-top: 14px; }}
@media print {{
  body {{ background: #ffffff; padding: 0; }}
  .section, .hero {{ break-inside: avoid; box-shadow: none; }}
}}
</style>
</head>
<body>
<div class="wrap">
<header class="hero">
  <div class="hero-top">
    <div>
      <div class="eyebrow">LovelyPNG 8-Pillar Offline Authenticity Forensics Report</div>
      <h1>{title}</h1>
      <div class="small">{summary}</div>
    </div>
    <div>
      <div class="verdict-pill {verdict_class}">{verdict_zh}</div>
      <div class="small" style="text-align:right;margin-top:6px;">综合风险分：{risk:.1} / 100</div>
    </div>
  </div>
  <div class="meta-strip">
    <span>真实格式：{fmt} ({mime})</span>
    <span>分辨率：{w} x {h}</span>
    <span>文件大小：{size} 字节</span>
    <span>AI 倾向：{ai_verdict} ({ai_conf:.0}%)</span>
    <span>C2PA 状态：{c2pa_status}</span>
  </div>
  <div class="caveat">{caveat}</div>
</header>
"#,
        title = html_escape(file_title),
        summary = html_escape(&report.summary_zh),
        verdict_class = verdict_class,
        verdict_zh = html_escape(report.verdict.label_zh()),
        risk = report.overall_risk_score,
        fmt = html_escape(&report.container.magic.format_label),
        mime = html_escape(&report.container.magic.mime_type),
        w = report.image_width,
        h = report.image_height,
        size = report
            .file_context
            .file_size
            .unwrap_or(report.container.magic.boundary.actual_file_size as u64),
        ai_verdict = html_escape(report.ai_report.verdict.label_zh()),
        ai_conf = report.ai_report.confidence,
        c2pa_status = html_escape(report.c2pa_full.hash_status.label_zh()),
        caveat = html_escape(&report.caveat_zh),
    );

    // Visual Evidence Previews (Main, ELA, EXIF Thumbnail Diff)
    let main_uri = main_preview_rgba.and_then(|img| rgba_to_data_uri(img, 520));
    let ela_uri = ela_overlay_rgba.and_then(|img| rgba_to_data_uri(img, 520));
    let thumb_uri = report
        .exif_thumbnail
        .as_ref()
        .and_then(|t| rgba_to_data_uri(&t.thumbnail_rgba, 360));
    let thumb_diff_uri = report
        .exif_thumbnail
        .as_ref()
        .and_then(|t| rgba_to_data_uri(&t.diff_rgba, 360));

    if main_uri.is_some() || ela_uri.is_some() || thumb_uri.is_some() {
        html.push_str("<section class=\"section\"><h2>可视取证预览</h2><div class=\"gallery\">");
        if let Some(uri) = main_uri {
            let _ = write!(
                html,
                "<figure class=\"figure\"><img src=\"{uri}\" alt=\"Main Preview\"><figcaption>主图预览（{}x{}）</figcaption></figure>",
                report.image_width, report.image_height
            );
        }
        if let Some(uri) = ela_uri {
            let _ = write!(
                html,
                "<figure class=\"figure\"><img src=\"{uri}\" alt=\"ELA Heatmap\"><figcaption>ELA 误差级热力图（Q{} · {:.0}x · 异常分 {:.1}）</figcaption></figure>",
                report.ela.quality, report.ela.scale, report.ela.anomaly_score
            );
        }
        if let Some(uri) = thumb_uri {
            if let Some(t) = &report.exif_thumbnail {
                let _ = write!(
                    html,
                    "<figure class=\"figure\"><img src=\"{uri}\" alt=\"EXIF Thumbnail\"><figcaption>EXIF IFD1 缩略图（{}x{} · 对齐 {} 度）</figcaption></figure>",
                    t.thumb_width, t.thumb_height, t.best_rotation_deg
                );
            }
        }
        if let Some(uri) = thumb_diff_uri {
            if let Some(t) = &report.exif_thumbnail {
                let _ = write!(
                    html,
                    "<figure class=\"figure\"><img src=\"{uri}\" alt=\"Thumbnail Diff\"><figcaption>缩略图与主图差异图（SSIM {:.3} · pHash 距离 {}）</figcaption></figure>",
                    t.ssim, t.phash_distance
                );
            }
        }
        html.push_str("</div></section>");
    }

    // 8-Pillar Overview Grid
    html.push_str("<section class=\"section\"><h2>八维真伪取证总览</h2><div class=\"pillar-grid\">");
    for p in &report.pillars {
        let _ = write!(
            html,
            "<div class=\"pillar-card\"><div class=\"pillar-head\"><span class=\"pillar-title\">{idx}. {title}</span><span class=\"badge {cls}\">{st}</span></div><div class=\"tier-tag\">{tier}</div><div style=\"font-size:13px;font-weight:600;margin-bottom:4px;\">{head}</div><div class=\"small\">{det}</div></div>",
            idx = p.index,
            title = html_escape(&p.title_zh),
            cls = status_css_class(p.status),
            st = html_escape(p.status.label_zh()),
            tier = html_escape(p.tier.label_zh()),
            head = html_escape(&p.headline_zh),
            det = html_escape(&p.detail_zh),
        );
    }
    html.push_str("</div></section>");

    // Multi-Model Neural Ensemble Summary & Per-Model Comparison Table
    if let Some(ens) = &report.neural_ensemble {
        let ens_cls = match ens.recommendation {
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint
            | EnsembleRecommendationKind::FullImageAiGenerated => "sev-high",
            EnsembleRecommendationKind::ModelDisagreementReview
            | EnsembleRecommendationKind::SuspiciousSynthetic => "sev-med",
            EnsembleRecommendationKind::ConsistentAuthentic => "sev-low",
        };
        let face_str = match ens.face_consensus_prob {
            Some(fc) => format!("{:.1}%（{} 处人脸）", fc * 100.0, ens.detected_faces.len()),
            None => "未检出人脸".to_owned(),
        };
        let _ = write!(
            html,
            "<section class=\"section\"><h2>多模型神经联合复核与局部/人脸对比</h2><div class=\"callout {ens_cls}\"><div class=\"callout-title\">{title} · 推荐置信度 {conf:.0}%</div><div style=\"font-size:13px;\">{reason}</div>",
            ens_cls = ens_cls,
            title = html_escape(&ens.title_zh),
            conf = ens.recommended_confidence,
            reason = html_escape(&ens.reason_zh),
        );
        if let Some(note) = &ens.disagreement_note_zh {
            let _ = write!(
                html,
                "<div class=\"callout-explain\">{}</div>",
                html_escape(note)
            );
        }
        let _ = write!(
            html,
            "</div><div class=\"meta-strip\" style=\"margin-bottom:12px;\"><span>有效 AI/伪造倾向：{:.1}%</span><span>全图加权共识：{:.1}%</span><span>人脸区域共识：{}</span><span>局部峰值：{:.1}%</span><span>背景中位共识：{:.1}%</span><span>局部与背景反差：{:.1}%</span><span>最大模型分歧：{:.1}%</span><span>总耗时：{} ms</span></div>",
            ens.effective_ai_probability * 100.0,
            ens.global_consensus_prob * 100.0,
            html_escape(&face_str),
            ens.local_peak_prob * 100.0,
            ens.background_consensus_prob * 100.0,
            ens.local_vs_bg_delta * 100.0,
            ens.max_model_spread * 100.0,
            ens.total_inference_ms,
        );
        if !ens.model_entries.is_empty() {
            html.push_str("<table><thead><tr><th>模型名称</th><th>专长定位</th><th>全图</th><th>人脸峰值</th><th>局部峰值</th><th>背景中位</th><th>反差</th><th>综合评分</th><th>三分类 (AI/换脸/实拍)</th><th>结论</th><th>耗时</th></tr></thead><tbody>");
            for m in &ens.model_entries {
                let face_cell = m
                    .face_max_prob
                    .map(|p| format!("{:.1}%", p * 100.0))
                    .unwrap_or_else(|| "-".to_owned());
                let tc_cell = m
                    .three_class_face
                    .or(m.three_class)
                    .map(|tc| {
                        format!(
                            "{:.0}% / {:.0}% / {:.0}%",
                            tc.artificial * 100.0,
                            tc.deepfake * 100.0,
                            tc.real * 100.0
                        )
                    })
                    .unwrap_or_else(|| "-".to_owned());
                let row_cls = if m.effective_prob >= 0.65 {
                    " class=\"row-anom\""
                } else {
                    ""
                };
                let _ = write!(
                    html,
                    "<tr{row_cls}><td>{}</td><td>{}</td><td>{:.1}%</td><td>{}</td><td>{:.1}%</td><td>{:.1}%</td><td>{:.1}%</td><td>{:.1}%</td><td>{}</td><td>{}</td><td>{} ms</td></tr>",
                    html_escape(&m.model_name),
                    html_escape(&m.specialty_zh),
                    m.global_ai_prob * 100.0,
                    html_escape(&face_cell),
                    m.local_max_prob * 100.0,
                    m.background_median_prob * 100.0,
                    m.local_vs_bg_delta * 100.0,
                    m.effective_prob * 100.0,
                    html_escape(&tc_cell),
                    html_escape(&m.verdict_zh),
                    m.inference_ms,
                );
            }
            html.push_str("</tbody></table>");
        }
        html.push_str("</section>");
    }

    // Provenance Chain Visual SVG + Detail Table
    html.push_str("<section class=\"section\"><h2>AI 生成与加工链路溯源图谱</h2>");
    html.push_str("<div class=\"svg-scroll\">");
    html.push_str(&render_provenance_svg(&report.provenance_chain));
    html.push_str("</div>");
    if !report.provenance_chain.is_empty() {
        html.push_str("<table style=\"margin-top:12px;\"><thead><tr><th>步骤</th><th>阶段</th><th>主体 / 工具</th><th>时间</th><th>证据等级</th><th>说明</th></tr></thead><tbody>");
        for n in &report.provenance_chain {
            let _ = write!(
                html,
                "<tr><td>#{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                n.step_index,
                html_escape(n.kind.label_zh()),
                html_escape(&n.actor_tool),
                html_escape(n.timestamp.as_deref().unwrap_or("-")),
                html_escape(n.tier.label_zh()),
                html_escape(&n.detail_zh),
            );
        }
        html.push_str("</tbody></table>");
    }
    html.push_str("</section>");

    // Cross-Check Contradictions
    html.push_str("<section class=\"section\"><h2>交叉印证与矛盾清单</h2>");
    if report.contradictions.is_empty() {
        html.push_str("<div class=\"small\">未发现跨维度逻辑矛盾或伪装异常。</div>");
    } else {
        for c in &report.contradictions {
            let _ = write!(
                html,
                "<div class=\"callout {cls}\"><div class=\"callout-title\">[{sev} · {tier}] {title}</div><div style=\"font-size:13px;\">{detail}</div><div class=\"callout-explain\">白话解读：{explain}</div></div>",
                cls = severity_css_class(c.severity),
                sev = html_escape(c.severity.label_zh()),
                tier = html_escape(c.tier.label_zh()),
                title = html_escape(&c.title_zh),
                detail = html_escape(&c.detail_zh),
                explain = html_escape(&c.explain_zh),
            );
        }
    }
    html.push_str("</section>");

    // Timeline & Transmission Path
    html.push_str("<section class=\"section\"><h2>篡改时间线与传输路径还原</h2>");
    let _ = write!(
        html,
        "<p class=\"small\" style=\"margin-top:0;\">传输路径评估：{}</p>",
        html_escape(&report.transmission.summary_zh)
    );
    if !report.timeline.is_empty() {
        html.push_str("<table><thead><tr><th>原始时间戳</th><th>来源</th><th>事件说明</th><th>关联工具</th><th>状态</th></tr></thead><tbody>");
        for ev in &report.timeline {
            let row_cls = if ev.is_anomaly { " class=\"row-anom\"" } else { "" };
            let note = ev.anomaly_note_zh.as_deref().unwrap_or("正常");
            let _ = write!(
                html,
                "<tr{row_cls}><td>{}</td><td>{}</td><td>{}</td><td>{}</td><td>{}</td></tr>",
                html_escape(&ev.timestamp_raw),
                html_escape(&ev.source_label_zh),
                html_escape(&ev.action_zh),
                html_escape(ev.tool.as_deref().unwrap_or("-")),
                html_escape(note),
            );
        }
        html.push_str("</tbody></table>");
    } else {
        html.push_str("<div class=\"small\">未提取到有效时间戳记录。</div>");
    }
    html.push_str("</section>");

    // C2PA, IPTC, EXIF, XMP & Codec Technical Tables
    html.push_str("<section class=\"section\"><h2>C2PA / IPTC / EXIF / XMP 与编码指纹明细</h2><table><thead><tr><th>维度</th><th>字段</th><th>提取值</th></tr></thead><tbody>");
    let mut add_kv = |cat: &str, k: &str, v: &str| {
        let _ = write!(
            html,
            "<tr><td>{}</td><td>{}</td><td>{}</td></tr>",
            html_escape(cat),
            html_escape(k),
            html_escape(v),
        );
    };
    add_kv("魔数校验", "二进制头部", &report.container.magic.magic_hex_preview);
    add_kv("魔数校验", "边界检测", &report.container.magic.boundary.boundary_note_zh);
    add_kv("编码指纹", "编码摘要", &report.container.codec.summary_zh);
    add_kv("C2PA", "凭据摘要", &report.c2pa_full.summary_zh);
    if let Some(manifest) = &report.c2pa_full.active_manifest {
        if let Some(gen) = &manifest.claim_generator {
            add_kv("C2PA", "Claim Generator", gen);
        }
        if let Some(cert) = &manifest.certificate {
            let subj = cert
                .subject_cn
                .as_deref()
                .or(cert.subject_org.as_deref())
                .unwrap_or("-");
            let iss = cert
                .issuer_cn
                .as_deref()
                .or(cert.issuer_org.as_deref())
                .unwrap_or("-");
            add_kv("C2PA", "签名证书", &format!("Subject: {subj} / Issuer: {iss}"));
        }
    }
    if let Some(exif) = &report.container.exif {
        if let Some(mk) = &exif.make {
            add_kv("EXIF", "Make", mk);
        }
        if let Some(md) = &exif.model {
            add_kv("EXIF", "Model", md);
        }
        if let Some(sw) = &exif.software {
            add_kv("EXIF", "Software", sw);
        }
        if let Some(dto) = &exif.date_time_original {
            add_kv("EXIF", "DateTimeOriginal", dto);
        }
        if let Some(dt) = &exif.date_time {
            add_kv("EXIF", "ModifyDate", dt);
        }
        add_kv(
            "EXIF",
            "MakerNote",
            if exif.has_maker_note {
                exif.maker_note_vendor.as_deref().unwrap_or("Present")
            } else {
                "Absent"
            },
        );
    }
    if let Some(xmp) = &report.container.xmp {
        if let Some(ct) = &xmp.creator_tool {
            add_kv("XMP", "CreatorTool", ct);
        }
        if let Some(dst) = &xmp.iptc_digital_source_type {
            add_kv("XMP", "DigitalSourceType", dst);
        }
    }
    if let Some(iptc) = &report.container.iptc_8bim {
        for (_id, name, val) in iptc.raw_datasets.iter().take(12) {
            add_kv("IPTC", name, val);
        }
    }
    if let Some(wm) = &report.dwtdct_watermark {
        add_kv("隐形水印", &wm.algorithm, &wm.summary_zh);
    }
    for hit in &report.extended_platforms {
        add_kv(
            "AI 平台指纹",
            &hit.platform_name_zh,
            &format!("{} ({})", hit.evidence_snippet, hit.source_field),
        );
    }
    html.push_str("</tbody></table></section>");

    html.push_str("</div></body></html>");
    html
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::authenticity_container::DeepExifInfo;
    use crate::authenticity_tamper::{DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE};

    #[test]
    fn maker_note_tool_fingerprint_requires_present_maker_note() {
        let tiny_rgba = RgbaImageBuffer {
            width: 8,
            height: 8,
            pixels: vec![128u8; 8 * 8 * 4],
        };
        let mut report = analyze_authenticity_generic(
            &[],
            &tiny_rgba,
            ImageSourceFormat::Jpeg,
            FileContextHint::default(),
            DEFAULT_ELA_QUALITY,
            DEFAULT_ELA_SCALE,
        );

        let exif_without_maker_note = DeepExifInfo {
            byte_order: "Little-Endian (II)".to_owned(),
            make: Some("Apple".to_owned()),
            model: Some("iPhone 15 Pro".to_owned()),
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
            maker_note_vendor: Some("Apple iOS".to_owned()),
            gps: None,
            has_ifd1_thumbnail: false,
            embedded_thumbnail_jpeg: None,
            all_tags: Vec::new(),
        };

        report.container.exif = Some(exif_without_maker_note);
        let tools_without = collect_tool_fingerprints(
            &report.container,
            &report.ai_report,
            &report.c2pa_full,
            &report.extended_platforms,
            &report.transmission,
        );
        assert!(
            !tools_without
                .iter()
                .any(|t| t.source == "EXIF MakerNote" || t.name.contains("MakerNote")),
            "Must not emit a MakerNote tool fingerprint when has_maker_note is false; got: {tools_without:?}"
        );

        if let Some(exif) = report.container.exif.as_mut() {
            exif.has_maker_note = true;
            exif.maker_note_len = 64;
        }
        let tools_with = collect_tool_fingerprints(
            &report.container,
            &report.ai_report,
            &report.c2pa_full,
            &report.extended_platforms,
            &report.transmission,
        );
        assert!(
            tools_with
                .iter()
                .any(|t| t.source == "EXIF MakerNote" && t.name == "Apple iOS MakerNote"),
            "Must emit MakerNote tool fingerprint when has_maker_note is true; got: {tools_with:?}"
        );
    }
}
