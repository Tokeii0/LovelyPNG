use std::collections::HashSet;
use std::path::PathBuf;
use std::sync::Arc;

use gpui::prelude::*;
use gpui::{
    ClipboardItem, Context, Div, Entity, FontWeight, Hsla, Render, RenderImage, ScrollHandle,
    SharedString, Window, div, px, relative, rgb,
};
use lovely_png_core::ai_detect::{
    self, AiDetectionReport, AiEvidenceItem, AiEvidenceKind, AiEvidenceStrength, AiSignalScores,
    AiVerdict, EnsembleRecommendationKind, NeuralEnsembleReport, NeuralModelResult,
    PerModelEnsembleEntry, ThreeClassProbs,
};
use lovely_png_core::forensics::{
    self, CustomLsbConfig, CustomLsbResult, DeepSearchCategory, DeepSearchFinding,
    DeepSearchTarget, PixelStegoLocation, StegoBitSample, StegoProofStep, ZstegScanOrder,
};
use lovely_png_core::repair::{
    self, CandidateSource, DimensionCandidate, RepairActionLog, RepairDiagnosis, RepairIssueKind,
    SalvageMode,
};
use lovely_png_core::scanline;
use lovely_png_core::{
    AuthenticityReport, AuthenticityVerdict, C2paHashStatus, ChunkType, ColorType,
    ContradictionFinding, ContradictionSeverity, EvidenceTier, IhdrInfo, ImageSourceFormat,
    PillarStatus, PillarSummary, PngDocument, ProvenanceNode, ProvenanceStageKind,
    RgbaImageBuffer, SignatureStrength, ValidationIssue, ValidationSeverity,
    WatermarkConfidenceTier, compute_crc, validate_document,
};

use crate::components::bento::{drawer_section, drawer_section_header, drawer_section_last};
use crate::components::{
    ButtonVariant, IconName, InlineSliderState, ToastLevel, bento_divider, chunk_tag_pill,
    compact_button, compact_button_with_icon, icon, icon_label, pill_badge,
    render_checker_thumbnail, render_inline_slider, rgba_to_render_image, rounded_button_with_icon,
    segmented_pill_container, segmented_pill_item, status_dot,
};
use crate::i18n::{Lang, color_type_label, filter_label, format_bytes, tr};
use crate::onnx_ai::{self, AiModelPreset, DownloadStage};
use crate::state::{
    ActiveStegoSpotlight, AiDetectTabCache, AiModelDownloadState, AppStore, AuthenticityModalTab,
    AuthenticitySubTab, AuthenticityTabCache, CanvasOverlayMode, CompareMode, DeepSearchTabCache,
    DocumentTab, ForensicCanvasOverlay, HoverPreviewEffect, LIVE_ALIGN_MAX_DIM, LiveDimensionAlign,
    PendingAppAction, ToolRailTab,
};
use crate::theme::{RADIUS_PILL, ThemeColors, mono_font, ui_font_medium, ui_font_semibold};

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

fn rgb_to_hsla(c: [u8; 3]) -> Hsla {
    let hex = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
    rgb(hex).into()
}

fn filter_hsla(filter: u8) -> Hsla {
    rgb_to_hsla(forensics::filter_color_rgb(filter))
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix} ...")
    } else {
        prefix
    }
}

fn utf8_printable_text(bytes: &[u8]) -> Option<String> {
    let trimmed_end = bytes
        .iter()
        .rposition(|&b| b != 0)
        .map_or(0, |idx| idx + 1);
    let slice = &bytes[..trimmed_end];
    if slice.is_empty() {
        return None;
    }
    let s = std::str::from_utf8(slice).ok()?.trim();
    if s.is_empty() {
        return None;
    }
    let total = s.chars().count();
    let printable = s
        .chars()
        .filter(|&c| !c.is_control() || matches!(c, '\n' | '\r' | '\t'))
        .count();
    if total > 0 && printable * 4 >= total * 3 {
        Some(s.to_string())
    } else {
        None
    }
}

/// Semantic soft-background, foreground color, and icon for an [`AiVerdict`].
fn ai_verdict_palette(verdict: AiVerdict, theme: &ThemeColors) -> (Hsla, Hsla, IconName) {
    match verdict {
        AiVerdict::ConfirmedAi => (theme.danger_soft, theme.danger, IconName::AlertTriangle),
        AiVerdict::LikelyAi => (theme.warning_soft, theme.warning, IconName::AlertTriangle),
        AiVerdict::Suspicious => (theme.indigo_soft, theme.indigo, IconName::Info),
        AiVerdict::Inconclusive => (theme.info_soft, theme.info, IconName::Info),
        AiVerdict::LikelyOrganic => (theme.success_soft, theme.success, IconName::CheckCircle),
    }
}

/// Localized label and badge colors for an [`AiEvidenceStrength`].
fn ai_strength_badge(
    strength: AiEvidenceStrength,
    lang: Lang,
    theme: &ThemeColors,
) -> (&'static str, Hsla, Hsla) {
    match strength {
        AiEvidenceStrength::Conclusive => (
            tr(lang, "决定性", "Conclusive"),
            theme.danger_soft,
            theme.danger,
        ),
        AiEvidenceStrength::Strong => (tr(lang, "强", "Strong"), theme.warning_soft, theme.warning),
        AiEvidenceStrength::Moderate => (tr(lang, "中", "Moderate"), theme.indigo_soft, theme.indigo),
        AiEvidenceStrength::Weak => (
            tr(lang, "弱", "Weak"),
            theme.slate_badge_bg,
            theme.slate_badge_fg,
        ),
        AiEvidenceStrength::CounterEvidence => (
            tr(lang, "反向依据", "Counter"),
            theme.success_soft,
            theme.success,
        ),
    }
}

/// Returns true if an [`AiEvidenceKind`] represents hard provenance or embedded watermark proof.
fn is_hard_ai_evidence(kind: AiEvidenceKind) -> bool {
    matches!(
        kind,
        AiEvidenceKind::HardMetadata
            | AiEvidenceKind::C2paCredential
            | AiEvidenceKind::NationalAigc
            | AiEvidenceKind::StealthWatermark
    )
}

/// Semantic fill color for a `0..=100` AI statistical signal progress bar.
fn ai_score_bar_color(score: f32, theme: &ThemeColors) -> Hsla {
    if score >= 68.0 {
        theme.danger
    } else if score >= 40.0 {
        theme.warning
    } else {
        theme.success
    }
}

/// Semantic soft-background, foreground color, and icon for an [`AuthenticityVerdict`].
fn authenticity_verdict_palette(
    verdict: AuthenticityVerdict,
    theme: &ThemeColors,
) -> (Hsla, Hsla, IconName) {
    match verdict {
        AuthenticityVerdict::AuthenticConsistent => {
            (theme.success_soft, theme.success, IconName::CheckCircle)
        }
        AuthenticityVerdict::AiGeneratedConfirmed => {
            (theme.indigo_soft, theme.indigo, IconName::Sparkles)
        }
        AuthenticityVerdict::TamperedOrContradictory => {
            (theme.danger_soft, theme.danger, IconName::AlertTriangle)
        }
        AuthenticityVerdict::AiOrSyntheticSuspected => {
            (theme.warning_soft, theme.warning, IconName::AlertTriangle)
        }
        AuthenticityVerdict::EditedOrReencoded => (theme.info_soft, theme.info, IconName::Edit3),
        AuthenticityVerdict::Inconclusive | AuthenticityVerdict::InsufficientMetadata => {
            (theme.slate_badge_bg, theme.slate_badge_fg, IconName::Info)
        }
    }
}

/// Concise 4–6 char drawer title for each of the 8 authenticity forensic pillars so
/// the 2×4 side-drawer grid never crowds count badges or clips mid-glyph.
fn pillar_drawer_short_title(pillar: &PillarSummary, lang: Lang) -> SharedString {
    match pillar.id.as_str() {
        "magic_format" => tr(lang, "格式魔数", "Magic & Ext").into(),
        "metadata_codec" => tr(lang, "元数据编码", "Meta & Codec").into(),
        "ai_watermark" => tr(lang, "AI 与水印", "AI & Watermark").into(),
        "c2pa_iptc" => "C2PA / IPTC".into(),
        "local_tamper" => tr(lang, "局部篡改", "Local Tamper").into(),
        "timeline_path" => tr(lang, "时间线传输", "Timeline").into(),
        "cross_check" => tr(lang, "交叉印证", "Cross-Check").into(),
        "provenance_chain" => tr(lang, "溯源链路", "Provenance").into(),
        _ => match lang {
            Lang::Zh => pillar.title_zh.clone().into(),
            Lang::En => pillar.title_en.clone().into(),
        },
    }
}

/// Clamps a pillar card's concise takeaway to a clean character budget with a single `…`
/// so natural 2-line wrapping inside ~132px cards never clips mid-glyph.
fn clamp_drawer_takeaway(text: &str, lang: Lang) -> String {
    let trimmed = text.trim();
    let max_chars = match lang {
        Lang::Zh => 22,
        Lang::En => 42,
    };
    let mut iter = trimmed.chars();
    let prefix: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{prefix}…")
    } else {
        prefix
    }
}

/// Semantic dot & badge colors for one of the 8 authenticity forensic pillars.
fn pillar_status_palette(status: PillarStatus, theme: &ThemeColors) -> (Hsla, Hsla) {
    match status {
        PillarStatus::Clean => (theme.success_soft, theme.success),
        PillarStatus::Info => (theme.info_soft, theme.info),
        PillarStatus::Warning => (theme.warning_soft, theme.warning),
        PillarStatus::Alert => (theme.danger_soft, theme.danger),
    }
}

/// Badge colors for an [`EvidenceTier`] pill.
fn evidence_tier_palette(tier: EvidenceTier, theme: &ThemeColors) -> (Hsla, Hsla) {
    match tier {
        EvidenceTier::HardEvidence => (theme.accent_soft, theme.accent),
        EvidenceTier::StrongFingerprint => (theme.indigo_soft, theme.indigo),
        EvidenceTier::ProbabilityInference => (theme.warning_soft, theme.warning),
    }
}

/// Short localized label & badge colors for a [`ContradictionSeverity`] pill.
fn contradiction_severity_badge(
    severity: ContradictionSeverity,
    lang: Lang,
    theme: &ThemeColors,
) -> (&'static str, Hsla, Hsla) {
    match severity {
        ContradictionSeverity::High => (tr(lang, "高危", "High"), theme.danger_soft, theme.danger),
        ContradictionSeverity::Medium => {
            (tr(lang, "中危", "Medium"), theme.warning_soft, theme.warning)
        }
        ContradictionSeverity::Low => (tr(lang, "提示", "Info"), theme.info_soft, theme.info),
    }
}

/// Accent tint & icon for a [`ProvenanceStageKind`] node in the vertical provenance chain.
fn provenance_stage_style(kind: ProvenanceStageKind, theme: &ThemeColors) -> (Hsla, Hsla, IconName) {
    match kind {
        ProvenanceStageKind::Origin => (theme.success_soft, theme.success, IconName::Image),
        ProvenanceStageKind::AiWorkflow => (theme.indigo_soft, theme.indigo, IconName::Sparkles),
        ProvenanceStageKind::EditStep => (theme.warning_soft, theme.warning, IconName::Edit3),
        ProvenanceStageKind::Encoding => (theme.info_soft, theme.info, IconName::Code),
        ProvenanceStageKind::Transmission => {
            (theme.teal_soft, theme.teal, IconName::ArrowLeftRight)
        }
        ProvenanceStageKind::CurrentFile => (theme.accent_soft, theme.accent, IconName::FileText),
    }
}

/// Semantic soft-background, foreground color, and icon for an [`EnsembleRecommendationKind`].
fn ensemble_recommendation_palette(
    kind: EnsembleRecommendationKind,
    theme: &ThemeColors,
) -> (Hsla, Hsla, IconName) {
    match kind {
        EnsembleRecommendationKind::LocalFaceSwapOrInpaint => {
            (theme.danger_soft, theme.danger, IconName::Scan)
        }
        EnsembleRecommendationKind::FullImageAiGenerated => {
            (theme.indigo_soft, theme.indigo, IconName::Sparkles)
        }
        EnsembleRecommendationKind::Inconclusive | EnsembleRecommendationKind::ModelDisagreementReview => {
            (theme.info_soft, theme.info, IconName::Info)
        }
        EnsembleRecommendationKind::SuspiciousSynthetic => {
            (theme.warning_soft, theme.warning, IconName::AlertTriangle)
        }
        EnsembleRecommendationKind::ConsistentAuthentic => {
            (theme.success_soft, theme.success, IconName::CheckCircle)
        }
    }
}

/// Concise localized badge label for an [`EnsembleRecommendationKind`] inside narrow drawer chips.
fn ensemble_recommendation_short_label(
    kind: EnsembleRecommendationKind,
    lang: Lang,
) -> &'static str {
    match kind {
        EnsembleRecommendationKind::LocalFaceSwapOrInpaint => {
            tr(lang, "局部异常 · 复核", "Local Anomaly")
        }
        EnsembleRecommendationKind::FullImageAiGenerated => tr(lang, "倾向全图生成", "Likely Full-Image AI"),
        EnsembleRecommendationKind::Inconclusive => tr(lang, "无法判断", "Inconclusive"),
        EnsembleRecommendationKind::ModelDisagreementReview => {
            tr(lang, "模型分歧 · 复核", "Model Disagreement")
        }
        EnsembleRecommendationKind::SuspiciousSynthetic => {
            tr(lang, "中度疑似合成", "Suspicious Synthetic")
        }
        EnsembleRecommendationKind::ConsistentAuthentic => {
            tr(lang, "未见明确信号", "No Clear Signal")
        }
    }
}

/// Semantic foreground color for a neural probability value in `0.0..=1.0`.
fn ensemble_prob_color(prob: f32, theme: &ThemeColors) -> Hsla {
    let p = prob.clamp(0.0, 1.0);
    if p >= 0.70 {
        theme.danger
    } else if p >= 0.45 {
        theme.warning
    } else if p <= 0.25 {
        theme.success
    } else {
        theme.text_primary
    }
}

/// Formats a normalized `0.0..=1.0` probability as an integer percentage string.
fn format_prob_pct(prob: f32) -> String {
    let pct = if prob.is_finite() {
        (prob * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    format!("{pct:.0}%")
}

/// Formats a local-vs-background probability delta (`-1.0..=1.0`) with a leading `+` when positive.
fn format_delta_pct(delta: f32) -> String {
    let pct = if delta.is_finite() {
        (delta * 100.0).clamp(-100.0, 100.0)
    } else {
        0.0
    };
    if pct >= 0.5 {
        format!("+{pct:.0}%")
    } else if pct <= -0.5 {
        format!("{pct:.0}%")
    } else {
        "0%".to_string()
    }
}

/// Estimates proportional horizontal glyph units (at 11px UI font) for clamping model titles
/// cleanly inside a 340-360px drawer card without mid-word clipping.
fn drawer_model_char_units(ch: char) -> f32 {
    if !ch.is_ascii() {
        if ch == '·' { 0.55 } else { 1.80 }
    } else if matches!(
        ch,
        ' ' | '.' | ',' | ':' | ';' | '!' | 'i' | 'l' | 'I' | '1' | 't' | 'f' | 'r' | '(' | ')' | '/' | '-'
    ) {
        0.62
    } else if matches!(ch, 'M' | 'W' | 'm' | 'w') || ch.is_ascii_uppercase() {
        1.12
    } else {
        0.96
    }
}

/// Clamps overly wide model names cleanly at a word or parenthetical boundary with a trailing `…`
/// so per-model ensemble cards inside the 340px drawer never clip mid-token before the verdict pill.
fn clamp_drawer_model_name(name: &str) -> String {
    const MAX_FULL_UNITS: f32 = 32.5;
    const CLAMP_TARGET_UNITS: f32 = 30.0;

    let trimmed = name.trim();
    let total_units: f32 = trimmed.chars().map(drawer_model_char_units).sum();
    if total_units <= MAX_FULL_UNITS {
        return trimmed.to_string();
    }

    let mut used = 0.0_f32;
    let mut byte_end = 0usize;
    for (idx, ch) in trimmed.char_indices() {
        let w = drawer_model_char_units(ch);
        if used + w > CLAMP_TARGET_UNITS {
            break;
        }
        used += w;
        byte_end = idx + ch.len_utf8();
    }

    let mut slice = &trimmed[..byte_end];

    // Drop any dangling unclosed parenthetical suffix (e.g. `(FP32 · 8`) cleanly before `(`.
    let open_ascii = slice.matches('(').count();
    let close_ascii = slice.matches(')').count();
    if open_ascii > close_ascii {
        if let Some(pos) = slice.rfind('(') {
            if pos >= 8 {
                slice = &slice[..pos];
            }
        }
    }
    let open_cjk = slice.matches('（').count();
    let close_cjk = slice.matches('）').count();
    if open_cjk > close_cjk {
        if let Some(pos) = slice.rfind('（') {
            if pos >= 8 {
                slice = &slice[..pos];
            }
        }
    }

    // If cutting inside an ASCII alphanumeric token, step back to the nearest delimiter when reasonable.
    let cut_mid_ascii_word = slice
        .chars()
        .last()
        .is_some_and(|c| c.is_ascii_alphanumeric())
        && trimmed[slice.len()..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric());
    if cut_mid_ascii_word {
        if let Some(pos) = slice.rfind([' ', '_', '-', '/']) {
            if pos * 2 >= slice.len() {
                slice = &slice[..pos];
            }
        }
    }

    let clean = slice.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '·' | '-' | '_' | '/' | '(' | '（' | ',' | ':')
    });
    if clean.is_empty() {
        format!("{}…", &trimmed[..byte_end])
    } else {
        format!("{clean}…")
    }
}

/// Compact localized icon & short title for each [`ForensicCanvasOverlay`] mode card.
fn forensic_overlay_card_meta(
    mode: ForensicCanvasOverlay,
    lang: Lang,
) -> (IconName, &'static str, &'static str) {
    match mode {
        ForensicCanvasOverlay::None => (
            IconName::Eye,
            tr(lang, "原图", "Original"),
            tr(lang, "关闭叠加", "No overlay"),
        ),
        ForensicCanvasOverlay::NeuralLocal => (
            IconName::Cpu,
            tr(lang, "神经人脸/局部热图", "Neural Face/Local"),
            tr(lang, "多模型人脸与局部块", "Multi-model face & patch"),
        ),
        ForensicCanvasOverlay::Ela => (
            IconName::Activity,
            tr(lang, "ELA 误差级别", "ELA Error Map"),
            tr(lang, "压缩误差热点", "Recompression diff"),
        ),
        ForensicCanvasOverlay::BlockGrid => (
            IconName::Layers,
            tr(lang, "JPEG 8×8 块网格", "JPEG 8x8 Grid"),
            tr(lang, "对齐与幽灵检测", "Phase & Ghost"),
        ),
        ForensicCanvasOverlay::CopyMove => (
            IconName::Scan,
            tr(lang, "Copy-Move 克隆", "Copy-Move Clones"),
            tr(lang, "画面内复制粘贴", "Cloned patches"),
        ),
        ForensicCanvasOverlay::PatchHeatmap => (
            IconName::Zap,
            tr(lang, "局部异常热图", "Patch Heatmap"),
            tr(lang, "局部纹理偏离", "Local texture shift"),
        ),
        ForensicCanvasOverlay::NoiseResidual => (
            IconName::Eye,
            tr(lang, "高频噪声残差", "Noise Residual"),
            tr(lang, "传感器颗粒分布", "Micro-noise grain"),
        ),
        ForensicCanvasOverlay::FftSpectrum => (
            IconName::Sparkles,
            tr(lang, "2D 频谱图", "2D FFT Spectrum"),
            tr(lang, "周期上采样尖峰", "Upsampler peaks"),
        ),
    }
}

/// Concise metadata subline for all 7 [`AiModelPreset`] variants.
fn onnx_preset_meta_subline(preset: AiModelPreset, lang: Lang) -> String {
    let meta = onnx_ai::preset_meta(preset);
    match preset {
        AiModelPreset::Frontier2026Fp16 => {
            format!("{:.1} MB · 384×384 FP16 · {}", meta.approx_mb, meta.license)
        }
        AiModelPreset::DeepfakeV2Int8 => {
            format!("{:.1} MB · ViT-Base · {}", meta.approx_mb, meta.license)
        }
        AiModelPreset::AiDeepfakeReal3Class => {
            format!("{:.1} MB · 3-Class INT8 · {}", meta.approx_mb, meta.license)
        }
        AiModelPreset::CommunityForensicsViT => {
            format!("{:.1} MB · 384×384 · {}", meta.approx_mb, meta.license)
        }
        AiModelPreset::DistilledInt8 => {
            format!("{:.1} MB · 224×224 · {}", meta.approx_mb, meta.license)
        }
        AiModelPreset::SmogyInt8 => {
            format!("{:.1} MB · Swin · {}", meta.approx_mb, meta.license)
        }
        AiModelPreset::Custom => {
            tr(lang, "本地 .onnx · 224×224", "Local .onnx · 224x224").to_string()
        }
    }
}

/// Short localized card title & subtitle for each of the 7 ONNX presets.
pub(super) fn onnx_preset_chip_labels(
    preset: AiModelPreset,
    lang: Lang,
) -> (&'static str, &'static str) {
    match preset {
        AiModelPreset::Frontier2026Fp16 => (
            tr(lang, "Frontier 2026", "Frontier 2026"),
            tr(lang, "42 MB · 推荐 · FLUX.2", "42 MB · Rec · FLUX.2"),
        ),
        AiModelPreset::DeepfakeV2Int8 => (
            tr(lang, "人脸 Deepfake", "Face Deepfake"),
            tr(lang, "83 MB · 换脸专精", "83 MB · Face Swap"),
        ),
        AiModelPreset::AiDeepfakeReal3Class => (
            tr(lang, "AI/换脸/实拍", "AI / Fake / Real"),
            tr(lang, "83 MB · 三分类", "83 MB · 3-Class"),
        ),
        AiModelPreset::CommunityForensicsViT => {
            (tr(lang, "CVPR25 跨模型", "CVPR25 ViT"), "83 MB · 384px")
        }
        AiModelPreset::DistilledInt8 => (tr(lang, "轻量通用", "Distilled"), "15 MB · MIT"),
        AiModelPreset::SmogyInt8 => (tr(lang, "传统扩散 SMOGY", "Legacy SMOGY"), "89 MB · Swin"),
        AiModelPreset::Custom => (
            tr(lang, "自定义 .onnx", "Custom .onnx"),
            tr(lang, "加载本地模型文件", "Load local .onnx file"),
        ),
    }
}

/// Optional compact highlight badge `(short_chip_label, detail_badge_label, is_recommended)` for
/// standout ONNX presets (`Frontier2026Fp16` and `AiDeepfakeReal3Class`).
fn onnx_preset_highlight_badge(
    preset: AiModelPreset,
    lang: Lang,
) -> Option<(&'static str, &'static str, bool)> {
    match preset {
        AiModelPreset::Frontier2026Fp16 => Some((
            tr(lang, "推荐", "Rec"),
            tr(lang, "推荐 · FLUX.2", "Rec · FLUX.2"),
            true,
        )),
        AiModelPreset::AiDeepfakeReal3Class => Some((
            tr(lang, "三分类", "3-Class"),
            tr(lang, "三分类", "3-Class"),
            false,
        )),
        _ => None,
    }
}

fn format_mb_progress(downloaded: u64, total: Option<u64>) -> String {
    let dl_mb = (downloaded as f64) / (1024.0 * 1024.0);
    match total {
        Some(tot) if tot > 0 => {
            let tot_mb = (tot as f64) / (1024.0 * 1024.0);
            format!("{dl_mb:.1} / {tot_mb:.1} MB")
        }
        _ if downloaded > 0 => format!("{dl_mb:.1} MB"),
        _ => String::new(),
    }
}

/// Computes a stable content fingerprint for a generic (non-PNG) image tab from its format
/// discriminant, raw source byte length, and CRC-32 checksum.
fn generic_image_fingerprint(
    format: ImageSourceFormat,
    raw_bytes: Option<&[u8]>,
    decoded: Option<&RgbaImageBuffer>,
) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    std::mem::discriminant(&format).hash(&mut hasher);
    if let Some(bytes) = raw_bytes {
        bytes.len().hash(&mut hasher);
        compute_crc(b"GENI", bytes).hash(&mut hasher);
    } else if let Some(img) = decoded {
        img.width.hash(&mut hasher);
        img.height.hash(&mut hasher);
        img.pixels.len().hash(&mut hasher);
        compute_crc(b"RGBA", &img.pixels).hash(&mut hasher);
    }
    hasher.finish()
}

/// Computes the unified AI-detection cache fingerprint for both native PNG and generic image tabs.
fn ai_detect_tab_fingerprint(tab: &DocumentTab) -> u64 {
    if tab.is_png() {
        deep_search_doc_fingerprint(&tab.doc)
    } else {
        generic_image_fingerprint(
            tab.source_format,
            tab.raw_source_bytes.as_deref(),
            tab.mod_decode.as_ref().map(|d| &d.image),
        )
    }
}

/// Semantic soft-background and foreground colors for a [`DeepSearchCategory`] badge.
fn deep_search_category_colors(category: DeepSearchCategory, theme: &ThemeColors) -> (Hsla, Hsla) {
    match category {
        DeepSearchCategory::PixelBits => (theme.accent_soft, theme.accent),
        DeepSearchCategory::ChunkSideChannel => (theme.warning_soft, theme.warning),
        DeepSearchCategory::UnusedIdatStream => (theme.indigo_soft, theme.indigo),
        DeepSearchCategory::IendTrailing => (theme.danger_soft, theme.danger),
        DeepSearchCategory::PixelBufferFile => (theme.teal_soft, theme.teal),
        DeepSearchCategory::ApngStego => (theme.info_soft, theme.info),
    }
}

/// Formats the monospace assembly summary footer for a [`StegoProofStep`].
fn format_proof_step_footer(step: &StegoProofStep, lang: Lang) -> Option<String> {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(bits) = step.assembled_bits.as_deref().filter(|s| !s.is_empty()) {
        parts.push(bits);
    }
    if let Some(hex) = step.result_byte_hex.as_deref().filter(|s| !s.is_empty()) {
        parts.push(hex);
    }
    if let Some(ch) = step.result_char.as_deref().filter(|s| !s.is_empty()) {
        parts.push(ch);
    }
    if parts.is_empty() {
        return None;
    }
    let joined = parts.join(" → ");
    if step.assembled_bits.as_deref().is_some_and(|s| !s.is_empty()) {
        Some(match lang {
            Lang::Zh => format!("拼出 {joined}"),
            Lang::En => format!("Assembled {joined}"),
        })
    } else {
        Some(match lang {
            Lang::Zh => format!("结果 {joined}"),
            Lang::En => format!("Result {joined}"),
        })
    }
}

/// Resolves the best `(chunk_index, chunk_tag, payload_relative_offset)` for a Deep Search Hex jump.
fn resolve_hex_jump_target(
    doc: &PngDocument,
    chunk_indices: &[usize],
    file_offset: Option<usize>,
) -> Option<(usize, String, usize)> {
    let offsets = doc.current_chunk_offsets();
    if let Some(off) = file_offset {
        for (idx, chunk) in doc.chunks.iter().enumerate() {
            let start = offsets.get(idx).copied().unwrap_or(8);
            let payload_start = start.saturating_add(8);
            let total_end = start.saturating_add(12).saturating_add(chunk.data.len());
            if off >= start && off < total_end {
                let rel = off
                    .saturating_sub(payload_start)
                    .min(chunk.data.len().saturating_sub(1));
                return Some((idx, chunk.chunk_type.display_string(), rel));
            }
        }
    }
    if let Some(&first_idx) = chunk_indices.first() {
        if let Some(chunk) = doc.chunks.get(first_idx) {
            return Some((first_idx, chunk.chunk_type.display_string(), 0));
        }
    }
    if file_offset.is_some() {
        if let Some((last_idx, chunk)) = doc.chunks.iter().enumerate().next_back() {
            let rel = chunk.data.len().saturating_sub(1);
            return Some((last_idx, chunk.chunk_type.display_string(), rel));
        }
    }
    None
}

/// Resolves the best chunk index in `doc` for a Repair diagnosis issue to support quick Hex jumps.
fn resolve_repair_issue_chunk_index(doc: &PngDocument, kind: RepairIssueKind) -> Option<usize> {
    match kind {
        RepairIssueKind::TamperedDimensions | RepairIssueKind::ZeroedIhdrCrc => doc
            .chunks
            .iter()
            .position(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IHDR")),
        RepairIssueKind::BadChunkCrcs => doc.chunks.iter().position(|c| !c.crc_valid),
        RepairIssueKind::AppleCgbi => doc
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::CGBI),
        RepairIssueKind::CorruptedChunkNames => doc
            .chunks
            .iter()
            .position(|c| !c.chunk_type.is_valid_ascii_name()),
        RepairIssueKind::TruncatedIdatStream
        | RepairIssueKind::ScrambledIdatOrder
        | RepairIssueKind::ChunkSideChannelStego => doc
            .chunks
            .iter()
            .position(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IDAT")),
        RepairIssueKind::EmbeddedTrailingPng => doc
            .chunks
            .iter()
            .rposition(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IEND"))
            .or_else(|| doc.chunks.len().checked_sub(1)),
        _ => None,
    }
}

/// Builds a clean default export filename for a Deep Search carved payload.
fn deep_search_export_filename(finding_id: u64, ext: Option<&str>) -> String {
    let clean_ext = ext
        .map(|s| s.trim().trim_start_matches('.'))
        .filter(|s| !s.is_empty())
        .unwrap_or("bin");
    format!("deep_search_{finding_id}.{clean_ext}")
}

/// Computes an overlay-independent document content fingerprint for Deep Search caching so
/// toggling canvas spotlights, APNG scatter plots, or manual bit-plane overlays never invalidates
/// cached Deep Search findings, while any chunk/CRC/data/trailing-byte edit immediately does.
fn deep_search_doc_fingerprint(doc: &PngDocument) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let mut hasher = DefaultHasher::new();
    doc.signature_valid.hash(&mut hasher);
    doc.chunks.len().hash(&mut hasher);
    for chunk in &doc.chunks {
        chunk.id.hash(&mut hasher);
        chunk.chunk_type.0.hash(&mut hasher);
        chunk.crc.hash(&mut hasher);
        chunk.crc_valid.hash(&mut hasher);
        chunk.data.len().hash(&mut hasher);
        compute_crc(&chunk.chunk_type.0, &chunk.data).hash(&mut hasher);
    }
    doc.trailing_data.len().hash(&mut hasher);
    compute_crc(b"TRAI", &doc.trailing_data).hash(&mut hasher);
    hasher.finish()
}

fn default_custom_lsb_config() -> CustomLsbConfig {
    CustomLsbConfig {
        channel_masks: [0b0000_0001, 0b0000_0001, 0b0000_0001, 0],
        channel_masks_high: [0; 4],
        channel_order: [0, 1, 2, 3],
        channel_count: 4,
        scan_order: ZstegScanOrder::Xy,
        msb_first: true,
        invert: false,
        max_bytes: 2048,
    }
}

fn normalized_png_bit_depth(doc: &PngDocument) -> u8 {
    match doc.parse_ihdr().map(|h| h.bit_depth).unwrap_or(8) {
        1 | 2 | 4 | 8 | 16 => doc.parse_ihdr().map(|h| h.bit_depth).unwrap_or(8),
        _ => 8,
    }
}

fn bit_plane_channel_short(ch: u8) -> &'static str {
    match ch {
        0 => "R",
        1 => "G",
        2 => "B",
        3 => "A",
        _ => "RGB",
    }
}

fn color_type_short(ct: ColorType, lang: Lang) -> &'static str {
    match ct {
        ColorType::Grayscale => tr(lang, "灰度", "Gray"),
        ColorType::Rgb => "RGB",
        ColorType::Indexed => tr(lang, "索引", "Indexed"),
        ColorType::GrayscaleAlpha => tr(lang, "灰+透", "Gray+A"),
        ColorType::Rgba => "RGBA",
    }
}

/// Returns `tab.raw_source_bytes` only while `tab.doc` still represents an unmodified document
/// whose signature or chunk framing is broken, so repaired or load-rescued PNGs never re-flag
/// stale raw byte-stream alerts in `diagnose_png_repair` or `auto_repair_png`.
fn effective_raw_source_bytes(tab: &DocumentTab) -> Option<&[u8]> {
    let raw = tab.raw_source_bytes.as_deref()?;
    if tab.doc != tab.original_doc {
        return None;
    }
    let framing_intact = tab.doc.signature_valid
        && tab
            .doc
            .chunks
            .iter()
            .any(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IHDR"))
        && tab
            .doc
            .chunks
            .iter()
            .any(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IDAT"))
        && tab
            .doc
            .chunks
            .iter()
            .any(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IEND"))
        && tab
            .doc
            .chunks
            .iter()
            .all(|c| c.chunk_type.is_valid_ascii_name());
    if framing_intact { None } else { Some(raw) }
}

/// Rounded status pill badge pairing a leading SVG icon with crisp text.
fn icon_pill_badge(
    icon_name: IconName,
    icon_px: f32,
    text: impl Into<SharedString>,
    bg: Hsla,
    fg: Hsla,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_center()
        .gap(px(4.0))
        .px(px(7.0))
        .py(px(2.0))
        .rounded(px(RADIUS_PILL))
        .bg(bg)
        .text_color(fg)
        .font(ui_font_medium())
        .text_size(px(11.0))
        .line_height(px(14.0))
        .whitespace_nowrap()
        .flex_shrink_0()
        .child(icon(icon_name, icon_px, fg))
        .child(text.into())
}

/// Compact recessed key-value telemetry tile for the 2×2 Repair summary grid (no nested card shadows).
fn telemetry_tile(
    label: impl Into<SharedString>,
    value: impl Into<SharedString>,
    val_color: Hsla,
    border_override: Option<Hsla>,
    theme: &ThemeColors,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .flex_1()
        .min_w_0()
        .px(px(9.0))
        .py(px(7.0))
        .rounded(px(8.0))
        .bg(theme.subcard_bg)
        .border_1()
        .border_color(border_override.unwrap_or(theme.border_subtle))
        .child(
            div()
                .text_size(px(10.5))
                .line_height(px(14.0))
                .text_color(theme.text_muted)
                .truncate()
                .child(label.into()),
        )
        .child(
            div()
                .font(mono_font())
                .font_weight(FontWeight::SEMIBOLD)
                .text_size(px(12.5))
                .line_height(px(17.0))
                .text_color(val_color)
                .truncate()
                .child(value.into()),
        )
}

/// Lightweight cached scanline anomaly & padding-bit summary for the Forensics drawer.
struct ScanlineSummaryCache {
    tab_id: u64,
    doc_fingerprint: u64,
    bit_depth: u8,
    anomalous_count: usize,
    invalid_filter_count: usize,
    nonzero_padding_rows: usize,
}

/// Cached per-revision PNG Repair Lab telemetry and GPU candidate thumbnails.
struct RepairLabCache {
    tab_id: u64,
    render_revision: u64,
    diagnosis: RepairDiagnosis,
    candidates: Vec<(DimensionCandidate, Option<Arc<RenderImage>>)>,
}

/// Snapshot extracted from `AppStore` during `sync_state_with_active_tab`.
struct ActiveTabSyncSnapshot {
    tab_id: u64,
    rev: u64,
    overlay_bp: Option<(u8, u8)>,
    diag_issues: Option<Vec<ValidationIssue>>,
    invalidate_deep_search: bool,
    custom_lsb_result_update: Option<Option<CustomLsbResult>>,
    scanline_summary_update: Option<Option<ScanlineSummaryCache>>,
    repair_diag: Option<RepairDiagnosis>,
    live_align: Option<LiveDimensionAlign>,
}

/// Read-only snapshot extracted from `AppStore` during `ExpertInspectorView::render`.
struct RenderTabSnapshot {
    tab_id: u64,
    source_format: ImageSourceFormat,
    is_png: bool,
    doc: PngDocument,
    bit_depth: u8,
    overlay_mode: CanvasOverlayMode,
    apng_frame_index: usize,
    raw_filters: Vec<u8>,
    has_decoded_image: bool,
    has_raw_bytes: bool,
    live_align: Option<LiveDimensionAlign>,
    active_spotlight_id: Option<u64>,
    deep_search_cache: Option<DeepSearchTabCache>,
    ai_detect_cache: Option<AiDetectTabCache>,
    authenticity_cache: Option<AuthenticityTabCache>,
    authenticity_subtab: AuthenticitySubTab,
    forensic_overlay: ForensicCanvasOverlay,
    ela_quality: u8,
    ela_scale: f32,
    custom_lsb_config: CustomLsbConfig,
    custom_lsb_result: Option<CustomLsbResult>,
    last_repair_actions: Vec<RepairActionLog>,
    ai_model_preset: AiModelPreset,
    ai_use_cn_mirror: bool,
    ai_tta_enabled: bool,
    ai_backend: onnx_ai::InferenceBackend,
    ai_custom_model_path: Option<PathBuf>,
    ai_custom_logit_index: usize,
    ai_model_download_state: AiModelDownloadState,
}

// ===========================================================================
// ExpertInspectorView — V2 Single-Focus Deep Technical Drawer
// ===========================================================================

/// V2 Single-Focus Studio Drawer serving the three deep technical Icon Rail panels:
/// - `ToolRailTab::Repair`: 9-Engine (A–I) Smart PNG Repair Studio
/// - `ToolRailTab::Forensics`: Deep Search, Native Bit-Plane Explorer, Scanline Filters & Spec Diagnostics
/// - `ToolRailTab::AiDetect`: Unified 8-Pillar Authenticity Forensics, Tamper Canvas & Provenance
pub struct ExpertInspectorView {
    store: Entity<AppStore>,
    repair_scroll_handle: ScrollHandle,
    forensics_scroll_handle: ScrollHandle,
    ai_detect_scroll_handle: ScrollHandle,

    bit_plane_channel: u8,
    bit_plane_bit: u8,

    cached_diag_key: Option<(u64, u64)>,
    cached_diag_issues: Vec<ValidationIssue>,

    // Tracks last `(tab_id, render_revision)` checked for Deep Search cache validity.
    last_checked_ds_rev: Option<(u64, u64)>,

    // Collapsible Custom Bit-Mask Playground UI toggles (config & results live on `DocumentTab`).
    custom_lsb_open: bool,
    custom_lsb_high_byte: bool,

    // Lightweight scanline anomaly & padding-bit summary for Forensics Filters section.
    scanline_summary_seen_rev: Option<(u64, u64)>,
    scanline_summary: Option<ScanlineSummaryCache>,

    // Repair Studio VRAM-safe thumbnail caches & live alignment controls
    align_expanded: bool,
    repair_cache: Option<RepairLabCache>,
    repair_stale_images: Vec<Arc<RenderImage>>,
    try_cross_color: bool,
    align_width_input: u32,
    align_height_input: u32,
    align_synced_key: Option<(u64, u64)>,
    align_width_slider: InlineSliderState,
    align_height_slider: InlineSliderState,
}

impl ExpertInspectorView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();

        Self {
            store,
            repair_scroll_handle: ScrollHandle::new(),
            forensics_scroll_handle: ScrollHandle::new(),
            ai_detect_scroll_handle: ScrollHandle::new(),

            bit_plane_channel: 0,
            bit_plane_bit: 0,

            cached_diag_key: None,
            cached_diag_issues: Vec::new(),

            last_checked_ds_rev: None,

            custom_lsb_open: false,
            custom_lsb_high_byte: false,

            scanline_summary_seen_rev: None,
            scanline_summary: None,

            align_expanded: false,
            repair_cache: None,
            repair_stale_images: Vec::new(),
            try_cross_color: false,
            align_width_input: 256,
            align_height_input: 256,
            align_synced_key: None,
            align_width_slider: InlineSliderState::new(),
            align_height_slider: InlineSliderState::new(),
        }
    }

    fn queue_repair_stale_image(&mut self, img: Option<Arc<RenderImage>>) {
        if let Some(handle) = img {
            self.repair_stale_images.push(handle);
        }
    }

    fn clear_repair_cache(&mut self) {
        if let Some(old) = self.repair_cache.take() {
            for (_, thumb) in old.candidates {
                self.queue_repair_stale_image(thumb);
            }
        }
    }

    /// Synchronizes manual alignment dimensions to `tab.live_align` so the main canvas updates in real time.
    fn sync_live_align_to_store(&mut self, width: u32, height: u32, cx: &mut Context<Self>) {
        let w = width.clamp(1, LIVE_ALIGN_MAX_DIM);
        let h = height.clamp(1, LIVE_ALIGN_MAX_DIM);
        self.align_width_input = w;
        self.align_height_input = h;
        let cached_actual = self
            .repair_cache
            .as_ref()
            .map(|c| (c.tab_id, c.render_revision, c.diagnosis.actual_idat_bytes));
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let actual_idat_bytes = cached_actual.and_then(|(id, rev, bytes)| {
                    if id == tab.id && rev == tab.render_revision {
                        bytes
                    } else {
                        None
                    }
                });
                tab.clear_hover_preview();
                tab.set_live_align(w, h, actual_idat_bytes);
                cx.notify();
            }
        });
        cx.notify();
    }

    /// Clears active live alignment preview on the current tab while keeping local drawer sliders intact.
    fn clear_live_align_in_store(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.live_align.is_some() {
                    tab.clear_live_align();
                    cx.notify();
                }
            }
        });
        cx.notify();
    }

    fn drain_repair_stale_images(&mut self, window: &mut Window) {
        for stale in self.repair_stale_images.drain(..) {
            let _ = window.drop_image(stale);
        }
    }

    /// Synchronizes per-tab forensics caches, AI detection report, scanline summary, and Repair VRAM caches with the active tab.
    fn sync_state_with_active_tab(
        &mut self,
        active_rail_tab: ToolRailTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let is_repair = active_rail_tab == ToolRailTab::Repair;
        let is_ai_detect = active_rail_tab == ToolRailTab::AiDetect;
        let is_forensics = !is_repair && !is_ai_detect;

        if is_ai_detect {
            let (needs_decode, needs_auth_report) = {
                let store = self.store.read(cx);
                let nd = store
                    .active_tab()
                    .is_some_and(|t| t.needs_render_refresh() || !t.stale_images.is_empty());
                let na = store.active_tab().is_some_and(|tab| {
                    let has_decoded = tab.mod_decode.is_some();
                    !tab.authenticity_cache.as_ref().is_some_and(|c| {
                        c.revision == tab.content_revision && (!has_decoded || c.has_decoded_image)
                    })
                });
                (nd, na)
            };
            if needs_decode || needs_auth_report {
                self.store.update(cx, |store, _cx| {
                    if needs_decode {
                        store.ensure_active_base_textures();
                        store.drain_all_stale_images(window);
                    }
                    let _ = store.ensure_authenticity_report();
                });
            }
        }

        let sync_info = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                let is_png = tab.is_png();
                let overlay_bp = match tab.overlay_mode {
                    CanvasOverlayMode::BitPlane { channel, bit } => Some((channel, bit)),
                    _ => None,
                };
                let diag_needed = is_png
                    && is_forensics
                    && self.cached_diag_key != Some((tab.id, tab.render_revision));
                let diag_issues = if diag_needed {
                    Some(validate_document(&tab.doc))
                } else {
                    None
                };

                // Compute doc fingerprint at most once per `(tab.id, render_revision)` when needed.
                let mut cached_fp: Option<u64> = None;
                let mut get_fp = || -> u64 {
                    *cached_fp.get_or_insert_with(|| ai_detect_tab_fingerprint(tab))
                };

                let invalidate_deep_search = if is_png
                    && self.last_checked_ds_rev != Some((tab.id, tab.render_revision))
                {
                    tab.deep_search_cache.as_ref().is_some_and(|cache| {
                        let cur_fp = get_fp();
                        let cur_dec = tab.mod_decode.is_some();
                        cur_fp != cache.doc_fingerprint || cur_dec != cache.has_decoded_image
                    })
                } else {
                    false
                };

                let custom_lsb_result_update = if is_png
                    && is_forensics
                    && self.custom_lsb_open
                    && tab.custom_lsb_result.is_none()
                    && tab.mod_decode.is_some()
                {
                    let res = tab.mod_decode.as_ref().map(|d| {
                        forensics::extract_custom_lsb_native(
                            &d.image,
                            d.native_samples.as_ref(),
                            &tab.custom_lsb_config,
                        )
                    });
                    Some(res)
                } else {
                    None
                };

                let scanline_summary_update = if is_png
                    && is_forensics
                    && self.scanline_summary_seen_rev != Some((tab.id, tab.render_revision))
                {
                    let cur_fp = get_fp();
                    let already_fresh = self
                        .scanline_summary
                        .as_ref()
                        .is_some_and(|s| s.tab_id == tab.id && s.doc_fingerprint == cur_fp);
                    if already_fresh {
                        None
                    } else {
                        let summary = scanline::inspect_scanlines(&tab.doc).ok().map(|rep| {
                            ScanlineSummaryCache {
                                tab_id: tab.id,
                                doc_fingerprint: cur_fp,
                                bit_depth: rep.bit_depth,
                                anomalous_count: rep.anomalous_rows.len(),
                                invalid_filter_count: rep.filter_counts[5],
                                nonzero_padding_rows: rep.nonzero_padding_rows,
                            }
                        });
                        Some(summary)
                    }
                } else {
                    None
                };

                let repair_needed = is_png
                    && is_repair
                    && self.repair_cache.as_ref().is_none_or(|c| {
                        c.tab_id != tab.id || c.render_revision != tab.render_revision
                    });
                let repair_diag = if repair_needed {
                    Some(repair::diagnose_png_repair(
                        effective_raw_source_bytes(tab),
                        &tab.doc,
                    ))
                } else {
                    None
                };

                ActiveTabSyncSnapshot {
                    tab_id: tab.id,
                    rev: tab.render_revision,
                    overlay_bp,
                    diag_issues,
                    invalidate_deep_search,
                    custom_lsb_result_update,
                    scanline_summary_update,
                    repair_diag,
                    live_align: tab.live_align,
                }
            })
        };

        let Some(ActiveTabSyncSnapshot {
            tab_id,
            rev,
            overlay_bp,
            diag_issues,
            invalidate_deep_search,
            custom_lsb_result_update,
            scanline_summary_update,
            repair_diag,
            live_align,
        }) = sync_info
        else {
            self.clear_repair_cache();
            self.align_synced_key = None;
            self.last_checked_ds_rev = None;
            self.scanline_summary_seen_rev = None;
            self.scanline_summary = None;
            self.drain_repair_stale_images(window);
            return;
        };

        if let Some((ch, bit)) = overlay_bp {
            self.bit_plane_channel = ch;
            self.bit_plane_bit = bit;
        }

        if let Some(issues) = diag_issues {
            self.cached_diag_key = Some((tab_id, rev));
            self.cached_diag_issues = issues;
        }

        self.last_checked_ds_rev = Some((tab_id, rev));
        if is_forensics {
            self.scanline_summary_seen_rev = Some((tab_id, rev));
            if let Some(summary_opt) = scanline_summary_update {
                self.scanline_summary = summary_opt;
            }
        }

        if invalidate_deep_search || custom_lsb_result_update.is_some() {
            self.store.update(cx, |store, _| {
                if let Some(tab) = store.active_tab_mut() {
                    if tab.id == tab_id {
                        if invalidate_deep_search {
                            tab.deep_search_cache = None;
                        }
                        if let Some(res_opt) = custom_lsb_result_update {
                            tab.custom_lsb_result = res_opt;
                        }
                    }
                }
            });
        }

        if is_ai_detect {
            self.maybe_trigger_onnx_inference(cx);
        }

        if let Some(diagnosis) = repair_diag {
            self.clear_repair_cache();
            let mut initial_candidates = Vec::new();
            if let Some(ref top) = diagnosis.top_dimension_candidate {
                let thumb = top.preview_thumb.as_ref().map(rgba_to_render_image);
                initial_candidates.push((top.clone(), thumb));
            }
            self.repair_cache = Some(RepairLabCache {
                tab_id,
                render_revision: rev,
                diagnosis,
                candidates: initial_candidates,
            });
        }

        if self.align_synced_key != Some((tab_id, rev)) {
            self.align_synced_key = Some((tab_id, rev));
            let (dw, dh) = self
                .repair_cache
                .as_ref()
                .and_then(|c| c.diagnosis.declared_dims)
                .unwrap_or((256, 256));
            self.align_width_input = dw.clamp(1, LIVE_ALIGN_MAX_DIM);
            self.align_height_input = dh.clamp(1, LIVE_ALIGN_MAX_DIM);
        }

        // Reverse sync: dragging direct canvas edge handles updates drawer sliders & readouts live.
        if let Some(live) = live_align {
            self.align_width_input = live.width.clamp(1, LIVE_ALIGN_MAX_DIM);
            self.align_height_input = live.height.clamp(1, LIVE_ALIGN_MAX_DIM);
        }

        self.drain_repair_stale_images(window);
    }

    // -----------------------------------------------------------------------
    // Actions: Trailing Data, Bit-Plane, Deep Search & Custom Bit-Mask
    // -----------------------------------------------------------------------

    fn strip_trailing_data(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if tab.doc.trailing_data.is_empty() {
                return;
            }
            let mut new_doc = tab.doc.clone();
            let removed = new_doc.strip_trailing_data();
            let len = removed.len();
            tab.push_edit(
                tr(lang, "清除 IEND 尾部附加数据", "Strip IEND trailing data"),
                new_doc,
            );
            let msg = match lang {
                Lang::Zh => format!("已清除 {} 尾部附加数据", format_bytes(len)),
                Lang::En => format!("Stripped {} of trailing data", format_bytes(len)),
            };
            store.prefs.show_toast(ToastLevel::Success, msg);
            cx.notify();
        });
    }

    fn activate_bit_plane(
        &mut self,
        channel: u8,
        bit: u8,
        max_bit: u8,
        cx: &mut Context<Self>,
    ) {
        let clamped_bit = bit.min(max_bit.min(15));
        self.bit_plane_channel = channel;
        self.bit_plane_bit = clamped_bit;
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_stego_spotlight();
                tab.overlay_mode = CanvasOverlayMode::BitPlane {
                    channel,
                    bit: clamped_bit,
                };
                tab.mark_dirty_render();
                cx.notify();
            }
        });
    }

    fn toggle_overlay_mode(&mut self, target: CanvasOverlayMode, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.overlay_mode == target {
                    tab.overlay_mode = CanvasOverlayMode::Normal;
                } else {
                    tab.clear_stego_spotlight();
                    tab.overlay_mode = target;
                    if matches!(
                        tab.compare_mode,
                        CompareMode::DiffHeatmap | CompareMode::HoldOriginal
                    ) {
                        tab.compare_mode = CompareMode::SingleModified;
                    }
                    if target == CanvasOverlayMode::ApngOffsetPlot {
                        tab.reset_view();
                    }
                }
                tab.mark_dirty_render();
                cx.notify();
            }
        });
    }

    fn copy_text_with_toast(
        &self,
        text: String,
        label_zh: &'static str,
        label_en: &'static str,
        cx: &mut Context<Self>,
    ) {
        if text.is_empty() {
            return;
        }
        cx.write_to_clipboard(ClipboardItem::new_string(text));
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            s.prefs
                .show_toast(ToastLevel::Success, tr(lang, label_zh, label_en));
            cx.notify();
        });
    }

    fn export_bytes_dialog(
        &self,
        bytes: Vec<u8>,
        dialog_title: &'static str,
        suggested: String,
        label_zh: &'static str,
        label_en: &'static str,
        cx: &mut Context<Self>,
    ) {
        if bytes.is_empty() {
            return;
        }
        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let save_path = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        rfd::FileDialog::new()
                            .set_title(dialog_title)
                            .set_file_name(&suggested)
                            .save_file()
                    })
                    .join()
                    .ok()
                    .flatten()
                })
                .await;

            let Some(path) = save_path else {
                return;
            };
            let byte_len = bytes.len();
            let write_res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&path, &bytes) })
                .await;

            let _ = store.update(cx, |store, cx| {
                let lang = store.prefs.lang;
                match write_res {
                    Ok(()) => {
                        let msg = match lang {
                            Lang::Zh => format!("已导出{label_zh}（{}）", format_bytes(byte_len)),
                            Lang::En => {
                                format!("Exported {label_en} ({})", format_bytes(byte_len))
                            }
                        };
                        store.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(e) => {
                        store.prefs.show_toast(ToastLevel::Error, format!("{e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn open_carved_png(&self, suffix_zh: &str, suffix_en: &str, png_bytes: &[u8], cx: &mut Context<Self>) {
        let suffix_zh = suffix_zh.to_string();
        let suffix_en = suffix_en.to_string();
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let base_title = store
                .active_tab()
                .map(|t| t.title.clone())
                .unwrap_or_else(|| "carved.png".to_string());
            let title = match lang {
                Lang::Zh => format!("{base_title} [{suffix_zh}]"),
                Lang::En => format!("{base_title} [{suffix_en}]"),
            };
            match store.open_extracted_png(title, png_bytes) {
                Ok(_) => {
                    store.prefs.show_toast(
                        ToastLevel::Success,
                        tr(
                            lang,
                            "已在新标签打开雕刻提取的 PNG 图像",
                            "Opened carved PNG in a new tab",
                        ),
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Warning,
                        match lang {
                            Lang::Zh => format!("打开提取 PNG 失败：{err}"),
                            Lang::En => format!("Failed to open carved PNG: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn jump_to_chunk_in_hex(
        &mut self,
        chunk_indices: &[usize],
        file_offset: Option<usize>,
        cx: &mut Context<Self>,
    ) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let target = store
                .active_tab()
                .and_then(|tab| resolve_hex_jump_target(&tab.doc, chunk_indices, file_offset));
            let Some((chunk_idx, chunk_tag, rel_off)) = target else {
                return;
            };
            store.open_chunk_hex_at(chunk_idx, rel_off);
            let msg = match (lang, file_offset) {
                (Lang::Zh, Some(fo)) => format!(
                    "已打开 {chunk_tag} Hex 检视器 @0x{rel_off:X}（文件偏移 0x{fo:04X}）"
                ),
                (Lang::En, Some(fo)) => format!(
                    "Opened {chunk_tag} Hex viewer @0x{rel_off:X} (file offset 0x{fo:04X})"
                ),
                (Lang::Zh, None) => format!("已打开 {chunk_tag} Hex 检视器"),
                (Lang::En, None) => format!("Opened {chunk_tag} Hex viewer"),
            };
            store.prefs.show_toast(ToastLevel::Info, msg);
            cx.notify();
        });
    }

    /// Runs the unified native-depth Deep Search engine across all forensic axes, caches the
    /// report directly on the active `DocumentTab` (Bug #6 fix), and auto-spotlights Finding #1.
    fn run_deep_search_action(&mut self, cx: &mut Context<Self>) {
        let input = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                (
                    tab.id,
                    tab.doc.clone(),
                    tab.mod_decode.as_ref().map(|d| d.image.clone()),
                    tab.mod_decode.as_ref().and_then(|d| d.native_samples.clone()),
                )
            })
        };

        let Some((tab_id, doc, decoded, native)) = input else {
            return;
        };

        let doc_fp = deep_search_doc_fingerprint(&doc);
        let has_decoded = decoded.is_some();
        let report = forensics::run_deep_search_native(&doc, decoded.as_ref(), native.as_ref());
        let found_count = report.findings.len();
        let first_finding = report.findings.first().cloned();

        let mut post_rev = 0u64;
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                if tab.id == tab_id {
                    tab.deep_search_cache = Some(DeepSearchTabCache {
                        doc_fingerprint: doc_fp,
                        has_decoded_image: has_decoded,
                        report,
                        expanded_proof_ids: HashSet::new(),
                        stride_noise_expanded: false,
                    });
                    if let Some(ref first) = first_finding {
                        tab.set_stego_spotlight(ActiveStegoSpotlight::from_finding(first));
                    } else {
                        tab.clear_stego_spotlight();
                    }
                    post_rev = tab.render_revision;
                }
            }
            if first_finding.is_some() {
                let msg = match lang {
                    Lang::Zh => {
                        format!("深度搜索发现 {found_count} 处隐写线索，已在主画布定位第 1 处")
                    }
                    Lang::En => {
                        if found_count == 1 {
                            "Deep Search found 1 clue, spotlighting #1 on canvas".to_string()
                        } else {
                            format!(
                                "Deep Search found {found_count} clues, spotlighting #1 on canvas"
                            )
                        }
                    }
                };
                s.prefs.show_toast(ToastLevel::Success, msg);
            } else {
                s.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "深度搜索完成，未发现明显隐写线索",
                        "Deep Search complete, no obvious stego clues found",
                    ),
                );
            }
            cx.notify();
        });

        self.last_checked_ds_rev = Some((tab_id, post_rev));
        cx.notify();
    }

    fn toggle_finding_spotlight(&mut self, finding: &DeepSearchFinding, cx: &mut Context<Self>) {
        let finding_id = finding.id;
        let spotlight = ActiveStegoSpotlight::from_finding(finding);
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab
                    .stego_spotlight
                    .as_ref()
                    .is_some_and(|sp| sp.finding_id == finding_id)
                {
                    tab.clear_stego_spotlight();
                } else {
                    tab.set_stego_spotlight(spotlight);
                }
                cx.notify();
            }
        });
        cx.notify();
    }

    fn toggle_proof_expanded(&mut self, finding_id: u64, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(cache) = store
                .active_tab_mut()
                .and_then(|tab| tab.deep_search_cache.as_mut())
            {
                if !cache.expanded_proof_ids.remove(&finding_id) {
                    cache.expanded_proof_ids.insert(finding_id);
                }
                cx.notify();
            }
        });
    }

    fn toggle_stride_noise_expanded(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(cache) = store
                .active_tab_mut()
                .and_then(|tab| tab.deep_search_cache.as_mut())
            {
                cache.stride_noise_expanded = !cache.stride_noise_expanded;
                cx.notify();
            }
        });
    }

    fn load_location_into_custom_lsb(
        &mut self,
        loc: &PixelStegoLocation,
        cx: &mut Context<Self>,
    ) {
        let cfg = loc.to_custom_lsb_config();
        self.custom_lsb_open = true;
        self.custom_lsb_high_byte =
            cfg.channel_masks == [0, 0, 0, 0] && cfg.channel_masks_high != [0, 0, 0, 0];

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                tab.custom_lsb_config = cfg.clone();
                tab.custom_lsb_result = tab.mod_decode.as_ref().map(|dec| {
                    forensics::extract_custom_lsb_native(
                        &dec.image,
                        dec.native_samples.as_ref(),
                        &tab.custom_lsb_config,
                    )
                });
            }
            s.prefs.show_toast(
                ToastLevel::Success,
                tr(
                    lang,
                    "已载入下方「自定义位掩码提取」，可自由增减位掩码试玩",
                    "Loaded parameters into Custom Bit-Mask Playground below",
                ),
            );
            cx.notify();
        });
        cx.notify();
    }

    fn jump_to_apng_frame(&mut self, frame_index: usize, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.apng_playing = false;
                tab.apng_frame_index = frame_index;
                cx.notify();
            }
        });
    }

    fn toggle_custom_lsb_bit(&mut self, channel: usize, bit: u8, cx: &mut Context<Self>) {
        if channel >= 4 || bit >= 16 {
            return;
        }
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let next_on = !tab.custom_lsb_config.has_bit(channel, bit);
                tab.custom_lsb_config.set_bit(channel, bit, next_on);
                // Ensure the toggled channel is visited by `channel_order[..channel_count]`.
                if next_on {
                    let count = tab.custom_lsb_config.channel_count.min(4);
                    if !tab.custom_lsb_config.channel_order[..count].contains(&channel) {
                        tab.custom_lsb_config.channel_order = [0, 1, 2, 3];
                        tab.custom_lsb_config.channel_count = 4;
                    }
                }
                tab.custom_lsb_result = None;
                cx.notify();
            }
        });
    }

    fn set_custom_lsb_order(&mut self, order: ZstegScanOrder, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.custom_lsb_config.scan_order != order {
                    tab.custom_lsb_config.scan_order = order;
                    tab.custom_lsb_result = None;
                    cx.notify();
                }
            }
        });
    }

    fn set_custom_lsb_msb(&mut self, msb_first: bool, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.custom_lsb_config.msb_first != msb_first {
                    tab.custom_lsb_config.msb_first = msb_first;
                    tab.custom_lsb_result = None;
                    cx.notify();
                }
            }
        });
    }

    fn toggle_custom_lsb_invert(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.custom_lsb_config.invert = !tab.custom_lsb_config.invert;
                tab.custom_lsb_result = None;
                cx.notify();
            }
        });
    }

    fn reset_custom_lsb_config(&mut self, cx: &mut Context<Self>) {
        self.custom_lsb_high_byte = false;
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.custom_lsb_config = default_custom_lsb_config();
                tab.custom_lsb_result = None;
                cx.notify();
            }
        });
    }

    // -----------------------------------------------------------------------
    // Repair Engines A–I Actions
    // -----------------------------------------------------------------------

    fn run_auto_repair(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let old_dims = tab.doc.parse_ihdr().map(|h| (h.width, h.height));
            match repair::auto_repair_png(effective_raw_source_bytes(tab), &tab.doc) {
                Ok(res) => {
                    let changed = res.repaired_doc != tab.doc;
                    let new_dims = res.repaired_doc.parse_ihdr().map(|h| (h.width, h.height));
                    let dims_changed = old_dims != new_dims;
                    let action_count = res.actions.len();
                    let remaining = res.remaining_errors;

                    if changed {
                        tab.clear_hover_preview();
                        tab.push_edit(
                            tr(lang, "一键全自动智能修复", "Auto-Repair Pipeline"),
                            res.repaired_doc,
                        );
                        tab.reset_view();
                        if dims_changed {
                            tab.compare_mode = CompareMode::SingleModified;
                            tab.hold_original = false;
                        }
                        tab.last_repair_actions = res.actions;
                        let msg = match lang {
                            Lang::Zh => {
                                if remaining == 0 {
                                    format!("全自动修复完成：已执行 {action_count} 项修复，剩余错误 0")
                                } else {
                                    format!(
                                        "已执行 {action_count} 项修复，仍余 {remaining} 项异常"
                                    )
                                }
                            }
                            Lang::En => {
                                if remaining == 0 {
                                    format!(
                                        "Auto-repair complete: {action_count} action(s) applied, 0 errors left"
                                    )
                                } else {
                                    format!(
                                        "Applied {action_count} repair(s), {remaining} error(s) remaining"
                                    )
                                }
                            }
                        };
                        let level = if remaining == 0 {
                            ToastLevel::Success
                        } else {
                            ToastLevel::Warning
                        };
                        store.prefs.show_toast(level, msg);
                    } else {
                        if !res.actions.is_empty() {
                            tab.last_repair_actions = res.actions;
                        }
                        store.prefs.show_toast(
                            ToastLevel::Info,
                            tr(
                                lang,
                                "当前 PNG 结构健康，无需自动修复",
                                "PNG is already clean, no automatic repairs required",
                            ),
                        );
                    }
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("自动修复失败：{err}"),
                            Lang::En => format!("Auto-repair failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn run_engine_a_crc(&mut self, cx: &mut Context<Self>) {
        let snap = {
            let store = self.store.read(cx);
            store
                .active_tab()
                .map(|tab| (tab.id, tab.render_revision, tab.doc.clone(), store.prefs.lang))
        };
        let Some((tab_id, rev, doc, lang)) = snap else {
            return;
        };

        let ihdr_crc_opt = doc
            .chunks
            .iter()
            .find(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IHDR"))
            .map(|c| (c.crc, c.crc_valid));

        if let Some(mut cand) = repair::recover_dimensions_by_crc(&doc) {
            if cand.preview_thumb.is_none() {
                if let Ok(stream) = repair::decompress_idat_for_repair(&doc) {
                    if let Ok(thumb) = repair::render_dimension_alignment_preview(
                        &stream,
                        &doc,
                        cand.width,
                        cand.height,
                        160,
                    ) {
                        cand.preview_thumb = Some(thumb);
                    }
                }
            }

            let thumb_handle = cand.preview_thumb.as_ref().map(rgba_to_render_image);
            let w = cand.width.clamp(1, LIVE_ALIGN_MAX_DIM);
            let h = cand.height.clamp(1, LIVE_ALIGN_MAX_DIM);
            let conf = cand.confidence;
            self.align_width_input = w;
            self.align_height_input = h;
            let cached_actual = self
                .repair_cache
                .as_ref()
                .filter(|c| c.tab_id == tab_id && c.render_revision == rev)
                .and_then(|c| c.diagnosis.actual_idat_bytes);

            let mut stale = Vec::new();
            if let Some(cache) = self.repair_cache.as_mut() {
                if cache.tab_id == tab_id && cache.render_revision == rev {
                    let mut retained = Vec::with_capacity(cache.candidates.len() + 1);
                    retained.push((cand, thumb_handle));
                    for (existing, img_opt) in cache.candidates.drain(..) {
                        let same = existing.width == w
                            && existing.height == h
                            && existing.color_type == retained[0].0.color_type
                            && existing.bit_depth == retained[0].0.bit_depth;
                        if same {
                            if let Some(old_img) = img_opt {
                                stale.push(old_img);
                            }
                        } else {
                            retained.push((existing, img_opt));
                        }
                    }
                    cache.candidates = retained;
                }
            }
            self.repair_stale_images.extend(stale);

            self.store.update(cx, |store, cx| {
                if let Some(tab) = store.active_tab_mut() {
                    if tab.live_align.is_some() {
                        tab.set_live_align(w, h, cached_actual);
                    }
                }
                store.prefs.show_toast(
                    ToastLevel::Success,
                    match lang {
                        Lang::Zh => {
                            format!("CRC 爆破命中真实尺寸：{w}×{h}（置信度 {conf:.0}%）")
                        }
                        Lang::En => {
                            format!("CRC invert recovered dimensions: {w}×{h} ({conf:.0}%)")
                        }
                    },
                );
                cx.notify();
            });
            cx.notify();
        } else {
            let msg = match ihdr_crc_opt {
                Some((0, _)) => tr(
                    lang,
                    "IHDR CRC 已清零 (0x00000000)，请使用「IDAT 反推」引擎",
                    "IHDR CRC is zeroed (0x00000000); run IDAT Solve instead",
                ),
                Some((_, true)) => tr(
                    lang,
                    "当前 IHDR CRC-32 已有效，若画面错位请尝试 IDAT 反推或手动对齐",
                    "IHDR CRC-32 is already valid; try IDAT Solve or manual align if skewed",
                ),
                _ => tr(
                    lang,
                    "未在 1..16384 范围内找到匹配当前 IHDR CRC 的尺寸，请尝试 IDAT 反推",
                    "No W×H in 1..16384 matched the stored IHDR CRC; try IDAT Solve",
                ),
            };
            self.store.update(cx, |store, cx| {
                store.prefs.show_toast(ToastLevel::Info, msg);
                cx.notify();
            });
        }
    }

    fn run_engine_b_idat(&mut self, cx: &mut Context<Self>) {
        let try_cross = self.try_cross_color;
        let snap = {
            let store = self.store.read(cx);
            store
                .active_tab()
                .map(|tab| (tab.id, tab.render_revision, tab.doc.clone(), store.prefs.lang))
        };
        let Some((tab_id, rev, doc, lang)) = snap else {
            return;
        };

        let solved = repair::solve_dimensions_from_idat(&doc, try_cross, true);
        let count = solved.len();
        let top_dims = solved.first().map(|c| (c.width, c.height, c.confidence));

        if let Some((w, h, _)) = top_dims {
            self.align_width_input = w.clamp(1, LIVE_ALIGN_MAX_DIM);
            self.align_height_input = h.clamp(1, LIVE_ALIGN_MAX_DIM);
        }
        let cached_actual = self
            .repair_cache
            .as_ref()
            .filter(|c| c.tab_id == tab_id && c.render_revision == rev)
            .and_then(|c| c.diagnosis.actual_idat_bytes);

        let mut stale = Vec::new();
        if let Some(cache) = self.repair_cache.as_mut() {
            if cache.tab_id == tab_id && cache.render_revision == rev {
                let mut preserved_crc: Vec<(DimensionCandidate, Option<Arc<RenderImage>>)> =
                    Vec::new();
                for (existing, img_opt) in cache.candidates.drain(..) {
                    if existing.source == CandidateSource::CrcBruteForce
                        && !solved.iter().any(|c| {
                            c.width == existing.width
                                && c.height == existing.height
                                && c.color_type == existing.color_type
                                && c.bit_depth == existing.bit_depth
                        })
                    {
                        preserved_crc.push((existing, img_opt));
                    } else if let Some(old_img) = img_opt {
                        stale.push(old_img);
                    }
                }
                let mut merged = preserved_crc;
                for cand in solved {
                    let thumb = cand.preview_thumb.as_ref().map(rgba_to_render_image);
                    merged.push((cand, thumb));
                }
                cache.candidates = merged;
            }
        }
        self.repair_stale_images.extend(stale);

        self.store.update(cx, |store, cx| {
            if let Some((w, h, conf)) = top_dims {
                if let Some(tab) = store.active_tab_mut() {
                    if tab.live_align.is_some() {
                        tab.set_live_align(w, h, cached_actual);
                    }
                }
                store.prefs.show_toast(
                    ToastLevel::Success,
                    match lang {
                        Lang::Zh => {
                            format!("IDAT 反推得出 {count} 组候选，首选 {w}×{h}（{conf:.0}%）")
                        }
                        Lang::En => {
                            format!("IDAT solver found {count} candidate(s); top {w}×{h} ({conf:.0}%)")
                        }
                    },
                );
            } else {
                store.prefs.show_toast(
                    ToastLevel::Warning,
                    tr(
                        lang,
                        "未能从 IDAT 分解出合法尺寸，流可能已截断、乱序或经 CgBI 压缩",
                        "No exact IDAT dimension factors found; stream may be truncated, scrambled, or CgBI",
                    ),
                );
            }
            cx.notify();
        });
        cx.notify();
    }

    fn apply_candidate(&mut self, cand: DimensionCandidate, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let old_dims = tab.doc.parse_ihdr().map(|h| (h.width, h.height));
            match repair::apply_dimension_candidate(&tab.doc, &cand) {
                Ok(new_doc) => {
                    tab.clear_hover_preview();
                    let label = match lang {
                        Lang::Zh => format!("应用修复尺寸 {}×{}", cand.width, cand.height),
                        Lang::En => format!("Apply repaired dims {}×{}", cand.width, cand.height),
                    };
                    let dims_changed = old_dims != Some((cand.width, cand.height));
                    tab.push_edit(label, new_doc);
                    tab.reset_view();
                    if dims_changed {
                        tab.compare_mode = CompareMode::SingleModified;
                        tab.hold_original = false;
                    }
                    let (ow, oh) = old_dims.unwrap_or((0, 0));
                    tab.last_repair_actions = vec![RepairActionLog {
                        title_zh: format!("写入候选尺寸 {}×{}", cand.width, cand.height),
                        title_en: format!("Applied candidate {}×{}", cand.width, cand.height),
                        detail_zh: format!(
                            "通过{}将 IHDR 由 {ow}×{oh} 更新为 {}×{}（{} {}bit），并已重算 CRC-32。",
                            cand.source.label_zh(),
                            cand.width,
                            cand.height,
                            color_type_label(cand.color_type, Lang::Zh),
                            cand.bit_depth,
                        ),
                        detail_en: format!(
                            "Updated IHDR from {ow}×{oh} to {}×{} ({} {}b) via {} and recalculated CRC-32.",
                            cand.width,
                            cand.height,
                            color_type_label(cand.color_type, Lang::En),
                            cand.bit_depth,
                            cand.source.label_en(),
                        ),
                    }];
                    store.prefs.show_toast(
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => {
                                format!("已应用尺寸 {}×{} 并重算 IHDR CRC", cand.width, cand.height)
                            }
                            Lang::En => {
                                format!("Applied {}×{} and refreshed IHDR CRC", cand.width, cand.height)
                            }
                        },
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("应用尺寸失败：{err}"),
                            Lang::En => format!("Failed to apply dimensions: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn apply_manual_dimensions(&mut self, cx: &mut Context<Self>) {
        let w = self.align_width_input.clamp(1, LIVE_ALIGN_MAX_DIM);
        let h = self.align_height_input.clamp(1, LIVE_ALIGN_MAX_DIM);

        self.store.update(cx, |store, cx| {
            let old_dims = store.active_tab().and_then(|tab| {
                tab.doc
                    .parse_ihdr()
                    .or_else(|| {
                        tab.doc
                            .chunks
                            .iter()
                            .find(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IHDR"))
                            .and_then(|c| IhdrInfo::from_bytes(&c.data).ok())
                    })
                    .map(|ih| (ih.width, ih.height))
            });

            if store.commit_manual_dimensions(w, h) {
                if let Some(tab) = store.active_tab_mut() {
                    let (ow, oh) = old_dims.unwrap_or((0, 0));
                    tab.last_repair_actions = vec![RepairActionLog {
                        title_zh: format!("写入手动尺寸 {w}×{h}"),
                        title_en: format!("Wrote manual dims {w}×{h}"),
                        detail_zh: format!(
                            "通过{}将 IHDR 由 {ow}×{oh} 更新为 {w}×{h}，并已重算 CRC-32。",
                            CandidateSource::ManualOverride.label_zh(),
                        ),
                        detail_en: format!(
                            "Updated IHDR from {ow}×{oh} to {w}×{h} via {} and recalculated CRC-32.",
                            CandidateSource::ManualOverride.label_en(),
                        ),
                    }];
                }
            }
            cx.notify();
        });
    }

    fn run_engine_d_salvage(&mut self, mode: SalvageMode, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let old_dims = tab.doc.parse_ihdr().map(|h| (h.width, h.height));
            match repair::salvage_truncated_png(&tab.doc, mode) {
                Ok((repaired, report)) => {
                    let new_dims = repaired.parse_ihdr().map(|h| (h.width, h.height));
                    let dims_changed = old_dims != new_dims;
                    let mode_label = match mode {
                        SalvageMode::PadTransparent => {
                            tr(lang, "截断透明补全抢救", "Salvage Truncated (Pad)")
                        }
                        SalvageMode::CropToRecoveredRows => {
                            tr(lang, "截断裁剪有效行抢救", "Salvage Truncated (Crop)")
                        }
                    };
                    tab.clear_hover_preview();
                    tab.push_edit(mode_label, repaired);
                    tab.reset_view();
                    if dims_changed {
                        tab.compare_mode = CompareMode::SingleModified;
                        tab.hold_original = false;
                    }

                    let rec = report.recovered_rows;
                    let dec = report.declared_rows;
                    let bytes_str = format_bytes(report.bytes_recovered);
                    tab.last_repair_actions = vec![RepairActionLog {
                        title_zh: format!("截断抢救（恢复 {rec}/{dec} 行）"),
                        title_en: format!("Truncated Salvage ({rec}/{dec} rows)"),
                        detail_zh: match mode {
                            SalvageMode::PadTransparent => format!(
                                "已恢复 {rec}/{dec} 行（{bytes_str}），缺失行已透明补全并重编码 IDAT 与 IEND。"
                            ),
                            SalvageMode::CropToRecoveredRows => format!(
                                "已恢复 {rec}/{dec} 行（{bytes_str}），已将 IHDR 高度裁剪至 {rec} px。"
                            ),
                        },
                        detail_en: match mode {
                            SalvageMode::PadTransparent => format!(
                                "Recovered {rec}/{dec} scanlines ({bytes_str}), padded missing rows transparently, and re-encoded IDAT/IEND."
                            ),
                            SalvageMode::CropToRecoveredRows => format!(
                                "Recovered {rec}/{dec} scanlines ({bytes_str}) and cropped IHDR height to {rec} px."
                            ),
                        },
                    }];

                    store.prefs.show_toast(
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => format!("抢救完成：已恢复 {rec}/{dec} 行（{bytes_str}）"),
                            Lang::En => format!("Salvaged {rec}/{dec} rows ({bytes_str})"),
                        },
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("截断抢救失败：{err}"),
                            Lang::En => format!("Truncated IDAT salvage failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn run_engine_e_raw_resync(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let Some(raw) = tab.raw_source_bytes.clone() else {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "当前标签页无原始文件字节缓冲（仅本地打开或拖入文件支持原始流重同步）",
                        "No raw source byte buffer on this tab (available for files loaded from disk)",
                    ),
                );
                cx.notify();
                return;
            };

            match repair::repair_raw_file_bytes(&raw) {
                Ok((repaired, actions)) => {
                    let changed = repaired != tab.doc;
                    let count = actions.len();
                    if changed {
                        tab.clear_hover_preview();
                        tab.push_edit(
                            tr(lang, "原始字节流重同步", "Raw Byte Resync"),
                            repaired,
                        );
                        tab.reset_view();
                        tab.last_repair_actions = actions;
                        store.prefs.show_toast(
                            ToastLevel::Success,
                            match lang {
                                Lang::Zh => format!("原始字节重同步完成，已执行 {count} 项修复"),
                                Lang::En => format!("Raw resync complete: {count} fix(es) applied"),
                            },
                        );
                    } else {
                        store.prefs.show_toast(
                            ToastLevel::Info,
                            tr(
                                lang,
                                "原始字节流未发现前导垃圾、换行损坏或块长度失步",
                                "No leading junk, line-ending corruption, or chunk-length derailment found",
                            ),
                        );
                    }
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("原始字节重同步失败：{err}"),
                            Lang::En => format!("Raw resync failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn run_engine_f_cgbi(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if tab.doc.first_chunk(ChunkType::CGBI).is_none() {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "当前文件不含 Apple iOS CgBI 私有块",
                        "Document does not contain an Apple iOS CgBI chunk",
                    ),
                );
                cx.notify();
                return;
            }
            match repair::uncrush_cgbi_png(&tab.doc) {
                Ok(repaired) => {
                    tab.clear_hover_preview();
                    tab.push_edit(
                        tr(lang, "Apple CgBI 还原为标准 PNG", "Uncrush Apple CgBI PNG"),
                        repaired,
                    );
                    tab.reset_view();
                    tab.last_repair_actions = vec![RepairActionLog {
                        title_zh: "还原 Apple iOS CgBI 封装".to_string(),
                        title_en: "Uncrushed Apple iOS CgBI PNG".to_string(),
                        detail_zh: "已剥离 CgBI/iDOT 块，解码裸 Deflate、交换 BGRA 至 RGBA 并还原非预乘 Alpha。".to_string(),
                        detail_en: "Stripped CgBI/iDOT, inflated raw Deflate, swapped BGRA to RGBA, and un-premultiplied alpha.".to_string(),
                    }];
                    store.prefs.show_toast(
                        ToastLevel::Success,
                        tr(
                            lang,
                            "已将 Apple CgBI 图像无损还原为标准 PNG",
                            "Converted Apple CgBI image into standard PNG",
                        ),
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("CgBI 还原失败：{err}"),
                            Lang::En => format!("CgBI uncrush failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    fn run_engine_g_normalize(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let (repaired, actions) = repair::fix_structure_and_crcs(&tab.doc);
            if repaired != tab.doc || !actions.is_empty() {
                let count = actions.len();
                tab.clear_hover_preview();
                tab.push_edit(
                    tr(lang, "修复结构、块序与 CRC", "Fix Structure, Order & CRCs"),
                    repaired,
                );
                tab.last_repair_actions = actions;
                store.prefs.show_toast(
                    ToastLevel::Success,
                    match lang {
                        Lang::Zh => format!("结构规范化完成，已修复 {count} 类问题"),
                        Lang::En => format!("Normalized structure & CRCs ({count} action(s))"),
                    },
                );
            } else {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "签名、块名大小写、块序、IEND 与全部 CRC-32 均已合规",
                        "Signature, chunk names, ordering, IEND, and all CRCs are already valid",
                    ),
                );
            }
            cx.notify();
        });
    }

    fn run_engine_h_extract(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some((base_title, extracted)) = store
                .active_tab()
                .map(|tab| (tab.title.clone(), repair::extract_embedded_pngs(&tab.doc)))
            else {
                return;
            };

            if extracted.is_empty() {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "IEND 尾部未检测到隐藏内嵌 PNG",
                        "No embedded PNG images found after IEND",
                    ),
                );
                cx.notify();
                return;
            }

            let mut opened = 0usize;
            for (idx, png_bytes) in extracted.iter().enumerate() {
                let title = match lang {
                    Lang::Zh => format!("{base_title} [隐藏 #{}]", idx + 1),
                    Lang::En => format!("{base_title} [hidden #{}]", idx + 1),
                };
                if store.open_extracted_png(title, png_bytes).is_ok() {
                    opened += 1;
                }
            }

            if opened > 0 {
                store.prefs.show_toast(
                    ToastLevel::Success,
                    match lang {
                        Lang::Zh => format!("已提取 {opened} 张隐藏 PNG 并打开至新标签"),
                        Lang::En => format!("Extracted {opened} hidden PNG(s) into new tab(s)"),
                    },
                );
            } else {
                store.prefs.show_toast(
                    ToastLevel::Warning,
                    tr(
                        lang,
                        "检测到内嵌 PNG 片段，但解析打开失败",
                        "Found embedded PNG slice(s), but failed to open",
                    ),
                );
            }
            cx.notify();
        });
    }

    fn run_engine_i_unscramble(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let idat_count = tab
                .doc
                .chunks
                .iter()
                .filter(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IDAT"))
                .count();

            match repair::unscramble_idat_chunks(&tab.doc) {
                Ok(Some((reordered_doc, perm))) => {
                    let order_str = perm
                        .iter()
                        .map(|i| format!("#{i}"))
                        .collect::<Vec<_>>()
                        .join(" → ");
                    tab.clear_hover_preview();
                    tab.push_edit(
                        tr(lang, "乱序 IDAT 块还原", "Unscramble IDAT Chunks"),
                        reordered_doc,
                    );
                    tab.reset_view();
                    tab.last_repair_actions = vec![RepairActionLog {
                        title_zh: format!("还原乱序 IDAT 排列（{} 块）", perm.len()),
                        title_en: format!("Unscrambled {} IDAT chunks", perm.len()),
                        detail_zh: format!(
                            "通过流式 zlib 回溯搜索恢复合法像素流顺序：{order_str}。"
                        ),
                        detail_en: format!(
                            "Restored valid zlib scanline stream order via backtracking: {order_str}."
                        ),
                    }];
                    store.prefs.show_toast(
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => format!("乱序 IDAT 已还原：{order_str}"),
                            Lang::En => format!("Unscrambled IDAT order: {order_str}"),
                        },
                    );
                }
                Ok(None) => {
                    let msg = if idat_count < 2 {
                        tr(
                            lang,
                            "当前仅有 0 或 1 个 IDAT 块，不存在多块乱序",
                            "Document has fewer than 2 IDAT chunks to unscramble",
                        )
                    } else if idat_count > 8 {
                        tr(
                            lang,
                            "当前 IDAT 数量超过 8 个，超出安全排列搜索范围",
                            "IDAT count exceeds 8 chunks (safe permutation search cap)",
                        )
                    } else {
                        tr(
                            lang,
                            "当前 IDAT 顺序已可正常解压或未匹配到有效重排组合",
                            "IDAT order is already valid or no valid permutation matched",
                        )
                    };
                    store.prefs.show_toast(ToastLevel::Info, msg);
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("乱序 IDAT 还原失败：{err}"),
                            Lang::En => format!("IDAT unscramble failed: {err}"),
                        },
                    );
                }
            }
            cx.notify();
        });
    }

    // =======================================================================
    // PANEL 1: ToolRailTab::Repair (4 Hairline Sections, 9 Engines A–I)
    // =======================================================================

    fn render_repair_panel(
        &self,
        snap: &RenderTabSnapshot,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let Some(cache) = self.repair_cache.as_ref().filter(|c| c.tab_id == snap.tab_id) else {
            return drawer_section_last()
                .items_center()
                .py(px(28.0))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child(tr(lang, "正在分析 PNG 字节流...", "Analyzing PNG byte stream...")),
                );
        };

        let sec1 = self.render_repair_section_diagnosis(
            &snap.doc,
            &cache.diagnosis,
            &snap.last_repair_actions,
            lang,
            theme,
            cx,
        );
        let sec2 = self.render_repair_section_dimensions(&cache.candidates, lang, theme, cx);
        let sec3 = self.render_repair_section_align(
            &snap.doc,
            cache,
            snap.live_align,
            lang,
            theme,
            cx,
        );
        let sec4 = self.render_repair_section_toolbox(
            &cache.diagnosis,
            snap.has_raw_bytes,
            lang,
            theme,
            cx,
        );

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec1)
            .child(sec2)
            .child(sec3)
            .child(sec4)
    }

    /// Repair Section 1: 2×2 Telemetry + Wrapped RepairIssue List + Auto-Repair CTA + Action Log
    fn render_repair_section_diagnosis(
        &self,
        doc: &PngDocument,
        diag: &RepairDiagnosis,
        last_repair_actions: &[RepairActionLog],
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let error_count = diag
            .issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Error)
            .count();
        let warn_count = diag
            .issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Warning)
            .count();

        let dims_text = diag
            .declared_dims
            .map(|(w, h)| format!("{w}×{h}"))
            .unwrap_or_else(|| "—".to_string());
        let dims_tampered = diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::TamperedDimensions);

        let expected_text = diag
            .expected_idat_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "—".to_string());
        let actual_text = diag
            .actual_idat_bytes
            .map(format_bytes)
            .unwrap_or_else(|| "—".to_string());
        let idat_mismatch = match (diag.expected_idat_bytes, diag.actual_idat_bytes) {
            (Some(exp), Some(act)) => exp != act,
            _ => false,
        };

        let header_meta: SharedString = if diag.is_damaged {
            match lang {
                Lang::Zh => format!("{error_count} 项损坏").into(),
                Lang::En => format!("{error_count} error(s)").into(),
            }
        } else if warn_count > 0 {
            match lang {
                Lang::Zh => format!("{warn_count} 项提示").into(),
                Lang::En => format!("{warn_count} notice").into(),
            }
        } else {
            tr(lang, "字节流健康", "Healthy").into()
        };

        let mut section = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "智能诊断与一键修复", "Diagnostics & Auto-Repair"),
                Some(header_meta),
                theme,
            ))
            // Compact 2×2 telemetry grid
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(telemetry_tile(
                                tr(lang, "声明尺寸", "Declared"),
                                dims_text,
                                if dims_tampered {
                                    theme.warning
                                } else {
                                    theme.text_primary
                                },
                                dims_tampered.then(|| theme.warning.opacity(0.42)),
                                theme,
                            ))
                            .child(telemetry_tile(
                                tr(lang, "异常 CRC", "Bad CRCs"),
                                format!("{}", diag.bad_crc_count),
                                if diag.bad_crc_count > 0 {
                                    theme.danger
                                } else {
                                    theme.text_muted
                                },
                                (diag.bad_crc_count > 0).then(|| theme.danger.opacity(0.38)),
                                theme,
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(telemetry_tile(
                                tr(lang, "预期 IDAT", "Expected IDAT"),
                                expected_text,
                                theme.text_primary,
                                None,
                                theme,
                            ))
                            .child(telemetry_tile(
                                tr(lang, "实际解压", "Actual IDAT"),
                                actual_text,
                                if idat_mismatch || diag.idat_truncated {
                                    theme.danger
                                } else if diag.actual_idat_bytes.is_some() {
                                    theme.success
                                } else {
                                    theme.text_muted
                                },
                                (idat_mismatch || diag.idat_truncated)
                                    .then(|| theme.danger.opacity(0.42)),
                                theme,
                            )),
                    ),
            )
            // Exact byte mismatch readout when expected != actual
            .when(idat_mismatch, |el| {
                let exp = diag.expected_idat_bytes.unwrap_or(0);
                let act = diag.actual_idat_bytes.unwrap_or(0);
                let delta = (act as i64) - (exp as i64);
                let sign = if delta >= 0 { "+" } else { "-" };
                let abs_delta = delta.unsigned_abs() as usize;
                el.child(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_between()
                        .gap_x(px(6.0))
                        .gap_y(px(2.0))
                        .w_full()
                        .min_w_0()
                        .px(px(8.0))
                        .py(px(5.0))
                        .rounded(px(7.0))
                        .bg(theme.warning_soft)
                        .border_1()
                        .border_color(theme.warning.opacity(0.32))
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(14.0))
                        .text_color(theme.warning)
                        .child(
                            div()
                                .whitespace_nowrap()
                                .child(format!("{exp} → {act} B")),
                        )
                        .child(
                            div()
                                .font_weight(FontWeight::SEMIBOLD)
                                .whitespace_nowrap()
                                .child(format!("Δ{sign}{}", format_bytes(abs_delta))),
                        ),
                )
            });

        // Distinct warm-amber CRC Side-Channel Preservation Guard callout
        let has_crc_side_channel = diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ChunkSideChannelStego);
        if has_crc_side_channel {
            let callout_hover_bg = theme.warning.opacity(if theme.is_dark { 0.24 } else { 0.14 });
            section = section.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .p(px(9.0))
                    .rounded(px(8.0))
                    .bg(theme.warning_soft)
                    .border_1()
                    .border_color(theme.warning.opacity(0.45))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(icon(IconName::AlertTriangle, 13.0, theme.warning))
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .font(ui_font_semibold())
                                    .text_xs()
                                    .text_color(theme.warning)
                                    .truncate()
                                    .child(tr(
                                        lang,
                                        "已启用校验码保护",
                                        "CRC Protection Enabled",
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .min_w_0()
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.text_secondary)
                            .child(tr(
                                lang,
                                "检测到 IDAT 校验码含侧信道隐藏数据，自动修复将保留原始 CRC 以免破坏信息",
                                "Side-channel data detected in IDAT CRCs; Auto-Repair will preserve them",
                            )),
                    )
                    .child(
                        div().flex().justify_end().w_full().child(
                            div()
                                .id("exp-repair-goto-forensics-crc")
                                .flex()
                                .items_center()
                                .justify_center()
                                .h(px(24.0))
                                .px(px(8.0))
                                .rounded(px(6.0))
                                .bg(theme.card_bg.opacity(if theme.is_dark { 0.35 } else { 0.72 }))
                                .border_1()
                                .border_color(theme.warning.opacity(0.42))
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(theme.warning)
                                .whitespace_nowrap()
                                .cursor_pointer()
                                .hover(move |s| s.bg(callout_hover_bg))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        s.open_rail_tab(ToolRailTab::Forensics);
                                        cx.notify();
                                    });
                                }))
                                .child(tr(lang, "前往取证提取 →", "Extract in Forensics →")),
                        ),
                    ),
            );
        }

        // Clean wrapped RepairIssue list (zero nested cards, pure hairlines)
        if diag.issues.is_empty() {
            section = section.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(7.0))
                    .w_full()
                    .min_w_0()
                    .px(px(10.0))
                    .py(px(7.0))
                    .rounded(px(8.0))
                    .bg(theme.success_soft)
                    .child(icon(IconName::Check, 13.0, theme.success))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .line_height(px(16.0))
                            .text_color(theme.success)
                            .child(tr(
                                lang,
                                "结构与字节流健康，未检出损坏",
                                "Structure and byte stream healthy",
                            )),
                    ),
            );
        } else {
            let total_issues = diag.issues.len();
            let mut issue_col = div().flex().flex_col().w_full().min_w_0();
            for (idx, issue) in diag.issues.iter().enumerate() {
                let (sev_bg, sev_fg, sev_icon) = match issue.severity {
                    ValidationSeverity::Error => (
                        theme.danger_soft,
                        theme.danger,
                        IconName::AlertTriangle,
                    ),
                    ValidationSeverity::Warning => (
                        theme.warning_soft,
                        theme.warning,
                        IconName::AlertTriangle,
                    ),
                    ValidationSeverity::Info => (theme.info_soft, theme.info, IconName::Info),
                };
                let is_last = idx + 1 == total_issues;
                let hex_chunk_idx = resolve_repair_issue_chunk_index(doc, issue.kind);

                issue_col = issue_col.child(
                    div()
                        .id(("v2-repair-issue", idx as u64))
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .w_full()
                        .min_w_0()
                        .py(px(7.0))
                        .when(!is_last, |el| {
                            el.border_b_1().border_color(theme.border_subtle)
                        })
                        .child(
                            div()
                                .flex()
                                .items_start()
                                .gap(px(6.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .pt(px(1.5))
                                        .flex_shrink_0()
                                        .child(icon(sev_icon, 13.0, sev_fg)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .font(ui_font_semibold())
                                        .text_xs()
                                        .line_height(px(16.0))
                                        .text_color(theme.text_primary)
                                        .child(
                                            tr(lang, &issue.title_zh, &issue.title_en).to_string(),
                                        ),
                                )
                                .when_some(hex_chunk_idx, |el, cidx| {
                                    el.child(
                                        compact_button(
                                            ("v2-repair-issue-hex", idx as u64),
                                            tr(lang, "跳至 Hex", "Hex"),
                                            ButtonVariant::Ghost,
                                            false,
                                            theme,
                                        )
                                        .h(px(19.0))
                                        .px(px(5.0))
                                        .text_size(px(10.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.store.update(cx, |s, cx| {
                                                s.open_chunk_hex_at(cidx, 0);
                                                cx.notify();
                                            });
                                        })),
                                    )
                                })
                                .when(issue.auto_fixable, |el| {
                                    el.child(
                                        pill_badge(tr(lang, "自动", "Auto"), sev_bg, sev_fg)
                                            .px(px(6.0))
                                            .py(px(1.0)),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .w_full()
                                .min_w_0()
                                .pl(px(19.0))
                                .text_size(px(11.5))
                                .line_height(px(16.0))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, &issue.detail_zh, &issue.detail_en).to_string()),
                        ),
                );
            }
            section = section.child(issue_col);
        }

        // Prominent full-width sky-blue Auto-Repair CTA
        section = section.child(
            rounded_button_with_icon(
                "exp-repair-auto-pipeline",
                IconName::Sparkles,
                tr(lang, "一键全自动智能修复", "Auto-Repair Pipeline"),
                ButtonVariant::Primary,
                false,
                theme,
            )
            .w_full()
            .h(px(34.0))
            .text_xs()
            .font(ui_font_semibold())
            .on_click(cx.listener(|this, _, _, cx| {
                this.run_auto_repair(cx);
            })),
        );

        // Compact repair action log from last run (persisted per tab on DocumentTab)
        if !last_repair_actions.is_empty() {
            let log_count = last_repair_actions.len();
            let mut log_items = div().flex().flex_col().w_full().min_w_0();
            for (idx, log) in last_repair_actions.iter().enumerate() {
                let is_last = idx + 1 == log_count;
                log_items = log_items.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(2.0))
                        .w_full()
                        .min_w_0()
                        .py(px(6.0))
                        .when(!is_last, |el| {
                            el.border_b_1().border_color(theme.border_subtle)
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .font(mono_font())
                                        .text_size(px(10.5))
                                        .text_color(theme.success)
                                        .flex_shrink_0()
                                        .child(format!("#{}", idx + 1)),
                                )
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .font(ui_font_semibold())
                                        .text_xs()
                                        .line_height(px(15.0))
                                        .text_color(theme.text_primary)
                                        .child(tr(lang, &log.title_zh, &log.title_en).to_string()),
                                ),
                        )
                        .child(
                            div()
                                .w_full()
                                .min_w_0()
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, &log.detail_zh, &log.detail_en).to_string()),
                        ),
                );
            }

            section = section
                .child(bento_divider(theme))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .w_full()
                        .child(
                            icon_label(
                                IconName::Check,
                                match lang {
                                    Lang::Zh => format!("修复记录 ({log_count})"),
                                    Lang::En => format!("Repair Log ({log_count})"),
                                },
                                12.0,
                                theme.success,
                            )
                            .font(ui_font_medium())
                            .text_xs(),
                        )
                        .child(
                            compact_button(
                                "exp-repair-clear-logs",
                                tr(lang, "清空", "Clear"),
                                ButtonVariant::Ghost,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(6.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |s, cx| {
                                    if let Some(tab) = s.active_tab_mut() {
                                        tab.last_repair_actions.clear();
                                        cx.notify();
                                    }
                                });
                            })),
                        ),
                )
                .child(
                    div()
                        .id("exp-repair-action-log-scroll")
                        .w_full()
                        .max_h(px(140.0))
                        .overflow_y_scroll()
                        .child(log_items),
                );
        }

        section
    }

    /// Repair Section 2: Dual-Engine Dimension Recovery (Engine A CRC + Engine B IDAT)
    fn render_repair_section_dimensions(
        &self,
        candidates: &[(DimensionCandidate, Option<Arc<RenderImage>>)],
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let try_cross = self.try_cross_color;

        let mut cand_list = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
        if candidates.is_empty() {
            cand_list = cand_list.child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_xs()
                    .line_height(px(17.0))
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "运行上方 CRC 爆破或 IDAT 反推探测候选分辨率，也可展开下方滑块手动对齐。",
                        "Run CRC Invert or IDAT Solve above to discover candidates, or expand manual alignment below.",
                    )),
            );
        } else {
            cand_list = cand_list.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .child(match lang {
                                Lang::Zh => format!("候选尺寸 ({})", candidates.len()),
                                Lang::En => format!("Candidates ({})", candidates.len()),
                            }),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(theme.text_muted)
                            .child(tr(lang, "悬停画布预览", "Hover to preview")),
                    ),
            );

            for (idx, (cand, thumb_opt)) in candidates.iter().enumerate() {
                let cand_apply = cand.clone();
                let cand_hover = cand.clone();
                let cand_w = cand.width;
                let cand_h = cand.height;
                let can_hover_preview =
                    (cand_w as u64).saturating_mul(cand_h as u64) <= 16_000_000;
                let hover_bg = theme.surface_hover;
                let (conf_bg, conf_fg) = if cand.confidence >= 85.0 {
                    (theme.success_soft, theme.success)
                } else if cand.confidence >= 60.0 {
                    (theme.warning_soft, theme.warning)
                } else {
                    (theme.slate_badge_bg, theme.slate_badge_fg)
                };
                let src_short = match cand.source {
                    CandidateSource::CrcBruteForce => tr(lang, "CRC 反推", "CRC"),
                    CandidateSource::IdatExactFactor => tr(lang, "IDAT 反推", "IDAT"),
                    CandidateSource::IdatCrossColorType => tr(lang, "跨色彩", "Cross"),
                    CandidateSource::ManualOverride => tr(lang, "手动", "Manual"),
                };
                let (src_bg, src_fg) = match cand.source {
                    CandidateSource::CrcBruteForce => (theme.indigo_soft, theme.indigo),
                    CandidateSource::IdatExactFactor => (theme.info_soft, theme.info),
                    CandidateSource::IdatCrossColorType => (theme.teal_soft, theme.teal),
                    CandidateSource::ManualOverride => (theme.slate_badge_bg, theme.slate_badge_fg),
                };

                let mut row = div()
                    .id(("exp-repair-cand", idx as u64))
                    .flex()
                    .items_start()
                    .gap(px(8.0))
                    .w_full()
                    .min_w_0()
                    .p(px(8.0))
                    .rounded(px(9.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(if idx == 0 {
                        theme.accent_border
                    } else {
                        theme.border_subtle
                    })
                    .hover(move |s| s.bg(hover_bg));

                if can_hover_preview {
                    row = row.on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                if *hovered {
                                    if let Ok(temp_doc) =
                                        repair::apply_dimension_candidate(&tab.doc, &cand_hover)
                                    {
                                        tab.set_hover_preview(HoverPreviewEffect::TempDocument(
                                            temp_doc,
                                        ));
                                        cx.notify();
                                    }
                                } else if let HoverPreviewEffect::TempDocument(ref cur_doc) =
                                    tab.hover_preview
                                {
                                    let is_same = cur_doc.parse_ihdr().is_some_and(|ih| {
                                        ih.width == cand_hover.width
                                            && ih.height == cand_hover.height
                                            && ih.color_type == cand_hover.color_type
                                            && ih.bit_depth == cand_hover.bit_depth
                                    });
                                    if is_same {
                                        tab.clear_hover_preview();
                                        cx.notify();
                                    }
                                }
                            }
                        });
                    }));
                }

                row = row
                    .child(render_checker_thumbnail(
                        ("exp-repair-cand-thumb", idx as u64),
                        thumb_opt.clone(),
                        48.0,
                        48.0,
                        theme,
                    ))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(4.0))
                                    .w_full()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .flex()
                                            .flex_wrap()
                                            .items_baseline()
                                            .gap_x(px(5.0))
                                            .gap_y(px(1.0))
                                            .flex_1()
                                            .min_w_0()
                                            .child(
                                                div()
                                                    .font(mono_font())
                                                    .font_weight(FontWeight::SEMIBOLD)
                                                    .text_xs()
                                                    .text_color(theme.text_primary)
                                                    .whitespace_nowrap()
                                                    .child(format!("{cand_w} × {cand_h}")),
                                            )
                                            .child(
                                                div()
                                                    .font(mono_font())
                                                    .text_size(px(10.0))
                                                    .text_color(theme.text_muted)
                                                    .whitespace_nowrap()
                                                    .child(format!("0x{cand_w:X}×0x{cand_h:X}")),
                                            ),
                                    )
                                    .child(
                                        pill_badge(
                                            format!("{:.0}%", cand.confidence),
                                            conf_bg,
                                            conf_fg,
                                        )
                                        .font(mono_font())
                                        .px(px(6.0))
                                        .py(px(1.0)),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .w_full()
                                    .min_w_0()
                                    .child(
                                        pill_badge(src_short, src_bg, src_fg)
                                            .px(px(5.5))
                                            .py(px(0.5)),
                                    )
                                    .child(
                                        div()
                                            .font(mono_font())
                                            .text_size(px(10.5))
                                            .text_color(theme.text_secondary)
                                            .truncate()
                                            .child(format!(
                                                "{} {}b · {}/{}",
                                                color_type_short(cand.color_type, lang),
                                                cand.bit_depth,
                                                cand.valid_filter_rows,
                                                cand.total_rows,
                                            )),
                                    ),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_end()
                                    .gap(px(5.0))
                                    .pt(px(2.0))
                                    .child(
                                        compact_button(
                                            ("exp-repair-cand-load", idx as u64),
                                            tr(lang, "载入滑块", "Load"),
                                            ButtonVariant::Ghost,
                                            false,
                                            theme,
                                        )
                                        .h(px(23.0))
                                        .px(px(6.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.align_expanded = true;
                                            this.sync_live_align_to_store(cand_w, cand_h, cx);
                                        })),
                                    )
                                    .child(
                                        compact_button(
                                            ("exp-repair-cand-apply", idx as u64),
                                            tr(lang, "应用", "Apply"),
                                            if idx == 0 {
                                                ButtonVariant::Success
                                            } else {
                                                ButtonVariant::SoftAccent
                                            },
                                            false,
                                            theme,
                                        )
                                        .h(px(23.0))
                                        .px(px(9.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.apply_candidate(cand_apply.clone(), cx);
                                        })),
                                    ),
                            ),
                    );

                cand_list = cand_list.child(row);
            }
        }

        drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "双引擎尺寸反推", "Dimension Recovery"),
                Some("Engine A / B".into()),
                theme,
            ))
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        compact_button_with_icon(
                            "exp-repair-run-engine-a",
                            IconName::Zap,
                            tr(lang, "CRC 爆破", "CRC Invert"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .min_w_0()
                        .h(px(30.0))
                        .px(px(8.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.run_engine_a_crc(cx);
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "exp-repair-run-engine-b",
                            IconName::Ruler,
                            tr(lang, "IDAT 反推", "IDAT Solve"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .flex_1()
                        .min_w_0()
                        .h(px(30.0))
                        .px(px(8.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.run_engine_b_idat(cx);
                        })),
                    ),
            )
            // Cross-color-type toggle pill
            .child(
                div()
                    .id("exp-repair-cross-color-pill")
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .px(px(9.0))
                    .py(px(5.0))
                    .rounded(px(8.0))
                    .bg(if try_cross {
                        theme.accent_soft
                    } else {
                        theme.subcard_bg
                    })
                    .border_1()
                    .border_color(if try_cross {
                        theme.accent_border
                    } else {
                        theme.border_subtle
                    })
                    .cursor_pointer()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.try_cross_color = !this.try_cross_color;
                        cx.notify();
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .min_w_0()
                            .child(status_dot(if try_cross {
                                theme.accent
                            } else {
                                theme.text_muted
                            }))
                            .child(
                                div()
                                    .font(ui_font_medium())
                                    .text_xs()
                                    .text_color(if try_cross {
                                        theme.accent
                                    } else {
                                        theme.text_secondary
                                    })
                                    .truncate()
                                    .child(tr(lang, "跨色彩类型探测", "Cross-ColorType Probe")),
                            ),
                    )
                    .child(
                        pill_badge(
                            if try_cross { "ON" } else { "OFF" },
                            if try_cross {
                                theme.accent
                            } else {
                                theme.slate_badge_bg
                            },
                            if try_cross {
                                theme.text_on_accent
                            } else {
                                theme.slate_badge_fg
                            },
                        )
                        .font(mono_font())
                        .px(px(6.0))
                        .py(px(1.0)),
                    ),
            )
            .child(cand_list)
    }

    /// Repair Section 3: Collapsible Engine C Drag-to-Align Canvas Width & Height
    fn render_repair_section_align(
        &self,
        doc: &PngDocument,
        cache: &RepairLabCache,
        live_align: Option<LiveDimensionAlign>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let diag = &cache.diagnosis;
        let candidates = &cache.candidates;
        let expanded = self.align_expanded;
        let align_w = self.align_width_input;
        let align_h = self.align_height_input;
        let live_on_canvas = live_align.is_some();
        let hover_bg = theme.surface_hover;

        let toggle_header = div()
            .id("v2-repair-align-toggle")
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .min_w_0()
            .px(px(4.0))
            .py(px(3.0))
            .rounded(px(6.0))
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg))
            .on_click(cx.listener(|this, _, _, cx| {
                this.align_expanded = !this.align_expanded;
                if this.align_expanded {
                    let w = this.align_width_input;
                    let h = this.align_height_input;
                    this.sync_live_align_to_store(w, h, cx);
                } else {
                    this.clear_live_align_in_store(cx);
                }
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .min_w_0()
                    .child(icon(
                        if expanded {
                            IconName::ChevronDown
                        } else {
                            IconName::ChevronRight
                        },
                        14.0,
                        theme.text_muted,
                    ))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(12.0))
                            .text_color(theme.text_secondary)
                            .truncate()
                            .child(tr(lang, "拖动对齐画布宽高", "Manual Drag-to-Align")),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(if live_on_canvas {
                        theme.accent
                    } else {
                        theme.text_muted
                    })
                    .flex_shrink_0()
                    .child(format!("{align_w}×{align_h}")),
            );

        if !expanded {
            return drawer_section(theme).py(px(10.0)).child(toggle_header);
        }

        let declared_w = diag.declared_dims.map(|(w, _)| w).unwrap_or(256);
        let declared_h = diag.declared_dims.map(|(_, h)| h).unwrap_or(256);
        let top_cand_w = candidates.first().map(|(c, _)| c.width).unwrap_or(0);
        let top_cand_h = candidates.first().map(|(c, _)| c.height).unwrap_or(0);
        let max_known_w = declared_w.max(top_cand_w).max(align_w);
        let max_known_h = declared_h.max(top_cand_h).max(align_h);
        let slider_max_w: f32 = if max_known_w > 8192 {
            LIVE_ALIGN_MAX_DIM as f32
        } else if max_known_w > 4096 {
            8192.0
        } else {
            4096.0
        };
        let slider_max_h: f32 = if max_known_h > 8192 {
            LIVE_ALIGN_MAX_DIM as f32
        } else if max_known_h > 4096 {
            8192.0
        } else {
            4096.0
        };

        let align_metrics = live_align
            .filter(|live| live.width == align_w && live.height == align_h)
            .unwrap_or_else(|| {
                LiveDimensionAlign::for_document(doc, align_w, align_h, diag.actual_idat_bytes)
            });
        let align_ct = align_metrics.color_type;
        let align_bd = align_metrics.bit_depth;
        let align_stride = align_metrics.stride_bytes;
        let align_expected_bytes = align_metrics.expected_idat_bytes;
        let actual_idat = align_metrics.actual_idat_bytes.or(diag.actual_idat_bytes);
        let align_exact_fit = actual_idat == Some(align_expected_bytes);

        let weak_w_change = cx.entity().downgrade();
        let weak_w_commit = cx.entity().downgrade();
        let width_slider = render_inline_slider(
            "exp-repair-align-w-slider",
            &self.align_width_slider,
            tr(lang, "宽度 Width", "Width"),
            format!("{align_w} px"),
            1.0,
            slider_max_w,
            Some(1.0),
            (align_w as f32).clamp(1.0, slider_max_w),
            Some(theme.accent),
            theme,
            move |v, _window, cx| {
                let next_w = v.round().clamp(1.0, LIVE_ALIGN_MAX_DIM as f32) as u32;
                let _ = weak_w_change.update(cx, |this, cx| {
                    let cur_h = this.align_height_input;
                    let needs_sync = this.align_width_input != next_w
                        || this
                            .store
                            .read(cx)
                            .active_tab()
                            .and_then(|t| t.live_align)
                            .is_none_or(|a| a.width != next_w || a.height != cur_h);
                    if needs_sync {
                        this.sync_live_align_to_store(next_w, cur_h, cx);
                    }
                });
            },
            move |v, _window, cx| {
                let next_w = v.round().clamp(1.0, LIVE_ALIGN_MAX_DIM as f32) as u32;
                let _ = weak_w_commit.update(cx, |this, cx| {
                    let cur_h = this.align_height_input;
                    this.sync_live_align_to_store(next_w, cur_h, cx);
                });
            },
        );

        let weak_h_change = cx.entity().downgrade();
        let weak_h_commit = cx.entity().downgrade();
        let height_slider = render_inline_slider(
            "exp-repair-align-h-slider",
            &self.align_height_slider,
            tr(lang, "高度 Height", "Height"),
            format!("{align_h} px"),
            1.0,
            slider_max_h,
            Some(1.0),
            (align_h as f32).clamp(1.0, slider_max_h),
            Some(theme.teal),
            theme,
            move |v, _window, cx| {
                let next_h = v.round().clamp(1.0, LIVE_ALIGN_MAX_DIM as f32) as u32;
                let _ = weak_h_change.update(cx, |this, cx| {
                    let cur_w = this.align_width_input;
                    let needs_sync = this.align_height_input != next_h
                        || this
                            .store
                            .read(cx)
                            .active_tab()
                            .and_then(|t| t.live_align)
                            .is_none_or(|a| a.width != cur_w || a.height != next_h);
                    if needs_sync {
                        this.sync_live_align_to_store(cur_w, next_h, cx);
                    }
                });
            },
            move |v, _window, cx| {
                let next_h = v.round().clamp(1.0, LIVE_ALIGN_MAX_DIM as f32) as u32;
                let _ = weak_h_commit.update(cx, |this, cx| {
                    let cur_w = this.align_width_input;
                    this.sync_live_align_to_store(cur_w, next_h, cx);
                });
            },
        );

        let width_fine_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .child(
                compact_button("exp-align-w-sub1", "-1", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let next_w = this.align_width_input.saturating_sub(1).max(1);
                        let cur_h = this.align_height_input;
                        this.sync_live_align_to_store(next_w, cur_h, cx);
                    })),
            )
            .child(
                compact_button("exp-align-w-add1", "+1", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let next_w = this.align_width_input.saturating_add(1).min(LIVE_ALIGN_MAX_DIM);
                        let cur_h = this.align_height_input;
                        this.sync_live_align_to_store(next_w, cur_h, cx);
                    })),
            )
            .child(
                compact_button("exp-align-w-div2", "÷2", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let next_w = (this.align_width_input / 2).max(1);
                        let cur_h = this.align_height_input;
                        this.sync_live_align_to_store(next_w, cur_h, cx);
                    })),
            )
            .child(
                compact_button("exp-align-w-mul2", "×2", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let next_w = this
                            .align_width_input
                            .saturating_mul(2)
                            .clamp(1, LIVE_ALIGN_MAX_DIM);
                        let cur_h = this.align_height_input;
                        this.sync_live_align_to_store(next_w, cur_h, cx);
                    })),
            );

        let height_fine_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .child(
                compact_button("exp-align-h-sub1", "-1", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let cur_w = this.align_width_input;
                        let next_h = this.align_height_input.saturating_sub(1).max(1);
                        this.sync_live_align_to_store(cur_w, next_h, cx);
                    })),
            )
            .child(
                compact_button("exp-align-h-add1", "+1", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let cur_w = this.align_width_input;
                        let next_h =
                            this.align_height_input.saturating_add(1).min(LIVE_ALIGN_MAX_DIM);
                        this.sync_live_align_to_store(cur_w, next_h, cx);
                    })),
            )
            .child(
                compact_button("exp-align-h-div2", "÷2", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let cur_w = this.align_width_input;
                        let next_h = (this.align_height_input / 2).max(1);
                        this.sync_live_align_to_store(cur_w, next_h, cx);
                    })),
            )
            .child(
                compact_button("exp-align-h-mul2", "×2", ButtonVariant::Secondary, false, theme)
                    .flex_1()
                    .h(px(24.0))
                    .px(px(4.0))
                    .font(mono_font())
                    .on_click(cx.listener(|this, _, _, cx| {
                        let cur_w = this.align_width_input;
                        let next_h = this
                            .align_height_input
                            .saturating_mul(2)
                            .clamp(1, LIVE_ALIGN_MAX_DIM);
                        this.sync_live_align_to_store(cur_w, next_h, cx);
                    })),
            );

        let (live_pill_bg, live_pill_hover_bg, live_pill_fg, live_pill_border) = if live_on_canvas
        {
            if align_exact_fit {
                (
                    theme.success_soft,
                    theme.success.opacity(if theme.is_dark { 0.30 } else { 0.16 }),
                    theme.success,
                    theme.success.opacity(0.32),
                )
            } else {
                (
                    theme.accent_soft,
                    theme.accent.opacity(if theme.is_dark { 0.28 } else { 0.16 }),
                    theme.accent,
                    theme.accent_border,
                )
            }
        } else {
            (
                theme.accent_soft,
                theme.accent.opacity(if theme.is_dark { 0.28 } else { 0.16 }),
                theme.accent,
                theme.accent_border,
            )
        };

        let live_toggle_pill = div()
            .id("exp-repair-live-preview-toggle")
            .flex()
            .items_center()
            .gap(px(5.0))
            .px(px(7.5))
            .py(px(2.5))
            .rounded(px(RADIUS_PILL))
            .bg(live_pill_bg)
            .border_1()
            .border_color(live_pill_border)
            .font(ui_font_medium())
            .text_size(px(10.5))
            .line_height(px(14.0))
            .text_color(live_pill_fg)
            .whitespace_nowrap()
            .flex_shrink_0()
            .cursor_pointer()
            .hover(move |s| s.bg(live_pill_hover_bg))
            .on_click(cx.listener(move |this, _, _, cx| {
                if live_on_canvas {
                    this.clear_live_align_in_store(cx);
                } else {
                    let w = this.align_width_input;
                    let h = this.align_height_input;
                    this.sync_live_align_to_store(w, h, cx);
                }
            }))
            .when(live_on_canvas, |el| el.child(status_dot(live_pill_fg).size(px(6.0))))
            .child(if live_on_canvas {
                tr(lang, "主画布实时预览", "Live on Canvas")
            } else {
                tr(lang, "在主画布预览", "Preview on Canvas")
            });

        let status_card = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .p(px(9.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(if align_exact_fit {
                theme.success.opacity(0.45)
            } else if live_on_canvas {
                theme.accent_border
            } else {
                theme.border_subtle
            })
            // Row 1: bold mono decimal + muted hex dims on left; match badge on right
            .child(
                div()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_baseline()
                            .gap_x(px(5.0))
                            .gap_y(px(1.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .font(mono_font())
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_xs()
                                    .text_color(theme.text_primary)
                                    .whitespace_nowrap()
                                    .child(format!("{align_w} × {align_h} px")),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(theme.text_muted)
                                    .whitespace_nowrap()
                                    .child(format!("0x{align_w:X}×0x{align_h:X}")),
                            ),
                    )
                    .child(if align_exact_fit {
                        icon_pill_badge(
                            IconName::Check,
                            11.0,
                            tr(lang, "匹配 IDAT", "Exact Fit"),
                            theme.success_soft,
                            theme.success,
                        )
                    } else {
                        pill_badge(
                            match lang {
                                Lang::Zh => format!("需 {}", format_bytes(align_expected_bytes)),
                                Lang::En => format!("Need {}", format_bytes(align_expected_bytes)),
                            },
                            theme.slate_badge_bg,
                            theme.slate_badge_fg,
                        )
                        .text_size(px(10.5))
                        .px(px(7.0))
                        .py(px(1.5))
                    }),
            )
            // Row 2: scanline stride on left; clickable live preview status pill on right
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap_x(px(6.0))
                    .gap_y(px(4.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .line_height(px(14.0))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(match lang {
                                Lang::Zh => format!("每行 {align_stride} B"),
                                Lang::En => format!("Stride {align_stride} B"),
                            }),
                    )
                    .child(live_toggle_pill),
            )
            // Row 3: subtle direct-manipulation canvas hint while live preview is active
            .when(live_on_canvas, |el| {
                el.child(
                    div()
                        .w_full()
                        .text_size(px(10.5))
                        .line_height(px(14.5))
                        .text_color(theme.text_muted)
                        .child(tr(
                            lang,
                            "可直接拖拽主画布右侧或底边调整宽高",
                            "Drag canvas right or bottom handles directly",
                        )),
                )
            });

        drawer_section(theme)
            .child(toggle_header)
            .child(status_card)
            .child(width_slider)
            .child(width_fine_row)
            .child(height_slider)
            .child(height_fine_row)
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .when_some(actual_idat, |row, actual_len| {
                        row.child(
                            compact_button(
                                "exp-repair-auto-h",
                                tr(lang, "按宽算高", "Auto H"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(30.0))
                            .px(px(10.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                let cur_w = this.align_width_input;
                                let stride =
                                    repair::scanline_stride_bytes(align_ct, align_bd, cur_w);
                                if stride > 0 {
                                    let solved_h = (actual_len / stride)
                                        .clamp(1, LIVE_ALIGN_MAX_DIM as usize)
                                        as u32;
                                    this.sync_live_align_to_store(cur_w, solved_h, cx);
                                }
                            })),
                        )
                    })
                    .child(
                        compact_button(
                            "exp-repair-write-ihdr",
                            tr(lang, "写入 IHDR", "Write IHDR"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(30.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_manual_dimensions(cx);
                        })),
                    ),
            )
    }

    /// Repair Section 4: Low-Level Surgical Recovery Toolbox (Engines D–I, clean 2-col grid)
    fn render_repair_section_toolbox(
        &self,
        diag: &RepairDiagnosis,
        has_raw_bytes: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let needs_salvage = diag.idat_truncated
            || diag
                .issues
                .iter()
                .any(|i| i.kind == RepairIssueKind::TruncatedIdatStream);
        let needs_raw_resync = diag.issues.iter().any(|i| {
            matches!(
                i.kind,
                RepairIssueKind::LineEndingCorruption | RepairIssueKind::CorruptedChunkLength
            )
        });
        let needs_unscramble = diag
            .issues
            .iter()
            .any(|i| i.kind == RepairIssueKind::ScrambledIdatOrder);
        let needs_struct_fix = diag.bad_crc_count > 0
            || diag.issues.iter().any(|i| {
                matches!(
                    i.kind,
                    RepairIssueKind::BrokenSignature
                        | RepairIssueKind::CorruptedChunkNames
                        | RepairIssueKind::InvalidChunkOrder
                        | RepairIssueKind::MissingIend
                )
            });

        let make_tool_tile = |id: &'static str,
                              ic: IconName,
                              title: &'static str,
                              status: &'static str,
                              emphasis: Option<(Hsla, Hsla)>| {
            let (bg, border, ic_fg, status_fg) = match emphasis {
                Some((soft, fg)) => (soft, fg.opacity(0.40), fg, fg),
                None => (
                    theme.subcard_bg,
                    theme.border_subtle,
                    theme.text_secondary,
                    theme.text_muted,
                ),
            };
            let hover_bg = if emphasis.is_some() {
                bg
            } else {
                theme.surface_hover
            };
            let hover_border = emphasis
                .map(|(_, fg)| fg.opacity(0.65))
                .unwrap_or(theme.border_strong);

            div()
                .id(id)
                .flex()
                .flex_col()
                .gap(px(5.0))
                .flex_1()
                .min_w_0()
                .px(px(9.0))
                .py(px(8.0))
                .rounded(px(9.0))
                .bg(bg)
                .border_1()
                .border_color(border)
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg).border_color(hover_border))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .w_full()
                        .child(icon(ic, 14.0, ic_fg))
                        .child(
                            div()
                                .text_size(px(10.0))
                                .font(ui_font_medium())
                                .text_color(status_fg)
                                .whitespace_nowrap()
                                .child(status),
                        ),
                )
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(11.5))
                        .line_height(px(15.0))
                        .text_color(theme.text_primary)
                        .truncate()
                        .child(title),
                )
        };

        let tile_pad = make_tool_tile(
            "exp-repair-engine-d-pad",
            IconName::Bandage,
            tr(lang, "截断透明补全", "Pad Truncated"),
            if needs_salvage {
                tr(lang, "建议", "Needed")
            } else {
                tr(lang, "就绪", "Ready")
            },
            needs_salvage.then_some((theme.warning_soft, theme.warning)),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_engine_d_salvage(SalvageMode::PadTransparent, cx);
        }));

        let tile_crop = make_tool_tile(
            "exp-repair-engine-d-crop",
            IconName::Scissors,
            tr(lang, "截断裁剪有效行", "Crop Valid Rows"),
            if needs_salvage {
                tr(lang, "建议", "Needed")
            } else {
                tr(lang, "就绪", "Ready")
            },
            needs_salvage.then_some((theme.warning_soft, theme.warning)),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_engine_d_salvage(SalvageMode::CropToRecoveredRows, cx);
        }));

        let tile_cgbi = make_tool_tile(
            "exp-repair-engine-f",
            IconName::Smartphone,
            tr(lang, "Apple CgBI 还原", "Uncrush CgBI"),
            if diag.has_cgbi {
                tr(lang, "检出", "Found")
            } else {
                tr(lang, "未检出", "None")
            },
            diag.has_cgbi.then_some((theme.danger_soft, theme.danger)),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_engine_f_cgbi(cx);
        }));

        let tile_resync = make_tool_tile(
            "exp-repair-engine-e",
            IconName::Magnet,
            tr(lang, "原始字节重同步", "Raw Resync"),
            if needs_raw_resync {
                tr(lang, "需修复", "Fix")
            } else if has_raw_bytes {
                tr(lang, "就绪", "Ready")
            } else {
                tr(lang, "无缓冲", "No Raw")
            },
            needs_raw_resync.then_some((theme.danger_soft, theme.danger)),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_engine_e_raw_resync(cx);
        }));

        let tile_unscramble = make_tool_tile(
            "exp-repair-engine-i",
            IconName::Layers,
            tr(lang, "乱序 IDAT 还原", "Unscramble IDAT"),
            if needs_unscramble {
                tr(lang, "乱序", "Scrambled")
            } else {
                tr(lang, "就绪", "Ready")
            },
            needs_unscramble.then_some((theme.warning_soft, theme.warning)),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_engine_i_unscramble(cx);
        }));

        let tile_struct = make_tool_tile(
            "exp-repair-engine-g",
            IconName::Wrench,
            tr(lang, "修复结构与 CRC", "Fix Struct & CRC"),
            if needs_struct_fix {
                tr(lang, "需修复", "Fix")
            } else {
                tr(lang, "合规", "Valid")
            },
            needs_struct_fix.then_some((theme.success_soft, theme.success)),
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_engine_g_normalize(cx);
        }));

        let embedded = diag.embedded_png_count;

        drawer_section_last()
            .child(drawer_section_header(
                tr(lang, "专项底层修复工具箱", "Surgical Recovery Toolbox"),
                Some("Engines D–I".into()),
                theme,
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(tile_pad)
                            .child(tile_crop),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(tile_cgbi)
                            .child(tile_resync),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(tile_unscramble)
                            .child(tile_struct),
                    ),
            )
            .when(embedded > 0, |el| {
                el.child(
                    rounded_button_with_icon(
                        "exp-repair-engine-h",
                        IconName::Package,
                        match lang {
                            Lang::Zh => format!("提取 {embedded} 张隐藏 PNG 到新标签"),
                            Lang::En => format!("Extract {embedded} Hidden PNG(s) to New Tab"),
                        },
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .w_full()
                    .h(px(32.0))
                    .text_xs()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.run_engine_h_extract(cx);
                    })),
                )
            })
    }

    // =======================================================================
    // PANEL 2: ToolRailTab::Forensics (Deep Search, Bit-Plane, Scanline Filters & Diagnostics)
    // =======================================================================

    fn render_forensics_panel(
        &self,
        snap: &RenderTabSnapshot,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let sec_deep_search = self.render_forensics_section_deep_search(
            &snap.doc,
            snap.deep_search_cache.as_ref(),
            snap.apng_frame_index,
            snap.active_spotlight_id,
            lang,
            theme,
            cx,
        );
        let sec_bitplane = self.render_forensics_section_bitplane(
            snap.bit_depth,
            snap.overlay_mode,
            snap.has_decoded_image,
            &snap.custom_lsb_config,
            snap.custom_lsb_result.as_ref(),
            lang,
            theme,
            cx,
        );
        let sec_filters = self.render_forensics_section_filters(
            snap.tab_id,
            &snap.raw_filters,
            snap.overlay_mode,
            lang,
            theme,
            cx,
        );
        let sec_diag = self.render_forensics_section_diagnostics(&snap.doc, lang, theme, cx);

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_deep_search)
            .child(sec_bitplane)
            .child(sec_filters)
            .child(sec_diag)
    }

    /// Forensics Section 1: Unified 「深度搜索 (Deep Search)」 with auto-spotlight and teaching cards.
    #[allow(clippy::too_many_arguments)]
    fn render_forensics_section_deep_search(
        &self,
        doc: &PngDocument,
        cache_opt: Option<&DeepSearchTabCache>,
        apng_frame_index: usize,
        active_spotlight_id: Option<u64>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let report_opt = cache_opt.map(|c| &c.report);

        let header_meta: SharedString = match report_opt {
            Some(rep) => {
                let n = rep.findings.len();
                match lang {
                    Lang::Zh => format!("{n} 处线索").into(),
                    Lang::En => {
                        if n == 1 {
                            "1 clue".into()
                        } else {
                            format!("{n} clues").into()
                        }
                    }
                }
            }
            None => tr(lang, "一键取证", "One-Click").into(),
        };

        let trigger_label = if report_opt.is_some() {
            tr(lang, "重新深度搜索", "Re-run Deep Search")
        } else {
            tr(lang, "开始深度搜索", "Run Deep Search")
        };

        let trigger_btn = rounded_button_with_icon(
            "exp-deep-search-run-btn",
            IconName::Scan,
            trigger_label,
            ButtonVariant::Primary,
            false,
            theme,
        )
        .w_full()
        .h(px(34.0))
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_deep_search_action(cx);
        }));

        let mut section = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "深度搜索", "Deep Search"),
                Some(header_meta),
                theme,
            ))
            .child(trigger_btn);

        let Some(cache) = cache_opt else {
            return section.child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(px(11.0))
                    .line_height(px(15.5))
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "一键扫描像素位平面、PNG 块侧信道、未使用 IDAT、文件尾与 APNG 帧特征",
                        "Scans pixel bit-planes, PNG chunk side-channels, unused IDAT, EOF trailer & APNG",
                    )),
            );
        };
        let report = &cache.report;

        if report.findings.is_empty() {
            section = section
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.0))
                        .w_full()
                        .min_w_0()
                        .px(px(9.0))
                        .py(px(7.5))
                        .rounded(px(8.0))
                        .bg(theme.success_soft)
                        .border_1()
                        .border_color(theme.success.opacity(0.36))
                        .child(icon(IconName::Check, 13.0, theme.success))
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .font(ui_font_medium())
                                .text_size(px(11.5))
                                .line_height(px(15.5))
                                .text_color(theme.success)
                                .child(tr(
                                    lang,
                                    "深度搜索完成，未发现明显隐写线索",
                                    "Deep Search complete, no obvious stego clues found",
                                )),
                        ),
                )
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .text_size(px(11.0))
                        .line_height(px(15.5))
                        .text_color(theme.text_muted)
                        .child(tr(
                            lang,
                            "可展开下方「位平面手动探索」或「自定义位掩码提取」进一步排查",
                            "Expand Bit-Plane Explorer or Custom Bit-Mask Playground below to inspect further",
                        )),
                );
        } else {
            let mut cards_col = div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .w_full()
                .min_w_0();
            for finding in &report.findings {
                cards_col = cards_col.child(self.render_deep_search_finding_card(
                    finding,
                    doc,
                    apng_frame_index,
                    active_spotlight_id == Some(finding.id),
                    cache.expanded_proof_ids.contains(&finding.id),
                    lang,
                    theme,
                    cx,
                ));
            }
            section = section.child(cards_col);
        }

        // Collapsible raw unused-IDAT stride fragments when noise runs are present
        if !report.unused_idat_stride_noise.is_empty() {
            let noise_count = report.unused_idat_stride_noise.len();
            let toggle_label: SharedString = if cache.stride_noise_expanded {
                tr(lang, "收起原始步长片段", "Hide Raw Stride Runs").into()
            } else {
                match lang {
                    Lang::Zh => format!("展开原始步长片段 ({noise_count})").into(),
                    Lang::En => format!("Show Raw Stride Runs ({noise_count})").into(),
                }
            };
            section = section.child(
                div().flex().justify_end().w_full().child(
                    compact_button(
                        "exp-stride-noise-toggle",
                        toggle_label,
                        ButtonVariant::Ghost,
                        false,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(6.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_stride_noise_expanded(cx);
                    })),
                ),
            );

            if cache.stride_noise_expanded {
                let mut noise_col = div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .w_full()
                    .min_w_0()
                    .px(px(8.0))
                    .py(px(6.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle);
                let total_noise = report.unused_idat_stride_noise.len();
                for (idx, (stride, hit_text)) in report.unused_idat_stride_noise.iter().enumerate() {
                    let copy_val = hit_text.clone();
                    let is_last = idx + 1 == total_noise;
                    noise_col = noise_col.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .w_full()
                            .min_w_0()
                            .py(px(4.0))
                            .when(!is_last, |el| {
                                el.border_b_1().border_color(theme.border_subtle)
                            })
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(6.0))
                                    .w_full()
                                    .child(
                                        pill_badge(
                                            format!("Stride-{stride}"),
                                            theme.slate_badge_bg,
                                            theme.slate_badge_fg,
                                        )
                                        .font(mono_font())
                                        .text_size(px(10.0))
                                        .px(px(6.0))
                                        .py(px(1.0)),
                                    )
                                    .child(
                                        compact_button(
                                            ("exp-ds-stride-copy", idx as u64),
                                            tr(lang, "复制", "Copy"),
                                            ButtonVariant::Ghost,
                                            false,
                                            theme,
                                        )
                                        .h(px(20.0))
                                        .px(px(6.0))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.copy_text_with_toast(
                                                copy_val.clone(),
                                                "已复制步长提取文本",
                                                "Copied stride hit text",
                                                cx,
                                            );
                                        })),
                                    ),
                            )
                            .child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .line_height(px(14.0))
                                    .text_color(theme.text_secondary)
                                    .child(truncate_chars(hit_text, 200)),
                            ),
                    );
                }
                section = section.child(noise_col);
            }
        }

        section
    }

    /// Renders a single beginner-friendly layered Deep Search teaching card inside the 316px drawer.
    #[allow(clippy::too_many_arguments)]
    fn render_deep_search_finding_card(
        &self,
        finding: &DeepSearchFinding,
        doc: &PngDocument,
        apng_frame_index: usize,
        is_spotlighted: bool,
        proof_expanded: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let finding_id = finding.id;
        let (cat_bg, cat_fg) = deep_search_category_colors(finding.category, theme);
        let cat_label = tr(
            lang,
            finding.category.label_zh(),
            finding.category.label_en(),
        );
        let confidence_str = format!("{:.0}%", finding.confidence.clamp(0.0, 100.0));
        let headline = tr(lang, &finding.headline_zh, &finding.headline_en).to_string();
        let where_text = tr(lang, &finding.where_zh, &finding.where_en).to_string();
        let method_text = tr(lang, &finding.method_zh, &finding.method_en).to_string();
        let explain_text = tr(lang, &finding.explain_zh, &finding.explain_en).to_string();

        let finding_for_spot = finding.clone();
        let spotlight_btn = compact_button_with_icon(
            ("exp-ds-spotlight", finding_id),
            if is_spotlighted {
                IconName::Eye
            } else {
                IconName::Scan
            },
            if is_spotlighted {
                tr(lang, "定位中", "Spotted")
            } else {
                tr(lang, "画布定位", "Locate")
            },
            if is_spotlighted {
                ButtonVariant::Success
            } else {
                ButtonVariant::SoftAccent
            },
            false,
            theme,
        )
        .h(px(22.0))
        .px(px(7.0))
        .text_size(px(10.5))
        .on_click(cx.listener(move |this, _, _, cx| {
            this.toggle_finding_spotlight(&finding_for_spot, cx);
        }));

        // Row 1: Category badge + confidence pill + Canvas spotlight toggle
        let row1_header = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(5.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .flex_shrink_0()
                    .child(
                        pill_badge(cat_label, cat_bg, cat_fg)
                            .text_size(px(10.5))
                            .line_height(px(14.0))
                            .px(px(6.5))
                            .py(px(1.5)),
                    )
                    .child(
                        div()
                            .px(px(5.0))
                            .py(px(1.5))
                            .rounded(px(5.0))
                            .bg(theme.slate_badge_bg)
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(10.0))
                            .line_height(px(13.0))
                            .text_color(theme.slate_badge_fg)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(confidence_str),
                    ),
            )
            .child(spotlight_btn);

        // Row 2: Plain-language headline
        let row2_headline = div()
            .w_full()
            .min_w_0()
            .font(ui_font_semibold())
            .text_size(px(12.5))
            .line_height(px(17.5))
            .text_color(theme.text_primary)
            .child(headline);

        // Row 3: Where + Method + quiet tech spec
        let row3_where_method = div()
            .flex()
            .flex_col()
            .gap(px(3.5))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(10.5))
                            .line_height(px(15.0))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(tr(lang, "藏在哪", "Where")),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(11.0))
                            .line_height(px(15.0))
                            .text_color(theme.text_primary)
                            .child(where_text),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(10.5))
                            .line_height(px(15.0))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(tr(lang, "提取方式", "Method")),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_size(px(11.0))
                            .line_height(px(15.0))
                            .text_color(theme.text_secondary)
                            .child(method_text),
                    ),
            )
            .when(!finding.tech_spec.is_empty(), |el| {
                el.child(
                    div()
                        .w_full()
                        .min_w_0()
                        .font(mono_font())
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .child(finding.tech_spec.clone()),
                )
            });

        // Row 4: Calm 1-sentence beginner explanation inset
        let row4_explain = div()
            .flex()
            .flex_col()
            .gap(px(2.0))
            .w_full()
            .min_w_0()
            .px(px(8.0))
            .py(px(5.0))
            .rounded(px(6.0))
            .bg(theme.subcard_bg)
            .border_l_2()
            .border_color(theme.accent.opacity(0.45))
            .child(
                div()
                    .font(ui_font_medium())
                    .text_size(px(10.0))
                    .line_height(px(13.5))
                    .text_color(theme.accent)
                    .child(tr(lang, "原理解读", "How It Works")),
            )
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(px(11.0))
                    .line_height(px(15.5))
                    .text_color(theme.text_secondary)
                    .child(explain_text),
            );

        // Row 5: Extracted preview, optional APNG flash chips / ZIP entries, and quick actions
        let mut row5_result = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();

        if !finding.preview_text.is_empty() {
            row5_result = row5_result.child(
                div()
                    .w_full()
                    .min_w_0()
                    .overflow_hidden()
                    .px(px(7.5))
                    .py(px(5.5))
                    .rounded(px(6.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .font(mono_font())
                    .text_size(px(10.5))
                    .line_height(px(15.0))
                    .text_color(theme.text_primary)
                    .child(truncate_chars(&finding.preview_text, 260)),
            );
        }

        // Clickable APNG outlier flash-frame jump chips
        if let DeepSearchTarget::ApngFlashFrames {
            ref outlier_delay_ms,
            ..
        } = finding.target
        {
            if !outlier_delay_ms.is_empty() {
                let mut chips = div().flex().flex_wrap().gap(px(4.5)).w_full();
                let chip_hover_bg = theme.warning.opacity(if theme.is_dark { 0.28 } else { 0.18 });
                for (c_idx, &(frame_idx, delay_ms)) in outlier_delay_ms.iter().enumerate() {
                    let uid = (finding_id << 16) | (c_idx as u64);
                    let is_active = apng_frame_index == frame_idx;
                    chips = chips.child(
                        div()
                            .id(("exp-ds-flash-chip", uid))
                            .flex()
                            .items_center()
                            .px(px(7.0))
                            .py(px(2.5))
                            .rounded(px(RADIUS_PILL))
                            .bg(if is_active {
                                theme.warning
                            } else {
                                theme.warning_soft
                            })
                            .border_1()
                            .border_color(theme.warning.opacity(if is_active { 1.0 } else { 0.42 }))
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(10.5))
                            .text_color(if is_active {
                                theme.text_on_accent
                            } else {
                                theme.warning
                            })
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .cursor_pointer()
                            .hover(move |s| if is_active { s } else { s.bg(chip_hover_bg) })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.jump_to_apng_frame(frame_idx, cx);
                            }))
                            .child(format!("#{} {}ms", frame_idx + 1, delay_ms)),
                    );
                }
                row5_result = row5_result.child(chips);
            }
        }

        // Extracted ZIP archive entries (e.g. misc55 inner flag file)
        if !finding.zip_entries.is_empty() {
            let mut entries_col = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .pl(px(7.0))
                .border_l_2()
                .border_color(theme.accent_border);
            for (e_idx, (entry_name, entry_bytes)) in finding.zip_entries.iter().enumerate() {
                let uid = (finding_id << 16) | (e_idx as u64);
                let utf8_opt = utf8_printable_text(entry_bytes);
                let is_png_entry = entry_bytes
                    .starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
                let png_clone = is_png_entry.then(|| entry_bytes.clone());
                entries_col = entries_col.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(5.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.0))
                                        .flex_1()
                                        .min_w_0()
                                        .child(icon(IconName::Package, 11.0, theme.accent))
                                        .child(
                                            div()
                                                .font(mono_font())
                                                .font_weight(FontWeight::SEMIBOLD)
                                                .text_size(px(10.5))
                                                .text_color(theme.text_primary)
                                                .truncate()
                                                .child(entry_name.clone()),
                                        )
                                        .child(
                                            div()
                                                .font(mono_font())
                                                .text_size(px(10.0))
                                                .text_color(theme.text_muted)
                                                .whitespace_nowrap()
                                                .flex_shrink_0()
                                                .child(format_bytes(entry_bytes.len())),
                                        ),
                                )
                                .when_some(utf8_opt.clone(), |row, copy_txt| {
                                    row.child(
                                        compact_button(
                                            ("exp-ds-zip-copy", uid),
                                            tr(lang, "复制", "Copy"),
                                            ButtonVariant::Primary,
                                            false,
                                            theme,
                                        )
                                        .h(px(20.0))
                                        .px(px(6.5))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.copy_text_with_toast(
                                                copy_txt.clone(),
                                                "已复制 ZIP 条目文本",
                                                "Copied ZIP entry text",
                                                cx,
                                            );
                                        })),
                                    )
                                })
                                .when_some(png_clone, |row, png_data| {
                                    let ename = entry_name.clone();
                                    row.child(
                                        compact_button(
                                            ("exp-ds-zip-open", uid),
                                            tr(lang, "在新标签打开", "Open in Tab"),
                                            ButtonVariant::SoftAccent,
                                            false,
                                            theme,
                                        )
                                        .h(px(20.0))
                                        .px(px(6.5))
                                        .on_click(cx.listener(move |this, _, _, cx| {
                                            this.open_carved_png(&ename, &ename, &png_data, cx);
                                        })),
                                    )
                                }),
                        )
                        .when_some(utf8_opt, |el, txt| {
                            el.child(
                                div()
                                    .w_full()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .line_height(px(14.5))
                                    .text_color(theme.warning)
                                    .child(truncate_chars(&txt, 240)),
                            )
                        }),
                );
            }
            row5_result = row5_result.child(entries_col);
        }

        // Compact quick-action row
        let copy_opt = finding
            .copy_text
            .as_ref()
            .filter(|s| !s.is_empty())
            .cloned();
        let open_png_opt = finding.openable_png_bytes.clone();
        let export_opt = finding.carved_bytes.as_ref().filter(|b| !b.is_empty()).map(|b| {
            let suggested =
                deep_search_export_filename(finding_id, finding.carved_extension.as_deref());
            (b.clone(), suggested)
        });
        let hex_jump_opt = match &finding.target {
            DeepSearchTarget::ChunkStructure {
                chunk_indices,
                file_offset,
                ..
            } if !chunk_indices.is_empty() || file_offset.is_some() => {
                Some((chunk_indices.clone(), *file_offset))
            }
            _ => None,
        };
        let show_strip_trailing =
            finding.category == DeepSearchCategory::IendTrailing && !doc.trailing_data.is_empty();

        if copy_opt.is_some()
            || open_png_opt.is_some()
            || export_opt.is_some()
            || hex_jump_opt.is_some()
            || show_strip_trailing
        {
            let mut action_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(5.0))
                .w_full();

            if let Some(copy_val) = copy_opt {
                action_row = action_row.child(
                    compact_button(
                        ("exp-ds-copy", finding_id),
                        tr(lang, "复制", "Copy"),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(8.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.copy_text_with_toast(
                            copy_val.clone(),
                            "已复制深度搜索提取结果",
                            "Copied Deep Search result",
                            cx,
                        );
                    })),
                );
            }

            if let Some(png_bytes) = open_png_opt {
                action_row = action_row.child(
                    compact_button_with_icon(
                        ("exp-ds-open-png", finding_id),
                        IconName::Image,
                        tr(lang, "在新标签打开", "Open in Tab"),
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.5))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_carved_png("深度搜索提取", "deep_search", &png_bytes, cx);
                    })),
                );
            }

            if let Some((bytes, suggested)) = export_opt {
                action_row = action_row.child(
                    compact_button_with_icon(
                        ("exp-ds-export", finding_id),
                        IconName::Download,
                        tr(lang, "导出", "Export"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.5))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.export_bytes_dialog(
                            bytes.clone(),
                            "Export Deep Search Payload",
                            suggested.clone(),
                            "深度搜索载荷",
                            "Deep Search payload",
                            cx,
                        );
                    })),
                );
            }

            if let Some((indices, file_off)) = hex_jump_opt {
                action_row = action_row.child(
                    compact_button_with_icon(
                        ("exp-ds-jump-hex", finding_id),
                        IconName::Code,
                        tr(lang, "跳至 Hex", "Jump to Hex"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.5))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.jump_to_chunk_in_hex(&indices, file_off, cx);
                    })),
                );
            }

            if show_strip_trailing {
                action_row = action_row.child(
                    compact_button_with_icon(
                        ("exp-ds-strip-trail", finding_id),
                        IconName::Trash,
                        tr(lang, "清除尾部", "Strip EOF"),
                        ButtonVariant::Danger,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.5))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.strip_trailing_data(cx);
                    })),
                );
            }

            row5_result = row5_result.child(action_row);
        }

        // Row 6: Collapsible step-by-step pixel / byte reconstruction demo
        let is_pixel_region = matches!(finding.target, DeepSearchTarget::PixelRegion(_));
        let has_proof_section = !finding.proof_steps.is_empty() || is_pixel_region;
        let hover_bg = theme.surface_hover;

        let row6_proof = has_proof_section.then(|| {
            let toggle_text = if is_pixel_region {
                if proof_expanded {
                    tr(lang, "收起逐像素还原演示", "Hide Pixel Reconstruction Demo")
                } else {
                    tr(lang, "查看逐像素还原演示", "Step-by-Step Pixel Demo")
                }
            } else if proof_expanded {
                tr(lang, "收起逐字节还原演示", "Hide Byte Reconstruction Demo")
            } else {
                tr(lang, "查看逐字节还原演示", "Step-by-Step Byte Demo")
            };
            let step_count = finding.proof_steps.len();
            let step_meta: SharedString = match lang {
                Lang::Zh => format!("{step_count} 步").into(),
                Lang::En => {
                    if step_count == 1 {
                        "1 step".into()
                    } else {
                        format!("{step_count} steps").into()
                    }
                }
            };

            let toggle_row = div()
                .id(("exp-ds-proof-toggle", finding_id))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .w_full()
                .min_w_0()
                .px(px(5.0))
                .py(px(4.0))
                .rounded(px(6.0))
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.toggle_proof_expanded(finding_id, cx);
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .flex_1()
                        .min_w_0()
                        .child(icon(
                            if proof_expanded {
                                IconName::ChevronDown
                            } else {
                                IconName::ChevronRight
                            },
                            12.0,
                            theme.accent,
                        ))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(if proof_expanded {
                                    theme.accent
                                } else {
                                    theme.text_secondary
                                })
                                .truncate()
                                .child(toggle_text),
                        ),
                )
                .when(step_count > 0, |el| {
                    el.child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.0))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(step_meta),
                    )
                });

            let mut wrapper = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .pt(px(3.0))
                .border_t_1()
                .border_color(theme.border_subtle)
                .child(toggle_row);

            if proof_expanded {
                let mut steps_col = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
                for step in &finding.proof_steps {
                    steps_col = steps_col.child(self.render_deep_search_proof_step(step, lang, theme));
                }
                if let DeepSearchTarget::PixelRegion(ref loc) = finding.target {
                    let loc_clone = loc.clone();
                    steps_col = steps_col.child(
                        compact_button_with_icon(
                            ("exp-ds-load-playground", finding_id),
                            IconName::Layers,
                            tr(
                                lang,
                                "载入下方自定义提取器试玩",
                                "Load in Bit-Mask Playground",
                            ),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .w_full()
                        .h(px(27.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.load_location_into_custom_lsb(&loc_clone, cx);
                        })),
                    );
                }
                wrapper = wrapper.child(steps_col);
            }

            wrapper
        });

        let card_bg = if is_spotlighted {
            theme.accent.opacity(if theme.is_dark { 0.13 } else { 0.055 })
        } else {
            theme.card_bg
        };
        let card_border = if is_spotlighted {
            theme.accent_border
        } else {
            theme.border_subtle
        };

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .p(px(9.0))
            .rounded(px(9.0))
            .bg(card_bg)
            .border_1()
            .border_color(card_border)
            .child(row1_header)
            .child(row2_headline)
            .child(row3_where_method)
            .child(row4_explain)
            .child(row5_result)
            .when_some(row6_proof, |el, p| el.child(p))
    }

    /// Renders one concrete real-pixel or real-byte [`StegoProofStep`] walkthrough block.
    fn render_deep_search_proof_step(
        &self,
        step: &StegoProofStep,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let title = tr(lang, &step.title_zh, &step.title_en).to_string();
        let detail = tr(lang, &step.detail_zh, &step.detail_en).to_string();
        let footer_opt = format_proof_step_footer(step, lang);

        let mut box_el = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .p(px(7.5))
            .rounded(px(7.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .font(ui_font_semibold())
                    .text_size(px(11.0))
                    .line_height(px(15.0))
                    .text_color(theme.text_primary)
                    .child(title),
            )
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(px(10.5))
                    .line_height(px(14.5))
                    .text_color(theme.text_secondary)
                    .child(detail),
            );

        if !step.bit_samples.is_empty() {
            let mut samples_col = div().flex().flex_col().gap(px(3.5)).w_full().min_w_0();
            samples_col = samples_col.child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(9.5))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child(tr(lang, "真实像素通道", "Pixel Channel")),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(9.5))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child("Bit 7 ··· 0"),
                    ),
            );
            for sample in &step.bit_samples {
                samples_col = samples_col.child(self.render_bit_sample_row(sample, lang, theme));
            }
            box_el = box_el.child(samples_col);
        }

        if let Some(footer) = footer_opt {
            box_el = box_el.child(
                div()
                    .w_full()
                    .min_w_0()
                    .px(px(6.5))
                    .py(px(4.0))
                    .rounded(px(5.0))
                    .bg(theme.success_soft)
                    .border_1()
                    .border_color(theme.success.opacity(0.32))
                    .font(mono_font())
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_size(px(10.5))
                    .line_height(px(14.5))
                    .text_color(theme.success)
                    .child(footer),
            );
        }

        box_el
    }

    /// Renders one real-pixel binary bit-strip row: `(x,y) ch=val` + 8 bit cells (`7..=0`) with
    /// extracted bits highlighted in vivid accent pills.
    fn render_bit_sample_row(
        &self,
        sample: &StegoBitSample,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let ch_label = tr(lang, &sample.channel_label_zh, &sample.channel_label_en);
        let ch_color = match sample.channel_index {
            0 => theme.danger,
            1 => theme.success,
            2 => theme.accent,
            _ => theme.text_secondary,
        };

        let mut bits_strip = div().flex().items_center().gap(px(2.0)).flex_shrink_0();
        for b in (0u8..8).rev() {
            let bit_val = (sample.raw_value >> b) & 1;
            let is_extracted = ((sample.bit_mask >> b) & 1) != 0;
            let mut cell = div()
                .flex()
                .items_center()
                .justify_center()
                .w(px(14.5))
                .h(px(17.0))
                .rounded(px(3.5))
                .font(mono_font())
                .text_size(px(10.0))
                .line_height(px(12.0));

            if is_extracted {
                cell = cell
                    .bg(theme.accent)
                    .font_weight(FontWeight::BOLD)
                    .text_color(theme.text_on_accent);
            } else {
                cell = cell
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .text_color(theme.text_muted);
            }

            bits_strip = bits_strip.child(cell.child(if bit_val != 0 { "1" } else { "0" }));
        }

        div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(4.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(3.0))
                    .flex_shrink_0()
                    .font(mono_font())
                    .text_size(px(10.0))
                    .line_height(px(14.0))
                    .child(
                        div()
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child(format!("({},{})", sample.pixel.0, sample.pixel.1)),
                    )
                    .child(
                        div()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(ch_color)
                            .whitespace_nowrap()
                            .child(ch_label.to_string()),
                    )
                    .child(
                        div()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(format!("={}", sample.raw_value)),
                    ),
            )
            .child(bits_strip)
    }

    /// Forensics Section 3: 5-Color Scanline Filter Distribution + Heatmap Toggle + Scanline Workbench CTA
    fn render_forensics_section_filters(
        &self,
        tab_id: u64,
        raw_filters: &[u8],
        overlay_mode: CanvasOverlayMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let stats = forensics::analyze_scanline_filters(raw_filters);
        let heatmap_active = overlay_mode == CanvasOverlayMode::FilterHeatmap;
        let summary_opt = self
            .scanline_summary
            .as_ref()
            .filter(|s| s.tab_id == tab_id);

        let mut filter_bars = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
        for f in 0u8..5 {
            let count = stats.counts[f as usize];
            let ratio = if stats.total_rows > 0 {
                count as f32 / stats.total_rows as f32
            } else {
                0.0
            };
            let pct = ratio * 100.0;
            let bar_col = filter_hsla(f);

            filter_bars = filter_bars.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .w_full()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .min_w_0()
                                    .child(status_dot(bar_col))
                                    .child(
                                        div()
                                            .text_size(px(11.5))
                                            .text_color(theme.text_primary)
                                            .truncate()
                                            .child(filter_label(f, lang)),
                                    ),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .whitespace_nowrap()
                                    .flex_shrink_0()
                                    .child(format!("{count} ({pct:.1}%)")),
                            ),
                    )
                    .child(
                        div()
                            .w_full()
                            .h(px(5.0))
                            .rounded(px(RADIUS_PILL))
                            .bg(theme.subcard_bg)
                            .overflow_hidden()
                            .when(ratio > 0.0, |el| {
                                el.child(
                                    div()
                                        .h_full()
                                        .w(relative(ratio.clamp(0.02, 1.0)))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(bar_col),
                                )
                            }),
                    ),
            );
        }

        let quick_stats_row = summary_opt.and_then(|s| {
            let show_anom = s.anomalous_count > 0;
            let show_invalid = s.invalid_filter_count > 0;
            let show_pad = s.bit_depth < 8 && s.nonzero_padding_rows > 0;
            if !show_anom && !show_invalid && !show_pad {
                return None;
            }
            let mut pills = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(5.0))
                .w_full();
            if show_anom {
                pills = pills.child(
                    pill_badge(
                        match lang {
                            Lang::Zh => format!("异常行: {}", s.anomalous_count),
                            Lang::En => format!("Anomalous: {}", s.anomalous_count),
                        },
                        theme.warning_soft,
                        theme.warning,
                    )
                    .font(mono_font())
                    .text_size(px(10.5))
                    .px(px(6.5))
                    .py(px(1.5)),
                );
            }
            if show_invalid {
                pills = pills.child(
                    pill_badge(
                        match lang {
                            Lang::Zh => format!("无效滤波: {}", s.invalid_filter_count),
                            Lang::En => format!("Invalid: {}", s.invalid_filter_count),
                        },
                        theme.danger_soft,
                        theme.danger,
                    )
                    .font(mono_font())
                    .text_size(px(10.5))
                    .px(px(6.5))
                    .py(px(1.5)),
                );
            }
            if show_pad {
                pills = pills.child(
                    pill_badge(
                        match lang {
                            Lang::Zh => format!(
                                "{}-bit 填充位异常: {}",
                                s.bit_depth, s.nonzero_padding_rows
                            ),
                            Lang::En => {
                                format!("{}-bit Padding: {}", s.bit_depth, s.nonzero_padding_rows)
                            }
                        },
                        theme.warning_soft,
                        theme.warning,
                    )
                    .font(mono_font())
                    .text_size(px(10.5))
                    .px(px(6.5))
                    .py(px(1.5)),
                );
            }
            Some(pills)
        });

        let rows_meta: SharedString = match lang {
            Lang::Zh => format!("{} 行", stats.total_rows).into(),
            Lang::En => format!("{} rows", stats.total_rows).into(),
        };

        drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "扫描行滤波分布", "Scanline Filters"),
                Some(rows_meta),
                theme,
            ))
            .when_some(quick_stats_row, |el, row| el.child(row))
            .child(filter_bars)
            .child(
                compact_button_with_icon(
                    "exp-for-toggle-heatmap",
                    IconName::Scan,
                    if heatmap_active {
                        tr(lang, "关闭画布滤波热力图", "Disable Filter Heatmap")
                    } else {
                        tr(lang, "画布滤波热力图", "Filter Heatmap Overlay")
                    },
                    ButtonVariant::Secondary,
                    heatmap_active,
                    theme,
                )
                .w_full()
                .h(px(30.0))
                .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            if *hovered {
                                tab.set_hover_preview(HoverPreviewEffect::TempOverlay(
                                    CanvasOverlayMode::FilterHeatmap,
                                ));
                            } else {
                                tab.clear_hover_preview();
                            }
                            cx.notify();
                        }
                    });
                }))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            tab.overlay_mode = if tab.overlay_mode == CanvasOverlayMode::FilterHeatmap
                            {
                                CanvasOverlayMode::Normal
                            } else {
                                tab.clear_stego_spotlight();
                                CanvasOverlayMode::FilterHeatmap
                            };
                            tab.mark_dirty_render();
                            cx.notify();
                        }
                    });
                })),
            )
            .child(
                rounded_button_with_icon(
                    "exp-for-open-scanline-workbench",
                    IconName::Activity,
                    tr(lang, "打开扫描线深度处理工作台", "Open Scanline Workbench"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .h(px(32.0))
                .text_xs()
                .font(ui_font_semibold())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        s.open_scanline_modal();
                        cx.notify();
                    });
                })),
            )
    }

    /// Forensics Section 2: Native 1/2/4/8/16-bit Manual Bit-Plane Explorer, Subtle-Diff & Custom Bit-Mask Playground
    #[allow(clippy::too_many_arguments)]
    fn render_forensics_section_bitplane(
        &self,
        bit_depth: u8,
        overlay_mode: CanvasOverlayMode,
        has_decoded_image: bool,
        custom_lsb_config: &CustomLsbConfig,
        custom_lsb_result: Option<&CustomLsbResult>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let bp_active = matches!(overlay_mode, CanvasOverlayMode::BitPlane { .. });
        let subtle_active = overlay_mode == CanvasOverlayMode::SubtleDiff;
        let max_bit = bit_depth.saturating_sub(1).min(15);
        let cur_ch = self.bit_plane_channel;
        let cur_bit = self.bit_plane_bit.min(max_bit);

        let mut ch_row = div().flex().gap(px(4.0)).w_full();
        for ch in 0u8..5 {
            let active = bp_active && cur_ch == ch;
            ch_row = ch_row.child(
                compact_button(
                    ("exp-bp-ch", ch as u64),
                    bit_plane_channel_short(ch),
                    if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    active,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(26.0))
                .px(px(2.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.activate_bit_plane(ch, this.bit_plane_bit, max_bit, cx);
                })),
            );
        }

        let bit_selector = if bit_depth == 16 {
            let mut low_row = div().flex().gap(px(3.0)).w_full();
            for b in 0u8..8 {
                let active = bp_active && cur_bit == b;
                low_row = low_row.child(
                    compact_button(
                        ("exp-bp-bit", b as u64),
                        format!("{b}"),
                        if active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        },
                        active,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(24.0))
                    .px(px(0.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.activate_bit_plane(this.bit_plane_channel, b, max_bit, cx);
                    })),
                );
            }
            let mut high_row = div().flex().gap(px(3.0)).w_full();
            for b in 8u8..16 {
                let active = bp_active && cur_bit == b;
                high_row = high_row.child(
                    compact_button(
                        ("exp-bp-bit", b as u64),
                        format!("{b}"),
                        if active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        },
                        active,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(24.0))
                    .px(px(0.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.activate_bit_plane(this.bit_plane_channel, b, max_bit, cx);
                    })),
                );
            }
            div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .text_size(px(10.0))
                        .font(ui_font_medium())
                        .text_color(theme.text_muted)
                        .child(tr(lang, "低字节 0..7", "Low Byte 0..7")),
                )
                .child(low_row)
                .child(
                    div()
                        .text_size(px(10.0))
                        .font(ui_font_medium())
                        .text_color(theme.text_muted)
                        .child(tr(lang, "高字节 8..15", "High Byte 8..15")),
                )
                .child(high_row)
        } else {
            let bit_count = bit_depth.clamp(1, 8);
            let mut bit_row = div().flex().gap(px(3.0)).w_full();
            for b in 0u8..bit_count {
                let active = bp_active && cur_bit == b;
                bit_row = bit_row.child(
                    compact_button(
                        ("exp-bp-bit", b as u64),
                        format!("{b}"),
                        if active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        },
                        active,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(25.0))
                    .px(px(0.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.activate_bit_plane(this.bit_plane_channel, b, max_bit, cx);
                    })),
                );
            }
            bit_row
        };

        // 1-click Subtle-Diff Pixel Highlight toggle pill alongside Bit-Plane controls
        let subtle_diff_btn = compact_button_with_icon(
            "exp-for-subtle-diff-toggle",
            IconName::Sparkles,
            if subtle_active {
                tr(lang, "关闭微差像素高亮", "Disable Subtle-Diff")
            } else {
                tr(lang, "微差像素高亮", "Subtle-Diff Highlight")
            },
            ButtonVariant::SoftAccent,
            subtle_active,
            theme,
        )
        .w_full()
        .h(px(28.0))
        .on_click(cx.listener(|this, _, _, cx| {
            this.toggle_overlay_mode(CanvasOverlayMode::SubtleDiff, cx);
        }));

        // Collapsible Custom Bit-Mask Playground sub-block (per-tab state + native 1/2/4/8/16-bit)
        let custom_lsb_block = self.render_forensics_custom_lsb_block(
            bit_depth,
            has_decoded_image,
            custom_lsb_config,
            custom_lsb_result,
            lang,
            theme,
            cx,
        );

        let range_label: SharedString = if max_bit == 0 {
            "Bit 0".into()
        } else {
            format!("Bit 0..{max_bit}").into()
        };

        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(12.0))
                            .text_color(theme.text_secondary)
                            .truncate()
                            .child(tr(lang, "位平面手动探索", "Bit-Plane Explorer")),
                    )
                    .when(bit_depth != 8, |el| {
                        el.child(
                            pill_badge(
                                format!("{bit_depth}-bit"),
                                theme.indigo_soft,
                                theme.indigo,
                            )
                            .font(mono_font())
                            .text_size(px(10.0))
                            .px(px(5.5))
                            .py(px(1.0)),
                        )
                    }),
            )
            .child(if bp_active || subtle_active {
                compact_button(
                    "exp-bp-reset-normal",
                    tr(lang, "恢复原图", "Reset"),
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .h(px(22.0))
                .px(px(6.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            tab.overlay_mode = CanvasOverlayMode::Normal;
                            tab.mark_dirty_render();
                            cx.notify();
                        }
                    });
                }))
                .into_any_element()
            } else {
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(range_label)
                    .into_any_element()
            });

        drawer_section(theme)
            .child(header)
            .child(ch_row)
            .child(bit_selector)
            .child(subtle_diff_btn)
            .child(bento_divider(theme))
            .child(custom_lsb_block)
    }

    /// Collapsible custom bit-mask playground (native 1/2/4/8/16-bit R/G/B/A bit grid, scan order, MSB/LSB, invert).
    #[allow(clippy::too_many_arguments)]
    fn render_forensics_custom_lsb_block(
        &self,
        bit_depth: u8,
        has_decoded_image: bool,
        cfg: &CustomLsbConfig,
        result: Option<&CustomLsbResult>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let open = self.custom_lsb_open;
        let is_16bit = bit_depth == 16;
        let high_byte = is_16bit && self.custom_lsb_high_byte;
        let hover_bg = theme.surface_hover;

        let mask_summary = if is_16bit {
            format!(
                "{:04X}:{:04X}:{:04X}:{:04X}",
                cfg.mask16(0),
                cfg.mask16(1),
                cfg.mask16(2),
                cfg.mask16(3),
            )
        } else {
            format!(
                "{:02X}:{:02X}:{:02X}:{:02X}",
                cfg.channel_masks[0], cfg.channel_masks[1], cfg.channel_masks[2], cfg.channel_masks[3]
            )
        };

        let toggle_row = div()
            .id("exp-custom-lsb-toggle")
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .px(px(4.0))
            .py(px(3.0))
            .rounded(px(6.0))
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg))
            .on_click(cx.listener(|this, _, _, cx| {
                this.custom_lsb_open = !this.custom_lsb_open;
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_1()
                    .min_w_0()
                    .child(icon(
                        if open {
                            IconName::ChevronDown
                        } else {
                            IconName::ChevronRight
                        },
                        13.0,
                        theme.text_muted,
                    ))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.5))
                            .text_color(if open {
                                theme.text_primary
                            } else {
                                theme.text_secondary
                            })
                            .truncate()
                            .child(tr(
                                lang,
                                "自定义位掩码提取 (高级试玩)",
                                "Custom Bit-Mask Playground",
                            )),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(9.5))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(mask_summary),
            );

        if !open {
            return div().w_full().min_w_0().child(toggle_row);
        }

        // For 16-bit PNGs, show a crisp Low Byte (0..7) | High Byte (8..15) bank switcher
        let byte_bank_switcher = is_16bit.then(|| {
            segmented_pill_container(theme)
                .w_full()
                .child(
                    segmented_pill_item(
                        "exp-custom-lsb-bank-low",
                        tr(lang, "低字节 0..7", "Low 0..7"),
                        !high_byte,
                        theme,
                    )
                    .flex_1()
                    .h(px(24.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.custom_lsb_high_byte = false;
                        cx.notify();
                    })),
                )
                .child(
                    segmented_pill_item(
                        "exp-custom-lsb-bank-high",
                        tr(lang, "高字节 8..15", "High 8..15"),
                        high_byte,
                        theme,
                    )
                    .flex_1()
                    .h(px(24.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.custom_lsb_high_byte = true;
                        cx.notify();
                    })),
                )
        });

        // R / G / B / A rows adapted to active bit depth
        const CH_LABELS: [&str; 4] = ["R", "G", "B", "A"];
        let ch_colors = [theme.danger, theme.success, theme.accent, theme.text_secondary];
        let (bit_start, bit_end): (u8, u8) = if is_16bit {
            if high_byte { (8, 16) } else { (0, 8) }
        } else {
            (0, bit_depth.clamp(1, 8))
        };

        let mut bit_grid = div().flex().flex_col().gap(px(4.0)).w_full().min_w_0();
        for ch in 0usize..4 {
            let mut row = div()
                .flex()
                .items_center()
                .gap(px(3.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .w(px(16.0))
                        .flex_shrink_0()
                        .font(mono_font())
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(10.5))
                        .text_color(ch_colors[ch])
                        .child(CH_LABELS[ch]),
                );
            for b in (bit_start..bit_end).rev() {
                let active = cfg.has_bit(ch, b);
                let uid = ((ch as u64) << 5) | (b as u64);
                row = row.child(
                    compact_button(
                        ("exp-custom-lsb-bit", uid),
                        format!("{b}"),
                        if active {
                            ButtonVariant::Primary
                        } else {
                            ButtonVariant::Secondary
                        },
                        active,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(22.0))
                    .px(px(0.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.toggle_custom_lsb_bit(ch, b, cx);
                    })),
                );
            }
            bit_grid = bit_grid.child(row);
        }

        // Scan order selector (xy / yx / xY / Yx)
        const ORDERS: [ZstegScanOrder; 4] = [
            ZstegScanOrder::Xy,
            ZstegScanOrder::Yx,
            ZstegScanOrder::XyBottomUp,
            ZstegScanOrder::YxBottomUp,
        ];
        let mut order_row = div().flex().gap(px(4.0)).w_full().min_w_0();
        for (ix, ord) in ORDERS.iter().enumerate() {
            let ord = *ord;
            let active = cfg.scan_order == ord;
            order_row = order_row.child(
                compact_button(
                    ("exp-custom-lsb-order", ix as u64),
                    ord.short_code(),
                    if active {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    active,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(24.0))
                .px(px(2.0))
                .font(mono_font())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_custom_lsb_order(ord, cx);
                })),
            );
        }

        // MSB / LSB + Invert + Reset controls
        let mode_row = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .child(
                compact_button(
                    "exp-custom-lsb-msb",
                    "MSB",
                    if cfg.msb_first {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    cfg.msb_first,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(24.0))
                .font(mono_font())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_custom_lsb_msb(true, cx);
                })),
            )
            .child(
                compact_button(
                    "exp-custom-lsb-lsb",
                    "LSB",
                    if !cfg.msb_first {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Secondary
                    },
                    !cfg.msb_first,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(24.0))
                .font(mono_font())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_custom_lsb_msb(false, cx);
                })),
            )
            .child(
                compact_button(
                    "exp-custom-lsb-invert",
                    tr(lang, "反转", "Invert"),
                    if cfg.invert {
                        ButtonVariant::SoftAccent
                    } else {
                        ButtonVariant::Secondary
                    },
                    cfg.invert,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(24.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_custom_lsb_invert(cx);
                })),
            )
            .child(
                compact_button(
                    "exp-custom-lsb-reset",
                    tr(lang, "重置", "Reset"),
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .h(px(24.0))
                .px(px(6.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.reset_custom_lsb_config(cx);
                })),
            );

        let any_mask_active =
            cfg.mask16(0) != 0 || cfg.mask16(1) != 0 || cfg.mask16(2) != 0 || cfg.mask16(3) != 0;

        // Live extraction output
        let output_view = if !has_decoded_image {
            div()
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(lang, "当前无已解码像素缓冲", "No decoded pixel buffer"))
        } else if !any_mask_active {
            let max_b = bit_depth.saturating_sub(1).min(15);
            div()
                .text_xs()
                .text_color(theme.text_muted)
                .child(match lang {
                    Lang::Zh => format!("请至少勾选一个通道位（bit 0..{max_b}）"),
                    Lang::En => format!("Select at least one channel bit (0..{max_b})"),
                })
        } else if let Some(res) = result {
            let copy_text = utf8_printable_text(&res.bytes)
                .unwrap_or_else(|| res.ascii_preview.clone());
            let mut box_col = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .p(px(7.0))
                .rounded(px(7.0))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(if res.detected_magic.is_some() {
                    theme.warning.opacity(0.45)
                } else {
                    theme.border_subtle
                })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .child(if let Some(ref magic) = res.detected_magic {
                            pill_badge(magic.clone(), theme.warning_soft, theme.warning)
                                .px(px(6.0))
                                .py(px(1.0))
                        } else {
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_muted)
                                .child(format!("{} B", res.bytes.len()))
                        })
                        .child(
                            compact_button(
                                "exp-custom-lsb-copy",
                                tr(lang, "复制", "Copy"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(21.0))
                            .px(px(7.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.copy_text_with_toast(
                                    copy_text.clone(),
                                    "已复制位掩码提取文本",
                                    "Copied bit-mask text",
                                    cx,
                                );
                            })),
                        ),
                );

            if !res.zip_entries.is_empty() {
                for (z_idx, (ename, ebytes)) in res.zip_entries.iter().enumerate() {
                    let utf8_opt = utf8_printable_text(ebytes);
                    box_col = box_col.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .w_full()
                            .min_w_0()
                            .pl(px(5.0))
                            .border_l_2()
                            .border_color(theme.accent_border)
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_between()
                                    .gap(px(4.0))
                                    .w_full()
                                    .child(
                                        div()
                                            .flex_1()
                                            .min_w_0()
                                            .font(mono_font())
                                            .font_weight(FontWeight::SEMIBOLD)
                                            .text_size(px(10.0))
                                            .text_color(theme.accent)
                                            .truncate()
                                            .child(format!("ZIP: {ename}")),
                                    )
                                    .when_some(utf8_opt.clone(), |row, txt| {
                                        row.child(
                                            compact_button(
                                                ("exp-custom-lsb-zip-copy", z_idx as u64),
                                                tr(lang, "复制", "Copy"),
                                                ButtonVariant::Primary,
                                                false,
                                                theme,
                                            )
                                            .h(px(19.0))
                                            .px(px(5.0))
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                this.copy_text_with_toast(
                                                    txt.clone(),
                                                    "已复制 ZIP 条目文本",
                                                    "Copied ZIP entry text",
                                                    cx,
                                                );
                                            })),
                                        )
                                    }),
                            )
                            .when_some(utf8_opt, |el, txt| {
                                el.child(
                                    div()
                                        .w_full()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .font(mono_font())
                                        .text_size(px(10.5))
                                        .line_height(px(14.0))
                                        .text_color(theme.warning)
                                        .child(truncate_chars(&txt, 200)),
                                )
                            }),
                    );
                }
            }

            box_col
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .overflow_hidden()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(14.5))
                        .text_color(theme.text_primary)
                        .child(if res.ascii_preview.is_empty() {
                            "—".to_string()
                        } else {
                            truncate_chars(&res.ascii_preview, 200)
                        }),
                )
                .child(bento_divider(theme))
                .child(
                    div()
                        .w_full()
                        .min_w_0()
                        .overflow_hidden()
                        .font(mono_font())
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .child(if res.hex_preview.is_empty() {
                            "—".to_string()
                        } else {
                            truncate_chars(&res.hex_preview, 180)
                        }),
                )
        } else {
            div()
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(lang, "正在提取位流...", "Extracting bitstream..."))
        };

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .child(toggle_row)
            .when_some(byte_bank_switcher, |el, sw| el.child(sw))
            .child(bit_grid)
            .child(order_row)
            .child(mode_row)
            .child(output_view)
    }

    /// Forensics Section 4: PNG Spec Diagnostics + Quick Fixes + Direct Hex Modal Jump
    fn render_forensics_section_diagnostics(
        &self,
        doc: &PngDocument,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let issues = &self.cached_diag_issues;
        let errors = issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Error)
            .count();
        let warnings = issues
            .iter()
            .filter(|i| i.severity == ValidationSeverity::Warning)
            .count();

        let bad_sig = !doc.signature_valid;
        let bad_crcs = doc.chunks.iter().filter(|c| !c.crc_valid).count();

        let meta: SharedString = if errors == 0 && warnings == 0 {
            tr(lang, "规范通过", "Valid").into()
        } else {
            format!("{errors}E · {warnings}W").into()
        };

        let mut issue_list = div().flex().flex_col().w_full().min_w_0();
        if issues.is_empty() {
            issue_list = issue_list.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .w_full()
                    .child(icon(IconName::Check, 13.0, theme.success))
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .text_xs()
                            .text_color(theme.text_secondary)
                            .child(tr(
                                lang,
                                "文件签名、块序与全部 CRC 符合 PNG 规范",
                                "Signature, chunk order, and all CRCs are valid",
                            )),
                    ),
            );
        } else {
            let total = issues.len();
            for (idx, issue) in issues.iter().enumerate() {
                let (sev_bg, sev_fg, sev_icon) = match issue.severity {
                    ValidationSeverity::Error => (theme.danger_soft, theme.danger, IconName::X),
                    ValidationSeverity::Warning => (
                        theme.warning_soft,
                        theme.warning,
                        IconName::AlertTriangle,
                    ),
                    ValidationSeverity::Info => (theme.info_soft, theme.info, IconName::Info),
                };
                let target_chunk_idx = issue
                    .chunk_id
                    .and_then(|cid| doc.chunk_index_by_id(cid));
                let chunk_type_opt = target_chunk_idx
                    .and_then(|cidx| doc.chunks.get(cidx))
                    .map(|c| c.chunk_type);
                let hover_bg = theme.surface_hover;
                let is_last = idx + 1 == total;

                issue_list = issue_list.child(
                    div()
                        .id(("exp-diag-issue", idx as u64))
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .w_full()
                        .min_w_0()
                        .px(px(4.0))
                        .py(px(7.0))
                        .rounded(px(6.0))
                        .when(!is_last, |el| {
                            el.border_b_1().border_color(theme.border_subtle)
                        })
                        .when(target_chunk_idx.is_some(), |el| {
                            el.cursor_pointer().hover(move |s| s.bg(hover_bg))
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if let Some(cidx) = target_chunk_idx {
                                this.store.update(cx, |s, cx| {
                                    s.open_chunk_hex_at(cidx, 0);
                                    cx.notify();
                                });
                            }
                        }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .justify_center()
                                        .size(px(18.0))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(sev_bg)
                                        .flex_shrink_0()
                                        .child(icon(sev_icon, 11.0, sev_fg)),
                                )
                                .when_some(chunk_type_opt, |el, ct| {
                                    el.child(chunk_tag_pill(&ct, theme))
                                })
                                .child(
                                    div()
                                        .flex_1()
                                        .min_w_0()
                                        .font(mono_font())
                                        .text_size(px(10.5))
                                        .text_color(sev_fg)
                                        .truncate()
                                        .child(issue.code.clone()),
                                )
                                .when(target_chunk_idx.is_some(), |el| {
                                    el.child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(theme.accent)
                                            .whitespace_nowrap()
                                            .flex_shrink_0()
                                            .child(tr(lang, "跳至 Hex", "Hex")),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .w_full()
                                .min_w_0()
                                .pl(px(23.0))
                                .text_size(px(11.5))
                                .line_height(px(15.5))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, &issue.message_zh, &issue.message_en).to_string()),
                        ),
                );
            }
        }

        drawer_section_last()
            .child(drawer_section_header(
                tr(lang, "PNG 规范诊断", "Spec Diagnostics"),
                Some(meta),
                theme,
            ))
            .when(bad_sig || bad_crcs > 0, |el| {
                el.child(
                    div()
                        .flex()
                        .gap(px(6.0))
                        .w_full()
                        .when(bad_sig, |row| {
                            row.child(
                                compact_button(
                                    "exp-diag-fix-sig",
                                    tr(lang, "修复签名", "Fix Signature"),
                                    ButtonVariant::Danger,
                                    false,
                                    theme,
                                )
                                .flex_1()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            next.fix_signature();
                                            tab.push_edit(
                                                tr(lang, "修复 PNG 文件头签名", "Fix PNG signature"),
                                                next,
                                            );
                                            s.prefs.show_toast(
                                                ToastLevel::Success,
                                                tr(
                                                    lang,
                                                    "已修复标准 8 字节 PNG 文件头签名",
                                                    "Restored standard 8-byte PNG signature",
                                                ),
                                            );
                                            cx.notify();
                                        }
                                    });
                                })),
                            )
                        })
                        .when(bad_crcs > 0, |row| {
                            row.child(
                                compact_button(
                                    "exp-diag-fix-crcs",
                                    tr(lang, "重算全部 CRC", "Recalc All CRCs"),
                                    ButtonVariant::Success,
                                    false,
                                    theme,
                                )
                                .flex_1()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            let fixed = next.recalc_all_crcs();
                                            if fixed > 0 {
                                                tab.push_edit(
                                                    tr(lang, "重算全部 CRC", "Recalc all CRCs"),
                                                    next,
                                                );
                                                s.prefs.show_toast(
                                                    ToastLevel::Success,
                                                    match lang {
                                                        Lang::Zh => format!("已修复 {fixed} 个 CRC"),
                                                        Lang::En => format!("Repaired {fixed} CRCs"),
                                                    },
                                                );
                                                cx.notify();
                                            }
                                        }
                                    });
                                })),
                            )
                        }),
                )
            })
            .child(issue_list)
    }

    // -----------------------------------------------------------------------
    // Actions & Renderer: Dedicated ToolRailTab::AiDetect Authenticity Drawer
    // -----------------------------------------------------------------------

    /// Requests a background ONNX neural inference pass via `PendingAppAction` whenever
    /// `AiDetect` is open, runtime + selected model are installed, no inference is currently
    /// running, and the tab's `authenticity_cache.neural_config_key` differs from the active config.
    fn maybe_trigger_onnx_inference(&mut self, cx: &mut Context<Self>) {
        let should_request = {
            let store = self.store.read(cx);
            if store.prefs.active_rail_tab != ToolRailTab::AiDetect {
                return;
            }
            if matches!(
                store.prefs.ai_model_download_state,
                AiModelDownloadState::Downloading { .. }
            ) {
                return;
            }
            if store
                .pending_app_actions
                .contains(&PendingAppAction::RunAuthenticityOnnxInference)
            {
                return;
            }
            let preset = store.prefs.ai_model_preset;
            let custom_path = store.prefs.ai_custom_model_path.as_deref();
            if !onnx_ai::is_runtime_installed() || !onnx_ai::is_model_installed(preset, custom_path)
            {
                return;
            }
            let desired_key = store.prefs.ai_neural_config_key();
            store.active_tab().is_some_and(|tab| {
                tab.mod_decode.is_some()
                    && tab.authenticity_cache.as_ref().is_some_and(|cache| {
                        !cache.neural_running && cache.neural_config_key != desired_key
                    })
            })
        };

        if should_request {
            self.store.update(cx, |store, cx| {
                store.request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
                cx.notify();
            });
        }
    }

    fn start_onnx_model_download(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if matches!(
                store.prefs.ai_model_download_state,
                AiModelDownloadState::Downloading { .. }
            ) {
                return;
            }
            store.request_app_action(PendingAppAction::DownloadAuthenticityOnnxModel);
            cx.notify();
        });
    }

    fn select_ai_model_preset(&mut self, preset: AiModelPreset, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if store.prefs.ai_model_preset != preset {
                store.prefs.ai_model_preset = preset;
                if matches!(
                    store.prefs.ai_model_download_state,
                    AiModelDownloadState::Error(_)
                ) {
                    store.prefs.ai_model_download_state = AiModelDownloadState::Idle;
                }
                store.persist_prefs();
                store.request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
                cx.notify();
            }
        });
    }

    fn toggle_ai_cn_mirror(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.prefs.ai_use_cn_mirror = !store.prefs.ai_use_cn_mirror;
            store.persist_prefs();
            cx.notify();
        });
    }

    fn toggle_ai_tta(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.prefs.ai_tta_enabled = !store.prefs.ai_tta_enabled;
            store.persist_prefs();
            store.request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
            cx.notify();
        });
    }

    fn set_ai_custom_logit_index(&mut self, index: usize, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if store.prefs.ai_custom_logit_index != index {
                store.prefs.ai_custom_logit_index = index;
                store.persist_prefs();
                store.request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
                cx.notify();
            }
        });
    }

    fn pick_custom_onnx_model(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.request_app_action(PendingAppAction::PickCustomOnnxModel);
            cx.notify();
        });
    }

    fn delete_cached_onnx_model(&mut self, preset: AiModelPreset, cx: &mut Context<Self>) {
        let res = onnx_ai::delete_cached_model(preset);
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            match res {
                Ok(()) => {
                    for tab in &mut store.tabs {
                        tab.authenticity_cache = None;
                        tab.ai_detect_cache = None;
                    }
                    let _ = store.ensure_authenticity_report();
                    store.prefs.show_toast(
                        ToastLevel::Info,
                        tr(
                            lang,
                            "已移除本地模型缓存，恢复纯传统统计特征检测",
                            "Removed cached model; reverted to heuristic detection",
                        ),
                    );
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => format!("移除模型缓存失败：{err}"),
                        Lang::En => format!("Failed to remove cached model: {err}"),
                    };
                    store.prefs.show_toast(ToastLevel::Error, msg);
                }
            }
            cx.notify();
        });
    }

    fn retry_onnx_inference(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if let Some(cache) = tab.authenticity_cache.as_mut() {
                    cache.neural_config_key.clear();
                    cache.neural_error = None;
                }
                if let Some(cache) = tab.ai_detect_cache.as_mut() {
                    cache.neural_config_key = None;
                    cache.neural_error = None;
                }
            }
            store.request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
            cx.notify();
        });
    }

    fn run_multi_model_ensemble(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if let Some(cache) = tab.authenticity_cache.as_mut() {
                    cache.ensemble_error = None;
                }
            }
            store.request_app_action(PendingAppAction::RunMultiModelEnsemble);
            cx.notify();
        });
    }

    fn download_recommended_ensemble_bundle(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.request_app_action(PendingAppAction::DownloadRecommendedEnsembleBundle);
            cx.notify();
        });
    }

    fn enable_neural_local_overlay(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.set_forensic_overlay(ForensicCanvasOverlay::NeuralLocal);
            cx.notify();
        });
    }

    fn select_authenticity_subtab(&mut self, subtab: AuthenticitySubTab, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.authenticity_subtab != subtab {
                    tab.authenticity_subtab = subtab;
                    cx.notify();
                }
            }
        });
    }

    fn open_authenticity_workbench(&mut self, tab: AuthenticityModalTab, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.open_authenticity_modal(tab);
            cx.notify();
        });
    }

    fn request_pending_action(&mut self, action: PendingAppAction, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.request_app_action(action);
            cx.notify();
        });
    }

    fn toggle_forensic_overlay(&mut self, mode: ForensicCanvasOverlay, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.toggle_forensic_overlay(mode);
            cx.notify();
        });
    }

    fn clear_forensic_overlay(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.set_forensic_overlay(ForensicCanvasOverlay::None);
            cx.notify();
        });
    }

    fn set_ela_params_action(&mut self, quality: u8, scale: f32, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.set_ela_params(quality, scale);
            cx.notify();
        });
    }

    fn handle_pillar_click(&mut self, pillar_id: &str, cx: &mut Context<Self>) {
        match pillar_id {
            "magic_format" | "metadata_codec" | "c2pa_iptc" => {
                self.open_authenticity_workbench(AuthenticityModalTab::MetadataAndC2pa, cx);
            }
            "ai_watermark" => {
                self.select_authenticity_subtab(AuthenticitySubTab::AiModels, cx);
            }
            "local_tamper" => {
                self.select_authenticity_subtab(AuthenticitySubTab::TamperCanvas, cx);
            }
            "timeline_path" | "provenance_chain" => {
                self.select_authenticity_subtab(AuthenticitySubTab::Provenance, cx);
            }
            "cross_check" => {
                self.open_authenticity_workbench(AuthenticityModalTab::ContradictionsAndTamper, cx);
            }
            _ => {
                self.open_authenticity_workbench(AuthenticityModalTab::ChainAndTimeline, cx);
            }
        }
    }

    fn convert_active_tab_to_png_action(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Err(err) = store.convert_active_tab_to_png() {
                store.prefs.show_toast(ToastLevel::Error, err);
            }
            cx.notify();
        });
    }

    fn reanalyze_ai_detect(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            store.recompute_authenticity_report();
            store.request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
            store.prefs.show_toast(
                ToastLevel::Info,
                tr(lang, "已完成重新取证检测", "Forensic re-analysis complete"),
            );
            cx.notify();
        });
    }

    fn toggle_ai_details_expanded(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(cache) = store
                .active_tab_mut()
                .and_then(|tab| tab.ai_detect_cache.as_mut())
            {
                cache.details_expanded = !cache.details_expanded;
                cx.notify();
            }
        });
    }

    fn toggle_ai_strip_stealth_alpha(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(cache) = store
                .active_tab_mut()
                .and_then(|tab| tab.ai_detect_cache.as_mut())
            {
                cache.strip_stealth_alpha = !cache.strip_stealth_alpha;
                cx.notify();
            }
        });
    }

    fn strip_ai_traces_action(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let strip_stealth = tab
                .ai_detect_cache
                .as_ref()
                .is_none_or(|c| c.strip_stealth_alpha);

            match ai_detect::strip_all_ai_traces(&tab.doc, strip_stealth) {
                Ok((cleaned, summary)) => {
                    let total_chunks = summary
                        .removed_text_chunks
                        .saturating_add(summary.removed_cabx_chunks);
                    if (total_chunks == 0 && summary.cleared_stealth_pixels == 0)
                        || cleaned == tab.doc
                    {
                        store.prefs.show_toast(
                            ToastLevel::Info,
                            tr(
                                lang,
                                "当前文件没有可清除的 AI 元数据块或隐形水印",
                                "No removable AI metadata chunks or stealth watermark found",
                            ),
                        );
                        cx.notify();
                        return;
                    }

                    tab.clear_hover_preview();
                    tab.push_edit(
                        tr(lang, "一键清除 AI 标识", "Strip AI Traces"),
                        cleaned,
                    );

                    let pixels = summary.cleared_stealth_pixels;
                    let msg = match lang {
                        Lang::Zh => {
                            if total_chunks > 0 && pixels > 0 {
                                format!(
                                    "已清除 {total_chunks} 个 AI 块 / {pixels} 个隐形水印像素"
                                )
                            } else if total_chunks > 0 {
                                format!(
                                    "已清除 {total_chunks} 个 AI 块（节省 {}）",
                                    format_bytes(summary.bytes_saved)
                                )
                            } else {
                                format!("已清除 {pixels} 个隐形水印像素")
                            }
                        }
                        Lang::En => {
                            if total_chunks > 0 && pixels > 0 {
                                format!(
                                    "Stripped {total_chunks} AI chunk(s) and {pixels} stealth pixel(s)"
                                )
                            } else if total_chunks > 0 {
                                format!(
                                    "Stripped {total_chunks} AI chunk(s) (saved {})",
                                    format_bytes(summary.bytes_saved)
                                )
                            } else {
                                format!("Cleared {pixels} stealth watermark pixel(s)")
                            }
                        }
                    };
                    store.prefs.show_toast(ToastLevel::Success, msg);
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => format!("清除 AI 标识失败：{err}"),
                        Lang::En => format!("Failed to strip AI traces: {err}"),
                    };
                    store.prefs.show_toast(ToastLevel::Error, msg);
                }
            }
            cx.notify();
        });
    }

    fn render_ai_score_bar(
        &self,
        label: &'static str,
        score: f32,
        theme: &ThemeColors,
    ) -> Div {
        let clamped = score.clamp(0.0, 100.0);
        let fill_col = ai_score_bar_color(clamped, theme);
        let frac = (clamped / 100.0).clamp(0.0, 1.0);

        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(15.0))
                            .text_color(theme.text_secondary)
                            .min_w_0()
                            .truncate()
                            .child(label),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(11.0))
                            .text_color(fill_col)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(format!("{clamped:.0}")),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(4.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.track_bg)
                    .overflow_hidden()
                    .child(
                        div()
                            .h_full()
                            .w(relative(frac))
                            .rounded(px(RADIUS_PILL))
                            .bg(fill_col),
                    ),
            )
    }

    fn render_ai_evidence_row(
        &self,
        row_idx: usize,
        item: &AiEvidenceItem,
        highlighted: bool,
        is_png: bool,
        lang_and_theme: (Lang, &ThemeColors),
        cx: &mut Context<Self>,
    ) -> Div {
        let (lang, theme) = lang_and_theme;
        let (strength_label, badge_bg, badge_fg) =
            ai_strength_badge(item.strength, lang, theme);
        let title = match lang {
            Lang::Zh => item.title_zh.clone(),
            Lang::En => item.title_en.clone(),
        };
        let detail = match lang {
            Lang::Zh => item.detail_zh.clone(),
            Lang::En => item.detail_en.clone(),
        };
        let explain = match lang {
            Lang::Zh => item.explain_zh.clone(),
            Lang::En => item.explain_en.clone(),
        };
        let chunk_idx_opt = if is_png { item.chunk_index } else { None };

        let border_col = if highlighted {
            badge_fg.opacity(if theme.is_dark { 0.35 } else { 0.24 })
        } else {
            theme.border_subtle
        };

        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(border_col)
            .child(
                div()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .min_w_0()
                            .flex_1()
                            .child(title),
                    )
                    .child(
                        pill_badge(strength_label, badge_bg, badge_fg)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            )
            .when(!detail.is_empty(), |el| {
                el.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(15.0))
                        .text_color(theme.text_secondary)
                        .w_full()
                        .min_w_0()
                        .child(detail),
                )
            })
            .when(!explain.is_empty(), |el| {
                el.child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.5))
                        .text_color(theme.text_muted)
                        .w_full()
                        .min_w_0()
                        .child(explain),
                )
            })
            .when_some(chunk_idx_opt, |el, chunk_idx| {
                el.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_end()
                        .w_full()
                        .pt(px(2.0))
                        .child(
                            compact_button_with_icon(
                                ("v2-ai-ev-chunk", row_idx as u64),
                                IconName::Code,
                                tr(lang, "查看原块", "View Chunk"),
                                ButtonVariant::Ghost,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(7.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.jump_to_chunk_in_hex(&[chunk_idx], None, cx);
                            })),
                        ),
                )
            })
    }

    fn render_ai_copyable_text_box(
        &self,
        id_and_title: (&'static str, &'static str),
        full_text: String,
        max_preview_chars: usize,
        copy_toast: (&'static str, &'static str),
        lang_and_theme: (Lang, &ThemeColors),
        cx: &mut Context<Self>,
    ) -> Div {
        let (id_prefix, title) = id_and_title;
        let (lang, theme) = lang_and_theme;
        let preview = truncate_chars(&full_text, max_preview_chars);
        let copy_val = full_text;
        let (copy_toast_zh, copy_toast_en) = copy_toast;
        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .min_w_0()
                            .truncate()
                            .child(title),
                    )
                    .child(
                        compact_button_with_icon(
                            id_prefix,
                            IconName::FileText,
                            tr(lang, "复制", "Copy"),
                            ButtonVariant::Ghost,
                            false,
                            theme,
                        )
                        .h(px(21.0))
                        .px(px(6.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.copy_text_with_toast(
                                copy_val.clone(),
                                copy_toast_zh,
                                copy_toast_en,
                                cx,
                            );
                        })),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .px(px(8.0))
                    .py(px(6.0))
                    .rounded(px(7.0))
                    .bg(theme.input_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .font(mono_font())
                    .text_size(px(10.5))
                    .line_height(px(15.0))
                    .text_color(theme.text_primary)
                    .child(preview),
            )
    }

    fn render_ai_details_section(
        &self,
        report: &AiDetectionReport,
        expanded: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let hover_bg = theme.surface_hover;
        let mut detail_count = 0usize;
        if report.ai_metadata.is_some() {
            detail_count += 1;
        }
        if report.c2pa.is_some() {
            detail_count += 1;
        }
        if report.national_aigc.is_some() {
            detail_count += 1;
        }
        if report.stealth_watermark.is_some() {
            detail_count += 1;
        }

        let toggle_header = div()
            .id("v2-ai-details-toggle")
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .min_w_0()
            .px(px(6.0))
            .py(px(5.0))
            .rounded(px(7.0))
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg))
            .on_click(cx.listener(|this, _, _, cx| {
                this.toggle_ai_details_expanded(cx);
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .min_w_0()
                    .flex_1()
                    .child(icon(
                        if expanded {
                            IconName::ChevronDown
                        } else {
                            IconName::ChevronRight
                        },
                        13.0,
                        theme.text_muted,
                    ))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(12.0))
                            .text_color(theme.text_secondary)
                            .min_w_0()
                            .truncate()
                            .child(tr(
                                lang,
                                "参数 / C2PA / 隐形水印详情",
                                "Prompt / C2PA / Watermark Details",
                            )),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(match lang {
                        Lang::Zh => format!("{detail_count} 项"),
                        Lang::En => format!("{detail_count} src"),
                    }),
            );

        let mut sec = drawer_section(theme).child(toggle_header);
        if !expanded {
            return sec;
        }

        let mut body = div().flex().flex_col().gap(px(10.0)).w_full().min_w_0();

        if let Some(ref ai) = report.ai_metadata {
            let param_pairs: [(&str, Option<&String>); 7] = [
                (tr(lang, "模型", "Model"), ai.model.as_ref()),
                (tr(lang, "采样器", "Sampler"), ai.sampler.as_ref()),
                (tr(lang, "步数", "Steps"), ai.steps.as_ref()),
                ("CFG", ai.cfg_scale.as_ref()),
                (tr(lang, "种子", "Seed"), ai.seed.as_ref()),
                (tr(lang, "尺寸", "Size"), ai.size.as_ref()),
                (tr(lang, "软件", "Software"), ai.software.as_ref()),
            ];

            let mut param_wrap = div().flex().flex_wrap().gap(px(4.0)).w_full();
            let mut has_params = false;
            for (k, v_opt) in param_pairs {
                if let Some(v) = v_opt.filter(|s| !s.trim().is_empty()) {
                    has_params = true;
                    param_wrap = param_wrap.child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .px(px(7.0))
                            .py(px(2.5))
                            .rounded(px(6.0))
                            .bg(theme.subcard_bg)
                            .border_1()
                            .border_color(theme.border_subtle)
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(theme.text_muted)
                                    .whitespace_nowrap()
                                    .child(k),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .text_color(theme.text_primary)
                                    .whitespace_nowrap()
                                    .child(truncate_chars(v, 28)),
                            ),
                    );
                }
            }

            if has_params {
                body = body.child(param_wrap);
            }

            if let Some(pos) = ai.positive_prompt.as_ref().filter(|s| !s.trim().is_empty()) {
                body = body.child(self.render_ai_copyable_text_box(
                    ("v2-ai-copy-pos", tr(lang, "正向提示词", "Positive Prompt")),
                    pos.clone(),
                    420,
                    ("已复制正向提示词", "Copied positive prompt"),
                    (lang, theme),
                    cx,
                ));
            }

            if let Some(neg) = ai.negative_prompt.as_ref().filter(|s| !s.trim().is_empty()) {
                body = body.child(self.render_ai_copyable_text_box(
                    ("v2-ai-copy-neg", tr(lang, "负向提示词", "Negative Prompt")),
                    neg.clone(),
                    320,
                    ("已复制负向提示词", "Copied negative prompt"),
                    (lang, theme),
                    cx,
                ));
            }

            if let Some(workflow) = ai
                .comfy_workflow_json
                .as_ref()
                .or(ai.comfy_prompt_json.as_ref())
                .filter(|s| !s.trim().is_empty())
            {
                body = body.child(self.render_ai_copyable_text_box(
                    (
                        "v2-ai-copy-comfy",
                        tr(lang, "ComfyUI 工作流 JSON", "ComfyUI Workflow JSON"),
                    ),
                    workflow.clone(),
                    360,
                    ("已复制 ComfyUI JSON", "Copied ComfyUI JSON"),
                    (lang, theme),
                    cx,
                ));
            }
        }

        if let Some(ref c2pa) = report.c2pa {
            let mut tags = div().flex().flex_wrap().gap(px(4.0)).w_full();
            if c2pa.has_cabx_chunk {
                tags = tags.child(
                    pill_badge("caBX", theme.indigo_soft, theme.indigo)
                        .px(px(6.0))
                        .py(px(1.5)),
                );
            }
            if c2pa.has_xmp_c2pa {
                tags = tags.child(
                    pill_badge("XMP C2PA", theme.info_soft, theme.info)
                        .px(px(6.0))
                        .py(px(1.5)),
                );
            }
            if let Some(ref gen) = c2pa.claim_generator {
                tags = tags.child(
                    pill_badge(gen.clone(), theme.subcard_bg, theme.text_primary)
                        .px(px(7.0))
                        .py(px(1.5)),
                );
            }
            if let Some(ref dst) = c2pa.digital_source_type {
                tags = tags.child(
                    pill_badge(dst.clone(), theme.warning_soft, theme.warning)
                        .px(px(7.0))
                        .py(px(1.5)),
                );
            }

            let mut c2pa_block = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.text_primary)
                        .child(tr(lang, "C2PA 内容凭证", "C2PA Content Credentials")),
                )
                .child(tags);

            if !c2pa.snippet.trim().is_empty() {
                c2pa_block = c2pa_block.child(self.render_ai_copyable_text_box(
                    ("v2-ai-copy-c2pa", tr(lang, "凭证摘录", "Credential Snippet")),
                    c2pa.snippet.clone(),
                    320,
                    ("已复制 C2PA 凭证摘录", "Copied C2PA snippet"),
                    (lang, theme),
                    cx,
                ));
            }
            body = body.child(c2pa_block);
        }

        if let Some(ref aigc) = report.national_aigc {
            let mut pills = div().flex().flex_wrap().gap(px(4.0)).w_full();
            if let Some(ref label) = aigc.label {
                pills = pills.child(
                    pill_badge(format!("Label: {label}"), theme.indigo_soft, theme.indigo)
                        .px(px(6.0))
                        .py(px(1.5)),
                );
            }
            if let Some(ref prod) = aigc.content_producer {
                pills = pills.child(
                    pill_badge(
                        truncate_chars(prod, 28),
                        theme.subcard_bg,
                        theme.text_primary,
                    )
                    .px(px(6.0))
                    .py(px(1.5)),
                );
            }
            if let Some(ref pid) = aigc.produce_id {
                pills = pills.child(
                    pill_badge(
                        format!("ID: {}", truncate_chars(pid, 20)),
                        theme.slate_badge_bg,
                        theme.slate_badge_fg,
                    )
                    .px(px(6.0))
                    .py(px(1.5)),
                );
            }

            let aigc_block = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.text_primary)
                        .child(tr(lang, "国标 AIGC 标识", "National Standard AIGC")),
                )
                .child(pills)
                .child(self.render_ai_copyable_text_box(
                    ("v2-ai-copy-aigc", tr(lang, "AIGC 原始 JSON", "Raw AIGC JSON")),
                    aigc.raw_json.clone(),
                    360,
                    ("已复制国标 AIGC JSON", "Copied National AIGC JSON"),
                    (lang, theme),
                    cx,
                ));
            body = body.child(aigc_block);
        }

        if let Some(ref stealth) = report.stealth_watermark {
            let ch_label = if stealth.alpha_channel {
                tr(lang, "Alpha 通道", "Alpha Channel")
            } else {
                tr(lang, "RGB 通道", "RGB Channels")
            };
            let comp_label = if stealth.compressed {
                "GZIP"
            } else {
                tr(lang, "明文", "Plain")
            };
            let meta_pills = div()
                .flex()
                .flex_wrap()
                .gap(px(4.0))
                .w_full()
                .child(
                    pill_badge(stealth.mode.clone(), theme.danger_soft, theme.danger)
                        .px(px(6.0))
                        .py(px(1.5)),
                )
                .child(
                    pill_badge(ch_label, theme.subcard_bg, theme.text_primary)
                        .px(px(6.0))
                        .py(px(1.5)),
                )
                .child(
                    pill_badge(
                        format!("{comp_label} · {}", format_bytes(stealth.payload_bytes)),
                        theme.slate_badge_bg,
                        theme.slate_badge_fg,
                    )
                    .px(px(6.0))
                    .py(px(1.5)),
                );

            let stealth_block = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.text_primary)
                        .child(tr(
                            lang,
                            "Stealth 隐形水印载荷",
                            "Stealth PNGInfo Watermark",
                        )),
                )
                .child(meta_pills)
                .child(self.render_ai_copyable_text_box(
                    ("v2-ai-copy-stealth", tr(lang, "解码载荷文本", "Decoded Payload")),
                    stealth.decoded_text.clone(),
                    420,
                    ("已复制隐形水印文本", "Copied Stealth watermark payload"),
                    (lang, theme),
                    cx,
                ));
            body = body.child(stealth_block);
        }

        sec = sec.child(body);
        sec
    }

    /// Renders a calm V2 notice card in PNG-only drawers (`Forensics`, `Repair`) when a generic
    /// non-PNG image tab is active.
    fn render_non_png_notice_card(
        &self,
        source_format: ImageSourceFormat,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let fmt_label = source_format.label();
        let headline = match lang {
            Lang::Zh => format!("当前打开的是 {fmt_label} 通用图像（只读检测模式）"),
            Lang::En => format!("{fmt_label} Generic Image (Read-Only Analysis Mode)"),
        };
        let description = tr(
            lang,
            "当前面板用于 PNG 数据块修复与位平面隐写取证。此图像完整支持 AI 识别与图像相似度对比，也可一键转为无损 PNG 标签页进行深度编辑。",
            "This panel is for PNG chunk repair and bit-plane forensics. Full AI detection and image similarity comparison are available, or convert to a lossless PNG tab to edit.",
        );
        let supported_line = tr(
            lang,
            "完整支持 AI 识别与图像相似度对比",
            "Full support for AI detection and image similarity comparison",
        );

        drawer_section_last().pt(px(20.0)).child(
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(12.0))
                .w_full()
                .min_w_0()
                .px(px(14.0))
                .py(px(18.0))
                .rounded(px(12.0))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border_subtle)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(38.0))
                        .rounded(px(10.0))
                        .bg(theme.indigo_soft)
                        .child(icon(IconName::Image, 18.0, theme.indigo)),
                )
                .child(
                    pill_badge(
                        format!("{fmt_label} · {}", tr(lang, "通用图像", "Generic Image")),
                        theme.indigo_soft,
                        theme.indigo,
                    )
                    .px(px(8.0))
                    .py(px(2.5)),
                )
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(13.0))
                        .line_height(px(18.5))
                        .text_color(theme.text_primary)
                        .text_center()
                        .w_full()
                        .child(headline),
                )
                .child(
                    div()
                        .text_xs()
                        .line_height(px(17.5))
                        .text_color(theme.text_secondary)
                        .text_center()
                        .w_full()
                        .child(description),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .px(px(9.0))
                        .py(px(6.0))
                        .rounded(px(8.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .child(icon(IconName::CheckCircle, 12.5, theme.success))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(theme.text_secondary)
                                .flex_1()
                                .min_w_0()
                                .child(supported_line),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(7.0))
                        .w_full()
                        .min_w_0()
                        .pt(px(4.0))
                        .child(
                            rounded_button_with_icon(
                                "v2-expert-non-png-go-ai",
                                IconName::Cpu,
                                tr(lang, "前往 AI 识别", "Open AI Detection"),
                                ButtonVariant::Primary,
                                false,
                                theme,
                            )
                            .w_full()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |store, cx| {
                                    store.open_rail_tab(ToolRailTab::AiDetect);
                                    cx.notify();
                                });
                            })),
                        )
                        .child(
                            rounded_button_with_icon(
                                "v2-expert-non-png-convert",
                                IconName::RefreshCw,
                                tr(lang, "转为 PNG 标签页编辑", "Convert to PNG Tab"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .w_full()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.convert_active_tab_to_png_action(cx);
                            })),
                        ),
                ),
        )
    }

    /// Renders a compact 3-class (`Artificial` / `Deepfake` / `Real`) proportional strip for a
    /// multi-class detector inside a 340-360px drawer card.
    fn render_three_class_mini_bar(
        &self,
        tc: ThreeClassProbs,
        is_face_crop: bool,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let art = tc.artificial.clamp(0.0, 1.0);
        let df = tc.deepfake.clamp(0.0, 1.0);
        let real = tc.real.clamp(0.0, 1.0);
        let total = (art + df + real).max(0.0001);
        let art_w = (art / total).clamp(0.0, 1.0);
        let df_w = (df / total).clamp(0.0, 1.0);
        let real_w = (1.0 - art_w - df_w).max(0.0);

        let scope_label = if is_face_crop {
            tr(lang, "人脸三分类", "Face 3-Class")
        } else {
            tr(lang, "整图三分类", "Global 3-Class")
        };

        let summary_text = match lang {
            Lang::Zh => format!(
                "纯AI {:.0}% · 换脸 {:.0}% · 实拍 {:.0}%",
                art * 100.0,
                df * 100.0,
                real * 100.0
            ),
            Lang::En => format!(
                "AI {:.0}% · Swap {:.0}% · Real {:.0}%",
                art * 100.0,
                df * 100.0,
                real * 100.0
            ),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(3.5))
            .w_full()
            .min_w_0()
            .px(px(7.0))
            .py(px(5.0))
            .rounded(px(6.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(9.5))
                            .line_height(px(13.0))
                            .text_color(theme.indigo)
                            .whitespace_nowrap()
                            .child(scope_label),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(9.5))
                            .line_height(px(13.0))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(summary_text),
                    ),
            )
            .child(
                div()
                    .flex()
                    .w_full()
                    .h(px(4.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.track_bg)
                    .overflow_hidden()
                    .when(art_w > 0.005, |bar| {
                        bar.child(div().h_full().w(relative(art_w)).bg(theme.indigo))
                    })
                    .when(df_w > 0.005, |bar| {
                        bar.child(div().h_full().w(relative(df_w)).bg(theme.danger))
                    })
                    .when(real_w > 0.005, |bar| {
                        bar.child(div().h_full().w(relative(real_w)).bg(theme.success))
                    }),
            )
    }

    /// Renders a single transparent per-model data card inside the 340-360px drawer without clipping.
    fn render_per_model_ensemble_card(
        &self,
        entry: &PerModelEnsembleEntry,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let verdict_pill_bg = theme.slate_badge_bg;
        let verdict_pill_fg = theme.slate_badge_fg;
        let verdict_pill_short = match lang {
            Lang::Zh => format!("全图分数 {:.0}%", entry.global_ai_prob * 100.0),
            Lang::En => format!("Global {:.0}%", entry.global_ai_prob * 100.0),
        };

        let specialty_text = match lang {
            Lang::Zh => entry.specialty_zh.as_str(),
            Lang::En => entry.specialty_en.as_str(),
        };
        let verdict_detail = match lang {
            Lang::Zh => entry.verdict_zh.as_str(),
            Lang::En => entry.verdict_en.as_str(),
        };

        let metric_chip = |label: &'static str, val: String, val_col: Hsla| {
            div()
                .flex()
                .items_center()
                .gap(px(3.0))
                .whitespace_nowrap()
                .child(
                    div()
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .child(label),
                )
                .child(
                    div()
                        .font(mono_font())
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .text_color(val_col)
                        .whitespace_nowrap()
                        .child(val),
                )
        };

        let mut data_strip = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap_x(px(8.0))
            .gap_y(px(2.5))
            .w_full()
            .child(metric_chip(
                tr(lang, "整图", "Global"),
                format_prob_pct(entry.global_ai_prob),
                ensemble_prob_color(entry.global_ai_prob, theme),
            ));

        if let Some(fp) = entry.face_max_prob {
            data_strip = data_strip.child(metric_chip(
                tr(lang, "人脸", "Face"),
                format_prob_pct(fp),
                ensemble_prob_color(fp, theme),
            ));
        }

        data_strip = data_strip
            .child(metric_chip(
                tr(lang, "局部峰", "Local"),
                format_prob_pct(entry.local_max_prob),
                ensemble_prob_color(entry.local_max_prob, theme),
            ))
            .child(metric_chip(
                tr(lang, "背景", "Bg"),
                format_prob_pct(entry.background_median_prob),
                theme.text_secondary,
            ))
            .child(metric_chip(
                tr(lang, "耗时", "Time"),
                format!("{}ms", entry.inference_ms),
                theme.text_muted,
            ));

        let three_class_bar = entry
            .three_class_face
            .map(|tc| self.render_three_class_mini_bar(tc, true, lang, theme))
            .or_else(|| {
                entry
                    .three_class
                    .map(|tc| self.render_three_class_mini_bar(tc, false, lang, theme))
            });

        div()
            .flex()
            .flex_col()
            .gap(px(4.5))
            .w_full()
            .min_w_0()
            .px(px(8.5))
            .py(px(7.5))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.0))
                            .line_height(px(15.0))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .overflow_hidden()
                            .whitespace_nowrap()
                            .text_ellipsis()
                            .child(clamp_drawer_model_name(&entry.model_name)),
                    )
                    .child(
                        pill_badge(verdict_pill_short, verdict_pill_bg, verdict_pill_fg)
                            .px(px(6.0))
                            .py(px(1.5))
                            .text_size(px(9.5))
                            .flex_shrink_0(),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        pill_badge(
                            specialty_text.to_string(),
                            theme.slate_badge_bg,
                            theme.slate_badge_fg,
                        )
                        .px(px(5.5))
                        .py(px(1.0))
                        .text_size(px(9.5)),
                    )
                    .when(entry.local_vs_bg_delta >= 0.22, |row| {
                        row.child(
                            pill_badge(
                                match lang {
                                    Lang::Zh => {
                                        format!("落差 {}", format_delta_pct(entry.local_vs_bg_delta))
                                    }
                                    Lang::En => {
                                        format!("Delta {}", format_delta_pct(entry.local_vs_bg_delta))
                                    }
                                },
                                theme.warning_soft,
                                theme.warning,
                            )
                            .px(px(5.5))
                            .py(px(1.0))
                            .text_size(px(9.5)),
                        )
                    }),
            )
            .child(data_strip)
            .when_some(three_class_bar, |card, bar| card.child(bar))
            .child(
                div()
                    .text_size(px(10.0))
                    .line_height(px(14.5))
                    .text_color(theme.text_muted)
                    .w_full()
                    .min_w_0()
                    .child(verdict_detail.to_string()),
            )
    }

    /// Renders the ensemble review at the top of `AuthenticitySubTab::Overview`
    /// when a multi-model ensemble result is available.
    fn render_overview_ensemble_banner(
        &self,
        ens: &NeuralEnsembleReport,
        active_overlay: ForensicCanvasOverlay,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (ens_bg, ens_fg, ens_icon) =
            ensemble_recommendation_palette(ens.recommendation, theme);
        let short_badge = ensemble_recommendation_short_label(ens.recommendation, lang);
        let spread = ens.max_model_spread * 100.0;
        let overlay_active = active_overlay == ForensicCanvasOverlay::NeuralLocal;
        let title = match lang {
            Lang::Zh => ens.title_zh.clone(),
            Lang::En => ens.title_en.clone(),
        };

        let mut metrics_strip = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .child(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("整图 {}", format_prob_pct(ens.global_consensus_prob)),
                        Lang::En => format!("Global {}", format_prob_pct(ens.global_consensus_prob)),
                    },
                    theme.card_bg.opacity(if theme.is_dark { 0.78 } else { 0.92 }),
                    theme.text_primary,
                )
                .px(px(6.0))
                .py(px(1.5))
                .text_size(px(9.5)),
            );

        if let Some(fp) = ens.face_consensus_prob {
            metrics_strip = metrics_strip.child(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("人脸 {}", format_prob_pct(fp)),
                        Lang::En => format!("Face {}", format_prob_pct(fp)),
                    },
                    theme.card_bg.opacity(if theme.is_dark { 0.78 } else { 0.92 }),
                    ensemble_prob_color(fp, theme),
                )
                .px(px(6.0))
                .py(px(1.5))
                .text_size(px(9.5)),
            );
        }

        metrics_strip = metrics_strip
            .child(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("局部峰 {}", format_prob_pct(ens.local_peak_prob)),
                        Lang::En => format!("Local {}", format_prob_pct(ens.local_peak_prob)),
                    },
                    theme.card_bg.opacity(if theme.is_dark { 0.78 } else { 0.92 }),
                    ensemble_prob_color(ens.local_peak_prob, theme),
                )
                .px(px(6.0))
                .py(px(1.5))
                .text_size(px(9.5)),
            )
            .child(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("落差 {}", format_delta_pct(ens.local_vs_bg_delta)),
                        Lang::En => format!("Delta {}", format_delta_pct(ens.local_vs_bg_delta)),
                    },
                    theme.card_bg.opacity(if theme.is_dark { 0.78 } else { 0.92 }),
                    if ens.local_vs_bg_delta >= 0.25 {
                        theme.warning
                    } else {
                        theme.text_secondary
                    },
                )
                .px(px(6.0))
                .py(px(1.5))
                .text_size(px(9.5)),
            );

        drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "多模型联合复核", "Multi-Model Ensemble Verdict"),
                Some(
                    match lang {
                        Lang::Zh => format!("{} 款模型", ens.model_entries.len()),
                        Lang::En => format!("{} models", ens.model_entries.len()),
                    }
                    .into(),
                ),
                theme,
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.5))
                    .w_full()
                    .min_w_0()
                    .px(px(9.0))
                    .py(px(8.5))
                    .rounded(px(9.0))
                    .bg(ens_bg)
                    .border_1()
                    .border_color(ens_fg.opacity(if theme.is_dark { 0.38 } else { 0.26 }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(5.0))
                                    .flex_1()
                                    .min_w_0()
                                    .child(icon(ens_icon, 13.0, ens_fg))
                                    .child(
                                        div()
                                            .font(ui_font_semibold())
                                            .text_size(px(11.0))
                                            .text_color(ens_fg)
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .text_ellipsis()
                                            .child(short_badge),
                                    ),
                            )
                            .child(
                                pill_badge(
                                    match lang {
                                        Lang::Zh => format!("分差 {spread:.0} 点"),
                                        Lang::En => format!("Spread {spread:.0} pts"),
                                    },
                                    theme.card_bg.opacity(if theme.is_dark { 0.78 } else { 0.92 }),
                                    ens_fg,
                                )
                                .px(px(6.0))
                                .py(px(1.5))
                                .text_size(px(9.5))
                                .flex_shrink_0(),
                            ),
                    )
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.5))
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .w_full()
                            .min_w_0()
                            .child(title),
                    )
                    .child(metrics_strip)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .w_full()
                            .min_w_0()
                            .pt(px(1.0))
                            .child(
                                compact_button_with_icon(
                                    "v2-ov-ens-jump-ai",
                                    IconName::Cpu,
                                    tr(lang, "查看 AI 模型详表", "Model Table"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .h(px(25.0))
                                .px(px(6.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.select_authenticity_subtab(
                                        AuthenticitySubTab::AiModels,
                                        cx,
                                    );
                                })),
                            )
                            .child(
                                compact_button_with_icon(
                                    "v2-ov-ens-toggle-overlay",
                                    IconName::Layers,
                                    tr(lang, "神经人脸热图", "Neural Map"),
                                    if overlay_active {
                                        ButtonVariant::Primary
                                    } else {
                                        ButtonVariant::SoftAccent
                                    },
                                    overlay_active,
                                    theme,
                                )
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .h(px(25.0))
                                .px(px(6.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.toggle_forensic_overlay(
                                        ForensicCanvasOverlay::NeuralLocal,
                                        cx,
                                    );
                                })),
                            ),
                    ),
            )
    }

    fn render_region_impact_entry(
        &self,
        show_hint: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .child(
                compact_button_with_icon(
                    "v2-auth-region-impact",
                    IconName::Scan,
                    tr(
                        lang,
                        "哪些区域影响了 AI 分数？",
                        "Which areas affect the AI score?",
                    ),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .h(px(if show_hint { 32.0 } else { 26.0 }))
                .overflow_hidden()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.open_authenticity_workbench(AuthenticityModalTab::RegionImpact, cx);
                })),
            )
            .when(show_hint, |el| {
                el.child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.0))
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "逐块模糊图片副本，看看全图分数如何变化。",
                            "See how the score changes as each area of a copy is blurred.",
                        )),
                )
            })
    }

    /// Renders the Multi-Model Ensemble Action Bar, Recommended Consensus Answer Card, and
    /// Transparent Per-Model Data Cards at the top of `AuthenticitySubTab::AiModels`.
    fn render_multi_model_ensemble_section(
        &self,
        snap: &RenderTabSnapshot,
        cache: &AuthenticityTabCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let cached_presets = onnx_ai::cached_runnable_presets(snap.ai_custom_model_path.as_deref());
        let cached_count = cached_presets.len();
        let runtime_ok = onnx_ai::is_runtime_installed();
        let yunet_ok = onnx_ai::is_yunet_cached();
        let rec_bundle_ready = onnx_ai::is_recommended_ensemble_ready();
        let is_downloading = snap.ai_model_download_state.is_downloading();
        let is_downloading_bundle = snap.ai_model_download_state.is_downloading_bundle();
        let ensemble = cache.report.neural_ensemble.as_ref();

        let header_meta: Option<SharedString> = if cache.ensemble_running {
            Some(tr(lang, "联合复核中", "Running").into())
        } else if let Some(ens) = ensemble {
            Some(
                match lang {
                    Lang::Zh => format!("{} 款 · {}ms", ens.model_entries.len(), ens.total_inference_ms),
                    Lang::En => format!("{} models · {}ms", ens.model_entries.len(), ens.total_inference_ms),
                }
                .into(),
            )
        } else {
            Some(
                match lang {
                    Lang::Zh => format!("已缓存 {cached_count} 款"),
                    Lang::En => format!("{cached_count} cached"),
                }
                .into(),
            )
        };

        let (cache_lbl, cache_bg, cache_fg) = if cached_count >= 2 && runtime_ok {
            (
                match lang {
                    Lang::Zh => format!("已就绪 {cached_count} 款模型"),
                    Lang::En => format!("{cached_count} Models Ready"),
                },
                theme.success_soft,
                theme.success,
            )
        } else if cached_count > 0 {
            (
                match lang {
                    Lang::Zh => format!("已缓存 {cached_count} 款模型"),
                    Lang::En => format!("{cached_count} Model Cached"),
                },
                theme.info_soft,
                theme.info,
            )
        } else {
            (
                tr(lang, "尚未缓存模型", "No Models Cached").to_string(),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        };

        let (yunet_lbl, yunet_bg, yunet_fg) = if yunet_ok {
            (
                tr(
                    lang,
                    "YuNet 人脸定位 227 KB：已就绪",
                    "YuNet Face 227 KB: Ready",
                ),
                theme.teal_soft,
                theme.teal,
            )
        } else {
            (
                tr(
                    lang,
                    "YuNet 人脸定位 227 KB：自动拉取",
                    "YuNet Face 227 KB: Auto-fetch",
                ),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        };

        // 1. Action Bar Card
        let mut action_card = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.5))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(4.5))
                    .w_full()
                    .child(
                        pill_badge(cache_lbl, cache_bg, cache_fg)
                            .px(px(6.5))
                            .py(px(1.5))
                            .text_size(px(10.0)),
                    )
                    .child(
                        pill_badge(yunet_lbl, yunet_bg, yunet_fg)
                            .px(px(6.5))
                            .py(px(1.5))
                            .text_size(px(10.0)),
                    ),
            );

        if cache.ensemble_running {
            let progress_text = cache
                .ensemble_progress_text
                .as_deref()
                .unwrap_or_else(|| {
                    tr(
                        lang,
                        "正在执行多模型联合复核与人脸特写分析…",
                        "Running multi-model face-aware ensemble…",
                    )
                });
            action_card = action_card.child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .px(px(8.5))
                    .py(px(7.5))
                    .rounded(px(7.5))
                    .bg(theme.indigo_soft)
                    .border_1()
                    .border_color(theme.indigo.opacity(if theme.is_dark { 0.40 } else { 0.28 }))
                    .child(
                        div()
                            .pt(px(1.5))
                            .flex_shrink_0()
                            .child(icon(IconName::Cpu, 13.0, theme.indigo)),
                    )
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.indigo)
                            .flex_1()
                            .min_w_0()
                            .child(progress_text.to_string()),
                    ),
            );
        } else {
            action_card = action_card.child(
                rounded_button_with_icon(
                    "v2-ai-run-ensemble",
                    IconName::Cpu,
                    tr(
                        lang,
                        "多模型联合复核 (含人脸特写)",
                        "Multi-Model Ensemble (Face-Aware)",
                    ),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .w_full()
                .overflow_hidden()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.run_multi_model_ensemble(cx);
                })),
            );
        }

        if !rec_bundle_ready && !is_downloading {
            let hover_accent_soft = theme.accent_soft.opacity(if theme.is_dark { 0.85 } else { 0.92 });
            action_card = action_card.child(
                div()
                    .id("v2-ai-download-ensemble-bundle")
                    .flex()
                    .items_start()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .px(px(9.0))
                    .py(px(7.0))
                    .rounded(px(8.0))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_accent_soft))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.download_recommended_ensemble_bundle(cx);
                    }))
                    .child(
                        div()
                            .pt(px(2.0))
                            .flex_shrink_0()
                            .child(icon(IconName::Download, 12.5, theme.accent)),
                    )
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.accent)
                            .flex_1()
                            .min_w_0()
                            .child(tr(
                                lang,
                                "下载推荐组合（Frontier、CommunityForensics、Deepfake v2、YuNet）",
                                "Download Bundle (Frontier, CommunityForensics, Deepfake v2, YuNet)",
                            )),
                    ),
            );
        }

        // Bundle download progress bar (uses `display_stage_label`)
        if is_downloading_bundle {
            if let AiModelDownloadState::Downloading {
                stage,
                downloaded_bytes,
                total_bytes,
                ..
            } = &snap.ai_model_download_state
            {
                let stage_label = snap
                    .ai_model_download_state
                    .display_stage_label(lang)
                    .unwrap_or_else(|| tr(lang, stage.label_zh(), stage.label_en()));
                let mb_text = format_mb_progress(*downloaded_bytes, *total_bytes);
                let frac = match total_bytes {
                    Some(tot) if *tot > 0 => {
                        ((*downloaded_bytes as f64) / (*tot as f64)).clamp(0.04, 1.0) as f32
                    }
                    _ => match stage {
                        DownloadStage::RuntimeProbe => 0.16,
                        DownloadStage::RuntimeDownload => 0.35,
                        DownloadStage::RuntimeExtract => 0.88,
                        DownloadStage::ModelDownload => 0.25,
                        DownloadStage::Completed => 1.0,
                    },
                };
                action_card = action_card.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .px(px(8.0))
                        .py(px(7.0))
                        .rounded(px(7.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.accent_border.opacity(0.70))
                        .child(
                            div()
                                .flex()
                                .items_start()
                                .justify_between()
                                .gap(px(6.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .font(ui_font_medium())
                                        .text_size(px(11.0))
                                        .line_height(px(15.0))
                                        .text_color(theme.accent)
                                        .flex_1()
                                        .min_w_0()
                                        .child(stage_label.to_string()),
                                )
                                .when(!mb_text.is_empty(), |row| {
                                    row.child(
                                        div()
                                            .font(mono_font())
                                            .text_size(px(10.0))
                                            .text_color(theme.text_secondary)
                                            .whitespace_nowrap()
                                            .flex_shrink_0()
                                            .child(mb_text),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .w_full()
                                .h(px(5.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.track_bg)
                                .overflow_hidden()
                                .child(
                                    div()
                                        .h_full()
                                        .w(relative(frac))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(theme.accent),
                                ),
                        ),
                );
            }
        }

        if let Some(ref err_msg) = cache.ensemble_error {
            action_card = action_card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.5))
                    .w_full()
                    .min_w_0()
                    .px(px(8.0))
                    .py(px(7.0))
                    .rounded(px(7.0))
                    .bg(theme.warning_soft)
                    .border_1()
                    .border_color(theme.warning.opacity(0.35))
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(5.0))
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .pt(px(2.0))
                                    .flex_shrink_0()
                                    .child(icon(IconName::AlertTriangle, 12.0, theme.warning)),
                            )
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .line_height(px(15.0))
                                    .text_color(theme.text_primary)
                                    .flex_1()
                                    .min_w_0()
                                    .child(truncate_chars(err_msg, 220)),
                            ),
                    )
                    .child(
                        div().flex().justify_end().w_full().child(
                            compact_button_with_icon(
                                "v2-ai-ensemble-retry",
                                IconName::RefreshCw,
                                tr(lang, "重试联合复核", "Retry Ensemble"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(23.0))
                            .px(px(8.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.run_multi_model_ensemble(cx);
                            })),
                        ),
                    ),
            );
        }

        let mut sec = drawer_section(theme)
            .when(runtime_ok && cached_count > 0, |el| {
                el.child(self.render_region_impact_entry(true, lang, theme, cx))
            })
            .child(drawer_section_header(
                tr(lang, "多模型联合复核引擎", "Multi-Model Ensemble Engine"),
                header_meta,
                theme,
            ))
            .child(action_card);

        // 2. Recommended Consensus Answer Card + Transparent Per-Model Data Cards
        if let Some(ens) = ensemble {
            let (ens_bg, ens_fg, ens_icon) =
                ensemble_recommendation_palette(ens.recommendation, theme);
            let short_badge = ensemble_recommendation_short_label(ens.recommendation, lang);
            let spread = ens.max_model_spread * 100.0;
            let overlay_active = snap.forensic_overlay == ForensicCanvasOverlay::NeuralLocal;

            let face_metric_val = ens
                .face_consensus_prob
                .map(format_prob_pct)
                .unwrap_or_else(|| tr(lang, "未检出人脸", "No Face").to_string());
            let face_metric_col = ens
                .face_consensus_prob
                .map(|p| ensemble_prob_color(p, theme))
                .unwrap_or(theme.text_muted);

            let delta_col = if ens.local_vs_bg_delta >= 0.35 {
                theme.danger
            } else if ens.local_vs_bg_delta >= 0.22 {
                theme.warning
            } else {
                theme.text_primary
            };

            let render_metric_tile = |label: &'static str, value: String, val_col: Hsla| {
                div()
                    .flex()
                    .flex_col()
                    .gap(px(2.0))
                    .flex_1()
                    .min_w_0()
                    .px(px(7.5))
                    .py(px(5.5))
                    .rounded(px(7.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.80 } else { 0.94 }))
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .text_size(px(9.5))
                                    .line_height(px(13.0))
                                    .text_color(theme.text_muted)
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .child(label),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .font(mono_font())
                                    .font_weight(FontWeight::BOLD)
                                    .text_size(px(12.0))
                                    .line_height(px(15.5))
                                    .text_color(val_col)
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .child(value),
                            ),
                    )
            };

            let metrics_2x2 = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .child(render_metric_tile(
                            tr(lang, "整图共识", "Global Consensus"),
                            format_prob_pct(ens.global_consensus_prob),
                            ensemble_prob_color(ens.global_consensus_prob, theme),
                        ))
                        .child(render_metric_tile(
                            tr(lang, "人脸特写", "Face Crop"),
                            face_metric_val,
                            face_metric_col,
                        )),
                )
                .child(
                    div()
                        .flex()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .child(render_metric_tile(
                            tr(lang, "局部峰值", "Local Peak"),
                            format_prob_pct(ens.local_peak_prob),
                            ensemble_prob_color(ens.local_peak_prob, theme),
                        ))
                        .child(render_metric_tile(
                            tr(lang, "局部-背景落差", "Local-Bg Delta"),
                            format_delta_pct(ens.local_vs_bg_delta),
                            delta_col,
                        )),
                );

            let reason_text = match lang {
                Lang::Zh => ens.reason_zh.as_str(),
                Lang::En => ens.reason_en.as_str(),
            };
            let disagreement_note = match lang {
                Lang::Zh => ens.disagreement_note_zh.as_deref(),
                Lang::En => ens.disagreement_note_en.as_deref(),
            };

            let mut consensus_card = div()
                .flex()
                .flex_col()
                .gap(px(7.0))
                .w_full()
                .min_w_0()
                .px(px(9.5))
                .py(px(9.0))
                .rounded(px(9.0))
                .bg(ens_bg)
                .border_1()
                .border_color(ens_fg.opacity(if theme.is_dark { 0.40 } else { 0.28 }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .flex_1()
                                .min_w_0()
                                .child(icon(ens_icon, 13.5, ens_fg))
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_size(px(11.0))
                                        .text_color(ens_fg)
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .text_ellipsis()
                                        .child(short_badge),
                                ),
                        )
                        .child(
                            pill_badge(
                                match lang {
                                    Lang::Zh => format!("分差 {spread:.0} 点"),
                                    Lang::En => format!("Spread {spread:.0} pts"),
                                },
                                theme.card_bg.opacity(if theme.is_dark { 0.78 } else { 0.92 }),
                                ens_fg,
                            )
                            .px(px(6.5))
                            .py(px(1.5))
                            .text_size(px(9.5))
                            .flex_shrink_0(),
                        ),
                )
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(12.0))
                        .line_height(px(16.5))
                        .text_color(theme.text_primary)
                        .w_full()
                        .min_w_0()
                        .child(match lang {
                            Lang::Zh => ens.title_zh.clone(),
                            Lang::En => ens.title_en.clone(),
                        }),
                )
                .child(metrics_2x2)
                .child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.5))
                        .text_color(theme.text_secondary)
                        .w_full()
                        .min_w_0()
                        .child(reason_text.to_string()),
                );

            if let Some(note) = disagreement_note {
                consensus_card = consensus_card.child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(5.5))
                        .w_full()
                        .min_w_0()
                        .px(px(8.0))
                        .py(px(6.5))
                        .rounded(px(7.0))
                        .bg(theme.warning_soft)
                        .border_1()
                        .border_color(theme.warning.opacity(if theme.is_dark { 0.38 } else { 0.28 }))
                        .child(
                            div()
                                .pt(px(2.0))
                                .flex_shrink_0()
                                .child(icon(IconName::AlertTriangle, 12.0, theme.warning)),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .line_height(px(15.0))
                                .text_color(theme.text_primary)
                                .flex_1()
                                .min_w_0()
                                .child(note.to_string()),
                        ),
                );
            }

            consensus_card = consensus_card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .w_full()
                    .min_w_0()
                    .pt(px(1.5))
                    .child(
                        compact_button_with_icon(
                            "v2-ens-canvas-neural-overlay",
                            IconName::Layers,
                            tr(
                                lang,
                                "在主画布标注人脸/局部热图",
                                "Show Face/Local Heatmap on Canvas",
                            ),
                            if overlay_active {
                                ButtonVariant::Primary
                            } else {
                                ButtonVariant::SoftAccent
                            },
                            overlay_active,
                            theme,
                        )
                        .w_full()
                        .overflow_hidden()
                        .h(px(26.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.enable_neural_local_overlay(cx);
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "v2-ens-open-workbench-table",
                            IconName::Maximize2,
                            tr(
                                lang,
                                "在宽屏工作台查看多模型详表",
                                "Open Full Multi-Model Table",
                            ),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .w_full()
                        .overflow_hidden()
                        .h(px(26.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.open_authenticity_workbench(
                                AuthenticityModalTab::ContradictionsAndTamper,
                                cx,
                            );
                        })),
                    ),
            );

            sec = sec.child(consensus_card);

            // 3. Transparent Per-Model Data Cards
            if !ens.model_entries.is_empty() {
                let mut per_model_col = div()
                    .flex()
                    .flex_col()
                    .gap(px(5.5))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .pt(px(2.0))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .child(tr(lang, "各模型透明数据对比", "Per-Model Breakdown")),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(theme.text_muted)
                                    .whitespace_nowrap()
                                    .flex_shrink_0()
                                    .child(match lang {
                                        Lang::Zh => format!("{} 款参与", ens.model_entries.len()),
                                        Lang::En => format!("{} models", ens.model_entries.len()),
                                    }),
                            ),
                    );
                for entry in &ens.model_entries {
                    per_model_col = per_model_col
                        .child(self.render_per_model_ensemble_card(entry, lang, theme));
                }
                sec = sec.child(per_model_col);
            }
        }

        sec
    }

    fn render_inference_backend(
        &self,
        snap: &RenderTabSnapshot,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        use onnx_ai::InferenceBackend::{Auto, Cpu, Cuda, DirectMl};
        let selected = snap.ai_backend;
        let downloading = snap.ai_model_download_state.is_downloading();
        let busy = downloading
            || snap
                .authenticity_cache
                .as_ref()
                .is_some_and(|c| c.neural_running || c.ensemble_running);
        let mut choices = div().flex().flex_wrap().gap(px(4.0)).w_full();
        for (id, backend) in [
            ("ai-engine-auto", Auto),
            ("ai-engine-cpu", Cpu),
            ("ai-engine-cuda", Cuda),
            ("ai-engine-dml", DirectMl),
        ] {
            let active = selected == backend;
            let text = if backend == Auto {
                tr(lang, "自动", "Auto")
            } else {
                backend.label()
            };
            let chip = div()
                .id(id)
                .flex()
                .flex_1()
                .items_center()
                .justify_center()
                .py(px(5.0))
                .px(px(4.0))
                .rounded(px(6.0))
                .border_1()
                .bg(if active {
                    theme.accent_soft
                } else {
                    theme.subcard_bg
                })
                .border_color(if active {
                    theme.accent_border
                } else {
                    theme.border_subtle
                })
                .text_color(if active {
                    theme.accent
                } else {
                    theme.text_secondary
                })
                .font(ui_font_medium())
                .text_size(px(11.0))
                .whitespace_nowrap()
                .child(text);
            let hover = theme.surface_hover;
            choices = choices.child(if busy || active {
                chip
            } else {
                chip.cursor_pointer()
                    .hover(move |s| s.bg(hover))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            store.prefs.ai_backend = backend;
                            store.persist_prefs();
                            store
                                .request_app_action(PendingAppAction::RunAuthenticityOnnxInference);
                            cx.notify();
                        });
                    }))
            });
        }

        let hint = match selected {
            Auto if !Cuda.installed() && !DirectMl.installed() => tr(lang,
                "当前使用 CPU。选择 CUDA 或 DirectML 可下载 GPU 运行库。",
                "Using CPU. Select CUDA or DirectML to download a GPU runtime."),
            Auto => tr(lang, "浮点模型优先使用 CUDA，其次 DirectML。内置 INT8 模型使用 CPU，可手动切换。",
                "Prefer CUDA then DirectML for floating-point models. Built-in INT8 models use CPU unless overridden."),
            Cpu => tr(lang,"仅使用 CPU，适合对比分数或节省显存。","Use CPU only to compare scores or save GPU memory."),
            Cuda => tr(lang,"适用于 NVIDIA 显卡，需要 CUDA 12 和 cuDNN 9。不可用时回退到 CPU。",
                "NVIDIA GPUs require CUDA 12 and cuDNN 9. Falls back to CPU if unavailable."),
            DirectMl => tr(lang,"适用于支持 DirectX 12 的 NVIDIA、AMD 或 Intel 显卡。不可用时回退到 CPU。",
                "For DirectX 12 GPUs from NVIDIA, AMD or Intel. Falls back to CPU if unavailable."),
        };
        let mut panel = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .font(ui_font_medium())
                    .text_color(theme.text_primary)
                    .text_size(px(11.5))
                    .child(tr(lang, "推理后端", "Inference backend")),
            )
            .child(choices)
            .child(
                div()
                    .text_size(px(10.5))
                    .line_height(px(15.0))
                    .text_color(theme.text_secondary)
                    .child(hint),
            );
        if !selected.installed() && !busy {
            let size = if selected == Cuda { "164 MB" } else { "12 MB" };
            let name = selected.label();
            let label = match lang {
                Lang::Zh => format!("下载 {name} 运行库（{size}）"),
                Lang::En => format!("Download {name} runtime ({size})"),
            };
            panel = panel.child(
                rounded_button_with_icon(
                    "ai-download-backend",
                    IconName::Download,
                    label,
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .w_full()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        store.request_app_action(PendingAppAction::DownloadAiBackend(selected));
                        cx.notify();
                    });
                })),
            );
        }
        panel
    }

    /// Renders the offline classifier presets and their execution backend.
    fn render_onnx_model_section(
        &self,
        snap: &RenderTabSnapshot,
        neural_running: bool,
        neural_error: Option<&str>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let preset = snap.ai_model_preset;
        let meta = onnx_ai::preset_meta(preset);
        let runtime_ok = onnx_ai::is_runtime_installed();
        let model_ok = onnx_ai::is_model_installed(preset, snap.ai_custom_model_path.as_deref());
        let is_downloading = snap.ai_model_download_state.is_downloading();
        let is_downloading_bundle = snap.ai_model_download_state.is_downloading_bundle();

        let header_meta: Option<SharedString> = if neural_running {
            Some(tr(lang, "推理中", "Inferring").into())
        } else if runtime_ok && model_ok {
            Some(tr(lang, "已启用", "Active").into())
        } else {
            Some(tr(lang, "7 款可选模型", "7 Presets").into())
        };

        // Clean 7-preset selector grid (3×2 built-in + full-width Custom) — zero overflow at 340px
        let hover_bg = theme.surface_hover;
        let render_preset_card = |id: &'static str, target: AiModelPreset, cx: &mut Context<Self>| {
            let active = preset == target;
            let cached = onnx_ai::is_model_installed(target, snap.ai_custom_model_path.as_deref());
            let (title, sub) = onnx_preset_chip_labels(target, lang);
            let highlight = onnx_preset_highlight_badge(target, lang);
            div()
                .id(id)
                .flex()
                .flex_col()
                .gap(px(2.0))
                .flex_1()
                .min_w_0()
                .px(px(8.0))
                .py(px(6.0))
                .rounded(px(8.0))
                .bg(if active {
                    theme.accent_soft
                } else {
                    theme.subcard_bg
                })
                .border_1()
                .border_color(if active {
                    theme.accent_border
                } else {
                    theme.border_subtle
                })
                .cursor_pointer()
                .hover(move |s| {
                    if active {
                        s
                    } else {
                        s.bg(hover_bg)
                    }
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.select_ai_model_preset(target, cx);
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.0))
                                .line_height(px(14.5))
                                .text_color(if active {
                                    theme.accent
                                } else {
                                    theme.text_primary
                                })
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .text_ellipsis()
                                .child(title),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(3.5))
                                .flex_shrink_0()
                                .when_some(highlight, |row, (chip_tag, _, is_rec)| {
                                    let (bg, fg) = if is_rec {
                                        (theme.accent_soft, theme.accent)
                                    } else {
                                        (theme.indigo_soft, theme.indigo)
                                    };
                                    row.child(
                                        div()
                                            .px(px(4.0))
                                            .py(px(0.5))
                                            .rounded(px(RADIUS_PILL))
                                            .bg(bg)
                                            .font(ui_font_medium())
                                            .text_size(px(8.5))
                                            .line_height(px(11.5))
                                            .text_color(fg)
                                            .whitespace_nowrap()
                                            .flex_shrink_0()
                                            .child(chip_tag),
                                    )
                                })
                                .when(cached, |row| row.child(status_dot(theme.success))),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(9.5))
                                .line_height(px(13.0))
                                .text_color(theme.text_muted)
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .text_ellipsis()
                                .child(sub),
                        ),
                )
        };

        let preset_grid = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .gap(px(5.0))
                    .w_full()
                    .min_w_0()
                    .child(render_preset_card(
                        "v2-ai-preset-frontier-2026",
                        AiModelPreset::Frontier2026Fp16,
                        cx,
                    ))
                    .child(render_preset_card(
                        "v2-ai-preset-deepfake-v2",
                        AiModelPreset::DeepfakeV2Int8,
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.0))
                    .w_full()
                    .min_w_0()
                    .child(render_preset_card(
                        "v2-ai-preset-3class",
                        AiModelPreset::AiDeepfakeReal3Class,
                        cx,
                    ))
                    .child(render_preset_card(
                        "v2-ai-preset-community-vit",
                        AiModelPreset::CommunityForensicsViT,
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.0))
                    .w_full()
                    .min_w_0()
                    .child(render_preset_card(
                        "v2-ai-preset-distilled",
                        AiModelPreset::DistilledInt8,
                        cx,
                    ))
                    .child(render_preset_card(
                        "v2-ai-preset-smogy",
                        AiModelPreset::SmogyInt8,
                        cx,
                    )),
            )
            .child(
                div()
                    .flex()
                    .w_full()
                    .min_w_0()
                    .child(render_preset_card(
                        "v2-ai-preset-custom",
                        AiModelPreset::Custom,
                        cx,
                    )),
            );

        // Status badge inside Model Meta Inset
        let (status_label, status_bg, status_fg) = if neural_running {
            (
                tr(lang, "正在推理...", "Inferring..."),
                theme.indigo_soft,
                theme.indigo,
            )
        } else if runtime_ok && model_ok {
            (
                tr(lang, "模型已就绪", "Model Ready"),
                theme.success_soft,
                theme.success,
            )
        } else if preset == AiModelPreset::Custom && model_ok && !runtime_ok {
            (
                tr(lang, "需运行时", "Runtime Needed"),
                theme.warning_soft,
                theme.warning,
            )
        } else {
            (
                tr(lang, "未安装", "Not Installed"),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        };

        let meta_subline = onnx_preset_meta_subline(preset, lang);
        let detail_highlight = onnx_preset_highlight_badge(preset, lang);

        let mut meta_box = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(1.5))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.5))
                                    .line_height(px(15.5))
                                    .text_color(theme.text_primary)
                                    .child(meta.name),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .line_height(px(14.0))
                                    .text_color(theme.text_muted)
                                    .child(meta_subline),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .items_end()
                            .gap(px(3.0))
                            .flex_shrink_0()
                            .child(
                                pill_badge(status_label, status_bg, status_fg)
                                    .px(px(6.5))
                                    .py(px(2.0)),
                            )
                            .when_some(detail_highlight, |col, (_, full_tag, is_rec)| {
                                let (bg, fg) = if is_rec {
                                    (theme.accent_soft, theme.accent)
                                } else {
                                    (theme.indigo_soft, theme.indigo)
                                };
                                col.child(
                                    pill_badge(full_tag, bg, fg)
                                        .px(px(6.0))
                                        .py(px(1.5))
                                        .text_size(px(9.5)),
                                )
                            }),
                    ),
            )
            .child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(15.5))
                    .text_color(theme.text_muted)
                    .w_full()
                    .child(tr(lang, meta.desc_zh, meta.desc_en)),
            );

        // Custom model picker + logit index controls
        if preset == AiModelPreset::Custom {
            let file_display = snap
                .ai_custom_model_path
                .as_ref()
                .and_then(|p| p.file_name())
                .and_then(|n| n.to_str())
                .map(str::to_string)
                .unwrap_or_else(|| {
                    tr(lang, "未选择 .onnx 文件", "No .onnx file selected").to_string()
                });
            let has_custom = snap.ai_custom_model_path.is_some();
            let logit_idx = snap.ai_custom_logit_index;

            meta_box = meta_box
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .px(px(7.0))
                        .py(px(5.0))
                        .rounded(px(7.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(if has_custom {
                                    theme.text_primary
                                } else {
                                    theme.text_muted
                                })
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .child(file_display),
                        )
                        .child(
                            compact_button_with_icon(
                                "v2-ai-pick-custom-onnx",
                                IconName::FolderOpen,
                                tr(lang, "选择 .onnx", "Select .onnx"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(24.0))
                            .px(px(7.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.pick_custom_onnx_model(cx);
                            })),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .text_size(px(11.0))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .child(tr(lang, "AI 类别索引", "AI Logit Index")),
                        )
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .flex_shrink_0()
                                .child(
                                    compact_button(
                                        "v2-ai-logit-idx-0",
                                        "AI: 0",
                                        if logit_idx == 0 {
                                            ButtonVariant::SoftAccent
                                        } else {
                                            ButtonVariant::Secondary
                                        },
                                        logit_idx == 0,
                                        theme,
                                    )
                                    .h(px(23.0))
                                    .px(px(8.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_ai_custom_logit_index(0, cx);
                                    })),
                                )
                                .child(
                                    compact_button(
                                        "v2-ai-logit-idx-1",
                                        "AI: 1",
                                        if logit_idx == 1 {
                                            ButtonVariant::SoftAccent
                                        } else {
                                            ButtonVariant::Secondary
                                        },
                                        logit_idx == 1,
                                        theme,
                                    )
                                    .h(px(23.0))
                                    .px(px(8.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.set_ai_custom_logit_index(1, cx);
                                    })),
                                ),
                        ),
                );

            if !runtime_ok && !is_downloading {
                meta_box = meta_box.child(
                    rounded_button_with_icon(
                        "v2-ai-download-runtime-only",
                        IconName::Download,
                        tr(
                            lang,
                            "下载 ONNX 运行时 (6.2 MB)",
                            "Download Runtime (6.2 MB)",
                        ),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .w_full()
                    .overflow_hidden()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_onnx_model_download(cx);
                    })),
                );
            } else if runtime_ok && model_ok {
                meta_box = meta_box.child(
                    div().flex().justify_end().w_full().child(
                        compact_button_with_icon(
                            "v2-ai-custom-rerun",
                            IconName::RefreshCw,
                            tr(lang, "重新复核", "Re-run Model"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .h(px(24.0))
                        .px(px(9.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.retry_onnx_inference(cx);
                        })),
                    ),
                );
            }
        } else if runtime_ok && model_ok {
            // Built-in preset installed: quiet status + Re-run & Remove Cache actions
            let hover_bg = theme.surface_hover;
            meta_box = meta_box
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .pt(px(1.0))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .min_w_0()
                                .flex_1()
                                .child(icon(IconName::CheckCircle, 12.0, theme.success))
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .text_color(theme.text_secondary)
                                        .min_w_0()
                                        .truncate()
                                        .child(tr(
                                            lang,
                                            "纯本地 CPU 离线推理",
                                            "Offline local CPU inference",
                                        )),
                                ),
                        )
                        .child(
                            div()
                                .id("v2-ai-remove-model-cache")
                                .flex()
                                .items_center()
                                .gap(px(3.5))
                                .px(px(6.0))
                                .py(px(2.5))
                                .rounded(px(6.0))
                                .text_size(px(11.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .cursor_pointer()
                                .hover(move |s| s.bg(hover_bg))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.delete_cached_onnx_model(preset, cx);
                                }))
                                .child(icon(IconName::Trash, 11.0, theme.text_muted))
                                .child(tr(lang, "移除缓存", "Remove Cache")),
                        ),
                )
                .child(
                    compact_button_with_icon(
                        "v2-ai-rerun-model",
                        IconName::RefreshCw,
                        tr(lang, "重新复核当前图像", "Re-run Neural Check"),
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .w_full()
                    .overflow_hidden()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.retry_onnx_inference(cx);
                    })),
                );
        } else if !is_downloading {
            // Built-in preset not installed: warm subtle notice + Primary download CTA
            let total_mb = if !runtime_ok {
                meta.approx_mb + 6.2
            } else {
                meta.approx_mb
            };
            let download_label = match lang {
                Lang::Zh => format!("一键下载并启用 ({total_mb:.1} MB)"),
                Lang::En => format!("Download & Enable ({total_mb:.1} MB)"),
            };
            let notice_text = if !runtime_ok {
                tr(
                    lang,
                    "当前仅使用传统统计特征，首次下载含 6.2 MB ONNX 运行时，启用后可显著提升准确率",
                    "Using heuristics only. First download includes 6.2 MB ONNX Runtime for higher accuracy.",
                )
            } else {
                tr(
                    lang,
                    "当前仅使用传统统计特征，下载小模型可显著提升准确率",
                    "Using traditional statistics only. Download a compact model for higher accuracy.",
                )
            };
            meta_box = meta_box
                .child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .px(px(7.5))
                        .py(px(6.0))
                        .rounded(px(7.0))
                        .bg(theme.warning_soft)
                        .border_1()
                        .border_color(theme.warning.opacity(if theme.is_dark { 0.30 } else { 0.22 }))
                        .child(
                            div()
                                .pt(px(2.0))
                                .flex_shrink_0()
                                .child(icon(IconName::Info, 11.5, theme.warning)),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(theme.text_primary)
                                .flex_1()
                                .min_w_0()
                                .child(notice_text),
                        ),
                )
                .child(
                    rounded_button_with_icon(
                        "v2-ai-download-model-btn",
                        IconName::Download,
                        download_label,
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .w_full()
                    .overflow_hidden()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.start_onnx_model_download(cx);
                    })),
                );
        }

        // Download progress bar (for single-preset downloads; bundle downloads display in Ensemble card) or error banner
        match &snap.ai_model_download_state {
            AiModelDownloadState::Downloading {
                stage,
                downloaded_bytes,
                total_bytes,
                ..
            } if !is_downloading_bundle => {
                let stage_label = snap
                    .ai_model_download_state
                    .display_stage_label(lang)
                    .unwrap_or_else(|| tr(lang, stage.label_zh(), stage.label_en()));
                let mb_text = format_mb_progress(*downloaded_bytes, *total_bytes);
                let frac = match total_bytes {
                    Some(tot) if *tot > 0 => {
                        ((*downloaded_bytes as f64) / (*tot as f64)).clamp(0.04, 1.0) as f32
                    }
                    _ => match stage {
                        DownloadStage::RuntimeProbe => 0.16,
                        DownloadStage::RuntimeDownload => 0.35,
                        DownloadStage::RuntimeExtract => 0.88,
                        DownloadStage::ModelDownload => 0.25,
                        DownloadStage::Completed => 1.0,
                    },
                };
                meta_box = meta_box.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .px(px(8.0))
                        .py(px(7.0))
                        .rounded(px(7.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.accent_border.opacity(0.65))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(6.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .font(ui_font_medium())
                                        .text_size(px(11.0))
                                        .text_color(theme.accent)
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .text_ellipsis()
                                        .child(stage_label.to_string()),
                                )
                                .when(!mb_text.is_empty(), |row| {
                                    row.child(
                                        div()
                                            .font(mono_font())
                                            .text_size(px(10.5))
                                            .text_color(theme.text_secondary)
                                            .whitespace_nowrap()
                                            .flex_shrink_0()
                                            .child(mb_text),
                                    )
                                }),
                        )
                        .child(
                            div()
                                .w_full()
                                .h(px(5.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.track_bg)
                                .overflow_hidden()
                                .child(
                                    div()
                                        .h_full()
                                        .w(relative(frac))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(theme.accent),
                                ),
                        ),
                );
            }
            AiModelDownloadState::Downloading { .. } => {}
            AiModelDownloadState::Error(err_msg) => {
                meta_box = meta_box.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .px(px(8.0))
                        .py(px(7.0))
                        .rounded(px(7.0))
                        .bg(theme.warning_soft)
                        .border_1()
                        .border_color(theme.warning.opacity(0.35))
                        .child(
                            div()
                                .flex()
                                .items_start()
                                .gap(px(5.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .pt(px(2.0))
                                        .flex_shrink_0()
                                        .child(icon(IconName::AlertTriangle, 12.0, theme.warning)),
                                )
                                .child(
                                    div()
                                        .text_size(px(11.0))
                                        .line_height(px(15.0))
                                        .text_color(theme.text_primary)
                                        .flex_1()
                                        .min_w_0()
                                        .child(truncate_chars(err_msg, 220)),
                                ),
                        )
                        .child(
                            div().flex().justify_end().w_full().child(
                                compact_button_with_icon(
                                    "v2-ai-download-retry",
                                    IconName::RefreshCw,
                                    tr(lang, "重试", "Retry"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(24.0))
                                .px(px(9.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.start_onnx_model_download(cx);
                                })),
                            ),
                        ),
                );
            }
            AiModelDownloadState::Idle => {}
        }

        // Inference error notice (if ONNX inference failed on current image/model)
        if let Some(inf_err) = neural_error {
            meta_box = meta_box.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .px(px(8.0))
                    .py(px(7.0))
                    .rounded(px(7.0))
                    .bg(theme.warning_soft)
                    .border_1()
                    .border_color(theme.warning.opacity(0.35))
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(5.0))
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .pt(px(2.0))
                                    .flex_shrink_0()
                                    .child(icon(IconName::AlertTriangle, 12.0, theme.warning)),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .line_height(px(15.0))
                                    .text_color(theme.text_primary)
                                    .flex_1()
                                    .min_w_0()
                                    .child(truncate_chars(inf_err, 220)),
                            ),
                    )
                    .child(
                        div().flex().justify_end().w_full().child(
                            compact_button_with_icon(
                                "v2-ai-inference-retry",
                                IconName::RefreshCw,
                                tr(lang, "重试推理", "Retry Inference"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(24.0))
                            .px(px(9.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.retry_onnx_inference(cx);
                            })),
                        ),
                    ),
            );
        }

        // Compact Toggle Row: CN Mirror (hf-mirror) + Multi-Crop TTA
        let hover_bg = theme.surface_hover;
        let mirror_on = snap.ai_use_cn_mirror;
        let tta_on = snap.ai_tta_enabled;

        let make_toggle_pill = |id: &'static str, label: &'static str, active: bool| {
            let pill_bg = if active {
                theme.accent_soft
            } else {
                theme.subcard_bg
            };
            let pill_border = if active {
                theme.accent_border
            } else {
                theme.border_subtle
            };
            let pill_fg = if active {
                theme.accent
            } else {
                theme.text_secondary
            };
            let box_bg = if active { theme.accent } else { theme.card_bg };
            let box_border = if active {
                theme.accent
            } else {
                theme.border_strong
            };
            div()
                .id(id)
                .flex()
                .items_center()
                .gap(px(5.0))
                .px(px(8.0))
                .py(px(5.0))
                .rounded(px(RADIUS_PILL))
                .bg(pill_bg)
                .border_1()
                .border_color(pill_border)
                .cursor_pointer()
                .whitespace_nowrap()
                .hover(move |s| {
                    if active {
                        s
                    } else {
                        s.bg(hover_bg)
                    }
                })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(13.0))
                        .rounded(px(3.5))
                        .bg(box_bg)
                        .border_1()
                        .border_color(box_border)
                        .flex_shrink_0()
                        .when(active, |el| {
                            el.child(icon(IconName::Check, 9.0, theme.text_on_accent))
                        }),
                )
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(11.0))
                        .line_height(px(14.0))
                        .text_color(pill_fg)
                        .whitespace_nowrap()
                        .child(label),
                )
        };

        let toggles_row = div()
            .flex()
            .flex_wrap()
            .items_center()
            .gap(px(6.0))
            .w_full()
            .child(
                make_toggle_pill(
                    "v2-ai-toggle-cn-mirror",
                    tr(lang, "国内镜像 (hf-mirror)", "CN Mirror (hf-mirror)"),
                    mirror_on,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_ai_cn_mirror(cx);
                })),
            )
            .child(
                make_toggle_pill(
                    "v2-ai-toggle-tta",
                    tr(lang, "多裁切 TTA", "Multi-Crop TTA"),
                    tta_on,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_ai_tta(cx);
                })),
            );

        drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "离线 ONNX 神经模型", "Offline ONNX Neural Models"),
                header_meta,
                theme,
            ))
            .when(cfg!(all(windows, target_arch = "x86_64")), |section| {
                section.child(self.render_inference_backend(snap, lang, theme, cx))
            })
            .child(preset_grid)
            .child(meta_box)
            .child(toggles_row)
    }

    /// Renders the model scores separately from the statistical signals.
    fn render_neural_result_strip(
        &self,
        nr: &NeuralModelResult,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let ai_pct = (nr.ai_probability * 100.0).clamp(0.0, 100.0);
        let real_pct = (nr.real_probability * 100.0).clamp(0.0, 100.0);
        let ai_frac = nr.ai_probability.clamp(0.0, 1.0);
        let fill_col = theme.info;

        let meta_line = match lang {
            Lang::Zh => format!(
                "{} · {} 裁切 · {}ms",
                nr.model_name, nr.tta_crops, nr.inference_ms
            ),
            Lang::En => format!(
                "{} · {} crop(s) · {}ms",
                nr.model_name, nr.tta_crops, nr.inference_ms
            ),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.5))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(fill_col.opacity(if theme.is_dark { 0.38 } else { 0.28 }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .flex_1()
                            .min_w_0()
                            .child(icon(IconName::Cpu, 12.5, fill_col))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.5))
                                    .text_color(theme.text_primary)
                                    .min_w_0()
                                    .truncate()
                                    .child(tr(
                                        lang,
                                        "神经模型分数 · 仅供参考",
                                        "Neural Model Scores · For Reference",
                                    )),
                            ),
                    )
                    .child(
                        pill_badge("ONNX", theme.accent_soft, theme.accent)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(12.0))
                            .text_color(fill_col)
                            .whitespace_nowrap()
                            .child(match lang {
                                Lang::Zh => format!("合成分数 {ai_pct:.1}%"),
                                Lang::En => format!("Synthetic {ai_pct:.1}%"),
                            }),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(match lang {
                                Lang::Zh => format!("非合成分数 {real_pct:.1}%"),
                                Lang::En => format!("Other {real_pct:.1}%"),
                            }),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(5.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.track_bg)
                    .overflow_hidden()
                    .child(
                        div()
                            .h_full()
                            .w(relative(ai_frac))
                            .rounded(px(RADIUS_PILL))
                            .bg(fill_col),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(10.5))
                    .line_height(px(14.5))
                    .text_color(theme.text_muted)
                    .w_full()
                    .min_w_0()
                    .child(meta_line),
            )
    }

    /// Renders the compact Top Verdict Header Card + Action Row + 4-way Segmented Sub-Tabs.
    fn render_authenticity_verdict_header(
        &self,
        snap: &RenderTabSnapshot,
        cache: &AuthenticityTabCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let report = &cache.report;
        let (verdict_bg, verdict_fg, verdict_icon) =
            authenticity_verdict_palette(report.verdict, theme);
        let risk_clamped = report.overall_risk_score.clamp(0.0, 100.0);
        let risk_frac = (risk_clamped / 100.0).clamp(0.0, 1.0);
        let contradiction_count = report.contradictions.len();
        let hover_bg = theme.surface_hover;

        // Top Verdict Card
        let mut hero_card = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .p(px(10.0))
            .rounded(px(10.0))
            .bg(verdict_bg)
            .border_1()
            .border_color(verdict_fg.opacity(if theme.is_dark { 0.36 } else { 0.24 }))
            .child(
                div()
                    .flex()
                    .items_start()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(6.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .pt(px(2.0))
                                    .flex_shrink_0()
                                    .child(icon(verdict_icon, 15.0, verdict_fg)),
                            )
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.5))
                                    .line_height(px(17.0))
                                    .text_color(verdict_fg)
                                    .flex_1()
                                    .min_w_0()
                                    .child(tr(
                                        lang,
                                        report.verdict.label_zh(),
                                        report.verdict.label_en(),
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .flex_shrink_0()
                            .child(
                                div()
                                    .font(mono_font())
                                    .font_weight(FontWeight::BOLD)
                                    .text_size(px(13.0))
                                    .line_height(px(16.0))
                                    .text_color(verdict_fg)
                                    .px(px(6.0))
                                    .py(px(2.0))
                                    .rounded(px(6.0))
                                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.88 }))
                                    .whitespace_nowrap()
                                    .child(match lang {
                                        Lang::Zh => format!("风险 {risk_clamped:.0}"),
                                        Lang::En => format!("Risk {risk_clamped:.0}"),
                                    }),
                            )
                            .child(
                                div()
                                    .id("v2-auth-reanalyze")
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(24.0))
                                    .rounded(px(6.0))
                                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.88 }))
                                    .border_1()
                                    .border_color(theme.border_subtle)
                                    .flex_shrink_0()
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(hover_bg))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.reanalyze_ai_detect(cx);
                                    }))
                                    .child(icon(IconName::RefreshCw, 12.5, theme.text_secondary)),
                            ),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .h(px(4.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(verdict_fg.opacity(0.18))
                    .overflow_hidden()
                    .child(
                        div()
                            .h_full()
                            .w(relative(risk_frac))
                            .rounded(px(RADIUS_PILL))
                            .bg(verdict_fg),
                    ),
            );

        // Status chips strip (contradiction count, magic spoofing, neural status)
        let mut status_chips = div().flex().flex_wrap().items_center().gap(px(4.0)).w_full();
        let mut has_status_chip = false;
        if contradiction_count > 0 {
            has_status_chip = true;
            status_chips = status_chips.child(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("{contradiction_count} 项矛盾"),
                        Lang::En => format!("{contradiction_count} conflict(s)"),
                    },
                    theme.danger_soft,
                    theme.danger,
                )
                .px(px(6.5))
                .py(px(1.5)),
            );
        }
        if report.container.magic.spoofing_detected {
            has_status_chip = true;
            status_chips = status_chips.child(
                pill_badge(
                    tr(lang, "扩展名伪装", "Ext Spoofed"),
                    theme.danger_soft,
                    theme.danger,
                )
                .px(px(6.5))
                .py(px(1.5)),
            );
        }
        if cache.ensemble_running {
            has_status_chip = true;
            status_chips = status_chips.child(
                pill_badge(
                    tr(lang, "多模型联合复核中", "Ensemble Running"),
                    theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.90 }),
                    theme.indigo,
                )
                .px(px(6.5))
                .py(px(1.5)),
            );
        } else if let Some(ref ens) = report.neural_ensemble {
            has_status_chip = true;
            let (_, ens_fg, _) = ensemble_recommendation_palette(ens.recommendation, theme);
            status_chips = status_chips.child(
                pill_badge(
                    ensemble_recommendation_short_label(ens.recommendation, lang),
                    theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.90 }),
                    ens_fg,
                )
                .px(px(6.5))
                .py(px(1.5)),
            );
        } else if cache.neural_running {
            has_status_chip = true;
            status_chips = status_chips.child(
                pill_badge(
                    tr(lang, "ONNX 推理中", "ONNX Running"),
                    theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.90 }),
                    theme.indigo,
                )
                .px(px(6.5))
                .py(px(1.5)),
            );
        } else if let Some(ref nr) = report.ai_report.neural_result {
            has_status_chip = true;
            let ai_pct = (nr.ai_probability * 100.0).clamp(0.0, 100.0);
            status_chips = status_chips.child(
                pill_badge(
                    format!("ONNX {ai_pct:.0}%"),
                    theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.90 }),
                    verdict_fg,
                )
                .px(px(6.5))
                .py(px(1.5)),
            );
        }
        if has_status_chip {
            hero_card = hero_card.child(status_chips);
        }

        // Plain-language summary (1-2 lines)
        hero_card = hero_card.child(
            div()
                .text_xs()
                .line_height(px(16.5))
                .text_color(theme.text_primary)
                .w_full()
                .child(match lang {
                    Lang::Zh => report.summary_zh.clone(),
                    Lang::En => report.summary_en.clone(),
                }),
        );

        let caveat_row = div()
            .flex()
            .items_start()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .pt(px(2.0))
                    .flex_shrink_0()
                    .child(icon(IconName::Info, 11.0, theme.text_muted)),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .line_height(px(14.5))
                    .text_color(theme.text_muted)
                    .flex_1()
                    .min_w_0()
                    .child(match lang {
                        Lang::Zh => report.caveat_zh.clone(),
                        Lang::En => report.caveat_en.clone(),
                    }),
            );

        // Action Row: Primary Workbench CTA + Secondary Export HTML + small JSON button
        let action_row = div()
            .flex()
            .items_center()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .child(
                compact_button_with_icon(
                    "v2-auth-open-workbench",
                    IconName::Maximize2,
                    tr(lang, "打开完整取证工作台", "Full Workbench"),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .overflow_hidden()
                .px(px(7.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.open_authenticity_workbench(AuthenticityModalTab::ChainAndTimeline, cx);
                })),
            )
            .child(
                compact_button_with_icon(
                    "v2-auth-export-html",
                    IconName::Download,
                    tr(lang, "导出 HTML", "HTML"),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .flex_shrink_0()
                .overflow_hidden()
                .px(px(7.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.request_pending_action(PendingAppAction::ExportAuthenticityHtml, cx);
                })),
            )
            .child(
                compact_button(
                    "v2-auth-export-json",
                    "JSON",
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .flex_shrink_0()
                .overflow_hidden()
                .px(px(7.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.request_pending_action(PendingAppAction::ExportAuthenticityJson, cx);
                })),
            );

        // 4 Compact Segmented Sub-Tabs
        let active_subtab = snap.authenticity_subtab;
        let subtab_items: [(AuthenticitySubTab, &'static str, &'static str); 4] = [
            (
                AuthenticitySubTab::Overview,
                "v2-auth-subtab-overview",
                tr(lang, "总览", "Overview"),
            ),
            (
                AuthenticitySubTab::TamperCanvas,
                "v2-auth-subtab-tamper",
                tr(lang, "篡改画布", "Tamper"),
            ),
            (
                AuthenticitySubTab::Provenance,
                "v2-auth-subtab-provenance",
                tr(lang, "溯源链路", "Origin"),
            ),
            (
                AuthenticitySubTab::AiModels,
                "v2-auth-subtab-ai",
                tr(lang, "AI 模型", "AI"),
            ),
        ];

        let mut subtab_bar = segmented_pill_container(theme).w_full().min_w_0();
        for (subtab, btn_id, label) in subtab_items {
            subtab_bar = subtab_bar.child(
                segmented_pill_item(btn_id, label, active_subtab == subtab, theme)
                    .flex_1()
                    .min_w_0()
                    .px(px(4.0))
                    .overflow_hidden()
                    .whitespace_nowrap()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_authenticity_subtab(subtab, cx);
                    })),
            );
        }

        let show_region_impact = active_subtab == AuthenticitySubTab::Overview
            && (report.ai_report.neural_result.is_some() || report.neural_ensemble.is_some())
            && onnx_ai::is_runtime_installed()
            && !onnx_ai::cached_runnable_presets(snap.ai_custom_model_path.as_deref()).is_empty();

        drawer_section(theme)
            .child(hero_card)
            .child(caveat_row)
            .child(action_row)
            .child(div().flex().w_full().gap(px(4.)).children([
                ("auth-why", IconName::Info, tr(lang,"判定依据","Why?"), AuthenticityModalTab::Explanation),
                ("auth-select", IconName::Scan, tr(lang,"框选截图","Select"), AuthenticityModalTab::Selection),
                ("auth-votes", IconName::Layers, tr(lang,"共识热图","Votes"), AuthenticityModalTab::Consensus),
            ].map(|(id, ico, title, tab)| {
                compact_button_with_icon(id,ico,title,ButtonVariant::SoftAccent,false,theme)
                    .px(px(3.)).flex_1().min_w_0()
                    .on_click(cx.listener(move |this,_,_,cx| this.open_authenticity_workbench(tab,cx)))
            })))
            .child(subtab_bar)
            .when(show_region_impact, |el| {
                el.child(self.render_region_impact_entry(false, lang, theme, cx))
            })
    }

    /// Renders a single clickable pillar card in the 2×4 8-Dimension Forensic Checklist Grid.
    fn render_authenticity_pillar_card(
        &self,
        pillar: &PillarSummary,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> impl IntoElement {
        let (badge_bg, status_fg) = pillar_status_palette(pillar.status, theme);
        let title = pillar_drawer_short_title(pillar, lang);
        let headline_raw = match lang {
            Lang::Zh => pillar.headline_zh.as_str(),
            Lang::En => pillar.headline_en.as_str(),
        };
        let headline = clamp_drawer_takeaway(headline_raw, lang);
        let pillar_id = pillar.id.clone();
        let hover_bg = theme.surface_hover;
        let border_col = match pillar.status {
            PillarStatus::Alert => theme.danger.opacity(if theme.is_dark { 0.42 } else { 0.30 }),
            PillarStatus::Warning => theme.warning.opacity(if theme.is_dark { 0.36 } else { 0.25 }),
            _ => theme.border_subtle,
        };

        div()
            .id(("v2-auth-pillar", u64::from(pillar.index)))
            .flex()
            .flex_col()
            .gap(px(4.0))
            .flex_1()
            .min_w_0()
            .px(px(9.0))
            .py(px(7.5))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(border_col)
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.handle_pillar_click(&pillar_id, cx);
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .flex_1()
                            .min_w_0()
                            .child(status_dot(status_fg))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.0))
                                    .line_height(px(14.5))
                                    .text_color(theme.text_primary)
                                    .flex_1()
                                    .min_w_0()
                                    .overflow_hidden()
                                    .whitespace_nowrap()
                                    .text_ellipsis()
                                    .child(title),
                            ),
                    )
                    .when(pillar.finding_count > 0, |row| {
                        row.child(
                            div()
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(badge_bg)
                                .font(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(9.5))
                                .line_height(px(12.0))
                                .text_color(status_fg)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format!("{}", pillar.finding_count)),
                        )
                    }),
            )
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .text_size(px(10.5))
                    .line_height(px(14.5))
                    .text_color(theme.text_muted)
                    .child(headline),
            )
    }

    /// Renders a single stacked Cross-Check Contradiction card with Severity + Evidence Tier badges.
    fn render_contradiction_card(
        &self,
        finding: &ContradictionFinding,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let (sev_label, sev_bg, sev_fg) =
            contradiction_severity_badge(finding.severity, lang, theme);
        let (tier_bg, tier_fg) = evidence_tier_palette(finding.tier, theme);
        let tier_label = tr(lang, finding.tier.label_zh(), finding.tier.label_en());
        let title = match lang {
            Lang::Zh => finding.title_zh.clone(),
            Lang::En => finding.title_en.clone(),
        };
        let detail = match lang {
            Lang::Zh => finding.detail_zh.clone(),
            Lang::En => finding.detail_en.clone(),
        };
        let explain = match lang {
            Lang::Zh => finding.explain_zh.clone(),
            Lang::En => finding.explain_en.clone(),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(4.5))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(sev_fg.opacity(if theme.is_dark { 0.36 } else { 0.24 }))
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(4.0))
                    .w_full()
                    .child(pill_badge(sev_label, sev_bg, sev_fg).px(px(6.0)).py(px(1.5)))
                    .child(
                        pill_badge(tier_label, tier_bg, tier_fg)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .line_height(px(16.0))
                    .text_color(theme.text_primary)
                    .w_full()
                    .child(title),
            )
            .when(!detail.is_empty(), |el| {
                el.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(15.0))
                        .text_color(theme.text_secondary)
                        .w_full()
                        .child(detail),
                )
            })
            .when(!explain.is_empty(), |el| {
                el.child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.5))
                        .text_color(theme.text_muted)
                        .w_full()
                        .child(explain),
                )
            })
    }

    /// Sub-Tab 1: 「总览与矛盾」 (`AuthenticitySubTab::Overview`).
    fn render_authenticity_overview_subtab(
        &self,
        snap: &RenderTabSnapshot,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        // 0. Compact Multi-Model Ensemble Verdict Banner (shown right under Verdict Header when ensemble has run)
        let sec_ensemble_banner = report.neural_ensemble.as_ref().map(|ens| {
            self.render_overview_ensemble_banner(ens, snap.forensic_overlay, lang, theme, cx)
        });

        // 1. 8-Dimension Forensic Checklist Grid (2 columns × 4 rows)
        let mut grid_rows = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
        for pair in report.pillars.chunks(2) {
            let mut row = div().flex().gap(px(6.0)).w_full().min_w_0();
            for p in pair {
                row = row.child(self.render_authenticity_pillar_card(p, lang, theme, cx));
            }
            if pair.len() == 1 {
                row = row.child(div().flex_1().min_w_0());
            }
            grid_rows = grid_rows.child(row);
        }

        let sec_pillars = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "8 维取证清单", "8-Pillar Checklist"),
                Some(tr(lang, "点击跳转详情", "Click to inspect").into()),
                theme,
            ))
            .child(grid_rows);

        // 2. Cross-Check Contradictions Section
        let mut sec_contradictions = drawer_section(theme).child(drawer_section_header(
            tr(lang, "交叉印证与矛盾", "Cross-Check Contradictions"),
            Some(
                match lang {
                    Lang::Zh => format!("{} 项", report.contradictions.len()),
                    Lang::En => format!("{} item(s)", report.contradictions.len()),
                }
                .into(),
            ),
            theme,
        ));

        if report.contradictions.is_empty() {
            sec_contradictions = sec_contradictions.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(7.0))
                    .w_full()
                    .min_w_0()
                    .px(px(10.0))
                    .py(px(9.0))
                    .rounded(px(8.0))
                    .bg(theme.success_soft)
                    .border_1()
                    .border_color(theme.success.opacity(if theme.is_dark { 0.34 } else { 0.24 }))
                    .child(icon(IconName::CheckCircle, 14.0, theme.success))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_xs()
                            .line_height(px(16.0))
                            .text_color(theme.success)
                            .flex_1()
                            .min_w_0()
                            .child(tr(
                                lang,
                                "交叉印证一致 · 未发现明显矛盾",
                                "Cross-check consistent · No contradictions found",
                            )),
                    ),
            );
        } else {
            let mut list = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
            for finding in &report.contradictions {
                list = list.child(self.render_contradiction_card(finding, lang, theme));
            }
            sec_contradictions = sec_contradictions.child(list);
        }

        // 3. Quick Container & Magic Summary Card
        let magic = &report.container.magic;
        let boundary = &magic.boundary;
        let (ext_badge_lbl, ext_badge_bg, ext_badge_fg) = if magic.spoofing_detected {
            (
                tr(lang, "扩展名伪装警告", "Extension Spoofed"),
                theme.danger_soft,
                theme.danger,
            )
        } else {
            (tr(lang, "正常", "Matched"), theme.success_soft, theme.success)
        };
        let declared_ext_text = magic
            .declared_extension
            .as_deref()
            .map(|e| format!(".{e}"))
            .unwrap_or_else(|| tr(lang, "无扩展名", "No ext").to_string());

        let (poly_label, poly_bg, poly_fg) = if boundary.polyglot_detected {
            let fmt = boundary
                .trailing_magic_format
                .map(|f| f.label())
                .unwrap_or("Binary");
            (
                match lang {
                    Lang::Zh => format!("多态附加 {fmt} ({})", format_bytes(boundary.trailing_byte_count)),
                    Lang::En => format!("Polyglot {fmt} ({})", format_bytes(boundary.trailing_byte_count)),
                },
                theme.danger_soft,
                theme.danger,
            )
        } else if boundary.trailing_byte_count > 0 {
            (
                match lang {
                    Lang::Zh => format!("尾部附加 {}", format_bytes(boundary.trailing_byte_count)),
                    Lang::En => format!("Trailing {}", format_bytes(boundary.trailing_byte_count)),
                },
                theme.warning_soft,
                theme.warning,
            )
        } else if boundary.container_truncated {
            (
                tr(lang, "容器截断", "Truncated").to_string(),
                theme.warning_soft,
                theme.warning,
            )
        } else {
            (
                tr(lang, "边界完整 · 无尾部载荷", "Clean Boundary").to_string(),
                theme.success_soft,
                theme.success,
            )
        };

        let codec_line = if let Some(ref jpeg) = report.container.codec.jpeg {
            let q = jpeg
                .estimated_ijg_quality
                .map(|v| format!("Q{v}"))
                .unwrap_or_else(|| "Q?".to_string());
            let enc = if jpeg.matched_encoder_profiles.is_empty() {
                String::new()
            } else {
                format!(" · {}", jpeg.matched_encoder_profiles[0])
            };
            format!("JPEG {q} · {} · {}{enc}", jpeg.chroma_subsampling, jpeg.encoding_mode)
        } else if let Some(ref png) = report.container.codec.png {
            let enc = if png.inferred_encoders.is_empty() {
                png.idat_size_pattern.clone()
            } else {
                png.inferred_encoders[0].clone()
            };
            format!("PNG {}-bit {} · {enc}", png.bit_depth, png.color_type)
        } else {
            match lang {
                Lang::Zh => report.container.codec.summary_zh.clone(),
                Lang::En => report.container.codec.summary_en.clone(),
            }
        };

        let container_card = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(if magic.spoofing_detected || boundary.polyglot_detected {
                theme.danger.opacity(if theme.is_dark { 0.36 } else { 0.24 })
            } else {
                theme.border_subtle
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(11.0))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(format!("{} ({declared_ext_text})", magic.format_label)),
                    )
                    .child(
                        pill_badge(ext_badge_lbl, ext_badge_bg, ext_badge_fg)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        pill_badge(poly_label, poly_bg, poly_fg)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(10.5))
                    .line_height(px(15.0))
                    .text_color(theme.text_secondary)
                    .w_full()
                    .child(codec_line),
            )
            .child(
                div().flex().justify_end().w_full().pt(px(1.0)).child(
                    compact_button_with_icon(
                        "v2-auth-open-container-modal",
                        IconName::Code,
                        tr(lang, "查看 EXIF / XMP / 编码详情", "Inspect Metadata & Codec"),
                        ButtonVariant::Ghost,
                        false,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(7.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.open_authenticity_workbench(
                            AuthenticityModalTab::MetadataAndC2pa,
                            cx,
                        );
                    })),
                ),
            );

        // 4. One-Click Strip AI Traces (preserved for PNG tabs when AI metadata/watermark exists)
        let ai_rep = &report.ai_report;
        let has_removable_ai_traces = ai_rep.ai_metadata.is_some()
            || ai_rep.c2pa.is_some()
            || ai_rep.national_aigc.is_some()
            || ai_rep.stealth_watermark.is_some();

        let sec_container = if has_removable_ai_traces {
            drawer_section(theme)
                .child(drawer_section_header(
                    tr(lang, "容器与魔数指纹", "Container & Magic"),
                    None,
                    theme,
                ))
                .child(container_card)
        } else {
            drawer_section_last()
                .child(drawer_section_header(
                    tr(lang, "容器与魔数指纹", "Container & Magic"),
                    None,
                    theme,
                ))
                .child(container_card)
        };

        let sec_strip = has_removable_ai_traces.then(|| {
            let has_stealth = ai_rep.stealth_watermark.is_some();
            let strip_stealth = snap
                .ai_detect_cache
                .as_ref()
                .is_none_or(|c| c.strip_stealth_alpha);
            let hover_bg = theme.surface_hover;

            let stealth_toggle_chip = (snap.is_png && has_stealth).then(|| {
                let check_bg = if strip_stealth {
                    theme.accent
                } else {
                    theme.subcard_bg
                };
                let check_border = if strip_stealth {
                    theme.accent
                } else {
                    theme.border_strong
                };
                div()
                    .id("v2-ai-strip-stealth-toggle")
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .w_full()
                    .min_w_0()
                    .px(px(9.0))
                    .py(px(7.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(if strip_stealth {
                        theme.accent_border
                    } else {
                        theme.border_subtle
                    })
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.toggle_ai_strip_stealth_alpha(cx);
                    }))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.5))
                            .text_color(theme.text_primary)
                            .min_w_0()
                            .flex_1()
                            .truncate()
                            .child(tr(
                                lang,
                                "同时清除 Alpha 隐形水印 (Stealth)",
                                "Also clear Alpha Stealth watermark",
                            )),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(17.0))
                            .rounded(px(5.0))
                            .bg(check_bg)
                            .border_1()
                            .border_color(check_border)
                            .flex_shrink_0()
                            .when(strip_stealth, |el| {
                                el.child(icon(IconName::Check, 11.5, theme.text_on_accent))
                            }),
                    )
            });

            drawer_section_last()
                .child(drawer_section_header(
                    tr(lang, "一键清理 AI 痕迹", "Strip AI Traces"),
                    None,
                    theme,
                ))
                .when(snap.is_png, |el| {
                    el.child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .when_some(stealth_toggle_chip, |col, chip| col.child(chip))
                            .child(
                                rounded_button_with_icon(
                                    "v2-ai-strip-traces",
                                    IconName::Trash,
                                    tr(lang, "一键清除 AI 标识", "Strip All AI Traces"),
                                    ButtonVariant::Danger,
                                    false,
                                    theme,
                                )
                                .w_full()
                                .overflow_hidden()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.strip_ai_traces_action(cx);
                                })),
                            ),
                    )
                })
                .when(!snap.is_png, |el| {
                    el.child(
                        compact_button_with_icon(
                            "v2-ai-convert-to-png",
                            IconName::RefreshCw,
                            tr(lang, "转为 PNG 以清除元数据", "Convert to PNG to Strip Metadata"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .w_full()
                        .overflow_hidden()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.convert_active_tab_to_png_action(cx);
                        })),
                    )
                })
        });

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .when_some(sec_ensemble_banner, |el, banner| el.child(banner))
            .child(sec_pillars)
            .child(sec_contradictions)
            .child(sec_container)
            .when_some(sec_strip, |el, s| el.child(s))
    }

    /// Sub-Tab 2: 「篡改画布」 (`AuthenticitySubTab::TamperCanvas`).
    fn render_authenticity_tamper_subtab(
        &self,
        snap: &RenderTabSnapshot,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let active_overlay = snap.forensic_overlay;
        let hover_bg = theme.surface_hover;
        let ensemble_ref = report.neural_ensemble.as_ref();

        let render_overlay_card = |mode: ForensicCanvasOverlay, cx: &mut Context<Self>| {
            let is_active = active_overlay == mode;
            let is_neural = mode == ForensicCanvasOverlay::NeuralLocal;
            let is_local_faceswap = is_neural
                && ensemble_ref.is_some_and(|e| {
                    e.recommendation == EnsembleRecommendationKind::LocalFaceSwapOrInpaint
                });
            let (ico, title, sub) = forensic_overlay_card_meta(mode, lang);
            let btn_id: &'static str = match mode {
                ForensicCanvasOverlay::NeuralLocal => "v2-auth-ov-neural-local",
                ForensicCanvasOverlay::Ela => "v2-auth-ov-ela",
                ForensicCanvasOverlay::BlockGrid => "v2-auth-ov-blockgrid",
                ForensicCanvasOverlay::CopyMove => "v2-auth-ov-copymove",
                ForensicCanvasOverlay::PatchHeatmap => "v2-auth-ov-heatmap",
                ForensicCanvasOverlay::NoiseResidual => "v2-auth-ov-noise",
                ForensicCanvasOverlay::FftSpectrum => "v2-auth-ov-fft",
                ForensicCanvasOverlay::None => "v2-auth-ov-none",
            };

            let (active_bg, active_border, active_fg) = if is_neural {
                if is_local_faceswap {
                    (
                        theme.danger_soft,
                        theme.danger.opacity(if theme.is_dark { 0.45 } else { 0.34 }),
                        theme.danger,
                    )
                } else {
                    (
                        theme.indigo_soft,
                        theme.indigo.opacity(if theme.is_dark { 0.45 } else { 0.34 }),
                        theme.indigo,
                    )
                }
            } else {
                (theme.accent_soft, theme.accent_border, theme.accent)
            };

            let inactive_ico_fg = if is_neural {
                if is_local_faceswap {
                    theme.danger
                } else {
                    theme.indigo
                }
            } else {
                theme.text_secondary
            };

            let neural_status_pill = is_neural.then(|| {
                if let Some(ens) = ensemble_ref {
                    let face_n = ens.detected_faces.len();
                    let lbl = if face_n > 0 {
                        match lang {
                            Lang::Zh => format!("已就绪 · {face_n} 人脸"),
                            Lang::En => format!("Ready · {face_n} face(s)"),
                        }
                    } else {
                        tr(lang, "已就绪 · 局部网格", "Ready · Grid").to_string()
                    };
                    let (p_bg, p_fg) = if is_local_faceswap {
                        (theme.danger_soft, theme.danger)
                    } else {
                        (theme.indigo_soft, theme.indigo)
                    };
                    pill_badge(lbl, p_bg, p_fg)
                        .px(px(5.5))
                        .py(px(1.0))
                        .text_size(px(9.5))
                        .flex_shrink_0()
                } else {
                    pill_badge(
                        tr(lang, "需联合复核", "Run Ensemble"),
                        theme.slate_badge_bg,
                        theme.slate_badge_fg,
                    )
                    .px(px(5.5))
                    .py(px(1.0))
                    .text_size(px(9.5))
                    .flex_shrink_0()
                }
            });

            div()
                .id(btn_id)
                .flex()
                .flex_col()
                .gap(px(3.0))
                .flex_1()
                .min_w_0()
                .px(px(8.0))
                .py(px(7.0))
                .rounded(px(8.0))
                .bg(if is_active {
                    active_bg
                } else {
                    theme.subcard_bg
                })
                .border_1()
                .border_color(if is_active {
                    active_border
                } else if is_neural && is_local_faceswap {
                    theme.danger.opacity(if theme.is_dark { 0.34 } else { 0.24 })
                } else {
                    theme.border_subtle
                })
                .cursor_pointer()
                .hover(move |s| if is_active { s } else { s.bg(hover_bg) })
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.toggle_forensic_overlay(mode, cx);
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .flex_1()
                                .min_w_0()
                                .child(icon(
                                    ico,
                                    12.5,
                                    if is_active {
                                        active_fg
                                    } else {
                                        inactive_ico_fg
                                    },
                                ))
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_size(px(11.0))
                                        .line_height(px(14.5))
                                        .text_color(if is_active {
                                            active_fg
                                        } else {
                                            theme.text_primary
                                        })
                                        .flex_1()
                                        .min_w_0()
                                        .overflow_hidden()
                                        .whitespace_nowrap()
                                        .text_ellipsis()
                                        .child(title),
                                ),
                        )
                        .when_some(neural_status_pill, |row, pill| row.child(pill)),
                )
                .child(
                    div()
                        .flex()
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .text_size(px(10.0))
                                .line_height(px(13.5))
                                .text_color(theme.text_muted)
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .text_ellipsis()
                                .child(sub),
                        ),
                )
        };

        // 1. 7 Interactive Canvas Overlay Cards (featured NeuralLocal row + 2 columns × 3 rows)
        let mut overlay_rows = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
        if ForensicCanvasOverlay::ACTIVE_MODES.contains(&ForensicCanvasOverlay::NeuralLocal) {
            overlay_rows = overlay_rows.child(
                div()
                    .flex()
                    .w_full()
                    .min_w_0()
                    .child(render_overlay_card(ForensicCanvasOverlay::NeuralLocal, cx)),
            );
        }
        let classic_modes: Vec<ForensicCanvasOverlay> = ForensicCanvasOverlay::ACTIVE_MODES
            .iter()
            .copied()
            .filter(|&m| m != ForensicCanvasOverlay::NeuralLocal)
            .collect();
        for pair in classic_modes.chunks(2) {
            let mut row = div().flex().gap(px(6.0)).w_full().min_w_0();
            for &mode in pair {
                row = row.child(render_overlay_card(mode, cx));
            }
            if pair.len() == 1 {
                row = row.child(div().flex_1().min_w_0());
            }
            overlay_rows = overlay_rows.child(row);
        }

        let needs_ensemble_for_neural_overlay =
            active_overlay == ForensicCanvasOverlay::NeuralLocal && ensemble_ref.is_none();

        let sec_overlays = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "7 合 1 实时取证画布叠加", "7-in-1 Forensic Canvas Overlays"),
                active_overlay
                    .is_active()
                    .then(|| tr(lang, active_overlay.label_zh(), active_overlay.label_en()).into()),
                theme,
            ))
            .child(overlay_rows)
            .when(active_overlay.is_active(), |el| {
                el.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .px(px(9.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(theme.accent_border.opacity(0.65))
                        .child(
                            div()
                                .text_size(px(11.0))
                                .line_height(px(15.5))
                                .text_color(theme.text_secondary)
                                .w_full()
                                .min_w_0()
                                .child(tr(
                                    lang,
                                    active_overlay.guide_zh(),
                                    active_overlay.guide_en(),
                                )),
                        )
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .items_center()
                                .justify_end()
                                .gap(px(5.0))
                                .w_full()
                                .when(needs_ensemble_for_neural_overlay, |row| {
                                    row.child(
                                        compact_button_with_icon(
                                            "v2-auth-ov-run-ensemble",
                                            IconName::Cpu,
                                            tr(lang, "启动多模型联合复核", "Run Ensemble"),
                                            ButtonVariant::Primary,
                                            false,
                                            theme,
                                        )
                                        .h(px(24.0))
                                        .px(px(8.0))
                                        .on_click(cx.listener(|this, _, _, cx| {
                                            this.run_multi_model_ensemble(cx);
                                        })),
                                    )
                                })
                                .child(
                                    compact_button_with_icon(
                                        "v2-auth-ov-clear",
                                        IconName::EyeOff,
                                        tr(lang, "关闭画布叠加", "Disable Overlay"),
                                        ButtonVariant::Secondary,
                                        false,
                                        theme,
                                    )
                                    .h(px(24.0))
                                    .px(px(8.0))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.clear_forensic_overlay(cx);
                                    })),
                                ),
                        ),
                )
            })
            .when(!snap.has_decoded_image, |el| {
                el.child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.0))
                        .text_color(theme.text_muted)
                        .child(tr(
                            lang,
                            "当前图像尚未解码像素，画布叠加需先修复或解码成功。",
                            "Decoded pixels unavailable; repair or decode image to project overlays.",
                        )),
                )
            });

        // 2. ELA Live Tuning Controls
        let cur_q = snap.ela_quality;
        let cur_s = snap.ela_scale;
        let ela_score = report.ela.anomaly_score.clamp(0.0, 100.0);
        let ela_col = ai_score_bar_color(ela_score, theme);

        let mut q_row = div().flex().items_center().gap(px(4.0)).w_full().min_w_0();
        for q in [70u8, 80, 85, 90, 95] {
            let active = cur_q == q;
            q_row = q_row.child(
                compact_button(
                    ("v2-auth-ela-q", u64::from(q)),
                    format!("Q{q}"),
                    if active {
                        ButtonVariant::SoftAccent
                    } else {
                        ButtonVariant::Secondary
                    },
                    active,
                    theme,
                )
                .flex_1()
                .h(px(24.0))
                .px(px(4.0))
                .overflow_hidden()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_ela_params_action(q, cur_s, cx);
                })),
            );
        }

        let mut gain_row = div().flex().items_center().gap(px(4.0)).w_full().min_w_0();
        for (idx, gain) in [10.0f32, 15.0, 20.0, 30.0].into_iter().enumerate() {
            let active = (cur_s - gain).abs() < 0.5;
            gain_row = gain_row.child(
                compact_button(
                    ("v2-auth-ela-gain", idx as u64),
                    format!("{gain:.0}×"),
                    if active {
                        ButtonVariant::SoftAccent
                    } else {
                        ButtonVariant::Secondary
                    },
                    active,
                    theme,
                )
                .flex_1()
                .h(px(24.0))
                .px(px(4.0))
                .overflow_hidden()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_ela_params_action(cur_q, gain, cx);
                })),
            );
        }

        let sec_ela = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "ELA 实时参数调优", "ELA Live Tuning"),
                Some(
                    match lang {
                        Lang::Zh => format!("异常 {ela_score:.0} · {} 热点", report.ela.hotspot_rects.len()),
                        Lang::En => format!("Score {ela_score:.0} · {} hotspot(s)", report.ela.hotspot_rects.len()),
                    }
                    .into(),
                ),
                theme,
            ))
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .px(px(9.0))
                    .py(px(8.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(theme.text_secondary)
                                    .whitespace_nowrap()
                                    .child(tr(lang, "重压缩质量 (Quality Q)", "Recompression Quality")),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_size(px(10.5))
                                    .text_color(ela_col)
                                    .whitespace_nowrap()
                                    .flex_shrink_0()
                                    .child(format!("Q{cur_q} · {cur_s:.0}×")),
                            ),
                    )
                    .child(q_row)
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "残差增益倍数 (Gain)", "Error Amplification Gain")),
                    )
                    .child(gain_row)
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.text_muted)
                            .w_full()
                            .child(match lang {
                                Lang::Zh => report.ela.summary_zh.clone(),
                                Lang::En => report.ela.summary_en.clone(),
                            }),
                    ),
            );

        // 3. JPEG Block Grid & Copy-Move Summary Cards
        let bg_rep = &report.block_grid;
        let cm_rep = &report.copy_move;
        let (off_x, off_y) = bg_rep.dominant_offset;

        let block_grid_card = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(if bg_rep.is_cropped_grid {
                theme.warning.opacity(if theme.is_dark { 0.36 } else { 0.26 })
            } else {
                theme.border_subtle
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.5))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(tr(lang, "JPEG 8×8 网格与幽灵", "JPEG 8x8 Grid & Ghost")),
                    )
                    .child(
                        pill_badge(
                            if bg_rep.is_cropped_grid {
                                tr(lang, "网格偏移", "Cropped Grid")
                            } else {
                                tr(lang, "网格对齐", "Aligned")
                            },
                            if bg_rep.is_cropped_grid {
                                theme.warning_soft
                            } else {
                                theme.success_soft
                            },
                            if bg_rep.is_cropped_grid {
                                theme.warning
                            } else {
                                theme.success
                            },
                        )
                        .px(px(6.0))
                        .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        pill_badge(
                            format!("Offset ({off_x}, {off_y})"),
                            theme.card_bg,
                            theme.text_secondary,
                        )
                        .px(px(6.0))
                        .py(px(1.5)),
                    )
                    .child(
                        pill_badge(
                            match lang {
                                Lang::Zh => format!("块效应 {:.0}", bg_rep.blockiness_score),
                                Lang::En => format!("Block {:.0}", bg_rep.blockiness_score),
                            },
                            theme.card_bg,
                            theme.text_secondary,
                        )
                        .px(px(6.0))
                        .py(px(1.5)),
                    )
                    .child(
                        pill_badge(
                            match lang {
                                Lang::Zh => format!("幽灵差异 {:.0}", bg_rep.ghost_variance_score),
                                Lang::En => format!("Ghost {:.0}", bg_rep.ghost_variance_score),
                            },
                            theme.card_bg,
                            theme.text_secondary,
                        )
                        .px(px(6.0))
                        .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(15.5))
                    .text_color(theme.text_muted)
                    .w_full()
                    .child(match lang {
                        Lang::Zh => bg_rep.summary_zh.clone(),
                        Lang::En => bg_rep.summary_en.clone(),
                    }),
            );

        let mut copy_move_card = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(if !cm_rep.matches.is_empty() {
                theme.danger.opacity(if theme.is_dark { 0.36 } else { 0.25 })
            } else {
                theme.border_subtle
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.5))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(tr(lang, "Copy-Move 克隆检测", "Copy-Move Clone Detection")),
                    )
                    .child(
                        pill_badge(
                            match lang {
                                Lang::Zh => format!("{} 组克隆", cm_rep.matches.len()),
                                Lang::En => format!("{} pair(s)", cm_rep.matches.len()),
                            },
                            if cm_rep.matches.is_empty() {
                                theme.success_soft
                            } else {
                                theme.danger_soft
                            },
                            if cm_rep.matches.is_empty() {
                                theme.success
                            } else {
                                theme.danger
                            },
                        )
                        .px(px(6.0))
                        .py(px(1.5)),
                    ),
            );

        if !cm_rep.matches.is_empty() {
            let mut match_rows = div().flex().flex_col().gap(px(3.5)).w_full().min_w_0();
            for m in cm_rep.matches.iter().take(4) {
                match_rows = match_rows.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .px(px(7.0))
                        .py(px(4.0))
                        .rounded(px(6.0))
                        .bg(theme.card_bg)
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_secondary)
                                .flex_1()
                                .min_w_0()
                                .truncate()
                                .child(format!(
                                    "({},{}) → ({},{}) · {}×{}",
                                    m.src_x, m.src_y, m.dst_x, m.dst_y, m.width, m.height
                                )),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(10.0))
                                .text_color(theme.danger)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format!("{:.1}%", m.similarity)),
                        ),
                );
            }
            copy_move_card = copy_move_card.child(match_rows);
        }

        copy_move_card = copy_move_card.child(
            div()
                .text_size(px(11.0))
                .line_height(px(15.5))
                .text_color(theme.text_muted)
                .w_full()
                .child(match lang {
                    Lang::Zh => cm_rep.summary_zh.clone(),
                    Lang::En => cm_rep.summary_en.clone(),
                }),
        );

        let has_thumb = report.exif_thumbnail.is_some();
        let sec_grid_cm = if has_thumb {
            drawer_section(theme)
                .child(drawer_section_header(
                    tr(lang, "块网格与克隆检测摘要", "Block Grid & Copy-Move"),
                    None,
                    theme,
                ))
                .child(block_grid_card)
                .child(copy_move_card)
        } else {
            drawer_section_last()
                .child(drawer_section_header(
                    tr(lang, "块网格与克隆检测摘要", "Block Grid & Copy-Move"),
                    None,
                    theme,
                ))
                .child(block_grid_card)
                .child(copy_move_card)
        };

        // 4. EXIF Embedded Thumbnail Comparison Card (if present)
        let sec_thumb = report.exif_thumbnail.as_ref().map(|thumb| {
            let mismatch = thumb.mismatch_detected;
            let border_col = if mismatch {
                theme.danger.opacity(if theme.is_dark { 0.40 } else { 0.28 })
            } else {
                theme.border_subtle
            };
            drawer_section_last()
                .child(drawer_section_header(
                    tr(lang, "EXIF 内嵌缩略图比对", "EXIF Thumbnail Comparison"),
                    Some(
                        format!("{}×{}", thumb.thumb_width, thumb.thumb_height).into(),
                    ),
                    theme,
                ))
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .px(px(9.0))
                        .py(px(8.0))
                        .rounded(px(8.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(border_col)
                        .when(mismatch, |el| {
                            el.child(
                                div()
                                    .flex()
                                    .items_start()
                                    .gap(px(5.0))
                                    .w_full()
                                    .min_w_0()
                                    .px(px(7.0))
                                    .py(px(5.5))
                                    .rounded(px(6.0))
                                    .bg(theme.danger_soft)
                                    .child(
                                        div()
                                            .pt(px(1.5))
                                            .flex_shrink_0()
                                            .child(icon(IconName::AlertTriangle, 12.0, theme.danger)),
                                    )
                                    .child(
                                        div()
                                            .font(ui_font_semibold())
                                            .text_size(px(11.0))
                                            .line_height(px(15.0))
                                            .text_color(theme.danger)
                                            .flex_1()
                                            .min_w_0()
                                            .child(tr(
                                                lang,
                                                "内嵌缩略图与主图显著不一致，疑似二次修改",
                                                "Embedded thumbnail diverges from main image",
                                            )),
                                    ),
                            )
                        })
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .gap(px(4.0))
                                .w_full()
                                .child(
                                    pill_badge(
                                        format!("SSIM {:.3}", thumb.ssim),
                                        if mismatch {
                                            theme.danger_soft
                                        } else {
                                            theme.success_soft
                                        },
                                        if mismatch {
                                            theme.danger
                                        } else {
                                            theme.success
                                        },
                                    )
                                    .px(px(6.0))
                                    .py(px(1.5)),
                                )
                                .child(
                                    pill_badge(
                                        format!("pHash {}/64", thumb.phash_distance),
                                        theme.card_bg,
                                        theme.text_secondary,
                                    )
                                    .px(px(6.0))
                                    .py(px(1.5)),
                                )
                                .child(
                                    pill_badge(
                                        match lang {
                                            Lang::Zh => format!("旋转 {}°", thumb.best_rotation_deg),
                                            Lang::En => format!("Rot {}°", thumb.best_rotation_deg),
                                        },
                                        theme.card_bg,
                                        theme.text_secondary,
                                    )
                                    .px(px(6.0))
                                    .py(px(1.5)),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .line_height(px(15.5))
                                .text_color(theme.text_muted)
                                .w_full()
                                .child(match lang {
                                    Lang::Zh => thumb.summary_zh.clone(),
                                    Lang::En => thumb.summary_en.clone(),
                                }),
                        )
                        .child(
                            compact_button_with_icon(
                                "v2-auth-thumb-compare-modal",
                                IconName::ArrowLeftRight,
                                tr(lang, "在宽屏工作台并排对比", "Compare Side-by-Side"),
                                ButtonVariant::SoftAccent,
                                false,
                                theme,
                            )
                            .w_full()
                            .overflow_hidden()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.open_authenticity_workbench(
                                    AuthenticityModalTab::ContradictionsAndTamper,
                                    cx,
                                );
                            })),
                        ),
                )
        });

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_overlays)
            .child(sec_ela)
            .child(sec_grid_cm)
            .when_some(sec_thumb, |el, s| el.child(s))
    }

    /// Renders a single numbered node card in the vertical Provenance Chain.
    fn render_provenance_step_card(
        &self,
        display_idx: usize,
        node: &ProvenanceNode,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let (stage_bg, stage_fg, stage_ico) = provenance_stage_style(node.kind, theme);
        let (tier_bg, tier_fg) = evidence_tier_palette(node.tier, theme);
        let stage_label = tr(lang, node.kind.label_zh(), node.kind.label_en());
        let tier_short = match (node.tier, lang) {
            (EvidenceTier::HardEvidence, Lang::Zh) => "硬证据",
            (EvidenceTier::StrongFingerprint, Lang::Zh) => "强指纹",
            (EvidenceTier::ProbabilityInference, Lang::Zh) => "概率推断",
            (EvidenceTier::HardEvidence, Lang::En) => "Hard",
            (EvidenceTier::StrongFingerprint, Lang::En) => "Fingerprint",
            (EvidenceTier::ProbabilityInference, Lang::En) => "Inferred",
        };
        let title = match lang {
            Lang::Zh => node.title_zh.clone(),
            Lang::En => node.title_en.clone(),
        };
        let detail = match lang {
            Lang::Zh => node.detail_zh.clone(),
            Lang::En => node.detail_en.clone(),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(match node.verified {
                Some(false) => theme.danger.opacity(if theme.is_dark { 0.38 } else { 0.28 }),
                Some(true) => theme.success.opacity(if theme.is_dark { 0.34 } else { 0.24 }),
                None => theme.border_subtle,
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(5.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(18.0))
                                    .rounded(px(RADIUS_PILL))
                                    .bg(stage_bg)
                                    .text_color(stage_fg)
                                    .font(mono_font())
                                    .font_weight(FontWeight::BOLD)
                                    .text_size(px(10.0))
                                    .flex_shrink_0()
                                    .child(format!("{display_idx}")),
                            )
                            .child(icon(stage_ico, 11.5, stage_fg))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.0))
                                    .text_color(stage_fg)
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .child(stage_label),
                            ),
                    )
                    .child(
                        pill_badge(tier_short, tier_bg, tier_fg)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            )
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .line_height(px(16.0))
                    .text_color(theme.text_primary)
                    .w_full()
                    .child(title),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(5.0))
                    .w_full()
                    .when(!node.actor_tool.trim().is_empty(), |el| {
                        el.child(
                            pill_badge(
                                truncate_chars(&node.actor_tool, 30),
                                theme.card_bg,
                                theme.text_primary,
                            )
                            .px(px(6.0))
                            .py(px(1.5)),
                        )
                    })
                    .when_some(node.timestamp.as_ref().filter(|s| !s.trim().is_empty()), |el, ts| {
                        el.child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .child(truncate_chars(ts, 22)),
                        )
                    })
                    .when_some(node.verified, |el, ok| {
                        el.child(
                            pill_badge(
                                if ok {
                                    tr(lang, "已核验", "Verified")
                                } else {
                                    tr(lang, "校验失败", "Broken")
                                },
                                if ok {
                                    theme.success_soft
                                } else {
                                    theme.danger_soft
                                },
                                if ok { theme.success } else { theme.danger },
                            )
                            .px(px(5.5))
                            .py(px(1.5)),
                        )
                    }),
            )
            .when(!detail.is_empty(), |el| {
                el.child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.0))
                        .text_color(theme.text_muted)
                        .w_full()
                        .child(detail),
                )
            })
    }

    /// Sub-Tab 3: 「溯源链路」 (`AuthenticitySubTab::Provenance`).
    fn render_authenticity_provenance_subtab(
        &self,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        // 1. Compact Vertical Provenance Chain
        let mut chain_col = div().flex().flex_col().w_full().min_w_0();
        if report.provenance_chain.is_empty() {
            chain_col = chain_col.child(
                div()
                    .px(px(9.0))
                    .py(px(10.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "未重建出明确处理链节点，元数据可能已剥离。",
                        "No provenance steps reconstructed; metadata may have been stripped.",
                    )),
            );
        } else {
            let total = report.provenance_chain.len();
            for (idx, node) in report.provenance_chain.iter().enumerate() {
                chain_col = chain_col.child(self.render_provenance_step_card(
                    idx + 1,
                    node,
                    lang,
                    theme,
                ));
                if idx + 1 < total {
                    chain_col = chain_col.child(
                        div()
                            .flex()
                            .items_center()
                            .pl(px(17.0))
                            .h(px(10.0))
                            .child(div().w(px(2.0)).h_full().bg(theme.border_strong)),
                    );
                }
            }
        }

        let sec_chain = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "文件溯源链路", "Provenance Chain"),
                Some(
                    match lang {
                        Lang::Zh => format!("{} 步", report.provenance_chain.len()),
                        Lang::En => format!("{} step(s)", report.provenance_chain.len()),
                    }
                    .into(),
                ),
                theme,
            ))
            .child(chain_col);

        // 2. C2PA & IPTC Quick Status Card
        let c2pa = &report.c2pa_full;
        let has_any_c2pa = c2pa.has_jumbf || c2pa.has_xmp_c2pa;
        let (c2pa_badge_lbl, c2pa_badge_bg, c2pa_badge_fg) = if !has_any_c2pa {
            (
                tr(lang, "无 C2PA", "No C2PA"),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        } else {
            match &c2pa.hash_status {
                C2paHashStatus::Verified => (
                    tr(lang, "完整性校验通过", "Integrity Verified"),
                    theme.success_soft,
                    theme.success,
                ),
                C2paHashStatus::Tampered { .. } => (
                    tr(lang, "签名后被篡改", "Tampered After Sign"),
                    theme.danger_soft,
                    theme.danger,
                ),
                C2paHashStatus::NoDataHashAssertion => (
                    tr(lang, "无数据哈希", "No Data Hash"),
                    theme.info_soft,
                    theme.info,
                ),
                C2paHashStatus::UnsupportedAlgorithm(_) => (
                    tr(lang, "哈希算法受限", "Unsupported Alg"),
                    theme.warning_soft,
                    theme.warning,
                ),
                C2paHashStatus::ParseIncomplete => (
                    tr(lang, "解析不完整", "Incomplete"),
                    theme.warning_soft,
                    theme.warning,
                ),
            }
        };

        let mut c2pa_meta_lines: Vec<(&'static str, String)> = Vec::new();
        if let Some(ref active) = c2pa.active_manifest {
            if let Some(ref gen) = active.claim_generator {
                c2pa_meta_lines.push((tr(lang, "签发工具", "Generator"), gen.clone()));
            }
            if let Some(ref cert) = active.certificate {
                if let Some(ref subj) = cert.subject_cn {
                    c2pa_meta_lines.push((tr(lang, "签名主体 CN", "Subject CN"), subj.clone()));
                }
                if let Some(ref iss) = cert.issuer_cn {
                    c2pa_meta_lines.push((tr(lang, "证书颁发者", "Issuer CN"), iss.clone()));
                }
            }
            c2pa_meta_lines.push((
                tr(lang, "动作 / 素材", "Actions / Ingredients"),
                match lang {
                    Lang::Zh => format!(
                        "{} 项动作 · {} 项素材",
                        active.actions.len(),
                        active.ingredients.len()
                    ),
                    Lang::En => format!(
                        "{} action(s) · {} ingredient(s)",
                        active.actions.len(),
                        active.ingredients.len()
                    ),
                },
            ));
        }

        let iptc_author = report
            .container
            .iptc_8bim
            .as_ref()
            .and_then(|i| i.byline.as_ref().or(i.credit.as_ref()))
            .or_else(|| report.container.exif.as_ref().and_then(|e| e.artist.as_ref()));
        let iptc_copyright = report
            .container
            .iptc_8bim
            .as_ref()
            .and_then(|i| i.copyright_notice.as_ref())
            .or_else(|| {
                report
                    .container
                    .exif
                    .as_ref()
                    .and_then(|e| e.copyright.as_ref())
            });
        if let Some(author) = iptc_author.filter(|s| !s.trim().is_empty()) {
            c2pa_meta_lines.push((tr(lang, "IPTC/作者", "Author"), author.clone()));
        }
        if let Some(copy) = iptc_copyright.filter(|s| !s.trim().is_empty()) {
            c2pa_meta_lines.push((tr(lang, "版权声明", "Copyright"), copy.clone()));
        }

        let mut c2pa_card = div()
            .flex()
            .flex_col()
            .gap(px(5.5))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.5))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child("C2PA & IPTC"),
                    )
                    .child(
                        pill_badge(c2pa_badge_lbl, c2pa_badge_bg, c2pa_badge_fg)
                            .px(px(6.0))
                            .py(px(1.5)),
                    ),
            );

        for (k, v) in c2pa_meta_lines {
            c2pa_card = c2pa_card.child(
                div()
                    .flex()
                    .items_baseline()
                    .justify_between()
                    .gap(px(8.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(k),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .truncate()
                            .child(v),
                    ),
            );
        }

        c2pa_card = c2pa_card
            .child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(15.0))
                    .text_color(theme.text_muted)
                    .w_full()
                    .child(match lang {
                        Lang::Zh => c2pa.summary_zh.clone(),
                        Lang::En => c2pa.summary_en.clone(),
                    }),
            )
            .child(
                compact_button_with_icon(
                    "v2-auth-open-c2pa-tree",
                    IconName::Shield,
                    tr(lang, "查看完整 C2PA / IPTC / EXIF 树", "Full C2PA / IPTC / EXIF Tree"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .overflow_hidden()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.open_authenticity_workbench(AuthenticityModalTab::MetadataAndC2pa, cx);
                })),
            );

        let sec_c2pa = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "C2PA 凭证与 IPTC 署名", "C2PA & IPTC Credentials"),
                None,
                theme,
            ))
            .child(c2pa_card);

        // 3. Timeline & Transmission Path Summary
        let mut tl_card = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(if !report.timeline_anomalies.is_empty() {
                theme.danger.opacity(if theme.is_dark { 0.36 } else { 0.25 })
            } else {
                theme.border_subtle
            })
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        pill_badge(
                            match lang {
                                Lang::Zh => format!("{} 个时间事件", report.timeline.len()),
                                Lang::En => format!("{} timeline event(s)", report.timeline.len()),
                            },
                            theme.card_bg,
                            theme.text_primary,
                        )
                        .px(px(6.5))
                        .py(px(1.5)),
                    )
                    .when(!report.timeline_anomalies.is_empty(), |el| {
                        el.child(
                            pill_badge(
                                match lang {
                                    Lang::Zh => {
                                        format!("{} 项时间线异常", report.timeline_anomalies.len())
                                    }
                                    Lang::En => {
                                        format!("{} anomaly(s)", report.timeline_anomalies.len())
                                    }
                                },
                                theme.danger_soft,
                                theme.danger,
                            )
                            .px(px(6.5))
                            .py(px(1.5)),
                        )
                    }),
            );

        for anom in report.timeline_anomalies.iter().take(2) {
            tl_card = tl_card.child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(5.0))
                    .w_full()
                    .min_w_0()
                    .px(px(7.0))
                    .py(px(5.0))
                    .rounded(px(6.0))
                    .bg(theme.danger_soft)
                    .child(
                        div()
                            .pt(px(1.5))
                            .flex_shrink_0()
                            .child(icon(IconName::AlertTriangle, 11.5, theme.danger)),
                    )
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(15.0))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .child(match lang {
                                Lang::Zh => anom.title_zh.clone(),
                                Lang::En => anom.title_en.clone(),
                            }),
                    ),
            );
        }

        // Transmission path summary + suspected platforms (explicitly labeled ProbabilityInference)
        tl_card = tl_card.child(
            div()
                .text_size(px(11.0))
                .line_height(px(15.5))
                .text_color(theme.text_secondary)
                .w_full()
                .child(match lang {
                    Lang::Zh => report.transmission.summary_zh.clone(),
                    Lang::En => report.transmission.summary_en.clone(),
                }),
        );

        if !report.transmission.suspected_platforms.is_empty() {
            let (inf_bg, inf_fg) =
                evidence_tier_palette(EvidenceTier::ProbabilityInference, theme);
            let mut plat_col = div().flex().flex_col().gap(px(4.5)).w_full().min_w_0();
            for hint in report.transmission.suspected_platforms.iter().take(3) {
                let reason = match lang {
                    Lang::Zh => hint.reasons_zh.first().cloned().unwrap_or_default(),
                    Lang::En => hint.reasons_en.first().cloned().unwrap_or_default(),
                };
                plat_col = plat_col.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(3.0))
                        .w_full()
                        .min_w_0()
                        .px(px(7.0))
                        .py(px(5.5))
                        .rounded(px(6.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .child(
                            div()
                                .flex()
                                .flex_wrap()
                                .items_center()
                                .justify_between()
                                .gap(px(4.0))
                                .w_full()
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_size(px(11.0))
                                        .text_color(theme.text_primary)
                                        .whitespace_nowrap()
                                        .child(format!("{} · {:.0}%", hint.name, hint.confidence)),
                                )
                                .child(
                                    pill_badge(
                                        tr(
                                            lang,
                                            EvidenceTier::ProbabilityInference.label_zh(),
                                            EvidenceTier::ProbabilityInference.label_en(),
                                        ),
                                        inf_bg,
                                        inf_fg,
                                    )
                                    .px(px(5.5))
                                    .py(px(1.5)),
                                ),
                        )
                        .when(!reason.is_empty(), |el| {
                            el.child(
                                div()
                                    .text_size(px(10.5))
                                    .line_height(px(14.5))
                                    .text_color(theme.text_muted)
                                    .w_full()
                                    .child(reason),
                            )
                        }),
                );
            }
            tl_card = tl_card.child(plat_col);
        }

        tl_card = tl_card.child(
            compact_button_with_icon(
                "v2-auth-open-timeline-modal",
                IconName::Activity,
                tr(lang, "在宽屏工作台查看完整时间线", "Full Timeline in Workbench"),
                ButtonVariant::Secondary,
                false,
                theme,
            )
            .w_full()
            .overflow_hidden()
            .on_click(cx.listener(|this, _, _, cx| {
                this.open_authenticity_workbench(AuthenticityModalTab::ChainAndTimeline, cx);
            })),
        );

        let sec_timeline = drawer_section_last()
            .child(drawer_section_header(
                tr(lang, "时间线与传播路径", "Timeline & Transmission"),
                None,
                theme,
            ))
            .child(tl_card);

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_chain)
            .child(sec_c2pa)
            .child(sec_timeline)
    }

    /// Sub-Tab 4: 「AI 与模型」 (`AuthenticitySubTab::AiModels`).
    /// Leads with the Balanced Face-Aware Multi-Model Ensemble Engine + 7-Preset Offline ONNX
    /// panel, followed by AI signals, extended platforms, DWT-DCT watermarks, evidence & stats.
    fn render_authenticity_ai_models_subtab(
        &self,
        snap: &RenderTabSnapshot,
        cache: &AuthenticityTabCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let auth_report = &cache.report;
        let report = &auth_report.ai_report;
        let (ai_bg, ai_fg, ai_icon) = ai_verdict_palette(report.verdict, theme);
        let score_label = if report.verdict == AiVerdict::Inconclusive {
            "—".to_string()
        } else {
            format!("{:.0}%", report.confidence.clamp(0.0, 100.0))
        };

        // 0. Multi-Model Ensemble Consensus & Per-Model Transparent Data Section
        let sec_ensemble = self.render_multi_model_ensemble_section(snap, cache, lang, theme, cx);

        // 1. Offline ONNX Neural Model Panel (All 7 Presets)
        let sec_onnx = self.render_onnx_model_section(
            snap,
            cache.neural_running,
            cache.neural_error.as_deref(),
            lang,
            theme,
            cx,
        );

        // 2. AI Signal Summary + Detected Tools + Extended Platforms + DWT-DCT Watermark
        let mut sec_ai_signals = drawer_section(theme).child(drawer_section_header(
            tr(lang, "AI 生成信号与水印", "AI Signals & Watermarks"),
            None,
            theme,
        ));

        let mut ai_summary_card = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(ai_bg)
            .border_1()
            .border_color(ai_fg.opacity(if theme.is_dark { 0.34 } else { 0.22 }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .flex_1()
                            .min_w_0()
                            .child(icon(ai_icon, 13.5, ai_fg))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.0))
                                    .text_color(ai_fg)
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .child(tr(
                                        lang,
                                        report.verdict.label_zh(),
                                        report.verdict.label_en(),
                                    )),
                            ),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::BOLD)
                            .text_size(px(12.5))
                            .text_color(ai_fg)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(score_label),
                    ),
            );

        if !report.detected_tools.is_empty() {
            let mut pills = div().flex().flex_wrap().items_center().gap(px(4.0)).w_full();
            for tool in &report.detected_tools {
                pills = pills.child(
                    pill_badge(
                        tool.clone(),
                        theme.card_bg.opacity(if theme.is_dark { 0.72 } else { 0.90 }),
                        ai_fg,
                    )
                    .px(px(7.0))
                    .py(px(2.0)),
                );
            }
            ai_summary_card = ai_summary_card.child(pills);
        }

        sec_ai_signals = sec_ai_signals.child(ai_summary_card);

        // Extended Chinese/Global AI Platform Hits
        if !auth_report.extended_platforms.is_empty() {
            let mut plat_list = div().flex().flex_col().gap(px(5.0)).w_full().min_w_0();
            for hit in &auth_report.extended_platforms {
                let (str_lbl, str_bg, str_fg) = match hit.strength {
                    SignatureStrength::Strong => (
                        tr(lang, "强平台指纹", "Strong Match"),
                        theme.danger_soft,
                        theme.danger,
                    ),
                    SignatureStrength::Moderate => (
                        tr(lang, "平台线索", "Moderate Match"),
                        theme.warning_soft,
                        theme.warning,
                    ),
                };
                plat_list = plat_list.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(3.5))
                        .w_full()
                        .min_w_0()
                        .px(px(9.0))
                        .py(px(7.5))
                        .rounded(px(8.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(str_fg.opacity(if theme.is_dark { 0.34 } else { 0.22 }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .justify_between()
                                .gap(px(6.0))
                                .w_full()
                                .min_w_0()
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_xs()
                                        .text_color(theme.text_primary)
                                        .flex_1()
                                        .min_w_0()
                                        .truncate()
                                        .child(format!(
                                            "{} · {}",
                                            match lang {
                                                Lang::Zh => hit.platform_name_zh.as_str(),
                                                Lang::En => hit.platform_name_en.as_str(),
                                            },
                                            hit.vendor
                                        )),
                                )
                                .child(
                                    pill_badge(str_lbl, str_bg, str_fg)
                                        .px(px(6.0))
                                        .py(px(1.5)),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_secondary)
                                .w_full()
                                .child(format!(
                                    "{} · {}",
                                    hit.source_field,
                                    truncate_chars(&hit.matched_keyword, 32)
                                )),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .line_height(px(15.0))
                                .text_color(theme.text_muted)
                                .w_full()
                                .child(match lang {
                                    Lang::Zh => hit.explanation_zh.clone(),
                                    Lang::En => hit.explanation_en.clone(),
                                }),
                        ),
                );
            }
            sec_ai_signals = sec_ai_signals.child(plat_list);
        }

        // DWT-DCT Invisible Watermark Finding
        if let Some(ref wm) = auth_report.dwtdct_watermark {
            let (wm_bg, wm_fg) = match wm.tier {
                WatermarkConfidenceTier::StrongFingerprint => (theme.indigo_soft, theme.indigo),
                WatermarkConfidenceTier::ProbabilityInference => {
                    (theme.warning_soft, theme.warning)
                }
            };
            sec_ai_signals = sec_ai_signals.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(4.5))
                    .w_full()
                    .min_w_0()
                    .px(px(9.0))
                    .py(px(8.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(wm_fg.opacity(if theme.is_dark { 0.36 } else { 0.24 }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(6.0))
                            .w_full()
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.5))
                                    .text_color(theme.text_primary)
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .child(tr(
                                        lang,
                                        "DWT-DCT 频域隐形水印",
                                        "DWT-DCT Invisible Watermark",
                                    )),
                            )
                            .child(
                                pill_badge(
                                    tr(lang, wm.tier.label_zh(), wm.tier.label_en()),
                                    wm_bg,
                                    wm_fg,
                                )
                                .px(px(6.0))
                                .py(px(1.5)),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(4.0))
                            .w_full()
                            .child(
                                pill_badge(
                                    format!("{} ({})", wm.algorithm, wm.channel),
                                    theme.card_bg,
                                    theme.text_primary,
                                )
                                .px(px(6.0))
                                .py(px(1.5)),
                            )
                            .child(
                                pill_badge(
                                    format!("{:.1}%", wm.bit_consensus * 100.0),
                                    wm_bg,
                                    wm_fg,
                                )
                                .px(px(6.0))
                                .py(px(1.5)),
                            )
                            .when_some(wm.matched_signature.as_ref(), |el, sig| {
                                el.child(
                                    pill_badge(sig.clone(), theme.danger_soft, theme.danger)
                                        .px(px(6.0))
                                        .py(px(1.5)),
                                )
                            }),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .line_height(px(15.0))
                            .text_color(theme.text_muted)
                            .w_full()
                            .child(match lang {
                                Lang::Zh => wm.summary_zh.clone(),
                                Lang::En => wm.summary_en.clone(),
                            }),
                    ),
            );
        }

        // 3. Detailed AI Evidence + Neural Prediction Strip + 4 Statistical Bars
        let hard_items: Vec<(usize, &AiEvidenceItem)> = report
            .evidence
            .iter()
            .enumerate()
            .filter(|(_, item)| is_hard_ai_evidence(item.kind))
            .collect();
        let stat_items: Vec<(usize, &AiEvidenceItem)> = report
            .evidence
            .iter()
            .enumerate()
            .filter(|(_, item)| {
                !is_hard_ai_evidence(item.kind) && item.kind != AiEvidenceKind::NeuralModel
            })
            .collect();

        let scores: &AiSignalScores = &report.scores;
        let mut sec_evidence = drawer_section(theme).child(drawer_section_header(
            tr(lang, "AI 证据与统计信号", "AI Evidence & Signal Stats"),
            Some(
                match lang {
                    Lang::Zh => format!("{} 条依据", report.evidence.len()),
                    Lang::En => format!("{} signals", report.evidence.len()),
                }
                .into(),
            ),
            theme,
        ));

        if !hard_items.is_empty() {
            let mut hard_list = div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .child(
                            div()
                                .pt(px(2.0))
                                .flex_shrink_0()
                                .child(icon(IconName::Shield, 12.0, theme.danger)),
                        )
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.5))
                                .line_height(px(16.0))
                                .text_color(theme.text_primary)
                                .flex_1()
                                .min_w_0()
                                .child(tr(
                                    lang,
                                    "硬证据（元数据 / C2PA / 国标 AIGC / 隐形水印）",
                                    "Hard Provenance (Metadata / C2PA / AIGC / Stealth)",
                                )),
                        ),
                );
            for (idx, item) in hard_items {
                hard_list = hard_list.child(self.render_ai_evidence_row(
                    idx,
                    item,
                    true,
                    snap.is_png,
                    (lang, theme),
                    cx,
                ));
            }
            sec_evidence = sec_evidence.child(hard_list);
        }

        if let Some(ref nr) = report.neural_result {
            sec_evidence = sec_evidence.child(self.render_neural_result_strip(nr, lang, theme));
        }

        let stat_heading_label = if report.neural_result.is_some() {
            tr(
                lang,
                "传统统计特征（辅助校准）",
                "Heuristic Stats (Calibration)",
            )
        } else {
            tr(lang, "传统像素与频域统计", "Pixel & Spectral Stats")
        };

        let mut stat_header = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_between()
            .gap(px(4.0))
            .w_full()
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_size(px(11.5))
                    .line_height(px(16.0))
                    .text_color(theme.text_primary)
                    .whitespace_nowrap()
                    .child(stat_heading_label),
            );

        if scores.is_graphic_or_low_color {
            stat_header = stat_header.child(
                pill_badge(
                    tr(lang, "图形/低色数已降权", "Graphic Dampened"),
                    theme.info_soft,
                    theme.info,
                )
                .px(px(6.0))
                .py(px(1.5)),
            );
        }

        let score_bars = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .px(px(9.0))
            .py(px(8.0))
            .rounded(px(8.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(self.render_ai_score_bar(
                tr(lang, "2D 频谱周期", "2D FFT Periodicity"),
                scores.spectral_fft_score,
                theme,
            ))
            .child(self.render_ai_score_bar(
                tr(lang, "高频噪声残差", "High-Freq Noise Residual"),
                scores.noise_residual_score,
                theme,
            ))
            .child(self.render_ai_score_bar(
                tr(lang, "局部一致性", "Patch Consistency"),
                scores.patch_consistency_score,
                theme,
            ))
            .child(self.render_ai_score_bar(
                tr(lang, "编码与尺寸指纹", "Codec & Size Fingerprint"),
                scores.codec_fingerprint_score,
                theme,
            ));

        sec_evidence = sec_evidence.child(stat_header).child(score_bars);

        if !stat_items.is_empty() {
            let mut stat_list = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
            for (idx, item) in stat_items {
                stat_list = stat_list.child(self.render_ai_evidence_row(
                    idx,
                    item,
                    false,
                    snap.is_png,
                    (lang, theme),
                    cx,
                ));
            }
            sec_evidence = sec_evidence.child(stat_list);
        }

        // 4. Expandable Details (Prompts / Model / Sampler / C2PA / National AIGC / Stealth)
        let has_details = report.ai_metadata.is_some()
            || report.c2pa.is_some()
            || report.national_aigc.is_some()
            || report.stealth_watermark.is_some();
        let details_expanded = snap
            .ai_detect_cache
            .as_ref()
            .is_some_and(|c| c.details_expanded);

        let sec_details = has_details.then(|| {
            self.render_ai_details_section(report, details_expanded, lang, theme, cx)
        });

        // 5. Copy AI Summary footer
        let report_for_summary = report.clone();
        let sec_copy = drawer_section_last().child(
            compact_button_with_icon(
                "v2-ai-copy-summary",
                IconName::FileText,
                tr(lang, "复制 AI 识别报告摘要", "Copy AI Detection Summary"),
                ButtonVariant::Secondary,
                false,
                theme,
            )
            .w_full()
            .overflow_hidden()
            .on_click(cx.listener(move |this, _, _, cx| {
                let text = ai_detect::format_ai_report_summary(
                    &report_for_summary,
                    lang == Lang::Zh,
                );
                this.copy_text_with_toast(
                    text,
                    "已复制 AI 鉴别报告摘要",
                    "Copied AI detection summary",
                    cx,
                );
            })),
        );

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_ensemble)
            .child(sec_onnx)
            .child(sec_ai_signals)
            .when_some(sec_details, |el, s| el.child(s))
            .child(sec_evidence)
            .child(sec_copy)
    }

    fn render_ai_detect_drawer(
        &self,
        snap: &RenderTabSnapshot,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let Some(ref cache) = snap.authenticity_cache else {
            return drawer_section_last().child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(8.0))
                    .w_full()
                    .py(px(28.0))
                    .child(icon(IconName::Shield, 20.0, theme.text_muted))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(tr(
                                lang,
                                "正在执行 8 维真伪取证分析...",
                                "Running 8-pillar authenticity forensics...",
                            )),
                    ),
            );
        };

        let header = self.render_authenticity_verdict_header(snap, cache, lang, theme, cx);
        let subtab_body = match snap.authenticity_subtab {
            AuthenticitySubTab::Overview => {
                self.render_authenticity_overview_subtab(snap, &cache.report, lang, theme, cx)
            }
            AuthenticitySubTab::TamperCanvas => {
                self.render_authenticity_tamper_subtab(snap, &cache.report, lang, theme, cx)
            }
            AuthenticitySubTab::Provenance => {
                self.render_authenticity_provenance_subtab(&cache.report, lang, theme, cx)
            }
            AuthenticitySubTab::AiModels => {
                self.render_authenticity_ai_models_subtab(snap, cache, lang, theme, cx)
            }
        };

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .pb(px(14.0))
            .child(header)
            .child(subtab_body)
    }
}

impl Render for ExpertInspectorView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (theme, lang, active_rail_tab) = {
            let store = self.store.read(cx);
            (
                store.prefs.theme_colors(),
                store.prefs.lang,
                store.prefs.active_rail_tab,
            )
        };

        self.sync_state_with_active_tab(active_rail_tab, window, cx);

        let snap = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                let raw_filters = tab
                    .mod_decode
                    .as_ref()
                    .map(|d| d.raw_scanline_filters.clone())
                    .unwrap_or_default();
                let bit_depth = normalized_png_bit_depth(&tab.doc);
                RenderTabSnapshot {
                    tab_id: tab.id,
                    source_format: tab.source_format,
                    is_png: tab.is_png(),
                    doc: tab.doc.clone(),
                    bit_depth,
                    overlay_mode: tab.overlay_mode,
                    apng_frame_index: tab.apng_frame_index,
                    raw_filters,
                    has_decoded_image: tab.mod_decode.is_some(),
                    has_raw_bytes: tab.raw_source_bytes.is_some(),
                    live_align: tab.live_align,
                    active_spotlight_id: tab.stego_spotlight.as_ref().map(|sp| sp.finding_id),
                    deep_search_cache: tab.deep_search_cache.clone(),
                    ai_detect_cache: tab.ai_detect_cache.clone(),
                    authenticity_cache: tab.authenticity_cache.clone(),
                    authenticity_subtab: tab.authenticity_subtab,
                    forensic_overlay: tab.forensic_overlay,
                    ela_quality: tab.ela_quality,
                    ela_scale: tab.ela_scale,
                    custom_lsb_config: tab.custom_lsb_config.clone(),
                    custom_lsb_result: tab.custom_lsb_result.clone(),
                    last_repair_actions: tab.last_repair_actions.clone(),
                    ai_model_preset: store.prefs.ai_model_preset,
                    ai_use_cn_mirror: store.prefs.ai_use_cn_mirror,
                    ai_tta_enabled: store.prefs.ai_tta_enabled,
                    ai_backend: store.prefs.ai_backend,
                    ai_custom_model_path: store.prefs.ai_custom_model_path.clone(),
                    ai_custom_logit_index: store.prefs.ai_custom_logit_index,
                    ai_model_download_state: store.prefs.ai_model_download_state.clone(),
                }
            })
        };

        let is_repair = active_rail_tab == ToolRailTab::Repair;
        let is_ai_detect = active_rail_tab == ToolRailTab::AiDetect;
        let panel_title = if is_repair {
            tr(lang, "智能修复", "Smart Repair")
        } else if is_ai_detect {
            tr(lang, "真伪取证与溯源", "Authenticity & Provenance")
        } else {
            tr(lang, "深层取证", "Deep Forensics")
        };

        let ai_format_pill: Option<(SharedString, Hsla, Hsla)> = if is_ai_detect {
            snap.as_ref().map(|s| {
                let (bg, fg) = if s.is_png {
                    (theme.accent_soft, theme.accent)
                } else {
                    (theme.indigo_soft, theme.indigo)
                };
                (s.source_format.label().into(), bg, fg)
            })
        } else {
            None
        };

        let header_status: Option<(SharedString, Hsla)> = if is_ai_detect {
            None
        } else {
            snap.as_ref().map(|s| {
                if !s.is_png {
                    return (
                        format!(
                            "{} · {}",
                            s.source_format.label(),
                            tr(lang, "只读", "Read-only")
                        )
                        .into(),
                        theme.indigo,
                    );
                }
                if is_repair {
                    let (damaged, err_cnt) = self
                        .repair_cache
                        .as_ref()
                        .filter(|c| c.tab_id == s.tab_id)
                        .map(|c| {
                            let errs = c
                                .diagnosis
                                .issues
                                .iter()
                                .filter(|i| i.severity == ValidationSeverity::Error)
                                .count();
                            (c.diagnosis.is_damaged, errs)
                        })
                        .unwrap_or((false, 0));
                    if damaged {
                        (
                            match lang {
                                Lang::Zh => format!("{err_cnt} 项异常").into(),
                                Lang::En => format!("{err_cnt} issues").into(),
                            },
                            theme.danger,
                        )
                    } else {
                        (tr(lang, "健康", "Healthy").into(), theme.success)
                    }
                } else {
                    let err_cnt = self
                        .cached_diag_issues
                        .iter()
                        .filter(|i| i.severity == ValidationSeverity::Error)
                        .count();
                    let chunks = s.doc.chunks.len();
                    if err_cnt > 0 {
                        (format!("{chunks} ch · {err_cnt}E").into(), theme.danger)
                    } else {
                        (
                            match lang {
                                Lang::Zh => format!("{chunks} 块").into(),
                                Lang::En => format!("{chunks} chunks").into(),
                            },
                            theme.text_muted,
                        )
                    }
                }
            })
        };

        let hover_bg = theme.surface_hover;
        let sticky_header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .h(px(46.0))
            .flex_shrink_0()
            .px(px(16.0))
            .bg(theme.card_bg)
            .border_b_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(14.0))
                            .text_color(theme.text_primary)
                            .min_w_0()
                            .truncate()
                            .child(panel_title),
                    )
                    .when_some(ai_format_pill, |el, (fmt_lbl, bg, fg)| {
                        el.child(
                            pill_badge(fmt_lbl, bg, fg)
                                .px(px(6.0))
                                .py(px(1.5)),
                        )
                    })
                    .when_some(header_status, |el, (txt, col)| {
                        el.child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(col)
                                .truncate()
                                .child(txt),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .id("v2-deep-drawer-collapse")
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(26.0))
                            .rounded(px(7.0))
                            .flex_shrink_0()
                            .cursor_pointer()
                            .hover(move |s| s.bg(hover_bg))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |store, cx| {
                                    store.set_drawer_open(false);
                                    cx.notify();
                                });
                            }))
                            .child(icon(IconName::ChevronLeft, 15.0, theme.text_muted)),
                    ),
            );

        let body = match snap {
            None => div()
                .flex()
                .items_center()
                .justify_center()
                .w_full()
                .py(px(36.0))
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(lang, "暂无活动文档", "No active document")),
            Some(ref s) if is_ai_detect => self.render_ai_detect_drawer(s, lang, &theme, cx),
            Some(ref s) if !s.is_png => {
                self.render_non_png_notice_card(s.source_format, lang, &theme, cx)
            }
            Some(ref s) if is_repair => self.render_repair_panel(s, lang, &theme, cx),
            Some(ref s) => self.render_forensics_panel(s, lang, &theme, cx),
        };

        let (scroll_id, scroll_handle) = if is_repair {
            ("v2-repair-drawer-scroll", &self.repair_scroll_handle)
        } else if is_ai_detect {
            ("v2-ai-detect-drawer-scroll", &self.ai_detect_scroll_handle)
        } else {
            ("v2-forensics-drawer-scroll", &self.forensics_scroll_handle)
        };

        div()
            .size_full()
            .min_w_0()
            .min_h_0()
            .flex()
            .flex_col()
            .bg(theme.card_bg)
            .child(sticky_header)
            .child(
                div()
                    .id(scroll_id)
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .track_scroll(scroll_handle)
                    .child(body),
            )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_lsb_default_covers_all_four_rgba_channels() {
        let cfg = default_custom_lsb_config();
        assert_eq!(cfg.channel_count, 4);
        assert_eq!(cfg.channel_order, [0, 1, 2, 3]);
        assert_eq!(cfg.channel_masks, [1, 1, 1, 0]);
        assert_eq!(cfg.scan_order, ZstegScanOrder::Xy);
        assert!(cfg.msb_first);
        assert!(!cfg.invert);
    }

    #[test]
    fn utf8_printable_text_handles_cjk_nul_padding_and_rejects_binary() {
        let cjk = "旗子: ctfshow{test}\0\0".as_bytes();
        assert_eq!(
            utf8_printable_text(cjk).as_deref(),
            Some("旗子: ctfshow{test}")
        );
        assert_eq!(utf8_printable_text(&[0x00, 0x01, 0x02, 0x03, 0x7F]), None);
        assert_eq!(utf8_printable_text(&[0xFF, 0xFE, 0x89, 0x50]), None);
    }

    #[test]
    fn truncate_chars_preserves_utf8_boundaries_and_export_filenames() {
        assert_eq!(truncate_chars("套娃缝合ctfshow", 4), "套娃缝合 ...");
        assert_eq!(truncate_chars("short", 10), "short");
        assert_eq!(deep_search_export_filename(1, Some("zip")), "deep_search_1.zip");
        assert_eq!(deep_search_export_filename(2, Some(".png")), "deep_search_2.png");
        assert_eq!(deep_search_export_filename(3, Some("")), "deep_search_3.bin");
        assert_eq!(deep_search_export_filename(4, None), "deep_search_4.bin");
    }

    #[test]
    fn proof_step_footer_formats_bits_hex_and_char_cleanly() {
        let full = StegoProofStep {
            title_zh: String::new(),
            title_en: String::new(),
            detail_zh: String::new(),
            detail_en: String::new(),
            bit_samples: Vec::new(),
            assembled_bits: Some("01100011".to_string()),
            result_byte_hex: Some("0x63".to_string()),
            result_char: Some("'c'".to_string()),
        };
        assert_eq!(
            format_proof_step_footer(&full, Lang::Zh).as_deref(),
            Some("拼出 01100011 → 0x63 → 'c'")
        );
        assert_eq!(
            format_proof_step_footer(&full, Lang::En).as_deref(),
            Some("Assembled 01100011 → 0x63 → 'c'")
        );

        let chunk_only = StegoProofStep {
            assembled_bits: None,
            result_byte_hex: Some("0x0DE1".to_string()),
            result_char: Some("@3553".to_string()),
            ..full.clone()
        };
        assert_eq!(
            format_proof_step_footer(&chunk_only, Lang::Zh).as_deref(),
            Some("结果 0x0DE1 → @3553")
        );
        assert_eq!(
            format_proof_step_footer(&chunk_only, Lang::En).as_deref(),
            Some("Result 0x0DE1 → @3553")
        );

        let empty = StegoProofStep {
            assembled_bits: None,
            result_byte_hex: None,
            result_char: None,
            ..full
        };
        assert_eq!(format_proof_step_footer(&empty, Lang::Zh), None);
    }

    #[test]
    fn resolve_hex_jump_target_handles_in_chunk_offset_and_chunk_index_fallback() {
        let mut doc = PngDocument::new_empty();
        let _ = doc.insert_chunk(0, ChunkType::IHDR, vec![0u8; 13]).unwrap();
        let _ = doc.insert_chunk(1, ChunkType::IDAT, vec![0xAA; 32]).unwrap();
        let _ = doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();

        let offsets = doc.current_chunk_offsets();
        let idat_payload_at_10 = offsets[1] + 8 + 10;
        let hit = resolve_hex_jump_target(&doc, &[2, 1], Some(idat_payload_at_10));
        assert_eq!(hit, Some((1, "IDAT".to_string(), 10)));

        // File offset past EOF (e.g. IEND trailing data) falls back to chunk_indices[0] (IEND)
        let eof_offset = offsets[2] + 12;
        let eof_hit = resolve_hex_jump_target(&doc, &[2], Some(eof_offset));
        assert_eq!(eof_hit, Some((2, "IEND".to_string(), 0)));

        // Missing file_offset uses chunk_indices[0]
        let idx_hit = resolve_hex_jump_target(&doc, &[0], None);
        assert_eq!(idx_hit, Some((0, "IHDR".to_string(), 0)));
    }

    #[test]
    fn deep_search_category_colors_cover_all_categories_in_light_and_dark() {
        let cats = [
            DeepSearchCategory::PixelBits,
            DeepSearchCategory::ChunkSideChannel,
            DeepSearchCategory::UnusedIdatStream,
            DeepSearchCategory::IendTrailing,
            DeepSearchCategory::PixelBufferFile,
            DeepSearchCategory::ApngStego,
        ];
        for theme in [ThemeColors::light(), ThemeColors::dark()] {
            for cat in cats {
                let (bg, fg) = deep_search_category_colors(cat, &theme);
                assert_ne!(bg, fg);
            }
        }
    }

    #[test]
    fn deep_search_doc_fingerprint_is_stable_across_clones_and_detects_edits() {
        let mut doc = PngDocument::new_empty();
        let _ = doc.insert_chunk(0, ChunkType::IHDR, vec![0u8; 13]).unwrap();
        let idat_id = doc.insert_chunk(1, ChunkType::IDAT, vec![1, 2, 3, 4]).unwrap();
        let _ = doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();

        let base_fp = deep_search_doc_fingerprint(&doc);
        assert_eq!(base_fp, deep_search_doc_fingerprint(&doc.clone()));

        // Mutating chunk bytes (even while keeping old CRC) changes fingerprint
        let mut raw_patched = doc.clone();
        raw_patched
            .replace_chunk_data(idat_id, vec![1, 2, 3, 5], false)
            .unwrap();
        assert_ne!(base_fp, deep_search_doc_fingerprint(&raw_patched));

        // Adding or stripping trailing data changes fingerprint
        let mut with_trailer = doc.clone();
        with_trailer.trailing_data = b"PK\x03\x04hidden".to_vec();
        let trail_fp = deep_search_doc_fingerprint(&with_trailer);
        assert_ne!(base_fp, trail_fp);
        with_trailer.strip_trailing_data();
        assert_eq!(base_fp, deep_search_doc_fingerprint(&with_trailer));
    }

    #[test]
    fn normalized_bit_depth_and_repair_issue_chunk_resolution() {
        let mut doc = PngDocument::new_empty();
        let ihdr16 = IhdrInfo {
            width: 4,
            height: 4,
            bit_depth: 16,
            color_type: ColorType::Rgba,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let _ = doc.insert_chunk(0, ChunkType::IHDR, ihdr16.to_bytes().to_vec()).unwrap();
        let _ = doc.insert_chunk(1, ChunkType::IDAT, vec![0x78, 0x9C]).unwrap();
        let _ = doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();

        assert_eq!(normalized_png_bit_depth(&doc), 16);
        assert_eq!(
            resolve_repair_issue_chunk_index(&doc, RepairIssueKind::TamperedDimensions),
            Some(0)
        );
        assert_eq!(
            resolve_repair_issue_chunk_index(&doc, RepairIssueKind::TruncatedIdatStream),
            Some(1)
        );
        assert_eq!(
            resolve_repair_issue_chunk_index(&doc, RepairIssueKind::EmbeddedTrailingPng),
            Some(2)
        );
    }

    #[test]
    fn ai_detect_ui_helpers_cover_verdicts_strengths_and_authenticity_palettes() {
        let verdicts = [
            AiVerdict::ConfirmedAi,
            AiVerdict::LikelyAi,
            AiVerdict::Suspicious,
            AiVerdict::Inconclusive,
            AiVerdict::LikelyOrganic,
        ];
        let auth_verdicts = [
            AuthenticityVerdict::AuthenticConsistent,
            AuthenticityVerdict::AiGeneratedConfirmed,
            AuthenticityVerdict::TamperedOrContradictory,
            AuthenticityVerdict::AiOrSyntheticSuspected,
            AuthenticityVerdict::Inconclusive,
            AuthenticityVerdict::EditedOrReencoded,
            AuthenticityVerdict::InsufficientMetadata,
        ];
        let strengths = [
            AiEvidenceStrength::Conclusive,
            AiEvidenceStrength::Strong,
            AiEvidenceStrength::Moderate,
            AiEvidenceStrength::Weak,
            AiEvidenceStrength::CounterEvidence,
        ];
        let pillar_statuses = [
            PillarStatus::Clean,
            PillarStatus::Info,
            PillarStatus::Warning,
            PillarStatus::Alert,
        ];
        let tiers = [
            EvidenceTier::HardEvidence,
            EvidenceTier::StrongFingerprint,
            EvidenceTier::ProbabilityInference,
        ];
        let severities = [
            ContradictionSeverity::High,
            ContradictionSeverity::Medium,
            ContradictionSeverity::Low,
        ];
        let stages = [
            ProvenanceStageKind::Origin,
            ProvenanceStageKind::AiWorkflow,
            ProvenanceStageKind::EditStep,
            ProvenanceStageKind::Encoding,
            ProvenanceStageKind::Transmission,
            ProvenanceStageKind::CurrentFile,
        ];
        let ensemble_kinds = [
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint,
            EnsembleRecommendationKind::FullImageAiGenerated,
            EnsembleRecommendationKind::ModelDisagreementReview,
            EnsembleRecommendationKind::Inconclusive,
            EnsembleRecommendationKind::SuspiciousSynthetic,
            EnsembleRecommendationKind::ConsistentAuthentic,
        ];
        for theme in [ThemeColors::light(), ThemeColors::dark()] {
            for verdict in verdicts {
                let (bg, fg, _) = ai_verdict_palette(verdict, &theme);
                assert_ne!(bg, fg);
            }
            for kind in ensemble_kinds {
                let (bg, fg, _) = ensemble_recommendation_palette(kind, &theme);
                assert_ne!(bg, fg);
                let zh = ensemble_recommendation_short_label(kind, Lang::Zh);
                let en = ensemble_recommendation_short_label(kind, Lang::En);
                assert!(!zh.is_empty() && !en.is_empty());
                assert!(!zh.contains('!') && !zh.contains('！'));
            }
            for av in auth_verdicts {
                let (bg, fg, _) = authenticity_verdict_palette(av, &theme);
                assert_ne!(bg, fg);
            }
            for st in pillar_statuses {
                let (bg, fg) = pillar_status_palette(st, &theme);
                assert_ne!(bg, fg);
            }
            for tier in tiers {
                let (bg, fg) = evidence_tier_palette(tier, &theme);
                assert_ne!(bg, fg);
            }
            for sev in severities {
                let (zh, bg, fg) = contradiction_severity_badge(sev, Lang::Zh, &theme);
                let (en, _, _) = contradiction_severity_badge(sev, Lang::En, &theme);
                assert!(!zh.is_empty() && !en.is_empty());
                assert_ne!(bg, fg);
            }
            for stage in stages {
                let (bg, fg, _) = provenance_stage_style(stage, &theme);
                assert_ne!(bg, fg);
            }
            for strength in strengths {
                let (label_zh, bg, fg) = ai_strength_badge(strength, Lang::Zh, &theme);
                let (label_en, _, _) = ai_strength_badge(strength, Lang::En, &theme);
                assert!(!label_zh.is_empty());
                assert!(!label_en.is_empty());
                assert_ne!(bg, fg);
            }
            let _ = ensemble_prob_color(0.92, &theme);
            let _ = ensemble_prob_color(0.55, &theme);
            let _ = ensemble_prob_color(0.08, &theme);
        }

        assert_eq!(ForensicCanvasOverlay::ACTIVE_MODES.len(), 7);
        assert!(ForensicCanvasOverlay::ACTIVE_MODES.contains(&ForensicCanvasOverlay::NeuralLocal));
        for mode in [
            ForensicCanvasOverlay::None,
            ForensicCanvasOverlay::NeuralLocal,
            ForensicCanvasOverlay::Ela,
            ForensicCanvasOverlay::BlockGrid,
            ForensicCanvasOverlay::CopyMove,
            ForensicCanvasOverlay::PatchHeatmap,
            ForensicCanvasOverlay::NoiseResidual,
            ForensicCanvasOverlay::FftSpectrum,
        ] {
            let (_, zh_t, zh_s) = forensic_overlay_card_meta(mode, Lang::Zh);
            let (_, en_t, en_s) = forensic_overlay_card_meta(mode, Lang::En);
            assert!(!zh_t.is_empty() && !zh_s.is_empty());
            assert!(!en_t.is_empty() && !en_s.is_empty());
            assert!(!zh_t.contains('!') && !zh_t.contains('！'));
            assert!(!zh_s.contains('!') && !zh_s.contains('！'));
        }

        let all_seven_presets = [
            AiModelPreset::Frontier2026Fp16,
            AiModelPreset::DeepfakeV2Int8,
            AiModelPreset::AiDeepfakeReal3Class,
            AiModelPreset::CommunityForensicsViT,
            AiModelPreset::DistilledInt8,
            AiModelPreset::SmogyInt8,
            AiModelPreset::Custom,
        ];
        for preset in all_seven_presets {
            let sub_zh = onnx_preset_meta_subline(preset, Lang::Zh);
            let sub_en = onnx_preset_meta_subline(preset, Lang::En);
            assert!(!sub_zh.is_empty() && !sub_en.is_empty());
            let (zh_t, zh_s) = onnx_preset_chip_labels(preset, Lang::Zh);
            let (en_t, en_s) = onnx_preset_chip_labels(preset, Lang::En);
            assert!(!zh_t.is_empty() && !zh_s.is_empty());
            assert!(!en_t.is_empty() && !en_s.is_empty());
            assert!(!zh_t.contains('!') && !zh_t.contains('！'));
            assert!(!zh_s.contains('!') && !zh_s.contains('！'));
        }
        assert!(onnx_preset_highlight_badge(AiModelPreset::Frontier2026Fp16, Lang::Zh).is_some());
        assert!(onnx_preset_highlight_badge(AiModelPreset::AiDeepfakeReal3Class, Lang::Zh).is_some());
        assert!(onnx_preset_highlight_badge(AiModelPreset::SmogyInt8, Lang::Zh).is_none());
        assert_eq!(format_prob_pct(0.924), "92%");
        assert_eq!(format_prob_pct(f32::NAN), "0%");
        assert_eq!(format_delta_pct(0.87), "+87%");
        assert_eq!(format_delta_pct(0.0), "0%");
        assert_eq!(
            clamp_drawer_model_name("Frontier 2026 FLUX.2 (FP16 · 42 MB)"),
            "Frontier 2026 FLUX.2 (FP16 · 42 MB)"
        );
        assert_eq!(
            clamp_drawer_model_name("Deepfake Detector v2 (INT8 · 83 MB)"),
            "Deepfake Detector v2 (INT8 · 83 MB)"
        );
        assert_eq!(
            clamp_drawer_model_name("AI / 换脸 / 实拍 三分类 (INT8 · 83 MB)"),
            "AI / 换脸 / 实拍 三分类 (INT8 · 83 MB)"
        );
        assert_eq!(
            clamp_drawer_model_name("CommunityForensics CVPR25 (FP32 · 83 MB)"),
            "CommunityForensics CVPR25…"
        );
        let long_custom =
            clamp_drawer_model_name("custom_multimodal_synthetic_detector_2026_fp16.onnx");
        assert!(long_custom.ends_with('…'));
        assert!(!long_custom.contains('('));
        assert!(long_custom.chars().count() < 34);

        for id in [
            "magic_format",
            "metadata_codec",
            "ai_watermark",
            "c2pa_iptc",
            "local_tamper",
            "timeline_path",
            "cross_check",
            "provenance_chain",
        ] {
            let p = PillarSummary {
                id: id.to_string(),
                index: 1,
                title_zh: "fallback".to_string(),
                title_en: "fallback".to_string(),
                status: PillarStatus::Clean,
                tier: EvidenceTier::HardEvidence,
                headline_zh: String::new(),
                headline_en: String::new(),
                detail_zh: String::new(),
                detail_en: String::new(),
                finding_count: 0,
            };
            let zh = pillar_drawer_short_title(&p, Lang::Zh);
            let en = pillar_drawer_short_title(&p, Lang::En);
            assert!(zh.chars().count() <= 11, "short zh title too wide: {zh}");
            assert!(!en.is_empty());
        }
        assert_eq!(clamp_drawer_takeaway("短文本", Lang::Zh), "短文本");
        assert!(clamp_drawer_takeaway(
            "这是一段超过二十二个中文字符的非常长取证摘要说明文字",
            Lang::Zh
        )
        .ends_with('…'));

        assert!(is_hard_ai_evidence(AiEvidenceKind::HardMetadata));
        assert!(is_hard_ai_evidence(AiEvidenceKind::C2paCredential));
        assert!(is_hard_ai_evidence(AiEvidenceKind::NationalAigc));
        assert!(is_hard_ai_evidence(AiEvidenceKind::StealthWatermark));
        assert!(!is_hard_ai_evidence(AiEvidenceKind::SpectralFft));
        assert!(!is_hard_ai_evidence(AiEvidenceKind::CameraExif));
    }

    #[test]
    fn generic_fingerprint_and_mb_progress_are_deterministic() {
        let fp_jpg_a = generic_image_fingerprint(ImageSourceFormat::Jpeg, Some(b"jpeg-bytes-1"), None);
        let fp_jpg_a2 = generic_image_fingerprint(ImageSourceFormat::Jpeg, Some(b"jpeg-bytes-1"), None);
        let fp_jpg_b = generic_image_fingerprint(ImageSourceFormat::Jpeg, Some(b"jpeg-bytes-2"), None);
        let fp_webp_a = generic_image_fingerprint(ImageSourceFormat::Webp, Some(b"jpeg-bytes-1"), None);
        assert_eq!(fp_jpg_a, fp_jpg_a2);
        assert_ne!(fp_jpg_a, fp_jpg_b);
        assert_ne!(fp_jpg_a, fp_webp_a);

        assert_eq!(
            format_mb_progress(5 * 1024 * 1024, Some(10 * 1024 * 1024)),
            "5.0 / 10.0 MB"
        );
        assert_eq!(format_mb_progress(0, None), "");
    }
}
