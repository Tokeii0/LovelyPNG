use std::sync::Arc;

use gpui::prelude::*;
use gpui::{
    Context, Div, Entity, FontWeight, Hsla, MouseButton, Render, RenderImage, ScrollHandle,
    SharedString, Window, div, point, px, relative,
};
use lovely_png_core::{
    AuthenticityReport, AuthenticityVerdict, BlockGridReport, C2paActionItem, C2paCertificateInfo,
    C2paFullReport, C2paHashStatus, C2paIngredientItem, CodecFingerprintReport,
    ContradictionFinding, ContradictionSeverity, CopyMoveReport, DeepExifInfo, DetectedFaceRegion,
    ElaReport, EnsembleRecommendationKind, EvidenceTier, ExifThumbnailReport, GpsCoordinates,
    Iptc8bimInfo, JpegCodecFingerprint, JpegQuantTable, ModelSpecialty, NeuralEnsembleReport,
    PerModelEnsembleEntry, PillarStatus, PillarSummary, PngCodecFingerprint, ProvenanceNode,
    ProvenanceStageKind, RgbaImageBuffer, StructuredXmpInfo, ThreeClassProbs, TimelineAnomaly,
    TimelineEvent, ToolCategory, ToolFingerprint, TransmissionPathReport, decode_document,
};

use crate::components::thumbnail::{
    make_preview_thumbnail, render_checker_thumbnail, rgba_to_render_image,
};
use crate::components::{
    ButtonVariant, IconName, compact_button_with_icon, icon, icon_only_button, pill_badge,
    segmented_pill_container, segmented_pill_item, status_dot,
};
use crate::i18n::{Lang, format_bytes, tr};
use crate::state::{
    AiModelDownloadState, AppStore, AuthenticityModalTab, ForensicCanvasOverlay, PendingAppAction,
};
use crate::theme::{
    RADIUS_CARD, RADIUS_PILL, RADIUS_SUBCARD, ThemeColors, hexa_hsla, mono_font, ui_font_medium,
    ui_font_semibold,
};

mod batch;
mod calibration;
mod consensus;
mod explanation;
mod region_impact;
mod review_job;
mod selection;
mod stability;
mod word_export;

const MODAL_WIDTH: f32 = 940.0;
const MODAL_MAX_HEIGHT: f32 = 700.0;
const MODAL_MIN_HEIGHT: f32 = 420.0;
const MODAL_VIEWPORT_MARGIN_H: f32 = 64.0;
const EXIF_THUMB_MAX_DIM: u32 = 400;
const EXIF_PREVIEW_TILE_W: f32 = 258.0;
const EXIF_PREVIEW_TILE_H: f32 = 144.0;

// ---------------------------------------------------------------------------
// Pure Formatting & Semantic Palette Helpers
// ---------------------------------------------------------------------------

pub(crate) fn clamp_modal_height(viewport_h: f32) -> f32 {
    if viewport_h > 0.0 {
        (viewport_h - MODAL_VIEWPORT_MARGIN_H).clamp(MODAL_MIN_HEIGHT, MODAL_MAX_HEIGHT)
    } else {
        MODAL_MAX_HEIGHT
    }
}

pub(crate) fn truncate_display_label(raw: &str, max_chars: usize) -> String {
    let trimmed = raw.trim();
    if max_chars == 0 {
        return String::new();
    }
    let count = trimmed.chars().count();
    if count <= max_chars {
        return trimmed.to_string();
    }
    if max_chars <= 3 {
        return trimmed.chars().take(max_chars).collect();
    }
    let prefix: String = trimmed.chars().take(max_chars - 3).collect();
    format!("{prefix}...")
}

pub(crate) fn format_hex_short(hex: &str, max_chars: usize) -> String {
    let trimmed = hex.trim();
    if trimmed.len() <= max_chars || max_chars <= 8 {
        return trimmed.to_string();
    }
    let head = (max_chars - 3) / 2;
    let tail = max_chars - 3 - head;
    format!("{}...{}", &trimmed[..head], &trimmed[trimmed.len() - tail..])
}

pub(crate) fn format_gps_coord(
    deg: f64,
    hemi_ref: Option<&str>,
    pos_fallback: &str,
    neg_fallback: &str,
) -> String {
    let hemi = hemi_ref
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(if deg < 0.0 {
            neg_fallback
        } else {
            pos_fallback
        });
    format!("{:.5}° {}", deg.abs(), hemi)
}

fn verdict_palette(verdict: AuthenticityVerdict, theme: &ThemeColors) -> (Hsla, Hsla) {
    match verdict {
        AuthenticityVerdict::AuthenticConsistent => (theme.success_soft, theme.success),
        AuthenticityVerdict::AiGeneratedConfirmed => (theme.indigo_soft, theme.indigo),
        AuthenticityVerdict::TamperedOrContradictory => (theme.danger_soft, theme.danger),
        AuthenticityVerdict::AiOrSyntheticSuspected | AuthenticityVerdict::EditedOrReencoded => {
            (theme.warning_soft, theme.warning)
        }
        AuthenticityVerdict::Inconclusive | AuthenticityVerdict::InsufficientMetadata => {
            (theme.slate_badge_bg, theme.slate_badge_fg)
        }
    }
}

fn evidence_tier_palette(tier: EvidenceTier, theme: &ThemeColors) -> (Hsla, Hsla, Hsla) {
    // Returns (dot_color, soft_bg, fg)
    match tier {
        EvidenceTier::HardEvidence => (theme.teal, theme.teal_soft, theme.teal),
        EvidenceTier::StrongFingerprint => (theme.accent, theme.accent_soft, theme.accent),
        EvidenceTier::ProbabilityInference => (theme.warning, theme.warning_soft, theme.warning),
    }
}

fn pillar_status_palette(status: PillarStatus, theme: &ThemeColors) -> (Hsla, Hsla, Hsla) {
    match status {
        PillarStatus::Clean => (theme.success, theme.success_soft, theme.success),
        PillarStatus::Info => (theme.info, theme.info_soft, theme.info),
        PillarStatus::Warning => (theme.warning, theme.warning_soft, theme.warning),
        PillarStatus::Alert => (theme.danger, theme.danger_soft, theme.danger),
    }
}

fn severity_palette(severity: ContradictionSeverity, theme: &ThemeColors) -> (Hsla, Hsla) {
    match severity {
        ContradictionSeverity::High => (theme.danger_soft, theme.danger),
        ContradictionSeverity::Medium => (theme.warning_soft, theme.warning),
        ContradictionSeverity::Low => (theme.info_soft, theme.info),
    }
}

fn stage_kind_palette(kind: ProvenanceStageKind, theme: &ThemeColors) -> (Hsla, Hsla) {
    match kind {
        ProvenanceStageKind::Origin => (theme.success_soft, theme.success),
        ProvenanceStageKind::AiWorkflow => (theme.indigo_soft, theme.indigo),
        ProvenanceStageKind::EditStep => (theme.warning_soft, theme.warning),
        ProvenanceStageKind::Encoding => (theme.info_soft, theme.info),
        ProvenanceStageKind::Transmission => (theme.warning_soft, theme.warning),
        ProvenanceStageKind::CurrentFile => (theme.accent_soft, theme.accent),
    }
}

fn score_palette(score: f32, theme: &ThemeColors) -> (Hsla, Hsla) {
    if score >= 65.0 {
        (theme.danger_soft, theme.danger)
    } else if score >= 35.0 {
        (theme.warning_soft, theme.warning)
    } else {
        (theme.success_soft, theme.success)
    }
}

pub(crate) fn ensemble_recommendation_palette(
    kind: EnsembleRecommendationKind,
    theme: &ThemeColors,
) -> (Hsla, Hsla, IconName) {
    match kind {
        EnsembleRecommendationKind::LocalFaceSwapOrInpaint => {
            (theme.danger_soft, theme.danger, IconName::AlertTriangle)
        }
        EnsembleRecommendationKind::FullImageAiGenerated => {
            (theme.indigo_soft, theme.indigo, IconName::Sparkles)
        }
        EnsembleRecommendationKind::Inconclusive | EnsembleRecommendationKind::ModelDisagreementReview => {
            (theme.info_soft, theme.info, IconName::Info)
        }
        EnsembleRecommendationKind::SuspiciousSynthetic => {
            (theme.warning_soft, theme.warning, IconName::Info)
        }
        EnsembleRecommendationKind::ConsistentAuthentic => {
            (theme.success_soft, theme.success, IconName::CheckCircle)
        }
    }
}

pub(crate) fn ensemble_recommendation_short_tag(
    kind: EnsembleRecommendationKind,
    lang: Lang,
) -> &'static str {
    match kind {
        EnsembleRecommendationKind::LocalFaceSwapOrInpaint => {
            tr(lang, "局部异常", "Local Anomaly")
        }
        EnsembleRecommendationKind::FullImageAiGenerated => {
            tr(lang, "倾向全图生成", "Likely Full-Image AI")
        }
        EnsembleRecommendationKind::Inconclusive => tr(lang, "无法判断", "Inconclusive"),
        EnsembleRecommendationKind::ModelDisagreementReview => {
            tr(lang, "模型分歧复核", "Disagreement Review")
        }
        EnsembleRecommendationKind::SuspiciousSynthetic => {
            tr(lang, "中度疑似合成", "Suspicious Synthetic")
        }
        EnsembleRecommendationKind::ConsistentAuthentic => {
            tr(lang, "未见明确信号", "No Clear Signal")
        }
    }
}

/// Risk palette for normalized probabilities (`0.0..=1.0`):
/// teal `< 40%`, amber `40%..65%`, coral red `>= 65%`.
pub(crate) fn prob_risk_palette(prob: f32, theme: &ThemeColors) -> (Hsla, Hsla) {
    let p = if prob.is_finite() {
        prob.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if p >= 0.65 {
        (theme.danger_soft, theme.danger)
    } else if p >= 0.40 {
        (theme.warning_soft, theme.warning)
    } else {
        (theme.teal_soft, theme.teal)
    }
}

/// Risk palette for local-vs-background contrast delta (`0.0..=1.0`):
/// amber `25%..40%`, coral red `>= 40%`, neutral slate `< 25%`.
pub(crate) fn delta_risk_palette(delta: f32, theme: &ThemeColors) -> (Hsla, Hsla) {
    let d = if delta.is_finite() {
        delta.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if d >= 0.40 {
        (theme.danger_soft, theme.danger)
    } else if d >= 0.25 {
        (theme.warning_soft, theme.warning)
    } else {
        (theme.slate_badge_bg, theme.text_secondary)
    }
}

fn specialty_pill_palette(specialty: ModelSpecialty, theme: &ThemeColors) -> (Hsla, Hsla) {
    match specialty {
        ModelSpecialty::FrontierModernAi => (theme.indigo_soft, theme.indigo),
        ModelSpecialty::FaceDeepfake => (theme.teal_soft, theme.teal),
        ModelSpecialty::ThreeClassSynthetic => (theme.accent_soft, theme.accent),
        ModelSpecialty::CrossGeneratorForensics => (theme.info_soft, theme.info),
        ModelSpecialty::GeneralLightweight
        | ModelSpecialty::LegacyDiffusion
        | ModelSpecialty::Custom => (theme.slate_badge_bg, theme.slate_badge_fg),
    }
}

pub(crate) fn format_prob_pct(prob: f32) -> String {
    let pct = if prob.is_finite() {
        (prob * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    format!("{pct:.0}%")
}

pub(crate) fn format_signed_delta_pct(delta: f32) -> String {
    let pct = if delta.is_finite() {
        (delta * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    if pct >= 0.5 {
        format!("+{pct:.0}%")
    } else {
        "0%".to_string()
    }
}

pub(crate) fn format_three_class_inline(tc: ThreeClassProbs, lang: Lang) -> String {
    let ai = if tc.artificial.is_finite() {
        (tc.artificial * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let df = if tc.deepfake.is_finite() {
        (tc.deepfake * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    let real = if tc.real.is_finite() {
        (tc.real * 100.0).clamp(0.0, 100.0)
    } else {
        0.0
    };
    match lang {
        Lang::Zh => format!("纯AI {ai:.0}% / 换脸 {df:.0}% / 实拍 {real:.0}%"),
        Lang::En => format!("AI {ai:.0}% / Swap {df:.0}% / Real {real:.0}%"),
    }
}

pub(crate) fn compute_face_peak_prob(ens: &NeuralEnsembleReport) -> Option<f32> {
    let has_non_legacy = ens
        .model_entries
        .iter()
        .any(|e| e.specialty != ModelSpecialty::LegacyDiffusion);
    let entry_max = ens
        .model_entries
        .iter()
        .filter(|e| !has_non_legacy || e.specialty != ModelSpecialty::LegacyDiffusion)
        .filter_map(|e| e.face_max_prob)
        .filter(|p| p.is_finite())
        .reduce(f32::max);
    let box_max = ens
        .detected_faces
        .iter()
        .map(|f| f.best_fake_prob)
        .filter(|p| p.is_finite())
        .reduce(f32::max);
    let consensus = ens.face_consensus_prob.filter(|p| p.is_finite());

    match (entry_max, box_max, consensus) {
        (None, None, None) => None,
        (None, None, Some(c)) => Some(c.clamp(0.0, 1.0)),
        (a, b, _) => Some(a.unwrap_or(0.0).max(b.unwrap_or(0.0)).clamp(0.0, 1.0)),
    }
}

pub(crate) fn format_face_chip_label(
    index_1based: usize,
    face: &DetectedFaceRegion,
    lang: Lang,
) -> String {
    let pct = format_prob_pct(face.best_fake_prob);
    let model = truncate_display_label(&face.top_model_name, 24);
    match lang {
        Lang::Zh => {
            if model.is_empty() {
                format!(
                    "人脸 #{index_1based} ({},{} {}×{}) · 最高疑似 {pct}",
                    face.x, face.y, face.width, face.height
                )
            } else {
                format!(
                    "人脸 #{index_1based} ({},{} {}×{}) · 最高疑似 {pct} · {model}",
                    face.x, face.y, face.width, face.height
                )
            }
        }
        Lang::En => {
            if model.is_empty() {
                format!(
                    "Face #{index_1based} ({},{} {}×{}) · Peak {pct}",
                    face.x, face.y, face.width, face.height
                )
            } else {
                format!(
                    "Face #{index_1based} ({},{} {}×{}) · Peak {pct} · {model}",
                    face.x, face.y, face.width, face.height
                )
            }
        }
    }
}

pub(crate) fn sanitize_ui_copy(raw: &str) -> String {
    raw.trim()
        .replace('！', "。")
        .replace('!', ".")
}

#[derive(Debug, Clone)]
struct EnsembleModalStatus {
    running: bool,
    progress_text: Option<String>,
    error_text: Option<String>,
    download_state: AiModelDownloadState,
}

fn short_pillar_title(pillar: &PillarSummary, lang: Lang) -> &str {
    match pillar.id.as_str() {
        "magic_format" => tr(lang, "格式与魔数", "Magic & Format"),
        "metadata_codec" => tr(lang, "元数据与编码", "Metadata & Codec"),
        "ai_watermark" => tr(lang, "AI 与隐形水印", "AI & Watermark"),
        "c2pa_iptc" => tr(lang, "C2PA 与 IPTC", "C2PA & IPTC"),
        "local_tamper" => tr(lang, "局部篡改取证", "Local Tamper"),
        "timeline_path" => tr(lang, "时间线与传输", "Timeline & Path"),
        "cross_check" => tr(lang, "跨源交叉印证", "Cross-Check"),
        "provenance_chain" => tr(lang, "加工溯源链路", "Provenance Chain"),
        _ => tr(lang, &pillar.title_zh, &pillar.title_en),
    }
}

fn localized_tier_short(tier: EvidenceTier, lang: Lang) -> &'static str {
    match lang {
        Lang::Zh => tier.label_zh(),
        Lang::En => match tier {
            EvidenceTier::HardEvidence => "Hard Evidence",
            EvidenceTier::StrongFingerprint => "Strong Fingerprint",
            EvidenceTier::ProbabilityInference => "Probabilistic",
        },
    }
}

// ---------------------------------------------------------------------------
// Reusable Section & Micro-Component Builders
// ---------------------------------------------------------------------------

fn section_card(theme: &ThemeColors) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .w_full()
        .p(px(14.0))
        .rounded(px(RADIUS_SUBCARD))
        .bg(theme.subcard_bg)
        .border_1()
        .border_color(theme.border)
}

fn section_heading(
    icon_name: IconName,
    icon_color: Hsla,
    title: impl Into<SharedString>,
    right_slot: Option<Div>,
    theme: &ThemeColors,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .w_full()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(7.0))
                .flex_1()
                .min_w_0()
                .child(icon(icon_name, 14.5, icon_color))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(12.5))
                        .line_height(px(17.0))
                        .text_color(theme.text_primary)
                        .min_w_0()
                        .truncate()
                        .child(title.into()),
                ),
        )
        .when_some(right_slot, |el, right| el.child(right))
}

fn evidence_tier_badge(tier: EvidenceTier, lang: Lang, theme: &ThemeColors) -> Div {
    let (dot, bg, fg) = evidence_tier_palette(tier, theme);
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .px(px(7.5))
        .py(px(2.0))
        .rounded(px(RADIUS_PILL))
        .bg(bg)
        .text_color(fg)
        .font(ui_font_medium())
        .text_size(px(10.5))
        .line_height(px(14.0))
        .whitespace_nowrap()
        .flex_shrink_0()
        .child(status_dot(dot))
        .child(localized_tier_short(tier, lang))
}

fn kv_row(
    label: impl Into<SharedString>,
    value: impl Into<SharedString>,
    mono_value: bool,
    theme: &ThemeColors,
) -> Div {
    let mut val = div()
        .text_size(px(11.5))
        .line_height(px(16.0))
        .text_color(theme.text_primary)
        .min_w_0()
        .flex_1();
    if mono_value {
        val = val.font(mono_font());
    } else {
        val = val.font(ui_font_medium());
    }

    div()
        .flex()
        .items_start()
        .justify_between()
        .gap(px(10.0))
        .w_full()
        .child(
            div()
                .text_size(px(11.0))
                .line_height(px(16.0))
                .text_color(theme.text_muted)
                .whitespace_nowrap()
                .flex_shrink_0()
                .child(label.into()),
        )
        .child(val.child(value.into()))
}

fn kv_row_compact(
    label: impl Into<SharedString>,
    value: impl Into<SharedString>,
    value_color: Hsla,
    mono_value: bool,
    theme: &ThemeColors,
) -> Div {
    let mut val = div()
        .text_size(px(11.5))
        .line_height(px(16.0))
        .text_color(value_color)
        .whitespace_nowrap()
        .flex_shrink_0();
    if mono_value {
        val = val.font(mono_font());
    } else {
        val = val.font(ui_font_semibold());
    }

    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .w_full()
        .child(
            div()
                .text_size(px(11.0))
                .line_height(px(16.0))
                .text_color(theme.text_secondary)
                .min_w_0()
                .flex_1()
                .truncate()
                .child(label.into()),
        )
        .child(val.child(value.into()))
}

// ---------------------------------------------------------------------------
// EXIF Thumbnail Side-by-Side GPU Texture Cache
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExifPreviewKey {
    tab_id: u64,
    content_revision: u64,
    thumb_w: u32,
    thumb_h: u32,
}

struct ExifPreviewCache {
    key: ExifPreviewKey,
    main_img: Arc<RenderImage>,
    thumb_img: Arc<RenderImage>,
    diff_img: Arc<RenderImage>,
}

// ---------------------------------------------------------------------------
// AuthenticityModalView
// ---------------------------------------------------------------------------

/// Wide `940x700` 8-Pillar Authenticity Forensics & Provenance Workbench modal
/// (`图像真伪取证与溯源工作台`).
pub struct AuthenticityModalView {
    store: Entity<AppStore>,
    exif_preview_cache: Option<ExifPreviewCache>,
    impact: region_impact::ImpactPanel,
    batch: batch::BatchPanel,
    word: word_export::WordExport,
    calibration: calibration::CalibrationPanel,
    selection: selection::SelectionPanel,
    consensus: consensus::ConsensusPanel,
    stability: stability::StabilityPanel,
    stale_images: Vec<Arc<RenderImage>>,
    body_scroll_handle: ScrollHandle,
    exif_tags_scroll_handle: ScrollHandle,
    last_modal_tab: AuthenticityModalTab,
    last_doc_tab_id: Option<u64>,
    last_doc_revision: u64,
}

impl AuthenticityModalView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();
        Self {
            store,
            exif_preview_cache: None,
            impact: region_impact::ImpactPanel::default(),
            batch: Default::default(),
            word: Default::default(),
            calibration: Default::default(),
            selection: Default::default(),
            consensus: Default::default(),
            stability: Default::default(),
            stale_images: Vec::new(),
            body_scroll_handle: ScrollHandle::new(),
            exif_tags_scroll_handle: ScrollHandle::new(),
            last_modal_tab: AuthenticityModalTab::ChainAndTimeline,
            last_doc_tab_id: None,
            last_doc_revision: 0,
        }
    }

    fn current_pixels(&self, cx: &Context<Self>) -> Option<RgbaImageBuffer> {
        let tab = self.store.read(cx).active_tab()?;
        if let Some(image) = &tab.mod_decode {
            return Some(image.image.clone());
        }
        if !tab.is_png() {
            return None;
        }
        decode_document(&tab.doc, &tab.preview_options)
            .ok()
            .map(|d| d.image)
    }

    fn drain_stale_images(&mut self, window: &mut Window) {
        for img in self.stale_images.drain(..) {
            let _ = window.drop_image(img);
        }
    }

    fn clear_exif_cache_to_stale(&mut self) {
        if let Some(old) = self.exif_preview_cache.take() {
            self.stale_images.push(old.main_img);
            self.stale_images.push(old.thumb_img);
            self.stale_images.push(old.diff_img);
        }
    }

    fn close_modal(&mut self, cx: &mut Context<Self>) {
        self.clear_exif_cache_to_stale();
        self.store.update(cx, |store, cx| {
            store.close_authenticity_modal();
            cx.notify();
        });
    }

    fn switch_modal_tab(&mut self, tab: AuthenticityModalTab, cx: &mut Context<Self>) {
        if tab != AuthenticityModalTab::ContradictionsAndTamper {
            self.clear_exif_cache_to_stale();
        }
        self.body_scroll_handle.set_offset(point(px(0.0), px(0.0)));
        self.store.update(cx, |store, cx| {
            if store.authenticity_modal_tab != tab {
                store.authenticity_modal_tab = tab;
                cx.notify();
            }
        });
    }

    fn request_app_action(&self, action: PendingAppAction, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.request_app_action(action);
            cx.notify();
        });
    }

    fn activate_overlay_and_close(
        &mut self,
        overlay: ForensicCanvasOverlay,
        cx: &mut Context<Self>,
    ) {
        self.clear_exif_cache_to_stale();
        self.store.update(cx, |store, cx| {
            store.set_forensic_overlay(overlay);
            store.close_authenticity_modal();
            cx.notify();
        });
    }

    /// Synchronizes the 3 GPU `RenderImage` previews for the EXIF thumbnail comparison
    /// (Tab 2 only). Drops old textures via `stale_images` -> `window.drop_image(...)`.
    fn sync_exif_preview_cache(
        &mut self,
        tab_id: u64,
        content_revision: u64,
        active_modal_tab: AuthenticityModalTab,
        exif_thumb: Option<&ExifThumbnailReport>,
        cx: &mut Context<Self>,
    ) {
        let Some(thumb) = exif_thumb else {
            self.clear_exif_cache_to_stale();
            return;
        };
        if active_modal_tab != AuthenticityModalTab::ContradictionsAndTamper {
            self.clear_exif_cache_to_stale();
            return;
        }

        let target_key = ExifPreviewKey {
            tab_id,
            content_revision,
            thumb_w: thumb.thumb_width,
            thumb_h: thumb.thumb_height,
        };
        if self
            .exif_preview_cache
            .as_ref()
            .is_some_and(|c| c.key == target_key)
        {
            return;
        }

        let main_buf: Option<RgbaImageBuffer> = {
            let store = self.store.read(cx);
            store.active_tab().and_then(|tab| {
                tab.mod_decode
                    .as_ref()
                    .map(|d| d.image.clone())
                    .or_else(|| {
                        decode_document(&tab.doc, &tab.preview_options)
                            .ok()
                            .map(|d| d.image)
                    })
            })
        };

        let main_thumb_buf = main_buf
            .as_ref()
            .map(|b| make_preview_thumbnail(b, EXIF_THUMB_MAX_DIM))
            .unwrap_or_else(|| RgbaImageBuffer::new_transparent(1, 1));
        let main_img = rgba_to_render_image(&main_thumb_buf);
        let thumb_img = rgba_to_render_image(&make_preview_thumbnail(
            &thumb.thumbnail_rgba,
            EXIF_THUMB_MAX_DIM,
        ));
        let diff_img = rgba_to_render_image(&make_preview_thumbnail(
            &thumb.diff_rgba,
            EXIF_THUMB_MAX_DIM,
        ));

        self.clear_exif_cache_to_stale();
        self.exif_preview_cache = Some(ExifPreviewCache {
            key: target_key,
            main_img,
            thumb_img,
            diff_img,
        });
    }

    // -----------------------------------------------------------------------
    // Header & Sub-Header
    // -----------------------------------------------------------------------

    fn render_header(
        &self,
        file_name: &str,
        report: Option<&AuthenticityReport>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let short_name = truncate_display_label(file_name, 20);

        let mut left = div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .flex_1()
            .min_w_0()
            .child(icon(IconName::Shield, 17.0, theme.accent))
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_size(px(14.5))
                    .line_height(px(20.0))
                    .text_color(theme.text_primary)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(tr(
                        lang,
                        "图像真伪取证与溯源工作台",
                        "Authenticity & Provenance Workbench",
                    )),
            );

        if !short_name.is_empty() {
            left = left.child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_secondary)
                    .px(px(7.0))
                    .py(px(2.0))
                    .rounded(px(6.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border)
                    .min_w_0()
                    .truncate()
                    .child(short_name),
            );
        }

        if let Some(rep) = report {
            left = left.child(
                pill_badge(
                    rep.container.magic.format_label.clone(),
                    theme.slate_badge_bg,
                    theme.slate_badge_fg,
                )
                .font(mono_font())
                .text_size(px(10.5))
                .px(px(7.0))
                .py(px(2.0)),
            );

            if rep.container.magic.spoofing_detected {
                left = left.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .px(px(8.0))
                        .py(px(2.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.danger_soft)
                        .border_1()
                        .border_color(theme.danger.opacity(0.35))
                        .text_color(theme.danger)
                        .font(ui_font_semibold())
                        .text_size(px(10.5))
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(icon(IconName::AlertTriangle, 11.5, theme.danger))
                        .child(tr(lang, "扩展名伪装", "Extension Spoofed")),
                );
            }
        }

        let mut right = div().flex().items_center().gap(px(6.0)).flex_shrink_0();

        if let Some(rep) = report {
            let (v_bg, v_fg) = verdict_palette(rep.verdict, theme);
            right = right.child(
                pill_badge(
                    tr(lang, rep.verdict.label_zh(), rep.verdict.label_en()),
                    v_bg,
                    v_fg,
                )
                .text_size(px(11.0))
                .px(px(9.0))
                .py(px(3.0)),
            );

            right = right
                .child(
                    compact_button_with_icon(
                        "auth-modal-export-html",
                        IconName::FileText,
                        tr(lang, "导出 HTML 报告", "Export HTML"),
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .h(px(28.0))
                    .px(px(9.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.request_app_action(PendingAppAction::ExportAuthenticityHtml, cx);
                    })),
                )
                .child(
                    compact_button_with_icon(
                        "auth-modal-export-json",
                        IconName::Code,
                        tr(lang, "导出 JSON", "Export JSON"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(28.0))
                    .px(px(9.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.request_app_action(PendingAppAction::ExportAuthenticityJson, cx);
                    })),
                );
        }

        right = right.child(
            icon_only_button(
                "authenticity-modal-close",
                IconName::X,
                15.0,
                ButtonVariant::Ghost,
                false,
                theme,
            )
            .on_click(cx.listener(|this, _, _, cx| {
                this.close_modal(cx);
            })),
        );

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .w_full()
            .px(px(18.0))
            .py(px(10.0))
            .border_b_1()
            .border_color(theme.border_subtle)
            .flex_shrink_0()
            .child(left)
            .child(right)
    }

    fn render_sub_header(
        &self,
        active_tab: AuthenticityModalTab,
        contradiction_count: usize,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        if active_tab == AuthenticityModalTab::Batch && self.store.read(cx).active_tab().is_none() {
            return div();
        }
        if active_tab.is_ai_tool() {
            let mut nav = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(5.))
                .w_full()
                .px(px(16.))
                .py(px(8.))
                .bg(theme.subcard_bg)
                .border_b_1()
                .border_color(theme.border_subtle)
                .flex_shrink_0();
            for (i, &tab) in AuthenticityModalTab::ALL
                .iter()
                .filter(|t| t.is_ai_tool())
                .enumerate()
            {
                nav = nav.child(
                    segmented_pill_item(
                        ("review-tab", i),
                        tr(lang, tab.label_zh(), tab.label_en()),
                        tab == active_tab,
                        theme,
                    )
                    .px(px(9.))
                    .on_click(cx.listener(move |this, _, _, cx| this.switch_modal_tab(tab, cx))),
                );
            }
            return nav.child(div().flex_1()).child(
                compact_button_with_icon(
                    "review-to-report",
                    IconName::Shield,
                    tr(lang, "取证报告", "Report"),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_modal_tab(AuthenticityModalTab::ChainAndTimeline, cx);
                })),
            );
        }
        let tab1_label = tr(lang, "加工链路与时间线", "Timeline");
        let tab2_label = if contradiction_count > 0 {
            match lang {
                Lang::Zh => format!("交叉印证与局部篡改 ({contradiction_count})"),
                Lang::En => format!("Tampering ({contradiction_count})"),
            }
        } else {
            tr(lang, "交叉印证与局部篡改", "Tampering").to_string()
        };
        let tab3_label = tr(lang, "元数据与 C2PA", "Metadata & C2PA");

        let tabs = segmented_pill_container(theme)
            .child(
                segmented_pill_item(
                    "auth-tab-chain-timeline",
                    tab1_label,
                    active_tab == AuthenticityModalTab::ChainAndTimeline,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_modal_tab(AuthenticityModalTab::ChainAndTimeline, cx);
                })),
            )
            .child(
                segmented_pill_item(
                    "auth-tab-contradictions-tamper",
                    tab2_label,
                    active_tab == AuthenticityModalTab::ContradictionsAndTamper,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_modal_tab(AuthenticityModalTab::ContradictionsAndTamper, cx);
                })),
            )
            .child(
                segmented_pill_item(
                    "auth-tab-metadata-c2pa",
                    tab3_label,
                    active_tab == AuthenticityModalTab::MetadataAndC2pa,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_modal_tab(AuthenticityModalTab::MetadataAndC2pa, cx);
                })),
            )
            .child(
                segmented_pill_item(
                    "auth-tab-ai-tools",
                    tr(lang, "AI 复核工具", "AI tools"),
                    false,
                    theme,
                )
                .bg(theme.accent_soft)
                .text_color(theme.accent)
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_modal_tab(AuthenticityModalTab::Explanation, cx);
                })),
            );

        let legend_item = |tier: EvidenceTier| {
            let (dot, _, _) = evidence_tier_palette(tier, theme);
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .whitespace_nowrap()
                .flex_shrink_0()
                .child(status_dot(dot))
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(theme.text_secondary)
                        .child(localized_tier_short(tier, lang)),
                )
        };

        let legend = div()
            .flex()
            .items_center()
            .gap(px(10.0))
            .flex_shrink_0()
            .child(legend_item(EvidenceTier::HardEvidence))
            .child(legend_item(EvidenceTier::StrongFingerprint))
            .child(legend_item(EvidenceTier::ProbabilityInference));

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .w_full()
            .px(px(18.0))
            .py(px(8.0))
            .bg(theme.subcard_bg)
            .border_b_1()
            .border_color(theme.border_subtle)
            .flex_shrink_0()
            .child(tabs)
            .child(legend)
    }

    // -----------------------------------------------------------------------
    // Tab 1: Provenance Chain, 8-Pillar Summary, Timeline & Transmission Path
    // -----------------------------------------------------------------------

    fn render_tab_chain_and_timeline(
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(Self::render_executive_summary_banner(report, lang, theme))
            .child(Self::render_provenance_chain_section(
                &report.provenance_chain,
                lang,
                theme,
            ))
            .child(Self::render_eight_pillar_grid(&report.pillars, lang, theme))
            .child(Self::render_timeline_section(
                &report.timeline,
                &report.timeline_anomalies,
                lang,
                theme,
            ))
            .child(Self::render_transmission_section(
                &report.transmission,
                lang,
                theme,
            ))
    }

    fn render_executive_summary_banner(
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let (v_bg, v_fg) = verdict_palette(report.verdict, theme);
        let (risk_bg, risk_fg) = score_palette(report.overall_risk_score, theme);

        let risk_label = match lang {
            Lang::Zh => format!("综合风险分 {:.0}/100", report.overall_risk_score),
            Lang::En => format!("Risk Score {:.0}/100", report.overall_risk_score),
        };
        let dims_label = if let Some(sz) = report.file_context.file_size {
            format!(
                "{}×{} · {}",
                report.image_width,
                report.image_height,
                format_bytes(sz as usize)
            )
        } else {
            format!("{}×{}", report.image_width, report.image_height)
        };

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .px(px(14.0))
            .py(px(11.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(v_bg.opacity(if theme.is_dark { 0.55 } else { 0.65 }))
            .border_1()
            .border_color(v_fg.opacity(0.28))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(7.0))
                            .flex_1()
                            .min_w_0()
                            .child(icon(IconName::Shield, 15.0, v_fg))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.5))
                                    .line_height(px(18.0))
                                    .text_color(theme.text_primary)
                                    .min_w_0()
                                    .flex_1()
                                    .child(tr(lang, &report.summary_zh, &report.summary_en).to_string()),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .flex_shrink_0()
                            .child(
                                pill_badge(dims_label, theme.card_bg, theme.text_secondary)
                                    .font(mono_font())
                                    .text_size(px(10.5)),
                            )
                            .child(
                                pill_badge(risk_label, risk_bg, risk_fg)
                                    .font(mono_font())
                                    .text_size(px(10.5)),
                            ),
                    ),
            )
            .child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(16.0))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, &report.caveat_zh, &report.caveat_en).to_string()),
            )
    }

    fn render_provenance_chain_section(
        chain: &[ProvenanceNode],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let count_badge = pill_badge(
            match lang {
                Lang::Zh => format!("{} 个阶段节点", chain.len()),
                Lang::En => format!("{} stages", chain.len()),
            },
            theme.slate_badge_bg,
            theme.slate_badge_fg,
        )
        .text_size(px(10.5));

        let mut card = section_card(theme).child(section_heading(
            IconName::Layers,
            theme.accent,
            tr(
                lang,
                "图像加工与溯源链路",
                "Image Processing & Provenance Chain",
            ),
            Some(count_badge),
            theme,
        ));

        if chain.is_empty() {
            return card.child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "未重建出明确的加工链路节点。",
                        "No provenance chain stages reconstructed.",
                    )),
            );
        }

        let mut rows_col = div().flex().flex_col().gap(px(8.0)).w_full();
        let cols_per_row = 3usize;

        for (row_idx, row_nodes) in chain.chunks(cols_per_row).enumerate() {
            let mut row = div().flex().items_center().gap(px(7.0)).w_full();

            for (col_idx, node) in row_nodes.iter().enumerate() {
                if col_idx > 0 {
                    row = row.child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(18.0))
                            .rounded(px(RADIUS_PILL))
                            .bg(theme.card_bg)
                            .border_1()
                            .border_color(theme.border)
                            .flex_shrink_0()
                            .child(icon(IconName::ChevronRight, 12.0, theme.text_muted)),
                    );
                }

                let step_num = row_idx * cols_per_row + col_idx + 1;
                let (stage_bg, stage_fg) = stage_kind_palette(node.kind, theme);
                let border_col = match node.verified {
                    Some(true) => theme.success.opacity(0.45),
                    Some(false) => theme.danger.opacity(0.50),
                    None => theme.border,
                };

                let mut top_row = div()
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
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(17.0))
                                    .rounded(px(RADIUS_PILL))
                                    .bg(theme.slate_badge_bg)
                                    .text_color(theme.text_secondary)
                                    .font(mono_font())
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_size(px(9.5))
                                    .flex_shrink_0()
                                    .child(format!("{step_num}")),
                            )
                            .child(
                                pill_badge(
                                    tr(lang, node.kind.label_zh(), node.kind.label_en()),
                                    stage_bg,
                                    stage_fg,
                                )
                                .text_size(px(10.0))
                                .px(px(7.0))
                                .py(px(1.5)),
                            ),
                    );

                if let Some(verified) = node.verified {
                    let (v_icon, v_bg, v_fg, v_text) = if verified {
                        (
                            IconName::CheckCircle,
                            theme.success_soft,
                            theme.success,
                            tr(lang, "已核验", "Verified"),
                        )
                    } else {
                        (
                            IconName::AlertTriangle,
                            theme.danger_soft,
                            theme.danger,
                            tr(lang, "已破坏", "Broken"),
                        )
                    };
                    top_row = top_row.child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .px(px(6.0))
                            .py(px(1.5))
                            .rounded(px(RADIUS_PILL))
                            .bg(v_bg)
                            .text_color(v_fg)
                            .font(ui_font_semibold())
                            .text_size(px(10.0))
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(icon(v_icon, 10.5, v_fg))
                            .child(v_text),
                    );
                }

                let mut node_card = div()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .flex_1()
                    .min_w_0()
                    .p(px(10.0))
                    .rounded(px(10.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(border_col)
                    .child(top_row)
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(12.0))
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .child(truncate_display_label(&node.actor_tool, 34)),
                    )
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .line_height(px(15.0))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, &node.title_zh, &node.title_en).to_string()),
                    );

                if let Some(ts) = node.timestamp.as_deref().filter(|s| !s.trim().is_empty()) {
                    node_card = node_card.child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.0))
                            .line_height(px(14.0))
                            .text_color(theme.text_muted)
                            .child(truncate_display_label(ts, 28)),
                    );
                }

                node_card = node_card
                    .child(
                        div()
                            .text_size(px(10.5))
                            .line_height(px(15.5))
                            .text_color(theme.text_secondary)
                            .child(truncate_display_label(
                                tr(lang, &node.detail_zh, &node.detail_en),
                                92,
                            )),
                    )
                    .child(
                        div()
                            .pt(px(2.0))
                            .flex()
                            .items_center()
                            .child(evidence_tier_badge(node.tier, lang, theme)),
                    );

                row = row.child(node_card);
            }

            // Fill trailing column slots so wrapped rows align cleanly beneath row 1 columns.
            for col_idx in row_nodes.len()..cols_per_row {
                if col_idx > 0 {
                    row = row.child(div().w(px(18.0)).flex_shrink_0());
                }
                row = row.child(div().flex_1().min_w_0());
            }

            rows_col = rows_col.child(row);
        }

        card = card.child(rows_col);
        card
    }

    fn render_eight_pillar_grid(
        pillars: &[PillarSummary],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let mut card = section_card(theme).child(section_heading(
            IconName::Shield,
            theme.accent,
            tr(lang, "八维取证维度总览", "8-Pillar Forensics Summary"),
            Some(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("{} 项维度", pillars.len()),
                        Lang::En => format!("{} pillars", pillars.len()),
                    },
                    theme.slate_badge_bg,
                    theme.slate_badge_fg,
                )
                .text_size(px(10.5)),
            ),
            theme,
        ));

        for row_chunk in pillars.chunks(4) {
            let mut row = div().flex().items_start().gap(px(8.0)).w_full();
            for pillar in row_chunk {
                let (dot_col, st_bg, st_fg) = pillar_status_palette(pillar.status, theme);
                let border_col = match pillar.status {
                    PillarStatus::Alert => theme.danger.opacity(0.35),
                    PillarStatus::Warning => theme.warning.opacity(0.35),
                    _ => theme.border,
                };

                let tile = div()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .flex_1()
                    .min_w_0()
                    .p(px(10.0))
                    .rounded(px(10.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(border_col)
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
                                    .flex_1()
                                    .min_w_0()
                                    .child(status_dot(dot_col))
                                    .child(
                                        div()
                                            .font(ui_font_semibold())
                                            .text_size(px(11.5))
                                            .text_color(theme.text_primary)
                                            .flex_1()
                                            .min_w_0()
                                            .overflow_hidden()
                                            .whitespace_nowrap()
                                            .text_ellipsis()
                                            .child(short_pillar_title(pillar, lang).to_string()),
                                    ),
                            )
                            .child(
                                pill_badge(
                                    tr(lang, pillar.status.label_zh(), pillar.status.label_en()),
                                    st_bg,
                                    st_fg,
                                )
                                .text_size(px(10.0))
                                .px(px(6.0))
                                .py(px(1.5))
                                .flex_shrink_0(),
                            ),
                    )
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.text_primary)
                            .child(
                                tr(lang, &pillar.headline_zh, &pillar.headline_en).to_string(),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .line_height(px(14.5))
                            .text_color(theme.text_muted)
                            .child(truncate_display_label(
                                tr(lang, &pillar.detail_zh, &pillar.detail_en),
                                68,
                            )),
                    );

                row = row.child(tile);
            }

            // Fill trailing placeholders if a row has fewer than 4 items to preserve crisp 4-column grid alignment.
            for _ in row_chunk.len()..4 {
                row = row.child(div().flex_1().min_w_0());
            }

            card = card.child(row);
        }

        card
    }

    fn render_timeline_section(
        timeline: &[TimelineEvent],
        anomalies: &[TimelineAnomaly],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let badge = if !anomalies.is_empty() {
            pill_badge(
                match lang {
                    Lang::Zh => format!("{} 处时间异常", anomalies.len()),
                    Lang::En => format!("{} anomalies", anomalies.len()),
                },
                theme.danger_soft,
                theme.danger,
            )
        } else {
            pill_badge(
                match lang {
                    Lang::Zh => format!("{} 条时间记录", timeline.len()),
                    Lang::En => format!("{} events", timeline.len()),
                },
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        }
        .text_size(px(10.5));

        let mut card = section_card(theme).child(section_heading(
            IconName::Activity,
            if anomalies.is_empty() {
                theme.accent
            } else {
                theme.danger
            },
            tr(lang, "跨源时间线与悖论校验", "Cross-Source Timeline"),
            Some(badge),
            theme,
        ));

        // Timeline anomalies callout banner
        if !anomalies.is_empty() {
            let has_high = anomalies
                .iter()
                .any(|a| a.severity == ContradictionSeverity::High);
            let (banner_bg, banner_fg) = if has_high {
                (theme.danger_soft, theme.danger)
            } else {
                (theme.warning_soft, theme.warning)
            };

            let mut banner = div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .w_full()
                .p(px(11.0))
                .rounded(px(10.0))
                .bg(banner_bg)
                .border_1()
                .border_color(banner_fg.opacity(0.35))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(icon(IconName::AlertTriangle, 14.0, banner_fg))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(12.0))
                                .text_color(banner_fg)
                                .child(tr(
                                    lang,
                                    "检测到跨源时间线异常与倒挂矛盾",
                                    "Cross-Source Timeline Paradox Detected",
                                )),
                        ),
                );

            for anomaly in anomalies {
                let (sev_bg, sev_fg) = severity_palette(anomaly.severity, theme);
                banner = banner.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .p(px(8.0))
                        .rounded(px(8.0))
                        .bg(theme.card_bg.opacity(if theme.is_dark { 0.85 } else { 0.92 }))
                        .border_1()
                        .border_color(sev_fg.opacity(0.24))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .flex_wrap()
                                .gap(px(6.0))
                                .child(
                                    pill_badge(
                                        tr(
                                            lang,
                                            anomaly.severity.label_zh(),
                                            anomaly.severity.label_en(),
                                        ),
                                        sev_bg,
                                        sev_fg,
                                    )
                                    .text_size(px(10.0))
                                    .px(px(6.5))
                                    .py(px(1.5)),
                                )
                                .child(evidence_tier_badge(anomaly.tier, lang, theme))
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_size(px(11.5))
                                        .text_color(theme.text_primary)
                                        .child(
                                            tr(lang, &anomaly.title_zh, &anomaly.title_en)
                                                .to_string(),
                                        ),
                                ),
                        )
                        .child(
                            div()
                                .text_size(px(11.0))
                                .line_height(px(16.0))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, &anomaly.detail_zh, &anomaly.detail_en).to_string()),
                        ),
                );
            }

            card = card.child(banner);
        }

        if timeline.is_empty() {
            return card.child(
                div()
                    .p(px(12.0))
                    .rounded(px(8.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(theme.border)
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "文件中未发现可解析的时间戳记录（EXIF / XMP / PNG tIME / IPTC / C2PA 均为空）。",
                        "No parsable timestamps found across EXIF, XMP, PNG tIME, IPTC, or C2PA.",
                    )),
            );
        }

        // Chronological table
        let mut table = div()
            .flex()
            .flex_col()
            .w_full()
            .rounded(px(10.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .w_full()
                    .px(px(11.0))
                    .py(px(7.0))
                    .bg(theme.slate_badge_bg)
                    .border_b_1()
                    .border_color(theme.border)
                    .child(
                        div()
                            .w(px(174.0))
                            .flex_shrink_0()
                            .font(ui_font_semibold())
                            .text_size(px(10.5))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "时间", "Timestamp")),
                    )
                    .child(
                        div()
                            .w(px(154.0))
                            .flex_shrink_0()
                            .font(ui_font_semibold())
                            .text_size(px(10.5))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "来源", "Source")),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .font(ui_font_semibold())
                            .text_size(px(10.5))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "工具 / 事件", "Tool / Event")),
                    )
                    .child(
                        div()
                            .w(px(72.0))
                            .flex_shrink_0()
                            .font(ui_font_semibold())
                            .text_size(px(10.5))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "状态", "Status")),
                    ),
            );

        for (idx, ev) in timeline.iter().enumerate() {
            let row_bg = if ev.is_anomaly {
                theme.danger_soft.opacity(if theme.is_dark { 0.45 } else { 0.60 })
            } else if idx % 2 == 1 {
                theme.subcard_bg.opacity(0.65)
            } else {
                theme.card_bg
            };

            let mut detail_col = div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(6.0))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.5))
                                .text_color(theme.text_primary)
                                .child(tr(lang, &ev.action_zh, &ev.action_en).to_string()),
                        )
                        .when_some(ev.tool.clone(), |el, tool| {
                            el.child(
                                pill_badge(
                                    truncate_display_label(&tool, 28),
                                    theme.slate_badge_bg,
                                    theme.text_secondary,
                                )
                                .text_size(px(10.0))
                                .px(px(6.5))
                                .py(px(1.0)),
                            )
                        }),
                );

            let anomaly_note = match lang {
                Lang::Zh => ev.anomaly_note_zh.as_deref(),
                Lang::En => ev.anomaly_note_en.as_deref(),
            };
            if let Some(note) = anomaly_note.filter(|s| !s.trim().is_empty()) {
                detail_col = detail_col.child(
                    div()
                        .text_size(px(10.5))
                        .line_height(px(14.5))
                        .text_color(theme.danger)
                        .child(note.to_string()),
                );
            }

            let status_pill = if ev.is_anomaly {
                pill_badge(tr(lang, "异常", "Anomaly"), theme.danger_soft, theme.danger)
            } else {
                pill_badge(tr(lang, "正常", "Normal"), theme.success_soft, theme.success)
            }
            .text_size(px(10.0))
            .px(px(7.0))
            .py(px(1.5));

            let mut row = div()
                .flex()
                .items_start()
                .gap(px(10.0))
                .w_full()
                .px(px(11.0))
                .py(px(7.5))
                .bg(row_bg);

            if idx + 1 < timeline.len() {
                row = row.border_b_1().border_color(theme.border_subtle);
            }
            if ev.is_anomaly {
                row = row.border_l_2().border_color(theme.danger);
            }

            row = row
                .child(
                    div()
                        .w(px(174.0))
                        .flex_shrink_0()
                        .font(mono_font())
                        .text_size(px(11.0))
                        .text_color(if ev.is_anomaly {
                            theme.danger
                        } else {
                            theme.text_primary
                        })
                        .child(ev.timestamp_raw.clone()),
                )
                .child(
                    div()
                        .w(px(154.0))
                        .flex_shrink_0()
                        .flex()
                        .flex_col()
                        .gap(px(1.0))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .child(
                                    tr(lang, &ev.source_label_zh, &ev.source_label_en).to_string(),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(9.5))
                                .text_color(theme.text_muted)
                                .child(ev.source_key.clone()),
                        ),
                )
                .child(detail_col)
                .child(div().w(px(72.0)).flex_shrink_0().flex().child(status_pill));

            table = table.child(row);
        }

        card.child(table)
    }

    fn render_transmission_section(
        tx: &TransmissionPathReport,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let mut card = section_card(theme).child(section_heading(
            IconName::ExternalLink,
            theme.warning,
            tr(
                lang,
                "传输路径与社交平台二压推断",
                "Transmission & Platform Re-Encoding Path",
            ),
            Some(evidence_tier_badge(
                EvidenceTier::ProbabilityInference,
                lang,
                theme,
            )),
            theme,
        ));

        // Status chips + summary
        let reenc_pill = if tx.likely_reencoded {
            pill_badge(
                tr(lang, "存在二次转码特征", "Likely Re-Encoded"),
                theme.warning_soft,
                theme.warning,
            )
        } else {
            pill_badge(
                tr(lang, "未见明显二压痕迹", "No Obvious Re-Encoding"),
                theme.success_soft,
                theme.success,
            )
        };
        let strip_pill = if tx.metadata_stripped {
            pill_badge(
                tr(lang, "原始元数据已剥离", "Metadata Stripped"),
                theme.warning_soft,
                theme.warning,
            )
        } else {
            pill_badge(
                tr(lang, "保留部分原始元数据", "Metadata Retained"),
                theme.info_soft,
                theme.info,
            )
        };

        card = card.child(
            div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(8.0))
                .w_full()
                .child(reenc_pill.text_size(px(10.5)))
                .child(strip_pill.text_size(px(10.5)))
                .child(
                    div()
                        .text_size(px(11.5))
                        .line_height(px(16.0))
                        .text_color(theme.text_secondary)
                        .flex_1()
                        .min_w_0()
                        .child(tr(lang, &tx.summary_zh, &tx.summary_en).to_string()),
                ),
        );

        // Inferred hops
        let hops = match lang {
            Lang::Zh => &tx.inferred_hops_zh,
            Lang::En => &tx.inferred_hops_en,
        };
        if !hops.is_empty() {
            let mut hop_row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(6.0))
                .w_full();
            for (idx, hop) in hops.iter().enumerate() {
                if idx > 0 {
                    hop_row = hop_row.child(icon(IconName::ChevronRight, 12.0, theme.text_muted));
                }
                hop_row = hop_row.child(
                    pill_badge(hop.clone(), theme.card_bg, theme.text_primary)
                        .border_1()
                        .border_color(theme.border)
                        .text_size(px(11.0)),
                );
            }
            card = card.child(hop_row);
        }

        // Suspected platform cards
        if !tx.suspected_platforms.is_empty() {
            let mut plat_list = div().flex().flex_col().gap(px(8.0)).w_full();
            for hint in &tx.suspected_platforms {
                let conf = hint.confidence.clamp(0.0, 100.0);
                let reasons = match lang {
                    Lang::Zh => &hint.reasons_zh,
                    Lang::En => &hint.reasons_en,
                };
                let mut p_card = div()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .w_full()
                    .p(px(10.0))
                    .rounded(px(10.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(theme.border)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .w_full()
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(7.0))
                                    .flex_1()
                                    .min_w_0()
                                    .child(
                                        div()
                                            .font(ui_font_semibold())
                                            .text_size(px(12.0))
                                            .text_color(theme.text_primary)
                                            .child(hint.name.clone()),
                                    )
                                    .child(evidence_tier_badge(hint.tier, lang, theme)),
                            )
                            .child(
                                pill_badge(
                                    match lang {
                                        Lang::Zh => format!("置信度 {conf:.0}%"),
                                        Lang::En => format!("{conf:.0}% confidence"),
                                    },
                                    theme.warning_soft,
                                    theme.warning,
                                )
                                .font(mono_font())
                                .text_size(px(10.5)),
                            ),
                    );

                for reason in reasons {
                    p_card = p_card.child(
                        div()
                            .flex()
                            .items_start()
                            .gap(px(6.0))
                            .w_full()
                            .child(
                                div()
                                    .pt(px(5.0))
                                    .child(status_dot(theme.text_muted)),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .line_height(px(16.0))
                                    .text_color(theme.text_secondary)
                                    .flex_1()
                                    .min_w_0()
                                    .child(reason.clone()),
                            ),
                    );
                }

                plat_list = plat_list.child(p_card);
            }
            card = card.child(plat_list);
        }

        // Explicit probabilistic disclaimer
        card.child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .px(px(10.0))
                .py(px(6.0))
                .rounded(px(8.0))
                .bg(theme.warning_soft.opacity(if theme.is_dark { 0.45 } else { 0.65 }))
                .child(icon(IconName::Info, 13.0, theme.warning))
                .child(
                    div()
                        .text_size(px(10.5))
                        .line_height(px(15.0))
                        .text_color(theme.text_secondary)
                        .flex_1()
                        .min_w_0()
                        .child(tr(
                            lang,
                            "概率推断（需复核）：不同社交平台与转码器可能共享相似量化表或尺寸策略，平台路径推断仅供辅助溯源参考。",
                            "Probability Inference (Review Advised): Social apps and encoders may share quantization tables or resize thresholds; treat platform hints as corroborative only.",
                        )),
                ),
        )
    }

    // -----------------------------------------------------------------------
    // Tab 2: Multi-Model Ensemble, Cross-Check Contradictions, EXIF & Tamper
    // -----------------------------------------------------------------------

    fn render_tab_contradictions_and_tamper(
        &self,
        report: &AuthenticityReport,
        ensemble_status: &EnsembleModalStatus,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(self.render_neural_ensemble_section(
                report.neural_ensemble.as_ref(),
                ensemble_status,
                lang,
                theme,
                cx,
            ))
            .child(Self::render_contradictions_section(
                &report.contradictions,
                lang,
                theme,
            ));

        if let Some(exif_thumb) = report.exif_thumbnail.as_ref() {
            root = root.child(self.render_exif_thumbnail_comparison(
                exif_thumb,
                report.image_width,
                report.image_height,
                lang,
                theme,
            ));
        }

        root.child(self.render_local_tamper_row(
            &report.ela,
            &report.block_grid,
            &report.copy_move,
            lang,
            theme,
            cx,
        ))
        .child(Self::render_tool_fingerprints_section(
            &report.tool_fingerprints,
            lang,
            theme,
        ))
    }

    fn render_ensemble_live_status_banners(
        status: &EnsembleModalStatus,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Option<Div> {
        let mut banners = div().flex().flex_col().gap(px(6.0)).w_full();
        let mut has_any = false;

        if status.running {
            has_any = true;
            let text = status
                .progress_text
                .as_deref()
                .map(sanitize_ui_copy)
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    tr(
                        lang,
                        "正在执行多模型神经联合复核与人脸特写对比…",
                        "Running multi-model neural ensemble and face-crop comparison…",
                    )
                    .to_string()
                });
            banners = banners.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .px(px(10.0))
                    .py(px(7.5))
                    .rounded(px(8.0))
                    .bg(theme.accent_soft)
                    .border_1()
                    .border_color(theme.accent_border)
                    .child(icon(IconName::RefreshCw, 13.5, theme.accent))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.accent)
                            .flex_1()
                            .min_w_0()
                            .child(text),
                    ),
            );
        }

        if let AiModelDownloadState::Downloading {
            downloaded_bytes,
            total_bytes,
            ..
        } = &status.download_state
        {
            has_any = true;
            let stage_label = status
                .download_state
                .display_stage_label(lang)
                .map(sanitize_ui_copy)
                .unwrap_or_else(|| {
                    tr(lang, "正在下载推荐模型组合…", "Downloading recommended bundle…")
                        .to_string()
                });
            let dl_usize = usize::try_from(*downloaded_bytes).unwrap_or(usize::MAX);
            let (progress_meta, ratio_opt) = match total_bytes.filter(|&t| t > 0) {
                Some(total) => {
                    let ratio = (*downloaded_bytes as f32 / total as f32).clamp(0.0, 1.0);
                    let total_usize = usize::try_from(total).unwrap_or(usize::MAX);
                    (
                        format!(
                            "{} / {} ({:.0}%)",
                            format_bytes(dl_usize),
                            format_bytes(total_usize),
                            ratio * 100.0
                        ),
                        Some(ratio),
                    )
                }
                None => (format_bytes(dl_usize), None),
            };

            let mut dl_box = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .px(px(10.0))
                .py(px(7.5))
                .rounded(px(8.0))
                .bg(theme.info_soft)
                .border_1()
                .border_color(theme.info.opacity(0.35))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(8.0))
                        .w_full()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(7.0))
                                .flex_1()
                                .min_w_0()
                                .child(icon(IconName::Download, 13.5, theme.info))
                                .child(
                                    div()
                                        .font(ui_font_medium())
                                        .text_size(px(11.0))
                                        .text_color(theme.info)
                                        .flex_1()
                                        .min_w_0()
                                        .truncate()
                                        .child(stage_label),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(progress_meta),
                        ),
                );

            if let Some(ratio) = ratio_opt {
                dl_box = dl_box.child(
                    div()
                        .w_full()
                        .h(px(4.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.track_bg)
                        .overflow_hidden()
                        .child(
                            div()
                                .h_full()
                                .w(relative(ratio))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.info),
                        ),
                );
            }
            banners = banners.child(dl_box);
        }

        let err_msg = status
            .error_text
            .as_deref()
            .or(match &status.download_state {
                AiModelDownloadState::Error(msg) => Some(msg.as_str()),
                _ => None,
            })
            .map(sanitize_ui_copy)
            .filter(|s| !s.is_empty());

        if let Some(err) = err_msg {
            has_any = true;
            banners = banners.child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(7.0))
                    .w_full()
                    .px(px(10.0))
                    .py(px(7.5))
                    .rounded(px(8.0))
                    .bg(theme.danger_soft)
                    .border_1()
                    .border_color(theme.danger.opacity(0.36))
                    .child(icon(IconName::AlertTriangle, 13.5, theme.danger))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.danger)
                            .flex_1()
                            .min_w_0()
                            .child(err),
                    ),
            );
        }

        has_any.then_some(banners)
    }

    fn render_neural_ensemble_section(
        &self,
        ensemble: Option<&NeuralEnsembleReport>,
        status: &EnsembleModalStatus,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let Some(ens) = ensemble else {
            return self.render_neural_ensemble_empty_cta(status, lang, theme, cx);
        };

        let (rec_bg, rec_fg, rec_icon) = ensemble_recommendation_palette(ens.recommendation, theme);
        let scan_mode_pill = if ens.face_detector_used {
            pill_badge(
                tr(lang, "YuNet 人脸定位", "YuNet Face Locate"),
                theme.teal_soft,
                theme.teal,
            )
        } else {
            pill_badge(
                tr(lang, "局部网格扫描", "Local Grid Scan"),
                theme.info_soft,
                theme.info,
            )
        }
        .text_size(px(10.0))
        .px(px(7.5))
        .py(px(2.0));

        let latency_pill = pill_badge(
            match lang {
                Lang::Zh => format!("{} 模型 · {} ms", ens.model_entries.len(), ens.total_inference_ms),
                Lang::En => format!("{} models · {} ms", ens.model_entries.len(), ens.total_inference_ms),
            },
            theme.slate_badge_bg,
            theme.slate_badge_fg,
        )
        .font(mono_font())
        .text_size(px(10.0))
        .px(px(7.5))
        .py(px(2.0));

        let header_right = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .flex_shrink_0()
            .child(scan_mode_pill)
            .child(latency_pill)
            .child(evidence_tier_badge(
                EvidenceTier::ProbabilityInference,
                lang,
                theme,
            ));

        let mut card = section_card(theme).child(section_heading(
            IconName::Sparkles,
            rec_fg,
            tr(
                lang,
                "多模型神经联合交叉取证与人脸特写对照",
                "Multi-Model Neural Ensemble & Face Comparison",
            ),
            Some(header_right),
            theme,
        ));

        if let Some(live_banners) = Self::render_ensemble_live_status_banners(status, lang, theme) {
            card = card.child(live_banners);
        }

        // 1. Recommended Consensus Answer Header Card
        let spread_badge = pill_badge(
            match lang {
                Lang::Zh => format!("全图分差 {:.0} 点", ens.max_model_spread * 100.0),
                Lang::En => format!("Spread {:.0} pts", ens.max_model_spread * 100.0),
            },
            rec_bg,
            rec_fg,
        )
        .font(mono_font())
        .font_weight(FontWeight::SEMIBOLD)
        .text_size(px(11.0))
        .px(px(9.0))
        .py(px(3.0));

        let rec_tag_badge = div()
            .flex()
            .items_center()
            .gap(px(4.5))
            .px(px(8.5))
            .py(px(2.5))
            .rounded(px(RADIUS_PILL))
            .bg(rec_bg)
            .border_1()
            .border_color(rec_fg.opacity(0.32))
            .text_color(rec_fg)
            .font(ui_font_semibold())
            .text_size(px(10.5))
            .line_height(px(14.5))
            .whitespace_nowrap()
            .flex_shrink_0()
            .child(icon(rec_icon, 12.0, rec_fg))
            .child(ensemble_recommendation_short_tag(ens.recommendation, lang));

        let kpi_pill = |label: &str, value: String, value_color: Hsla, sub_note: String| {
            div()
                .flex()
                .flex_col()
                .gap(px(3.0))
                .flex_1()
                .min_w_0()
                .px(px(10.0))
                .py(px(8.0))
                .rounded(px(8.0))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border)
                .child(
                    div()
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .child(label.to_string()),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .child(
                            div()
                                .font(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(14.0))
                                .line_height(px(18.0))
                                .text_color(value_color)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(value),
                        )
                        .when(!sub_note.is_empty(), |el| {
                            el.child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(9.5))
                                    .line_height(px(13.0))
                                    .text_color(theme.text_muted)
                                    .min_w_0()
                                    .truncate()
                                    .child(sub_note),
                            )
                        }),
                )
        };

        let (_, global_fg) = prob_risk_palette(ens.global_consensus_prob, theme);
        let global_sub = match lang {
            Lang::Zh => format!("背景 {}", format_prob_pct(ens.background_consensus_prob)),
            Lang::En => format!("Bg {}", format_prob_pct(ens.background_consensus_prob)),
        };

        let face_peak = compute_face_peak_prob(ens);
        let (face_val, face_fg, face_sub) = match face_peak {
            Some(fp) => {
                let (_, fg) = prob_risk_palette(fp, theme);
                let sub = if !ens.detected_faces.is_empty() {
                    match lang {
                        Lang::Zh => format!("{} 处人脸", ens.detected_faces.len()),
                        Lang::En => format!("{} face(s)", ens.detected_faces.len()),
                    }
                } else if let Some(fc) = ens.face_consensus_prob {
                    match lang {
                        Lang::Zh => format!("共识 {}", format_prob_pct(fc)),
                        Lang::En => format!("Mean {}", format_prob_pct(fc)),
                    }
                } else {
                    String::new()
                };
                (format_prob_pct(fp), fg, sub)
            }
            None => (
                tr(lang, "未检出", "None").to_string(),
                theme.text_muted,
                tr(lang, "已用局部网格", "Grid scan").to_string(),
            ),
        };

        let (_, local_fg) = prob_risk_palette(ens.local_peak_prob, theme);
        let local_sub = if !ens.local_tiles.is_empty() {
            match lang {
                Lang::Zh => format!("{} 局部块", ens.local_tiles.len()),
                Lang::En => format!("{} tiles", ens.local_tiles.len()),
            }
        } else {
            String::new()
        };

        let (_, delta_fg) = delta_risk_palette(ens.local_vs_bg_delta, theme);
        let delta_sub = if ens.max_model_spread >= 0.25 && ens.model_entries.len() >= 2 {
            match lang {
                Lang::Zh => format!("模型跨度 {}", format_prob_pct(ens.max_model_spread)),
                Lang::En => format!("Spread {}", format_prob_pct(ens.max_model_spread)),
            }
        } else {
            tr(lang, "局部-背景反差", "Peak vs Bg").to_string()
        };

        let kpi_row = div()
            .flex()
            .items_start()
            .gap(px(8.0))
            .w_full()
            .child(kpi_pill(
                tr(lang, "整图共识", "Global Consensus"),
                format_prob_pct(ens.global_consensus_prob),
                global_fg,
                global_sub,
            ))
            .child(kpi_pill(
                tr(lang, "人脸特写峰值", "Face Crop Peak"),
                face_val,
                face_fg,
                face_sub,
            ))
            .child(kpi_pill(
                tr(lang, "局部块最高分", "Local Tile Peak"),
                format_prob_pct(ens.local_peak_prob),
                local_fg,
                local_sub,
            ))
            .child(kpi_pill(
                tr(lang, "局部-背景落差", "Local-Bg Delta"),
                format_signed_delta_pct(ens.local_vs_bg_delta),
                delta_fg,
                delta_sub,
            ));

        let disagreement_note = match lang {
            Lang::Zh => ens.disagreement_note_zh.as_deref(),
            Lang::En => ens.disagreement_note_en.as_deref(),
        }
        .map(sanitize_ui_copy)
        .filter(|s| !s.is_empty());

        let is_running = status.running;
        let is_downloading = status.download_state.is_downloading();
        let show_bundle_upgrade =
            !crate::onnx_ai::is_recommended_ensemble_ready() && !is_downloading;

        let mut actions_row = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap(px(8.0))
            .w_full()
            .child(
                compact_button_with_icon(
                    "auth-modal-show-neural-local",
                    IconName::Eye,
                    tr(
                        lang,
                        "在主画布显示神经人脸/局部热图",
                        "Show Neural Face/Local Heatmap",
                    ),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .h(px(29.0))
                .px(px(11.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.activate_overlay_and_close(ForensicCanvasOverlay::NeuralLocal, cx);
                })),
            )
            .child(
                compact_button_with_icon(
                    "auth-modal-rerun-ensemble",
                    IconName::RefreshCw,
                    if is_running {
                        tr(lang, "正在多模型复核…", "Running Ensemble…")
                    } else {
                        tr(lang, "重新运行多模型联合复核", "Re-run Multi-Model Ensemble")
                    },
                    ButtonVariant::SoftAccent,
                    is_running,
                    theme,
                )
                .h(px(29.0))
                .px(px(11.0))
                .when(!is_running, |btn| {
                    btn.on_click(cx.listener(|this, _, _, cx| {
                        this.request_app_action(PendingAppAction::RunMultiModelEnsemble, cx);
                    }))
                }),
            );

        if show_bundle_upgrade {
            actions_row = actions_row.child(
                compact_button_with_icon(
                    "auth-modal-upgrade-ensemble-bundle",
                    IconName::Download,
                    tr(
                        lang,
                        "下载推荐组合 (Frontier + CommunityForensics + Deepfake v2 + YuNet)",
                        "Download Bundle (Frontier + CommunityForensics + Deepfake v2 + YuNet)",
                    ),
                    ButtonVariant::Secondary,
                    false,
                    theme,
                )
                .h(px(29.0))
                .px(px(10.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.request_app_action(
                        PendingAppAction::DownloadRecommendedEnsembleBundle,
                        cx,
                    );
                })),
            );
        }

        let mut consensus_card = div()
            .flex()
            .flex_col()
            .gap(px(9.0))
            .w_full()
            .p(px(12.0))
            .rounded(px(10.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(rec_fg.opacity(0.36))
            .border_l_2()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .flex_1()
                            .min_w_0()
                            .child(rec_tag_badge)
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.5))
                                    .line_height(px(18.0))
                                    .text_color(theme.text_primary)
                                    .flex_1()
                                    .min_w_0()
                                    .child(sanitize_ui_copy(tr(
                                        lang,
                                        &ens.title_zh,
                                        &ens.title_en,
                                    ))),
                            ),
                    )
                    .child(spread_badge),
            )
            .child(kpi_row)
            .child(
                div()
                    .text_size(px(11.5))
                    .line_height(px(17.0))
                    .text_color(theme.text_primary)
                    .w_full()
                    .child(sanitize_ui_copy(tr(lang, &ens.reason_zh, &ens.reason_en))),
            );

        if let Some(note) = disagreement_note {
            consensus_card = consensus_card.child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(7.0))
                    .w_full()
                    .px(px(10.0))
                    .py(px(7.5))
                    .rounded(px(8.0))
                    .bg(theme.warning_soft.opacity(if theme.is_dark { 0.55 } else { 0.85 }))
                    .border_1()
                    .border_color(theme.warning.opacity(0.38))
                    .child(
                        div()
                            .pt(px(1.5))
                            .child(icon(IconName::AlertTriangle, 13.5, theme.warning)),
                    )
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .flex_1()
                            .min_w_0()
                            .child(note),
                    ),
            );
        }

        consensus_card = consensus_card.child(actions_row);
        card = card.child(consensus_card);

        // 2. Wide Structured Multi-Model Data Table
        card = card.child(Self::render_ensemble_models_table(
            &ens.model_entries,
            lang,
            theme,
        ));

        // 3. Detected Faces Strip (when non-empty)
        if !ens.detected_faces.is_empty() {
            card = card.child(Self::render_detected_faces_strip(
                &ens.detected_faces,
                lang,
                theme,
            ));
        }

        card
    }

    fn render_ensemble_models_table(
        entries: &[PerModelEnsembleEntry],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let header_cell = |label: &str, width_px: Option<f32>| {
            let base = div()
                .font(ui_font_semibold())
                .text_size(px(10.5))
                .line_height(px(14.5))
                .text_color(theme.text_secondary)
                .whitespace_nowrap();
            match width_px {
                Some(w) => base.w(px(w)).flex_shrink_0().child(label.to_string()),
                None => base.flex_1().min_w_0().child(label.to_string()),
            }
        };

        let mut table = div()
            .flex()
            .flex_col()
            .w_full()
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .overflow_hidden()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .px(px(10.0))
                    .py(px(7.0))
                    .bg(theme.slate_badge_bg)
                    .border_b_1()
                    .border_color(theme.border)
                    .child(header_cell(
                        tr(lang, "模型与专长", "Model & Specialty"),
                        Some(204.0),
                    ))
                    .child(header_cell(tr(lang, "整图分", "Global"), Some(54.0)))
                    .child(header_cell(tr(lang, "人脸特写", "Face"), Some(58.0)))
                    .child(header_cell(tr(lang, "局部峰值", "Local"), Some(58.0)))
                    .child(header_cell(tr(lang, "背景中位", "Bg Med"), Some(58.0)))
                    .child(header_cell(tr(lang, "局部落差", "Delta"), Some(64.0)))
                    .child(header_cell(
                        tr(lang, "单项裁决与三分类", "Verdict & 3-Class"),
                        None,
                    )),
            );

        if entries.is_empty() {
            return table.child(
                div()
                    .px(px(10.0))
                    .py(px(12.0))
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "当前联合报告不包含单模型推理明细。",
                        "No per-model inference entries recorded in this ensemble report.",
                    )),
            );
        }

        for (idx, entry) in entries.iter().enumerate() {
            let row_bg = if idx % 2 == 1 {
                theme.subcard_bg.opacity(0.65)
            } else {
                theme.card_bg
            };

            let (sp_bg, sp_fg) = specialty_pill_palette(entry.specialty, theme);
            let mut model_meta = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(5.0))
                .w_full()
                .child(
                    pill_badge(
                        tr(lang, &entry.specialty_zh, &entry.specialty_en).to_string(),
                        sp_bg,
                        sp_fg,
                    )
                    .text_size(px(9.5))
                    .px(px(6.0))
                    .py(px(1.0)),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(9.5))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(format!("{} ms", entry.inference_ms)),
                );
            if entry.tta_views > 1 {
                model_meta = model_meta.child(
                    div()
                        .font(mono_font())
                        .text_size(px(9.5))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(format!("{}v", entry.tta_views)),
                );
            }

            let model_col = div()
                .w(px(204.0))
                .flex_shrink_0()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.0))
                        .line_height(px(15.0))
                        .text_color(theme.text_primary)
                        .child(entry.model_name.clone()),
                )
                .child(model_meta);

            let global_color = if entry.global_ai_prob >= 0.40 {
                prob_risk_palette(entry.global_ai_prob, theme).1
            } else {
                theme.text_primary
            };
            let global_cell = div()
                .w(px(54.0))
                .flex_shrink_0()
                .font(mono_font())
                .font_weight(if entry.global_ai_prob >= 0.65 {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_size(px(11.5))
                .line_height(px(16.0))
                .text_color(global_color)
                .whitespace_nowrap()
                .child(format_prob_pct(entry.global_ai_prob));

            let face_cell = match entry.face_max_prob {
                Some(fp) => {
                    let (f_bg, f_fg) = prob_risk_palette(fp, theme);
                    div().w(px(58.0)).flex_shrink_0().flex().child(
                        pill_badge(format_prob_pct(fp), f_bg, f_fg)
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(10.5))
                            .px(px(6.5))
                            .py(px(1.5)),
                    )
                }
                None => div()
                    .w(px(58.0))
                    .flex_shrink_0()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .line_height(px(16.0))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .child("-"),
            };

            let local_color = if entry.local_max_prob >= 0.40 {
                prob_risk_palette(entry.local_max_prob, theme).1
            } else {
                theme.text_primary
            };
            let local_cell = div()
                .w(px(58.0))
                .flex_shrink_0()
                .font(mono_font())
                .font_weight(if entry.local_max_prob >= 0.65 {
                    FontWeight::SEMIBOLD
                } else {
                    FontWeight::MEDIUM
                })
                .text_size(px(11.5))
                .line_height(px(16.0))
                .text_color(local_color)
                .whitespace_nowrap()
                .child(format_prob_pct(entry.local_max_prob));

            let bg_color = if entry.background_median_prob >= 0.65 {
                theme.danger
            } else if entry.background_median_prob >= 0.40 {
                theme.warning
            } else {
                theme.text_secondary
            };
            let bg_cell = div()
                .w(px(58.0))
                .flex_shrink_0()
                .font(mono_font())
                .text_size(px(11.0))
                .line_height(px(16.0))
                .text_color(bg_color)
                .whitespace_nowrap()
                .child(format_prob_pct(entry.background_median_prob));

            let delta_cell = if entry.local_vs_bg_delta >= 0.25 {
                let (d_bg, d_fg) = delta_risk_palette(entry.local_vs_bg_delta, theme);
                div().w(px(64.0)).flex_shrink_0().flex().child(
                    pill_badge(format_signed_delta_pct(entry.local_vs_bg_delta), d_bg, d_fg)
                        .font(mono_font())
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(10.5))
                        .px(px(6.5))
                        .py(px(1.5)),
                )
            } else {
                div()
                    .w(px(64.0))
                    .flex_shrink_0()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .line_height(px(16.0))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .child(format_signed_delta_pct(entry.local_vs_bg_delta))
            };

            let mut verdict_col = div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .text_size(px(11.0))
                        .line_height(px(15.5))
                        .text_color(theme.text_primary)
                        .child(sanitize_ui_copy(tr(
                            lang,
                            &entry.verdict_zh,
                            &entry.verdict_en,
                        ))),
                );

            if let Some(tcf) = entry.three_class_face {
                verdict_col = verdict_col.child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(5.0))
                        .w_full()
                        .px(px(7.0))
                        .py(px(2.5))
                        .rounded(px(6.0))
                        .bg(theme.indigo_soft.opacity(if theme.is_dark { 0.55 } else { 0.85 }))
                        .border_1()
                        .border_color(theme.indigo.opacity(0.28))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(9.5))
                                .text_color(theme.indigo)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(tr(lang, "人脸三分类", "Face 3-Class")),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_primary)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format_three_class_inline(tcf, lang)),
                        ),
                );
            }

            if let Some(tcg) = entry.three_class {
                verdict_col = verdict_col.child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(5.0))
                        .w_full()
                        .px(px(7.0))
                        .py(px(2.5))
                        .rounded(px(6.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(theme.border)
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(9.5))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(tr(lang, "整图三分类", "Global 3-Class")),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format_three_class_inline(tcg, lang)),
                        ),
                );
            }

            let mut row = div()
                .flex()
                .items_start()
                .gap(px(8.0))
                .w_full()
                .px(px(10.0))
                .py(px(8.0))
                .bg(row_bg);

            if idx + 1 < entries.len() {
                row = row.border_b_1().border_color(theme.border_subtle);
            }

            row = row
                .child(model_col)
                .child(global_cell)
                .child(face_cell)
                .child(local_cell)
                .child(bg_cell)
                .child(delta_cell)
                .child(verdict_col);

            table = table.child(row);
        }

        table
    }

    fn render_detected_faces_strip(
        faces: &[DetectedFaceRegion],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let legend = div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(status_dot(theme.teal))
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(9.5))
                            .text_color(theme.text_muted)
                            .child("<40%"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(status_dot(theme.warning))
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(9.5))
                            .text_color(theme.text_muted)
                            .child("40-65%"),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(status_dot(theme.danger))
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(9.5))
                            .text_color(theme.text_muted)
                            .child(">=65%"),
                    ),
            );

        let mut chips = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap(px(7.0))
            .w_full();

        for (idx, face) in faces.iter().enumerate() {
            let (f_bg, f_fg) = prob_risk_palette(face.best_fake_prob, theme);
            let label = format_face_chip_label(idx + 1, face, lang);
            chips = chips.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .px(px(9.0))
                    .py(px(4.5))
                    .rounded(px(8.0))
                    .bg(f_bg)
                    .border_1()
                    .border_color(f_fg.opacity(0.36))
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(status_dot(f_fg))
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::MEDIUM)
                            .text_size(px(10.5))
                            .line_height(px(14.5))
                            .text_color(f_fg)
                            .whitespace_nowrap()
                            .child(label),
                    ),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .p(px(10.0))
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .flex_1()
                            .min_w_0()
                            .child(icon(IconName::Scan, 13.0, theme.teal))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_primary)
                                    .min_w_0()
                                    .truncate()
                                    .child(tr(
                                        lang,
                                        "检出人脸特写区域对照",
                                        "Detected Face Regions Breakdown",
                                    )),
                            )
                            .child(
                                pill_badge(
                                    match lang {
                                        Lang::Zh => format!("{} 处", faces.len()),
                                        Lang::En => format!("{}", faces.len()),
                                    },
                                    theme.slate_badge_bg,
                                    theme.slate_badge_fg,
                                )
                                .font(mono_font())
                                .text_size(px(9.5))
                                .px(px(6.0))
                                .py(px(1.0)),
                            ),
                    )
                    .child(legend),
            )
            .child(chips)
    }

    fn render_neural_ensemble_empty_cta(
        &self,
        status: &EnsembleModalStatus,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_running = status.running;
        let is_downloading = status.download_state.is_downloading();

        let header_right = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .flex_shrink_0()
            .child(
                pill_badge(
                    tr(lang, "尚未联合复核", "Not Run Yet"),
                    theme.slate_badge_bg,
                    theme.slate_badge_fg,
                )
                .text_size(px(10.0))
                .px(px(7.5))
                .py(px(2.0)),
            )
            .child(evidence_tier_badge(
                EvidenceTier::ProbabilityInference,
                lang,
                theme,
            ));

        let mut card = section_card(theme).child(section_heading(
            IconName::Sparkles,
            theme.indigo,
            tr(
                lang,
                "多模型神经联合交叉取证与人脸特写对照",
                "Multi-Model Neural Ensemble & Face Comparison",
            ),
            Some(header_right),
            theme,
        ));

        if let Some(live_banners) = Self::render_ensemble_live_status_banners(status, lang, theme) {
            card = card.child(live_banners);
        }

        let cta = div()
            .flex()
            .flex_col()
            .gap(px(9.0))
            .w_full()
            .p(px(12.0))
            .rounded(px(10.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.accent_border)
            .child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(10.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(32.0))
                            .rounded(px(8.0))
                            .bg(theme.indigo_soft)
                            .flex_shrink_0()
                            .child(icon(IconName::Scan, 16.0, theme.indigo)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.0))
                                    .line_height(px(17.0))
                                    .text_color(theme.text_primary)
                                    .child(tr(
                                        lang,
                                        "启动人脸感知多模型联合交叉取证",
                                        "Run Face-Aware Multi-Model Cross-Verification",
                                    )),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .line_height(px(16.0))
                                    .text_color(theme.text_secondary)
                                    .child(tr(
                                        lang,
                                        "全图判断需要至少两个全图模型支持。人脸模型只参与局部复核，多个模型需在同一位置给出高分。截图、相机信息或模型分歧可能让来源无法判断。",
                                        "Whole-image findings require at least two image classifiers. Face models only contribute to local checks, where models must agree on a region. Screenshots, camera metadata or model disagreement may leave the origin unclear.",
                                    )),
                            ),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .flex_wrap()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        compact_button_with_icon(
                            "auth-modal-run-ensemble",
                            IconName::Zap,
                            if is_running {
                                tr(lang, "正在联合复核…", "Running Ensemble…")
                            } else {
                                tr(lang, "一键多模型联合复核", "Run Multi-Model Ensemble")
                            },
                            ButtonVariant::Primary,
                            is_running,
                            theme,
                        )
                        .h(px(30.0))
                        .px(px(12.0))
                        .when(!is_running, |btn| {
                            btn.on_click(cx.listener(|this, _, _, cx| {
                                this.request_app_action(
                                    PendingAppAction::RunMultiModelEnsemble,
                                    cx,
                                );
                            }))
                        }),
                    )
                    .child(
                        compact_button_with_icon(
                            "auth-modal-download-ensemble-bundle",
                            IconName::Download,
                            if is_downloading {
                                tr(lang, "正在下载推荐组合…", "Downloading Bundle…")
                            } else {
                                tr(
                                    lang,
                                    "下载推荐组合 (Frontier + CommunityForensics + Deepfake v2 + YuNet)",
                                    "Download Bundle (Frontier + CommunityForensics + Deepfake v2 + YuNet)",
                                )
                            },
                            ButtonVariant::SoftAccent,
                            is_downloading,
                            theme,
                        )
                        .h(px(30.0))
                        .px(px(12.0))
                        .when(!is_downloading, |btn| {
                            btn.on_click(cx.listener(|this, _, _, cx| {
                                this.request_app_action(
                                    PendingAppAction::DownloadRecommendedEnsembleBundle,
                                    cx,
                                );
                            }))
                        }),
                    ),
            );

        card.child(cta)
    }

    fn render_contradictions_section(
        contradictions: &[ContradictionFinding],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let header_badge = if contradictions.is_empty() {
            pill_badge(
                tr(lang, "无逻辑矛盾", "Consistent"),
                theme.success_soft,
                theme.success,
            )
        } else {
            pill_badge(
                match lang {
                    Lang::Zh => format!("{} 项矛盾发现", contradictions.len()),
                    Lang::En => format!("{} contradictions", contradictions.len()),
                },
                theme.danger_soft,
                theme.danger,
            )
        }
        .text_size(px(10.5));

        let mut card = section_card(theme).child(section_heading(
            if contradictions.is_empty() {
                IconName::CheckCircle
            } else {
                IconName::AlertTriangle
            },
            if contradictions.is_empty() {
                theme.success
            } else {
                theme.danger
            },
            tr(
                lang,
                "跨源交叉印证与矛盾审计",
                "Cross-Check Contradictions Audit",
            ),
            Some(header_badge),
            theme,
        ));

        if contradictions.is_empty() {
            return card.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .w_full()
                    .p(px(12.0))
                    .rounded(px(10.0))
                    .bg(theme.success_soft)
                    .border_1()
                    .border_color(theme.success.opacity(0.32))
                    .child(icon(IconName::CheckCircle, 18.0, theme.success))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(2.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(12.0))
                                    .text_color(theme.success)
                                    .child(tr(
                                        lang,
                                        "跨源证据一致 · 未发现显著逻辑矛盾",
                                        "Cross-Source Provenance Consistent",
                                    )),
                            )
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .line_height(px(16.0))
                                    .text_color(theme.text_secondary)
                                    .child(tr(
                                        lang,
                                        "文件魔数、容器结构、元数据声明与像素取证信号之间未检出相互冲突的异常证据。",
                                        "No conflicting forensic signals were detected across file magic, container structure, metadata assertions, and pixel forensics.",
                                    )),
                            ),
                    ),
            );
        }

        for finding in contradictions {
            let (sev_bg, sev_fg) = severity_palette(finding.severity, theme);

            let mut src_row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(5.0))
                .w_full()
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .child(tr(lang, "涉及证据源：", "Sources:")),
                );
            for src in &finding.involved_sources {
                src_row = src_row.child(
                    pill_badge(src.clone(), theme.slate_badge_bg, theme.slate_badge_fg)
                        .font(mono_font())
                        .text_size(px(10.0))
                        .px(px(6.5))
                        .py(px(1.5)),
                );
            }

            let finding_card = div()
                .flex()
                .flex_col()
                .gap(px(7.0))
                .w_full()
                .p(px(12.0))
                .rounded(px(10.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(sev_fg.opacity(0.32))
                .border_l_2()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(7.0))
                        .w_full()
                        .child(
                            pill_badge(
                                tr(
                                    lang,
                                    finding.severity.label_zh(),
                                    finding.severity.label_en(),
                                ),
                                sev_bg,
                                sev_fg,
                            )
                            .text_size(px(10.5)),
                        )
                        .child(evidence_tier_badge(finding.tier, lang, theme))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(12.5))
                                .text_color(theme.text_primary)
                                .flex_1()
                                .min_w_0()
                                .child(tr(lang, &finding.title_zh, &finding.title_en).to_string()),
                        ),
                )
                .when(!finding.involved_sources.is_empty(), |el| el.child(src_row))
                .child(
                    div()
                        .text_size(px(11.5))
                        .line_height(px(17.0))
                        .text_color(theme.text_primary)
                        .child(tr(lang, &finding.detail_zh, &finding.detail_en).to_string()),
                )
                .child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(6.0))
                        .w_full()
                        .px(px(10.0))
                        .py(px(7.0))
                        .rounded(px(8.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .child(icon(IconName::Info, 13.0, sev_fg))
                        .child(
                            div()
                                .text_size(px(11.0))
                                .line_height(px(16.0))
                                .text_color(theme.text_secondary)
                                .flex_1()
                                .min_w_0()
                                .child(format!(
                                    "{}{}",
                                    tr(lang, "通俗解读：", "Plain-language guide: "),
                                    tr(lang, &finding.explain_zh, &finding.explain_en)
                                )),
                        ),
                );

            card = card.child(finding_card);
        }

        card
    }

    fn render_exif_thumbnail_comparison(
        &self,
        thumb: &ExifThumbnailReport,
        main_w: u32,
        main_h: u32,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let (main_img, thumb_img, diff_img) = match self.exif_preview_cache.as_ref() {
            Some(c) => (
                Some(c.main_img.clone()),
                Some(c.thumb_img.clone()),
                Some(c.diff_img.clone()),
            ),
            None => (None, None, None),
        };

        let mut card = section_card(theme).child(section_heading(
            IconName::Image,
            if thumb.mismatch_detected {
                theme.danger
            } else {
                theme.teal
            },
            tr(
                lang,
                "EXIF IFD1 内嵌缩略图与主图对照",
                "EXIF IFD1 Embedded Thumbnail vs Main Image",
            ),
            Some(evidence_tier_badge(EvidenceTier::HardEvidence, lang, theme)),
            theme,
        ));

        // Mismatch ironclad alert or consistent banner
        if thumb.mismatch_detected {
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .px(px(11.0))
                    .py(px(8.5))
                    .rounded(px(9.0))
                    .bg(theme.danger_soft)
                    .border_1()
                    .border_color(theme.danger.opacity(0.4))
                    .child(icon(IconName::AlertTriangle, 16.0, theme.danger))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.5))
                            .line_height(px(16.5))
                            .text_color(theme.danger)
                            .flex_1()
                            .min_w_0()
                            .child(tr(
                                lang,
                                "篡改铁证告警：主图画面与 EXIF 内嵌缩略图存在显著结构差异，原图在保存后极可能遭到二次修图或局部替换。",
                                "Tampering Alert: Main image diverges markedly from the embedded EXIF IFD1 thumbnail, strongly indicating post-capture modification.",
                            )),
                    ),
            );
        } else {
            card = card.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .px(px(11.0))
                    .py(px(7.5))
                    .rounded(px(9.0))
                    .bg(theme.success_soft)
                    .border_1()
                    .border_color(theme.success.opacity(0.32))
                    .child(icon(IconName::CheckCircle, 15.0, theme.success))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.5))
                            .text_color(theme.success)
                            .flex_1()
                            .min_w_0()
                            .child(tr(lang, &thumb.summary_zh, &thumb.summary_en).to_string()),
                    ),
            );
        }

        // Three side-by-side GPU preview tiles
        let tile = |img_id: &'static str,
                    img_opt: Option<Arc<RenderImage>>,
                    title: &str,
                    meta: String,
                    accent_border: Option<Hsla>| {
            div()
                .flex()
                .flex_col()
                .items_center()
                .gap(px(6.0))
                .flex_1()
                .min_w_0()
                .p(px(9.0))
                .rounded(px(10.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(accent_border.unwrap_or(theme.border))
                .child(render_checker_thumbnail(
                    img_id,
                    img_opt,
                    EXIF_PREVIEW_TILE_W,
                    EXIF_PREVIEW_TILE_H,
                    theme,
                ))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .min_w_0()
                                .truncate()
                                .child(title.to_string()),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(meta),
                        ),
                )
        };

        let preview_row = div()
            .flex()
            .items_start()
            .gap(px(10.0))
            .w_full()
            .child(tile(
                "auth-exif-main-preview",
                main_img,
                tr(lang, "主图画面", "Main Image"),
                format!("{main_w}×{main_h}"),
                None,
            ))
            .child(tile(
                "auth-exif-thumb-preview",
                thumb_img,
                tr(lang, "EXIF IFD1 内嵌缩略图", "EXIF IFD1 Thumbnail"),
                format!("{}×{}", thumb.thumb_width, thumb.thumb_height),
                None,
            ))
            .child(tile(
                "auth-exif-diff-preview",
                diff_img,
                tr(lang, "结构差异高亮图", "Structural Diff Map"),
                format!("{}°", thumb.best_rotation_deg),
                if thumb.mismatch_detected {
                    Some(theme.danger.opacity(0.5))
                } else {
                    None
                },
            ));

        // Metrics strip
        let ssim_color = if thumb.ssim < 0.72 {
            theme.danger
        } else if thumb.ssim < 0.88 {
            theme.warning
        } else {
            theme.success
        };
        let phash_color = if thumb.phash_distance > 14 {
            theme.danger
        } else if thumb.phash_distance > 6 {
            theme.warning
        } else {
            theme.success
        };
        let psnr_text = match thumb.psnr_db.filter(|v| v.is_finite()) {
            Some(db) => format!("{db:.2} dB"),
            None => tr(lang, "∞ dB (无损)", "∞ dB (Lossless)").to_string(),
        };

        let metric_chip = |label: &str, value: String, color: Hsla| {
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .px(px(10.0))
                .py(px(5.0))
                .rounded(px(8.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(theme.border)
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .child(label.to_string()),
                )
                .child(
                    div()
                        .font(mono_font())
                        .font_weight(FontWeight::SEMIBOLD)
                        .text_size(px(11.5))
                        .text_color(color)
                        .child(value),
                )
        };

        let metrics_strip = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap(px(8.0))
            .w_full()
            .child(metric_chip("SSIM", format!("{:.4}", thumb.ssim), ssim_color))
            .child(metric_chip(
                tr(lang, "pHash 汉明距离", "pHash Hamming"),
                format!("{}/64", thumb.phash_distance),
                phash_color,
            ))
            .child(metric_chip(
                tr(lang, "最佳旋转对齐", "Best Rotation"),
                format!("{}°", thumb.best_rotation_deg),
                theme.text_primary,
            ))
            .child(metric_chip("PSNR", psnr_text, theme.text_primary));

        card.child(preview_row).child(metrics_strip)
    }

    fn render_local_tamper_row(
        &self,
        ela: &ElaReport,
        block_grid: &BlockGridReport,
        copy_move: &CopyMoveReport,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        // Card 1: ELA
        let (ela_bg, ela_fg) = score_palette(ela.anomaly_score, theme);
        let ela_card = div()
            .flex()
            .flex_col()
            .justify_between()
            .gap(px(8.0))
            .flex_1()
            .min_w_0()
            .p(px(12.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .w_full()
                    .child(section_heading(
                        IconName::Scan,
                        ela_fg,
                        tr(lang, "ELA 误差级别", "ELA Error Level"),
                        Some(
                            pill_badge(format!("{:.0}", ela.anomaly_score), ela_bg, ela_fg)
                                .font(mono_font())
                                .text_size(px(10.5)),
                        ),
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "重压缩参数", "Re-Encode Params"),
                        format!("Q{} · {:.0}x", ela.quality, ela.scale),
                        theme.text_primary,
                        true,
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "均值 / P95 / 最大", "Mean / P95 / Max"),
                        format!(
                            "{:.2} / {:.2} / {:.1}",
                            ela.mean_error, ela.p95_error, ela.max_error
                        ),
                        theme.text_primary,
                        true,
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "异常评分 / 热点数", "Anomaly / Hotspots"),
                        format!("{:.1} · {}", ela.anomaly_score, ela.hotspot_rects.len()),
                        ela_fg,
                        true,
                        theme,
                    ))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, &ela.summary_zh, &ela.summary_en).to_string()),
                    ),
            )
            .child(
                compact_button_with_icon(
                    "auth-open-canvas-ela",
                    IconName::Eye,
                    tr(lang, "在主画布查看 ELA", "View ELA on Canvas"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.activate_overlay_and_close(ForensicCanvasOverlay::Ela, cx);
                })),
            );

        // Card 2: JPEG 8x8 Block Grid & Ghost
        let (bg_bg, bg_fg) = score_palette(block_grid.anomaly_score, theme);
        let cropped_label = if block_grid.is_cropped_grid {
            tr(lang, "偏移（疑似裁剪）", "Offset (Cropped)")
        } else {
            tr(lang, "对齐原点", "Aligned")
        };
        let cropped_color = if block_grid.is_cropped_grid {
            theme.warning
        } else {
            theme.success
        };

        let block_card = div()
            .flex()
            .flex_col()
            .justify_between()
            .gap(px(8.0))
            .flex_1()
            .min_w_0()
            .p(px(12.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .w_full()
                    .child(section_heading(
                        IconName::Layers,
                        bg_fg,
                        tr(lang, "JPEG 8×8 块网格与双压", "JPEG 8x8 Grid & Ghost"),
                        Some(
                            pill_badge(format!("{:.0}", block_grid.anomaly_score), bg_bg, bg_fg)
                                .font(mono_font())
                                .text_size(px(10.5)),
                        ),
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "块效应强度", "Blockiness Score"),
                        format!("{:.1} / 100", block_grid.blockiness_score),
                        theme.text_primary,
                        true,
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "主导偏移 (dx, dy)", "Dominant Offset"),
                        format!(
                            "({}, {})",
                            block_grid.dominant_offset.0, block_grid.dominant_offset.1
                        ),
                        theme.text_primary,
                        true,
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "网格裁剪状态", "Cropped Grid"),
                        cropped_label,
                        cropped_color,
                        false,
                        theme,
                    ))
                    .child(kv_row_compact(
                        tr(lang, "Ghost 离散度", "Ghost Variance"),
                        format!("{:.1}", block_grid.ghost_variance_score),
                        theme.text_primary,
                        true,
                        theme,
                    ))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(15.5))
                            .text_color(theme.text_secondary)
                            .child(
                                tr(lang, &block_grid.summary_zh, &block_grid.summary_en)
                                    .to_string(),
                            ),
                    ),
            )
            .child(
                compact_button_with_icon(
                    "auth-open-canvas-blockgrid",
                    IconName::Eye,
                    tr(lang, "在主画布查看块网格", "View Block Grid"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.activate_overlay_and_close(ForensicCanvasOverlay::BlockGrid, cx);
                })),
            );

        // Card 3: Copy-Move Clone Detection
        let (cm_bg, cm_fg) = score_palette(copy_move.anomaly_score, theme);
        let mut cm_top = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(section_heading(
                IconName::Search,
                cm_fg,
                tr(lang, "Copy-Move 克隆复制检测", "Copy-Move Clone Detection"),
                Some(
                    pill_badge(format!("{:.0}", copy_move.anomaly_score), cm_bg, cm_fg)
                        .font(mono_font())
                        .text_size(px(10.5)),
                ),
                theme,
            ))
            .child(kv_row_compact(
                tr(lang, "克隆匹配对数", "Match Pairs"),
                format!("{}", copy_move.matches.len()),
                if copy_move.matches.is_empty() {
                    theme.success
                } else {
                    theme.danger
                },
                true,
                theme,
            ))
            .child(kv_row_compact(
                tr(lang, "涉及克隆块数", "Cloned Blocks"),
                format!("{}", copy_move.total_cloned_blocks),
                theme.text_primary,
                true,
                theme,
            ));

        if !copy_move.matches.is_empty() {
            let mut match_list = div()
                .flex()
                .flex_col()
                .gap(px(3.5))
                .w_full()
                .p(px(7.0))
                .rounded(px(8.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(theme.border_subtle);
            for m in copy_move.matches.iter().take(4) {
                match_list = match_list.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .w_full()
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_primary)
                                .min_w_0()
                                .truncate()
                                .child(format!(
                                    "({},{}) → ({},{})",
                                    m.src_x, m.src_y, m.dst_x, m.dst_y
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
            cm_top = cm_top.child(match_list);
        } else {
            cm_top = cm_top.child(
                div()
                    .text_size(px(11.0))
                    .line_height(px(15.5))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, &copy_move.summary_zh, &copy_move.summary_en).to_string()),
            );
        }

        let copy_move_card = div()
            .flex()
            .flex_col()
            .justify_between()
            .gap(px(8.0))
            .flex_1()
            .min_w_0()
            .p(px(12.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border)
            .child(cm_top)
            .child(
                compact_button_with_icon(
                    "auth-open-canvas-copymove",
                    IconName::Eye,
                    tr(lang, "在主画布标注克隆区", "View Clone Map"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.activate_overlay_and_close(ForensicCanvasOverlay::CopyMove, cx);
                })),
            );

        div()
            .flex()
            .items_start()
            .gap(px(10.0))
            .w_full()
            .child(ela_card)
            .child(block_card)
            .child(copy_move_card)
    }

    fn render_tool_fingerprints_section(
        fingerprints: &[ToolFingerprint],
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let card = section_card(theme).child(section_heading(
            IconName::Cpu,
            theme.accent,
            tr(
                lang,
                "设备、软件与编码器指纹",
                "Tool, Device & Encoder Fingerprints",
            ),
            Some(
                pill_badge(
                    match lang {
                        Lang::Zh => format!("{} 项命中", fingerprints.len()),
                        Lang::En => format!("{} hits", fingerprints.len()),
                    },
                    theme.slate_badge_bg,
                    theme.slate_badge_fg,
                )
                .text_size(px(10.5)),
            ),
            theme,
        ));

        if fingerprints.is_empty() {
            return card.child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "未检出明确的相机型号、编辑软件、AI 工具或特定编码器指纹。",
                        "No specific camera, editor, AI generator, or encoder fingerprints detected.",
                    )),
            );
        }

        const CATEGORIES: [ToolCategory; 6] = [
            ToolCategory::Camera,
            ToolCategory::Editor,
            ToolCategory::AiGenerator,
            ToolCategory::Screenshot,
            ToolCategory::Encoder,
            ToolCategory::SocialPlatform,
        ];

        let mut groups = div().flex().flex_col().gap(px(8.0)).w_full();
        for cat in CATEGORIES {
            let items: Vec<&ToolFingerprint> = fingerprints
                .iter()
                .filter(|fp| fp.category == cat)
                .collect();
            if items.is_empty() {
                continue;
            }

            let mut chips = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(6.0))
                .flex_1()
                .min_w_0();

            for fp in items {
                let (dot, _, _) = evidence_tier_palette(fp.tier, theme);
                chips = chips.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .px(px(8.5))
                        .py(px(4.0))
                        .rounded(px(8.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border)
                        .child(status_dot(dot))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .child(fp.name.clone()),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(9.5))
                                .text_color(theme.text_muted)
                                .child(fp.source.clone()),
                        ),
                );
            }

            groups = groups.child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(10.0))
                    .w_full()
                    .child(
                        div()
                            .w(px(124.0))
                            .pt(px(4.0))
                            .flex_shrink_0()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .child(tr(lang, cat.label_zh(), cat.label_en())),
                    )
                    .child(chips),
            );
        }

        card.child(groups)
    }

    // -----------------------------------------------------------------------
    // Tab 3: C2PA, IPTC/8BIM, Codec/DQT Matrix, EXIF/GPS & Structured XMP
    // -----------------------------------------------------------------------

    fn render_tab_metadata_and_c2pa(
        &self,
        report: &AuthenticityReport,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(Self::render_c2pa_section(&report.c2pa_full, lang, theme))
            .child(Self::render_iptc_8bim_section(
                report.container.iptc_8bim.as_ref(),
                lang,
                theme,
            ))
            .child(Self::render_codec_section(
                &report.container.codec,
                lang,
                theme,
            ))
            .child(self.render_exif_section(report.container.exif.as_ref(), lang, theme))
            .child(Self::render_xmp_section(
                report.container.xmp.as_ref(),
                lang,
                theme,
            ))
    }

    fn render_c2pa_section(c2pa: &C2paFullReport, lang: Lang, theme: &ThemeColors) -> Div {
        let mut card = section_card(theme).child(section_heading(
            IconName::Lock,
            theme.teal,
            tr(
                lang,
                "C2PA 内容凭证与签名核验",
                "C2PA Content Credentials & Integrity",
            ),
            Some(evidence_tier_badge(EvidenceTier::HardEvidence, lang, theme)),
            theme,
        ));

        // Hash integrity banner
        let hash_banner = match &c2pa.hash_status {
            C2paHashStatus::Verified => div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .px(px(11.0))
                .py(px(8.5))
                .rounded(px(9.0))
                .bg(theme.success_soft)
                .border_1()
                .border_color(theme.success.opacity(0.35))
                .child(icon(IconName::CheckCircle, 16.0, theme.success))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.success)
                        .flex_1()
                        .min_w_0()
                        .child(tr(
                            lang,
                            "字节哈希完整性通过 · 文件签发后未经二进制改动",
                            "Byte Data Hash Verified — file bytes match signed C2PA digest",
                        )),
                ),
            C2paHashStatus::Tampered {
                expected_hex,
                actual_hex,
            } => div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .px(px(11.0))
                .py(px(9.0))
                .rounded(px(9.0))
                .bg(theme.danger_soft)
                .border_1()
                .border_color(theme.danger.opacity(0.42))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(7.0))
                        .child(icon(IconName::AlertTriangle, 16.0, theme.danger))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.5))
                                .text_color(theme.danger)
                                .flex_1()
                                .min_w_0()
                                .child(tr(
                                    lang,
                                    "签名后文件被修改，凭据已破坏（c2pa.hash.data 校验不匹配）",
                                    "File modified after signing — C2PA credential integrity broken",
                                )),
                        ),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_primary)
                        .child(format!(
                            "Expected: {}  |  Actual: {}",
                            format_hex_short(expected_hex, 28),
                            format_hex_short(actual_hex, 28)
                        )),
                ),
            C2paHashStatus::NoDataHashAssertion => div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .px(px(11.0))
                .py(px(8.0))
                .rounded(px(9.0))
                .bg(theme.slate_badge_bg)
                .border_1()
                .border_color(theme.border)
                .child(icon(IconName::Info, 15.0, theme.text_muted))
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(11.5))
                        .text_color(theme.text_secondary)
                        .flex_1()
                        .min_w_0()
                        .child(tr(
                            lang,
                            "未含数据哈希 · 未发现可校验的 c2pa.hash.data 断言",
                            "No Data Hash — no c2pa.hash.data assertion present",
                        )),
                ),
            C2paHashStatus::UnsupportedAlgorithm(alg) => div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .px(px(11.0))
                .py(px(8.0))
                .rounded(px(9.0))
                .bg(theme.warning_soft)
                .border_1()
                .border_color(theme.warning.opacity(0.35))
                .child(icon(IconName::AlertTriangle, 15.0, theme.warning))
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(11.5))
                        .text_color(theme.warning)
                        .flex_1()
                        .min_w_0()
                        .child(format!(
                            "{} ({alg})",
                            tr(lang, c2pa.hash_status.label_zh(), c2pa.hash_status.label_en())
                        )),
                ),
            C2paHashStatus::ParseIncomplete => div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .px(px(11.0))
                .py(px(8.0))
                .rounded(px(9.0))
                .bg(theme.warning_soft)
                .border_1()
                .border_color(theme.warning.opacity(0.35))
                .child(icon(IconName::Info, 15.0, theme.warning))
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(11.5))
                        .text_color(theme.warning)
                        .flex_1()
                        .min_w_0()
                        .child(tr(
                            lang,
                            c2pa.hash_status.label_zh(),
                            c2pa.hash_status.label_en(),
                        )),
                ),
        };

        card = card.child(hash_banner).child(
            div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(8.0))
                .w_full()
                .child(
                    div()
                        .text_size(px(11.5))
                        .line_height(px(16.0))
                        .text_color(theme.text_secondary)
                        .flex_1()
                        .min_w_0()
                        .child(tr(lang, &c2pa.summary_zh, &c2pa.summary_en).to_string()),
                )
                .when(c2pa.has_jumbf, |el| {
                    el.child(
                        pill_badge(
                            format!(
                                "JUMBF {} · {} seg",
                                format_bytes(c2pa.jumbf_size_bytes),
                                c2pa.segments_reassembled
                            ),
                            theme.card_bg,
                            theme.text_secondary,
                        )
                        .font(mono_font())
                        .text_size(px(10.0)),
                    )
                }),
        );

        // X.509 Certificate Card
        let cert: Option<&C2paCertificateInfo> = c2pa
            .active_manifest
            .as_ref()
            .and_then(|m| m.certificate.as_ref())
            .or_else(|| c2pa.manifests.iter().find_map(|m| m.certificate.as_ref()));

        if let Some(cert) = cert {
            let subj = format!(
                "{}{}",
                cert.subject_cn.as_deref().unwrap_or("-"),
                cert.subject_org
                    .as_deref()
                    .map(|o| format!(" · {o}"))
                    .unwrap_or_default()
            );
            let issuer = format!(
                "{}{}",
                cert.issuer_cn.as_deref().unwrap_or("-"),
                cert.issuer_org
                    .as_deref()
                    .map(|o| format!(" · {o}"))
                    .unwrap_or_default()
            );
            let validity = format!(
                "{} .. {}",
                cert.not_before.as_deref().unwrap_or("-"),
                cert.not_after.as_deref().unwrap_or("-")
            );

            let ts_badge = if cert.has_timestamp_token {
                pill_badge(
                    tr(lang, "含可信时间戳令牌", "TSA Timestamp Present"),
                    theme.success_soft,
                    theme.success,
                )
            } else {
                pill_badge(
                    tr(lang, "无时间戳令牌", "No Timestamp Token"),
                    theme.slate_badge_bg,
                    theme.text_muted,
                )
            }
            .text_size(px(10.0));

            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .p(px(10.0))
                    .rounded(px(10.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(theme.border)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .w_full()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.5))
                                    .text_color(theme.text_primary)
                                    .child(tr(lang, "X.509 签名证书信息", "X.509 Signing Certificate")),
                            )
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(6.0))
                                    .when_some(cert.cose_alg.clone(), |el, alg| {
                                        el.child(
                                            pill_badge(alg, theme.info_soft, theme.info)
                                                .font(mono_font())
                                                .text_size(px(10.0)),
                                        )
                                    })
                                    .child(ts_badge),
                            ),
                    )
                    .child(kv_row(tr(lang, "签发主体 (Subject)", "Subject"), subj, false, theme))
                    .child(kv_row(tr(lang, "颁发机构 (Issuer)", "Issuer"), issuer, false, theme))
                    .child(kv_row(
                        tr(lang, "有效期 (UTC)", "Validity"),
                        format!("{validity} ({} certs)", cert.certificate_count),
                        true,
                        theme,
                    )),
            );
        }

        // Manifests summary
        if !c2pa.manifests.is_empty() {
            let mut m_box = div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.text_secondary)
                        .child(match lang {
                            Lang::Zh => format!("清单链 Manifests ({})", c2pa.manifests.len()),
                            Lang::En => format!("Manifests ({})", c2pa.manifests.len()),
                        }),
                );

            for m in &c2pa.manifests {
                let gen_name = m
                    .claim_generator
                    .clone()
                    .or_else(|| m.claim_generator_info.first().map(|g| g.name.clone()))
                    .unwrap_or_else(|| "-".to_string());
                let mut m_card = div()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .w_full()
                    .p(px(9.0))
                    .rounded(px(8.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(if m.is_active {
                        theme.accent_border
                    } else {
                        theme.border
                    })
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .flex_wrap()
                            .gap(px(6.0))
                            .when(m.is_active, |el| {
                                el.child(
                                    pill_badge(
                                        tr(lang, "当前活动清单", "Active"),
                                        theme.accent_soft,
                                        theme.accent,
                                    )
                                    .text_size(px(10.0)),
                                )
                            })
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.5))
                                    .text_color(theme.text_primary)
                                    .child(gen_name),
                            )
                            .when_some(m.label.clone(), |el, lbl| {
                                el.child(
                                    div()
                                        .font(mono_font())
                                        .text_size(px(10.0))
                                        .text_color(theme.text_muted)
                                        .child(truncate_display_label(&lbl, 42)),
                                )
                            }),
                    );

                if !m.assertion_labels.is_empty() {
                    let mut asserts = div().flex().items_center().flex_wrap().gap(px(4.0));
                    for al in m.assertion_labels.iter().take(10) {
                        asserts = asserts.child(
                            pill_badge(al.clone(), theme.slate_badge_bg, theme.text_secondary)
                                .font(mono_font())
                                .text_size(px(9.5))
                                .px(px(6.0))
                                .py(px(1.0)),
                        );
                    }
                    m_card = m_card.child(asserts);
                }

                m_box = m_box.child(m_card);
            }

            card = card.child(m_box);
        }

        // c2pa.actions list
        let actions: Vec<&C2paActionItem> = c2pa
            .active_manifest
            .as_ref()
            .map(|m| m.actions.iter().collect())
            .filter(|v: &Vec<&C2paActionItem>| !v.is_empty())
            .unwrap_or_else(|| c2pa.manifests.iter().flat_map(|m| m.actions.iter()).collect());

        if !actions.is_empty() {
            let mut a_box = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.text_secondary)
                        .child(match lang {
                            Lang::Zh => format!("c2pa.actions 操作记录 ({})", actions.len()),
                            Lang::En => format!("c2pa.actions ({})", actions.len()),
                        }),
                );

            for act in actions {
                a_box = a_box.child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(6.0))
                        .w_full()
                        .px(px(9.0))
                        .py(px(6.5))
                        .rounded(px(8.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border)
                        .child(
                            pill_badge(act.action.clone(), theme.accent_soft, theme.accent)
                                .font(mono_font())
                                .text_size(px(10.0)),
                        )
                        .when(act.is_ai_action, |el| {
                            el.child(
                                pill_badge(
                                    tr(lang, "AI 生成/编辑声明", "AI Action"),
                                    theme.indigo_soft,
                                    theme.indigo,
                                )
                                .text_size(px(10.0)),
                            )
                        })
                        .when_some(act.software_agent.clone(), |el, sw| {
                            el.child(
                                div()
                                    .font(ui_font_medium())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_primary)
                                    .child(sw),
                            )
                        })
                        .when_some(act.digital_source_type.clone(), |el, dst| {
                            el.child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(theme.text_muted)
                                    .child(truncate_display_label(&dst, 46)),
                            )
                        })
                        .when_some(act.when.clone(), |el, w| {
                            el.child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(theme.text_muted)
                                    .child(w),
                            )
                        }),
                );
            }
            card = card.child(a_box);
        }

        // c2pa.ingredient parent list
        let ingredients: Vec<&C2paIngredientItem> = c2pa
            .active_manifest
            .as_ref()
            .map(|m| m.ingredients.iter().collect())
            .filter(|v: &Vec<&C2paIngredientItem>| !v.is_empty())
            .unwrap_or_else(|| {
                c2pa.manifests
                    .iter()
                    .flat_map(|m| m.ingredients.iter())
                    .collect()
            });

        if !ingredients.is_empty() {
            let mut i_box = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .text_color(theme.text_secondary)
                        .child(match lang {
                            Lang::Zh => format!("c2pa.ingredient 父级素材 ({})", ingredients.len()),
                            Lang::En => format!("c2pa.ingredient Parents ({})", ingredients.len()),
                        }),
                );

            for ing in ingredients {
                i_box = i_box.child(
                    div()
                        .flex()
                        .items_center()
                        .flex_wrap()
                        .gap(px(6.0))
                        .w_full()
                        .px(px(9.0))
                        .py(px(6.5))
                        .rounded(px(8.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border)
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .child(
                                    ing.title
                                        .clone()
                                        .unwrap_or_else(|| tr(lang, "未命名素材", "Untitled").to_string()),
                                ),
                        )
                        .when_some(ing.relationship.clone(), |el, rel| {
                            el.child(
                                pill_badge(rel, theme.info_soft, theme.info)
                                    .font(mono_font())
                                    .text_size(px(10.0)),
                            )
                        })
                        .when_some(ing.format.clone(), |el, fmt| {
                            el.child(
                                pill_badge(fmt, theme.slate_badge_bg, theme.text_secondary)
                                    .font(mono_font())
                                    .text_size(px(10.0)),
                            )
                        })
                        .when_some(ing.claim_generator.clone(), |el, cg| {
                            el.child(
                                div()
                                    .text_size(px(10.5))
                                    .text_color(theme.text_secondary)
                                    .child(cg),
                            )
                        }),
                );
            }
            card = card.child(i_box);
        }

        // XMP C2PA fallback note
        if !c2pa.has_jumbf && c2pa.has_xmp_c2pa {
            if let Some(snippet) = c2pa.xmp_c2pa_snippet.as_deref() {
                card = card.child(
                    div()
                        .p(px(9.0))
                        .rounded(px(8.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border)
                        .font(mono_font())
                        .text_size(px(10.0))
                        .text_color(theme.text_secondary)
                        .child(truncate_display_label(snippet, 220)),
                );
            }
        }

        if !c2pa.warnings.is_empty() {
            let mut warn_box = div().flex().flex_col().gap(px(3.0)).w_full();
            for w in &c2pa.warnings {
                warn_box = warn_box.child(
                    div()
                        .text_size(px(10.5))
                        .text_color(theme.warning)
                        .child(w.clone()),
                );
            }
            card = card.child(warn_box);
        }

        card
    }

    fn render_iptc_8bim_section(
        iptc: Option<&Iptc8bimInfo>,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let mut card = section_card(theme).child(section_heading(
            IconName::FileText,
            theme.accent,
            tr(
                lang,
                "IPTC IIM 版权编目与 Photoshop 8BIM 资源",
                "IPTC IIM & Photoshop 8BIM Resources",
            ),
            iptc.map(|i| {
                pill_badge(
                    if i.has_photoshop_8bim {
                        tr(lang, "含 8BIM 资源块", "8BIM Present")
                    } else {
                        tr(lang, "含 IPTC 记录", "IPTC Present")
                    },
                    theme.info_soft,
                    theme.info,
                )
                .text_size(px(10.0))
            }),
            theme,
        ));

        let Some(iptc) = iptc else {
            return card.child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "文件中未包含 IPTC IIM 或 Photoshop 8BIM 图像资源块。",
                        "No IPTC IIM or Photoshop 8BIM resource blocks found in this file.",
                    )),
            );
        };

        let mut pairs: Vec<(&str, String)> = Vec::new();
        if let Some(v) = iptc.byline.as_deref() {
            let combined = match iptc.byline_title.as_deref() {
                Some(t) if !t.is_empty() => format!("{v} ({t})"),
                _ => v.to_string(),
            };
            pairs.push((tr(lang, "作者 (By-line)", "By-line / Author"), combined));
        }
        if let Some(v) = iptc.copyright_notice.as_deref() {
            pairs.push((tr(lang, "版权声明", "Copyright"), v.to_string()));
        }
        if let Some(v) = iptc.headline.as_deref() {
            pairs.push((tr(lang, "标题 (Headline)", "Headline"), v.to_string()));
        }
        if let Some(v) = iptc.object_name.as_deref() {
            pairs.push((tr(lang, "对象名 (ObjectName)", "Object Name"), v.to_string()));
        }
        let date_time = match (iptc.date_created.as_deref(), iptc.time_created.as_deref()) {
            (Some(d), Some(t)) => Some(format!("{d} {t}")),
            (Some(d), None) => Some(d.to_string()),
            (None, Some(t)) => Some(t.to_string()),
            (None, None) => None,
        };
        if let Some(v) = date_time {
            pairs.push((tr(lang, "创建日期/时间", "Date / Time Created"), v));
        }
        let loc_parts: Vec<&str> = [
            iptc.city.as_deref(),
            iptc.province_state.as_deref(),
            iptc.country.as_deref(),
        ]
        .into_iter()
        .flatten()
        .filter(|s| !s.trim().is_empty())
        .collect();
        if !loc_parts.is_empty() {
            pairs.push((tr(lang, "拍摄地点", "Location"), loc_parts.join(", ")));
        }
        if let Some(v) = iptc.originating_program.as_deref() {
            let combined = match iptc.program_version.as_deref() {
                Some(ver) if !ver.is_empty() => format!("{v} {ver}"),
                _ => v.to_string(),
            };
            pairs.push((tr(lang, "源编辑程序", "Originating Program"), combined));
        }
        if let Some(v) = iptc.credit.as_deref() {
            pairs.push((tr(lang, "署名来源 (Credit)", "Credit"), v.to_string()));
        }
        if let Some(v) = iptc.source.as_deref() {
            pairs.push((tr(lang, "内容来源 (Source)", "Source"), v.to_string()));
        }

        if !pairs.is_empty() {
            let mut grid = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .p(px(10.0))
                .rounded(px(9.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(theme.border);
            for row_pair in pairs.chunks(2) {
                let mut r = div().flex().items_start().gap(px(16.0)).w_full();
                for (k, v) in row_pair {
                    r = r.child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .child(kv_row(*k, v.clone(), false, theme)),
                    );
                }
                if row_pair.len() == 1 {
                    r = r.child(div().flex_1().min_w_0());
                }
                grid = grid.child(r);
            }
            card = card.child(grid);
        }

        if let Some(caption) = iptc.caption.as_deref().filter(|s| !s.trim().is_empty()) {
            card = card.child(
                div()
                    .p(px(9.0))
                    .rounded(px(8.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(theme.border)
                    .child(kv_row(
                        tr(lang, "图片说明 (Caption)", "Caption"),
                        caption.to_string(),
                        false,
                        theme,
                    )),
            );
        }

        if !iptc.keywords.is_empty() {
            let mut kw_row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(5.0))
                .w_full()
                .child(
                    div()
                        .text_size(px(11.0))
                        .text_color(theme.text_muted)
                        .child(tr(lang, "关键词：", "Keywords:")),
                );
            for kw in &iptc.keywords {
                kw_row = kw_row.child(
                    pill_badge(kw.clone(), theme.card_bg, theme.text_primary)
                        .border_1()
                        .border_color(theme.border)
                        .text_size(px(10.5)),
                );
            }
            card = card.child(kw_row);
        }

        if !iptc.photoshop_resources.is_empty() {
            let mut res_row = div()
                .flex()
                .flex_col()
                .gap(px(5.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.0))
                        .text_color(theme.text_secondary)
                        .child(match lang {
                            Lang::Zh => format!(
                                "Photoshop 8BIM 资源块 ({})",
                                iptc.photoshop_resources.len()
                            ),
                            Lang::En => format!(
                                "Photoshop 8BIM Resources ({})",
                                iptc.photoshop_resources.len()
                            ),
                        }),
                );
            let mut chips = div().flex().items_center().flex_wrap().gap(px(5.0)).w_full();
            for r in &iptc.photoshop_resources {
                chips = chips.child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .px(px(7.5))
                        .py(px(3.0))
                        .rounded(px(7.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border)
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.accent)
                                .child(format!("0x{:04X}", r.resource_id)),
                        )
                        .child(
                            div()
                                .text_size(px(10.5))
                                .text_color(theme.text_primary)
                                .child(r.kind_label.clone()),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(9.5))
                                .text_color(theme.text_muted)
                                .child(format_bytes(r.data_len)),
                        ),
                );
            }
            res_row = res_row.child(chips);
            card = card.child(res_row);
        }

        card
    }

    fn render_codec_section(
        codec: &CodecFingerprintReport,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let mut card = section_card(theme)
            .child(section_heading(
                IconName::Code,
                theme.info,
                tr(
                    lang,
                    "编解码器指纹与 JPEG DQT 量化矩阵",
                    "Codec Fingerprint & JPEG DQT Matrix",
                ),
                Some(
                    pill_badge(
                        codec.format.label(),
                        theme.slate_badge_bg,
                        theme.slate_badge_fg,
                    )
                    .font(mono_font())
                    .text_size(px(10.5)),
                ),
                theme,
            ))
            .child(
                div()
                    .text_size(px(11.5))
                    .line_height(px(16.0))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, &codec.summary_zh, &codec.summary_en).to_string()),
            );

        if let Some(jpeg) = codec.jpeg.as_ref() {
            card = card.child(Self::render_jpeg_codec_detail(jpeg, lang, theme));
        }

        if let Some(png) = codec.png.as_ref() {
            card = card.child(Self::render_png_codec_detail(png, lang, theme));
        }

        card
    }

    fn render_jpeg_codec_detail(
        jpeg: &JpegCodecFingerprint,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let mut left = div()
            .flex()
            .flex_col()
            .gap(px(5.5))
            .flex_1()
            .min_w_0()
            .p(px(10.0))
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .child(kv_row(
                tr(lang, "编码模式", "Encoding Mode"),
                format!(
                    "{} ({})",
                    jpeg.encoding_mode,
                    if jpeg.is_progressive {
                        "Progressive"
                    } else {
                        "Baseline"
                    }
                ),
                false,
                theme,
            ))
            .child(kv_row(
                tr(lang, "色度抽样", "Chroma Subsampling"),
                format!(
                    "{} · {}-bit · {} ch",
                    jpeg.chroma_subsampling, jpeg.precision_bits, jpeg.components
                ),
                true,
                theme,
            ))
            .child(kv_row(
                tr(lang, "估算 IJG 质量", "Estimated IJG Quality"),
                match (jpeg.estimated_ijg_quality, jpeg.ijg_table_match_error) {
                    (Some(q), Some(err)) => format!("Q{q} (MAE {err:.2})"),
                    (Some(q), None) => format!("Q{q}"),
                    _ => tr(lang, "非标准量化表", "Non-standard DQT").to_string(),
                },
                true,
                theme,
            ));

        if let Some(ver) = jpeg.jfif_version.as_deref() {
            let dpi_part = jpeg
                .jfif_dpi
                .as_ref()
                .map(|(x, y, u)| format!(" · {x}×{y} {u}"))
                .unwrap_or_default();
            left = left.child(kv_row("JFIF", format!("v{ver}{dpi_part}"), true, theme));
        }
        if let Some(act) = jpeg.adobe_color_transform.as_deref() {
            left = left.child(kv_row("Adobe APP14", act.to_string(), false, theme));
        }
        if let Some(dri) = jpeg.restart_interval {
            left = left.child(kv_row("DRI", format!("{dri} MCU"), true, theme));
        }

        if !jpeg.matched_encoder_profiles.is_empty() {
            let mut enc_row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(5.0))
                .pt(px(3.0));
            for prof in &jpeg.matched_encoder_profiles {
                enc_row = enc_row.child(
                    pill_badge(prof.clone(), theme.accent_soft, theme.accent)
                        .text_size(px(10.5)),
                );
            }
            left = left.child(enc_row);
        }

        left = left.child(
            div()
                .pt(px(2.0))
                .text_size(px(10.5))
                .line_height(px(15.0))
                .text_color(theme.text_muted)
                .child(tr(lang, &jpeg.confidence_note_zh, &jpeg.confidence_note_en).to_string()),
        );

        // 8x8 Luminance DQT Matrix
        let luma_table: Option<&JpegQuantTable> = jpeg
            .quant_tables
            .iter()
            .find(|t| t.table_id == 0 && t.values_natural.len() == 64)
            .or_else(|| {
                jpeg.quant_tables
                    .iter()
                    .find(|t| t.values_natural.len() == 64)
            });

        let mut row = div().flex().items_start().gap(px(12.0)).w_full().child(left);
        if let Some(qt) = luma_table {
            row = row.child(Self::render_dqt_8x8_matrix(
                qt,
                jpeg.quant_tables.len(),
                lang,
                theme,
            ));
        }
        row
    }

    fn render_dqt_8x8_matrix(
        qt: &JpegQuantTable,
        total_tables: usize,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let max_val = qt
            .values_natural
            .iter()
            .copied()
            .max()
            .unwrap_or(1)
            .max(1) as f32;

        let mut grid = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .p(px(10.0))
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.0))
                            .text_color(theme.text_primary)
                            .child(match lang {
                                Lang::Zh => format!("亮度量化矩阵 DQT #{} (8×8)", qt.table_id),
                                Lang::En => format!("Luminance DQT #{} (8x8)", qt.table_id),
                            }),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.0))
                            .text_color(theme.text_muted)
                            .child(format!("{}-bit · {total_tables} tbl", qt.precision_bits)),
                    ),
            );

        let mut matrix = div().flex().flex_col().gap(px(2.0));
        for r in 0..8usize {
            let mut r_div = div().flex().items_center().gap(px(2.0));
            for c in 0..8usize {
                let v = qt.values_natural[r * 8 + c];
                let norm = ((v as f32) / max_val).clamp(0.0, 1.0);
                // Smaller quantization step -> higher fidelity -> soft accent tint
                let cell_bg = if v <= 4 {
                    theme.accent_soft
                } else if norm < 0.35 {
                    theme.info_soft.opacity(0.65)
                } else {
                    theme.subcard_bg
                };
                let cell_fg = if v <= 4 {
                    theme.accent
                } else {
                    theme.text_primary
                };

                r_div = r_div.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .w(px(32.0))
                        .h(px(20.0))
                        .rounded(px(4.0))
                        .bg(cell_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .font(mono_font())
                        .text_size(px(10.0))
                        .text_color(cell_fg)
                        .child(format!("{v:>3}")),
                );
            }
            matrix = matrix.child(r_div);
        }

        grid = grid.child(matrix);
        grid
    }

    fn render_png_codec_detail(
        png: &PngCodecFingerprint,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let zlib_desc = match (
            png.zlib_cmf_flg,
            png.zlib_window_bits,
            png.zlib_flevel_label.as_deref(),
        ) {
            (Some([cmf, flg]), Some(wb), Some(lvl)) => {
                format!("0x{cmf:02X}{flg:02X} · windowBits={wb} · {lvl}")
            }
            (Some([cmf, flg]), Some(wb), None) => format!("0x{cmf:02X}{flg:02X} · windowBits={wb}"),
            _ => "-".to_string(),
        };

        let mut box_div = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .p(px(10.0))
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border)
            .child(
                div()
                    .flex()
                    .items_start()
                    .gap(px(16.0))
                    .w_full()
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(4.5))
                            .child(kv_row(
                                tr(lang, "色彩与位深", "Color / Depth"),
                                format!(
                                    "{} · {}-bit{}",
                                    png.color_type,
                                    png.bit_depth,
                                    if png.interlaced { " · Adam7" } else { "" }
                                ),
                                false,
                                theme,
                            ))
                            .child(kv_row(
                                tr(lang, "Zlib 压缩头", "Zlib Header"),
                                zlib_desc,
                                true,
                                theme,
                            ))
                            .child(kv_row(
                                tr(lang, "IDAT 分片模式", "IDAT Pattern"),
                                format!("{} chunks · {}", png.idat_chunk_count, png.idat_size_pattern),
                                true,
                                theme,
                            )),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(4.5))
                            .child(kv_row(
                                tr(lang, "ICC 色彩配置文件", "ICC Profile"),
                                png.icc_profile_name
                                    .clone()
                                    .unwrap_or_else(|| {
                                        if png.has_srgb {
                                            "sRGB".to_string()
                                        } else {
                                            tr(lang, "无", "None").to_string()
                                        }
                                    }),
                                false,
                                theme,
                            ))
                            .child(kv_row(
                                tr(lang, "主导行过滤器", "Dominant Filter"),
                                png.dominant_filter
                                    .clone()
                                    .unwrap_or_else(|| "-".to_string()),
                                false,
                                theme,
                            ))
                            .child(kv_row(
                                tr(lang, "物理分辨率 pHYs", "pHYs DPI"),
                                png.phys_dpi
                                    .map(|(x, y)| format!("{x}×{y} DPI"))
                                    .unwrap_or_else(|| tr(lang, "未记录", "Not set").to_string()),
                                true,
                                theme,
                            )),
                    ),
            );

        // Filter distribution bar
        let filter_names = ["None", "Sub", "Up", "Avg", "Paeth"];
        let total_rows: usize = png.filter_counts[..5].iter().sum();
        if total_rows > 0 {
            let mut f_row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(5.0))
                .w_full()
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .child(tr(lang, "行滤波分布：", "Filters:")),
                );
            for (i, name) in filter_names.iter().enumerate() {
                let cnt = png.filter_counts[i];
                let pct = (cnt as f32) * 100.0 / (total_rows as f32);
                f_row = f_row.child(
                    pill_badge(
                        format!("{name} {cnt} ({pct:.0}%)"),
                        if cnt > 0 {
                            theme.slate_badge_bg
                        } else {
                            theme.subcard_bg
                        },
                        if cnt > 0 {
                            theme.text_primary
                        } else {
                            theme.text_muted
                        },
                    )
                    .font(mono_font())
                    .text_size(px(10.0))
                    .px(px(6.5))
                    .py(px(1.5)),
                );
            }
            box_div = box_div.child(f_row);
        }

        // Chunk sequence summary
        if !png.chunk_sequence.is_empty() {
            let mut seq_row = div()
                .flex()
                .items_center()
                .flex_wrap()
                .gap(px(4.0))
                .w_full()
                .child(
                    div()
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .child(tr(lang, "块序列：", "Chunks:")),
                );
            for ch in png.chunk_sequence.iter().take(20) {
                seq_row = seq_row.child(
                    pill_badge(ch.clone(), theme.subcard_bg, theme.text_secondary)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .font(mono_font())
                        .text_size(px(9.5))
                        .px(px(5.5))
                        .py(px(1.0)),
                );
            }
            if png.chunk_sequence.len() > 20 {
                seq_row = seq_row.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.0))
                        .text_color(theme.text_muted)
                        .child(format!("+{}", png.chunk_sequence.len() - 20)),
                );
            }
            box_div = box_div.child(seq_row);
        }

        // Encoder matches + Apple flags
        let mut flags_row = div()
            .flex()
            .items_center()
            .flex_wrap()
            .gap(px(5.0))
            .w_full();
        for enc in &png.inferred_encoders {
            flags_row = flags_row.child(
                pill_badge(enc.clone(), theme.accent_soft, theme.accent).text_size(px(10.5)),
            );
        }
        if png.has_cgbi {
            flags_row = flags_row.child(
                pill_badge("Apple CgBI", theme.indigo_soft, theme.indigo)
                    .font(mono_font())
                    .text_size(px(10.0)),
            );
        }
        if png.has_idot {
            flags_row = flags_row.child(
                pill_badge("Apple iDOT", theme.indigo_soft, theme.indigo)
                    .font(mono_font())
                    .text_size(px(10.0)),
            );
        }

        box_div = box_div.child(flags_row).child(
            div()
                .text_size(px(10.5))
                .line_height(px(15.0))
                .text_color(theme.text_muted)
                .child(tr(lang, &png.confidence_note_zh, &png.confidence_note_en).to_string()),
        );

        box_div
    }

    fn render_exif_section(
        &self,
        exif: Option<&DeepExifInfo>,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let badge = exif.map(|e| {
            pill_badge(
                match lang {
                    Lang::Zh => format!("{} 条 EXIF 标签 · {}", e.all_tags.len(), e.byte_order),
                    Lang::En => format!("{} tags · {}", e.all_tags.len(), e.byte_order),
                },
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
            .font(mono_font())
            .text_size(px(10.0))
        });

        let mut card = section_card(theme).child(section_heading(
            IconName::Smartphone,
            theme.accent,
            tr(lang, "完整 EXIF / GPS / MakerNote", "EXIF / GPS / MakerNote"),
            badge,
            theme,
        ));

        let Some(exif) = exif else {
            return card.child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "文件中未检测到 EXIF 元数据块。",
                        "No EXIF metadata block detected in this file.",
                    )),
            );
        };

        // Key EXIF fields in 2 columns
        let mut pairs: Vec<(&str, String, bool)> = Vec::new();
        if let Some(v) = exif.make.as_deref() {
            pairs.push((tr(lang, "设备厂商 (Make)", "Make"), v.to_string(), false));
        }
        if let Some(v) = exif.model.as_deref() {
            pairs.push((tr(lang, "设备型号 (Model)", "Model"), v.to_string(), false));
        }
        if let Some(v) = exif.software.as_deref() {
            pairs.push((tr(lang, "软件版本 (Software)", "Software"), v.to_string(), false));
        }
        let lens = match (exif.lens_make.as_deref(), exif.lens_model.as_deref()) {
            (Some(a), Some(b)) => Some(format!("{a} {b}")),
            (None, Some(b)) => Some(b.to_string()),
            (Some(a), None) => Some(a.to_string()),
            (None, None) => None,
        };
        if let Some(v) = lens {
            pairs.push((tr(lang, "镜头 (Lens)", "Lens"), v, false));
        }
        if let Some(v) = exif.date_time_original.as_deref() {
            pairs.push((tr(lang, "拍摄时间 (Original)", "DateTimeOriginal"), v.to_string(), true));
        }
        if let Some(v) = exif.date_time.as_deref() {
            pairs.push((tr(lang, "修改时间 (DateTime)", "DateTime"), v.to_string(), true));
        }
        if let Some(v) = exif.artist.as_deref() {
            pairs.push((tr(lang, "作者 (Artist)", "Artist"), v.to_string(), false));
        }
        if let Some(v) = exif.copyright.as_deref() {
            pairs.push((tr(lang, "版权 (Copyright)", "Copyright"), v.to_string(), false));
        }
        let exposure_parts: Vec<String> = [
            exif.exposure_time.clone(),
            exif.f_number.clone(),
            exif.iso.map(|i| format!("ISO {i}")),
            exif.focal_length.clone(),
        ]
        .into_iter()
        .flatten()
        .collect();
        if !exposure_parts.is_empty() {
            pairs.push((
                tr(lang, "曝光参数", "Exposure"),
                exposure_parts.join(" · "),
                true,
            ));
        }
        if let (Some(w), Some(h)) = (exif.exif_image_width, exif.exif_image_height) {
            pairs.push((tr(lang, "EXIF 声明尺寸", "EXIF Dimensions"), format!("{w}×{h}"), true));
        }
        if let Some(cs) = exif.color_space.as_deref() {
            pairs.push((tr(lang, "色彩空间", "Color Space"), cs.to_string(), false));
        }
        pairs.push((
            "MakerNote",
            if exif.has_maker_note {
                format!(
                    "{} ({})",
                    exif.maker_note_vendor
                        .as_deref()
                        .unwrap_or(tr(lang, "未知厂商", "Unknown vendor")),
                    format_bytes(exif.maker_note_len)
                )
            } else {
                tr(lang, "无 MakerNote", "Absent").to_string()
            },
            false,
        ));

        let mut kv_box = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .p(px(10.0))
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border);
        for chunk in pairs.chunks(2) {
            let mut r = div().flex().items_start().gap(px(16.0)).w_full();
            for (k, v, is_mono) in chunk {
                r = r.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(kv_row(*k, v.clone(), *is_mono, theme)),
                );
            }
            if chunk.len() == 1 {
                r = r.child(div().flex_1().min_w_0());
            }
            kv_box = kv_box.child(r);
        }
        card = card.child(kv_box);

        // GPS Coordinates strip
        if let Some(gps) = exif.gps.as_ref() {
            card = card.child(Self::render_gps_strip(gps, lang, theme));
        }

        // Scrollable full EXIF tag table
        if !exif.all_tags.is_empty() {
            let mut tag_rows = div().flex().flex_col().w_full();
            for (idx, (tag_id, tag_name, tag_val)) in exif.all_tags.iter().enumerate() {
                let bg = if idx % 2 == 1 {
                    theme.subcard_bg.opacity(0.6)
                } else {
                    theme.card_bg
                };
                tag_rows = tag_rows.child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(10.0))
                        .w_full()
                        .px(px(10.0))
                        .py(px(4.5))
                        .bg(bg)
                        .border_b_1()
                        .border_color(theme.border_subtle)
                        .child(
                            div()
                                .w(px(58.0))
                                .flex_shrink_0()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.accent)
                                .child(format!("0x{tag_id:04X}")),
                        )
                        .child(
                            div()
                                .w(px(190.0))
                                .flex_shrink_0()
                                .font(ui_font_medium())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .child(tag_name.clone()),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_primary)
                                .child(truncate_display_label(tag_val, 140)),
                        ),
                );
            }

            card = card.child(
                div()
                    .flex()
                    .flex_col()
                    .w_full()
                    .rounded(px(9.0))
                    .bg(theme.card_bg)
                    .border_1()
                    .border_color(theme.border)
                    .overflow_hidden()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .px(px(10.0))
                            .py(px(6.0))
                            .bg(theme.slate_badge_bg)
                            .border_b_1()
                            .border_color(theme.border)
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(10.5))
                                    .text_color(theme.text_secondary)
                                    .child(tr(lang, "完整 EXIF 标签列表", "All EXIF Tags")),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(theme.text_muted)
                                    .child(format!("{} tags", exif.all_tags.len())),
                            ),
                    )
                    .child(
                        div()
                            .id("auth-exif-all-tags-scroll")
                            .w_full()
                            .max_h(px(200.0))
                            .overflow_y_scroll()
                            .track_scroll(&self.exif_tags_scroll_handle)
                            .child(tag_rows),
                    ),
            );
        }

        card
    }

    fn render_gps_strip(gps: &GpsCoordinates, lang: Lang, theme: &ThemeColors) -> Div {
        let mut items = div().flex().items_center().flex_wrap().gap(px(12.0)).w_full();

        if let Some(lat) = gps.lat_deg {
            items = items.child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_primary)
                    .child(format!(
                        "{}: {}",
                        tr(lang, "纬度", "Lat"),
                        format_gps_coord(lat, gps.lat_ref.as_deref(), "N", "S")
                    )),
            );
        }
        if let Some(lon) = gps.lon_deg {
            items = items.child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_primary)
                    .child(format!(
                        "{}: {}",
                        tr(lang, "经度", "Lon"),
                        format_gps_coord(lon, gps.lon_ref.as_deref(), "E", "W")
                    )),
            );
        }
        if let Some(alt) = gps.altitude_m {
            items = items.child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_primary)
                    .child(format!("{}: {:.1} m", tr(lang, "海拔", "Alt"), alt)),
            );
        }
        if let Some(ts) = gps.gps_timestamp_utc.as_deref() {
            items = items.child(
                div()
                    .font(mono_font())
                    .text_size(px(10.5))
                    .text_color(theme.text_muted)
                    .child(format!("UTC {ts}")),
            );
        }

        div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .w_full()
            .px(px(10.0))
            .py(px(7.5))
            .rounded(px(9.0))
            .bg(theme.info_soft.opacity(if theme.is_dark { 0.45 } else { 0.65 }))
            .border_1()
            .border_color(theme.info.opacity(0.32))
            .child(
                pill_badge("GPS", theme.info, theme.text_on_accent)
                    .font(mono_font())
                    .text_size(px(10.0))
                    .px(px(6.5))
                    .py(px(1.5)),
            )
            .child(items)
    }

    fn render_xmp_section(
        xmp: Option<&StructuredXmpInfo>,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let badge = xmp.map(|x| {
            pill_badge(
                match lang {
                    Lang::Zh => format!("{} 条编辑历史 · {}", x.history.len(), format_bytes(x.raw_len)),
                    Lang::En => format!("{} history · {}", x.history.len(), format_bytes(x.raw_len)),
                },
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
            .font(mono_font())
            .text_size(px(10.0))
        });

        let mut card = section_card(theme).child(section_heading(
            IconName::Edit3,
            theme.indigo,
            tr(
                lang,
                "结构化 XMP 与 xmpMM:History 编辑历史",
                "Structured XMP & xmpMM:History",
            ),
            badge,
            theme,
        ));

        let Some(xmp) = xmp else {
            return card.child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "文件中未检测到 XMP 元数据。",
                        "No XMP metadata packet detected in this file.",
                    )),
            );
        };

        let mut pairs: Vec<(&str, String, bool)> = Vec::new();
        if let Some(v) = xmp.creator_tool.as_deref() {
            pairs.push(("CreatorTool", v.to_string(), false));
        }
        if let Some(v) = xmp.create_date.as_deref() {
            pairs.push(("CreateDate", v.to_string(), true));
        }
        if let Some(v) = xmp.modify_date.as_deref() {
            pairs.push(("ModifyDate", v.to_string(), true));
        }
        if let Some(v) = xmp.metadata_date.as_deref() {
            pairs.push(("MetadataDate", v.to_string(), true));
        }
        if let Some(v) = xmp.document_id.as_deref() {
            pairs.push(("DocumentID", truncate_display_label(v, 44), true));
        }
        if let Some(v) = xmp.instance_id.as_deref() {
            pairs.push(("InstanceID", truncate_display_label(v, 44), true));
        }
        if let Some(v) = xmp.original_document_id.as_deref() {
            pairs.push(("OriginalDocumentID", truncate_display_label(v, 44), true));
        }
        if let Some(v) = xmp.derived_from_document_id.as_deref() {
            pairs.push(("DerivedFrom", truncate_display_label(v, 44), true));
        }
        if let Some(v) = xmp.iptc_digital_source_type.as_deref() {
            pairs.push(("DigitalSourceType", truncate_display_label(v, 52), true));
        }
        pairs.push((
            "Camera Raw",
            if xmp.has_camera_raw_edits {
                match xmp.crs_version.as_deref() {
                    Some(ver) => format!("{} ({ver})", tr(lang, "含调色记录", "Edits Present")),
                    None => tr(lang, "含 Camera Raw 调色记录", "Camera Raw Edits Present")
                        .to_string(),
                }
            } else {
                tr(lang, "无 Camera Raw 记录", "None").to_string()
            },
            false,
        ));
        if !xmp.dc_creator.is_empty() {
            pairs.push(("dc:creator", xmp.dc_creator.join(", "), false));
        }
        if let Some(v) = xmp.dc_rights.as_deref() {
            pairs.push(("dc:rights", v.to_string(), false));
        }

        let mut kv_box = div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .p(px(10.0))
            .rounded(px(9.0))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border);
        for chunk in pairs.chunks(2) {
            let mut r = div().flex().items_start().gap(px(16.0)).w_full();
            for (k, v, is_mono) in chunk {
                r = r.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(kv_row(*k, v.clone(), *is_mono, theme)),
                );
            }
            if chunk.len() == 1 {
                r = r.child(div().flex_1().min_w_0());
            }
            kv_box = kv_box.child(r);
        }
        card = card.child(kv_box);

        if !xmp.aigc_raw_fields.is_empty() {
            let mut aigc_box = div()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .w_full()
                .p(px(9.0))
                .rounded(px(8.0))
                .bg(theme.indigo_soft.opacity(if theme.is_dark { 0.45 } else { 0.65 }))
                .border_1()
                .border_color(theme.indigo.opacity(0.32))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(11.0))
                        .text_color(theme.indigo)
                        .child(tr(lang, "XMP AIGC 声明字段", "XMP AIGC Fields")),
                );
            for (k, v) in &xmp.aigc_raw_fields {
                aigc_box = aigc_box.child(kv_row(k.clone(), v.clone(), true, theme));
            }
            card = card.child(aigc_box);
        }

        // Full xmpMM:History table
        if !xmp.history.is_empty() {
            let mut h_table = div()
                .flex()
                .flex_col()
                .w_full()
                .rounded(px(9.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(theme.border)
                .overflow_hidden()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(10.0))
                        .w_full()
                        .px(px(10.0))
                        .py(px(6.5))
                        .bg(theme.slate_badge_bg)
                        .border_b_1()
                        .border_color(theme.border)
                        .child(
                            div()
                                .w(px(28.0))
                                .flex_shrink_0()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_secondary)
                                .child("#"),
                        )
                        .child(
                            div()
                                .w(px(92.0))
                                .flex_shrink_0()
                                .font(ui_font_semibold())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, "操作", "Action")),
                        )
                        .child(
                            div()
                                .w(px(164.0))
                                .flex_shrink_0()
                                .font(ui_font_semibold())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, "时间", "When")),
                        )
                        .child(
                            div()
                                .w(px(164.0))
                                .flex_shrink_0()
                                .font(ui_font_semibold())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, "软件代理", "Software Agent")),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .font(ui_font_semibold())
                                .text_size(px(10.5))
                                .text_color(theme.text_secondary)
                                .child(tr(lang, "变更 / 参数", "Changed / Params")),
                        ),
                );

            for (idx, h) in xmp.history.iter().enumerate() {
                let bg = if idx % 2 == 1 {
                    theme.subcard_bg.opacity(0.65)
                } else {
                    theme.card_bg
                };
                let extra: String = [h.changed.as_deref(), h.parameters.as_deref()]
                    .into_iter()
                    .flatten()
                    .filter(|s| !s.trim().is_empty())
                    .collect::<Vec<_>>()
                    .join(" · ");

                h_table = h_table.child(
                    div()
                        .flex()
                        .items_start()
                        .gap(px(10.0))
                        .w_full()
                        .px(px(10.0))
                        .py(px(6.0))
                        .bg(bg)
                        .border_b_1()
                        .border_color(theme.border_subtle)
                        .child(
                            div()
                                .w(px(28.0))
                                .flex_shrink_0()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_muted)
                                .child(format!("{}", idx + 1)),
                        )
                        .child(
                            div()
                                .w(px(92.0))
                                .flex_shrink_0()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.accent)
                                .child(h.action.clone().unwrap_or_else(|| "-".to_string())),
                        )
                        .child(
                            div()
                                .w(px(164.0))
                                .flex_shrink_0()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_primary)
                                .child(h.when.clone().unwrap_or_else(|| "-".to_string())),
                        )
                        .child(
                            div()
                                .w(px(164.0))
                                .flex_shrink_0()
                                .text_size(px(10.5))
                                .text_color(theme.text_primary)
                                .child(h.software_agent.clone().unwrap_or_else(|| "-".to_string())),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_secondary)
                                .child(if extra.is_empty() {
                                    "-".to_string()
                                } else {
                                    truncate_display_label(&extra, 96)
                                }),
                        ),
                );
            }

            card = card.child(h_table);
        }

        card
    }
}

impl Render for AuthenticityModalView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (is_open, theme, lang, active_modal_tab) = {
            let store = self.store.read(cx);
            (
                store.show_authenticity_modal,
                store.prefs.theme_colors(),
                store.prefs.lang,
                store.authenticity_modal_tab,
            )
        };

        let active = is_open.then_some(active_modal_tab);
        if active != Some(AuthenticityModalTab::RegionImpact) {
            self.leave_impact_view();
        }
        if active != Some(AuthenticityModalTab::Selection) {
            self.leave_selection();
        }
        if active != Some(AuthenticityModalTab::Batch) {
            self.leave_batch();
        }
        if active != Some(AuthenticityModalTab::Calibration) {
            self.leave_calibration();
        }
        if active != Some(AuthenticityModalTab::Stability) {
            self.stability = Default::default();
        }
        if active != Some(AuthenticityModalTab::Consensus) {
            self.leave_consensus();
        }
        if !is_open {
            self.word.note = None;
            self.clear_exif_cache_to_stale();
            self.drain_stale_images(window);
            return div().into_any_element();
        }

        // Release any stale GPU textures before syncing cache.
        self.drain_stale_images(window);

        // Lazily populate or refresh the active tab's authenticity report if missing or stale.
        let batch_open = active_modal_tab == AuthenticityModalTab::Batch;
        let needs_ensure = !batch_open && {
            let store = self.store.read(cx);
            store.active_tab().is_some_and(|tab| {
                let has_decoded = tab.mod_decode.is_some();
                !tab.authenticity_cache.as_ref().is_some_and(|c| {
                    c.revision == tab.content_revision && (!has_decoded || c.has_decoded_image)
                })
            })
        };
        if needs_ensure {
            self.store.update(cx, |store, _| {
                let _ = store.ensure_authenticity_report();
            });
        }

        // Snapshot active document metadata, AuthenticityReport & live ensemble state.
        let (snapshot, ensemble_status) = {
            let store = self.store.read(cx);
            let snap = store.active_tab().filter(|_| !batch_open).map(|tab| {
                let file_name = tab
                    .file_context
                    .file_name
                    .clone()
                    .unwrap_or_else(|| tab.title.clone());
                let report = tab.authenticity_cache.as_ref().map(|c| c.report.clone());
                (tab.id, tab.content_revision, file_name, report)
            });
            let (running, progress_text, error_text) = store
                .active_tab()
                .and_then(|tab| tab.authenticity_cache.as_ref())
                .map(|c| {
                    (
                        c.ensemble_running,
                        c.ensemble_progress_text.clone(),
                        c.ensemble_error.clone(),
                    )
                })
                .unwrap_or((false, None, None));
            let status = EnsembleModalStatus {
                running,
                progress_text,
                error_text,
                download_state: store.prefs.ai_model_download_state.clone(),
            };
            (snap, status)
        };

        if let Some((tab_id, content_rev, _, ref report_opt)) = snapshot {
            if active_modal_tab != self.last_modal_tab
                || self.last_doc_tab_id != Some(tab_id)
                || self.last_doc_revision != content_rev
            {
                if active_modal_tab != self.last_modal_tab || self.last_doc_tab_id != Some(tab_id) {
                    self.body_scroll_handle.set_offset(point(px(0.0), px(0.0)));
                }
                self.last_modal_tab = active_modal_tab;
                self.last_doc_tab_id = Some(tab_id);
                self.last_doc_revision = content_rev;
            }

            self.sync_exif_preview_cache(
                tab_id,
                content_rev,
                active_modal_tab,
                report_opt.as_ref().and_then(|r| r.exif_thumbnail.as_ref()),
                cx,
            );
        } else {
            self.clear_exif_cache_to_stale();
            self.last_doc_tab_id = None;
        }

        // Immediately drop any textures replaced during cache sync.
        self.drain_stale_images(window);

        let viewport_h = f32::from(window.viewport_size().height);
        let modal_h = clamp_modal_height(viewport_h);

        let (file_name, report_opt) = match snapshot {
            Some((_, _, name, rep)) => (name, rep),
            None => (String::new(), None),
        };
        let contradiction_count = report_opt
            .as_ref()
            .map_or(0, |r| r.contradictions.len());

        let header = self.render_header(&file_name, report_opt.as_ref(), lang, &theme, cx);
        let sub_header = self.render_sub_header(
            active_modal_tab,
            contradiction_count,
            lang,
            &theme,
            cx,
        );

        let body_inner = if batch_open {
            self.render_batch(lang, &theme, window, cx)
        } else if let Some(report) = report_opt.as_ref() {
            match active_modal_tab {
                AuthenticityModalTab::Batch => unreachable!(),
                AuthenticityModalTab::Explanation => self.render_explanation(report, &ensemble_status, lang, &theme, cx),
                AuthenticityModalTab::Selection => self.render_selection(report, lang, &theme, window, cx),
                AuthenticityModalTab::Stability => self.render_stability(lang, &theme, cx),
                AuthenticityModalTab::Consensus => self.render_consensus(report, lang, &theme, window, cx),
                AuthenticityModalTab::Calibration => self.render_calibration(report, lang, &theme, window, cx),
                AuthenticityModalTab::ChainAndTimeline => {
                    Self::render_tab_chain_and_timeline(report, lang, &theme)
                }
                AuthenticityModalTab::ContradictionsAndTamper => self
                    .render_tab_contradictions_and_tamper(
                        report,
                        &ensemble_status,
                        lang,
                        &theme,
                        cx,
                    ),
                AuthenticityModalTab::MetadataAndC2pa => {
                    self.render_tab_metadata_and_c2pa(report, lang, &theme)
                }
                AuthenticityModalTab::RegionImpact => {
                    self.render_region_impact(lang, &theme, window, cx)
                }
            }
        } else {
            div()
                .w_full()
                .py(px(64.0))
                .rounded(px(RADIUS_SUBCARD))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border)
                .flex()
                .flex_col()
                .items_center()
                .justify_center()
                .gap(px(8.0))
                .child(icon(IconName::Shield, 24.0, theme.text_muted))
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_xs()
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "请先打开一张图像文件以启动八维真伪取证与溯源分析。",
                            "Open an image document to run 8-pillar authenticity and provenance forensics.",
                        )),
                )
        };

        let body = div()
            .id("authenticity-modal-body-scroll")
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_y_scroll()
            .track_scroll(&self.body_scroll_handle)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .w_full()
                    .px(px(18.0))
                    .py(px(14.0))
                    .child(self.render_word_export(batch_open, lang, &theme, cx))
                    .child(body_inner),
            );

        let backdrop_bg = if theme.is_dark {
            hexa_hsla(0x0206_17B8)
        } else {
            hexa_hsla(0x0F17_2A59)
        };

        let modal_card = div()
            .id("authenticity-modal-card")
            .w(px(MODAL_WIDTH))
            .max_w_full()
            .h(px(modal_h))
            .rounded(px(RADIUS_CARD))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .shadow(theme.floating_shadow())
            .flex()
            .flex_col()
            .overflow_hidden()
            .occlude()
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(header)
            .child(sub_header)
            .child(body);

        div()
            .id("authenticity-modal-backdrop")
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .p(px(16.0))
            .bg(backdrop_bg)
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_modal(cx);
                }),
            )
            .child(modal_card)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_modal_height_fits_default_1440x810_viewport_without_clipping() {
        assert_eq!(clamp_modal_height(810.0), 700.0);
        assert_eq!(clamp_modal_height(720.0), 656.0);
        assert_eq!(clamp_modal_height(400.0), MODAL_MIN_HEIGHT);
        assert_eq!(clamp_modal_height(0.0), MODAL_MAX_HEIGHT);
    }

    #[test]
    fn truncate_and_hex_short_format_cleanly() {
        assert_eq!(truncate_display_label("photo.png", 16), "photo.png");
        assert_eq!(
            truncate_display_label("very_long_forensic_sample_filename.jpg", 12),
            "very_long..."
        );
        assert_eq!(
            format_hex_short("0123456789abcdef0123456789abcdef", 15),
            "012345...abcdef"
        );
        assert_eq!(format_hex_short("abcd", 15), "abcd");
    }

    #[test]
    fn format_gps_coord_handles_explicit_and_signed_hemispheres() {
        assert_eq!(
            format_gps_coord(31.230416, Some("N"), "N", "S"),
            "31.23042° N"
        );
        assert_eq!(format_gps_coord(-122.4194, None, "E", "W"), "122.41940° W");
    }

    #[test]
    fn ensemble_recommendation_palettes_and_tags_cover_all_kinds() {
        let light = ThemeColors::light();
        let dark = ThemeColors::dark();
        let kinds = [
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint,
            EnsembleRecommendationKind::FullImageAiGenerated,
            EnsembleRecommendationKind::ModelDisagreementReview,
            EnsembleRecommendationKind::Inconclusive,
            EnsembleRecommendationKind::SuspiciousSynthetic,
            EnsembleRecommendationKind::ConsistentAuthentic,
        ];
        for kind in kinds {
            let (l_bg, l_fg, l_icon) = ensemble_recommendation_palette(kind, &light);
            let (d_bg, d_fg, d_icon) = ensemble_recommendation_palette(kind, &dark);
            assert_ne!(l_bg, l_fg);
            assert_ne!(d_bg, d_fg);
            assert_eq!(l_icon, d_icon);

            for lang in [Lang::Zh, Lang::En] {
                let tag = ensemble_recommendation_short_tag(kind, lang);
                assert!(!tag.is_empty());
                assert!(!tag.contains('!'));
                assert!(!tag.contains('！'));
            }
        }
    }

    #[test]
    fn ensemble_prob_and_delta_palettes_follow_risk_thresholds() {
        let light = ThemeColors::light();
        assert_eq!(prob_risk_palette(0.15, &light), (light.teal_soft, light.teal));
        assert_eq!(
            prob_risk_palette(0.40, &light),
            (light.warning_soft, light.warning)
        );
        assert_eq!(
            prob_risk_palette(0.65, &light),
            (light.danger_soft, light.danger)
        );
        assert_eq!(prob_risk_palette(f32::NAN, &light), (light.teal_soft, light.teal));

        assert_eq!(
            delta_risk_palette(0.10, &light),
            (light.slate_badge_bg, light.text_secondary)
        );
        assert_eq!(
            delta_risk_palette(0.25, &light),
            (light.warning_soft, light.warning)
        );
        assert_eq!(
            delta_risk_palette(0.45, &light),
            (light.danger_soft, light.danger)
        );
    }

    #[test]
    fn ensemble_formatters_and_face_peak_handle_edge_cases_cleanly() {
        assert_eq!(format_prob_pct(0.924), "92%");
        assert_eq!(format_prob_pct(-0.2), "0%");
        assert_eq!(format_prob_pct(1.5), "100%");
        assert_eq!(format_prob_pct(f32::NAN), "0%");

        assert_eq!(format_signed_delta_pct(0.0), "0%");
        assert_eq!(format_signed_delta_pct(0.004), "0%");
        assert_eq!(format_signed_delta_pct(0.68), "+68%");

        let tc = ThreeClassProbs {
            artificial: 0.05,
            deepfake: 0.87,
            real: 0.08,
        };
        assert_eq!(
            format_three_class_inline(tc, Lang::Zh),
            "纯AI 5% / 换脸 87% / 实拍 8%"
        );
        assert_eq!(
            format_three_class_inline(tc, Lang::En),
            "AI 5% / Swap 87% / Real 8%"
        );

        let face = DetectedFaceRegion {
            x: 120,
            y: 84,
            width: 180,
            height: 210,
            detect_score: 0.96,
            best_fake_prob: 0.92,
            mean_fake_prob: 0.78,
            top_model_name: "Deepfake v2".to_string(),
        };
        assert_eq!(
            format_face_chip_label(1, &face, Lang::Zh),
            "人脸 #1 (120,84 180×210) · 最高疑似 92% · Deepfake v2"
        );
        assert_eq!(
            format_face_chip_label(1, &face, Lang::En),
            "Face #1 (120,84 180×210) · Peak 92% · Deepfake v2"
        );

        assert_eq!(sanitize_ui_copy("异常警告！请复核!"), "异常警告。请复核.");

        let entry = lovely_png_core::build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake v2",
            ModelSpecialty::FaceDeepfake,
            0.73,
            Some(0.92),
            0.92,
            0.05,
            None,
            Some(tc),
            4,
            185,
        );
        let ens = lovely_png_core::summarize_neural_ensemble(
            vec![entry],
            vec![face],
            Vec::new(),
            true,
        );
        assert_eq!(compute_face_peak_prob(&ens), Some(0.92));

        let empty_ens =
            lovely_png_core::summarize_neural_ensemble(Vec::new(), Vec::new(), Vec::new(), false);
        assert_eq!(compute_face_peak_prob(&empty_ens), None);
    }

    #[test]
    fn compute_face_peak_prob_ignores_legacy_diffusion_outlier_when_non_legacy_present() {
        let face = DetectedFaceRegion {
            x: 227,
            y: 93,
            width: 30,
            height: 39,
            detect_score: 0.95,
            best_fake_prob: 0.67,
            mean_fake_prob: 0.42,
            top_model_name: "Deepfake Detector v2".to_string(),
        };
        let deepfake = lovely_png_core::build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake Detector v2",
            ModelSpecialty::FaceDeepfake,
            0.35,
            Some(0.67),
            0.67,
            0.32,
            None,
            None,
            4,
            180,
        );
        let forensics = lovely_png_core::build_per_model_ensemble_entry(
            "comm_forensics_int8",
            "CommunityForensics CVPR25",
            ModelSpecialty::CrossGeneratorForensics,
            0.02,
            Some(0.05),
            0.05,
            0.02,
            None,
            None,
            4,
            210,
        );
        let smogy_outlier = lovely_png_core::build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY Legacy Diffusion",
            ModelSpecialty::LegacyDiffusion,
            1.0,
            Some(1.0),
            1.0,
            1.0,
            None,
            None,
            4,
            140,
        );

        // With non-legacy entries present, flat-100% LegacyDiffusion must not hijack face peak.
        let ens_multi = lovely_png_core::summarize_neural_ensemble(
            vec![deepfake.clone(), forensics, smogy_outlier.clone()],
            vec![face.clone()],
            Vec::new(),
            true,
        );
        let peak_multi = compute_face_peak_prob(&ens_multi).expect("face peak should exist");
        assert!((peak_multi - 0.67).abs() < 1e-6, "got {peak_multi}");
        assert_eq!(format_prob_pct(peak_multi), "67%");

        // Even with just 1 non-legacy entry + 1 flat-100% LegacyDiffusion outlier, peak stays 67%.
        let ens_pair = lovely_png_core::summarize_neural_ensemble(
            vec![deepfake, smogy_outlier],
            vec![face],
            Vec::new(),
            true,
        );
        let peak_pair = compute_face_peak_prob(&ens_pair).expect("face peak should exist");
        assert!((peak_pair - 0.67).abs() < 1e-6, "got {peak_pair}");
        assert_eq!(format_prob_pct(peak_pair), "67%");

        // Fallback: when ONLY LegacyDiffusion models ran, its face_max_prob is still used.
        let legacy_only_entry = lovely_png_core::build_per_model_ensemble_entry(
            "smogy_int8",
            "SMOGY Legacy Diffusion",
            ModelSpecialty::LegacyDiffusion,
            0.84,
            Some(0.84),
            0.84,
            0.80,
            None,
            None,
            4,
            140,
        );
        let ens_legacy_only = lovely_png_core::summarize_neural_ensemble(
            vec![legacy_only_entry],
            Vec::new(),
            Vec::new(),
            true,
        );
        let peak_legacy = compute_face_peak_prob(&ens_legacy_only).expect("fallback face peak");
        assert!((peak_legacy - 0.84).abs() < 1e-6, "got {peak_legacy}");
        assert_eq!(format_prob_pct(peak_legacy), "84%");
    }
}
