use std::cell::RefCell;
use std::collections::HashSet;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::prelude::*;
use gpui::{
    ClipboardItem, Context, Div, Entity, FontWeight, Hsla, MouseButton, Render, RenderImage,
    ScrollHandle, SharedString, Window, div, px, relative, rgb,
};
use lovely_png_core::apng::{self, ApngBlendOp, ApngDisposeOp, ApngFrameInfo};
use lovely_png_core::color_lab;
use lovely_png_core::forensics::{
    self, CustomLsbConfig, CustomLsbResult, DeepSearchCategory, DeepSearchFinding,
    DeepSearchReport, DeepSearchTarget, PixelStegoLocation, StegoBitSample, StegoProofStep,
    ZstegScanOrder,
};
use lovely_png_core::metadata;
use lovely_png_core::repair::{
    self, CandidateSource, DimensionCandidate, RepairActionLog, RepairDiagnosis, RepairIssueKind,
    SalvageMode,
};
use lovely_png_core::{
    ChunkId, ChunkType, ColorType, EditSafetyMode, IhdrInfo, PngChunk, PngDocument,
    ValidationIssue, ValidationSeverity, compute_crc, validate_document,
};

use crate::components::bento::{drawer_section, drawer_section_header, drawer_section_last};
use crate::components::{
    BentoTextInput, ButtonVariant, IconName, InlineSliderState, TextInputEvent, ToastLevel,
    bento_divider, chunk_tag_pill, color_swatch_chip, compact_button, compact_button_with_icon,
    icon, icon_label, key_value_row, pill_badge, render_checker_thumbnail, render_inline_slider,
    rgba_to_render_image, rounded_button, rounded_button_with_icon, segmented_pill_container,
    segmented_pill_item, status_dot,
};
use crate::i18n::{
    Lang, chunk_plain_desc, chunk_plain_name, color_type_label, filter_label, format_bytes, tr,
};
use crate::state::{
    ActiveStegoSpotlight, AppStore, CanvasOverlayMode, CompareMode, DocumentTab,
    DraggedPaletteEntry, ExpertInspectorTab, HoverPreviewEffect, LIVE_ALIGN_MAX_DIM,
    LiveDimensionAlign, ToolRailTab,
};
use crate::theme::{
    RADIUS_PILL, RADIUS_SUBCARD, ThemeColors, mono_font, ui_font_medium, ui_font_semibold,
};

const HEX_ROWS_PER_PAGE: usize = 32;
const HEX_BYTES_PER_PAGE: usize = HEX_ROWS_PER_PAGE * 16;

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

/// Computes current UTC `(year, month, day, hour, minute, second)` using Howard Hinnant's
/// civil-from-days algorithm (zero external crate dependencies, exact across all leap years).
fn utc_now_ymd_hms() -> (u16, u8, u8, u8, u8, u8) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hour = (sod / 3_600) as u8;
    let minute = ((sod % 3_600) / 60) as u8;
    let second = (sod % 60) as u8;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }).clamp(1970, 9999) as u16;
    (year, m as u8, d as u8, hour, minute, second)
}

/// Parses an offset entered in decimal (`24`) or hexadecimal (`0x18` / `0X18`).
fn parse_offset_input(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return Some(0);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        usize::from_str_radix(hex.trim(), 16).ok()
    } else {
        s.parse::<usize>().ok()
    }
}

fn format_rgb_hex(c: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2])
}

fn rgb_to_hsla(c: [u8; 3]) -> Hsla {
    let hex = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
    rgb(hex).into()
}

fn filter_hsla(filter: u8) -> Hsla {
    rgb_to_hsla(forensics::filter_color_rgb(filter))
}

fn ascii_snippet(data: &[u8], max_bytes: usize) -> String {
    if data.is_empty() {
        return String::new();
    }
    let mut out: String = data
        .iter()
        .take(max_bytes)
        .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
        .collect();
    if data.len() > max_bytes {
        out.push_str(" ...");
    }
    out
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

/// Resolves the best `(ChunkId, chunk_tag, payload_relative_offset)` for a Deep Search Hex jump.
fn resolve_hex_jump_target(
    doc: &PngDocument,
    chunk_indices: &[usize],
    file_offset: Option<usize>,
) -> Option<(ChunkId, String, usize)> {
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
                return Some((chunk.id, chunk.chunk_type.display_string(), rel));
            }
        }
    }
    if let Some(&first_idx) = chunk_indices.first() {
        if let Some(chunk) = doc.chunks.get(first_idx) {
            return Some((chunk.id, chunk.chunk_type.display_string(), 0));
        }
    }
    if file_offset.is_some() {
        if let Some(chunk) = doc.chunks.last() {
            let rel = chunk.data.len().saturating_sub(1);
            return Some((chunk.id, chunk.chunk_type.display_string(), rel));
        }
    }
    None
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
        channel_order: [0, 1, 2, 3],
        channel_count: 4,
        scan_order: ZstegScanOrder::Xy,
        msb_first: true,
        invert: false,
        max_bytes: 2048,
    }
}

/// Parses a `bKGD` chunk payload into display RGB according to `IHDR` color type and bit depth.
fn parse_bkgd_rgb_direct(doc: &PngDocument, chunk: &PngChunk) -> Option<[u8; 3]> {
    let ihdr = doc.parse_ihdr();
    let d = &chunk.data;
    match ihdr.map(|h| (h.color_type, h.bit_depth)) {
        Some((ColorType::Indexed, _)) if !d.is_empty() => {
            let idx = d[0] as usize;
            let plte = doc.first_chunk(ChunkType::PLTE)?;
            let off = idx * 3;
            if off + 3 <= plte.data.len() {
                Some([plte.data[off], plte.data[off + 1], plte.data[off + 2]])
            } else {
                None
            }
        }
        Some((ColorType::Grayscale | ColorType::GrayscaleAlpha, depth)) if d.len() >= 2 => {
            let raw = u16::from_be_bytes([d[0], d[1]]);
            let g = match depth {
                16 => (raw >> 8) as u8,
                8 => (raw & 0xFF) as u8,
                4 => ((raw & 0x0F) * 17) as u8,
                2 => ((raw & 0x03) * 85) as u8,
                1 => {
                    if (raw & 0x01) != 0 {
                        255
                    } else {
                        0
                    }
                }
                _ => (raw & 0xFF) as u8,
            };
            Some([g, g, g])
        }
        Some((ColorType::Rgb | ColorType::Rgba, 16)) if d.len() >= 6 => {
            let r = (u16::from_be_bytes([d[0], d[1]]) >> 8) as u8;
            let g = (u16::from_be_bytes([d[2], d[3]]) >> 8) as u8;
            let b = (u16::from_be_bytes([d[4], d[5]]) >> 8) as u8;
            Some([r, g, b])
        }
        _ if d.len() >= 6 => {
            let r = (u16::from_be_bytes([d[0], d[1]]) & 0xFF) as u8;
            let g = (u16::from_be_bytes([d[2], d[3]]) & 0xFF) as u8;
            let b = (u16::from_be_bytes([d[4], d[5]]) & 0xFF) as u8;
            Some([r, g, b])
        }
        _ => None,
    }
}

fn parse_time_chunk_direct(chunk: &PngChunk) -> Option<(u16, u8, u8, u8, u8, u8)> {
    if chunk.data.len() != 7 {
        return None;
    }
    let year = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
    Some((
        year,
        chunk.data[2],
        chunk.data[3],
        chunk.data[4],
        chunk.data[5],
        chunk.data[6],
    ))
}

fn parse_fctl_direct(chunk: &PngChunk) -> Option<ApngFrameInfo> {
    let d = &chunk.data;
    if d.len() != 26 {
        return None;
    }
    Some(ApngFrameInfo {
        frame_index: 0,
        fctl_chunk_id: chunk.id,
        sequence_number: u32::from_be_bytes([d[0], d[1], d[2], d[3]]),
        width: u32::from_be_bytes([d[4], d[5], d[6], d[7]]),
        height: u32::from_be_bytes([d[8], d[9], d[10], d[11]]),
        x_offset: u32::from_be_bytes([d[12], d[13], d[14], d[15]]),
        y_offset: u32::from_be_bytes([d[16], d[17], d[18], d[19]]),
        delay_num: u16::from_be_bytes([d[20], d[21]]),
        delay_den: u16::from_be_bytes([d[22], d[23]]),
        dispose_op: ApngDisposeOp::from_u8(d[24]).unwrap_or(ApngDisposeOp::None),
        blend_op: ApngBlendOp::from_u8(d[25]).unwrap_or(ApngBlendOp::Source),
        uses_idat: false,
        data_chunk_ids: Vec::new(),
        payload_bytes: 0,
    })
}

fn insert_index_before_iend(doc: &PngDocument) -> usize {
    doc.chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IEND)
        .unwrap_or(doc.chunks.len())
}

fn srgb_intent_label(intent: u8, lang: Lang) -> &'static str {
    match intent {
        0 => tr(lang, "0 · 感知 (Perceptual)", "0 · Perceptual"),
        1 => tr(lang, "1 · 相对色度 (Relative)", "1 · Relative"),
        2 => tr(lang, "2 · 饱和度 (Saturation)", "2 · Saturation"),
        3 => tr(lang, "3 · 绝对色度 (Absolute)", "3 · Absolute"),
        _ => tr(lang, "未知意图", "Unknown Intent"),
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

struct PaletteDragPreview {
    entry: DraggedPaletteEntry,
    theme: ThemeColors,
}

impl Render for PaletteDragPreview {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .items_center()
            .gap(px(8.0))
            .px(px(10.0))
            .py(px(6.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(self.theme.card_bg)
            .border_1()
            .border_color(self.theme.accent)
            .shadow(self.theme.floating_shadow())
            .child(
                div()
                    .size(px(18.0))
                    .rounded(px(5.0))
                    .bg(rgb_to_hsla(self.entry.rgb))
                    .border_1()
                    .border_color(self.theme.border_strong),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_xs()
                    .text_color(self.theme.text_primary)
                    .child(format!(
                        "#{} {}",
                        self.entry.index,
                        format_rgb_hex(self.entry.rgb)
                    )),
            )
    }
}

/// Active sub-view inside Forensics Section 5 (Progressive Expert Chunk & Hex Patcher).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ExpertDetailSubTab {
    Structured,
    Hex,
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
    sel_id: Option<ChunkId>,
    is_text_chunk: bool,
    text_entry: Option<metadata::TextEntry>,
    overlay_bp: Option<(u8, u8)>,
    diag_issues: Option<Vec<ValidationIssue>>,
    deep_search_still_valid: Option<bool>,
    custom_lsb_needed: bool,
    custom_lsb_result: Option<CustomLsbResult>,
    repair_diag: Option<RepairDiagnosis>,
    live_align: Option<LiveDimensionAlign>,
}

/// Read-only snapshot extracted from `AppStore` during `ExpertInspectorView::render`.
struct RenderTabSnapshot {
    tab_id: u64,
    doc: PngDocument,
    selected_idx: Option<usize>,
    selected_chunk: Option<PngChunk>,
    selected_offset: usize,
    safety_mode: EditSafetyMode,
    overlay_mode: CanvasOverlayMode,
    apng_frame_index: usize,
    raw_filters: Vec<u8>,
    palette_indices: Option<Vec<u8>>,
    has_decoded_image: bool,
    has_raw_bytes: bool,
    live_align: Option<LiveDimensionAlign>,
    active_spotlight_id: Option<u64>,
}

// ===========================================================================
// ExpertInspectorView — V2 Single-Focus Deep Technical Drawer
// ===========================================================================

/// V2 Single-Focus Studio Drawer serving the two deep technical Icon Rail panels:
/// - `ToolRailTab::Repair`: 9-Engine (A–I) Smart PNG Repair Studio
/// - `ToolRailTab::Forensics`: Deep Forensics, Spec Diagnostics, and Progressive Expert
///   Chunk Inspector & 8-Byte Hex Patcher
pub struct ExpertInspectorView {
    store: Entity<AppStore>,
    repair_scroll_handle: ScrollHandle,
    forensics_scroll_handle: ScrollHandle,
    palette_scroll_handle: ScrollHandle,

    synced_text_key: Option<(u64, ChunkId, u64)>,
    synced_hex_chunk: Option<(u64, ChunkId)>,

    text_keyword_input: Entity<BentoTextInput>,
    text_body_input: Entity<BentoTextInput>,

    hex_page_offset: usize,
    hex_offset_input: Entity<BentoTextInput>,
    hex_bytes_input: Entity<BentoTextInput>,

    gamma_slider: InlineSliderState,
    gamma_drag_snapshot: Rc<RefCell<Option<PngDocument>>>,

    selected_palette_idx: Option<u8>,
    palette_remap_pixels: bool,
    pal_r_slider: InlineSliderState,
    pal_g_slider: InlineSliderState,
    pal_b_slider: InlineSliderState,
    pal_a_slider: InlineSliderState,
    pal_drag_snapshot: Rc<RefCell<Option<PngDocument>>>,

    bit_plane_channel: u8,
    bit_plane_bit: u8,

    cached_diag_key: Option<(u64, u64)>,
    cached_diag_issues: Vec<ValidationIssue>,

    // Unified Deep Search report cache keyed by `(tab_id, doc_fingerprint, has_decoded_image)`
    // so overlay/spotlight switches that bump `render_revision` never wipe findings.
    cached_deep_search_key: Option<(u64, u64, bool)>,
    cached_deep_search_seen_rev: Option<u64>,
    cached_deep_search: Option<DeepSearchReport>,
    expanded_proof_ids: HashSet<u64>,
    stride_noise_expanded: bool,

    // Collapsible Custom Bit-Mask Playground state
    custom_lsb_open: bool,
    custom_lsb_config: CustomLsbConfig,
    cached_custom_lsb_key: Option<(u64, u64, CustomLsbConfig)>,
    cached_custom_lsb_result: Option<CustomLsbResult>,

    // V2 collapsible sections & progressive expert sub-tab state
    align_expanded: bool,
    expert_section_open: bool,
    last_prefs_expert_open: bool,
    last_inspector_tab: ExpertInspectorTab,
    expert_sub_tab: ExpertDetailSubTab,

    // Repair Studio VRAM-safe thumbnail caches
    repair_cache: Option<RepairLabCache>,
    repair_stale_images: Vec<Arc<RenderImage>>,
    last_repair_actions: Vec<RepairActionLog>,
    last_repair_actions_tab: Option<u64>,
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

        let (init_expert_open, init_insp_tab) = {
            let s = store.read(cx);
            (s.prefs.expert_details_open, s.prefs.expert_inspector_tab)
        };
        let init_sub_tab = match init_insp_tab {
            ExpertInspectorTab::Hex => ExpertDetailSubTab::Hex,
            _ => ExpertDetailSubTab::Structured,
        };

        let text_keyword_input = cx.new(|cx| {
            BentoTextInput::new(cx).with_placeholder("Keyword (Comment, Author, parameters)")
        });
        let text_body_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_multiline(true)
                .with_placeholder("Text payload...")
        });
        let hex_offset_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_value("0x0")
                .with_placeholder("0x0")
        });
        let hex_bytes_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("FF 00 80")
        });

        cx.subscribe(&hex_bytes_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submitted(_)) {
                this.apply_hex_patch(true, cx);
            }
        })
        .detach();

        Self {
            store,
            repair_scroll_handle: ScrollHandle::new(),
            forensics_scroll_handle: ScrollHandle::new(),
            palette_scroll_handle: ScrollHandle::new(),

            synced_text_key: None,
            synced_hex_chunk: None,

            text_keyword_input,
            text_body_input,

            hex_page_offset: 0,
            hex_offset_input,
            hex_bytes_input,

            gamma_slider: InlineSliderState::new(),
            gamma_drag_snapshot: Rc::new(RefCell::new(None)),

            selected_palette_idx: Some(0),
            palette_remap_pixels: false,
            pal_r_slider: InlineSliderState::new(),
            pal_g_slider: InlineSliderState::new(),
            pal_b_slider: InlineSliderState::new(),
            pal_a_slider: InlineSliderState::new(),
            pal_drag_snapshot: Rc::new(RefCell::new(None)),

            bit_plane_channel: 0,
            bit_plane_bit: 0,

            cached_diag_key: None,
            cached_diag_issues: Vec::new(),

            cached_deep_search_key: None,
            cached_deep_search_seen_rev: None,
            cached_deep_search: None,
            expanded_proof_ids: HashSet::new(),
            stride_noise_expanded: false,

            custom_lsb_open: false,
            custom_lsb_config: default_custom_lsb_config(),
            cached_custom_lsb_key: None,
            cached_custom_lsb_result: None,

            align_expanded: false,
            expert_section_open: init_expert_open,
            last_prefs_expert_open: init_expert_open,
            last_inspector_tab: init_insp_tab,
            expert_sub_tab: init_sub_tab,

            repair_cache: None,
            repair_stale_images: Vec::new(),
            last_repair_actions: Vec::new(),
            last_repair_actions_tab: None,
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

    /// Synchronizes input buffers, progressive expert flags, and VRAM-safe caches with the active tab.
    fn sync_state_with_active_tab(
        &mut self,
        theme: ThemeColors,
        active_rail_tab: ToolRailTab,
        expert_details_open: bool,
        inspector_tab: ExpertInspectorTab,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if expert_details_open != self.last_prefs_expert_open {
            self.last_prefs_expert_open = expert_details_open;
            self.expert_section_open = expert_details_open;
        }
        if inspector_tab != self.last_inspector_tab {
            self.last_inspector_tab = inspector_tab;
            match inspector_tab {
                ExpertInspectorTab::Hex => {
                    self.expert_section_open = true;
                    self.expert_sub_tab = ExpertDetailSubTab::Hex;
                }
                ExpertInspectorTab::Structured => {
                    self.expert_sub_tab = ExpertDetailSubTab::Structured;
                }
                _ => {}
            }
        }

        self.text_keyword_input
            .update(cx, |inp, _| inp.set_theme(theme));
        self.text_body_input
            .update(cx, |inp, _| inp.set_theme(theme));
        self.hex_offset_input
            .update(cx, |inp, _| inp.set_theme(theme));
        self.hex_bytes_input
            .update(cx, |inp, _| inp.set_theme(theme));

        let is_repair = active_rail_tab == ToolRailTab::Repair;

        let sync_info = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                let sel_chunk = tab.selected_chunk().cloned();
                let is_text_chunk = sel_chunk.as_ref().is_some_and(|c| {
                    matches!(c.chunk_type, ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT)
                });
                let text_entry = if is_text_chunk {
                    sel_chunk.as_ref().and_then(|c| {
                        metadata::extract_text_entries(&tab.doc)
                            .into_iter()
                            .find(|e| e.chunk_id == c.id)
                    })
                } else {
                    None
                };
                let overlay_bp = match tab.overlay_mode {
                    CanvasOverlayMode::BitPlane { channel, bit } => Some((channel, bit)),
                    _ => None,
                };
                let diag_needed = self.cached_diag_key != Some((tab.id, tab.render_revision));
                let diag_issues = if diag_needed {
                    Some(validate_document(&tab.doc))
                } else {
                    None
                };
                let deep_search_still_valid = self.cached_deep_search_key.map(|(cid, cfp, cdec)| {
                    if cid != tab.id {
                        false
                    } else if self.cached_deep_search_seen_rev == Some(tab.render_revision) {
                        true
                    } else {
                        let cur_fp = deep_search_doc_fingerprint(&tab.doc);
                        let cur_dec = tab.mod_decode.is_some();
                        cur_fp == cfp && cur_dec == cdec
                    }
                });
                let custom_lsb_needed = !is_repair
                    && self.custom_lsb_open
                    && self.cached_custom_lsb_key.as_ref().is_none_or(|(id, r, cfg)| {
                        *id != tab.id || *r != tab.render_revision || cfg != &self.custom_lsb_config
                    });
                let custom_lsb_result = if custom_lsb_needed {
                    tab.mod_decode
                        .as_ref()
                        .map(|d| forensics::extract_custom_lsb(&d.image, &self.custom_lsb_config))
                } else {
                    None
                };
                let repair_needed = self.repair_cache.as_ref().is_none_or(|c| {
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
                    sel_id: sel_chunk.map(|c| c.id),
                    is_text_chunk,
                    text_entry,
                    overlay_bp,
                    diag_issues,
                    deep_search_still_valid,
                    custom_lsb_needed,
                    custom_lsb_result,
                    repair_diag,
                    live_align: tab.live_align,
                }
            })
        };

        let Some(ActiveTabSyncSnapshot {
            tab_id,
            rev,
            sel_id,
            is_text_chunk,
            text_entry,
            overlay_bp,
            diag_issues,
            deep_search_still_valid,
            custom_lsb_needed,
            custom_lsb_result,
            repair_diag,
            live_align,
        }) = sync_info
        else {
            self.clear_repair_cache();
            self.last_repair_actions.clear();
            self.last_repair_actions_tab = None;
            self.align_synced_key = None;
            self.cached_deep_search_key = None;
            self.cached_deep_search_seen_rev = None;
            self.cached_deep_search = None;
            self.expanded_proof_ids.clear();
            self.stride_noise_expanded = false;
            self.cached_custom_lsb_key = None;
            self.cached_custom_lsb_result = None;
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

        if let Some(result) = custom_lsb_result {
            self.cached_custom_lsb_key = Some((tab_id, rev, self.custom_lsb_config.clone()));
            self.cached_custom_lsb_result = Some(result);
        } else if custom_lsb_needed {
            self.cached_custom_lsb_result = None;
        }

        match deep_search_still_valid {
            Some(true) => {
                self.cached_deep_search_seen_rev = Some(rev);
            }
            Some(false) => {
                self.cached_deep_search_key = None;
                self.cached_deep_search_seen_rev = None;
                self.cached_deep_search = None;
                self.expanded_proof_ids.clear();
                self.stride_noise_expanded = false;
            }
            None => {}
        }

        if self.last_repair_actions_tab != Some(tab_id) {
            self.last_repair_actions.clear();
            self.last_repair_actions_tab = Some(tab_id);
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

        if let Some(cid) = sel_id {
            if self.synced_hex_chunk != Some((tab_id, cid)) {
                self.synced_hex_chunk = Some((tab_id, cid));
                self.hex_page_offset = 0;
            }
            if is_text_chunk {
                let text_key = (tab_id, cid, rev);
                if self.synced_text_key != Some(text_key) {
                    self.synced_text_key = Some(text_key);
                    let (kw, body) = match text_entry {
                        Some(entry) => (entry.keyword, entry.text),
                        None => (String::new(), String::new()),
                    };
                    self.text_keyword_input
                        .update(cx, |inp, cx| inp.set_value(kw, cx));
                    self.text_body_input
                        .update(cx, |inp, cx| inp.set_value(body, cx));
                }
            }
        }

        self.drain_repair_stale_images(window);
    }

    // -----------------------------------------------------------------------
    // Actions: Hex Patcher, Trailing Data, Bit-Plane, Chunk Stepper
    // -----------------------------------------------------------------------

    fn step_selected_chunk(&mut self, delta: isize, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let len = tab.doc.chunks.len();
            if len == 0 {
                return;
            }
            let cur = tab
                .selected_chunk_id
                .and_then(|id| tab.doc.chunk_index_by_id(id))
                .unwrap_or(0);
            let next = ((cur as isize + delta).rem_euclid(len as isize)) as usize;
            tab.selected_chunk_id = Some(tab.doc.chunks[next].id);
            cx.notify();
        });
    }

    fn switch_expert_sub_tab(&mut self, sub: ExpertDetailSubTab, cx: &mut Context<Self>) {
        self.expert_sub_tab = sub;
        let insp = match sub {
            ExpertDetailSubTab::Structured => ExpertInspectorTab::Structured,
            ExpertDetailSubTab::Hex => ExpertInspectorTab::Hex,
        };
        self.last_inspector_tab = insp;
        self.store.update(cx, |store, cx| {
            store.prefs.expert_inspector_tab = insp;
            cx.notify();
        });
        cx.notify();
    }

    fn apply_hex_patch(&mut self, recalc_crc: bool, cx: &mut Context<Self>) {
        let off_raw = self.hex_offset_input.read(cx).value().to_string();
        let bytes_raw = self.hex_bytes_input.read(cx).value().to_string();

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(offset) = parse_offset_input(&off_raw) else {
                store.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        lang,
                        "偏移量格式无效（支持十进制或 0x 十六进制）",
                        "Invalid byte offset (use decimal or 0x hex)",
                    ),
                );
                cx.notify();
                return;
            };

            let patch = match forensics::parse_hex_patch(&bytes_raw) {
                Ok(p) if !p.is_empty() => p,
                Ok(_) => {
                    store.prefs.show_toast(
                        ToastLevel::Warning,
                        tr(lang, "请输入要写入的十六进制字节", "Enter hex bytes to patch"),
                    );
                    cx.notify();
                    return;
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("十六进制解析失败：{err}"),
                            Lang::En => format!("Hex parse error: {err}"),
                        },
                    );
                    cx.notify();
                    return;
                }
            };

            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let Some(chunk) = tab.selected_chunk().cloned() else {
                return;
            };
            if offset > chunk.data.len() {
                store.prefs.show_toast(
                    ToastLevel::Error,
                    match lang {
                        Lang::Zh => format!(
                            "偏移量 0x{offset:X} 超出数据块长度（当前 {} B）",
                            chunk.data.len()
                        ),
                        Lang::En => format!(
                            "Offset 0x{offset:X} exceeds chunk length ({} B)",
                            chunk.data.len()
                        ),
                    },
                );
                cx.notify();
                return;
            }

            let mut new_data = chunk.data.clone();
            let end = offset.saturating_add(patch.len());
            if end > new_data.len() {
                new_data.resize(end, 0);
            }
            new_data[offset..end].copy_from_slice(&patch);

            let mut new_doc = tab.doc.clone();
            if new_doc
                .replace_chunk_data(chunk.id, new_data, recalc_crc)
                .is_ok()
            {
                let tag = chunk.chunk_type.display_string();
                let label = match lang {
                    Lang::Zh => format!("Hex 写入 {tag} @0x{offset:X} ({} B)", patch.len()),
                    Lang::En => format!("Hex patch {tag} @0x{offset:X} ({} B)", patch.len()),
                };
                tab.push_edit(label, new_doc);
                let (level, msg) = if recalc_crc {
                    (
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => format!(
                                "已写入 {} 字节到 {tag} @0x{offset:X} 并重算 CRC",
                                patch.len()
                            ),
                            Lang::En => format!(
                                "Patched {} bytes in {tag} @0x{offset:X} with fresh CRC",
                                patch.len()
                            ),
                        },
                    )
                } else {
                    (
                        ToastLevel::Warning,
                        match lang {
                            Lang::Zh => format!(
                                "已原始写入 {} 字节到 {tag} @0x{offset:X}（保留旧 CRC）",
                                patch.len()
                            ),
                            Lang::En => format!(
                                "Raw-patched {} bytes in {tag} @0x{offset:X} (old CRC kept)",
                                patch.len()
                            ),
                        },
                    )
                };
                store.prefs.show_toast(level, msg);
                cx.notify();
            }
        });
    }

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

    fn activate_bit_plane(&mut self, channel: u8, bit: u8, cx: &mut Context<Self>) {
        self.bit_plane_channel = channel;
        self.bit_plane_bit = bit.min(7);
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_stego_spotlight();
                tab.overlay_mode = CanvasOverlayMode::BitPlane {
                    channel,
                    bit: bit.min(7),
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
                    rfd::FileDialog::new()
                        .set_title(dialog_title)
                        .set_file_name(&suggested)
                        .save_file()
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
        let target: Option<(u64, ChunkId, String, usize)> = {
            let store = self.store.read(cx);
            store.active_tab().and_then(|tab| {
                resolve_hex_jump_target(&tab.doc, chunk_indices, file_offset)
                    .map(|(cid, tag, rel)| (tab.id, cid, tag, rel))
            })
        };

        let Some((tab_id, chunk_id, chunk_tag, rel_off)) = target else {
            return;
        };

        let page_off = (rel_off / HEX_BYTES_PER_PAGE) * HEX_BYTES_PER_PAGE;
        self.synced_hex_chunk = Some((tab_id, chunk_id));
        self.hex_page_offset = page_off;
        self.expert_section_open = true;
        self.expert_sub_tab = ExpertDetailSubTab::Hex;
        self.last_inspector_tab = ExpertInspectorTab::Hex;
        self.hex_offset_input
            .update(cx, |inp, cx| inp.set_value(format!("0x{rel_off:X}"), cx));

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            store.prefs.expert_inspector_tab = ExpertInspectorTab::Hex;
            if let Some(tab) = store.active_tab_mut() {
                tab.selected_chunk_id = Some(chunk_id);
            }
            let msg = match (lang, file_offset) {
                (Lang::Zh, Some(fo)) => format!(
                    "已定位至 {chunk_tag} 载荷 @0x{rel_off:X}（文件偏移 0x{fo:04X}），已展开底部 Hex 补丁器"
                ),
                (Lang::En, Some(fo)) => format!(
                    "Jumped to {chunk_tag} @0x{rel_off:X} (offset 0x{fo:04X}) in Hex Patcher below"
                ),
                (Lang::Zh, None) => {
                    format!("已定位至 {chunk_tag}，已展开底部 Hex 补丁器")
                }
                (Lang::En, None) => format!("Jumped to {chunk_tag} in Hex Patcher below"),
            };
            store.prefs.show_toast(ToastLevel::Info, msg);
            cx.notify();
        });
        cx.notify();
    }

    /// Runs the unified Deep Search engine across all 6 forensic axes, caches the report for
    /// `(tab_id, rev)`, and immediately auto-spotlights Finding #1 on the main canvas.
    fn run_deep_search_action(&mut self, cx: &mut Context<Self>) {
        let input = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                (
                    tab.id,
                    tab.render_revision,
                    tab.doc.clone(),
                    tab.mod_decode.as_ref().map(|d| d.image.clone()),
                )
            })
        };

        let Some((tab_id, rev, doc, decoded)) = input else {
            return;
        };

        let doc_fp = deep_search_doc_fingerprint(&doc);
        let has_decoded = decoded.is_some();
        let report = forensics::run_deep_search(&doc, decoded.as_ref());
        let found_count = report.findings.len();
        let first_finding = report.findings.first().cloned();

        let mut post_rev = rev;
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(ref first) = first_finding {
                if let Some(tab) = s.active_tab_mut() {
                    tab.set_stego_spotlight(ActiveStegoSpotlight::from_finding(first));
                    post_rev = tab.render_revision;
                }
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
                if let Some(tab) = s.active_tab_mut() {
                    tab.clear_stego_spotlight();
                    post_rev = tab.render_revision;
                }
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

        self.cached_deep_search_key = Some((tab_id, doc_fp, has_decoded));
        self.cached_deep_search_seen_rev = Some(post_rev);
        self.cached_deep_search = Some(report);
        self.expanded_proof_ids.clear();
        self.stride_noise_expanded = false;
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
        if !self.expanded_proof_ids.remove(&finding_id) {
            self.expanded_proof_ids.insert(finding_id);
        }
        cx.notify();
    }

    fn load_location_into_custom_lsb(
        &mut self,
        loc: &PixelStegoLocation,
        cx: &mut Context<Self>,
    ) {
        let cfg = loc.to_custom_lsb_config();
        self.custom_lsb_config = cfg.clone();
        self.custom_lsb_open = true;
        self.cached_custom_lsb_key = None;

        // Warm the custom LSB extraction cache immediately so the playground renders live output right away.
        let extracted = {
            let store = self.store.read(cx);
            store.active_tab().and_then(|tab| {
                tab.mod_decode.as_ref().map(|dec| {
                    (
                        tab.id,
                        tab.render_revision,
                        forensics::extract_custom_lsb(&dec.image, &cfg),
                    )
                })
            })
        };
        if let Some((tab_id, rev, result)) = extracted {
            self.cached_custom_lsb_key = Some((tab_id, rev, cfg));
            self.cached_custom_lsb_result = Some(result);
        } else {
            self.cached_custom_lsb_result = None;
        }

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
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
        if channel < 4 && bit < 8 {
            self.custom_lsb_config.channel_masks[channel] ^= 1u8 << bit;
            self.cached_custom_lsb_key = None;
            cx.notify();
        }
    }

    fn set_custom_lsb_order(&mut self, order: ZstegScanOrder, cx: &mut Context<Self>) {
        if self.custom_lsb_config.scan_order != order {
            self.custom_lsb_config.scan_order = order;
            self.cached_custom_lsb_key = None;
            cx.notify();
        }
    }

    fn set_custom_lsb_msb(&mut self, msb_first: bool, cx: &mut Context<Self>) {
        if self.custom_lsb_config.msb_first != msb_first {
            self.custom_lsb_config.msb_first = msb_first;
            self.cached_custom_lsb_key = None;
            cx.notify();
        }
    }

    fn toggle_custom_lsb_invert(&mut self, cx: &mut Context<Self>) {
        self.custom_lsb_config.invert = !self.custom_lsb_config.invert;
        self.cached_custom_lsb_key = None;
        cx.notify();
    }

    fn reset_custom_lsb_config(&mut self, cx: &mut Context<Self>) {
        self.custom_lsb_config = default_custom_lsb_config();
        self.cached_custom_lsb_key = None;
        cx.notify();
    }

    // -----------------------------------------------------------------------
    // Repair Engines A–I Actions
    // -----------------------------------------------------------------------

    fn run_auto_repair(&mut self, cx: &mut Context<Self>) {
        let mut recorded_actions: Option<(u64, Vec<RepairActionLog>)> = None;

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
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
                        recorded_actions = Some((tab_id, res.actions));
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
                            recorded_actions = Some((tab_id, res.actions));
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

        if let Some((tab_id, actions)) = recorded_actions {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = actions;
            cx.notify();
        }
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
        let mut logged: Option<(u64, RepairActionLog)> = None;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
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
                    logged = Some((
                        tab_id,
                        RepairActionLog {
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
                        },
                    ));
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

        if let Some((tab_id, entry)) = logged {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = vec![entry];
            cx.notify();
        }
    }

    fn apply_manual_dimensions(&mut self, cx: &mut Context<Self>) {
        let w = self.align_width_input.clamp(1, LIVE_ALIGN_MAX_DIM);
        let h = self.align_height_input.clamp(1, LIVE_ALIGN_MAX_DIM);
        let mut logged: Option<(u64, RepairActionLog)> = None;

        self.store.update(cx, |store, cx| {
            let before = store.active_tab().map(|tab| {
                let old_dims = tab
                    .doc
                    .parse_ihdr()
                    .or_else(|| {
                        tab.doc
                            .chunks
                            .iter()
                            .find(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IHDR"))
                            .and_then(|c| IhdrInfo::from_bytes(&c.data).ok())
                    })
                    .map(|ih| (ih.width, ih.height));
                (tab.id, old_dims)
            });

            if store.commit_manual_dimensions(w, h) {
                if let Some((tab_id, old_dims)) = before {
                    let (ow, oh) = old_dims.unwrap_or((0, 0));
                    logged = Some((
                        tab_id,
                        RepairActionLog {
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
                        },
                    ));
                }
            }
            cx.notify();
        });

        if let Some((tab_id, entry)) = logged {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = vec![entry];
            cx.notify();
        }
    }

    fn run_engine_d_salvage(&mut self, mode: SalvageMode, cx: &mut Context<Self>) {
        let mut recorded: Option<(u64, RepairActionLog)> = None;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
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
                    recorded = Some((
                        tab_id,
                        RepairActionLog {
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
                        },
                    ));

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

        if let Some((tab_id, log)) = recorded {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = vec![log];
            cx.notify();
        }
    }

    fn run_engine_e_raw_resync(&mut self, cx: &mut Context<Self>) {
        let mut recorded: Option<(u64, Vec<RepairActionLog>)> = None;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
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
                        recorded = Some((tab_id, actions));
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

        if let Some((tab_id, actions)) = recorded {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = actions;
            cx.notify();
        }
    }

    fn run_engine_f_cgbi(&mut self, cx: &mut Context<Self>) {
        let mut recorded: Option<(u64, RepairActionLog)> = None;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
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
                    recorded = Some((
                        tab_id,
                        RepairActionLog {
                            title_zh: "还原 Apple iOS CgBI 封装".to_string(),
                            title_en: "Uncrushed Apple iOS CgBI PNG".to_string(),
                            detail_zh: "已剥离 CgBI/iDOT 块，解码裸 Deflate、交换 BGRA 至 RGBA 并还原非预乘 Alpha。".to_string(),
                            detail_en: "Stripped CgBI/iDOT, inflated raw Deflate, swapped BGRA to RGBA, and un-premultiplied alpha.".to_string(),
                        },
                    ));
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

        if let Some((tab_id, log)) = recorded {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = vec![log];
            cx.notify();
        }
    }

    fn run_engine_g_normalize(&mut self, cx: &mut Context<Self>) {
        let mut recorded: Option<(u64, Vec<RepairActionLog>)> = None;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
            let (repaired, actions) = repair::fix_structure_and_crcs(&tab.doc);
            if repaired != tab.doc || !actions.is_empty() {
                let count = actions.len();
                tab.clear_hover_preview();
                tab.push_edit(
                    tr(lang, "修复结构、块序与 CRC", "Fix Structure, Order & CRCs"),
                    repaired,
                );
                recorded = Some((tab_id, actions));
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

        if let Some((tab_id, actions)) = recorded {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = actions;
            cx.notify();
        }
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
        let mut recorded: Option<(u64, RepairActionLog)> = None;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let tab_id = tab.id;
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
                    recorded = Some((
                        tab_id,
                        RepairActionLog {
                            title_zh: format!("还原乱序 IDAT 排列（{} 块）", perm.len()),
                            title_en: format!("Unscrambled {} IDAT chunks", perm.len()),
                            detail_zh: format!(
                                "通过流式 zlib 回溯搜索恢复合法像素流顺序：{order_str}。"
                            ),
                            detail_en: format!(
                                "Restored valid zlib scanline stream order via backtracking: {order_str}."
                            ),
                        },
                    ));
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

        if let Some((tab_id, log)) = recorded {
            self.last_repair_actions_tab = Some(tab_id);
            self.last_repair_actions = vec![log];
            cx.notify();
        }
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

        let sec1 =
            self.render_repair_section_diagnosis(snap.tab_id, &cache.diagnosis, lang, theme, cx);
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
        tab_id: u64,
        diag: &RepairDiagnosis,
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

        // Compact repair action log from last run
        let has_logs =
            self.last_repair_actions_tab == Some(tab_id) && !self.last_repair_actions.is_empty();
        if has_logs {
            let log_count = self.last_repair_actions.len();
            let mut log_items = div().flex().flex_col().w_full().min_w_0();
            for (idx, log) in self.last_repair_actions.iter().enumerate() {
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
                                this.last_repair_actions.clear();
                                cx.notify();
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
    // PANEL 2: ToolRailTab::Forensics (Deep Search, Bit-Plane, Filters, Diagnostics & Expert)
    // =======================================================================

    #[allow(clippy::too_many_arguments)]
    fn render_forensics_panel(
        &self,
        tab_id: u64,
        doc: &PngDocument,
        selected_idx: Option<usize>,
        selected_chunk: Option<&PngChunk>,
        selected_offset: usize,
        safety_mode: EditSafetyMode,
        overlay_mode: CanvasOverlayMode,
        apng_frame_index: usize,
        raw_filters: &[u8],
        palette_indices: Option<&[u8]>,
        has_decoded_image: bool,
        active_spotlight_id: Option<u64>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let sec_deep_search = self.render_forensics_section_deep_search(
            tab_id,
            doc,
            apng_frame_index,
            active_spotlight_id,
            lang,
            theme,
            cx,
        );
        let sec_bitplane = self.render_forensics_section_bitplane(
            overlay_mode,
            has_decoded_image,
            lang,
            theme,
            cx,
        );
        let sec_filters =
            self.render_forensics_section_filters(raw_filters, overlay_mode, lang, theme, cx);
        let sec_diag = self.render_forensics_section_diagnostics(doc, lang, theme, cx);
        let sec_expert = self.render_forensics_section_expert(
            doc,
            selected_idx,
            selected_chunk,
            selected_offset,
            safety_mode,
            palette_indices,
            lang,
            theme,
            cx,
        );

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_deep_search)
            .child(sec_bitplane)
            .child(sec_filters)
            .child(sec_diag)
            .child(sec_expert)
    }

    /// Forensics Section 1: Unified 「深度搜索 (Deep Search)」 with auto-spotlight and teaching cards.
    #[allow(clippy::too_many_arguments)]
    fn render_forensics_section_deep_search(
        &self,
        tab_id: u64,
        doc: &PngDocument,
        apng_frame_index: usize,
        active_spotlight_id: Option<u64>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let report_opt = self
            .cached_deep_search
            .as_ref()
            .filter(|_| self.cached_deep_search_key.is_some_and(|(id, _, _)| id == tab_id));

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

        let Some(report) = report_opt else {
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
            let toggle_label: SharedString = if self.stride_noise_expanded {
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
                        this.stride_noise_expanded = !this.stride_noise_expanded;
                        cx.notify();
                    })),
                ),
            );

            if self.stride_noise_expanded {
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
        let proof_expanded = self.expanded_proof_ids.contains(&finding_id);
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

    /// Forensics Section 4: 5-Color Scanline Filter Distribution + Heatmap Toggle
    fn render_forensics_section_filters(
        &self,
        raw_filters: &[u8],
        overlay_mode: CanvasOverlayMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let stats = forensics::analyze_scanline_filters(raw_filters);
        let heatmap_active = overlay_mode == CanvasOverlayMode::FilterHeatmap;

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
                    ButtonVariant::SoftAccent,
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
    }

    /// Forensics Section 2: Manual Bit-Plane Explorer, Subtle-Diff Highlight & Custom Bit-Mask Playground
    fn render_forensics_section_bitplane(
        &self,
        overlay_mode: CanvasOverlayMode,
        has_decoded_image: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let bp_active = matches!(overlay_mode, CanvasOverlayMode::BitPlane { .. });
        let subtle_active = overlay_mode == CanvasOverlayMode::SubtleDiff;
        let cur_ch = self.bit_plane_channel;
        let cur_bit = self.bit_plane_bit;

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
                    this.activate_bit_plane(ch, this.bit_plane_bit, cx);
                })),
            );
        }

        let mut bit_row = div().flex().gap(px(3.0)).w_full();
        for b in 0u8..8 {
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
                    this.activate_bit_plane(this.bit_plane_channel, b, cx);
                })),
            );
        }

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

        // Collapsible Custom Bit-Mask Playground sub-block
        let custom_lsb_block =
            self.render_forensics_custom_lsb_block(has_decoded_image, lang, theme, cx);

        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .child(
                div()
                    .font(ui_font_medium())
                    .text_size(px(12.0))
                    .text_color(theme.text_secondary)
                    .truncate()
                    .child(tr(lang, "位平面手动探索", "Bit-Plane Explorer")),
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
                    .child("Bit 0..7")
                    .into_any_element()
            });

        drawer_section(theme)
            .child(header)
            .child(ch_row)
            .child(bit_row)
            .child(subtle_diff_btn)
            .child(bento_divider(theme))
            .child(custom_lsb_block)
    }

    /// Collapsible custom bit-mask playground (R/G/B/A bits 7..=0, scan order, MSB/LSB, invert).
    fn render_forensics_custom_lsb_block(
        &self,
        has_decoded_image: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let open = self.custom_lsb_open;
        let cfg = &self.custom_lsb_config;
        let hover_bg = theme.surface_hover;

        let mask_summary = format!(
            "{:02X}:{:02X}:{:02X}:{:02X}",
            cfg.channel_masks[0], cfg.channel_masks[1], cfg.channel_masks[2], cfg.channel_masks[3]
        );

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
                    .text_size(px(10.0))
                    .text_color(theme.text_muted)
                    .flex_shrink_0()
                    .child(mask_summary),
            );

        if !open {
            return div().w_full().min_w_0().child(toggle_row);
        }

        // R / G / B / A rows with bit 7..=0 toggles
        const CH_LABELS: [&str; 4] = ["R", "G", "B", "A"];
        let ch_colors = [theme.danger, theme.success, theme.accent, theme.text_secondary];
        let mut bit_grid = div().flex().flex_col().gap(px(4.0)).w_full().min_w_0();
        for ch in 0usize..4 {
            let mask = cfg.channel_masks[ch];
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
            for b in (0u8..8).rev() {
                let active = ((mask >> b) & 1) != 0;
                let uid = ((ch as u64) << 4) | (b as u64);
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

        // Live extraction output
        let output_view = if !has_decoded_image {
            div()
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(lang, "当前无已解码像素缓冲", "No decoded pixel buffer"))
        } else if cfg.channel_masks == [0, 0, 0, 0] {
            div()
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(
                    lang,
                    "请至少勾选一个通道位（bit 7..0）",
                    "Select at least one channel bit (7..0)",
                ))
        } else if let Some(ref res) = self.cached_custom_lsb_result {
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
            .child(bit_grid)
            .child(order_row)
            .child(mode_row)
            .child(output_view)
    }

    /// Forensics Section 4: PNG Spec Diagnostics + Quick Fixes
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
                let target_chunk = issue.chunk_id;
                let chunk_type_opt = target_chunk
                    .and_then(|cid| doc.chunk_by_id(cid))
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
                        .when(target_chunk.is_some(), |el| {
                            el.cursor_pointer().hover(move |s| s.bg(hover_bg))
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if let Some(cid) = target_chunk {
                                this.expert_section_open = true;
                                this.store.update(cx, |s, cx| {
                                    if let Some(tab) = s.active_tab_mut() {
                                        tab.selected_chunk_id = Some(cid);
                                        cx.notify();
                                    }
                                });
                                cx.notify();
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
                                .when(target_chunk.is_some(), |el| {
                                    el.child(
                                        div()
                                            .text_size(px(10.5))
                                            .text_color(theme.accent)
                                            .flex_shrink_0()
                                            .child(tr(lang, "定位", "Select")),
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

        drawer_section(theme)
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

    /// Forensics Section 5: Progressive Expert Chunk Inspector & 8-Byte Hex Patcher
    #[allow(clippy::too_many_arguments)]
    fn render_forensics_section_expert(
        &self,
        doc: &PngDocument,
        selected_idx: Option<usize>,
        selected_chunk: Option<&PngChunk>,
        selected_offset: usize,
        safety_mode: EditSafetyMode,
        palette_indices: Option<&[u8]>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let open = self.expert_section_open;
        let total_chunks = doc.chunks.len();
        let hover_bg = theme.surface_hover;

        let stepper = (open && total_chunks > 0).then(|| {
            let cur_display = selected_idx.map(|i| i + 1).unwrap_or(1);
            div()
                .flex()
                .items_center()
                .gap(px(2.0))
                .flex_shrink_0()
                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                    cx.stop_propagation();
                })
                .child(
                    div()
                        .id("v2-expert-chunk-prev")
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(22.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .hover(move |s| s.bg(hover_bg))
                        .on_click(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.step_selected_chunk(-1, cx);
                        }))
                        .child(icon(IconName::ChevronLeft, 13.0, theme.text_secondary)),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .px(px(2.0))
                        .child(format!("{cur_display}/{total_chunks}")),
                )
                .child(
                    div()
                        .id("v2-expert-chunk-next")
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(22.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .hover(move |s| s.bg(hover_bg))
                        .on_click(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.step_selected_chunk(1, cx);
                        }))
                        .child(icon(IconName::ChevronRight, 13.0, theme.text_secondary)),
                )
        });

        let toggle_row = div()
            .id("v2-expert-details-toggle")
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .px(px(if open { 4.0 } else { 9.0 }))
            .py(px(if open { 3.0 } else { 8.0 }))
            .rounded(px(8.0))
            .when(!open, |el| {
                el.bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
            })
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg))
            .on_click(cx.listener(|this, _, _, cx| {
                this.expert_section_open = !this.expert_section_open;
                cx.notify();
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .min_w_0()
                    .flex_1()
                    .child(icon(
                        if open {
                            IconName::ChevronDown
                        } else {
                            IconName::ChevronRight
                        },
                        14.0,
                        theme.text_muted,
                    ))
                    .child(icon(
                        IconName::Code,
                        13.0,
                        if open { theme.accent } else { theme.text_secondary },
                    ))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(12.0))
                            .text_color(if open {
                                theme.text_primary
                            } else {
                                theme.text_secondary
                            })
                            .truncate()
                            .child(if open {
                                tr(lang, "底层块结构与 Hex 补丁器", "Chunk & Hex Patcher")
                            } else {
                                tr(
                                    lang,
                                    "展开底层块结构与 Hex 补丁器",
                                    "Expand Chunk & Hex Patcher",
                                )
                            }),
                    ),
            )
            .when_some(stepper, |el, st| el.child(st));

        if !open {
            return drawer_section_last().child(toggle_row);
        }

        // Horizontal pill switcher: 结构编辑 | 8 字节 Hex
        let sub_switcher = segmented_pill_container(theme)
            .w_full()
            .child(
                segmented_pill_item(
                    "v2-exp-sub-structured",
                    tr(lang, "结构编辑", "Structured"),
                    self.expert_sub_tab == ExpertDetailSubTab::Structured,
                    theme,
                )
                .flex_1()
                .h(px(26.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_expert_sub_tab(ExpertDetailSubTab::Structured, cx);
                })),
            )
            .child(
                segmented_pill_item(
                    "v2-exp-sub-hex",
                    tr(lang, "8 字节 Hex", "8-Byte Hex"),
                    self.expert_sub_tab == ExpertDetailSubTab::Hex,
                    theme,
                )
                .flex_1()
                .h(px(26.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_expert_sub_tab(ExpertDetailSubTab::Hex, cx);
                })),
            );

        let body = match self.expert_sub_tab {
            ExpertDetailSubTab::Structured => self.render_structured_body(
                doc,
                selected_chunk,
                selected_offset,
                safety_mode,
                palette_indices,
                lang,
                theme,
                cx,
            ),
            ExpertDetailSubTab::Hex => self.render_hex_body(selected_chunk, lang, theme, cx),
        };

        drawer_section_last()
            .child(toggle_row)
            .child(sub_switcher)
            .child(body)
    }

    // -----------------------------------------------------------------------
    // Progressive Expert Mode A: Context-Aware Structured Chunk Editor
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_structured_body(
        &self,
        doc: &PngDocument,
        chunk: Option<&PngChunk>,
        offset: usize,
        safety_mode: EditSafetyMode,
        palette_indices: Option<&[u8]>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let Some(chunk) = chunk else {
            return div().py(px(16.0)).text_xs().text_color(theme.text_muted).child(tr(
                lang,
                "请选择一个 PNG 数据块以检视结构",
                "Select a PNG chunk to inspect its structure",
            ));
        };

        let header_block = self.render_chunk_header_flat(chunk, offset, lang, theme, cx);

        let specialized = match chunk.chunk_type {
            ChunkType::IHDR => self.render_ihdr_editor(chunk, safety_mode, lang, theme, cx),
            ChunkType::PLTE | ChunkType::TRNS => {
                self.render_plte_trns_editor(doc, chunk, palette_indices, lang, theme, cx)
            }
            ChunkType::GAMA => self.render_gama_editor(chunk, lang, theme, cx),
            ChunkType::SRGB => self.render_srgb_editor(chunk, lang, theme, cx),
            ChunkType::BKGD => self.render_bkgd_editor(doc, chunk, lang, theme, cx),
            ChunkType::PHYS => self.render_phys_editor(doc, chunk, lang, theme, cx),
            ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT => {
                self.render_text_editor(doc, chunk, lang, theme, cx)
            }
            ChunkType::TIME => self.render_time_editor(chunk, lang, theme, cx),
            ChunkType::EXIF => self.render_exif_viewer(doc, lang, theme),
            ChunkType::ICCP => self.render_iccp_viewer(doc, chunk, lang, theme, cx),
            ChunkType::ACTL => self.render_actl_editor(doc, chunk, lang, theme, cx),
            ChunkType::FCTL => self.render_fctl_editor(doc, chunk, lang, theme, cx),
            ChunkType::FDAT => self.render_fdat_viewer(doc, chunk, lang, theme, cx),
            _ => self.render_generic_chunk_viewer(doc, chunk, lang, theme, cx),
        };

        div()
            .flex()
            .flex_col()
            .gap(px(10.0))
            .w_full()
            .min_w_0()
            .child(header_block)
            .child(bento_divider(theme))
            .child(specialized)
    }

    fn render_chunk_header_flat(
        &self,
        chunk: &PngChunk,
        offset: usize,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let ct = chunk.chunk_type;
        let chunk_id = chunk.id;
        let stored_crc = chunk.crc;
        let expected_crc = compute_crc(&ct.0, &chunk.data);
        let crc_ok = chunk.crc_valid && stored_crc == expected_crc;

        let flag_critical = if ct.is_critical() {
            pill_badge(tr(lang, "关键块", "Critical"), theme.accent_soft, theme.accent)
        } else {
            pill_badge(
                tr(lang, "辅助块", "Ancillary"),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        };
        let flag_public = if ct.is_public() {
            pill_badge(tr(lang, "标准", "Public"), theme.info_soft, theme.info)
        } else {
            pill_badge(tr(lang, "私有", "Private"), theme.danger_soft, theme.danger)
        };
        let flag_copy = if ct.is_safe_to_copy() {
            pill_badge(tr(lang, "安全复制", "Safe-Copy"), theme.success_soft, theme.success)
        } else {
            pill_badge(tr(lang, "非盲复制", "Unsafe-Copy"), theme.warning_soft, theme.warning)
        };

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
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
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .min_w_0()
                            .flex_1()
                            .child(chunk_tag_pill(&ct, theme))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_xs()
                                    .text_color(theme.text_primary)
                                    .truncate()
                                    .child(chunk_plain_name(&ct, lang)),
                            ),
                    )
                    .child(if crc_ok {
                        icon_pill_badge(
                            IconName::Check,
                            11.0,
                            "CRC OK",
                            theme.success_soft,
                            theme.success,
                        )
                    } else {
                        icon_pill_badge(
                            IconName::X,
                            11.0,
                            "CRC BAD",
                            theme.danger_soft,
                            theme.danger,
                        )
                    }),
            )
            .child(
                div()
                    .text_size(px(11.5))
                    .line_height(px(15.5))
                    .text_color(theme.text_secondary)
                    .child(chunk_plain_desc(&ct, lang)),
            )
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .gap(px(4.0))
                    .child(flag_critical.px(px(6.5)).py(px(1.5)))
                    .child(flag_public.px(px(6.5)).py(px(1.5)))
                    .child(flag_copy.px(px(6.5)).py(px(1.5)))
                    .when(!ct.is_reserved_valid(), |el| {
                        el.child(
                            pill_badge(
                                tr(lang, "保留位异常", "Reserved Bit"),
                                theme.warning_soft,
                                theme.warning,
                            )
                            .px(px(6.5))
                            .py(px(1.5)),
                        )
                    }),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .pt(px(2.0))
                    .child(key_value_row(
                        tr(lang, "字节偏移", "Offset"),
                        format!("0x{offset:08X} ({offset})"),
                        theme,
                    ))
                    .child(key_value_row(
                        tr(lang, "载荷长度", "Payload"),
                        format!("{} B ({})", chunk.data.len(), format_bytes(chunk.data.len())),
                        theme,
                    ))
                    .child(key_value_row(
                        "CRC-32",
                        if crc_ok {
                            format!("0x{stored_crc:08X}")
                        } else {
                            format!("0x{stored_crc:08X} (exp 0x{expected_crc:08X})")
                        },
                        theme,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        compact_button(
                            "exp-hdr-recalc-crc",
                            tr(lang, "重算 CRC", "Recalc CRC"),
                            if crc_ok {
                                ButtonVariant::Secondary
                            } else {
                                ButtonVariant::Success
                            },
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                let lang = store.prefs.lang;
                                let Some(tab) = store.active_tab_mut() else {
                                    return;
                                };
                                let mut new_doc = tab.doc.clone();
                                if let Ok(crc) = new_doc.recalc_chunk_crc(chunk_id) {
                                    tab.push_edit(
                                        tr(lang, "重算数据块 CRC", "Recalculate chunk CRC"),
                                        new_doc,
                                    );
                                    store.prefs.show_toast(
                                        ToastLevel::Success,
                                        format!("CRC = 0x{crc:08X}"),
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-hdr-corrupt-crc",
                            tr(lang, "破坏 CRC (测试)", "Corrupt CRC"),
                            ButtonVariant::Danger,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                let lang = store.prefs.lang;
                                let Some(tab) = store.active_tab_mut() else {
                                    return;
                                };
                                let mut new_doc = tab.doc.clone();
                                let bad = stored_crc ^ 0xDEAD_BEEF;
                                if new_doc.set_chunk_crc(chunk_id, bad).is_ok() {
                                    tab.push_edit(
                                        tr(lang, "破坏 CRC (测试)", "Corrupt CRC (Test)"),
                                        new_doc,
                                    );
                                    store.prefs.show_toast(
                                        ToastLevel::Warning,
                                        match lang {
                                            Lang::Zh => format!("已将 CRC 改为错误值 0x{bad:08X}"),
                                            Lang::En => {
                                                format!("Corrupted CRC to 0x{bad:08X} for testing")
                                            }
                                        },
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            )
    }

    fn render_ihdr_editor(
        &self,
        chunk: &PngChunk,
        safety_mode: EditSafetyMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let Ok(ihdr) = IhdrInfo::from_bytes(&chunk.data) else {
            return div().text_xs().text_color(theme.danger).child(tr(
                lang,
                "IHDR 载荷格式异常（标准长度为 13 字节），请切换至「8 字节 Hex」检视。",
                "Malformed IHDR payload (expected 13 bytes); inspect in 8-Byte Hex.",
            ));
        };

        let is_free = safety_mode == EditSafetyMode::FreeExperiment;
        let interlace_str = match ihdr.interlace {
            0 => tr(lang, "0 · 无交错", "0 · None"),
            1 => tr(lang, "1 · Adam7", "1 · Adam7"),
            _ => tr(lang, "非标准值", "Non-standard"),
        };

        let mut body = div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .child(telemetry_tile(
                        tr(lang, "宽度 Width", "Width"),
                        format!("{} px", ihdr.width),
                        theme.accent,
                        None,
                        theme,
                    ))
                    .child(telemetry_tile(
                        tr(lang, "高度 Height", "Height"),
                        format!("{} px", ihdr.height),
                        theme.accent,
                        None,
                        theme,
                    )),
            )
            .child(key_value_row(
                tr(lang, "色深", "Bit Depth"),
                format!("{} bit", ihdr.bit_depth),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "色彩模式", "Color Type"),
                format!(
                    "{} ({})",
                    color_type_label(ihdr.color_type, lang),
                    ihdr.color_type.as_u8()
                ),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "压缩 / 滤波", "Comp / Filter"),
                format!("{} / {}", ihdr.compression, ihdr.filter),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "交错方式", "Interlace"),
                interlace_str,
                theme,
            ));

        if !is_free {
            body = body.child(bento_divider(theme)).child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .text_size(px(11.5))
                            .line_height(px(16.0))
                            .text_color(theme.text_muted)
                            .child(tr(
                                lang,
                                "解锁「自由实验」可实时调整宽高、色深与色彩模式做故障实验。",
                                "Unlock Free Experiment to modify W/H, bit depth, and color type.",
                            )),
                    )
                    .child(
                        compact_button_with_icon(
                            "exp-ihdr-unlock-free",
                            IconName::Unlock,
                            tr(lang, "解锁自由实验", "Unlock Free Experiment"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .w_full()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    tab.safety_mode = EditSafetyMode::FreeExperiment;
                                    store.prefs.show_toast(
                                        ToastLevel::Warning,
                                        tr(
                                            store.prefs.lang,
                                            "已解锁自由实验模式，现可直接修改 IHDR 字段",
                                            "Free Experiment unlocked, IHDR glitch controls active",
                                        ),
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            );
        } else {
            let apply_ihdr = |store: &Entity<AppStore>,
                              chunk_id: ChunkId,
                              next: IhdrInfo,
                              desc_zh: &'static str,
                              desc_en: &'static str,
                              cx: &mut Context<Self>| {
                store.update(cx, |store, cx| {
                    let lang = store.prefs.lang;
                    let Some(tab) = store.active_tab_mut() else {
                        return;
                    };
                    let mut new_doc = tab.doc.clone();
                    if new_doc
                        .replace_chunk_data(chunk_id, next.to_bytes().to_vec(), true)
                        .is_ok()
                    {
                        tab.push_edit(tr(lang, desc_zh, desc_en), new_doc);
                        cx.notify();
                    }
                });
            };

            let store_w = self.store.clone();
            let store_h = self.store.clone();
            let store_ct = self.store.clone();
            let store_fl = self.store.clone();

            let mut width_row = div().flex().items_center().gap(px(4.0)).w_full().child(
                div()
                    .w(px(36.0))
                    .flex_shrink_0()
                    .text_xs()
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "宽 W", "W")),
            );
            for delta in [-16i32, -1, 1, 16] {
                let s = store_w.clone();
                let lbl = if delta > 0 {
                    format!("+{delta}")
                } else {
                    format!("{delta}")
                };
                width_row = width_row.child(
                    compact_button(
                        ("exp-ihdr-w", delta as u64),
                        lbl,
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(23.0))
                    .px(px(2.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let mut next = ihdr;
                        next.width = ((ihdr.width as i64) + delta as i64).max(1) as u32;
                        apply_ihdr(&s, chunk_id, next, "修改 IHDR 宽度", "Tweak IHDR width", cx);
                    })),
                );
            }

            let mut height_row = div().flex().items_center().gap(px(4.0)).w_full().child(
                div()
                    .w(px(36.0))
                    .flex_shrink_0()
                    .text_xs()
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "高 H", "H")),
            );
            for delta in [-16i32, -1, 1, 16] {
                let s = store_h.clone();
                let lbl = if delta > 0 {
                    format!("+{delta}")
                } else {
                    format!("{delta}")
                };
                height_row = height_row.child(
                    compact_button(
                        ("exp-ihdr-h", delta as u64),
                        lbl,
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(23.0))
                    .px(px(2.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let mut next = ihdr;
                        next.height = ((ihdr.height as i64) + delta as i64).max(1) as u32;
                        apply_ihdr(&s, chunk_id, next, "修改 IHDR 高度", "Tweak IHDR height", cx);
                    })),
                );
            }

            let mut bd_row = div().flex().items_center().gap(px(4.0)).w_full().child(
                div()
                    .w(px(36.0))
                    .flex_shrink_0()
                    .text_xs()
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "色深", "Bits")),
            );
            for bd in [1u8, 2, 4, 8, 16] {
                let s = store_ct.clone();
                bd_row = bd_row.child(
                    compact_button(
                        ("exp-ihdr-bd", bd as u64),
                        format!("{bd}b"),
                        ButtonVariant::Secondary,
                        ihdr.bit_depth == bd,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(23.0))
                    .px(px(2.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let mut next = ihdr;
                        next.bit_depth = bd;
                        apply_ihdr(&s, chunk_id, next, "修改 IHDR 色深", "Tweak IHDR depth", cx);
                    })),
                );
            }

            let color_types = [
                (ColorType::Grayscale, "0 Gray"),
                (ColorType::Rgb, "2 RGB"),
                (ColorType::Indexed, "3 Idx"),
                (ColorType::GrayscaleAlpha, "4 GA"),
                (ColorType::Rgba, "6 RGBA"),
            ];
            let mut ct_row = div().flex().flex_wrap().gap(px(4.0)).w_full();
            for (ct_opt, lbl) in color_types {
                let s = store_ct.clone();
                ct_row = ct_row.child(
                    compact_button(
                        ("exp-ihdr-ct", ct_opt.as_u8() as u64),
                        lbl,
                        ButtonVariant::Secondary,
                        ihdr.color_type == ct_opt,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let mut next = ihdr;
                        next.color_type = ct_opt;
                        apply_ihdr(
                            &s,
                            chunk_id,
                            next,
                            "修改 IHDR 色彩类型",
                            "Tweak IHDR color type",
                            cx,
                        );
                    })),
                );
            }

            let s_flt = store_fl.clone();
            let s_int = store_fl;

            body = body
                .child(bento_divider(theme))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .w_full()
                        .child(
                            icon_label(
                                IconName::Zap,
                                tr(lang, "IHDR 自由实验控件", "IHDR Glitch Controls"),
                                12.0,
                                theme.warning,
                            )
                            .font(ui_font_semibold())
                            .text_xs(),
                        )
                        .child(
                            compact_button_with_icon(
                                "exp-ihdr-lock-safe",
                                IconName::Lock,
                                tr(lang, "恢复安全", "Lock"),
                                ButtonVariant::Ghost,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(6.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |store, cx| {
                                    if let Some(tab) = store.active_tab_mut() {
                                        tab.safety_mode = EditSafetyMode::Guided;
                                        cx.notify();
                                    }
                                });
                            })),
                        ),
                )
                .child(width_row)
                .child(height_row)
                .child(bd_row)
                .child(ct_row)
                .child(
                    div()
                        .flex()
                        .gap(px(5.0))
                        .w_full()
                        .child(
                            compact_button(
                                "exp-ihdr-toggle-interlace",
                                if ihdr.interlace == 0 {
                                    tr(lang, "设 Adam7 (1)", "Adam7 (1)")
                                } else {
                                    tr(lang, "设无交错 (0)", "None (0)")
                                },
                                ButtonVariant::Secondary,
                                ihdr.interlace == 1,
                                theme,
                            )
                            .flex_1()
                            .h(px(24.0))
                            .on_click(cx.listener(move |_, _, _, cx| {
                                let mut next = ihdr;
                                next.interlace = if ihdr.interlace == 0 { 1 } else { 0 };
                                apply_ihdr(
                                    &s_int,
                                    chunk_id,
                                    next,
                                    "切换 IHDR 交错位",
                                    "Toggle IHDR interlace",
                                    cx,
                                );
                            })),
                        )
                        .child(
                            compact_button(
                                "exp-ihdr-toggle-filter",
                                format!("Filter {}", if ihdr.filter == 0 { "0→1" } else { "1→0" }),
                                ButtonVariant::Danger,
                                ihdr.filter != 0,
                                theme,
                            )
                            .flex_1()
                            .h(px(24.0))
                            .on_click(cx.listener(move |_, _, _, cx| {
                                let mut next = ihdr;
                                next.filter = if ihdr.filter == 0 { 1 } else { 0 };
                                apply_ihdr(
                                    &s_flt,
                                    chunk_id,
                                    next,
                                    "修改 IHDR 滤波字节",
                                    "Toggle IHDR filter byte",
                                    cx,
                                );
                            })),
                        ),
                );
        }

        body
    }

    fn render_plte_trns_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        palette_indices: Option<&[u8]>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let entries = color_lab::read_palette(doc, palette_indices);
        if entries.is_empty() {
            let detail = match chunk.data.len() {
                2 => {
                    let g = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
                    format!("Grayscale Key = {g} (0x{g:04X})")
                }
                6 => {
                    let r = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
                    let g = u16::from_be_bytes([chunk.data[2], chunk.data[3]]);
                    let b = u16::from_be_bytes([chunk.data[4], chunk.data[5]]);
                    format!("RGB Key = ({r}, {g}, {b})")
                }
                n => format!("{n} raw transparency bytes"),
            };
            return div()
                .flex()
                .flex_col()
                .gap(px(7.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_xs()
                        .text_color(theme.text_primary)
                        .child(tr(lang, "非索引透明键 (tRNS)", "Non-Indexed Transparency")),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_xs()
                        .text_color(theme.text_secondary)
                        .child(detail),
                )
                .child(
                    compact_button(
                        "exp-trns-hex-jump",
                        tr(lang, "在 8 字节 Hex 中编辑", "Edit in 8-Byte Hex"),
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .w_full()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.switch_expert_sub_tab(ExpertDetailSubTab::Hex, cx);
                    })),
                );
        }

        let sel_idx = self
            .selected_palette_idx
            .filter(|&i| (i as usize) < entries.len())
            .unwrap_or(0);
        let remap_pixels = self.palette_remap_pixels;

        let mut swatch_list = div().flex().flex_col().gap(px(3.0)).w_full().pr(px(2.0));
        for entry in &entries {
            let idx = entry.index;
            let rgb_val = entry.rgb;
            let alpha_val = entry.alpha;
            let px_count = entry.pixel_count;
            let is_sel = sel_idx == idx;
            let theme_copy = *theme;
            let drop_border = theme.accent;
            let drop_bg = theme.accent_soft;

            let drag_payload = DraggedPaletteEntry {
                index: idx,
                rgb: rgb_val,
            };

            let row = div()
                .id(("exp-pal-row", idx as u64))
                .flex()
                .items_center()
                .gap(px(6.0))
                .w_full()
                .px(px(7.0))
                .py(px(4.5))
                .rounded(px(7.0))
                .bg(if is_sel {
                    theme.accent_soft
                } else {
                    theme.subcard_bg
                })
                .border_1()
                .border_color(if is_sel {
                    theme.accent
                } else {
                    theme.border_subtle
                })
                .cursor_pointer()
                .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            if *hovered {
                                tab.set_hover_preview(HoverPreviewEffect::HighlightPalette(idx));
                            } else if tab.hover_preview == HoverPreviewEffect::HighlightPalette(idx)
                            {
                                tab.clear_hover_preview();
                            }
                            cx.notify();
                        }
                    });
                }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.selected_palette_idx = Some(idx);
                    cx.notify();
                }))
                .on_drag(drag_payload, move |dragged, _, _, cx| {
                    cx.new(|_| PaletteDragPreview {
                        entry: *dragged,
                        theme: theme_copy,
                    })
                })
                .drag_over::<DraggedPaletteEntry>(move |s, _, _, _| {
                    s.border_2().border_color(drop_border).bg(drop_bg)
                })
                .on_drop(cx.listener(
                    move |this, dragged: &DraggedPaletteEntry, _window, cx| {
                        if dragged.index == idx {
                            return;
                        }
                        let remap = this.palette_remap_pixels;
                        this.store.update(cx, |store, cx| {
                            let lang = store.prefs.lang;
                            let Some(tab) = store.active_tab_mut() else {
                                return;
                            };
                            let mut new_doc = tab.doc.clone();
                            match color_lab::swap_palette_entries(
                                &mut new_doc,
                                dragged.index,
                                idx,
                                remap,
                            ) {
                                Ok(()) => {
                                    let label = match lang {
                                        Lang::Zh => {
                                            format!("交换调色板 #{} ↔ #{}", dragged.index, idx)
                                        }
                                        Lang::En => {
                                            format!("Swap palette #{} <-> #{}", dragged.index, idx)
                                        }
                                    };
                                    tab.push_edit(label, new_doc);
                                    store.prefs.show_toast(
                                        ToastLevel::Success,
                                        match lang {
                                            Lang::Zh => {
                                                format!("已交换色槽 #{} 与 #{}", dragged.index, idx)
                                            }
                                            Lang::En => {
                                                format!("Swapped slot #{} and #{}", dragged.index, idx)
                                            }
                                        },
                                    );
                                }
                                Err(err) => {
                                    store.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                                }
                            }
                            cx.notify();
                        });
                    },
                ))
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .w(px(24.0))
                        .flex_shrink_0()
                        .child(format!("#{idx}")),
                )
                .child(
                    div()
                        .size(px(16.0))
                        .rounded(px(4.0))
                        .bg(rgb_to_hsla(rgb_val).opacity((alpha_val as f32 / 255.0).max(0.18)))
                        .border_1()
                        .border_color(theme.border_strong)
                        .flex_shrink_0(),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(11.0))
                        .text_color(theme.text_primary)
                        .child(format_rgb_hex(rgb_val)),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(if alpha_val < 255 {
                            theme.info
                        } else {
                            theme.text_muted
                        })
                        .child(format!("A:{alpha_val}")),
                )
                .child(div().flex_1())
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_muted)
                        .child(format!("{px_count}")),
                );

            swatch_list = swatch_list.child(row);
        }

        let sel_entry = entries[sel_idx as usize];
        let [r, g, b] = sel_entry.rgb;
        let alpha = sel_entry.alpha;

        let make_rgb_slider = |id: &'static str,
                               state: &InlineSliderState,
                               label: &'static str,
                               ch_idx: usize,
                               val: u8,
                               accent: Hsla| {
            let store_live = self.store.clone();
            let store_commit = self.store.clone();
            let snap_live = self.pal_drag_snapshot.clone();
            let snap_commit = self.pal_drag_snapshot.clone();
            let base_rgb = sel_entry.rgb;

            render_inline_slider(
                id,
                state,
                label,
                format!("{val}"),
                0.0,
                255.0,
                Some(1.0),
                val as f32,
                Some(accent),
                theme,
                move |v, _window, cx| {
                    let byte = v.round().clamp(0.0, 255.0) as u8;
                    store_live.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            if snap_live.borrow().is_none() {
                                *snap_live.borrow_mut() = Some(tab.doc.clone());
                            }
                            let mut next = tab.doc.clone();
                            let mut next_rgb = base_rgb;
                            next_rgb[ch_idx] = byte;
                            if color_lab::set_palette_color(&mut next, sel_idx, next_rgb).is_ok() {
                                tab.apply_live_doc(next);
                                cx.notify();
                            }
                        }
                    });
                },
                move |v, _window, cx| {
                    let byte = v.round().clamp(0.0, 255.0) as u8;
                    let prev = snap_commit.borrow_mut().take();
                    store_commit.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            let mut next_rgb = base_rgb;
                            next_rgb[ch_idx] = byte;
                            if color_lab::set_palette_color(&mut next, sel_idx, next_rgb).is_ok() {
                                if let Some(orig) = prev {
                                    tab.doc = orig;
                                }
                                let lbl = match lang {
                                    Lang::Zh => format!("修改调色板 #{sel_idx} 颜色"),
                                    Lang::En => format!("Edit palette #{sel_idx} RGB"),
                                };
                                tab.push_edit(lbl, next);
                                cx.notify();
                            }
                        }
                    });
                },
            )
        };

        let store_a_live = self.store.clone();
        let store_a_commit = self.store.clone();
        let snap_a_live = self.pal_drag_snapshot.clone();
        let snap_a_commit = self.pal_drag_snapshot.clone();

        let alpha_slider = render_inline_slider(
            "exp-pal-a-slider",
            &self.pal_a_slider,
            tr(lang, "透明度 Alpha (tRNS)", "Alpha (tRNS)"),
            format!("{alpha}"),
            0.0,
            255.0,
            Some(1.0),
            alpha as f32,
            Some(theme.info),
            theme,
            move |v, _window, cx| {
                let byte = v.round().clamp(0.0, 255.0) as u8;
                store_a_live.update(cx, |s, cx| {
                    if let Some(tab) = s.active_tab_mut() {
                        if snap_a_live.borrow().is_none() {
                            *snap_a_live.borrow_mut() = Some(tab.doc.clone());
                        }
                        let mut next = tab.doc.clone();
                        if color_lab::set_palette_alpha(&mut next, sel_idx, byte).is_ok() {
                            tab.apply_live_doc(next);
                            cx.notify();
                        }
                    }
                });
            },
            move |v, _window, cx| {
                let byte = v.round().clamp(0.0, 255.0) as u8;
                let prev = snap_a_commit.borrow_mut().take();
                store_a_commit.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    if let Some(tab) = s.active_tab_mut() {
                        let mut next = tab.doc.clone();
                        if color_lab::set_palette_alpha(&mut next, sel_idx, byte).is_ok() {
                            if let Some(orig) = prev {
                                tab.doc = orig;
                            }
                            let lbl = match lang {
                                Lang::Zh => format!("修改调色板 #{sel_idx} 透明度"),
                                Lang::En => format!("Edit palette #{sel_idx} alpha"),
                            };
                            tab.push_edit(lbl, next);
                            cx.notify();
                        }
                    }
                });
            },
        );

        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .truncate()
                            .child(match lang {
                                Lang::Zh => format!("调色板 ({} 色 · 拖换)", entries.len()),
                                Lang::En => format!("Palette ({} · Drag swap)", entries.len()),
                            }),
                    )
                    .child(
                        compact_button(
                            "exp-pal-remap-toggle",
                            if remap_pixels {
                                tr(lang, "无损重排", "Remap")
                            } else {
                                tr(lang, "创意换色", "Recolor")
                            },
                            ButtonVariant::Secondary,
                            remap_pixels,
                            theme,
                        )
                        .h(px(22.0))
                        .px(px(7.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.palette_remap_pixels = !this.palette_remap_pixels;
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .id("exp-pal-list-scroll")
                    .w_full()
                    .max_h(px(168.0))
                    .overflow_y_scroll()
                    .track_scroll(&self.palette_scroll_handle)
                    .child(swatch_list),
            )
            .child(bento_divider(theme))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .child(format!(
                                "{} #{sel_idx} ({})",
                                tr(lang, "色槽", "Slot"),
                                format_rgb_hex(sel_entry.rgb)
                            )),
                    )
                    .child(
                        div()
                            .size(px(16.0))
                            .rounded(px(4.0))
                            .bg(rgb_to_hsla(sel_entry.rgb))
                            .border_1()
                            .border_color(theme.border_strong),
                    ),
            )
            .child(make_rgb_slider(
                "exp-pal-r-slider",
                &self.pal_r_slider,
                "R",
                0,
                r,
                theme.danger,
            ))
            .child(make_rgb_slider(
                "exp-pal-g-slider",
                &self.pal_g_slider,
                "G",
                1,
                g,
                theme.success,
            ))
            .child(make_rgb_slider(
                "exp-pal-b-slider",
                &self.pal_b_slider,
                "B",
                2,
                b,
                theme.accent,
            ))
            .child(alpha_slider)
            .child(
                div()
                    .flex()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        compact_button(
                            "exp-pal-alpha-0",
                            tr(lang, "透明 0", "Alpha 0"),
                            ButtonVariant::Secondary,
                            alpha == 0,
                            theme,
                        )
                        .flex_1()
                        .h(px(24.0))
                        .px(px(4.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if color_lab::set_palette_alpha(&mut next, sel_idx, 0).is_ok() {
                                        tab.push_edit(
                                            match lang {
                                                Lang::Zh => format!("将色槽 #{sel_idx} 设为透明"),
                                                Lang::En => {
                                                    format!("Set palette #{sel_idx} alpha = 0")
                                                }
                                            },
                                            next,
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-pal-alpha-128",
                            tr(lang, "半透 128", "Half 128"),
                            ButtonVariant::Secondary,
                            alpha == 128,
                            theme,
                        )
                        .flex_1()
                        .h(px(24.0))
                        .px(px(4.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if color_lab::set_palette_alpha(&mut next, sel_idx, 128).is_ok()
                                    {
                                        tab.push_edit(
                                            match lang {
                                                Lang::Zh => format!("将色槽 #{sel_idx} 设为半透"),
                                                Lang::En => {
                                                    format!("Set palette #{sel_idx} alpha = 128")
                                                }
                                            },
                                            next,
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-pal-alpha-255",
                            tr(lang, "实色 255", "Opaque 255"),
                            ButtonVariant::Secondary,
                            alpha == 255,
                            theme,
                        )
                        .flex_1()
                        .h(px(24.0))
                        .px(px(4.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if color_lab::set_palette_alpha(&mut next, sel_idx, 255).is_ok()
                                    {
                                        tab.push_edit(
                                            match lang {
                                                Lang::Zh => format!("将色槽 #{sel_idx} 设为不透明"),
                                                Lang::En => {
                                                    format!("Set palette #{sel_idx} alpha = 255")
                                                }
                                            },
                                            next,
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    ),
            )
    }

    fn render_gama_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let raw_u32 = if chunk.data.len() >= 4 {
            u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]])
        } else {
            45_455
        };
        let gamma = (raw_u32 as f32 / 100_000.0).clamp(0.05, 5.0);
        let inv_gamma = if gamma > 0.001 { 1.0 / gamma } else { 0.0 };

        let store_live = self.store.clone();
        let store_commit = self.store.clone();
        let snap_live = self.gamma_drag_snapshot.clone();
        let snap_commit = self.gamma_drag_snapshot.clone();

        let slider = render_inline_slider(
            "exp-gama-slider",
            &self.gamma_slider,
            tr(lang, "伽马值 (gAMA)", "Gamma (gAMA)"),
            format!("{gamma:.5}"),
            0.15,
            2.20,
            Some(0.005),
            gamma,
            Some(theme.warning),
            theme,
            move |val, _window, cx| {
                store_live.update(cx, |s, cx| {
                    if let Some(tab) = s.active_tab_mut() {
                        if snap_live.borrow().is_none() {
                            *snap_live.borrow_mut() = Some(tab.doc.clone());
                        }
                        let mut next = tab.doc.clone();
                        color_lab::set_gamma(&mut next, val);
                        tab.apply_live_doc(next);
                        cx.notify();
                    }
                });
            },
            move |val, _window, cx| {
                let prev = snap_commit.borrow_mut().take();
                store_commit.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    if let Some(tab) = s.active_tab_mut() {
                        let mut next = tab.doc.clone();
                        color_lab::set_gamma(&mut next, val);
                        if let Some(orig) = prev {
                            tab.doc = orig;
                        }
                        let lbl = match lang {
                            Lang::Zh => format!("修改 gAMA 为 {val:.5}"),
                            Lang::En => format!("Set gAMA to {val:.5}"),
                        };
                        tab.push_edit(lbl, next);
                        cx.notify();
                    }
                });
            },
        );

        let presets = [
            ("1/2.2", 1.0_f32 / 2.2),
            ("1/1.8", 1.0_f32 / 1.8),
            ("1.0", 1.0_f32),
            ("2.2", 2.2_f32),
        ];
        let mut preset_row = div().flex().gap(px(4.0)).w_full();
        for (preset_idx, (lbl, val)) in presets.into_iter().enumerate() {
            let active = (gamma - val).abs() < 0.015;
            preset_row = preset_row.child(
                compact_button(
                    ("exp-gama-pre", preset_idx as u64),
                    lbl,
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .px(px(4.0))
                .font(mono_font())
                .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            if *hovered {
                                tab.set_hover_preview(HoverPreviewEffect::OverrideGamma(val));
                            } else {
                                tab.clear_hover_preview();
                            }
                            cx.notify();
                        }
                    });
                }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            color_lab::set_gamma(&mut next, val);
                            tab.push_edit(
                                match lang {
                                    Lang::Zh => format!("设置 gAMA 为 {lbl}"),
                                    Lang::En => format!("Set gAMA to {lbl}"),
                                },
                                next,
                            );
                            cx.notify();
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(key_value_row(
                tr(lang, "原始 uint32", "Raw uint32"),
                format!("{raw_u32} (0x{raw_u32:08X})"),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "等效 Gamma", "Display Gamma"),
                format!("{gamma:.5} (≈ 1/{inv_gamma:.2})"),
                theme,
            ))
            .child(slider)
            .child(preset_row)
    }

    fn render_srgb_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let intent = chunk.data.first().copied().unwrap_or(0);
        let mut pills = div().flex().flex_col().gap(px(4.0)).w_full();

        for i in 0u8..4 {
            let active = intent == i;
            pills = pills.child(
                compact_button(
                    ("exp-srgb-intent", i as u64),
                    srgb_intent_label(i, lang),
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .w_full()
                .justify_start()
                .px(px(10.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            color_lab::set_srgb(&mut next, i);
                            tab.push_edit(
                                match lang {
                                    Lang::Zh => format!("设置 sRGB 渲染意图为 {i}"),
                                    Lang::En => format!("Set sRGB intent to {i}"),
                                },
                                next,
                            );
                            cx.notify();
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .text_color(theme.text_primary)
                    .child(tr(lang, "sRGB 渲染意图", "sRGB Rendering Intent")),
            )
            .child(pills)
    }

    fn render_bkgd_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let current_rgb = parse_bkgd_rgb_direct(doc, chunk).unwrap_or([255, 255, 255]);
        let swatches: [[u8; 3]; 8] = [
            [255, 255, 255],
            [251, 247, 240],
            [226, 232, 240],
            [30, 36, 48],
            [15, 23, 42],
            [253, 232, 236],
            [37, 99, 235],
            [16, 185, 129],
        ];

        let mut swatch_row = div().flex().flex_wrap().gap(px(6.0));
        for (i, sw) in swatches.into_iter().enumerate() {
            let selected = current_rgb == sw;
            swatch_row = swatch_row.child(
                color_swatch_chip(("exp-bkgd-sw", i as u64), sw, selected, 24.0, theme)
                    .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                        this.store.update(cx, |s, cx| {
                            if let Some(tab) = s.active_tab_mut() {
                                if *hovered {
                                    tab.set_hover_preview(HoverPreviewEffect::OverrideBkgd(sw));
                                } else {
                                    tab.clear_hover_preview();
                                }
                                cx.notify();
                            }
                        });
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            if let Some(tab) = s.active_tab_mut() {
                                let mut next = tab.doc.clone();
                                color_lab::set_bkgd_rgb(&mut next, sw);
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => format!("设置 bKGD 为 {}", format_rgb_hex(sw)),
                                        Lang::En => format!("Set bKGD to {}", format_rgb_hex(sw)),
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        });
                    })),
            );
        }

        let make_nudge_row = |ch_idx: usize, ch_name: &'static str, cur_val: u8| {
            let mut row = div().flex().items_center().gap(px(4.0)).w_full().child(
                div()
                    .w(px(46.0))
                    .flex_shrink_0()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_secondary)
                    .child(format!("{ch_name}:{cur_val:3}")),
            );
            for delta in [-16i16, -1, 1, 16] {
                let lbl = if delta > 0 {
                    format!("+{delta}")
                } else {
                    format!("{delta}")
                };
                row = row.child(
                    compact_button(
                        ("exp-bkgd-ch", (ch_idx as u64) * 100 + (delta + 32) as u64),
                        lbl,
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .flex_1()
                    .min_w_0()
                    .h(px(23.0))
                    .px(px(2.0))
                    .font(mono_font())
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            if let Some(tab) = s.active_tab_mut() {
                                let mut next_rgb = current_rgb;
                                next_rgb[ch_idx] =
                                    (next_rgb[ch_idx] as i16 + delta).clamp(0, 255) as u8;
                                let mut next = tab.doc.clone();
                                color_lab::set_bkgd_rgb(&mut next, next_rgb);
                                tab.push_edit(
                                    tr(lang, "微调 bKGD 背景色", "Nudge bKGD RGB"),
                                    next,
                                );
                                cx.notify();
                            }
                        });
                    })),
                );
            }
            row
        };

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .child(tr(lang, "默认背景色 (bKGD)", "Background Color")),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .child(
                                div()
                                    .size(px(16.0))
                                    .rounded(px(4.0))
                                    .bg(rgb_to_hsla(current_rgb))
                                    .border_1()
                                    .border_color(theme.border_strong),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_xs()
                                    .text_color(theme.text_primary)
                                    .child(format_rgb_hex(current_rgb)),
                            ),
                    ),
            )
            .child(swatch_row)
            .child(make_nudge_row(0, "R", current_rgb[0]))
            .child(make_nudge_row(1, "G", current_rgb[1]))
            .child(make_nudge_row(2, "B", current_rgb[2]))
    }

    fn render_phys_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (ppu_x, ppu_y, unit) = if chunk.data.len() >= 9 {
            (
                u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]]),
                u32::from_be_bytes([chunk.data[4], chunk.data[5], chunk.data[6], chunk.data[7]]),
                chunk.data[8],
            )
        } else {
            (3780, 3780, 1)
        };

        let dpi_x = (ppu_x as f32 * 0.0254).round() as u32;
        let dpi_y = (ppu_y as f32 * 0.0254).round() as u32;
        let physical_cm = doc.parse_ihdr().and_then(|h| {
            if unit == 1 && ppu_x > 0 && ppu_y > 0 {
                let w_cm = (h.width as f32 / ppu_x as f32) * 100.0;
                let h_cm = (h.height as f32 / ppu_y as f32) * 100.0;
                Some(format!("{w_cm:.2} × {h_cm:.2} cm"))
            } else {
                None
            }
        });

        let mut dpi_row = div().flex().gap(px(4.0)).w_full();
        for dpi in [72u32, 96, 150, 300] {
            let active = unit == 1 && dpi_x.abs_diff(dpi) <= 2 && dpi_y.abs_diff(dpi) <= 2;
            dpi_row = dpi_row.child(
                compact_button(
                    ("exp-phys-dpi", dpi as u64),
                    format!("{dpi}"),
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .flex_1()
                .min_w_0()
                .h(px(25.0))
                .px(px(2.0))
                .font(mono_font())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            color_lab::set_phys_dpi(&mut next, dpi as f32, dpi as f32);
                            tab.push_edit(
                                match lang {
                                    Lang::Zh => format!("设置打印密度为 {dpi} DPI"),
                                    Lang::En => format!("Set pHYs to {dpi} DPI"),
                                },
                                next,
                            );
                            cx.notify();
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(key_value_row(
                tr(lang, "每单位像素", "Pixels/Unit"),
                format!("{ppu_x} × {ppu_y}"),
                theme,
            ))
            .when(unit == 1, |el| {
                el.child(key_value_row(
                    tr(lang, "清晰度 DPI", "Effective DPI"),
                    format!("{dpi_x} × {dpi_y} DPI"),
                    theme,
                ))
            })
            .when_some(physical_cm, |el, cm| {
                el.child(key_value_row(tr(lang, "打印尺寸", "Print Size"), cm, theme))
            })
            .child(
                div()
                    .flex()
                    .gap(px(5.0))
                    .w_full()
                    .child(
                        compact_button(
                            "exp-phys-unit-meter",
                            tr(lang, "米 Meter (1)", "Meter (1)"),
                            ButtonVariant::Secondary,
                            unit == 1,
                            theme,
                        )
                        .flex_1()
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    color_lab::set_phys_raw(
                                        &mut next,
                                        ppu_x.max(1),
                                        ppu_y.max(1),
                                        1,
                                    );
                                    tab.push_edit(
                                        tr(lang, "切换 pHYs 单位为米", "Set pHYs unit = Meter"),
                                        next,
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-phys-unit-unknown",
                            tr(lang, "比例 Unknown (0)", "Unknown (0)"),
                            ButtonVariant::Secondary,
                            unit == 0,
                            theme,
                        )
                        .flex_1()
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    color_lab::set_phys_raw(
                                        &mut next,
                                        ppu_x.max(1),
                                        ppu_y.max(1),
                                        0,
                                    );
                                    tab.push_edit(
                                        tr(lang, "切换 pHYs 单位为未知", "Set pHYs unit = Unknown"),
                                        next,
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            )
            .child(dpi_row)
            .child(
                div()
                    .flex()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        compact_button(
                            "exp-phys-sub100",
                            "-100 ppu",
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(24.0))
                        .font(mono_font())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    color_lab::set_phys_raw(
                                        &mut next,
                                        ppu_x.saturating_sub(100).max(1),
                                        ppu_y.saturating_sub(100).max(1),
                                        unit,
                                    );
                                    tab.push_edit(tr(lang, "微调 pHYs", "Adjust pHYs"), next);
                                    cx.notify();
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-phys-add100",
                            "+100 ppu",
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(24.0))
                        .font(mono_font())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    color_lab::set_phys_raw(
                                        &mut next,
                                        ppu_x.saturating_add(100),
                                        ppu_y.saturating_add(100),
                                        unit,
                                    );
                                    tab.push_edit(tr(lang, "微调 pHYs", "Adjust pHYs"), next);
                                    cx.notify();
                                }
                            });
                        })),
                    )
                    .when(ppu_x != ppu_y, |el| {
                        el.child(
                            compact_button(
                                "exp-phys-sync-xy",
                                tr(lang, "同步 X=Y", "Sync"),
                                ButtonVariant::SoftAccent,
                                false,
                                theme,
                            )
                            .h(px(24.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.store.update(cx, |s, cx| {
                                    let lang = s.prefs.lang;
                                    if let Some(tab) = s.active_tab_mut() {
                                        let mut next = tab.doc.clone();
                                        color_lab::set_phys_raw(&mut next, ppu_x, ppu_x, unit);
                                        tab.push_edit(
                                            tr(lang, "同步 pHYs X=Y", "Sync pHYs X=Y"),
                                            next,
                                        );
                                        cx.notify();
                                    }
                                });
                            })),
                        )
                    }),
            )
    }

    fn render_text_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let entry = metadata::extract_text_entries(doc)
            .into_iter()
            .find(|e| e.chunk_id == chunk_id);

        let compressed = entry.as_ref().map(|e| e.compressed).unwrap_or(false);
        let lang_tag = entry.as_ref().and_then(|e| e.language_tag.clone());

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .child(tr(lang, "文本元数据", "Text Metadata")),
                    )
                    .child(
                        div()
                            .flex()
                            .gap(px(4.0))
                            .child(pill_badge(
                                if compressed {
                                    tr(lang, "zlib 压缩", "Compressed")
                                } else {
                                    tr(lang, "明文", "Plain")
                                },
                                theme.info_soft,
                                theme.info,
                            ))
                            .when_some(lang_tag, |el, lt| {
                                el.child(pill_badge(lt, theme.slate_badge_bg, theme.slate_badge_fg))
                            }),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "关键词 Keyword", "Keyword")),
                    )
                    .child(self.text_keyword_input.clone()),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(3.0))
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_secondary)
                            .child(tr(lang, "文本内容", "Text Content")),
                    )
                    .child(self.text_body_input.clone()),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.0))
                    .w_full()
                    .child(
                        rounded_button(
                            "exp-text-apply",
                            tr(lang, "保存修改", "Save"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(28.0))
                        .text_xs()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let kw = this.text_keyword_input.read(cx).value().to_string();
                            let body = this.text_body_input.read(cx).value().to_string();
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                let Some(tab) = s.active_tab_mut() else {
                                    return;
                                };
                                let mut next = tab.doc.clone();
                                match metadata::update_text_entry(&mut next, chunk_id, &kw, &body) {
                                    Ok(()) => {
                                        tab.push_edit(
                                            tr(lang, "修改文本数据块", "Edit text chunk"),
                                            next,
                                        );
                                        s.prefs.show_toast(
                                            ToastLevel::Success,
                                            tr(
                                                lang,
                                                "已保存文本修改并更新 CRC",
                                                "Saved text edit and updated CRC",
                                            ),
                                        );
                                    }
                                    Err(err) => {
                                        s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                                    }
                                }
                                cx.notify();
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-text-copy",
                            tr(lang, "复制", "Copy"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(28.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            let text = this.text_body_input.read(cx).value().to_string();
                            cx.write_to_clipboard(ClipboardItem::new_string(text));
                            this.store.update(cx, |s, cx| {
                                s.prefs.show_toast(
                                    ToastLevel::Success,
                                    tr(s.prefs.lang, "已复制文本到剪贴板", "Copied text"),
                                );
                                cx.notify();
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-text-new-chunk",
                            tr(lang, "+ 新建", "+ New"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .h(px(28.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                let Some(tab) = s.active_tab_mut() else {
                                    return;
                                };
                                let mut next = tab.doc.clone();
                                let new_chunk =
                                    metadata::make_text_chunk(&mut next, "Note", "New PNG note");
                                let new_id = new_chunk.id;
                                let pos = insert_index_before_iend(&next);
                                next.chunks.insert(pos, new_chunk);
                                tab.push_edit(
                                    tr(lang, "新建 tEXt 文本块", "Add new tEXt chunk"),
                                    next,
                                );
                                tab.selected_chunk_id = Some(new_id);
                                cx.notify();
                            });
                        })),
                    ),
            )
    }

    fn render_time_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let parsed = parse_time_chunk_direct(chunk);
        let iso = parsed
            .map(|(y, mo, d, h, mi, s)| {
                format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02} UTC")
            })
            .unwrap_or_else(|| tr(lang, "无效的 7 字节时间戳", "Invalid 7-byte tIME").to_string());

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(
                div()
                    .px(px(9.0))
                    .py(px(7.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .font(mono_font())
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_xs()
                    .text_color(theme.accent)
                    .child(iso),
            )
            .child(
                div()
                    .flex()
                    .gap(px(5.0))
                    .w_full()
                    .child(
                        compact_button(
                            "exp-time-minus1y",
                            tr(lang, "-1 年", "-1y"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let (y, mo, d, h, mi, sec) = parsed.unwrap_or_else(utc_now_ymd_hms);
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                let Some(tab) = s.active_tab_mut() else {
                                    return;
                                };
                                let mut next = tab.doc.clone();
                                let ny = y.saturating_sub(1).max(1970);
                                let yb = ny.to_be_bytes();
                                let data = vec![yb[0], yb[1], mo, d, h, mi, sec];
                                if next.replace_chunk_data(chunk_id, data, true).is_ok() {
                                    tab.push_edit(tr(lang, "tIME -1 年", "tIME -1 year"), next);
                                    cx.notify();
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-time-plus1y",
                            tr(lang, "+1 年", "+1y"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let (y, mo, d, h, mi, sec) = parsed.unwrap_or_else(utc_now_ymd_hms);
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                let Some(tab) = s.active_tab_mut() else {
                                    return;
                                };
                                let mut next = tab.doc.clone();
                                let ny = y.saturating_add(1);
                                let yb = ny.to_be_bytes();
                                let data = vec![yb[0], yb[1], mo, d, h, mi, sec];
                                if next.replace_chunk_data(chunk_id, data, true).is_ok() {
                                    tab.push_edit(tr(lang, "tIME +1 年", "tIME +1 year"), next);
                                    cx.notify();
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "exp-time-now",
                            tr(lang, "设为当前 UTC", "Now UTC"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let (y, mo, d, h, mi, sec) = utc_now_ymd_hms();
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                let Some(tab) = s.active_tab_mut() else {
                                    return;
                                };
                                let mut next = tab.doc.clone();
                                let yb = y.to_be_bytes();
                                let data = vec![yb[0], yb[1], mo, d, h, mi, sec];
                                if next.replace_chunk_data(chunk_id, data, true).is_ok() {
                                    tab.push_edit(
                                        tr(lang, "更新 tIME 为当前 UTC", "Set tIME to now"),
                                        next,
                                    );
                                    s.prefs.show_toast(
                                        ToastLevel::Success,
                                        format!(
                                            "{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{sec:02} UTC"
                                        ),
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            )
    }

    fn render_exif_viewer(&self, doc: &PngDocument, lang: Lang, theme: &ThemeColors) -> Div {
        let Some(exif) = metadata::parse_exif_info(doc) else {
            return div().text_xs().text_color(theme.text_muted).child(tr(
                lang,
                "无法解析 EXIF TIFF 标签",
                "Unable to parse EXIF tags",
            ));
        };

        let mut tags_col = div().flex().flex_col().w_full().min_w_0();
        if exif.tags.is_empty() {
            tags_col = tags_col.child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(lang, "未解析到可读标签", "No readable EXIF tags parsed")),
            );
        } else {
            let total = exif.tags.len();
            for (idx, tag) in exif.tags.iter().enumerate() {
                let is_last = idx + 1 == total;
                tags_col = tags_col.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .py(px(5.0))
                        .when(!is_last, |el| {
                            el.border_b_1().border_color(theme.border_subtle)
                        })
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(4.0))
                                .flex_shrink_0()
                                .child(
                                    div()
                                        .font(mono_font())
                                        .text_size(px(10.0))
                                        .text_color(theme.text_muted)
                                        .child(format!("0x{:04X}", tag.tag_id)),
                                )
                                .child(
                                    div()
                                        .font(ui_font_medium())
                                        .text_xs()
                                        .text_color(theme.text_secondary)
                                        .child(tag.name.clone()),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_xs()
                                .text_color(theme.text_primary)
                                .truncate()
                                .child(tag.value.clone()),
                        ),
                );
            }
        }

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .child(tr(lang, "EXIF 标签表", "EXIF Tags")),
                    )
                    .when(exif.has_gps, |el| {
                        el.child(icon_pill_badge(
                            IconName::AlertTriangle,
                            11.0,
                            tr(lang, "含 GPS", "GPS"),
                            theme.danger_soft,
                            theme.danger,
                        ))
                    }),
            )
            .child(key_value_row(
                tr(lang, "字节序", "Byte Order"),
                exif.byte_order,
                theme,
            ))
            .child(tags_col)
    }

    fn render_iccp_viewer(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let info = color_lab::read_iccp_info(doc);
        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .when_some(info, |el, (name, raw_len)| {
                el.child(key_value_row(tr(lang, "配置名", "Profile"), name, theme))
                    .child(key_value_row(
                        tr(lang, "压缩大小", "Compressed"),
                        format_bytes(chunk.data.len()),
                        theme,
                    ))
                    .child(key_value_row(
                        tr(lang, "解压大小", "Decompressed"),
                        format!("{} ({raw_len} B)", format_bytes(raw_len)),
                        theme,
                    ))
            })
            .child(
                compact_button(
                    "exp-iccp-remove",
                    tr(lang, "移除 iCCP 配置文件", "Remove iCCP Profile"),
                    ButtonVariant::Danger,
                    false,
                    theme,
                )
                .w_full()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if color_lab::remove_iccp(&mut next) {
                                tab.push_edit(tr(lang, "移除 iCCP 色彩配置", "Remove iCCP"), next);
                                s.prefs.show_toast(
                                    ToastLevel::Success,
                                    tr(lang, "已移除 iCCP 数据块", "Removed iCCP chunk"),
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            )
    }

    fn render_actl_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (num_frames, num_plays, def_is_f0) = if let Some(anim) = apng::parse_apng_info(doc) {
            (anim.num_frames, anim.num_plays, anim.default_image_is_frame_0)
        } else if chunk.data.len() == 8 {
            (
                u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]]),
                u32::from_be_bytes([chunk.data[4], chunk.data[5], chunk.data[6], chunk.data[7]]),
                false,
            )
        } else {
            (0, 0, false)
        };

        let plays_text = if num_plays == 0 {
            tr(lang, "0 (无限循环)", "0 (Infinite)").to_string()
        } else {
            format!("{num_plays}")
        };

        let loop_presets = [
            (0u32, tr(lang, "无限", "Inf")),
            (1u32, tr(lang, "1 次", "1x")),
            (3u32, tr(lang, "3 次", "3x")),
            (5u32, tr(lang, "5 次", "5x")),
        ];
        let mut loop_row = div().flex().gap(px(4.0)).w_full();
        for (p, lbl) in loop_presets {
            loop_row = loop_row.child(
                compact_button(
                    ("exp-actl-loop", p as u64),
                    lbl,
                    ButtonVariant::Secondary,
                    num_plays == p,
                    theme,
                )
                .flex_1()
                .h(px(25.0))
                .px(px(4.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_loop_count(&mut next, p).is_ok() {
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => format!("设置 APNG 循环次数为 {p}"),
                                        Lang::En => format!("Set APNG loops to {p}"),
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .child(key_value_row(
                tr(lang, "总帧数", "Frames"),
                format!("{num_frames}"),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "循环次数", "Loop Count"),
                plays_text,
                theme,
            ))
            .child(key_value_row(
                tr(lang, "默认图为首帧", "Default is Frame 0"),
                if def_is_f0 {
                    tr(lang, "是", "Yes")
                } else {
                    tr(lang, "否", "No")
                },
                theme,
            ))
            .child(loop_row)
    }

    fn render_fctl_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let anim = apng::parse_apng_info(doc);
        let frame_opt = anim
            .as_ref()
            .and_then(|a| a.frames.iter().find(|f| f.fctl_chunk_id == chunk.id).cloned())
            .or_else(|| parse_fctl_direct(chunk));

        let Some(frame) = frame_opt else {
            return div().text_xs().text_color(theme.danger).child(tr(
                lang,
                "fcTL 长度异常（应为 26 字节）",
                "Invalid fcTL length (expected 26 bytes)",
            ));
        };

        let frame_idx = frame.frame_index;
        let cur_ms = frame.delay_ms();
        let cur_dispose = frame.dispose_op;
        let cur_blend = frame.blend_op;

        let mut delay_row = div().flex().flex_wrap().gap(px(4.0)).w_full();
        for (btn_idx, (lbl, target_ms)) in [
            ("-20ms", cur_ms.saturating_sub(20).max(10)),
            ("+20ms", cur_ms.saturating_add(20).min(5000)),
            ("60ms", 60),
            ("100ms", 100),
            ("200ms", 200),
        ]
        .into_iter()
        .enumerate()
        {
            delay_row = delay_row.child(
                compact_button(
                    ("exp-fctl-delay", btn_idx as u64),
                    lbl,
                    ButtonVariant::Secondary,
                    cur_ms == target_ms && !lbl.starts_with('-') && !lbl.starts_with('+'),
                    theme,
                )
                .font(mono_font())
                .h(px(23.0))
                .px(px(6.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_frame_delay(
                                &mut next,
                                frame_idx,
                                target_ms as u16,
                                1000,
                            )
                            .is_ok()
                            {
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => {
                                            format!("修改第 {} 帧时长为 {target_ms}ms", frame_idx + 1)
                                        }
                                        Lang::En => {
                                            format!("Set frame #{} delay to {target_ms}ms", frame_idx + 1)
                                        }
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        let mut dispose_row = div().flex().flex_wrap().gap(px(4.0)).w_full();
        for op in [ApngDisposeOp::None, ApngDisposeOp::Background, ApngDisposeOp::Previous] {
            dispose_row = dispose_row.child(
                compact_button(
                    ("exp-fctl-disp", op.as_u8() as u64),
                    tr(lang, op.label_zh(), op.label_en()),
                    ButtonVariant::Secondary,
                    cur_dispose == op,
                    theme,
                )
                .h(px(23.0))
                .px(px(7.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_frame_ops(&mut next, frame_idx, op, cur_blend).is_ok() {
                                tab.push_edit(
                                    tr(lang, "修改 APNG 清除模式", "Update APNG dispose_op"),
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        let mut blend_row = div().flex().gap(px(4.0)).w_full();
        for op in [ApngBlendOp::Source, ApngBlendOp::Over] {
            blend_row = blend_row.child(
                compact_button(
                    ("exp-fctl-blend", op.as_u8() as u64),
                    tr(lang, op.label_zh(), op.label_en()),
                    ButtonVariant::Secondary,
                    cur_blend == op,
                    theme,
                )
                .flex_1()
                .h(px(23.0))
                .px(px(6.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_frame_ops(&mut next, frame_idx, cur_dispose, op).is_ok()
                            {
                                tab.push_edit(
                                    tr(lang, "修改 APNG 混合模式", "Update APNG blend_op"),
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .child(match lang {
                                Lang::Zh => format!("APNG 第 {} 帧", frame_idx + 1),
                                Lang::En => format!("APNG Frame #{}", frame_idx + 1),
                            }),
                    )
                    .child(
                        compact_button(
                            "exp-fctl-preview-frame",
                            tr(lang, "画布定位此帧", "Show Frame"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .h(px(22.0))
                        .px(px(7.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                if let Some(tab) = s.active_tab_mut() {
                                    tab.apng_playing = false;
                                    tab.apng_frame_index = frame_idx;
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            )
            .child(key_value_row(
                tr(lang, "序列号", "Sequence"),
                format!("{}", frame.sequence_number),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "尺寸 / 偏移", "Size / Offset"),
                format!(
                    "{}×{} @ ({},{})",
                    frame.width, frame.height, frame.x_offset, frame.y_offset
                ),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "帧延迟", "Delay"),
                format!("{}/{} s ({cur_ms} ms)", frame.delay_num, frame.delay_den),
                theme,
            ))
            .child(delay_row)
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "清除方式 (dispose_op)", "Dispose Op")),
            )
            .child(dispose_row)
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "混合方式 (blend_op)", "Blend Op")),
            )
            .child(blend_row)
    }

    fn render_fdat_viewer(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let seq = if chunk.data.len() >= 4 {
            Some(u32::from_be_bytes([
                chunk.data[0],
                chunk.data[1],
                chunk.data[2],
                chunk.data[3],
            ]))
        } else {
            None
        };
        let payload_len = chunk.data.len().saturating_sub(4);
        let owner_frame = apng::parse_apng_info(doc).and_then(|a| {
            a.frames
                .into_iter()
                .find(|f| f.data_chunk_ids.contains(&chunk.id))
        });

        div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .w_full()
            .child(key_value_row(
                tr(lang, "序列号", "Sequence"),
                seq.map(|v| v.to_string()).unwrap_or_else(|| "?".to_string()),
                theme,
            ))
            .child(key_value_row(
                tr(lang, "压缩像素流", "Zlib Payload"),
                format!("{} ({payload_len} B)", format_bytes(payload_len)),
                theme,
            ))
            .when_some(owner_frame, |el, frame| {
                let fctl_id = frame.fctl_chunk_id;
                el.child(key_value_row(
                    tr(lang, "所属动画帧", "Parent Frame"),
                    format!("#{} ({} ms)", frame.frame_index + 1, frame.delay_ms()),
                    theme,
                ))
                .child(
                    compact_button(
                        "exp-fdat-jump-fctl",
                        tr(lang, "跳转到对应 fcTL", "Jump to fcTL"),
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .w_full()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |s, cx| {
                            if let Some(tab) = s.active_tab_mut() {
                                tab.selected_chunk_id = Some(fctl_id);
                                cx.notify();
                            }
                        });
                    })),
                )
            })
    }

    fn render_generic_chunk_viewer(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let snippet = ascii_snippet(&chunk.data, 128);
        let idat_summary = if chunk.chunk_type == ChunkType::IDAT {
            let count = doc.chunks_of_type(ChunkType::IDAT).count();
            let total: usize = doc
                .chunks_of_type(ChunkType::IDAT)
                .map(|c| c.data.len())
                .sum();
            Some((count, total))
        } else {
            None
        };

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .when_some(idat_summary, |el, (cnt, tot)| {
                el.child(key_value_row(
                    tr(lang, "全部 IDAT 流", "Total IDAT Stream"),
                    format!("{cnt} chunks · {}", format_bytes(tot)),
                    theme,
                ))
            })
            .child(
                div()
                    .w_full()
                    .p(px(8.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .font(mono_font())
                    .text_size(px(11.0))
                    .line_height(px(15.0))
                    .text_color(theme.text_secondary)
                    .child(if snippet.is_empty() {
                        tr(lang, "<空载荷 0 字节>", "<Empty 0-byte payload>").to_string()
                    } else {
                        snippet
                    }),
            )
            .child(
                compact_button(
                    "exp-generic-open-hex",
                    tr(lang, "在 8 字节 Hex 中编辑", "Edit in 8-Byte Hex"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .w_full()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.switch_expert_sub_tab(ExpertDetailSubTab::Hex, cx);
                })),
            )
    }

    // -----------------------------------------------------------------------
    // Progressive Expert Mode B: Laser-Aligned 8-Byte Hex Dump & Byte Patcher
    // -----------------------------------------------------------------------

    fn render_hex_body(
        &self,
        chunk: Option<&PngChunk>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let Some(chunk) = chunk else {
            return div()
                .py(px(14.0))
                .text_xs()
                .text_color(theme.text_muted)
                .child(tr(lang, "请先选择一个数据块", "Select a chunk first"));
        };

        let total = chunk.data.len();
        let page_offset = if total == 0 {
            0
        } else {
            self.hex_page_offset
                .min(total.saturating_sub(1) / HEX_BYTES_PER_PAGE * HEX_BYTES_PER_PAGE)
        };
        let rows = forensics::format_hex_dump(&chunk.data, HEX_ROWS_PER_PAGE, page_offset);
        let page_end = (page_offset + HEX_BYTES_PER_PAGE).min(total);
        let has_prev = page_offset > 0;
        let has_next = page_end < total;

        let mut dump_col = div().flex().flex_col().gap(px(1.5)).w_full().min_w_0();
        if rows.is_empty() {
            dump_col = dump_col.child(
                div()
                    .py(px(12.0))
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "载荷为空（0 B），可在下方补丁器追加字节。",
                        "Empty payload (0 B). Use the patcher below to append bytes.",
                    )),
            );
        } else {
            // Split each 16-byte HexRow into two laser-aligned 8-byte rows fitting cleanly at 296–316px.
            let mut sub_rows: Vec<(usize, String, String)> = Vec::with_capacity(rows.len() * 2);
            for r in rows {
                let (hex_hi, hex_lo) = match r.hex_bytes.split_once("  ") {
                    Some((hi, lo)) => (hi, Some(lo)),
                    None => (r.hex_bytes.as_str(), None),
                };
                let ascii_split = r.ascii.len().min(8);
                let (asc_hi, asc_lo) = r.ascii.split_at(ascii_split);
                sub_rows.push((r.offset, format!("{hex_hi:<23}"), asc_hi.to_string()));
                if let Some(lo) = hex_lo {
                    if !lo.is_empty() {
                        sub_rows.push((r.offset + 8, format!("{lo:<23}"), asc_lo.to_string()));
                    }
                }
            }

            for (row_off, hex_part, ascii_part) in sub_rows {
                let hover_bg = theme.surface_hover;
                dump_col = dump_col.child(
                    div()
                        .id(("exp-hex-row", row_off as u64))
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .w_full()
                        .px(px(4.0))
                        .py(px(1.5))
                        .rounded(px(4.0))
                        .font(mono_font())
                        .text_size(px(10.0))
                        .line_height(px(14.0))
                        .whitespace_nowrap()
                        .cursor_pointer()
                        .hover(move |s| s.bg(hover_bg))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.hex_offset_input
                                .update(cx, |inp, cx| inp.set_value(format!("0x{row_off:X}"), cx));
                        }))
                        .child(
                            div()
                                .text_color(theme.accent)
                                .flex_shrink_0()
                                .child(format!("{row_off:06X}")),
                        )
                        .child(
                            div()
                                .text_color(theme.text_primary)
                                .flex_shrink_0()
                                .child(hex_part),
                        )
                        .child(div().flex_1())
                        .child(
                            div()
                                .text_color(theme.teal)
                                .flex_shrink_0()
                                .child(ascii_part),
                        ),
                );
            }
        }

        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .min_w_0()
            // Range + paging controls
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(4.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .min_w_0()
                            .child(chunk_tag_pill(&chunk.chunk_type, theme))
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .text_color(theme.text_secondary)
                                    .truncate()
                                    .child(format!("0x{page_offset:X}..0x{page_end:X} / {total}B")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(3.0))
                            .flex_shrink_0()
                            .when(has_prev, |el| {
                                el.child(
                                    compact_button(
                                        "exp-hex-start",
                                        "0x0",
                                        ButtonVariant::Ghost,
                                        false,
                                        theme,
                                    )
                                    .h(px(22.0))
                                    .px(px(5.0))
                                    .font(mono_font())
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.hex_page_offset = 0;
                                        cx.notify();
                                    })),
                                )
                            })
                            .child(
                                compact_button(
                                    "exp-hex-prev",
                                    tr(lang, "上页", "Prev"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(22.0))
                                .px(px(6.0))
                                .when(!has_prev, |el| el.opacity(0.42))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if has_prev {
                                        this.hex_page_offset =
                                            page_offset.saturating_sub(HEX_BYTES_PER_PAGE);
                                        cx.notify();
                                    }
                                })),
                            )
                            .child(
                                compact_button(
                                    "exp-hex-next",
                                    tr(lang, "下页", "Next"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(22.0))
                                .px(px(6.0))
                                .when(!has_next, |el| el.opacity(0.42))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    if has_next {
                                        this.hex_page_offset = page_offset + HEX_BYTES_PER_PAGE;
                                        cx.notify();
                                    }
                                })),
                            ),
                    ),
            )
            // Crisp 8-byte hex surface
            .child(
                div()
                    .w_full()
                    .min_w_0()
                    .p(px(6.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(dump_col),
            )
            .child(
                div()
                    .text_size(px(10.5))
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "点击任意行可自动填入下方偏移量",
                        "Click any row to fill offset below",
                    )),
            )
            .child(bento_divider(theme))
            // Byte Patcher inputs & commit buttons
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .w(px(88.0))
                            .flex_shrink_0()
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .child(tr(lang, "偏移 Offset", "Offset")),
                            )
                            .child(self.hex_offset_input.clone()),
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
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .child(tr(lang, "字节 Hex Bytes", "Hex Bytes")),
                            )
                            .child(self.hex_bytes_input.clone()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .flex_col()
                    .gap(px(5.0))
                    .w_full()
                    .child(
                        rounded_button(
                            "exp-hex-patch-fix",
                            tr(lang, "写入并重算 CRC", "Patch + Recalc CRC"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .w_full()
                        .h(px(30.0))
                        .text_xs()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_hex_patch(true, cx);
                        })),
                    )
                    .child(
                        rounded_button(
                            "exp-hex-patch-raw",
                            tr(lang, "原始写入(保留CRC)", "Raw Patch (Keep CRC)"),
                            ButtonVariant::Danger,
                            false,
                            theme,
                        )
                        .w_full()
                        .h(px(28.0))
                        .text_xs()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_hex_patch(false, cx);
                        })),
                    ),
            )
    }
}

impl Render for ExpertInspectorView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (theme, lang, active_rail_tab, expert_details_open, inspector_tab) = {
            let store = self.store.read(cx);
            (
                store.prefs.theme_colors(),
                store.prefs.lang,
                store.prefs.active_rail_tab,
                store.prefs.expert_details_open,
                store.prefs.expert_inspector_tab,
            )
        };

        self.sync_state_with_active_tab(
            theme,
            active_rail_tab,
            expert_details_open,
            inspector_tab,
            window,
            cx,
        );

        let snap = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                let offsets = tab.doc.current_chunk_offsets();
                let selected_idx = tab
                    .selected_chunk_id
                    .and_then(|id| tab.doc.chunk_index_by_id(id));
                let selected_chunk = selected_idx.and_then(|i| tab.doc.chunks.get(i).cloned());
                let selected_offset = selected_idx
                    .and_then(|i| offsets.get(i).copied())
                    .unwrap_or(8);
                let raw_filters = tab
                    .mod_decode
                    .as_ref()
                    .map(|d| d.raw_scanline_filters.clone())
                    .unwrap_or_default();
                let palette_indices = tab
                    .mod_decode
                    .as_ref()
                    .and_then(|d| d.palette_indices.clone());
                RenderTabSnapshot {
                    tab_id: tab.id,
                    doc: tab.doc.clone(),
                    selected_idx,
                    selected_chunk,
                    selected_offset,
                    safety_mode: tab.safety_mode,
                    overlay_mode: tab.overlay_mode,
                    apng_frame_index: tab.apng_frame_index,
                    raw_filters,
                    palette_indices,
                    has_decoded_image: tab.mod_decode.is_some(),
                    has_raw_bytes: tab.raw_source_bytes.is_some(),
                    live_align: tab.live_align,
                    active_spotlight_id: tab.stego_spotlight.as_ref().map(|sp| sp.finding_id),
                }
            })
        };

        let is_repair = active_rail_tab == ToolRailTab::Repair;
        let panel_title = if is_repair {
            tr(lang, "智能修复", "Smart Repair")
        } else {
            tr(lang, "深层取证", "Deep Forensics")
        };

        let header_status: Option<(SharedString, Hsla)> = snap.as_ref().map(|s| {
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
        });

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
                    .items_baseline()
                    .gap(px(8.0))
                    .min_w_0()
                    .flex_1()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(14.0))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(panel_title),
                    )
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
            Some(ref s) if is_repair => self.render_repair_panel(s, lang, &theme, cx),
            Some(RenderTabSnapshot {
                tab_id,
                doc,
                selected_idx,
                selected_chunk,
                selected_offset,
                safety_mode,
                overlay_mode,
                apng_frame_index,
                raw_filters,
                palette_indices,
                has_decoded_image,
                has_raw_bytes: _,
                live_align: _,
                active_spotlight_id,
            }) => self.render_forensics_panel(
                tab_id,
                &doc,
                selected_idx,
                selected_chunk.as_ref(),
                selected_offset,
                safety_mode,
                overlay_mode,
                apng_frame_index,
                &raw_filters,
                palette_indices.as_deref(),
                has_decoded_image,
                active_spotlight_id,
                lang,
                &theme,
                cx,
            ),
        };

        let (scroll_id, scroll_handle) = if is_repair {
            ("v2-repair-drawer-scroll", &self.repair_scroll_handle)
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
        let ihdr_id = doc.insert_chunk(0, ChunkType::IHDR, vec![0u8; 13]).unwrap();
        let idat_id = doc.insert_chunk(1, ChunkType::IDAT, vec![0xAA; 32]).unwrap();
        let iend_id = doc.insert_chunk(2, ChunkType::IEND, Vec::new()).unwrap();

        let offsets = doc.current_chunk_offsets();
        let idat_payload_at_10 = offsets[1] + 8 + 10;
        let hit = resolve_hex_jump_target(&doc, &[2, 1], Some(idat_payload_at_10));
        assert_eq!(hit, Some((idat_id, "IDAT".to_string(), 10)));

        // File offset past EOF (e.g. IEND trailing data) falls back to chunk_indices[0] (IEND)
        let eof_offset = offsets[2] + 12;
        let eof_hit = resolve_hex_jump_target(&doc, &[2], Some(eof_offset));
        assert_eq!(eof_hit, Some((iend_id, "IEND".to_string(), 0)));

        // Missing file_offset uses chunk_indices[0]
        let idx_hit = resolve_hex_jump_target(&doc, &[0], None);
        assert_eq!(idx_hit, Some((ihdr_id, "IHDR".to_string(), 0)));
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
}
