use std::collections::HashSet;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::prelude::*;
use gpui::{
    AnyElement, ClipboardItem, Context, Div, DragMoveEvent, ElementId, Entity, FontWeight, Hsla,
    MouseButton, Pixels, Point, Render, RenderImage, ScrollHandle, SharedString, Stateful, Window,
    div, point, px, relative, rgb,
};
use lovely_png_core::apng::{
    ApngAnimation, ApngForensicsReport, analyze_apng_forensics, parse_apng_info,
    reorder_apng_frames, update_frame_delay, update_loop_count,
};
use lovely_png_core::color_lab::{
    PaletteEntry, read_iccp_info, read_palette, remove_bkgd, remove_gamma, remove_iccp,
    set_bkgd_rgb, set_chrm, set_gamma, set_palette_alpha, set_palette_color, set_phys_dpi,
    set_srgb, swap_palette_entries,
};
use lovely_png_core::metadata::{
    AiGenerationInfo, AiSource, PrivacyReport, PrivacyRisk, extract_ai_info, make_itxt_chunk,
    make_text_chunk, make_time_chunk, scan_privacy_report, set_time_chunk, strip_privacy_metadata,
    update_sd_prompt, upsert_text_entry,
};
use lovely_png_core::optimize::{
    OptimizationPreview, OptimizeOptions, SizeBreakdown, analyze_size_breakdown,
    estimate_optimization_preview, optimize_png,
};
use lovely_png_core::{
    ChrmInfo, ChunkCategory, ChunkId, ChunkType, ColorType, DecodeOutput, EditSafetyMode, IhdrInfo,
    ImageSourceFormat, PngChunk, PngDocument, PresetBlockKind, PreviewOptions, RgbaImageBuffer,
    apply_preset_block_to_doc, compute_crc, decode_document, evaluate_chunk_drop,
    list_preset_blocks,
};

use crate::components::bento::{drawer_section, drawer_section_header, drawer_section_last};
use crate::components::{
    BentoTextInput, ButtonVariant, IconName, InlineSliderState, TextInputEvent, ToastLevel,
    compact_button, icon, make_preview_thumbnail, mini_before_after_card, pill_badge,
    render_inline_slider, rgba_to_render_image, rounded_button, rounded_button_with_icon,
    status_dot,
};
use crate::i18n::{
    Lang, chunk_plain_name, color_type_label, format_bytes, format_bytes_delta, tr,
};
use crate::state::{
    AppStore, ChunkEditorModalTab, DragInsertionTone, DraggedApngFrame, DraggedChunk,
    DraggedPaletteEntry, DraggedPresetBlock, ExpertInspectorTab, HoverPreviewEffect,
    LiveDragPreview, ToolRailTab,
};
use crate::theme::{
    RADIUS_PILL, RADIUS_SUBCARD, ThemeColors, hex_hsla, mono_font, ui_font_medium,
    ui_font_semibold,
};

const THUMB_MAX_DIM: u32 = 96;
const STANDARD_GAMMA: f32 = 0.45455;
const BRIGHTER_GAMMA: f32 = 0.72;
const DEEPER_GAMMA: f32 = 0.35;
const PALETTE_COLLAPSE_THRESHOLD: usize = 48;
const AUTO_GROUP_CHUNK_THRESHOLD: usize = 16;
const IDAT_MIN_COLLAPSE_RUN: usize = 3;
const APNG_MIN_COLLAPSE_RUN: usize = 4;
const DRAWER_CHUNK_SLOT_BASE: u64 = 0xEA10_0000;
const DRAWER_PRESET_SLOT_BASE: u64 = 0xEA20_0000;
const DRAWER_TRASH_SLOT_KEY: u64 = 0xEA30_DEAD;
const PRESET_SOURCE_KEY_BASE: u64 = 0x5052_0000;

/// Category filter chips for the Chunk Manager (`块管理`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ChunkFilterKind {
    All,
    Critical,
    Color,
    Text,
    Apng,
    BadCrc,
}

impl ChunkFilterKind {
    const ALL: &'static [Self] = &[
        Self::All,
        Self::Critical,
        Self::Color,
        Self::Text,
        Self::Apng,
        Self::BadCrc,
    ];

    fn label(self, lang: Lang) -> &'static str {
        match self {
            Self::All => tr(lang, "全部", "All"),
            Self::Critical => tr(lang, "关键", "Critical"),
            Self::Color => tr(lang, "色彩", "Color"),
            Self::Text => tr(lang, "文本", "Text"),
            Self::Apng => tr(lang, "动图", "APNG"),
            Self::BadCrc => tr(lang, "异常", "Bad CRC"),
        }
    }
}

/// Kind of contiguous collapsible run in the chunk stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum ChunkRunKind {
    Idat,
    ApngFrames,
}

/// Flattened display entry in the Chunk Manager list (single chunk or collapsible run header).
#[derive(Debug, Clone, PartialEq, Eq)]
enum ChunkDisplayItem {
    Single {
        chunk_index: usize,
        in_expanded_group: bool,
    },
    GroupHeader {
        kind: ChunkRunKind,
        first_chunk_id: ChunkId,
        indices: Vec<usize>,
        total_data_bytes: usize,
        total_disk_bytes: usize,
        frame_count: usize,
        bad_crc_count: usize,
        expanded: bool,
    },
}

/// Matte presets for `bKGD`: None (clear), Cream, Charcoal, Soft Gray, Blush.
const MATTE_PRESETS: [(Option<[u8; 3]>, &str, &str); 5] = [
    (None, "无", "None"),
    (Some([251, 247, 240]), "奶油", "Cream"),
    (Some([24, 28, 36]), "深炭", "Charcoal"),
    (Some([226, 232, 240]), "柔灰", "Soft Gray"),
    (Some([253, 232, 236]), "浅粉", "Blush"),
];

const DPI_PRESETS: [(f32, &str); 3] = [(72.0, "72 DPI"), (150.0, "150 DPI"), (300.0, "300 DPI")];

const INSERT_CHUNK_PRESETS: [&str; 8] = [
    "tEXt", "iTXt", "gAMA", "sRGB", "cHRM", "bKGD", "pHYs", "tIME",
];

// ---------------------------------------------------------------------------
// Floating Drag Ghost Previews
// ---------------------------------------------------------------------------

struct BlockDragGhost {
    label: String,
    plain_name: String,
    from_index: usize,
    category: ChunkCategory,
    lang: Lang,
    theme: ThemeColors,
}

impl Render for BlockDragGhost {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let (cat_bg, cat_fg) = self.theme.category_colors(self.category);
        div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .px(px(11.0))
            .py(px(7.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(self.theme.card_bg)
            .border_1()
            .border_color(cat_fg.opacity(0.65))
            .shadow(self.theme.floating_shadow())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(icon(IconName::GripVertical, 12.0, self.theme.text_muted))
                    .child(status_dot(cat_fg))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(self.theme.text_primary)
                            .whitespace_nowrap()
                            .child(self.plain_name.clone()),
                    )
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(1.0))
                            .rounded(px(5.0))
                            .bg(cat_bg)
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_xs()
                            .text_color(cat_fg)
                            .child(self.label.clone()),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_xs()
                            .text_color(self.theme.text_muted)
                            .child(format!("#{}", self.from_index)),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(self.theme.text_secondary)
                    .whitespace_nowrap()
                    .child(tr(
                        self.lang,
                        "拖到槽位实时渲染 · 拖到顶栏标签跨图复制",
                        "Drop on slot to reorder · Drop on topbar tab to copy",
                    )),
            )
    }
}

struct PresetDragGhost {
    icon_name: IconName,
    title: String,
    chunk_type: ChunkType,
    accent_hex: u32,
    lang: Lang,
    theme: ThemeColors,
}

impl Render for PresetDragGhost {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let accent = hex_hsla(self.accent_hex);
        div()
            .flex()
            .flex_col()
            .gap(px(3.0))
            .px(px(11.0))
            .py(px(7.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(self.theme.card_bg)
            .border_1()
            .border_color(accent.opacity(0.75))
            .shadow(self.theme.floating_shadow())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(icon(self.icon_name, 13.0, accent))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(self.theme.text_primary)
                            .whitespace_nowrap()
                            .child(self.title.clone()),
                    )
                    .child(
                        div()
                            .px(px(6.0))
                            .py(px(1.0))
                            .rounded(px(5.0))
                            .bg(accent.opacity(if self.theme.is_dark { 0.22 } else { 0.14 }))
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_xs()
                            .text_color(accent)
                            .child(self.chunk_type.display_string()),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(self.theme.text_secondary)
                    .whitespace_nowrap()
                    .child(tr(
                        self.lang,
                        "拖入列表、画布或顶栏标签生效",
                        "Drop on list, canvas, or any topbar tab",
                    )),
            )
    }
}

struct PaletteDragGhost {
    index: u8,
    rgb: [u8; 3],
    theme: ThemeColors,
}

impl Render for PaletteDragGhost {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let hex =
            ((self.rgb[0] as u32) << 16) | ((self.rgb[1] as u32) << 8) | (self.rgb[2] as u32);
        let text_col = contrast_text_for_rgb(self.rgb);

        div()
            .flex()
            .items_center()
            .justify_center()
            .gap(px(5.0))
            .px(px(10.0))
            .py(px(6.0))
            .rounded(px(10.0))
            .bg(rgb(hex))
            .border_2()
            .border_color(self.theme.accent)
            .shadow(self.theme.floating_shadow())
            .font(mono_font())
            .font_weight(FontWeight::SEMIBOLD)
            .text_xs()
            .text_color(text_col)
            .child(format!("#{}", self.index))
    }
}

struct ApngFrameDragGhost {
    frame_index: usize,
    delay_ms: u32,
    lang: Lang,
    theme: ThemeColors,
}

impl Render for ApngFrameDragGhost {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let label = match self.lang {
            Lang::Zh => format!("第 {} 帧 · {} ms", self.frame_index + 1, self.delay_ms),
            Lang::En => format!("Frame #{} · {} ms", self.frame_index + 1, self.delay_ms),
        };
        div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .px(px(12.0))
            .py(px(6.0))
            .rounded(px(RADIUS_PILL))
            .bg(self.theme.card_bg)
            .border_1()
            .border_color(self.theme.accent)
            .shadow(self.theme.floating_shadow())
            .font(ui_font_semibold())
            .text_xs()
            .text_color(self.theme.accent)
            .child(label)
    }
}

// ---------------------------------------------------------------------------
// Cached Per-Revision Drawer Analysis & Mini Thumbnails
// ---------------------------------------------------------------------------

struct DrawerCache {
    tab_id: u64,
    render_revision: u64,

    // Cached mini preview thumbnails (disposed via `window.drop_image` when invalidated)
    thumb_base: Option<Arc<RenderImage>>,
    thumb_gamma_target: f32,
    thumb_gamma_after: Option<Arc<RenderImage>>,

    // Cached document analysis results for Palette / Optimize / Privacy panels
    size_breakdown: SizeBreakdown,
    opt_preview: OptimizationPreview,
    privacy_report: PrivacyReport,
    ai_info: Option<AiGenerationInfo>,
    apng_info: Option<ApngAnimation>,
    apng_forensics: Option<ApngForensicsReport>,
    iccp_info: Option<(String, usize)>,
}

impl DrawerCache {
    /// Safely releases all cached GPU thumbnail textures on the active window.
    fn drop_thumbnails(&mut self, window: &mut Window) {
        for slot in [&mut self.thumb_base, &mut self.thumb_gamma_after] {
            if let Some(handle) = slot.take() {
                let _ = window.drop_image(handle);
            }
        }
    }

    fn build(
        tab_id: u64,
        render_revision: u64,
        doc: &PngDocument,
        decoded: Option<&DecodeOutput>,
    ) -> Self {
        let size_breakdown = analyze_size_breakdown(doc);
        let opt_preview = estimate_optimization_preview(doc);
        let privacy_report = scan_privacy_report(doc);
        let ai_info = extract_ai_info(doc);
        let apng_info = parse_apng_info(doc);
        let apng_forensics = if apng_info.is_some() {
            analyze_apng_forensics(doc)
        } else {
            None
        };
        let iccp_info = read_iccp_info(doc);

        let mut thumb_base = None;
        let mut thumb_gamma_target = BRIGHTER_GAMMA;
        let mut thumb_gamma_after = None;

        if let Some(dec) = decoded {
            let small_base = make_preview_thumbnail(&dec.image, THUMB_MAX_DIM);
            thumb_base = Some(rgba_to_render_image(&small_base));

            let current_g = dec.gamma.unwrap_or(STANDARD_GAMMA);
            thumb_gamma_target = if current_g >= 0.65 {
                STANDARD_GAMMA
            } else {
                BRIGHTER_GAMMA
            };

            let pixel_count = (dec.image.width as u64).saturating_mul(dec.image.height as u64);
            let gamma_buf = if pixel_count <= 512 * 512 {
                decode_document(
                    doc,
                    &PreviewOptions {
                        apply_gamma: true,
                        override_gamma: Some(thumb_gamma_target),
                        ..Default::default()
                    },
                )
                .map(|d| make_preview_thumbnail(&d.image, THUMB_MAX_DIM))
                .unwrap_or_else(|_| apply_gamma_lut_preview(&small_base, thumb_gamma_target))
            } else {
                apply_gamma_lut_preview(&small_base, thumb_gamma_target)
            };
            thumb_gamma_after = Some(rgba_to_render_image(&gamma_buf));
        }

        Self {
            tab_id,
            render_revision,
            thumb_base,
            thumb_gamma_target,
            thumb_gamma_after,
            size_breakdown,
            opt_preview,
            privacy_report,
            ai_info,
            apng_info,
            apng_forensics,
            iccp_info,
        }
    }
}

// ---------------------------------------------------------------------------
// V2 Single-Focus Creative & Structure Studio Drawer
// ---------------------------------------------------------------------------

/// V2 Single-Focus Studio Drawer handling the 4 creative and structure Icon Rail panels:
/// `ToolRailTab::{Blocks, Palette, Optimize, Privacy}`.
pub struct EasyModeView {
    store: Entity<AppStore>,
    scroll_handle: ScrollHandle,
    last_rail_tab: Option<ToolRailTab>,
    cache: Option<DrawerCache>,

    // Panel 1: Blocks — Chunk Manager, Search/Filter, Collapsible Runs, Live Drag & Insert Tray
    drag_hover_slot: Option<(usize, DragInsertionTone)>,
    drag_hover_trash: bool,
    hovered_preset_kind: Option<PresetBlockKind>,
    show_insert_tray: bool,
    custom_type_input: Entity<BentoTextInput>,
    chunk_search_input: Entity<BentoTextInput>,
    chunk_filter: ChunkFilterKind,
    group_runs_override: Option<bool>,
    expanded_run_keys: HashSet<ChunkId>,

    // Panel 2: Palette — PLTE Swatches, Gamma Slider, Matte & Print
    palette_remap_pixels: bool,
    selected_palette_idx: Option<u8>,
    hovered_palette_idx: Option<u8>,
    palette_show_all: bool,
    pal_r_slider: InlineSliderState,
    pal_g_slider: InlineSliderState,
    pal_b_slider: InlineSliderState,
    pal_a_slider: InlineSliderState,
    palette_scrub: Option<(u8, [u8; 3], u8)>,
    gamma_slider: InlineSliderState,
    gamma_scrub_value: Option<f32>,

    // Panel 3: Optimize & APNG
    opt_strip_metadata: bool,
    opt_strip_trailing: bool,
    opt_recompress_idat: bool,
    last_opt_result: Option<(u64, u64, isize, String)>,
    apng_delay_slider: InlineSliderState,
    apng_delay_scrub: Option<(usize, u32)>,

    // Panel 4: Privacy & AI Prompt Workshop
    ai_positive_input: Entity<BentoTextInput>,
    ai_negative_input: Entity<BentoTextInput>,
    ai_synced_snapshot: Option<(u64, String, String)>,
    ai_synced_lang: Option<Lang>,
    show_comfy_json: bool,
}

impl EasyModeView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();

        let (theme, lang) = {
            let s = store.read(cx);
            (s.prefs.theme_colors(), s.prefs.lang)
        };

        let custom_type_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_theme(theme)
                .with_placeholder("tEXt / prVt")
        });

        cx.subscribe(&custom_type_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submitted(_)) {
                this.insert_custom_chunk(cx);
            }
        })
        .detach();

        let chunk_search_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_theme(theme)
                .with_placeholder(tr(
                    lang,
                    "筛选块代号或名称（如 IDAT、文本）",
                    "Filter tag or name (e.g. IDAT, text)",
                ))
        });

        cx.subscribe(&chunk_search_input, |_this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Changed(_) | TextInputEvent::Submitted(_)) {
                cx.notify();
            }
        })
        .detach();

        let ai_positive_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_multiline(true)
                .with_theme(theme)
                .with_label(tr(lang, "正向提示词", "Positive Prompt"))
                .with_placeholder(tr(
                    lang,
                    "输入或编辑 AI 正向提示词",
                    "Enter or edit positive prompt",
                ))
        });

        let ai_negative_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_multiline(true)
                .with_theme(theme)
                .with_label(tr(lang, "负向提示词", "Negative Prompt"))
                .with_placeholder(tr(
                    lang,
                    "输入或编辑 AI 负向提示词（可选）",
                    "Enter or edit negative prompt (optional)",
                ))
        });

        Self {
            store,
            scroll_handle: ScrollHandle::new(),
            last_rail_tab: None,
            cache: None,

            drag_hover_slot: None,
            drag_hover_trash: false,
            hovered_preset_kind: None,
            show_insert_tray: false,
            custom_type_input,
            chunk_search_input,
            chunk_filter: ChunkFilterKind::All,
            group_runs_override: None,
            expanded_run_keys: HashSet::new(),

            palette_remap_pixels: false,
            selected_palette_idx: None,
            hovered_palette_idx: None,
            palette_show_all: false,
            pal_r_slider: InlineSliderState::new(),
            pal_g_slider: InlineSliderState::new(),
            pal_b_slider: InlineSliderState::new(),
            pal_a_slider: InlineSliderState::new(),
            palette_scrub: None,
            gamma_slider: InlineSliderState::new(),
            gamma_scrub_value: None,

            opt_strip_metadata: true,
            opt_strip_trailing: true,
            opt_recompress_idat: true,
            last_opt_result: None,
            apng_delay_slider: InlineSliderState::new(),
            apng_delay_scrub: None,

            ai_positive_input,
            ai_negative_input,
            ai_synced_snapshot: None,
            ai_synced_lang: Some(lang),
            show_comfy_json: false,
        }
    }

    // -----------------------------------------------------------------------
    // Cache, Hover Preview & Input Sync Helpers
    // -----------------------------------------------------------------------

    fn set_hover_preview(&self, effect: HoverPreviewEffect, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.hover_preview != effect {
                    tab.set_hover_preview(effect);
                    cx.notify();
                }
            }
        });
    }

    fn clear_hover_if(&self, expected: HoverPreviewEffect, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.hover_preview == expected {
                    tab.clear_hover_preview();
                    cx.notify();
                }
            }
        });
    }

    fn is_pointer_in_scroll_viewport(&self, pos: Point<Pixels>) -> bool {
        let viewport = self.scroll_handle.bounds();
        f32::from(viewport.size.width) <= 0.0
            || f32::from(viewport.size.height) <= 0.0
            || viewport.contains(&pos)
    }

    fn sync_cache_and_inputs(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let needs_refresh = self
            .store
            .read(cx)
            .active_tab()
            .is_some_and(|t| t.needs_render_refresh() || !t.stale_images.is_empty());
        if needs_refresh {
            self.store.update(cx, |store, _cx| {
                store.ensure_active_base_textures();
                store.drain_all_stale_images(window);
            });
        }

        let (theme, lang, rail_tab, active_key) = {
            let s = self.store.read(cx);
            let key = s.active_tab().map(|t| (t.id, t.render_revision, t.is_png()));
            (
                s.prefs.theme_colors(),
                s.prefs.lang,
                s.prefs.active_rail_tab,
                key,
            )
        };

        if self.last_rail_tab != Some(rail_tab) {
            self.last_rail_tab = Some(rail_tab);
            self.scroll_handle.set_offset(point(px(0.0), px(0.0)));
        }

        self.custom_type_input
            .update(cx, |inp, _| inp.set_theme(theme));
        self.chunk_search_input
            .update(cx, |inp, _| inp.set_theme(theme));
        self.ai_positive_input
            .update(cx, |inp, _| inp.set_theme(theme));
        self.ai_negative_input
            .update(cx, |inp, _| inp.set_theme(theme));

        let Some((tab_id, render_revision, is_png)) = active_key else {
            if let Some(mut old) = self.cache.take() {
                old.drop_thumbnails(window);
            }
            self.ai_synced_snapshot = None;
            self.selected_palette_idx = None;
            self.hovered_palette_idx = None;
            self.hovered_preset_kind = None;
            self.group_runs_override = None;
            self.expanded_run_keys.clear();
            return;
        };

        if !is_png {
            if let Some(mut old) = self.cache.take() {
                old.drop_thumbnails(window);
            }
            return;
        }

        let cache_matches = self
            .cache
            .as_ref()
            .is_some_and(|c| c.tab_id == tab_id && c.render_revision == render_revision);

        if !cache_matches {
            if self.cache.as_ref().is_some_and(|c| c.tab_id != tab_id) {
                self.selected_palette_idx = None;
                self.hovered_palette_idx = None;
                self.palette_show_all = false;
                self.show_comfy_json = false;
                self.gamma_scrub_value = None;
                self.palette_scrub = None;
                self.apng_delay_scrub = None;
                self.hovered_preset_kind = None;
                self.group_runs_override = None;
                self.expanded_run_keys.clear();
                self.chunk_filter = ChunkFilterKind::All;
                self.chunk_search_input.update(cx, |inp, cx| inp.clear(cx));
            }

            if let Some(mut old) = self.cache.take() {
                old.drop_thumbnails(window);
            }

            let built = {
                let s = self.store.read(cx);
                s.active_tab().map(|tab| {
                    DrawerCache::build(
                        tab.id,
                        tab.render_revision,
                        &tab.doc,
                        tab.mod_decode.as_ref(),
                    )
                })
            };
            self.cache = built;
        }

        if self.ai_synced_lang != Some(lang) {
            self.chunk_search_input.update(cx, |inp, cx| {
                inp.set_placeholder(
                    tr(
                        lang,
                        "筛选块代号或名称（如 IDAT、文本）",
                        "Filter tag or name (e.g. IDAT, text)",
                    ),
                    cx,
                );
            });
            self.ai_positive_input.update(cx, |inp, cx| {
                inp.set_label(Some(tr(lang, "正向提示词", "Positive Prompt").into()), cx);
                inp.set_placeholder(
                    tr(
                        lang,
                        "输入或编辑 AI 正向提示词",
                        "Enter or edit positive prompt",
                    ),
                    cx,
                );
            });
            self.ai_negative_input.update(cx, |inp, cx| {
                inp.set_label(Some(tr(lang, "负向提示词", "Negative Prompt").into()), cx);
                inp.set_placeholder(
                    tr(
                        lang,
                        "输入或编辑 AI 负向提示词（可选）",
                        "Enter or edit negative prompt (optional)",
                    ),
                    cx,
                );
            });
            self.ai_synced_lang = Some(lang);
        }

        let (pos_val, neg_val) = self
            .cache
            .as_ref()
            .and_then(|c| c.ai_info.as_ref())
            .map(|ai| {
                (
                    ai.positive_prompt.clone().unwrap_or_default(),
                    ai.negative_prompt.clone().unwrap_or_default(),
                )
            })
            .unwrap_or_default();
        let next_snapshot = (tab_id, pos_val.clone(), neg_val.clone());
        if self.ai_synced_snapshot.as_ref() != Some(&next_snapshot) {
            self.ai_positive_input.update(cx, |inp, cx| {
                inp.set_value(pos_val, cx);
            });
            self.ai_negative_input.update(cx, |inp, cx| {
                inp.set_value(neg_val, cx);
            });
            self.ai_synced_snapshot = Some(next_snapshot);
        }
    }

    /// Renders a calm V2 notice card in PNG-only drawers when a generic non-PNG image tab is active.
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
            "当前面板用于 PNG 数据块、调色板与结构编辑。此图像完整支持 AI 识别与图像相似度对比，也可一键转为无损 PNG 标签页进行深度编辑。",
            "This panel edits native PNG chunks, palettes, and metadata. Full AI detection and image similarity comparison are available, or convert to a lossless PNG tab to edit.",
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
                                "v2-easy-non-png-go-ai",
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
                                "v2-easy-non-png-convert",
                                IconName::RefreshCw,
                                tr(lang, "转为 PNG 标签页编辑", "Convert to PNG Tab"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .w_full()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |store, cx| {
                                    if let Err(err) = store.convert_active_tab_to_png() {
                                        store.prefs.show_toast(ToastLevel::Error, err);
                                    }
                                    cx.notify();
                                });
                            })),
                        ),
                ),
        )
    }

    // -----------------------------------------------------------------------
    // Sticky Drawer Header (46px, pure hairline bottom border)
    // -----------------------------------------------------------------------

    fn render_drawer_header(
        &self,
        title: impl Into<SharedString>,
        stats: SharedString,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let hover_bg = theme.surface_hover;
        let muted = theme.text_muted;
        let primary = theme.text_primary;

        div()
            .h(px(46.0))
            .w_full()
            .flex_shrink_0()
            .px(px(16.0))
            .border_b_1()
            .border_color(theme.border)
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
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
                            .text_sm()
                            .text_color(primary)
                            .whitespace_nowrap()
                            .child(title.into()),
                    )
                    .when(!stats.is_empty(), |el| {
                        el.child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(muted)
                                .truncate()
                                .min_w_0()
                                .child(stats),
                        )
                    }),
            )
            .child(
                div()
                    .id("v2-drawer-collapse-btn")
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
                    .child(icon(IconName::ChevronLeft, 15.0, muted)),
            )
    }

    // -----------------------------------------------------------------------
    // Panel 1: ToolRailTab::Blocks — Chunk Stream, Expert Ops, Presets, Hex Peek
    // -----------------------------------------------------------------------

    fn toggle_free_experiment_mode(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let next_mode = if tab.safety_mode == EditSafetyMode::FreeExperiment {
                EditSafetyMode::Guided
            } else {
                EditSafetyMode::FreeExperiment
            };
            tab.safety_mode = next_mode;
            let (level, msg) = if next_mode == EditSafetyMode::FreeExperiment {
                (
                    ToastLevel::Warning,
                    tr(
                        lang,
                        "已解锁自由实验模式，允许越界拖拽与破坏性测试",
                        "Free Experiment unlocked for spec-breaking drags and tests",
                    ),
                )
            } else {
                (
                    ToastLevel::Info,
                    tr(
                        lang,
                        "已切回安全顺序模式，自动保护关键数据块顺序",
                        "Switched back to Safe Order mode",
                    ),
                )
            };
            store.prefs.show_toast(level, msg);
            cx.notify();
        });
    }

    fn clear_drag_simulation_if_slot(&self, expected_slot_key: u64, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let matches_slot = matches!(
                    &tab.hover_preview,
                    HoverPreviewEffect::DragSimulation(sim) if sim.slot_key == expected_slot_key
                );
                if matches_slot {
                    tab.clear_drag_simulation();
                    cx.notify();
                }
            }
        });
    }

    fn handle_block_track_chunk_hover(
        &mut self,
        dragged: &DraggedChunk,
        target_idx: usize,
        slot_key: u64,
        cx: &mut Context<Self>,
    ) {
        let mut computed_tone: Option<DragInsertionTone> = None;

        self.store.update(cx, |store, cx| {
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if tab.doc.chunks.is_empty() {
                return;
            }
            let from_idx = tab
                .doc
                .chunk_index_by_id(dragged.chunk_id)
                .unwrap_or(dragged.from_index);
            if from_idx >= tab.doc.chunks.len() || target_idx >= tab.doc.chunks.len() {
                return;
            }

            let result = evaluate_chunk_drop(&tab.doc, from_idx, target_idx, tab.safety_mode);
            let tone = if result.snapped {
                DragInsertionTone::Snapped
            } else if !result.allowed || result.violation.is_some() {
                DragInsertionTone::Violation
            } else {
                DragInsertionTone::Valid
            };
            computed_tone = Some(tone);

            let source_key = dragged.chunk_id.0;
            if matches!(
                &tab.hover_preview,
                HoverPreviewEffect::DragSimulation(cur)
                    if cur.source_key == source_key
                        && cur.slot_key == slot_key
                        && cur.tone == tone
            ) {
                return;
            }

            let mut sim_doc = tab.doc.clone();
            if from_idx != target_idx {
                let _ = sim_doc.move_chunk(from_idx, target_idx);
            }

            let tag = &dragged.label;
            let (label_zh, label_en) = if from_idx == target_idx {
                (
                    format!("当前位置 #{target_idx}：[{tag}]（拖到其他块处实时预演）"),
                    format!("Current slot #{target_idx}: [{tag}] (drag onto another block to preview)"),
                )
            } else if tone == DragInsertionTone::Valid {
                (
                    format!("预演：将 [{tag}] 移至 #{target_idx}（合法位置）"),
                    format!("Preview: move [{tag}] to #{target_idx} (valid slot)"),
                )
            } else if result.snapped {
                (
                    format!(
                        "预演越界效果：[{tag}] 置于 #{target_idx}（松手将自动吸附至 #{}）",
                        result.target_index
                    ),
                    format!(
                        "Preview out-of-order [{tag}] at #{target_idx} (drops snap to #{})",
                        result.target_index
                    ),
                )
            } else if result.allowed {
                (
                    format!("自由实验预演：将 [{tag}] 移至 #{target_idx}（打破规范）"),
                    format!("Free Experiment: move [{tag}] to #{target_idx} (breaks spec)"),
                )
            } else {
                (
                    format!("预演违规位置：[{tag}] 置于 #{target_idx}（当前安全模式将拦截）"),
                    format!("Preview invalid slot: [{tag}] at #{target_idx} (blocked on drop)"),
                )
            };

            let before_rev = tab.hover_revision;
            tab.set_drag_simulation(LiveDragPreview {
                label_zh,
                label_en,
                tone,
                preview_doc: sim_doc,
                extra_disabled: Vec::new(),
                source_key,
                slot_key,
            });
            if tab.hover_revision != before_rev {
                cx.notify();
            }
        });

        if let Some(tone) = computed_tone {
            let next_slot = Some((target_idx, tone));
            if self.drag_hover_slot != next_slot || self.drag_hover_trash {
                self.drag_hover_slot = next_slot;
                self.drag_hover_trash = false;
                cx.notify();
            }
        }
    }

    fn handle_block_track_chunk_drop(
        &mut self,
        dragged: &DraggedChunk,
        target_idx: usize,
        cx: &mut Context<Self>,
    ) {
        self.drag_hover_slot = None;
        self.drag_hover_trash = false;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            store.clear_all_drag_simulations();
            let Some(tab) = store.active_tab_mut() else {
                cx.notify();
                return;
            };
            let from_idx = tab
                .doc
                .chunk_index_by_id(dragged.chunk_id)
                .unwrap_or(dragged.from_index);
            if from_idx >= tab.doc.chunks.len() || target_idx >= tab.doc.chunks.len() {
                cx.notify();
                return;
            }

            let result = evaluate_chunk_drop(&tab.doc, from_idx, target_idx, tab.safety_mode);
            if result.allowed {
                if from_idx != result.target_index {
                    let mut new_doc = tab.doc.clone();
                    if new_doc.move_chunk(from_idx, result.target_index).is_ok() {
                        let label = match lang {
                            Lang::Zh => format!(
                                "移动数据块 [{}] (#{} → #{})",
                                dragged.label, from_idx, result.target_index
                            ),
                            Lang::En => format!(
                                "Move chunk [{}] (#{} -> #{})",
                                dragged.label, from_idx, result.target_index
                            ),
                        };
                        tab.push_edit(label, new_doc);
                        tab.selected_chunk_id = Some(dragged.chunk_id);
                    }
                }
                if let Some(issue) = result.violation {
                    let detail = tr(lang, &issue.message_zh, &issue.message_en);
                    let (level, text) = if result.snapped {
                        (
                            ToastLevel::Info,
                            match lang {
                                Lang::Zh => format!("已自动吸附至合法位置：{detail}"),
                                Lang::En => format!("Snapped safely to valid slot: {detail}"),
                            },
                        )
                    } else {
                        (
                            ToastLevel::Warning,
                            match lang {
                                Lang::Zh => format!("自由实验警告：{detail}"),
                                Lang::En => format!("Free Experiment warning: {detail}"),
                            },
                        )
                    };
                    store.prefs.show_toast(level, text);
                } else if from_idx != result.target_index {
                    let msg = match lang {
                        Lang::Zh => {
                            format!("已将 [{}] 移至位置 #{}", dragged.label, result.target_index)
                        }
                        Lang::En => {
                            format!("Moved [{}] to slot #{}", dragged.label, result.target_index)
                        }
                    };
                    store.prefs.show_toast(ToastLevel::Success, msg);
                }
            } else {
                let msg = if let Some(issue) = result.violation {
                    let detail = tr(lang, &issue.message_zh, &issue.message_en);
                    match lang {
                        Lang::Zh => format!("{detail}（可点击右上角开启自由实验模式强制拖放）"),
                        Lang::En => {
                            format!("{detail} (Enable Free Experiment mode above to force)")
                        }
                    }
                } else {
                    tr(
                        lang,
                        "当前安全模式不允许该顺序移动",
                        "Move blocked by PNG safety rules",
                    )
                    .to_string()
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
            }
            cx.notify();
        });
    }

    fn handle_block_track_preset_hover(
        &mut self,
        dragged: DraggedPresetBlock,
        target_idx: usize,
        slot_key: u64,
        cx: &mut Context<Self>,
    ) {
        let source_key = preset_kind_key(dragged.kind);

        self.store.update(cx, |store, cx| {
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if matches!(
                &tab.hover_preview,
                HoverPreviewEffect::DragSimulation(cur)
                    if cur.source_key == source_key
                        && cur.slot_key == slot_key
                        && cur.tone == DragInsertionTone::Inject
            ) {
                return;
            }

            let sim_doc = apply_preset_block_to_doc(&tab.doc, dragged.kind, Some(target_idx));
            let (title_zh, title_en) = list_preset_blocks()
                .into_iter()
                .find(|s| s.kind == dragged.kind)
                .map(|s| (s.title_zh, s.title_en))
                .unwrap_or(("预设积木", "Preset Block"));

            let before_rev = tab.hover_revision;
            tab.set_drag_simulation(LiveDragPreview {
                label_zh: format!("松手插入槽位 #{target_idx}：{title_zh}"),
                label_en: format!("Drop to insert at #{target_idx}: {title_en}"),
                tone: DragInsertionTone::Inject,
                preview_doc: sim_doc,
                extra_disabled: Vec::new(),
                source_key,
                slot_key,
            });
            if tab.hover_revision != before_rev {
                cx.notify();
            }
        });

        let next_slot = Some((target_idx, DragInsertionTone::Inject));
        if self.drag_hover_slot != next_slot || self.drag_hover_trash {
            self.drag_hover_slot = next_slot;
            self.drag_hover_trash = false;
            cx.notify();
        }
    }

    fn handle_block_track_preset_drop(
        &mut self,
        dragged: DraggedPresetBlock,
        insert_index: Option<usize>,
        cx: &mut Context<Self>,
    ) {
        self.drag_hover_slot = None;
        self.drag_hover_trash = false;
        self.hovered_preset_kind = None;
        self.store.update(cx, |store, cx| {
            if let Err(err) = store.apply_preset_block_to_active(dragged.kind, insert_index) {
                let lang = store.prefs.lang;
                let msg = match lang {
                    Lang::Zh => format!("插入预设积木失败：{err}"),
                    Lang::En => format!("Could not apply preset block: {err}"),
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
            }
            store.clear_all_drag_simulations();
            cx.notify();
        });
    }

    fn handle_block_track_trash_hover(&mut self, dragged: &DraggedChunk, cx: &mut Context<Self>) {
        let mut local_changed = false;
        if !self.drag_hover_trash {
            self.drag_hover_trash = true;
            local_changed = true;
        }
        if self.drag_hover_slot.is_some() {
            self.drag_hover_slot = None;
            local_changed = true;
        }

        let source_key = dragged.chunk_id.0;

        self.store.update(cx, |store, cx| {
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if matches!(
                &tab.hover_preview,
                HoverPreviewEffect::DragSimulation(cur)
                    if cur.source_key == source_key
                        && cur.slot_key == DRAWER_TRASH_SLOT_KEY
                        && cur.tone == DragInsertionTone::Delete
            ) {
                return;
            }

            let mut sim_doc = tab.doc.clone();
            let chunk_type = sim_doc.chunk_by_id(dragged.chunk_id).map(|c| c.chunk_type);
            let _ = sim_doc.remove_chunk(dragged.chunk_id);

            let protected = tab.safety_mode != EditSafetyMode::FreeExperiment
                && matches!(chunk_type, Some(ChunkType::IHDR | ChunkType::IEND));
            let (label_zh, label_en) = if protected {
                (
                    format!(
                        "预演移除 [{}]（核心结构块，安全模式下松手将受保护）",
                        dragged.label
                    ),
                    format!(
                        "Preview removing [{}] (critical block protected in Safe mode)",
                        dragged.label
                    ),
                )
            } else {
                (
                    format!("松手移除 [{}] · 画布实时预演移除效果", dragged.label),
                    format!("Release to remove [{}] · Live canvas preview", dragged.label),
                )
            };

            let before_rev = tab.hover_revision;
            tab.set_drag_simulation(LiveDragPreview {
                label_zh,
                label_en,
                tone: DragInsertionTone::Delete,
                preview_doc: sim_doc,
                extra_disabled: Vec::new(),
                source_key,
                slot_key: DRAWER_TRASH_SLOT_KEY,
            });
            if tab.hover_revision != before_rev {
                cx.notify();
            }
        });

        if local_changed {
            cx.notify();
        }
    }

    fn handle_block_track_trash_drop(&mut self, dragged: &DraggedChunk, cx: &mut Context<Self>) {
        self.drag_hover_slot = None;
        self.drag_hover_trash = false;
        self.store.update(cx, |store, cx| {
            store.clear_all_drag_simulations();
            cx.notify();
        });
        self.remove_chunk_with_safety(dragged.chunk_id, cx);
    }

    fn remove_chunk_with_safety(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let Some(chunk) = tab.doc.chunk_by_id(chunk_id) else {
                return;
            };
            let ct = chunk.chunk_type;
            let tag = ct.display_string();

            if tab.safety_mode != EditSafetyMode::FreeExperiment
                && matches!(ct, ChunkType::IHDR | ChunkType::IEND)
            {
                let msg = match lang {
                    Lang::Zh => format!(
                        "{tag} 是 PNG 必需核心块，安全模式下不可移除（开启自由实验模式可强制移除）"
                    ),
                    Lang::En => format!(
                        "{tag} is required by PNG spec in Safe mode (unlock Free Experiment to force)"
                    ),
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
                return;
            }

            let mut new_doc = tab.doc.clone();
            if new_doc.remove_chunk(chunk_id).is_ok() {
                let label = match lang {
                    Lang::Zh => format!("移除数据块 [{tag}]"),
                    Lang::En => format!("Remove chunk [{tag}]"),
                };
                tab.push_edit(label, new_doc);
                let msg = match lang {
                    Lang::Zh => format!("已移除数据块 [{tag}]（可随时撤销）"),
                    Lang::En => format!("Removed chunk [{tag}] (Ctrl+Z to undo)"),
                };
                let level = if matches!(ct, ChunkType::IHDR | ChunkType::IDAT | ChunkType::IEND) {
                    ToastLevel::Warning
                } else {
                    ToastLevel::Success
                };
                store.prefs.show_toast(level, msg);
                cx.notify();
            }
        });
    }

    fn toggle_block_mute(&self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let Some(chunk) = tab.doc.chunk_by_id(chunk_id) else {
                return;
            };
            let ct = chunk.chunk_type;
            let tag = ct.display_string();
            let plain = chunk_plain_name(&ct, lang);
            let now_muted = tab.toggle_chunk_mute(chunk_id);
            let msg = if now_muted {
                match lang {
                    Lang::Zh => format!("已静音 [{tag}]（{plain}）· 画布跳过该块"),
                    Lang::En => format!("Muted [{tag}] ({plain}) · Skipped on canvas"),
                }
            } else {
                match lang {
                    Lang::Zh => format!("已恢复 [{tag}]（{plain}）"),
                    Lang::En => format!("Restored [{tag}] ({plain})"),
                }
            };
            store.prefs.show_toast(ToastLevel::Info, msg);
            cx.notify();
        });
    }

    fn unmute_all_blocks(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_muted_chunks();
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(lang, "已恢复全部静音数据块", "Restored all muted chunks"),
                );
                cx.notify();
            }
        });
    }

    fn apply_preset_block_click(&mut self, kind: PresetBlockKind, cx: &mut Context<Self>) {
        self.hovered_preset_kind = None;
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
            }
            if let Err(err) = store.apply_preset_block_to_active(kind, None) {
                let lang = store.prefs.lang;
                let msg = match lang {
                    Lang::Zh => format!("应用预设积木失败：{err}"),
                    Lang::En => format!("Could not apply preset block: {err}"),
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
            }
            cx.notify();
        });
    }

    // --- Always-Visible Chunk Operations (Zero Ctrl+E Gate) ---

    fn open_chunk_modal(
        &self,
        chunk_id: ChunkId,
        tab: ChunkEditorModalTab,
        cx: &mut Context<Self>,
    ) {
        self.store.update(cx, |store, cx| {
            if let Some(active) = store.active_tab_mut() {
                active.clear_hover_preview();
            }
            store.open_chunk_editor_modal(chunk_id, tab);
            cx.notify();
        });
    }

    fn toggle_chunk_multi_select(&self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if !tab.selected_chunk_ids.remove(&chunk_id) {
                    tab.selected_chunk_ids.insert(chunk_id);
                }
                cx.notify();
            }
        });
    }

    fn toggle_group_multi_select(&self, chunk_ids: Vec<ChunkId>, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let all_selected = chunk_ids
                    .iter()
                    .all(|id| tab.selected_chunk_ids.contains(id));
                if all_selected {
                    for id in chunk_ids {
                        tab.selected_chunk_ids.remove(&id);
                    }
                } else {
                    for id in chunk_ids {
                        tab.selected_chunk_ids.insert(id);
                    }
                }
                cx.notify();
            }
        });
    }

    fn clear_chunk_selection(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if !tab.selected_chunk_ids.is_empty() {
                    tab.selected_chunk_ids.clear();
                    cx.notify();
                }
            }
        });
    }

    fn batch_toggle_mute(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let targets: Vec<ChunkId> = tab
                .doc
                .chunks
                .iter()
                .filter(|c| tab.selected_chunk_ids.contains(&c.id))
                .map(|c| c.id)
                .collect();
            if targets.is_empty() {
                return;
            }
            let all_muted = targets
                .iter()
                .all(|id| tab.muted_chunk_ids.contains(id));
            let mut changed = 0usize;
            for id in targets {
                let is_muted = tab.muted_chunk_ids.contains(&id);
                if all_muted == is_muted {
                    tab.toggle_chunk_mute(id);
                    changed += 1;
                }
            }
            let msg = if all_muted {
                match lang {
                    Lang::Zh => format!("已批量恢复 {changed} 个数据块"),
                    Lang::En => format!("Unmuted {changed} selected chunk(s)"),
                }
            } else {
                match lang {
                    Lang::Zh => format!("已批量静音 {changed} 个数据块"),
                    Lang::En => format!("Muted {changed} selected chunk(s)"),
                }
            };
            store.prefs.show_toast(ToastLevel::Info, msg);
            cx.notify();
        });
    }

    fn batch_delete_selected(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if tab.selected_chunk_ids.is_empty() {
                return;
            }
            let free = tab.safety_mode == EditSafetyMode::FreeExperiment;
            let mut protected_count = 0usize;
            let mut removable_ids = Vec::new();
            for chunk in &tab.doc.chunks {
                if !tab.selected_chunk_ids.contains(&chunk.id) {
                    continue;
                }
                if !free && matches!(chunk.chunk_type, ChunkType::IHDR | ChunkType::IEND) {
                    protected_count += 1;
                } else {
                    removable_ids.push(chunk.id);
                }
            }

            if removable_ids.is_empty() {
                let msg = tr(
                    lang,
                    "所选块为安全模式受保护的核心块 (IHDR/IEND)，无法删除",
                    "Selected chunks are protected critical blocks (IHDR/IEND) in Safe mode",
                );
                store.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
                return;
            }

            let mut new_doc = tab.doc.clone();
            let mut removed = 0usize;
            for id in removable_ids {
                if new_doc.remove_chunk(id).is_ok() {
                    removed += 1;
                }
            }
            if removed > 0 {
                let label = match lang {
                    Lang::Zh => format!("批量移除 {removed} 个数据块"),
                    Lang::En => format!("Remove {removed} chunks"),
                };
                tab.push_edit(label, new_doc);
                tab.selected_chunk_ids.clear();
                let msg = if protected_count > 0 {
                    match lang {
                        Lang::Zh => format!(
                            "已批量移除 {removed} 块，保留 {protected_count} 个受保护核心块"
                        ),
                        Lang::En => format!(
                            "Removed {removed} chunk(s); kept {protected_count} protected critical chunk(s)"
                        ),
                    }
                } else {
                    match lang {
                        Lang::Zh => format!("已批量移除 {removed} 个数据块（可随时撤销）"),
                        Lang::En => format!("Removed {removed} chunk(s) (Ctrl+Z to undo)"),
                    }
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            }
        });
    }

    fn batch_merge_selected_idats(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut new_doc = tab.doc.clone();
            if let Some((merged_id, merged_count)) =
                merge_selected_idat_chunks(&mut new_doc, &tab.selected_chunk_ids)
            {
                let label = match lang {
                    Lang::Zh => format!("合并所选 {merged_count} 个 IDAT 块"),
                    Lang::En => format!("Merge {merged_count} selected IDAT chunks"),
                };
                tab.push_edit(label, new_doc);
                tab.selected_chunk_id = Some(merged_id);
                tab.selected_chunk_ids.clear();
                tab.selected_chunk_ids.insert(merged_id);
                let msg = match lang {
                    Lang::Zh => format!("已将所选 {merged_count} 个 IDAT 块合并为 1 个"),
                    Lang::En => format!("Merged {merged_count} selected IDAT chunks into 1"),
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            } else {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "请至少勾选 2 个 IDAT 数据块再合并",
                        "Select at least 2 IDAT chunks to merge",
                    ),
                );
                cx.notify();
            }
        });
    }

    fn batch_export_selected_chunks(&self, cx: &mut Context<Self>) {
        let export_payload = self.store.read(cx).active_tab().and_then(|tab| {
            let mut combined = Vec::new();
            let mut count = 0usize;
            let mut single_tag = String::new();
            let mut single_id = 0u64;
            for chunk in &tab.doc.chunks {
                if tab.selected_chunk_ids.contains(&chunk.id) {
                    if let Ok(bytes) = tab.doc.export_chunk_bytes(chunk.id) {
                        combined.extend_from_slice(&bytes);
                        if count == 0 {
                            single_tag = chunk.chunk_type.display_string();
                            single_id = chunk.id.0;
                        }
                        count += 1;
                    }
                }
            }
            if count == 0 {
                return None;
            }
            let suggested = if count == 1 {
                let safe_name: String = single_tag
                    .chars()
                    .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                    .collect();
                format!("{safe_name}_{single_id}.chunk")
            } else {
                format!("selected_{count}_chunks.bin")
            };
            Some((suggested, count, combined))
        });

        let Some((suggested_name, count, bytes)) = export_payload else {
            return;
        };

        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let save_path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title("Export Selected Raw PNG Chunks")
                        .set_file_name(&suggested_name)
                        .add_filter("PNG Chunk / Binary", &["chunk", "bin"])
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
                            Lang::Zh => {
                                format!("已导出 {count} 个原始块（{}）", format_bytes(byte_len))
                            }
                            Lang::En => format!(
                                "Exported {count} raw chunk(s) ({})",
                                format_bytes(byte_len)
                            ),
                        };
                        store.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(e) => {
                        let msg = match lang {
                            Lang::Zh => format!("导出原始块失败：{e}"),
                            Lang::En => format!("Failed to export raw chunks: {e}"),
                        };
                        store.prefs.show_toast(ToastLevel::Error, msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn insert_preset_chunk(&mut self, preset: &str, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let free = tab.safety_mode == EditSafetyMode::FreeExperiment;
            let mut new_doc = tab.doc.clone();
            let insert_pos_free = tab
                .selected_chunk_id
                .and_then(|sel_id| new_doc.chunk_index_by_id(sel_id))
                .map(|i| (i + 1).min(new_doc.chunks.len()))
                .unwrap_or_else(|| insert_index_before_iend(&new_doc));
            let mut new_id: Option<ChunkId> = None;

            match preset {
                "tEXt" => {
                    let chunk = make_text_chunk(&mut new_doc, "Comment", "Edited with LovelyPNG");
                    let id = chunk.id;
                    let idx = if free {
                        insert_pos_free
                    } else {
                        insert_index_before_iend(&new_doc)
                    };
                    new_doc.chunks.insert(idx, chunk);
                    new_id = Some(id);
                }
                "iTXt" => {
                    if let Ok(chunk) = make_itxt_chunk(
                        &mut new_doc,
                        "Description",
                        "LovelyPNG UTF-8 备注",
                        false,
                        Some("zh"),
                        None,
                    ) {
                        let id = chunk.id;
                        let idx = if free {
                            insert_pos_free
                        } else {
                            insert_index_before_iend(&new_doc)
                        };
                        new_doc.chunks.insert(idx, chunk);
                        new_id = Some(id);
                    }
                }
                "gAMA" => {
                    if free || new_doc.first_chunk(ChunkType::GAMA).is_none() {
                        let pos = if free {
                            insert_pos_free
                        } else {
                            insert_index_pre_plte(&new_doc)
                        };
                        let data = 45_455u32.to_be_bytes().to_vec();
                        if let Ok(id) = new_doc.insert_chunk(pos, ChunkType::GAMA, data) {
                            new_id = Some(id);
                        }
                    } else {
                        set_gamma(&mut new_doc, 1.0 / 2.2);
                        new_id = new_doc.first_chunk(ChunkType::GAMA).map(|c| c.id);
                    }
                }
                "sRGB" => {
                    if free || new_doc.first_chunk(ChunkType::SRGB).is_none() {
                        let pos = if free {
                            insert_pos_free
                        } else {
                            insert_index_pre_plte(&new_doc)
                        };
                        if let Ok(id) = new_doc.insert_chunk(pos, ChunkType::SRGB, vec![0]) {
                            new_id = Some(id);
                        }
                    } else {
                        set_srgb(&mut new_doc, 0);
                        new_id = new_doc.first_chunk(ChunkType::SRGB).map(|c| c.id);
                    }
                }
                "cHRM" => {
                    if free || new_doc.first_chunk(ChunkType::CHRM).is_none() {
                        let pos = if free {
                            insert_pos_free
                        } else {
                            insert_index_pre_plte(&new_doc)
                        };
                        let data = ChrmInfo::srgb_default().to_bytes();
                        if let Ok(id) = new_doc.insert_chunk(pos, ChunkType::CHRM, data) {
                            new_id = Some(id);
                        }
                    } else {
                        set_chrm(&mut new_doc, ChrmInfo::srgb_default());
                        new_id = new_doc.first_chunk(ChunkType::CHRM).map(|c| c.id);
                    }
                }
                "bKGD" => {
                    if free {
                        if let Ok(id) = new_doc.insert_chunk(
                            insert_pos_free,
                            ChunkType::BKGD,
                            vec![0x00, 0xFF, 0x00, 0xFF, 0x00, 0xFF],
                        ) {
                            new_id = Some(id);
                        }
                    } else {
                        set_bkgd_rgb(&mut new_doc, [255, 255, 255]);
                        new_id = new_doc.first_chunk(ChunkType::BKGD).map(|c| c.id);
                    }
                }
                "pHYs" => {
                    if free {
                        let ppu = (96.0_f32 / 0.0254).round() as u32;
                        let mut data = Vec::with_capacity(9);
                        data.extend_from_slice(&ppu.to_be_bytes());
                        data.extend_from_slice(&ppu.to_be_bytes());
                        data.push(1);
                        if let Ok(id) = new_doc.insert_chunk(insert_pos_free, ChunkType::PHYS, data)
                        {
                            new_id = Some(id);
                        }
                    } else {
                        set_phys_dpi(&mut new_doc, 96.0, 96.0);
                        new_id = new_doc.first_chunk(ChunkType::PHYS).map(|c| c.id);
                    }
                }
                "tIME" => {
                    let (y, mo, d, h, mi, s) = utc_now_ymd_hms();
                    if free {
                        let chunk = make_time_chunk(&mut new_doc, y, mo, d, h, mi, s);
                        let id = chunk.id;
                        new_doc.chunks.insert(insert_pos_free, chunk);
                        new_id = Some(id);
                    } else {
                        let id = set_time_chunk(&mut new_doc, y, mo, d, h, mi, s);
                        new_id = Some(id);
                    }
                }
                _ => {}
            }

            if new_doc != tab.doc {
                let label = match lang {
                    Lang::Zh => format!("插入 {preset} 数据块"),
                    Lang::En => format!("Insert {preset} chunk"),
                };
                tab.push_edit(label, new_doc);
                if let Some(id) = new_id {
                    tab.selected_chunk_id = Some(id);
                }
                let msg = match lang {
                    Lang::Zh => format!("已插入 {preset} 数据块并选中"),
                    Lang::En => format!("Inserted and selected {preset} chunk"),
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
            } else if let Some(id) = new_id {
                tab.selected_chunk_id = Some(id);
                let msg = match lang {
                    Lang::Zh => format!("已选中现有的 {preset} 数据块"),
                    Lang::En => format!("Selected existing {preset} chunk"),
                };
                store.prefs.show_toast(ToastLevel::Info, msg);
            }
            cx.notify();
        });
    }

    fn insert_custom_chunk(&mut self, cx: &mut Context<Self>) {
        let raw = self.custom_type_input.read(cx).value().trim().to_string();
        let Some(chunk_type) = ChunkType::from_str_exact(&raw) else {
            self.store.update(cx, |store, cx| {
                let msg = tr(
                    store.prefs.lang,
                    "自定义块类型必须为 4 个 ASCII 字符（如 prVt 或 tEXt）",
                    "Custom chunk type must be exactly 4 ASCII characters (e.g. prVt or tEXt)",
                );
                store.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
            });
            return;
        };

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let free = tab.safety_mode == EditSafetyMode::FreeExperiment;
            if !free && !chunk_type.is_valid_ascii_name() {
                let msg = tr(
                    lang,
                    "PNG 规范要求块代号全部为英文字母（开启自由实验模式可强制插入）",
                    "PNG spec requires 4 ASCII letters (enable Free Experiment to force)",
                );
                store.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
                return;
            }
            let mut new_doc = tab.doc.clone();
            let pos = if free {
                tab.selected_chunk_id
                    .and_then(|sel_id| new_doc.chunk_index_by_id(sel_id))
                    .map(|i| (i + 1).min(new_doc.chunks.len()))
                    .unwrap_or_else(|| insert_index_before_iend(&new_doc))
            } else {
                insert_index_before_iend(&new_doc)
            };
            if let Ok(id) = new_doc.insert_chunk(pos, chunk_type, Vec::new()) {
                let tag = chunk_type.display_string();
                let label = match lang {
                    Lang::Zh => format!("插入自定义块 {tag}"),
                    Lang::En => format!("Insert custom chunk {tag}"),
                };
                tab.push_edit(label, new_doc);
                tab.selected_chunk_id = Some(id);
                let msg = match lang {
                    Lang::Zh => format!("已插入自定义块 {tag}"),
                    Lang::En => format!("Inserted custom chunk {tag}"),
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            }
        });
        self.custom_type_input.update(cx, |inp, cx| inp.clear(cx));
    }

    fn merge_idat(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let idat_count = tab.doc.chunks_of_type(ChunkType::IDAT).count();
            if idat_count <= 1 {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "当前仅有 1 个 IDAT 块，无需合并",
                        "Document already has a single IDAT chunk",
                    ),
                );
                cx.notify();
                return;
            }
            let mut new_doc = tab.doc.clone();
            match new_doc.merge_idat_chunks() {
                Ok(Some(merged_id)) => {
                    tab.push_edit(
                        tr(lang, "合并全部 IDAT 数据块", "Merge all IDAT chunks"),
                        new_doc,
                    );
                    tab.selected_chunk_id = Some(merged_id);
                    let msg = match lang {
                        Lang::Zh => format!("已将 {idat_count} 个 IDAT 块无损合并为 1 个"),
                        Lang::En => format!("Merged {idat_count} IDAT chunks into 1"),
                    };
                    store.prefs.show_toast(ToastLevel::Success, msg);
                }
                Ok(None) => {
                    store.prefs.show_toast(
                        ToastLevel::Warning,
                        tr(lang, "未找到 IDAT 数据块", "No IDAT chunks found"),
                    );
                }
                Err(err) => {
                    store.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                }
            }
            cx.notify();
        });
    }

    fn split_idat(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut new_doc = tab.doc.clone();
            match new_doc.split_idat_chunks(8192) {
                Ok(ids) => {
                    let count = ids.len();
                    tab.push_edit(
                        tr(lang, "按 8KB 拆分 IDAT 数据块", "Split IDAT into 8KB chunks"),
                        new_doc,
                    );
                    if let Some(&first) = ids.first() {
                        tab.selected_chunk_id = Some(first);
                    }
                    let msg = match lang {
                        Lang::Zh => format!("已将 IDAT 按 8 KB 拆分为 {count} 个连续数据块"),
                        Lang::En => format!("Split IDAT stream into {count} chunks (8 KB each)"),
                    };
                    store.prefs.show_toast(ToastLevel::Success, msg);
                }
                Err(err) => {
                    store.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                }
            }
            cx.notify();
        });
    }

    fn recalc_all_crcs(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut new_doc = tab.doc.clone();
            let fixed = new_doc.recalc_all_crcs();
            if fixed > 0 {
                tab.push_edit(
                    tr(lang, "修复全部数据块 CRC", "Recalculate all CRCs"),
                    new_doc,
                );
                let msg = match lang {
                    Lang::Zh => format!("已修复 {fixed} 个数据块的 CRC-32 校验码"),
                    Lang::En => format!("Recalculated CRC-32 for {fixed} chunk(s)"),
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
            } else {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "全部数据块 CRC-32 校验均已有效",
                        "All chunk CRC-32 checksums are valid",
                    ),
                );
            }
            cx.notify();
        });
    }

    fn fix_single_crc(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut new_doc = tab.doc.clone();
            let tag = new_doc
                .chunk_by_id(chunk_id)
                .map(|c| c.chunk_type.display_string())
                .unwrap_or_default();
            if let Ok(crc) = new_doc.recalc_chunk_crc(chunk_id) {
                let label = match lang {
                    Lang::Zh => format!("重算 {tag} CRC"),
                    Lang::En => format!("Recalc {tag} CRC"),
                };
                tab.push_edit(label, new_doc);
                let msg = match lang {
                    Lang::Zh => format!("已重算 {tag} 的 CRC 为 0x{crc:08X}"),
                    Lang::En => format!("Recalculated {tag} CRC to 0x{crc:08X}"),
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            }
        });
    }

    fn corrupt_single_crc(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let Some(stored_crc) = tab.doc.chunk_by_id(chunk_id).map(|c| c.crc) else {
                return;
            };
            let mut new_doc = tab.doc.clone();
            let bad = stored_crc ^ 0xDEAD_BEEF;
            if new_doc.set_chunk_crc(chunk_id, bad).is_ok() {
                tab.push_edit(
                    tr(lang, "破坏 CRC (测试)", "Corrupt CRC (Test)"),
                    new_doc,
                );
                let msg = match lang {
                    Lang::Zh => format!("已将 CRC 改写为错误值 0x{bad:08X}（可随时重算恢复）"),
                    Lang::En => format!("Corrupted CRC to 0x{bad:08X} for testing"),
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
                cx.notify();
            }
        });
    }

    fn duplicate_chunk(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut new_doc = tab.doc.clone();
            match new_doc.duplicate_chunk(chunk_id) {
                Ok(new_id) => {
                    let tag = new_doc
                        .chunk_by_id(new_id)
                        .map(|c| c.chunk_type.display_string())
                        .unwrap_or_default();
                    let label = match lang {
                        Lang::Zh => format!("复制数据块 {tag}"),
                        Lang::En => format!("Duplicate chunk {tag}"),
                    };
                    tab.push_edit(label, new_doc);
                    tab.selected_chunk_id = Some(new_id);
                    let msg = match lang {
                        Lang::Zh => format!("已复制数据块 {tag}"),
                        Lang::En => format!("Duplicated chunk {tag}"),
                    };
                    store.prefs.show_toast(ToastLevel::Info, msg);
                }
                Err(err) => {
                    store.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                }
            }
            cx.notify();
        });
    }

    fn import_chunk_dialog(&mut self, cx: &mut Context<Self>) {
        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let picked = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title("Import Raw PNG Chunk")
                        .add_filter("PNG Chunk / Binary", &["chunk", "bin"])
                        .pick_file()
                })
                .await;

            let Some(path) = picked else {
                return;
            };

            let read_res = cx
                .background_executor()
                .spawn(async move { std::fs::read(&path) })
                .await;

            let _ = store.update(cx, |store, cx| {
                let lang = store.prefs.lang;
                let bytes = match read_res {
                    Ok(b) => b,
                    Err(e) => {
                        let msg = match lang {
                            Lang::Zh => format!("读取块文件失败：{e}"),
                            Lang::En => format!("Failed to read chunk file: {e}"),
                        };
                        store.prefs.show_toast(ToastLevel::Error, msg);
                        cx.notify();
                        return;
                    }
                };

                let Some(tab) = store.active_tab_mut() else {
                    return;
                };
                let mut new_doc = tab.doc.clone();
                let insert_at = insert_index_before_iend(&new_doc);
                match new_doc.import_chunk_bytes(&bytes, insert_at) {
                    Ok(id) => {
                        let tag = new_doc
                            .chunk_by_id(id)
                            .map(|c| c.chunk_type.display_string())
                            .unwrap_or_else(|| "????".to_string());
                        let label = match lang {
                            Lang::Zh => format!("导入外部块 {tag}"),
                            Lang::En => format!("Import chunk {tag}"),
                        };
                        tab.push_edit(label, new_doc);
                        tab.selected_chunk_id = Some(id);
                        let msg = match lang {
                            Lang::Zh => {
                                format!("已导入数据块 {tag}（{}）", format_bytes(bytes.len()))
                            }
                            Lang::En => {
                                format!("Imported chunk {tag} ({})", format_bytes(bytes.len()))
                            }
                        };
                        store.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(err) => {
                        let msg = match lang {
                            Lang::Zh => format!("导入块失败：{err}"),
                            Lang::En => format!("Invalid chunk binary: {err}"),
                        };
                        store.prefs.show_toast(ToastLevel::Error, msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn export_selected_chunk_dialog(&mut self, cx: &mut Context<Self>) {
        let export_payload = self.store.read(cx).active_tab().and_then(|tab| {
            let chunk = tab.selected_chunk()?;
            let bytes = tab.doc.export_chunk_bytes(chunk.id).ok()?;
            let tag = chunk.chunk_type.display_string();
            let safe_name: String = tag
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            Some((format!("{safe_name}_{}.chunk", chunk.id.0), tag, bytes))
        });

        let Some((suggested_name, tag, bytes)) = export_payload else {
            self.store.update(cx, |store, cx| {
                store.prefs.show_toast(
                    ToastLevel::Warning,
                    tr(
                        store.prefs.lang,
                        "请先选中要导出的数据块",
                        "Select a chunk first to export",
                    ),
                );
                cx.notify();
            });
            return;
        };

        let store = self.store.clone();
        cx.spawn(async move |_this, cx| {
            let save_path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title("Export Raw PNG Chunk")
                        .set_file_name(&suggested_name)
                        .add_filter("PNG Chunk", &["chunk", "bin"])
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
                            Lang::Zh => format!("已导出块 {tag}（{}）", format_bytes(byte_len)),
                            Lang::En => {
                                format!("Exported chunk {tag} ({})", format_bytes(byte_len))
                            }
                        };
                        store.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(e) => {
                        let msg = match lang {
                            Lang::Zh => format!("导出块失败：{e}"),
                            Lang::En => format!("Failed to export chunk: {e}"),
                        };
                        store.prefs.show_toast(ToastLevel::Error, msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    #[allow(clippy::too_many_arguments)]
    fn render_panel_blocks(
        &self,
        doc: &PngDocument,
        selected_chunk_id: Option<ChunkId>,
        selected_chunk_ids: &HashSet<ChunkId>,
        muted_chunk_ids: &[ChunkId],
        safety_mode: EditSafetyMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let theme_copy = *theme;
        let chunk_count = doc.chunks.len();
        let total_file_bytes = doc.total_byte_size().max(1);
        let muted_count = muted_chunk_ids.len();
        let bad_crcs = doc.chunks.iter().filter(|c| !c.crc_valid).count();
        let offsets = doc.current_chunk_offsets();
        let is_free = safety_mode == EditSafetyMode::FreeExperiment;
        let group_runs_enabled = self
            .group_runs_override
            .unwrap_or(chunk_count > AUTO_GROUP_CHUNK_THRESHOLD);

        let search_query = self.chunk_search_input.read(cx).value().trim().to_string();
        let has_active_filter =
            self.chunk_filter != ChunkFilterKind::All || !search_query.is_empty();

        // Section 1 header: Title + Safe Order / Free Experiment toggle pill
        let safety_pill = {
            let (bg, fg, border, hover_bg) = if is_free {
                (
                    theme.warning_soft,
                    theme.warning,
                    theme.warning.opacity(0.65),
                    theme.warning_soft,
                )
            } else {
                (
                    theme.subcard_bg,
                    theme.text_secondary,
                    theme.border,
                    theme.surface_hover,
                )
            };
            div()
                .id("v2-blocks-safety-toggle")
                .flex()
                .items_center()
                .gap(px(4.0))
                .h(px(23.0))
                .px(px(8.0))
                .rounded(px(RADIUS_PILL))
                .bg(bg)
                .border_1()
                .border_color(border)
                .font(ui_font_medium())
                .text_size(px(11.0))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.toggle_free_experiment_mode(cx);
                }))
                .child(icon(
                    if is_free {
                        IconName::Unlock
                    } else {
                        IconName::Lock
                    },
                    11.0,
                    fg,
                ))
                .child(if is_free {
                    tr(lang, "自由实验模式", "Free Experiment")
                } else {
                    tr(lang, "安全顺序模式", "Safe Order")
                })
        };

        let section1_header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .font(ui_font_medium())
                    .text_size(px(12.0))
                    .line_height(px(16.0))
                    .text_color(theme.text_secondary)
                    .truncate()
                    .min_w_0()
                    .child(tr(lang, "PNG 数据块流", "PNG Chunk Stream")),
            )
            .child(safety_pill);

        // Top Search Input + 1-row Category Filter Chips
        let search_strip = {
            let clear_hover = theme.surface_hover;
            let clear_fg = theme.text_muted;
            div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .w_full()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .w_full()
                        .min_w_0()
                        .child(icon(IconName::Search, 13.0, theme.text_muted))
                        .child(div().flex_1().min_w_0().child(self.chunk_search_input.clone()))
                        .when(!search_query.is_empty(), |el| {
                            el.child(
                                div()
                                    .id("v2-blocks-search-clear")
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .size(px(22.0))
                                    .rounded(px(6.0))
                                    .flex_shrink_0()
                                    .cursor_pointer()
                                    .hover(move |s| s.bg(clear_hover))
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.chunk_search_input.update(cx, |inp, cx| inp.clear(cx));
                                        cx.notify();
                                    }))
                                    .child(icon(IconName::X, 12.0, clear_fg)),
                            )
                        }),
                )
                .child({
                    let mut chips = div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .gap(px(4.0))
                        .w_full();
                    for (ix, &kind) in ChunkFilterKind::ALL.iter().enumerate() {
                        let active = self.chunk_filter == kind;
                        let is_bad_crc_chip = kind == ChunkFilterKind::BadCrc;
                        let label: SharedString = if is_bad_crc_chip && bad_crcs > 0 {
                            format!("{} ({bad_crcs})", kind.label(lang)).into()
                        } else {
                            kind.label(lang).into()
                        };
                        let (bg, fg, border, hover_bg) = if active {
                            if is_bad_crc_chip && bad_crcs > 0 {
                                (
                                    theme.danger_soft,
                                    theme.danger,
                                    theme.danger.opacity(0.6),
                                    theme.danger_soft,
                                )
                            } else {
                                (
                                    theme.accent_soft,
                                    theme.accent,
                                    theme.accent_border,
                                    theme.accent_soft,
                                )
                            }
                        } else if is_bad_crc_chip && bad_crcs > 0 {
                            (
                                theme.danger_soft.opacity(0.6),
                                theme.danger,
                                theme.danger.opacity(0.35),
                                theme.danger_soft,
                            )
                        } else {
                            (
                                theme.subcard_bg,
                                theme.text_secondary,
                                theme.border_subtle,
                                theme.surface_hover,
                            )
                        };
                        chips = chips.child(
                            div()
                                .id(("v2-blocks-filter", ix))
                                .flex()
                                .items_center()
                                .h(px(21.0))
                                .px(px(7.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(bg)
                                .border_1()
                                .border_color(border)
                                .font(if active {
                                    ui_font_semibold()
                                } else {
                                    ui_font_medium()
                                })
                                .text_size(px(10.5))
                                .text_color(fg)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .cursor_pointer()
                                .hover(move |s| s.bg(hover_bg))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.chunk_filter = kind;
                                    cx.notify();
                                }))
                                .child(label),
                        );
                    }
                    chips
                })
        };

        // Always-Visible Chunk Management Toolbar + Smart Insert Tray
        let tools_section = {
            let mut bar = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();

            let tools_row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(4.0))
                .w_full()
                .child(
                    compact_button(
                        "v2-exp-toggle-insert",
                        tr(lang, "+ 插入块", "+ Insert"),
                        ButtonVariant::SoftAccent,
                        self.show_insert_tray,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.show_insert_tray = !this.show_insert_tray;
                        cx.notify();
                    })),
                )
                .child(
                    compact_button(
                        "v2-exp-merge-idat",
                        tr(lang, "合并 IDAT", "Merge IDAT"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.merge_idat(cx);
                    })),
                )
                .child(
                    compact_button(
                        "v2-exp-split-idat",
                        tr(lang, "拆分 IDAT", "Split IDAT"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.split_idat(cx);
                    })),
                )
                .child(
                    compact_button(
                        "v2-exp-fix-crc",
                        tr(lang, "修复全部 CRC", "Fix All CRCs"),
                        if bad_crcs > 0 {
                            ButtonVariant::Danger
                        } else {
                            ButtonVariant::Secondary
                        },
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.recalc_all_crcs(cx);
                    })),
                )
                .child(
                    compact_button(
                        "v2-exp-import-chunk",
                        tr(lang, "导入块", "Import"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.import_chunk_dialog(cx);
                    })),
                )
                .child(
                    compact_button(
                        "v2-blocks-toggle-group-runs",
                        tr(lang, "折叠连续块", "Group Runs"),
                        ButtonVariant::Secondary,
                        group_runs_enabled,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(7.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.group_runs_override = Some(!group_runs_enabled);
                        cx.notify();
                    })),
                );

            bar = bar.child(tools_row);

            if self.show_insert_tray {
                let mut preset_pills = div().flex().flex_wrap().gap(px(4.0)).w_full();
                for (ix, &tag) in INSERT_CHUNK_PRESETS.iter().enumerate() {
                    preset_pills = preset_pills.child(
                        compact_button(
                            ("v2-exp-insert-preset", ix),
                            tag,
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(23.0))
                        .px(px(7.0))
                        .font(mono_font())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.insert_preset_chunk(tag, cx);
                        })),
                    );
                }

                let pos_hint = if is_free {
                    tr(
                        lang,
                        "自由模式：插入到当前选中块之后",
                        "Free mode: inserts right after selected chunk",
                    )
                } else {
                    tr(
                        lang,
                        "安全模式：自动插入至 PNG 规范合法槽位",
                        "Safe mode: inserts at valid PNG spec slot",
                    )
                };

                let tray = div()
                    .flex()
                    .flex_col()
                    .gap(px(7.0))
                    .w_full()
                    .p(px(8.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(preset_pills)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .w_full()
                            .child(div().flex_1().min_w_0().child(self.custom_type_input.clone()))
                            .child(
                                compact_button(
                                    "v2-exp-insert-custom",
                                    tr(lang, "插入", "Add"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.insert_custom_chunk(cx);
                                })),
                            ),
                    )
                    .child(
                        div()
                            .text_size(px(10.5))
                            .text_color(theme.text_muted)
                            .child(pos_hint),
                    );
                bar = bar.child(tray);
            }

            bar
        };

        // Optional muted chunks strip
        let muted_strip = (muted_count > 0).then(|| {
            let warn_fg = theme.warning;
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .w_full()
                .px(px(8.0))
                .py(px(5.0))
                .rounded(px(8.0))
                .bg(theme.warning_soft)
                .border_1()
                .border_color(warn_fg.opacity(0.35))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .min_w_0()
                        .child(icon(IconName::EyeOff, 12.0, warn_fg))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_xs()
                                .text_color(warn_fg)
                                .truncate()
                                .child(match lang {
                                    Lang::Zh => format!("已静音 {muted_count} 块"),
                                    Lang::En => format!("{muted_count} muted"),
                                }),
                        ),
                )
                .child(
                    div()
                        .id("v2-blocks-unmute-all")
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(6.0))
                        .font(ui_font_semibold())
                        .text_xs()
                        .text_color(warn_fg)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |s| s.bg(warn_fg.opacity(0.14)))
                        .on_click(cx.listener(|this, _, _, cx| {
                            cx.stop_propagation();
                            this.unmute_all_blocks(cx);
                        }))
                        .child(tr(lang, "恢复全部", "Unmute All")),
                )
        });

        // Multi-Select Batch Toolbar (appears cleanly when !selected_chunk_ids.is_empty())
        let batch_selected_count = doc
            .chunks
            .iter()
            .filter(|c| selected_chunk_ids.contains(&c.id))
            .count();
        let selected_idat_count = doc
            .chunks
            .iter()
            .filter(|c| c.chunk_type == ChunkType::IDAT && selected_chunk_ids.contains(&c.id))
            .count();
        let all_selected_muted = batch_selected_count > 0
            && doc
                .chunks
                .iter()
                .filter(|c| selected_chunk_ids.contains(&c.id))
                .all(|c| muted_chunk_ids.contains(&c.id));

        let batch_toolbar = (batch_selected_count > 0).then(|| {
            div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .w_full()
                .p(px(8.0))
                .rounded(px(8.0))
                .bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border)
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
                                .text_xs()
                                .text_color(theme.accent)
                                .whitespace_nowrap()
                                .child(match lang {
                                    Lang::Zh => format!("已选 {batch_selected_count} 块"),
                                    Lang::En => format!("{batch_selected_count} selected"),
                                }),
                        )
                        .child(
                            compact_button(
                                "v2-batch-clear",
                                tr(lang, "取消选择", "Clear"),
                                ButtonVariant::Ghost,
                                false,
                                theme,
                            )
                            .h(px(21.0))
                            .px(px(6.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.clear_chunk_selection(cx);
                            })),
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
                            compact_button(
                                "v2-batch-mute",
                                if all_selected_muted {
                                    tr(lang, "批量恢复", "Unmute")
                                } else {
                                    tr(lang, "批量静音", "Batch Mute")
                                },
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(7.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_toggle_mute(cx);
                            })),
                        )
                        .child(
                            compact_button(
                                "v2-batch-delete",
                                tr(lang, "批量删除", "Batch Delete"),
                                ButtonVariant::Danger,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(7.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_delete_selected(cx);
                            })),
                        )
                        .when(selected_idat_count >= 2, |el| {
                            el.child(
                                compact_button(
                                    "v2-batch-merge-idat",
                                    tr(lang, "合并 IDAT", "Merge IDAT"),
                                    ButtonVariant::SoftAccent,
                                    false,
                                    theme,
                                )
                                .h(px(22.0))
                                .px(px(7.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.batch_merge_selected_idats(cx);
                                })),
                            )
                        })
                        .child(
                            compact_button(
                                "v2-batch-export",
                                tr(lang, "导出原始块", "Export Raw"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(7.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.batch_export_selected_chunks(cx);
                            })),
                        ),
                )
        });

        // Filter & Build Collapsible Display Items
        let visible_indices: Vec<usize> = doc
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| chunk_matches_filter(c, self.chunk_filter, &search_query))
            .map(|(i, _)| i)
            .collect();

        let display_items = build_chunk_display_items(
            &doc.chunks,
            &visible_indices,
            group_runs_enabled,
            &self.expanded_run_keys,
        );

        // Flat Chunk Stream rows with full live 3-tone mid-drag rendering + collapsible groups
        let mut chunk_rows = div()
            .id("v2-chunk-stream")
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .rounded(px(8.0))
            .drag_over::<DraggedPresetBlock>({
                let accent = theme.accent;
                let bg = theme.accent_soft.opacity(0.4);
                move |s, _, _, _| s.bg(bg).border_1().border_color(accent)
            })
            .on_drop(cx.listener(
                |this, dragged: &DraggedPresetBlock, _window, cx| {
                    cx.stop_propagation();
                    this.handle_block_track_preset_drop(*dragged, None, cx);
                },
            ));

        if display_items.is_empty() {
            chunk_rows = chunk_rows.child(
                div()
                    .flex()
                    .flex_col()
                    .items_center()
                    .gap(px(6.0))
                    .w_full()
                    .py(px(16.0))
                    .px(px(10.0))
                    .rounded(px(8.0))
                    .bg(theme.subcard_bg)
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .child(tr(
                                lang,
                                "没有匹配当前筛选条件的数据块",
                                "No chunks match the current filter",
                            )),
                    )
                    .when(has_active_filter, |el| {
                        el.child(
                            compact_button(
                                "v2-blocks-reset-filter",
                                tr(lang, "重置筛选", "Reset Filters"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(23.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.chunk_filter = ChunkFilterKind::All;
                                this.chunk_search_input.update(cx, |inp, cx| inp.clear(cx));
                                cx.notify();
                            })),
                        )
                    }),
            );
        }

        let item_count = display_items.len();
        for (disp_ix, item) in display_items.into_iter().enumerate() {
            match item {
                ChunkDisplayItem::GroupHeader {
                    kind,
                    first_chunk_id,
                    indices,
                    total_data_bytes,
                    total_disk_bytes,
                    frame_count,
                    bad_crc_count,
                    expanded,
                } => {
                    let run_count = indices.len();
                    let group_chunk_ids: Vec<ChunkId> = indices
                        .iter()
                        .filter_map(|&i| doc.chunks.get(i).map(|c| c.id))
                        .collect();
                    let all_checked = !group_chunk_ids.is_empty()
                        && group_chunk_ids
                            .iter()
                            .all(|id| selected_chunk_ids.contains(id));
                    let any_checked = group_chunk_ids
                        .iter()
                        .any(|id| selected_chunk_ids.contains(id));

                    let (cat_bg, cat_fg) = match kind {
                        ChunkRunKind::Idat => theme.category_colors(ChunkCategory::Critical),
                        ChunkRunKind::ApngFrames => theme.category_colors(ChunkCategory::Animation),
                    };
                    let tag_label = match kind {
                        ChunkRunKind::Idat => "IDAT",
                        ChunkRunKind::ApngFrames => "APNG",
                    };
                    let summary_text = match (kind, lang) {
                        (ChunkRunKind::Idat, Lang::Zh) => format!("连续像素块 ×{run_count}"),
                        (ChunkRunKind::Idat, Lang::En) => format!("Pixel Run ×{run_count}"),
                        (ChunkRunKind::ApngFrames, Lang::Zh) => {
                            format!("动画帧流 · {frame_count} 帧 ({run_count} 块)")
                        }
                        (ChunkRunKind::ApngFrames, Lang::En) => {
                            format!("Frames · {frame_count}f ({run_count} ch)")
                        }
                    };
                    let group_size_label = format_bytes(total_data_bytes);

                    let bar_ratio = (total_disk_bytes as f32 / total_file_bytes as f32)
                        .clamp(0.03, 1.0);
                    let group_hover_bg = theme.surface_hover;
                    let check_bg = if all_checked {
                        theme.accent
                    } else if any_checked {
                        theme.accent_soft
                    } else {
                        theme.card_bg.opacity(0.0)
                    };
                    let check_border = if all_checked || any_checked {
                        theme.accent
                    } else {
                        theme.border_strong
                    };

                    let group_row = div()
                        .id(("v2-chunk-group", first_chunk_id.0))
                        .relative()
                        .overflow_hidden()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .w_full()
                        .min_w_0()
                        .px(px(6.0))
                        .py(px(6.0))
                        .mb(px(2.0))
                        .rounded(px(8.0))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(if bad_crc_count > 0 {
                            theme.danger.opacity(0.45)
                        } else if expanded {
                            theme.accent_border
                        } else {
                            theme.border
                        })
                        .cursor_pointer()
                        .hover(move |s| s.bg(group_hover_bg))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if !this.expanded_run_keys.remove(&first_chunk_id) {
                                this.expanded_run_keys.insert(first_chunk_id);
                            }
                            cx.notify();
                        }))
                        .child(
                            div()
                                .id(("v2-group-check", first_chunk_id.0))
                                .flex()
                                .items_center()
                                .justify_center()
                                .size(px(14.0))
                                .rounded(px(4.0))
                                .bg(check_bg)
                                .border_1()
                                .border_color(check_border)
                                .flex_shrink_0()
                                .cursor_pointer()
                                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.toggle_group_multi_select(group_chunk_ids.clone(), cx);
                                }))
                                .when(all_checked, |el| {
                                    el.child(icon(IconName::Check, 10.0, theme.text_on_accent))
                                })
                                .when(!all_checked && any_checked, |el| {
                                    el.child(
                                        div()
                                            .size(px(6.0))
                                            .rounded(px(2.0))
                                            .bg(theme.accent),
                                    )
                                }),
                        )
                        .child(icon(
                            if expanded {
                                IconName::ChevronDown
                            } else {
                                IconName::ChevronRight
                            },
                            12.0,
                            theme.text_muted,
                        ))
                        .child(
                            div()
                                .px(px(5.0))
                                .py(px(1.0))
                                .rounded(px(4.0))
                                .bg(cat_bg)
                                .font(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(9.5))
                                .text_color(cat_fg)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(tag_label),
                        )
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .flex_1()
                                .min_w_0()
                                .overflow_hidden()
                                .whitespace_nowrap()
                                .text_ellipsis()
                                .child(summary_text),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(group_size_label),
                        )
                        .when(bad_crc_count > 0, |el| {
                            el.child(
                                div()
                                    .size(px(6.0))
                                    .rounded(px(RADIUS_PILL))
                                    .bg(theme.danger)
                                    .flex_shrink_0(),
                            )
                        })
                        .child(
                            div()
                                .absolute()
                                .bottom_0()
                                .left_0()
                                .right_0()
                                .h(px(2.0))
                                .bg(theme.border_subtle.opacity(0.35))
                                .child(
                                    div()
                                        .h_full()
                                        .w(relative(bar_ratio))
                                        .bg(cat_fg.opacity(0.7)),
                                ),
                        );

                    chunk_rows = chunk_rows.child(group_row);
                }
                ChunkDisplayItem::Single {
                    chunk_index: idx,
                    in_expanded_group,
                } => {
                    let Some(chunk) = doc.chunks.get(idx) else {
                        continue;
                    };
                    let chunk_id = chunk.id;
                    let ct = chunk.chunk_type;
                    let cat = ct.category();
                    let (cat_bg, cat_fg) = theme.category_colors(cat);
                    let is_muted = muted_chunk_ids.contains(&chunk_id);
                    let is_selected = selected_chunk_id == Some(chunk_id);
                    let is_checked = selected_chunk_ids.contains(&chunk_id);
                    let crc_valid = chunk.crc_valid;
                    let hover_tone = self
                        .drag_hover_slot
                        .and_then(|(s, tone)| (s == idx).then_some(tone));

                    let row_bg = if is_selected {
                        theme.accent_soft
                    } else if is_checked {
                        theme.accent_soft.opacity(0.45)
                    } else {
                        theme.card_bg.opacity(0.0)
                    };
                    let row_border = if let Some(tone) = hover_tone {
                        insertion_tone_color(tone, theme).opacity(0.85)
                    } else if is_selected {
                        theme.accent_border
                    } else if !crc_valid {
                        theme.danger.opacity(0.55)
                    } else {
                        theme.border.opacity(0.0)
                    };
                    let row_hover_bg = if is_selected {
                        theme.accent_soft
                    } else {
                        theme.surface_hover
                    };

                    let tag_str = ct.display_string();
                    let plain_name = drawer_chunk_label(&ct, lang);
                    let plain_name_owned = plain_name.to_string();
                    let drag_payload = DraggedChunk {
                        chunk_id,
                        from_index: idx,
                        label: tag_str.clone(),
                        category: cat,
                    };

                    let check_bg = if is_checked {
                        theme.accent
                    } else {
                        theme.card_bg.opacity(0.0)
                    };
                    let check_border = if is_checked {
                        theme.accent
                    } else {
                        theme.border_strong
                    };
                    let checkbox_btn = div()
                        .id(("v2-block-check", chunk_id.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(14.0))
                        .rounded(px(4.0))
                        .bg(check_bg)
                        .border_1()
                        .border_color(check_border)
                        .flex_shrink_0()
                        .cursor_pointer()
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.toggle_chunk_multi_select(chunk_id, cx);
                        }))
                        .when(is_checked, |el| {
                            el.child(icon(IconName::Check, 10.0, theme.text_on_accent))
                        });

                    let mute_fg = if is_muted {
                        theme.warning
                    } else {
                        theme.text_muted
                    };
                    let mute_hover_bg = if is_muted {
                        theme.warning_soft
                    } else {
                        theme.surface_active
                    };
                    let mute_btn = div()
                        .id(("v2-block-mute", chunk_id.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(20.0))
                        .rounded(px(5.0))
                        .when(is_muted, |el| el.bg(theme.warning_soft))
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |s| s.bg(mute_hover_bg))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.toggle_block_mute(chunk_id, cx);
                        }))
                        .child(icon(
                            if is_muted {
                                IconName::EyeOff
                            } else {
                                IconName::Eye
                            },
                            12.0,
                            mute_fg,
                        ));

                    let edit_fg = if is_selected {
                        theme.accent
                    } else {
                        theme.text_secondary
                    };
                    let edit_hover_bg = theme.accent_soft;
                    let edit_btn = div()
                        .id(("v2-block-edit-modal", chunk_id.0))
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(20.0))
                        .rounded(px(5.0))
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |s| s.bg(edit_hover_bg))
                        .on_mouse_down(MouseButton::Left, |_, _, cx| {
                            cx.stop_propagation();
                        })
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.stop_propagation();
                            this.open_chunk_modal(chunk_id, ChunkEditorModalTab::Structured, cx);
                        }))
                        .child(icon(IconName::Edit3, 12.0, edit_fg));

                    let crc_dot_color = if crc_valid {
                        theme.success
                    } else {
                        theme.danger
                    };
                    let crc_dot = div()
                        .id(("v2-block-crc-dot", chunk_id.0))
                        .size(px(6.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(crc_dot_color)
                        .flex_shrink_0()
                        .when(!crc_valid, |el| {
                            el.cursor_pointer()
                                .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                    cx.stop_propagation();
                                })
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    cx.stop_propagation();
                                    this.fix_single_crc(chunk_id, cx);
                                }))
                        });

                    let size_ratio = (chunk.total_disk_len() as f32 / total_file_bytes as f32)
                        .clamp(0.0, 1.0);
                    let bar_ratio = size_ratio.max(if chunk.data.is_empty() { 0.015 } else { 0.025 });

                    let main_line = div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .w_full()
                        .min_w_0()
                        .child(checkbox_btn)
                        .child(icon(IconName::GripVertical, 11.0, theme.text_muted))
                        .child(
                            div()
                                .size(px(5.5))
                                .rounded(px(RADIUS_PILL))
                                .bg(cat_fg)
                                .flex_shrink_0(),
                        )
                        .child(
                            div()
                                .px(px(4.5))
                                .py(px(1.0))
                                .rounded(px(4.0))
                                .bg(cat_bg)
                                .font(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(10.0))
                                .text_color(cat_fg)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(tag_str),
                        )
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.5))
                                .line_height(px(16.0))
                                .text_color(theme.text_primary)
                                .truncate()
                                .min_w_0()
                                .flex_1()
                                .child(plain_name),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format_bytes(chunk.data.len())),
                        )
                        .child(crc_dot)
                        .child(mute_btn)
                        .child(edit_btn);

                    let block_row = div()
                        .id(("v2-block-row", chunk_id.0))
                        .relative()
                        .overflow_hidden()
                        .flex()
                        .flex_col()
                        .w_full()
                        .min_w_0()
                        .pt(px(5.0))
                        .pb(px(6.5))
                        .px(px(6.0))
                        .rounded(px(8.0))
                        .bg(row_bg)
                        .border_1()
                        .border_color(row_border)
                        .when(is_muted, |el| el.opacity(0.55))
                        .cursor_grab()
                        .hover(move |s| s.bg(row_hover_bg))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    if tab.selected_chunk_id != Some(chunk_id) {
                                        tab.selected_chunk_id = Some(chunk_id);
                                        cx.notify();
                                    }
                                }
                            });
                        }))
                        .on_drag(drag_payload, move |d, _, _, cx| {
                            cx.new(|_| BlockDragGhost {
                                label: d.label.clone(),
                                plain_name: plain_name_owned.clone(),
                                from_index: d.from_index,
                                category: d.category,
                                lang,
                                theme: theme_copy,
                            })
                        })
                        .child(main_line)
                        .child(
                            div()
                                .absolute()
                                .bottom_0()
                                .left_0()
                                .right_0()
                                .h(px(2.0))
                                .bg(theme.border_subtle.opacity(0.3))
                                .child(
                                    div()
                                        .h_full()
                                        .w(relative(bar_ratio))
                                        .bg(cat_fg.opacity(if is_selected { 0.85 } else { 0.5 })),
                                ),
                        );

                    // Verified outer row_wrapper hit-testing + viewport scroll gating + 3-tone guides
                    let row_wrapper = div()
                        .id(("v2-block-slot", chunk_id.0))
                        .flex()
                        .flex_col()
                        .w_full()
                        .min_w_0()
                        .when(in_expanded_group, |el| el.pl(px(10.0)))
                        .when(disp_ix + 1 < item_count, |el| el.pb(px(2.0)))
                        .on_drag_move(cx.listener(
                            move |this, ev: &DragMoveEvent<DraggedChunk>, _window, cx| {
                                let inside = this.is_pointer_in_scroll_viewport(ev.event.position)
                                    && ev.bounds.contains(&ev.event.position);
                                let slot_key = DRAWER_CHUNK_SLOT_BASE + idx as u64;

                                if inside {
                                    let dragged = ev.drag(cx).clone();
                                    this.handle_block_track_chunk_hover(
                                        &dragged, idx, slot_key, cx,
                                    );
                                } else if this.drag_hover_slot.is_some_and(|(s, _)| s == idx) {
                                    this.drag_hover_slot = None;
                                    this.clear_drag_simulation_if_slot(slot_key, cx);
                                    cx.notify();
                                }
                            },
                        ))
                        .on_drop(cx.listener(
                            move |this, dragged: &DraggedChunk, _window, cx| {
                                cx.stop_propagation();
                                this.handle_block_track_chunk_drop(dragged, idx, cx);
                            },
                        ))
                        .on_drag_move(cx.listener(
                            move |this, ev: &DragMoveEvent<DraggedPresetBlock>, _window, cx| {
                                let inside = this.is_pointer_in_scroll_viewport(ev.event.position)
                                    && ev.bounds.contains(&ev.event.position);
                                let slot_key = DRAWER_PRESET_SLOT_BASE + idx as u64;

                                if inside {
                                    let dragged = *ev.drag(cx);
                                    this.handle_block_track_preset_hover(
                                        dragged, idx, slot_key, cx,
                                    );
                                } else if this.drag_hover_slot.is_some_and(|(s, _)| s == idx) {
                                    this.drag_hover_slot = None;
                                    this.clear_drag_simulation_if_slot(slot_key, cx);
                                    cx.notify();
                                }
                            },
                        ))
                        .on_drop(cx.listener(
                            move |this, dragged: &DraggedPresetBlock, _window, cx| {
                                cx.stop_propagation();
                                this.handle_block_track_preset_drop(*dragged, Some(idx), cx);
                            },
                        ))
                        .when_some(hover_tone, |el, tone| {
                            el.child(insertion_guide_bar(tone, theme))
                        })
                        .child(block_row);

                    chunk_rows = chunk_rows.child(row_wrapper);
                }
            }
        }

        // Bottom Dashed Trash Dropzone with live mid-drag deletion preview
        let danger_bg = theme.danger_soft;
        let danger_fg = theme.danger;
        let trash_active = self.drag_hover_trash;
        let trash_fg = if trash_active {
            danger_fg
        } else {
            theme.text_muted
        };
        let trash_dropzone = div()
            .id("v2-blocks-trash-dropzone")
            .flex()
            .items_center()
            .justify_center()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .h(px(30.0))
            .px(px(10.0))
            .rounded(px(8.0))
            .bg(if trash_active {
                danger_bg
            } else {
                theme.card_bg.opacity(0.0)
            })
            .border_1()
            .border_dashed()
            .border_color(if trash_active {
                danger_fg
            } else {
                theme.border_strong
            })
            .font(if trash_active {
                ui_font_semibold()
            } else {
                ui_font_medium()
            })
            .text_size(px(11.5))
            .text_color(trash_fg)
            .drag_over::<DraggedChunk>(move |s, _, _, _| {
                s.bg(danger_bg).border_color(danger_fg).text_color(danger_fg)
            })
            .on_drag_move(cx.listener(
                |this, ev: &DragMoveEvent<DraggedChunk>, _window, cx| {
                    let inside = this.is_pointer_in_scroll_viewport(ev.event.position)
                        && ev.bounds.contains(&ev.event.position);
                    if inside {
                        let dragged = ev.drag(cx).clone();
                        this.handle_block_track_trash_hover(&dragged, cx);
                    } else if this.drag_hover_trash {
                        this.drag_hover_trash = false;
                        this.clear_drag_simulation_if_slot(DRAWER_TRASH_SLOT_KEY, cx);
                        cx.notify();
                    }
                },
            ))
            .on_drop(cx.listener(|this, dragged: &DraggedChunk, _window, cx| {
                cx.stop_propagation();
                this.handle_block_track_trash_drop(dragged, cx);
            }))
            .child(icon(IconName::Trash, 13.0, trash_fg))
            .child(
                div()
                    .min_w_0()
                    .truncate()
                    .child(if trash_active {
                        tr(
                            lang,
                            "松手移除 · 画布正在预演",
                            "Release to remove · Live preview",
                        )
                    } else {
                        tr(lang, "拖至此处移除数据块", "Drop chunk here to remove")
                    }),
            );

        let sec1 = drawer_section(theme)
            .py(px(11.0))
            .gap(px(8.0))
            .child(section1_header)
            .child(search_strip)
            .child(tools_section)
            .when_some(muted_strip, |el, s| el.child(s))
            .when_some(batch_toolbar, |el, bar| el.child(bar))
            .child(chunk_rows)
            .child(trash_dropzone);

        // Selected Chunk Quick Actions + Direct Dedicated Chunk Editor Modal Launch
        let sec_selected = {
            let sel_entry = selected_chunk_id
                .and_then(|id| doc.chunks.iter().enumerate().find(|(_, c)| c.id == id))
                .or_else(|| doc.chunks.first().map(|c| (0, c)));

            sel_entry.map(|(sel_idx, chunk)| {
                let chunk_id = chunk.id;
                let offset = offsets.get(sel_idx).copied().unwrap_or(8);
                let stored_crc = chunk.crc;
                let expected_crc = compute_crc(&chunk.chunk_type.0, &chunk.data);
                let crc_ok = chunk.crc_valid && stored_crc == expected_crc;

                drawer_section(theme)
                    .py(px(11.0))
                    .gap(px(8.0))
                    .child(drawer_section_header(
                        tr(lang, "选中块操作", "Selected Chunk"),
                        Some(format!("#{sel_idx} {}", chunk.chunk_type.display_string()).into()),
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
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .text_color(theme.text_secondary)
                                    .child(format!(
                                        "0x{offset:08X} · {}",
                                        format_bytes(chunk.data.len())
                                    )),
                            )
                            .child(
                                div()
                                    .id("v2-sel-crc-badge")
                                    .flex()
                                    .items_center()
                                    .gap(px(3.0))
                                    .px(px(6.0))
                                    .py(px(1.5))
                                    .rounded(px(5.0))
                                    .bg(if crc_ok {
                                        theme.success_soft
                                    } else {
                                        theme.danger_soft
                                    })
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .text_color(if crc_ok {
                                        theme.success
                                    } else {
                                        theme.danger
                                    })
                                    .when(!crc_ok, |el| {
                                        el.cursor_pointer().on_click(cx.listener(
                                            move |this, _, _, cx| {
                                                this.fix_single_crc(chunk_id, cx);
                                            },
                                        ))
                                    })
                                    .child(icon(
                                        if crc_ok {
                                            IconName::Check
                                        } else {
                                            IconName::X
                                        },
                                        10.0,
                                        if crc_ok {
                                            theme.success
                                        } else {
                                            theme.danger
                                        },
                                    ))
                                    .child(format!("CRC 0x{stored_crc:08X}")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .w_full()
                            .child(
                                rounded_button_with_icon(
                                    "v2-open-chunk-modal-structured",
                                    IconName::Edit3,
                                    tr(lang, "独立编辑窗", "Chunk Editor"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .flex_1()
                                .h(px(30.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.open_chunk_modal(
                                        chunk_id,
                                        ChunkEditorModalTab::Structured,
                                        cx,
                                    );
                                })),
                            )
                            .child(
                                rounded_button_with_icon(
                                    "v2-open-chunk-modal-hex",
                                    IconName::Code,
                                    "Hex",
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(30.0))
                                .px(px(10.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.open_chunk_modal(chunk_id, ChunkEditorModalTab::Hex, cx);
                                })),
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
                                compact_button(
                                    "v2-sel-dup",
                                    tr(lang, "复制", "Dup"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(23.0))
                                .px(px(7.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.duplicate_chunk(chunk_id, cx);
                                })),
                            )
                            .child(
                                compact_button(
                                    "v2-sel-export",
                                    tr(lang, "导出块", "Export"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(23.0))
                                .px(px(7.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.export_selected_chunk_dialog(cx);
                                })),
                            )
                            .child(
                                compact_button(
                                    "v2-sel-recalc-crc",
                                    tr(lang, "重算 CRC", "Recalc CRC"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(23.0))
                                .px(px(7.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.fix_single_crc(chunk_id, cx);
                                })),
                            )
                            .child(
                                compact_button(
                                    "v2-sel-corrupt-crc",
                                    tr(lang, "破坏 CRC", "Corrupt CRC"),
                                    ButtonVariant::Danger,
                                    false,
                                    theme,
                                )
                                .h(px(23.0))
                                .px(px(7.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.corrupt_single_crc(chunk_id, cx);
                                })),
                            ),
                    )
            })
        };

        // Section 2: 2-Column Preset Effect Blocks Grid (7 chips)
        let presets = list_preset_blocks();
        let mut preset_rows = div().flex().flex_col().gap(px(8.0)).w_full().min_w_0();

        for (pair_idx, pair) in presets.chunks(2).enumerate() {
            let mut row = div()
                .flex()
                .flex_row()
                .gap(px(8.0))
                .w_full()
                .min_w_0();

            for (offset_in_pair, spec) in pair.iter().enumerate() {
                let p_idx = pair_idx * 2 + offset_in_pair;
                let kind = spec.kind;
                let chunk_type = spec.chunk_type;
                let accent_hex = spec.accent_hex;
                let accent_col = hex_hsla(accent_hex);
                let preset_icon = preset_icon_name(kind);
                let is_hovered = self.hovered_preset_kind == Some(kind);
                let short_label = preset_short_label(kind, lang);
                let ghost_title = tr(lang, spec.title_zh, spec.title_en).to_string();
                let hover_bg = theme.card_bg;
                let icon_box_bg = accent_col.opacity(if theme.is_dark { 0.22 } else { 0.13 });

                let drag_payload = DraggedPresetBlock {
                    kind,
                    chunk_type,
                    accent_hex,
                };

                let chip = div()
                    .id(("v2-preset-chip", p_idx))
                    .flex()
                    .items_center()
                    .gap(px(7.0))
                    .flex_1()
                    .min_w_0()
                    .px(px(8.0))
                    .py(px(7.0))
                    .rounded(px(9.0))
                    .bg(if is_hovered {
                        theme.card_bg
                    } else {
                        theme.subcard_bg
                    })
                    .border_1()
                    .border_color(if is_hovered {
                        accent_col.opacity(0.72)
                    } else {
                        theme.border
                    })
                    .cursor_grab()
                    .hover(move |s| s.bg(hover_bg).border_color(accent_col.opacity(0.72)))
                    .on_drag(drag_payload, move |d, _, _, cx| {
                        cx.new(|_| PresetDragGhost {
                            icon_name: preset_icon,
                            title: ghost_title.clone(),
                            chunk_type: d.chunk_type,
                            accent_hex: d.accent_hex,
                            lang,
                            theme: theme_copy,
                        })
                    })
                    .on_hover(cx.listener(move |this, hovered: &bool, _window, cx| {
                        if *hovered {
                            if cx.has_active_drag() {
                                return;
                            }
                            this.hovered_preset_kind = Some(kind);
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    if !matches!(
                                        tab.hover_preview,
                                        HoverPreviewEffect::DragSimulation(_)
                                    ) {
                                        let effect = build_preset_hover_effect(
                                            &tab.doc,
                                            &tab.preview_options,
                                            kind,
                                        );
                                        if tab.hover_preview != effect {
                                            tab.set_hover_preview(effect);
                                            cx.notify();
                                        }
                                    }
                                }
                            });
                            cx.notify();
                        } else if this.hovered_preset_kind == Some(kind) {
                            this.hovered_preset_kind = None;
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    if !matches!(
                                        tab.hover_preview,
                                        HoverPreviewEffect::DragSimulation(_)
                                    ) {
                                        tab.clear_hover_preview();
                                        cx.notify();
                                    }
                                }
                            });
                            cx.notify();
                        }
                    }))
                    .on_click(cx.listener(move |this, _, _window, cx| {
                        cx.stop_propagation();
                        this.apply_preset_block_click(kind, cx);
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(22.0))
                            .rounded(px(6.0))
                            .bg(icon_box_bg)
                            .flex_shrink_0()
                            .child(icon(preset_icon, 13.0, accent_col)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(1.0))
                            .min_w_0()
                            .flex_1()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.5))
                                    .line_height(px(15.0))
                                    .text_color(theme.text_primary)
                                    .whitespace_nowrap()
                                    .child(short_label),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.0))
                                    .line_height(px(13.0))
                                    .text_color(theme.text_muted)
                                    .child(chunk_type.display_string()),
                            ),
                    );

                row = row.child(chip);
            }

            if pair.len() == 1 {
                row = row.child(div().flex_1().min_w_0());
            }

            preset_rows = preset_rows.child(row);
        }

        let sec_presets = drawer_section_last()
            .child(drawer_section_header(
                tr(lang, "预设效果积木", "Preset Effect Blocks"),
                Some(tr(lang, "拖入列表或画布", "Drag to list or canvas").into()),
                theme,
            ))
            .child(preset_rows);

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec1)
            .when_some(sec_selected, |el, s| el.child(s))
            .child(sec_presets)
    }

    // -----------------------------------------------------------------------
    // Panel 2: ToolRailTab::Palette — PLTE Grid, gAMA, bKGD/tRNS, sRGB/pHYs
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_panel_palette(
        &self,
        doc: &PngDocument,
        decoded: Option<&DecodeOutput>,
        preview_opts: &PreviewOptions,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let sec_palette = self.render_palette_section(doc, decoded, lang, theme, cx);
        let sec_gamma = self.render_gamma_section(doc, decoded, cache, lang, theme, cx);
        let sec_matte = self.render_matte_trns_section(doc, decoded, preview_opts, lang, theme, cx);
        let sec_color_phys = self.render_color_phys_section(doc, decoded, cache, lang, theme, cx);

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_palette)
            .child(sec_gamma)
            .child(sec_matte)
            .child(sec_color_phys)
    }

    fn render_palette_section(
        &self,
        doc: &PngDocument,
        decoded: Option<&DecodeOutput>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let plte_chunk_id = doc.first_chunk(ChunkType::PLTE).map(|c| c.id);
        let trns_chunk_id = doc.first_chunk(ChunkType::TRNS).map(|c| c.id);
        let bit_depth = resolve_bit_depth(doc, decoded);
        let bit_depth_label = format!("{bit_depth}-bit");
        let entries = if plte_chunk_id.is_some() {
            read_palette(doc, decoded.and_then(|d| d.palette_indices.as_deref()))
        } else {
            Vec::new()
        };

        if entries.is_empty() {
            let color_desc = decoded
                .map(|d| color_type_label(d.ihdr.color_type, lang))
                .or_else(|| {
                    doc.parse_ihdr()
                        .map(|h| color_type_label(h.color_type, lang))
                })
                .unwrap_or_else(|| tr(lang, "真彩色", "TrueColor"));
            let meta = format!("{color_desc} · {bit_depth_label}");

            let mut sec = drawer_section(theme)
                .child(drawer_section_header(
                    tr(lang, "索引调色板", "Indexed Palette"),
                    Some(meta.into()),
                    theme,
                ))
                .child(
                    div()
                        .text_xs()
                        .line_height(px(18.0))
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "当前图像为真彩色或灰度直存格式，不含 PLTE 索引调色板。",
                            "Current image is TrueColor or Grayscale and has no PLTE palette.",
                        )),
                );

            if let Some(trns_id) = trns_chunk_id {
                sec = sec.child(
                    rounded_button_with_icon(
                        "v2-palette-open-trns-modal",
                        IconName::Maximize2,
                        tr(lang, "独立 tRNS 编辑窗", "Open tRNS Editor"),
                        ButtonVariant::SoftAccent,
                        false,
                        theme,
                    )
                    .h(px(27.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_chunk_modal(trns_id, ChunkEditorModalTab::Structured, cx);
                    })),
                );
            }

            return sec;
        }

        let is_indexed_png = decoded
            .map(|d| d.ihdr.color_type.uses_palette())
            .unwrap_or(true);
        let total_pixels: usize = entries.iter().map(|e| e.pixel_count).sum();

        // Header with bit-depth badge, swap mode toggle & Dedicated Palette Editor Modal button
        let mode_pill = is_indexed_png.then(|| {
            let active = self.palette_remap_pixels;
            let (bg, fg, border, hover_bg) = if active {
                (
                    theme.accent_soft,
                    theme.accent,
                    theme.accent_border,
                    theme.accent_soft,
                )
            } else {
                (
                    theme.subcard_bg,
                    theme.text_secondary,
                    theme.border,
                    theme.surface_hover,
                )
            };
            div()
                .id("v2-palette-swap-mode-toggle")
                .flex()
                .items_center()
                .h(px(22.0))
                .px(px(8.0))
                .rounded(px(RADIUS_PILL))
                .bg(bg)
                .border_1()
                .border_color(border)
                .font(ui_font_medium())
                .text_size(px(10.5))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.palette_remap_pixels = !this.palette_remap_pixels;
                    cx.notify();
                }))
                .child(if active {
                    tr(lang, "保持画面重排", "Keep Pixels")
                } else {
                    tr(lang, "趣味换色", "Creative Swap")
                })
        });

        let popout_target_id = plte_chunk_id.or(trns_chunk_id);
        let popout_btn = popout_target_id.map(|cid| {
            let hover_bg = theme.accent_soft;
            let fg = theme.accent;
            div()
                .id("v2-palette-open-modal")
                .flex()
                .items_center()
                .gap(px(4.0))
                .h(px(23.0))
                .px(px(8.0))
                .rounded(px(RADIUS_PILL))
                .bg(theme.accent_soft.opacity(0.75))
                .border_1()
                .border_color(theme.accent_border)
                .font(ui_font_medium())
                .text_size(px(10.5))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.open_chunk_modal(cid, ChunkEditorModalTab::Structured, cx);
                }))
                .child(icon(IconName::Maximize2, 11.0, fg))
                .child(tr(lang, "独立调色板编辑窗", "Palette Window"))
        });

        let header = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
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
                            .child(
                                div()
                                    .font(ui_font_medium())
                                    .text_size(px(12.0))
                                    .text_color(theme.text_secondary)
                                    .truncate()
                                    .child(tr(lang, "索引调色板", "Indexed Palette")),
                            )
                            .child(
                                pill_badge(bit_depth_label, theme.slate_badge_bg, theme.slate_badge_fg)
                                    .px(px(6.0))
                                    .py(px(1.0)),
                            ),
                    )
                    .when_some(mode_pill, |el, pill| el.child(pill)),
            )
            .when_some(popout_btn, |el, btn| {
                el.child(div().flex().items_center().justify_end().w_full().child(btn))
            });

        // 8-column rounded swatch grid (28px height, crisp dark-mode contrast)
        let visible_limit = if self.palette_show_all {
            entries.len()
        } else {
            entries.len().min(PALETTE_COLLAPSE_THRESHOLD)
        };
        let theme_copy = *theme;
        let accent = theme.accent;

        let mut grid = div().flex().flex_col().gap(px(4.0)).w_full().min_w_0();
        for row_slice in entries[..visible_limit].chunks(8) {
            let mut row = div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(4.0))
                .w_full()
                .min_w_0();

            for entry in row_slice {
                let idx = entry.index;
                let rgb_val = entry.rgb;
                let alpha = entry.alpha;
                let is_selected = self.selected_palette_idx == Some(idx);
                let is_hovered = self.hovered_palette_idx == Some(idx);
                let hex = ((rgb_val[0] as u32) << 16)
                    | ((rgb_val[1] as u32) << 8)
                    | (rgb_val[2] as u32);
                let fg = contrast_text_for_rgb(rgb_val);
                let base_border = if theme.is_dark {
                    hex_hsla(0xFFFFFF).opacity(0.22)
                } else {
                    hex_hsla(0x0F172A).opacity(0.14)
                };

                let drag_payload = DraggedPaletteEntry {
                    index: idx,
                    rgb: rgb_val,
                };

                let tile = div()
                    .id(("v2-pal-swatch", idx as usize))
                    .relative()
                    .flex()
                    .items_center()
                    .justify_center()
                    .flex_1()
                    .min_w_0()
                    .h(px(28.0))
                    .rounded(px(6.0))
                    .overflow_hidden()
                    .bg(rgb(hex))
                    .border_1()
                    .border_color(if is_selected {
                        theme.accent
                    } else if is_hovered {
                        theme.accent_border
                    } else {
                        base_border
                    })
                    .when(is_selected, |el| el.border_2())
                    .cursor_grab()
                    .drag_over::<DraggedPaletteEntry>(move |s, _, _, _| {
                        s.border_2().border_color(accent)
                    })
                    .on_drag(drag_payload, move |payload, _, _, cx| {
                        cx.new(|_| PaletteDragGhost {
                            index: payload.index,
                            rgb: payload.rgb,
                            theme: theme_copy,
                        })
                    })
                    .on_drop(cx.listener(
                        move |this, dragged: &DraggedPaletteEntry, _window, cx| {
                            this.handle_palette_drop(dragged.index, idx, cx);
                        },
                    ))
                    .on_hover(cx.listener(move |this, hovered: &bool, _window, cx| {
                        if *hovered {
                            this.hovered_palette_idx = Some(idx);
                            this.set_hover_preview(HoverPreviewEffect::HighlightPalette(idx), cx);
                            cx.notify();
                        } else {
                            if this.hovered_palette_idx == Some(idx) {
                                this.hovered_palette_idx = None;
                                cx.notify();
                            }
                            this.clear_hover_if(HoverPreviewEffect::HighlightPalette(idx), cx);
                        }
                    }))
                    .on_click(cx.listener(move |this, _, _window, cx| {
                        this.palette_scrub = None;
                        if this.selected_palette_idx == Some(idx) {
                            this.selected_palette_idx = None;
                        } else {
                            this.selected_palette_idx = Some(idx);
                        }
                        cx.notify();
                    }))
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_size(px(9.5))
                            .text_color(fg)
                            .child(format!("{idx}")),
                    )
                    .when(alpha < 255, |el| {
                        let ratio = (alpha as f32 / 255.0).clamp(0.0, 1.0);
                        el.child(
                            div()
                                .absolute()
                                .bottom_0()
                                .left_0()
                                .right_0()
                                .h(px(3.0))
                                .bg(theme.stage_bg.opacity(0.7))
                                .child(div().h_full().w(relative(ratio)).bg(theme.info)),
                        )
                    });

                row = row.child(tile);
            }

            for _ in row_slice.len()..8 {
                row = row.child(div().flex_1().min_w_0());
            }

            grid = grid.child(row);
        }

        // Subtle live telemetry strip for hovered or selected swatch
        let active_info = self
            .hovered_palette_idx
            .and_then(|idx| entries.iter().find(|e| e.index == idx))
            .or_else(|| {
                self.selected_palette_idx
                    .and_then(|idx| entries.iter().find(|e| e.index == idx))
            });

        let readout_strip = active_info.map(|e| {
            let pct = if total_pixels > 0 {
                (e.pixel_count as f64 / total_pixels as f64) * 100.0
            } else {
                0.0
            };
            let hex = format!("#{:02X}{:02X}{:02X}", e.rgb[0], e.rgb[1], e.rgb[2]);
            let sw_hex =
                ((e.rgb[0] as u32) << 16) | ((e.rgb[1] as u32) << 8) | (e.rgb[2] as u32);
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .w_full()
                .pt(px(2.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .min_w_0()
                        .child(
                            div()
                                .size(px(12.0))
                                .rounded(px(3.0))
                                .bg(rgb(sw_hex))
                                .border_1()
                                .border_color(theme.border_strong)
                                .flex_shrink_0(),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .child(format!("#{} {hex}", e.index)),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_muted)
                                .child(format!("A:{}", e.alpha)),
                        ),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.accent)
                        .whitespace_nowrap()
                        .child(format!("{} px ({pct:.1}%)", e.pixel_count)),
                )
        });

        let expand_btn = (entries.len() > PALETTE_COLLAPSE_THRESHOLD).then(|| {
            let lbl = if self.palette_show_all {
                tr(lang, "收起色块", "Show Fewer").to_string()
            } else {
                match lang {
                    Lang::Zh => format!("展开全部 {} 色", entries.len()),
                    Lang::En => format!("Show All {} Colors", entries.len()),
                }
            };
            compact_button("v2-pal-expand", lbl, ButtonVariant::Ghost, false, theme)
                .w_full()
                .h(px(25.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.palette_show_all = !this.palette_show_all;
                    cx.notify();
                }))
        });

        let editor_panel = self
            .selected_palette_idx
            .and_then(|sel_idx| entries.iter().find(|e| e.index == sel_idx))
            .map(|entry| self.render_palette_editor(*entry, lang, theme, cx));

        drawer_section(theme)
            .child(header)
            .child(grid)
            .when_some(readout_strip, |el, s| el.child(s))
            .when_some(expand_btn, |el, b| el.child(b))
            .when_some(editor_panel, |el, e| el.child(e))
    }

    fn render_palette_editor(
        &self,
        entry: PaletteEntry,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let idx = entry.index;
        let (cur_rgb, cur_alpha) = match self.palette_scrub {
            Some((scrub_idx, rgb_val, a)) if scrub_idx == idx => (rgb_val, a),
            _ => (entry.rgb, entry.alpha),
        };
        let hex_u32 =
            ((cur_rgb[0] as u32) << 16) | ((cur_rgb[1] as u32) << 8) | (cur_rgb[2] as u32);
        let hex_label = format!("#{:02X}{:02X}{:02X}", cur_rgb[0], cur_rgb[1], cur_rgb[2]);
        let alpha_pct = ((cur_alpha as f32 / 255.0) * 100.0).round() as u32;

        let v_r_ch = cx.entity().downgrade();
        let v_r_co = cx.entity().downgrade();
        let v_g_ch = cx.entity().downgrade();
        let v_g_co = cx.entity().downgrade();
        let v_b_ch = cx.entity().downgrade();
        let v_b_co = cx.entity().downgrade();
        let v_a_ch = cx.entity().downgrade();
        let v_a_co = cx.entity().downgrade();

        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .pt(px(10.0))
            .border_t_1()
            .border_color(theme.border_subtle)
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
                            .gap(px(7.0))
                            .child(
                                div()
                                    .size(px(18.0))
                                    .rounded(px(5.0))
                                    .bg(rgb(hex_u32))
                                    .border_1()
                                    .border_color(theme.border_strong),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_xs()
                                    .text_color(theme.text_primary)
                                    .child(format!("#{idx} · {hex_label}")),
                            ),
                    )
                    .child(
                        compact_button(
                            "v2-pal-close-editor",
                            tr(lang, "收起", "Done"),
                            ButtonVariant::Ghost,
                            false,
                            theme,
                        )
                        .h(px(23.0))
                        .px(px(7.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.selected_palette_idx = None;
                            this.palette_scrub = None;
                            cx.notify();
                        })),
                    ),
            )
            .child(render_inline_slider(
                "v2-pal-slider-r",
                &self.pal_r_slider,
                tr(lang, "红 (R)", "Red (R)"),
                format!("{}", cur_rgb[0]),
                0.0,
                255.0,
                Some(1.0),
                cur_rgb[0] as f32,
                Some(hex_hsla(0xE11D48)),
                theme,
                move |v, _, cx| {
                    let _ = v_r_ch.update(cx, |this, cx| {
                        this.preview_palette_channel(
                            idx,
                            0,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
                move |v, _, cx| {
                    let _ = v_r_co.update(cx, |this, cx| {
                        this.commit_palette_channel(
                            idx,
                            0,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
            ))
            .child(render_inline_slider(
                "v2-pal-slider-g",
                &self.pal_g_slider,
                tr(lang, "绿 (G)", "Green (G)"),
                format!("{}", cur_rgb[1]),
                0.0,
                255.0,
                Some(1.0),
                cur_rgb[1] as f32,
                Some(hex_hsla(0x0EA56E)),
                theme,
                move |v, _, cx| {
                    let _ = v_g_ch.update(cx, |this, cx| {
                        this.preview_palette_channel(
                            idx,
                            1,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
                move |v, _, cx| {
                    let _ = v_g_co.update(cx, |this, cx| {
                        this.commit_palette_channel(
                            idx,
                            1,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
            ))
            .child(render_inline_slider(
                "v2-pal-slider-b",
                &self.pal_b_slider,
                tr(lang, "蓝 (B)", "Blue (B)"),
                format!("{}", cur_rgb[2]),
                0.0,
                255.0,
                Some(1.0),
                cur_rgb[2] as f32,
                Some(hex_hsla(0x2563EB)),
                theme,
                move |v, _, cx| {
                    let _ = v_b_ch.update(cx, |this, cx| {
                        this.preview_palette_channel(
                            idx,
                            2,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
                move |v, _, cx| {
                    let _ = v_b_co.update(cx, |this, cx| {
                        this.commit_palette_channel(
                            idx,
                            2,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
            ))
            .child(render_inline_slider(
                "v2-pal-slider-a",
                &self.pal_a_slider,
                tr(lang, "不透明度 (Alpha)", "Alpha"),
                format!("{alpha_pct}% ({cur_alpha})"),
                0.0,
                255.0,
                Some(1.0),
                cur_alpha as f32,
                Some(theme.info),
                theme,
                move |v, _, cx| {
                    let _ = v_a_ch.update(cx, |this, cx| {
                        this.preview_palette_channel(
                            idx,
                            3,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
                move |v, _, cx| {
                    let _ = v_a_co.update(cx, |this, cx| {
                        this.commit_palette_channel(
                            idx,
                            3,
                            v.round() as u8,
                            cur_rgb,
                            cur_alpha,
                            cx,
                        );
                    });
                },
            ))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        compact_button(
                            "v2-pal-a-0",
                            "0%",
                            ButtonVariant::Secondary,
                            cur_alpha == 0,
                            theme,
                        )
                        .flex_1()
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.commit_palette_channel(idx, 3, 0, cur_rgb, cur_alpha, cx);
                        })),
                    )
                    .child(
                        compact_button(
                            "v2-pal-a-128",
                            "50%",
                            ButtonVariant::Secondary,
                            (cur_alpha as i32 - 128).abs() <= 4,
                            theme,
                        )
                        .flex_1()
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.commit_palette_channel(idx, 3, 128, cur_rgb, cur_alpha, cx);
                        })),
                    )
                    .child(
                        compact_button(
                            "v2-pal-a-255",
                            "100%",
                            ButtonVariant::Secondary,
                            cur_alpha == 255,
                            theme,
                        )
                        .flex_1()
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.commit_palette_channel(idx, 3, 255, cur_rgb, cur_alpha, cx);
                        })),
                    ),
            )
    }

    fn preview_palette_channel(
        &mut self,
        idx: u8,
        channel: u8,
        val: u8,
        base_rgb: [u8; 3],
        base_alpha: u8,
        cx: &mut Context<Self>,
    ) {
        let (mut rgb_val, mut alpha) = match self.palette_scrub {
            Some((s_idx, r, a)) if s_idx == idx => (r, a),
            _ => (base_rgb, base_alpha),
        };
        match channel {
            0 => rgb_val[0] = val,
            1 => rgb_val[1] = val,
            2 => rgb_val[2] = val,
            _ => alpha = val,
        }
        self.palette_scrub = Some((idx, rgb_val, alpha));

        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let mut preview_doc = tab.doc.clone();
                let _ = set_palette_color(&mut preview_doc, idx, rgb_val);
                let _ = set_palette_alpha(&mut preview_doc, idx, alpha);
                tab.set_hover_preview(HoverPreviewEffect::TempDocument(preview_doc));
                cx.notify();
            }
        });
        cx.notify();
    }

    fn commit_palette_channel(
        &mut self,
        idx: u8,
        channel: u8,
        val: u8,
        base_rgb: [u8; 3],
        base_alpha: u8,
        cx: &mut Context<Self>,
    ) {
        let (mut rgb_val, mut alpha) = match self.palette_scrub.take() {
            Some((s_idx, r, a)) if s_idx == idx => (r, a),
            _ => (base_rgb, base_alpha),
        };
        match channel {
            0 => rgb_val[0] = val,
            1 => rgb_val[1] = val,
            2 => rgb_val[2] = val,
            _ => alpha = val,
        }

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
                let mut next = tab.doc.clone();
                let res = set_palette_color(&mut next, idx, rgb_val)
                    .and_then(|_| set_palette_alpha(&mut next, idx, alpha));
                if res.is_ok() {
                    let label = match lang {
                        Lang::Zh => format!("调整调色板 #{idx} 颜色"),
                        Lang::En => format!("Edit palette color #{idx}"),
                    };
                    tab.push_edit(label, next);
                    cx.notify();
                }
            }
        });
        cx.notify();
    }

    fn handle_palette_drop(&mut self, from_idx: u8, to_idx: u8, cx: &mut Context<Self>) {
        if from_idx == to_idx {
            return;
        }
        self.palette_scrub = None;
        let remap = self.palette_remap_pixels;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
                let mut next = tab.doc.clone();
                match swap_palette_entries(&mut next, from_idx, to_idx, remap) {
                    Ok(()) => {
                        let msg = if remap {
                            match lang {
                                Lang::Zh => format!(
                                    "已无损重排色表 #{from_idx} ↔ #{to_idx}（画面保持不变）"
                                ),
                                Lang::En => format!(
                                    "Reordered palette #{from_idx} ↔ #{to_idx} (pixels unchanged)"
                                ),
                            }
                        } else {
                            match lang {
                                Lang::Zh => format!("已互换颜色 #{from_idx} ↔ #{to_idx}"),
                                Lang::En => {
                                    format!("Swapped palette colors #{from_idx} ↔ #{to_idx}")
                                }
                            }
                        };
                        tab.push_edit(msg.clone(), next);
                        store.prefs.show_toast(ToastLevel::Success, msg);
                        cx.notify();
                    }
                    Err(err) => {
                        let msg = match lang {
                            Lang::Zh => format!("交换色块失败：{err}"),
                            Lang::En => format!("Palette swap failed: {err}"),
                        };
                        store.prefs.show_toast(ToastLevel::Warning, msg);
                        cx.notify();
                    }
                }
            }
        });
    }

    fn render_gamma_section(
        &self,
        doc: &PngDocument,
        decoded: Option<&DecodeOutput>,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let has_gamma = doc.first_chunk(ChunkType::GAMA).is_some();
        let file_gamma = decoded.and_then(|d| d.gamma).unwrap_or(STANDARD_GAMMA);
        let current_gamma = self.gamma_scrub_value.unwrap_or(file_gamma);
        let gamma_target = cache.thumb_gamma_target;

        let header_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .font(ui_font_medium())
                    .text_size(px(12.0))
                    .text_color(theme.text_secondary)
                    .child(tr(lang, "伽马亮度曲线 (gAMA)", "Gamma Curve (gAMA)")),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.0))
                            .text_color(theme.accent)
                            .child(format!("γ = {current_gamma:.2}")),
                    )
                    .when(has_gamma, |el| {
                        let accent = theme.accent;
                        let hover_bg = theme.accent_soft;
                        el.child(
                            div()
                                .id("v2-gamma-reset")
                                .px(px(5.0))
                                .py(px(1.5))
                                .rounded(px(5.0))
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(accent)
                                .cursor_pointer()
                                .hover(move |s| s.bg(hover_bg))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |store, cx| {
                                        let lang = store.prefs.lang;
                                        if let Some(tab) = store.active_tab_mut() {
                                            tab.clear_hover_preview();
                                            let mut next = tab.doc.clone();
                                            if remove_gamma(&mut next) {
                                                tab.push_edit(
                                                    tr(lang, "移除伽马曲线", "Remove Gamma Curve"),
                                                    next,
                                                );
                                                store.prefs.show_toast(
                                                    ToastLevel::Info,
                                                    tr(
                                                        lang,
                                                        "已恢复默认亮度曲线",
                                                        "Restored default brightness curve",
                                                    ),
                                                );
                                                cx.notify();
                                            }
                                        }
                                    });
                                }))
                                .child(tr(lang, "重置", "Reset")),
                        )
                    }),
            );

        let gamma_preview = mini_before_after_card(
            "v2-mini-gamma",
            tr(lang, "亮度曲线预演", "Brightness Preview"),
            tr(lang, "悬停画布实时预演，点击应用", "Hover to preview, click to apply"),
            cache.thumb_base.clone(),
            cache.thumb_gamma_after.clone(),
            Some(ChunkType::GAMA),
            false,
            Some((
                if has_gamma {
                    format!("γ {file_gamma:.2}").into()
                } else {
                    tr(lang, "默认", "Default").into()
                },
                theme.accent_soft,
                theme.accent,
            )),
            lang,
            theme,
        )
        .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
            if *hovered {
                this.set_hover_preview(HoverPreviewEffect::OverrideGamma(gamma_target), cx);
            } else {
                this.clear_hover_if(HoverPreviewEffect::OverrideGamma(gamma_target), cx);
            }
        }))
        .on_click(cx.listener(move |this, _, _, cx| {
            this.apply_gamma_value(gamma_target, cx);
        }));

        let view_gamma_change = cx.entity().downgrade();
        let view_gamma_commit = cx.entity().downgrade();

        let gamma_slider = render_inline_slider(
            "v2-slider-gamma",
            &self.gamma_slider,
            tr(lang, "微调亮度曲线", "Fine-tune Gamma"),
            format!("{current_gamma:.2}"),
            0.35,
            1.20,
            Some(0.01),
            current_gamma.clamp(0.35, 1.20),
            Some(theme.accent),
            theme,
            move |val, _window, cx| {
                let _ = view_gamma_change.update(cx, |this, cx| {
                    this.gamma_scrub_value = Some(val);
                    this.set_hover_preview(HoverPreviewEffect::OverrideGamma(val), cx);
                    cx.notify();
                });
            },
            move |val, _window, cx| {
                let _ = view_gamma_commit.update(cx, |this, cx| {
                    this.gamma_scrub_value = None;
                    this.apply_gamma_value(val, cx);
                });
            },
        );

        let presets_row = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .w_full()
            .child(
                self.gamma_preset_chip(
                    "v2-gamma-bright",
                    tr(lang, "更明亮", "Brighter"),
                    BRIGHTER_GAMMA,
                    has_gamma && (file_gamma - BRIGHTER_GAMMA).abs() < 0.04,
                    theme,
                    cx,
                )
                .flex_1(),
            )
            .child(
                self.gamma_preset_chip(
                    "v2-gamma-std",
                    tr(lang, "标准", "Standard"),
                    STANDARD_GAMMA,
                    !has_gamma || (file_gamma - STANDARD_GAMMA).abs() < 0.03,
                    theme,
                    cx,
                )
                .flex_1(),
            )
            .child(
                self.gamma_preset_chip(
                    "v2-gamma-deep",
                    tr(lang, "更深沉", "Deeper"),
                    DEEPER_GAMMA,
                    has_gamma && (file_gamma - DEEPER_GAMMA).abs() < 0.04,
                    theme,
                    cx,
                )
                .flex_1(),
            );

        drawer_section(theme)
            .child(header_row)
            .child(gamma_preview)
            .child(gamma_slider)
            .child(presets_row)
    }

    fn gamma_preset_chip(
        &self,
        id: impl Into<ElementId>,
        label: &'static str,
        gamma: f32,
        active: bool,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        compact_button(id, label, ButtonVariant::Secondary, active, theme)
            .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                if *hovered {
                    this.set_hover_preview(HoverPreviewEffect::OverrideGamma(gamma), cx);
                } else {
                    this.clear_hover_if(HoverPreviewEffect::OverrideGamma(gamma), cx);
                }
            }))
            .on_click(cx.listener(move |this, _, _, cx| {
                this.apply_gamma_value(gamma, cx);
            }))
    }

    fn apply_gamma_value(&self, gamma: f32, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
                let mut next = tab.doc.clone();
                set_gamma(&mut next, gamma);
                tab.preview_options.apply_gamma = true;
                let msg = match lang {
                    Lang::Zh => format!("已更新画面亮度曲线 ({gamma:.2})"),
                    Lang::En => format!("Updated brightness curve ({gamma:.2})"),
                };
                tab.push_edit(msg.clone(), next);
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            }
        });
    }

    fn render_matte_trns_section(
        &self,
        doc: &PngDocument,
        decoded: Option<&DecodeOutput>,
        preview_opts: &PreviewOptions,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let has_bkgd = doc.first_chunk(ChunkType::BKGD).is_some();
        let trns_chunk_id = doc.first_chunk(ChunkType::TRNS).map(|c| c.id);
        let bkgd_rgb = decoded.and_then(|d| d.bkgd_rgb);

        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .font(ui_font_medium())
                    .text_size(px(12.0))
                    .text_color(theme.text_secondary)
                    .truncate()
                    .min_w_0()
                    .flex_1()
                    .child(tr(
                        lang,
                        "背景衬底 (bKGD) 与透明 (tRNS)",
                        "Matte (bKGD) & Alpha (tRNS)",
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .flex_shrink_0()
                    .when_some(trns_chunk_id, |el, trns_id| {
                        let hover_bg = theme.accent_soft;
                        let fg = theme.accent;
                        el.child(
                            div()
                                .id("v2-trns-popout-btn")
                                .flex()
                                .items_center()
                                .gap(px(3.0))
                                .h(px(22.0))
                                .px(px(6.0))
                                .rounded(px(6.0))
                                .bg(theme.subcard_bg)
                                .border_1()
                                .border_color(theme.border)
                                .font(mono_font())
                                .text_size(px(10.0))
                                .text_color(fg)
                                .whitespace_nowrap()
                                .cursor_pointer()
                                .hover(move |s| s.bg(hover_bg))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.open_chunk_modal(
                                        trns_id,
                                        ChunkEditorModalTab::Structured,
                                        cx,
                                    );
                                }))
                                .child(icon(IconName::Maximize2, 10.5, fg))
                                .child("tRNS"),
                        )
                    })
                    .when(has_bkgd, |el| {
                        el.child(
                            compact_button(
                                "v2-bkgd-toggle-preview",
                                if preview_opts.apply_bkgd {
                                    tr(lang, "衬底: 开", "Matte: On")
                                } else {
                                    tr(lang, "衬底: 关", "Matte: Off")
                                },
                                ButtonVariant::Secondary,
                                preview_opts.apply_bkgd,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(7.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |store, cx| {
                                    if let Some(tab) = store.active_tab_mut() {
                                        tab.preview_options.apply_bkgd =
                                            !tab.preview_options.apply_bkgd;
                                        tab.mark_dirty_render();
                                        cx.notify();
                                    }
                                });
                            })),
                        )
                    }),
            );

        // 5 tactile matte buttons: 无 / 奶油 / 深炭 (crisp light ring in dark mode) / 柔灰 / 浅粉
        let mut matte_row = div().flex().flex_wrap().gap(px(6.0)).w_full();
        for (ix, (rgb_opt, zh, en)) in MATTE_PRESETS.iter().enumerate() {
            let rgb_opt = *rgb_opt;
            let is_selected = match rgb_opt {
                None => !has_bkgd || !preview_opts.apply_bkgd,
                Some(sw) => {
                    has_bkgd
                        && preview_opts.apply_bkgd
                        && bkgd_rgb.is_some_and(|cur| {
                            (cur[0] as i32 - sw[0] as i32).abs() <= 8
                                && (cur[1] as i32 - sw[1] as i32).abs() <= 8
                                && (cur[2] as i32 - sw[2] as i32).abs() <= 8
                        })
                }
            };

            let dot_el: AnyElement = match rgb_opt {
                None => div()
                    .size(px(13.0))
                    .rounded(px(4.0))
                    .overflow_hidden()
                    .border_1()
                    .border_color(theme.border_strong)
                    .flex()
                    .flex_col()
                    .flex_shrink_0()
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .child(div().flex_1().bg(theme.checker_light))
                            .child(div().flex_1().bg(theme.checker_dark)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_1()
                            .child(div().flex_1().bg(theme.checker_dark))
                            .child(div().flex_1().bg(theme.checker_light)),
                    )
                    .into_any_element(),
                Some(c) => {
                    let hex = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
                    let is_dark_swatch = (c[0] as u32 + c[1] as u32 + c[2] as u32) < 180;
                    let ring_color = if theme.is_dark && is_dark_swatch {
                        hex_hsla(0xFFFFFF).opacity(0.55)
                    } else if theme.is_dark {
                        hex_hsla(0xFFFFFF).opacity(0.24)
                    } else {
                        theme.border_strong
                    };
                    div()
                        .size(px(13.0))
                        .rounded(px(4.0))
                        .bg(rgb(hex))
                        .border_1()
                        .border_color(ring_color)
                        .flex_shrink_0()
                        .into_any_element()
                }
            };

            let btn_bg = if is_selected {
                theme.accent_soft
            } else {
                theme.subcard_bg
            };
            let btn_border = if is_selected {
                theme.accent_border
            } else {
                theme.border
            };
            let btn_fg = if is_selected {
                theme.accent
            } else {
                theme.text_primary
            };
            let hover_bg = if is_selected {
                theme.accent_soft
            } else {
                theme.surface_hover
            };

            let btn = div()
                .id(("v2-matte-btn", ix))
                .flex()
                .items_center()
                .gap(px(5.0))
                .h(px(28.0))
                .px(px(9.0))
                .rounded(px(8.0))
                .bg(btn_bg)
                .border_1()
                .border_color(btn_border)
                .font(if is_selected {
                    ui_font_semibold()
                } else {
                    ui_font_medium()
                })
                .text_xs()
                .text_color(btn_fg)
                .whitespace_nowrap()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                    if let Some(c) = rgb_opt {
                        if *hovered {
                            this.set_hover_preview(HoverPreviewEffect::OverrideBkgd(c), cx);
                        } else {
                            this.clear_hover_if(HoverPreviewEffect::OverrideBkgd(c), cx);
                        }
                    }
                }))
                .on_click(cx.listener(move |this, _, _, cx| match rgb_opt {
                    None => this.remove_bkgd_color(cx),
                    Some(c) => this.apply_bkgd_color(c, cx),
                }))
                .child(dot_el)
                .child(tr(lang, zh, en));

            matte_row = matte_row.child(btn);
        }

        // Transparency quick chips
        let trns_row = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .w_full()
            .child(
                compact_button(
                    "v2-btn-hl-trans",
                    tr(lang, "高亮透明区", "Highlight Alpha"),
                    ButtonVariant::Secondary,
                    preview_opts.highlight_transparent,
                    theme,
                )
                .flex_1()
                .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                    if *hovered {
                        this.set_hover_preview(HoverPreviewEffect::HighlightTransparent, cx);
                    } else {
                        this.clear_hover_if(HoverPreviewEffect::HighlightTransparent, cx);
                    }
                }))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            tab.clear_hover_preview();
                            tab.preview_options.highlight_transparent =
                                !tab.preview_options.highlight_transparent;
                            tab.mark_dirty_render();
                            cx.notify();
                        }
                    });
                })),
            )
            .child(
                compact_button(
                    "v2-btn-disable-trns",
                    tr(lang, "关闭透明预演", "Preview No Alpha"),
                    ButtonVariant::Secondary,
                    !preview_opts.apply_trns,
                    theme,
                )
                .flex_1()
                .on_hover(cx.listener(|this, hovered: &bool, _, cx| {
                    if *hovered {
                        this.set_hover_preview(HoverPreviewEffect::DisableTrns, cx);
                    } else {
                        this.clear_hover_if(HoverPreviewEffect::DisableTrns, cx);
                    }
                }))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            tab.clear_hover_preview();
                            tab.preview_options.apply_trns = !tab.preview_options.apply_trns;
                            tab.mark_dirty_render();
                            cx.notify();
                        }
                    });
                })),
            );

        drawer_section(theme)
            .child(header)
            .child(matte_row)
            .child(trns_row)
    }

    fn apply_bkgd_color(&self, rgb_val: [u8; 3], cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
                let mut next = tab.doc.clone();
                set_bkgd_rgb(&mut next, rgb_val);
                tab.preview_options.apply_bkgd = true;
                let hex = format!("#{:02X}{:02X}{:02X}", rgb_val[0], rgb_val[1], rgb_val[2]);
                let msg = match lang {
                    Lang::Zh => format!("已设置透明衬底色 {hex}"),
                    Lang::En => format!("Set background matte {hex}"),
                };
                tab.push_edit(msg.clone(), next);
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            }
        });
    }

    fn remove_bkgd_color(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
                let mut next = tab.doc.clone();
                let removed = remove_bkgd(&mut next);
                tab.preview_options.apply_bkgd = false;
                if removed {
                    let msg = tr(lang, "已移除默认衬底背景色", "Removed background matte color");
                    tab.push_edit(msg, next);
                    store.prefs.show_toast(ToastLevel::Info, msg);
                } else {
                    tab.mark_dirty_render();
                }
                cx.notify();
            }
        });
    }

    fn render_color_phys_section(
        &self,
        doc: &PngDocument,
        decoded: Option<&DecodeOutput>,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let has_srgb = doc.first_chunk(ChunkType::SRGB).is_some();

        let color_status = if let Some((ref name, raw_len)) = cache.iccp_info {
            let label = format!("ICC: {name} ({})", format_bytes(raw_len));
            pill_badge(label, theme.indigo_soft, theme.indigo)
        } else if has_srgb {
            pill_badge(
                tr(lang, "标准 sRGB", "Standard sRGB"),
                theme.success_soft,
                theme.success,
            )
        } else {
            pill_badge(
                tr(lang, "未声明（默认 sRGB）", "Untagged (sRGB)"),
                theme.slate_badge_bg,
                theme.slate_badge_fg,
            )
        };

        let color_actions = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .w_full()
            .child(
                compact_button(
                    "v2-btn-set-srgb",
                    tr(lang, "设为标准 sRGB", "Set sRGB"),
                    ButtonVariant::Secondary,
                    has_srgb && cache.iccp_info.is_none(),
                    theme,
                )
                .flex_1()
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            remove_iccp(&mut next);
                            set_srgb(&mut next, 0);
                            tab.push_edit(
                                tr(lang, "设为标准 sRGB 色彩", "Set Standard sRGB"),
                                next,
                            );
                            store.prefs.show_toast(
                                ToastLevel::Success,
                                tr(
                                    lang,
                                    "已切换为标准 sRGB 色彩配置",
                                    "Set to standard sRGB color profile",
                                ),
                            );
                            cx.notify();
                        }
                    });
                })),
            )
            .when(cache.iccp_info.is_some(), |el| {
                el.child(
                    compact_button(
                        "v2-btn-strip-iccp",
                        tr(lang, "剥离 ICC", "Strip ICC"),
                        ButtonVariant::Danger,
                        false,
                        theme,
                    )
                    .flex_1()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            let lang = store.prefs.lang;
                            if let Some(tab) = store.active_tab_mut() {
                                let mut next = tab.doc.clone();
                                if remove_iccp(&mut next) {
                                    tab.push_edit(
                                        tr(lang, "移除 ICC 色彩配置", "Remove ICC Profile"),
                                        next,
                                    );
                                    store.prefs.show_toast(
                                        ToastLevel::Success,
                                        tr(
                                            lang,
                                            "已移除内嵌 ICC 配置文件",
                                            "Removed embedded ICC profile",
                                        ),
                                    );
                                    cx.notify();
                                }
                            }
                        });
                    })),
                )
            });

        // Print dimensions (pHYs)
        let ihdr_opt = decoded.map(|d| d.ihdr).or_else(|| {
            doc.first_chunk(ChunkType::IHDR)
                .and_then(|c| IhdrInfo::from_bytes(&c.data).ok())
        });
        let phys_opt = decoded.and_then(|d| d.phys);

        let (current_dpi, phys_readout) = match (ihdr_opt, phys_opt) {
            (Some(ihdr), Some((ppu_x, ppu_y, 1))) if ppu_x > 0 && ppu_y > 0 => {
                let dpi_x = (ppu_x as f32) * 0.0254;
                let w_cm = (ihdr.width as f32 / ppu_x as f32) * 100.0;
                let h_cm = (ihdr.height as f32 / ppu_y as f32) * 100.0;
                (Some(dpi_x), format!("{w_cm:.1} × {h_cm:.1} cm · {dpi_x:.0} DPI"))
            }
            (_, Some((ppu_x, ppu_y, _))) => (
                None,
                match lang {
                    Lang::Zh => format!("像素比 {ppu_x}:{ppu_y}"),
                    Lang::En => format!("Ratio {ppu_x}:{ppu_y}"),
                },
            ),
            _ => (
                None,
                tr(lang, "默认 1:1 屏幕像素", "Screen 1:1 pixels").to_string(),
            ),
        };

        let mut dpi_row = div().flex().items_center().gap(px(6.0)).w_full();
        for (ix, (dpi, label)) in DPI_PRESETS.iter().enumerate() {
            let dpi = *dpi;
            let active = current_dpi.is_some_and(|cur| (cur - dpi).abs() < 3.0);
            dpi_row = dpi_row.child(
                compact_button(
                    ("v2-dpi-preset", ix),
                    *label,
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .flex_1()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            set_phys_dpi(&mut next, dpi, dpi);
                            let msg = match lang {
                                Lang::Zh => format!("已设置打印尺寸为 {dpi:.0} DPI"),
                                Lang::En => format!("Set print resolution to {dpi:.0} DPI"),
                            };
                            tab.push_edit(msg.clone(), next);
                            store.prefs.show_toast(ToastLevel::Success, msg);
                            cx.notify();
                        }
                    });
                })),
            );
        }

        drawer_section_last()
            .child(drawer_section_header(
                tr(lang, "色彩配置 (sRGB / iCCP)", "Color Profile (sRGB / iCCP)"),
                None,
                theme,
            ))
            .child(div().flex().flex_wrap().child(color_status))
            .child(color_actions)
            .child(
                div()
                    .pt(px(8.0))
                    .border_t_1()
                    .border_color(theme.border_subtle)
                    .flex()
                    .flex_col()
                    .gap(px(8.0))
                    .w_full()
                    .child(drawer_section_header(
                        tr(lang, "打印尺寸 (pHYs)", "Print Size (pHYs)"),
                        Some(phys_readout.into()),
                        theme,
                    ))
                    .child(dpi_row),
            )
    }

    // -----------------------------------------------------------------------
    // Panel 3: ToolRailTab::Optimize — Byte Breakdown, Lossless CTA & APNG
    // -----------------------------------------------------------------------

    fn render_panel_optimize(
        &self,
        original_disk_size: usize,
        apng_frame_index: usize,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let sec_opt = self.render_optimize_section(original_disk_size, cache, lang, theme, cx);
        let sec_apng = self.render_apng_section(apng_frame_index, cache, lang, theme, cx);

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec_opt)
            .child(sec_apng)
    }

    fn render_optimize_section(
        &self,
        original_disk_size: usize,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let tab_id = cache.tab_id;
        let render_revision = cache.render_revision;
        let bd = &cache.size_breakdown;
        let preview = &cache.opt_preview;
        let total = bd.total_bytes.max(1);

        let overhead_and_other =
            bd.signature_bytes + bd.chunk_overhead_bytes + bd.ancillary_other_bytes;

        let segments: Vec<(&str, &str, usize, Hsla)> = vec![
            ("像素主体", "Pixels", bd.pixel_data_bytes, theme.accent),
            ("调色板", "Palette", bd.palette_bytes, theme.teal),
            ("色彩配置", "Color", bd.color_profile_bytes, theme.warning),
            ("文字隐私", "Metadata", bd.metadata_bytes, theme.success),
            ("动图帧", "APNG", bd.animation_bytes, theme.indigo),
            ("尾部数据", "Trailing", bd.trailing_bytes, theme.danger),
            ("结构开销", "Overhead", overhead_and_other, theme.text_muted),
        ];

        let non_zero: Vec<(&str, &str, usize, Hsla)> = segments
            .into_iter()
            .filter(|&(_, _, bytes, _)| bytes > 0)
            .collect();

        // Single horizontal segmented Byte-Breakdown bar
        let raw_weights: Vec<(f32, Hsla)> = non_zero
            .iter()
            .map(|&(_, _, bytes, color)| (((bytes as f32) / (total as f32)).max(0.025), color))
            .collect();
        let weight_sum: f32 = raw_weights.iter().map(|(w, _)| *w).sum::<f32>().max(0.001);

        let mut bar = div()
            .flex()
            .w_full()
            .h(px(10.0))
            .rounded(px(RADIUS_PILL))
            .overflow_hidden()
            .bg(theme.track_bg)
            .gap(px(1.5));

        for (w, color) in raw_weights {
            bar = bar.child(div().h_full().bg(color).w(relative(w / weight_sum)));
        }

        // Calm 2-column legend
        let mut legend = div().flex().flex_col().gap(px(6.0)).w_full().min_w_0();
        for pair in non_zero.chunks(2) {
            let mut row = div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(10.0))
                .w_full()
                .min_w_0();

            for &(zh, en, bytes, color) in pair {
                let pct = (bytes as f64 / total as f64) * 100.0;
                row = row.child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(4.0))
                        .flex_1()
                        .min_w_0()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(5.0))
                                .min_w_0()
                                .child(status_dot(color))
                                .child(
                                    div()
                                        .text_size(px(11.5))
                                        .text_color(theme.text_secondary)
                                        .truncate()
                                        .child(tr(lang, zh, en)),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(format!("{} {pct:.0}%", format_bytes(bytes))),
                        ),
                );
            }
            if pair.len() == 1 {
                row = row.child(div().flex_1().min_w_0());
            }
            legend = legend.child(row);
        }

        let savings_pill = if preview.estimated_min_saved_bytes > 0 {
            let text = match lang {
                Lang::Zh => format!("预计省 {}", format_bytes(preview.estimated_min_saved_bytes)),
                Lang::En => format!("Est. -{}", format_bytes(preview.estimated_min_saved_bytes)),
            };
            pill_badge(text, theme.success_soft, theme.success)
        } else if preview.idat_chunk_count > 1 {
            pill_badge(
                tr(lang, "可合并重压", "Merge Ready"),
                theme.info_soft,
                theme.info,
            )
        } else {
            pill_badge(
                tr(lang, "可深度重压", "Deep Recomp"),
                theme.accent_soft,
                theme.accent,
            )
        };

        let delta_pill = (bd.total_bytes != original_disk_size).then(|| {
            let smaller = bd.total_bytes < original_disk_size;
            pill_badge(
                format_bytes_delta(original_disk_size, bd.total_bytes),
                if smaller {
                    theme.success_soft
                } else {
                    theme.warning_soft
                },
                if smaller {
                    theme.success
                } else {
                    theme.warning
                },
            )
        });

        let stat_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_baseline()
                    .gap(px(6.0))
                    .min_w_0()
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_lg()
                            .text_color(theme.text_primary)
                            .child(format_bytes(bd.total_bytes)),
                    )
                    .when_some(delta_pill, |el, p| el.child(p)),
            )
            .child(savings_pill);

        // 3 crisp SVG-checked toggle rows
        let toggles = div()
            .flex()
            .flex_col()
            .w_full()
            .pt(px(4.0))
            .child(
                svg_check_toggle_row(
                    "v2-opt-meta",
                    tr(lang, "清理隐藏文字/隐私", "Strip Notes & Privacy"),
                    self.opt_strip_metadata,
                    true,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.opt_strip_metadata = !this.opt_strip_metadata;
                    cx.notify();
                })),
            )
            .child(
                svg_check_toggle_row(
                    "v2-opt-trail",
                    tr(lang, "移除尾部附加数据", "Strip Trailing Data"),
                    self.opt_strip_trailing,
                    true,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.opt_strip_trailing = !this.opt_strip_trailing;
                    cx.notify();
                })),
            )
            .child(
                svg_check_toggle_row(
                    "v2-opt-recomp",
                    tr(lang, "像素流深度重压", "Deep Recompress Pixels"),
                    self.opt_recompress_idat,
                    false,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.opt_recompress_idat = !this.opt_recompress_idat;
                    cx.notify();
                })),
            );

        let last_opt_banner = self.last_opt_result.as_ref().and_then(
            |(saved_tab, saved_rev, saved_bytes, filter)| {
                if *saved_tab == tab_id && *saved_rev == render_revision && *saved_bytes > 0 {
                    let msg = match lang {
                        Lang::Zh => format!(
                            "已无损瘦身 {} · 滤镜 {}",
                            format_bytes(*saved_bytes as usize),
                            filter
                        ),
                        Lang::En => format!(
                            "Saved {} losslessly · Filter {}",
                            format_bytes(*saved_bytes as usize),
                            filter
                        ),
                    };
                    Some(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .w_full()
                            .px(px(9.0))
                            .py(px(6.0))
                            .rounded(px(8.0))
                            .bg(theme.success_soft)
                            .font(ui_font_medium())
                            .text_xs()
                            .text_color(theme.success)
                            .child(icon(IconName::Check, 13.0, theme.success))
                            .child(div().min_w_0().flex_1().truncate().child(msg)),
                    )
                } else {
                    None
                }
            },
        );

        let scanline_link = {
            let fg = theme.accent;
            let hover_bg = theme.accent_soft;
            div()
                .id("v2-opt-open-scanline-modal")
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .w_full()
                .px(px(10.0))
                .py(px(7.0))
                .rounded(px(8.0))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border)
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg).border_color(fg.opacity(0.45)))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        store.open_scanline_modal();
                        cx.notify();
                    });
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .min_w_0()
                        .child(icon(IconName::Activity, 13.0, fg))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_xs()
                                .text_color(fg)
                                .truncate()
                                .child(tr(
                                    lang,
                                    "打开扫描线工作台 →",
                                    "Open Scanline Workbench →",
                                )),
                        ),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.0))
                        .text_color(theme.text_muted)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(tr(lang, "行滤波 / IDAT", "Filters / IDAT")),
                )
        };

        let cta = rounded_button_with_icon(
            "v2-btn-optimize",
            IconName::Sparkles,
            tr(lang, "一键无损瘦身", "One-Click Lossless Optimize"),
            ButtonVariant::Primary,
            false,
            theme,
        )
        .w_full()
        .h(px(36.0))
        .font(ui_font_semibold())
        .on_click(cx.listener(|this, _, _, cx| {
            this.run_one_click_optimize(cx);
        }));

        drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "无损压缩优化", "Lossless Compression"),
                Some(tr(lang, "像素 100% 无损", "100% Lossless").into()),
                theme,
            ))
            .child(stat_row)
            .child(bar)
            .child(legend)
            .child(scanline_link)
            .child(toggles)
            .when_some(last_opt_banner, |el, b| el.child(b))
            .child(cta)
    }

    fn run_one_click_optimize(&mut self, cx: &mut Context<Self>) {
        let opts = OptimizeOptions {
            strip_metadata: self.opt_strip_metadata,
            strip_trailing: self.opt_strip_trailing,
            strip_color_profiles: false,
            merge_idat: true,
            recompress_idat: self.opt_recompress_idat,
            try_all_filters: self.opt_recompress_idat,
            compression_level: 8,
        };

        let mut recorded_result = None;

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            tab.clear_hover_preview();

            match optimize_png(&tab.doc, &opts) {
                Ok(res) => {
                    if res.saved_bytes > 0 || res.removed_chunks > 0 {
                        let edit_label =
                            tr(lang, "一键无损瘦身", "Lossless Optimize").to_string();
                        tab.push_edit(edit_label, res.optimized_doc);
                        let saved_abs = res.saved_bytes.max(0) as usize;
                        let pct = if res.original_bytes > 0 {
                            (saved_abs as f64 / res.original_bytes as f64) * 100.0
                        } else {
                            0.0
                        };
                        let msg = match lang {
                            Lang::Zh => format!(
                                "无损瘦身完成，节省 {} (-{pct:.1}%) · 滤镜 {}",
                                format_bytes(saved_abs),
                                res.chosen_filter
                            ),
                            Lang::En => format!(
                                "Optimized losslessly, saved {} (-{pct:.1}%) · Filter {}",
                                format_bytes(saved_abs),
                                res.chosen_filter
                            ),
                        };
                        recorded_result = Some((
                            tab.id,
                            tab.render_revision,
                            res.saved_bytes,
                            res.chosen_filter,
                        ));
                        store.prefs.show_toast(ToastLevel::Success, msg);
                    } else {
                        store.prefs.show_toast(
                            ToastLevel::Info,
                            tr(
                                lang,
                                "当前图片已经非常紧凑，画质无损下暂无可继续压缩空间",
                                "Already tightly packed with no further lossless savings",
                            ),
                        );
                    }
                    cx.notify();
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => format!("无损优化未能完成：{err}"),
                        Lang::En => format!("Optimization failed: {err}"),
                    };
                    store.prefs.show_toast(ToastLevel::Error, msg);
                    cx.notify();
                }
            }
        });

        if recorded_result.is_some() {
            self.last_opt_result = recorded_result;
        }
    }

    fn render_apng_section(
        &self,
        selected_frame: usize,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let Some(anim) = cache.apng_info.as_ref().filter(|a| !a.frames.is_empty()) else {
            return drawer_section_last()
                .child(drawer_section_header(
                    tr(lang, "APNG 动图工作室", "APNG Animation Studio"),
                    Some(tr(lang, "静态", "Static").into()),
                    theme,
                ))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child(tr(lang, "当前为静态 PNG", "Current image is a static PNG")),
                );
        };

        let loop_presets: [(u32, &str, &str); 3] = [
            (0, "无限", "Loop ∞"),
            (1, "1 次", "1×"),
            (3, "3 次", "3×"),
        ];

        let mut loop_row = div().flex().items_center().gap(px(6.0)).w_full();
        for (ix, (plays, zh, en)) in loop_presets.iter().enumerate() {
            let plays = *plays;
            let active = anim.num_plays == plays;
            loop_row = loop_row.child(
                compact_button(
                    ("v2-apng-loop", ix),
                    tr(lang, zh, en),
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .flex_1()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if update_loop_count(&mut next, plays).is_ok() {
                                let msg = if plays == 0 {
                                    tr(lang, "已设为无限循环播放", "Set APNG to loop forever")
                                        .to_string()
                                } else {
                                    match lang {
                                        Lang::Zh => format!("已设循环播放 {plays} 次"),
                                        Lang::En => format!("Set APNG loop count to {plays}×"),
                                    }
                                };
                                tab.push_edit(msg.clone(), next);
                                store.prefs.show_toast(ToastLevel::Success, msg);
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        let apng_forensics = cache.apng_forensics.as_ref();
        let has_stego_traits = apng_forensics.is_some_and(ApngForensicsReport::has_any_finding);
        let stego_strip = has_stego_traits.then(|| {
            let strip_hover_bg = theme.warning.opacity(if theme.is_dark { 0.24 } else { 0.14 });
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .w_full()
                .min_w_0()
                .px(px(8.0))
                .py(px(5.0))
                .rounded(px(7.0))
                .bg(theme.warning_soft)
                .border_1()
                .border_color(theme.warning.opacity(0.38))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .min_w_0()
                        .flex_1()
                        .child(icon(IconName::AlertTriangle, 12.0, theme.warning))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(theme.warning)
                                .truncate()
                                .child(tr(
                                    lang,
                                    "检测到 APNG 隐写特征",
                                    "APNG stego traits detected",
                                )),
                        ),
                )
                .child(
                    div()
                        .id("v2-apng-goto-forensics")
                        .px(px(6.0))
                        .py(px(2.0))
                        .rounded(px(5.0))
                        .font(ui_font_medium())
                        .text_size(px(10.5))
                        .text_color(theme.warning)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |s| s.bg(strip_hover_bg))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                store.open_rail_tab(ToolRailTab::Forensics);
                                cx.notify();
                            });
                        }))
                        .child(tr(lang, "前往深层取证 →", "Forensics →")),
                )
        });

        let clamped_selected = selected_frame.min(anim.frames.len().saturating_sub(1));
        let theme_copy = *theme;
        let accent = theme.accent;
        let hover_bg = theme.surface_hover;

        let mut frame_list = div().flex().flex_col().gap(px(3.0)).w_full();
        for frame in &anim.frames {
            let f_idx = frame.frame_index;
            let delay_ms = match self.apng_delay_scrub {
                Some((s_idx, ms)) if s_idx == f_idx => ms,
                _ => frame.delay_ms(),
            };
            let is_selected = f_idx == clamped_selected;
            let is_outlier_flash = apng_forensics
                .is_some_and(|rep| rep.outlier_flash_frames.iter().any(|o| o.frame_index == f_idx));
            let dims = format!("{}×{}", frame.width, frame.height);

            let row = div()
                .id(("v2-apng-frame-row", f_idx))
                .flex()
                .items_center()
                .justify_between()
                .gap(px(5.0))
                .w_full()
                .px(px(7.0))
                .py(px(5.0))
                .rounded(px(8.0))
                .bg(if is_selected {
                    theme.accent_soft
                } else {
                    theme.card_bg.opacity(0.0)
                })
                .border_1()
                .border_color(if is_selected {
                    theme.accent_border
                } else {
                    theme.border.opacity(0.0)
                })
                .cursor_grab()
                .hover(move |s| if is_selected { s } else { s.bg(hover_bg) })
                .drag_over::<DraggedApngFrame>(move |s, _, _, _| {
                    s.border_2().border_color(accent)
                })
                .on_drag(
                    DraggedApngFrame { frame_index: f_idx },
                    move |payload, _, _, cx| {
                        cx.new(|_| ApngFrameDragGhost {
                            frame_index: payload.frame_index,
                            delay_ms,
                            lang,
                            theme: theme_copy,
                        })
                    },
                )
                .on_drop(cx.listener(
                    move |this, dragged: &DraggedApngFrame, _window, cx| {
                        this.handle_apng_frame_drop(dragged.frame_index, f_idx, cx);
                    },
                ))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.apng_delay_scrub = None;
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            tab.apng_frame_index = f_idx;
                            cx.notify();
                        }
                    });
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .min_w_0()
                        .child(icon(IconName::GripVertical, 12.0, theme.text_muted))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_xs()
                                .text_color(if is_selected {
                                    theme.accent
                                } else {
                                    theme.text_primary
                                })
                                .child(format!("#{}", f_idx + 1)),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_muted)
                                .truncate()
                                .child(dims),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(3.0))
                        .flex_shrink_0()
                        .child(
                            compact_button(
                                ("v2-apng-minus", f_idx),
                                "-20",
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(5.0))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                cx.stop_propagation();
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                let next_ms = delay_ms.saturating_sub(20).max(10);
                                this.commit_apng_frame_delay(f_idx, next_ms, cx);
                            })),
                        )
                        .child(if is_outlier_flash {
                            div()
                                .min_w(px(44.0))
                                .px(px(5.0))
                                .py(px(1.5))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.warning_soft)
                                .border_1()
                                .border_color(theme.warning.opacity(0.45))
                                .text_center()
                                .font(mono_font())
                                .font_weight(FontWeight::SEMIBOLD)
                                .text_size(px(10.5))
                                .text_color(theme.warning)
                                .child(format!("{delay_ms}ms"))
                        } else {
                            div()
                                .min_w(px(44.0))
                                .text_center()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(theme.text_primary)
                                .child(format!("{delay_ms}ms"))
                        })
                        .child(
                            compact_button(
                                ("v2-apng-plus", f_idx),
                                "+20",
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(22.0))
                            .px(px(5.0))
                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                cx.stop_propagation();
                            })
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.stop_propagation();
                                let next_ms = (delay_ms + 20).min(5000);
                                this.commit_apng_frame_delay(f_idx, next_ms, cx);
                            })),
                        ),
                );

            frame_list = frame_list.child(row);
        }

        let active_delay_ms = match self.apng_delay_scrub {
            Some((s_idx, ms)) if s_idx == clamped_selected => ms,
            _ => anim
                .frames
                .get(clamped_selected)
                .map(|f| f.delay_ms())
                .unwrap_or(100),
        };
        let v_delay_ch = cx.entity().downgrade();
        let v_delay_co = cx.entity().downgrade();

        let delay_controls = div()
            .flex()
            .flex_col()
            .gap(px(6.0))
            .pt(px(8.0))
            .border_t_1()
            .border_color(theme.border_subtle)
            .w_full()
            .child(render_inline_slider(
                "v2-apng-delay-slider",
                &self.apng_delay_slider,
                match lang {
                    Lang::Zh => format!("第 {} 帧停留时长", clamped_selected + 1),
                    Lang::En => format!("Frame #{} Delay", clamped_selected + 1),
                },
                format!("{active_delay_ms} ms"),
                10.0,
                1000.0,
                Some(10.0),
                (active_delay_ms as f32).clamp(10.0, 1000.0),
                Some(theme.indigo),
                theme,
                move |val, _, cx| {
                    let _ = v_delay_ch.update(cx, |this, cx| {
                        this.apng_delay_scrub = Some((clamped_selected, val.round() as u32));
                        cx.notify();
                    });
                },
                move |val, _, cx| {
                    let _ = v_delay_co.update(cx, |this, cx| {
                        this.apng_delay_scrub = None;
                        this.commit_apng_frame_delay(clamped_selected, val.round() as u32, cx);
                    });
                },
            ))
            .child(
                div().flex().justify_end().w_full().child(
                    compact_button(
                        "v2-apng-sync-all",
                        tr(lang, "应用至全部帧", "Apply to All Frames"),
                        ButtonVariant::Ghost,
                        false,
                        theme,
                    )
                    .h(px(24.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.commit_all_apng_delays(active_delay_ms, cx);
                    })),
                ),
            );

        drawer_section_last()
            .child(drawer_section_header(
                tr(lang, "APNG 动图工作室", "APNG Animation Studio"),
                Some(
                    match lang {
                        Lang::Zh => format!("{} 帧", anim.frames.len()),
                        Lang::En => format!("{} frames", anim.frames.len()),
                    }
                    .into(),
                ),
                theme,
            ))
            .when_some(stego_strip, |el, strip| el.child(strip))
            .child(loop_row)
            .child(frame_list)
            .child(delay_controls)
    }

    fn commit_apng_frame_delay(&self, frame_idx: usize, delay_ms: u32, cx: &mut Context<Self>) {
        let clamped_ms = delay_ms.clamp(10, 60_000) as u16;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                let mut next = tab.doc.clone();
                if update_frame_delay(&mut next, frame_idx, clamped_ms, 1000).is_ok() {
                    let msg = match lang {
                        Lang::Zh => format!("第 {} 帧时长设为 {clamped_ms} ms", frame_idx + 1),
                        Lang::En => format!("Frame #{} delay set to {clamped_ms} ms", frame_idx + 1),
                    };
                    tab.apng_frame_index = frame_idx;
                    tab.push_edit(msg, next);
                    cx.notify();
                }
            }
        });
    }

    fn commit_all_apng_delays(&self, delay_ms: u32, cx: &mut Context<Self>) {
        let clamped_ms = delay_ms.clamp(10, 60_000) as u16;
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                let Some(anim) = parse_apng_info(&tab.doc) else {
                    return;
                };
                let mut next = tab.doc.clone();
                for frame in &anim.frames {
                    let _ = update_frame_delay(&mut next, frame.frame_index, clamped_ms, 1000);
                }
                let msg = match lang {
                    Lang::Zh => {
                        format!("已将全部 {} 帧时长统一为 {clamped_ms} ms", anim.frames.len())
                    }
                    Lang::En => {
                        format!("Set all {} frames to {clamped_ms} ms", anim.frames.len())
                    }
                };
                tab.push_edit(msg.clone(), next);
                store.prefs.show_toast(ToastLevel::Success, msg);
                cx.notify();
            }
        });
    }

    fn handle_apng_frame_drop(&self, from_idx: usize, to_idx: usize, cx: &mut Context<Self>) {
        if from_idx == to_idx {
            return;
        }
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if let Some(tab) = store.active_tab_mut() {
                let mut next = tab.doc.clone();
                match reorder_apng_frames(&mut next, from_idx, to_idx) {
                    Ok(()) => {
                        let msg = match lang {
                            Lang::Zh => {
                                format!("已将第 {} 帧移至第 {} 位", from_idx + 1, to_idx + 1)
                            }
                            Lang::En => {
                                format!("Moved frame #{} to #{}", from_idx + 1, to_idx + 1)
                            }
                        };
                        tab.apng_frame_index = to_idx;
                        tab.push_edit(msg.clone(), next);
                        store.prefs.show_toast(ToastLevel::Success, msg);
                        cx.notify();
                    }
                    Err(err) => {
                        let msg = match lang {
                            Lang::Zh => format!("调整帧顺序失败：{err}"),
                            Lang::En => format!("Frame reorder failed: {err}"),
                        };
                        store.prefs.show_toast(ToastLevel::Warning, msg);
                        cx.notify();
                    }
                }
            }
        });
    }

    // -----------------------------------------------------------------------
    // Panel 4: ToolRailTab::Privacy — Privacy Audit, AI Prompt Workshop & List
    // -----------------------------------------------------------------------

    fn render_panel_privacy(
        &self,
        cache: &DrawerCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let report = &cache.privacy_report;
        let ai_opt = cache.ai_info.as_ref();
        let has_items = !report.items.is_empty();
        let has_ai_items = report.items.iter().any(|i| i.is_ai_metadata);

        // Section 1: Privacy Health Audit
        let (risk_bg, risk_fg, risk_label) = match report.risk_level {
            PrivacyRisk::Clean => (
                theme.success_soft,
                theme.success,
                tr(lang, "隐私干净", "Clean"),
            ),
            PrivacyRisk::Low => (theme.info_soft, theme.info, tr(lang, "轻度元数据", "Low")),
            PrivacyRisk::Medium => (
                theme.warning_soft,
                theme.warning,
                tr(lang, "含敏感元数据", "Medium Risk"),
            ),
            PrivacyRisk::High => (
                theme.danger_soft,
                theme.danger,
                tr(lang, "含高敏隐藏信息", "High Risk"),
            ),
        };

        let status_strip = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .px(px(11.0))
            .py(px(9.0))
            .rounded(px(9.0))
            .bg(risk_bg)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(7.0))
                    .min_w_0()
                    .child(icon(
                        if has_items {
                            IconName::Shield
                        } else {
                            IconName::Check
                        },
                        14.0,
                        risk_fg,
                    ))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(risk_fg)
                            .truncate()
                            .child(risk_label),
                    ),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(risk_fg)
                    .whitespace_nowrap()
                    .child(if report.items.is_empty() {
                        tr(lang, "0 项残留", "0 items").to_string()
                    } else {
                        match lang {
                            Lang::Zh => format!(
                                "{} 项 · {}",
                                report.items.len(),
                                format_bytes(report.removable_bytes)
                            ),
                            Lang::En => format!(
                                "{} items · {}",
                                report.items.len(),
                                format_bytes(report.removable_bytes)
                            ),
                        }
                    }),
            );

        let sec1 = drawer_section(theme)
            .child(drawer_section_header(
                tr(lang, "隐私健康体检", "Privacy Health"),
                None,
                theme,
            ))
            .child(status_strip)
            .when(has_items, |el| {
                el.child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(6.0))
                        .w_full()
                        .child(
                            rounded_button_with_icon(
                                "v2-btn-clean-all-privacy",
                                IconName::Shield,
                                tr(lang, "一键清理全部隐私", "Clean All Privacy"),
                                ButtonVariant::Danger,
                                false,
                                theme,
                            )
                            .w_full()
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.run_privacy_clean(false, cx);
                            })),
                        )
                        .when(has_ai_items, |el| {
                            el.child(
                                rounded_button(
                                    "v2-btn-clean-keep-ai",
                                    tr(lang, "保留 AI 提示词清理", "Clean (Keep AI Prompts)"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .w_full()
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.run_privacy_clean(true, cx);
                                })),
                            )
                        }),
                )
            })
            .when(!has_items, |el| {
                el.child(
                    div()
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "未检测到 EXIF 设备信息、tIME 时间戳或隐藏文本元数据。",
                            "No EXIF device info, timestamps, or hidden text metadata detected.",
                        )),
                )
            });

        // Section 2: AI Prompt Workshop
        let sec2_base = if has_items {
            drawer_section(theme)
        } else {
            drawer_section_last()
        };
        let ai_detect_strip = self.render_ai_detect_jump_strip(lang, theme, cx);
        let sec2 = if let Some(ai) = ai_opt {
            self.render_ai_workshop_section(sec2_base, ai, ai_detect_strip, lang, theme, cx)
        } else {
            sec2_base
                .child(drawer_section_header(
                    tr(lang, "AI 生图信息工坊", "AI Prompt Workshop"),
                    Some(tr(lang, "未检出", "None").into()),
                    theme,
                ))
                .child(ai_detect_strip)
                .child(
                    div()
                        .text_xs()
                        .line_height(px(17.0))
                        .text_color(theme.text_secondary)
                        .child(tr(
                            lang,
                            "当前图像不含 Stable Diffusion、ComfyUI 或 NovelAI 提示词信息。",
                            "No Stable Diffusion, ComfyUI, or NovelAI generation info found.",
                        )),
                )
        };

        // Section 3: Flat Hairline Hidden Metadata Items list
        let sec3 = has_items.then(|| {
            let mut list = div().flex().flex_col().w_full().min_w_0();
            let count = report.items.len();
            let hover_bg = theme.surface_hover;

            for (ix, item) in report.items.iter().enumerate() {
                let dot_col = match item.risk {
                    PrivacyRisk::Clean => theme.success,
                    PrivacyRisk::Low => theme.info,
                    PrivacyRisk::Medium => theme.warning,
                    PrivacyRisk::High => theme.danger,
                };
                let summary_txt = match lang {
                    Lang::Zh => item.summary_zh.clone(),
                    Lang::En => item.summary_en.clone(),
                };
                let chunk_id_opt = item.chunk_id;
                let is_text_chunk = matches!(
                    item.chunk_type,
                    Some(ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT)
                );
                let edit_hover_bg = theme.accent_soft;
                let edit_fg = theme.accent;

                let row = div()
                    .id(("v2-privacy-item", ix))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .py(px(7.0))
                    .px(px(4.0))
                    .rounded(px(6.0))
                    .when(ix + 1 < count, |el| {
                        el.border_b_1().border_color(theme.border_subtle)
                    })
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(cid) = chunk_id_opt {
                                store.open_chunk_editor_modal(
                                    cid,
                                    ChunkEditorModalTab::Structured,
                                );
                            } else {
                                store.prefs.expert_inspector_tab = ExpertInspectorTab::Forensics;
                                store.open_rail_tab(ToolRailTab::Forensics);
                            }
                            cx.notify();
                        });
                    }))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(6.0))
                            .min_w_0()
                            .flex_1()
                            .child(status_dot(dot_col))
                            .when_some(item.chunk_type, |el, ct| {
                                el.child(
                                    div()
                                        .font(mono_font())
                                        .text_size(px(10.5))
                                        .text_color(theme.text_muted)
                                        .flex_shrink_0()
                                        .child(ct.display_string()),
                                )
                            })
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.text_primary)
                                    .truncate()
                                    .min_w_0()
                                    .flex_1()
                                    .child(summary_txt),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.0))
                            .flex_shrink_0()
                            .when(item.is_ai_metadata, |el| {
                                el.child(
                                    pill_badge("AI", theme.indigo_soft, theme.indigo)
                                        .px(px(5.0))
                                        .py(px(1.0)),
                                )
                            })
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(10.5))
                                    .text_color(theme.text_muted)
                                    .child(format_bytes(item.byte_size)),
                            )
                            .when_some(
                                is_text_chunk.then_some(chunk_id_opt).flatten(),
                                |el, cid| {
                                    el.child(
                                        div()
                                            .id(("v2-privacy-edit-text", ix))
                                            .flex()
                                            .items_center()
                                            .gap(px(3.0))
                                            .h(px(21.0))
                                            .px(px(6.0))
                                            .rounded(px(5.0))
                                            .bg(theme.accent_soft.opacity(0.65))
                                            .font(ui_font_medium())
                                            .text_size(px(10.5))
                                            .text_color(edit_fg)
                                            .whitespace_nowrap()
                                            .cursor_pointer()
                                            .hover(move |s| s.bg(edit_hover_bg))
                                            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                                                cx.stop_propagation();
                                            })
                                            .on_click(cx.listener(move |this, _, _, cx| {
                                                cx.stop_propagation();
                                                this.open_chunk_modal(
                                                    cid,
                                                    ChunkEditorModalTab::Structured,
                                                    cx,
                                                );
                                            }))
                                            .child(icon(IconName::Edit3, 10.5, edit_fg))
                                            .child(tr(lang, "编辑", "Edit")),
                                    )
                                },
                            ),
                    );

                list = list.child(row);
            }

            drawer_section_last()
                .child(drawer_section_header(
                    tr(lang, "隐藏元数据明细", "Hidden Metadata Items"),
                    Some(
                        match lang {
                            Lang::Zh => format!("{count} 项"),
                            Lang::En => format!("{count} items"),
                        }
                        .into(),
                    ),
                    theme,
                ))
                .child(list)
        });

        div()
            .flex()
            .flex_col()
            .w_full()
            .min_w_0()
            .child(sec1)
            .child(sec2)
            .when_some(sec3, |el, s| el.child(s))
    }

    fn render_ai_detect_jump_strip(
        &self,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let hover_bg = theme.indigo.opacity(if theme.is_dark { 0.26 } else { 0.14 });
        div()
            .id("v2-privacy-open-ai-detect")
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .px(px(10.0))
            .py(px(7.0))
            .rounded(px(8.0))
            .bg(theme.indigo_soft)
            .border_1()
            .border_color(theme.indigo.opacity(if theme.is_dark { 0.34 } else { 0.22 }))
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg))
            .on_click(cx.listener(|this, _, _, cx| {
                this.store.update(cx, |store, cx| {
                    store.open_rail_tab(ToolRailTab::AiDetect);
                    cx.notify();
                });
            }))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .min_w_0()
                    .flex_1()
                    .child(icon(IconName::Cpu, 13.0, theme.indigo))
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.5))
                            .text_color(theme.indigo)
                            .min_w_0()
                            .truncate()
                            .child(tr(
                                lang,
                                "前往「AI 识别」查看多维鉴别报告 →",
                                "Open AI Detect Report →",
                            )),
                    ),
            )
    }

    fn render_ai_workshop_section(
        &self,
        base: Div,
        ai: &AiGenerationInfo,
        ai_detect_strip: Stateful<Div>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut source_pills = div().flex().flex_wrap().items_center().gap(px(4.0));
        for &src in &ai.sources_detected {
            let short = match src {
                AiSource::StableDiffusionA1111 => "SD",
                AiSource::ComfyUi => "ComfyUI",
                AiSource::NovelAi => "NovelAI",
                AiSource::GenericAi => "AI Info",
                AiSource::Unknown => "AI",
            };
            source_pills = source_pills.child(
                pill_badge(short, theme.indigo_soft, theme.indigo)
                    .px(px(7.0))
                    .py(px(1.5)),
            );
        }

        let param_entries: [(&str, Option<&String>); 6] = [
            (tr(lang, "模型", "Model"), ai.model.as_ref()),
            (tr(lang, "采样器", "Sampler"), ai.sampler.as_ref()),
            (tr(lang, "步数", "Steps"), ai.steps.as_ref()),
            ("CFG", ai.cfg_scale.as_ref()),
            (tr(lang, "种子", "Seed"), ai.seed.as_ref()),
            (tr(lang, "尺寸", "Size"), ai.size.as_ref()),
        ];

        let mut params_wrap = div().flex().flex_wrap().gap(px(5.0)).w_full();
        let mut any_param = false;
        for (k, v_opt) in param_entries {
            if let Some(v) = v_opt {
                any_param = true;
                params_wrap = params_wrap.child(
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
                                .child(k),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_primary)
                                .max_w(px(160.0))
                                .truncate()
                                .child(v.clone()),
                        ),
                );
            }
        }

        let ai_source = ai.source;
        let has_raw_sd = ai.raw_parameters.is_some();
        let comfy_json = ai
            .comfy_workflow_json
            .clone()
            .or_else(|| ai.comfy_prompt_json.clone());

        let comfy_block = comfy_json.map(|full_json| {
            let preview_snippet = truncate_text(&full_json, 1200);
            let copy_json = full_json.clone();
            div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .w_full()
                .pt(px(4.0))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap(px(6.0))
                        .child(
                            compact_button(
                                "v2-ai-toggle-comfy",
                                if self.show_comfy_json {
                                    tr(lang, "收起 ComfyUI JSON", "Hide ComfyUI JSON")
                                } else {
                                    tr(lang, "查看 ComfyUI JSON", "View ComfyUI JSON")
                                },
                                ButtonVariant::Ghost,
                                self.show_comfy_json,
                                theme,
                            )
                            .h(px(25.0))
                            .px(px(7.0))
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.show_comfy_json = !this.show_comfy_json;
                                cx.notify();
                            })),
                        )
                        .child(
                            compact_button(
                                "v2-ai-copy-comfy",
                                tr(lang, "复制 JSON", "Copy JSON"),
                                ButtonVariant::Secondary,
                                false,
                                theme,
                            )
                            .h(px(25.0))
                            .px(px(8.0))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                cx.write_to_clipboard(ClipboardItem::new_string(
                                    copy_json.clone(),
                                ));
                                this.store.update(cx, |store, cx| {
                                    let lang = store.prefs.lang;
                                    store.prefs.show_toast(
                                        ToastLevel::Success,
                                        tr(
                                            lang,
                                            "已复制完整 ComfyUI 工作流 JSON",
                                            "Copied full ComfyUI workflow JSON",
                                        ),
                                    );
                                    cx.notify();
                                });
                            })),
                        ),
                )
                .when(self.show_comfy_json, |el| {
                    el.child(
                        div()
                            .id("v2-comfy-json-box")
                            .w_full()
                            .max_h(px(160.0))
                            .overflow_y_scroll()
                            .p(px(8.0))
                            .rounded(px(8.0))
                            .bg(theme.input_bg)
                            .border_1()
                            .border_color(theme.border)
                            .font(mono_font())
                            .text_size(px(10.5))
                            .line_height(px(15.0))
                            .text_color(theme.text_secondary)
                            .child(preview_snippet),
                    )
                })
        });

        base.child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(6.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(12.0))
                        .text_color(theme.text_secondary)
                        .child(tr(lang, "AI 生图信息工坊", "AI Prompt Workshop")),
                )
                .child(source_pills),
        )
        .child(ai_detect_strip)
        .when(any_param, |el| el.child(params_wrap))
        .child(self.ai_positive_input.clone())
        .child(self.ai_negative_input.clone())
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(8.0))
                .w_full()
                .child(
                    compact_button(
                        "v2-ai-save-prompts",
                        tr(lang, "保存提示词", "Save Prompts"),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .flex_1()
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.save_ai_prompts(ai_source, has_raw_sd, cx);
                    })),
                )
                .child(
                    compact_button(
                        "v2-ai-copy-prompts",
                        tr(lang, "复制提示词", "Copy Prompts"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .flex_1()
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.copy_ai_prompts(cx);
                    })),
                ),
        )
        .when_some(comfy_block, |el, block| el.child(block))
    }

    fn run_privacy_clean(&self, keep_ai_info: bool, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            tab.clear_hover_preview();
            let (cleaned, saved_bytes) = strip_privacy_metadata(&tab.doc, keep_ai_info, true);
            if cleaned == tab.doc {
                store.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "没有可清理的额外隐私项目",
                        "No additional privacy items to strip",
                    ),
                );
                cx.notify();
                return;
            }
            let edit_label = if keep_ai_info {
                tr(lang, "保留 AI 提示词清理隐私", "Clean Privacy (Keep AI)")
            } else {
                tr(lang, "一键清理全部隐私", "Clean All Privacy Metadata")
            };
            tab.push_edit(edit_label, cleaned);
            let msg = match lang {
                Lang::Zh => format!("隐私清理完成，共移除 {}", format_bytes(saved_bytes)),
                Lang::En => format!("Privacy cleaned, removed {}", format_bytes(saved_bytes)),
            };
            store.prefs.show_toast(ToastLevel::Success, msg);
            cx.notify();
        });
    }

    fn save_ai_prompts(
        &self,
        ai_source: AiSource,
        has_raw_sd: bool,
        cx: &mut Context<Self>,
    ) {
        let pos = self.ai_positive_input.read(cx).value().to_string();
        let neg = self.ai_negative_input.read(cx).value().to_string();

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut next = tab.doc.clone();
            if has_raw_sd || ai_source != AiSource::NovelAi {
                update_sd_prompt(&mut next, &pos, &neg);
            } else {
                upsert_text_entry(&mut next, "Description", &pos);
                if !neg.trim().is_empty() {
                    update_sd_prompt(&mut next, &pos, &neg);
                }
            }
            tab.push_edit(tr(lang, "更新 AI 提示词", "Update AI Prompts"), next);
            store.prefs.show_toast(
                ToastLevel::Success,
                tr(lang, "已保存 AI 提示词到图像", "Saved AI prompts to PNG"),
            );
            cx.notify();
        });
    }

    fn copy_ai_prompts(&self, cx: &mut Context<Self>) {
        let pos = self.ai_positive_input.read(cx).value().trim().to_string();
        let neg = self.ai_negative_input.read(cx).value().trim().to_string();
        let combined = if neg.is_empty() {
            pos
        } else {
            format!("{pos}\nNegative prompt: {neg}")
        };
        cx.write_to_clipboard(ClipboardItem::new_string(combined));
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            store.prefs.show_toast(
                ToastLevel::Success,
                tr(lang, "已复制提示词到剪贴板", "Copied prompts to clipboard"),
            );
            cx.notify();
        });
    }
}

impl Render for EasyModeView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        if !cx.has_active_drag() {
            self.drag_hover_slot = None;
            self.drag_hover_trash = false;
        } else {
            self.hovered_preset_kind = None;
        }

        self.sync_cache_and_inputs(window, cx);

        let (theme, lang, active_rail_tab) = {
            let s = self.store.read(cx);
            (
                s.prefs.theme_colors(),
                s.prefs.lang,
                s.prefs.active_rail_tab,
            )
        };

        let active_snapshot = {
            let s = self.store.read(cx);
            s.active_tab().map(|tab| {
                (
                    tab.is_png(),
                    tab.source_format,
                    tab.original_disk_size(),
                    tab.doc.clone(),
                    tab.mod_decode.clone(),
                    tab.preview_options.clone(),
                    tab.apng_frame_index,
                    tab.selected_chunk_id,
                    tab.selected_chunk_ids.clone(),
                    tab.muted_chunk_ids.clone(),
                    tab.safety_mode,
                )
            })
        };

        let Some((
            is_png,
            source_format,
            original_disk_size,
            doc,
            decoded,
            preview_opts,
            apng_frame_index,
            selected_chunk_id,
            selected_chunk_ids,
            muted_chunk_ids,
            safety_mode,
        )) = active_snapshot
        else {
            return div()
                .size_full()
                .flex()
                .flex_col()
                .bg(theme.card_bg)
                .child(self.render_drawer_header(
                    tr(lang, "块管理", "Chunk Manager"),
                    SharedString::default(),
                    &theme,
                    cx,
                ))
                .child(
                    div()
                        .flex_1()
                        .flex()
                        .items_center()
                        .justify_center()
                        .p(px(20.0))
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child(tr(lang, "请先打开一张图像", "Open an image first")),
                )
                .into_any_element();
        };

        if !is_png {
            let panel_title = match active_rail_tab {
                ToolRailTab::Palette => tr(lang, "色彩与调色板", "Color & Palette"),
                ToolRailTab::Optimize => tr(lang, "优化与动图", "Optimize & APNG"),
                ToolRailTab::Privacy => tr(lang, "元数据与隐私", "Metadata & Privacy"),
                _ => tr(lang, "块管理", "Chunk Manager"),
            };
            let panel_stats: SharedString = format!(
                "{} · {}",
                source_format.label(),
                tr(lang, "只读", "Read-only")
            )
            .into();
            return div()
                .size_full()
                .flex()
                .flex_col()
                .bg(theme.card_bg)
                .overflow_hidden()
                .child(self.render_drawer_header(panel_title, panel_stats, &theme, cx))
                .child(
                    div()
                        .id("v2-drawer-creative-scroll")
                        .flex_1()
                        .min_h_0()
                        .w_full()
                        .overflow_y_scroll()
                        .track_scroll(&self.scroll_handle)
                        .pb(px(14.0))
                        .child(self.render_non_png_notice_card(source_format, lang, &theme, cx)),
                )
                .into_any_element();
        }

        let Some(cache) = self.cache.as_ref() else {
            return div().size_full().bg(theme.card_bg).into_any_element();
        };

        let (panel_title, panel_stats, body_content) = match active_rail_tab {
            ToolRailTab::Palette => {
                let bit_depth = resolve_bit_depth(&doc, decoded.as_ref());
                let stats: SharedString = if let Some(plte) = doc.first_chunk(ChunkType::PLTE) {
                    let count = plte.data.len() / 3;
                    match lang {
                        Lang::Zh => format!("{count} 色 · {bit_depth}-bit"),
                        Lang::En => format!("{count} colors · {bit_depth}-bit"),
                    }
                    .into()
                } else {
                    decoded
                        .as_ref()
                        .map(|d| short_color_tag(d.ihdr.color_type, d.ihdr.bit_depth))
                        .or_else(|| {
                            doc.parse_ihdr()
                                .map(|h| short_color_tag(h.color_type, h.bit_depth))
                        })
                        .unwrap_or_else(|| format!("{bit_depth}-bit"))
                        .into()
                };
                (
                    tr(lang, "色彩与调色板", "Color & Palette"),
                    stats,
                    self.render_panel_palette(
                        &doc,
                        decoded.as_ref(),
                        &preview_opts,
                        cache,
                        lang,
                        &theme,
                        cx,
                    ),
                )
            }
            ToolRailTab::Optimize => {
                let stats: SharedString = if let Some(ref anim) = cache.apng_info {
                    match lang {
                        Lang::Zh => format!(
                            "{} · {} 帧",
                            format_bytes(cache.size_breakdown.total_bytes),
                            anim.frames.len()
                        ),
                        Lang::En => format!(
                            "{} · {}f",
                            format_bytes(cache.size_breakdown.total_bytes),
                            anim.frames.len()
                        ),
                    }
                    .into()
                } else {
                    format_bytes(cache.size_breakdown.total_bytes).into()
                };
                (
                    tr(lang, "优化与动图", "Optimize & APNG"),
                    stats,
                    self.render_panel_optimize(
                        original_disk_size,
                        apng_frame_index,
                        cache,
                        lang,
                        &theme,
                        cx,
                    ),
                )
            }
            ToolRailTab::Privacy => {
                let item_count = cache.privacy_report.items.len();
                let stats: SharedString = if item_count > 0 {
                    match lang {
                        Lang::Zh => format!("{item_count} 项"),
                        Lang::En => format!("{item_count} items"),
                    }
                    .into()
                } else {
                    tr(lang, "干净", "Clean").into()
                };
                (
                    tr(lang, "元数据与隐私", "Metadata & Privacy"),
                    stats,
                    self.render_panel_privacy(cache, lang, &theme, cx),
                )
            }
            _ => {
                let total_bytes = doc.total_byte_size();
                let stats: SharedString = match lang {
                    Lang::Zh => format!("{} 块 · {}", doc.chunks.len(), format_bytes(total_bytes)),
                    Lang::En => format!("{} ch · {}", doc.chunks.len(), format_bytes(total_bytes)),
                }
                .into();
                (
                    tr(lang, "块管理", "Chunk Manager"),
                    stats,
                    self.render_panel_blocks(
                        &doc,
                        selected_chunk_id,
                        &selected_chunk_ids,
                        &muted_chunk_ids,
                        safety_mode,
                        lang,
                        &theme,
                        cx,
                    ),
                )
            }
        };

        div()
            .size_full()
            .flex()
            .flex_col()
            .bg(theme.card_bg)
            .overflow_hidden()
            .child(self.render_drawer_header(panel_title, panel_stats, &theme, cx))
            .child(
                div()
                    .id("v2-drawer-creative-scroll")
                    .flex_1()
                    .min_h_0()
                    .w_full()
                    .overflow_y_scroll()
                    .track_scroll(&self.scroll_handle)
                    .pb(px(14.0))
                    .child(body_content),
            )
            .into_any_element()
    }
}

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

fn svg_check_toggle_row(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    checked: bool,
    bottom_border: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let hover_bg = theme.surface_hover;
    let check_bg = if checked {
        theme.accent
    } else {
        theme.subcard_bg
    };
    let check_border = if checked {
        theme.accent
    } else {
        theme.border_strong
    };

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_between()
        .gap(px(8.0))
        .w_full()
        .py(px(8.0))
        .px(px(4.0))
        .rounded(px(6.0))
        .when(bottom_border, |el| {
            el.border_b_1().border_color(theme.border_subtle)
        })
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(
            div()
                .font(ui_font_medium())
                .text_xs()
                .text_color(theme.text_primary)
                .truncate()
                .min_w_0()
                .flex_1()
                .child(label.into()),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .size(px(18.0))
                .rounded(px(5.0))
                .bg(check_bg)
                .border_1()
                .border_color(check_border)
                .flex_shrink_0()
                .when(checked, |el| {
                    el.child(icon(IconName::Check, 12.0, theme.text_on_accent))
                }),
        )
}

/// Resolves the PNG's bit depth (`1, 2, 4, 8, 16`) from decoded IHDR or raw document IHDR.
fn resolve_bit_depth(doc: &PngDocument, decoded: Option<&DecodeOutput>) -> u8 {
    decoded
        .map(|d| d.ihdr.bit_depth)
        .or_else(|| doc.parse_ihdr().map(|h| h.bit_depth))
        .unwrap_or(8)
}

/// Returns `true` if `chunk` matches the selected `ChunkFilterKind` category and search `query`
/// (case-insensitive substring match against 4-char tag or Chinese/English chunk name).
fn chunk_matches_filter(chunk: &PngChunk, filter: ChunkFilterKind, query: &str) -> bool {
    let ct = chunk.chunk_type;
    let cat = ct.category();
    let cat_ok = match filter {
        ChunkFilterKind::All => true,
        ChunkFilterKind::Critical => cat == ChunkCategory::Critical,
        ChunkFilterKind::Color => {
            matches!(cat, ChunkCategory::Color | ChunkCategory::Transparency)
                || ct == ChunkType::PLTE
        }
        ChunkFilterKind::Text => cat == ChunkCategory::Metadata,
        ChunkFilterKind::Apng => cat == ChunkCategory::Animation,
        ChunkFilterKind::BadCrc => !chunk.crc_valid,
    };
    if !cat_ok {
        return false;
    }

    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return true;
    }

    let tag = ct.display_string().to_lowercase();
    if tag.contains(&q) {
        return true;
    }
    let zh_drawer = drawer_chunk_label(&ct, Lang::Zh).to_lowercase();
    let zh_plain = chunk_plain_name(&ct, Lang::Zh).to_lowercase();
    let en_drawer = drawer_chunk_label(&ct, Lang::En).to_lowercase();
    let en_plain = chunk_plain_name(&ct, Lang::En).to_lowercase();

    zh_drawer.contains(&q)
        || zh_plain.contains(&q)
        || en_drawer.contains(&q)
        || en_plain.contains(&q)
}

/// Groups contiguous `IDAT` runs (`>= 3`) and contiguous APNG `fcTL`/`fdAT` runs (`>= 4`)
/// into expandable summary headers while preserving individual order for all other chunks.
fn build_chunk_display_items(
    chunks: &[PngChunk],
    visible_indices: &[usize],
    group_runs: bool,
    expanded_run_keys: &HashSet<ChunkId>,
) -> Vec<ChunkDisplayItem> {
    if !group_runs {
        return visible_indices
            .iter()
            .copied()
            .map(|chunk_index| ChunkDisplayItem::Single {
                chunk_index,
                in_expanded_group: false,
            })
            .collect();
    }

    let mut items = Vec::with_capacity(visible_indices.len());
    let mut pos = 0usize;

    while pos < visible_indices.len() {
        let start_idx = visible_indices[pos];
        let Some(first_chunk) = chunks.get(start_idx) else {
            pos += 1;
            continue;
        };

        if first_chunk.chunk_type == ChunkType::IDAT {
            let mut end = pos + 1;
            while end < visible_indices.len() {
                let next_idx = visible_indices[end];
                let prev_idx = visible_indices[end - 1];
                if next_idx == prev_idx + 1
                    && chunks
                        .get(next_idx)
                        .is_some_and(|c| c.chunk_type == ChunkType::IDAT)
                {
                    end += 1;
                } else {
                    break;
                }
            }
            let run_len = end - pos;
            if run_len >= IDAT_MIN_COLLAPSE_RUN {
                let indices: Vec<usize> = visible_indices[pos..end].to_vec();
                let total_data_bytes = indices.iter().map(|&i| chunks[i].data.len()).sum();
                let total_disk_bytes = indices.iter().map(|&i| chunks[i].total_disk_len()).sum();
                let bad_crc_count = indices.iter().filter(|&&i| !chunks[i].crc_valid).count();
                let first_chunk_id = first_chunk.id;
                let expanded = expanded_run_keys.contains(&first_chunk_id);

                items.push(ChunkDisplayItem::GroupHeader {
                    kind: ChunkRunKind::Idat,
                    first_chunk_id,
                    indices: indices.clone(),
                    total_data_bytes,
                    total_disk_bytes,
                    frame_count: 0,
                    bad_crc_count,
                    expanded,
                });
                if expanded {
                    for chunk_index in indices {
                        items.push(ChunkDisplayItem::Single {
                            chunk_index,
                            in_expanded_group: true,
                        });
                    }
                }
                pos = end;
                continue;
            }
        } else if matches!(first_chunk.chunk_type, ChunkType::FCTL | ChunkType::FDAT) {
            let mut end = pos + 1;
            while end < visible_indices.len() {
                let next_idx = visible_indices[end];
                let prev_idx = visible_indices[end - 1];
                if next_idx == prev_idx + 1
                    && chunks
                        .get(next_idx)
                        .is_some_and(|c| matches!(c.chunk_type, ChunkType::FCTL | ChunkType::FDAT))
                {
                    end += 1;
                } else {
                    break;
                }
            }
            let run_len = end - pos;
            if run_len >= APNG_MIN_COLLAPSE_RUN {
                let indices: Vec<usize> = visible_indices[pos..end].to_vec();
                let total_data_bytes = indices.iter().map(|&i| chunks[i].data.len()).sum();
                let total_disk_bytes = indices.iter().map(|&i| chunks[i].total_disk_len()).sum();
                let fctl_count = indices
                    .iter()
                    .filter(|&&i| chunks[i].chunk_type == ChunkType::FCTL)
                    .count();
                let frame_count = if fctl_count > 0 {
                    fctl_count
                } else {
                    indices.len()
                };
                let bad_crc_count = indices.iter().filter(|&&i| !chunks[i].crc_valid).count();
                let first_chunk_id = first_chunk.id;
                let expanded = expanded_run_keys.contains(&first_chunk_id);

                items.push(ChunkDisplayItem::GroupHeader {
                    kind: ChunkRunKind::ApngFrames,
                    first_chunk_id,
                    indices: indices.clone(),
                    total_data_bytes,
                    total_disk_bytes,
                    frame_count,
                    bad_crc_count,
                    expanded,
                });
                if expanded {
                    for chunk_index in indices {
                        items.push(ChunkDisplayItem::Single {
                            chunk_index,
                            in_expanded_group: true,
                        });
                    }
                }
                pos = end;
                continue;
            }
        }

        items.push(ChunkDisplayItem::Single {
            chunk_index: start_idx,
            in_expanded_group: false,
        });
        pos += 1;
    }

    items
}

/// Merges the selected `IDAT` chunks (requires at least 2) into the first selected `IDAT` slot,
/// recalculating CRC-32 cleanly and returning `(merged_chunk_id, merged_count)`.
fn merge_selected_idat_chunks(
    doc: &mut PngDocument,
    selected_ids: &HashSet<ChunkId>,
) -> Option<(ChunkId, usize)> {
    let idat_indices: Vec<usize> = doc
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.chunk_type == ChunkType::IDAT && selected_ids.contains(&c.id))
        .map(|(i, _)| i)
        .collect();
    if idat_indices.len() < 2 {
        return None;
    }
    let merged_count = idat_indices.len();
    let first_idx = idat_indices[0];
    let mut combined = Vec::new();
    for &idx in &idat_indices {
        combined.extend_from_slice(&doc.chunks[idx].data);
    }
    let target_id = doc.chunks[first_idx].id;
    for &idx in idat_indices[1..].iter().rev() {
        doc.chunks.remove(idx);
    }
    if let Some(chunk) = doc.chunks.get_mut(first_idx) {
        chunk.data = combined;
        chunk.crc = compute_crc(&chunk.chunk_type.0, &chunk.data);
        chunk.crc_valid = true;
    }
    Some((target_id, merged_count))
}

/// Concise chunk display label for 316px/296px drawer rows without redundant parenthetical suffixes
/// (since the 4-byte monospace chunk code is already shown inline right next to the label).
fn drawer_chunk_label(ct: &ChunkType, lang: Lang) -> &'static str {
    match *ct {
        ChunkType::ACTL => tr(lang, "动画控制头", "Anim Control"),
        ChunkType::FCTL => tr(lang, "动画帧参数", "Frame Control"),
        ChunkType::FDAT => tr(lang, "动画帧像素", "Frame Pixels"),
        ChunkType::PHYS => tr(lang, "物理打印尺寸", "Print Size"),
        ChunkType::ITXT => tr(lang, "国际化文本", "UTF-8 Text"),
        ChunkType::EXIF => tr(lang, "EXIF 元数据", "EXIF Data"),
        ChunkType::ICCP => tr(lang, "ICC 色彩配置", "ICC Profile"),
        ChunkType::SRGB => tr(lang, "标准色彩", "sRGB Space"),
        ChunkType::CHRM => tr(lang, "原色色度", "Chromaticity"),
        ChunkType::CICP => tr(lang, "HDR 色彩编码", "HDR Coding"),
        ChunkType::MDCV => tr(lang, "主控显示色域", "Display Volume"),
        ChunkType::CLLI => tr(lang, "HDR 亮度级别", "Light Level"),
        ChunkType::HIST => tr(lang, "调色板直方图", "Histogram"),
        ChunkType::IDOT => tr(lang, "Apple 解码索引", "Apple Index"),
        ChunkType::PRVW => tr(lang, "预览缩略图", "Preview Thumb"),
        ChunkType::IDAT => tr(lang, "压缩像素数据", "Pixel Data"),
        ChunkType::TRNS => tr(lang, "透明通道映射", "Alpha Table"),
        ChunkType::BKGD => tr(lang, "默认背景色", "Background"),
        ChunkType::TIME => tr(lang, "最后修改时间", "Timestamp"),
        ChunkType::ZTXT => tr(lang, "压缩文本备注", "Zlib Text"),
        _ => chunk_plain_name(ct, lang),
    }
}

fn short_color_tag(color_type: ColorType, bit_depth: u8) -> String {
    let name = match color_type {
        ColorType::Grayscale => "Gray",
        ColorType::Rgb => "RGB",
        ColorType::Indexed => "Idx",
        ColorType::GrayscaleAlpha => "GrayA",
        ColorType::Rgba => "RGBA",
    };
    format!("{name} {bit_depth}-bit")
}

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

fn insert_index_before_iend(doc: &PngDocument) -> usize {
    doc.chunks
        .iter()
        .position(|c| c.chunk_type == ChunkType::IEND)
        .unwrap_or(doc.chunks.len())
}

fn insert_index_pre_plte(doc: &PngDocument) -> usize {
    let after_ihdr = doc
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
    limit.max(after_ihdr).min(doc.chunks.len())
}

fn preset_kind_key(kind: PresetBlockKind) -> u64 {
    PRESET_SOURCE_KEY_BASE
        + match kind {
            PresetBlockKind::BrighterGamma => 1,
            PresetBlockKind::DeeperGamma => 2,
            PresetBlockKind::CreamBkgd => 3,
            PresetBlockKind::CharcoalBkgd => 4,
            PresetBlockKind::StandardSrgb => 5,
            PresetBlockKind::Print300Dpi => 6,
            PresetBlockKind::WatermarkText => 7,
        }
}

const fn preset_icon_name(kind: PresetBlockKind) -> IconName {
    match kind {
        PresetBlockKind::BrighterGamma => IconName::Sparkles,
        PresetBlockKind::DeeperGamma => IconName::Sun,
        PresetBlockKind::CreamBkgd => IconName::Palette,
        PresetBlockKind::CharcoalBkgd => IconName::Moon,
        PresetBlockKind::StandardSrgb => IconName::Image,
        PresetBlockKind::Print300Dpi => IconName::Printer,
        PresetBlockKind::WatermarkText => IconName::FileText,
    }
}

fn preset_short_label(kind: PresetBlockKind, lang: Lang) -> &'static str {
    match kind {
        PresetBlockKind::BrighterGamma => tr(lang, "提亮曲线", "Brighter"),
        PresetBlockKind::DeeperGamma => tr(lang, "加深曲线", "Deeper"),
        PresetBlockKind::CreamBkgd => tr(lang, "奶油衬底", "Cream Matte"),
        PresetBlockKind::CharcoalBkgd => tr(lang, "深炭衬底", "Dark Matte"),
        PresetBlockKind::StandardSrgb => tr(lang, "标准 sRGB", "Std sRGB"),
        PresetBlockKind::Print300Dpi => tr(lang, "300 DPI", "300 DPI"),
        PresetBlockKind::WatermarkText => tr(lang, "版权备注", "Copyright"),
    }
}

fn insertion_tone_color(tone: DragInsertionTone, theme: &ThemeColors) -> Hsla {
    match tone {
        DragInsertionTone::Valid => theme.success,
        DragInsertionTone::Snapped => theme.warning,
        DragInsertionTone::Violation | DragInsertionTone::Delete => theme.danger,
        DragInsertionTone::Inject => theme.accent,
    }
}

fn insertion_guide_bar(tone: DragInsertionTone, theme: &ThemeColors) -> Div {
    let color = insertion_tone_color(tone, theme);
    div()
        .flex()
        .items_center()
        .gap(px(4.0))
        .w_full()
        .min_w_0()
        .px(px(2.0))
        .mb(px(2.0))
        .child(
            div()
                .size(px(6.0))
                .rounded(px(RADIUS_PILL))
                .bg(color)
                .flex_shrink_0(),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .h(px(3.0))
                .rounded(px(RADIUS_PILL))
                .bg(color),
        )
}

fn resolve_doc_bkgd_rgb(doc: &PngDocument) -> Option<[u8; 3]> {
    let bkgd = doc.first_chunk(ChunkType::BKGD)?;
    let ihdr = doc.parse_ihdr();
    match (ihdr.map(|h| (h.color_type, h.bit_depth)), bkgd.data.len()) {
        (Some((ColorType::Indexed, _)), 1) => {
            let idx = bkgd.data[0] as usize;
            let plte = doc.first_chunk(ChunkType::PLTE)?;
            let off = idx.checked_mul(3)?;
            if off + 3 <= plte.data.len() {
                Some([plte.data[off], plte.data[off + 1], plte.data[off + 2]])
            } else {
                None
            }
        }
        (Some((ColorType::Grayscale | ColorType::GrayscaleAlpha, bd)), 2) => {
            let raw = u16::from_be_bytes([bkgd.data[0], bkgd.data[1]]);
            let g = match bd {
                1 => {
                    if raw > 0 {
                        255
                    } else {
                        0
                    }
                }
                2 => (raw.min(3) * 85) as u8,
                4 => (raw.min(15) * 17) as u8,
                16 => (raw >> 8) as u8,
                _ => raw.min(255) as u8,
            };
            Some([g, g, g])
        }
        (Some((ColorType::Rgb | ColorType::Rgba, 16)), 6) => {
            Some([bkgd.data[0], bkgd.data[2], bkgd.data[4]])
        }
        (_, 6) => Some([bkgd.data[1], bkgd.data[3], bkgd.data[5]]),
        _ => None,
    }
}

fn build_preset_hover_effect(
    doc: &PngDocument,
    preview_opts: &PreviewOptions,
    kind: PresetBlockKind,
) -> HoverPreviewEffect {
    let preview_doc = apply_preset_block_to_doc(doc, kind, None);
    match kind {
        PresetBlockKind::CreamBkgd | PresetBlockKind::CharcoalBkgd
            if !preview_opts.apply_bkgd =>
        {
            let fallback_rgb = match kind {
                PresetBlockKind::CreamBkgd => [251, 247, 240],
                PresetBlockKind::CharcoalBkgd => [24, 28, 36],
                _ => [255, 255, 255],
            };
            let resolved_rgb = resolve_doc_bkgd_rgb(&preview_doc).unwrap_or(fallback_rgb);
            HoverPreviewEffect::OverrideBkgd(resolved_rgb)
        }
        PresetBlockKind::BrighterGamma if !preview_opts.apply_gamma => {
            HoverPreviewEffect::OverrideGamma(0.65)
        }
        PresetBlockKind::DeeperGamma if !preview_opts.apply_gamma => {
            HoverPreviewEffect::OverrideGamma(0.35)
        }
        _ => HoverPreviewEffect::TempDocument(preview_doc),
    }
}

fn contrast_text_for_rgb(c: [u8; 3]) -> Hsla {
    let luma = 0.299 * (c[0] as f32) + 0.587 * (c[1] as f32) + 0.114 * (c[2] as f32);
    if luma > 152.0 {
        hex_hsla(0x18202C)
    } else {
        hex_hsla(0xFFFFFF)
    }
}

fn truncate_text(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let collected: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{collected}…")
    } else {
        collected
    }
}

fn apply_gamma_lut_preview(src: &RgbaImageBuffer, gamma: f32) -> RgbaImageBuffer {
    let mut out = src.clone();
    let exponent = 1.0f32 / (gamma.max(0.05) * 2.2f32);
    let mut lut = [0u8; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let norm = (i as f32) / 255.0;
        *slot = (norm.powf(exponent).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
    }
    for px in out.pixels.chunks_exact_mut(4) {
        px[0] = lut[px[0] as usize];
        px[1] = lut[px[1] as usize];
        px[2] = lut[px[2] as usize];
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use lovely_png_core::generate_sample_png;

    fn make_synthetic_chunk(id: u64, ct: ChunkType, data: Vec<u8>, crc_valid: bool) -> PngChunk {
        let crc = compute_crc(&ct.0, &data);
        PngChunk {
            id: ChunkId(id),
            chunk_type: ct,
            data,
            crc: if crc_valid { crc } else { crc ^ 0xDEAD_BEEF },
            crc_valid,
            original_offset: 0,
        }
    }

    #[test]
    fn all_preset_short_labels_are_concise_and_punctuation_clean() {
        for spec in list_preset_blocks() {
            for lang in [Lang::Zh, Lang::En] {
                let lbl = preset_short_label(spec.kind, lang);
                assert!(!lbl.is_empty());
                assert!(!lbl.contains('!'));
                assert!(!lbl.contains('！'));
                assert!(lbl.chars().count() <= 12);
            }
        }
    }

    #[test]
    fn short_color_tag_and_bkgd_resolution_work_on_indexed_sample() {
        let doc = generate_sample_png("pixel_palette").expect("pixel_palette should build");
        let ihdr = doc.parse_ihdr().expect("valid IHDR");
        assert_eq!(short_color_tag(ihdr.color_type, ihdr.bit_depth), "Idx 8-bit");
        assert_eq!(resolve_bit_depth(&doc, None), 8);
        assert!(resolve_doc_bkgd_rgb(&doc).is_some());
    }

    #[test]
    fn drawer_chunk_labels_omit_parenthetical_suffixes_for_apng_and_metadata() {
        for ct in [
            ChunkType::ACTL,
            ChunkType::FCTL,
            ChunkType::FDAT,
            ChunkType::PHYS,
            ChunkType::ITXT,
            ChunkType::EXIF,
            ChunkType::ICCP,
        ] {
            for lang in [Lang::Zh, Lang::En] {
                let lbl = drawer_chunk_label(&ct, lang);
                assert!(!lbl.contains('('), "{ct:?} ({lang:?}) label had parens: {lbl}");
                assert!(lbl.chars().count() <= 14, "{ct:?} label too long: {lbl}");
            }
        }
    }

    #[test]
    fn chunk_grouping_collapses_contiguous_idat_and_apng_runs_and_expands_cleanly() {
        let chunks = vec![
            make_synthetic_chunk(1, ChunkType::IHDR, vec![0; 13], true),
            // 2 contiguous IDATs (< 3) -> should NOT collapse
            make_synthetic_chunk(2, ChunkType::IDAT, vec![1; 10], true),
            make_synthetic_chunk(3, ChunkType::IDAT, vec![2; 10], true),
            make_synthetic_chunk(4, ChunkType::TEXT, b"k\0v".to_vec(), true),
            // 4 contiguous IDATs (>= 3) -> SHOULD collapse
            make_synthetic_chunk(5, ChunkType::IDAT, vec![3; 100], true),
            make_synthetic_chunk(6, ChunkType::IDAT, vec![4; 200], false),
            make_synthetic_chunk(7, ChunkType::IDAT, vec![5; 300], true),
            make_synthetic_chunk(8, ChunkType::IDAT, vec![6; 400], true),
            // acTL + 6 contiguous fcTL/fdAT chunks (3 frames, >= 4) -> SHOULD collapse
            make_synthetic_chunk(9, ChunkType::ACTL, vec![0; 8], true),
            make_synthetic_chunk(10, ChunkType::FCTL, vec![0; 26], true),
            make_synthetic_chunk(11, ChunkType::FDAT, vec![0; 50], true),
            make_synthetic_chunk(12, ChunkType::FCTL, vec![0; 26], true),
            make_synthetic_chunk(13, ChunkType::FDAT, vec![0; 60], true),
            make_synthetic_chunk(14, ChunkType::FCTL, vec![0; 26], true),
            make_synthetic_chunk(15, ChunkType::FDAT, vec![0; 70], true),
            make_synthetic_chunk(16, ChunkType::IEND, vec![], true),
        ];
        let all_indices: Vec<usize> = (0..chunks.len()).collect();
        let mut expanded = HashSet::new();

        // Collapsed view
        let collapsed = build_chunk_display_items(&chunks, &all_indices, true, &expanded);
        // Expected: IHDR, IDAT#2, IDAT#3, tEXt, [IDAT Group x4], acTL, [APNG Group 3f / 6ch], IEND => 8 items
        assert_eq!(collapsed.len(), 8);
        assert!(matches!(
            collapsed[0],
            ChunkDisplayItem::Single { chunk_index: 0, in_expanded_group: false }
        ));
        assert!(matches!(
            collapsed[1],
            ChunkDisplayItem::Single { chunk_index: 1, in_expanded_group: false }
        ));
        assert!(matches!(
            collapsed[2],
            ChunkDisplayItem::Single { chunk_index: 2, in_expanded_group: false }
        ));
        assert!(matches!(
            collapsed[3],
            ChunkDisplayItem::Single { chunk_index: 3, in_expanded_group: false }
        ));
        match &collapsed[4] {
            ChunkDisplayItem::GroupHeader {
                kind,
                first_chunk_id,
                indices,
                total_data_bytes,
                bad_crc_count,
                expanded,
                ..
            } => {
                assert_eq!(*kind, ChunkRunKind::Idat);
                assert_eq!(*first_chunk_id, ChunkId(5));
                assert_eq!(indices, &[4, 5, 6, 7]);
                assert_eq!(*total_data_bytes, 1000);
                assert_eq!(*bad_crc_count, 1);
                assert!(!expanded);
            }
            other => panic!("expected IDAT group header, got {other:?}"),
        }
        match &collapsed[6] {
            ChunkDisplayItem::GroupHeader {
                kind,
                first_chunk_id,
                indices,
                frame_count,
                expanded,
                ..
            } => {
                assert_eq!(*kind, ChunkRunKind::ApngFrames);
                assert_eq!(*first_chunk_id, ChunkId(10));
                assert_eq!(indices, &[9, 10, 11, 12, 13, 14]);
                assert_eq!(*frame_count, 3);
                assert!(!expanded);
            }
            other => panic!("expected APNG group header, got {other:?}"),
        }

        // Expanding the IDAT group reveals its 4 children right after the header
        expanded.insert(ChunkId(5));
        let with_idat_open = build_chunk_display_items(&chunks, &all_indices, true, &expanded);
        assert_eq!(with_idat_open.len(), 8 + 4);
        assert!(matches!(
            with_idat_open[4],
            ChunkDisplayItem::GroupHeader { expanded: true, .. }
        ));
        assert!(matches!(
            with_idat_open[5],
            ChunkDisplayItem::Single { chunk_index: 4, in_expanded_group: true }
        ));
        assert!(matches!(
            with_idat_open[8],
            ChunkDisplayItem::Single { chunk_index: 7, in_expanded_group: true }
        ));

        // Disabling group_runs returns all 16 chunks flat
        let flat = build_chunk_display_items(&chunks, &all_indices, false, &expanded);
        assert_eq!(flat.len(), chunks.len());
        assert!(flat
            .iter()
            .all(|it| matches!(it, ChunkDisplayItem::Single { in_expanded_group: false, .. })));
    }

    #[test]
    fn chunk_search_and_category_filters_match_tags_chinese_english_and_bad_crc() {
        let ihdr = make_synthetic_chunk(1, ChunkType::IHDR, vec![0; 13], true);
        let plte = make_synthetic_chunk(2, ChunkType::PLTE, vec![0; 12], true);
        let gama = make_synthetic_chunk(3, ChunkType::GAMA, vec![0; 4], true);
        let text = make_synthetic_chunk(4, ChunkType::TEXT, b"Author\0Alice".to_vec(), false);
        let fctl = make_synthetic_chunk(5, ChunkType::FCTL, vec![0; 26], true);

        // Category chips
        assert!(chunk_matches_filter(&ihdr, ChunkFilterKind::Critical, ""));
        assert!(!chunk_matches_filter(&gama, ChunkFilterKind::Critical, ""));
        assert!(chunk_matches_filter(&plte, ChunkFilterKind::Color, ""));
        assert!(chunk_matches_filter(&gama, ChunkFilterKind::Color, ""));
        assert!(!chunk_matches_filter(&text, ChunkFilterKind::Color, ""));
        assert!(chunk_matches_filter(&text, ChunkFilterKind::Text, ""));
        assert!(!chunk_matches_filter(&fctl, ChunkFilterKind::Text, ""));
        assert!(chunk_matches_filter(&fctl, ChunkFilterKind::Apng, ""));
        assert!(chunk_matches_filter(&text, ChunkFilterKind::BadCrc, ""));
        assert!(!chunk_matches_filter(&ihdr, ChunkFilterKind::BadCrc, ""));

        // Search queries: 4-char tag (case-insensitive), Chinese plain name, English plain name
        assert!(chunk_matches_filter(&text, ChunkFilterKind::All, "text"));
        assert!(chunk_matches_filter(&text, ChunkFilterKind::All, "纯文本"));
        assert!(chunk_matches_filter(&text, ChunkFilterKind::All, "plain text"));
        assert!(chunk_matches_filter(&plte, ChunkFilterKind::All, "调色板"));
        assert!(chunk_matches_filter(&fctl, ChunkFilterKind::Apng, "frame"));
        assert!(!chunk_matches_filter(&fctl, ChunkFilterKind::Text, "frame"));
    }

    #[test]
    fn batch_merge_selected_idat_chunks_merges_only_selected_idats_with_valid_crc() {
        let mut doc = generate_sample_png("studio_demo").expect("studio_demo should build");
        let ids = doc.split_idat_chunks(256).expect("split into multiple IDATs");
        assert!(ids.len() >= 3, "expected at least 3 IDAT chunks after split");
        let initial_idat_count = doc.chunks_of_type(ChunkType::IDAT).count();
        let original_stream: Vec<u8> = doc
            .chunks_of_type(ChunkType::IDAT)
            .flat_map(|c| c.data.iter().copied())
            .collect();

        let mut selected = HashSet::new();
        selected.insert(ids[0]);
        selected.insert(ids[1]);

        let (merged_id, merged_count) =
            merge_selected_idat_chunks(&mut doc, &selected).expect("should merge 2 selected IDATs");
        assert_eq!(merged_id, ids[0]);
        assert_eq!(merged_count, 2);
        assert_eq!(
            doc.chunks_of_type(ChunkType::IDAT).count(),
            initial_idat_count - 1
        );
        let merged_chunk = doc.chunk_by_id(merged_id).expect("merged IDAT exists");
        assert!(merged_chunk.crc_valid);
        let after_stream: Vec<u8> = doc
            .chunks_of_type(ChunkType::IDAT)
            .flat_map(|c| c.data.iter().copied())
            .collect();
        assert_eq!(original_stream, after_stream);
    }
}

