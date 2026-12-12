use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use gpui::prelude::*;
use gpui::{
    AnyElement, AsyncApp, BorderStyle, Bounds, ContentMask, Context, Corners, Div, DragMoveEvent,
    Edges, EmptyView, Entity, ExternalPaths, Hsla, MouseButton, MouseDownEvent, MouseMoveEvent,
    MouseUpEvent, PathBuilder, Pixels, Point, Render, RenderImage, ScrollHandle, ScrollWheelEvent,
    SharedString, Stateful, Task, WeakEntity, Window, bounds, canvas, div, fill, point, px, quad,
    rgb, rgba, size,
};
use lovely_png_core::similarity::{
    SimilarityAlignMode, SimilarityVerdict, align_image_pair, compute_image_similarity,
};
use lovely_png_core::{
    AiCanvasVisualMode, AiDetectionReport, ChannelView, ChunkId, ChunkType, ColorType,
    DecodeOutput, DeepSearchTarget, EnsembleRecommendationKind, ImageSourceFormat,
    NeuralEnsembleReport, OrderEffectNote, PixelInspectorSample, PixelStegoLocation, PngDocument,
    PresetBlockKind, PreviewOptions, RepairActionLog, RepairDiagnosis, RgbaImageBuffer,
    StegoOverlayVisualMode, ValidationSeverity, ai_detect, apng, apply_preset_block_to_doc,
    auto_repair_png, decode_document, decode_document_fast_preview, diagnose_png_repair, forensics,
    inspect_pixel, list_preset_blocks, render_diff_heatmap, repair,
};

use crate::components::bento::{bento_vdivider, floating_pill_bar, pill_badge, status_dot};
use crate::components::controls::{
    ButtonVariant, compact_button, compact_button_with_icon, icon_only_button,
};
use crate::components::icons::{IconName, icon};
use crate::components::thumbnail::rgba_to_render_image;
use crate::components::toast::ToastLevel;
use crate::i18n::{Lang, filter_short_name, format_bytes, tr};
use crate::state::{
    ActiveStegoSpotlight, AppStore, CanvasOverlayMode, CompareMode, CompareSimilaritySummary,
    DocumentTab, DragInsertionTone, DraggedApngFrame, DraggedPresetBlock, ForensicCanvasOverlay,
    HoverPreviewEffect, LIVE_ALIGN_MAX_DIM, LiveDimensionAlign, LiveDragPreview, PendingAppAction,
    ToolRailTab, detect_image_format,
};
use crate::theme::{
    RADIUS_CARD, RADIUS_PILL, ThemeColors, mono_font, ui_font_medium, ui_font_semibold,
};

// ---------------------------------------------------------------------------
// Internal Drag Tokens, Geometry & Caches
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CanvasDragToken;

#[derive(Debug, Clone, Copy, PartialEq)]
enum CanvasDragMode {
    None,
    Pan,
    SplitDivider,
    AlignWidth {
        start_x: Pixels,
        start_w: u32,
        start_h: u32,
        px_per_unit_x: f32,
    },
    AlignHeight {
        start_y: Pixels,
        start_w: u32,
        start_h: u32,
        px_per_unit_y: f32,
    },
    AlignCorner {
        start_pos: Point<Pixels>,
        start_w: u32,
        start_h: u32,
        px_per_unit_x: f32,
        px_per_unit_y: f32,
    },
}

impl CanvasDragMode {
    const fn is_align_drag(self) -> bool {
        matches!(
            self,
            Self::AlignWidth { .. } | Self::AlignHeight { .. } | Self::AlignCorner { .. }
        )
    }
}

const LIVE_ALIGN_MAX_PREVIEW_DIM: u32 = 1280;
const CANVAS_PRESET_DROP_SLOT_KEY: u64 = 0xCA00_0001;
const PRESET_SOURCE_KEY_BASE: u64 = 0x5000_0000;

const fn preset_kind_key(kind: PresetBlockKind) -> u64 {
    match kind {
        PresetBlockKind::BrighterGamma => 1,
        PresetBlockKind::DeeperGamma => 2,
        PresetBlockKind::CreamBkgd => 3,
        PresetBlockKind::CharcoalBkgd => 4,
        PresetBlockKind::StandardSrgb => 5,
        PresetBlockKind::Print300Dpi => 6,
        PresetBlockKind::WatermarkText => 7,
    }
}

/// Output of building an ephemeral hover or mid-drag preview texture.
struct HoverPreviewBuild {
    image: Option<Arc<RenderImage>>,
    image_size: Option<(u32, u32)>,
    order_notes: Vec<OrderEffectNote>,
    partial_rows: Option<(u32, u32)>,
    decode_error: Option<String>,
}

impl HoverPreviewBuild {
    fn empty() -> Self {
        Self {
            image: None,
            image_size: None,
            order_notes: Vec::new(),
            partial_rows: None,
            decode_error: None,
        }
    }
}

/// Compact snapshot of a completed `NeuralEnsembleReport` for the floating canvas HUD.
#[derive(Debug, Clone, PartialEq)]
struct NeuralLocalHudSummary {
    recommendation: EnsembleRecommendationKind,
    detected_face_count: usize,
    face_consensus_prob: Option<f32>,
    local_peak_prob: f32,
    background_consensus_prob: f32,
    model_count: usize,
}

impl NeuralLocalHudSummary {
    fn from_report(ens: &NeuralEnsembleReport) -> Self {
        Self {
            recommendation: ens.recommendation,
            detected_face_count: ens.detected_faces.len(),
            face_consensus_prob: ens.face_consensus_prob,
            local_peak_prob: ens.local_peak_prob,
            background_consensus_prob: ens.background_consensus_prob,
            model_count: ens.model_entries.len(),
        }
    }
}

/// Read-only frame snapshot extracted from the active `DocumentTab` during `CanvasView::render`.
struct ActiveCanvasSnapshot {
    tab_id: u64,
    is_png: bool,
    compare_mode: CompareMode,
    hold_original: bool,
    overlay_mode: CanvasOverlayMode,
    effective_overlay: CanvasOverlayMode,
    forensic_overlay: ForensicCanvasOverlay,
    ela_quality: u8,
    ela_scale: f32,
    copy_move_match_count: Option<usize>,
    neural_local_summary: Option<NeuralLocalHudSummary>,
    ensemble_running: bool,
    ensemble_progress_text: Option<String>,
    hover_preview: HoverPreviewEffect,
    live_align: Option<LiveDimensionAlign>,
    live_align_rendering: bool,
    stego_spotlight: Option<ActiveStegoSpotlight>,
    stego_carved_size: Option<(u32, u32)>,
    chunk_locator_nodes: Vec<ChunkLocatorNode>,
    fit_to_view: bool,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    split_ratio: f32,
    pixel_sample: Option<PixelInspectorSample>,
    curr_bytes: usize,
    muted_chunk_count: usize,
    has_decode_error: bool,
    can_undo: bool,
    can_redo: bool,
    apng_frame_index: usize,
    apng_playing: bool,
    after_img: Option<Arc<RenderImage>>,
    after_size: (u32, u32),
    before_img: Option<Arc<RenderImage>>,
    before_size: (u32, u32),
    orig_img: Option<Arc<RenderImage>>,
    orig_size: (u32, u32),
    diff_img: Option<Arc<RenderImage>>,
    diff_size: (u32, u32),
    is_hover_preview: bool,
    hover_decode_broken: bool,
    ihdr_badge: Option<String>,
    bit_depth: u8,
    dpi_badge: Option<String>,
    external_name: Option<String>,
    compare_similarity_summary: Option<CompareSimilaritySummary>,
    filter_stats: Option<forensics::FilterStats>,
    persistent_order_notes: Vec<OrderEffectNote>,
    persistent_partial_rows: Option<(u32, u32)>,
}

/// Lightweight floating ghost shown while dragging an APNG frame pill to reorder.
struct ApngFrameDragGhost {
    frame_number: usize,
    delay_ms: u32,
    lang: Lang,
    theme: ThemeColors,
}

impl Render for ApngFrameDragGhost {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        let label = match self.lang {
            Lang::Zh => format!("帧 #{} · {}ms", self.frame_number, self.delay_ms),
            Lang::En => format!("Frame #{} · {}ms", self.frame_number, self.delay_ms),
        };
        div()
            .flex()
            .items_center()
            .gap(px(5.0))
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
            .whitespace_nowrap()
            .child(icon(IconName::GripVertical, 11.0, self.theme.text_muted))
            .child(label)
    }
}

type AlignRenderCacheEntry = ((u64, u64, u32, u32), Arc<RenderImage>, (u32, u32));
type StegoOverlayCacheEntry = (
    (u64, u64, u64, StegoOverlayVisualMode),
    Arc<RenderImage>,
    (u32, u32),
);
type StegoCarvedCacheEntry = ((u64, u64, u64), Arc<RenderImage>, (u32, u32));
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct NeuralEnsembleCacheFingerprint {
    model_count: usize,
    total_inference_ms: u64,
    effective_prob_milli: u32,
    local_peak_milli: u32,
    face_count: usize,
    tile_count: usize,
    digest: u64,
}

type ForensicOverlayCacheKey = (
    u64,
    u64,
    ForensicCanvasOverlay,
    u8,
    u32,
    Option<NeuralEnsembleCacheFingerprint>,
);
type ForensicOverlayCacheEntry = (ForensicOverlayCacheKey, Arc<RenderImage>, (u32, u32));
type AlignedDiffCacheEntry = (
    (u64, u64, SimilarityAlignMode, (u32, u32), (u32, u32)),
    Arc<RenderImage>,
    (u32, u32),
);
type SimilaritySyncKey = (u64, u64, SimilarityAlignMode, bool, Option<String>);

/// Compact grouped node in the floating PNG Structure Locator Bar.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ChunkLocatorNode {
    label: String,
    highlighted: bool,
    is_eof: bool,
    is_ellipsis: bool,
    first_chunk_id: Option<ChunkId>,
    first_chunk_index: Option<usize>,
    focus_label: String,
}

/// Active Deep Search vector/border visual painted inside `paint_canvas_stage`.
#[derive(Debug, Clone)]
enum StegoCanvasVisual {
    None,
    PixelRegion(PixelStegoLocation),
    PixelBufferRegion {
        bbox: (u32, u32, u32, u32),
        img_w: u32,
        img_h: u32,
    },
    CarvedPreview,
    ApngFlashHighlight,
}

/// Cached composited APNG frames (CPU buffers only) plus a single active GPU texture.
struct ApngFrameCache {
    tab_id: u64,
    render_revision: u64,
    info: apng::ApngAnimation,
    /// `(rgba_buffer, delay_ms, warnings, truncated)` per frame — CPU memory only.
    frames: Vec<(RgbaImageBuffer, u32, Vec<String>, bool)>,
    /// Single active GPU texture for the currently displayed frame index.
    /// Evicted immediately via `window.drop_image` whenever the active frame changes.
    active_gpu_frame: Option<(usize, Arc<RenderImage>)>,
    /// Non-empty when APNG frame decoding failed or yielded no decodable frames.
    decode_error: Option<String>,
}

/// Snapshot of the last computed viewport layout used for accurate pointer hit-testing,
/// zoom-to-cursor, split-divider dragging, and pixel inspection.
#[derive(Debug, Clone, Copy, Default)]
struct ViewportGeometry {
    stage_bounds: Bounds<Pixels>,
    origin_cx: f32,
    origin_cy: f32,
    effective_scale: f32,
    image_rect: Bounds<Pixels>,
    before_rect: Bounds<Pixels>,
    side_left_bounds: Bounds<Pixels>,
    side_right_bounds: Bounds<Pixels>,
    side_left_rect: Bounds<Pixels>,
    side_right_rect: Bounds<Pixels>,
    split_x: f32,
    split_span_left: f32,
    split_span_right: f32,
    img_width: u32,
    img_height: u32,
    is_split: bool,
    is_side_by_side: bool,
}

/// Paint inputs captured into the `gpui::canvas` closure for one frame.
struct CanvasPaintPayload {
    theme: ThemeColors,
    compare_mode: CompareMode,
    hold_original: bool,
    fit_to_view: bool,
    zoom: f32,
    pan_x: f32,
    pan_y: f32,
    split_ratio: f32,
    pad_top: f32,
    pad_bottom: f32,
    dragging_split: bool,
    hovering_split: bool,
    after_img: Option<Arc<RenderImage>>,
    before_img: Option<Arc<RenderImage>>,
    orig_img: Option<Arc<RenderImage>>,
    diff_img: Option<Arc<RenderImage>>,
    after_size: (u32, u32),
    before_size: (u32, u32),
    orig_size: (u32, u32),
    diff_size: (u32, u32),
    is_hover_preview: bool,
    hover_decode_broken: bool,
    live_align_active: bool,
    live_align_exact_fit: bool,
    stego_single_stage: bool,
    stego_visual: StegoCanvasVisual,
    paint_failed: Rc<Cell<bool>>,
}

// ---------------------------------------------------------------------------
// CanvasView
// ---------------------------------------------------------------------------

/// Flagship Bento Live Visual Preview Canvas supporting Before/After Split wipe,
/// Side-by-Side, Diff Heatmap, Hold Original, X-Ray channel/filter/bit-plane overlays,
/// live hover previews, A/B external PNG comparison, APNG live playback & drag reorder,
/// and exact pixel inspection.
pub struct CanvasView {
    store: Entity<AppStore>,

    // Cache keys to keep overlay, hover preview, APNG textures, and repair diagnosis fresh
    overlay_cache_key: Option<(u64, u64, CanvasOverlayMode, Option<usize>)>,
    overlay_img_size: Option<(u32, u32)>,
    hover_cache_key: Option<(u64, u64, u64)>,
    hover_img_size: Option<(u32, u32)>,
    hover_order_notes: Vec<OrderEffectNote>,
    hover_partial_rows: Option<(u32, u32)>,
    hover_decode_error: Option<String>,
    apng_cache: Option<ApngFrameCache>,
    apng_forensics_cache: Option<(u64, u64, Option<apng::ApngForensicsReport>)>,
    repair_diag_cache: Option<(u64, u64, RepairDiagnosis)>,
    align_stream_cache: Option<(u64, u64, Option<repair::DecompressedIdatStream>)>,
    align_render_cache: Option<AlignRenderCacheEntry>,
    stego_overlay_cache: Option<StegoOverlayCacheEntry>,
    stego_carved_cache: Option<StegoCarvedCacheEntry>,
    forensic_overlay_cache: Option<ForensicOverlayCacheEntry>,
    aligned_diff_cache: Option<AlignedDiffCacheEntry>,
    similarity_sync_key: Option<SimilaritySyncKey>,

    // APNG live animation playback timer
    apng_task: Option<Task<()>>,
    apng_playback_key: Option<(u64, u64, usize)>,
    apng_strip_scroll: ScrollHandle,
    paint_image_failed: Rc<Cell<bool>>,

    // Direct manipulation state
    last_geom: Rc<Cell<ViewportGeometry>>,
    drag_mode: CanvasDragMode,
    drag_start_pos: Point<Pixels>,
    drag_start_pan: (f32, f32),
    hovering_split: bool,
}

impl CanvasView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();

        Self {
            store,
            overlay_cache_key: None,
            overlay_img_size: None,
            hover_cache_key: None,
            hover_img_size: None,
            hover_order_notes: Vec::new(),
            hover_partial_rows: None,
            hover_decode_error: None,
            apng_cache: None,
            apng_forensics_cache: None,
            repair_diag_cache: None,
            align_stream_cache: None,
            align_render_cache: None,
            stego_overlay_cache: None,
            stego_carved_cache: None,
            forensic_overlay_cache: None,
            aligned_diff_cache: None,
            similarity_sync_key: None,
            apng_task: None,
            apng_playback_key: None,
            apng_strip_scroll: ScrollHandle::new(),
            paint_image_failed: Rc::new(Cell::new(false)),
            last_geom: Rc::new(Cell::new(ViewportGeometry::default())),
            drag_mode: CanvasDragMode::None,
            drag_start_pos: point(px(0.0), px(0.0)),
            drag_start_pan: (0.0, 0.0),
            hovering_split: false,
        }
    }

    // -----------------------------------------------------------------------
    // Texture & Cache Synchronization (VRAM Safe via `window.drop_image`)
    // -----------------------------------------------------------------------

    fn clear_apng_cache(&mut self, window: &mut Window) {
        if let Some(mut old) = self.apng_cache.take() {
            if let Some((_, img)) = old.active_gpu_frame.take() {
                let _ = window.drop_image(img);
            }
        }
    }

    fn clear_align_render_cache(&mut self, window: &mut Window) {
        if let Some((_, old_img, _)) = self.align_render_cache.take() {
            let _ = window.drop_image(old_img);
        }
    }

    fn clear_stego_overlay_cache(&mut self, window: &mut Window) {
        if let Some((_, old_img, _)) = self.stego_overlay_cache.take() {
            let _ = window.drop_image(old_img);
        }
    }

    fn clear_stego_carved_cache(&mut self, window: &mut Window) {
        if let Some((_, old_img, _)) = self.stego_carved_cache.take() {
            let _ = window.drop_image(old_img);
        }
    }

    fn clear_forensic_overlay_cache(&mut self, window: &mut Window) {
        if let Some((_, old_img, _)) = self.forensic_overlay_cache.take() {
            let _ = window.drop_image(old_img);
        }
    }

    fn clear_aligned_diff_cache(&mut self, window: &mut Window) {
        if let Some((_, old_img, _)) = self.aligned_diff_cache.take() {
            let _ = window.drop_image(old_img);
        }
    }

    fn sync_textures_and_caches(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        // 0. If the previous paint frame hit a GPU texture error, immediately drop and rebuild
        //    ephemeral GPU textures outside paint so stale atlas state never lingers.
        if self.paint_image_failed.replace(false) {
            if let Some(cache) = self.apng_cache.as_mut() {
                if let Some((_, old_img)) = cache.active_gpu_frame.take() {
                    let _ = window.drop_image(old_img);
                }
            }
            self.clear_align_render_cache(window);
            self.clear_stego_overlay_cache(window);
            self.clear_stego_carved_cache(window);
            self.clear_forensic_overlay_cache(window);
            self.clear_aligned_diff_cache(window);
        }

        // 1. Ensure AppStore's base textures (orig_img, mod_img, diff_img) are fresh
        self.store.update(cx, |store, _| {
            store.ensure_active_base_textures();
        });

        // 2. Inspect active tab's revision to update APNG cache before building overlays
        let active_meta = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                (
                    tab.id,
                    tab.is_png(),
                    tab.render_revision,
                    tab.content_revision,
                    tab.hover_revision,
                    tab.overlay_mode,
                    tab.forensic_overlay,
                    tab.ela_quality,
                    tab.ela_scale,
                    tab.apng_frame_index,
                    tab.live_align,
                )
            })
        };

        let Some((
            tab_id,
            is_png,
            render_rev,
            content_rev,
            hover_rev,
            overlay_mode,
            raw_forensic_overlay,
            ela_quality,
            ela_scale,
            raw_apng_idx,
            live_align,
        )) = active_meta
        else {
            self.clear_apng_cache(window);
            self.clear_align_render_cache(window);
            self.clear_stego_overlay_cache(window);
            self.clear_stego_carved_cache(window);
            self.clear_forensic_overlay_cache(window);
            self.clear_aligned_diff_cache(window);
            self.similarity_sync_key = None;
            self.align_stream_cache = None;
            if self.drag_mode.is_align_drag() {
                self.drag_mode = CanvasDragMode::None;
            }
            self.overlay_cache_key = None;
            self.overlay_img_size = None;
            self.hover_cache_key = None;
            self.hover_img_size = None;
            self.hover_order_notes.clear();
            self.hover_partial_rows = None;
            self.hover_decode_error = None;
            self.apng_forensics_cache = None;
            self.repair_diag_cache = None;
            self.apng_task = None;
            self.apng_playback_key = None;
            return;
        };

        // 3. Synchronize APNG CPU frame cache whenever tab or document revision changes (PNG only)
        if !is_png {
            self.clear_apng_cache(window);
            self.apng_forensics_cache = None;
            self.apng_task = None;
            self.apng_playback_key = None;
        } else {
            let apng_matches = self
                .apng_cache
                .as_ref()
                .is_some_and(|c| c.tab_id == tab_id && c.render_revision == render_rev);
            if !apng_matches {
                self.clear_apng_cache(window);
                let apng_decoded = {
                    let store = self.store.read(cx);
                    store.active_tab().and_then(|tab| {
                        let info = apng::parse_apng_info(&tab.doc)?;
                        if info.frames.is_empty() {
                            return None;
                        }
                        match apng::decode_apng_frames_with_options(&tab.doc, &tab.preview_options)
                        {
                            Ok(decoded) if !decoded.is_empty() => {
                                let frames = decoded
                                    .into_iter()
                                    .map(|f| (f.image, f.delay_ms, f.warnings, f.truncated))
                                    .collect();
                                Some(ApngFrameCache {
                                    tab_id,
                                    render_revision: render_rev,
                                    info,
                                    frames,
                                    active_gpu_frame: None,
                                    decode_error: None,
                                })
                            }
                            Ok(_) => Some(ApngFrameCache {
                                tab_id,
                                render_revision: render_rev,
                                info,
                                frames: Vec::new(),
                                active_gpu_frame: None,
                                decode_error: Some("No decodable APNG frames".to_string()),
                            }),
                            Err(err) => Some(ApngFrameCache {
                                tab_id,
                                render_revision: render_rev,
                                info,
                                frames: Vec::new(),
                                active_gpu_frame: None,
                                decode_error: Some(err.to_string()),
                            }),
                        }
                    })
                };
                self.apng_cache = apng_decoded;

                // Clamp apng_frame_index / stop playback if no longer APNG
                let frame_count = self.apng_cache.as_ref().map_or(0, |c| c.frames.len());
                self.store.update(cx, |store, _| {
                    if let Some(tab) = store.active_tab_mut() {
                        if frame_count == 0 {
                            tab.apng_frame_index = 0;
                            tab.apng_playing = false;
                        } else if tab.apng_frame_index >= frame_count {
                            tab.apng_frame_index = frame_count - 1;
                        }
                    }
                });
            }
        }

        let effective_apng_idx = if is_png {
            self.apng_cache.as_ref().and_then(|c| {
                if c.frames.is_empty() {
                    None
                } else {
                    Some(raw_apng_idx.min(c.frames.len() - 1))
                }
            })
        } else {
            None
        };

        // 3a. Maintain strictly ONE active GPU texture for the displayed APNG frame and
        //     immediately evict the previous frame via `window.drop_image` outside paint.
        if is_png {
            if let Some(cache) = self.apng_cache.as_mut() {
                if let Some(old_img) = sync_active_apng_gpu_slot(
                    &mut cache.active_gpu_frame,
                    effective_apng_idx,
                    &cache.frames,
                ) {
                    let _ = window.drop_image(old_img);
                }
            }

            // 3b. Cached header-only APNG forensics report per (tab.id, tab.render_revision)
            let apng_forensics_matches = self
                .apng_forensics_cache
                .as_ref()
                .is_some_and(|(id, rev, _)| *id == tab_id && *rev == render_rev);
            if !apng_forensics_matches {
                let report = {
                    let store = self.store.read(cx);
                    store
                        .active_tab()
                        .and_then(|tab| apng::analyze_apng_forensics(&tab.doc))
                };
                self.apng_forensics_cache = Some((tab_id, render_rev, report));
            }
        }

        let active_apng_forensics = if is_png {
            self.apng_forensics_cache
                .as_ref()
                .filter(|(id, rev, _)| *id == tab_id && *rev == render_rev)
                .and_then(|(_, _, rep)| rep.as_ref())
        } else {
            None
        };

        // Reconcile legacy `CanvasOverlayMode::AiVisual(_)` with `tab.forensic_overlay`
        // so all 7 forensic pixel overlays flow through the single VRAM-safe cache slot.
        let active_forensic_overlay =
            resolve_active_forensic_overlay(raw_forensic_overlay, overlay_mode);
        if active_forensic_overlay.is_active() && !raw_forensic_overlay.is_active() {
            self.store.update(cx, |store, _| {
                if let Some(tab) = store.active_tab_mut() {
                    tab.forensic_overlay = active_forensic_overlay;
                }
            });
        }

        // 4. Rebuild `overlay_img` when non-forensic overlay mode, revision, tab, or APNG frame changes
        let standard_overlay_mode = if active_forensic_overlay.is_active()
            || matches!(overlay_mode, CanvasOverlayMode::AiVisual(_))
        {
            CanvasOverlayMode::Normal
        } else {
            overlay_mode
        };
        let desired_overlay_key = (
            tab_id,
            render_rev,
            standard_overlay_mode,
            match standard_overlay_mode {
                CanvasOverlayMode::Channel(_)
                | CanvasOverlayMode::BitPlane { .. }
                | CanvasOverlayMode::LsbHighlight
                | CanvasOverlayMode::SubtleDiff => effective_apng_idx,
                CanvasOverlayMode::Normal
                | CanvasOverlayMode::FilterHeatmap
                | CanvasOverlayMode::ApngOffsetPlot
                | CanvasOverlayMode::AiVisual(_) => None,
            },
        );

        let overlay_supported_for_format = is_png
            || !matches!(
                standard_overlay_mode,
                CanvasOverlayMode::FilterHeatmap
                    | CanvasOverlayMode::BitPlane { .. }
                    | CanvasOverlayMode::LsbHighlight
                    | CanvasOverlayMode::ApngOffsetPlot
            );
        let overlay_should_exist = is_overlay_active(standard_overlay_mode)
            && overlay_supported_for_format
            && (standard_overlay_mode != CanvasOverlayMode::ApngOffsetPlot
                || active_apng_forensics.is_some());

        let needs_overlay_rebuild = self.overlay_cache_key != Some(desired_overlay_key)
            || (overlay_should_exist
                && self
                    .store
                    .read(cx)
                    .active_tab()
                    .is_some_and(|t| t.overlay_img.is_none()));

        if needs_overlay_rebuild {
            let apng_frame_buf = effective_apng_idx
                .and_then(|idx| self.apng_cache.as_ref()?.frames.get(idx))
                .map(|(buf, _, _, _)| buf);

            let mut next_overlay_size: Option<(u32, u32)> = None;
            self.store.update(cx, |store, _| {
                if let Some(tab) = store.active_tab_mut() {
                    let cached_ai_report = tab
                        .ai_detect_cache
                        .as_ref()
                        .filter(|c| c.has_decoded_image)
                        .map(|c| &c.report);
                    let built = if is_overlay_active(standard_overlay_mode) {
                        build_overlay_image(
                            standard_overlay_mode,
                            tab.source_format,
                            tab.raw_source_bytes.as_deref(),
                            &tab.doc,
                            tab.mod_decode.as_ref(),
                            apng_frame_buf,
                            active_apng_forensics,
                            cached_ai_report,
                        )
                    } else {
                        None
                    };
                    match built {
                        Some((img, sz)) => {
                            tab.replace_overlay_img(Some(img));
                            next_overlay_size = Some(sz);
                        }
                        None => {
                            tab.replace_overlay_img(None);
                            next_overlay_size = None;
                        }
                    }
                }
            });
            self.overlay_img_size = next_overlay_size;
            self.overlay_cache_key = Some(desired_overlay_key);
        }

        // 5. Rebuild `hover_img` whenever `hover_preview` or `render_revision` changes
        let desired_hover_key = (tab_id, render_rev, hover_rev);
        let needs_hover_rebuild = self.hover_cache_key != Some(desired_hover_key)
            || self.store.read(cx).active_tab().is_some_and(|t| {
                t.needs_hover_refresh()
                    || (t.hover_preview.is_active()
                        && t.hover_img.is_none()
                        && self.hover_decode_error.is_none())
            });

        if needs_hover_rebuild {
            let apng_frame_buf = effective_apng_idx
                .and_then(|idx| self.apng_cache.as_ref()?.frames.get(idx))
                .map(|(buf, _, _, _)| buf);

            let mut built_hover: Option<HoverPreviewBuild> = None;
            self.store.update(cx, |store, _| {
                if let Some(tab) = store.active_tab_mut() {
                    let mut result =
                        build_hover_preview_image(tab, apng_frame_buf, active_apng_forensics);
                    tab.replace_hover_img(result.image.take());
                    tab.cached_hover_revision = tab.hover_revision;
                    built_hover = Some(result);
                }
            });
            if let Some(built) = built_hover {
                self.hover_img_size = built.image_size;
                self.hover_order_notes = built.order_notes;
                self.hover_partial_rows = built.partial_rows;
                self.hover_decode_error = built.decode_error;
            } else {
                self.hover_img_size = None;
                self.hover_order_notes.clear();
                self.hover_partial_rows = None;
                self.hover_decode_error = None;
            }
            self.hover_cache_key = Some(desired_hover_key);
        }

        // 5b. Cached smart PNG repair diagnosis per (tab.id, tab.render_revision) (PNG only)
        if !is_png {
            self.repair_diag_cache = None;
        } else {
            let repair_diag_matches = self
                .repair_diag_cache
                .as_ref()
                .is_some_and(|(id, rev, _)| *id == tab_id && *rev == render_rev);
            if !repair_diag_matches {
                let diag = {
                    let store = self.store.read(cx);
                    store
                        .active_tab()
                        .map(|tab| diagnose_png_repair(effective_raw_source_bytes(tab), &tab.doc))
                };
                self.repair_diag_cache = diag.map(|d| (tab_id, render_rev, d));
            }
        }

        // 5c. Cached high-res streaming live dimension alignment renderer (VRAM-safe, PNG only)
        if let Some(align) = live_align.filter(|_| is_png) {
            let stream_matches = self
                .align_stream_cache
                .as_ref()
                .is_some_and(|(id, rev, _)| *id == tab_id && *rev == render_rev);
            if !stream_matches {
                let stream_opt = {
                    let store = self.store.read(cx);
                    store
                        .active_tab()
                        .and_then(|tab| repair::decompress_idat_for_repair(&tab.doc).ok())
                };
                self.align_stream_cache = Some((tab_id, render_rev, stream_opt));
            }

            let stream_len = self
                .align_stream_cache
                .as_ref()
                .filter(|(id, rev, _)| *id == tab_id && *rev == render_rev)
                .and_then(|(_, _, s)| s.as_ref())
                .map(|s| s.raw_bytes.len());
            if align.actual_idat_bytes.is_none() {
                if let Some(actual_len) = stream_len {
                    self.store.update(cx, |store, _| {
                        if let Some(tab) = store.active_tab_mut() {
                            if let Some(cur) = tab.live_align {
                                if cur.actual_idat_bytes.is_none() {
                                    tab.set_live_align(cur.width, cur.height, Some(actual_len));
                                }
                            }
                        }
                    });
                }
            }

            let desired_align_key = (tab_id, render_rev, align.width, align.height);
            let render_matches = self
                .align_render_cache
                .as_ref()
                .is_some_and(|(k, _, _)| *k == desired_align_key);
            if !render_matches {
                let built = self
                    .align_stream_cache
                    .as_ref()
                    .filter(|(id, rev, _)| *id == tab_id && *rev == render_rev)
                    .and_then(|(_, _, s)| s.as_ref())
                    .and_then(|stream| {
                        let store = self.store.read(cx);
                        let tab = store.active_tab()?;
                        build_live_align_preview_image(
                            stream,
                            &tab.doc,
                            align.width,
                            align.height,
                            LIVE_ALIGN_MAX_PREVIEW_DIM,
                        )
                    });

                self.clear_align_render_cache(window);
                if let Some((img, preview_sz)) = built {
                    self.align_render_cache = Some((desired_align_key, img, preview_sz));
                }
            }
        } else {
            self.clear_align_render_cache(window);
            self.align_stream_cache = None;
            if self.drag_mode.is_align_drag() {
                self.drag_mode = CanvasDragMode::None;
            }
        }

        // 5d. Cached Deep Search in-image spotlight overlay & carved hidden PNG preview (VRAM-safe)
        let (desired_stego_overlay_key, desired_stego_carved_key) = {
            let store = self.store.read(cx);
            match store.active_tab().and_then(|t| t.stego_spotlight.as_ref()) {
                Some(sp) => {
                    let ov_key = matches!(&sp.target, DeepSearchTarget::PixelRegion(_))
                        .then_some((tab_id, render_rev, sp.finding_id, sp.visual_mode));
                    let has_preview_png = matches!(
                        &sp.target,
                        DeepSearchTarget::ChunkStructure {
                            preview_png_bytes: Some(_),
                            ..
                        } | DeepSearchTarget::PixelBufferCarved {
                            preview_png_bytes: Some(_),
                            ..
                        }
                    );
                    let carved_key = (sp.show_carved_preview && has_preview_png)
                        .then_some((tab_id, render_rev, sp.finding_id));
                    (ov_key, carved_key)
                }
                None => (None, None),
            }
        };

        if let Some(ov_key) = desired_stego_overlay_key {
            let overlay_matches = self
                .stego_overlay_cache
                .as_ref()
                .is_some_and(|(k, _, _)| *k == ov_key);
            if !overlay_matches {
                let apng_frame_buf = effective_apng_idx
                    .and_then(|idx| self.apng_cache.as_ref()?.frames.get(idx))
                    .map(|(buf, _, _, _)| buf);
                let built = {
                    let store = self.store.read(cx);
                    store.active_tab().and_then(|tab| {
                        let sp = tab.stego_spotlight.as_ref()?;
                        let DeepSearchTarget::PixelRegion(ref loc) = sp.target else {
                            return None;
                        };
                        let native = if apng_frame_buf.is_some() {
                            None
                        } else {
                            tab.mod_decode
                                .as_ref()
                                .and_then(|d| d.native_samples.as_ref())
                        };
                        let base_buf = apng_frame_buf
                            .or_else(|| tab.mod_decode.as_ref().map(|d| &d.image))?;
                        let rendered = forensics::render_stego_spotlight_overlay_native(
                            base_buf,
                            native,
                            loc,
                            sp.visual_mode,
                        );
                        let sz = (rendered.width.max(1), rendered.height.max(1));
                        Some((rgba_to_render_image(&rendered), sz))
                    })
                };
                self.clear_stego_overlay_cache(window);
                if let Some((img, sz)) = built {
                    self.stego_overlay_cache = Some((ov_key, img, sz));
                }
            }
        } else {
            self.clear_stego_overlay_cache(window);
        }

        if let Some(carved_key) = desired_stego_carved_key {
            let carved_matches = self
                .stego_carved_cache
                .as_ref()
                .is_some_and(|(k, _, _)| *k == carved_key);
            if !carved_matches {
                let built = {
                    let store = self.store.read(cx);
                    store.active_tab().and_then(|tab| {
                        let sp = tab.stego_spotlight.as_ref()?;
                        let bytes = match &sp.target {
                            DeepSearchTarget::ChunkStructure {
                                preview_png_bytes: Some(b),
                                ..
                            }
                            | DeepSearchTarget::PixelBufferCarved {
                                preview_png_bytes: Some(b),
                                ..
                            } => b.as_slice(),
                            _ => return None,
                        };
                        build_stego_carved_preview_image(bytes)
                    })
                };
                self.clear_stego_carved_cache(window);
                if let Some((img, sz)) = built {
                    self.stego_carved_cache = Some((carved_key, img, sz));
                }
            }
        } else {
            self.clear_stego_carved_cache(window);
        }

        // 5e. Synchronize live CompareSimilaritySummary & aligned DiffHeatmap for mismatched dimensions
        let compare_sync_meta = {
            let store = self.store.read(cx);
            let lang = store.prefs.lang;
            store.active_tab().map(|tab| {
                let compare_active = tab.compare_external.is_some()
                    || matches!(
                        tab.compare_mode,
                        CompareMode::Split | CompareMode::SideBySide | CompareMode::DiffHeatmap
                    );
                let ext_name = tab
                    .compare_external
                    .as_ref()
                    .map(|(name, _, _)| name.clone());
                let summary_present = tab.compare_similarity_summary.is_some();
                let dims_a = tab
                    .mod_decode
                    .as_ref()
                    .map(|d| (d.image.width, d.image.height));
                let dims_b = tab
                    .compare_external
                    .as_ref()
                    .map(|(_, b, _)| (b.width, b.height))
                    .or_else(|| {
                        tab.orig_decode
                            .as_ref()
                            .map(|d| (d.image.width, d.image.height))
                    });
                (
                    lang,
                    compare_active,
                    tab.compare_mode,
                    tab.similarity_align_mode,
                    ext_name,
                    summary_present,
                    dims_a,
                    dims_b,
                )
            })
        };

        if let Some((
            lang,
            compare_active,
            compare_mode,
            align_mode,
            ext_name,
            summary_present,
            dims_a,
            dims_b,
        )) = compare_sync_meta
        {
            if compare_active {
                let desired_sim_key = (
                    tab_id,
                    render_rev,
                    align_mode,
                    ext_name.is_some(),
                    ext_name.clone(),
                );
                let same_pair_stale_rev = self.similarity_sync_key.as_ref().is_some_and(
                    |(prev_tab, prev_rev, prev_mode, prev_has_ext, prev_ext)| {
                        *prev_tab == tab_id
                            && *prev_has_ext == ext_name.is_some()
                            && *prev_ext == ext_name
                            && (*prev_rev != render_rev || *prev_mode != align_mode)
                    },
                );
                if !summary_present || same_pair_stale_rev {
                    let computed = {
                        let store = self.store.read(cx);
                        store.active_tab().and_then(|tab| {
                            let a = &tab.mod_decode.as_ref()?.image;
                            let (name_b, b) = match tab.compare_external.as_ref() {
                                Some((name, buf, _)) => (name.clone(), buf),
                                None => (
                                    tr(lang, "原图", "Original").to_string(),
                                    &tab.orig_decode.as_ref()?.image,
                                ),
                            };
                            let report = compute_image_similarity(a, b, tab.similarity_align_mode);
                            Some(CompareSimilaritySummary::from_report(name_b, &report))
                        })
                    };
                    if let Some(summary) = computed {
                        self.store.update(cx, |store, _| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.compare_similarity_summary = Some(summary);
                            }
                        });
                        self.similarity_sync_key = Some(desired_sim_key);
                    }
                } else {
                    self.similarity_sync_key = Some(desired_sim_key);
                }
            }

            let desired_aligned_diff_key = match (compare_mode, dims_a, dims_b) {
                (CompareMode::DiffHeatmap, Some(da), Some(db)) if da != db => {
                    Some((tab_id, render_rev, align_mode, da, db))
                }
                _ => None,
            };

            if let Some(diff_key) = desired_aligned_diff_key {
                let diff_matches = self
                    .aligned_diff_cache
                    .as_ref()
                    .is_some_and(|(k, _, _)| *k == diff_key);
                if !diff_matches {
                    let built = {
                        let store = self.store.read(cx);
                        store.active_tab().and_then(|tab| {
                            let a = &tab.mod_decode.as_ref()?.image;
                            let b = tab
                                .compare_external
                                .as_ref()
                                .map(|(_, buf, _)| buf)
                                .or_else(|| tab.orig_decode.as_ref().map(|d| &d.image))?;
                            let diff_buf =
                                build_aligned_diff_heatmap(a, b, tab.similarity_align_mode);
                            let sz = (diff_buf.width.max(1), diff_buf.height.max(1));
                            Some((rgba_to_render_image(&diff_buf), sz))
                        })
                    };
                    self.clear_aligned_diff_cache(window);
                    if let Some((img, sz)) = built {
                        self.aligned_diff_cache = Some((diff_key, img, sz));
                    }
                }
            } else {
                self.clear_aligned_diff_cache(window);
            }
        }

        // 5f. Synchronize VRAM-safe forensic pixel overlay GPU texture for all 7 active modes
        //     (`NeuralLocal`, `Ela`, `BlockGrid`, `CopyMove`, `PatchHeatmap`, `NoiseResidual`, `FftSpectrum`).
        let desired_forensic_key = active_forensic_overlay.is_active().then(|| {
            let store = self.store.read(cx);
            let ensemble = store
                .active_tab()
                .and_then(|tab| tab.authenticity_cache.as_ref())
                .and_then(|cache| cache.report.neural_ensemble.as_ref());
            forensic_overlay_cache_key(
                tab_id,
                content_rev,
                active_forensic_overlay,
                ela_quality,
                ela_scale,
                ensemble,
            )
        });
        if let Some(old_img) = sync_forensic_overlay_gpu_slot(
            &mut self.forensic_overlay_cache,
            desired_forensic_key,
            || {
                let mut rendered: Option<RgbaImageBuffer> = None;
                self.store.update(cx, |store, _| {
                    rendered = store.active_forensic_overlay_rgba();
                });
                rendered
            },
        ) {
            let _ = window.drop_image(old_img);
        }

        // 6. CRITICAL: Drain all queued stale GPU textures on the active window to prevent VRAM leaks
        self.store.update(cx, |store, _| {
            if let Some(tab) = store.active_tab_mut() {
                tab.drain_stale_images(window);
            }
        });
    }

    fn sync_apng_playback(&mut self, cx: &mut Context<Self>) {
        let playback_state = {
            let store = self.store.read(cx);
            store.active_tab().and_then(|tab| {
                if !tab.is_png() {
                    return None;
                }
                let frame_count = self
                    .apng_cache
                    .as_ref()
                    .filter(|c| c.tab_id == tab.id && c.render_revision == tab.render_revision)
                    .map_or(0, |c| c.frames.len());
                Some((tab.id, tab.render_revision, tab.apng_playing, frame_count))
            })
        };

        match playback_state {
            Some((tab_id, render_rev, true, frame_count)) if frame_count > 1 => {
                let desired_key = (tab_id, render_rev, frame_count);
                if self.apng_task.is_none() || self.apng_playback_key != Some(desired_key) {
                    self.start_apng_playback(tab_id, render_rev, frame_count, cx);
                }
            }
            _ => {
                if self.apng_task.is_some() || self.apng_playback_key.is_some() {
                    self.apng_task = None;
                    self.apng_playback_key = None;
                }
            }
        }
    }

    fn start_apng_playback(
        &mut self,
        tab_id: u64,
        render_rev: u64,
        expected_frame_count: usize,
        cx: &mut Context<Self>,
    ) {
        self.apng_playback_key = Some((tab_id, render_rev, expected_frame_count));
        self.apng_task = Some(cx.spawn(async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let mut loops_completed: u32 = 0;
            loop {
                let wait_ms = match this.update(cx, |view, cx| {
                    let store = view.store.read(cx);
                    let tab = store.active_tab()?;
                    if tab.id != tab_id || tab.render_revision != render_rev || !tab.apng_playing {
                        return None;
                    }
                    let cache = view.apng_cache.as_ref()?;
                    if cache.tab_id != tab_id
                        || cache.render_revision != render_rev
                        || cache.frames.len() != expected_frame_count
                        || cache.frames.len() <= 1
                    {
                        return None;
                    }
                    let idx = tab.apng_frame_index.min(cache.frames.len() - 1);
                    let delay_ms = cache.frames[idx].1;
                    // Clamp 0ms APNG delays to 16ms (~60fps) to avoid busy spinning
                    Some(delay_ms.max(16) as u64)
                }) {
                    Ok(Some(ms)) => ms,
                    _ => break,
                };

                cx.background_executor()
                    .timer(Duration::from_millis(wait_ms))
                    .await;

                let keep_going = this
                    .update(cx, |view, cx| {
                        let Some(cache) = view.apng_cache.as_ref() else {
                            return false;
                        };
                        if cache.tab_id != tab_id
                            || cache.render_revision != render_rev
                            || cache.frames.len() != expected_frame_count
                            || cache.frames.len() <= 1
                        {
                            return false;
                        }
                        let frame_count = cache.frames.len();
                        let num_plays = cache.info.num_plays;

                        let mut cont = true;
                        view.store.update(cx, |store, cx| {
                            let Some(tab) = store.active_tab_mut() else {
                                cont = false;
                                return;
                            };
                            if tab.id != tab_id
                                || tab.render_revision != render_rev
                                || !tab.apng_playing
                            {
                                cont = false;
                                return;
                            }
                            let next_idx = tab.apng_frame_index + 1;
                            if next_idx >= frame_count {
                                loops_completed = loops_completed.saturating_add(1);
                                if num_plays > 0 && loops_completed >= num_plays {
                                    tab.apng_frame_index = frame_count - 1;
                                    tab.apng_playing = false;
                                    cont = false;
                                } else {
                                    tab.apng_frame_index = 0;
                                }
                            } else {
                                tab.apng_frame_index = next_idx;
                            }
                            cx.notify();
                        });
                        cont
                    })
                    .unwrap_or_default();

                if !keep_going {
                    break;
                }
            }
        }));
    }

    // -----------------------------------------------------------------------
    // Direct Manipulation & Interaction Handlers
    // -----------------------------------------------------------------------

    fn open_dropped_paths_on_canvas(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if paths.is_empty() {
            return;
        }

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let mut opened_titles: Vec<String> = Vec::new();
            let mut rescued_files: Vec<(String, usize)> = Vec::new();
            let mut last_error: Option<String> = None;

            for path in paths {
                if !path.is_file() {
                    continue;
                }
                let file_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("image")
                    .to_string();

                let bytes = match std::fs::read(&path) {
                    Ok(b) => b,
                    Err(err) => {
                        last_error = Some(match lang {
                            Lang::Zh => format!("无法读取 {file_name}：{err}"),
                            Lang::En => format!("Could not read {file_name}: {err}"),
                        });
                        continue;
                    }
                };

                match store.open_any_image_bytes(file_name.clone(), Some(path.clone()), &bytes) {
                    Ok(_) => opened_titles.push(file_name),
                    Err(orig_err) => {
                        let maybe_damaged_png =
                            detect_image_format(&bytes, Some(&path)) == ImageSourceFormat::Png
                                || bytes.starts_with(b"\x89PNG\r\n\x1a\n")
                                || bytes.windows(4).take(1024).any(|w| w == b"\x89PNG");
                        if maybe_damaged_png {
                            if let Ok((recovered_doc, actions)) =
                                repair::repair_raw_file_bytes(&bytes)
                            {
                                let idx = store.open_document(
                                    file_name.clone(),
                                    Some(path),
                                    false,
                                    recovered_doc,
                                );
                                if let Some(tab) = store.tabs.get_mut(idx) {
                                    tab.raw_source_bytes = Some(bytes);
                                }
                                rescued_files.push((file_name, actions.len()));
                                continue;
                            }
                        }
                        last_error = Some(match lang {
                            Lang::Zh => format!("无法打开 {file_name}：{orig_err}"),
                            Lang::En => format!("Could not open {file_name}: {orig_err}"),
                        });
                    }
                }
            }

            if !rescued_files.is_empty() {
                let msg = if rescued_files.len() == 1 {
                    let (name, count) = &rescued_files[0];
                    match lang {
                        Lang::Zh => format!("已修复并打开 {name}（{count} 项结构修复）"),
                        Lang::En => format!("Recovered and opened {name} ({count} structural fixes)"),
                    }
                } else {
                    let n = rescued_files.len();
                    match lang {
                        Lang::Zh => format!("已修复并打开 {n} 个受损 PNG 文件"),
                        Lang::En => format!("Recovered and opened {n} damaged PNG files"),
                    }
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
            } else if !opened_titles.is_empty() {
                let msg = if opened_titles.len() == 1 {
                    let name = &opened_titles[0];
                    match lang {
                        Lang::Zh => format!("已打开：{name}"),
                        Lang::En => format!("Opened: {name}"),
                    }
                } else {
                    let n = opened_titles.len();
                    match lang {
                        Lang::Zh => format!("已打开 {n} 个图片文件"),
                        Lang::En => format!("Opened {n} image files"),
                    }
                };
                store.prefs.show_toast(ToastLevel::Success, msg);
            } else if let Some(err) = last_error {
                store.prefs.show_toast(ToastLevel::Warning, err);
            }

            cx.notify();
        });
    }

    fn load_external_compare_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let filename = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("compare.png")
            .to_string();

        let loaded = std::fs::read(&path)
            .map_err(|e| e.to_string())
            .and_then(|bytes| AppStore::decode_comparison_image_bytes(&bytes));

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            match loaded {
                Ok(buf) => {
                    let render_img = rgba_to_render_image(&buf);
                    if let Some(tab) = store.active_tab_mut() {
                        tab.set_compare_external(Some((filename.clone(), buf, render_img)));
                        tab.compare_similarity_summary = None;
                        tab.compare_mode = CompareMode::Split;
                        tab.hold_original = false;
                        tab.clear_stego_spotlight();
                    }
                    let msg = match lang {
                        Lang::Zh => format!("已加载对比图：{filename}（已切至分屏对比）"),
                        Lang::En => format!("Loaded compare image: {filename} (Split view)"),
                    };
                    store.prefs.show_toast(ToastLevel::Success, msg);
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => format!("无法加载对比图片 {filename}：{err}"),
                        Lang::En => format!("Failed to load compare image {filename}: {err}"),
                    };
                    store.prefs.show_toast(ToastLevel::Warning, msg);
                }
            }
            cx.notify();
        });
    }

    fn update_split_from_x(&mut self, x: Pixels, geom: ViewportGeometry, cx: &mut Context<Self>) {
        let span = (geom.split_span_right - geom.split_span_left).max(1.0);
        let ratio = ((f32::from(x) - geom.split_span_left) / span).clamp(0.02, 0.98);
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if (tab.split_ratio - ratio).abs() > 0.0005 {
                    tab.set_split_ratio(ratio);
                    cx.notify();
                }
            }
        });
    }

    fn update_pan_from_pos(&mut self, pos: Point<Pixels>, cx: &mut Context<Self>) {
        let dx = f32::from(pos.x - self.drag_start_pos.x);
        let dy = f32::from(pos.y - self.drag_start_pos.y);
        let next_x = self.drag_start_pan.0 + dx;
        let next_y = self.drag_start_pan.1 + dy;
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if (tab.pan_x - next_x).abs() > 0.25 || (tab.pan_y - next_y).abs() > 0.25 {
                    tab.pan_x = next_x;
                    tab.pan_y = next_y;
                    cx.notify();
                }
            }
        });
    }

    fn update_align_drag(
        &mut self,
        pos: Point<Pixels>,
        shift_fine: bool,
        cx: &mut Context<Self>,
    ) {
        let Some((next_w, next_h)) = compute_align_drag_dims(self.drag_mode, pos, shift_fine)
        else {
            return;
        };
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let changed = tab
                    .live_align
                    .is_some_and(|cur| cur.width != next_w || cur.height != next_h);
                if changed {
                    tab.set_live_align(next_w, next_h, None);
                    cx.notify();
                }
            }
        });
    }

    fn update_pixel_sample_at(
        &mut self,
        pos: Point<Pixels>,
        geom: ViewportGeometry,
        cx: &mut Context<Self>,
    ) {
        let sampled_coords = pick_image_pixel(pos, geom);
        let apng_frame_rgba = self.store.read(cx).active_tab().and_then(|tab| {
            let cache = self.apng_cache.as_ref().filter(|c| c.tab_id == tab.id)?;
            if cache.frames.is_empty() {
                return None;
            }
            let idx = tab.apng_frame_index.min(cache.frames.len() - 1);
            let (px_x, px_y) = sampled_coords?;
            cache.frames[idx].0.get_pixel(px_x, px_y)
        });

        self.store.update(cx, |store, cx| {
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let effective_overlay = tab.hover_preview.effective_overlay(tab.overlay_mode);
            let is_holding = tab.hold_original || tab.compare_mode == CompareMode::HoldOriginal;
            let live_align_suppresses_pixel =
                tab.live_align.is_some() && !tab.hover_preview.is_active() && !is_holding;
            let stego_carved_suppresses_pixel = !tab.hover_preview.is_active()
                && !is_holding
                && tab.live_align.is_none()
                && tab.stego_spotlight.as_ref().is_some_and(|sp| {
                    sp.show_carved_preview
                        && matches!(
                            &sp.target,
                            DeepSearchTarget::ChunkStructure {
                                preview_png_bytes: Some(_),
                                ..
                            } | DeepSearchTarget::PixelBufferCarved {
                                preview_png_bytes: Some(_),
                                ..
                            }
                        )
                });
            let active_forensic =
                resolve_active_forensic_overlay(tab.forensic_overlay, effective_overlay);
            let next_sample = if overlay_suppresses_pixel_inspector(effective_overlay)
                || active_forensic == ForensicCanvasOverlay::FftSpectrum
                || live_align_suppresses_pixel
                || stego_carved_suppresses_pixel
            {
                None
            } else {
                sampled_coords.and_then(|(x, y)| {
                    let mod_dec = tab.mod_decode.as_ref()?;
                    let mut sample = inspect_pixel(mod_dec, x, y)?;
                    if let Some(frame_rgba) = apng_frame_rgba {
                        sample.rgba = frame_rgba;
                    }
                    Some(sample)
                })
            };

            if tab.pixel_sample != next_sample {
                tab.pixel_sample = next_sample;
                cx.notify();
            }
        });
    }

    fn handle_stage_mouse_down(
        &mut self,
        ev: &MouseDownEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if ev.click_count >= 2 {
            self.drag_mode = CanvasDragMode::None;
            self.store.update(cx, |store, cx| {
                if let Some(tab) = store.active_tab_mut() {
                    tab.reset_view();
                    cx.notify();
                }
            });
            return;
        }

        let geom = self.last_geom.get();
        if geom.is_split && (f32::from(ev.position.x) - geom.split_x).abs() <= 20.0 {
            self.drag_mode = CanvasDragMode::SplitDivider;
            self.update_split_from_x(ev.position.x, geom, cx);
            cx.notify();
            return;
        }

        let current_pan = self
            .store
            .read(cx)
            .active_tab()
            .map(|t| (t.pan_x, t.pan_y))
            .unwrap_or((0.0, 0.0));
        self.drag_mode = CanvasDragMode::Pan;
        self.drag_start_pos = ev.position;
        self.drag_start_pan = current_pan;
        cx.notify();
    }

    fn handle_stage_mouse_move(
        &mut self,
        ev: &MouseMoveEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let geom = self.last_geom.get();
        let near_split = geom.is_split && (f32::from(ev.position.x) - geom.split_x).abs() <= 16.0;
        if self.hovering_split != near_split {
            self.hovering_split = near_split;
            cx.notify();
        }

        if ev.pressed_button == Some(MouseButton::Left) {
            match self.drag_mode {
                CanvasDragMode::SplitDivider => {
                    self.update_split_from_x(ev.position.x, geom, cx);
                    return;
                }
                CanvasDragMode::Pan => {
                    self.update_pan_from_pos(ev.position, cx);
                    return;
                }
                CanvasDragMode::AlignWidth { .. }
                | CanvasDragMode::AlignHeight { .. }
                | CanvasDragMode::AlignCorner { .. } => {
                    self.update_align_drag(ev.position, ev.modifiers.shift, cx);
                    return;
                }
                CanvasDragMode::None => {}
            }
        } else if self.drag_mode != CanvasDragMode::None {
            self.drag_mode = CanvasDragMode::None;
            cx.notify();
        }

        self.update_pixel_sample_at(ev.position, geom, cx);
    }

    fn handle_stage_drag_move(
        &mut self,
        ev: &DragMoveEvent<CanvasDragToken>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let geom = self.last_geom.get();
        match self.drag_mode {
            CanvasDragMode::SplitDivider => {
                self.update_split_from_x(ev.event.position.x, geom, cx);
            }
            CanvasDragMode::Pan => {
                self.update_pan_from_pos(ev.event.position, cx);
            }
            CanvasDragMode::AlignWidth { .. }
            | CanvasDragMode::AlignHeight { .. }
            | CanvasDragMode::AlignCorner { .. } => {
                self.update_align_drag(ev.event.position, ev.event.modifiers.shift, cx);
            }
            CanvasDragMode::None => {}
        }
    }

    fn handle_preset_drag_move(
        &mut self,
        ev: &DragMoveEvent<DraggedPresetBlock>,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if !self
            .store
            .read(cx)
            .active_tab()
            .is_some_and(DocumentTab::is_png)
        {
            return;
        }
        let inside = ev.bounds.contains(&ev.event.position);
        let dragged = *ev.drag(cx);
        let source_key = PRESET_SOURCE_KEY_BASE + preset_kind_key(dragged.kind);

        if inside {
            let already_active = self.store.read(cx).active_tab().is_some_and(|tab| {
                matches!(
                    &tab.hover_preview,
                    HoverPreviewEffect::DragSimulation(cur)
                        if cur.source_key == source_key
                            && cur.slot_key == CANVAS_PRESET_DROP_SLOT_KEY
                            && cur.tone == DragInsertionTone::Inject
                )
            });
            if already_active {
                return;
            }

            let (title_zh, title_en) = list_preset_blocks()
                .into_iter()
                .find(|s| s.kind == dragged.kind)
                .map(|s| (s.title_zh, s.title_en))
                .unwrap_or(("预设效果块", "Preset Block"));

            self.store.update(cx, |store, cx| {
                if let Some(tab) = store.active_tab_mut() {
                    let sim_doc = apply_preset_block_to_doc(&tab.doc, dragged.kind, None);
                    tab.set_drag_simulation(LiveDragPreview {
                        label_zh: format!("松手注入到画面：{title_zh}"),
                        label_en: format!("Release to inject into canvas: {title_en}"),
                        tone: DragInsertionTone::Inject,
                        preview_doc: sim_doc,
                        extra_disabled: Vec::new(),
                        source_key,
                        slot_key: CANVAS_PRESET_DROP_SLOT_KEY,
                    });
                    cx.notify();
                }
            });
        } else {
            let should_clear = self.store.read(cx).active_tab().is_some_and(|tab| {
                matches!(
                    &tab.hover_preview,
                    HoverPreviewEffect::DragSimulation(cur)
                        if cur.slot_key == CANVAS_PRESET_DROP_SLOT_KEY
                )
            });
            if should_clear {
                self.store.update(cx, |store, cx| {
                    if let Some(tab) = store.active_tab_mut() {
                        tab.clear_drag_simulation();
                        cx.notify();
                    }
                });
            }
        }
    }

    fn handle_preset_drop(
        &mut self,
        dragged: &DraggedPresetBlock,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        cx.stop_propagation();
        self.store.update(cx, |store, cx| {
            if !store.active_tab().is_some_and(DocumentTab::is_png) {
                store.clear_all_drag_simulations();
                cx.notify();
                return;
            }
            if let Err(err) = store.apply_preset_block_to_active(dragged.kind, None) {
                let lang = store.prefs.lang;
                let msg = match lang {
                    Lang::Zh => format!("无法注入预设块：{err}"),
                    Lang::En => format!("Could not inject preset block: {err}"),
                };
                store.prefs.show_toast(ToastLevel::Warning, msg);
            }
            store.clear_all_drag_simulations();
            cx.notify();
        });
    }

    fn handle_stage_mouse_up(
        &mut self,
        _ev: &MouseUpEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        if self.drag_mode != CanvasDragMode::None {
            self.drag_mode = CanvasDragMode::None;
            cx.notify();
        }
    }

    fn handle_stage_scroll_wheel(
        &mut self,
        ev: &ScrollWheelEvent,
        _window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let delta = ev.delta.pixel_delta(px(24.0));
        let dy = f32::from(delta.y);
        if dy.abs() < 0.01 {
            return;
        }

        let geom = self.last_geom.get();
        let factor = 1.0035f32.powf(dy.clamp(-180.0, 180.0));

        self.store.update(cx, |store, cx| {
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let old_scale = if geom.effective_scale > 0.01 {
                geom.effective_scale
            } else {
                tab.zoom.clamp(0.1, 32.0)
            };
            let new_scale = (old_scale * factor).clamp(0.1, 32.0);
            if (new_scale - old_scale).abs() < 1e-4 {
                return;
            }
            let ratio = new_scale / old_scale;

            if !geom.is_side_by_side && f32::from(geom.stage_bounds.size.width) > 1.0 {
                // Anchor zoom smoothly around cursor position relative to stage optical center
                let mx = f32::from(ev.position.x) - geom.origin_cx;
                let my = f32::from(ev.position.y) - geom.origin_cy;
                tab.pan_x = mx - (mx - tab.pan_x) * ratio;
                tab.pan_y = my - (my - tab.pan_y) * ratio;
            } else {
                tab.pan_x *= ratio;
                tab.pan_y *= ratio;
            }

            tab.set_zoom(new_scale);
            cx.notify();
        });
    }

    fn step_zoom(&mut self, factor: f32, cx: &mut Context<Self>) {
        let geom = self.last_geom.get();
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                let base = if geom.effective_scale > 0.01 {
                    geom.effective_scale
                } else {
                    tab.zoom
                };
                let next = (base * factor).clamp(0.1, 32.0);
                let ratio = next / base.max(0.01);
                tab.pan_x *= ratio;
                tab.pan_y *= ratio;
                tab.set_zoom(next);
                cx.notify();
            }
        });
    }

    fn reorder_apng_frame(&mut self, from_idx: usize, to_idx: usize, cx: &mut Context<Self>) {
        if from_idx == to_idx {
            return;
        }
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let mut next_doc = tab.doc.clone();
            match apng::reorder_apng_frames(&mut next_doc, from_idx, to_idx) {
                Ok(()) => {
                    let edit_label = match lang {
                        Lang::Zh => format!("重排 APNG 帧 #{} → #{}", from_idx + 1, to_idx + 1),
                        Lang::En => {
                            format!("Reorder APNG frame #{} → #{}", from_idx + 1, to_idx + 1)
                        }
                    };
                    tab.push_edit(edit_label, next_doc);
                    tab.apng_frame_index = to_idx;
                    let toast_msg = match lang {
                        Lang::Zh => format!(
                            "已将帧 #{} 移至 #{}（自动重排序列号与 CRC）",
                            from_idx + 1,
                            to_idx + 1
                        ),
                        Lang::En => format!(
                            "Moved frame #{} to #{} (sequence numbers & CRCs updated)",
                            from_idx + 1,
                            to_idx + 1
                        ),
                    };
                    store.prefs.show_toast(ToastLevel::Success, toast_msg);
                }
                Err(err) => {
                    let toast_msg = match lang {
                        Lang::Zh => format!("APNG 帧重排失败：{err}"),
                        Lang::En => format!("APNG frame reorder failed: {err}"),
                    };
                    store.prefs.show_toast(ToastLevel::Warning, toast_msg);
                }
            }
            cx.notify();
        });
    }

    fn run_one_click_repair(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            if !tab.is_png() {
                return;
            }

            let old_dims = tab.doc.parse_ihdr().map(|i| (i.width, i.height));
            let orig_dims = tab
                .orig_decode
                .as_ref()
                .map(|d| (d.ihdr.width, d.ihdr.height));

            match auto_repair_png(effective_raw_source_bytes(tab), &tab.doc) {
                Ok(result) => {
                    if result.repaired_doc == tab.doc && result.actions.is_empty() {
                        let (level, msg) = if result.remaining_errors == 0 {
                            (
                                ToastLevel::Info,
                                tr(lang, "当前 PNG 结构完整，无需修复", "PNG is already healthy")
                                    .to_string(),
                            )
                        } else {
                            (
                                ToastLevel::Warning,
                                tr(
                                    lang,
                                    "自动修复未能解决当前问题，可前往「修复工坊」手动排查",
                                    "Auto-repair could not resolve remaining issues; try Repair Lab",
                                )
                                .to_string(),
                            )
                        };
                        store.prefs.show_toast(level, msg);
                        cx.notify();
                        return;
                    }

                    let new_dims = result.repaired_doc.parse_ihdr().map(|i| (i.width, i.height));
                    let dims_changed = old_dims != new_dims || orig_dims != new_dims;

                    let edit_label = tr(lang, "一键智能修复", "Auto Repair PNG").to_string();
                    tab.push_edit(edit_label, result.repaired_doc);
                    tab.compare_mode = if dims_changed {
                        CompareMode::SingleModified
                    } else {
                        CompareMode::Split
                    };
                    tab.hold_original = false;
                    tab.clear_hover_preview();
                    tab.reset_view();

                    let summary = format_repair_toast_summary(
                        old_dims,
                        new_dims,
                        &result.actions,
                        result.remaining_errors,
                        lang,
                    );
                    let level = if result.remaining_errors == 0 {
                        ToastLevel::Success
                    } else {
                        ToastLevel::Warning
                    };
                    store.prefs.show_toast(level, summary);
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => {
                            format!("一键智能修复失败：{err}（可前往「修复工坊」手动调整）")
                        }
                        Lang::En => {
                            format!("One-Click Repair failed: {err} (inspect in Repair Lab)")
                        }
                    };
                    store.prefs.show_toast(ToastLevel::Warning, msg);
                }
            }
            cx.notify();
        });
    }

    // -----------------------------------------------------------------------
    // V2 Floating UI Builders
    // -----------------------------------------------------------------------

    fn render_top_left_metadata_capsule(
        &self,
        meta_text: String,
        muted_chunk_count: usize,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {

        let muted_pill = (muted_chunk_count > 0).then(|| {
            let label = match lang {
                Lang::Zh => format!("已静音 {muted_chunk_count} 块 · 恢复"),
                Lang::En => format!("{muted_chunk_count} muted · Restore"),
            };
            let hover_bg = theme.warning.opacity(if theme.is_dark { 0.28 } else { 0.16 });
            let border_col = theme.warning.opacity(if theme.is_dark { 0.50 } else { 0.38 });

            div()
                .id("canvas-muted-chunks-chip")
                .flex()
                .items_center()
                .gap(px(5.0))
                .px(px(9.0))
                .py(px(5.0))
                .rounded(px(10.0))
                .bg(theme.warning_soft.opacity(if theme.is_dark { 0.92 } else { 0.96 }))
                .border_1()
                .border_color(border_col)
                .shadow(theme.chip_shadow())
                .font(ui_font_semibold())
                .text_size(px(11.5))
                .line_height(px(15.0))
                .text_color(theme.warning)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            tab.clear_muted_chunks();
                            let msg = tr(
                                lang,
                                "已恢复全部静音数据块",
                                "Restored all muted chunks",
                            );
                            store.prefs.show_toast(ToastLevel::Info, msg);
                            cx.notify();
                        }
                    });
                }))
                .child(icon(IconName::EyeOff, 12.0, theme.warning))
                .child(label)
        });

        div()
            .absolute()
            .top(px(14.0))
            .left(px(16.0))
            .flex()
            .items_center()
            .gap(px(8.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .px(px(10.0))
                    .py(px(5.0))
                    .rounded(px(10.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.90 } else { 0.94 }))
                    .border_1()
                    .border_color(theme.border)
                    .shadow(theme.chip_shadow())
                    .font(mono_font())
                    .text_size(px(11.5))
                    .line_height(px(15.0))
                    .text_color(theme.text_secondary)
                    .whitespace_nowrap()
                    .child(meta_text),
            )
            .when_some(muted_pill, |el, pill| el.child(pill))
    }

    fn render_floating_repair_alert(
        &self,
        diag: &RepairDiagnosis,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let summary_text = format_repair_banner_summary(diag, lang);
        let pill_border = theme.danger.opacity(if theme.is_dark { 0.50 } else { 0.34 });

        div()
            .absolute()
            .top(px(12.0))
            .left(px(16.0))
            .right(px(16.0))
            .flex()
            .justify_center()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .max_w(px(640.0))
                    .min_w_0()
                    .pl(px(12.0))
                    .pr(px(7.0))
                    .py(px(5.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.danger_soft.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_1()
                    .border_color(pill_border)
                    .shadow(theme.floating_shadow())
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(icon(IconName::AlertTriangle, 13.0, theme.danger))
                    .child(
                        div()
                            .min_w_0()
                            .truncate()
                            .font(ui_font_semibold())
                            .text_xs()
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .child(summary_text),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .flex_shrink_0()
                            .child(
                                compact_button_with_icon(
                                    "canvas-banner-auto-repair",
                                    IconName::Sparkles,
                                    tr(lang, "一键智能修复", "One-Click Repair"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .h(px(25.0))
                                .rounded(px(RADIUS_PILL))
                                .px(px(10.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.run_one_click_repair(cx);
                                })),
                            )
                            .child(
                                compact_button(
                                    "canvas-banner-repair-lab",
                                    tr(lang, "修复详情", "Repair Details"),
                                    ButtonVariant::Secondary,
                                    false,
                                    theme,
                                )
                                .h(px(25.0))
                                .rounded(px(RADIUS_PILL))
                                .px(px(9.0))
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |store, cx| {
                                        store.jump_to_repair_studio();
                                        cx.notify();
                                    });
                                })),
                            ),
                    ),
            )
    }

    fn render_persistent_order_notes_banner(
        &self,
        notes: &[OrderEffectNote],
        partial_rows: Option<(u32, u32)>,
        muted_chunk_count: usize,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Option<Div> {
        let note = select_primary_order_note(notes)?;
        let (bg, fg) = if note.is_error {
            (theme.danger_soft, theme.danger)
        } else {
            (theme.warning_soft, theme.warning)
        };

        let (title, detail) = match lang {
            Lang::Zh => (note.title_zh.as_str(), note.detail_zh.as_str()),
            Lang::En => (note.title_en.as_str(), note.detail_en.as_str()),
        };
        let show_separate_detail =
            !detail.is_empty() && detail != title && !detail.starts_with(title);
        let heading_text = if !show_separate_detail && !detail.is_empty() {
            detail.to_string()
        } else {
            title.to_string()
        };

        let chunk_tag = note.chunk_type.map(|ct| {
            div()
                .px(px(6.0))
                .py(px(1.0))
                .rounded(px(6.0))
                .bg(theme.card_bg.opacity(0.92))
                .border_1()
                .border_color(fg.opacity(0.35))
                .font(mono_font())
                .text_xs()
                .line_height(px(14.0))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .child(ct.display_string())
        });

        let partial_pill = partial_rows.map(|(rec, total)| {
            let txt = match lang {
                Lang::Zh => format!("{rec}/{total} 行"),
                Lang::En => format!("{rec}/{total} rows"),
            };
            pill_badge(txt, theme.card_bg.opacity(0.92), theme.danger)
        });

        let unmute_btn = (muted_chunk_count > 0).then(|| {
            let hover_bg = theme.surface_hover;
            div()
                .id("canvas-order-banner-unmute")
                .flex()
                .items_center()
                .justify_center()
                .h(px(22.0))
                .px(px(8.0))
                .rounded(px(RADIUS_PILL))
                .bg(theme.card_bg)
                .border_1()
                .border_color(fg.opacity(0.40))
                .font(ui_font_semibold())
                .text_size(px(11.0))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            tab.clear_muted_chunks();
                            let msg = tr(
                                lang,
                                "已恢复全部静音数据块",
                                "Restored all muted chunks",
                            );
                            store.prefs.show_toast(ToastLevel::Info, msg);
                            cx.notify();
                        }
                    });
                }))
                .child(tr(lang, "恢复静音", "Unmute"))
        });

        let extra_count = notes.len().saturating_sub(1);
        let card_radius = if show_separate_detail {
            14.0
        } else {
            RADIUS_PILL
        };

        let card = div()
            .flex()
            .flex_col()
            .gap(px(2.5))
            .max_w(px(580.0))
            .min_w_0()
            .px(px(12.0))
            .py(px(if show_separate_detail { 6.0 } else { 5.0 }))
            .rounded(px(card_radius))
            .bg(bg.opacity(if theme.is_dark { 0.93 } else { 0.95 }))
            .border_1()
            .border_color(fg.opacity(if theme.is_dark { 0.55 } else { 0.42 }))
            .shadow(theme.floating_shadow())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .min_w_0()
                    .child(icon(IconName::AlertTriangle, 13.0, fg))
                    .when_some(chunk_tag, |el, tag| el.child(tag))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .line_height(px(16.0))
                            .text_color(fg)
                            .min_w_0()
                            .truncate()
                            .child(heading_text),
                    )
                    .when_some(partial_pill, |el, pill| el.child(pill))
                    .when(extra_count > 0, |el| {
                        el.child(pill_badge(
                            format!("+{extra_count}"),
                            theme.card_bg.opacity(0.9),
                            fg,
                        ))
                    })
                    .when_some(unmute_btn, |el, btn| el.child(btn)),
            )
            .when(show_separate_detail, |el| {
                el.child(
                    div()
                        .pl(px(19.0))
                        .font(ui_font_medium())
                        .text_xs()
                        .line_height(px(16.0))
                        .text_color(theme.text_primary)
                        .min_w_0()
                        .truncate()
                        .child(detail.to_string()),
                )
            });

        Some(
            div()
                .absolute()
                .top(px(12.0))
                .left(px(16.0))
                .right(px(16.0))
                .flex()
                .justify_center()
                .child(card),
        )
    }

    fn render_compare_mode_switcher(
        &self,
        compare_mode: CompareMode,
        hold_original: bool,
        floating_pill: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_holding = hold_original || compare_mode == CompareMode::HoldOriginal;
        let active_split = !is_holding && compare_mode == CompareMode::Split;
        let active_side = !is_holding && compare_mode == CompareMode::SideBySide;
        let active_diff = !is_holding && compare_mode == CompareMode::DiffHeatmap;

        let chip_style = |id: &'static str, label: &'static str, selected: bool, warn: bool| {
            let (bg, fg, border) = if selected {
                if warn {
                    (
                        theme.warning_soft,
                        theme.warning,
                        theme.warning.opacity(if theme.is_dark { 0.50 } else { 0.38 }),
                    )
                } else if theme.is_dark {
                    (theme.surface_hover, theme.accent_hover, theme.border_strong)
                } else {
                    (theme.card_bg, theme.accent, theme.border_subtle)
                }
            } else {
                (
                    theme.card_bg.opacity(0.0),
                    theme.text_secondary,
                    theme.border.opacity(0.0),
                )
            };
            let hover_bg = if selected {
                bg
            } else {
                theme.surface_hover
            };
            let hover_fg = if selected { fg } else { theme.text_primary };

            div()
                .id(id)
                .flex()
                .items_center()
                .justify_center()
                .h(px(24.0))
                .px(px(7.0))
                .rounded(px(6.0))
                .bg(bg)
                .border_1()
                .border_color(border)
                .when(selected && !warn, |el| el.shadow(theme.chip_shadow()))
                .font(if selected {
                    ui_font_semibold()
                } else {
                    ui_font_medium()
                })
                .text_size(px(11.5))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
                .child(label)
        };

        let track_bg = if theme.is_dark {
            theme.input_bg
        } else {
            theme.subcard_bg
        };

        let inner = div()
            .flex()
            .items_center()
            .gap(px(2.0))
            .p(px(2.0))
            .rounded(px(8.0))
            .bg(track_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .flex_shrink_0()
            .child(
                chip_style("cmp-split", tr(lang, "分屏", "Split"), active_split, false).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.clear_stego_spotlight();
                                tab.compare_mode = CompareMode::Split;
                                tab.hold_original = false;
                                cx.notify();
                            }
                        });
                    }),
                ),
            )
            .child(
                chip_style("cmp-side", tr(lang, "并排", "Side"), active_side, false).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.clear_stego_spotlight();
                                tab.compare_mode = CompareMode::SideBySide;
                                tab.hold_original = false;
                                cx.notify();
                            }
                        });
                    }),
                ),
            )
            .child(
                chip_style("cmp-diff", tr(lang, "热图", "Diff"), active_diff, false).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.clear_stego_spotlight();
                                tab.compare_mode = CompareMode::DiffHeatmap;
                                tab.hold_original = false;
                                tab.overlay_mode = CanvasOverlayMode::Normal;
                                tab.forensic_overlay = ForensicCanvasOverlay::None;
                                cx.notify();
                            }
                        });
                    }),
                ),
            )
            .child(
                chip_style("cmp-hold-orig", tr(lang, "原图", "Orig"), is_holding, true).on_click(
                    cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                if tab.compare_mode == CompareMode::HoldOriginal {
                                    tab.compare_mode = CompareMode::Split;
                                    tab.hold_original = false;
                                } else {
                                    tab.hold_original = !tab.hold_original;
                                }
                                cx.notify();
                            }
                        });
                    }),
                ),
            );

        if floating_pill {
            floating_pill_bar(theme)
                .px(px(6.0))
                .py(px(4.0))
                .rounded(px(12.0))
                .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(inner)
        } else {
            inner
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_floating_bottom_bar(
        &self,
        is_png: bool,
        can_undo: bool,
        can_redo: bool,
        compare_mode: CompareMode,
        hold_original: bool,
        overlay_mode: CanvasOverlayMode,
        forensic_overlay: ForensicCanvasOverlay,
        live_align_rendering: bool,
        fit_to_view: bool,
        effective_scale: f32,
        pixel_sample: Option<PixelInspectorSample>,
        external_name: Option<String>,
        stage_w: f32,
        inline_compare_modes: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let is_holding = hold_original || compare_mode == CompareMode::HoldOriginal;
        let is_comparing = is_holding
            || matches!(
                compare_mode,
                CompareMode::Split | CompareMode::SideBySide | CompareMode::HoldOriginal
            );
        let is_diff = !is_holding && compare_mode == CompareMode::DiffHeatmap;
        let is_normal_overlay = matches!(
            overlay_mode,
            CanvasOverlayMode::Normal | CanvasOverlayMode::Channel(ChannelView::Rgba)
        );
        let is_bits_mode = matches!(
            overlay_mode,
            CanvasOverlayMode::BitPlane { .. } | CanvasOverlayMode::LsbHighlight
        );

        let ghost_hover = theme.surface_hover;
        let primary_fg = theme.text_primary;

        // 1. Undo / Redo ghost buttons (28x28)
        let undo_fg = if can_undo {
            theme.text_secondary
        } else {
            theme.text_muted.opacity(0.38)
        };
        let mut undo_btn = div()
            .id("bar-undo")
            .group("bar-undo")
            .flex()
            .items_center()
            .justify_center()
            .size(px(28.0))
            .rounded(px(8.0))
            .flex_shrink_0()
            .child(if can_undo {
                icon(IconName::Undo, 14.0, undo_fg)
                    .group_hover("bar-undo", move |s| s.text_color(primary_fg))
            } else {
                icon(IconName::Undo, 14.0, undo_fg)
            });
        if can_undo {
            undo_btn = undo_btn
                .cursor_pointer()
                .hover(move |s| s.bg(ghost_hover))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            if let Some(lbl) = tab.undo() {
                                let msg = match lang {
                                    Lang::Zh => format!("已撤销：{lbl}"),
                                    Lang::En => format!("Undid: {lbl}"),
                                };
                                store.prefs.show_toast(ToastLevel::Info, msg);
                                cx.notify();
                            }
                        }
                    });
                }));
        }

        let redo_fg = if can_redo {
            theme.text_secondary
        } else {
            theme.text_muted.opacity(0.38)
        };
        let mut redo_btn = div()
            .id("bar-redo")
            .group("bar-redo")
            .flex()
            .items_center()
            .justify_center()
            .size(px(28.0))
            .rounded(px(8.0))
            .flex_shrink_0()
            .child(if can_redo {
                icon(IconName::Redo, 14.0, redo_fg)
                    .group_hover("bar-redo", move |s| s.text_color(primary_fg))
            } else {
                icon(IconName::Redo, 14.0, redo_fg)
            });
        if can_redo {
            redo_btn = redo_btn
                .cursor_pointer()
                .hover(move |s| s.bg(ghost_hover))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            if let Some(lbl) = tab.redo() {
                                let msg = match lang {
                                    Lang::Zh => format!("已重做：{lbl}"),
                                    Lang::En => format!("Redid: {lbl}"),
                                };
                                store.prefs.show_toast(ToastLevel::Info, msg);
                                cx.notify();
                            }
                        }
                    });
                }));
        }

        let history_cluster = div()
            .flex()
            .items_center()
            .gap(px(2.0))
            .flex_shrink_0()
            .child(undo_btn)
            .child(redo_btn);

        // 2. Compare toggle (Split <-> SingleModified) + optional inline mode switcher
        let (cmp_bg, cmp_fg, cmp_border, cmp_hover) = if is_comparing {
            (
                theme.accent_soft,
                theme.accent,
                theme.accent_border,
                theme.accent.opacity(if theme.is_dark { 0.24 } else { 0.14 }),
            )
        } else {
            (
                theme.card_bg.opacity(0.0),
                theme.text_secondary,
                theme.border.opacity(0.0),
                theme.surface_hover,
            )
        };

        let compare_toggle = div()
            .id("bar-compare-toggle")
            .flex()
            .items_center()
            .gap(px(5.0))
            .h(px(28.0))
            .px(px(8.0))
            .rounded(px(8.0))
            .bg(cmp_bg)
            .border_1()
            .border_color(cmp_border)
            .font(if is_comparing {
                ui_font_semibold()
            } else {
                ui_font_medium()
            })
            .text_xs()
            .text_color(cmp_fg)
            .whitespace_nowrap()
            .flex_shrink_0()
            .cursor_pointer()
            .hover(move |s| s.bg(cmp_hover))
            .on_click(cx.listener(|this, _, _, cx| {
                this.store.update(cx, |store, cx| {
                    if let Some(tab) = store.active_tab_mut() {
                        let comparing = tab.hold_original
                            || matches!(
                                tab.compare_mode,
                                CompareMode::Split
                                    | CompareMode::SideBySide
                                    | CompareMode::HoldOriginal
                            );
                        if comparing {
                            tab.compare_mode = CompareMode::SingleModified;
                            tab.hold_original = false;
                        } else {
                            tab.clear_stego_spotlight();
                            tab.compare_mode = CompareMode::Split;
                            tab.hold_original = false;
                        }
                        cx.notify();
                    }
                });
            }))
            .child(icon(IconName::ArrowLeftRight, 13.0, cmp_fg))
            .child(tr(lang, "对比", "Compare"));

        let inline_compare_pill = (is_comparing && inline_compare_modes).then(|| {
            self.render_compare_mode_switcher(compare_mode, hold_original, false, lang, theme, cx)
        });

        // 3. Compact Overlay Segmented Pill: 原色 | 滤波 | 位平面 | 差异
        let ov_track_bg = if theme.is_dark {
            theme.input_bg
        } else {
            theme.subcard_bg
        };
        let ov_chip = |id: &'static str, label: &'static str, selected: bool| {
            let (bg, fg, border) = if selected {
                if theme.is_dark {
                    (theme.surface_hover, theme.accent_hover, theme.border_strong)
                } else {
                    (theme.card_bg, theme.text_primary, theme.border_subtle)
                }
            } else {
                (
                    theme.card_bg.opacity(0.0),
                    theme.text_secondary,
                    theme.border.opacity(0.0),
                )
            };
            let hover_fg = if selected { fg } else { primary_fg };

            div()
                .id(id)
                .flex()
                .items_center()
                .justify_center()
                .h(px(24.0))
                .px(px(8.0))
                .rounded(px(6.0))
                .bg(bg)
                .border_1()
                .border_color(border)
                .when(selected, |el| el.shadow(theme.chip_shadow()))
                .font(if selected {
                    ui_font_semibold()
                } else {
                    ui_font_medium()
                })
                .text_size(px(11.5))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.text_color(hover_fg))
                .child(label)
        };

        let overlay_pill = div()
            .flex()
            .items_center()
            .gap(px(2.0))
            .p(px(2.0))
            .rounded(px(9.0))
            .bg(ov_track_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .flex_shrink_0()
            .child(
                ov_chip(
                    "ov-normal",
                    tr(lang, "原色", "RGB"),
                    is_normal_overlay && !is_diff && !forensic_overlay.is_active(),
                )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.clear_stego_spotlight();
                                tab.overlay_mode = CanvasOverlayMode::Normal;
                                tab.forensic_overlay = ForensicCanvasOverlay::None;
                                if tab.compare_mode == CompareMode::DiffHeatmap {
                                    tab.compare_mode = CompareMode::SingleModified;
                                }
                                cx.notify();
                            }
                        });
                    })),
            )
            .when(is_png, |el| {
                el.child(
                    ov_chip(
                        "ov-filters",
                        tr(lang, "滤波", "Filter"),
                        overlay_mode == CanvasOverlayMode::FilterHeatmap && !is_diff,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.clear_stego_spotlight();
                                tab.forensic_overlay = ForensicCanvasOverlay::None;
                                if tab.overlay_mode == CanvasOverlayMode::FilterHeatmap
                                    && tab.compare_mode != CompareMode::DiffHeatmap
                                {
                                    tab.overlay_mode = CanvasOverlayMode::Normal;
                                } else {
                                    tab.overlay_mode = CanvasOverlayMode::FilterHeatmap;
                                    if tab.compare_mode == CompareMode::DiffHeatmap {
                                        tab.compare_mode = CompareMode::SingleModified;
                                    }
                                }
                                cx.notify();
                            }
                        });
                    })),
                )
                .child(
                    ov_chip("ov-bits", tr(lang, "位平面", "Bits"), is_bits_mode && !is_diff)
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    tab.clear_stego_spotlight();
                                    tab.forensic_overlay = ForensicCanvasOverlay::None;
                                    let cur_bits = matches!(
                                        tab.overlay_mode,
                                        CanvasOverlayMode::BitPlane { .. }
                                            | CanvasOverlayMode::LsbHighlight
                                    );
                                    if cur_bits && tab.compare_mode != CompareMode::DiffHeatmap {
                                        tab.overlay_mode = CanvasOverlayMode::Normal;
                                    } else {
                                        tab.overlay_mode =
                                            CanvasOverlayMode::BitPlane { channel: 0, bit: 0 };
                                        if tab.compare_mode == CompareMode::DiffHeatmap {
                                            tab.compare_mode = CompareMode::SingleModified;
                                        }
                                    }
                                    cx.notify();
                                }
                            });
                        })),
                )
            })
            .child(
                ov_chip("ov-diff", tr(lang, "差异", "Diff"), is_diff).on_click(cx.listener(
                    |this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.clear_stego_spotlight();
                                tab.forensic_overlay = ForensicCanvasOverlay::None;
                                if tab.compare_mode == CompareMode::DiffHeatmap
                                    && !tab.hold_original
                                {
                                    tab.compare_mode = CompareMode::SingleModified;
                                } else {
                                    tab.compare_mode = CompareMode::DiffHeatmap;
                                    tab.hold_original = false;
                                    tab.overlay_mode = CanvasOverlayMode::Normal;
                                }
                                cx.notify();
                            }
                        });
                    },
                )),
            );

        // 4. Zoom cluster: - | Fit / 100% | +
        let zoom_pct = (effective_scale * 100.0).round().max(1.0) as u32;
        let zoom_label: SharedString = if fit_to_view {
            tr(lang, "适应", "Fit").into()
        } else {
            format!("{zoom_pct}%").into()
        };

        let zoom_cluster = div()
            .flex()
            .items_center()
            .gap(px(2.0))
            .flex_shrink_0()
            .child(
                div()
                    .id("zoom-out")
                    .flex()
                    .items_center()
                    .justify_center()
                    .w(px(24.0))
                    .h(px(26.0))
                    .rounded(px(7.0))
                    .font(ui_font_medium())
                    .text_sm()
                    .text_color(theme.text_secondary)
                    .cursor_pointer()
                    .hover(move |s| s.bg(ghost_hover).text_color(primary_fg))
                    .on_click(cx.listener(|this, _, _, cx| this.step_zoom(1.0 / 1.25, cx)))
                    .child("−"),
            )
            .child(
                div()
                    .id("zoom-fit-toggle")
                    .flex()
                    .items_center()
                    .justify_center()
                    .min_w(px(44.0))
                    .h(px(26.0))
                    .px(px(6.0))
                    .rounded(px(7.0))
                    .font(mono_font())
                    .text_size(px(11.5))
                    .text_color(if fit_to_view {
                        theme.text_secondary
                    } else {
                        theme.accent
                    })
                    .whitespace_nowrap()
                    .cursor_pointer()
                    .hover(move |s| s.bg(ghost_hover).text_color(primary_fg))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                if tab.fit_to_view {
                                    tab.set_zoom(1.0);
                                    tab.pan_x = 0.0;
                                    tab.pan_y = 0.0;
                                } else {
                                    tab.reset_view();
                                }
                                cx.notify();
                            }
                        });
                    }))
                    .child(zoom_label),
            )
            .child(
                div()
                    .id("zoom-in")
                    .flex()
                    .items_center()
                    .justify_center()
                    .w(px(24.0))
                    .h(px(26.0))
                    .rounded(px(7.0))
                    .font(ui_font_medium())
                    .text_sm()
                    .text_color(theme.text_secondary)
                    .cursor_pointer()
                    .hover(move |s| s.bg(ghost_hover).text_color(primary_fg))
                    .on_click(cx.listener(|this, _, _, cx| this.step_zoom(1.25, cx)))
                    .child("+"),
            );

        // 5. Live Pixel Inspector + compact A/B Compare dropzone chip
        let idle_hint_min_w = match (lang, external_name.is_some()) {
            (_, true) => 860.0,
            (Lang::Zh, false) => 740.0,
            (Lang::En, false) => 800.0,
        };
        let show_idle_pixel_hint = !live_align_rendering && stage_w >= idle_hint_min_w;

        let pixel_inspector: Option<AnyElement> = if let Some(px_info) = pixel_sample {
            let swatch_fill = rgba_to_hsla(px_info.rgba);
            let readout = format_pixel_inspector_readout(&px_info, stage_w);

            Some(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .px(px(2.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .relative()
                            .size(px(13.0))
                            .rounded(px(4.0))
                            .overflow_hidden()
                            .bg(theme.checker_light)
                            .border_1()
                            .border_color(theme.border_strong)
                            .flex_shrink_0()
                            .child(
                                div()
                                    .absolute()
                                    .top_0()
                                    .right_0()
                                    .size(px(6.5))
                                    .bg(theme.checker_dark),
                            )
                            .child(
                                div()
                                    .absolute()
                                    .bottom_0()
                                    .left_0()
                                    .size(px(6.5))
                                    .bg(theme.checker_dark),
                            )
                            .child(div().absolute().inset_0().bg(swatch_fill)),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.5))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(readout),
                    )
                    .into_any_element(),
            )
        } else if show_idle_pixel_hint {
            Some(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .px(px(2.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .size(px(12.0))
                            .rounded(px(4.0))
                            .bg(theme.subcard_bg)
                            .border_1()
                            .border_color(theme.border_strong)
                            .flex_shrink_0(),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.0))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child(tr(lang, "悬停画布检视像素", "Hover to inspect")),
                    )
                    .into_any_element(),
            )
        } else {
            None
        };

        let ab_chip =
            self.render_compare_dropzone_chip(external_name, compare_mode, stage_w, lang, theme, cx);

        floating_pill_bar(theme)
            .h(px(40.0))
            .px(px(10.0))
            .py(px(0.0))
            .gap(px(6.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .max_w_full()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .when(is_png, |el| {
                el.child(history_cluster)
                    .child(bento_vdivider(theme).h(px(16.0)))
            })
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_shrink_0()
                    .child(compare_toggle)
                    .when_some(inline_compare_pill, |el, switcher| el.child(switcher)),
            )
            .child(bento_vdivider(theme).h(px(16.0)))
            .child(overlay_pill)
            .child(bento_vdivider(theme).h(px(16.0)))
            .child(zoom_cluster)
            .child(bento_vdivider(theme).h(px(16.0)))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .flex_shrink_0()
                    .when_some(pixel_inspector, |el, inspector| el.child(inspector))
                    .child(ab_chip),
            )
    }

    fn render_bitplane_micro_pill(
        &self,
        overlay_mode: CanvasOverlayMode,
        bit_depth: u8,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let max_bit = bitplane_max_bit_for_depth(bit_depth);
        let (active_ch, active_bit, is_lsb_mode) = match overlay_mode {
            CanvasOverlayMode::BitPlane { channel, bit } => (channel, bit.min(max_bit), false),
            CanvasOverlayMode::LsbHighlight => (4, 0, true),
            _ => (0, 0, false),
        };
        let is_16bit = bit_depth == 16;
        let is_high_byte = is_16bit && active_bit >= 8;

        let depth_badge = (bit_depth != 8).then(|| {
            pill_badge(
                format!("{bit_depth}-bit"),
                theme.indigo_soft,
                theme.indigo,
            )
        });

        let channels: [(u8, &str); 5] = [(0, "R"), (1, "G"), (2, "B"), (3, "A"), (4, "RGB")];

        let mut ch_row = div().flex().items_center().gap(px(2.0)).flex_shrink_0();
        for (ch_id, ch_label) in channels {
            let selected = !is_lsb_mode && active_ch == ch_id;
            ch_row = ch_row.child(
                compact_button(
                    ("bp-ch", ch_id as usize),
                    ch_label,
                    if selected {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    },
                    selected,
                    theme,
                )
                .h(px(22.0))
                .px(px(6.5))
                .rounded(px(6.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_overlay_mode(
                        CanvasOverlayMode::BitPlane {
                            channel: ch_id,
                            bit: active_bit.min(max_bit),
                        },
                        cx,
                    );
                })),
            );
        }

        let byte_selector = is_16bit.then(|| {
            let low_selected = !is_lsb_mode && !is_high_byte;
            let high_selected = !is_lsb_mode && is_high_byte;
            let low_target_bit = if active_bit >= 8 { active_bit - 8 } else { active_bit };
            let high_target_bit = if active_bit < 8 { active_bit + 8 } else { active_bit };

            div()
                .flex()
                .items_center()
                .gap(px(2.0))
                .flex_shrink_0()
                .child(
                    compact_button(
                        "bp-byte-low",
                        tr(lang, "低字节 0..7", "Low 0..7"),
                        if low_selected {
                            ButtonVariant::SoftAccent
                        } else {
                            ButtonVariant::Ghost
                        },
                        low_selected,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(6.5))
                    .rounded(px(6.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let target_ch = if is_lsb_mode { 0 } else { active_ch };
                        this.set_overlay_mode(
                            CanvasOverlayMode::BitPlane {
                                channel: target_ch,
                                bit: low_target_bit,
                            },
                            cx,
                        );
                    })),
                )
                .child(
                    compact_button(
                        "bp-byte-high",
                        tr(lang, "高字节 8..15", "High 8..15"),
                        if high_selected {
                            ButtonVariant::SoftAccent
                        } else {
                            ButtonVariant::Ghost
                        },
                        high_selected,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(6.5))
                    .rounded(px(6.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        let target_ch = if is_lsb_mode { 0 } else { active_ch };
                        this.set_overlay_mode(
                            CanvasOverlayMode::BitPlane {
                                channel: target_ch,
                                bit: high_target_bit,
                            },
                            cx,
                        );
                    })),
                )
        });

        let bit_range = if is_16bit {
            if is_high_byte { 8u8..=15u8 } else { 0u8..=7u8 }
        } else {
            0u8..=max_bit
        };

        let mut bit_row = div().flex().items_center().gap(px(2.0)).flex_shrink_0();
        for bit in bit_range {
            let selected = !is_lsb_mode && active_bit == bit;
            bit_row = bit_row.child(
                compact_button(
                    ("bp-bit", bit as usize),
                    format!("{bit}"),
                    if selected {
                        ButtonVariant::Primary
                    } else {
                        ButtonVariant::Ghost
                    },
                    selected,
                    theme,
                )
                .h(px(22.0))
                .px(px(6.0))
                .rounded(px(6.0))
                .font(mono_font())
                .on_click(cx.listener(move |this, _, _, cx| {
                    let target_ch = if is_lsb_mode { 0 } else { active_ch };
                    this.set_overlay_mode(
                        CanvasOverlayMode::BitPlane {
                            channel: target_ch,
                            bit,
                        },
                        cx,
                    );
                })),
            );
        }

        let lsb_btn = compact_button(
            "bp-lsb-quick",
            "LSB",
            if is_lsb_mode {
                ButtonVariant::Success
            } else {
                ButtonVariant::SoftAccent
            },
            is_lsb_mode,
            theme,
        )
        .h(px(22.0))
        .px(px(8.0))
        .rounded(px(6.0))
        .on_click(cx.listener(|this, _, _, cx| {
            let current = this
                .store
                .read(cx)
                .active_tab()
                .map(|t| t.overlay_mode)
                .unwrap_or(CanvasOverlayMode::Normal);
            let next = if current == CanvasOverlayMode::LsbHighlight {
                CanvasOverlayMode::BitPlane { channel: 0, bit: 0 }
            } else {
                CanvasOverlayMode::LsbHighlight
            };
            this.set_overlay_mode(next, cx);
        }));

        floating_pill_bar(theme)
            .flex_wrap()
            .gap(px(6.0))
            .px(px(9.0))
            .py(px(4.5))
            .rounded(px(12.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_color(theme.accent_border)
            .max_w_full()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .when_some(depth_badge, |el, badge| {
                el.child(badge).child(bento_vdivider(theme).h(px(14.0)))
            })
            .child(ch_row)
            .child(bento_vdivider(theme).h(px(14.0)))
            .when_some(byte_selector, |el, sel| {
                el.child(sel).child(bento_vdivider(theme).h(px(14.0)))
            })
            .child(bit_row)
            .child(bento_vdivider(theme).h(px(14.0)))
            .child(lsb_btn)
    }

    fn render_channel_micro_pill(
        &self,
        view: ChannelView,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let label = match view {
            ChannelView::Red => tr(lang, "红通道 (R)", "Red Channel (R)"),
            ChannelView::Green => tr(lang, "绿通道 (G)", "Green Channel (G)"),
            ChannelView::Blue => tr(lang, "蓝通道 (B)", "Blue Channel (B)"),
            ChannelView::Alpha => tr(lang, "透明通道 (A)", "Alpha Channel (A)"),
            ChannelView::Matte(_) => tr(lang, "衬底预览", "Matte Preview"),
            ChannelView::Rgba => tr(lang, "原色", "RGB"),
        };

        floating_pill_bar(theme)
            .gap(px(6.0))
            .px(px(10.0))
            .py(px(4.5))
            .rounded(px(12.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_color(theme.accent_border)
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(status_dot(theme.accent))
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .text_color(theme.text_primary)
                    .whitespace_nowrap()
                    .child(label),
            )
            .child(
                compact_button(
                    "ov-channel-reset",
                    tr(lang, "还原原色", "Reset"),
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .h(px(21.0))
                .px(px(7.0))
                .rounded(px(6.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_overlay_mode(CanvasOverlayMode::Normal, cx);
                })),
            )
    }

    fn render_subtle_diff_micro_pill(
        &self,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let label = tr(
            lang,
            "微差高亮 · 突出相近色与半透明像素",
            "Subtle Diff · Near-dominant & translucent pixels",
        );

        floating_pill_bar(theme)
            .gap(px(6.0))
            .px(px(10.0))
            .py(px(4.5))
            .rounded(px(12.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_color(theme.accent_border)
            .max_w_full()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(status_dot(theme.accent))
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .text_color(theme.text_primary)
                    .min_w_0()
                    .truncate()
                    .child(label),
            )
            .child(
                compact_button(
                    "ov-subtle-diff-exit",
                    tr(lang, "退出", "Exit"),
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .h(px(21.0))
                .px(px(7.0))
                .rounded(px(6.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_overlay_mode(CanvasOverlayMode::Normal, cx);
                })),
            )
    }

    fn render_apng_offset_plot_micro_pill(
        &self,
        frame_coord_count: usize,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let label = match lang {
            Lang::Zh => format!("APNG 偏移散点图 · 共 {frame_coord_count} 帧坐标"),
            Lang::En => format!("APNG Offset Plot · {frame_coord_count} frame coords"),
        };

        floating_pill_bar(theme)
            .gap(px(6.0))
            .px(px(10.0))
            .py(px(4.5))
            .rounded(px(12.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_color(theme.indigo.opacity(if theme.is_dark { 0.50 } else { 0.34 }))
            .max_w_full()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(status_dot(rgb(0x38BDF8).into()))
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .text_color(theme.text_primary)
                    .min_w_0()
                    .truncate()
                    .child(label),
            )
            .child(
                compact_button(
                    "ov-apng-plot-exit",
                    tr(lang, "退出", "Exit"),
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .h(px(21.0))
                .px(px(7.0))
                .rounded(px(6.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_overlay_mode(CanvasOverlayMode::Normal, cx);
                })),
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_forensic_overlay_hud(
        &self,
        mode: ForensicCanvasOverlay,
        ela_quality: u8,
        ela_scale: f32,
        copy_move_match_count: Option<usize>,
        neural_local_summary: Option<&NeuralLocalHudSummary>,
        ensemble_running: bool,
        ensemble_progress_text: Option<&str>,
        stage_w: f32,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let teal: Hsla = rgb(0x14B8A6).into();
        let neural_purple: Hsla = if theme.is_dark {
            rgb(0xC084FC).into()
        } else {
            rgb(0x9333EA).into()
        };
        let accent_dot = match mode {
            ForensicCanvasOverlay::NeuralLocal => neural_local_summary
                .map(|summary| {
                    neural_ensemble_recommendation_palette(summary.recommendation, theme).1
                })
                .unwrap_or(neural_purple),
            ForensicCanvasOverlay::Ela => theme.warning,
            ForensicCanvasOverlay::BlockGrid => theme.indigo,
            ForensicCanvasOverlay::CopyMove => {
                if copy_move_match_count.unwrap_or(0) > 0 {
                    theme.danger
                } else {
                    teal
                }
            }
            ForensicCanvasOverlay::PatchHeatmap
            | ForensicCanvasOverlay::NoiseResidual
            | ForensicCanvasOverlay::FftSpectrum
            | ForensicCanvasOverlay::None => teal,
        };
        let track_bg = if theme.is_dark {
            theme.input_bg
        } else {
            theme.subcard_bg
        };
        let primary_fg = theme.text_primary;
        let ghost_hover = theme.surface_hover;
        let pill_max_w = (stage_w - 24.0).clamp(280.0, 780.0);
        let guide_max_w = (pill_max_w - 24.0).max(240.0);

        let mut mode_seg = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_center()
            .gap(px(2.0))
            .p(px(2.0))
            .rounded(px(8.0))
            .bg(track_bg)
            .border_1()
            .border_color(theme.border_subtle);

        for (idx, &next_mode) in ForensicCanvasOverlay::ACTIVE_MODES.iter().enumerate() {
            let selected = mode == next_mode;
            let (bg, fg, border) = if selected {
                if theme.is_dark {
                    (theme.surface_hover, theme.accent_hover, theme.border_strong)
                } else {
                    (theme.card_bg, theme.accent, theme.border_subtle)
                }
            } else {
                (
                    theme.card_bg.opacity(0.0),
                    theme.text_secondary,
                    theme.border.opacity(0.0),
                )
            };
            let hover_fg = if selected { fg } else { primary_fg };

            mode_seg = mode_seg.child(
                div()
                    .id(("forensic-overlay-mode", idx))
                    .flex()
                    .items_center()
                    .justify_center()
                    .h(px(22.0))
                    .px(px(6.5))
                    .rounded(px(6.0))
                    .bg(bg)
                    .border_1()
                    .border_color(border)
                    .when(selected, |el| el.shadow(theme.chip_shadow()))
                    .font(if selected {
                        ui_font_semibold()
                    } else {
                        ui_font_medium()
                    })
                    .text_size(px(11.0))
                    .text_color(fg)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .cursor_pointer()
                    .hover(move |s| s.text_color(hover_fg))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            let already = store
                                .active_tab()
                                .is_some_and(|t| t.forensic_overlay == next_mode);
                            if !already {
                                store.set_forensic_overlay(next_mode);
                                cx.notify();
                            }
                        });
                    }))
                    .child(forensic_overlay_chip_label(next_mode, lang)),
            );
        }

        let close_hover_bg = theme.danger_soft;
        let close_hover_fg = theme.danger;
        let close_btn = div()
            .id("forensic-overlay-close")
            .group("forensic-overlay-close")
            .flex()
            .items_center()
            .justify_center()
            .size(px(22.0))
            .rounded(px(6.0))
            .flex_shrink_0()
            .cursor_pointer()
            .hover(move |s| s.bg(close_hover_bg))
            .on_click(cx.listener(|this, _, _, cx| {
                this.store.update(cx, |store, cx| {
                    store.set_forensic_overlay(ForensicCanvasOverlay::None);
                    cx.notify();
                });
            }))
            .child(
                icon(IconName::X, 12.0, theme.text_secondary)
                    .group_hover("forensic-overlay-close", move |s| {
                        s.text_color(close_hover_fg)
                    }),
            );

        let row_controls = div()
            .flex()
            .flex_wrap()
            .items_center()
            .justify_center()
            .gap(px(6.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_shrink_0()
                    .child(status_dot(accent_dot))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(tr(lang, mode.label_zh(), mode.label_en())),
                    ),
            )
            .child(bento_vdivider(theme).h(px(14.0)))
            .child(mode_seg)
            .child(close_btn);

        let stepper_btn = |id: &'static str, symbol: &'static str, enabled: bool| {
            let fg = if enabled {
                theme.text_secondary
            } else {
                theme.text_muted.opacity(0.38)
            };
            let btn = div()
                .id(id)
                .flex()
                .items_center()
                .justify_center()
                .w(px(20.0))
                .h(px(20.0))
                .rounded(px(5.0))
                .font(mono_font())
                .text_xs()
                .text_color(fg)
                .flex_shrink_0()
                .child(symbol);
            if enabled {
                btn.cursor_pointer()
                    .hover(move |s| s.bg(ghost_hover).text_color(primary_fg))
            } else {
                btn
            }
        };

        let row_contextual: Option<Div> = match mode {
            ForensicCanvasOverlay::NeuralLocal => {
                if let Some(summary) = neural_local_summary {
                    let (v_bg, v_fg, v_border, v_icon) =
                        neural_ensemble_recommendation_palette(summary.recommendation, theme);
                    let verdict_pill = div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(4.5))
                        .px(px(8.5))
                        .py(px(2.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(v_bg)
                        .border_1()
                        .border_color(v_border)
                        .flex_shrink_0()
                        .child(icon(v_icon, 11.5, v_fg))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(v_fg)
                                .whitespace_nowrap()
                                .child(tr(
                                    lang,
                                    summary.recommendation.label_zh(),
                                    summary.recommendation.label_en(),
                                )),
                        );

                    let face_pill = div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(4.0))
                        .px(px(8.0))
                        .py(px(2.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(track_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .flex_shrink_0()
                        .child(icon(IconName::Scan, 11.0, theme.text_secondary))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(theme.text_primary)
                                .whitespace_nowrap()
                                .child(format_neural_local_face_badge(
                                    summary.detected_face_count,
                                    lang,
                                )),
                        );

                    let contrast_pill = div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .px(px(8.0))
                        .py(px(2.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(track_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .flex_shrink_0()
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .child(format_neural_local_contrast_summary(
                                    summary.face_consensus_prob,
                                    summary.local_peak_prob,
                                    summary.background_consensus_prob,
                                    summary.model_count,
                                    lang,
                                )),
                        );

                    let running_pill = ensemble_running.then(|| {
                        let status_text = ensemble_progress_text
                            .filter(|s| !s.trim().is_empty())
                            .unwrap_or_else(|| {
                                tr(
                                    lang,
                                    "正在更新多模型联合复核…",
                                    "Updating multi-model ensemble...",
                                )
                            });
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .gap(px(4.0))
                            .px(px(8.0))
                            .py(px(2.5))
                            .rounded(px(RADIUS_PILL))
                            .bg(theme.accent_soft)
                            .border_1()
                            .border_color(theme.accent_border)
                            .flex_shrink_0()
                            .child(icon(IconName::RefreshCw, 11.0, theme.accent))
                            .child(
                                div()
                                    .font(ui_font_medium())
                                    .text_size(px(11.0))
                                    .line_height(px(15.0))
                                    .text_color(theme.accent)
                                    .whitespace_nowrap()
                                    .child(status_text.to_string()),
                            )
                    });

                    Some(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap(px(6.0))
                            .child(verdict_pill)
                            .child(face_pill)
                            .child(contrast_pill)
                            .when_some(running_pill, |el, pill| el.child(pill)),
                    )
                } else if ensemble_running {
                    let status_text = ensemble_progress_text
                        .filter(|s| !s.trim().is_empty())
                        .unwrap_or_else(|| {
                            tr(
                                lang,
                                "正在运行多模型联合复核…",
                                "Running multi-model ensemble...",
                            )
                        });
                    Some(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap(px(6.0))
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .justify_center()
                                    .gap(px(5.0))
                                    .px(px(9.0))
                                    .py(px(2.5))
                                    .rounded(px(RADIUS_PILL))
                                    .bg(theme.accent_soft)
                                    .border_1()
                                    .border_color(theme.accent_border)
                                    .flex_shrink_0()
                                    .child(icon(IconName::RefreshCw, 11.5, theme.accent))
                                    .child(
                                        div()
                                            .font(ui_font_semibold())
                                            .text_size(px(11.0))
                                            .line_height(px(15.0))
                                            .text_color(theme.accent)
                                            .whitespace_nowrap()
                                            .child(status_text.to_string()),
                                    ),
                            ),
                    )
                } else {
                    let hint_pill = div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(4.5))
                        .px(px(8.0))
                        .py(px(2.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(track_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .flex_shrink_0()
                        .child(icon(IconName::Info, 11.0, theme.text_secondary))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(theme.text_secondary)
                                .whitespace_nowrap()
                                .child(tr(
                                    lang,
                                    "尚未运行多模型联合复核，点击一键定位人脸与局部热区",
                                    "Run multi-model ensemble to locate faces and local anomaly tiles",
                                )),
                        );

                    let run_btn = compact_button_with_icon(
                        "forensic-neural-run-ensemble",
                        IconName::Cpu,
                        tr(lang, "启动多模型联合复核", "Run Multi-Model Ensemble"),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .h(px(23.0))
                    .px(px(9.5))
                    .rounded(px(RADIUS_PILL))
                    .text_size(px(11.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            store.request_app_action(PendingAppAction::RunMultiModelEnsemble);
                            cx.notify();
                        });
                    }));

                    Some(
                        div()
                            .flex()
                            .flex_wrap()
                            .items_center()
                            .justify_center()
                            .gap(px(6.0))
                            .child(hint_pill)
                            .child(run_btn),
                    )
                }
            }
            ForensicCanvasOverlay::Ela => {
                let q_can_dec = ela_quality > ELA_HUD_QUALITY_MIN;
                let q_can_inc = ela_quality < ELA_HUD_QUALITY_MAX;
                let s_can_dec = ela_scale > ELA_HUD_SCALE_MIN + 0.01;
                let s_can_inc = ela_scale < ELA_HUD_SCALE_MAX - 0.01;

                let mut q_dec = stepper_btn("forensic-ela-q-dec", "−", q_can_dec);
                if q_can_dec {
                    q_dec = q_dec.on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some((cur_q, cur_s)) = store
                                .active_tab()
                                .map(|t| (t.ela_quality, t.ela_scale))
                            {
                                let next_q = step_ela_quality(cur_q, -ELA_HUD_QUALITY_STEP);
                                if next_q != cur_q {
                                    store.set_ela_params(next_q, cur_s);
                                    cx.notify();
                                }
                            }
                        });
                    }));
                }

                let mut q_inc = stepper_btn("forensic-ela-q-inc", "+", q_can_inc);
                if q_can_inc {
                    q_inc = q_inc.on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some((cur_q, cur_s)) = store
                                .active_tab()
                                .map(|t| (t.ela_quality, t.ela_scale))
                            {
                                let next_q = step_ela_quality(cur_q, ELA_HUD_QUALITY_STEP);
                                if next_q != cur_q {
                                    store.set_ela_params(next_q, cur_s);
                                    cx.notify();
                                }
                            }
                        });
                    }));
                }

                let mut s_dec = stepper_btn("forensic-ela-scale-dec", "−", s_can_dec);
                if s_can_dec {
                    s_dec = s_dec.on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some((cur_q, cur_s)) = store
                                .active_tab()
                                .map(|t| (t.ela_quality, t.ela_scale))
                            {
                                let next_s = step_ela_scale(cur_s, -ELA_HUD_SCALE_STEP);
                                if (next_s - cur_s).abs() > 0.01 {
                                    store.set_ela_params(cur_q, next_s);
                                    cx.notify();
                                }
                            }
                        });
                    }));
                }

                let mut s_inc = stepper_btn("forensic-ela-scale-inc", "+", s_can_inc);
                if s_can_inc {
                    s_inc = s_inc.on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some((cur_q, cur_s)) = store
                                .active_tab()
                                .map(|t| (t.ela_quality, t.ela_scale))
                            {
                                let next_s = step_ela_scale(cur_s, ELA_HUD_SCALE_STEP);
                                if (next_s - cur_s).abs() > 0.01 {
                                    store.set_ela_params(cur_q, next_s);
                                    cx.notify();
                                }
                            }
                        });
                    }));
                }

                let quality_control = div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(tr(lang, "质量 Q", "Quality Q")),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .p(px(1.5))
                            .rounded(px(7.0))
                            .bg(track_bg)
                            .border_1()
                            .border_color(theme.border_subtle)
                            .child(q_dec)
                            .child(
                                div()
                                    .min_w(px(28.0))
                                    .font(mono_font())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_primary)
                                    .text_center()
                                    .whitespace_nowrap()
                                    .child(format!("{ela_quality}")),
                            )
                            .child(q_inc),
                    );

                let scale_control = div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .font(ui_font_medium())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(tr(lang, "增益", "Gain")),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(2.0))
                            .p(px(1.5))
                            .rounded(px(7.0))
                            .bg(track_bg)
                            .border_1()
                            .border_color(theme.border_subtle)
                            .child(s_dec)
                            .child(
                                div()
                                    .min_w(px(32.0))
                                    .font(mono_font())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_primary)
                                    .text_center()
                                    .whitespace_nowrap()
                                    .child(format!("{}x", ela_scale.round() as u32)),
                            )
                            .child(s_inc),
                    );

                Some(
                    div()
                        .flex()
                        .flex_wrap()
                        .items_center()
                        .justify_center()
                        .gap(px(8.0))
                        .child(quality_control)
                        .child(bento_vdivider(theme).h(px(14.0)))
                        .child(scale_control),
                )
            }
            ForensicCanvasOverlay::CopyMove => {
                let pair_count = copy_move_match_count.unwrap_or(0);
                let (bg, fg, border_col, badge_icon) = if pair_count > 0 {
                    (
                        theme.danger_soft,
                        theme.danger,
                        theme.danger.opacity(if theme.is_dark { 0.48 } else { 0.34 }),
                        IconName::AlertTriangle,
                    )
                } else {
                    (
                        theme.success_soft,
                        theme.success,
                        theme.success.opacity(if theme.is_dark { 0.45 } else { 0.32 }),
                        IconName::CheckCircle,
                    )
                };
                Some(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .gap(px(5.0))
                        .px(px(9.0))
                        .py(px(2.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(bg)
                        .border_1()
                        .border_color(border_col)
                        .child(icon(badge_icon, 11.5, fg))
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(11.0))
                                .line_height(px(15.0))
                                .text_color(fg)
                                .whitespace_nowrap()
                                .child(format_copy_move_badge(pair_count, lang)),
                        ),
                )
            }
            _ => None,
        };

        let row_guide = div()
            .w_full()
            .min_w_0()
            .max_w(px(guide_max_w))
            .text_size(px(11.0))
            .line_height(px(16.0))
            .text_color(theme.text_muted)
            .text_center()
            .child(tr(lang, mode.guide_zh(), mode.guide_en()));

        floating_pill_bar(theme)
            .flex_col()
            .items_center()
            .gap(px(5.0))
            .px(px(12.0))
            .py(px(6.5))
            .rounded(px(12.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_color(accent_dot.opacity(if theme.is_dark { 0.50 } else { 0.36 }))
            .max_w(px(pill_max_w))
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(row_controls)
            .when_some(row_contextual, |el, ctx_row| el.child(ctx_row))
            .child(row_guide)
    }

    fn render_live_align_micro_pill(
        &self,
        align: LiveDimensionAlign,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let exact_fit = align.exact_fit();
        let dot_color = if exact_fit {
            theme.success
        } else {
            theme.accent
        };
        let border_color = if exact_fit {
            theme.success.opacity(if theme.is_dark { 0.52 } else { 0.40 })
        } else {
            theme.accent_border
        };

        let dim_label = match lang {
            Lang::Zh => format!("对齐预览 · {}×{} px", align.width, align.height),
            Lang::En => format!("Align · {}×{} px", align.width, align.height),
        };
        let hex_label = format!("0x{:X}×0x{:X}", align.width, align.height);

        let fit_pill: Option<Div> = if exact_fit {
            Some(pill_badge(
                tr(lang, "匹配 IDAT", "Exact Fit"),
                theme.success_soft,
                theme.success,
            ))
        } else {
            align.byte_delta().map(|delta| {
                pill_badge(
                    format_align_byte_delta(delta),
                    theme.slate_badge_bg,
                    theme.slate_badge_fg,
                )
                .font(mono_font())
            })
        };

        let auto_h_btn = align
            .auto_fit_height()
            .filter(|&solved_h| solved_h != align.height)
            .map(|solved_h| {
                compact_button(
                    "live-align-auto-h",
                    tr(lang, "按宽算高", "Auto H"),
                    ButtonVariant::SoftAccent,
                    false,
                    theme,
                )
                .h(px(22.0))
                .px(px(8.0))
                .rounded(px(6.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            if let Some(cur) = tab.live_align {
                                let target_h = cur.auto_fit_height().unwrap_or(solved_h);
                                tab.set_live_align(cur.width, target_h, None);
                                cx.notify();
                            }
                        }
                    });
                }))
            });

        let commit_btn = compact_button(
            "live-align-commit-ihdr",
            tr(lang, "写入 IHDR", "Write IHDR"),
            ButtonVariant::Primary,
            false,
            theme,
        )
        .h(px(22.0))
        .px(px(9.0))
        .rounded(px(6.0))
        .on_click(cx.listener(|this, _, _, cx| {
            this.drag_mode = CanvasDragMode::None;
            this.store.update(cx, |store, cx| {
                let _ = store.commit_live_align_to_ihdr();
                cx.notify();
            });
        }));

        let exit_btn = compact_button(
            "live-align-exit",
            tr(lang, "退出", "Exit"),
            ButtonVariant::Ghost,
            false,
            theme,
        )
        .h(px(22.0))
        .px(px(7.0))
        .rounded(px(6.0))
        .on_click(cx.listener(|this, _, _, cx| {
            this.drag_mode = CanvasDragMode::None;
            this.store.update(cx, |store, cx| {
                if let Some(tab) = store.active_tab_mut() {
                    tab.clear_live_align();
                    cx.notify();
                }
            });
        }));

        floating_pill_bar(theme)
            .flex_wrap()
            .gap(px(6.0))
            .px(px(10.0))
            .py(px(4.5))
            .rounded(px(12.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_color(border_color)
            .max_w_full()
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(status_dot(dot_color))
            .child(
                div()
                    .font(ui_font_semibold())
                    .text_xs()
                    .text_color(theme.text_primary)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(dim_label),
            )
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(hex_label),
            )
            .when_some(fit_pill, |el, pill| el.child(pill))
            .child(bento_vdivider(theme).h(px(14.0)))
            .when_some(auto_h_btn, |el, btn| el.child(btn))
            .child(commit_btn)
            .child(exit_btn)
    }

    fn open_carved_png_in_new_tab(
        &mut self,
        title: String,
        bytes: Vec<u8>,
        cx: &mut Context<Self>,
    ) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            match store.open_extracted_png(title.clone(), &bytes) {
                Ok(_) => {
                    let msg = match lang {
                        Lang::Zh => format!("已在新标签打开内嵌隐藏图：{title}"),
                        Lang::En => format!("Opened embedded PNG in new tab: {title}"),
                    };
                    store.prefs.show_toast(ToastLevel::Success, msg);
                }
                Err(err) => {
                    let msg = match lang {
                        Lang::Zh => format!("无法在新标签打开内嵌图：{err}"),
                        Lang::En => format!("Failed to open embedded PNG: {err}"),
                    };
                    store.prefs.show_toast(ToastLevel::Warning, msg);
                }
            }
            cx.notify();
        });
    }

    fn focus_chunk_hex_in_forensics(
        &mut self,
        chunk_idx: usize,
        focus_label: String,
        cx: &mut Context<Self>,
    ) {
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            store.open_chunk_hex_at(chunk_idx, 0);
            let msg = match lang {
                Lang::Zh => format!("已在 16 字节 Hex 编辑器定位 {focus_label}"),
                Lang::En => format!("Opened {focus_label} in 16-byte Hex editor"),
            };
            store.prefs.show_toast(ToastLevel::Info, msg);
            cx.notify();
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn render_stego_spotlight_micro_pill(
        &self,
        sp: &ActiveStegoSpotlight,
        current_apng_frame: usize,
        stage_w: f32,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let headline = match lang {
            Lang::Zh => sp.headline_zh.as_str(),
            Lang::En => sp.headline_en.as_str(),
        };
        let headline_max_units = if stage_w >= 960.0 {
            64
        } else if stage_w >= 760.0 {
            48
        } else {
            32
        };

        let exit_btn = compact_button(
            "stego-spotlight-exit",
            tr(lang, "退出", "Exit"),
            ButtonVariant::Ghost,
            false,
            theme,
        )
        .h(px(22.0))
        .px(px(7.0))
        .rounded(px(6.0))
        .on_click(cx.listener(|this, _, _, cx| {
            this.store.update(cx, |store, cx| {
                if let Some(tab) = store.active_tab_mut() {
                    tab.clear_stego_spotlight();
                    cx.notify();
                }
            });
        }));

        match &sp.target {
            DeepSearchTarget::PixelRegion(_) => {
                let cyan: Hsla = rgb(0x0EA5E9).into();
                let title_text = truncate_hud_headline(
                    &match lang {
                        Lang::Zh => format!("深度定位 · {headline}"),
                        Lang::En => format!("Spotlight · {headline}"),
                    },
                    headline_max_units,
                );
                let track_bg = if theme.is_dark {
                    theme.input_bg
                } else {
                    theme.subcard_bg
                };
                let primary_fg = theme.text_primary;
                let cur_mode = sp.visual_mode;

                let mode_chip = |id: &'static str, label: &'static str, mode: StegoOverlayVisualMode| {
                    let selected = cur_mode == mode;
                    let (bg, fg, border) = if selected {
                        if theme.is_dark {
                            (theme.surface_hover, theme.accent_hover, theme.border_strong)
                        } else {
                            (theme.card_bg, theme.accent, theme.border_subtle)
                        }
                    } else {
                        (
                            theme.card_bg.opacity(0.0),
                            theme.text_secondary,
                            theme.border.opacity(0.0),
                        )
                    };
                    let hover_fg = if selected { fg } else { primary_fg };

                    div()
                        .id(id)
                        .flex()
                        .items_center()
                        .justify_center()
                        .h(px(22.0))
                        .px(px(7.5))
                        .rounded(px(6.0))
                        .bg(bg)
                        .border_1()
                        .border_color(border)
                        .when(selected, |el| el.shadow(theme.chip_shadow()))
                        .font(if selected {
                            ui_font_semibold()
                        } else {
                            ui_font_medium()
                        })
                        .text_size(px(11.0))
                        .text_color(fg)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |s| s.text_color(hover_fg))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    tab.set_stego_spotlight_mode(mode);
                                    cx.notify();
                                }
                            });
                        }))
                        .child(label)
                };

                let mode_seg = div()
                    .flex()
                    .items_center()
                    .gap(px(2.0))
                    .p(px(2.0))
                    .rounded(px(8.0))
                    .bg(track_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .flex_shrink_0()
                    .child(mode_chip(
                        "stego-mode-region",
                        tr(lang, "区域标注", "Region"),
                        StegoOverlayVisualMode::RegionSpotlight,
                    ))
                    .child(mode_chip(
                        "stego-mode-xray",
                        tr(lang, "位平面透视", "Bit-Plane"),
                        StegoOverlayVisualMode::BitPlaneXray,
                    ))
                    .child(mode_chip(
                        "stego-mode-subtle",
                        tr(lang, "微差放大", "Subtle"),
                        StegoOverlayVisualMode::SubtleAmplify,
                    ));

                floating_pill_bar(theme)
                    .flex_wrap()
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(cyan.opacity(if theme.is_dark { 0.55 } else { 0.42 }))
                    .max_w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(cyan))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(title_text),
                    )
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(mode_seg)
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(exit_btn)
            }
            DeepSearchTarget::ChunkStructure {
                preview_png_bytes, ..
            } => {
                let title_text = truncate_hud_headline(
                    &match lang {
                        Lang::Zh => format!("结构定位 · {headline}"),
                        Lang::En => format!("Structure · {headline}"),
                    },
                    headline_max_units + 8,
                );
                let open_title = match lang {
                    Lang::Zh => format!("内嵌隐藏图 #{}.png", sp.finding_id),
                    Lang::En => format!("embedded_{}.png", sp.finding_id),
                };
                let toggle_carved = preview_png_bytes.as_ref().map(|_| {
                    let lbl = if sp.show_carved_preview {
                        tr(lang, "看原图", "Show Cover")
                    } else {
                        tr(lang, "看内嵌图", "Show Carved")
                    };
                    compact_button(
                        "stego-chunk-toggle-carved",
                        lbl,
                        if sp.show_carved_preview {
                            ButtonVariant::SoftAccent
                        } else {
                            ButtonVariant::Primary
                        },
                        false,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(8.0))
                    .rounded(px(6.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.toggle_stego_carved_preview();
                                cx.notify();
                            }
                        });
                    }))
                });
                let open_tab_btn = preview_png_bytes.clone().map(|bytes| {
                    compact_button_with_icon(
                        "stego-chunk-open-tab",
                        IconName::Image,
                        tr(lang, "在新标签打开", "Open in Tab"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(8.0))
                    .rounded(px(6.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_carved_png_in_new_tab(open_title.clone(), bytes.clone(), cx);
                    }))
                });

                floating_pill_bar(theme)
                    .flex_wrap()
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(theme.warning.opacity(if theme.is_dark { 0.55 } else { 0.42 }))
                    .max_w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(theme.warning))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(title_text),
                    )
                    .when(toggle_carved.is_some(), |el| {
                        el.child(bento_vdivider(theme).h(px(14.0)))
                    })
                    .when_some(toggle_carved, |el, btn| el.child(btn))
                    .when_some(open_tab_btn, |el, btn| el.child(btn))
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(exit_btn)
            }
            DeepSearchTarget::PixelBufferCarved {
                preview_png_bytes, ..
            } => {
                let dot_color: Hsla = if sp.show_carved_preview && preview_png_bytes.is_some() {
                    rgb(0x10B981).into()
                } else {
                    rgb(0x0EA5E9).into()
                };
                let title_text = truncate_hud_headline(
                    &match lang {
                        Lang::Zh => format!("深度定位 · {headline}"),
                        Lang::En => format!("Spotlight · {headline}"),
                    },
                    headline_max_units + 4,
                );
                let open_title = match lang {
                    Lang::Zh => format!("缓冲提取图 #{}.png", sp.finding_id),
                    Lang::En => format!("carved_buffer_{}.png", sp.finding_id),
                };
                let toggle_carved = preview_png_bytes.as_ref().map(|_| {
                    let lbl = if sp.show_carved_preview {
                        tr(lang, "看原图区域", "Cover Zone")
                    } else {
                        tr(lang, "看内嵌图", "Show Carved")
                    };
                    compact_button(
                        "stego-buf-toggle-carved",
                        lbl,
                        if sp.show_carved_preview {
                            ButtonVariant::SoftAccent
                        } else {
                            ButtonVariant::Primary
                        },
                        false,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(8.0))
                    .rounded(px(6.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |store, cx| {
                            if let Some(tab) = store.active_tab_mut() {
                                tab.toggle_stego_carved_preview();
                                cx.notify();
                            }
                        });
                    }))
                });
                let open_tab_btn = preview_png_bytes.clone().map(|bytes| {
                    compact_button_with_icon(
                        "stego-buf-open-tab",
                        IconName::Image,
                        tr(lang, "在新标签打开", "Open in Tab"),
                        ButtonVariant::Secondary,
                        false,
                        theme,
                    )
                    .h(px(22.0))
                    .px(px(8.0))
                    .rounded(px(6.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.open_carved_png_in_new_tab(open_title.clone(), bytes.clone(), cx);
                    }))
                });

                floating_pill_bar(theme)
                    .flex_wrap()
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(dot_color.opacity(if theme.is_dark { 0.55 } else { 0.42 }))
                    .max_w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(dot_color))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(title_text),
                    )
                    .when(toggle_carved.is_some(), |el| {
                        el.child(bento_vdivider(theme).h(px(14.0)))
                    })
                    .when_some(toggle_carved, |el, btn| el.child(btn))
                    .when_some(open_tab_btn, |el, btn| el.child(btn))
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(exit_btn)
            }
            DeepSearchTarget::ApngOffsetPlot { frame_count, .. } => {
                let label = match lang {
                    Lang::Zh => format!("深度定位 · APNG 帧偏移散点图 · 共 {frame_count} 帧"),
                    Lang::En => format!("Spotlight · APNG Offset Plot · {frame_count} frames"),
                };
                floating_pill_bar(theme)
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(theme.indigo.opacity(if theme.is_dark { 0.55 } else { 0.40 }))
                    .max_w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(rgb(0x38BDF8).into()))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .min_w_0()
                            .truncate()
                            .child(label),
                    )
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(exit_btn)
            }
            DeepSearchTarget::ApngFlashFrames {
                frame_indices,
                normal_delay_ms,
                outlier_delay_ms,
            } => {
                let label = match lang {
                    Lang::Zh => format!("闪现帧定位 · 常规 {normal_delay_ms}ms"),
                    Lang::En => format!("Flash Frames · Normal {normal_delay_ms}ms"),
                };
                let chips_src: Vec<(usize, Option<u32>)> = if !outlier_delay_ms.is_empty() {
                    outlier_delay_ms
                        .iter()
                        .map(|&(idx, ms)| (idx, Some(ms)))
                        .collect()
                } else {
                    frame_indices.iter().map(|&idx| (idx, None)).collect()
                };
                let max_chips = 8usize;
                let mut chip_row = div().flex().items_center().gap(px(4.0)).flex_shrink_0();
                for &(target_idx, ms_opt) in chips_src.iter().take(max_chips) {
                    let is_active = current_apng_frame == target_idx;
                    let chip_bg = if is_active {
                        theme.warning
                    } else {
                        theme.warning_soft
                    };
                    let chip_fg = if is_active {
                        theme.text_on_accent
                    } else {
                        theme.warning
                    };
                    let chip_border = if is_active {
                        theme.warning
                    } else {
                        theme.warning.opacity(if theme.is_dark { 0.52 } else { 0.42 })
                    };
                    let chip_hover = if is_active {
                        theme.warning
                    } else {
                        theme.warning.opacity(if theme.is_dark { 0.28 } else { 0.16 })
                    };
                    let chip_text = match ms_opt {
                        Some(ms) => format!("#{} {ms}ms", target_idx + 1),
                        None => format!("#{}", target_idx + 1),
                    };
                    chip_row = chip_row.child(
                        div()
                            .id(("stego-flash-chip", target_idx))
                            .flex()
                            .items_center()
                            .justify_center()
                            .h(px(21.0))
                            .px(px(6.5))
                            .rounded(px(RADIUS_PILL))
                            .bg(chip_bg)
                            .border_1()
                            .border_color(chip_border)
                            .font(mono_font())
                            .text_size(px(11.0))
                            .text_color(chip_fg)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .cursor_pointer()
                            .hover(move |s| s.bg(chip_hover))
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.apng_strip_scroll.scroll_to_item(target_idx);
                                this.store.update(cx, |store, cx| {
                                    if let Some(tab) = store.active_tab_mut() {
                                        tab.apng_frame_index = target_idx;
                                        tab.apng_playing = false;
                                        cx.notify();
                                    }
                                });
                            }))
                            .child(chip_text),
                    );
                }
                if chips_src.len() > max_chips {
                    let extra = chips_src.len() - max_chips;
                    chip_row = chip_row.child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .text_color(theme.warning)
                            .whitespace_nowrap()
                            .child(format!("+{extra}")),
                    );
                }

                floating_pill_bar(theme)
                    .flex_wrap()
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(theme.warning.opacity(if theme.is_dark { 0.55 } else { 0.42 }))
                    .max_w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(theme.warning))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(label),
                    )
                    .child(chip_row)
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(exit_btn)
            }
            DeepSearchTarget::ApngDelayText { frame_count } => {
                let label = match lang {
                    Lang::Zh => format!("APNG 延迟隐写 · {frame_count} 帧延迟携带隐藏文本"),
                    Lang::En => format!("APNG Delay Stego · {frame_count} frames carry hidden text"),
                };
                floating_pill_bar(theme)
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(theme.warning.opacity(if theme.is_dark { 0.55 } else { 0.42 }))
                    .max_w_full()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(theme.warning))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .min_w_0()
                            .truncate()
                            .child(label),
                    )
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(exit_btn)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn render_stego_chunk_locator_bar(
        &self,
        nodes: &[ChunkLocatorNode],
        byte_len: usize,
        file_offset: Option<usize>,
        has_top_center_banner: bool,
        stage_w: f32,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let top_y = if has_top_center_banner { 58.0 } else { 48.0 };
        let max_bar_w = (stage_w - 32.0).clamp(300.0, 820.0);

        let mut strip = div()
            .flex()
            .items_center()
            .gap(px(4.0))
            .min_w_0()
            .overflow_hidden();

        for (i, node) in nodes.iter().enumerate() {
            if i > 0 {
                strip = strip.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.text_muted.opacity(0.65))
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child("›"),
                );
            }

            let (bg, border, fg, hover_bg) = if node.highlighted {
                (
                    theme.warning_soft,
                    theme.warning,
                    theme.warning,
                    theme.warning.opacity(if theme.is_dark { 0.28 } else { 0.18 }),
                )
            } else {
                (
                    theme.subcard_bg,
                    theme.border,
                    theme.text_secondary,
                    theme.surface_hover,
                )
            };

            let mut chip = div()
                .id(("stego-chunk-node", i))
                .flex()
                .items_center()
                .h(px(22.0))
                .px(px(7.0))
                .rounded(px(6.5))
                .bg(bg)
                .border_1()
                .border_color(border)
                .font(if node.highlighted {
                    ui_font_semibold()
                } else {
                    mono_font()
                })
                .text_size(px(11.0))
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .child(node.label.clone());

            if let Some(chunk_idx) = node.first_chunk_index.filter(|_| !node.is_ellipsis) {
                let focus_lbl = node.focus_label.clone();
                chip = chip
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.focus_chunk_hex_in_forensics(chunk_idx, focus_lbl.clone(), cx);
                    }));
            }

            strip = strip.child(chip);
        }

        let meta_suffix = match file_offset {
            Some(off) if byte_len > 0 => format!("{} · 0x{off:X}", format_bytes(byte_len)),
            Some(off) => format!("0x{off:X}"),
            None if byte_len > 0 => format_bytes(byte_len),
            None => String::new(),
        };

        div()
            .absolute()
            .top(px(top_y))
            .left(px(16.0))
            .right(px(16.0))
            .flex()
            .justify_center()
            .child(
                floating_pill_bar(theme)
                    .gap(px(7.0))
                    .px(px(10.0))
                    .py(px(4.5))
                    .rounded(px(12.0))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(theme.warning.opacity(if theme.is_dark { 0.52 } else { 0.40 }))
                    .max_w(px(max_bar_w))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(strip)
                    .when(!meta_suffix.is_empty(), |el| {
                        el.child(bento_vdivider(theme).h(px(14.0))).child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(theme.warning)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(meta_suffix),
                        )
                    }),
            )
    }

    #[allow(clippy::too_many_arguments)]
    fn render_stego_canvas_callout(
        &self,
        sp: &ActiveStegoSpotlight,
        carved_size: Option<(u32, u32)>,
        geom: ViewportGeometry,
        pad_top: f32,
        pad_bottom: f32,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Option<AnyElement> {
        let stage_bounds = geom.stage_bounds;
        let artwork_bounds = geom.image_rect;
        if f32::from(stage_bounds.size.width) <= 1.0
            || f32::from(stage_bounds.size.height) <= 1.0
            || f32::from(artwork_bounds.size.width) <= 1.0
            || f32::from(artwork_bounds.size.height) <= 1.0
        {
            return None;
        }

        if let Some((cw, ch)) = carved_size {
            let label = match lang {
                Lang::Zh => format!("内嵌隐藏图预览 · {cw}×{ch}"),
                Lang::En => format!("Embedded PNG Preview · {cw}×{ch}"),
            };
            let est_w = (label.chars().count() as f32 * 8.0 + 36.0).clamp(150.0, 290.0);
            let art_rect = ScreenRect {
                left: f32::from(artwork_bounds.origin.x),
                top: f32::from(artwork_bounds.origin.y),
                width: f32::from(artwork_bounds.size.width),
                height: f32::from(artwork_bounds.size.height),
            };
            let (left, top) =
                compute_stego_callout_position(stage_bounds, art_rect, pad_top, pad_bottom, est_w, 26.0);
            let emerald: Hsla = rgb(0x10B981).into();
            return Some(
                div()
                    .absolute()
                    .left(px(left))
                    .top(px(top))
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .px(px(10.0))
                    .py(px(4.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.97 }))
                    .border_1()
                    .border_color(emerald.opacity(0.65))
                    .shadow(theme.floating_shadow())
                    .font(ui_font_semibold())
                    .text_size(px(11.5))
                    .line_height(px(15.0))
                    .text_color(theme.text_primary)
                    .whitespace_nowrap()
                    .child(status_dot(emerald))
                    .child(label)
                    .into_any_element(),
            );
        }

        match &sp.target {
            DeepSearchTarget::PixelRegion(loc) => {
                let (frame, _, _) = compute_stego_screen_rect(
                    artwork_bounds,
                    loc.image_width,
                    loc.image_height,
                    loc.bbox,
                    STEGO_MIN_FRAME_PX,
                );
                let scan_short = scan_order_short_label(loc.scan_order, lang);
                let label = match lang {
                    Lang::Zh => format!(
                        "隐写藏匿区 · ({},{})→({},{}) · {scan_short}",
                        loc.start_pixel.0, loc.start_pixel.1, loc.end_pixel.0, loc.end_pixel.1
                    ),
                    Lang::En => format!(
                        "Hidden Zone · ({},{})→({},{}) · {scan_short}",
                        loc.start_pixel.0, loc.start_pixel.1, loc.end_pixel.0, loc.end_pixel.1
                    ),
                };
                let est_w = (label.chars().count() as f32 * 7.6 + 44.0).clamp(170.0, 340.0);
                let (left, top) = compute_stego_callout_position(
                    stage_bounds,
                    frame,
                    pad_top,
                    pad_bottom,
                    est_w,
                    26.0,
                );
                let cyan: Hsla = rgb(0x0EA5E9).into();
                Some(
                    div()
                        .absolute()
                        .left(px(left))
                        .top(px(top))
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .px(px(10.0))
                        .py(px(4.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.97 }))
                        .border_1()
                        .border_color(cyan.opacity(0.65))
                        .shadow(theme.floating_shadow())
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .line_height(px(15.0))
                        .text_color(theme.text_primary)
                        .whitespace_nowrap()
                        .child(status_dot(cyan))
                        .child(label)
                        .into_any_element(),
                )
            }
            DeepSearchTarget::PixelBufferCarved {
                layout_zh,
                layout_en,
                bbox,
                ..
            } => {
                let (frame, _, _) = compute_stego_screen_rect(
                    artwork_bounds,
                    geom.img_width,
                    geom.img_height,
                    *bbox,
                    STEGO_MIN_FRAME_PX,
                );
                let label = match lang {
                    Lang::Zh => format!("像素缓冲隐藏区 · {layout_zh}"),
                    Lang::En => format!("Pixel Buffer Zone · {layout_en}"),
                };
                let est_w = (label.chars().count() as f32 * 7.6 + 44.0).clamp(160.0, 320.0);
                let (left, top) = compute_stego_callout_position(
                    stage_bounds,
                    frame,
                    pad_top,
                    pad_bottom,
                    est_w,
                    26.0,
                );
                let cyan: Hsla = rgb(0x0EA5E9).into();
                Some(
                    div()
                        .absolute()
                        .left(px(left))
                        .top(px(top))
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .px(px(10.0))
                        .py(px(4.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.97 }))
                        .border_1()
                        .border_color(cyan.opacity(0.65))
                        .shadow(theme.floating_shadow())
                        .font(ui_font_semibold())
                        .text_size(px(11.5))
                        .line_height(px(15.0))
                        .text_color(theme.text_primary)
                        .whitespace_nowrap()
                        .child(status_dot(cyan))
                        .child(label)
                        .into_any_element(),
                )
            }
            _ => None,
        }
    }

    fn render_live_align_handles(
        &self,
        align: LiveDimensionAlign,
        geom: ViewportGeometry,
        pad_top: f32,
        pad_bottom: f32,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Vec<AnyElement> {
        let stage_bounds = geom.stage_bounds;
        let artwork_bounds = geom.image_rect;
        let art_w = f32::from(artwork_bounds.size.width);
        let art_h = f32::from(artwork_bounds.size.height);
        if art_w <= 1.0 || art_h <= 1.0 {
            return Vec::new();
        }

        let layout = compute_align_handle_layout(stage_bounds, artwork_bounds, pad_top, pad_bottom);
        let exact_fit = align.exact_fit();
        let accent = if exact_fit {
            theme.success
        } else {
            theme.accent
        };
        let knob_idle_bg = theme.card_bg;
        let knob_idle_border = accent;
        let knob_active_bg = accent;
        let knob_active_border = theme.card_bg;

        let right_active = matches!(self.drag_mode, CanvasDragMode::AlignWidth { .. });
        let bottom_active = matches!(self.drag_mode, CanvasDragMode::AlignHeight { .. });
        let corner_active = matches!(self.drag_mode, CanvasDragMode::AlignCorner { .. });

        let right_handle = div()
            .id("align-handle-right")
            .group("align-handle-right")
            .absolute()
            .left(px(layout.right_x - 9.0))
            .top(px(layout.right_cy - 24.0))
            .w(px(18.0))
            .h(px(48.0))
            .flex()
            .items_center()
            .justify_center()
            .cursor_col_resize()
            .on_drag(CanvasDragToken, |_, _, _, cx| cx.new(|_| EmptyView))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _window, cx| {
                    cx.stop_propagation();
                    let cur = this
                        .store
                        .read(cx)
                        .active_tab()
                        .and_then(|t| t.live_align)
                        .unwrap_or(align);
                    let px_per_unit_x = align_px_per_unit(art_w, cur.width);
                    this.drag_mode = CanvasDragMode::AlignWidth {
                        start_x: ev.position.x,
                        start_w: cur.width,
                        start_h: cur.height,
                        px_per_unit_x,
                    };
                    cx.notify();
                }),
            )
            .child(
                div()
                    .w(px(6.0))
                    .h(px(34.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(if right_active {
                        knob_active_bg
                    } else {
                        knob_idle_bg
                    })
                    .border_1()
                    .border_color(if right_active {
                        knob_active_border
                    } else {
                        knob_idle_border
                    })
                    .shadow(theme.chip_shadow())
                    .group_hover("align-handle-right", move |s| {
                        s.bg(knob_active_bg).border_color(knob_active_border)
                    }),
            )
            .into_any_element();

        let bottom_handle = div()
            .id("align-handle-bottom")
            .group("align-handle-bottom")
            .absolute()
            .left(px(layout.bottom_cx - 24.0))
            .top(px(layout.bottom_y - 9.0))
            .w(px(48.0))
            .h(px(18.0))
            .flex()
            .items_center()
            .justify_center()
            .cursor_row_resize()
            .on_drag(CanvasDragToken, |_, _, _, cx| cx.new(|_| EmptyView))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _window, cx| {
                    cx.stop_propagation();
                    let cur = this
                        .store
                        .read(cx)
                        .active_tab()
                        .and_then(|t| t.live_align)
                        .unwrap_or(align);
                    let px_per_unit_y = align_px_per_unit(art_h, cur.height);
                    this.drag_mode = CanvasDragMode::AlignHeight {
                        start_y: ev.position.y,
                        start_w: cur.width,
                        start_h: cur.height,
                        px_per_unit_y,
                    };
                    cx.notify();
                }),
            )
            .child(
                div()
                    .w(px(34.0))
                    .h(px(6.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(if bottom_active {
                        knob_active_bg
                    } else {
                        knob_idle_bg
                    })
                    .border_1()
                    .border_color(if bottom_active {
                        knob_active_border
                    } else {
                        knob_idle_border
                    })
                    .shadow(theme.chip_shadow())
                    .group_hover("align-handle-bottom", move |s| {
                        s.bg(knob_active_bg).border_color(knob_active_border)
                    }),
            )
            .into_any_element();

        let corner_handle = div()
            .id("align-handle-corner")
            .group("align-handle-corner")
            .absolute()
            .left(px(layout.corner_x - 10.0))
            .top(px(layout.corner_y - 10.0))
            .w(px(20.0))
            .h(px(20.0))
            .flex()
            .items_center()
            .justify_center()
            .cursor_nwse_resize()
            .on_drag(CanvasDragToken, |_, _, _, cx| cx.new(|_| EmptyView))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, ev: &MouseDownEvent, _window, cx| {
                    cx.stop_propagation();
                    let cur = this
                        .store
                        .read(cx)
                        .active_tab()
                        .and_then(|t| t.live_align)
                        .unwrap_or(align);
                    let px_per_unit_x = align_px_per_unit(art_w, cur.width);
                    let px_per_unit_y = align_px_per_unit(art_h, cur.height);
                    this.drag_mode = CanvasDragMode::AlignCorner {
                        start_pos: ev.position,
                        start_w: cur.width,
                        start_h: cur.height,
                        px_per_unit_x,
                        px_per_unit_y,
                    };
                    cx.notify();
                }),
            )
            .child(
                div()
                    .size(px(11.0))
                    .rounded(px(3.5))
                    .bg(if corner_active {
                        knob_active_bg
                    } else {
                        knob_idle_bg
                    })
                    .border_1()
                    .border_color(if corner_active {
                        knob_active_border
                    } else {
                        knob_idle_border
                    })
                    .shadow(theme.chip_shadow())
                    .group_hover("align-handle-corner", move |s| {
                        s.bg(knob_active_bg).border_color(knob_active_border)
                    }),
            )
            .into_any_element();

        let mut elements = vec![right_handle, bottom_handle, corner_handle];

        if self.drag_mode.is_align_drag() {
            let readout = format!("{} × {} px", align.width, align.height);
            let chip_border = if exact_fit {
                theme.success.opacity(if theme.is_dark { 0.65 } else { 0.50 })
            } else {
                theme.accent_border
            };
            let chip = div()
                .absolute()
                .left(px(layout.readout_left))
                .top(px(layout.readout_top))
                .flex()
                .items_center()
                .gap(px(5.0))
                .px(px(8.0))
                .py(px(3.5))
                .rounded(px(RADIUS_PILL))
                .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                .border_1()
                .border_color(chip_border)
                .shadow(theme.floating_shadow())
                .font(mono_font())
                .text_size(px(11.5))
                .line_height(px(15.0))
                .text_color(theme.text_primary)
                .whitespace_nowrap()
                .when(exact_fit, |el| el.child(status_dot(theme.success)))
                .child(readout)
                .into_any_element();
            elements.push(chip);
        }

        elements
    }

    #[allow(clippy::too_many_arguments)]
    fn render_compare_similarity_chip(
        &self,
        summary: &CompareSimilaritySummary,
        has_external: bool,
        top_y: f32,
        stage_w: f32,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let dot_col = similarity_verdict_color(summary.verdict, theme);
        let compact = stage_w < 720.0;
        let metrics_text = format_compare_similarity_metrics(summary, lang, compact);
        let max_name_chars = if stage_w >= 980.0 {
            22
        } else if stage_w >= 780.0 {
            16
        } else {
            11
        };
        let target_text = (stage_w >= 620.0).then(|| {
            format_compare_similarity_target(summary, has_external, lang, max_name_chars)
        });
        let max_chip_w = (stage_w - 32.0).clamp(280.0, 760.0);

        let details_hover = theme.accent.opacity(if theme.is_dark { 0.24 } else { 0.14 });
        let details_btn = div()
            .id("canvas-sim-details-btn")
            .flex()
            .items_center()
            .justify_center()
            .h(px(22.0))
            .px(px(8.0))
            .rounded(px(RADIUS_PILL))
            .bg(theme.accent_soft)
            .border_1()
            .border_color(theme.accent_border)
            .font(ui_font_semibold())
            .text_size(px(11.0))
            .text_color(theme.accent)
            .whitespace_nowrap()
            .flex_shrink_0()
            .cursor_pointer()
            .hover(move |s| s.bg(details_hover))
            .on_click(cx.listener(|this, _, _, cx| {
                this.store.update(cx, |store, cx| {
                    store.open_similarity_modal();
                    cx.notify();
                });
            }))
            .child(tr(lang, "详情", "Details"));

        let exit_btn = has_external.then(|| {
            let hover_bg = theme.danger_soft;
            let hover_fg = theme.danger;
            div()
                .id("canvas-sim-exit-ab-btn")
                .flex()
                .items_center()
                .justify_center()
                .h(px(22.0))
                .px(px(7.0))
                .rounded(px(RADIUS_PILL))
                .font(ui_font_medium())
                .text_size(px(11.0))
                .text_color(theme.text_secondary)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        let lang = store.prefs.lang;
                        if let Some(tab) = store.active_tab_mut() {
                            tab.clear_compare_external();
                            let msg = tr(
                                lang,
                                "已退出 A/B 对比，恢复单图视图",
                                "Exited A/B compare",
                            );
                            store.prefs.show_toast(ToastLevel::Info, msg);
                            cx.notify();
                        }
                    });
                }))
                .child(tr(lang, "退出 A/B", "Exit A/B"))
        });

        div()
            .absolute()
            .top(px(top_y))
            .left(px(16.0))
            .right(px(16.0))
            .flex()
            .justify_center()
            .child(
                floating_pill_bar(theme)
                    .gap(px(7.0))
                    .pl(px(10.0))
                    .pr(px(6.0))
                    .py(px(4.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                    .border_color(dot_col.opacity(if theme.is_dark { 0.45 } else { 0.34 }))
                    .max_w(px(max_chip_w))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(status_dot(dot_col))
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.5))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(metrics_text),
                    )
                    .when_some(target_text, |el, vs_lbl| {
                        el.child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.0))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .min_w_0()
                                .truncate()
                                .child(vs_lbl),
                        )
                    })
                    .child(bento_vdivider(theme).h(px(14.0)))
                    .child(details_btn)
                    .when_some(exit_btn, |el, btn| el.child(btn)),
            )
    }

    fn render_compare_dropzone_chip(
        &self,
        external_name: Option<String>,
        compare_mode: CompareMode,
        stage_w: f32,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> AnyElement {
        let drop_accent = theme.accent;
        let drop_soft = theme.accent_soft;

        if let Some(name) = external_name {
            let pill_hover_bg = theme.indigo.opacity(if theme.is_dark { 0.24 } else { 0.14 });
            div()
                .id("ab-compare-active-pill")
                .flex()
                .items_center()
                .gap(px(4.0))
                .h(px(26.0))
                .pl(px(4.0))
                .pr(px(4.0))
                .rounded(px(8.0))
                .bg(theme.indigo_soft)
                .border_1()
                .border_color(theme.indigo.opacity(0.45))
                .flex_shrink_0()
                .drag_over::<ExternalPaths>(move |s, _, _, _| {
                    s.border_color(drop_accent).bg(drop_soft)
                })
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                    if let Some(first) = paths.paths().first() {
                        cx.stop_propagation();
                        this.load_external_compare_path(first.clone(), cx);
                    }
                }))
                .child(
                    div()
                        .id("ab-compare-open-modal")
                        .flex()
                        .items_center()
                        .gap(px(5.0))
                        .h(px(20.0))
                        .px(px(4.0))
                        .rounded(px(6.0))
                        .cursor_pointer()
                        .hover(move |s| s.bg(pill_hover_bg))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                store.open_similarity_modal();
                                cx.notify();
                            });
                        }))
                        .child(status_dot(theme.indigo))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_size(px(11.5))
                                .text_color(theme.indigo)
                                .max_w(px(if stage_w >= 960.0 { 116.0 } else { 78.0 }))
                                .truncate()
                                .child(name),
                        ),
                )
                .child(
                    div()
                        .id("ab-compare-clear")
                        .group("ab-compare-clear")
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(18.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.card_bg)
                        .cursor_pointer()
                        .hover({
                            let danger_soft = theme.danger_soft;
                            move |s| s.bg(danger_soft)
                        })
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    tab.clear_compare_external();
                                    let msg = tr(
                                        store.prefs.lang,
                                        "已退出 A/B 对比，恢复单图视图",
                                        "Exited A/B compare",
                                    );
                                    store.prefs.show_toast(ToastLevel::Info, msg);
                                    cx.notify();
                                }
                            });
                        }))
                        .child(
                            icon(IconName::X, 10.5, theme.text_secondary).group_hover(
                                "ab-compare-clear",
                                {
                                    let danger = theme.danger;
                                    move |s| s.text_color(danger)
                                },
                            ),
                        ),
                )
                .into_any_element()
        } else {
            let is_active = matches!(
                compare_mode,
                CompareMode::Split | CompareMode::SideBySide | CompareMode::DiffHeatmap
            );
            let (bg, fg, border, hover_bg, hover_border) = if is_active {
                (
                    theme.accent_soft,
                    theme.accent,
                    theme.accent_border,
                    theme.accent.opacity(if theme.is_dark { 0.24 } else { 0.14 }),
                    theme.accent,
                )
            } else {
                (
                    theme.subcard_bg,
                    theme.text_secondary,
                    theme.border_strong,
                    theme.accent_soft,
                    theme.accent_border,
                )
            };
            let chip_label = if stage_w >= 1060.0 {
                tr(lang, "A/B 相似度", "A/B Sim")
            } else {
                "A/B"
            };

            div()
                .id("ab-compare-dropzone")
                .flex()
                .items_center()
                .gap(px(4.5))
                .h(px(26.0))
                .px(px(8.0))
                .rounded(px(8.0))
                .bg(bg)
                .border_1()
                .when(!is_active, |el| el.border_dashed())
                .border_color(border)
                .text_size(px(11.5))
                .font(if is_active {
                    ui_font_semibold()
                } else {
                    ui_font_medium()
                })
                .text_color(fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg).border_color(hover_border))
                .drag_over::<ExternalPaths>(move |s, _, _, _| {
                    s.border_color(drop_accent).bg(drop_soft)
                })
                .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                    if let Some(first) = paths.paths().first() {
                        cx.stop_propagation();
                        this.load_external_compare_path(first.clone(), cx);
                    }
                }))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        store.open_similarity_modal();
                        cx.notify();
                    });
                }))
                .child(icon(IconName::Image, 12.0, fg))
                .child(chip_label)
                .into_any_element()
        }
    }

    fn set_overlay_mode(&mut self, mode: CanvasOverlayMode, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            let next_forensic = match mode {
                CanvasOverlayMode::AiVisual(ai_mode) => {
                    ForensicCanvasOverlay::from_ai_visual_mode(ai_mode)
                }
                _ => ForensicCanvasOverlay::None,
            };
            if let Some(tab) = store.active_tab_mut() {
                if tab.overlay_mode != mode || tab.forensic_overlay != next_forensic {
                    tab.overlay_mode = mode;
                    tab.forensic_overlay = next_forensic;
                    cx.notify();
                }
            }
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn render_stage(
        &self,
        payload: CanvasPaintPayload,
        live_align_for_handles: Option<LiveDimensionAlign>,
        stego_spotlight: Option<&ActiveStegoSpotlight>,
        stego_carved_size: Option<(u32, u32)>,
        stego_chunk_locator: Option<Div>,
        compare_similarity_chip: Option<Div>,
        corner_badge_top: f32,
        has_decode_error: bool,
        repair_error_reason: Option<String>,
        can_undo: bool,
        external_name: Option<String>,
        hover_preview: HoverPreviewEffect,
        effective_overlay: CanvasOverlayMode,
        active_forensic_overlay: ForensicCanvasOverlay,
        top_floating: AnyElement,
        bottom_stack: Div,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Stateful<Div> {
        let geom_cell = self.last_geom.clone();
        let force_single = payload.live_align_active || payload.stego_single_stage;
        let is_split = !force_single
            && !payload.hold_original
            && payload.compare_mode == CompareMode::Split;
        let is_side = !force_single
            && !payload.hold_original
            && payload.compare_mode == CompareMode::SideBySide;
        let is_hover_preview = payload.is_hover_preview;
        let is_drag_sim = matches!(hover_preview, HoverPreviewEffect::DragSimulation(_));
        let is_preset_drop_active = matches!(
            &hover_preview,
            HoverPreviewEffect::DragSimulation(sim)
                if sim.slot_key == CANVAS_PRESET_DROP_SLOT_KEY
        );
        let show_static_decode_error = has_decode_error
            && !is_hover_preview
            && !is_drag_sim
            && !payload.live_align_active
            && stego_carved_size.is_none();

        let prev_stage_bounds = self.last_geom.get().stage_bounds;
        let has_prev_stage = f32::from(prev_stage_bounds.size.width) > 1.0
            && f32::from(prev_stage_bounds.size.height) > 1.0;
        let predicted_geom = has_prev_stage.then(|| compute_viewport_geometry(prev_stage_bounds, &payload));
        let align_handles: Vec<AnyElement> = match (live_align_for_handles, predicted_geom) {
            (Some(align), Some(geom)) => self.render_live_align_handles(
                align,
                geom,
                payload.pad_top,
                payload.pad_bottom,
                theme,
                cx,
            ),
            _ => Vec::new(),
        };
        let stego_callout: Option<AnyElement> = match (stego_spotlight, predicted_geom) {
            (Some(sp), Some(geom)) => self.render_stego_canvas_callout(
                sp,
                stego_carved_size,
                geom,
                payload.pad_top,
                payload.pad_bottom,
                lang,
                theme,
            ),
            _ => None,
        };

        let before_label: SharedString = if let Some(ref ext) = external_name {
            match lang {
                Lang::Zh => format!("外部图 · {ext}").into(),
                Lang::En => format!("Compare · {ext}").into(),
            }
        } else {
            tr(lang, "改前 · Before", "Before").into()
        };

        let after_label: SharedString = if active_forensic_overlay.is_active() {
            tr(
                lang,
                active_forensic_overlay.label_zh(),
                active_forensic_overlay.label_en(),
            )
            .into()
        } else {
            match effective_overlay {
                CanvasOverlayMode::Normal | CanvasOverlayMode::Channel(ChannelView::Rgba) => {
                    tr(lang, "改后 · After", "After").into()
                }
                CanvasOverlayMode::Channel(ChannelView::Red) => tr(lang, "红通道 (R)", "Red (R)").into(),
                CanvasOverlayMode::Channel(ChannelView::Green) => {
                    tr(lang, "绿通道 (G)", "Green (G)").into()
                }
                CanvasOverlayMode::Channel(ChannelView::Blue) => {
                    tr(lang, "蓝通道 (B)", "Blue (B)").into()
                }
                CanvasOverlayMode::Channel(ChannelView::Alpha) => {
                    tr(lang, "透明通道 (A)", "Alpha (A)").into()
                }
                CanvasOverlayMode::Channel(ChannelView::Matte(_)) => {
                    tr(lang, "衬底预览", "Matte").into()
                }
                CanvasOverlayMode::FilterHeatmap => tr(lang, "滤波热图", "Filter Heatmap").into(),
                CanvasOverlayMode::BitPlane { channel, bit } => {
                    format!("BitPlane {} · b{}", bitplane_channel_short(channel), bit).into()
                }
                CanvasOverlayMode::LsbHighlight => tr(lang, "LSB 隐写透视", "LSB Highlight").into(),
                CanvasOverlayMode::SubtleDiff => tr(lang, "微差高亮", "Subtle Diff").into(),
                CanvasOverlayMode::ApngOffsetPlot => {
                    tr(lang, "APNG 偏移散点图", "APNG Offset Plot").into()
                }
                CanvasOverlayMode::AiVisual(mode) => tr(lang, mode.label_zh(), mode.label_en()).into(),
            }
        };

        let drag_ring_color: Option<Hsla> = match &hover_preview {
            HoverPreviewEffect::DragSimulation(sim) => {
                if self.hover_decode_error.is_some() {
                    Some(theme.danger)
                } else {
                    Some(match sim.tone {
                        DragInsertionTone::Valid => theme.success,
                        DragInsertionTone::Snapped => theme.warning,
                        DragInsertionTone::Violation | DragInsertionTone::Delete => theme.danger,
                        DragInsertionTone::Inject => theme.accent,
                    })
                }
            }
            _ => None,
        };

        let drop_preset_accent = theme.accent;

        let mut stage = div()
            .id("canvas-viewport-stage")
            .relative()
            .flex()
            .flex_col()
            .size_full()
            .min_w_0()
            .min_h_0()
            .overflow_hidden()
            .bg(theme.canvas_bg);

        stage = match self.drag_mode {
            CanvasDragMode::SplitDivider => stage.cursor_ew_resize(),
            CanvasDragMode::Pan => stage.cursor_grabbing(),
            CanvasDragMode::AlignWidth { .. } => stage.cursor_col_resize(),
            CanvasDragMode::AlignHeight { .. } => stage.cursor_row_resize(),
            CanvasDragMode::AlignCorner { .. } => stage.cursor_nwse_resize(),
            CanvasDragMode::None if self.hovering_split => stage.cursor_ew_resize(),
            CanvasDragMode::None => stage.cursor_grab(),
        };

        stage
            .drag_over::<DraggedPresetBlock>(move |s, _, _, _| {
                s.border_2().border_color(drop_preset_accent.opacity(0.45))
            })
            .on_drag_move::<DraggedPresetBlock>(cx.listener(Self::handle_preset_drag_move))
            .on_drop(cx.listener(Self::handle_preset_drop))
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                if !paths.paths().is_empty() {
                    cx.stop_propagation();
                    this.open_dropped_paths_on_canvas(paths.paths().to_vec(), cx);
                }
            }))
            .on_mouse_down(MouseButton::Left, cx.listener(Self::handle_stage_mouse_down))
            .on_mouse_move(cx.listener(Self::handle_stage_mouse_move))
            .on_mouse_up(MouseButton::Left, cx.listener(Self::handle_stage_mouse_up))
            .on_mouse_up_out(MouseButton::Left, cx.listener(Self::handle_stage_mouse_up))
            .on_drag(CanvasDragToken, |_, _, _, cx| cx.new(|_| EmptyView))
            .on_drag_move::<CanvasDragToken>(cx.listener(Self::handle_stage_drag_move))
            .on_scroll_wheel(cx.listener(Self::handle_stage_scroll_wheel))
            .on_hover(cx.listener(|this, hovered: &bool, _window, cx| {
                if !*hovered {
                    let mut changed = false;
                    if this.hovering_split {
                        this.hovering_split = false;
                        changed = true;
                    }
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            if tab.pixel_sample.is_some() {
                                tab.pixel_sample = None;
                                cx.notify();
                            }
                        }
                    });
                    if changed {
                        cx.notify();
                    }
                }
            }))
            // 1. Full-bleed GPU-accelerated Canvas element
            .child(
                canvas(
                    move |stage_bounds: Bounds<Pixels>, _window, _cx| stage_bounds,
                    move |stage_bounds, _, window, _| {
                        let geom = compute_viewport_geometry(stage_bounds, &payload);
                        geom_cell.set(geom);
                        paint_canvas_stage(stage_bounds, geom, &payload, window);
                    },
                )
                .flex_1()
                .size_full(),
            )
            // 2. Soft sky-blue inset drop ring (or drag-simulation tone ring) when actively dragging
            .when_some(drag_ring_color, |el, ring_col| {
                let wash = ring_col.opacity(if is_preset_drop_active {
                    if theme.is_dark { 0.08 } else { 0.05 }
                } else {
                    0.0
                });
                el.child(
                    div()
                        .absolute()
                        .inset(px(12.0))
                        .rounded(px(16.0))
                        .border_2()
                        .when(is_preset_drop_active, |r| r.border_dashed())
                        .border_color(ring_col.opacity(if is_preset_drop_active { 0.78 } else { 0.52 }))
                        .bg(wash),
                )
            })
            // 2b. Interactive direct-drag edge & corner resize handles during live dimension alignment
            .children(align_handles)
            // 2c. On-canvas Deep Search callout pill anchored cleanly beside highlighted region / carved preview
            .when_some(stego_callout, |el, callout| el.child(callout))
            // 3. Top Floating Strip (strictly mutually exclusive: Top-Center Alert OR Top-Left Metadata)
            .child(top_floating)
            // 3b. Floating PNG Structure Locator Bar for ChunkStructure Deep Search spotlight
            .when_some(stego_chunk_locator, |el, bar| el.child(bar))
            // 3c. Floating A/B Compare Similarity Chip (safely below top strip / repair banner)
            .when_some(compare_similarity_chip, |el, chip| el.child(chip))
            // 4. Floating corner badges for Split / Side-by-Side (safely positioned below top strip)
            .when((is_split || is_side) && !show_static_decode_error && !is_drag_sim, |el| {
                el.child(
                    div()
                        .absolute()
                        .top(px(corner_badge_top))
                        .left(px(16.0))
                        .child(floating_hud_pill(before_label.clone(), theme)),
                )
                .child(
                    div()
                        .absolute()
                        .top(px(corner_badge_top))
                        .right(px(16.0))
                        .child(floating_hud_pill(after_label.clone(), theme)),
                )
            })
            // 5. Friendly Decode Error Overlay (e.g. Apple CgBI, truncated IDAT, bad signature, or glitch edits)
            .when(show_static_decode_error, |el| {
                let error_detail: SharedString = match repair_error_reason {
                    Some(reason) => match lang {
                        Lang::Zh => format!("原因：{reason} · 可一键智能修复或在修复工坊排查"),
                        Lang::En => {
                            format!("Cause: {reason} · Try One-Click Repair or open Repair Details")
                        }
                    }
                    .into(),
                    None => tr(
                        lang,
                        "可尝试一键智能修复损坏数据流、进入修复详情排查，或撤销上一步修改。",
                        "Try One-Click Repair to rescue the stream, open Repair Details, or undo the last edit.",
                    )
                    .into(),
                };

                el.child(
                    div()
                        .absolute()
                        .inset_0()
                        .flex()
                        .items_center()
                        .justify_center()
                        .p(px(24.0))
                        .child(
                            div()
                                .flex()
                                .flex_col()
                                .items_center()
                                .gap(px(8.0))
                                .max_w(px(420.0))
                                .p(px(18.0))
                                .rounded(px(RADIUS_CARD))
                                .bg(theme.card_bg.opacity(0.96))
                                .border_1()
                                .border_color(theme.danger.opacity(0.45))
                                .shadow(theme.floating_shadow())
                                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                .child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(5.0))
                                        .px(px(9.0))
                                        .py(px(3.0))
                                        .rounded(px(RADIUS_PILL))
                                        .bg(theme.danger_soft)
                                        .font(ui_font_semibold())
                                        .text_xs()
                                        .text_color(theme.danger)
                                        .whitespace_nowrap()
                                        .child(icon(IconName::AlertTriangle, 13.0, theme.danger))
                                        .child(tr(lang, "解码失败", "Decode Error")),
                                )
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_sm()
                                        .text_color(theme.text_primary)
                                        .text_center()
                                        .child(tr(
                                            lang,
                                            "当前 PNG 数据流无法渲染预览",
                                            "Unable to decode current PNG stream",
                                        )),
                                )
                                .child(
                                    div()
                                        .text_xs()
                                        .text_color(theme.text_secondary)
                                        .text_center()
                                        .child(error_detail),
                                )
                                .child(
                                    div()
                                        .flex()
                                        .flex_wrap()
                                        .items_center()
                                        .justify_center()
                                        .gap(px(8.0))
                                        .mt(px(4.0))
                                        .child(
                                            compact_button_with_icon(
                                                "canvas-err-auto-repair",
                                                IconName::Sparkles,
                                                tr(lang, "一键智能修复", "One-Click Repair"),
                                                ButtonVariant::Primary,
                                                false,
                                                theme,
                                            )
                                            .rounded(px(RADIUS_PILL))
                                            .px(px(12.0))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.run_one_click_repair(cx);
                                            })),
                                        )
                                        .when(can_undo, |row| {
                                            row.child(
                                                compact_button(
                                                    "canvas-err-undo",
                                                    tr(lang, "撤销上一步", "Undo Last Edit"),
                                                    ButtonVariant::Secondary,
                                                    false,
                                                    theme,
                                                )
                                                .rounded(px(RADIUS_PILL))
                                                .on_click(cx.listener(|this, _, _, cx| {
                                                    this.store.update(cx, |store, cx| {
                                                        if let Some(tab) = store.active_tab_mut() {
                                                            if let Some(lbl) = tab.undo() {
                                                                let msg = match store.prefs.lang {
                                                                    Lang::Zh => {
                                                                        format!("已撤销：{lbl}")
                                                                    }
                                                                    Lang::En => {
                                                                        format!("Undid: {lbl}")
                                                                    }
                                                                };
                                                                store.prefs.show_toast(
                                                                    ToastLevel::Info,
                                                                    msg,
                                                                );
                                                                cx.notify();
                                                            }
                                                        }
                                                    });
                                                })),
                                            )
                                        })
                                        .child(
                                            compact_button(
                                                "canvas-err-repair-lab",
                                                tr(lang, "修复详情", "Repair Details"),
                                                ButtonVariant::Secondary,
                                                false,
                                                theme,
                                            )
                                            .rounded(px(RADIUS_PILL))
                                            .on_click(cx.listener(|this, _, _, cx| {
                                                this.store.update(cx, |store, cx| {
                                                    store.jump_to_repair_studio();
                                                    cx.notify();
                                                });
                                            })),
                                        ),
                                ),
                        ),
                )
            })
            // 6. Centered Bottom Floating Stack (micro-pills + APNG strip + Floating Bottom Canvas Pill Bar)
            .child(bottom_stack)
    }

    #[allow(clippy::too_many_arguments)]
    fn render_floating_apng_strip(
        &self,
        cache: &ApngFrameCache,
        current_frame: usize,
        playing: bool,
        overlay_mode: CanvasOverlayMode,
        forensics_report: Option<&apng::ApngForensicsReport>,
        stage_w: f32,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let max_strip_w = (stage_w - 32.0).clamp(320.0, 680.0);

        // If APNG decoding failed completely and yielded 0 frames, surface a calm amber notice
        // instead of silently disappearing.
        if cache.frames.is_empty() {
            let notice = format_apng_warning_notice(cache, 0, lang).unwrap_or_else(|| {
                tr(
                    lang,
                    "APNG 动画帧无法完整解码，当前显示静态回退图",
                    "APNG frames could not be decoded, showing static fallback",
                )
                .to_string()
            });
            return div()
                .flex()
                .items_center()
                .gap(px(7.0))
                .w(px(max_strip_w))
                .max_w_full()
                .min_w_0()
                .px(px(10.0))
                .py(px(6.0))
                .rounded(px(14.0))
                .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
                .border_1()
                .border_color(theme.warning.opacity(if theme.is_dark { 0.50 } else { 0.36 }))
                .shadow(theme.floating_shadow())
                .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                .child(pill_badge("APNG", theme.warning_soft, theme.warning))
                .child(icon(IconName::AlertTriangle, 12.0, theme.warning))
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .font(ui_font_medium())
                        .text_size(px(11.5))
                        .text_color(theme.warning)
                        .child(notice),
                );
        }

        let frame_count = cache.frames.len().max(1);
        let safe_idx = current_frame.min(frame_count - 1);
        let cur_delay = cache.frames.get(safe_idx).map_or(0, |(_, ms, _, _)| *ms);
        let num_plays = cache.info.num_plays;
        let warning_notice_text = format_apng_warning_notice(cache, safe_idx, lang);

        let outliers: &[apng::ApngOutlierFrame] = forensics_report
            .map(|r| r.outlier_flash_frames.as_slice())
            .unwrap_or(&[]);
        let outlier_set: HashSet<usize> = outliers.iter().map(|f| f.frame_index).collect();
        let has_varying_offsets = forensics_report.is_some_and(|r| r.has_varying_offsets);
        let has_hidden_delay_text = forensics_report
            .is_some_and(|r| r.decoded_delay_num_ascii.is_some() || r.delay_binary_hint.is_some());
        let plot_active = overlay_mode == CanvasOverlayMode::ApngOffsetPlot;
        let cur_is_outlier = outlier_set.contains(&safe_idx);

        let frame_counter = match lang {
            Lang::Zh => format!("帧 {}/{}", safe_idx + 1, frame_count),
            Lang::En => format!("{}/{}", safe_idx + 1, frame_count),
        };
        let loop_badge = if num_plays == 0 {
            tr(lang, "无限循环", "∞ Loops").to_string()
        } else {
            match lang {
                Lang::Zh => format!("{num_plays} 次循环"),
                Lang::En => format!("{num_plays}× Loops"),
            }
        };

        let mut strip = div()
            .id("apng-frame-pill-strip")
            .flex()
            .flex_row()
            .items_center()
            .gap(px(4.0))
            .w_full()
            .min_w_0()
            .overflow_x_scroll()
            .track_scroll(&self.apng_strip_scroll)
            .py(px(1.0));

        for (idx, (_, delay_ms, frame_warnings, frame_truncated)) in cache.frames.iter().enumerate()
        {
            let selected = idx == safe_idx;
            let is_outlier = (!outlier_set.is_empty() && outlier_set.contains(&idx))
                || *frame_truncated
                || !frame_warnings.is_empty();
            let delay_val = *delay_ms;
            let ghost_theme = *theme;
            let drop_border = theme.indigo;
            let drop_bg = theme.indigo_soft;

            let (pill_bg, pill_border, pill_fg, delay_fg, hover_bg) = match (selected, is_outlier) {
                (true, true) => (
                    theme.warning_soft,
                    theme.warning,
                    theme.warning,
                    theme.warning,
                    theme.warning_soft,
                ),
                (false, true) => (
                    theme
                        .warning_soft
                        .opacity(if theme.is_dark { 0.72 } else { 0.88 }),
                    theme.warning,
                    theme.text_primary,
                    theme.warning,
                    theme.warning_soft,
                ),
                (true, false) => (
                    theme.accent_soft,
                    theme.accent,
                    theme.accent,
                    theme.accent.opacity(0.85),
                    theme.accent_soft,
                ),
                (false, false) => (
                    theme.subcard_bg,
                    theme.border,
                    theme.text_primary,
                    theme.text_muted,
                    theme.surface_hover,
                ),
            };

            let pill = div()
                .id(("apng-frame-pill", idx))
                .flex()
                .items_center()
                .gap(px(3.5))
                .h(px(23.0))
                .pl(px(6.0))
                .pr(px(7.5))
                .rounded(px(RADIUS_PILL))
                .bg(pill_bg)
                .border_1()
                .border_color(pill_border)
                .text_size(px(11.0))
                .font(mono_font())
                .text_color(pill_fg)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        if let Some(tab) = store.active_tab_mut() {
                            tab.apng_frame_index = idx;
                            tab.apng_playing = false;
                            if tab.overlay_mode == CanvasOverlayMode::ApngOffsetPlot {
                                if matches!(
                                    tab.stego_spotlight.as_ref().map(|s| &s.target),
                                    Some(DeepSearchTarget::ApngOffsetPlot { .. })
                                ) {
                                    tab.clear_stego_spotlight();
                                } else {
                                    tab.overlay_mode = CanvasOverlayMode::Normal;
                                }
                            }
                            cx.notify();
                        }
                    });
                }))
                .on_drag(DraggedApngFrame { frame_index: idx }, move |dragged, _, _, cx| {
                    cx.new(|_| ApngFrameDragGhost {
                        frame_number: dragged.frame_index + 1,
                        delay_ms: delay_val,
                        lang,
                        theme: ghost_theme,
                    })
                })
                .drag_over::<DraggedApngFrame>(move |s, _, _, _| {
                    s.border_color(drop_border).bg(drop_bg)
                })
                .on_drop(cx.listener(
                    move |this, dragged: &DraggedApngFrame, _window, cx| {
                        this.reorder_apng_frame(dragged.frame_index, idx, cx);
                    },
                ))
                .child(icon(
                    IconName::GripVertical,
                    10.0,
                    if is_outlier {
                        theme.warning
                    } else {
                        theme.text_muted
                    },
                ))
                .child(format!("#{}", idx + 1))
                .child(div().text_color(delay_fg).child(format!("{delay_val}ms")));

            strip = strip.child(pill);
        }

        // Optional compact amber quick-jump strip when outlier flash frames are detected
        let flash_jump_strip: Option<Div> = (!outliers.is_empty()).then(|| {
            let max_chips = 12usize;
            let mut row = div()
                .flex()
                .flex_wrap()
                .items_center()
                .gap(px(4.0))
                .w_full()
                .px(px(7.0))
                .py(px(3.5))
                .rounded(px(9.0))
                .bg(theme
                    .warning_soft
                    .opacity(if theme.is_dark { 0.65 } else { 0.85 }))
                .border_1()
                .border_color(theme.warning.opacity(if theme.is_dark { 0.45 } else { 0.34 }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(4.0))
                        .font(ui_font_semibold())
                        .text_size(px(11.0))
                        .text_color(theme.warning)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(icon(IconName::Zap, 11.0, theme.warning))
                        .child(tr(lang, "闪现帧:", "Flash:")),
                );

            for outlier in outliers.iter().take(max_chips) {
                let target_idx = outlier.frame_index.min(frame_count - 1);
                let is_active = safe_idx == target_idx;
                let chip_bg = if is_active {
                    theme.warning
                } else {
                    theme.card_bg.opacity(if theme.is_dark { 0.90 } else { 0.96 })
                };
                let chip_fg = if is_active {
                    theme.text_on_accent
                } else {
                    theme.warning
                };
                let chip_border = if is_active {
                    theme.warning
                } else {
                    theme.warning.opacity(if theme.is_dark { 0.50 } else { 0.40 })
                };
                let chip_hover = if is_active {
                    theme.warning
                } else {
                    theme.warning.opacity(if theme.is_dark { 0.24 } else { 0.14 })
                };

                row = row.child(
                    div()
                        .id(("apng-flash-jump", target_idx))
                        .flex()
                        .items_center()
                        .justify_center()
                        .h(px(20.0))
                        .px(px(6.5))
                        .rounded(px(RADIUS_PILL))
                        .bg(chip_bg)
                        .border_1()
                        .border_color(chip_border)
                        .font(mono_font())
                        .text_size(px(11.0))
                        .text_color(chip_fg)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .cursor_pointer()
                        .hover(move |s| s.bg(chip_hover))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.apng_strip_scroll.scroll_to_item(target_idx);
                            this.store.update(cx, |store, cx| {
                                if let Some(tab) = store.active_tab_mut() {
                                    tab.apng_frame_index = target_idx;
                                    tab.apng_playing = false;
                                    if tab.overlay_mode == CanvasOverlayMode::ApngOffsetPlot {
                                        if matches!(
                                            tab.stego_spotlight.as_ref().map(|s| &s.target),
                                            Some(DeepSearchTarget::ApngOffsetPlot { .. })
                                        ) {
                                            tab.clear_stego_spotlight();
                                        } else {
                                            tab.overlay_mode = CanvasOverlayMode::Normal;
                                        }
                                    }
                                    cx.notify();
                                }
                            });
                        }))
                        .child(format!("#{}", target_idx + 1)),
                );
            }

            if outliers.len() > max_chips {
                let extra = outliers.len() - max_chips;
                row = row.child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .text_color(theme.warning)
                        .whitespace_nowrap()
                        .child(format!("+{extra}")),
                );
            }

            row
        });

        let offset_plot_toggle = has_varying_offsets.then(|| {
            compact_button_with_icon(
                "apng-offset-plot-toggle",
                IconName::Scan,
                tr(lang, "偏移散点图", "Offset Plot"),
                if plot_active {
                    ButtonVariant::Primary
                } else {
                    ButtonVariant::SoftAccent
                },
                plot_active,
                theme,
            )
            .h(px(23.0))
            .px(px(8.0))
            .rounded(px(RADIUS_PILL))
            .on_click(cx.listener(|this, _, _, cx| {
                this.store.update(cx, |store, cx| {
                    if let Some(tab) = store.active_tab_mut() {
                        if tab.overlay_mode == CanvasOverlayMode::ApngOffsetPlot
                            && !tab.hold_original
                            && tab.compare_mode != CompareMode::DiffHeatmap
                        {
                            tab.overlay_mode = CanvasOverlayMode::Normal;
                        } else {
                            tab.overlay_mode = CanvasOverlayMode::ApngOffsetPlot;
                            tab.forensic_overlay = ForensicCanvasOverlay::None;
                            tab.hold_original = false;
                            if matches!(
                                tab.compare_mode,
                                CompareMode::DiffHeatmap | CompareMode::HoldOriginal
                            ) {
                                tab.compare_mode = CompareMode::SingleModified;
                            }
                            tab.reset_view();
                        }
                        cx.notify();
                    }
                });
            }))
        });

        let delay_text_badge = has_hidden_delay_text.then(|| {
            let hover_bg = theme.warning.opacity(if theme.is_dark { 0.28 } else { 0.16 });
            let border_col = theme.warning.opacity(if theme.is_dark { 0.50 } else { 0.38 });
            div()
                .id("apng-delay-hidden-text-badge")
                .flex()
                .items_center()
                .gap(px(4.5))
                .h(px(23.0))
                .px(px(8.0))
                .rounded(px(RADIUS_PILL))
                .bg(theme.warning_soft)
                .border_1()
                .border_color(border_col)
                .font(ui_font_semibold())
                .text_size(px(11.0))
                .text_color(theme.warning)
                .whitespace_nowrap()
                .flex_shrink_0()
                .cursor_pointer()
                .hover(move |s| s.bg(hover_bg))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |store, cx| {
                        store.open_rail_tab(ToolRailTab::Forensics);
                        cx.notify();
                    });
                }))
                .child(icon(IconName::FileText, 11.0, theme.warning))
                .child(tr(lang, "延迟含隐藏文本", "Hidden Delay Text"))
        });

        let warning_notice_banner: Option<Div> = warning_notice_text.map(|msg| {
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .w_full()
                .px(px(7.0))
                .py(px(3.5))
                .rounded(px(9.0))
                .bg(theme
                    .warning_soft
                    .opacity(if theme.is_dark { 0.65 } else { 0.85 }))
                .border_1()
                .border_color(theme.warning.opacity(if theme.is_dark { 0.45 } else { 0.34 }))
                .child(icon(IconName::AlertTriangle, 11.0, theme.warning))
                .child(
                    div()
                        .min_w_0()
                        .truncate()
                        .font(ui_font_medium())
                        .text_size(px(11.0))
                        .text_color(theme.warning)
                        .child(msg),
                )
        });

        let show_reorder_hint =
            stage_w >= 640.0 && !has_varying_offsets && !has_hidden_delay_text;

        div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w(px(max_strip_w))
            .max_w_full()
            .min_w_0()
            .px(px(10.0))
            .py(px(6.0))
            .rounded(px(14.0))
            .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
            .border_1()
            .border_color(theme.indigo.opacity(if theme.is_dark { 0.42 } else { 0.28 }))
            .shadow(theme.floating_shadow())
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .child(
                div()
                    .flex()
                    .flex_wrap()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(4.5))
                            .flex_shrink_0()
                            .child(pill_badge("APNG", theme.indigo_soft, theme.indigo))
                            .child(
                                compact_button_with_icon(
                                    "apng-play-pause",
                                    if playing {
                                        IconName::Pause
                                    } else {
                                        IconName::Play
                                    },
                                    if playing {
                                        tr(lang, "暂停", "Pause")
                                    } else {
                                        tr(lang, "播放", "Play")
                                    },
                                    if playing {
                                        ButtonVariant::Primary
                                    } else {
                                        ButtonVariant::SoftAccent
                                    },
                                    playing,
                                    theme,
                                )
                                .h(px(23.0))
                                .px(px(8.0))
                                .rounded(px(RADIUS_PILL))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.store.update(cx, |store, cx| {
                                        if let Some(tab) = store.active_tab_mut() {
                                            let (next_playing, next_frame) =
                                                toggle_apng_playback_state(
                                                    tab.apng_playing,
                                                    tab.apng_frame_index,
                                                    frame_count,
                                                );
                                            tab.apng_playing = next_playing;
                                            tab.apng_frame_index = next_frame;
                                            if tab.apng_playing
                                                && tab.overlay_mode
                                                    == CanvasOverlayMode::ApngOffsetPlot
                                            {
                                                if matches!(
                                                    tab.stego_spotlight.as_ref().map(|s| &s.target),
                                                    Some(DeepSearchTarget::ApngOffsetPlot { .. })
                                                ) {
                                                    tab.clear_stego_spotlight();
                                                } else {
                                                    tab.overlay_mode = CanvasOverlayMode::Normal;
                                                }
                                            }
                                            cx.notify();
                                        }
                                    });
                                })),
                            )
                            .child(
                                icon_only_button(
                                    "apng-prev",
                                    IconName::SkipBack,
                                    12.0,
                                    ButtonVariant::Ghost,
                                    false,
                                    theme,
                                )
                                .h(px(23.0))
                                .w(px(24.0))
                                .rounded(px(7.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.store.update(cx, |store, cx| {
                                        if let Some(tab) = store.active_tab_mut() {
                                            tab.apng_playing = false;
                                            tab.apng_frame_index = if tab.apng_frame_index == 0 {
                                                frame_count.saturating_sub(1)
                                            } else {
                                                tab.apng_frame_index - 1
                                            };
                                            if tab.overlay_mode == CanvasOverlayMode::ApngOffsetPlot
                                            {
                                                if matches!(
                                                    tab.stego_spotlight.as_ref().map(|s| &s.target),
                                                    Some(DeepSearchTarget::ApngOffsetPlot { .. })
                                                ) {
                                                    tab.clear_stego_spotlight();
                                                } else {
                                                    tab.overlay_mode = CanvasOverlayMode::Normal;
                                                }
                                            }
                                            cx.notify();
                                        }
                                    });
                                })),
                            )
                            .child(
                                icon_only_button(
                                    "apng-next",
                                    IconName::SkipForward,
                                    12.0,
                                    ButtonVariant::Ghost,
                                    false,
                                    theme,
                                )
                                .h(px(23.0))
                                .w(px(24.0))
                                .rounded(px(7.0))
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.store.update(cx, |store, cx| {
                                        if let Some(tab) = store.active_tab_mut() {
                                            tab.apng_playing = false;
                                            tab.apng_frame_index =
                                                (tab.apng_frame_index + 1) % frame_count;
                                            if tab.overlay_mode == CanvasOverlayMode::ApngOffsetPlot
                                            {
                                                if matches!(
                                                    tab.stego_spotlight.as_ref().map(|s| &s.target),
                                                    Some(DeepSearchTarget::ApngOffsetPlot { .. })
                                                ) {
                                                    tab.clear_stego_spotlight();
                                                } else {
                                                    tab.overlay_mode = CanvasOverlayMode::Normal;
                                                }
                                            }
                                            cx.notify();
                                        }
                                    });
                                })),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(11.5))
                                    .text_color(theme.text_primary)
                                    .whitespace_nowrap()
                                    .ml(px(2.0))
                                    .child(frame_counter),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(11.0))
                                    .text_color(if cur_is_outlier {
                                        theme.warning
                                    } else {
                                        theme.text_muted
                                    })
                                    .whitespace_nowrap()
                                    .child(format!("{cur_delay}ms")),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .flex_shrink_0()
                            .when_some(offset_plot_toggle, |el, btn| el.child(btn))
                            .when_some(delay_text_badge, |el, badge| el.child(badge))
                            .when(show_reorder_hint, |el| {
                                el.child(
                                    div()
                                        .text_size(px(11.0))
                                        .text_color(theme.text_muted)
                                        .whitespace_nowrap()
                                        .child(tr(lang, "拖拽帧重排", "Drag to reorder")),
                                )
                            })
                            .child(pill_badge(
                                loop_badge,
                                theme.slate_badge_bg,
                                theme.slate_badge_fg,
                            )),
                    ),
            )
            .when_some(warning_notice_banner, |el, row| el.child(row))
            .when_some(flash_jump_strip, |el, row| el.child(row))
            .child(strip)
    }
}

impl Render for CanvasView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // 0. Stale Drag Guard: if GPUI has no active drag (e.g. cancelled with Escape or dropped
        //    outside the window), clear any stuck DragSimulation preview before syncing textures.
        if !cx.has_active_drag() {
            let has_stale_drag_sim = self.store.read(cx).active_tab().is_some_and(|tab| {
                matches!(tab.hover_preview, HoverPreviewEffect::DragSimulation(_))
            });
            if has_stale_drag_sim {
                self.store.update(cx, |store, _| {
                    if let Some(tab) = store.active_tab_mut() {
                        tab.clear_drag_simulation();
                    }
                });
            }
        }

        // Always refresh textures, overlays, hover previews, APNG frames, and drain stale GPU handles first
        self.sync_textures_and_caches(window, cx);
        self.sync_apng_playback(cx);

        let (theme, lang, drawer_open, active_snapshot) = {
            let store = self.store.read(cx);
            let theme = store.prefs.theme_colors();
            let lang = store.prefs.lang;
            let drawer_open = store.prefs.drawer_open;

            let snap = store.active_tab().map(|tab| {
                let effective_overlay = tab.hover_preview.effective_overlay(tab.overlay_mode);

                let apng_frame = self
                    .apng_cache
                    .as_ref()
                    .filter(|c| c.tab_id == tab.id && !c.frames.is_empty())
                    .and_then(|c| {
                        let idx = tab.apng_frame_index.min(c.frames.len() - 1);
                        let (active_idx, img) = c.active_gpu_frame.as_ref()?;
                        if *active_idx != idx {
                            return None;
                        }
                        let buf = &c.frames[idx].0;
                        Some((img.clone(), (buf.width, buf.height)))
                    });

                // Resolve effective After image: hover preview > live align > overlay > APNG frame > mod_img
                let is_hover_preview = tab.hover_preview.is_active() && tab.hover_img.is_some();
                let hover_decode_broken = matches!(
                    tab.hover_preview,
                    HoverPreviewEffect::DragSimulation(_)
                ) && self.hover_decode_error.is_some();

                let stream_len_fallback = self
                    .align_stream_cache
                    .as_ref()
                    .filter(|(id, rev, _)| *id == tab.id && *rev == tab.render_revision)
                    .and_then(|(_, _, s)| s.as_ref())
                    .map(|s| s.raw_bytes.len());
                let resolved_live_align = tab
                    .live_align
                    .map(|align| resolve_live_align_with_fallback(align, stream_len_fallback));

                let is_holding_tab =
                    tab.hold_original || tab.compare_mode == CompareMode::HoldOriginal;
                let live_align_preview = if let Some(align) = resolved_live_align {
                    if !tab.hover_preview.is_active() && !is_holding_tab {
                        self.align_render_cache
                            .as_ref()
                            .filter(|(k, _, _)| {
                                *k == (tab.id, tab.render_revision, align.width, align.height)
                            })
                            .map(|(_, img, sz)| (img.clone(), *sz))
                    } else {
                        None
                    }
                } else {
                    None
                };
                let live_align_rendering = live_align_preview.is_some();

                let active_spotlight = if !tab.hover_preview.is_active()
                    && !is_holding_tab
                    && resolved_live_align.is_none()
                {
                    tab.stego_spotlight.clone()
                } else {
                    None
                };

                let stego_overlay_preview = active_spotlight.as_ref().and_then(|sp| {
                    matches!(&sp.target, DeepSearchTarget::PixelRegion(_)).then(|| {
                        self.stego_overlay_cache
                            .as_ref()
                            .filter(|(k, _, _)| {
                                *k == (tab.id, tab.render_revision, sp.finding_id, sp.visual_mode)
                            })
                            .map(|(_, img, sz)| (img.clone(), *sz))
                    })?
                });

                let stego_carved_preview = active_spotlight.as_ref().and_then(|sp| {
                    let has_carved = sp.show_carved_preview
                        && matches!(
                            &sp.target,
                            DeepSearchTarget::ChunkStructure {
                                preview_png_bytes: Some(_),
                                ..
                            } | DeepSearchTarget::PixelBufferCarved {
                                preview_png_bytes: Some(_),
                                ..
                            }
                        );
                    if has_carved {
                        self.stego_carved_cache
                            .as_ref()
                            .filter(|(k, _, _)| *k == (tab.id, tab.render_revision, sp.finding_id))
                            .map(|(_, img, sz)| (img.clone(), *sz))
                    } else {
                        None
                    }
                });
                let stego_carved_size = stego_carved_preview.as_ref().map(|(_, sz)| *sz);

                let chunk_locator_nodes = match active_spotlight.as_ref().map(|s| &s.target) {
                    Some(DeepSearchTarget::ChunkStructure {
                        chunk_indices,
                        file_offset,
                        ..
                    }) => build_chunk_locator_nodes(&tab.doc, chunk_indices, *file_offset, lang),
                    _ => Vec::new(),
                };

                let active_forensic =
                    resolve_active_forensic_overlay(tab.forensic_overlay, tab.overlay_mode);
                let neural_ensemble = tab
                    .authenticity_cache
                    .as_ref()
                    .and_then(|c| c.report.neural_ensemble.as_ref());
                let forensic_overlay_preview = if !is_holding_tab && active_forensic.is_active() {
                    let expected_key = forensic_overlay_cache_key(
                        tab.id,
                        tab.content_revision,
                        active_forensic,
                        tab.ela_quality,
                        tab.ela_scale,
                        neural_ensemble,
                    );
                    self.forensic_overlay_cache
                        .as_ref()
                        .filter(|(k, _, _)| *k == expected_key)
                        .map(|(_, img, sz)| (img.clone(), *sz))
                } else {
                    None
                };

                let copy_move_match_count = tab
                    .authenticity_cache
                    .as_ref()
                    .map(|c| c.report.copy_move.matches.len());
                let neural_local_summary = neural_ensemble.map(NeuralLocalHudSummary::from_report);
                let ensemble_running = tab
                    .authenticity_cache
                    .as_ref()
                    .is_some_and(|c| c.ensemble_running);
                let ensemble_progress_text = tab
                    .authenticity_cache
                    .as_ref()
                    .and_then(|c| c.ensemble_progress_text.clone());

                let (after_img, after_size) = if is_hover_preview {
                    let sz = self
                        .hover_img_size
                        .or_else(|| {
                            tab.mod_decode
                                .as_ref()
                                .map(|d| (d.image.width, d.image.height))
                        })
                        .unwrap_or((1, 1));
                    (tab.hover_img.clone(), sz)
                } else if let Some((align_img, align_sz)) = live_align_preview {
                    (Some(align_img), align_sz)
                } else if let Some((ov_img, ov_sz)) = stego_overlay_preview {
                    (Some(ov_img), ov_sz)
                } else if let Some((carved_img, carved_sz)) = stego_carved_preview {
                    (Some(carved_img), carved_sz)
                } else if let Some((f_img, f_sz)) = forensic_overlay_preview {
                    (Some(f_img), f_sz)
                } else if is_overlay_active(tab.overlay_mode) && tab.overlay_img.is_some() {
                    let sz = self
                        .overlay_img_size
                        .or_else(|| {
                            tab.mod_decode
                                .as_ref()
                                .map(|d| (d.image.width, d.image.height))
                        })
                        .unwrap_or((1, 1));
                    (tab.overlay_img.clone(), sz)
                } else if let Some((frame_img, frame_sz)) = apng_frame {
                    (Some(frame_img), frame_sz)
                } else {
                    let sz = tab
                        .mod_decode
                        .as_ref()
                        .map(|d| (d.image.width, d.image.height))
                        .unwrap_or((1, 1));
                    (tab.mod_img.clone(), sz)
                };

                let orig_size = tab
                    .orig_decode
                    .as_ref()
                    .map(|d| (d.image.width, d.image.height))
                    .unwrap_or(after_size);

                // Resolve Before image: external comparison PNG > original document
                let (before_img, before_size, external_name) =
                    if let Some((ref name, ref buf, ref img)) = tab.compare_external {
                        (
                            Some(img.clone()),
                            (buf.width, buf.height),
                            Some(name.clone()),
                        )
                    } else {
                        (tab.orig_img.clone(), orig_size, None)
                    };

                let aligned_diff_override = (tab.compare_mode == CompareMode::DiffHeatmap)
                    .then(|| {
                        let da = tab
                            .mod_decode
                            .as_ref()
                            .map(|d| (d.image.width, d.image.height))?;
                        let db = tab
                            .compare_external
                            .as_ref()
                            .map(|(_, b, _)| (b.width, b.height))
                            .or_else(|| {
                                tab.orig_decode
                                    .as_ref()
                                    .map(|d| (d.image.width, d.image.height))
                            })?;
                        if da == db {
                            return None;
                        }
                        let expected_key = (
                            tab.id,
                            tab.render_revision,
                            tab.similarity_align_mode,
                            da,
                            db,
                        );
                        self.aligned_diff_cache
                            .as_ref()
                            .filter(|(k, _, _)| *k == expected_key)
                            .map(|(_, img, sz)| (img.clone(), *sz))
                    })
                    .flatten();

                let (diff_img, diff_size) = match aligned_diff_override {
                    Some((img, sz)) => (Some(img), sz),
                    None => (
                        tab.diff_img.clone(),
                        (after_size.0.max(before_size.0), after_size.1.max(before_size.1)),
                    ),
                };

                let is_png = tab.is_png();
                let ihdr_info = is_png.then(|| {
                    tab.mod_decode
                        .as_ref()
                        .map(|d| d.ihdr)
                        .or_else(|| tab.doc.parse_ihdr())
                })
                .flatten();
                let bit_depth = ihdr_info.map_or(8, |ihdr| ihdr.bit_depth);
                let ihdr_badge = if is_png {
                    ihdr_info.map(|ihdr| {
                        format!(
                            "{}×{} · {} {}b",
                            ihdr.width,
                            ihdr.height,
                            short_color_type_label(ihdr.color_type, lang),
                            ihdr.bit_depth,
                        )
                    })
                } else {
                    let dims = tab
                        .mod_decode
                        .as_ref()
                        .or(tab.orig_decode.as_ref())
                        .map(|d| (d.image.width, d.image.height));
                    Some(format_non_png_metadata_badge(dims, tab.source_format))
                };
                let dpi_badge = if is_png {
                    tab.mod_decode.as_ref().and_then(|d| format_phys_dpi(d.phys))
                } else {
                    None
                };

                let filter_stats =
                    if is_png && effective_overlay == CanvasOverlayMode::FilterHeatmap {
                        tab.mod_decode
                            .as_ref()
                            .filter(|d| !d.raw_scanline_filters.is_empty())
                            .map(|d| forensics::analyze_scanline_filters(&d.raw_scanline_filters))
                    } else {
                        None
                    };

                let (persistent_order_notes, persistent_partial_rows) = if is_png {
                    tab.mod_decode
                        .as_ref()
                        .map(|d| (d.order_notes.clone(), d.partial_rows))
                        .unwrap_or_default()
                } else {
                    (Vec::new(), None)
                };

                let curr_bytes = if is_png {
                    tab.estimated_disk_size()
                } else {
                    tab.raw_source_bytes
                        .as_ref()
                        .map_or_else(|| tab.estimated_disk_size(), Vec::len)
                };

                ActiveCanvasSnapshot {
                    tab_id: tab.id,
                    is_png,
                    compare_mode: tab.compare_mode,
                    hold_original: tab.hold_original,
                    overlay_mode: tab.overlay_mode,
                    effective_overlay,
                    forensic_overlay: active_forensic,
                    ela_quality: tab.ela_quality,
                    ela_scale: tab.ela_scale,
                    copy_move_match_count,
                    neural_local_summary,
                    ensemble_running,
                    ensemble_progress_text,
                    hover_preview: tab.hover_preview.clone(),
                    live_align: if is_png { resolved_live_align } else { None },
                    live_align_rendering: is_png && live_align_rendering,
                    stego_spotlight: if is_png { active_spotlight } else { None },
                    stego_carved_size: if is_png { stego_carved_size } else { None },
                    chunk_locator_nodes: if is_png {
                        chunk_locator_nodes
                    } else {
                        Vec::new()
                    },
                    fit_to_view: tab.fit_to_view,
                    zoom: tab.zoom,
                    pan_x: tab.pan_x,
                    pan_y: tab.pan_y,
                    split_ratio: tab.split_ratio,
                    pixel_sample: if (is_png && (live_align_rendering || stego_carved_size.is_some()))
                        || overlay_suppresses_pixel_inspector(effective_overlay)
                        || active_forensic == ForensicCanvasOverlay::FftSpectrum
                    {
                        None
                    } else {
                        tab.pixel_sample.clone()
                    },
                    curr_bytes,
                    muted_chunk_count: if is_png { tab.muted_chunk_ids.len() } else { 0 },
                    has_decode_error: tab.mod_decode.is_none(),
                    can_undo: is_png && tab.can_undo(),
                    can_redo: is_png && tab.can_redo(),
                    apng_frame_index: tab.apng_frame_index,
                    apng_playing: tab.apng_playing,
                    after_img,
                    after_size,
                    before_img,
                    before_size,
                    orig_img: tab.orig_img.clone(),
                    orig_size,
                    diff_img,
                    diff_size,
                    is_hover_preview,
                    hover_decode_broken,
                    ihdr_badge,
                    bit_depth,
                    dpi_badge,
                    external_name,
                    compare_similarity_summary: tab.compare_similarity_summary.clone(),
                    filter_stats,
                    persistent_order_notes,
                    persistent_partial_rows,
                }
            });

            (theme, lang, drawer_open, snap)
        };

        let Some(snap) = active_snapshot else {
            return div()
                .flex()
                .items_center()
                .justify_center()
                .size_full()
                .bg(theme.canvas_bg)
                .text_sm()
                .text_color(theme.text_muted)
                .child(tr(lang, "尚未打开图片", "No image open"))
                .into_any_element();
        };

        let last_geom = self.last_geom.get();
        let display_scale = if snap.fit_to_view && last_geom.effective_scale > 0.01 {
            last_geom.effective_scale
        } else {
            snap.zoom
        };

        // Estimate stage width immediately (matches V2 shell's 56px rail + 316/296px drawer)
        let viewport_w = f32::from(window.viewport_size().width);
        let drawer_w = if viewport_w < 1220.0 { 296.0 } else { 316.0 };
        let est_stage_w = if drawer_open {
            (viewport_w - 56.0 - drawer_w).max(320.0)
        } else {
            (viewport_w - 56.0).max(320.0)
        };
        let measured_stage_w = f32::from(last_geom.stage_bounds.size.width);
        let stage_w = if measured_stage_w > 10.0 && (measured_stage_w - est_stage_w).abs() < 80.0 {
            measured_stage_w
        } else {
            est_stage_w
        };

        let is_holding = snap.hold_original || snap.compare_mode == CompareMode::HoldOriginal;
        let is_comparing = is_holding
            || matches!(
                snap.compare_mode,
                CompareMode::Split | CompareMode::SideBySide | CompareMode::HoldOriginal
            );
        let is_diff = !is_holding && snap.compare_mode == CompareMode::DiffHeatmap;
        let is_drag_sim = matches!(snap.hover_preview, HoverPreviewEffect::DragSimulation(_));
        let show_static_decode_error = snap.has_decode_error
            && !snap.is_hover_preview
            && !is_drag_sim
            && !snap.live_align_rendering;
        let is_bits_mode = matches!(
            snap.overlay_mode,
            CanvasOverlayMode::BitPlane { .. } | CanvasOverlayMode::LsbHighlight
        );

        let active_diag = if snap.is_png {
            self.repair_diag_cache
                .as_ref()
                .filter(|(id, _, _)| *id == snap.tab_id)
                .map(|(_, _, diag)| diag)
        } else {
            None
        };

        let repair_error_reason = active_diag.and_then(|diag| {
            diag.issues
                .iter()
                .find(|i| i.severity == ValidationSeverity::Error)
                .or_else(|| diag.issues.first())
                .map(|issue| match lang {
                    Lang::Zh => issue.title_zh.clone(),
                    Lang::En => issue.title_en.clone(),
                })
        });

        // Top Floating Strip: STRICT mutual exclusivity between Top-Center Alert and Top-Left Metadata
        let hover_badge_text = if is_drag_sim {
            None
        } else {
            hover_preview_badge_label(&snap.hover_preview, lang)
        };

        let top_center_banner: Option<AnyElement> =
            if let HoverPreviewEffect::DragSimulation(sim) = &snap.hover_preview {
                Some(
                    render_live_drag_banner(
                        sim,
                        &self.hover_order_notes,
                        self.hover_partial_rows,
                        self.hover_decode_error.as_deref(),
                        lang,
                        &theme,
                    )
                    .into_any_element(),
                )
            } else if let Some(badge_txt) = hover_badge_text {
                Some(
                    div()
                        .absolute()
                        .top(px(12.0))
                        .left(px(16.0))
                        .right(px(16.0))
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .px(px(12.0))
                                .py(px(5.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.success_soft.opacity(0.95))
                                .border_1()
                                .border_color(theme.success.opacity(0.55))
                                .shadow(theme.floating_shadow())
                                .font(ui_font_semibold())
                                .text_xs()
                                .text_color(theme.success)
                                .child(status_dot(theme.success))
                                .child(badge_txt),
                        )
                        .into_any_element(),
                )
            } else if is_holding {
                Some(
                    div()
                        .absolute()
                        .top(px(12.0))
                        .left(px(16.0))
                        .right(px(16.0))
                        .flex()
                        .justify_center()
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .px(px(12.0))
                                .py(px(5.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(theme.warning_soft.opacity(0.95))
                                .border_1()
                                .border_color(theme.warning.opacity(0.55))
                                .shadow(theme.floating_shadow())
                                .font(ui_font_semibold())
                                .text_xs()
                                .text_color(theme.warning)
                                .child(status_dot(theme.warning))
                                .child(tr(lang, "查看原图 · Original", "Viewing Original")),
                        )
                        .into_any_element(),
                )
            } else if let Some(diag) = active_diag.filter(|d| d.is_damaged) {
                Some(
                    self.render_floating_repair_alert(diag, lang, &theme, cx)
                        .into_any_element(),
                )
            } else if !show_static_decode_error && !snap.persistent_order_notes.is_empty() {
                self.render_persistent_order_notes_banner(
                    &snap.persistent_order_notes,
                    snap.persistent_partial_rows,
                    snap.muted_chunk_count,
                    lang,
                    &theme,
                    cx,
                )
                .map(IntoElement::into_any_element)
            } else {
                None
            };

        let has_top_center_banner = top_center_banner.is_some();
        let top_floating: AnyElement = match top_center_banner {
            Some(banner) => banner,
            None => {
                let meta_text = format_top_left_metadata(
                    snap.ihdr_badge.as_deref(),
                    snap.dpi_badge.as_deref(),
                    snap.curr_bytes,
                );
                self.render_top_left_metadata_capsule(
                    meta_text,
                    snap.muted_chunk_count,
                    lang,
                    &theme,
                    cx,
                )
                .into_any_element()
            }
        };

        let active_apng_forensics = if snap.is_png {
            self.apng_forensics_cache
                .as_ref()
                .filter(|(id, _, _)| *id == snap.tab_id)
                .and_then(|(_, _, rep)| rep.as_ref())
        } else {
            None
        };

        let stego_spotlight_active = snap.is_png && snap.stego_spotlight.is_some();
        let hud_forensic_overlay = if snap.forensic_overlay.is_active() {
            snap.forensic_overlay
        } else if let CanvasOverlayMode::AiVisual(ai_mode) = snap.effective_overlay {
            ForensicCanvasOverlay::from_ai_visual_mode(ai_mode)
        } else {
            ForensicCanvasOverlay::None
        };

        // Contextual floating micro-pill above the bottom bar (Live Align, Deep Search Spotlight, Bit-Plane, Filter Legend, Subtle Diff, APNG Offset Plot, Diff Legend, Forensic Canvas HUD, or Channel)
        let context_micro_pill: Option<Div> = if let Some(align) = snap.live_align.filter(|_| snap.is_png) {
            Some(self.render_live_align_micro_pill(align, lang, &theme, cx))
        } else if let Some(sp) = snap.stego_spotlight.as_ref().filter(|_| snap.is_png) {
            Some(self.render_stego_spotlight_micro_pill(
                sp,
                snap.apng_frame_index,
                stage_w,
                lang,
                &theme,
                cx,
            ))
        } else if snap.is_png && is_bits_mode && !is_diff {
            Some(self.render_bitplane_micro_pill(
                snap.overlay_mode,
                snap.bit_depth,
                lang,
                &theme,
                cx,
            ))
        } else if snap.is_png && snap.effective_overlay == CanvasOverlayMode::FilterHeatmap && !is_diff {
            snap.filter_stats
                .map(|stats| render_filter_legend(stats, lang, &theme))
        } else if snap.effective_overlay == CanvasOverlayMode::SubtleDiff && !is_diff {
            Some(self.render_subtle_diff_micro_pill(lang, &theme, cx))
        } else if snap.is_png && snap.effective_overlay == CanvasOverlayMode::ApngOffsetPlot && !is_diff {
            let point_count = active_apng_forensics.map_or(0, |r| r.offset_points.len());
            Some(self.render_apng_offset_plot_micro_pill(point_count, lang, &theme, cx))
        } else if is_diff && !show_static_decode_error {
            Some(render_diff_legend(lang, &theme))
        } else if hud_forensic_overlay.is_active() && !is_diff {
            Some(self.render_forensic_overlay_hud(
                hud_forensic_overlay,
                snap.ela_quality,
                snap.ela_scale,
                snap.copy_move_match_count,
                snap.neural_local_summary.as_ref(),
                snap.ensemble_running,
                snap.ensemble_progress_text.as_deref(),
                stage_w,
                lang,
                &theme,
                cx,
            ))
        } else if let CanvasOverlayMode::Channel(view) = snap.effective_overlay {
            if view != ChannelView::Rgba {
                Some(self.render_channel_micro_pill(view, lang, &theme, cx))
            } else {
                None
            }
        } else {
            None
        };

        // Optional floating top-center PNG Structure Locator Bar for ChunkStructure spotlight
        let stego_chunk_locator: Option<Div> = snap.stego_spotlight.as_ref().and_then(|sp| {
            let DeepSearchTarget::ChunkStructure {
                file_offset,
                byte_len,
                ..
            } = &sp.target
            else {
                return None;
            };
            if snap.chunk_locator_nodes.is_empty() {
                return None;
            }
            Some(self.render_stego_chunk_locator_bar(
                &snap.chunk_locator_nodes,
                *byte_len,
                *file_offset,
                has_top_center_banner,
                stage_w,
                &theme,
                cx,
            ))
        });

        // Optional floating top-center A/B Compare Similarity Chip (below top strip / repair banner)
        let show_compare_similarity = (snap.external_name.is_some()
            || matches!(
                snap.compare_mode,
                CompareMode::Split | CompareMode::SideBySide | CompareMode::DiffHeatmap
            ))
            && !is_holding
            && !snap.is_hover_preview
            && !is_drag_sim
            && !show_static_decode_error
            && !snap.live_align_rendering
            && !stego_spotlight_active
            && stego_chunk_locator.is_none();

        let sim_chip_top = if has_top_center_banner { 66.0 } else { 58.0 };
        let compare_similarity_chip: Option<Div> = show_compare_similarity
            .then(|| {
                snap.compare_similarity_summary.as_ref().map(|summary| {
                    self.render_compare_similarity_chip(
                        summary,
                        snap.external_name.is_some(),
                        sim_chip_top,
                        stage_w,
                        lang,
                        &theme,
                        cx,
                    )
                })
            })
            .flatten();
        let corner_badge_top = if compare_similarity_chip.is_some() {
            sim_chip_top + 38.0
        } else if has_top_center_banner {
            58.0
        } else {
            52.0
        };

        // Keep compare mode switcher inline on wide stages (>= 920px), elevate cleanly on narrow stages
        let inline_compare_modes = stage_w >= 920.0;
        let floating_compare_pill = (is_comparing
            && !inline_compare_modes
            && !snap.live_align_rendering
            && !stego_spotlight_active)
            .then(|| {
                self.render_compare_mode_switcher(
                    snap.compare_mode,
                    snap.hold_original,
                    true,
                    lang,
                    &theme,
                    cx,
                )
            });

        let has_apng_flash_row = snap.is_png
            && active_apng_forensics.is_some_and(|r| !r.outlier_flash_frames.is_empty());
        let has_apng_warning_row = snap.is_png
            && self
                .apng_cache
                .as_ref()
                .filter(|c| c.tab_id == snap.tab_id && !c.frames.is_empty())
                .is_some_and(|c| {
                    c.decode_error.is_some()
                        || c.frames.iter().any(|(_, _, w, t)| *t || !w.is_empty())
                });

        let apng_strip = snap
            .is_png
            .then(|| {
                self.apng_cache
                    .as_ref()
                    .filter(|c| {
                        c.tab_id == snap.tab_id && (!c.frames.is_empty() || c.decode_error.is_some())
                    })
                    .map(|c| {
                        self.render_floating_apng_strip(
                            c,
                            snap.apng_frame_index,
                            snap.apng_playing,
                            snap.overlay_mode,
                            active_apng_forensics,
                            stage_w,
                            lang,
                            &theme,
                            cx,
                        )
                    })
            })
            .flatten();

        let bottom_bar = self.render_floating_bottom_bar(
            snap.is_png,
            snap.can_undo,
            snap.can_redo,
            snap.compare_mode,
            snap.hold_original,
            snap.overlay_mode,
            hud_forensic_overlay,
            snap.live_align_rendering || snap.stego_carved_size.is_some(),
            snap.fit_to_view,
            display_scale,
            snap.pixel_sample,
            snap.external_name.clone(),
            stage_w,
            inline_compare_modes,
            lang,
            &theme,
            cx,
        );

        let forensic_hud_has_extra_row = matches!(
            hud_forensic_overlay,
            ForensicCanvasOverlay::Ela | ForensicCanvasOverlay::CopyMove
        );

        // Compute optical clearance so fitted images stay cleanly framed between top and bottom pills
        let mut extra_bottom_clearance = 0.0f32;
        if context_micro_pill.is_some() {
            extra_bottom_clearance += if hud_forensic_overlay.is_active() && !is_diff {
                if forensic_hud_has_extra_row {
                    if stage_w < 760.0 { 118.0 } else { 100.0 }
                } else if stage_w < 760.0 {
                    94.0
                } else {
                    76.0
                }
            } else if ((snap.live_align.is_some() || stego_spotlight_active)
                && stage_w < 720.0)
                || (is_bits_mode && snap.bit_depth == 16 && stage_w < 820.0)
            {
                64.0
            } else {
                42.0
            };
        }
        if floating_compare_pill.is_some() {
            extra_bottom_clearance += 38.0;
        }
        if apng_strip.is_some() {
            extra_bottom_clearance += if has_apng_flash_row { 104.0 } else { 74.0 };
            if has_apng_warning_row {
                extra_bottom_clearance += 28.0;
            }
        }
        let pad_bottom = 72.0 + extra_bottom_clearance;

        let bottom_stack = div()
            .absolute()
            .bottom(px(14.0))
            .left(px(12.0))
            .right(px(12.0))
            .flex()
            .flex_col()
            .items_center()
            .gap(px(8.0))
            .when_some(context_micro_pill, |el, pill| el.child(pill))
            .when_some(floating_compare_pill, |el, pill| el.child(pill))
            .when_some(apng_strip, |el, strip| el.child(strip))
            .child(bottom_bar);

        let pad_top = if stego_chunk_locator.is_some() {
            if has_top_center_banner { 108.0 } else { 96.0 }
        } else if compare_similarity_chip.is_some() {
            if has_top_center_banner { 112.0 } else { 104.0 }
        } else if has_top_center_banner {
            74.0
        } else {
            52.0
        };

        let stego_visual = match snap.stego_spotlight.as_ref() {
            None => StegoCanvasVisual::None,
            Some(sp) => {
                if snap.stego_carved_size.is_some() {
                    StegoCanvasVisual::CarvedPreview
                } else {
                    match &sp.target {
                        DeepSearchTarget::PixelRegion(loc) => {
                            StegoCanvasVisual::PixelRegion(loc.clone())
                        }
                        DeepSearchTarget::PixelBufferCarved { bbox, .. } => {
                            StegoCanvasVisual::PixelBufferRegion {
                                bbox: *bbox,
                                img_w: snap.after_size.0,
                                img_h: snap.after_size.1,
                            }
                        }
                        DeepSearchTarget::ApngFlashFrames { frame_indices, .. }
                            if frame_indices.contains(&snap.apng_frame_index) =>
                        {
                            StegoCanvasVisual::ApngFlashHighlight
                        }
                        _ => StegoCanvasVisual::None,
                    }
                }
            }
        };

        let paint_payload = CanvasPaintPayload {
            theme,
            compare_mode: snap.compare_mode,
            hold_original: snap.hold_original,
            fit_to_view: snap.fit_to_view,
            zoom: snap.zoom,
            pan_x: snap.pan_x,
            pan_y: snap.pan_y,
            split_ratio: snap.split_ratio,
            pad_top,
            pad_bottom,
            dragging_split: self.drag_mode == CanvasDragMode::SplitDivider,
            hovering_split: self.hovering_split,
            after_img: snap.after_img,
            before_img: snap.before_img,
            orig_img: snap.orig_img,
            diff_img: snap.diff_img,
            after_size: snap.after_size,
            before_size: snap.before_size,
            orig_size: snap.orig_size,
            diff_size: snap.diff_size,
            is_hover_preview: snap.is_hover_preview,
            hover_decode_broken: snap.hover_decode_broken,
            live_align_active: snap.live_align_rendering,
            live_align_exact_fit: snap.live_align.is_some_and(|a| a.exact_fit()),
            stego_single_stage: stego_spotlight_active,
            stego_visual,
            paint_failed: Rc::clone(&self.paint_image_failed),
        };

        let live_align_for_handles = snap.live_align.filter(|_| snap.live_align_rendering);

        self.render_stage(
            paint_payload,
            live_align_for_handles,
            snap.stego_spotlight.as_ref(),
            snap.stego_carved_size,
            stego_chunk_locator,
            compare_similarity_chip,
            corner_badge_top,
            snap.has_decode_error,
            repair_error_reason,
            snap.can_undo,
            snap.external_name,
            snap.hover_preview,
            snap.effective_overlay,
            hud_forensic_overlay,
            top_floating,
            bottom_stack,
            lang,
            &theme,
            cx,
        )
        .into_any_element()
    }
}

// ---------------------------------------------------------------------------
// Overlay & Hover Preview Texture Builders
// ---------------------------------------------------------------------------

fn is_overlay_active(mode: CanvasOverlayMode) -> bool {
    !matches!(
        mode,
        CanvasOverlayMode::Normal | CanvasOverlayMode::Channel(ChannelView::Rgba)
    )
}

const fn overlay_uses_native_dimensions(mode: CanvasOverlayMode) -> bool {
    matches!(
        mode,
        CanvasOverlayMode::ApngOffsetPlot
            | CanvasOverlayMode::AiVisual(AiCanvasVisualMode::FftSpectrum)
    )
}

const fn overlay_suppresses_pixel_inspector(mode: CanvasOverlayMode) -> bool {
    matches!(
        mode,
        CanvasOverlayMode::ApngOffsetPlot
            | CanvasOverlayMode::AiVisual(AiCanvasVisualMode::FftSpectrum)
    )
}

fn bitplane_channel_from_u8(ch: u8) -> forensics::BitPlaneChannel {
    match ch {
        0 => forensics::BitPlaneChannel::Red,
        1 => forensics::BitPlaneChannel::Green,
        2 => forensics::BitPlaneChannel::Blue,
        3 => forensics::BitPlaneChannel::Alpha,
        _ => forensics::BitPlaneChannel::CombinedRgb,
    }
}

fn bitplane_channel_short(ch: u8) -> &'static str {
    match ch {
        0 => "R",
        1 => "G",
        2 => "B",
        3 => "A",
        _ => "RGB",
    }
}

fn apply_channel_view(src: &RgbaImageBuffer, view: ChannelView) -> RgbaImageBuffer {
    let mut out = src.clone();
    match view {
        ChannelView::Rgba => {}
        ChannelView::Red => {
            for px in out.pixels.chunks_exact_mut(4) {
                let v = px[0];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Green => {
            for px in out.pixels.chunks_exact_mut(4) {
                let v = px[1];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Blue => {
            for px in out.pixels.chunks_exact_mut(4) {
                let v = px[2];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Alpha => {
            for px in out.pixels.chunks_exact_mut(4) {
                let v = px[3];
                px.copy_from_slice(&[v, v, v, 255]);
            }
        }
        ChannelView::Matte(bg) => {
            for px in out.pixels.chunks_exact_mut(4) {
                let a = px[3] as u32;
                let inv = 255 - a;
                px[0] = ((px[0] as u32 * a + bg[0] as u32 * inv + 127) / 255) as u8;
                px[1] = ((px[1] as u32 * a + bg[1] as u32 * inv + 127) / 255) as u8;
                px[2] = ((px[2] as u32 * a + bg[2] as u32 * inv + 127) / 255) as u8;
                px[3] = 255;
            }
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn build_overlay_image(
    mode: CanvasOverlayMode,
    source_format: ImageSourceFormat,
    raw_source_bytes: Option<&[u8]>,
    doc: &PngDocument,
    mod_dec: Option<&DecodeOutput>,
    apng_frame_override: Option<&RgbaImageBuffer>,
    cached_apng_forensics: Option<&apng::ApngForensicsReport>,
    cached_ai_report: Option<&AiDetectionReport>,
) -> Option<(Arc<RenderImage>, (u32, u32))> {
    let is_png = source_format == ImageSourceFormat::Png;
    match mode {
        CanvasOverlayMode::Normal | CanvasOverlayMode::Channel(ChannelView::Rgba) => None,
        CanvasOverlayMode::Channel(view) => {
            let base_buf = apng_frame_override.unwrap_or(&mod_dec?.image);
            let rendered = apply_channel_view(base_buf, view);
            let sz = (rendered.width.max(1), rendered.height.max(1));
            Some((rgba_to_render_image(&rendered), sz))
        }
        CanvasOverlayMode::FilterHeatmap => {
            if !is_png {
                return None;
            }
            let mod_dec = mod_dec?;
            let rendered =
                forensics::render_filter_heatmap(&mod_dec.image, &mod_dec.raw_scanline_filters, 0.58);
            let sz = (rendered.width.max(1), rendered.height.max(1));
            Some((rgba_to_render_image(&rendered), sz))
        }
        CanvasOverlayMode::BitPlane { channel, bit } => {
            if !is_png {
                return None;
            }
            let native = if apng_frame_override.is_some() {
                None
            } else {
                mod_dec.and_then(|d| d.native_samples.as_ref())
            };
            let base_buf = apng_frame_override.unwrap_or(&mod_dec?.image);
            let max_bit = native
                .map(|n| bitplane_max_bit_for_depth(n.bit_depth))
                .unwrap_or(7);
            let bp = forensics::render_bit_plane_native(
                base_buf,
                native,
                bitplane_channel_from_u8(channel),
                bit.min(max_bit),
            );
            let sz = (bp.width.max(1), bp.height.max(1));
            Some((rgba_to_render_image(&bp), sz))
        }
        CanvasOverlayMode::LsbHighlight => {
            if !is_png {
                return None;
            }
            let native = if apng_frame_override.is_some() {
                None
            } else {
                mod_dec.and_then(|d| d.native_samples.as_ref())
            };
            let base_buf = apng_frame_override.unwrap_or(&mod_dec?.image);
            let bp = forensics::render_bit_plane_native(
                base_buf,
                native,
                forensics::BitPlaneChannel::CombinedRgb,
                0,
            );
            let sz = (bp.width.max(1), bp.height.max(1));
            Some((rgba_to_render_image(&bp), sz))
        }
        CanvasOverlayMode::SubtleDiff => {
            let base_buf = apng_frame_override.unwrap_or(&mod_dec?.image);
            let rendered = forensics::render_subtle_diff_overlay(base_buf);
            let sz = (rendered.width.max(1), rendered.height.max(1));
            Some((rgba_to_render_image(&rendered), sz))
        }
        CanvasOverlayMode::ApngOffsetPlot => {
            if !is_png {
                return None;
            }
            let owned_report;
            let report = match cached_apng_forensics {
                Some(r) => r,
                None => {
                    owned_report = apng::analyze_apng_forensics(doc)?;
                    &owned_report
                }
            };
            let (canvas_w, canvas_h) = mod_dec
                .map(|d| (d.ihdr.width, d.ihdr.height))
                .or_else(|| doc.parse_ihdr().map(|i| (i.width, i.height)))
                .unwrap_or((640, 320));
            let plot = apng::render_apng_offset_plot(report, canvas_w, canvas_h, true);
            let sz = (plot.width.max(1), plot.height.max(1));
            Some((rgba_to_render_image(&plot), sz))
        }
        CanvasOverlayMode::AiVisual(visual_mode) => {
            let dec = mod_dec?;
            let owned_report;
            let report = match cached_ai_report {
                Some(r) => r,
                None => {
                    owned_report = if is_png {
                        ai_detect::detect_ai_image(doc, Some(&dec.image))
                    } else {
                        ai_detect::detect_ai_generic_image(
                            source_format,
                            raw_source_bytes.unwrap_or(&[]),
                            &dec.image,
                        )
                    };
                    &owned_report
                }
            };
            let out = ai_detect::render_ai_visual_overlay(&dec.image, report, visual_mode);
            let sz = (out.width.max(1), out.height.max(1));
            Some((rgba_to_render_image(&out), sz))
        }
    }
}

/// Returns a clean un-postprocessed `(doc, DecodeOutput)` pair for `decode_document_fast_preview`.
/// When `tab.mod_decode` has destructive post-processing baked in (e.g. `apply_bkgd` flattening
/// alpha or muted chunks), falls back to `tab.orig_decode` (always decoded with default options)
/// so switching matte colors or toggling previews mid-drag stays both 60fps fast and pixel-accurate.
fn clean_fast_preview_base(tab: &DocumentTab) -> Option<(&PngDocument, &DecodeOutput)> {
    let mod_base_is_clean = !tab.preview_options.apply_bkgd
        && tab.preview_options.override_bkgd.is_none()
        && tab.preview_options.override_gamma.is_none()
        && tab.preview_options.apply_trns
        && tab.preview_options.channel == ChannelView::Rgba
        && tab.preview_options.highlight_palette_index.is_none()
        && !tab.preview_options.highlight_transparent
        && tab.preview_options.disabled_chunk_ids.is_empty();

    if mod_base_is_clean {
        tab.mod_decode.as_ref().map(|d| (&tab.doc, d))
    } else {
        tab.orig_decode.as_ref().map(|d| (&tab.original_doc, d))
    }
}

/// Computes effective `PreviewOptions` for a simulated/temporary document so newly injected or
/// dragged `bKGD` and `gAMA` chunks immediately display their visual impact mid-drag.
fn effective_options_for_simulated_doc(
    tab: &DocumentTab,
    sim_doc: &PngDocument,
    base_opts: &PreviewOptions,
    allow_auto_bkgd: bool,
    dragged_source_key: Option<u64>,
) -> PreviewOptions {
    let mut opts = base_opts.clone();

    let dragging_existing_bkgd = dragged_source_key.is_some_and(|key| {
        tab.doc
            .chunk_by_id(ChunkId(key))
            .is_some_and(|c| c.chunk_type == ChunkType::BKGD)
    });
    let bkgd_injected = allow_auto_bkgd
        && sim_doc.first_chunk(ChunkType::BKGD).is_some()
        && sim_doc
            .chunks_of_type(ChunkType::BKGD)
            .map(|c| (c.id, c.data.as_slice()))
            .ne(tab
                .doc
                .chunks_of_type(ChunkType::BKGD)
                .map(|c| (c.id, c.data.as_slice())));
    if dragging_existing_bkgd || bkgd_injected {
        opts.apply_bkgd = true;
        opts.override_bkgd = None;
    }

    let gama_injected_or_moved = sim_doc
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.chunk_type == ChunkType::GAMA)
        .map(|(idx, c)| (idx, c.id, c.data.as_slice()))
        .ne(tab
            .doc
            .chunks
            .iter()
            .enumerate()
            .filter(|(_, c)| c.chunk_type == ChunkType::GAMA)
            .map(|(idx, c)| (idx, c.id, c.data.as_slice())))
        || dragged_source_key.is_some_and(|key| {
            tab.doc
                .chunk_by_id(ChunkId(key))
                .is_some_and(|c| c.chunk_type == ChunkType::GAMA)
        });
    if gama_injected_or_moved {
        opts.apply_gamma = true;
        opts.override_gamma = None;
    }

    opts
}

fn build_hover_preview_image(
    tab: &DocumentTab,
    apng_frame_override: Option<&RgbaImageBuffer>,
    cached_apng_forensics: Option<&apng::ApngForensicsReport>,
) -> HoverPreviewBuild {
    let cached_base = clean_fast_preview_base(tab);

    match &tab.hover_preview {
        HoverPreviewEffect::None => HoverPreviewBuild::empty(),
        HoverPreviewEffect::TempOverlay(temp_ov) => {
            let fallback_sz = apng_frame_override
                .map(|b| (b.width.max(1), b.height.max(1)))
                .or_else(|| {
                    tab.mod_decode
                        .as_ref()
                        .map(|d| (d.image.width.max(1), d.image.height.max(1)))
                });
            let cached_ai_report = tab
                .ai_detect_cache
                .as_ref()
                .filter(|c| c.has_decoded_image)
                .map(|c| &c.report);
            let (img, sz) = if is_overlay_active(*temp_ov) {
                match build_overlay_image(
                    *temp_ov,
                    tab.source_format,
                    tab.raw_source_bytes.as_deref(),
                    &tab.doc,
                    tab.mod_decode.as_ref(),
                    apng_frame_override,
                    cached_apng_forensics,
                    cached_ai_report,
                ) {
                    Some((ov_img, ov_sz)) => (Some(ov_img), Some(ov_sz)),
                    None => (None, fallback_sz),
                }
            } else {
                (tab.mod_img.clone(), fallback_sz)
            };
            HoverPreviewBuild {
                image: img,
                image_size: sz,
                order_notes: Vec::new(),
                partial_rows: None,
                decode_error: None,
            }
        }
        HoverPreviewEffect::TempDocument(temp_doc) => {
            if !tab.is_png() {
                return HoverPreviewBuild::empty();
            }
            let effective_opts = effective_options_for_simulated_doc(
                tab,
                temp_doc,
                &tab.preview_options,
                true,
                None,
            );
            match decode_document_fast_preview(temp_doc, &effective_opts, cached_base, 960) {
                Ok(dec) => {
                    let logical_sz = (dec.ihdr.width.max(1), dec.ihdr.height.max(1));
                    let (img, sz) = if is_overlay_active(tab.overlay_mode) {
                        match build_overlay_image(
                            tab.overlay_mode,
                            ImageSourceFormat::Png,
                            None,
                            temp_doc,
                            Some(&dec),
                            None,
                            None,
                            None,
                        ) {
                            Some((ov_img, ov_sz)) => {
                                let eff_sz = if overlay_uses_native_dimensions(tab.overlay_mode) {
                                    ov_sz
                                } else {
                                    logical_sz
                                };
                                (ov_img, eff_sz)
                            }
                            None => (rgba_to_render_image(&dec.image), logical_sz),
                        }
                    } else {
                        (rgba_to_render_image(&dec.image), logical_sz)
                    };
                    HoverPreviewBuild {
                        image: Some(img),
                        image_size: Some(sz),
                        order_notes: dec.order_notes,
                        partial_rows: dec.partial_rows,
                        decode_error: None,
                    }
                }
                Err(err) => HoverPreviewBuild {
                    image: None,
                    image_size: None,
                    order_notes: Vec::new(),
                    partial_rows: None,
                    decode_error: Some(err.to_string()),
                },
            }
        }
        HoverPreviewEffect::DragSimulation(sim) => {
            if !tab.is_png() {
                return HoverPreviewBuild::empty();
            }
            let merged_opts = tab.hover_preview.apply_to_preview_options(&tab.preview_options);
            let effective_opts = effective_options_for_simulated_doc(
                tab,
                &sim.preview_doc,
                &merged_opts,
                sim.tone == DragInsertionTone::Inject,
                Some(sim.source_key),
            );
            match decode_document_fast_preview(&sim.preview_doc, &effective_opts, cached_base, 960)
            {
                Ok(dec) => {
                    // Use logical IHDR dimensions so Split/SideBySide alignment and zoom stay
                    // locked even when huge (>1.5M px) images preview downscaled to 960px.
                    let logical_sz = (dec.ihdr.width.max(1), dec.ihdr.height.max(1));
                    let (img, sz) = if is_overlay_active(tab.overlay_mode) {
                        match build_overlay_image(
                            tab.overlay_mode,
                            ImageSourceFormat::Png,
                            None,
                            &sim.preview_doc,
                            Some(&dec),
                            None,
                            None,
                            None,
                        ) {
                            Some((ov_img, ov_sz)) => {
                                let eff_sz = if overlay_uses_native_dimensions(tab.overlay_mode) {
                                    ov_sz
                                } else {
                                    logical_sz
                                };
                                (ov_img, eff_sz)
                            }
                            None => (rgba_to_render_image(&dec.image), logical_sz),
                        }
                    } else {
                        (rgba_to_render_image(&dec.image), logical_sz)
                    };
                    HoverPreviewBuild {
                        image: Some(img),
                        image_size: Some(sz),
                        order_notes: dec.order_notes,
                        partial_rows: dec.partial_rows,
                        decode_error: None,
                    }
                }
                Err(err) => HoverPreviewBuild {
                    image: None,
                    image_size: None,
                    order_notes: Vec::new(),
                    partial_rows: None,
                    decode_error: Some(err.to_string()),
                },
            }
        }
        effect => {
            if !tab.is_png() {
                return HoverPreviewBuild::empty();
            }
            let opts = effect.apply_to_preview_options(&tab.preview_options);
            match decode_document_fast_preview(&tab.doc, &opts, cached_base, 960) {
                Ok(dec) => {
                    let sz = (dec.ihdr.width.max(1), dec.ihdr.height.max(1));
                    HoverPreviewBuild {
                        image: Some(rgba_to_render_image(&dec.image)),
                        image_size: Some(sz),
                        order_notes: dec.order_notes,
                        partial_rows: dec.partial_rows,
                        decode_error: None,
                    }
                }
                Err(_) => HoverPreviewBuild::empty(),
            }
        }
    }
}

fn hover_preview_badge_label(effect: &HoverPreviewEffect, lang: Lang) -> Option<String> {
    match effect {
        HoverPreviewEffect::None => None,
        HoverPreviewEffect::DragSimulation(sim) => Some(match lang {
            Lang::Zh => sim.label_zh.clone(),
            Lang::En => sim.label_en.clone(),
        }),
        HoverPreviewEffect::OverrideGamma(g) => Some(match lang {
            Lang::Zh => format!("实时预演中 · Gamma {g:.3}"),
            Lang::En => format!("Live Preview · Gamma {g:.3}"),
        }),
        HoverPreviewEffect::OverrideBkgd([r, g, b]) => Some(match lang {
            Lang::Zh => format!("实时预演中 · 衬底 #{r:02X}{g:02X}{b:02X}"),
            Lang::En => format!("Live Preview · Matte #{r:02X}{g:02X}{b:02X}"),
        }),
        HoverPreviewEffect::DisableTrns => Some(
            tr(lang, "实时预演中 · 关闭透明通道", "Live Preview · Transparency Off").to_string(),
        ),
        HoverPreviewEffect::HighlightPalette(idx) => Some(match lang {
            Lang::Zh => format!("实时预演中 · 高亮色板 #{idx}"),
            Lang::En => format!("Live Preview · Palette #{idx}"),
        }),
        HoverPreviewEffect::HighlightTransparent => Some(
            tr(lang, "实时预演中 · 高亮透明区", "Live Preview · Transparent Area").to_string(),
        ),
        HoverPreviewEffect::TempOverlay(CanvasOverlayMode::FilterHeatmap) => Some(
            tr(lang, "实时预演中 · 压缩滤波热图", "Live Preview · Filter Heatmap").to_string(),
        ),
        HoverPreviewEffect::TempOverlay(CanvasOverlayMode::BitPlane { channel, bit }) => {
            Some(match lang {
                Lang::Zh => format!(
                    "实时预演中 · 位平面 {} b{bit}",
                    bitplane_channel_short(*channel)
                ),
                Lang::En => format!(
                    "Live Preview · BitPlane {} b{bit}",
                    bitplane_channel_short(*channel)
                ),
            })
        }
        HoverPreviewEffect::TempOverlay(CanvasOverlayMode::LsbHighlight) => Some(
            tr(lang, "实时预演中 · LSB 隐写位平面", "Live Preview · LSB Highlight").to_string(),
        ),
        HoverPreviewEffect::TempOverlay(CanvasOverlayMode::SubtleDiff) => Some(
            tr(lang, "实时预演中 · 微差像素高亮", "Live Preview · Subtle Diff").to_string(),
        ),
        HoverPreviewEffect::TempOverlay(CanvasOverlayMode::ApngOffsetPlot) => Some(
            tr(lang, "实时预演中 · APNG 偏移散点图", "Live Preview · APNG Offset Plot")
                .to_string(),
        ),
        HoverPreviewEffect::TempOverlay(CanvasOverlayMode::AiVisual(mode)) => Some(match lang {
            Lang::Zh => format!("实时预演中 · {}", mode.label_zh()),
            Lang::En => format!("Live Preview · {}", mode.label_en()),
        }),
        HoverPreviewEffect::TempOverlay(_) | HoverPreviewEffect::TempDocument(_) => {
            Some(tr(lang, "实时预演中", "Live Preview").to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// Live Dimension Alignment Helpers & Handle Geometry
// ---------------------------------------------------------------------------

fn build_live_align_preview_image(
    stream: &repair::DecompressedIdatStream,
    doc: &PngDocument,
    width: u32,
    height: u32,
    max_preview_dim: u32,
) -> Option<(Arc<RenderImage>, (u32, u32))> {
    let buf = repair::render_dimension_alignment_preview(
        stream,
        doc,
        width.clamp(1, LIVE_ALIGN_MAX_DIM),
        height.clamp(1, LIVE_ALIGN_MAX_DIM),
        max_preview_dim,
    )
    .ok()?;
    let sz = (buf.width.max(1), buf.height.max(1));
    Some((rgba_to_render_image(&buf), sz))
}

fn resolve_live_align_with_fallback(
    mut align: LiveDimensionAlign,
    stream_len: Option<usize>,
) -> LiveDimensionAlign {
    if align.actual_idat_bytes.is_none() {
        align.actual_idat_bytes = stream_len;
    }
    align
}

fn format_align_byte_delta(delta: isize) -> String {
    let sign = if delta >= 0 { '+' } else { '-' };
    let abs_bytes = delta.unsigned_abs();
    format!("{sign}{}", format_bytes(abs_bytes))
}

fn align_px_per_unit(artwork_span_px: f32, dim: u32) -> f32 {
    (artwork_span_px / dim.max(1) as f32).max(0.25)
}

fn apply_align_axis_delta(
    start_dim: u32,
    delta_px: f32,
    px_per_unit: f32,
    shift_fine: bool,
) -> u32 {
    let eff_px_per_unit = px_per_unit.max(0.25) * if shift_fine { 4.0 } else { 1.0 };
    let delta_units = (delta_px / eff_px_per_unit).round() as i64;
    (start_dim as i64 + delta_units).clamp(1, LIVE_ALIGN_MAX_DIM as i64) as u32
}

fn compute_align_drag_dims(
    mode: CanvasDragMode,
    pos: Point<Pixels>,
    shift_fine: bool,
) -> Option<(u32, u32)> {
    match mode {
        CanvasDragMode::AlignWidth {
            start_x,
            start_w,
            start_h,
            px_per_unit_x,
        } => {
            let dx = f32::from(pos.x - start_x);
            let next_w = apply_align_axis_delta(start_w, dx, px_per_unit_x, shift_fine);
            Some((next_w, start_h))
        }
        CanvasDragMode::AlignHeight {
            start_y,
            start_w,
            start_h,
            px_per_unit_y,
        } => {
            let dy = f32::from(pos.y - start_y);
            let next_h = apply_align_axis_delta(start_h, dy, px_per_unit_y, shift_fine);
            Some((start_w, next_h))
        }
        CanvasDragMode::AlignCorner {
            start_pos,
            start_w,
            start_h,
            px_per_unit_x,
            px_per_unit_y,
        } => {
            let dx = f32::from(pos.x - start_pos.x);
            let dy = f32::from(pos.y - start_pos.y);
            let next_w = apply_align_axis_delta(start_w, dx, px_per_unit_x, shift_fine);
            let next_h = apply_align_axis_delta(start_h, dy, px_per_unit_y, shift_fine);
            Some((next_w, next_h))
        }
        CanvasDragMode::None | CanvasDragMode::Pan | CanvasDragMode::SplitDivider => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct AlignHandleLayout {
    right_x: f32,
    right_cy: f32,
    bottom_cx: f32,
    bottom_y: f32,
    corner_x: f32,
    corner_y: f32,
    readout_left: f32,
    readout_top: f32,
}

fn compute_align_handle_layout(
    stage_bounds: Bounds<Pixels>,
    artwork_bounds: Bounds<Pixels>,
    pad_top: f32,
    pad_bottom: f32,
) -> AlignHandleLayout {
    let sx = f32::from(stage_bounds.origin.x);
    let sy = f32::from(stage_bounds.origin.y);
    let sw = f32::from(stage_bounds.size.width).max(1.0);
    let sh = f32::from(stage_bounds.size.height).max(1.0);

    let art_left = f32::from(artwork_bounds.origin.x) - sx;
    let art_top = f32::from(artwork_bounds.origin.y) - sy;
    let art_w = f32::from(artwork_bounds.size.width).max(1.0);
    let art_h = f32::from(artwork_bounds.size.height).max(1.0);
    let art_right = art_left + art_w;
    let art_bottom = art_top + art_h;

    let safe_top = (pad_top - 4.0).max(16.0);
    let max_bottom = (sh - 14.0).max(safe_top + 24.0);
    let safe_bottom = (sh - pad_bottom + 6.0).clamp(safe_top + 24.0, max_bottom);

    let max_right = (sw - 14.0).max(16.0);
    let right_x = art_right.clamp(16.0, max_right);
    let right_cy_min = safe_top + 24.0;
    let right_cy_max = (safe_bottom - 24.0).max(right_cy_min);
    let right_cy = (art_top + art_h * 0.5).clamp(right_cy_min, right_cy_max);

    let bottom_cx_min = 28.0;
    let bottom_cx_max = (sw - 28.0).max(bottom_cx_min);
    let bottom_cx = (art_left + art_w * 0.5).clamp(bottom_cx_min, bottom_cx_max);
    let bottom_y_min = safe_top + 12.0;
    let bottom_y_max = (safe_bottom - 2.0).max(bottom_y_min);
    let bottom_y = art_bottom.clamp(bottom_y_min, bottom_y_max);

    let corner_x = right_x;
    let corner_y = bottom_y;

    // Place drag readout chip cleanly near bottom-right corner without clipping off-stage
    let est_chip_w = 128.0f32;
    let est_chip_h = 26.0f32;
    let readout_left = if corner_x + 14.0 + est_chip_w <= sw - 12.0 {
        corner_x + 14.0
    } else {
        (corner_x - est_chip_w - 14.0).clamp(12.0, (sw - est_chip_w - 12.0).max(12.0))
    };
    let readout_top = if corner_y + 14.0 + est_chip_h <= safe_bottom {
        corner_y + 14.0
    } else {
        (corner_y - est_chip_h - 14.0).clamp(safe_top, (safe_bottom - est_chip_h).max(safe_top))
    };

    AlignHandleLayout {
        right_x,
        right_cy,
        bottom_cx,
        bottom_y,
        corner_x,
        corner_y,
        readout_left,
        readout_top,
    }
}

// ---------------------------------------------------------------------------
// Deep Search In-Image Spotlight Geometry, Chunk Locator & Texture Helpers
// ---------------------------------------------------------------------------

const STEGO_MIN_FRAME_PX: f32 = 12.0;
const CHUNK_LOCATOR_MAX_NODES: usize = 7;

#[derive(Debug, Clone, Copy, PartialEq)]
struct ScreenRect {
    left: f32,
    top: f32,
    width: f32,
    height: f32,
}

impl ScreenRect {
    fn right(self) -> f32 {
        self.left + self.width
    }

    fn bottom(self) -> f32 {
        self.top + self.height
    }

    fn to_bounds(self) -> Bounds<Pixels> {
        bounds(
            point(px(self.left), px(self.top)),
            size(px(self.width), px(self.height)),
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct StegoScanArrow {
    start_x: f32,
    start_y: f32,
    end_x: f32,
    end_y: f32,
}

fn build_stego_carved_preview_image(bytes: &[u8]) -> Option<(Arc<RenderImage>, (u32, u32))> {
    let doc = PngDocument::from_bytes(bytes).ok()?;
    let decoded = decode_document(&doc, &PreviewOptions::default()).ok()?;
    let sz = (decoded.image.width.max(1), decoded.image.height.max(1));
    Some((rgba_to_render_image(&decoded.image), sz))
}

/// Truncates a floating HUD pill headline cleanly at UTF-8 character boundaries (counting
/// wide CJK glyphs as 2 display units and ASCII as 1) so GPUI never hard-clips mid-glyph.
fn truncate_hud_headline(text: &str, max_units: usize) -> String {
    let mut used = 0usize;
    let mut out = String::new();
    for ch in text.chars() {
        let w = if ch.is_ascii() { 1 } else { 2 };
        if used + w > max_units {
            while used + 1 > max_units {
                if let Some(popped) = out.pop() {
                    used -= if popped.is_ascii() { 1 } else { 2 };
                } else {
                    break;
                }
            }
            out.push('…');
            return out;
        }
        out.push(ch);
        used += w;
    }
    out
}

fn scan_order_short_label(order: forensics::ZstegScanOrder, lang: Lang) -> &'static str {
    match order {
        forensics::ZstegScanOrder::Xy => tr(lang, "从左到右", "L→R"),
        forensics::ZstegScanOrder::Yx => tr(lang, "从上到下", "T→B"),
        forensics::ZstegScanOrder::XyBottomUp => tr(lang, "自底向左到右", "L→R Bottom-Up"),
        forensics::ZstegScanOrder::YxBottomUp => tr(lang, "自底向上", "B→T"),
        forensics::ZstegScanOrder::XyRightToLeft => tr(lang, "从右到左", "R→L"),
        forensics::ZstegScanOrder::YxRightToLeft => tr(lang, "自底右向", "B→T R→L"),
    }
}

fn scan_order_unit_vec(order: forensics::ZstegScanOrder) -> (f32, f32) {
    match order {
        forensics::ZstegScanOrder::Xy | forensics::ZstegScanOrder::XyBottomUp => (1.0, 0.0),
        forensics::ZstegScanOrder::XyRightToLeft => (-1.0, 0.0),
        forensics::ZstegScanOrder::Yx => (0.0, 1.0),
        forensics::ZstegScanOrder::YxBottomUp | forensics::ZstegScanOrder::YxRightToLeft => {
            (0.0, -1.0)
        }
    }
}

fn expand_and_clamp_axis(
    raw_start: f32,
    raw_end: f32,
    art_start: f32,
    art_span: f32,
    min_thickness: f32,
) -> (f32, f32, bool) {
    let art_end = art_start + art_span.max(1.0);
    let raw_len = (raw_end - raw_start).max(0.0);
    if raw_len >= min_thickness {
        let lo = raw_start.clamp(art_start, art_end);
        let hi = raw_end.clamp(lo, art_end);
        (lo, hi, false)
    } else {
        let center = (raw_start + raw_end) * 0.5;
        let mut lo = center - min_thickness * 0.5;
        let mut hi = lo + min_thickness;
        let bound_lo = art_start - 2.0;
        let bound_hi = art_end + 2.0;
        if bound_hi - bound_lo >= min_thickness {
            if lo < bound_lo {
                lo = bound_lo;
                hi = lo + min_thickness;
            }
            if hi > bound_hi {
                hi = bound_hi;
                lo = hi - min_thickness;
            }
        }
        (lo, hi, true)
    }
}

/// Maps an inclusive pixel bounding box `(min_x, min_y, max_x, max_y)` into screen coordinates
/// inside `artwork_bounds`, expanding ultra-thin strips (`< min_thickness`, e.g. 1-row or
/// 2-column steganography payloads) to at least `min_thickness` px clamped cleanly around
/// `artwork_bounds`. Returns `(rect, expanded_x, expanded_y)`.
fn compute_stego_screen_rect(
    artwork_bounds: Bounds<Pixels>,
    img_w: u32,
    img_h: u32,
    bbox: (u32, u32, u32, u32),
    min_thickness: f32,
) -> (ScreenRect, bool, bool) {
    let iw = img_w.max(1);
    let ih = img_h.max(1);
    let x0 = bbox.0.min(iw - 1);
    let x1 = bbox.2.min(iw - 1).max(x0);
    let y0 = bbox.1.min(ih - 1);
    let y1 = bbox.3.min(ih - 1).max(y0);

    let art_x = f32::from(artwork_bounds.origin.x);
    let art_y = f32::from(artwork_bounds.origin.y);
    let art_w = f32::from(artwork_bounds.size.width).max(1.0);
    let art_h = f32::from(artwork_bounds.size.height).max(1.0);

    let raw_left = art_x + (x0 as f32 / iw as f32) * art_w;
    let raw_right = art_x + ((x1 + 1) as f32 / iw as f32) * art_w;
    let raw_top = art_y + (y0 as f32 / ih as f32) * art_h;
    let raw_bottom = art_y + ((y1 + 1) as f32 / ih as f32) * art_h;

    let (left, right, exp_x) =
        expand_and_clamp_axis(raw_left, raw_right, art_x, art_w, min_thickness);
    let (top, bottom, exp_y) =
        expand_and_clamp_axis(raw_top, raw_bottom, art_y, art_h, min_thickness);

    (
        ScreenRect {
            left,
            top,
            width: (right - left).max(1.0),
            height: (bottom - top).max(1.0),
        },
        exp_x,
        exp_y,
    )
}

fn map_stego_pixel_center(
    artwork_bounds: Bounds<Pixels>,
    img_w: u32,
    img_h: u32,
    pixel: (u32, u32),
    frame: ScreenRect,
    expanded_x: bool,
    expanded_y: bool,
) -> (f32, f32) {
    let iw = img_w.max(1);
    let ih = img_h.max(1);
    let px_x = pixel.0.min(iw - 1);
    let px_y = pixel.1.min(ih - 1);
    let art_x = f32::from(artwork_bounds.origin.x);
    let art_y = f32::from(artwork_bounds.origin.y);
    let art_w = f32::from(artwork_bounds.size.width).max(1.0);
    let art_h = f32::from(artwork_bounds.size.height).max(1.0);

    let x = if expanded_x {
        frame.left + frame.width * 0.5
    } else {
        (art_x + ((px_x as f32 + 0.5) / iw as f32) * art_w).clamp(frame.left, frame.right())
    };
    let y = if expanded_y {
        frame.top + frame.height * 0.5
    } else {
        (art_y + ((px_y as f32 + 0.5) / ih as f32) * art_h).clamp(frame.top, frame.bottom())
    };
    (x, y)
}

fn compute_stego_scan_arrow(
    order: forensics::ZstegScanOrder,
    frame: ScreenRect,
    start_pt: (f32, f32),
    end_pt: (f32, f32),
) -> Option<StegoScanArrow> {
    let (dx, dy) = scan_order_unit_vec(order);
    let vx = end_pt.0 - start_pt.0;
    let vy = end_pt.1 - start_pt.1;
    let dist = vx.hypot(vy);
    let dot = vx * dx + vy * dy;
    let perp = (vx * dy - vy * dx).abs();

    if dist >= 22.0 && dot > 0.0 && perp <= 10.0 {
        let ux = vx / dist;
        let uy = vy / dist;
        let sx = start_pt.0 + ux * 8.0;
        let sy = start_pt.1 + uy * 8.0;
        let ex = end_pt.0 - ux * 8.0;
        let ey = end_pt.1 - uy * 8.0;
        if (ex - sx).hypot(ey - sy) >= 8.0 {
            return Some(StegoScanArrow {
                start_x: sx,
                start_y: sy,
                end_x: ex,
                end_y: ey,
            });
        }
    }

    let axis_span = if dx.abs() > 0.5 {
        frame.width
    } else {
        frame.height
    };
    if axis_span >= 22.0 {
        let len = (axis_span - 18.0).clamp(14.0, 72.0);
        let cx = frame.left + frame.width * 0.5;
        let cy = frame.top + frame.height * 0.5;
        Some(StegoScanArrow {
            start_x: cx - dx * len * 0.5,
            start_y: cy - dy * len * 0.5,
            end_x: cx + dx * len * 0.5,
            end_y: cy + dy * len * 0.5,
        })
    } else {
        None
    }
}

/// Computes stage-local `(left, top)` for a floating callout pill anchored cleanly beside
/// `target_rect_window`, auto-clamped inside safe canvas chrome clearance so it never collides
/// with top banners or bottom HUD pills.
fn compute_stego_callout_position(
    stage_bounds: Bounds<Pixels>,
    target_rect_window: ScreenRect,
    pad_top: f32,
    pad_bottom: f32,
    est_tag_w: f32,
    est_tag_h: f32,
) -> (f32, f32) {
    let sx = f32::from(stage_bounds.origin.x);
    let sy = f32::from(stage_bounds.origin.y);
    let sw = f32::from(stage_bounds.size.width).max(1.0);
    let sh = f32::from(stage_bounds.size.height).max(1.0);

    let local_left = target_rect_window.left - sx;
    let local_top = target_rect_window.top - sy;
    let local_right = local_left + target_rect_window.width;
    let local_bottom = local_top + target_rect_window.height;
    let local_cx = local_left + target_rect_window.width * 0.5;
    let local_cy = local_top + target_rect_window.height * 0.5;

    let safe_top = (pad_top + 2.0).max(52.0);
    let max_top = (sh - pad_bottom - est_tag_h - 6.0).max(safe_top);
    let max_left = (sw - est_tag_w - 14.0).max(14.0);

    let (raw_left, raw_top) = if local_bottom + 8.0 <= max_top {
        // Preferred: right below highlighted region
        (local_left.max(14.0), local_bottom + 8.0)
    } else if local_top - est_tag_h - 8.0 >= safe_top {
        // Fallback 1: right above highlighted region
        (local_left.max(14.0), local_top - est_tag_h - 8.0)
    } else if local_right + 10.0 <= max_left {
        // Fallback 2 (tall full-height vertical strip): neatly to the right
        (local_right + 10.0, local_cy - est_tag_h * 0.5)
    } else if local_left - est_tag_w - 10.0 >= 14.0 {
        // Fallback 3: neatly to the left
        (local_left - est_tag_w - 10.0, local_cy - est_tag_h * 0.5)
    } else {
        // Final fallback: centered horizontally inside safe chrome bounds
        (local_cx - est_tag_w * 0.5, safe_top + 6.0)
    };

    (
        raw_left.clamp(14.0, max_left),
        raw_top.clamp(safe_top, max_top),
    )
}

/// Groups contiguous PNG chunks of identical `ChunkType` and highlight state into compact
/// horizontal locator nodes (e.g. `[IHDR] [IDAT#1..5] [IDAT#6..31 · 隐写在此] [IEND]`) so even
/// 30+ IDAT files fit cleanly in 1 horizontal row with zero overflow.
fn build_chunk_locator_nodes(
    doc: &PngDocument,
    highlighted_indices: &[usize],
    file_offset: Option<usize>,
    lang: Lang,
) -> Vec<ChunkLocatorNode> {
    let chunks_end_offset: usize = 8
        + doc
            .chunks
            .iter()
            .map(lovely_png_core::PngChunk::total_disk_len)
            .sum::<usize>();
    let eof_highlighted =
        !doc.trailing_data.is_empty() && file_offset.is_some_and(|off| off >= chunks_end_offset);

    let hl_set: HashSet<usize> = if eof_highlighted {
        HashSet::new()
    } else {
        highlighted_indices.iter().copied().collect()
    };

    let mut type_totals: HashMap<ChunkType, usize> = HashMap::new();
    for chunk in &doc.chunks {
        *type_totals.entry(chunk.chunk_type).or_insert(0) += 1;
    }

    struct RawRun {
        chunk_type: ChunkType,
        highlighted: bool,
        start_ord: usize,
        end_ord: usize,
        first_chunk_id: ChunkId,
        first_chunk_index: usize,
    }

    let mut type_seen: HashMap<ChunkType, usize> = HashMap::new();
    let mut runs: Vec<RawRun> = Vec::new();
    for (idx, chunk) in doc.chunks.iter().enumerate() {
        let ord = {
            let entry = type_seen.entry(chunk.chunk_type).or_insert(0);
            *entry += 1;
            *entry
        };
        let is_hl = hl_set.contains(&idx);
        if let Some(last) = runs.last_mut() {
            if last.chunk_type == chunk.chunk_type && last.highlighted == is_hl {
                last.end_ord = ord;
                continue;
            }
        }
        runs.push(RawRun {
            chunk_type: chunk.chunk_type,
            highlighted: is_hl,
            start_ord: ord,
            end_ord: ord,
            first_chunk_id: chunk.id,
            first_chunk_index: idx,
        });
    }

    let hl_run_count = runs.iter().filter(|r| r.highlighted).count()
        + usize::from(eof_highlighted);
    let append_hidden_tag = hl_run_count <= 2;

    let mut nodes: Vec<ChunkLocatorNode> = runs
        .into_iter()
        .map(|run| {
            let name = run.chunk_type.display_string();
            let total = type_totals.get(&run.chunk_type).copied().unwrap_or(1);
            let base = if total > 1 {
                if run.start_ord == run.end_ord {
                    format!("{name}#{}", run.start_ord)
                } else {
                    format!("{name}#{}..{}", run.start_ord, run.end_ord)
                }
            } else {
                name.clone()
            };
            let focus_label = if total > 1 {
                format!("{name} #{}", run.start_ord)
            } else {
                name
            };
            let label = if run.highlighted && append_hidden_tag {
                match lang {
                    Lang::Zh => format!("{base} · 隐写在此"),
                    Lang::En => format!("{base} · Hidden"),
                }
            } else {
                base
            };
            ChunkLocatorNode {
                label,
                highlighted: run.highlighted,
                is_eof: false,
                is_ellipsis: false,
                first_chunk_id: Some(run.first_chunk_id),
                first_chunk_index: Some(run.first_chunk_index),
                focus_label,
            }
        })
        .collect();

    if !doc.trailing_data.is_empty() {
        let iend_or_last_idx = doc
            .chunks
            .iter()
            .rposition(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IEND"))
            .or_else(|| doc.chunks.len().checked_sub(1));
        let iend_or_last_id = iend_or_last_idx
            .and_then(|i| doc.chunks.get(i))
            .map(|c| c.id);
        let label = if eof_highlighted {
            tr(lang, "文件尾 · 隐写在此", "EOF · Hidden").to_string()
        } else {
            tr(lang, "文件尾", "EOF").to_string()
        };
        nodes.push(ChunkLocatorNode {
            label,
            highlighted: eof_highlighted,
            is_eof: true,
            is_ellipsis: false,
            first_chunk_id: iend_or_last_id,
            first_chunk_index: iend_or_last_idx,
            focus_label: tr(lang, "IEND / 文件尾", "IEND / EOF").to_string(),
        });
    }

    // Collapse contiguous non-highlighted middle ancillary nodes if there are too many distinct
    // chunk types so the schematic always fits cleanly in 1 horizontal row.
    if nodes.len() > CHUNK_LOCATOR_MAX_NODES {
        let len = nodes.len();
        let is_anchor = |i: usize, n: &ChunkLocatorNode| -> bool {
            n.highlighted || n.is_eof || i == 0 || i + 1 == len || n.label.starts_with("IEND")
        };

        let mut compact: Vec<ChunkLocatorNode> = Vec::with_capacity(CHUNK_LOCATOR_MAX_NODES);
        let mut i = 0usize;
        while i < len {
            if is_anchor(i, &nodes[i]) {
                compact.push(nodes[i].clone());
                i += 1;
            } else {
                let start = i;
                while i < len && !is_anchor(i, &nodes[i]) {
                    i += 1;
                }
                let span = i - start;
                if span == 1 {
                    compact.push(nodes[start].clone());
                } else {
                    let lbl = match lang {
                        Lang::Zh => format!("… +{span} 块"),
                        Lang::En => format!("… +{span}"),
                    };
                    compact.push(ChunkLocatorNode {
                        label: lbl,
                        highlighted: false,
                        is_eof: false,
                        is_ellipsis: true,
                        first_chunk_id: nodes[start].first_chunk_id,
                        first_chunk_index: nodes[start].first_chunk_index,
                        focus_label: nodes[start].focus_label.clone(),
                    });
                }
            }
        }
        nodes = compact;
    }

    nodes
}

// ---------------------------------------------------------------------------
// Geometry & GPU Canvas Painting
// ---------------------------------------------------------------------------

fn compute_viewport_geometry(
    stage_bounds: Bounds<Pixels>,
    payload: &CanvasPaintPayload,
) -> ViewportGeometry {
    let ox = f32::from(stage_bounds.origin.x);
    let oy = f32::from(stage_bounds.origin.y);
    let sw = f32::from(stage_bounds.size.width).max(1.0);
    let sh = f32::from(stage_bounds.size.height).max(1.0);

    let force_single_stage = payload.live_align_active || payload.stego_single_stage;
    let effective_compare = if force_single_stage {
        CompareMode::SingleModified
    } else {
        payload.compare_mode
    };
    let is_holding = !force_single_stage
        && (payload.hold_original || effective_compare == CompareMode::HoldOriginal);
    let is_side = !is_holding && effective_compare == CompareMode::SideBySide;
    let is_split = !is_holding && effective_compare == CompareMode::Split;
    let is_diff =
        !is_holding && !payload.is_hover_preview && effective_compare == CompareMode::DiffHeatmap;

    let (primary_w, primary_h) = if is_diff {
        (payload.diff_size.0.max(1), payload.diff_size.1.max(1))
    } else if is_holding {
        (payload.orig_size.0.max(1), payload.orig_size.1.max(1))
    } else {
        (payload.after_size.0.max(1), payload.after_size.1.max(1))
    };

    let (before_w, before_h) = (payload.before_size.0.max(1), payload.before_size.1.max(1));

    let pad_top = payload.pad_top.max(16.0);
    let pad_bottom = payload.pad_bottom.max(16.0);
    let avail_h_stage = (sh - pad_top - pad_bottom).max(40.0);
    let origin_cx = ox + sw * 0.5;
    let origin_cy = oy + pad_top + avail_h_stage * 0.5;

    if is_side {
        let gutter = 12.0f32;
        let half_w = ((sw - gutter) * 0.5).max(16.0);
        let left_bounds = bounds(point(px(ox), px(oy)), size(px(half_w), px(sh)));
        let right_bounds = bounds(
            point(px(ox + half_w + gutter), px(oy)),
            size(px(half_w), px(sh)),
        );

        let avail_w = (half_w - 28.0).max(16.0);
        let avail_h = avail_h_stage;
        let ref_w = primary_w.max(before_w) as f32;
        let ref_h = primary_h.max(before_h) as f32;
        let fit_scale = (avail_w / ref_w).min(avail_h / ref_h).clamp(0.05, 16.0);
        let scale = if payload.fit_to_view {
            fit_scale
        } else {
            payload.zoom.clamp(0.1, 32.0)
        };

        let left_cx = ox + half_w * 0.5 + payload.pan_x;
        let left_cy = origin_cy + payload.pan_y;
        let lw = before_w as f32 * scale;
        let lh = before_h as f32 * scale;
        let side_left_rect = bounds(
            point(px(left_cx - lw * 0.5), px(left_cy - lh * 0.5)),
            size(px(lw), px(lh)),
        );

        let right_cx = ox + half_w + gutter + half_w * 0.5 + payload.pan_x;
        let right_cy = origin_cy + payload.pan_y;
        let rw = primary_w as f32 * scale;
        let rh = primary_h as f32 * scale;
        let side_right_rect = bounds(
            point(px(right_cx - rw * 0.5), px(right_cy - rh * 0.5)),
            size(px(rw), px(rh)),
        );

        ViewportGeometry {
            stage_bounds,
            origin_cx,
            origin_cy,
            effective_scale: scale,
            image_rect: side_right_rect,
            before_rect: side_left_rect,
            side_left_bounds: left_bounds,
            side_right_bounds: right_bounds,
            side_left_rect,
            side_right_rect,
            split_x: ox + half_w + gutter * 0.5,
            split_span_left: ox,
            split_span_right: ox + sw,
            img_width: primary_w,
            img_height: primary_h,
            is_split: false,
            is_side_by_side: true,
        }
    } else {
        let pad_x = 32.0f32;
        let avail_w = (sw - pad_x * 2.0).max(16.0);
        let avail_h = avail_h_stage;
        let (ref_w, ref_h) = if is_split {
            (
                primary_w.max(before_w) as f32,
                primary_h.max(before_h) as f32,
            )
        } else {
            (primary_w as f32, primary_h as f32)
        };
        let fit_scale = (avail_w / ref_w).min(avail_h / ref_h).clamp(0.05, 16.0);
        let scale = if payload.fit_to_view {
            fit_scale
        } else {
            payload.zoom.clamp(0.1, 32.0)
        };

        let cx = origin_cx + payload.pan_x;
        let cy = origin_cy + payload.pan_y;
        let draw_w = primary_w as f32 * scale;
        let draw_h = primary_h as f32 * scale;
        let image_rect = bounds(
            point(px(cx - draw_w * 0.5), px(cy - draw_h * 0.5)),
            size(px(draw_w), px(draw_h)),
        );

        let bw = before_w as f32 * scale;
        let bh = before_h as f32 * scale;
        let before_rect = bounds(
            point(px(cx - bw * 0.5), px(cy - bh * 0.5)),
            size(px(bw), px(bh)),
        );

        // Keep the split divider aligned to the image union when it fits, and clamped inside the
        // visible stage when zoomed in so the draggable handle is always reachable.
        let img_left = f32::from(image_rect.origin.x);
        let img_right = img_left + draw_w;
        let (union_left, union_right) = if is_split {
            let bl = f32::from(before_rect.origin.x);
            let br = bl + bw;
            (img_left.min(bl), img_right.max(br))
        } else {
            (img_left, img_right)
        };
        let clamped_left = union_left.max(ox + 16.0);
        let clamped_right = union_right.min(ox + sw - 16.0);
        let (span_l, span_r) = if clamped_right - clamped_left >= 36.0 {
            (clamped_left, clamped_right)
        } else {
            (ox + 16.0, ox + sw - 16.0)
        };
        let split_x = span_l + (span_r - span_l) * payload.split_ratio.clamp(0.02, 0.98);

        ViewportGeometry {
            stage_bounds,
            origin_cx,
            origin_cy,
            effective_scale: scale,
            image_rect,
            before_rect,
            side_left_bounds: stage_bounds,
            side_right_bounds: stage_bounds,
            side_left_rect: before_rect,
            side_right_rect: image_rect,
            split_x,
            split_span_left: span_l,
            split_span_right: span_r,
            img_width: primary_w,
            img_height: primary_h,
            is_split,
            is_side_by_side: false,
        }
    }
}

fn paint_canvas_stage(
    stage_bounds: Bounds<Pixels>,
    geom: ViewportGeometry,
    payload: &CanvasPaintPayload,
    window: &mut Window,
) {
    let theme = &payload.theme;
    // V2 calm seamless canvas stage backdrop
    window.paint_quad(fill(stage_bounds, theme.canvas_bg));

    if payload.live_align_active {
        if let Some(ref img) = payload.after_img {
            window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                paint_checkerboard(geom.image_rect, stage_bounds, theme, window);
                paint_image_checked(
                    geom.image_rect,
                    img,
                    theme,
                    &payload.paint_failed,
                    window,
                );
                let outline_color = if payload.live_align_exact_fit {
                    theme.success.opacity(0.65)
                } else {
                    theme.accent.opacity(0.5)
                };
                window.paint_quad(quad(
                    geom.image_rect,
                    Corners::all(px(0.0)),
                    gpui::transparent_black(),
                    Edges::all(px(1.0)),
                    outline_color,
                    BorderStyle::Solid,
                ));
            });
        }
        return;
    }

    if payload.stego_single_stage {
        if let Some(ref img) = payload.after_img {
            window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                paint_checkerboard(geom.image_rect, stage_bounds, theme, window);
                paint_image_checked(
                    geom.image_rect,
                    img,
                    theme,
                    &payload.paint_failed,
                    window,
                );
                paint_stego_stage_annotations(geom.image_rect, &payload.stego_visual, theme, window);
            });
        }
        return;
    }

    let is_holding = payload.hold_original || payload.compare_mode == CompareMode::HoldOriginal;

    if is_holding {
        if let Some(ref orig) = payload.orig_img {
            window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                paint_checkerboard(geom.image_rect, stage_bounds, theme, window);
                paint_image_checked(
                    geom.image_rect,
                    orig,
                    theme,
                    &payload.paint_failed,
                    window,
                );
                paint_image_frame(geom.image_rect, theme.border_strong, window);
            });
        }
        return;
    }

    match payload.compare_mode {
        CompareMode::SingleModified | CompareMode::HoldOriginal => {
            if let Some(ref img) = payload.after_img {
                window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                    paint_checkerboard(geom.image_rect, stage_bounds, theme, window);
                    paint_image_checked(
                        geom.image_rect,
                        img,
                        theme,
                        &payload.paint_failed,
                        window,
                    );
                    if payload.hover_decode_broken {
                        paint_broken_stream_scrim(geom.image_rect, theme, window);
                    } else {
                        paint_image_frame(geom.image_rect, theme.border_strong, window);
                    }
                });
            } else if payload.hover_decode_broken {
                window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                    paint_broken_stream_scrim(geom.image_rect, theme, window);
                });
            }
        }
        CompareMode::DiffHeatmap => {
            let img_opt = if payload.is_hover_preview {
                payload.after_img.as_ref()
            } else {
                payload.diff_img.as_ref()
            };
            if let Some(img) = img_opt {
                window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                    paint_checkerboard(geom.image_rect, stage_bounds, theme, window);
                    paint_image_checked(
                        geom.image_rect,
                        img,
                        theme,
                        &payload.paint_failed,
                        window,
                    );
                    if payload.hover_decode_broken {
                        paint_broken_stream_scrim(geom.image_rect, theme, window);
                    } else {
                        paint_image_frame(geom.image_rect, theme.border_strong, window);
                    }
                });
            } else if payload.hover_decode_broken {
                window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                    paint_broken_stream_scrim(geom.image_rect, theme, window);
                });
            }
        }
        CompareMode::SideBySide => {
            // Left half: Before
            window.with_content_mask(
                Some(ContentMask {
                    bounds: geom.side_left_bounds,
                }),
                |window| {
                    if let Some(ref before) = payload.before_img {
                        paint_checkerboard(geom.side_left_rect, geom.side_left_bounds, theme, window);
                        paint_image_checked(
                            geom.side_left_rect,
                            before,
                            theme,
                            &payload.paint_failed,
                            window,
                        );
                        paint_image_frame(geom.side_left_rect, theme.border_strong, window);
                    }
                },
            );

            // Right half: After
            window.with_content_mask(
                Some(ContentMask {
                    bounds: geom.side_right_bounds,
                }),
                |window| {
                    if let Some(ref after) = payload.after_img {
                        paint_checkerboard(
                            geom.side_right_rect,
                            geom.side_right_bounds,
                            theme,
                            window,
                        );
                        paint_image_checked(
                            geom.side_right_rect,
                            after,
                            theme,
                            &payload.paint_failed,
                            window,
                        );
                        if payload.hover_decode_broken {
                            paint_broken_stream_scrim(geom.side_right_rect, theme, window);
                        } else {
                            paint_image_frame(geom.side_right_rect, theme.border_strong, window);
                        }
                    } else if payload.hover_decode_broken {
                        paint_broken_stream_scrim(geom.side_right_rect, theme, window);
                    }
                },
            );

            // Clean center gutter divider clamped inside floating-chrome clearance
            let mid_x = geom.split_x;
            let sy = f32::from(stage_bounds.origin.y);
            let sh = f32::from(stage_bounds.size.height);
            let safe_top = sy + (payload.pad_top - 8.0).max(8.0);
            let safe_bottom = (sy + sh - (payload.pad_bottom - 8.0).max(8.0)).max(safe_top);
            let gutter_h = (safe_bottom - safe_top).max(0.0);
            if gutter_h > 2.0 {
                window.paint_quad(fill(
                    bounds(
                        point(px(mid_x - 0.5), px(safe_top)),
                        size(px(1.0), px(gutter_h)),
                    ),
                    theme.border_strong,
                ));
            }
        }
        CompareMode::Split => {
            let sx = f32::from(stage_bounds.origin.x);
            let sy = f32::from(stage_bounds.origin.y);
            let sw = f32::from(stage_bounds.size.width);
            let sh = f32::from(stage_bounds.size.height);
            let split_x = geom.split_x.clamp(sx, sx + sw);

            let left_clip = bounds(
                point(px(sx), px(sy)),
                size(px((split_x - sx).max(0.0)), px(sh)),
            );
            let right_clip = bounds(
                point(px(split_x), px(sy)),
                size(px((sx + sw - split_x).max(0.0)), px(sh)),
            );

            // Left clip: Before image
            if f32::from(left_clip.size.width) > 0.5 {
                window.with_content_mask(Some(ContentMask { bounds: left_clip }), |window| {
                    if let Some(ref before) = payload.before_img {
                        paint_checkerboard(geom.before_rect, left_clip, theme, window);
                        paint_image_checked(
                            geom.before_rect,
                            before,
                            theme,
                            &payload.paint_failed,
                            window,
                        );
                        paint_image_frame(geom.before_rect, theme.border_strong, window);
                    }
                });
            }

            // Right clip: After image
            if f32::from(right_clip.size.width) > 0.5 {
                window.with_content_mask(Some(ContentMask { bounds: right_clip }), |window| {
                    if let Some(ref after) = payload.after_img {
                        paint_checkerboard(geom.image_rect, right_clip, theme, window);
                        paint_image_checked(
                            geom.image_rect,
                            after,
                            theme,
                            &payload.paint_failed,
                            window,
                        );
                        if payload.hover_decode_broken {
                            paint_broken_stream_scrim(geom.image_rect, theme, window);
                        } else {
                            paint_image_frame(geom.image_rect, theme.border_strong, window);
                        }
                    } else if payload.hover_decode_broken {
                        paint_broken_stream_scrim(geom.image_rect, theme, window);
                    }
                });
            }

            // Crisp split vertical divider + circular draggable handle clamped to active artwork bounds
            if let Some((line_top, line_bottom)) = split_line_vertical_span(
                stage_bounds,
                geom.image_rect,
                geom.before_rect,
                payload.pad_top,
                payload.pad_bottom,
            ) {
                window.with_content_mask(Some(ContentMask { bounds: stage_bounds }), |window| {
                    paint_split_handle(
                        split_x,
                        line_top,
                        line_bottom,
                        payload.dragging_split || payload.hovering_split,
                        theme,
                        window,
                    );
                });
            }
        }
    }
}

/// Returns the highest valid bit-plane index (`0..=15` for 16-bit, `0..=(bd-1)` for 1/2/4/8-bit).
fn bitplane_max_bit_for_depth(bit_depth: u8) -> u8 {
    match bit_depth {
        1 => 0,
        2 => 1,
        4 => 3,
        16 => 15,
        _ => 7,
    }
}

const ELA_HUD_QUALITY_MIN: u8 = 70;
const ELA_HUD_QUALITY_MAX: u8 = 95;
const ELA_HUD_QUALITY_STEP: i16 = 5;
const ELA_HUD_SCALE_MIN: f32 = 5.0;
const ELA_HUD_SCALE_MAX: f32 = 30.0;
const ELA_HUD_SCALE_STEP: f32 = 5.0;

const fn resolve_active_forensic_overlay(
    forensic_overlay: ForensicCanvasOverlay,
    overlay_mode: CanvasOverlayMode,
) -> ForensicCanvasOverlay {
    if forensic_overlay.is_active() {
        forensic_overlay
    } else if let CanvasOverlayMode::AiVisual(ai_mode) = overlay_mode {
        ForensicCanvasOverlay::from_ai_visual_mode(ai_mode)
    } else {
        ForensicCanvasOverlay::None
    }
}

fn prob_to_milli(prob: f32) -> u32 {
    if prob.is_finite() {
        (prob.clamp(0.0, 1.0) * 1000.0).round() as u32
    } else {
        0
    }
}

fn prob_to_percent(prob: f32) -> u32 {
    if prob.is_finite() {
        (prob.clamp(0.0, 1.0) * 100.0).round() as u32
    } else {
        0
    }
}

fn neural_ensemble_cache_fingerprint(
    ens: &NeuralEnsembleReport,
) -> NeuralEnsembleCacheFingerprint {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};

    let effective_prob_milli = prob_to_milli(ens.effective_ai_probability);
    let local_peak_milli = prob_to_milli(ens.local_peak_prob);
    let mut hasher = DefaultHasher::new();
    ens.recommendation.hash(&mut hasher);
    ens.face_detector_used.hash(&mut hasher);
    ens.total_inference_ms.hash(&mut hasher);
    effective_prob_milli.hash(&mut hasher);
    local_peak_milli.hash(&mut hasher);
    prob_to_milli(ens.background_consensus_prob).hash(&mut hasher);
    ens.face_consensus_prob.map(prob_to_milli).hash(&mut hasher);
    ens.model_entries.len().hash(&mut hasher);
    for entry in &ens.model_entries {
        entry.model_id.hash(&mut hasher);
        prob_to_milli(entry.effective_prob).hash(&mut hasher);
        prob_to_milli(entry.local_max_prob).hash(&mut hasher);
        entry.face_max_prob.map(prob_to_milli).hash(&mut hasher);
    }
    ens.detected_faces.len().hash(&mut hasher);
    for face in &ens.detected_faces {
        (
            face.x,
            face.y,
            face.width,
            face.height,
            prob_to_milli(face.best_fake_prob),
        )
            .hash(&mut hasher);
    }
    ens.local_tiles.len().hash(&mut hasher);
    for tile in &ens.local_tiles {
        (
            tile.x,
            tile.y,
            tile.width,
            tile.height,
            tile.is_face_region,
            prob_to_milli(tile.fake_prob),
        )
            .hash(&mut hasher);
    }

    NeuralEnsembleCacheFingerprint {
        model_count: ens.model_entries.len(),
        total_inference_ms: ens.total_inference_ms,
        effective_prob_milli,
        local_peak_milli,
        face_count: ens.detected_faces.len(),
        tile_count: ens.local_tiles.len(),
        digest: hasher.finish(),
    }
}

fn forensic_overlay_cache_key(
    tab_id: u64,
    content_revision: u64,
    forensic_overlay: ForensicCanvasOverlay,
    ela_quality: u8,
    ela_scale: f32,
    neural_ensemble: Option<&NeuralEnsembleReport>,
) -> ForensicOverlayCacheKey {
    let scale_tenths = if ela_scale.is_finite() && ela_scale > 0.0 {
        (ela_scale * 10.0).round() as u32
    } else {
        0
    };
    let ensemble_fp = if forensic_overlay == ForensicCanvasOverlay::NeuralLocal {
        neural_ensemble.map(neural_ensemble_cache_fingerprint)
    } else {
        None
    };
    (
        tab_id,
        content_revision,
        forensic_overlay,
        ela_quality,
        scale_tenths,
        ensemble_fp,
    )
}

/// Synchronizes the single active forensic overlay GPU texture slot with `desired_key`,
/// returning any displaced `Arc<RenderImage>` that must be immediately evicted via
/// `window.drop_image`.
fn sync_forensic_overlay_gpu_slot<F>(
    cache: &mut Option<ForensicOverlayCacheEntry>,
    desired_key: Option<ForensicOverlayCacheKey>,
    build_rgba: F,
) -> Option<Arc<RenderImage>>
where
    F: FnOnce() -> Option<RgbaImageBuffer>,
{
    match desired_key {
        Some(key) if key.2.is_active() => {
            if key.2 == ForensicCanvasOverlay::NeuralLocal && key.5.is_none() {
                return cache.take().map(|(_, old_img, _)| old_img);
            }
            if cache
                .as_ref()
                .is_some_and(|(cur_key, _, _)| *cur_key == key)
            {
                return None;
            }
            match build_rgba() {
                Some(rgba_buf) => {
                    let sz = (rgba_buf.width.max(1), rgba_buf.height.max(1));
                    let new_img = rgba_to_render_image(&rgba_buf);
                    cache
                        .replace((key, new_img, sz))
                        .map(|(_, old_img, _)| old_img)
                }
                None => cache.take().map(|(_, old_img, _)| old_img),
            }
        }
        _ => cache.take().map(|(_, old_img, _)| old_img),
    }
}

fn forensic_overlay_chip_label(mode: ForensicCanvasOverlay, lang: Lang) -> &'static str {
    match mode {
        ForensicCanvasOverlay::None => tr(lang, "原图", "Original"),
        ForensicCanvasOverlay::NeuralLocal => tr(lang, "神经人脸", "Neural"),
        ForensicCanvasOverlay::Ela => "ELA",
        ForensicCanvasOverlay::BlockGrid => tr(lang, "块网格", "Grid"),
        ForensicCanvasOverlay::CopyMove => tr(lang, "克隆检测", "Clone"),
        ForensicCanvasOverlay::PatchHeatmap => tr(lang, "异常热图", "Patch"),
        ForensicCanvasOverlay::NoiseResidual => tr(lang, "噪声残差", "Noise"),
        ForensicCanvasOverlay::FftSpectrum => tr(lang, "2D 频谱", "2D FFT"),
    }
}

fn neural_ensemble_recommendation_palette(
    kind: EnsembleRecommendationKind,
    theme: &ThemeColors,
) -> (Hsla, Hsla, Hsla, IconName) {
    let purple_fg: Hsla = if theme.is_dark {
        rgb(0xC084FC).into()
    } else {
        rgb(0x9333EA).into()
    };
    let purple_bg: Hsla = if theme.is_dark {
        rgb(0x2B193D).into()
    } else {
        rgb(0xF3E8FF).into()
    };
    match kind {
        EnsembleRecommendationKind::LocalFaceSwapOrInpaint => (
            theme.danger_soft,
            theme.danger,
            theme.danger.opacity(if theme.is_dark { 0.50 } else { 0.36 }),
            IconName::AlertTriangle,
        ),
        EnsembleRecommendationKind::FullImageAiGenerated => (
            purple_bg,
            purple_fg,
            purple_fg.opacity(if theme.is_dark { 0.50 } else { 0.36 }),
            IconName::Cpu,
        ),
        EnsembleRecommendationKind::ModelDisagreementReview
        | EnsembleRecommendationKind::Inconclusive => (
            theme.info_soft,
            theme.info,
            theme.info.opacity(if theme.is_dark { 0.48 } else { 0.34 }),
            IconName::Info,
        ),
        EnsembleRecommendationKind::SuspiciousSynthetic => (
            theme.warning_soft,
            theme.warning,
            theme.warning.opacity(if theme.is_dark { 0.48 } else { 0.34 }),
            IconName::AlertTriangle,
        ),
        EnsembleRecommendationKind::ConsistentAuthentic => (
            theme.success_soft,
            theme.success,
            theme.success.opacity(if theme.is_dark { 0.45 } else { 0.32 }),
            IconName::CheckCircle,
        ),
    }
}

fn format_neural_local_face_badge(face_count: usize, lang: Lang) -> String {
    match lang {
        Lang::Zh => {
            if face_count > 0 {
                format!("检出 {face_count} 张人脸")
            } else {
                "无明显人脸 · 网格局部扫描".to_string()
            }
        }
        Lang::En => {
            if face_count == 1 {
                "1 face detected".to_string()
            } else if face_count > 1 {
                format!("{face_count} faces detected")
            } else {
                "No faces · Grid local scan".to_string()
            }
        }
    }
}

fn format_neural_local_contrast_summary(
    face_consensus_prob: Option<f32>,
    local_peak_prob: f32,
    background_consensus_prob: f32,
    model_count: usize,
    lang: Lang,
) -> String {
    let peak_pct = prob_to_percent(local_peak_prob);
    let bg_pct = prob_to_percent(background_consensus_prob);
    match lang {
        Lang::Zh => {
            if let Some(face_prob) = face_consensus_prob {
                let face_pct = prob_to_percent(face_prob);
                format!(
                    "人脸 {face_pct}% · 局部峰值 {peak_pct}% · 背景 {bg_pct}% · 参与 {model_count} 模型"
                )
            } else {
                format!("局部峰值 {peak_pct}% · 背景 {bg_pct}% · 参与 {model_count} 模型")
            }
        }
        Lang::En => {
            let models_label = if model_count == 1 {
                "1 model".to_string()
            } else {
                format!("{model_count} models")
            };
            if let Some(face_prob) = face_consensus_prob {
                let face_pct = prob_to_percent(face_prob);
                format!(
                    "Face {face_pct}% · Local peak {peak_pct}% · Bg {bg_pct}% · {models_label}"
                )
            } else {
                format!("Local peak {peak_pct}% · Bg {bg_pct}% · {models_label}")
            }
        }
    }
}

fn step_ela_quality(current: u8, delta: i16) -> u8 {
    (current as i16 + delta)
        .clamp(ELA_HUD_QUALITY_MIN as i16, ELA_HUD_QUALITY_MAX as i16) as u8
}

fn step_ela_scale(current: f32, delta: f32) -> f32 {
    let base = if current.is_finite() { current } else { 15.0 };
    (base + delta).clamp(ELA_HUD_SCALE_MIN, ELA_HUD_SCALE_MAX)
}

fn format_copy_move_badge(pair_count: usize, lang: Lang) -> String {
    match lang {
        Lang::Zh => {
            if pair_count > 0 {
                format!("发现 {pair_count} 组克隆区域")
            } else {
                "未检测到高置信度克隆复制".to_string()
            }
        }
        Lang::En => {
            if pair_count == 1 {
                "1 cloned region pair detected".to_string()
            } else if pair_count > 1 {
                format!("{pair_count} cloned region pairs detected")
            } else {
                "No high-confidence copy-move clones detected".to_string()
            }
        }
    }
}

/// Synchronizes the single active APNG GPU texture slot with `target_idx`, returning any
/// displaced `Arc<RenderImage>` that must be immediately evicted via `window.drop_image`.
fn sync_active_apng_gpu_slot(
    active_gpu_frame: &mut Option<(usize, Arc<RenderImage>)>,
    target_idx: Option<usize>,
    frames: &[(RgbaImageBuffer, u32, Vec<String>, bool)],
) -> Option<Arc<RenderImage>> {
    match target_idx.and_then(|idx| frames.get(idx).map(|f| (idx, &f.0))) {
        Some((idx, rgba_buf)) => {
            if active_gpu_frame
                .as_ref()
                .is_some_and(|(cur_idx, _)| *cur_idx == idx)
            {
                return None;
            }
            let new_img = rgba_to_render_image(rgba_buf);
            active_gpu_frame
                .replace((idx, new_img))
                .map(|(_, old_img)| old_img)
        }
        None => active_gpu_frame.take().map(|(_, old_img)| old_img),
    }
}

/// Computes the next `(apng_playing, apng_frame_index)` state when toggling APNG Play/Pause.
/// Starting playback while parked on the final frame rewinds cleanly to frame 0 first.
fn toggle_apng_playback_state(
    currently_playing: bool,
    current_frame: usize,
    frame_count: usize,
) -> (bool, usize) {
    if currently_playing || frame_count <= 1 {
        return (false, current_frame.min(frame_count.saturating_sub(1)));
    }
    let next_frame = if current_frame >= frame_count - 1 {
        0
    } else {
        current_frame
    };
    (true, next_frame)
}

/// Strips exclamation marks so upstream error/warning strings stay calm in the UI.
fn sanitize_calm_notice(raw: &str) -> String {
    raw.replace(['!', '！'], "")
}

/// Builds a concise amber notice for APNG decode errors, truncated frames, or frame warnings.
fn format_apng_warning_notice(
    cache: &ApngFrameCache,
    safe_idx: usize,
    lang: Lang,
) -> Option<String> {
    if let Some(ref err) = cache.decode_error {
        let summary = sanitize_calm_notice(&summarize_decode_error(err, lang));
        return Some(match lang {
            Lang::Zh => format!("APNG 帧解码受限：{summary}"),
            Lang::En => format!("APNG decode limited: {summary}"),
        });
    }

    let truncated_count = cache.frames.iter().filter(|(_, _, _, t)| *t).count();
    let warning_count = cache
        .frames
        .iter()
        .filter(|(_, _, w, _)| !w.is_empty())
        .count();

    if let Some((_, _, cur_warnings, cur_truncated)) = cache.frames.get(safe_idx) {
        if *cur_truncated {
            return Some(match lang {
                Lang::Zh => format!(
                    "帧 #{} 数据截断，已保留局部解码像素（共 {truncated_count} 帧受影响）",
                    safe_idx + 1
                ),
                Lang::En => format!(
                    "Frame #{} truncated, partial pixels preserved ({truncated_count} frame(s) affected)",
                    safe_idx + 1
                ),
            });
        }
        if let Some(first_warn) = cur_warnings.first() {
            let clean = sanitize_calm_notice(first_warn);
            return Some(match lang {
                Lang::Zh => format!("帧 #{} 解码提示：{clean}", safe_idx + 1),
                Lang::En => format!("Frame #{} decode notice: {clean}", safe_idx + 1),
            });
        }
    }

    if truncated_count > 0 {
        return Some(match lang {
            Lang::Zh => format!("{truncated_count} 个动画帧数据截断，已保留局部解码像素"),
            Lang::En => format!("{truncated_count} animation frame(s) truncated, partial pixels preserved"),
        });
    }

    if warning_count > 0 {
        return Some(match lang {
            Lang::Zh => format!("{warning_count} 个动画帧存在解码提示"),
            Lang::En => format!("{warning_count} animation frame(s) decoded with notices"),
        });
    }

    None
}

/// Formats the bottom-bar Pixel Inspector readout with exact native bit-depth values
/// for 16-bit, 1/2/4-bit, and 8-bit PNG pixels.
fn format_pixel_inspector_readout(px_info: &PixelInspectorSample, stage_w: f32) -> String {
    let [r, g, b, a] = px_info.rgba;
    let hex_with_alpha = if a < 255 {
        format!("#{r:02X}{g:02X}{b:02X} A={a}")
    } else {
        format!("#{r:02X}{g:02X}{b:02X}")
    };
    let coords = format!("{},{}", px_info.x, px_info.y);

    if px_info.bit_depth == 16 && !px_info.native_channels.is_empty() {
        let native_str = match (px_info.color_type, px_info.native_channels.as_slice()) {
            (ColorType::Rgba, [r16, g16, b16, a16]) => {
                format!("16b · R={r16} G={g16} B={b16} A={a16}")
            }
            (ColorType::Rgb, [r16, g16, b16]) => {
                format!("16b · R={r16} G={g16} B={b16}")
            }
            (ColorType::GrayscaleAlpha, [y16, a16]) => {
                format!("16b · Gray={y16} A={a16}")
            }
            (ColorType::Grayscale, [y16]) => {
                format!("16b · Gray={y16}")
            }
            (_, vals) => {
                let joined = vals
                    .iter()
                    .map(u16::to_string)
                    .collect::<Vec<_>>()
                    .join(" ");
                format!("16b · {joined}")
            }
        };
        let has_native_alpha = matches!(
            px_info.color_type,
            ColorType::Rgba | ColorType::GrayscaleAlpha
        );
        let hex_part = if has_native_alpha {
            format!("#{r:02X}{g:02X}{b:02X}")
        } else {
            hex_with_alpha
        };
        let mut readout = format!("{native_str} · {hex_part} · {coords}");
        if stage_w >= 1220.0 {
            if let Some(f) = px_info.scanline_filter {
                readout.push_str(&format!(" · {}", filter_short_name(f)));
            }
        }
        return readout;
    }

    if matches!(px_info.bit_depth, 1 | 2 | 4) && !px_info.native_channels.is_empty() {
        let bd = px_info.bit_depth;
        let raw = px_info.native_channels[0];
        let native_str = if px_info.color_type == ColorType::Indexed || px_info.palette_index.is_some()
        {
            let idx = px_info.palette_index.map(u16::from).unwrap_or(raw);
            format!("{bd}b · Idx #{idx}")
        } else {
            format!("{bd}b · val={raw} (0x{raw:X})")
        };
        let mut readout = format!("{native_str} · {hex_with_alpha} · {coords}");
        if stage_w >= 1140.0 {
            if let Some(f) = px_info.scanline_filter {
                readout.push_str(&format!(" · {}", filter_short_name(f)));
            }
        }
        return readout;
    }

    let mut readout = format!("{hex_with_alpha} · {coords}");
    if stage_w >= 1060.0 {
        if let Some(pidx) = px_info.palette_index {
            readout.push_str(&format!(" · #{pidx}"));
        } else if let Some(f) = px_info.scanline_filter {
            readout.push_str(&format!(" · {}", filter_short_name(f)));
        }
    }
    readout
}

/// Paints a GPU `RenderImage` and records any atlas upload failure so the next sync pass
/// immediately drops and recreates ephemeral textures outside paint.
fn paint_image_checked(
    rect: Bounds<Pixels>,
    img: &Arc<RenderImage>,
    theme: &ThemeColors,
    paint_failed: &Cell<bool>,
    window: &mut Window,
) -> bool {
    match window.paint_image(rect, Corners::all(px(0.0)), img.clone(), 0, false) {
        Ok(()) => true,
        Err(_) => {
            paint_failed.set(true);
            window.paint_quad(quad(
                rect,
                Corners::all(px(0.0)),
                theme.warning_soft.opacity(0.32),
                Edges::all(px(1.5)),
                theme.warning.opacity(0.75),
                BorderStyle::Dashed,
            ));
            false
        }
    }
}

/// Paints a clipped transparency checkerboard behind `image_rect`, strictly bounded by
/// `clip_bounds` so extreme zoom (up to 32x) never emits excess quads.
fn paint_checkerboard(
    image_rect: Bounds<Pixels>,
    clip_bounds: Bounds<Pixels>,
    theme: &ThemeColors,
    window: &mut Window,
) {
    let ix0 = f32::from(image_rect.origin.x);
    let iy0 = f32::from(image_rect.origin.y);
    let ix1 = ix0 + f32::from(image_rect.size.width);
    let iy1 = iy0 + f32::from(image_rect.size.height);

    let cx0 = f32::from(clip_bounds.origin.x);
    let cy0 = f32::from(clip_bounds.origin.y);
    let cx1 = cx0 + f32::from(clip_bounds.size.width);
    let cy1 = cy0 + f32::from(clip_bounds.size.height);

    let vx0 = ix0.max(cx0);
    let vy0 = iy0.max(cy0);
    let vx1 = ix1.min(cx1);
    let vy1 = iy1.min(cy1);

    if vx1 <= vx0 || vy1 <= vy0 {
        return;
    }

    // Solid light base quad
    window.paint_quad(fill(
        bounds(point(px(vx0), px(vy0)), size(px(vx1 - vx0), px(vy1 - vy0))),
        theme.checker_light,
    ));

    // Alternating dark tiles anchored to image_rect origin
    let cell = 14.0f32;
    let c0 = ((vx0 - ix0) / cell).floor().max(0.0) as i32;
    let c1 = ((vx1 - ix0) / cell).ceil().max(0.0) as i32;
    let r0 = ((vy0 - iy0) / cell).floor().max(0.0) as i32;
    let r1 = ((vy1 - iy0) / cell).ceil().max(0.0) as i32;

    for r in r0..r1 {
        let ty0 = (iy0 + r as f32 * cell).max(vy0);
        let ty1 = (iy0 + (r + 1) as f32 * cell).min(vy1);
        if ty1 <= ty0 {
            continue;
        }
        for c in c0..c1 {
            if (r + c) & 1 == 1 {
                let tx0 = (ix0 + c as f32 * cell).max(vx0);
                let tx1 = (ix0 + (c + 1) as f32 * cell).min(vx1);
                if tx1 > tx0 {
                    window.paint_quad(fill(
                        bounds(point(px(tx0), px(ty0)), size(px(tx1 - tx0), px(ty1 - ty0))),
                        theme.checker_dark,
                    ));
                }
            }
        }
    }
}

fn paint_image_frame(image_rect: Bounds<Pixels>, border_color: Hsla, window: &mut Window) {
    window.paint_quad(quad(
        image_rect,
        Corners::all(px(0.0)),
        gpui::transparent_black(),
        Edges::all(px(1.0)),
        border_color.opacity(0.65),
        BorderStyle::Solid,
    ));
}

fn paint_stego_stage_annotations(
    artwork_bounds: Bounds<Pixels>,
    visual: &StegoCanvasVisual,
    theme: &ThemeColors,
    window: &mut Window,
) {
    match visual {
        StegoCanvasVisual::None => {
            paint_image_frame(artwork_bounds, theme.border_strong, window);
        }
        StegoCanvasVisual::CarvedPreview => {
            let emerald: Hsla = rgb(0x10B981).into();
            let glow_rect = bounds(
                point(
                    px(f32::from(artwork_bounds.origin.x) - 3.0),
                    px(f32::from(artwork_bounds.origin.y) - 3.0),
                ),
                size(
                    px(f32::from(artwork_bounds.size.width) + 6.0),
                    px(f32::from(artwork_bounds.size.height) + 6.0),
                ),
            );
            window.paint_quad(quad(
                glow_rect,
                Corners::all(px(4.0)),
                gpui::transparent_black(),
                Edges::all(px(3.0)),
                emerald.opacity(0.24),
                BorderStyle::Solid,
            ));
            window.paint_quad(quad(
                artwork_bounds,
                Corners::all(px(0.0)),
                gpui::transparent_black(),
                Edges::all(px(2.0)),
                emerald,
                BorderStyle::Solid,
            ));
        }
        StegoCanvasVisual::ApngFlashHighlight => {
            let amber = theme.warning;
            window.paint_quad(quad(
                artwork_bounds,
                Corners::all(px(0.0)),
                gpui::transparent_black(),
                Edges::all(px(2.0)),
                amber,
                BorderStyle::Solid,
            ));
        }
        StegoCanvasVisual::PixelBufferRegion { bbox, img_w, img_h } => {
            paint_image_frame(artwork_bounds, theme.border_strong, window);
            let (frame, _, _) =
                compute_stego_screen_rect(artwork_bounds, *img_w, *img_h, *bbox, STEGO_MIN_FRAME_PX);
            paint_stego_region_frame(frame, rgb(0x0EA5E9).into(), rgb(0x38BDF8).into(), window);
        }
        StegoCanvasVisual::PixelRegion(loc) => {
            paint_image_frame(artwork_bounds, theme.border_strong, window);
            let (frame, exp_x, exp_y) = compute_stego_screen_rect(
                artwork_bounds,
                loc.image_width,
                loc.image_height,
                loc.bbox,
                STEGO_MIN_FRAME_PX,
            );
            paint_stego_region_frame(frame, rgb(0x0EA5E9).into(), rgb(0x38BDF8).into(), window);

            let start_pt = map_stego_pixel_center(
                artwork_bounds,
                loc.image_width,
                loc.image_height,
                loc.start_pixel,
                frame,
                exp_x,
                exp_y,
            );
            let end_pt = map_stego_pixel_center(
                artwork_bounds,
                loc.image_width,
                loc.image_height,
                loc.end_pixel,
                frame,
                exp_x,
                exp_y,
            );

            if let Some(arrow) = compute_stego_scan_arrow(loc.scan_order, frame, start_pt, end_pt) {
                paint_stego_scan_arrow(arrow, window);
            }

            paint_pixel_marker_dot(start_pt.0, start_pt.1, rgb(0x10B981).into(), window);
            if (end_pt.0 - start_pt.0).hypot(end_pt.1 - start_pt.1) >= 6.0 {
                paint_pixel_marker_dot(end_pt.0, end_pt.1, rgb(0xF59E0B).into(), window);
            }
        }
    }
}

fn paint_stego_region_frame(frame: ScreenRect, stroke: Hsla, glow: Hsla, window: &mut Window) {
    let glow_bounds = bounds(
        point(px(frame.left - 3.0), px(frame.top - 3.0)),
        size(px(frame.width + 6.0), px(frame.height + 6.0)),
    );
    window.paint_quad(quad(
        glow_bounds,
        Corners::all(px(5.0)),
        gpui::transparent_black(),
        Edges::all(px(4.0)),
        glow.opacity(0.28),
        BorderStyle::Solid,
    ));
    window.paint_quad(quad(
        frame.to_bounds(),
        Corners::all(px(3.0)),
        stroke.opacity(0.08),
        Edges::all(px(2.0)),
        stroke,
        BorderStyle::Solid,
    ));
    if frame.width >= 16.0 && frame.height >= 16.0 {
        let inner = bounds(
            point(px(frame.left + 2.0), px(frame.top + 2.0)),
            size(px(frame.width - 4.0), px(frame.height - 4.0)),
        );
        window.paint_quad(quad(
            inner,
            Corners::all(px(1.5)),
            gpui::transparent_black(),
            Edges::all(px(1.0)),
            rgba(0xE0F2FE6B),
            BorderStyle::Solid,
        ));
    }
}

fn paint_stego_scan_arrow(arrow: StegoScanArrow, window: &mut Window) {
    let vx = arrow.end_x - arrow.start_x;
    let vy = arrow.end_y - arrow.start_y;
    let len = vx.hypot(vy);
    if len < 4.0 {
        return;
    }
    let ux = vx / len;
    let uy = vy / len;
    let px_v = -uy;
    let py_v = ux;
    let head_len = 6.5f32.min(len * 0.45);
    let head_w = 4.2f32.min(len * 0.35);

    let tip = point(px(arrow.end_x), px(arrow.end_y));
    let tail = point(px(arrow.start_x), px(arrow.start_y));
    let wing_a = point(
        px(arrow.end_x - ux * head_len + px_v * head_w),
        px(arrow.end_y - uy * head_len + py_v * head_w),
    );
    let wing_b = point(
        px(arrow.end_x - ux * head_len - px_v * head_w),
        px(arrow.end_y - uy * head_len - py_v * head_w),
    );

    let shadow_col: Hsla = rgba(0x0B1220B8).into();
    let bright_col: Hsla = rgb(0xE0F2FE).into();

    for (width_px, color) in [(3.6f32, shadow_col), (1.8f32, bright_col)] {
        let mut shaft = PathBuilder::stroke(px(width_px));
        shaft.move_to(tail);
        shaft.line_to(tip);
        if let Ok(path) = shaft.build() {
            window.paint_path(path, color);
        }

        let mut head = PathBuilder::stroke(px(width_px));
        head.move_to(wing_a);
        head.line_to(tip);
        head.line_to(wing_b);
        if let Ok(path) = head.build() {
            window.paint_path(path, color);
        }
    }
}

fn paint_pixel_marker_dot(cx: f32, cy: f32, core_color: Hsla, window: &mut Window) {
    let outer_d = 12.0f32;
    window.paint_quad(quad(
        bounds(
            point(px(cx - outer_d * 0.5), px(cy - outer_d * 0.5)),
            size(px(outer_d), px(outer_d)),
        ),
        Corners::all(px(outer_d * 0.5)),
        rgba(0x0B122066),
        Edges::all(px(0.0)),
        gpui::transparent_black(),
        BorderStyle::Solid,
    ));

    let ring_d = 10.0f32;
    window.paint_quad(quad(
        bounds(
            point(px(cx - ring_d * 0.5), px(cy - ring_d * 0.5)),
            size(px(ring_d), px(ring_d)),
        ),
        Corners::all(px(ring_d * 0.5)),
        rgb(0xFFFFFF),
        Edges::all(px(0.0)),
        gpui::transparent_black(),
        BorderStyle::Solid,
    ));

    let core_d = 6.5f32;
    window.paint_quad(quad(
        bounds(
            point(px(cx - core_d * 0.5), px(cy - core_d * 0.5)),
            size(px(core_d), px(core_d)),
        ),
        Corners::all(px(core_d * 0.5)),
        core_color,
        Edges::all(px(0.0)),
        gpui::transparent_black(),
        BorderStyle::Solid,
    ));
}

fn paint_broken_stream_scrim(rect: Bounds<Pixels>, theme: &ThemeColors, window: &mut Window) {
    window.paint_quad(fill(
        rect,
        if theme.is_dark {
            rgba(0x190810AC)
        } else {
            rgba(0x2A09147A)
        },
    ));
    window.paint_quad(quad(
        rect,
        Corners::all(px(0.0)),
        theme.danger.opacity(0.18),
        Edges::all(px(2.0)),
        theme.danger,
        BorderStyle::Solid,
    ));
}

/// Computes the clipped `(line_top, line_bottom)` vertical span for the Split divider line,
/// framing the active Before/After artwork union while staying strictly inside the safe
/// floating-chrome vertical clearance `[sy + pad_top - 8.0, sy + sh - pad_bottom + 8.0]`.
fn split_line_vertical_span(
    stage_bounds: Bounds<Pixels>,
    image_rect: Bounds<Pixels>,
    before_rect: Bounds<Pixels>,
    pad_top: f32,
    pad_bottom: f32,
) -> Option<(f32, f32)> {
    let sy = f32::from(stage_bounds.origin.y);
    let sh = f32::from(stage_bounds.size.height);

    let safe_top = sy + (pad_top - 8.0).max(8.0);
    let safe_bottom = (sy + sh - (pad_bottom - 8.0).max(8.0)).max(safe_top);

    let img_top = f32::from(image_rect.origin.y).min(f32::from(before_rect.origin.y));
    let img_bottom = (f32::from(image_rect.origin.y) + f32::from(image_rect.size.height))
        .max(f32::from(before_rect.origin.y) + f32::from(before_rect.size.height));

    let line_top = img_top.max(safe_top);
    let line_bottom = img_bottom.min(safe_bottom);
    if line_bottom - line_top < 2.0 {
        None
    } else {
        Some((line_top, line_bottom))
    }
}

fn paint_split_handle(
    split_x: f32,
    line_top: f32,
    line_bottom: f32,
    active: bool,
    theme: &ThemeColors,
    window: &mut Window,
) {
    let line_h = (line_bottom - line_top).max(0.0);
    let mid_y = (line_top + line_bottom) * 0.5;

    // Subtle dark outer shadow line so the white/accent divider pops on any image background
    window.paint_quad(fill(
        bounds(point(px(split_x - 2.0), px(line_top)), size(px(4.0), px(line_h))),
        rgba(0x00000038),
    ));
    // Crisp 2px core divider line
    let line_color = if active {
        theme.accent
    } else {
        rgb(0xFFFFFF).into()
    };
    window.paint_quad(fill(
        bounds(point(px(split_x - 1.0), px(line_top)), size(px(2.0), px(line_h))),
        line_color,
    ));

    // Active focus halo around handle
    if active {
        let halo_d = 42.0f32;
        window.paint_quad(quad(
            bounds(
                point(px(split_x - halo_d * 0.5), px(mid_y - halo_d * 0.5)),
                size(px(halo_d), px(halo_d)),
            ),
            Corners::all(px(halo_d * 0.5)),
            theme.accent.opacity(0.22),
            Edges::all(px(0.0)),
            gpui::transparent_black(),
            BorderStyle::Solid,
        ));
    }

    // Circular tactile handle pill
    let d = if active { 32.0f32 } else { 30.0f32 };
    window.paint_quad(quad(
        bounds(
            point(px(split_x - d * 0.5), px(mid_y - d * 0.5)),
            size(px(d), px(d)),
        ),
        Corners::all(px(d * 0.5)),
        theme.card_bg,
        Edges::all(px(2.0)),
        theme.accent,
        BorderStyle::Solid,
    ));

    // Crisp vector chevrons painted inside the circular handle
    let arrow_col = theme.accent;
    let mut left_chev = PathBuilder::stroke(px(1.75));
    left_chev.move_to(point(px(split_x - 3.0), px(mid_y - 4.0)));
    left_chev.line_to(point(px(split_x - 7.0), px(mid_y)));
    left_chev.line_to(point(px(split_x - 3.0), px(mid_y + 4.0)));
    if let Ok(path) = left_chev.build() {
        window.paint_path(path, arrow_col);
    }

    let mut right_chev = PathBuilder::stroke(px(1.75));
    right_chev.move_to(point(px(split_x + 3.0), px(mid_y - 4.0)));
    right_chev.line_to(point(px(split_x + 7.0), px(mid_y)));
    right_chev.line_to(point(px(split_x + 3.0), px(mid_y + 4.0)));
    if let Ok(path) = right_chev.build() {
        window.paint_path(path, arrow_col);
    }
}

fn pick_image_pixel(pos: Point<Pixels>, geom: ViewportGeometry) -> Option<(u32, u32)> {
    if geom.img_width == 0 || geom.img_height == 0 {
        return None;
    }
    if !geom.stage_bounds.contains(&pos) {
        return None;
    }

    let sample_in_rect = |rect: Bounds<Pixels>| -> Option<(u32, u32)> {
        let w = f32::from(rect.size.width);
        let h = f32::from(rect.size.height);
        if w <= 0.5 || h <= 0.5 {
            return None;
        }
        let rx = (f32::from(pos.x) - f32::from(rect.origin.x)) / w;
        let ry = (f32::from(pos.y) - f32::from(rect.origin.y)) / h;
        if (0.0..1.0).contains(&rx) && (0.0..1.0).contains(&ry) {
            let x = (rx * geom.img_width as f32)
                .floor()
                .clamp(0.0, (geom.img_width - 1) as f32) as u32;
            let y = (ry * geom.img_height as f32)
                .floor()
                .clamp(0.0, (geom.img_height - 1) as f32) as u32;
            Some((x, y))
        } else {
            None
        }
    };

    if geom.is_side_by_side {
        if geom.side_left_bounds.contains(&pos) {
            sample_in_rect(geom.side_left_rect)
        } else if geom.side_right_bounds.contains(&pos) {
            sample_in_rect(geom.side_right_rect)
        } else {
            None
        }
    } else {
        sample_in_rect(geom.image_rect)
    }
}

// ---------------------------------------------------------------------------
// Floating HUD Pills & Legends
// ---------------------------------------------------------------------------

fn floating_hud_pill(text: impl Into<SharedString>, theme: &ThemeColors) -> Div {
    div()
        .flex()
        .items_center()
        .px(px(10.0))
        .py(px(4.0))
        .rounded(px(RADIUS_PILL))
        .bg(theme.card_bg.opacity(if theme.is_dark { 0.88 } else { 0.92 }))
        .border_1()
        .border_color(theme.border_strong.opacity(0.8))
        .shadow(theme.floating_shadow())
        .font(ui_font_semibold())
        .text_xs()
        .text_color(theme.text_primary)
        .whitespace_nowrap()
        .child(text.into())
}

fn select_primary_order_note(notes: &[OrderEffectNote]) -> Option<&OrderEffectNote> {
    notes.iter().find(|n| n.is_error).or_else(|| notes.first())
}

fn format_order_note_body(note: &OrderEffectNote, lang: Lang) -> String {
    let (title, detail) = match lang {
        Lang::Zh => (note.title_zh.as_str(), note.detail_zh.as_str()),
        Lang::En => (note.title_en.as_str(), note.detail_en.as_str()),
    };
    if detail.is_empty() {
        title.to_string()
    } else if detail.starts_with(title) || detail.contains(title) {
        detail.to_string()
    } else {
        format!("{title} · {detail}")
    }
}

fn summarize_decode_error(err: &str, lang: Lang) -> String {
    if err.contains("IHDR") {
        tr(lang, "缺少或损坏必需的 IHDR 图像头", "Missing or invalid IHDR header").to_string()
    } else if err.contains("IDAT") {
        tr(lang, "缺少有效的 IDAT 像素流", "Missing valid IDAT pixel stream").to_string()
    } else if err.contains("decompress") || err.contains("zlib") {
        tr(
            lang,
            "IDAT 压缩流头损坏或乱序",
            "Corrupted or out-of-order IDAT zlib stream",
        )
        .to_string()
    } else if err.contains("PLTE") {
        tr(lang, "索引色图缺少 PLTE 调色板", "Indexed PNG missing PLTE palette").to_string()
    } else {
        let trimmed = err.trim();
        let mut out: String = trimmed.chars().take(72).collect();
        if trimmed.chars().count() > 72 {
            out.push('…');
        }
        out
    }
}

/// Case A: Tone-styled floating Bento banner shown inside `canvas-viewport-stage` while a chunk
/// or preset block is actively dragged over a target slot or the canvas itself.
fn render_live_drag_banner(
    sim: &LiveDragPreview,
    order_notes: &[OrderEffectNote],
    partial_rows: Option<(u32, u32)>,
    decode_error: Option<&str>,
    lang: Lang,
    theme: &ThemeColors,
) -> Div {
    let (bg, fg) = if decode_error.is_some() {
        (theme.danger_soft, theme.danger)
    } else {
        match sim.tone {
            DragInsertionTone::Valid => (theme.success_soft, theme.success),
            DragInsertionTone::Snapped => (theme.warning_soft, theme.warning),
            DragInsertionTone::Violation | DragInsertionTone::Delete => {
                (theme.danger_soft, theme.danger)
            }
            DragInsertionTone::Inject => (theme.accent_soft, theme.accent),
        }
    };

    let primary_label = match lang {
        Lang::Zh => sim.label_zh.clone(),
        Lang::En => sim.label_en.clone(),
    };

    let primary_icon = match sim.tone {
        DragInsertionTone::Valid => IconName::Check,
        DragInsertionTone::Snapped => IconName::Magnet,
        DragInsertionTone::Violation => IconName::AlertTriangle,
        DragInsertionTone::Delete => IconName::Trash,
        DragInsertionTone::Inject => IconName::Sparkles,
    };

    let primary_note = select_primary_order_note(order_notes);
    let extra_note_count = order_notes.len().saturating_sub(1);

    let secondary_line: Option<(String, Hsla, bool, bool)> = if let Some(err) = decode_error {
        let brief = summarize_decode_error(err, lang);
        let text = match lang {
            Lang::Zh => format!("该位置将导致主流解码器无法读取（{brief}）"),
            Lang::En => format!("Mainstream decoders cannot read this stream ({brief})"),
        };
        Some((text, theme.danger, true, true))
    } else if let Some(note) = primary_note {
        let body = format_order_note_body(note, lang);
        let col = if note.is_error {
            theme.danger
        } else {
            theme.text_primary
        };
        Some((body, col, note.is_error, note.is_error))
    } else {
        None
    };

    let partial_pill = partial_rows.map(|(rec, total)| {
        let txt = match lang {
            Lang::Zh => format!("已解码 {rec}/{total} 行"),
            Lang::En => format!("Decoded {rec}/{total} rows"),
        };
        pill_badge(txt, theme.card_bg.opacity(0.92), theme.danger)
    });

    let has_detail = secondary_line.is_some();
    let card_radius = if has_detail { 14.0 } else { RADIUS_PILL };
    let border_col = fg.opacity(if theme.is_dark { 0.62 } else { 0.50 });

    let mut card = div()
        .flex()
        .flex_col()
        .gap(px(3.0))
        .max_w(px(580.0))
        .min_w_0()
        .px(px(13.0))
        .py(px(if has_detail { 7.0 } else { 5.0 }))
        .rounded(px(card_radius))
        .bg(bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
        .border_1()
        .border_color(border_col)
        .shadow(theme.floating_shadow())
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(6.0))
                .min_w_0()
                .child(icon(primary_icon, 13.0, fg))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_xs()
                        .line_height(px(16.0))
                        .text_color(fg)
                        .min_w_0()
                        .truncate()
                        .child(primary_label),
                )
                .when_some(partial_pill, |el, pill| el.child(pill))
                .when(decode_error.is_none() && extra_note_count > 0, |el| {
                    el.child(pill_badge(
                        format!("+{extra_note_count}"),
                        theme.card_bg.opacity(0.9),
                        fg,
                    ))
                }),
        );

    if let Some((detail_text, detail_color, bold, show_alert_icon)) = secondary_line {
        card = card.child(
            div()
                .flex()
                .items_center()
                .gap(px(5.0))
                .pl(px(if show_alert_icon { 0.0 } else { 19.0 }))
                .font(if bold {
                    ui_font_semibold()
                } else {
                    ui_font_medium()
                })
                .text_xs()
                .line_height(px(16.0))
                .text_color(detail_color)
                .min_w_0()
                .when(show_alert_icon, |el| {
                    el.child(icon(IconName::AlertTriangle, 13.0, detail_color))
                })
                .child(div().flex_1().min_w_0().child(detail_text)),
        );
    }

    div()
        .absolute()
        .top(px(12.0))
        .left(px(16.0))
        .right(px(16.0))
        .flex()
        .justify_center()
        .child(card)
}

fn render_filter_legend(
    stats: forensics::FilterStats,
    lang: Lang,
    theme: &ThemeColors,
) -> Div {
    let total = stats.total_rows.max(1) as f32;
    let mut row = floating_pill_bar(theme)
        .flex_wrap()
        .gap(px(9.0))
        .px(px(11.0))
        .py(px(5.0))
        .rounded(px(12.0))
        .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
        .max_w_full()
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(
            div()
                .font(ui_font_semibold())
                .text_size(px(11.5))
                .text_color(theme.text_secondary)
                .whitespace_nowrap()
                .child(tr(lang, "行滤波", "Filters")),
        );

    for f in 0u8..=4u8 {
        let count = stats.counts[f as usize];
        let pct = (count as f32 / total) * 100.0;
        let is_dom = f == stats.dominant_filter && count > 0;
        let dot_col = rgb_to_hsla(forensics::filter_color_rgb(f));
        let label = format!("{f} {} {:.0}%", filter_short_name(f), pct);

        row = row.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .whitespace_nowrap()
                .child(status_dot(dot_col))
                .child(
                    div()
                        .font(if is_dom {
                            ui_font_semibold()
                        } else {
                            ui_font_medium()
                        })
                        .text_size(px(11.5))
                        .text_color(if is_dom {
                            theme.text_primary
                        } else {
                            theme.text_secondary
                        })
                        .child(label),
                ),
        );
    }

    row
}

fn render_diff_legend(lang: Lang, theme: &ThemeColors) -> Div {
    let entries: [(u32, &str); 4] = [
        (0x3B4252, tr(lang, "0 相同", "0 Same")),
        (0x28D2FF, tr(lang, "1-8 细微", "1-8 Subtle")),
        (0xFFDC40, tr(lang, "9-64 中等", "9-64 Mid")),
        (0xFF3A5C, tr(lang, ">64 显著", ">64 High")),
    ];

    let mut bar = floating_pill_bar(theme)
        .flex_wrap()
        .gap(px(9.0))
        .px(px(11.0))
        .py(px(5.0))
        .rounded(px(12.0))
        .bg(theme.card_bg.opacity(if theme.is_dark { 0.94 } else { 0.96 }))
        .max_w_full()
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(
            div()
                .font(ui_font_semibold())
                .text_size(px(11.5))
                .text_color(theme.text_secondary)
                .whitespace_nowrap()
                .child(tr(lang, "像素差异", "Diff")),
        );

    for (hex, label) in entries {
        bar = bar.child(
            div()
                .flex()
                .items_center()
                .gap(px(4.0))
                .whitespace_nowrap()
                .child(status_dot(rgb(hex).into()))
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_size(px(11.5))
                        .text_color(theme.text_secondary)
                        .child(label),
                ),
        );
    }

    bar
}

// ---------------------------------------------------------------------------
// Image Similarity & Aligned Diff Helpers
// ---------------------------------------------------------------------------

/// Computes a pixel-difference heatmap between `a` and `b`, aligning mismatched dimensions
/// via `align_mode` so differently-sized images compare cleanly without mismatch artifacts.
fn build_aligned_diff_heatmap(
    a: &RgbaImageBuffer,
    b: &RgbaImageBuffer,
    align_mode: SimilarityAlignMode,
) -> RgbaImageBuffer {
    if a.width != b.width || a.height != b.height {
        let (aligned_a, aligned_b) = align_image_pair(a, b, align_mode);
        render_diff_heatmap(&aligned_b, &aligned_a)
    } else {
        render_diff_heatmap(b, a)
    }
}

fn similarity_verdict_color(verdict: SimilarityVerdict, theme: &ThemeColors) -> Hsla {
    match verdict {
        SimilarityVerdict::Identical | SimilarityVerdict::NearlyIdentical => theme.success,
        SimilarityVerdict::HighSimilarity => theme.accent,
        SimilarityVerdict::ModerateSimilarity => theme.warning,
        SimilarityVerdict::Different => theme.danger,
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    if text.chars().count() <= max_chars {
        return text.to_string();
    }
    let keep = max_chars.saturating_sub(1);
    let mut out: String = text.chars().take(keep).collect();
    out.push('…');
    out
}

fn format_compare_similarity_metrics(
    summary: &CompareSimilaritySummary,
    lang: Lang,
    compact: bool,
) -> String {
    match (lang, compact) {
        (Lang::Zh, false) => format!(
            "A/B 相似度 {:.1}% · SSIM {:.1}%",
            summary.overall_score, summary.ssim_pct
        ),
        (Lang::Zh, true) => format!(
            "相似度 {:.1}% · SSIM {:.1}%",
            summary.overall_score, summary.ssim_pct
        ),
        (Lang::En, false) => format!(
            "A/B Similarity {:.1}% · SSIM {:.1}%",
            summary.overall_score, summary.ssim_pct
        ),
        (Lang::En, true) => format!(
            "A/B {:.1}% · SSIM {:.1}%",
            summary.overall_score, summary.ssim_pct
        ),
    }
}

fn format_compare_similarity_target(
    summary: &CompareSimilaritySummary,
    has_external: bool,
    lang: Lang,
    max_chars: usize,
) -> String {
    let target_name = if has_external {
        summary.name_b.as_str()
    } else {
        tr(lang, "原图", "Original")
    };
    format!("vs {}", truncate_chars(target_name, max_chars))
}

// ---------------------------------------------------------------------------
// Formatting Helpers
// ---------------------------------------------------------------------------

#[inline]
fn rgb_to_hsla(c: [u8; 3]) -> Hsla {
    let hex = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
    rgb(hex).into()
}

#[inline]
fn rgba_to_hsla(c: [u8; 4]) -> Hsla {
    let hex = ((c[0] as u32) << 24)
        | ((c[1] as u32) << 16)
        | ((c[2] as u32) << 8)
        | (c[3] as u32);
    rgba(hex).into()
}

fn short_color_type_label(ct: ColorType, lang: Lang) -> &'static str {
    match ct {
        ColorType::Grayscale => tr(lang, "灰度", "Gray"),
        ColorType::Rgb => "RGB",
        ColorType::Indexed => tr(lang, "索引", "Indexed"),
        ColorType::GrayscaleAlpha => tr(lang, "灰+透明", "GrayA"),
        ColorType::Rgba => "RGBA",
    }
}

fn format_phys_dpi(phys: Option<(u32, u32, u8)>) -> Option<String> {
    let (ppu_x, ppu_y, unit) = phys?;
    if ppu_x == 0 || ppu_y == 0 {
        return None;
    }
    if unit == 1 {
        let dpi_x = (ppu_x as f32 / 39.370_08).round() as u32;
        let dpi_y = (ppu_y as f32 / 39.370_08).round() as u32;
        if dpi_x == dpi_y {
            Some(format!("{dpi_x} DPI"))
        } else {
            Some(format!("{dpi_x}×{dpi_y} DPI"))
        }
    } else {
        Some(format!("{ppu_x}:{ppu_y}"))
    }
}

/// Returns `tab.raw_source_bytes` only while `tab.doc` still represents an unmodified document
/// whose signature or chunk framing is broken. Once the document has been repaired or edited
/// (`tab.doc != tab.original_doc`), or if raw framing was already rescued on load, stale source
/// bytes are omitted so byte-level checks never re-flag an already healthy document.
fn effective_raw_source_bytes(tab: &DocumentTab) -> Option<&[u8]> {
    if !tab.is_png() {
        return None;
    }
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

fn format_non_png_metadata_badge(
    dims: Option<(u32, u32)>,
    source_format: ImageSourceFormat,
) -> String {
    match dims {
        Some((w, h)) => format!("{w}×{h} · {}", source_format.label()),
        None => source_format.label().to_string(),
    }
}

fn format_top_left_metadata(
    ihdr_badge: Option<&str>,
    dpi_badge: Option<&str>,
    curr_bytes: usize,
) -> String {
    let size_str = format_bytes(curr_bytes);
    let mut parts: Vec<String> = Vec::with_capacity(3);
    if let Some(ihdr) = ihdr_badge {
        parts.push(ihdr.to_string());
    }
    parts.push(size_str);
    if let Some(dpi) = dpi_badge {
        parts.push(dpi.to_string());
    }
    parts.join(" · ")
}

fn format_repair_banner_summary(diag: &RepairDiagnosis, lang: Lang) -> String {
    let repairable_count = diag.issues.iter().filter(|i| i.auto_fixable).count();

    if let (Some(cand), Some((dw, dh))) = (&diag.top_dimension_candidate, diag.declared_dims) {
        if (dw, dh) != (cand.width, cand.height) {
            let cw = cand.width;
            let ch = cand.height;
            return match lang {
                Lang::Zh => format!("检测到尺寸头受损 · {dw}×{dh} → {cw}×{ch}"),
                Lang::En => format!("Damaged header dims · {dw}×{dh} → {cw}×{ch}"),
            };
        }
    }

    let primary_issue = diag
        .issues
        .iter()
        .find(|i| i.severity == ValidationSeverity::Error)
        .or_else(|| diag.issues.first());

    if let Some(issue) = primary_issue {
        let title = match lang {
            Lang::Zh => issue.title_zh.as_str(),
            Lang::En => issue.title_en.as_str(),
        };
        if repairable_count > 1 {
            match lang {
                Lang::Zh => format!("{title} · 共 {repairable_count} 项可修复"),
                Lang::En => format!("{title} · {repairable_count} fixable"),
            }
        } else {
            title.to_string()
        }
    } else {
        tr(
            lang,
            "检测到 PNG 结构异常，可一键智能修复",
            "PNG structural damage detected",
        )
        .to_string()
    }
}

fn format_repair_toast_summary(
    old_dims: Option<(u32, u32)>,
    new_dims: Option<(u32, u32)>,
    actions: &[RepairActionLog],
    remaining_errors: usize,
    lang: Lang,
) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut mentioned_dims = false;

    if let (Some((ow, oh)), Some((nw, nh))) = (old_dims, new_dims) {
        if (ow, oh) != (nw, nh) {
            parts.push(format!("{ow}×{oh} → {nw}×{nh}"));
            mentioned_dims = true;
        }
    }

    for action in actions {
        let title = match lang {
            Lang::Zh => action.title_zh.as_str(),
            Lang::En => action.title_en.as_str(),
        };
        if mentioned_dims
            && (action.title_en.starts_with("Recovered true dimensions")
                || action.title_zh.starts_with("恢复真实分辨率"))
        {
            continue;
        }
        parts.push(title.to_string());
    }

    let has_crc_part = actions.iter().any(|a| a.title_en.contains("CRC"));
    if mentioned_dims && !has_crc_part {
        parts.push(tr(lang, "重算 CRC", "Recalc CRC").to_string());
    }

    let base = if parts.is_empty() {
        tr(lang, "已完成 PNG 智能修复", "PNG auto-repair completed").to_string()
    } else {
        let joined = parts.join(" + ");
        match lang {
            Lang::Zh => format!("已修复: {joined}"),
            Lang::En => format!("Repaired: {joined}"),
        }
    };

    if remaining_errors > 0 {
        match lang {
            Lang::Zh => format!("{base}（仍有 {remaining_errors} 项需在修复工坊排查）"),
            Lang::En => format!(
                "{base} ({remaining_errors} remaining {} — check Repair Lab)",
                if remaining_errors == 1 {
                    "issue"
                } else {
                    "issues"
                }
            ),
        }
    } else {
        base
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lovely_png_core::generate_sample_png;

    #[test]
    fn drag_simulation_auto_enables_bkgd_on_inject_and_gamma_on_move() {
        let doc = generate_sample_png("pixel_palette").expect("pixel_palette sample");
        let mut tab = DocumentTab::new(1, "pixel.png", None, true, doc.clone());
        tab.preview_options.apply_bkgd = false;
        tab.preview_options.apply_gamma = false;

        // Injecting CreamBkgd preset must enable apply_bkgd
        let cream_doc = apply_preset_block_to_doc(&tab.doc, PresetBlockKind::CreamBkgd, None);
        let opts_bkgd = effective_options_for_simulated_doc(
            &tab,
            &cream_doc,
            &tab.preview_options,
            true,
            None,
        );
        assert!(opts_bkgd.apply_bkgd);

        // Injecting BrighterGamma onto a doc that already has bKGD must enable apply_gamma
        // WITHOUT unexpectedly turning on apply_bkgd
        let gamma_doc = apply_preset_block_to_doc(&tab.doc, PresetBlockKind::BrighterGamma, None);
        let opts_gamma = effective_options_for_simulated_doc(
            &tab,
            &gamma_doc,
            &tab.preview_options,
            true,
            None,
        );
        assert!(opts_gamma.apply_gamma);
        assert!(!opts_gamma.apply_bkgd);

        // Dragging an existing bKGD chunk (before PLTE, after IDAT, or over Trash) must enable
        // apply_bkgd so matte visibility changes live mid-drag, while dragging non-bKGD keeps it off.
        let bkgd_id = tab.doc.first_chunk(ChunkType::BKGD).unwrap().id;
        let text_id = tab.doc.first_chunk(ChunkType::TEXT).unwrap().id;
        let mut bkgd_removed = tab.doc.clone();
        bkgd_removed.chunks.retain(|c| c.id != bkgd_id);
        let opts_drag_bkgd = effective_options_for_simulated_doc(
            &tab,
            &bkgd_removed,
            &tab.preview_options,
            false,
            Some(bkgd_id.0),
        );
        assert!(opts_drag_bkgd.apply_bkgd);
        assert!(opts_drag_bkgd.override_bkgd.is_none());

        let opts_drag_text = effective_options_for_simulated_doc(
            &tab,
            &tab.doc,
            &tab.preview_options,
            false,
            Some(text_id.0),
        );
        assert!(!opts_drag_text.apply_bkgd);
    }

    #[test]
    fn drag_simulation_builds_live_preview_with_order_notes_and_broken_stream_error() {
        let doc = generate_sample_png("pixel_palette").expect("pixel_palette sample");
        let mut tab = DocumentTab::new(1, "pixel.png", None, true, doc.clone());
        let orig_dec = decode_document(&tab.original_doc, &PreviewOptions::default()).unwrap();
        tab.orig_decode = Some(orig_dec.clone());
        tab.mod_decode = Some(orig_dec);

        // Move PLTE after IDAT -> should still render grayscale fallback + emit OrderEffectNote
        let mut plte_after_idat = tab.doc.clone();
        let plte_idx = plte_after_idat
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::PLTE)
            .unwrap();
        let idat_idx = plte_after_idat
            .chunks
            .iter()
            .position(|c| c.chunk_type == ChunkType::IDAT)
            .unwrap();
        let plte_chunk = plte_after_idat.chunks.remove(plte_idx);
        plte_after_idat.chunks.insert(idat_idx, plte_chunk);

        tab.set_drag_simulation(LiveDragPreview {
            label_zh: "预演：PLTE 移至 IDAT 后".into(),
            label_en: "Preview: PLTE after IDAT".into(),
            tone: DragInsertionTone::Violation,
            preview_doc: plte_after_idat,
            extra_disabled: Vec::new(),
            source_key: 1,
            slot_key: 10,
        });
        let built = build_hover_preview_image(&tab, None, None);
        assert!(built.image.is_some());
        assert!(built.decode_error.is_none());
        assert!(
            built
                .order_notes
                .iter()
                .any(|n| n.chunk_type == Some(ChunkType::PLTE) && n.is_error)
        );
        assert_eq!(
            hover_preview_badge_label(&tab.hover_preview, Lang::En).as_deref(),
            Some("Preview: PLTE after IDAT")
        );

        // Removing all IDAT chunks -> should report decode_error cleanly without panicking
        let mut broken_doc = tab.doc.clone();
        broken_doc.chunks.retain(|c| c.chunk_type != ChunkType::IDAT);
        tab.set_drag_simulation(LiveDragPreview {
            label_zh: "删除 IDAT".into(),
            label_en: "Delete IDAT".into(),
            tone: DragInsertionTone::Delete,
            preview_doc: broken_doc,
            extra_disabled: Vec::new(),
            source_key: 2,
            slot_key: 0xDEAD_0001,
        });
        let broken = build_hover_preview_image(&tab, None, None);
        assert!(broken.image.is_none());
        let err_msg = broken.decode_error.expect("expected MissingIdat decode error");
        assert!(summarize_decode_error(&err_msg, Lang::Zh).contains("IDAT"));
    }

    #[test]
    fn clean_fast_preview_base_falls_back_to_orig_when_matte_is_baked() {
        let doc = generate_sample_png("studio_demo").expect("studio_demo sample");
        let mut tab = DocumentTab::new(1, "studio.png", None, true, doc);
        let orig_dec = decode_document(&tab.original_doc, &PreviewOptions::default()).unwrap();
        tab.orig_decode = Some(orig_dec.clone());
        tab.mod_decode = Some(orig_dec);

        // Clean default preview options -> uses mod_decode (&tab.doc)
        let (base_doc, _) = clean_fast_preview_base(&tab).expect("clean mod base");
        assert!(std::ptr::eq(base_doc, &tab.doc));

        // When apply_bkgd is enabled -> falls back to orig_decode (&tab.original_doc)
        tab.preview_options.apply_bkgd = true;
        let (fallback_doc, _) = clean_fast_preview_base(&tab).expect("orig fallback base");
        assert!(std::ptr::eq(fallback_doc, &tab.original_doc));
    }

    #[test]
    fn order_note_helpers_prioritize_errors_and_avoid_duplicate_prefixes() {
        let notes = vec![
            OrderEffectNote {
                title_zh: "gAMA 已屏蔽".into(),
                title_en: "gAMA muted".into(),
                detail_zh: "亮度曲线 gAMA 已被临时屏蔽".into(),
                detail_en: "Gamma curve gAMA is muted".into(),
                is_error: false,
                chunk_type: Some(ChunkType::GAMA),
            },
            OrderEffectNote {
                title_zh: "像素流在第 10 / 64 行中断".into(),
                title_en: "IDAT stream broke at row 10 / 64".into(),
                detail_zh: "像素流在第 10 / 64 行中断（IDAT 乱序）".into(),
                detail_en: "IDAT stream broke at row 10 / 64 (reordered)".into(),
                is_error: true,
                chunk_type: Some(ChunkType::IDAT),
            },
        ];

        let primary = select_primary_order_note(&notes).unwrap();
        assert!(primary.is_error);
        assert_eq!(primary.chunk_type, Some(ChunkType::IDAT));
        // Should not repeat title twice when detail already starts with title
        let body = format_order_note_body(primary, Lang::Zh);
        assert_eq!(body, "像素流在第 10 / 64 行中断（IDAT 乱序）");
    }

    #[test]
    fn v2_metadata_and_repair_capsule_formatting_stays_concise() {
        assert_eq!(
            format_top_left_metadata(Some("256×256 · 索引 8b"), None, 889),
            "256×256 · 索引 8b · 889 B"
        );
        assert_eq!(
            format_top_left_metadata(Some("256×256 · RGBA 8b"), Some("300 DPI"), 2048),
            "256×256 · RGBA 8b · 2.00 KB · 300 DPI"
        );

        let corrupted = generate_sample_png("corrupted_demo").expect("corrupted_demo sample");
        let diag = diagnose_png_repair(None, &corrupted);
        assert!(diag.is_damaged);
        let zh = format_repair_banner_summary(&diag, Lang::Zh);
        assert!(zh.contains("检测到尺寸头受损"));
        assert!(zh.contains('→'));
        assert!(!zh.contains('!'));
        assert!(!zh.contains('！'));
    }

    #[test]
    fn split_line_vertical_span_clamps_to_artwork_and_floating_chrome_clearance() {
        let stage = bounds(point(px(0.0), px(42.0)), size(px(1000.0), px(768.0)));
        // Fitted artwork inside clearance: span matches artwork top/bottom exactly
        let fitted = bounds(point(px(200.0), px(110.0)), size(px(500.0), px(500.0)));
        assert_eq!(
            split_line_vertical_span(stage, fitted, fitted, 52.0, 72.0),
            Some((110.0, 610.0))
        );

        // Tall zoomed artwork exceeding stage height: span clamps cleanly inside [sy+pad_top-8, sy+sh-pad_bottom+8]
        let zoomed = bounds(point(px(100.0), px(0.0)), size(px(800.0), px(1200.0)));
        assert_eq!(
            split_line_vertical_span(stage, zoomed, zoomed, 74.0, 110.0),
            Some((42.0 + 66.0, 42.0 + 768.0 - 102.0))
        );
    }

    #[test]
    fn subtle_diff_and_apng_offset_plot_overlays_build_with_native_aspect_ratio() {
        // 1. SubtleDiff builds at base image dimensions
        let static_doc = generate_sample_png("studio_demo").expect("studio_demo sample");
        let static_dec = decode_document(&static_doc, &PreviewOptions::default()).unwrap();
        assert!(is_overlay_active(CanvasOverlayMode::SubtleDiff));
        assert!(is_overlay_active(CanvasOverlayMode::ApngOffsetPlot));

        let (_, subtle_sz) = build_overlay_image(
            CanvasOverlayMode::SubtleDiff,
            ImageSourceFormat::Png,
            None,
            &static_doc,
            Some(&static_dec),
            None,
            None,
            None,
        )
        .expect("SubtleDiff overlay should build");
        assert_eq!(subtle_sz, (static_dec.image.width, static_dec.image.height));

        // Non-APNG returns None for ApngOffsetPlot
        assert!(
            build_overlay_image(
                CanvasOverlayMode::ApngOffsetPlot,
                ImageSourceFormat::Png,
                None,
                &static_doc,
                Some(&static_dec),
                None,
                None,
                None,
            )
            .is_none()
        );

        // 2. ApngOffsetPlot builds with scatter plot's own pixel aspect ratio (not IHDR dimensions)
        let apng_doc = generate_sample_png("bouncing_apng").expect("bouncing_apng sample");
        let apng_dec = decode_document(&apng_doc, &PreviewOptions::default()).unwrap();
        let wide_report = apng::ApngForensicsReport {
            frame_count: 20,
            median_delay_ms: 20,
            outlier_flash_frames: Vec::new(),
            decoded_delay_num_ascii: None,
            delay_binary_hint: None,
            has_varying_offsets: true,
            offset_points: (0..20).map(|i| (i * 18, (i % 5) * 8)).collect(),
            offset_bounds: Some((0, 0, 342, 32)),
        };
        let expected_plot = apng::render_apng_offset_plot(
            &wide_report,
            apng_dec.ihdr.width,
            apng_dec.ihdr.height,
            true,
        );
        let (_, plot_sz) = build_overlay_image(
            CanvasOverlayMode::ApngOffsetPlot,
            ImageSourceFormat::Png,
            None,
            &apng_doc,
            Some(&apng_dec),
            None,
            Some(&wide_report),
            None,
        )
        .expect("ApngOffsetPlot overlay should build");
        assert_eq!(plot_sz, (expected_plot.width, expected_plot.height));
        assert!(plot_sz.0 > plot_sz.1 * 2);

        // 3. Hover preview for TempOverlay(ApngOffsetPlot) preserves scatter plot pixel dimensions
        let mut tab = DocumentTab::new(1, "apng.png", None, true, apng_doc.clone());
        tab.mod_decode = Some(apng_dec);
        tab.set_hover_preview(HoverPreviewEffect::TempOverlay(
            CanvasOverlayMode::ApngOffsetPlot,
        ));
        let hover = build_hover_preview_image(&tab, None, Some(&wide_report));
        assert!(hover.image.is_some());
        assert_eq!(hover.image_size, Some((expected_plot.width, expected_plot.height)));

        // 4. Hover badge labels stay calm (no exclamation marks)
        for mode in [
            CanvasOverlayMode::SubtleDiff,
            CanvasOverlayMode::ApngOffsetPlot,
        ] {
            let eff = HoverPreviewEffect::TempOverlay(mode);
            for lang in [Lang::Zh, Lang::En] {
                let lbl = hover_preview_badge_label(&eff, lang).expect("overlay hover badge");
                assert!(!lbl.is_empty());
                assert!(!lbl.contains('!'));
                assert!(!lbl.contains('！'));
            }
        }
    }

    #[test]
    fn ai_visual_overlays_build_all_three_modes_with_accurate_aspect_ratios() {
        use crate::state::AiDetectTabCache;
        use lovely_png_core::build_png_document_from_rgba;

        // Build a non-square 160x96 test image so we verify aspect ratio fidelity
        // for PatchHeatmap & NoiseResidual vs square 512x512 native aspect ratio for FftSpectrum.
        let (w, h) = (160u32, 96u32);
        let mut buf = RgbaImageBuffer::new_transparent(w, h);
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 4) as usize;
                let checker = ((x + y) & 1) as u8 * 40;
                buf.pixels[off] = ((x * 255 / w) as u8).saturating_add(checker);
                buf.pixels[off + 1] = ((y * 255 / h) as u8).saturating_add(checker / 2);
                buf.pixels[off + 2] = 140;
                buf.pixels[off + 3] = 255;
            }
        }
        let rect_doc = build_png_document_from_rgba(w, h, &buf.pixels, 6, None)
            .expect("build rectangular PNG");
        let rect_dec = decode_document(&rect_doc, &PreviewOptions::default()).unwrap();

        let all_modes = [
            AiCanvasVisualMode::PatchHeatmap,
            AiCanvasVisualMode::NoiseResidual,
            AiCanvasVisualMode::FftSpectrum,
        ];

        // 1. Lazy detection (no cached report) builds valid RenderImages across all 3 modes
        for mode in all_modes {
            let ov_mode = CanvasOverlayMode::AiVisual(mode);
            assert!(is_overlay_active(ov_mode));

            let (_img, sz) = build_overlay_image(
                ov_mode,
                ImageSourceFormat::Png,
                None,
                &rect_doc,
                Some(&rect_dec),
                None,
                None,
                None,
            )
            .expect("AiVisual overlay should build lazily");

            match mode {
                AiCanvasVisualMode::PatchHeatmap | AiCanvasVisualMode::NoiseResidual => {
                    assert_eq!(sz, (w, h));
                    assert!(!overlay_suppresses_pixel_inspector(ov_mode));
                    assert!(!overlay_uses_native_dimensions(ov_mode));
                }
                AiCanvasVisualMode::FftSpectrum => {
                    assert_eq!(sz, (512, 512));
                    assert!(overlay_suppresses_pixel_inspector(ov_mode));
                    assert!(overlay_uses_native_dimensions(ov_mode));
                }
            }
        }

        // 2. Cached report path (AiDetectTabCache) & hover preview preserve exact dimensions
        let cached_report = ai_detect::detect_ai_image(&rect_doc, Some(&rect_dec.image));
        let mut tab = DocumentTab::new(2, "ai_rect.png", None, true, rect_doc.clone());
        tab.mod_decode = Some(rect_dec.clone());
        tab.ai_detect_cache = Some(AiDetectTabCache {
            doc_fingerprint: 1,
            has_decoded_image: true,
            report: cached_report.clone(),
            details_expanded: false,
            strip_stealth_alpha: true,
            neural_config_key: None,
            neural_running: false,
            neural_error: None,
        });

        for mode in all_modes {
            let ov_mode = CanvasOverlayMode::AiVisual(mode);
            let (_img, cached_sz) = build_overlay_image(
                ov_mode,
                ImageSourceFormat::Png,
                None,
                &rect_doc,
                Some(&rect_dec),
                None,
                None,
                Some(&cached_report),
            )
            .expect("AiVisual overlay should build from cached report");

            tab.set_hover_preview(HoverPreviewEffect::TempOverlay(ov_mode));
            let hover = build_hover_preview_image(&tab, None, None);
            assert!(hover.image.is_some());
            assert_eq!(hover.image_size, Some(cached_sz));

            let expected = if mode == AiCanvasVisualMode::FftSpectrum {
                (512, 512)
            } else {
                (w, h)
            };
            assert_eq!(cached_sz, expected);

            // 3. Hover badge labels and reading guides stay calm (no exclamation marks)
            let eff = HoverPreviewEffect::TempOverlay(ov_mode);
            for lang in [Lang::Zh, Lang::En] {
                let lbl = hover_preview_badge_label(&eff, lang).expect("AiVisual hover badge");
                assert!(!lbl.is_empty());
                assert!(!lbl.contains('!'));
                assert!(!lbl.contains('！'));
                let guide = tr(lang, mode.guide_zh(), mode.guide_en());
                assert!(!guide.is_empty());
                assert!(!guide.contains('!'));
                assert!(!guide.contains('！'));
            }
        }
    }

    #[test]
    fn live_align_preview_build_preserves_aspect_ratio_and_handles_damaged_png() {
        // Damaged PNG whose IHDR dimensions are tampered (`corrupted_demo`)
        let corrupted = generate_sample_png("corrupted_demo").expect("corrupted_demo sample");
        let stream = repair::decompress_idat_for_repair(&corrupted)
            .expect("corrupted_demo IDAT decompresses");
        let actual_len = stream.raw_bytes.len();

        // Scrubbing arbitrary dimensions (including oversized dims > 1280px) builds cleanly and
        // preserves true scrubbed aspect ratio up to LIVE_ALIGN_MAX_PREVIEW_DIM.
        let (_, wide_sz) = build_live_align_preview_image(
            &stream,
            &corrupted,
            2560,
            1280,
            LIVE_ALIGN_MAX_PREVIEW_DIM,
        )
        .expect("oversized live align preview should build");
        assert_eq!(wide_sz, (1280, 640));

        let (_, tall_sz) = build_live_align_preview_image(
            &stream,
            &corrupted,
            320,
            640,
            LIVE_ALIGN_MAX_PREVIEW_DIM,
        )
        .expect("native live align preview should build");
        assert_eq!(tall_sz, (320, 640));

        // Missing actual_idat_bytes falls back cleanly to decompressed stream length
        let raw_align = LiveDimensionAlign::for_document(&corrupted, 320, 640, None);
        assert!(raw_align.actual_idat_bytes.is_none());
        let resolved = resolve_live_align_with_fallback(raw_align, Some(actual_len));
        assert_eq!(resolved.actual_idat_bytes, Some(actual_len));
        let solved_h = resolved
            .auto_fit_height()
            .expect("auto_fit_height should compute with fallback stream length");
        assert!((1..=LIVE_ALIGN_MAX_DIM).contains(&solved_h));

        // Signed byte delta formatting stays crisp and free of exclamation marks
        let pos_delta = format_align_byte_delta(512);
        let neg_delta = format_align_byte_delta(-2048);
        assert_eq!(pos_delta, "+512 B");
        assert_eq!(neg_delta, "-2.00 KB");
        assert!(!pos_delta.contains('!') && !neg_delta.contains('！'));
    }

    #[test]
    fn live_align_drag_handle_delta_math_shift_precision_clamping_and_viewport_bounds() {
        // 1. px_per_unit floors safely at 0.25 for huge dimensions
        assert!((align_px_per_unit(600.0, 300) - 2.0).abs() < 1e-5);
        assert!((align_px_per_unit(200.0, 4096) - 0.25).abs() < 1e-5);

        // 2. Right-edge drag: normal vs Shift (4x finer) + clamping to 1..=LIVE_ALIGN_MAX_DIM
        let width_mode = CanvasDragMode::AlignWidth {
            start_x: px(400.0),
            start_w: 256,
            start_h: 128,
            px_per_unit_x: 2.0,
        };
        assert_eq!(
            compute_align_drag_dims(width_mode, point(px(440.0), px(999.0)), false),
            Some((276, 128))
        );
        assert_eq!(
            compute_align_drag_dims(width_mode, point(px(440.0), px(999.0)), true),
            Some((261, 128))
        );
        assert_eq!(
            compute_align_drag_dims(width_mode, point(px(-2000.0), px(0.0)), false),
            Some((1, 128))
        );
        assert_eq!(
            compute_align_drag_dims(width_mode, point(px(100_000.0), px(0.0)), false),
            Some((LIVE_ALIGN_MAX_DIM, 128))
        );

        // 3. Bottom-edge and Corner drag modes
        let height_mode = CanvasDragMode::AlignHeight {
            start_y: px(300.0),
            start_w: 256,
            start_h: 128,
            px_per_unit_y: 1.0,
        };
        assert_eq!(
            compute_align_drag_dims(height_mode, point(px(999.0), px(340.0)), false),
            Some((256, 168))
        );
        assert_eq!(
            compute_align_drag_dims(height_mode, point(px(999.0), px(340.0)), true),
            Some((256, 138))
        );

        let corner_mode = CanvasDragMode::AlignCorner {
            start_pos: point(px(500.0), px(400.0)),
            start_w: 300,
            start_h: 200,
            px_per_unit_x: 1.0,
            px_per_unit_y: 2.0,
        };
        assert_eq!(
            compute_align_drag_dims(corner_mode, point(px(540.0), px(480.0)), false),
            Some((340, 240))
        );
        assert_eq!(
            compute_align_drag_dims(corner_mode, point(px(540.0), px(480.0)), true),
            Some((310, 210))
        );

        // 4. Viewport clamping keeps handles grabbable when zoomed beyond viewport bounds
        let stage = bounds(point(px(372.0), px(42.0)), size(px(800.0), px(640.0)));
        let fitted_art = bounds(point(px(372.0 + 150.0), px(42.0 + 100.0)), size(px(400.0), px(300.0)));
        let fitted = compute_align_handle_layout(stage, fitted_art, 52.0, 112.0);
        assert!((fitted.right_x - 550.0).abs() < 1e-4);
        assert!((fitted.right_cy - 250.0).abs() < 1e-4);
        assert!((fitted.bottom_cx - 350.0).abs() < 1e-4);
        assert!((fitted.bottom_y - 400.0).abs() < 1e-4);
        assert!((fitted.corner_x - 550.0).abs() < 1e-4);
        assert!((fitted.corner_y - 400.0).abs() < 1e-4);

        let zoomed_art = bounds(point(px(372.0 - 400.0), px(42.0 - 300.0)), size(px(1800.0), px(1500.0)));
        let clamped = compute_align_handle_layout(stage, zoomed_art, 52.0, 112.0);
        assert!(clamped.right_x <= 800.0 - 14.0 + 1e-4 && clamped.right_x >= 16.0);
        assert!(clamped.bottom_y <= 640.0 - 112.0 + 6.0 && clamped.bottom_y >= 52.0);
        assert!(clamped.corner_x <= 800.0 - 14.0 + 1e-4);
        assert!(clamped.corner_y <= 640.0 - 112.0 + 6.0);
        assert!(clamped.readout_left >= 12.0 && clamped.readout_left + 128.0 <= 800.0 - 12.0);
    }

    #[test]
    fn stego_chunk_locator_groups_contiguous_runs_highlights_eof_and_collapses_ancillary() {
        use lovely_png_core::PngChunk;

        fn make_chunk(id: u64, ct: [u8; 4], len: usize) -> PngChunk {
            PngChunk {
                id: ChunkId(id),
                chunk_type: ChunkType(ct),
                data: vec![0u8; len],
                crc: 0,
                crc_valid: true,
                original_offset: 0,
            }
        }

        // 1. 32 IDATs where IDAT#6..32 (chunk indices 7..=33) are highlighted
        let mut chunks = vec![
            make_chunk(1, *b"IHDR", 13),
            make_chunk(2, *b"sRGB", 1),
        ];
        for i in 0..32u64 {
            chunks.push(make_chunk(3 + i, *b"IDAT", 16));
        }
        chunks.push(make_chunk(100, *b"IEND", 0));

        let doc = PngDocument {
            signature: lovely_png_core::PNG_SIGNATURE,
            signature_valid: true,
            chunks,
            trailing_data: Vec::new(),
            next_chunk_id: 200,
        };
        let hl_indices: Vec<usize> = (7..=33).collect();
        let nodes_zh = build_chunk_locator_nodes(&doc, &hl_indices, Some(200), Lang::Zh);
        let labels_zh: Vec<&str> = nodes_zh.iter().map(|n| n.label.as_str()).collect();
        assert_eq!(
            labels_zh,
            vec!["IHDR", "sRGB", "IDAT#1..5", "IDAT#6..32 · 隐写在此", "IEND"]
        );
        assert!(!nodes_zh[2].highlighted);
        assert!(nodes_zh[3].highlighted);
        assert_eq!(nodes_zh[3].first_chunk_id, Some(ChunkId(8)));

        let nodes_en = build_chunk_locator_nodes(&doc, &hl_indices, Some(200), Lang::En);
        assert_eq!(nodes_en[3].label, "IDAT#6..32 · Hidden");

        // 2. Trailing EOF data highlights EOF node specifically rather than IEND
        let mut eof_doc = doc.clone();
        eof_doc.trailing_data = b"PK\x03\x04hidden_zip_payload".to_vec();
        let chunks_end: usize = 8
            + eof_doc
                .chunks
                .iter()
                .map(PngChunk::total_disk_len)
                .sum::<usize>();
        let iend_idx = eof_doc.chunks.len() - 1;
        let eof_nodes = build_chunk_locator_nodes(&eof_doc, &[iend_idx], Some(chunks_end), Lang::Zh);
        let last = eof_nodes.last().expect("EOF node");
        assert!(last.is_eof);
        assert!(last.highlighted);
        assert_eq!(last.label, "文件尾 · 隐写在此");
        assert!(!eof_nodes[eof_nodes.len() - 2].highlighted);

        // 3. Many distinct ancillary chunk types collapse middle non-highlighted runs compactly
        let busy_chunks = vec![
            make_chunk(1, *b"IHDR", 13),
            make_chunk(2, *b"gAMA", 4),
            make_chunk(3, *b"cHRM", 32),
            make_chunk(4, *b"sRGB", 1),
            make_chunk(5, *b"pHYs", 9),
            make_chunk(6, *b"tEXt", 12),
            make_chunk(7, *b"zTXt", 12),
            make_chunk(8, *b"tIME", 7),
            make_chunk(9, *b"IDAT", 24),
            make_chunk(10, *b"IDAT", 24),
            make_chunk(11, *b"IEND", 0),
        ];
        let busy_doc = PngDocument {
            signature: lovely_png_core::PNG_SIGNATURE,
            signature_valid: true,
            chunks: busy_chunks,
            trailing_data: Vec::new(),
            next_chunk_id: 30,
        };
        let compact = build_chunk_locator_nodes(&busy_doc, &[8, 9], None, Lang::Zh);
        assert!(compact.len() <= CHUNK_LOCATOR_MAX_NODES);
        assert_eq!(compact[0].label, "IHDR");
        assert!(compact[1].is_ellipsis);
        assert_eq!(compact[1].label, "… +7 块");
        assert_eq!(compact[2].label, "IDAT#1..2 · 隐写在此");
        assert_eq!(compact[3].label, "IEND");
    }

    #[test]
    fn stego_pixel_region_bbox_expands_thin_strips_clamps_to_artwork_and_places_callouts_safely() {
        let stage = bounds(point(px(372.0), px(42.0)), size(px(900.0), px(640.0)));
        let art = bounds(
            point(px(372.0 + 90.0), px(42.0 + 240.0)),
            size(px(720.0), px(120.0)),
        );

        // 1. Thin 1-row strip (misc53 style: 900x150 image, row 0 cols 0..=111)
        let (row_rect, exp_x, exp_y) =
            compute_stego_screen_rect(art, 900, 150, (0, 0, 111, 0), STEGO_MIN_FRAME_PX);
        assert!(!exp_x);
        assert!(exp_y);
        assert!(row_rect.height >= STEGO_MIN_FRAME_PX - 1e-4);
        assert!(row_rect.top >= f32::from(art.origin.y) - 2.0 - 1e-4);
        assert!(row_rect.bottom() <= f32::from(art.origin.y) + f32::from(art.size.height) + 2.0);

        let start_pt = map_stego_pixel_center(art, 900, 150, (0, 0), row_rect, exp_x, exp_y);
        let end_pt = map_stego_pixel_center(art, 900, 150, (111, 0), row_rect, exp_x, exp_y);
        assert!((start_pt.1 - (row_rect.top + row_rect.height * 0.5)).abs() < 1e-4);
        let arrow_xy =
            compute_stego_scan_arrow(forensics::ZstegScanOrder::Xy, row_rect, start_pt, end_pt)
                .expect("horizontal scan arrow");
        assert!(arrow_xy.end_x > arrow_xy.start_x);

        // 2. Thin 2-col full-height vertical strip (misc54/misc55 style: cols 0..=1, rows 0..=149)
        let tall_art = bounds(
            point(px(372.0 + 80.0), px(42.0 + 60.0)),
            size(px(360.0), px(460.0)),
        );
        let (col_rect, col_exp_x, col_exp_y) =
            compute_stego_screen_rect(tall_art, 900, 150, (0, 0, 1, 149), STEGO_MIN_FRAME_PX);
        assert!(col_exp_x);
        assert!(!col_exp_y);
        assert!(col_rect.width >= STEGO_MIN_FRAME_PX - 1e-4);
        assert!(col_rect.left >= f32::from(tall_art.origin.x) - 2.0 - 1e-4);

        let top_pt =
            map_stego_pixel_center(tall_art, 900, 150, (0, 0), col_rect, col_exp_x, col_exp_y);
        let bot_pt =
            map_stego_pixel_center(tall_art, 900, 150, (1, 149), col_rect, col_exp_x, col_exp_y);
        let arrow_yx =
            compute_stego_scan_arrow(forensics::ZstegScanOrder::Yx, col_rect, top_pt, bot_pt)
                .expect("downward scan arrow");
        assert!(arrow_yx.end_y > arrow_yx.start_y);

        let arrow_up = compute_stego_scan_arrow(
            forensics::ZstegScanOrder::YxBottomUp,
            col_rect,
            bot_pt,
            top_pt,
        )
        .expect("upward scan arrow");
        assert!(arrow_up.end_y < arrow_up.start_y);

        // Callout for tall full-height vertical strip stays strictly inside safe chrome bounds
        let (tag_x, tag_y) =
            compute_stego_callout_position(stage, col_rect, 52.0, 120.0, 240.0, 26.0);
        assert!(tag_x >= 14.0 && tag_x + 240.0 <= 900.0 - 14.0 + 1e-4);
        assert!(tag_y >= 52.0 && tag_y + 26.0 <= 640.0 - 120.0 + 1e-4);
        // Should sit cleanly to the right of the left-edge column strip
        let local_col_right = col_rect.right() - f32::from(stage.origin.x);
        assert!(tag_x >= local_col_right);
    }

    #[test]
    fn stego_carved_preview_and_scan_labels_are_clean_and_safe() {
        let sample = generate_sample_png("pixel_palette").expect("pixel_palette sample");
        let ihdr = sample.parse_ihdr().expect("sample ihdr");
        let bytes = sample.to_bytes();

        let (_, sz) =
            build_stego_carved_preview_image(&bytes).expect("valid PNG bytes should decode");
        assert_eq!(sz, (ihdr.width, ihdr.height));
        assert!(build_stego_carved_preview_image(b"not a png").is_none());

        for order in [
            forensics::ZstegScanOrder::Xy,
            forensics::ZstegScanOrder::Yx,
            forensics::ZstegScanOrder::XyBottomUp,
            forensics::ZstegScanOrder::YxBottomUp,
            forensics::ZstegScanOrder::XyRightToLeft,
            forensics::ZstegScanOrder::YxRightToLeft,
        ] {
            for lang in [Lang::Zh, Lang::En] {
                let lbl = scan_order_short_label(order, lang);
                assert!(!lbl.is_empty());
                assert!(!lbl.contains('!') && !lbl.contains('！'));
                assert!(!lbl.to_ascii_lowercase().contains("zsteg"));
            }
        }

        // misc55 headline must render in full at desktop stage widths without mid-glyph clipping
        let misc55_title = "深度定位 · 像素低位藏匿 ZIP 压缩包 (含 Flag)";
        assert_eq!(truncate_hud_headline(misc55_title, 64), misc55_title);
        assert_eq!(truncate_hud_headline(misc55_title, 48), misc55_title);
        let narrow = truncate_hud_headline(misc55_title, 20);
        assert!(narrow.ends_with('…'));
        assert!(narrow.chars().count() < misc55_title.chars().count());
    }

    #[test]
    fn apng_single_active_gpu_slot_evicts_previous_frame_and_replays_cleanly() {
        let make_frame = |r: u8, delay_ms: u32, truncated: bool| {
            (
                RgbaImageBuffer {
                    width: 2,
                    height: 2,
                    pixels: vec![r, 10, 20, 255, r, 10, 20, 255, r, 10, 20, 255, r, 10, 20, 255],
                },
                delay_ms,
                Vec::new(),
                truncated,
            )
        };
        let frames = vec![
            make_frame(10, 50, false),
            make_frame(20, 50, false),
            make_frame(30, 50, true),
        ];

        let mut active_slot: Option<(usize, Arc<RenderImage>)> = None;

        // 1. First upload for frame 0 allocates 1 texture and evicts nothing
        let evicted0 = sync_active_apng_gpu_slot(&mut active_slot, Some(0), &frames);
        assert!(evicted0.is_none());
        let img0 = active_slot.as_ref().expect("frame 0 active").1.clone();
        assert_eq!(active_slot.as_ref().unwrap().0, 0);

        // 2. Staying on frame 0 is a no-op (no reallocation, no eviction)
        let evicted_same = sync_active_apng_gpu_slot(&mut active_slot, Some(0), &frames);
        assert!(evicted_same.is_none());
        assert!(Arc::ptr_eq(&active_slot.as_ref().unwrap().1, &img0));

        // 3. Advancing to frame 1 immediately returns frame 0's GPU handle for `window.drop_image`
        let evicted1 = sync_active_apng_gpu_slot(&mut active_slot, Some(1), &frames)
            .expect("frame 0 should be evicted when advancing to frame 1");
        assert!(Arc::ptr_eq(&evicted1, &img0));
        assert_eq!(active_slot.as_ref().unwrap().0, 1);
        let img1 = active_slot.as_ref().unwrap().1.clone();
        assert!(!Arc::ptr_eq(&img1, &img0));

        // 4. Clearing target evicts frame 1 and leaves slot empty
        let evicted_clear = sync_active_apng_gpu_slot(&mut active_slot, None, &frames)
            .expect("frame 1 should be evicted when target is None");
        assert!(Arc::ptr_eq(&evicted_clear, &img1));
        assert!(active_slot.is_none());

        // 5. Replay rewind math for finite num_plays > 0
        assert_eq!(toggle_apng_playback_state(false, 2, 3), (true, 0));
        assert_eq!(toggle_apng_playback_state(false, 5, 3), (true, 0));
        assert_eq!(toggle_apng_playback_state(false, 1, 3), (true, 1));
        assert_eq!(toggle_apng_playback_state(true, 1, 3), (false, 1));
        assert_eq!(toggle_apng_playback_state(false, 0, 1), (false, 0));

        // 6. Truncated frame warning notice is calm (zero exclamation marks)
        let cache = ApngFrameCache {
            tab_id: 1,
            render_revision: 1,
            info: apng::ApngAnimation {
                num_frames: 3,
                num_plays: 1,
                default_image_is_frame_0: true,
                frames: Vec::new(),
            },
            frames,
            active_gpu_frame: None,
            decode_error: None,
        };
        for lang in [Lang::Zh, Lang::En] {
            let notice = format_apng_warning_notice(&cache, 2, lang).expect("truncated notice");
            assert!(!notice.is_empty());
            assert!(!notice.contains('!') && !notice.contains('！'));
        }
    }

    #[test]
    fn non_8bit_pixel_inspector_formatting_and_bitplane_bounds_are_exact() {
        // 1. Bit-plane upper bounds across all PNG bit depths
        assert_eq!(bitplane_max_bit_for_depth(1), 0);
        assert_eq!(bitplane_max_bit_for_depth(2), 1);
        assert_eq!(bitplane_max_bit_for_depth(4), 3);
        assert_eq!(bitplane_max_bit_for_depth(8), 7);
        assert_eq!(bitplane_max_bit_for_depth(16), 15);

        // 2. 16-bit RGBA exact native channels alongside #RRGGBB · x,y
        let sample_16_rgba = PixelInspectorSample {
            x: 12,
            y: 34,
            rgba: [255, 128, 0, 255],
            palette_index: None,
            scanline_filter: Some(2),
            bit_depth: 16,
            color_type: ColorType::Rgba,
            native_channels: vec![65535, 32768, 0, 65535],
        };
        let out_16_rgba = format_pixel_inspector_readout(&sample_16_rgba, 1100.0);
        assert_eq!(
            out_16_rgba,
            "16b · R=65535 G=32768 B=0 A=65535 · #FF8000 · 12,34"
        );

        // 3. 16-bit Grayscale & GrayscaleAlpha
        let sample_16_gray = PixelInspectorSample {
            x: 3,
            y: 4,
            rgba: [128, 128, 128, 255],
            palette_index: None,
            scanline_filter: None,
            bit_depth: 16,
            color_type: ColorType::Grayscale,
            native_channels: vec![32896],
        };
        assert_eq!(
            format_pixel_inspector_readout(&sample_16_gray, 1000.0),
            "16b · Gray=32896 · #808080 · 3,4"
        );
        let sample_16_ga = PixelInspectorSample {
            x: 3,
            y: 4,
            rgba: [128, 128, 128, 128],
            palette_index: None,
            scanline_filter: None,
            bit_depth: 16,
            color_type: ColorType::GrayscaleAlpha,
            native_channels: vec![32896, 32768],
        };
        assert_eq!(
            format_pixel_inspector_readout(&sample_16_ga, 1000.0),
            "16b · Gray=32896 A=32768 · #808080 · 3,4"
        );

        // 4. 4-bit Grayscale & 2-bit Indexed with alpha
        let sample_4_gray = PixelInspectorSample {
            x: 5,
            y: 6,
            rgba: [187, 187, 187, 255],
            palette_index: None,
            scanline_filter: None,
            bit_depth: 4,
            color_type: ColorType::Grayscale,
            native_channels: vec![11],
        };
        assert_eq!(
            format_pixel_inspector_readout(&sample_4_gray, 1000.0),
            "4b · val=11 (0xB) · #BBBBBB · 5,6"
        );

        let sample_2_idx = PixelInspectorSample {
            x: 7,
            y: 8,
            rgba: [0x11, 0x22, 0x33, 128],
            palette_index: Some(3),
            scanline_filter: None,
            bit_depth: 2,
            color_type: ColorType::Indexed,
            native_channels: vec![3],
        };
        assert_eq!(
            format_pixel_inspector_readout(&sample_2_idx, 1000.0),
            "2b · Idx #3 · #112233 A=128 · 7,8"
        );

        // 5. 8-bit translucent vs opaque
        let sample_8_alpha = PixelInspectorSample {
            x: 9,
            y: 10,
            rgba: [0xAA, 0xBB, 0xCC, 128],
            palette_index: None,
            scanline_filter: None,
            bit_depth: 8,
            color_type: ColorType::Rgba,
            native_channels: vec![0xAA, 0xBB, 0xCC, 128],
        };
        assert_eq!(
            format_pixel_inspector_readout(&sample_8_alpha, 1000.0),
            "#AABBCC A=128 · 9,10"
        );

        let sample_8_opaque = PixelInspectorSample {
            x: 9,
            y: 10,
            rgba: [0xAA, 0xBB, 0xCC, 255],
            palette_index: None,
            scanline_filter: None,
            bit_depth: 8,
            color_type: ColorType::Rgb,
            native_channels: vec![0xAA, 0xBB, 0xCC],
        };
        assert_eq!(
            format_pixel_inspector_readout(&sample_8_opaque, 1000.0),
            "#AABBCC · 9,10"
        );
    }

    #[test]
    fn mismatched_dimension_diff_heatmap_aligns_cleanly_and_formats_similarity_summary() {
        let make_solid = |w: u32, h: u32, px_rgba: [u8; 4]| {
            let mut buf = RgbaImageBuffer::new_transparent(w, h);
            for y in 0..h {
                for x in 0..w {
                    buf.set_pixel(x, y, px_rgba);
                }
            }
            buf
        };

        let img_a = make_solid(32, 24, [40, 120, 210, 255]);
        let img_b = make_solid(48, 16, [40, 120, 210, 255]);

        // 1. Aligning mismatched dimensions eliminates magenta [255, 0, 180, 255] mismatch artifacts
        for (mode, expected_dims) in [
            (SimilarityAlignMode::ResizeToA, (32, 24)),
            (SimilarityAlignMode::ResizeToB, (48, 16)),
            (SimilarityAlignMode::CenterCrop, (32, 16)),
        ] {
            let diff = build_aligned_diff_heatmap(&img_a, &img_b, mode);
            assert_eq!((diff.width, diff.height), expected_dims);
            for y in 0..diff.height {
                for x in 0..diff.width {
                    assert_ne!(
                        diff.get_pixel(x, y),
                        Some([255, 0, 180, 255]),
                        "aligned diff heatmap should never emit dimension-mismatch magenta"
                    );
                }
            }
        }

        // 2. CompareSimilaritySummary formatting, CJK-safe char truncation, and verdict colors
        let report = compute_image_similarity(&img_a, &img_b, SimilarityAlignMode::ResizeToA);
        let summary = CompareSimilaritySummary::from_report("测试对比样本图片_高分辨率版本.png", &report);
        assert!(!summary.dims_matched);

        for lang in [Lang::Zh, Lang::En] {
            for compact in [false, true] {
                let metrics = format_compare_similarity_metrics(&summary, lang, compact);
                assert!(metrics.contains("SSIM"));
                assert!(metrics.contains('%'));
                assert!(!metrics.contains('!') && !metrics.contains('！'));
            }
            let ext_target = format_compare_similarity_target(&summary, true, lang, 10);
            assert!(ext_target.starts_with("vs "));
            assert!(ext_target.ends_with('…'));
            assert_eq!(ext_target.trim_start_matches("vs ").chars().count(), 10);

            let orig_target = format_compare_similarity_target(&summary, false, lang, 16);
            assert_eq!(
                orig_target,
                match lang {
                    Lang::Zh => "vs 原图",
                    Lang::En => "vs Original",
                }
            );
        }

        let theme = ThemeColors::light();
        assert_eq!(
            similarity_verdict_color(SimilarityVerdict::Identical, &theme),
            theme.success
        );
        assert_eq!(
            similarity_verdict_color(SimilarityVerdict::NearlyIdentical, &theme),
            theme.success
        );
        assert_eq!(
            similarity_verdict_color(SimilarityVerdict::HighSimilarity, &theme),
            theme.accent
        );
        assert_eq!(
            similarity_verdict_color(SimilarityVerdict::ModerateSimilarity, &theme),
            theme.warning
        );
        assert_eq!(
            similarity_verdict_color(SimilarityVerdict::Different, &theme),
            theme.danger
        );

        // 3. Split mode with mismatched dimensions (320x240 active vs 256x256 taller external)
        //    fits BOTH image_rect and before_rect strictly within [pad_top, sh - pad_bottom]
        let stage = bounds(point(px(0.0), px(0.0)), size(px(1068.0), px(760.0)));
        let pad_top = 104.0;
        let pad_bottom = 72.0;
        let payload = CanvasPaintPayload {
            theme,
            compare_mode: CompareMode::Split,
            hold_original: false,
            fit_to_view: true,
            zoom: 1.0,
            pan_x: 0.0,
            pan_y: 0.0,
            split_ratio: 0.5,
            pad_top,
            pad_bottom,
            dragging_split: false,
            hovering_split: false,
            after_img: None,
            before_img: None,
            orig_img: None,
            diff_img: None,
            after_size: (320, 240),
            before_size: (256, 256),
            orig_size: (320, 240),
            diff_size: (320, 256),
            is_hover_preview: false,
            hover_decode_broken: false,
            live_align_active: false,
            live_align_exact_fit: false,
            stego_single_stage: false,
            stego_visual: StegoCanvasVisual::None,
            paint_failed: Rc::new(Cell::new(false)),
        };
        let geom = compute_viewport_geometry(stage, &payload);
        let max_bottom = 760.0 - pad_bottom;
        for rect in [geom.image_rect, geom.before_rect] {
            let top = f32::from(rect.origin.y);
            let bottom = top + f32::from(rect.size.height);
            assert!(
                top >= pad_top - 0.5,
                "split rect top {top} overflowed above pad_top {pad_top}"
            );
            assert!(
                bottom <= max_bottom + 0.5,
                "split rect bottom {bottom} overflowed below {max_bottom}"
            );
        }
    }

    #[test]
    fn non_png_jpeg_tab_ai_visual_overlays_and_metadata_capsule_work_cleanly() {
        use crate::state::AiDetectTabCache;
        use image::{ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder};

        // Encode a real rectangular 144x96 JPEG in memory and open via AppStore::open_any_image_bytes
        let (w, h) = (144u32, 96u32);
        let mut rgb_img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                let checker = ((x + y) & 1) as u8 * 32;
                rgb_img.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        ((x * 255 / w) as u8).saturating_add(checker),
                        ((y * 255 / h) as u8).saturating_add(checker / 2),
                        160,
                    ]),
                );
            }
        }
        let mut jpeg_bytes = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_bytes, 90)
            .write_image(rgb_img.as_raw(), w, h, image::ExtendedColorType::Rgb8)
            .expect("encode test JPEG");

        let mut store = AppStore::new();
        let tab_idx = store
            .open_any_image_bytes("sample_photo.jpg", Some(PathBuf::from("sample_photo.jpg")), &jpeg_bytes)
            .expect("open JPEG via open_any_image_bytes");
        let mut tab = store.tabs.remove(tab_idx);

        assert!(!tab.is_png());
        assert_eq!(tab.source_format, ImageSourceFormat::Jpeg);
        assert!(tab.mod_decode.is_some());
        assert!(effective_raw_source_bytes(&tab).is_none());

        // 1. Top-left metadata pill displays `{w}×{h} · JPEG · {format_bytes(raw_len)}`
        let badge = format_non_png_metadata_badge(Some((w, h)), tab.source_format);
        let meta = format_top_left_metadata(Some(&badge), None, jpeg_bytes.len());
        assert_eq!(
            meta,
            format!("{w}×{h} · JPEG · {}", format_bytes(jpeg_bytes.len()))
        );
        assert!(!meta.contains("RGBA"));
        assert!(!meta.contains("8b"));
        assert!(!meta.contains('!'));
        assert!(!meta.contains('！'));

        // 2. PNG-only overlays are suppressed cleanly on non-PNG tabs
        for png_only in [
            CanvasOverlayMode::FilterHeatmap,
            CanvasOverlayMode::BitPlane { channel: 0, bit: 0 },
            CanvasOverlayMode::LsbHighlight,
            CanvasOverlayMode::ApngOffsetPlot,
        ] {
            assert!(
                build_overlay_image(
                    png_only,
                    tab.source_format,
                    tab.raw_source_bytes.as_deref(),
                    &tab.doc,
                    tab.mod_decode.as_ref(),
                    None,
                    None,
                    None,
                )
                .is_none(),
                "PNG-only overlay {png_only:?} should return None on JPEG tab"
            );
        }

        // 3. All 3 AI visual modes work lazily (via detect_ai_generic_image, no cache) AND cached
        let all_modes = [
            AiCanvasVisualMode::PatchHeatmap,
            AiCanvasVisualMode::NoiseResidual,
            AiCanvasVisualMode::FftSpectrum,
        ];

        for mode in all_modes {
            let ov_mode = CanvasOverlayMode::AiVisual(mode);
            let (_img, lazy_sz) = build_overlay_image(
                ov_mode,
                tab.source_format,
                tab.raw_source_bytes.as_deref(),
                &tab.doc,
                tab.mod_decode.as_ref(),
                None,
                None,
                None,
            )
            .expect("AiVisual overlay should build lazily on JPEG tab");

            let expected = if mode == AiCanvasVisualMode::FftSpectrum {
                (512, 512)
            } else {
                (w, h)
            };
            assert_eq!(lazy_sz, expected);

            // Hover TempOverlay lazily on non-PNG tab also succeeds with exact aspect ratio
            tab.set_hover_preview(HoverPreviewEffect::TempOverlay(ov_mode));
            let hover = build_hover_preview_image(&tab, None, None);
            assert!(hover.image.is_some());
            assert_eq!(hover.image_size, Some(expected));
        }

        // 4. Cached generic report path matches exact dimensions
        let dec_buf = &tab.mod_decode.as_ref().expect("decoded JPEG").image;
        let cached_report =
            ai_detect::detect_ai_generic_image(tab.source_format, &jpeg_bytes, dec_buf);
        assert_eq!(cached_report.source_format, ImageSourceFormat::Jpeg);
        tab.ai_detect_cache = Some(AiDetectTabCache::new(
            1,
            true,
            cached_report.clone(),
            false,
            true,
        ));
        for mode in all_modes {
            let ov_mode = CanvasOverlayMode::AiVisual(mode);
            let (_img, cached_sz) = build_overlay_image(
                ov_mode,
                tab.source_format,
                tab.raw_source_bytes.as_deref(),
                &tab.doc,
                tab.mod_decode.as_ref(),
                None,
                None,
                Some(&cached_report),
            )
            .expect("AiVisual overlay should build from cached generic report");
            let expected = if mode == AiCanvasVisualMode::FftSpectrum {
                (512, 512)
            } else {
                (w, h)
            };
            assert_eq!(cached_sz, expected);
        }
    }

    fn sample_neural_ensemble_report(
        model_count: usize,
        face_prob: f32,
        bg_prob: f32,
        inference_ms: u64,
    ) -> NeuralEnsembleReport {
        use lovely_png_core::{
            DetectedFaceRegion, ModelSpecialty, NeuralTileScore, build_per_model_ensemble_entry,
            summarize_neural_ensemble,
        };

        let mut entries = vec![build_per_model_ensemble_entry(
            "deepfake_v2_int8",
            "Deepfake v2",
            ModelSpecialty::FaceDeepfake,
            0.73,
            Some(face_prob),
            face_prob,
            bg_prob,
            None,
            None,
            1,
            inference_ms,
        )];
        if model_count >= 2 {
            entries.push(build_per_model_ensemble_entry(
                "frontier_2026_fp16",
                "Frontier 2026",
                ModelSpecialty::FrontierModernAi,
                0.86,
                Some(face_prob),
                face_prob,
                bg_prob,
                None,
                None,
                1,
                inference_ms / 2,
            ));
        }
        if model_count >= 3 {
            entries.push(build_per_model_ensemble_entry(
                "smogy_int8",
                "SMOGY",
                ModelSpecialty::LegacyDiffusion,
                0.04,
                Some(0.08),
                0.10,
                0.03,
                None,
                None,
                1,
                inference_ms / 3,
            ));
        }

        let faces = vec![DetectedFaceRegion {
            x: 24,
            y: 16,
            width: 48,
            height: 48,
            detect_score: 0.94,
            best_fake_prob: face_prob,
            mean_fake_prob: face_prob,
            top_model_name: "Deepfake v2".to_string(),
        }];
        let tiles = vec![
            NeuralTileScore {
                x: 16,
                y: 8,
                width: 64,
                height: 64,
                is_face_region: true,
                fake_prob: face_prob,
                top_model_name: "Deepfake v2".to_string(),
            },
            NeuralTileScore {
                x: 64,
                y: 32,
                width: 64,
                height: 64,
                is_face_region: false,
                fake_prob: bg_prob,
                top_model_name: "Deepfake v2".to_string(),
            },
        ];
        summarize_neural_ensemble(entries, faces, tiles, true)
    }

    #[test]
    fn forensic_overlay_gpu_slot_caches_reuploads_and_evicts_all_seven_modes() {
        use image::{ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder};

        let (w, h) = (128u32, 96u32);
        let mut rgb_img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                rgb_img.put_pixel(
                    x,
                    y,
                    image::Rgb([
                        ((x * 255 / w) as u8).wrapping_add((y & 7) as u8 * 8),
                        ((y * 255 / h) as u8).wrapping_add((x & 7) as u8 * 8),
                        140,
                    ]),
                );
            }
        }
        let mut jpeg_bytes = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_bytes, 88)
            .write_image(rgb_img.as_raw(), w, h, image::ExtendedColorType::Rgb8)
            .expect("encode forensic test JPEG");

        let mut store = AppStore::new();
        let tab_idx = store
            .open_any_image_bytes(
                "forensic_canvas.jpg",
                Some(PathBuf::from("forensic_canvas.jpg")),
                &jpeg_bytes,
            )
            .expect("open JPEG tab");
        let tab_id = store.tabs[tab_idx].id;
        let _ = store.ensure_authenticity_report();
        let auth_rev = store
            .active_tab()
            .and_then(|t| t.authenticity_cache.as_ref())
            .expect("authenticity cache initialized")
            .revision;
        store.apply_authenticity_ensemble_result(
            tab_id,
            auth_rev,
            sample_neural_ensemble_report(2, 0.92, 0.04, 180),
        );

        let mut slot: Option<ForensicOverlayCacheEntry> = None;
        let mut prev_ptr: Option<usize> = None;

        assert_eq!(ForensicCanvasOverlay::ACTIVE_MODES.len(), 7);
        for &mode in ForensicCanvasOverlay::ACTIVE_MODES {
            store.set_forensic_overlay(mode);
            let tab = store.active_tab().expect("active tab");
            let ens = tab
                .authenticity_cache
                .as_ref()
                .and_then(|c| c.report.neural_ensemble.as_ref());
            let key = forensic_overlay_cache_key(
                tab_id,
                tab.content_revision,
                tab.forensic_overlay,
                tab.ela_quality,
                tab.ela_scale,
                ens,
            );
            let displaced = sync_forensic_overlay_gpu_slot(&mut slot, Some(key), || {
                store.active_forensic_overlay_rgba()
            });
            if let Some(expected_old_ptr) = prev_ptr {
                let evicted = displaced.expect("switching forensic mode must evict old GPU image");
                assert_eq!(Arc::as_ptr(&evicted) as usize, expected_old_ptr);
            } else {
                assert!(displaced.is_none());
            }

            let (cached_key, cached_img, cached_sz) = slot.as_ref().expect("slot populated");
            assert_eq!(*cached_key, key);
            if mode == ForensicCanvasOverlay::FftSpectrum {
                assert_eq!(*cached_sz, (512, 512));
            } else {
                assert_eq!(*cached_sz, (w, h));
            }
            let cur_ptr = Arc::as_ptr(cached_img) as usize;

            // Repeating the same key must hit cache without rebuilding or evicting
            let mut rebuilt = false;
            let hit_evicted = sync_forensic_overlay_gpu_slot(&mut slot, Some(key), || {
                rebuilt = true;
                store.active_forensic_overlay_rgba()
            });
            assert!(!rebuilt);
            assert!(hit_evicted.is_none());
            prev_ptr = Some(cur_ptr);
        }

        // Adjusting ELA quality/scale re-uploads and immediately returns the old GPU handle
        store.set_forensic_overlay(ForensicCanvasOverlay::Ela);
        let tab = store.active_tab().expect("active tab");
        let ens = tab
            .authenticity_cache
            .as_ref()
            .and_then(|c| c.report.neural_ensemble.as_ref());
        let ela_key_1 = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            tab.forensic_overlay,
            tab.ela_quality,
            tab.ela_scale,
            ens,
        );
        let displaced_to_ela = sync_forensic_overlay_gpu_slot(&mut slot, Some(ela_key_1), || {
            store.active_forensic_overlay_rgba()
        });
        assert!(displaced_to_ela.is_some());
        let ela_ptr_1 = Arc::as_ptr(&slot.as_ref().expect("ELA slot").1) as usize;

        store.set_ela_params(80, 25.0);
        let tab = store.active_tab().expect("active tab");
        let ens = tab
            .authenticity_cache
            .as_ref()
            .and_then(|c| c.report.neural_ensemble.as_ref());
        let ela_key_2 = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            tab.forensic_overlay,
            tab.ela_quality,
            tab.ela_scale,
            ens,
        );
        assert_ne!(ela_key_1, ela_key_2);
        let displaced_ela = sync_forensic_overlay_gpu_slot(&mut slot, Some(ela_key_2), || {
            store.active_forensic_overlay_rgba()
        })
        .expect("updating ELA params must evict previous ELA texture");
        assert_eq!(Arc::as_ptr(&displaced_ela) as usize, ela_ptr_1);

        // Switching to None immediately drops the cached texture and leaves the slot empty
        store.set_forensic_overlay(ForensicCanvasOverlay::None);
        let evicted_on_close = sync_forensic_overlay_gpu_slot(&mut slot, None, || {
            panic!("None overlay must never invoke RGBA renderer")
        });
        assert!(evicted_on_close.is_some());
        assert!(slot.is_none());
    }

    #[test]
    fn neural_local_overlay_cache_key_invalidates_on_ensemble_completion() {
        use image::{ImageEncoder, RgbImage, codecs::jpeg::JpegEncoder};

        let (w, h) = (128u32, 96u32);
        let mut rgb_img = RgbImage::new(w, h);
        for y in 0..h {
            for x in 0..w {
                rgb_img.put_pixel(x, y, image::Rgb([(x * 2) as u8, (y * 2) as u8, 128]));
            }
        }
        let mut jpeg_bytes = Vec::new();
        JpegEncoder::new_with_quality(&mut jpeg_bytes, 90)
            .write_image(rgb_img.as_raw(), w, h, image::ExtendedColorType::Rgb8)
            .expect("encode neural overlay test JPEG");

        let mut store = AppStore::new();
        let tab_idx = store
            .open_any_image_bytes(
                "neural_local_test.jpg",
                Some(PathBuf::from("neural_local_test.jpg")),
                &jpeg_bytes,
            )
            .expect("open JPEG tab");
        let tab_id = store.tabs[tab_idx].id;

        // Prime slot with ELA first so we verify switching to pre-ensemble NeuralLocal evicts it.
        let mut slot: Option<ForensicOverlayCacheEntry> = None;
        store.set_forensic_overlay(ForensicCanvasOverlay::Ela);
        let tab = store.active_tab().expect("active tab");
        let ela_key_before = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            tab.forensic_overlay,
            tab.ela_quality,
            tab.ela_scale,
            None,
        );
        let _ = sync_forensic_overlay_gpu_slot(&mut slot, Some(ela_key_before), || {
            store.active_forensic_overlay_rgba()
        });
        let ela_ptr = Arc::as_ptr(&slot.as_ref().expect("ELA cached").1) as usize;

        // Enable NeuralLocal BEFORE ensemble runs: old ELA texture must be evicted and slot stays empty.
        store.set_forensic_overlay(ForensicCanvasOverlay::NeuralLocal);
        let tab = store.active_tab().expect("active tab");
        let key_before_ensemble = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            tab.forensic_overlay,
            tab.ela_quality,
            tab.ela_scale,
            tab.authenticity_cache
                .as_ref()
                .and_then(|c| c.report.neural_ensemble.as_ref()),
        );
        let evicted_ela =
            sync_forensic_overlay_gpu_slot(&mut slot, Some(key_before_ensemble), || {
                panic!("pre-ensemble NeuralLocal must not clone/render RGBA")
            })
            .expect("switching to pre-ensemble NeuralLocal must evict previous overlay texture");
        assert_eq!(Arc::as_ptr(&evicted_ela) as usize, ela_ptr);
        assert!(slot.is_none());

        // Ensemble completes: cache key MUST change (even though content_revision is unchanged)
        // and GPU slot MUST immediately populate with the rendered NeuralLocal heatmap texture.
        let _ = store.ensure_authenticity_report();
        let auth_rev = store
            .active_tab()
            .and_then(|t| t.authenticity_cache.as_ref())
            .expect("authenticity cache")
            .revision;
        let content_rev_before = store.active_tab().expect("active tab").content_revision;
        let ens1 = sample_neural_ensemble_report(2, 0.92, 0.04, 210);
        store.apply_authenticity_ensemble_result(tab_id, auth_rev, ens1);

        let tab = store.active_tab().expect("active tab");
        assert_eq!(tab.content_revision, content_rev_before);
        let key_after_ens1 = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            tab.forensic_overlay,
            tab.ela_quality,
            tab.ela_scale,
            tab.authenticity_cache
                .as_ref()
                .and_then(|c| c.report.neural_ensemble.as_ref()),
        );
        assert_ne!(key_before_ensemble, key_after_ens1);

        let displaced_1 = sync_forensic_overlay_gpu_slot(&mut slot, Some(key_after_ens1), || {
            store.active_forensic_overlay_rgba()
        });
        assert!(displaced_1.is_none());
        let (cached_key_1, cached_img_1, cached_sz_1) =
            slot.as_ref().expect("NeuralLocal slot populated after ensemble");
        assert_eq!(*cached_key_1, key_after_ens1);
        assert_eq!(*cached_sz_1, (w, h));
        let ptr_1 = Arc::as_ptr(cached_img_1) as usize;

        // Re-running ensemble with updated model set invalidates key and evicts old NeuralLocal GPU handle.
        let ens2 = sample_neural_ensemble_report(3, 0.88, 0.05, 340);
        store.apply_authenticity_ensemble_result(tab_id, auth_rev, ens2);
        let tab = store.active_tab().expect("active tab");
        let ens2_ref = tab
            .authenticity_cache
            .as_ref()
            .and_then(|c| c.report.neural_ensemble.as_ref());
        let key_after_ens2 = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            tab.forensic_overlay,
            tab.ela_quality,
            tab.ela_scale,
            ens2_ref,
        );
        assert_ne!(key_after_ens1, key_after_ens2);

        // Non-NeuralLocal keys stay invariant across ensemble updates so ELA isn't rebuilt unnecessarily.
        let ela_key_after = forensic_overlay_cache_key(
            tab_id,
            tab.content_revision,
            ForensicCanvasOverlay::Ela,
            tab.ela_quality,
            tab.ela_scale,
            ens2_ref,
        );
        assert_eq!(ela_key_before, ela_key_after);

        let displaced_2 = sync_forensic_overlay_gpu_slot(&mut slot, Some(key_after_ens2), || {
            store.active_forensic_overlay_rgba()
        })
        .expect("updated ensemble must evict previous NeuralLocal GPU texture");
        assert_eq!(Arc::as_ptr(&displaced_2) as usize, ptr_1);
        assert_eq!(slot.as_ref().expect("updated slot").0, key_after_ens2);
    }

    #[test]
    fn forensic_hud_helpers_ela_steppers_copy_move_badge_and_chip_labels() {
        assert_eq!(step_ela_quality(90, 5), 95);
        assert_eq!(step_ela_quality(95, 5), 95);
        assert_eq!(step_ela_quality(75, -5), 70);
        assert_eq!(step_ela_quality(70, -5), 70);

        assert!((step_ela_scale(15.0, 5.0) - 20.0).abs() < 0.01);
        assert!((step_ela_scale(30.0, 5.0) - 30.0).abs() < 0.01);
        assert!((step_ela_scale(10.0, -5.0) - 5.0).abs() < 0.01);
        assert!((step_ela_scale(5.0, -5.0) - 5.0).abs() < 0.01);

        let zh_zero = format_copy_move_badge(0, Lang::Zh);
        let zh_three = format_copy_move_badge(3, Lang::Zh);
        let en_zero = format_copy_move_badge(0, Lang::En);
        let en_one = format_copy_move_badge(1, Lang::En);
        let en_four = format_copy_move_badge(4, Lang::En);
        assert_eq!(zh_zero, "未检测到高置信度克隆复制");
        assert_eq!(zh_three, "发现 3 组克隆区域");
        assert!(en_zero.contains("No high-confidence"));
        assert!(en_one.contains("1 cloned region pair"));
        assert!(en_four.contains("4 cloned region pairs"));
        for text in [&zh_zero, &zh_three, &en_zero, &en_one, &en_four] {
            assert!(!text.contains('!'));
            assert!(!text.contains('！'));
        }

        // Verify NeuralLocal chip label and all 7 quick-switcher chips + legacy AiVisual reconciliation
        assert_eq!(ForensicCanvasOverlay::ACTIVE_MODES.len(), 7);
        assert_eq!(
            forensic_overlay_chip_label(ForensicCanvasOverlay::NeuralLocal, Lang::Zh),
            "神经人脸"
        );
        assert_eq!(
            forensic_overlay_chip_label(ForensicCanvasOverlay::NeuralLocal, Lang::En),
            "Neural"
        );
        for &mode in ForensicCanvasOverlay::ACTIVE_MODES {
            for lang in [Lang::Zh, Lang::En] {
                let chip = forensic_overlay_chip_label(mode, lang);
                assert!(!chip.is_empty());
                assert!(!chip.contains('!'));
                assert!(!chip.contains('！'));
            }
            assert_eq!(
                resolve_active_forensic_overlay(mode, CanvasOverlayMode::Normal),
                mode
            );
        }
        assert_eq!(
            resolve_active_forensic_overlay(
                ForensicCanvasOverlay::None,
                CanvasOverlayMode::AiVisual(AiCanvasVisualMode::PatchHeatmap),
            ),
            ForensicCanvasOverlay::PatchHeatmap
        );
        assert_eq!(
            resolve_active_forensic_overlay(
                ForensicCanvasOverlay::None,
                CanvasOverlayMode::AiVisual(AiCanvasVisualMode::FftSpectrum),
            ),
            ForensicCanvasOverlay::FftSpectrum
        );

        // Verify NeuralLocal HUD face badge, contrast summary, and recommendation palettes
        let face_zh_0 = format_neural_local_face_badge(0, Lang::Zh);
        let face_zh_2 = format_neural_local_face_badge(2, Lang::Zh);
        let face_en_0 = format_neural_local_face_badge(0, Lang::En);
        let face_en_1 = format_neural_local_face_badge(1, Lang::En);
        let face_en_3 = format_neural_local_face_badge(3, Lang::En);
        assert_eq!(face_zh_0, "无明显人脸 · 网格局部扫描");
        assert_eq!(face_zh_2, "检出 2 张人脸");
        assert_eq!(face_en_0, "No faces · Grid local scan");
        assert_eq!(face_en_1, "1 face detected");
        assert_eq!(face_en_3, "3 faces detected");

        let contrast_zh_face =
            format_neural_local_contrast_summary(Some(0.92), 0.92, 0.04, 2, Lang::Zh);
        let contrast_zh_grid =
            format_neural_local_contrast_summary(None, 0.87, 0.06, 3, Lang::Zh);
        let contrast_en_face =
            format_neural_local_contrast_summary(Some(0.92), 0.92, 0.04, 1, Lang::En);
        let contrast_en_grid =
            format_neural_local_contrast_summary(None, 0.87, 0.06, 2, Lang::En);
        assert_eq!(
            contrast_zh_face,
            "人脸 92% · 局部峰值 92% · 背景 4% · 参与 2 模型"
        );
        assert_eq!(contrast_zh_grid, "局部峰值 87% · 背景 6% · 参与 3 模型");
        assert_eq!(
            contrast_en_face,
            "Face 92% · Local peak 92% · Bg 4% · 1 model"
        );
        assert_eq!(
            contrast_en_grid,
            "Local peak 87% · Bg 6% · 2 models"
        );

        for text in [
            &face_zh_0,
            &face_zh_2,
            &face_en_0,
            &face_en_1,
            &face_en_3,
            &contrast_zh_face,
            &contrast_zh_grid,
            &contrast_en_face,
            &contrast_en_grid,
        ] {
            assert!(!text.contains('!'));
            assert!(!text.contains('！'));
        }

        let light = ThemeColors::light();
        let dark = ThemeColors::dark();
        for kind in [
            EnsembleRecommendationKind::LocalFaceSwapOrInpaint,
            EnsembleRecommendationKind::FullImageAiGenerated,
            EnsembleRecommendationKind::ModelDisagreementReview,
            EnsembleRecommendationKind::Inconclusive,
            EnsembleRecommendationKind::SuspiciousSynthetic,
            EnsembleRecommendationKind::ConsistentAuthentic,
        ] {
            let _ = neural_ensemble_recommendation_palette(kind, &light);
            let _ = neural_ensemble_recommendation_palette(kind, &dark);
            assert!(!kind.label_zh().contains('!'));
            assert!(!kind.label_zh().contains('！'));
        }
    }
}
