use std::path::PathBuf;
use std::sync::Arc;

use gpui::prelude::*;
use gpui::{
    div, px, relative, ClipboardItem, Context, Div, Entity, ExternalPaths, FontWeight, Hsla,
    MouseButton, Render, RenderImage, ScrollHandle, SharedString, Window,
};
use lovely_png_core::similarity::{
    compute_image_similarity, encode_rgba_to_png_bytes, format_similarity_report_text,
    render_similarity_diff_image, SimilarityAlignMode, SimilarityDiffVisualMode, SimilarityReport,
    SimilarityVerdict,
};
use lovely_png_core::{decode_document, PreviewOptions, RgbaImageBuffer};

use crate::components::thumbnail::{
    make_preview_thumbnail, render_checker_thumbnail, rgba_to_render_image,
};
use crate::components::{
    compact_button, compact_button_with_icon, icon, icon_only_button, pill_badge,
    rounded_button_with_icon, segmented_pill_container, segmented_pill_item, ButtonVariant,
    IconName, ToastLevel,
};
use crate::i18n::{format_bytes, tr, Lang};
use crate::state::{AppStore, CanvasOverlayMode, CompareMode, CompareSimilaritySummary};
use crate::theme::{
    hexa_hsla, mono_font, ui_font_medium, ui_font_semibold, ThemeColors, RADIUS_CARD, RADIUS_PILL,
    RADIUS_SUBCARD,
};

const PREVIEW_THUMB_MAX_DIM: u32 = 512;
const PREVIEW_TILE_W: f32 = 254.0;
const PREVIEW_TILE_H: f32 = 116.0;

// ---------------------------------------------------------------------------
// Pure Formatting & Filename Helpers
// ---------------------------------------------------------------------------

/// Formats PSNR in decibels, displaying `∞ dB (无损)` / `∞ dB (Lossless)` when images are lossless-identical.
pub(crate) fn format_psnr_display(psnr_db: Option<f32>, lang: Lang) -> String {
    match psnr_db.filter(|db| db.is_finite()) {
        None => match lang {
            Lang::Zh => "∞ dB (无损)".to_string(),
            Lang::En => "∞ dB (Lossless)".to_string(),
        },
        Some(db) => format!("{db:.2} dB"),
    }
}

/// Normalizes PSNR to `[0.0, 1.0]` for the metric progress bar (`10 dB -> 0%`, `50+ dB / ∞ -> 100%`).
pub(crate) fn psnr_progress_ratio(psnr_db: Option<f32>) -> f32 {
    match psnr_db.filter(|db| db.is_finite()) {
        None => 1.0,
        Some(db) => ((db - 10.0) / 40.0).clamp(0.0, 1.0),
    }
}

/// Safely truncates a UTF-8 label to at most `max_chars` characters, appending `...` when clipped.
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

/// Formats an unsigned integer with comma thousands separators for crisp tabular readability.
pub(crate) fn format_pixel_count(n: usize) -> String {
    let digits = n.to_string();
    let len = digits.len();
    if len <= 3 {
        return digits;
    }
    let mut out = String::with_capacity(len + len / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

fn sanitize_filename_stem(raw: &str, fallback: &str) -> String {
    let mut stem = raw.trim();
    for ext in [
        ".png", ".PNG", ".apng", ".APNG", ".jpg", ".JPG", ".jpeg", ".JPEG", ".webp", ".WEBP",
        ".bmp", ".BMP", ".gif", ".GIF",
    ] {
        if let Some(stripped) = stem.strip_suffix(ext) {
            stem = stripped;
            break;
        }
    }

    let mut clean = String::with_capacity(stem.len().min(40));
    let mut last_was_sep = false;
    for ch in stem.chars() {
        if clean.chars().count() >= 36 {
            break;
        }
        let forbidden = matches!(
            ch,
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' | '\0'..='\x1F'
        );
        if forbidden || ch.is_whitespace() {
            if !last_was_sep && !clean.is_empty() {
                clean.push('_');
                last_was_sep = true;
            }
        } else {
            clean.push(ch);
            last_was_sep = false;
        }
    }
    let trimmed = clean.trim_matches(|c| c == '_' || c == '.');
    if trimmed.is_empty() {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Builds a filesystem-safe suggested PNG filename for exporting the visual similarity diff heatmap.
pub(crate) fn build_diff_export_filename(
    name_a: &str,
    name_b: &str,
    diff_mode: SimilarityDiffVisualMode,
) -> String {
    let stem_a = sanitize_filename_stem(name_a, "image_a");
    let stem_b = sanitize_filename_stem(name_b, "image_b");
    let suffix = match diff_mode {
        SimilarityDiffVisualMode::PixelDiffAmplified => "pixel_diff",
        SimilarityDiffVisualMode::SsimStructureMap => "ssim_diff",
    };
    format!("{stem_a}_vs_{stem_b}_{suffix}.png")
}

fn verdict_palette(verdict: SimilarityVerdict, theme: &ThemeColors) -> (Hsla, Hsla) {
    match verdict {
        SimilarityVerdict::Identical | SimilarityVerdict::NearlyIdentical => {
            (theme.success_soft, theme.success)
        }
        SimilarityVerdict::HighSimilarity => (theme.accent_soft, theme.accent),
        SimilarityVerdict::ModerateSimilarity => (theme.warning_soft, theme.warning),
        SimilarityVerdict::Different => (theme.danger_soft, theme.danger),
    }
}

fn score_bar_color(pct: f32, theme: &ThemeColors) -> Hsla {
    if pct >= 90.0 {
        theme.success
    } else if pct >= 75.0 {
        theme.accent
    } else if pct >= 50.0 {
        theme.warning
    } else {
        theme.danger
    }
}

// ---------------------------------------------------------------------------
// Internal State & Cache Structures
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SimilaritySourceB {
    OriginalBefore,
    CurrentExternal,
    OtherTab(u64),
    LocalFile(u64),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum SourceBSignature {
    OriginalBefore,
    CurrentExternal { img_ptr: usize, name: String },
    OtherTab { tab_id: u64, rev: u64 },
    LocalFile(u64),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct SimilarityReportKey {
    tab_id: u64,
    tab_rev: u64,
    source_b_sig: SourceBSignature,
    align_mode: SimilarityAlignMode,
}

#[derive(Clone)]
struct LoadedLocalImage {
    id: u64,
    name: String,
    buf: RgbaImageBuffer,
}

struct SimilarityCache {
    report_key: SimilarityReportKey,
    diff_mode: SimilarityDiffVisualMode,
    name_a: String,
    name_b: String,
    buf_a: RgbaImageBuffer,
    buf_b: RgbaImageBuffer,
    report: SimilarityReport,
    diff_buf: RgbaImageBuffer,
    preview_a: Arc<RenderImage>,
    preview_b: Arc<RenderImage>,
    preview_diff: Arc<RenderImage>,
}

/// Roomy native V2 Image Similarity Comparison Workbench Modal (`图像相似度对比工作台`).
///
/// Compares the active document (Image A) against its unmodified original, another open tab,
/// the currently mounted external comparison image, or any local PNG/JPG/WebP/BMP/GIF loaded
/// via file picker or direct drag-and-drop.
pub struct SimilarityModalView {
    store: Entity<AppStore>,
    source_b: SimilaritySourceB,
    diff_mode: SimilarityDiffVisualMode,
    local_image: Option<LoadedLocalImage>,
    next_local_id: u64,
    cache: Option<SimilarityCache>,
    stale_images: Vec<Arc<RenderImage>>,
    was_open: bool,
    last_active_tab_id: Option<u64>,
    body_scroll_handle: ScrollHandle,
}

impl SimilarityModalView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();

        Self {
            store,
            source_b: SimilaritySourceB::OriginalBefore,
            diff_mode: SimilarityDiffVisualMode::PixelDiffAmplified,
            local_image: None,
            next_local_id: 1,
            cache: None,
            stale_images: Vec::new(),
            was_open: false,
            last_active_tab_id: None,
            body_scroll_handle: ScrollHandle::new(),
        }
    }

    fn drain_stale_images(&mut self, window: &mut Window) {
        for img in self.stale_images.drain(..) {
            let _ = window.drop_image(img);
        }
    }

    fn clear_cache_to_stale(&mut self) {
        if let Some(old) = self.cache.take() {
            self.stale_images.push(old.preview_a);
            self.stale_images.push(old.preview_b);
            self.stale_images.push(old.preview_diff);
        }
    }

    fn close_modal(&self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            store.close_similarity_modal();
            cx.notify();
        });
    }

    fn set_source_b(&mut self, source: SimilaritySourceB, cx: &mut Context<Self>) {
        if self.source_b != source {
            self.source_b = source;
            cx.notify();
        }
    }

    fn set_align_mode(&mut self, mode: SimilarityAlignMode, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                if tab.similarity_align_mode != mode {
                    tab.similarity_align_mode = mode;
                    cx.notify();
                }
            }
        });
    }

    fn set_diff_mode(&mut self, mode: SimilarityDiffVisualMode, cx: &mut Context<Self>) {
        if self.diff_mode != mode {
            self.diff_mode = mode;
            cx.notify();
        }
    }

    fn load_local_image_path(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let store = self.store.clone();
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("image")
            .to_string();

        cx.spawn(async move |this, cx| {
            let path_for_io = path.clone();
            let decoded: Result<RgbaImageBuffer, String> = cx
                .background_executor()
                .spawn(async move {
                    let bytes = std::fs::read(&path_for_io)
                        .map_err(|e| format!("Failed to read file: {e}"))?;
                    AppStore::decode_comparison_image_bytes(&bytes)
                })
                .await;

            match decoded {
                Ok(buf) => {
                    let dims = (buf.width, buf.height);
                    let name_for_toast = file_name.clone();
                    let _ = this.update(cx, |this, cx| {
                        let id = this.next_local_id;
                        this.next_local_id = this.next_local_id.saturating_add(1);
                        this.local_image = Some(LoadedLocalImage {
                            id,
                            name: file_name,
                            buf,
                        });
                        this.source_b = SimilaritySourceB::LocalFile(id);
                        cx.notify();
                    });
                    let _ = store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        let msg = match lang {
                            Lang::Zh => {
                                format!("已加载对比图 B：{name_for_toast}（{}×{}）", dims.0, dims.1)
                            }
                            Lang::En => {
                                format!("Loaded Target B: {name_for_toast} ({}x{})", dims.0, dims.1)
                            }
                        };
                        s.prefs.show_toast(ToastLevel::Success, msg);
                        cx.notify();
                    });
                }
                Err(err) => {
                    let _ = store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        let msg = match lang {
                            Lang::Zh => format!("无法加载对比图 `{file_name}`：{err}"),
                            Lang::En => format!("Could not load `{file_name}`: {err}"),
                        };
                        s.prefs.show_toast(ToastLevel::Error, msg);
                        cx.notify();
                    });
                }
            }
        })
        .detach();
    }

    fn pick_local_image_action(&mut self, cx: &mut Context<Self>) {
        let lang = self.store.read(cx).prefs.lang;
        let dialog_title =
            tr(lang, "选择本地对比图片 B", "Choose Local Target Image B").to_string();

        cx.spawn(async move |this, cx| {
            // Run `rfd::FileDialog` on a fresh OS thread (uninitialized COM) instead of directly
            // on GPUI's WinRT ThreadPool (COM MTA) so Windows `COINIT_APARTMENTTHREADED` succeeds.
            let picked = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        rfd::FileDialog::new()
                            .set_title(&dialog_title)
                            .add_filter(
                                "Images (PNG, JPG, WebP, BMP, GIF)",
                                &["png", "jpg", "jpeg", "webp", "bmp", "gif"],
                            )
                            .pick_file()
                    })
                    .join()
                    .ok()
                    .flatten()
                })
                .await;

            if let Some(path) = picked {
                let _ = this.update(cx, |this, cx| {
                    this.load_local_image_path(path, cx);
                });
            }
        })
        .detach();
    }

    fn handle_external_paths_drop(&mut self, paths: Vec<PathBuf>, cx: &mut Context<Self>) {
        if let Some(first_file) = paths.into_iter().find(|p| p.is_file()) {
            self.load_local_image_path(first_file, cx);
        }
    }

    fn apply_to_canvas_action(&mut self, mode: CompareMode, cx: &mut Context<Self>) {
        let Some(cache) = self.cache.as_ref() else {
            return;
        };
        let name_b = cache.name_b.clone();
        let buf_b = cache.buf_b.clone();
        let summary = CompareSimilaritySummary::from_report(name_b.clone(), &cache.report);
        let is_original = self.source_b == SimilaritySourceB::OriginalBefore;

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            if is_original {
                if let Some(tab) = store.active_tab_mut() {
                    tab.clear_stego_spotlight();
                    tab.set_compare_external(None);
                    tab.compare_similarity_summary = Some(summary);
                    tab.compare_mode = mode;
                    tab.hold_original = false;
                    if mode == CompareMode::DiffHeatmap
                        && tab.overlay_mode != CanvasOverlayMode::Normal
                    {
                        tab.overlay_mode = CanvasOverlayMode::Normal;
                    }
                    tab.mark_dirty_render();
                }
                store.close_similarity_modal();
            } else {
                store.apply_compare_external_to_canvas(name_b.clone(), buf_b, summary, mode);
            }

            let mode_zh = match mode {
                CompareMode::Split => "卷帘对比",
                CompareMode::DiffHeatmap => "差异热力图",
                _ => "对比视图",
            };
            let mode_en = match mode {
                CompareMode::Split => "Split Compare",
                CompareMode::DiffHeatmap => "Diff Heatmap",
                _ => "Compare View",
            };
            let toast_msg = match lang {
                Lang::Zh => format!("已切换主画布为{mode_zh}（目标 B：{name_b}）"),
                Lang::En => format!("Applied {mode_en} on canvas (Target B: {name_b})"),
            };
            store.prefs.show_toast(ToastLevel::Success, toast_msg);
            cx.notify();
        });
    }

    fn copy_report_action(&self, cx: &mut Context<Self>) {
        let Some(cache) = self.cache.as_ref() else {
            return;
        };
        let lang = self.store.read(cx).prefs.lang;
        let report_text = format_similarity_report_text(
            &cache.report,
            &cache.name_a,
            &cache.name_b,
            lang == Lang::Zh,
        );
        cx.write_to_clipboard(ClipboardItem::new_string(report_text));
        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            store.prefs.show_toast(
                ToastLevel::Success,
                tr(
                    lang,
                    "已复制完整图像相似度对比报告到剪贴板",
                    "Copied full image similarity report to clipboard",
                ),
            );
            cx.notify();
        });
    }

    fn export_diff_png_action(&self, cx: &mut Context<Self>) {
        let Some(cache) = self.cache.as_ref() else {
            return;
        };
        let diff_buf = cache.diff_buf.clone();
        let suggested = build_diff_export_filename(&cache.name_a, &cache.name_b, cache.diff_mode);
        let lang = self.store.read(cx).prefs.lang;
        let dialog_title = tr(lang, "导出差异热力图 PNG", "Export Diff Heatmap PNG").to_string();
        let store = self.store.clone();

        cx.spawn(async move |_this, cx| {
            // Run `rfd::FileDialog` on a fresh OS thread (uninitialized COM) so Windows STA
            // initialization succeeds reliably outside GPUI's MTA background thread pool.
            let save_path = cx
                .background_executor()
                .spawn(async move {
                    std::thread::spawn(move || {
                        rfd::FileDialog::new()
                            .set_title(&dialog_title)
                            .add_filter("PNG Image", &["png"])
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

            let write_res: Result<usize, String> = cx
                .background_executor()
                .spawn(async move {
                    let png_bytes =
                        encode_rgba_to_png_bytes(&diff_buf).map_err(|e| e.to_string())?;
                    let len = png_bytes.len();
                    std::fs::write(&path, &png_bytes).map_err(|e| e.to_string())?;
                    Ok(len)
                })
                .await;

            let _ = store.update(cx, |s, cx| {
                let lang = s.prefs.lang;
                match write_res {
                    Ok(byte_len) => {
                        let msg = match lang {
                            Lang::Zh => {
                                format!("已导出差异热力图 PNG（{}）", format_bytes(byte_len))
                            }
                            Lang::En => {
                                format!("Exported diff heatmap PNG ({})", format_bytes(byte_len))
                            }
                        };
                        s.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(err) => {
                        let msg = match lang {
                            Lang::Zh => format!("导出差异热力图失败：{err}"),
                            Lang::En => format!("Failed to export diff heatmap: {err}"),
                        };
                        s.prefs.show_toast(ToastLevel::Error, msg);
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Synchronizes source selection, similarity report, and GPU preview textures with the active tab.
    fn sync_cache(&mut self, lang: Lang, cx: &mut Context<Self>) {
        let active_meta = {
            let store = self.store.read(cx);
            store.active_tab().map(|tab| {
                (
                    tab.id,
                    tab.render_revision,
                    tab.similarity_align_mode,
                    tab.compare_external.is_some(),
                )
            })
        };

        let Some((tab_id, tab_rev, align_mode, has_external)) = active_meta else {
            self.clear_cache_to_stale();
            self.last_active_tab_id = None;
            return;
        };

        // When opening the modal fresh or switching active tabs, pre-select CurrentExternal if mounted.
        if !self.was_open || self.last_active_tab_id != Some(tab_id) {
            self.source_b = if has_external {
                SimilaritySourceB::CurrentExternal
            } else {
                SimilaritySourceB::OriginalBefore
            };
            self.last_active_tab_id = Some(tab_id);
        }

        // Validate that the currently selected source B still exists.
        match self.source_b {
            SimilaritySourceB::CurrentExternal if !has_external => {
                self.source_b = SimilaritySourceB::OriginalBefore;
            }
            SimilaritySourceB::OtherTab(other_id) => {
                let exists = self
                    .store
                    .read(cx)
                    .tabs
                    .iter()
                    .any(|t| t.id == other_id && t.id != tab_id);
                if !exists {
                    self.source_b = if has_external {
                        SimilaritySourceB::CurrentExternal
                    } else {
                        SimilaritySourceB::OriginalBefore
                    };
                }
            }
            SimilaritySourceB::LocalFile(local_id) => {
                if self.local_image.as_ref().is_none_or(|l| l.id != local_id) {
                    self.source_b = if has_external {
                        SimilaritySourceB::CurrentExternal
                    } else {
                        SimilaritySourceB::OriginalBefore
                    };
                }
            }
            _ => {}
        }

        // Build lightweight signature for source B to check cache hit before decoding/cloning.
        let source_b_sig = {
            let store = self.store.read(cx);
            match self.source_b {
                SimilaritySourceB::OriginalBefore => SourceBSignature::OriginalBefore,
                SimilaritySourceB::CurrentExternal => store
                    .active_tab()
                    .and_then(|t| t.compare_external.as_ref())
                    .map(|(name, _, img)| SourceBSignature::CurrentExternal {
                        img_ptr: Arc::as_ptr(img) as usize,
                        name: name.clone(),
                    })
                    .unwrap_or(SourceBSignature::OriginalBefore),
                SimilaritySourceB::OtherTab(other_id) => store
                    .tabs
                    .iter()
                    .find(|t| t.id == other_id)
                    .map(|t| SourceBSignature::OtherTab {
                        tab_id: t.id,
                        rev: t.render_revision,
                    })
                    .unwrap_or(SourceBSignature::OriginalBefore),
                SimilaritySourceB::LocalFile(local_id) => SourceBSignature::LocalFile(local_id),
            }
        };

        let target_report_key = SimilarityReportKey {
            tab_id,
            tab_rev,
            source_b_sig,
            align_mode,
        };

        // Fast path 1: Full cache hit (report + diff mode identical).
        if let Some(cache) = self.cache.as_mut() {
            if cache.report_key == target_report_key {
                // Keep localized "Original (Before)" label synced when language toggles.
                if self.source_b == SimilaritySourceB::OriginalBefore {
                    cache.name_b = tr(lang, "修改前原图", "Original (Before)").to_string();
                }
                if cache.diff_mode == self.diff_mode {
                    return;
                }
                // Fast path 2: Only diff visual mode changed -> re-render diff image only!
                let new_diff_buf = render_similarity_diff_image(
                    &cache.buf_a,
                    &cache.buf_b,
                    &cache.report,
                    self.diff_mode,
                );
                let thumb_diff = make_preview_thumbnail(&new_diff_buf, PREVIEW_THUMB_MAX_DIM);
                let new_preview_diff = rgba_to_render_image(&thumb_diff);
                let old_preview_diff = std::mem::replace(&mut cache.preview_diff, new_preview_diff);
                self.stale_images.push(old_preview_diff);
                cache.diff_buf = new_diff_buf;
                cache.diff_mode = self.diff_mode;
                return;
            }
        }

        // Full recompute path: extract Image A and Image B RGBA buffers.
        let extracted = {
            let store = self.store.read(cx);
            let Some(tab) = store.active_tab() else {
                self.clear_cache_to_stale();
                return;
            };
            let name_a = tab.title.clone();
            let buf_a = tab
                .mod_decode
                .as_ref()
                .map(|d| d.image.clone())
                .or_else(|| {
                    decode_document(&tab.doc, &tab.preview_options)
                        .ok()
                        .map(|d| d.image)
                });

            let b_pair: Option<(String, RgbaImageBuffer)> = match self.source_b {
                SimilaritySourceB::OriginalBefore => {
                    let b_buf = tab
                        .orig_decode
                        .as_ref()
                        .map(|d| d.image.clone())
                        .or_else(|| {
                            decode_document(&tab.original_doc, &PreviewOptions::default())
                                .ok()
                                .map(|d| d.image)
                        });
                    b_buf.map(|b| (tr(lang, "修改前原图", "Original (Before)").to_string(), b))
                }
                SimilaritySourceB::CurrentExternal => tab
                    .compare_external
                    .as_ref()
                    .map(|(name, buf, _)| (name.clone(), buf.clone())),
                SimilaritySourceB::OtherTab(other_id) => {
                    store.tabs.iter().find(|t| t.id == other_id).and_then(|ot| {
                        let b_buf = ot.mod_decode.as_ref().map(|d| d.image.clone()).or_else(|| {
                            decode_document(&ot.doc, &ot.preview_options)
                                .ok()
                                .map(|d| d.image)
                        });
                        b_buf.map(|b| (ot.title.clone(), b))
                    })
                }
                SimilaritySourceB::LocalFile(local_id) => self
                    .local_image
                    .as_ref()
                    .filter(|l| l.id == local_id)
                    .map(|l| (l.name.clone(), l.buf.clone())),
            };

            buf_a.zip(b_pair).map(|(a, (nb, b))| (name_a, a, nb, b))
        };

        let Some((name_a, buf_a, name_b, buf_b)) = extracted else {
            self.clear_cache_to_stale();
            return;
        };

        let report = compute_image_similarity(&buf_a, &buf_b, align_mode);
        let diff_buf = render_similarity_diff_image(&buf_a, &buf_b, &report, self.diff_mode);

        let preview_a =
            rgba_to_render_image(&make_preview_thumbnail(&buf_a, PREVIEW_THUMB_MAX_DIM));
        let preview_b =
            rgba_to_render_image(&make_preview_thumbnail(&buf_b, PREVIEW_THUMB_MAX_DIM));
        let preview_diff =
            rgba_to_render_image(&make_preview_thumbnail(&diff_buf, PREVIEW_THUMB_MAX_DIM));

        self.clear_cache_to_stale();
        self.cache = Some(SimilarityCache {
            report_key: target_report_key,
            diff_mode: self.diff_mode,
            name_a,
            name_b,
            buf_a,
            buf_b,
            report,
            diff_buf,
            preview_a,
            preview_b,
            preview_diff,
        });
    }

    // -----------------------------------------------------------------------
    // Section Renderers
    // -----------------------------------------------------------------------

    fn render_source_picker_strip(
        &self,
        external_name: Option<&str>,
        other_tabs: &[(u64, String)],
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut pills = div()
            .flex()
            .items_center()
            .gap(px(6.0))
            .flex_wrap()
            .flex_1()
            .min_w_0()
            .child(
                div()
                    .font(ui_font_medium())
                    .text_xs()
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(tr(lang, "对比目标 B", "Target B")),
            );

        // 1. Original (Before) quick pill
        let orig_selected = self.source_b == SimilaritySourceB::OriginalBefore;
        pills = pills.child(
            compact_button(
                "sim-src-original",
                tr(lang, "修改前原图", "Original (Before)"),
                if orig_selected {
                    ButtonVariant::SoftAccent
                } else {
                    ButtonVariant::Secondary
                },
                orig_selected,
                theme,
            )
            .h(px(26.0))
            .px(px(9.0))
            .on_click(cx.listener(|this, _, _, cx| {
                this.set_source_b(SimilaritySourceB::OriginalBefore, cx);
            })),
        );

        // 2. Current external comparison image pill (if mounted on active tab)
        if let Some(ext_name) = external_name {
            let ext_selected = self.source_b == SimilaritySourceB::CurrentExternal;
            let short_ext = truncate_display_label(ext_name, 16);
            let ext_label = match lang {
                Lang::Zh => format!("当前外部图 · {short_ext}"),
                Lang::En => format!("External · {short_ext}"),
            };
            pills = pills.child(
                compact_button_with_icon(
                    "sim-src-external",
                    IconName::Image,
                    ext_label,
                    if ext_selected {
                        ButtonVariant::SoftAccent
                    } else {
                        ButtonVariant::Secondary
                    },
                    ext_selected,
                    theme,
                )
                .h(px(26.0))
                .px(px(9.0))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_source_b(SimilaritySourceB::CurrentExternal, cx);
                })),
            );
        }

        // 3. Every other open tab pill
        for (other_id, other_title) in other_tabs {
            let id_val = *other_id;
            let selected = self.source_b == SimilaritySourceB::OtherTab(id_val);
            let short_title = truncate_display_label(other_title, 18);
            pills = pills.child(
                compact_button(
                    ("sim-src-tab", id_val as usize),
                    short_title,
                    if selected {
                        ButtonVariant::SoftAccent
                    } else {
                        ButtonVariant::Secondary
                    },
                    selected,
                    theme,
                )
                .h(px(26.0))
                .px(px(9.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_source_b(SimilaritySourceB::OtherTab(id_val), cx);
                })),
            );
        }

        // 4. Local loaded file pill (if user picked or dropped a file in this session)
        if let Some(local) = self.local_image.as_ref() {
            let local_id = local.id;
            let selected = self.source_b == SimilaritySourceB::LocalFile(local_id);
            let short_local = truncate_display_label(&local.name, 18);
            pills = pills.child(
                compact_button_with_icon(
                    ("sim-src-local", local_id as usize),
                    IconName::Image,
                    short_local,
                    if selected {
                        ButtonVariant::SoftAccent
                    } else {
                        ButtonVariant::Secondary
                    },
                    selected,
                    theme,
                )
                .h(px(26.0))
                .px(px(9.0))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.set_source_b(SimilaritySourceB::LocalFile(local_id), cx);
                })),
            );
        }

        let pick_btn = compact_button_with_icon(
            "sim-pick-local-b",
            IconName::FolderOpen,
            tr(lang, "选择本地图片", "Choose Local Image"),
            ButtonVariant::SoftAccent,
            false,
            theme,
        )
        .h(px(28.0))
        .px(px(10.0))
        .on_click(cx.listener(|this, _, _, cx| {
            this.pick_local_image_action(cx);
        }));

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .w_full()
            .px(px(12.0))
            .py(px(6.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border)
            .child(pills)
            .child(pick_btn)
    }

    fn render_alignment_bar(
        &self,
        report: &SimilarityReport,
        align_mode: SimilarityAlignMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (wa, ha) = report.dims_a;
        let (wb, hb) = report.dims_b;
        let (aw, ah) = report.aligned_dims;

        let dims_text = match lang {
            Lang::Zh => format!("图 A: {wa}×{ha}  vs  图 B: {wb}×{hb}"),
            Lang::En => format!("Image A: {wa}×{ha}  vs  Image B: {wb}×{hb}"),
        };

        let dim_badge = if report.dims_matched {
            pill_badge(
                tr(lang, "尺寸一致", "Dimensions Match"),
                theme.success_soft,
                theme.success,
            )
        } else {
            let label = match lang {
                Lang::Zh => format!("尺寸不同 · 已对齐至 {aw}×{ah}"),
                Lang::En => format!("Different Size · Aligned to {aw}×{ah}"),
            };
            pill_badge(label, theme.warning_soft, theme.warning)
        };

        let align_modes = [
            SimilarityAlignMode::ResizeToA,
            SimilarityAlignMode::ResizeToB,
            SimilarityAlignMode::CenterCrop,
        ];
        let mut switcher = segmented_pill_container(theme);
        for (idx, mode) in align_modes.into_iter().enumerate() {
            let label = match lang {
                Lang::Zh => mode.label_zh(),
                Lang::En => mode.label_en(),
            };
            switcher = switcher.child(
                segmented_pill_item(("sim-align", idx), label, align_mode == mode, theme)
                    .h(px(24.0))
                    .px(px(10.0))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.set_align_mode(mode, cx);
                    })),
            );
        }

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .flex_wrap()
            .w_full()
            .px(px(2.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .flex_wrap()
                    .child(
                        div()
                            .font(mono_font())
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(dims_text),
                    )
                    .child(dim_badge),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child(tr(lang, "对齐策略", "Alignment")),
                    )
                    .child(switcher),
            )
    }

    fn render_preview_row(
        &self,
        cache: &SimilarityCache,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (wa, ha) = cache.report.dims_a;
        let (wb, hb) = cache.report.dims_b;
        let (aw, ah) = cache.report.aligned_dims;

        let source_b_desc = match self.source_b {
            SimilaritySourceB::OriginalBefore => tr(
                lang,
                "来源：当前文件修改前原图",
                "Source: Original before edits",
            ),
            SimilaritySourceB::CurrentExternal => tr(
                lang,
                "来源：主画布当前外部对比图",
                "Source: Active external canvas image",
            ),
            SimilaritySourceB::OtherTab(_) => tr(
                lang,
                "来源：已打开的其他标签页",
                "Source: Open workspace tab",
            ),
            SimilaritySourceB::LocalFile(_) => {
                tr(lang, "来源：本地导入外部图片", "Source: Loaded local image")
            }
        };

        let make_side_card = |tag_text: &'static str,
                              tag_bg: Hsla,
                              tag_fg: Hsla,
                              name: &str,
                              dims_str: String,
                              sub_note: &'static str,
                              thumb_id: &'static str,
                              preview: Arc<RenderImage>| {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .p(px(7.0))
                .rounded(px(RADIUS_SUBCARD))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border)
                .child(
                    div()
                        .h(px(18.0))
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
                                .child(
                                    pill_badge(tag_text, tag_bg, tag_fg)
                                        .text_size(px(10.5))
                                        .px(px(6.5))
                                        .py(px(1.5)),
                                )
                                .child(
                                    div()
                                        .font(ui_font_medium())
                                        .text_xs()
                                        .text_color(theme.text_primary)
                                        .whitespace_nowrap()
                                        .child(truncate_display_label(name, 12)),
                                ),
                        )
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(10.5))
                                .text_color(theme.text_muted)
                                .whitespace_nowrap()
                                .flex_shrink_0()
                                .child(dims_str),
                        ),
                )
                .child(
                    div().h(px(22.0)).flex().items_center().w_full().child(
                        div()
                            .text_size(px(11.0))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child(sub_note),
                    ),
                )
                .child(
                    div()
                        .w_full()
                        .flex()
                        .justify_center()
                        .child(render_checker_thumbnail(
                            thumb_id,
                            Some(preview),
                            PREVIEW_TILE_W,
                            PREVIEW_TILE_H,
                            theme,
                        )),
                )
        };

        let card_a = make_side_card(
            tr(lang, "图 A", "Img A"),
            theme.accent_soft,
            theme.accent,
            &cache.name_a,
            format!("{wa}×{ha}"),
            tr(
                lang,
                "来源：当前活动标签页画布",
                "Source: Active tab canvas",
            ),
            "sim-preview-a",
            cache.preview_a.clone(),
        );

        let card_b = make_side_card(
            tr(lang, "图 B", "Img B"),
            theme.indigo_soft,
            theme.indigo,
            &cache.name_b,
            format!("{wb}×{hb}"),
            source_b_desc,
            "sim-preview-b",
            cache.preview_b.clone(),
        );

        // Card 3: Diff Heatmap with compact 2-way toggle directly above the preview
        let diff_toggle = segmented_pill_container(theme)
            .p(px(2.0))
            .gap(px(2.0))
            .child(
                segmented_pill_item(
                    "sim-diff-mode-pixel",
                    tr(lang, "像素差异放大", "Pixel Diff"),
                    self.diff_mode == SimilarityDiffVisualMode::PixelDiffAmplified,
                    theme,
                )
                .h(px(18.0))
                .px(px(8.0))
                .text_size(px(10.5))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_diff_mode(SimilarityDiffVisualMode::PixelDiffAmplified, cx);
                })),
            )
            .child(
                segmented_pill_item(
                    "sim-diff-mode-ssim",
                    tr(lang, "局部 SSIM 差异", "Local SSIM"),
                    self.diff_mode == SimilarityDiffVisualMode::SsimStructureMap,
                    theme,
                )
                .h(px(18.0))
                .px(px(8.0))
                .text_size(px(10.5))
                .on_click(cx.listener(|this, _, _, cx| {
                    this.set_diff_mode(SimilarityDiffVisualMode::SsimStructureMap, cx);
                })),
            );

        let card_diff = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .p(px(7.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border)
            .child(
                div()
                    .h(px(18.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div().flex().items_center().gap(px(6.0)).child(
                            pill_badge(
                                tr(lang, "差异热力图", "Diff Heatmap"),
                                theme.warning_soft,
                                theme.warning,
                            )
                            .text_size(px(10.5))
                            .px(px(6.5))
                            .py(px(1.5)),
                        ),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(format!("{aw}×{ah}")),
                    ),
            )
            .child(
                div()
                    .h(px(22.0))
                    .flex()
                    .items_center()
                    .justify_between()
                    .w_full()
                    .child(diff_toggle),
            )
            .child(
                div()
                    .w_full()
                    .flex()
                    .justify_center()
                    .child(render_checker_thumbnail(
                        "sim-preview-diff",
                        Some(cache.preview_diff.clone()),
                        PREVIEW_TILE_W,
                        PREVIEW_TILE_H,
                        theme,
                    )),
            );

        div()
            .flex()
            .gap(px(10.0))
            .w_full()
            .child(card_a)
            .child(card_b)
            .child(card_diff)
    }

    fn render_hero_verdict_strip(
        report: &SimilarityReport,
        lang: Lang,
        theme: &ThemeColors,
    ) -> Div {
        let (verdict_bg, verdict_fg) = verdict_palette(report.verdict, theme);
        let verdict_label = match lang {
            Lang::Zh => report.verdict.label_zh(),
            Lang::En => report.verdict.label_en(),
        };
        let summary_text = match lang {
            Lang::Zh => report.summary_zh.replace("感知哈希 ", "pHash "),
            Lang::En => report.summary_en.clone(),
        };
        let score_frac = (report.overall_score / 100.0).clamp(0.0, 1.0);
        let border_col = verdict_fg.opacity(if theme.is_dark { 0.34 } else { 0.24 });

        div()
            .flex()
            .flex_col()
            .gap(px(5.0))
            .w_full()
            .px(px(12.0))
            .py(px(8.0))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(border_col)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .w_full()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .flex_wrap()
                            .child(
                                pill_badge(verdict_label, verdict_bg, verdict_fg)
                                    .font(ui_font_semibold())
                                    .px(px(9.0))
                                    .py(px(2.0)),
                            )
                            .when(report.pixel_exact_identical, |el| {
                                el.child(
                                    div()
                                        .flex()
                                        .items_center()
                                        .gap(px(4.0))
                                        .text_xs()
                                        .text_color(theme.success)
                                        .whitespace_nowrap()
                                        .child(icon(IconName::CheckCircle, 13.0, theme.success))
                                        .child(tr(
                                            lang,
                                            "RGBA 逐像素零误差",
                                            "Zero RGBA pixel delta",
                                        )),
                                )
                            }),
                    )
                    .child(
                        div()
                            .flex()
                            .items_baseline()
                            .gap(px(6.0))
                            .flex_shrink_0()
                            .child(
                                div()
                                    .text_xs()
                                    .font(ui_font_medium())
                                    .text_color(theme.text_muted)
                                    .whitespace_nowrap()
                                    .child(tr(lang, "综合相似度", "Overall Score")),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .font_weight(FontWeight::BOLD)
                                    .text_size(px(19.0))
                                    .line_height(px(22.0))
                                    .text_color(verdict_fg)
                                    .whitespace_nowrap()
                                    .child(format!("{:.1}%", report.overall_score)),
                            ),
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
                            .w(relative(score_frac))
                            .rounded(px(RADIUS_PILL))
                            .bg(verdict_fg),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .text_size(px(11.5))
                    .line_height(px(16.0))
                    .text_color(theme.text_secondary)
                    .child(summary_text),
            )
    }

    fn render_metric_card(
        title: SharedString,
        primary_value: String,
        progress_ratio: f32,
        bar_color: Hsla,
        tech_line: String,
        plain_desc: SharedString,
        theme: &ThemeColors,
    ) -> Div {
        let frac = progress_ratio.clamp(0.0, 1.0);
        div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(4.0))
            .px(px(11.0))
            .py(px(7.5))
            .rounded(px(RADIUS_SUBCARD))
            .bg(theme.subcard_bg)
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
                            .text_xs()
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(title),
                    )
                    .child(
                        div()
                            .font(mono_font())
                            .font_weight(FontWeight::BOLD)
                            .text_size(px(13.0))
                            .line_height(px(16.0))
                            .text_color(bar_color)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(primary_value),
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
                            .bg(bar_color),
                    ),
            )
            .child(
                div()
                    .w_full()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .line_height(px(14.5))
                    .text_color(theme.text_secondary)
                    .child(tech_line),
            )
            .child(
                div()
                    .w_full()
                    .text_size(px(11.0))
                    .line_height(px(14.5))
                    .text_color(theme.text_muted)
                    .child(plain_desc),
            )
    }

    fn render_metrics_grid(report: &SimilarityReport, lang: Lang, theme: &ThemeColors) -> Div {
        // 1. SSIM Structural Similarity
        let ssim_card = Self::render_metric_card(
            tr(lang, "SSIM 结构相似度", "SSIM Structural Similarity").into(),
            format!("{:.2}%", report.ssim_pct),
            report.ssim_pct / 100.0,
            score_bar_color(report.ssim_pct, theme),
            match lang {
                Lang::Zh => format!(
                    "SSIM {:.4} · 空间网格 {}×{}",
                    report.ssim, report.ssim_grid_w, report.ssim_grid_h
                ),
                Lang::En => format!(
                    "SSIM {:.4} · spatial grid {}×{}",
                    report.ssim, report.ssim_grid_w, report.ssim_grid_h
                ),
            },
            tr(
                lang,
                "最贴近人眼观感，衡量画面结构与清晰度是否一致",
                "Closest to human perception, measuring structural and clarity match",
            )
            .into(),
            theme,
        );

        // 2. Perceptual Hashes (pHash / dHash)
        let hash_avg = 0.5 * (report.phash_similarity_pct + report.dhash_similarity_pct);
        let hash_card = Self::render_metric_card(
            tr(
                lang,
                "感知哈希 (pHash / dHash)",
                "Perceptual Hash (pHash / dHash)",
            )
            .into(),
            format!("{hash_avg:.1}%"),
            hash_avg / 100.0,
            score_bar_color(hash_avg, theme),
            match lang {
                Lang::Zh => format!(
                    "pHash 汉明距 {}/64 · dHash {}/64",
                    report.phash_distance, report.dhash_distance
                ),
                Lang::En => format!(
                    "pHash Hamming {}/64 · dHash {}/64",
                    report.phash_distance, report.dhash_distance
                ),
            },
            tr(
                lang,
                "抗缩放、压缩与轻微调色，快速判断是否为同一构图",
                "Resistant to resize, compression, and tint shifts for composition match",
            )
            .into(),
            theme,
        );

        // 3. Pixel Fidelity (PSNR / Diff Pixels)
        let psnr_ratio = psnr_progress_ratio(report.psnr_db);
        let [dr, dg, db, da] = report.channel_max_delta;
        let diff_cnt_str = format_pixel_count(report.diff_pixel_count);
        let pixel_card = Self::render_metric_card(
            tr(
                lang,
                "像素保真度 (PSNR / 差异像素)",
                "Pixel Fidelity (PSNR / Diff Pixels)",
            )
            .into(),
            format_psnr_display(report.psnr_db, lang),
            psnr_ratio,
            score_bar_color(psnr_ratio * 100.0, theme),
            match lang {
                Lang::Zh => format!(
                    "差异像素 {diff_cnt_str} ({:.2}%) · 最大误差 R{dr}/G{dg}/B{db}/A{da}",
                    report.diff_pixel_pct
                ),
                Lang::En => format!(
                    "Diff px {diff_cnt_str} ({:.2}%) · Max Δ R{dr}/G{dg}/B{db}/A{da}",
                    report.diff_pixel_pct
                ),
            },
            tr(
                lang,
                "精准衡量像素级数值改动，常用于无损压缩与隐写校验",
                "Measures exact pixel-level delta, ideal for lossless and stego checks",
            )
            .into(),
            theme,
        );

        // 4. Color Histogram Similarity
        let color_card = Self::render_metric_card(
            tr(lang, "色彩直方图相似度", "Color Histogram Similarity").into(),
            format!("{:.1}%", report.color_similarity_pct),
            report.color_similarity_pct / 100.0,
            score_bar_color(report.color_similarity_pct, theme),
            match lang {
                Lang::Zh => format!(
                    "巴氏系数 {:.1}% · 余弦 {:.1}%",
                    report.histogram_bhattacharyya_pct, report.histogram_cosine_pct
                ),
                Lang::En => format!(
                    "Bhattacharyya {:.1}% · Cosine {:.1}%",
                    report.histogram_bhattacharyya_pct, report.histogram_cosine_pct
                ),
            },
            tr(
                lang,
                "衡量两张图整体配色与亮度分布的接近程度",
                "Measures overall color palette and luminance distribution alignment",
            )
            .into(),
            theme,
        );

        div()
            .flex()
            .flex_col()
            .gap(px(7.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(ssim_card)
                    .child(hash_card),
            )
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(pixel_card)
                    .child(color_card),
            )
    }

    fn render_footer(
        &self,
        has_result: bool,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let mut split_btn = rounded_button_with_icon(
            "sim-apply-split",
            IconName::ArrowLeftRight,
            tr(lang, "主画布卷帘对比", "Split Compare on Canvas"),
            ButtonVariant::Primary,
            false,
            theme,
        )
        .h(px(30.0))
        .px(px(12.0))
        .text_xs();

        let mut heatmap_btn = rounded_button_with_icon(
            "sim-apply-heatmap",
            IconName::Layers,
            tr(lang, "主画布差异热力图", "Diff Heatmap on Canvas"),
            ButtonVariant::SoftAccent,
            false,
            theme,
        )
        .h(px(30.0))
        .px(px(12.0))
        .text_xs();

        let mut copy_btn = compact_button_with_icon(
            "sim-copy-report",
            IconName::FileText,
            tr(lang, "复制对比报告", "Copy Report"),
            ButtonVariant::Secondary,
            false,
            theme,
        )
        .h(px(30.0))
        .px(px(11.0));

        let mut export_btn = compact_button_with_icon(
            "sim-export-diff",
            IconName::Download,
            tr(lang, "导出差异热力图 PNG", "Export Diff PNG"),
            ButtonVariant::Secondary,
            false,
            theme,
        )
        .h(px(30.0))
        .px(px(11.0));

        if has_result {
            split_btn = split_btn.on_click(cx.listener(|this, _, _, cx| {
                this.apply_to_canvas_action(CompareMode::Split, cx);
            }));
            heatmap_btn = heatmap_btn.on_click(cx.listener(|this, _, _, cx| {
                this.apply_to_canvas_action(CompareMode::DiffHeatmap, cx);
            }));
            copy_btn = copy_btn.on_click(cx.listener(|this, _, _, cx| {
                this.copy_report_action(cx);
            }));
            export_btn = export_btn.on_click(cx.listener(|this, _, _, cx| {
                this.export_diff_png_action(cx);
            }));
        } else {
            split_btn = split_btn.opacity(0.45).cursor_not_allowed();
            heatmap_btn = heatmap_btn.opacity(0.45).cursor_not_allowed();
            copy_btn = copy_btn.opacity(0.45).cursor_not_allowed();
            export_btn = export_btn.opacity(0.45).cursor_not_allowed();
        }

        div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .flex_wrap()
            .w_full()
            .px(px(18.0))
            .py(px(9.0))
            .border_t_1()
            .border_color(theme.border_subtle)
            .bg(theme.card_bg)
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .flex_wrap()
                    .child(split_btn)
                    .child(heatmap_btn),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .flex_wrap()
                    .child(copy_btn)
                    .child(export_btn),
            )
    }
}

impl Render for SimilarityModalView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let (is_open, theme, lang) = {
            let store = self.store.read(cx);
            (
                store.prefs.similarity_modal_open,
                store.prefs.theme_colors(),
                store.prefs.lang,
            )
        };

        if !is_open {
            self.was_open = false;
            self.clear_cache_to_stale();
            self.drain_stale_images(window);
            return div().into_any_element();
        }

        // Drain any stale GPU preview textures before and after syncing cache (outside paint).
        self.drain_stale_images(window);
        self.sync_cache(lang, cx);
        self.was_open = true;
        self.drain_stale_images(window);

        let (external_name, other_tabs, align_mode, has_active_tab) = {
            let store = self.store.read(cx);
            let active_id = store.active_tab().map(|t| t.id);
            let ext_name = store
                .active_tab()
                .and_then(|t| t.compare_external.as_ref())
                .map(|(n, _, _)| n.clone());
            let align = store
                .active_tab()
                .map(|t| t.similarity_align_mode)
                .unwrap_or_default();
            let others: Vec<(u64, String)> = store
                .tabs
                .iter()
                .filter(|t| Some(t.id) != active_id)
                .map(|t| (t.id, t.title.clone()))
                .collect();
            (ext_name, others, align, active_id.is_some())
        };

        let viewport_h = f32::from(window.viewport_size().height);
        let modal_h = if viewport_h > 0.0 {
            (viewport_h * 0.90).clamp(460.0, 728.0)
        } else {
            690.0
        };

        // Header
        let header = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .w_full()
            .px(px(18.0))
            .py(px(9.0))
            .border_b_1()
            .border_color(theme.border_subtle)
            .flex_shrink_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .flex_1()
                    .min_w_0()
                    .child(icon(IconName::ArrowLeftRight, 17.0, theme.accent))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(14.5))
                            .line_height(px(20.0))
                            .text_color(theme.text_primary)
                            .whitespace_nowrap()
                            .child(tr(
                                lang,
                                "图像相似度对比工作台",
                                "Image Similarity Workbench",
                            )),
                    )
                    .child(
                        pill_badge(
                            tr(
                                lang,
                                "支持拖入 PNG / JPG / WebP / BMP 直接对比",
                                "Drop PNG / JPG / WebP / BMP here to compare",
                            ),
                            theme.slate_badge_bg,
                            theme.text_muted,
                        )
                        .text_size(px(10.5))
                        .px(px(8.0))
                        .py(px(2.0)),
                    ),
            )
            .child(
                icon_only_button(
                    "sim-modal-close",
                    IconName::X,
                    15.0,
                    ButtonVariant::Ghost,
                    false,
                    &theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.close_modal(cx);
                })),
            );

        // Scrollable Body
        let picker_strip = self.render_source_picker_strip(
            external_name.as_deref(),
            &other_tabs,
            lang,
            &theme,
            cx,
        );

        let body_content = if let Some(cache) = self.cache.as_ref() {
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .w_full()
                .px(px(18.0))
                .py(px(9.0))
                .child(picker_strip)
                .child(self.render_alignment_bar(&cache.report, align_mode, lang, &theme, cx))
                .child(self.render_preview_row(cache, lang, &theme, cx))
                .child(Self::render_hero_verdict_strip(&cache.report, lang, &theme))
                .child(Self::render_metrics_grid(&cache.report, lang, &theme))
        } else {
            let empty_title = if has_active_tab {
                tr(
                    lang,
                    "当前图片或目标图无法解码，请先修复或选择其他对比图",
                    "Unable to decode Image A or Target B; repair or pick another image",
                )
            } else {
                tr(
                    lang,
                    "请先打开一个 PNG 文档作为对比图 A",
                    "Open a PNG document first as Image A",
                )
            };
            div()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .w_full()
                .px(px(18.0))
                .py(px(9.0))
                .child(picker_strip)
                .child(
                    div()
                        .w_full()
                        .py(px(48.0))
                        .rounded(px(RADIUS_SUBCARD))
                        .bg(theme.subcard_bg)
                        .border_1()
                        .border_color(theme.border)
                        .flex()
                        .flex_col()
                        .items_center()
                        .justify_center()
                        .gap(px(8.0))
                        .child(icon(IconName::AlertTriangle, 22.0, theme.warning))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_xs()
                                .text_color(theme.text_secondary)
                                .child(empty_title),
                        ),
                )
        };

        let body = div()
            .id("sim-modal-body-scroll")
            .flex_1()
            .min_h_0()
            .w_full()
            .overflow_y_scroll()
            .track_scroll(&self.body_scroll_handle)
            .child(body_content);

        let footer = self.render_footer(self.cache.is_some(), lang, &theme, cx);

        let drop_accent = theme.accent;
        let modal_card = div()
            .id("similarity-modal-card")
            .w(px(900.0))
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
            .drag_over::<ExternalPaths>(move |s, _paths, _, _| {
                s.border_2().border_color(drop_accent)
            })
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                cx.stop_propagation();
                this.handle_external_paths_drop(paths.paths().to_vec(), cx);
            }))
            .child(header)
            .child(body)
            .child(footer);

        // Full-Window Translucent Backdrop
        div()
            .id("similarity-modal-backdrop")
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .p(px(14.0))
            .bg(hexa_hsla(0x0F172A59))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_modal(cx);
                }),
            )
            .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
                cx.stop_propagation();
                this.handle_external_paths_drop(paths.paths().to_vec(), cx);
            }))
            .child(modal_card)
            .into_any_element()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn psnr_display_and_progress_handle_lossless_infinity_and_finite_values() {
        assert_eq!(format_psnr_display(None, Lang::Zh), "∞ dB (无损)");
        assert_eq!(format_psnr_display(None, Lang::En), "∞ dB (Lossless)");
        assert_eq!(
            format_psnr_display(Some(f32::INFINITY), Lang::Zh),
            "∞ dB (无损)"
        );
        assert_eq!(format_psnr_display(Some(38.456), Lang::Zh), "38.46 dB");
        assert_eq!(format_psnr_display(Some(38.456), Lang::En), "38.46 dB");

        assert!((psnr_progress_ratio(None) - 1.0).abs() < 1e-6);
        assert!((psnr_progress_ratio(Some(10.0)) - 0.0).abs() < 1e-6);
        assert!((psnr_progress_ratio(Some(30.0)) - 0.5).abs() < 1e-6);
        assert!((psnr_progress_ratio(Some(60.0)) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn diff_export_filename_sanitizes_unsafe_chars_and_preserves_mode_suffix() {
        assert_eq!(
            build_diff_export_filename(
                "hero.png",
                "edited:v2?.webp",
                SimilarityDiffVisualMode::PixelDiffAmplified,
            ),
            "hero_vs_edited_v2_pixel_diff.png"
        );
        assert_eq!(
            build_diff_export_filename(
                "修改前原图",
                "sample/test*01.JPG",
                SimilarityDiffVisualMode::SsimStructureMap,
            ),
            "修改前原图_vs_sample_test_01_ssim_diff.png"
        );
        assert_eq!(
            build_diff_export_filename("...", "///", SimilarityDiffVisualMode::PixelDiffAmplified),
            "image_a_vs_image_b_pixel_diff.png"
        );
    }

    #[test]
    fn truncate_display_label_and_pixel_count_format_cleanly() {
        assert_eq!(truncate_display_label("short.png", 16), "short.png");
        assert_eq!(
            truncate_display_label("非常长的中文示例图片名称测试.png", 10),
            "非常长的中文示..."
        );
        assert_eq!(format_pixel_count(0), "0");
        assert_eq!(format_pixel_count(999), "999");
        assert_eq!(format_pixel_count(12_345), "12,345");
        assert_eq!(format_pixel_count(1_920_000), "1,920,000");
    }
}
