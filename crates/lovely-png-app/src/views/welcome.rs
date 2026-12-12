use std::sync::{Arc, OnceLock};

use gpui::prelude::*;
use gpui::{
    Context, Div, ExternalPaths, Hsla, ObjectFit, RenderImage, SharedString, Stateful, Window, div,
    img, px,
};
use lovely_png_core::{
    SamplePreset, ValidationSeverity, generate_sample_png, list_sample_presets, validate_document,
};

use crate::app::LovelyPngApp;
use crate::components::{IconName, icon, pill_badge, render_checker_thumbnail, status_dot};
use crate::i18n::{Lang, format_bytes, tr};
use crate::theme::{RADIUS_PILL, ThemeColors, mono_font, ui_font_medium, ui_font_semibold};

struct SampleMetaSummary {
    id: &'static str,
    is_damaged: bool,
    width: u32,
    height: u32,
    chunk_count: usize,
    byte_size: usize,
}

fn sample_meta_summaries() -> &'static [SampleMetaSummary] {
    static CACHE: OnceLock<Vec<SampleMetaSummary>> = OnceLock::new();
    CACHE.get_or_init(|| {
        list_sample_presets()
            .into_iter()
            .map(|preset| match generate_sample_png(preset.id) {
                Ok(doc) => {
                    let has_errors = !doc.signature_valid
                        || doc.chunks.iter().any(|c| !c.crc_valid)
                        || validate_document(&doc)
                            .iter()
                            .any(|issue| issue.severity == ValidationSeverity::Error);
                    let (width, height) = doc
                        .parse_ihdr()
                        .map(|i| (i.width, i.height))
                        .unwrap_or((0, 0));
                    SampleMetaSummary {
                        id: preset.id,
                        is_damaged: preset.id == "corrupted_demo" || has_errors,
                        width,
                        height,
                        chunk_count: doc.chunks.len(),
                        byte_size: doc.total_byte_size(),
                    }
                }
                Err(_) => SampleMetaSummary {
                    id: preset.id,
                    is_damaged: preset.id == "corrupted_demo",
                    width: 0,
                    height: 0,
                    chunk_count: 0,
                    byte_size: 0,
                },
            })
            .collect()
    })
}

fn sample_category_badge(
    preset: &SamplePreset,
    lang: Lang,
    theme: &ThemeColors,
) -> (&'static str, Hsla, Hsla) {
    match preset.id {
        "studio_demo" => (
            tr(lang, "透明与色彩", "Alpha & Color"),
            theme.accent_soft,
            theme.accent,
        ),
        "ai_artwork" => (
            tr(lang, "AI 提示词", "AI & Privacy"),
            theme.success_soft,
            theme.success,
        ),
        "pixel_palette" => (
            tr(lang, "索引调色板", "PLTE Palette"),
            theme.warning_soft,
            theme.warning,
        ),
        "bouncing_apng" => (
            tr(lang, "8帧动图", "8-Frame APNG"),
            theme.indigo_soft,
            theme.indigo,
        ),
        "forensics_lab" => (
            tr(lang, "滤波与隐写", "Forensics"),
            theme.teal_soft,
            theme.teal,
        ),
        "corrupted_demo" => (
            tr(lang, "损坏待修复", "Needs Repair"),
            theme.danger_soft,
            theme.danger,
        ),
        _ => (
            tr(lang, preset.badge_zh, preset.badge_en),
            theme.slate_badge_bg,
            theme.slate_badge_fg,
        ),
    }
}

fn render_sample_card(
    idx: usize,
    preset: SamplePreset,
    thumb: Option<Arc<RenderImage>>,
    lang: Lang,
    theme: &ThemeColors,
    cx: &mut Context<LovelyPngApp>,
) -> impl IntoElement {
    let sample_id = preset.id;
    let (badge_text, badge_bg, badge_fg) = sample_category_badge(&preset, lang, theme);
    let title = tr(lang, preset.title_zh, preset.title_en);
    let subtitle = tr(lang, preset.subtitle_zh, preset.subtitle_en);

    let meta = sample_meta_summaries()
        .iter()
        .find(|m| m.id == sample_id);
    let has_thumb = thumb.is_some();
    let is_damaged = meta.is_some_and(|m| m.is_damaged) || sample_id == "corrupted_demo" || !has_thumb;

    let meta_caption: SharedString = match meta {
        Some(m) if m.width > 0 && m.height > 0 => match lang {
            Lang::Zh => format!(
                "{}×{} · {} 块 · {}",
                m.width,
                m.height,
                m.chunk_count,
                format_bytes(m.byte_size)
            )
            .into(),
            Lang::En => format!(
                "{}×{} · {} chunks · {}",
                m.width,
                m.height,
                m.chunk_count,
                format_bytes(m.byte_size)
            )
            .into(),
        },
        Some(m) => match lang {
            Lang::Zh => format!("{} 块 · {}", m.chunk_count, format_bytes(m.byte_size)).into(),
            Lang::En => format!("{} chunks · {}", m.chunk_count, format_bytes(m.byte_size)).into(),
        },
        None => SharedString::from("PNG"),
    };

    let accent_color = if is_damaged {
        theme.danger
    } else {
        theme.accent
    };
    let hover_border = if is_damaged {
        theme.danger.opacity(0.65)
    } else {
        theme.accent_border
    };
    let hover_shadow = theme.floating_shadow();

    let thumb_stage = div()
        .relative()
        .flex()
        .items_center()
        .justify_center()
        .w_full()
        .h(px(108.0))
        .rounded(px(9.0))
        .bg(theme.canvas_bg)
        .border_1()
        .border_color(if is_damaged {
            theme.danger.opacity(0.35)
        } else {
            theme.border_subtle
        })
        .overflow_hidden()
        .child(render_checker_thumbnail(
            ("sample-thumb", idx),
            thumb,
            188.0,
            92.0,
            theme,
        ))
        .when(is_damaged && has_thumb, |el| {
            el.child(
                div()
                    .absolute()
                    .top(px(6.0))
                    .right(px(6.0))
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .px(px(8.0))
                    .py(px(2.5))
                    .rounded(px(RADIUS_PILL))
                    .bg(theme.danger_soft)
                    .border_1()
                    .border_color(theme.danger.opacity(0.45))
                    .child(status_dot(theme.danger))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(11.0))
                            .line_height(px(14.0))
                            .text_color(theme.danger)
                            .whitespace_nowrap()
                            .child(tr(lang, "待修复", "Repair")),
                    ),
            )
        })
        .when(!has_thumb, |el| {
            el.child(
                div()
                    .absolute()
                    .inset_0()
                    .flex()
                    .flex_col()
                    .items_center()
                    .justify_center()
                    .gap(px(6.0))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(30.0))
                            .rounded(px(RADIUS_PILL))
                            .bg(theme.danger_soft)
                            .border_1()
                            .border_color(theme.danger.opacity(0.55))
                            .child(icon(IconName::Wrench, 15.0, theme.danger)),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(5.0))
                            .px(px(9.0))
                            .py(px(2.5))
                            .rounded(px(RADIUS_PILL))
                            .bg(theme.danger_soft)
                            .border_1()
                            .border_color(theme.danger.opacity(0.45))
                            .child(status_dot(theme.danger))
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(11.0))
                                    .line_height(px(14.0))
                                    .text_color(theme.danger)
                                    .whitespace_nowrap()
                                    .child(tr(lang, "损坏待修复", "Needs Repair")),
                            ),
                    ),
            )
        });

    div()
        .id(("welcome-sample-card", idx))
        .flex()
        .flex_col()
        .gap(px(8.0))
        .p(px(12.0))
        .rounded(px(14.0))
        .bg(theme.card_bg)
        .border_1()
        .border_color(theme.border)
        .cursor_pointer()
        .hover(move |s| s.border_color(hover_border).shadow(hover_shadow.clone()))
        .on_click(cx.listener(move |this, _, _window, cx| {
            this.open_sample_by_id(sample_id, cx);
        }))
        .child(thumb_stage)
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
                        .text_size(px(13.5))
                        .line_height(px(19.0))
                        .text_color(theme.text_primary)
                        .min_w_0()
                        .flex_1()
                        .truncate()
                        .child(title),
                )
                .child(pill_badge(badge_text, badge_bg, badge_fg)),
        )
        .child(
            div()
                .flex_1()
                .min_h(px(33.0))
                .text_size(px(11.5))
                .line_height(px(16.5))
                .text_color(theme.text_secondary)
                .child(subtitle),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(8.0))
                .pt(px(7.0))
                .border_t_1()
                .border_color(theme.border_subtle)
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(10.5))
                        .line_height(px(14.0))
                        .text_color(theme.text_muted)
                        .truncate()
                        .min_w_0()
                        .child(meta_caption),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(2.0))
                        .flex_shrink_0()
                        .font(ui_font_medium())
                        .text_xs()
                        .text_color(accent_color)
                        .child(if is_damaged {
                            tr(lang, "打开修复", "Repair")
                        } else {
                            tr(lang, "打开", "Open")
                        })
                        .child(icon(IconName::ChevronRight, 12.0, accent_color)),
                ),
        )
}

/// Renders the V2 Calm Full-Stage Welcome & Built-in Sample Gallery inside the right workspace stage,
/// keeping the 42px Custom Titlebar and 56px Calm Icon Rail cleanly visible at all times.
pub fn render_welcome_view(
    app: &LovelyPngApp,
    window: &mut Window,
    cx: &mut Context<LovelyPngApp>,
) -> Stateful<Div> {
    let store = app.store.read(cx);
    let theme = store.prefs.theme_colors();
    let lang = store.prefs.lang;
    let has_tabs = !store.tabs.is_empty();

    let viewport_w = f32::from(window.viewport_size().width);
    let compact = viewport_w > 0.0 && viewport_w < 1220.0;
    let grid_cols = if viewport_w > 0.0 && viewport_w < 860.0 {
        2
    } else {
        3
    };

    // Clean Dashed Local Image Dropzone inside the header card
    let drop_hover_border = theme.accent;
    let drop_hover_bg = theme.accent_soft;
    let dropzone = div()
        .id("welcome-dropzone")
        .flex()
        .flex_row()
        .items_center()
        .justify_center()
        .gap(px(12.0))
        .w(px(if compact { 276.0 } else { 332.0 }))
        .flex_shrink_0()
        .px(px(16.0))
        .py(px(14.0))
        .rounded(px(12.0))
        .bg(theme.subcard_bg)
        .border_1()
        .border_dashed()
        .border_color(theme.border_strong)
        .cursor_pointer()
        .hover(move |s| s.border_color(drop_hover_border).bg(drop_hover_bg))
        .drag_over::<ExternalPaths>(move |s, _paths, _, _| {
            s.border_color(drop_hover_border).bg(drop_hover_bg)
        })
        .on_click(cx.listener(|this, _, _window, cx| {
            this.open_file_dialog(cx);
        }))
        .on_drop(cx.listener(|this, paths: &ExternalPaths, _window, cx| {
            cx.stop_propagation();
            this.is_dragging_external = false;
            this.open_files_from_paths(paths.paths().to_vec(), cx);
        }))
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .size(px(36.0))
                .rounded(px(10.0))
                .bg(theme.accent_soft)
                .border_1()
                .border_color(theme.accent_border)
                .flex_shrink_0()
                .child(icon(IconName::FolderOpen, 18.0, theme.accent)),
        )
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(2.0))
                .min_w_0()
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(13.0))
                        .line_height(px(18.0))
                        .text_color(theme.text_primary)
                        .child(tr(lang, "选择本地图片", "Choose Local Image")),
                )
                .child(
                    div()
                        .text_size(px(11.5))
                        .line_height(px(15.5))
                        .text_color(theme.text_muted)
                        .child(tr(
                            lang,
                            "或拖放 PNG / JPG / WebP / BMP 文件到此处",
                            "Or drop PNG / JPG / WebP / BMP files here",
                        )),
                ),
        );

    // Serene Header Card (pure card_bg, crisp 1px hairline border, zero loud gradients)
    let header_card = div()
        .flex()
        .flex_row()
        .items_center()
        .justify_between()
        .gap(px(20.0))
        .w_full()
        .px(px(20.0))
        .py(px(16.0))
        .rounded(px(14.0))
        .bg(theme.card_bg)
        .border_1()
        .border_color(theme.border)
        .child(
            div()
                .flex()
                .flex_row()
                .items_center()
                .gap(px(16.0))
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(68.0))
                        .rounded(px(14.0))
                        .overflow_hidden()
                        .flex_shrink_0()
                        .child(
                            img(app.logo_img.clone())
                                .w(px(68.0))
                                .h(px(68.0))
                                .object_fit(ObjectFit::Contain),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .min_w_0()
                        .flex_1()
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_size(px(20.0))
                                .line_height(px(26.0))
                                .text_color(theme.text_primary)
                                .child(tr(lang, "LovelyPNG 图像工坊", "LovelyPNG Studio")),
                        )
                        .child(
                            div()
                                .text_size(px(13.0))
                                .line_height(px(19.0))
                                .text_color(theme.text_secondary)
                                .child(tr(
                                    lang,
                                    "选择内置交互样本或拖入本地图片，在单焦点工作台中完成结构分析、调色、AI 识别与智能修复。",
                                    "Open a built-in sample or drop a local image to inspect chunks, tune palettes, detect AI, and repair.",
                                )),
                        ),
                ),
        )
        .child(dropzone);

    // Built-in Sample Gallery 3×2 Grid
    let presets = list_sample_presets();
    let sample_count = presets.len();
    let sample_count_label: SharedString = match lang {
        Lang::Zh => format!("{sample_count} 个内置样本").into(),
        Lang::En => format!("{sample_count} Built-in Samples").into(),
    };

    let mut gallery_grid = div()
        .grid()
        .grid_cols(grid_cols)
        .gap(px(14.0))
        .w_full();
    for (idx, preset) in presets.into_iter().enumerate() {
        let thumb = app
            .sample_thumbs
            .iter()
            .find(|(id, _)| id == preset.id)
            .map(|(_, img)| img.clone());
        gallery_grid = gallery_grid.child(render_sample_card(idx, preset, thumb, lang, &theme, cx));
    }

    let back_hover_bg = theme.surface_hover;
    let back_hover_fg = theme.text_primary;
    let mut gallery_header = div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(12.0))
        .w_full()
        .child(
            div()
                .flex()
                .items_center()
                .gap(px(10.0))
                .child(
                    div()
                        .font(ui_font_semibold())
                        .text_size(px(14.0))
                        .line_height(px(20.0))
                        .text_color(theme.text_primary)
                        .child(tr(lang, "内置交互样本库", "Built-in Sample Gallery")),
                )
                .child(
                    div()
                        .font(mono_font())
                        .text_size(px(11.0))
                        .line_height(px(15.0))
                        .px(px(8.0))
                        .py(px(2.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(theme.slate_badge_bg)
                        .text_color(theme.slate_badge_fg)
                        .child(sample_count_label),
                ),
        );

    gallery_header = gallery_header.child(
        crate::components::compact_button_with_icon(
            "welcome-batch",
            IconName::Layers,
            tr(lang, "批量鉴定与图片关系", "Batch analysis & image links"),
            crate::components::ButtonVariant::SoftAccent,
            false,
            &theme,
        )
        .on_click(cx.listener(|this, _, _, cx| {
            this.store.update(cx, |store, cx| {
                store.open_authenticity_modal(crate::state::AuthenticityModalTab::Batch);
                cx.notify();
            });
        })),
    );

    if has_tabs {
        let back_group: SharedString = "welcome-back-grp".into();
        gallery_header = gallery_header.child(
            div()
                .id("welcome-back-to-canvas")
                .group(back_group.clone())
                .flex()
                .items_center()
                .justify_center()
                .gap(px(5.0))
                .h(px(28.0))
                .px(px(11.0))
                .rounded(px(7.0))
                .bg(theme.card_bg)
                .border_1()
                .border_color(theme.border)
                .text_color(theme.text_secondary)
                .font(ui_font_medium())
                .text_xs()
                .cursor_pointer()
                .hover(move |s| s.bg(back_hover_bg).text_color(back_hover_fg))
                .on_click(cx.listener(|this, _, _window, cx| {
                    this.dismiss_welcome_overlay(cx);
                }))
                .child(
                    icon(IconName::ChevronLeft, 13.0, theme.text_secondary)
                        .group_hover(back_group, move |s| s.text_color(back_hover_fg)),
                )
                .child(tr(lang, "返回画布", "Back to Canvas")),
        );
    }

    let content = div()
        .flex()
        .flex_col()
        .gap(px(18.0))
        .w_full()
        .max_w(px(1080.0))
        .child(header_card)
        .child(
            div()
                .flex()
                .flex_col()
                .gap(px(12.0))
                .w_full()
                .child(gallery_header)
                .child(gallery_grid),
        );

    div()
        .id("welcome-stage-scroll")
        .flex()
        .flex_col()
        .items_center()
        .size_full()
        .bg(theme.canvas_bg)
        .overflow_y_scroll()
        .track_scroll(&app.welcome_scroll_handle)
        .px(px(if compact { 20.0 } else { 32.0 }))
        .py(px(if compact { 16.0 } else { 22.0 }))
        .child(content)
}
