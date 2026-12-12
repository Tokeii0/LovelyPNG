use std::sync::Arc;

use gpui::prelude::*;
use gpui::{
    AnyElement, BorderStyle, Bounds, ClickEvent, Context, Corners, Div, Edges, Hsla, MouseButton,
    ObjectFit, PathBuilder, RenderImage, SharedString, Window, WindowControlArea, canvas, div, img,
    point, px, quad, rgb, size, transparent_black,
};

use lovely_png_core::ImageSourceFormat;

use crate::app::{LovelyPngApp, build_studio_tooltip};
use crate::components::{IconName, ToastLevel, bento_vdivider, icon};
use crate::i18n::{Lang, tr};
use crate::state::{DraggedChunk, DraggedPresetBlock};
use crate::theme::{
    RADIUS_PILL, ThemeColors, ThemeMode, mono_font, ui_font_medium, ui_font_semibold,
};

/// Transparent LovelyPNG chibi mascot brand emblem (24px crisp V2 titlebar size).
fn render_brand_logo(logo_img: &Arc<RenderImage>) -> Div {
    div()
        .flex()
        .items_center()
        .justify_center()
        .size(px(24.0))
        .rounded(px(6.0))
        .overflow_hidden()
        .flex_shrink_0()
        .child(
            img(logo_img.clone())
                .w(px(24.0))
                .h(px(24.0))
                .object_fit(ObjectFit::Contain),
        )
}

#[derive(Clone, Copy)]
enum TitlebarGlyph {
    Plus,
    Minimize,
    Maximize,
    Restore,
    Close,
}

/// Renders razor-sharp GPU vector glyphs (`+`, minimize, maximize, layered restore, close)
/// that automatically inherit the button's active/hovered `text_color` via `window.text_style().color`.
fn render_titlebar_glyph(kind: TitlebarGlyph) -> AnyElement {
    canvas(
        |_, _, _| {},
        move |bounds, _, window, _| {
            let stroke: Hsla = window.text_style().color;
            let cx = f32::from(bounds.origin.x) + f32::from(bounds.size.width) * 0.5;
            let cy = f32::from(bounds.origin.y) + f32::from(bounds.size.height) * 0.5;

            match kind {
                TitlebarGlyph::Plus => {
                    let hbar = Bounds::new(
                        point(px(cx - 5.0), px(cy - 0.75)),
                        size(px(10.0), px(1.5)),
                    );
                    let vbar = Bounds::new(
                        point(px(cx - 0.75), px(cy - 5.0)),
                        size(px(1.5), px(10.0)),
                    );
                    window.paint_quad(quad(
                        hbar,
                        Corners::all(px(0.75)),
                        stroke,
                        Edges::all(px(0.0)),
                        transparent_black(),
                        BorderStyle::Solid,
                    ));
                    window.paint_quad(quad(
                        vbar,
                        Corners::all(px(0.75)),
                        stroke,
                        Edges::all(px(0.0)),
                        transparent_black(),
                        BorderStyle::Solid,
                    ));
                }
                TitlebarGlyph::Minimize => {
                    let bar = Bounds::new(
                        point(px(cx - 5.0), px(cy - 0.75)),
                        size(px(10.0), px(1.5)),
                    );
                    window.paint_quad(quad(
                        bar,
                        Corners::all(px(0.75)),
                        stroke,
                        Edges::all(px(0.0)),
                        transparent_black(),
                        BorderStyle::Solid,
                    ));
                }
                TitlebarGlyph::Maximize => {
                    let rect = Bounds::new(
                        point(px(cx - 4.75), px(cy - 4.75)),
                        size(px(9.5), px(9.5)),
                    );
                    window.paint_quad(quad(
                        rect,
                        Corners::all(px(1.75)),
                        transparent_black(),
                        Edges::all(px(1.4)),
                        stroke,
                        BorderStyle::Solid,
                    ));
                }
                TitlebarGlyph::Restore => {
                    let mut back = PathBuilder::stroke(px(1.4));
                    back.move_to(point(px(cx - 3.0), px(cy - 3.25)));
                    back.line_to(point(px(cx - 3.0), px(cy - 4.75)));
                    back.line_to(point(px(cx + 4.75), px(cy - 4.75)));
                    back.line_to(point(px(cx + 4.75), px(cy + 3.0)));
                    back.line_to(point(px(cx + 3.25), px(cy + 3.0)));
                    if let Ok(path) = back.build() {
                        window.paint_path(path, stroke);
                    }

                    let front = Bounds::new(
                        point(px(cx - 5.0), px(cy - 3.0)),
                        size(px(8.25), px(8.25)),
                    );
                    window.paint_quad(quad(
                        front,
                        Corners::all(px(1.6)),
                        transparent_black(),
                        Edges::all(px(1.4)),
                        stroke,
                        BorderStyle::Solid,
                    ));
                }
                TitlebarGlyph::Close => {
                    let mut cross = PathBuilder::stroke(px(1.45));
                    cross.move_to(point(px(cx - 4.25), px(cy - 4.25)));
                    cross.line_to(point(px(cx + 4.25), px(cy + 4.25)));
                    cross.move_to(point(px(cx + 4.25), px(cy - 4.25)));
                    cross.line_to(point(px(cx - 4.25), px(cy + 4.25)));
                    if let Ok(path) = cross.build() {
                        window.paint_path(path, stroke);
                    }
                }
            }
        },
    )
    .size(px(12.0))
    .into_any_element()
}

/// Renders the far-right Minimize, Maximize/Restore, and Close controls.
///
/// On Windows (`gpui 0.2.2`), `WindowControlArea::Min|Max|Close` returns
/// `HTMINBUTTON`/`HTMAXBUTTON`/`HTCLOSE` in `WM_NCHITTEST` and GPUI's
/// `handle_nc_mouse_up_msg` natively executes minimize, maximize/restore toggle
/// (`SW_NORMAL` <-> `SW_MAXIMIZE`), and `WM_CLOSE` — plus enables Windows 11
/// Snap Layouts on `HTMAXBUTTON`. We intentionally omit `.on_click` on Windows
/// to avoid double-toggling Maximize.
fn render_window_controls(is_maximized: bool, theme: &ThemeColors) -> Div {
    let hover_bg = theme.surface_hover;
    let active_bg = theme.surface_active;
    let hover_fg = theme.text_primary;
    let close_hover_bg: Hsla = rgb(0xE11D48).into();
    let close_active_bg: Hsla = rgb(0xBE123C).into();
    let close_hover_fg: Hsla = rgb(0xFFFFFF).into();

    let min_btn = div()
        .id("topbar-win-minimize")
        .flex()
        .items_center()
        .justify_center()
        .w(px(30.0))
        .h(px(28.0))
        .rounded(px(6.0))
        .bg(theme.card_bg.opacity(0.0))
        .text_color(theme.text_muted)
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
        .active(move |s| s.bg(active_bg).text_color(hover_fg))
        .window_control_area(WindowControlArea::Min)
        .child(render_titlebar_glyph(TitlebarGlyph::Minimize));
    #[cfg(not(target_os = "windows"))]
    let min_btn = min_btn.on_click(|_, window, _| {
        window.minimize_window();
    });

    let max_icon = if is_maximized {
        TitlebarGlyph::Restore
    } else {
        TitlebarGlyph::Maximize
    };
    let max_btn = div()
        .id("topbar-win-maximize")
        .flex()
        .items_center()
        .justify_center()
        .w(px(30.0))
        .h(px(28.0))
        .rounded(px(6.0))
        .bg(theme.card_bg.opacity(0.0))
        .text_color(theme.text_muted)
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
        .active(move |s| s.bg(active_bg).text_color(hover_fg))
        .window_control_area(WindowControlArea::Max)
        .child(render_titlebar_glyph(max_icon));
    #[cfg(not(target_os = "windows"))]
    let max_btn = max_btn.on_click(|_, window, _| {
        window.zoom_window();
    });

    let close_btn = div()
        .id("topbar-win-close")
        .flex()
        .items_center()
        .justify_center()
        .w(px(30.0))
        .h(px(28.0))
        .rounded(px(6.0))
        .bg(theme.card_bg.opacity(0.0))
        .text_color(theme.text_muted)
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(close_hover_bg).text_color(close_hover_fg))
        .active(move |s| s.bg(close_active_bg).text_color(close_hover_fg))
        .window_control_area(WindowControlArea::Close)
        .child(render_titlebar_glyph(TitlebarGlyph::Close));
    #[cfg(not(target_os = "windows"))]
    let close_btn = close_btn.on_click(|_, window, _| {
        window.remove_window();
    });

    div()
        .flex()
        .items_center()
        .gap(px(2.0))
        .pr(px(8.0))
        .flex_shrink_0()
        .child(min_btn)
        .child(max_btn)
        .child(close_btn)
}

fn hairline_vdivider(theme: &ThemeColors) -> Div {
    bento_vdivider(theme).h(px(16.0)).flex_shrink_0()
}

/// Returns a short uppercase format badge label for non-PNG tabs (`None` for native PNG tabs).
pub(crate) const fn tab_format_badge_label(fmt: ImageSourceFormat) -> Option<&'static str> {
    match fmt {
        ImageSourceFormat::Png => None,
        ImageSourceFormat::Jpeg => Some("JPG"),
        ImageSourceFormat::Webp => Some("WEBP"),
        ImageSourceFormat::Bmp => Some("BMP"),
        ImageSourceFormat::Gif => Some("GIF"),
        ImageSourceFormat::Tiff => Some("TIFF"),
        ImageSourceFormat::Other => Some("IMG"),
    }
}

/// Renders the 42px Ultra-Minimal V2 Custom Draggable Titlebar:
/// - Left: Draggable 24px Brand + Interactive Multi-Tab Strip (with cross-tab drag-drop) + `+`
/// - Center: Flexible Draggable Spacer (`WindowControlArea::Drag`)
/// - Right: Quiet Open (`FolderOpen`), Primary Export/Save (`Download`), `中/EN`, `Sun`/`Moon`,
///   Hairline Divider, and Native GPU-Vector Windows Controls (`Min` / `Max-Restore` / `Close`).
///
/// NOTE: `WindowControlArea::Drag` is placed ONLY on dedicated non-interactive sibling zones
/// (never on the outer bar) because gpui 0.2.2 evaluates `window_control_hitboxes` in paint
/// order — a parent `Drag` hitbox would swallow clicks and cross-tab drops on children.
pub fn render_topbar(
    app: &LovelyPngApp,
    window: &mut Window,
    cx: &mut Context<LovelyPngApp>,
) -> Div {
    let store = app.store.read(cx);
    let theme = store.prefs.theme_colors();
    let lang = store.prefs.lang;
    let theme_mode = store.prefs.theme_mode;
    let show_welcome = store.show_welcome_overlay;
    let has_tabs = !store.tabs.is_empty();
    let active_idx = store.active_tab;

    let active_has_direct_path = store
        .active_tab()
        .is_some_and(|t| !t.is_sample && t.file_path.is_some());
    let active_is_non_png = store.active_tab().is_some_and(|t| !t.is_png());
    let active_non_png_fmt = store
        .active_tab()
        .filter(|t| !t.is_png())
        .map(|t| t.source_format.label())
        .unwrap_or("Image");

    let tab_summaries: Vec<(u64, SharedString, bool, bool, ImageSourceFormat)> = store
        .tabs
        .iter()
        .map(|t| {
            let health = app.tab_health(t.id);
            (
                t.id,
                SharedString::from(t.title.clone()),
                t.dirty,
                health.is_damaged,
                t.source_format,
            )
        })
        .collect();

    let viewport_w = f32::from(window.viewport_size().width);
    let ultra_compact = viewport_w > 0.0 && viewport_w < 1220.0;
    let is_maximized = window.is_maximized();

    // --- Left Draggable Brand Area (HTCAPTION) ---
    let brand_drag_zone = div()
        .id("topbar-brand-drag")
        .flex()
        .items_center()
        .gap(px(8.0))
        .h_full()
        .pl(px(12.0))
        .pr(px(10.0))
        .flex_shrink_0()
        .window_control_area(WindowControlArea::Drag)
        .child(render_brand_logo(&app.logo_img))
        .child(
            div()
                .font(ui_font_semibold())
                .text_size(px(14.0))
                .line_height(px(18.0))
                .text_color(theme.text_primary)
                .whitespace_nowrap()
                .child("LovelyPNG"),
        );

    let brand_divider_drag = div()
        .flex()
        .items_center()
        .h_full()
        .pr(px(8.0))
        .flex_shrink_0()
        .window_control_area(WindowControlArea::Drag)
        .child(hairline_vdivider(&theme));

    // --- Multi-Tab Strip (interactive HTCLIENT, never inside WindowControlArea::Drag) ---
    let has_tab_items = !tab_summaries.is_empty();
    let mut tab_strip = div()
        .id("topbar-tab-strip")
        .flex()
        .items_center()
        .gap(px(4.0))
        .min_w_0()
        .flex_shrink()
        .overflow_x_scroll()
        .track_scroll(&app.tab_scroll_handle)
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _, window, _| {
                window.focus(&this.focus_handle);
            }),
        );

    for (idx, (tab_id, title, dirty, is_damaged, source_format)) in
        tab_summaries.into_iter().enumerate()
    {
        let is_active = active_idx == Some(idx) && !show_welcome;
        let is_png = source_format == ImageSourceFormat::Png;
        let format_badge = tab_format_badge_label(source_format);
        let dot_color = if !is_png {
            theme.accent
        } else if is_damaged {
            theme.danger
        } else if dirty {
            theme.warning
        } else {
            theme.success
        };

        let bg = if is_active {
            theme.subcard_bg
        } else {
            theme.card_bg.opacity(0.0)
        };
        let hover_bg = theme.subcard_bg;
        let hover_fg = theme.text_primary;
        let border = if is_active {
            theme.border
        } else {
            theme.card_bg.opacity(0.0)
        };
        let fg = if is_active {
            theme.text_primary
        } else {
            theme.text_secondary
        };
        let close_hover_bg = theme.surface_hover;
        let close_hover_fg = theme.text_primary;
        let is_different_tab = active_idx != Some(idx);
        let drop_accent = theme.accent;
        let drop_bg = theme.accent_soft;
        let preset_drop_accent = theme.success;
        let preset_drop_bg = theme.success_soft;
        let tab_max_w = if format_badge.is_some() {
            if ultra_compact { 172.0 } else { 214.0 }
        } else if ultra_compact {
            152.0
        } else {
            190.0
        };

        let tab_pill = div()
            .id(("topbar-tab", tab_id))
            .flex()
            .items_center()
            .gap(px(6.0))
            .h(px(28.0))
            .pl(px(9.0))
            .pr(px(5.0))
            .max_w(px(tab_max_w))
            .rounded(px(7.0))
            .bg(bg)
            .border_1()
            .border_color(border)
            .text_color(fg)
            .flex_shrink_0()
            .cursor_pointer()
            .hover(move |s| s.bg(hover_bg).text_color(hover_fg))
            .drag_over::<DraggedChunk>(move |s, _, _, _| {
                if is_different_tab && is_png {
                    s.border_2().border_color(drop_accent).bg(drop_bg)
                } else {
                    s
                }
            })
            .on_drop(cx.listener(move |this, dragged: &DraggedChunk, _window, cx| {
                cx.stop_propagation();
                this.store.update(cx, |store, cx| {
                    if store.active_tab == Some(idx) {
                        store.clear_all_drag_simulations();
                        cx.notify();
                        return;
                    }
                    if store.tabs.get(idx).is_some_and(|t| !t.is_png()) {
                        let lang = store.prefs.lang;
                        let msg = tr(
                            lang,
                            "非 PNG 标签页不支持直接套用 PNG 数据块，请先转为 PNG",
                            "Cannot transfer PNG chunks into a non-PNG tab. Convert it to PNG first",
                        );
                        store.prefs.show_toast(ToastLevel::Warning, msg);
                        cx.notify();
                        return;
                    }
                    if let Err(err) = store.transfer_chunk_to_tab(dragged.chunk_id, idx) {
                        let lang = store.prefs.lang;
                        let msg = match lang {
                            Lang::Zh => format!("无法跨标签套用数据块：{err}"),
                            Lang::En => format!("Could not transfer chunk across tabs: {err}"),
                        };
                        store.prefs.show_toast(ToastLevel::Warning, msg);
                    }
                    cx.notify();
                });
            }))
            .drag_over::<DraggedPresetBlock>(move |s, _, _, _| {
                if is_png {
                    s.border_2()
                        .border_color(preset_drop_accent)
                        .bg(preset_drop_bg)
                } else {
                    s
                }
            })
            .on_drop(cx.listener(
                move |this, dragged: &DraggedPresetBlock, _window, cx| {
                    cx.stop_propagation();
                    this.store.update(cx, |store, cx| {
                        if store.tabs.get(idx).is_some_and(|t| !t.is_png()) {
                            let lang = store.prefs.lang;
                            let msg = tr(
                                lang,
                                "非 PNG 标签页不支持直接套用预设块，请先转为 PNG",
                                "Cannot apply PNG preset blocks to a non-PNG tab. Convert it to PNG first",
                            );
                            store.prefs.show_toast(ToastLevel::Warning, msg);
                            cx.notify();
                            return;
                        }
                        if let Err(err) = store.apply_preset_block_to_tab(idx, dragged.kind, None) {
                            let lang = store.prefs.lang;
                            let msg = match lang {
                                Lang::Zh => format!("无法套用预设块：{err}"),
                                Lang::En => format!("Could not apply preset block: {err}"),
                            };
                            store.prefs.show_toast(ToastLevel::Warning, msg);
                        }
                        cx.notify();
                    });
                },
            ))
            .on_click(cx.listener(move |this, _, window, cx| {
                this.select_tab(idx, window, cx);
            }))
            .child(
                div()
                    .size(px(6.0))
                    .rounded(px(RADIUS_PILL))
                    .bg(dot_color)
                    .flex_shrink_0(),
            )
            .child(
                div()
                    .font(if is_active {
                        ui_font_semibold()
                    } else {
                        ui_font_medium()
                    })
                    .text_xs()
                    .truncate()
                    .min_w_0()
                    .flex_1()
                    .child(title),
            )
            .when_some(format_badge, |el, badge_label| {
                el.child(
                    div()
                        .px(px(4.5))
                        .py(px(1.0))
                        .rounded(px(4.0))
                        .bg(theme.slate_badge_bg)
                        .border_1()
                        .border_color(theme.border_subtle)
                        .font(mono_font())
                        .text_size(px(9.5))
                        .line_height(px(12.0))
                        .text_color(theme.slate_badge_fg)
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(badge_label),
                )
            })
            .child({
                let close_group = SharedString::from(format!("topbar-tab-close-{tab_id}"));
                div()
                    .id(("topbar-tab-close", tab_id))
                    .group(close_group.clone())
                    .flex()
                    .items_center()
                    .justify_center()
                    .size(px(16.0))
                    .rounded(px(4.0))
                    .flex_shrink_0()
                    .cursor_pointer()
                    .hover(move |s| s.bg(close_hover_bg))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| {
                        cx.stop_propagation();
                    })
                    .on_click(cx.listener(move |this, _, window, cx| {
                        cx.stop_propagation();
                        this.close_tab(idx, window, cx);
                    }))
                    .child(
                        icon(IconName::X, 10.5, theme.text_muted)
                            .group_hover(close_group, move |s| s.text_color(close_hover_fg)),
                    )
            });

        tab_strip = tab_strip.child(tab_pill);
    }

    // Crisp `+` button opening Welcome Gallery (or opening file picker when no tabs exist)
    let add_active = show_welcome && has_tabs;
    let add_bg = if add_active {
        theme.accent_soft
    } else {
        theme.card_bg.opacity(0.0)
    };
    let add_border = if add_active {
        theme.accent_border
    } else {
        theme.card_bg.opacity(0.0)
    };
    let add_fg = if add_active {
        theme.accent
    } else {
        theme.text_secondary
    };
    let add_hover_bg = if add_active {
        theme.accent_soft
    } else {
        theme.subcard_bg
    };
    let add_hover_fg = if add_active {
        theme.accent
    } else {
        theme.text_primary
    };
    let add_tip: SharedString = tr(lang, "打开示例画廊", "Open Sample Gallery").into();
    let tip_theme = theme;

    let add_tab_btn = div()
        .id("topbar-add-tab")
        .flex()
        .items_center()
        .justify_center()
        .size(px(28.0))
        .rounded(px(7.0))
        .bg(add_bg)
        .border_1()
        .border_color(add_border)
        .text_color(add_fg)
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(add_hover_bg).text_color(add_hover_fg))
        .tooltip(move |_window, cx| build_studio_tooltip(add_tip.clone(), None, &tip_theme, cx))
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _, window, _| {
                window.focus(&this.focus_handle);
            }),
        )
        .on_click(cx.listener(|this, _, window, cx| {
            let any_tabs = !this.store.read(cx).tabs.is_empty();
            if any_tabs {
                this.toggle_welcome_overlay(window, cx);
            } else {
                this.open_file_dialog(cx);
            }
        }))
        .child(render_titlebar_glyph(TitlebarGlyph::Plus));

    // --- Flexible Draggable Center Spacer (HTCAPTION) ---
    let center_drag_spacer = div()
        .id("topbar-center-drag-spacer")
        .flex_1()
        .min_w(px(20.0))
        .h_full()
        .window_control_area(WindowControlArea::Drag);

    let mut left_zone = div()
        .flex()
        .items_center()
        .gap(px(4.0))
        .flex_1()
        .min_w_0()
        .h_full();
    if has_tab_items {
        left_zone = left_zone.child(tab_strip);
    }
    left_zone = left_zone.child(add_tab_btn).child(center_drag_spacer);

    // --- Right Zone: Quiet Open, Sky-Blue Export/Save, Compact Lang, Theme Toggle ---
    let open_group: SharedString = "topbar-open-group".into();
    let open_hover_bg = theme.subcard_bg;
    let open_hover_fg = theme.text_primary;
    let open_tip: SharedString = tr(
        lang,
        "打开本地图片（PNG / JPG / WebP / BMP / GIF / TIFF）",
        "Open local images (PNG / JPG / WebP / BMP / GIF / TIFF)",
    )
    .into();
    let open_btn = div()
        .id("topbar-open")
        .group(open_group.clone())
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.5))
        .h(px(28.0))
        .px(px(10.0))
        .rounded(px(7.0))
        .bg(theme.card_bg.opacity(0.0))
        .text_color(theme.text_secondary)
        .font(ui_font_medium())
        .text_xs()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(open_hover_bg).text_color(open_hover_fg))
        .tooltip(move |_window, cx| {
            build_studio_tooltip(open_tip.clone(), Some("Ctrl+O"), &tip_theme, cx)
        })
        .on_click(cx.listener(|this, _, _window, cx| {
            this.open_file_dialog(cx);
        }))
        .child(
            icon(IconName::FolderOpen, 14.0, theme.text_secondary)
                .group_hover(open_group, move |s| s.text_color(open_hover_fg)),
        )
        .child(tr(lang, "打开", "Open"));

    let (save_icon, save_label, save_tip): (IconName, &'static str, SharedString) =
        if has_tabs && active_is_non_png {
            let tip = match lang {
                Lang::Zh => format!("将当前 {active_non_png_fmt} 图像无损转换为可编辑 PNG 标签页"),
                Lang::En => {
                    format!("Convert this {active_non_png_fmt} image to an editable lossless PNG tab")
                }
            };
            (
                IconName::RefreshCw,
                tr(lang, "转为 PNG", "Convert to PNG"),
                SharedString::from(tip),
            )
        } else {
            let label = if active_has_direct_path {
                tr(lang, "保存", "Save")
            } else {
                tr(lang, "导出", "Export")
            };
            let tip = tr(
                lang,
                "保存或导出当前 PNG（Shift 点击另存为）",
                "Save or export PNG (Shift+Click for Save As)",
            )
            .into();
            (IconName::Download, label, tip)
        };
    let save_hover_bg = theme.accent_hover;
    let mut save_btn = div()
        .id("topbar-save")
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.5))
        .h(px(28.0))
        .px(px(12.0))
        .rounded(px(7.0))
        .bg(theme.accent)
        .text_color(theme.text_on_accent)
        .font(ui_font_semibold())
        .text_xs()
        .whitespace_nowrap()
        .flex_shrink_0()
        .child(icon(save_icon, 14.0, theme.text_on_accent))
        .child(save_label);

    if has_tabs {
        save_btn = save_btn
            .cursor_pointer()
            .hover(move |s| s.bg(save_hover_bg))
            .tooltip(move |_window, cx| {
                build_studio_tooltip(save_tip.clone(), Some("Ctrl+S"), &tip_theme, cx)
            })
            .on_click(cx.listener(move |this, ev: &ClickEvent, _window, cx| {
                if active_is_non_png {
                    this.convert_active_tab_to_png(cx);
                } else {
                    let save_as = ev.modifiers().shift;
                    this.save_active_tab(save_as, cx);
                }
            }));
    } else {
        save_btn = save_btn.opacity(0.42).cursor_not_allowed();
    }

    let lang_hover_bg = theme.subcard_bg;
    let lang_hover_fg = theme.text_primary;
    let lang_tip: SharedString =
        tr(lang, "切换界面语言（中文 / English）", "Switch language (ZH / EN)").into();
    let lang_btn = div()
        .id("topbar-lang")
        .flex()
        .items_center()
        .justify_center()
        .size(px(28.0))
        .rounded(px(7.0))
        .bg(theme.card_bg.opacity(0.0))
        .text_color(theme.text_secondary)
        .font(ui_font_medium())
        .text_xs()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(lang_hover_bg).text_color(lang_hover_fg))
        .tooltip(move |_window, cx| build_studio_tooltip(lang_tip.clone(), None, &tip_theme, cx))
        .on_click(cx.listener(|this, _, window, cx| {
            this.toggle_lang(window, cx);
        }))
        .child(lang.short_code());

    let (theme_icon, theme_tip_text) = match theme_mode {
        ThemeMode::Light => (
            IconName::Moon,
            tr(lang, "切换深色外观", "Switch to Dark theme"),
        ),
        ThemeMode::Dark => (
            IconName::Sun,
            tr(lang, "切换浅色外观", "Switch to Light theme"),
        ),
    };
    let theme_group: SharedString = "topbar-theme-group".into();
    let theme_hover_bg = theme.subcard_bg;
    let theme_hover_fg = theme.text_primary;
    let theme_tip: SharedString = theme_tip_text.into();
    let theme_btn = div()
        .id("topbar-theme")
        .group(theme_group.clone())
        .flex()
        .items_center()
        .justify_center()
        .size(px(28.0))
        .rounded(px(7.0))
        .bg(theme.card_bg.opacity(0.0))
        .text_color(theme.text_secondary)
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(theme_hover_bg))
        .tooltip(move |_window, cx| build_studio_tooltip(theme_tip.clone(), None, &tip_theme, cx))
        .on_click(cx.listener(|this, _, window, cx| {
            this.toggle_theme(window, cx);
        }))
        .child(
            icon(theme_icon, 15.0, theme.text_secondary)
                .group_hover(theme_group, move |s| s.text_color(theme_hover_fg)),
        );

    let right_zone = div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .flex_shrink_0()
        .on_mouse_down(
            MouseButton::Left,
            cx.listener(|this, _, window, _| {
                window.focus(&this.focus_handle);
            }),
        )
        .when(has_tabs && !show_welcome, |bar| {
            bar.child(
                crate::components::compact_button_with_icon(
                    "topbar-scan-codes",
                    IconName::Scan,
                    tr(lang, "扫码", "Scan codes"),
                    crate::components::ButtonVariant::SoftAccent,
                    false,
                    &theme,
                )
                .tooltip(move |_, cx| {
                    build_studio_tooltip(
                        tr(lang, "识别二维码和条形码 · 深度扫描 · 修复二维码", "QR and barcode reader · Deep scan · Repair QR"),
                        None,
                        &tip_theme,
                        cx,
                    )
                })
                .on_click(cx.listener(|this, _, _, cx| this.open_codes(cx))),
            )
        })
        .child(open_btn)
        .child(save_btn)
        .child(lang_btn)
        .child(theme_btn);

    let window_controls_divider = div()
        .flex()
        .items_center()
        .justify_center()
        .px(px(6.0))
        .h_full()
        .flex_shrink_0()
        .window_control_area(WindowControlArea::Drag)
        .child(hairline_vdivider(&theme));

    let window_controls = render_window_controls(is_maximized, &theme);

    // --- Outer 42px Flat V2 Custom Draggable Titlebar ---
    div()
        .flex()
        .items_center()
        .w_full()
        .h(px(42.0))
        .bg(theme.card_bg)
        .border_b_1()
        .border_color(theme.border)
        .flex_shrink_0()
        .child(brand_drag_zone)
        .child(brand_divider_drag)
        .child(left_zone)
        .child(right_zone)
        .child(window_controls_divider)
        .child(window_controls)
}
