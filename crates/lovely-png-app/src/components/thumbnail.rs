use std::sync::Arc;

use gpui::prelude::*;
use gpui::{
    Bounds, Div, ElementId, Hsla, ObjectFit, Pixels, RenderImage, SharedString, Stateful, bounds,
    canvas, div, fill, img, point, px, size,
};
use image::{Frame, RgbaImage};
use lovely_png_core::{ChunkType, RgbaImageBuffer};
use smallvec::SmallVec;

use crate::components::bento::{chunk_tag_pill_subtle, pill_badge};
use crate::i18n::{Lang, tr};
use crate::theme::{
    GAP_MICRO, GAP_TIGHT, RADIUS_SUBCARD, ThemeColors, ui_font_medium, ui_font_semibold,
};

/// Converts an RGBA8 `RgbaImageBuffer` into a GPUI `Arc<RenderImage>`.
///
/// GPUI 0.2.2 on Windows D3D11 expects **straight-alpha BGRA** (`DXGI_FORMAT_B8G8R8A8_UNORM`)
/// packed inside `image::RgbaImage`.
pub fn rgba_to_render_image(buf: &RgbaImageBuffer) -> Arc<RenderImage> {
    if buf.width == 0 || buf.height == 0 || buf.pixels.len() < 4 {
        let fallback = RgbaImage::from_raw(1, 1, vec![0, 0, 0, 0]).expect("1x1 fallback");
        return Arc::new(RenderImage::new(SmallVec::from_elem(
            Frame::new(fallback),
            1,
        )));
    }

    let bgra = buf.to_bgra_bytes();
    let img_buf = RgbaImage::from_raw(buf.width, buf.height, bgra).unwrap_or_else(|| {
        RgbaImage::from_raw(1, 1, vec![0, 0, 0, 0]).expect("1x1 fallback")
    });
    let frame = Frame::new(img_buf);
    Arc::new(RenderImage::new(SmallVec::from_elem(frame, 1)))
}

/// Fast, clean aspect-preserving downscaler for Easy Mode mini before/after thumbnails.
///
/// Uses area/box sampling in premultiplied alpha space so transparent edges stay crisp
/// without dark border halos.
pub fn make_preview_thumbnail(buf: &RgbaImageBuffer, max_dim: u32) -> RgbaImageBuffer {
    let max_dim = max_dim.max(1);
    if buf.width == 0 || buf.height == 0 {
        return RgbaImageBuffer::new_transparent(1, 1);
    }
    if buf.width <= max_dim && buf.height <= max_dim {
        return buf.clone();
    }

    let src_w = buf.width as f32;
    let src_h = buf.height as f32;
    let scale = (max_dim as f32 / src_w).min(max_dim as f32 / src_h);
    let dst_w = ((src_w * scale).round() as u32).clamp(1, max_dim);
    let dst_h = ((src_h * scale).round() as u32).clamp(1, max_dim);

    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    let x_ratio = src_w / (dst_w as f32);
    let y_ratio = src_h / (dst_h as f32);
    let sw = buf.width as usize;

    for dy in 0..dst_h {
        let sy0 = ((dy as f32) * y_ratio).floor() as u32;
        let sy1 = (((dy + 1) as f32) * y_ratio).ceil() as u32;
        let sy1 = sy1.clamp(sy0 + 1, buf.height);

        for dx in 0..dst_w {
            let sx0 = ((dx as f32) * x_ratio).floor() as u32;
            let sx1 = (((dx + 1) as f32) * x_ratio).ceil() as u32;
            let sx1 = sx1.clamp(sx0 + 1, buf.width);

            let mut sum_r = 0.0f32;
            let mut sum_g = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_a = 0.0f32;
            let mut count = 0.0f32;

            // Sample up to 4x4 grid inside large source boxes so huge 4K images downscale fast.
            let step_y = ((sy1 - sy0) / 4).max(1);
            let step_x = ((sx1 - sx0) / 4).max(1);

            let mut sy = sy0;
            while sy < sy1 {
                let row_off = (sy as usize) * sw;
                let mut sx = sx0;
                while sx < sx1 {
                    let i = (row_off + (sx as usize)) * 4;
                    if i + 3 < buf.pixels.len() {
                        let a = (buf.pixels[i + 3] as f32) / 255.0;
                        sum_r += (buf.pixels[i] as f32) * a;
                        sum_g += (buf.pixels[i + 1] as f32) * a;
                        sum_b += (buf.pixels[i + 2] as f32) * a;
                        sum_a += a;
                        count += 1.0;
                    }
                    sx += step_x;
                }
                sy += step_y;
            }

            let dst_idx = ((dy as usize) * (dst_w as usize) + (dx as usize)) * 4;
            if count > 0.0 {
                let avg_a = (sum_a / count).clamp(0.0, 1.0);
                if sum_a > 1e-5 {
                    out[dst_idx] = (sum_r / sum_a).round().clamp(0.0, 255.0) as u8;
                    out[dst_idx + 1] = (sum_g / sum_a).round().clamp(0.0, 255.0) as u8;
                    out[dst_idx + 2] = (sum_b / sum_a).round().clamp(0.0, 255.0) as u8;
                }
                out[dst_idx + 3] = (avg_a * 255.0).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbaImageBuffer {
        width: dst_w,
        height: dst_h,
        pixels: out,
    }
}

/// Renders a crisp rounded thumbnail tile over a transparency checkerboard backdrop.
pub fn render_checker_thumbnail(
    id: impl Into<ElementId>,
    image: Option<Arc<RenderImage>>,
    width: f32,
    height: f32,
    theme: &ThemeColors,
) -> Div {
    let checker_light = theme.checker_light;
    let checker_dark = theme.checker_dark;
    let img_id = id.into();

    div()
        .relative()
        .w(px(width))
        .h(px(height))
        .rounded(px(8.0))
        .overflow_hidden()
        .border_1()
        .border_color(theme.border)
        .bg(checker_light)
        .flex_shrink_0()
        .child(
            canvas(
                |_bounds: Bounds<Pixels>, _window, _cx| (),
                move |tile_bounds, _, window, _| {
                    window.paint_quad(fill(tile_bounds, checker_light));
                    let cell = 7.0f32;
                    let w = f32::from(tile_bounds.size.width);
                    let h = f32::from(tile_bounds.size.height);
                    let ox = f32::from(tile_bounds.origin.x);
                    let oy = f32::from(tile_bounds.origin.y);
                    let cols = (w / cell).ceil() as usize;
                    let rows = (h / cell).ceil() as usize;
                    for r in 0..rows {
                        for c in 0..cols {
                            if (r + c) % 2 == 1 {
                                let x = ox + (c as f32) * cell;
                                let y = oy + (r as f32) * cell;
                                let cw = cell.min((ox + w) - x).max(0.0);
                                let ch = cell.min((oy + h) - y).max(0.0);
                                if cw > 0.0 && ch > 0.0 {
                                    window.paint_quad(fill(
                                        bounds(point(px(x), px(y)), size(px(cw), px(ch))),
                                        checker_dark,
                                    ));
                                }
                            }
                        }
                    }
                },
            )
            .absolute()
            .inset_0(),
        )
        .when_some(image, |el, render_img| {
            el.child(
                div()
                    .absolute()
                    .inset_0()
                    .p(px(3.0))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        img(render_img)
                            .id(img_id)
                            .size_full()
                            .object_fit(ObjectFit::Contain),
                    ),
            )
        })
}

/// Interactive Easy Mode Bento card displaying side-by-side mini "改前 / Before" vs "改后 / After"
/// effect thumbnails, plain-language label, and optional subtle technical chunk code pill.
///
/// Attach `.on_hover(...)` for live canvas hover-preview and `.on_click(...)` to apply!
#[allow(clippy::too_many_arguments)]
pub fn mini_before_after_card(
    id: impl Into<ElementId>,
    title: impl Into<SharedString>,
    subtitle: impl Into<SharedString>,
    before_img: Option<Arc<RenderImage>>,
    after_img: Option<Arc<RenderImage>>,
    tech_chunk: Option<ChunkType>,
    show_tech_tag: bool,
    status_badge: Option<(SharedString, Hsla, Hsla)>,
    lang: Lang,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let elem_id = id.into();
    let img_prefix: SharedString = format!("{elem_id:?}").into();
    let title_str: SharedString = title.into();
    let subtitle_str: SharedString = subtitle.into();
    let has_subtitle = !subtitle_str.is_empty();
    let hover_border = theme.accent_border;
    let hover_bg = theme.surface_hover;

    div()
        .id(elem_id.clone())
        .flex()
        .flex_col()
        .gap(px(GAP_TIGHT))
        .p(px(12.0))
        .rounded(px(RADIUS_SUBCARD))
        .bg(theme.subcard_bg)
        .border_1()
        .border_color(theme.border)
        .cursor_pointer()
        .hover(move |s| s.border_color(hover_border).bg(hover_bg))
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
                        .flex_1()
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_xs()
                                .text_color(theme.text_primary)
                                .truncate()
                                .child(title_str.clone()),
                        )
                        .when(show_tech_tag, |el| {
                            el.when_some(tech_chunk, |el, ct| {
                                el.child(chunk_tag_pill_subtle(&ct, theme))
                            })
                        }),
                )
                .when_some(status_badge, |el, (txt, bg, fg)| {
                    el.child(pill_badge(txt, bg, fg))
                }),
        )
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap(px(GAP_TIGHT))
                .w_full()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(GAP_MICRO))
                        .flex_1()
                        .child(render_checker_thumbnail(
                            (img_prefix.clone(), 0usize),
                            before_img,
                            92.0,
                            62.0,
                            theme,
                        ))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_xs()
                                .text_color(theme.text_muted)
                                .child(tr(lang, "改前", "Before")),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .size(px(22.0))
                        .rounded(px(999.0))
                        .bg(theme.card_bg)
                        .border_1()
                        .border_color(theme.border)
                        .text_xs()
                        .text_color(theme.accent)
                        .flex_shrink_0()
                        .child("→"),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .items_center()
                        .gap(px(GAP_MICRO))
                        .flex_1()
                        .child(render_checker_thumbnail(
                            (img_prefix, 1usize),
                            after_img,
                            92.0,
                            62.0,
                            theme,
                        ))
                        .child(
                            div()
                                .font(ui_font_medium())
                                .text_xs()
                                .text_color(theme.accent)
                                .child(tr(lang, "改后", "After")),
                        ),
                ),
        )
        .when(has_subtitle, |el| {
            el.child(
                div()
                    .text_xs()
                    .line_height(px(16.0))
                    .text_color(theme.text_secondary)
                    .child(subtitle_str),
            )
        })
}
