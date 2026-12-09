use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};

use gpui::prelude::*;
use gpui::{
    App, BorderStyle, Bounds, Corners, Edges, ElementId, EmptyView, Hsla, MouseButton,
    MouseDownEvent, Pixels, SharedString, Window, bounds, canvas, div, point, px, quad, size,
};

use crate::theme::{RADIUS_PILL, ThemeColors, mono_font, ui_font_medium};

static NEXT_SLIDER_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_slider_id() -> u64 {
    NEXT_SLIDER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Internal drag payload carrying the active slider's unique ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SliderDragToken(u64);

const THUMB_PAD_X: f32 = 9.0;

fn ratio_from_x(x: Pixels, track_bounds: Bounds<Pixels>) -> f32 {
    let ox = f32::from(track_bounds.origin.x) + THUMB_PAD_X;
    let usable_w = (f32::from(track_bounds.size.width) - THUMB_PAD_X * 2.0).max(1.0);
    ((f32::from(x) - ox) / usable_w).clamp(0.0, 1.0)
}

fn snap_value(min: f32, max: f32, step: Option<f32>, ratio: f32) -> f32 {
    let raw = min + (max - min) * ratio.clamp(0.0, 1.0);
    let snapped = if let Some(s) = step {
        if s > 0.0 {
            min + ((raw - min) / s).round() * s
        } else {
            raw
        }
    } else {
        raw
    };
    snapped.clamp(min.min(max), min.max(max))
}

fn paint_slider_track(
    track_bounds: Bounds<Pixels>,
    ratio: f32,
    active: bool,
    disabled: bool,
    accent: Hsla,
    theme: ThemeColors,
    window: &mut Window,
) {
    let ratio = ratio.clamp(0.0, 1.0);
    let ox = f32::from(track_bounds.origin.x);
    let oy = f32::from(track_bounds.origin.y);
    let w = f32::from(track_bounds.size.width);
    let h = f32::from(track_bounds.size.height);

    let left_x = ox + THUMB_PAD_X;
    let usable_w = (w - THUMB_PAD_X * 2.0).max(1.0);
    let cy = oy + h * 0.5;
    let track_h = 6.0f32;
    let track_top = cy - track_h * 0.5;
    let effective_accent = if disabled {
        theme.text_muted.opacity(0.45)
    } else {
        accent
    };

    // Base rounded track
    window.paint_quad(quad(
        bounds(
            point(px(left_x), px(track_top)),
            size(px(usable_w), px(track_h)),
        ),
        Corners::all(px(track_h * 0.5)),
        theme.track_bg,
        Edges::all(px(0.0)),
        gpui::transparent_black(),
        BorderStyle::Solid,
    ));

    // Active filled bar
    let fill_w = (usable_w * ratio).max(if ratio > 0.0 { track_h } else { 0.0 });
    if fill_w > 0.5 {
        window.paint_quad(quad(
            bounds(
                point(px(left_x), px(track_top)),
                size(px(fill_w), px(track_h)),
            ),
            Corners::all(px(track_h * 0.5)),
            effective_accent,
            Edges::all(px(0.0)),
            gpui::transparent_black(),
            BorderStyle::Solid,
        ));
    }

    let thumb_cx = left_x + usable_w * ratio;

    // Subtle focus/hover halo when active
    if active && !disabled {
        let halo_d = 24.0f32;
        window.paint_quad(quad(
            bounds(
                point(px(thumb_cx - halo_d * 0.5), px(cy - halo_d * 0.5)),
                size(px(halo_d), px(halo_d)),
            ),
            Corners::all(px(halo_d * 0.5)),
            effective_accent.opacity(0.20),
            Edges::all(px(0.0)),
            gpui::transparent_black(),
            BorderStyle::Solid,
        ));
    }

    // Circular thumb with crisp accent border
    let thumb_d = if active && !disabled { 18.0f32 } else { 15.0f32 };
    window.paint_quad(quad(
        bounds(
            point(px(thumb_cx - thumb_d * 0.5), px(cy - thumb_d * 0.5)),
            size(px(thumb_d), px(thumb_d)),
        ),
        Corners::all(px(thumb_d * 0.5)),
        theme.thumb_bg,
        Edges::all(px(2.0)),
        effective_accent,
        BorderStyle::Solid,
    ));
}

/// Lightweight handle stored inside a parent view when rendering inline sliders without child `Entity`s.
#[derive(Clone)]
pub struct InlineSliderState {
    id: u64,
    bounds: Rc<Cell<Bounds<Pixels>>>,
    dragging: Rc<Cell<bool>>,
    latest_value: Rc<Cell<f32>>,
}

impl Default for InlineSliderState {
    fn default() -> Self {
        Self::new()
    }
}

impl InlineSliderState {
    pub fn new() -> Self {
        Self {
            id: alloc_slider_id(),
            bounds: Rc::new(Cell::new(Bounds::default())),
            dragging: Rc::new(Cell::new(false)),
            latest_value: Rc::new(Cell::new(0.0)),
        }
    }
}

/// Renders an inline Bento slider directly inside any parent view's `render()` method,
/// supporting click-to-jump, global drag scrubbing, live `on_change`, and single `on_commit` on release.
#[allow(clippy::too_many_arguments)]
pub fn render_inline_slider(
    id: impl Into<ElementId>,
    state: &InlineSliderState,
    label: impl Into<SharedString>,
    value_label: impl Into<SharedString>,
    min: f32,
    max: f32,
    step: Option<f32>,
    value: f32,
    accent: Option<Hsla>,
    theme: &ThemeColors,
    on_change: impl Fn(f32, &mut Window, &mut App) + 'static,
    on_commit: impl Fn(f32, &mut Window, &mut App) + 'static,
) -> impl IntoElement {
    let theme_copy = *theme;
    let accent_col = accent.unwrap_or(theme.accent);
    let span = max - min;
    let ratio = if span.abs() <= f32::EPSILON {
        0.0
    } else {
        ((value - min) / span).clamp(0.0, 1.0)
    };
    state.latest_value.set(value);

    let slider_id = state.id;
    let drag_token = SliderDragToken(slider_id);
    let on_change = Rc::new(on_change);
    let on_commit = Rc::new(on_commit);

    let bounds_prepaint = state.bounds.clone();
    let bounds_down = state.bounds.clone();
    let bounds_drag = state.bounds.clone();
    let dragging_down = state.dragging.clone();
    let dragging_drag = state.dragging.clone();
    let dragging_up = state.dragging.clone();
    let dragging_up_out = state.dragging.clone();
    let latest_down = state.latest_value.clone();
    let latest_drag = state.latest_value.clone();
    let latest_up = state.latest_value.clone();
    let latest_up_out = state.latest_value.clone();
    let change_down = on_change.clone();
    let change_drag = on_change;
    let commit_up = on_commit.clone();
    let commit_up_out = on_commit;
    let is_dragging = state.dragging.get();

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
                .gap(px(8.0))
                .w_full()
                .child(
                    div()
                        .font(ui_font_medium())
                        .text_xs()
                        .text_color(theme.text_secondary)
                        .truncate()
                        .child(label.into()),
                )
                .child(
                    div()
                        .px(px(8.0))
                        .py(px(2.0))
                        .rounded(px(RADIUS_PILL))
                        .bg(if is_dragging {
                            accent_col.opacity(if theme.is_dark { 0.25 } else { 0.14 })
                        } else {
                            theme.subcard_bg
                        })
                        .border_1()
                        .border_color(if is_dragging {
                            accent_col.opacity(0.35)
                        } else {
                            theme.border_subtle
                        })
                        .font(mono_font())
                        .text_xs()
                        .text_color(if is_dragging {
                            accent_col
                        } else {
                            theme.text_primary
                        })
                        .whitespace_nowrap()
                        .flex_shrink_0()
                        .child(value_label.into()),
                ),
        )
        .child(
            div()
                .id(id.into())
                .relative()
                .w_full()
                .h(px(26.0))
                .cursor_pointer()
                .on_mouse_down(MouseButton::Left, move |ev: &MouseDownEvent, window, cx| {
                    dragging_down.set(true);
                    let b = bounds_down.get();
                    if f32::from(b.size.width) > 1.0 {
                        let r = ratio_from_x(ev.position.x, b);
                        let next = snap_value(min, max, step, r);
                        latest_down.set(next);
                        change_down(next, window, cx);
                    }
                })
                .on_drag(drag_token, |_, _, _, cx| cx.new(|_| EmptyView))
                .on_drag_move::<SliderDragToken>(move |ev, window, cx| {
                    if ev.drag(cx).0 != slider_id {
                        return;
                    }
                    bounds_drag.set(ev.bounds);
                    dragging_drag.set(true);
                    let r = ratio_from_x(ev.event.position.x, ev.bounds);
                    let next = snap_value(min, max, step, r);
                    latest_drag.set(next);
                    change_drag(next, window, cx);
                })
                .on_mouse_up(MouseButton::Left, move |_ev, window, cx| {
                    if dragging_up.replace(false) {
                        commit_up(latest_up.get(), window, cx);
                    }
                })
                .on_mouse_up_out(MouseButton::Left, move |_ev, window, cx| {
                    if dragging_up_out.replace(false) {
                        commit_up_out(latest_up_out.get(), window, cx);
                    }
                })
                .child(
                    canvas(
                        move |b: Bounds<Pixels>, _window, _cx| {
                            bounds_prepaint.set(b);
                        },
                        move |b, _, window, _| {
                            paint_slider_track(
                                b,
                                ratio,
                                is_dragging,
                                false,
                                accent_col,
                                theme_copy,
                                window,
                            );
                        },
                    )
                    .size_full(),
                ),
        )
}
