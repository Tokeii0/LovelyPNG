use gpui::prelude::*;
use gpui::{Div, FontWeight, Hsla, SharedString, div, px};
use lovely_png_core::ChunkType;

use crate::theme::{
    GAP_MICRO, GAP_TIGHT, RADIUS_PILL, ThemeColors, mono_font, ui_font_medium,
};

/// Crisp 1px horizontal divider inside a panel or drawer.
pub fn bento_divider(theme: &ThemeColors) -> Div {
    div().w_full().h(px(1.0)).bg(theme.border_subtle)
}

/// Crisp 1px vertical divider for horizontal toolbars.
pub fn bento_vdivider(theme: &ThemeColors) -> Div {
    div().w(px(1.0)).h(px(18.0)).bg(theme.border)
}

/// Rounded status or tag pill badge.
pub fn pill_badge(text: impl Into<SharedString>, bg: Hsla, fg: Hsla) -> Div {
    div()
        .flex()
        .items_center()
        .justify_center()
        .px(px(9.0))
        .py(px(2.5))
        .rounded(px(RADIUS_PILL))
        .bg(bg)
        .text_color(fg)
        .font(ui_font_medium())
        .text_xs()
        .line_height(px(15.0))
        .whitespace_nowrap()
        .flex_shrink_0()
        .child(text.into())
}

/// Crisp circular status indicator dot.
pub fn status_dot(color: Hsla) -> Div {
    div()
        .size(px(7.0))
        .rounded(px(RADIUS_PILL))
        .bg(color)
        .flex_shrink_0()
}

/// Prominent monospaced 4-byte PNG chunk tag pill (e.g. `IHDR`, `gAMA`, `iTXt`) for Expert Mode or card headers.
pub fn chunk_tag_pill(chunk_type: &ChunkType, theme: &ThemeColors) -> Div {
    let (bg, fg) = theme.category_colors(chunk_type.category());
    div()
        .flex()
        .items_center()
        .justify_center()
        .px(px(7.0))
        .py(px(2.0))
        .rounded(px(6.0))
        .bg(bg)
        .border_1()
        .border_color(fg.opacity(if theme.is_dark { 0.35 } else { 0.22 }))
        .font(mono_font())
        .font_weight(FontWeight::SEMIBOLD)
        .text_xs()
        .line_height(px(15.0))
        .text_color(fg)
        .whitespace_nowrap()
        .flex_shrink_0()
        .child(chunk_type.display_string())
}

/// Subtle monospaced 4-byte chunk code pill designed for Easy Mode when "Show technical chunk tags" is enabled.
pub fn chunk_tag_pill_subtle(chunk_type: &ChunkType, theme: &ThemeColors) -> Div {
    div()
        .flex()
        .items_center()
        .justify_center()
        .px(px(6.0))
        .py(px(1.5))
        .rounded(px(5.0))
        .bg(theme.slate_badge_bg)
        .border_1()
        .border_color(theme.border)
        .font(mono_font())
        .font_weight(FontWeight::MEDIUM)
        .text_xs()
        .line_height(px(14.0))
        .text_color(theme.text_muted)
        .whitespace_nowrap()
        .flex_shrink_0()
        .child(chunk_type.display_string())
}

/// Clean two-column key/value row for metadata, properties, and quick diagnostics.
pub fn key_value_row(
    label: impl Into<SharedString>,
    value: impl Into<SharedString>,
    theme: &ThemeColors,
) -> Div {
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(GAP_TIGHT))
        .w_full()
        .child(
            div()
                .text_xs()
                .text_color(theme.text_secondary)
                .whitespace_nowrap()
                .child(label.into()),
        )
        .child(
            div()
                .font(ui_font_medium())
                .text_xs()
                .text_color(theme.text_primary)
                .truncate()
                .child(value.into()),
        )
}

/// Flat hairline-separated section inside the V2 single-focus side drawer (zero nested cards).
pub fn drawer_section(theme: &ThemeColors) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .px(px(16.0))
        .py(px(14.0))
        .border_b_1()
        .border_color(theme.border)
        .w_full()
        .min_w_0()
}

/// Final flat section inside the V2 single-focus side drawer (same padding, no bottom border).
pub fn drawer_section_last() -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(10.0))
        .px(px(16.0))
        .py(px(14.0))
        .w_full()
        .min_w_0()
}

/// Calm 12px `font_medium` secondary drawer section header paired with optional quiet mono metadata.
pub fn drawer_section_header(
    title: impl Into<SharedString>,
    right_meta: Option<SharedString>,
    theme: &ThemeColors,
) -> Div {
    let meta = right_meta.filter(|m| !m.is_empty());
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap(px(GAP_TIGHT))
        .w_full()
        .min_w_0()
        .child(
            div()
                .font(ui_font_medium())
                .text_size(px(12.0))
                .line_height(px(16.0))
                .text_color(theme.text_secondary)
                .min_w_0()
                .truncate()
                .child(title.into()),
        )
        .when_some(meta, |el, text| {
            el.child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .line_height(px(15.0))
                    .text_color(theme.text_muted)
                    .whitespace_nowrap()
                    .flex_shrink_0()
                    .child(text),
            )
        })
}

/// Rounded floating canvas toolbar container with hairline border and soft elevation shadow.
pub fn floating_pill_bar(theme: &ThemeColors) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(GAP_MICRO))
        .px(px(8.0))
        .py(px(5.0))
        .rounded(px(14.0))
        .bg(theme.card_bg)
        .border_1()
        .border_color(theme.border)
        .shadow(theme.floating_shadow())
}
