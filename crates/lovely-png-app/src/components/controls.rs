use gpui::prelude::*;
use gpui::{Div, ElementId, Hsla, SharedString, Stateful, div, px, rgb};

use crate::components::icons::{IconName, icon};
use crate::theme::{
    GAP_MICRO, RADIUS_BUTTON, RADIUS_PILL, ThemeColors, ui_font_medium, ui_font_semibold,
};

/// Semantic visual variants for Bento rounded buttons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ButtonVariant {
    Primary,
    Secondary,
    SoftAccent,
    Ghost,
    Danger,
    Success,
}

fn button_palette(
    variant: ButtonVariant,
    active: bool,
    theme: &ThemeColors,
) -> (Hsla, Hsla, Hsla, Hsla) {
    // Returns (bg, hover_bg, fg, border)
    match variant {
        ButtonVariant::Primary => {
            let bg = if active {
                theme.accent_hover
            } else {
                theme.accent
            };
            (bg, theme.accent_hover, theme.text_on_accent, bg)
        }
        ButtonVariant::Secondary => {
            if active {
                (
                    theme.accent_soft,
                    theme.accent_soft,
                    theme.accent,
                    theme.accent_border,
                )
            } else {
                (
                    theme.card_bg,
                    theme.surface_hover,
                    theme.text_primary,
                    theme.border,
                )
            }
        }
        ButtonVariant::SoftAccent => {
            if active {
                (
                    theme.accent,
                    theme.accent_hover,
                    theme.text_on_accent,
                    theme.accent,
                )
            } else {
                (
                    theme.accent_soft,
                    theme.accent.opacity(if theme.is_dark { 0.28 } else { 0.16 }),
                    theme.accent,
                    theme.accent_border,
                )
            }
        }
        ButtonVariant::Ghost => {
            if active {
                (
                    theme.accent_soft,
                    theme.accent_soft,
                    theme.accent,
                    theme.accent_border.opacity(0.6),
                )
            } else {
                (
                    theme.card_bg.opacity(0.0),
                    theme.surface_hover,
                    theme.text_secondary,
                    theme.border.opacity(0.0),
                )
            }
        }
        ButtonVariant::Danger => {
            if active {
                (
                    theme.danger,
                    theme.danger.opacity(0.88),
                    theme.text_on_accent,
                    theme.danger,
                )
            } else {
                (
                    theme.danger_soft,
                    theme.danger.opacity(if theme.is_dark { 0.30 } else { 0.16 }),
                    theme.danger,
                    theme.danger.opacity(0.28),
                )
            }
        }
        ButtonVariant::Success => {
            if active {
                (
                    theme.success,
                    theme.success.opacity(0.90),
                    theme.text_on_accent,
                    theme.success,
                )
            } else {
                (
                    theme.success_soft,
                    theme.success.opacity(if theme.is_dark { 0.30 } else { 0.16 }),
                    theme.success,
                    theme.success.opacity(0.28),
                )
            }
        }
    }
}

/// Standard 10px-rounded Bento button with crisp hover state and pointer cursor.
pub fn rounded_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    variant: ButtonVariant,
    active: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let (bg, hover_bg, fg, border) = button_palette(variant, active, theme);

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .h(px(34.0))
        .px(px(13.0))
        .rounded(px(RADIUS_BUTTON))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .font(ui_font_medium())
        .text_sm()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(label.into())
}

/// Standard 10px-rounded Bento button with a leading theme-tinted SVG icon.
#[allow(dead_code)]
pub fn rounded_button_with_icon(
    id: impl Into<ElementId>,
    icon_name: IconName,
    label: impl Into<SharedString>,
    variant: ButtonVariant,
    active: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let (bg, hover_bg, fg, border) = button_palette(variant, active, theme);

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_center()
        .gap(px(6.0))
        .h(px(34.0))
        .px(px(13.0))
        .rounded(px(RADIUS_BUTTON))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .font(ui_font_medium())
        .text_sm()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(icon(icon_name, 14.0, fg))
        .child(label.into())
}

/// Compact 28px Bento action/preset chip button for toolbars and card footers.
pub fn compact_button(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    variant: ButtonVariant,
    active: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let (bg, hover_bg, fg, border) = button_palette(variant, active, theme);

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.0))
        .h(px(28.0))
        .px(px(10.0))
        .rounded(px(8.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .font(ui_font_medium())
        .text_xs()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(label.into())
}

/// Compact 28px Bento action/preset chip button with a leading theme-tinted SVG icon.
#[allow(dead_code)]
pub fn compact_button_with_icon(
    id: impl Into<ElementId>,
    icon_name: IconName,
    label: impl Into<SharedString>,
    variant: ButtonVariant,
    active: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let (bg, hover_bg, fg, border) = button_palette(variant, active, theme);

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_center()
        .gap(px(5.0))
        .h(px(28.0))
        .px(px(10.0))
        .rounded(px(8.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .font(ui_font_medium())
        .text_xs()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(icon(icon_name, 13.0, fg))
        .child(label.into())
}

/// Compact 30x30 square SVG icon button styled with `ButtonVariant` semantics.
#[allow(dead_code)]
pub fn icon_only_button(
    id: impl Into<ElementId>,
    icon_name: IconName,
    icon_px: f32,
    variant: ButtonVariant,
    active: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let (bg, hover_bg, fg, border) = button_palette(variant, active, theme);

    div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_center()
        .size(px(30.0))
        .rounded(px(9.0))
        .bg(bg)
        .border_1()
        .border_color(border)
        .text_color(fg)
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg))
        .child(icon(icon_name, icon_px, fg))
}

/// Outer capsule container for building custom segmented pill controls with `cx.listener(...)`.
pub fn segmented_pill_container(theme: &ThemeColors) -> Div {
    let track_bg = if theme.is_dark {
        theme.input_bg
    } else {
        theme.subcard_bg
    };
    div()
        .flex()
        .items_center()
        .gap(px(3.0))
        .p(px(3.0))
        .rounded(px(RADIUS_PILL))
        .bg(track_bg)
        .border_1()
        .border_color(theme.border)
        .flex_shrink_0()
}

/// Individual segment button inside a `segmented_pill_container`.
pub fn segmented_pill_item(
    id: impl Into<ElementId>,
    label: impl Into<SharedString>,
    selected: bool,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let (selected_bg, selected_border, selected_fg) = if theme.is_dark {
        (theme.surface_hover, theme.border_strong, theme.accent_hover)
    } else {
        (theme.card_bg, theme.border_subtle, theme.accent)
    };
    let hover_bg = if selected {
        if theme.is_dark {
            theme.surface_active
        } else {
            theme.card_bg
        }
    } else if theme.is_dark {
        theme.subcard_bg
    } else {
        theme.surface_hover
    };

    let mut item = div()
        .id(id.into())
        .flex()
        .items_center()
        .justify_center()
        .gap(px(GAP_MICRO))
        .h(px(26.0))
        .px(px(12.0))
        .rounded(px(RADIUS_PILL))
        .text_xs()
        .whitespace_nowrap()
        .flex_shrink_0()
        .cursor_pointer()
        .hover(move |s| s.bg(hover_bg));

    if selected {
        item = item
            .bg(selected_bg)
            .text_color(selected_fg)
            .font(ui_font_semibold())
            .border_1()
            .border_color(selected_border)
            .shadow(theme.chip_shadow());
    } else {
        item = item
            .bg(theme.card_bg.opacity(0.0))
            .text_color(theme.text_secondary)
            .font(ui_font_medium());
    }

    item.child(label.into())
}

/// Interactive color swatch chip for `bKGD` matte presets and `PLTE` palette entries.
pub fn color_swatch_chip(
    id: impl Into<ElementId>,
    color_rgb: [u8; 3],
    selected: bool,
    size_px: f32,
    theme: &ThemeColors,
) -> Stateful<Div> {
    let hex = ((color_rgb[0] as u32) << 16) | ((color_rgb[1] as u32) << 8) | (color_rgb[2] as u32);
    let swatch_fill: Hsla = rgb(hex).into();
    let border_col = if selected {
        theme.accent
    } else {
        theme.border_strong
    };

    div()
        .id(id.into())
        .size(px(size_px))
        .rounded(px(8.0))
        .bg(swatch_fill)
        .border_1()
        .border_color(border_col)
        .when(selected, |el| el.border_2().shadow(theme.chip_shadow()))
        .flex_shrink_0()
        .cursor_pointer()
}
