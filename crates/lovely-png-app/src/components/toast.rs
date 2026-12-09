use std::time::Duration;

use gpui::prelude::*;
use gpui::{
    Animation, AnimationExt as _, App, ClickEvent, MouseButton, SharedString, Window, div,
    ease_out_quint, px,
};

use crate::components::icons::{IconName, icon};
use crate::theme::{RADIUS_PILL, ThemeColors, ui_font_medium};

/// Maximum width for floating Bento toast notifications so long messages wrap cleanly
/// inside the viewport even at the `1120×630` minimum window size.
pub const TOAST_MAX_WIDTH: f32 = 460.0;

/// Character-count threshold above which toasts stay visible longer so users can read
/// multi-line messages comfortably.
const LONG_TOAST_CHAR_THRESHOLD: usize = 32;
const SHORT_TOAST_DURATION_MS: u64 = 3500;
const LONG_TOAST_DURATION_MS: u64 = 4500;

/// Visual severity level for floating Bento toast notifications.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ToastLevel {
    Info,
    Success,
    Warning,
    Error,
}

/// A transient floating toast message shown at the top-right of the workspace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToastMessage {
    pub id: u64,
    pub level: ToastLevel,
    pub text: String,
}

impl ToastMessage {
    pub fn new(id: u64, level: ToastLevel, text: impl Into<String>) -> Self {
        Self {
            id,
            level,
            text: text.into(),
        }
    }

    /// Returns a comfortable auto-dismiss duration (`4.5s` for messages longer than 32
    /// characters, `3.5s` otherwise).
    pub fn auto_dismiss_duration(&self) -> Duration {
        if self.text.chars().count() > LONG_TOAST_CHAR_THRESHOLD {
            Duration::from_millis(LONG_TOAST_DURATION_MS)
        } else {
            Duration::from_millis(SHORT_TOAST_DURATION_MS)
        }
    }
}

/// Renders a floating Bento toast card with multi-line wrapping, smooth fade + slide-up
/// entrance animation, and an optional subtle `20×20` manual dismiss button.
pub fn render_toast<F>(
    toast: &ToastMessage,
    theme: &ThemeColors,
    on_dismiss: Option<F>,
) -> impl IntoElement
where
    F: Fn(&ClickEvent, &mut Window, &mut App) + 'static,
{
    let (badge_bg, accent, badge_icon) = match toast.level {
        ToastLevel::Info => (theme.info_soft, theme.info, IconName::Info),
        ToastLevel::Success => (theme.success_soft, theme.success, IconName::Check),
        ToastLevel::Warning => (theme.warning_soft, theme.warning, IconName::AlertTriangle),
        ToastLevel::Error => (theme.danger_soft, theme.danger, IconName::X),
    };

    let text: SharedString = toast.text.clone().into();
    let anim_id = ("lovely-toast-enter", toast.id);

    div()
        .id(("lovely-toast-pill", toast.id))
        .flex()
        .items_start()
        .gap(px(10.0))
        .px(px(14.0))
        .py(px(10.0))
        .max_w(px(TOAST_MAX_WIDTH))
        .min_w_0()
        .rounded(px(14.0))
        .bg(theme.card_bg)
        .border_1()
        .border_color(accent.opacity(if theme.is_dark { 0.45 } else { 0.30 }))
        .shadow(theme.floating_shadow())
        .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
        .child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .size(px(20.0))
                .mt(px(1.5))
                .rounded(px(RADIUS_PILL))
                .bg(badge_bg)
                .flex_shrink_0()
                .child(icon(badge_icon, 12.5, accent)),
        )
        .child(
            div()
                .flex_1()
                .min_w_0()
                .py(px(1.5))
                .font(ui_font_medium())
                .text_sm()
                .line_height(px(18.0))
                .text_color(theme.text_primary)
                .child(text),
        )
        .when_some(on_dismiss, |el, dismiss_cb| {
            let dismiss_group: SharedString = format!("lovely-toast-dismiss-grp-{}", toast.id).into();
            let hover_bg = theme.surface_hover;
            let hover_fg = theme.text_primary;
            el.child(
                div()
                    .id(("lovely-toast-dismiss", toast.id))
                    .group(dismiss_group.clone())
                    .flex()
                    .items_center()
                    .justify_center()
                    .size(px(20.0))
                    .mt(px(1.5))
                    .rounded(px(6.0))
                    .flex_shrink_0()
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .on_click(move |ev, window, cx| {
                        cx.stop_propagation();
                        dismiss_cb(ev, window, cx);
                    })
                    .child(
                        icon(IconName::X, 12.0, theme.text_muted)
                            .group_hover(dismiss_group, move |s| s.text_color(hover_fg)),
                    ),
            )
        })
        .with_animation(
            anim_id,
            Animation::new(Duration::from_millis(240)).with_easing(ease_out_quint()),
            |el, delta| {
                let offset_y = (1.0 - delta) * 14.0;
                el.opacity(delta).mt(px(offset_y))
            },
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_dismiss_duration_scales_for_long_messages() {
        let short_msg = ToastMessage::new(1, ToastLevel::Success, "已保存至 sample.png");
        assert_eq!(short_msg.auto_dismiss_duration(), Duration::from_millis(3500));

        let exact_boundary = ToastMessage::new(2, ToastLevel::Info, "a".repeat(32));
        assert_eq!(
            exact_boundary.auto_dismiss_duration(),
            Duration::from_millis(3500)
        );

        let just_over = ToastMessage::new(3, ToastLevel::Info, "a".repeat(33));
        assert_eq!(just_over.auto_dismiss_duration(), Duration::from_millis(4500));

        let long_zh = ToastMessage::new(
            4,
            ToastLevel::Info,
            "已自动吸附至合法位置：IDAT 必须位于 PLTE 及色彩/透明辅助块之后、fdAT 与 IEND 之前。",
        );
        assert_eq!(long_zh.auto_dismiss_duration(), Duration::from_millis(4500));
    }
}
