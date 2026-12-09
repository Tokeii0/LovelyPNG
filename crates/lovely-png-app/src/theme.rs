use gpui::{
    BoxShadow, Font, FontFallbacks, FontWeight, Hsla, Rgba, point, px, rgb, rgba,
};
use lovely_png_core::ChunkCategory;

/// Outer Bento card corner radius (px).
pub const RADIUS_CARD: f32 = 16.0;
/// Nested subcard corner radius (px).
pub const RADIUS_SUBCARD: f32 = 12.0;
/// Interactive button corner radius (px).
pub const RADIUS_BUTTON: f32 = 10.0;
/// Input field corner radius (px).
pub const RADIUS_INPUT: f32 = 10.0;
/// Full pill / badge / switch corner radius (px).
pub const RADIUS_PILL: f32 = 999.0;

/// Tight inner gap for subcards and toolbars (px).
pub const GAP_TIGHT: f32 = 8.0;
/// Micro spacing for badges and inline elements (px).
pub const GAP_MICRO: f32 = 4.0;

/// Converts a 24-bit `0xRRGGBB` hex literal into an opaque `Hsla` color.
#[inline]
pub fn hex_hsla(hex: u32) -> Hsla {
    rgb(hex).into()
}

/// Converts a 32-bit `0xRRGGBBAA` hex literal into an `Hsla` color.
#[inline]
pub fn hexa_hsla(hex: u32) -> Hsla {
    rgba(hex).into()
}

/// Smoothly interpolates two `Hsla` colors in RGBA space (avoids hue-wheel spin artifacts).
#[inline]
pub fn lerp_hsla(a: Hsla, b: Hsla, t: f32) -> Hsla {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return a;
    }
    if t >= 1.0 {
        return b;
    }
    let ca = a.to_rgb();
    let cb = b.to_rgb();
    Rgba {
        r: ca.r + (cb.r - ca.r) * t,
        g: ca.g + (cb.g - ca.g) * t,
        b: ca.b + (cb.b - ca.b) * t,
        a: ca.a + (cb.a - ca.a) * t,
    }
    .into()
}

/// Primary CJK-ready Windows UI font (`Segoe UI` with `Microsoft YaHei UI` + `Segoe UI Emoji` fallback).
pub fn ui_font() -> Font {
    let mut f = gpui::font("Segoe UI");
    f.fallbacks = Some(FontFallbacks::from_fonts(vec![
        "Microsoft YaHei UI".to_string(),
        "Segoe UI Emoji".to_string(),
    ]));
    f
}

/// Medium-weight CJK-ready UI font.
pub fn ui_font_medium() -> Font {
    let mut f = ui_font();
    f.weight = FontWeight::MEDIUM;
    f
}

/// Semibold CJK-ready UI font.
pub fn ui_font_semibold() -> Font {
    let mut f = ui_font();
    f.weight = FontWeight::SEMIBOLD;
    f
}

/// Monospace font for chunk codes, hex dumps, and technical values.
pub fn mono_font() -> Font {
    let mut f = gpui::font("Cascadia Mono");
    f.fallbacks = Some(FontFallbacks::from_fonts(vec![
        "Consolas".to_string(),
        "Microsoft YaHei UI".to_string(),
    ]));
    f
}

/// Light / Dark theme preference.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ThemeMode {
    Light,
    Dark,
}

impl ThemeMode {
    pub const fn toggle(self) -> Self {
        match self {
            Self::Light => Self::Dark,
            Self::Dark => Self::Light,
        }
    }

    /// Target interpolation progress (`0.0` for Light, `1.0` for Dark).
    pub const fn target_progress(self) -> f32 {
        match self {
            Self::Light => 0.0,
            Self::Dark => 1.0,
        }
    }
}

/// Complete semantic color palette for LovelyPNG's V2 Daylight Porcelain & Midnight Slate studio themes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ThemeColors {
    pub is_dark: bool,
    pub dark_progress: f32,

    // Surfaces
    pub canvas_backdrop: Hsla,
    pub canvas_bg: Hsla,
    pub card_bg: Hsla,
    pub subcard_bg: Hsla,
    pub surface_hover: Hsla,
    pub surface_active: Hsla,
    pub input_bg: Hsla,
    pub stage_bg: Hsla,
    pub tooltip_bg: Hsla,
    pub tooltip_fg: Hsla,

    // Borders & focus
    pub border: Hsla,
    pub border_strong: Hsla,
    pub border_subtle: Hsla,
    pub focus_ring: Hsla,

    // Typography
    pub text_primary: Hsla,
    pub text_secondary: Hsla,
    pub text_muted: Hsla,
    pub text_on_accent: Hsla,

    // Semantic accents
    pub accent: Hsla,
    pub accent_hover: Hsla,
    pub accent_soft: Hsla,
    pub accent_border: Hsla,

    pub success: Hsla,
    pub success_soft: Hsla,
    pub warning: Hsla,
    pub warning_soft: Hsla,
    pub danger: Hsla,
    pub danger_soft: Hsla,
    pub info: Hsla,
    pub info_soft: Hsla,
    pub indigo: Hsla,
    pub indigo_soft: Hsla,
    pub teal: Hsla,
    pub teal_soft: Hsla,
    pub slate_badge_bg: Hsla,
    pub slate_badge_fg: Hsla,

    // Transparency checkerboard
    pub checker_light: Hsla,
    pub checker_dark: Hsla,

    // Interactive tracks & thumbs
    pub track_bg: Hsla,
    pub thumb_bg: Hsla,

    // Shadow tints
    pub shadow_color: Hsla,
    pub floating_shadow_color: Hsla,
}

impl ThemeColors {
    /// Serene Daylight Porcelain (default V2 light studio theme).
    pub fn light() -> Self {
        Self {
            is_dark: false,
            dark_progress: 0.0,

            canvas_backdrop: hex_hsla(0xF5F8FC),
            canvas_bg: hex_hsla(0xF5F8FC),
            card_bg: hex_hsla(0xFFFFFF),
            subcard_bg: hex_hsla(0xF8FAFD),
            surface_hover: hex_hsla(0xEEF3F9),
            surface_active: hex_hsla(0xE4ECF7),
            input_bg: hex_hsla(0xF8FAFD),
            stage_bg: hex_hsla(0xF5F8FC),
            tooltip_bg: hex_hsla(0x0F172A),
            tooltip_fg: hex_hsla(0xF8FAFC),

            border: hex_hsla(0xE6ECF3),
            border_strong: hex_hsla(0xD3DDE8),
            border_subtle: hex_hsla(0xEEF3F8),
            focus_ring: hexa_hsla(0x2563EB42),

            text_primary: hex_hsla(0x0F172A),
            text_secondary: hex_hsla(0x475569),
            text_muted: hex_hsla(0x8A96A8),
            text_on_accent: hex_hsla(0xFFFFFF),

            accent: hex_hsla(0x2563EB),
            accent_hover: hex_hsla(0x1D4ED8),
            // Soft sky wash matching rgba(37, 99, 235, 0.10) composited on #FFFFFF (opaque-safe for .opacity() overlays)
            accent_soft: hex_hsla(0xE9EFFD),
            accent_border: hex_hsla(0xBFD7FE),

            success: hex_hsla(0x0EA56E),
            success_soft: hex_hsla(0xECFDF5),
            warning: hex_hsla(0xD97706),
            warning_soft: hex_hsla(0xFFFBEB),
            danger: hex_hsla(0xE11D48),
            danger_soft: hex_hsla(0xFFF1F2),
            info: hex_hsla(0x0284C7),
            info_soft: hex_hsla(0xF0F9FF),
            indigo: hex_hsla(0x4F46E5),
            indigo_soft: hex_hsla(0xEEF2FF),
            teal: hex_hsla(0x0D9488),
            teal_soft: hex_hsla(0xF0FDFA),
            slate_badge_bg: hex_hsla(0xF1F5F9),
            slate_badge_fg: hex_hsla(0x475569),

            checker_light: hex_hsla(0xFFFFFF),
            checker_dark: hex_hsla(0xE6ECF3),

            track_bg: hex_hsla(0xDCE4EE),
            thumb_bg: hex_hsla(0xFFFFFF),

            shadow_color: hexa_hsla(0x0F172A0B),
            floating_shadow_color: hexa_hsla(0x0F172A14),
        }
    }

    /// Calm Midnight Slate (V2 dark studio theme).
    pub fn dark() -> Self {
        Self {
            is_dark: true,
            dark_progress: 1.0,

            canvas_backdrop: hex_hsla(0x0F1218),
            canvas_bg: hex_hsla(0x0F1218),
            card_bg: hex_hsla(0x161A23),
            subcard_bg: hex_hsla(0x1C212D),
            surface_hover: hex_hsla(0x232938),
            surface_active: hex_hsla(0x2B3345),
            input_bg: hex_hsla(0x1C212D),
            stage_bg: hex_hsla(0x0F1218),
            tooltip_bg: hex_hsla(0xF1F5F9),
            tooltip_fg: hex_hsla(0x0F1218),

            border: hex_hsla(0x262C3A),
            border_strong: hex_hsla(0x363F52),
            border_subtle: hex_hsla(0x1F2432),
            focus_ring: hexa_hsla(0x3B82F65C),

            text_primary: hex_hsla(0xF1F5F9),
            text_secondary: hex_hsla(0x94A3B8),
            text_muted: hex_hsla(0x64748B),
            text_on_accent: hex_hsla(0xFFFFFF),

            accent: hex_hsla(0x3B82F6),
            accent_hover: hex_hsla(0x60A5FA),
            // Soft midnight sky wash matching rgba(59, 130, 246, 0.15) on #161A23 (opaque-safe)
            accent_soft: hex_hsla(0x1C2A43),
            accent_border: hex_hsla(0x2A4576),

            success: hex_hsla(0x10B981),
            success_soft: hex_hsla(0x122E26),
            warning: hex_hsla(0xF59E0B),
            warning_soft: hex_hsla(0x332512),
            danger: hex_hsla(0xF43F5E),
            danger_soft: hex_hsla(0x361923),
            info: hex_hsla(0x38BDF8),
            info_soft: hex_hsla(0x132A3C),
            indigo: hex_hsla(0x818CF8),
            indigo_soft: hex_hsla(0x202344),
            teal: hex_hsla(0x2DD4BF),
            teal_soft: hex_hsla(0x122E2D),
            slate_badge_bg: hex_hsla(0x222836),
            slate_badge_fg: hex_hsla(0xCBD5E1),

            checker_light: hex_hsla(0x232836),
            checker_dark: hex_hsla(0x191D27),

            track_bg: hex_hsla(0x2C3344),
            thumb_bg: hex_hsla(0xF8FAFC),

            shadow_color: hexa_hsla(0x0000003D),
            floating_shadow_color: hexa_hsla(0x0000006B),
        }
    }

    /// Smoothly interpolates between `light` (`progress = 0.0`) and `dark` (`progress = 1.0`).
    pub fn lerp(light: &Self, dark: &Self, progress: f32) -> Self {
        let t = progress.clamp(0.0, 1.0);
        if t <= 0.001 {
            return *light;
        }
        if t >= 0.999 {
            return *dark;
        }
        Self {
            is_dark: t >= 0.5,
            dark_progress: t,

            canvas_backdrop: lerp_hsla(light.canvas_backdrop, dark.canvas_backdrop, t),
            canvas_bg: lerp_hsla(light.canvas_bg, dark.canvas_bg, t),
            card_bg: lerp_hsla(light.card_bg, dark.card_bg, t),
            subcard_bg: lerp_hsla(light.subcard_bg, dark.subcard_bg, t),
            surface_hover: lerp_hsla(light.surface_hover, dark.surface_hover, t),
            surface_active: lerp_hsla(light.surface_active, dark.surface_active, t),
            input_bg: lerp_hsla(light.input_bg, dark.input_bg, t),
            stage_bg: lerp_hsla(light.stage_bg, dark.stage_bg, t),
            tooltip_bg: lerp_hsla(light.tooltip_bg, dark.tooltip_bg, t),
            tooltip_fg: lerp_hsla(light.tooltip_fg, dark.tooltip_fg, t),

            border: lerp_hsla(light.border, dark.border, t),
            border_strong: lerp_hsla(light.border_strong, dark.border_strong, t),
            border_subtle: lerp_hsla(light.border_subtle, dark.border_subtle, t),
            focus_ring: lerp_hsla(light.focus_ring, dark.focus_ring, t),

            text_primary: lerp_hsla(light.text_primary, dark.text_primary, t),
            text_secondary: lerp_hsla(light.text_secondary, dark.text_secondary, t),
            text_muted: lerp_hsla(light.text_muted, dark.text_muted, t),
            text_on_accent: lerp_hsla(light.text_on_accent, dark.text_on_accent, t),

            accent: lerp_hsla(light.accent, dark.accent, t),
            accent_hover: lerp_hsla(light.accent_hover, dark.accent_hover, t),
            accent_soft: lerp_hsla(light.accent_soft, dark.accent_soft, t),
            accent_border: lerp_hsla(light.accent_border, dark.accent_border, t),

            success: lerp_hsla(light.success, dark.success, t),
            success_soft: lerp_hsla(light.success_soft, dark.success_soft, t),
            warning: lerp_hsla(light.warning, dark.warning, t),
            warning_soft: lerp_hsla(light.warning_soft, dark.warning_soft, t),
            danger: lerp_hsla(light.danger, dark.danger, t),
            danger_soft: lerp_hsla(light.danger_soft, dark.danger_soft, t),
            info: lerp_hsla(light.info, dark.info, t),
            info_soft: lerp_hsla(light.info_soft, dark.info_soft, t),
            indigo: lerp_hsla(light.indigo, dark.indigo, t),
            indigo_soft: lerp_hsla(light.indigo_soft, dark.indigo_soft, t),
            teal: lerp_hsla(light.teal, dark.teal, t),
            teal_soft: lerp_hsla(light.teal_soft, dark.teal_soft, t),
            slate_badge_bg: lerp_hsla(light.slate_badge_bg, dark.slate_badge_bg, t),
            slate_badge_fg: lerp_hsla(light.slate_badge_fg, dark.slate_badge_fg, t),

            checker_light: lerp_hsla(light.checker_light, dark.checker_light, t),
            checker_dark: lerp_hsla(light.checker_dark, dark.checker_dark, t),

            track_bg: lerp_hsla(light.track_bg, dark.track_bg, t),
            thumb_bg: lerp_hsla(light.thumb_bg, dark.thumb_bg, t),

            shadow_color: lerp_hsla(light.shadow_color, dark.shadow_color, t),
            floating_shadow_color: lerp_hsla(
                light.floating_shadow_color,
                dark.floating_shadow_color,
                t,
            ),
        }
    }

    /// Returns `(background, foreground)` colors for a PNG `ChunkCategory` pill.
    pub fn category_colors(&self, category: ChunkCategory) -> (Hsla, Hsla) {
        match category {
            ChunkCategory::Critical => (self.accent_soft, self.accent),
            ChunkCategory::Color => (self.warning_soft, self.warning),
            ChunkCategory::Transparency => (self.info_soft, self.info),
            ChunkCategory::Metadata => (self.success_soft, self.success),
            ChunkCategory::Animation => (self.indigo_soft, self.indigo),
            ChunkCategory::Physical => (self.teal_soft, self.teal),
            ChunkCategory::Private => (self.danger_soft, self.danger),
            ChunkCategory::Unknown => (self.slate_badge_bg, self.slate_badge_fg),
        }
    }

    /// Minimal shadow for elevated pills / active segment chips.
    pub fn chip_shadow(&self) -> Vec<BoxShadow> {
        vec![BoxShadow {
            color: self.shadow_color,
            offset: point(px(0.0), px(1.0)),
            blur_radius: px(2.0),
            spread_radius: px(0.0),
        }]
    }

    /// Deeper elevation shadow for floating toasts, drag ghosts, and popovers.
    pub fn floating_shadow(&self) -> Vec<BoxShadow> {
        vec![
            BoxShadow {
                color: self.floating_shadow_color,
                offset: point(px(0.0), px(8.0)),
                blur_radius: px(24.0),
                spread_radius: px(-4.0),
            },
            BoxShadow {
                color: self.shadow_color,
                offset: point(px(0.0), px(2.0)),
                blur_radius: px(6.0),
                spread_radius: px(0.0),
            },
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn v2_light_and_dark_studio_palettes_and_lerp_are_consistent() {
        let light = ThemeColors::light();
        let dark = ThemeColors::dark();

        assert!(!light.is_dark);
        assert!(dark.is_dark);
        assert_eq!(light.canvas_bg, hex_hsla(0xF5F8FC));
        assert_eq!(light.canvas_backdrop, light.canvas_bg);
        assert_eq!(light.card_bg, hex_hsla(0xFFFFFF));
        assert_eq!(light.subcard_bg, hex_hsla(0xF8FAFD));
        assert_eq!(light.border, hex_hsla(0xE6ECF3));
        assert_eq!(light.border_strong, hex_hsla(0xD3DDE8));
        assert_eq!(light.text_primary, hex_hsla(0x0F172A));
        assert_eq!(light.text_secondary, hex_hsla(0x475569));
        assert_eq!(light.text_muted, hex_hsla(0x8A96A8));
        assert_eq!(light.accent, hex_hsla(0x2563EB));

        assert_eq!(dark.canvas_bg, hex_hsla(0x0F1218));
        assert_eq!(dark.canvas_backdrop, dark.canvas_bg);
        assert_eq!(dark.card_bg, hex_hsla(0x161A23));
        assert_eq!(dark.subcard_bg, hex_hsla(0x1C212D));
        assert_eq!(dark.border, hex_hsla(0x262C3A));
        assert_eq!(dark.border_strong, hex_hsla(0x363F52));
        assert_eq!(dark.text_primary, hex_hsla(0xF1F5F9));
        assert_eq!(dark.text_secondary, hex_hsla(0x94A3B8));
        assert_eq!(dark.text_muted, hex_hsla(0x64748B));
        assert_eq!(dark.accent, hex_hsla(0x3B82F6));
        assert_eq!(dark.accent_hover, hex_hsla(0x60A5FA));

        let mid = ThemeColors::lerp(&light, &dark, 0.5);
        assert!(mid.is_dark);
        assert!((mid.dark_progress - 0.5).abs() < 1e-6);
        assert_ne!(mid.canvas_bg, light.canvas_bg);
        assert_ne!(mid.canvas_bg, dark.canvas_bg);
        assert_eq!(ThemeColors::lerp(&light, &dark, 0.0), light);
        assert_eq!(ThemeColors::lerp(&light, &dark, 1.0), dark);
    }
}
