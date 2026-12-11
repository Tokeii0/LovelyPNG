use gpui::prelude::*;
use gpui::{Div, Hsla, SharedString, Svg, div, px, svg};

/// Curated set of embedded 24x24 Lucide-style monochrome SVG icons for LovelyPNG.
///
/// Every variant maps to a compile-time embedded SVG in `assets/icons/*.svg` served
/// by `crate::assets::LovelyAssets` and rasterized as a 2x-supersampled alpha mask
/// tinted dynamically by GPUI's `text_color`.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum IconName {
    Sparkles,
    Trash,
    Eye,
    EyeOff,
    AlertTriangle,
    Zap,
    Check,
    X,
    Info,
    Wrench,
    Ruler,
    Bandage,
    Scissors,
    Smartphone,
    Magnet,
    Package,
    Sun,
    Moon,
    Palette,
    Image,
    Printer,
    FileText,
    GripVertical,
    ChevronRight,
    ChevronDown,
    Play,
    Pause,
    SkipBack,
    SkipForward,
    Undo,
    Redo,
    ArrowLeftRight,
    Layers,
    Shield,
    Scan,
    Code,
    Home,
    FolderOpen,
    Download,
    ChevronLeft,
    Lock,
    Unlock,
    Settings,
    RefreshCw,
    ExternalLink,
    CheckCircle,
    Search,
    Edit3,
    Activity,
    Maximize2,
    Cpu,
}

impl IconName {
    /// Complete ordered list of all embedded icons (used by `LovelyAssets::list` and tests).
    pub const ALL: &'static [IconName] = &[
        IconName::Sparkles,
        IconName::Trash,
        IconName::Eye,
        IconName::EyeOff,
        IconName::AlertTriangle,
        IconName::Zap,
        IconName::Check,
        IconName::X,
        IconName::Info,
        IconName::Wrench,
        IconName::Ruler,
        IconName::Bandage,
        IconName::Scissors,
        IconName::Smartphone,
        IconName::Magnet,
        IconName::Package,
        IconName::Sun,
        IconName::Moon,
        IconName::Palette,
        IconName::Image,
        IconName::Printer,
        IconName::FileText,
        IconName::GripVertical,
        IconName::ChevronRight,
        IconName::ChevronDown,
        IconName::Play,
        IconName::Pause,
        IconName::SkipBack,
        IconName::SkipForward,
        IconName::Undo,
        IconName::Redo,
        IconName::ArrowLeftRight,
        IconName::Layers,
        IconName::Shield,
        IconName::Scan,
        IconName::Code,
        IconName::Home,
        IconName::FolderOpen,
        IconName::Download,
        IconName::ChevronLeft,
        IconName::Lock,
        IconName::Unlock,
        IconName::Settings,
        IconName::RefreshCw,
        IconName::ExternalLink,
        IconName::CheckCircle,
        IconName::Search,
        IconName::Edit3,
        IconName::Activity,
        IconName::Maximize2,
        IconName::Cpu,
    ];

    /// Asset path recognized by `crate::assets::LovelyAssets`.
    pub const fn path(self) -> &'static str {
        match self {
            IconName::Sparkles => "icons/sparkles.svg",
            IconName::Trash => "icons/trash.svg",
            IconName::Eye => "icons/eye.svg",
            IconName::EyeOff => "icons/eye-off.svg",
            IconName::AlertTriangle => "icons/alert-triangle.svg",
            IconName::Zap => "icons/zap.svg",
            IconName::Check => "icons/check.svg",
            IconName::X => "icons/x.svg",
            IconName::Info => "icons/info.svg",
            IconName::Wrench => "icons/wrench.svg",
            IconName::Ruler => "icons/ruler.svg",
            IconName::Bandage => "icons/bandage.svg",
            IconName::Scissors => "icons/scissors.svg",
            IconName::Smartphone => "icons/smartphone.svg",
            IconName::Magnet => "icons/magnet.svg",
            IconName::Package => "icons/package.svg",
            IconName::Sun => "icons/sun.svg",
            IconName::Moon => "icons/moon.svg",
            IconName::Palette => "icons/palette.svg",
            IconName::Image => "icons/image.svg",
            IconName::Printer => "icons/printer.svg",
            IconName::FileText => "icons/file-text.svg",
            IconName::GripVertical => "icons/grip-vertical.svg",
            IconName::ChevronRight => "icons/chevron-right.svg",
            IconName::ChevronDown => "icons/chevron-down.svg",
            IconName::Play => "icons/play.svg",
            IconName::Pause => "icons/pause.svg",
            IconName::SkipBack => "icons/skip-back.svg",
            IconName::SkipForward => "icons/skip-forward.svg",
            IconName::Undo => "icons/undo.svg",
            IconName::Redo => "icons/redo.svg",
            IconName::ArrowLeftRight => "icons/arrow-left-right.svg",
            IconName::Layers => "icons/layers.svg",
            IconName::Shield => "icons/shield.svg",
            IconName::Scan => "icons/scan.svg",
            IconName::Code => "icons/code.svg",
            IconName::Home => "icons/home.svg",
            IconName::FolderOpen => "icons/folder-open.svg",
            IconName::Download => "icons/download.svg",
            IconName::ChevronLeft => "icons/chevron-left.svg",
            IconName::Lock => "icons/lock.svg",
            IconName::Unlock => "icons/unlock.svg",
            IconName::Settings => "icons/settings.svg",
            IconName::RefreshCw => "icons/refresh-cw.svg",
            IconName::ExternalLink => "icons/external-link.svg",
            IconName::CheckCircle => "icons/check-circle.svg",
            IconName::Search => "icons/search.svg",
            IconName::Edit3 => "icons/edit-3.svg",
            IconName::Activity => "icons/activity.svg",
            IconName::Maximize2 => "icons/maximize-2.svg",
            IconName::Cpu => "icons/cpu.svg",
        }
    }
}

/// Renders an embedded monochrome SVG icon at `size_px` tinted with `color`.
///
/// Explicitly sets `.text_color(color)` because `gpui 0.2.2`'s `Svg::paint` only
/// paints when `style.text.color` is `Some(...)`, tinting the rasterized alpha mask
/// as a GPU `MonochromeSprite`.
pub fn icon(name: IconName, size_px: f32, color: Hsla) -> Svg {
    svg()
        .path(name.path())
        .size(px(size_px))
        .text_color(color)
        .flex_shrink_0()
}

/// Inline flex row pairing a crisp tinted SVG icon with a text label.
#[allow(dead_code)]
pub fn icon_label(
    name: IconName,
    label: impl Into<SharedString>,
    icon_px: f32,
    color: Hsla,
) -> Div {
    div()
        .flex()
        .items_center()
        .gap(px(5.0))
        .text_color(color)
        .child(icon(name, icon_px, color))
        .child(label.into())
}
