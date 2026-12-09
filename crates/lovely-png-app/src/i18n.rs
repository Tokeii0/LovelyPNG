use lovely_png_core::{ChunkType, ColorType};

/// Bilingual UI language selection (Chinese / English).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Lang {
    Zh,
    En,
}

impl Lang {
    pub const fn toggle(self) -> Self {
        match self {
            Self::Zh => Self::En,
            Self::En => Self::Zh,
        }
    }

    pub const fn short_code(self) -> &'static str {
        match self {
            Self::Zh => "中",
            Self::En => "EN",
        }
    }
}

/// Returns the Chinese or English text matching `lang`.
#[inline]
pub fn tr<'a>(lang: Lang, zh: &'a str, en: &'a str) -> &'a str {
    match lang {
        Lang::Zh => zh,
        Lang::En => en,
    }
}

/// Plain-language localized name for a `ChunkType`.
pub fn chunk_plain_name(chunk_type: &ChunkType, lang: Lang) -> &'static str {
    match lang {
        Lang::Zh => chunk_type.plain_name_zh(),
        Lang::En => chunk_type.plain_name_en(),
    }
}

/// Plain-language localized description for a `ChunkType`.
pub fn chunk_plain_desc(chunk_type: &ChunkType, lang: Lang) -> &'static str {
    match lang {
        Lang::Zh => chunk_type.plain_desc_zh(),
        Lang::En => chunk_type.plain_desc_en(),
    }
}

/// Localized label for a PNG `ColorType`.
pub fn color_type_label(color_type: ColorType, lang: Lang) -> &'static str {
    match lang {
        Lang::Zh => color_type.label_zh(),
        Lang::En => color_type.label_en(),
    }
}

/// Formats a byte count into a clean human-readable string (`B`, `KB`, `MB`).
pub fn format_bytes(bytes: usize) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = 1024.0 * 1024.0;

    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 10 * 1024 {
        format!("{:.2} KB", (bytes as f64) / KB)
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", (bytes as f64) / KB)
    } else {
        format!("{:.2} MB", (bytes as f64) / MB)
    }
}

/// Formats a before -> after size delta, e.g. `"-42.3 KB (-38.1%)"`.
pub fn format_bytes_delta(before: usize, after: usize) -> String {
    if before == after {
        return "0 B (0%)".to_string();
    }
    let diff = (after as i64) - (before as i64);
    let abs_diff = diff.unsigned_abs() as usize;
    let sign = if diff < 0 { "-" } else { "+" };
    if before == 0 {
        format!("{sign}{}", format_bytes(abs_diff))
    } else {
        let pct = ((diff as f64) / (before as f64)) * 100.0;
        format!("{sign}{} ({pct:+.1}%)", format_bytes(abs_diff))
    }
}

/// Localized name for PNG scanline filter type `0..=4`.
pub fn filter_label(filter_type: u8, lang: Lang) -> &'static str {
    match filter_type {
        0 => tr(lang, "0 · 无滤波 (None)", "0 · None"),
        1 => tr(lang, "1 · 左侧差分 (Sub)", "1 · Sub"),
        2 => tr(lang, "2 · 上方差分 (Up)", "2 · Up"),
        3 => tr(lang, "3 · 均值预测 (Average)", "3 · Average"),
        4 => tr(lang, "4 · Paeth 预测", "4 · Paeth"),
        _ => tr(lang, "未知滤波", "Unknown Filter"),
    }
}

/// Short ASCII name for a PNG scanline filter type.
pub fn filter_short_name(filter_type: u8) -> &'static str {
    match filter_type {
        0 => "None",
        1 => "Sub",
        2 => "Up",
        3 => "Avg",
        4 => "Paeth",
        _ => "?",
    }
}
