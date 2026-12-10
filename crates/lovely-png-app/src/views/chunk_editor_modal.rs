use std::cell::RefCell;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io::Cursor;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use gpui::prelude::*;
use gpui::{
    AnyElement, AsyncApp, ClipboardItem, Context, Div, Entity, FontWeight, Hsla, MouseButton,
    Render, ScrollHandle, SharedString, WeakEntity, Window, div, px, rgb,
};
use image::ImageDecoder;
use lovely_png_core::apng::{self, ApngBlendOp, ApngDisposeOp, ApngFrameInfo};
use lovely_png_core::color_lab::{self, PaletteEntry};
use lovely_png_core::forensics;
use lovely_png_core::metadata;
use lovely_png_core::{
    ChrmInfo, ChunkId, ChunkType, ColorType, EditSafetyMode, IhdrInfo, PngChunk, PngDocument,
    compute_crc,
};

use crate::components::{
    BentoTextInput, ButtonVariant, IconName, InlineSliderState, TextInputEvent, ToastLevel,
    bento_divider, chunk_tag_pill, color_swatch_chip, compact_button, compact_button_with_icon,
    icon, icon_label, icon_only_button, key_value_row, pill_badge, render_inline_slider,
    rounded_button, rounded_button_with_icon, segmented_pill_container, segmented_pill_item,
};
use crate::i18n::{
    Lang, chunk_plain_desc, chunk_plain_name, color_type_label, format_bytes, tr,
};
use crate::state::{AppStore, ChunkEditorModalTab, HoverPreviewEffect};
use crate::theme::{
    RADIUS_CARD, RADIUS_PILL, ThemeColors, hexa_hsla, mono_font, ui_font_medium, ui_font_semibold,
};

const HEX_ROWS_PER_PAGE: usize = 32;
const HEX_BYTES_PER_PAGE: usize = HEX_ROWS_PER_PAGE * 16;

// ---------------------------------------------------------------------------
// Pure Helpers
// ---------------------------------------------------------------------------

/// Computes current UTC `(year, month, day, hour, minute, second)` using Howard Hinnant's
/// civil-from-days algorithm (zero external crate dependencies, exact across leap years).
fn utc_now_ymd_hms() -> (u16, u8, u8, u8, u8, u8) {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let sod = secs % 86_400;
    let hour = (sod / 3_600) as u8;
    let minute = ((sod % 3_600) / 60) as u8;
    let second = (sod % 60) as u8;

    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = (y + if m <= 2 { 1 } else { 0 }).clamp(1970, 9999) as u16;
    (year, m as u8, d as u8, hour, minute, second)
}

/// Parses an offset entered in decimal (`24`) or hexadecimal (`0x18` / `0X18`).
pub(crate) fn parse_offset_input(raw: &str) -> Option<usize> {
    let s = raw.trim();
    if s.is_empty() {
        return Some(0);
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        usize::from_str_radix(hex.trim(), 16).ok()
    } else {
        s.parse::<usize>().ok()
    }
}

fn format_rgb_hex(c: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", c[0], c[1], c[2])
}

/// Parses `#RRGGBB` or `RRGGBB` into `[r, g, b]`.
pub(crate) fn parse_hex_rgb(raw: &str) -> Option<[u8; 3]> {
    let s = raw.trim().strip_prefix('#').unwrap_or(raw.trim());
    if s.len() != 6 || !s.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r, g, b])
}

fn rgb_to_hsla(c: [u8; 3]) -> Hsla {
    let hex = ((c[0] as u32) << 16) | ((c[1] as u32) << 8) | (c[2] as u32);
    rgb(hex).into()
}

/// Parses a `cHRM` coordinate entered either as a CIE decimal (`0.3127` -> `31270`)
/// or as a raw PNG scaled integer (`31270` -> `31270`).
pub(crate) fn parse_chrm_coord(raw: &str) -> Option<u32> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if s.contains('.') {
        let f: f64 = s.parse().ok()?;
        if !f.is_finite() || !(0.0..=10.0).contains(&f) {
            return None;
        }
        Some((f * 100_000.0).round() as u32)
    } else {
        let v: u32 = s.parse().ok()?;
        Some(v)
    }
}

fn format_chrm_decimal(raw: u32) -> String {
    format!("{:.5}", raw as f64 / 100_000.0)
}

/// Splits multi-line text into editable lines, normalizing `\r\n` and `\r` to `\n`
/// and preserving empty lines (an empty string produces one empty line `[""]`).
pub(crate) fn split_multiline_text(text: &str) -> Vec<String> {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    normalized.split('\n').map(ToOwned::to_owned).collect()
}

/// Joins editable lines back into a single `\n`-separated string.
pub(crate) fn join_multiline_text(lines: &[String]) -> String {
    lines.join("\n")
}

/// Attempts to interpret a search query as an explicit hex byte sequence:
/// - Prefixed with `0x` / `0X` (e.g. `"0x89 0x50"` or `"0xCAFE"`), OR
/// - Whitespace/comma/colon-separated 2-hex-digit tokens (e.g. `"89 50 4E"`, `"CA FE"`), OR
/// - Compact even-length hex string (>= 2 chars) containing at least one ASCII digit (`"89504E"`, `"00FF"`).
pub(crate) fn parse_hex_search_bytes(query: &str) -> Option<Vec<u8>> {
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return None;
    }

    let has_prefix = trimmed.contains("0x") || trimmed.contains("0X");
    let tokens: Vec<&str> = trimmed
        .split(|c: char| c.is_ascii_whitespace() || c == ',' || c == ':')
        .filter(|t| !t.is_empty())
        .collect();

    if tokens.len() > 1 {
        let mut out = Vec::with_capacity(tokens.len());
        for tok in tokens {
            let clean = tok
                .strip_prefix("0x")
                .or_else(|| tok.strip_prefix("0X"))
                .unwrap_or(tok);
            if clean.len() != 2 || !clean.bytes().all(|b| b.is_ascii_hexdigit()) {
                return None;
            }
            out.push(u8::from_str_radix(clean, 16).ok()?);
        }
        return (!out.is_empty()).then_some(out);
    }

    let single = tokens.first().copied().unwrap_or("");
    let clean = single
        .strip_prefix("0x")
        .or_else(|| single.strip_prefix("0X"))
        .unwrap_or(single);

    if !clean.is_empty()
        && clean.len().is_multiple_of(2)
        && clean.bytes().all(|b| b.is_ascii_hexdigit())
        && (has_prefix || clean.bytes().any(|b| b.is_ascii_digit()))
    {
        let mut out = Vec::with_capacity(clean.len() / 2);
        for pair in clean.as_bytes().chunks_exact(2) {
            let s = std::str::from_utf8(pair).ok()?;
            out.push(u8::from_str_radix(s, 16).ok()?);
        }
        return (!out.is_empty()).then_some(out);
    }

    None
}

/// Searches `data` for all occurrences of `query` as either a hex byte sequence
/// (e.g. `"89 50 4E"` or `"0xCAFE"`) or UTF-8/ASCII text (e.g. `"flag"`).
/// Returns `(start_offset, match_len)` pairs sorted ascending by offset.
pub(crate) fn find_hex_or_ascii_matches(data: &[u8], query: &str) -> Vec<(usize, usize)> {
    let trimmed = query.trim();
    if trimmed.is_empty() || data.is_empty() {
        return Vec::new();
    }

    if let Some(hex_needle) = parse_hex_search_bytes(trimmed) {
        let nlen = hex_needle.len();
        if nlen > 0 && nlen <= data.len() {
            let mut hits = Vec::new();
            for i in 0..=(data.len() - nlen) {
                if data[i..i + nlen] == hex_needle[..] {
                    hits.push((i, nlen));
                }
            }
            return hits;
        }
        return Vec::new();
    }

    let needle = trimmed.as_bytes();
    let nlen = needle.len();
    if nlen == 0 || nlen > data.len() {
        return Vec::new();
    }

    // Exact case-sensitive search first
    let mut hits = Vec::new();
    for i in 0..=(data.len() - nlen) {
        if &data[i..i + nlen] == needle {
            hits.push((i, nlen));
        }
    }
    if !hits.is_empty() {
        return hits;
    }

    // Fallback to ASCII case-insensitive search
    let lower_needle: Vec<u8> = needle.iter().map(u8::to_ascii_lowercase).collect();
    for i in 0..=(data.len() - nlen) {
        if data[i..i + nlen]
            .iter()
            .zip(lower_needle.iter())
            .all(|(a, b)| a.to_ascii_lowercase() == *b)
        {
            hits.push((i, nlen));
        }
    }
    hits
}

/// Computes the target permutation of palette indices sorted by ascending Rec.709 luminance
/// (`2126*R + 7152*G + 722*B`), tie-broken stably by original index.
///
/// `result[new_slot] = original_slot`.
pub(crate) fn palette_luminance_sort_permutation(entries: &[PaletteEntry]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..entries.len()).collect();
    order.sort_by_key(|&i| {
        let [r, g, b] = entries[i].rgb;
        let luma: u32 = 2126 * (r as u32) + 7152 * (g as u32) + 722 * (b as u32);
        (luma, entries[i].alpha, i)
    });
    order
}

/// Decomposes a desired target order `order[new_pos] = old_idx` into a sequence of
/// index swaps `(a, b)` that transforms `[0, 1, ..., n-1]` into `order`.
pub(crate) fn permutation_to_swaps(order: &[usize]) -> Vec<(usize, usize)> {
    let n = order.len();
    let mut current: Vec<usize> = (0..n).collect();
    let mut pos_of: Vec<usize> = (0..n).collect();
    let mut swaps = Vec::new();

    for (target_pos, &wanted) in order.iter().enumerate() {
        if wanted >= n {
            continue;
        }
        let cur_pos = pos_of[wanted];
        if cur_pos != target_pos {
            let displaced = current[target_pos];
            current.swap(target_pos, cur_pos);
            pos_of[wanted] = target_pos;
            pos_of[displaced] = cur_pos;
            swaps.push((target_pos, cur_pos));
        }
    }
    swaps
}

/// Encodes arbitrary bytes into a spec-compliant RFC 1950 + RFC 1951 zlib stream using
/// non-compressed DEFLATE stored blocks + Adler-32 checksum (zero external crate deps).
pub(crate) fn zlib_store_compress(raw: &[u8]) -> Vec<u8> {
    const MAX_BLOCK: usize = 65_535;
    let num_blocks = raw.len().div_ceil(MAX_BLOCK).max(1);
    let mut out = Vec::with_capacity(2 + raw.len() + num_blocks * 5 + 4);
    // RFC 1950 header: CMF=0x78 (deflate, 32K window), FLG=0x01 (FCHECK makes 0x7801 % 31 == 0)
    out.push(0x78);
    out.push(0x01);

    if raw.is_empty() {
        out.push(0x01); // BFINAL=1, BTYPE=00
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(!0u16).to_le_bytes());
    } else {
        let chunks: Vec<&[u8]> = raw.chunks(MAX_BLOCK).collect();
        for (idx, block) in chunks.iter().enumerate() {
            let is_last = idx + 1 == chunks.len();
            out.push(if is_last { 0x01 } else { 0x00 });
            let len = block.len() as u16;
            out.extend_from_slice(&len.to_le_bytes());
            out.extend_from_slice(&(!len).to_le_bytes());
            out.extend_from_slice(block);
        }
    }

    // Adler-32 trailer (big-endian)
    let mut s1: u32 = 1;
    let mut s2: u32 = 0;
    for &b in raw {
        s1 = (s1 + b as u32) % 65_521;
        s2 = (s2 + s1) % 65_521;
    }
    let adler = (s2 << 16) | s1;
    out.extend_from_slice(&adler.to_be_bytes());
    out
}

/// Builds a valid PNG `iCCP` chunk payload (`profile_name\0\0<zlib_stream>`).
pub(crate) fn build_iccp_payload(profile_name: &str, raw_icc_bytes: &[u8]) -> Vec<u8> {
    let mut name_bytes: Vec<u8> = profile_name
        .bytes()
        .filter(|&b| (0x20..=0x7E).contains(&b))
        .take(79)
        .collect();
    if name_bytes.is_empty() {
        name_bytes.extend_from_slice(b"ICC Profile");
    }
    let compressed = zlib_store_compress(raw_icc_bytes);
    let mut payload = Vec::with_capacity(name_bytes.len() + 2 + compressed.len());
    payload.extend_from_slice(&name_bytes);
    payload.push(0); // NUL terminator
    payload.push(0); // Compression method 0 (zlib)
    payload.extend_from_slice(&compressed);
    payload
}

/// Extracts the decompressed raw `.icc` profile bytes from a PNG `iCCP` chunk payload
/// by feeding a minimal 1×1 synthetic PNG carrying the `iCCP` chunk into `image`'s PNG decoder.
pub(crate) fn extract_iccp_profile_bytes(iccp_chunk_data: &[u8]) -> Option<Vec<u8>> {
    let mut doc = PngDocument::new_empty();
    let ihdr = IhdrInfo {
        width: 1,
        height: 1,
        bit_depth: 8,
        color_type: ColorType::Rgb,
        compression: 0,
        filter: 0,
        interlace: 0,
    };
    let c_ihdr = doc.make_chunk(ChunkType::IHDR, ihdr.to_bytes().to_vec());
    let c_iccp = doc.make_chunk(ChunkType::ICCP, iccp_chunk_data.to_vec());
    let c_idat = doc.make_chunk(ChunkType::IDAT, zlib_store_compress(&[0, 0, 0, 0]));
    let c_iend = doc.make_chunk(ChunkType::IEND, Vec::new());
    doc.chunks.push(c_ihdr);
    doc.chunks.push(c_iccp);
    doc.chunks.push(c_idat);
    doc.chunks.push(c_iend);

    let png_bytes = doc.to_bytes();
    let mut decoder = image::codecs::png::PngDecoder::new(Cursor::new(png_bytes)).ok()?;
    decoder.icc_profile().ok().flatten()
}

fn parse_bkgd_rgb_direct(doc: &PngDocument, chunk: &PngChunk) -> Option<[u8; 3]> {
    let ihdr = doc.parse_ihdr();
    let d = &chunk.data;
    match ihdr.map(|h| (h.color_type, h.bit_depth)) {
        Some((ColorType::Indexed, _)) if !d.is_empty() => {
            let idx = d[0] as usize;
            let plte = doc.first_chunk(ChunkType::PLTE)?;
            let off = idx * 3;
            if off + 3 <= plte.data.len() {
                Some([plte.data[off], plte.data[off + 1], plte.data[off + 2]])
            } else {
                None
            }
        }
        Some((ColorType::Grayscale | ColorType::GrayscaleAlpha, depth)) if d.len() >= 2 => {
            let raw = u16::from_be_bytes([d[0], d[1]]);
            let g = match depth {
                16 => (raw >> 8) as u8,
                8 => (raw & 0xFF) as u8,
                4 => ((raw & 0x0F) * 17) as u8,
                2 => ((raw & 0x03) * 85) as u8,
                1 => {
                    if (raw & 0x01) != 0 {
                        255
                    } else {
                        0
                    }
                }
                _ => (raw & 0xFF) as u8,
            };
            Some([g, g, g])
        }
        Some((ColorType::Rgb | ColorType::Rgba, 16)) if d.len() >= 6 => {
            let r = (u16::from_be_bytes([d[0], d[1]]) >> 8) as u8;
            let g = (u16::from_be_bytes([d[2], d[3]]) >> 8) as u8;
            let b = (u16::from_be_bytes([d[4], d[5]]) >> 8) as u8;
            Some([r, g, b])
        }
        _ if d.len() >= 6 => {
            let r = (u16::from_be_bytes([d[0], d[1]]) & 0xFF) as u8;
            let g = (u16::from_be_bytes([d[2], d[3]]) & 0xFF) as u8;
            let b = (u16::from_be_bytes([d[4], d[5]]) & 0xFF) as u8;
            Some([r, g, b])
        }
        _ => None,
    }
}

fn parse_time_chunk_direct(chunk: &PngChunk) -> Option<(u16, u8, u8, u8, u8, u8)> {
    if chunk.data.len() != 7 {
        return None;
    }
    let year = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
    Some((
        year,
        chunk.data[2],
        chunk.data[3],
        chunk.data[4],
        chunk.data[5],
        chunk.data[6],
    ))
}

fn parse_fctl_direct(chunk: &PngChunk) -> Option<ApngFrameInfo> {
    let d = &chunk.data;
    if d.len() != 26 {
        return None;
    }
    Some(ApngFrameInfo {
        frame_index: 0,
        fctl_chunk_id: chunk.id,
        sequence_number: u32::from_be_bytes([d[0], d[1], d[2], d[3]]),
        width: u32::from_be_bytes([d[4], d[5], d[6], d[7]]),
        height: u32::from_be_bytes([d[8], d[9], d[10], d[11]]),
        x_offset: u32::from_be_bytes([d[12], d[13], d[14], d[15]]),
        y_offset: u32::from_be_bytes([d[16], d[17], d[18], d[19]]),
        delay_num: u16::from_be_bytes([d[20], d[21]]),
        delay_den: u16::from_be_bytes([d[22], d[23]]),
        dispose_op: ApngDisposeOp::from_u8(d[24]).unwrap_or(ApngDisposeOp::None),
        blend_op: ApngBlendOp::from_u8(d[25]).unwrap_or(ApngBlendOp::Source),
        uses_idat: false,
        data_chunk_ids: Vec::new(),
        payload_bytes: 0,
    })
}

fn srgb_intent_label(intent: u8, lang: Lang) -> &'static str {
    match intent {
        0 => tr(lang, "0 · 感知 (Perceptual)", "0 · Perceptual"),
        1 => tr(lang, "1 · 相对色度 (Relative)", "1 · Relative Colorimetric"),
        2 => tr(lang, "2 · 饱和度 (Saturation)", "2 · Saturation"),
        3 => tr(lang, "3 · 绝对色度 (Absolute)", "3 · Absolute Colorimetric"),
        _ => tr(lang, "未知意图", "Unknown Intent"),
    }
}

fn srgb_intent_desc(intent: u8, lang: Lang) -> &'static str {
    match intent {
        0 => tr(
            lang,
            "适合照片与自然图像，平滑压缩超色域色彩以保持视觉观感。",
            "Best for photographs; smoothly adapts out-of-gamut colors for visual pleasingness.",
        ),
        1 => tr(
            lang,
            "适合图标与品牌色，保持色域内颜色精确并对齐白点。",
            "Ideal for UI icons and brand logos; preserves in-gamut color accuracy with white point scaling.",
        ),
        2 => tr(
            lang,
            "适合图表与演示图，优先保留高饱和度而非绝对色准。",
            "Designed for charts and diagrams; prioritizes vivid saturation over exact hue.",
        ),
        3 => tr(
            lang,
            "适合印前打样，不缩放白点以精确还原纸张与油墨色域。",
            "Used for proofing workflows; matches absolute colorimetry without white-point adaptation.",
        ),
        _ => tr(lang, "超出 PNG 规范定义的意图值。", "Outside standard PNG rendering intents."),
    }
}

fn ascii_snippet(data: &[u8], max_bytes: usize) -> String {
    if data.is_empty() {
        return String::new();
    }
    let mut out: String = data
        .iter()
        .take(max_bytes)
        .map(|&b| if (0x20..=0x7E).contains(&b) { b as char } else { '.' })
        .collect();
    if data.len() > max_bytes {
        out.push_str(" ...");
    }
    out
}

fn chunk_content_hash(chunk: &PngChunk) -> u64 {
    let mut h = DefaultHasher::new();
    chunk.chunk_type.0.hash(&mut h);
    chunk.crc.hash(&mut h);
    chunk.data.len().hash(&mut h);
    if chunk.data.len() <= 2048 {
        chunk.data.hash(&mut h);
    } else {
        chunk.data[..1024].hash(&mut h);
        chunk.data[chunk.data.len() - 1024..].hash(&mut h);
    }
    h.finish()
}

fn section_heading(title: impl Into<SharedString>, theme: &ThemeColors) -> Div {
    div()
        .font(ui_font_semibold())
        .text_size(px(12.5))
        .line_height(px(17.0))
        .text_color(theme.text_primary)
        .child(title.into())
}

fn subcard_box(theme: &ThemeColors) -> Div {
    div()
        .flex()
        .flex_col()
        .gap(px(8.0))
        .w_full()
        .min_w_0()
        .p(px(12.0))
        .rounded(px(10.0))
        .bg(theme.subcard_bg)
        .border_1()
        .border_color(theme.border_subtle)
}

fn metric_tile(
    label: impl Into<SharedString>,
    value: impl Into<SharedString>,
    accent: Hsla,
    theme: &ThemeColors,
) -> Div {
    div()
        .flex_1()
        .min_w_0()
        .flex()
        .flex_col()
        .gap(px(2.0))
        .px(px(10.0))
        .py(px(8.0))
        .rounded(px(8.0))
        .bg(theme.subcard_bg)
        .border_1()
        .border_color(theme.border_subtle)
        .child(
            div()
                .text_size(px(10.5))
                .text_color(theme.text_muted)
                .child(label.into()),
        )
        .child(
            div()
                .font(mono_font())
                .font_weight(FontWeight::SEMIBOLD)
                .text_size(px(13.0))
                .text_color(accent)
                .child(value.into()),
        )
}

/// Renders a crisp color preview square with a 2×2 transparency checkerboard underlay when `alpha < 255`.
fn render_alpha_swatch(
    rgb_val: [u8; 3],
    alpha: u8,
    size_px: f32,
    radius_px: f32,
    bordered: bool,
    theme: &ThemeColors,
) -> Div {
    let half = size_px * 0.5;
    let fill = rgb_to_hsla(rgb_val).opacity(alpha as f32 / 255.0);
    let mut box_el = div()
        .relative()
        .size(px(size_px))
        .rounded(px(radius_px))
        .overflow_hidden()
        .when(bordered, |el| el.border_1().border_color(theme.border_strong))
        .flex_shrink_0();

    if alpha < 255 {
        box_el = box_el.child(
            div()
                .absolute()
                .inset_0()
                .flex()
                .flex_col()
                .child(
                    div()
                        .flex()
                        .w_full()
                        .h(px(half))
                        .child(div().w(px(half)).h_full().bg(theme.checker_light))
                        .child(div().w(px(half)).h_full().bg(theme.checker_dark)),
                )
                .child(
                    div()
                        .flex()
                        .w_full()
                        .h(px(half))
                        .child(div().w(px(half)).h_full().bg(theme.checker_dark))
                        .child(div().w(px(half)).h_full().bg(theme.checker_light)),
                ),
        );
    }

    box_el.child(div().absolute().inset_0().bg(fill))
}

fn bit_depth_max_sample(bit_depth: u8) -> u16 {
    if bit_depth == 0 {
        0
    } else if bit_depth >= 16 {
        u16::MAX
    } else {
        ((1u32 << bit_depth) - 1) as u16
    }
}

// ---------------------------------------------------------------------------
// Dedicated Chunk Editor Modal View
// ---------------------------------------------------------------------------

pub struct ChunkEditorModalView {
    store: Entity<AppStore>,
    body_scroll_handle: ScrollHandle,
    palette_scroll_handle: ScrollHandle,
    text_lines_scroll_handle: ScrollHandle,
    hex_scroll_handle: ScrollHandle,

    last_synced_key: Option<(u64, ChunkId, u64)>,

    // Palette Studio (PLTE & Indexed/Non-Indexed tRNS)
    selected_palette_idx: Option<u8>,
    palette_remap_pixels: bool,
    pal_hex_input: Entity<BentoTextInput>,
    pal_swap_target_input: Entity<BentoTextInput>,
    pal_r_slider: InlineSliderState,
    pal_g_slider: InlineSliderState,
    pal_b_slider: InlineSliderState,
    pal_a_slider: InlineSliderState,
    pal_drag_snapshot: Rc<RefCell<Option<PngDocument>>>,
    trns_raw_inputs: [Entity<BentoTextInput>; 3],
    trns_raw_sliders: [InlineSliderState; 3],

    // Multi-Line Text Studio (tEXt / zTXt / iTXt)
    text_target_type: ChunkType,
    text_itxt_compressed: bool,
    text_keyword_input: Entity<BentoTextInput>,
    text_lang_input: Entity<BentoTextInput>,
    text_trans_kw_input: Entity<BentoTextInput>,
    text_lines: Vec<String>,
    text_active_line: usize,
    text_line_input: Entity<BentoTextInput>,
    text_ai_expanded: bool,

    // Critical & Color Metadata Studio
    ihdr_w_input: Entity<BentoTextInput>,
    ihdr_h_input: Entity<BentoTextInput>,
    chrm_inputs: [Entity<BentoTextInput>; 8],
    gamma_slider: InlineSliderState,
    gamma_drag_snapshot: Rc<RefCell<Option<PngDocument>>>,
    bkgd_raw_inputs: [Entity<BentoTextInput>; 3],
    phys_x_input: Entity<BentoTextInput>,
    phys_y_input: Entity<BentoTextInput>,
    time_inputs: [Entity<BentoTextInput>; 6],
    fctl_delay_num_input: Entity<BentoTextInput>,
    fctl_delay_den_input: Entity<BentoTextInput>,

    // Wide 16-Byte Hex Editor
    hex_search_input: Entity<BentoTextInput>,
    hex_jump_input: Entity<BentoTextInput>,
    hex_offset_input: Entity<BentoTextInput>,
    hex_bytes_input: Entity<BentoTextInput>,
    hex_active_match_idx: usize,
}

impl ChunkEditorModalView {
    pub fn new(store: Entity<AppStore>, _window: &mut Window, cx: &mut Context<Self>) -> Self {
        cx.observe(&store, |_, _, cx| cx.notify()).detach();

        let pal_hex_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_value("#000000")
                .with_placeholder("#RRGGBB")
        });
        let pal_swap_target_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_value("0")
                .with_placeholder("0..255")
        });
        let trns_raw_inputs = [
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0")),
        ];

        let text_keyword_input = cx.new(|cx| {
            BentoTextInput::new(cx).with_placeholder("Comment / Author / parameters")
        });
        let text_lang_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("zh-CN / en")
        });
        let text_trans_kw_input =
            cx.new(|cx| BentoTextInput::new(cx).with_placeholder("Translated keyword"));
        let text_line_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("Edit active line, press Enter to add a new line")
        });

        let ihdr_w_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("Width")
        });
        let ihdr_h_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("Height")
        });

        let chrm_inputs = [
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.31270")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.32900")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.64000")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.33000")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.30000")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.60000")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.15000")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0.06000")),
        ];

        let bkgd_raw_inputs = [
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("0")),
        ];

        let phys_x_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("3780")
        });
        let phys_y_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("3780")
        });

        let time_inputs = [
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("2026")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("01")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("01")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("00")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("00")),
            cx.new(|cx| BentoTextInput::new(cx).with_monospace(true).with_placeholder("00")),
        ];

        let fctl_delay_num_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("100")
        });
        let fctl_delay_den_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("1000")
        });

        let hex_search_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("Hex: 89 50 4E / ASCII: flag")
        });
        let hex_jump_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("0x0")
        });
        let hex_offset_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_value("0x0")
                .with_placeholder("0x0")
        });
        let hex_bytes_input = cx.new(|cx| {
            BentoTextInput::new(cx)
                .with_monospace(true)
                .with_placeholder("89 50 4E 47")
        });

        // Subscribe to palette hex submit
        cx.subscribe(&pal_hex_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submitted(_)) {
                this.apply_palette_hex_input(cx);
            }
        })
        .detach();

        // Subscribe to active text line changes & Enter -> insert line below
        cx.subscribe(&text_line_input, |this, _, ev: &TextInputEvent, cx| {
            match ev {
                TextInputEvent::Changed(val) => {
                    if this.text_lines.is_empty() {
                        this.text_lines.push(val.clone());
                        this.text_active_line = 0;
                    } else {
                        let idx = this.text_active_line.min(this.text_lines.len() - 1);
                        this.text_lines[idx] = val.clone();
                    }
                    cx.notify();
                }
                TextInputEvent::Submitted(_) => {
                    this.insert_text_line_after_active(cx);
                }
            }
        })
        .detach();

        // Subscribe to hex search input
        cx.subscribe(&hex_search_input, |this, _, ev: &TextInputEvent, cx| {
            match ev {
                TextInputEvent::Changed(q) => {
                    this.hex_active_match_idx = 0;
                    let query = q.clone();
                    this.store.update(cx, |store, cx| {
                        if let Some(modal) = store.prefs.chunk_editor_modal.as_mut() {
                            modal.hex_search_query = query;
                        }
                        cx.notify();
                    });
                }
                TextInputEvent::Submitted(_) => {
                    this.step_hex_search_match(0, cx);
                }
            }
        })
        .detach();

        // Subscribe to hex jump input
        cx.subscribe(&hex_jump_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submitted(_)) {
                this.jump_to_hex_offset_input(cx);
            }
        })
        .detach();

        // Subscribe to hex patch submit
        cx.subscribe(&hex_bytes_input, |this, _, ev: &TextInputEvent, cx| {
            if matches!(ev, TextInputEvent::Submitted(_)) {
                this.apply_hex_patch(true, cx);
            }
        })
        .detach();

        Self {
            store,
            body_scroll_handle: ScrollHandle::new(),
            palette_scroll_handle: ScrollHandle::new(),
            text_lines_scroll_handle: ScrollHandle::new(),
            hex_scroll_handle: ScrollHandle::new(),

            last_synced_key: None,

            selected_palette_idx: Some(0),
            palette_remap_pixels: true,
            pal_hex_input,
            pal_swap_target_input,
            pal_r_slider: InlineSliderState::new(),
            pal_g_slider: InlineSliderState::new(),
            pal_b_slider: InlineSliderState::new(),
            pal_a_slider: InlineSliderState::new(),
            pal_drag_snapshot: Rc::new(RefCell::new(None)),
            trns_raw_inputs,
            trns_raw_sliders: [
                InlineSliderState::new(),
                InlineSliderState::new(),
                InlineSliderState::new(),
            ],

            text_target_type: ChunkType::TEXT,
            text_itxt_compressed: false,
            text_keyword_input,
            text_lang_input,
            text_trans_kw_input,
            text_lines: vec![String::new()],
            text_active_line: 0,
            text_line_input,
            text_ai_expanded: true,

            ihdr_w_input,
            ihdr_h_input,
            chrm_inputs,
            gamma_slider: InlineSliderState::new(),
            gamma_drag_snapshot: Rc::new(RefCell::new(None)),
            bkgd_raw_inputs,
            phys_x_input,
            phys_y_input,
            time_inputs,
            fctl_delay_num_input,
            fctl_delay_den_input,

            hex_search_input,
            hex_jump_input,
            hex_offset_input,
            hex_bytes_input,
            hex_active_match_idx: 0,
        }
    }

    fn update_all_input_themes(&self, theme: ThemeColors, cx: &mut Context<Self>) {
        self.pal_hex_input.update(cx, |i, _| i.set_theme(theme));
        self.pal_swap_target_input
            .update(cx, |i, _| i.set_theme(theme));
        for inp in &self.trns_raw_inputs {
            inp.update(cx, |i, _| i.set_theme(theme));
        }
        self.text_keyword_input
            .update(cx, |i, _| i.set_theme(theme));
        self.text_lang_input.update(cx, |i, _| i.set_theme(theme));
        self.text_trans_kw_input
            .update(cx, |i, _| i.set_theme(theme));
        self.text_line_input.update(cx, |i, _| i.set_theme(theme));
        self.ihdr_w_input.update(cx, |i, _| i.set_theme(theme));
        self.ihdr_h_input.update(cx, |i, _| i.set_theme(theme));
        for inp in &self.chrm_inputs {
            inp.update(cx, |i, _| i.set_theme(theme));
        }
        for inp in &self.bkgd_raw_inputs {
            inp.update(cx, |i, _| i.set_theme(theme));
        }
        self.phys_x_input.update(cx, |i, _| i.set_theme(theme));
        self.phys_y_input.update(cx, |i, _| i.set_theme(theme));
        for inp in &self.time_inputs {
            inp.update(cx, |i, _| i.set_theme(theme));
        }
        self.fctl_delay_num_input
            .update(cx, |i, _| i.set_theme(theme));
        self.fctl_delay_den_input
            .update(cx, |i, _| i.set_theme(theme));
        self.hex_search_input.update(cx, |i, _| i.set_theme(theme));
        self.hex_jump_input.update(cx, |i, _| i.set_theme(theme));
        self.hex_offset_input.update(cx, |i, _| i.set_theme(theme));
        self.hex_bytes_input.update(cx, |i, _| i.set_theme(theme));
    }

    fn sync_inputs_for_chunk(
        &mut self,
        tab_id: u64,
        doc: &PngDocument,
        chunk: &PngChunk,
        hex_search_query: &str,
        theme: ThemeColors,
        cx: &mut Context<Self>,
    ) {
        self.update_all_input_themes(theme, cx);

        let key = (tab_id, chunk.id, chunk_content_hash(chunk));
        if self.last_synced_key == Some(key) {
            return;
        }
        let chunk_switched = self
            .last_synced_key
            .is_none_or(|(prev_tab, prev_id, _)| prev_tab != tab_id || prev_id != chunk.id);
        self.last_synced_key = Some(key);

        if chunk_switched {
            self.hex_active_match_idx = 0;
            self.hex_search_input
                .update(cx, |i, cx| i.set_value(hex_search_query.to_string(), cx));
            self.hex_offset_input
                .update(cx, |i, cx| i.set_value("0x0", cx));
        }

        match chunk.chunk_type {
            ChunkType::PLTE | ChunkType::TRNS => {
                let entries = color_lab::read_palette(doc, None);
                if !entries.is_empty() {
                    let sel = self
                        .selected_palette_idx
                        .filter(|&idx| (idx as usize) < entries.len())
                        .unwrap_or(0);
                    self.selected_palette_idx = Some(sel);
                    let hex = format_rgb_hex(entries[sel as usize].rgb);
                    self.pal_hex_input.update(cx, |i, cx| i.set_value(hex, cx));
                } else if chunk.chunk_type == ChunkType::TRNS {
                    if chunk.data.len() >= 6 {
                        let r = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
                        let g = u16::from_be_bytes([chunk.data[2], chunk.data[3]]);
                        let b = u16::from_be_bytes([chunk.data[4], chunk.data[5]]);
                        self.trns_raw_inputs[0]
                            .update(cx, |i, cx| i.set_value(r.to_string(), cx));
                        self.trns_raw_inputs[1]
                            .update(cx, |i, cx| i.set_value(g.to_string(), cx));
                        self.trns_raw_inputs[2]
                            .update(cx, |i, cx| i.set_value(b.to_string(), cx));
                    } else if chunk.data.len() >= 2 {
                        let g = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
                        self.trns_raw_inputs[0]
                            .update(cx, |i, cx| i.set_value(g.to_string(), cx));
                    }
                }
            }
            ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT => {
                self.text_target_type = chunk.chunk_type;
                if let Some(entry) = metadata::extract_text_entries(doc)
                    .into_iter()
                    .find(|e| e.chunk_id == chunk.id)
                {
                    self.text_itxt_compressed = entry.compressed;
                    self.text_keyword_input
                        .update(cx, |i, cx| i.set_value(entry.keyword, cx));
                    self.text_lang_input.update(cx, |i, cx| {
                        i.set_value(entry.language_tag.unwrap_or_default(), cx)
                    });
                    self.text_trans_kw_input.update(cx, |i, cx| {
                        i.set_value(entry.translated_keyword.unwrap_or_default(), cx)
                    });
                    let lines = split_multiline_text(&entry.text);
                    self.text_lines = if lines.is_empty() {
                        vec![String::new()]
                    } else {
                        lines
                    };
                    self.text_active_line = if chunk_switched {
                        0
                    } else {
                        self.text_active_line.min(self.text_lines.len() - 1)
                    };
                    let active = self.text_lines[self.text_active_line].clone();
                    self.text_line_input
                        .update(cx, |i, cx| i.set_value(active, cx));
                } else {
                    self.text_itxt_compressed = chunk.chunk_type == ChunkType::ZTXT;
                    self.text_lines = vec![String::new()];
                    self.text_active_line = 0;
                    self.text_line_input.update(cx, |i, cx| i.set_value("", cx));
                }
            }
            ChunkType::IHDR => {
                if let Ok(ihdr) = IhdrInfo::from_bytes(&chunk.data) {
                    self.ihdr_w_input
                        .update(cx, |i, cx| i.set_value(ihdr.width.to_string(), cx));
                    self.ihdr_h_input
                        .update(cx, |i, cx| i.set_value(ihdr.height.to_string(), cx));
                }
            }
            ChunkType::CHRM => {
                let chrm = ChrmInfo::from_bytes(&chunk.data).unwrap_or_else(|_| ChrmInfo::srgb_default());
                let vals = [
                    chrm.white_x,
                    chrm.white_y,
                    chrm.red_x,
                    chrm.red_y,
                    chrm.green_x,
                    chrm.green_y,
                    chrm.blue_x,
                    chrm.blue_y,
                ];
                for (inp, val) in self.chrm_inputs.iter().zip(vals) {
                    inp.update(cx, |i, cx| i.set_value(format_chrm_decimal(val), cx));
                }
            }
            ChunkType::BKGD => {
                if chunk.data.len() >= 6 {
                    let r = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
                    let g = u16::from_be_bytes([chunk.data[2], chunk.data[3]]);
                    let b = u16::from_be_bytes([chunk.data[4], chunk.data[5]]);
                    self.bkgd_raw_inputs[0].update(cx, |i, cx| i.set_value(r.to_string(), cx));
                    self.bkgd_raw_inputs[1].update(cx, |i, cx| i.set_value(g.to_string(), cx));
                    self.bkgd_raw_inputs[2].update(cx, |i, cx| i.set_value(b.to_string(), cx));
                } else if chunk.data.len() >= 2 {
                    let g = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
                    self.bkgd_raw_inputs[0].update(cx, |i, cx| i.set_value(g.to_string(), cx));
                }
            }
            ChunkType::PHYS => {
                if chunk.data.len() >= 9 {
                    let px_u = u32::from_be_bytes([
                        chunk.data[0],
                        chunk.data[1],
                        chunk.data[2],
                        chunk.data[3],
                    ]);
                    let py_u = u32::from_be_bytes([
                        chunk.data[4],
                        chunk.data[5],
                        chunk.data[6],
                        chunk.data[7],
                    ]);
                    self.phys_x_input
                        .update(cx, |i, cx| i.set_value(px_u.to_string(), cx));
                    self.phys_y_input
                        .update(cx, |i, cx| i.set_value(py_u.to_string(), cx));
                }
            }
            ChunkType::TIME => {
                let (y, mo, d, h, mi, s) =
                    parse_time_chunk_direct(chunk).unwrap_or_else(utc_now_ymd_hms);
                let fields = [
                    format!("{y:04}"),
                    format!("{mo:02}"),
                    format!("{d:02}"),
                    format!("{h:02}"),
                    format!("{mi:02}"),
                    format!("{s:02}"),
                ];
                for (inp, val) in self.time_inputs.iter().zip(fields) {
                    inp.update(cx, |i, cx| i.set_value(val, cx));
                }
            }
            ChunkType::FCTL => {
                if let Some(frame) = parse_fctl_direct(chunk) {
                    self.fctl_delay_num_input
                        .update(cx, |i, cx| i.set_value(frame.delay_num.to_string(), cx));
                    self.fctl_delay_den_input
                        .update(cx, |i, cx| i.set_value(frame.delay_den.to_string(), cx));
                }
            }
            _ => {}
        }
    }

    fn close_modal(&mut self, cx: &mut Context<Self>) {
        self.store.update(cx, |store, cx| {
            if let Some(tab) = store.active_tab_mut() {
                tab.clear_hover_preview();
            }
            store.close_chunk_editor_modal();
            cx.notify();
        });
    }

    fn export_bytes_dialog(
        &self,
        dialog_title: String,
        suggested: String,
        bytes: Vec<u8>,
        label_zh: &'static str,
        label_en: &'static str,
        cx: &mut Context<Self>,
    ) {
        if bytes.is_empty() {
            return;
        }
        let store = self.store.clone();
        cx.spawn(async move |_this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let save_path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title(dialog_title)
                        .set_file_name(&suggested)
                        .save_file()
                })
                .await;

            let Some(path) = save_path else {
                return;
            };
            let byte_len = bytes.len();
            let write_res = cx
                .background_executor()
                .spawn(async move { std::fs::write(&path, &bytes) })
                .await;

            let _ = store.update(cx, |store, cx| {
                let lang = store.prefs.lang;
                match write_res {
                    Ok(()) => {
                        let msg = match lang {
                            Lang::Zh => format!("已导出{label_zh}（{}）", format_bytes(byte_len)),
                            Lang::En => {
                                format!("Exported {label_en} ({})", format_bytes(byte_len))
                            }
                        };
                        store.prefs.show_toast(ToastLevel::Success, msg);
                    }
                    Err(e) => {
                        store.prefs.show_toast(ToastLevel::Error, format!("{e}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn select_palette_index(&mut self, idx: u8, rgb_val: [u8; 3], cx: &mut Context<Self>) {
        self.selected_palette_idx = Some(idx);
        self.pal_hex_input
            .update(cx, |i, cx| i.set_value(format_rgb_hex(rgb_val), cx));
        cx.notify();
    }

    fn apply_palette_hex_input(&mut self, cx: &mut Context<Self>) {
        let raw = self.pal_hex_input.read(cx).value().to_string();
        let Some(rgb_val) = parse_hex_rgb(&raw) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "无效的 Hex 颜色（请输入如 #3B82F6）",
                        "Invalid hex color (use #RRGGBB)",
                    ),
                );
                cx.notify();
            });
            return;
        };
        let sel_idx = self.selected_palette_idx.unwrap_or(0);
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                let mut next = tab.doc.clone();
                match color_lab::set_palette_color(&mut next, sel_idx, rgb_val) {
                    Ok(()) => {
                        let hex = format_rgb_hex(rgb_val);
                        tab.push_edit(
                            match lang {
                                Lang::Zh => format!("设置调色板 #{sel_idx} 为 {hex}"),
                                Lang::En => format!("Set palette #{sel_idx} to {hex}"),
                            },
                            next,
                        );
                        s.prefs.show_toast(
                            ToastLevel::Success,
                            match lang {
                                Lang::Zh => format!("已将色槽 #{sel_idx} 更新为 {hex}"),
                                Lang::En => format!("Updated slot #{sel_idx} to {hex}"),
                            },
                        );
                    }
                    Err(err) => {
                        s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                    }
                }
                cx.notify();
            }
        });
    }

    fn apply_palette_swap_input(&mut self, cx: &mut Context<Self>) {
        let sel_idx = self.selected_palette_idx.unwrap_or(0);
        let raw = self.pal_swap_target_input.read(cx).value().trim().to_string();
        let Ok(target_idx) = raw.parse::<u8>() else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "目标色槽索引无效（请输入 0..255）",
                        "Invalid target slot index (0..255)",
                    ),
                );
                cx.notify();
            });
            return;
        };
        if target_idx == sel_idx {
            return;
        }
        let remap = self.palette_remap_pixels;
        let swapped = self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            let Some(tab) = s.active_tab_mut() else {
                return false;
            };
            let mut next = tab.doc.clone();
            let ok = match color_lab::swap_palette_entries(&mut next, sel_idx, target_idx, remap) {
                Ok(()) => {
                    tab.push_edit(
                        match lang {
                            Lang::Zh => format!("交换调色板 #{sel_idx} ↔ #{target_idx}"),
                            Lang::En => format!("Swap palette #{sel_idx} <-> #{target_idx}"),
                        },
                        next,
                    );
                    s.prefs.show_toast(
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => {
                                if remap {
                                    format!("已无损交换色槽 #{sel_idx} 与 #{target_idx} 并重映射像素")
                                } else {
                                    format!("已创意交换色槽 #{sel_idx} 与 #{target_idx}")
                                }
                            }
                            Lang::En => {
                                if remap {
                                    format!("Losslessly swapped slots #{sel_idx} and #{target_idx}")
                                } else {
                                    format!("Recolor-swapped slots #{sel_idx} and #{target_idx}")
                                }
                            }
                        },
                    );
                    true
                }
                Err(err) => {
                    s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                    false
                }
            };
            cx.notify();
            ok
        });
        if swapped {
            self.selected_palette_idx = Some(target_idx);
        }
    }

    fn apply_palette_luma_sort(&mut self, cx: &mut Context<Self>) {
        let remap = self.palette_remap_pixels;
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            let Some(tab) = s.active_tab_mut() else {
                return;
            };
            let entries = color_lab::read_palette(&tab.doc, None);
            if entries.len() <= 1 {
                return;
            }
            let addressable_limit = if remap {
                tab.doc
                    .parse_ihdr()
                    .filter(|h| h.color_type == ColorType::Indexed && h.bit_depth < 8)
                    .map(|h| (1usize << h.bit_depth).min(entries.len()))
                    .unwrap_or(entries.len())
            } else {
                entries.len()
            };
            let order = palette_luminance_sort_permutation(&entries[..addressable_limit]);
            let swaps = permutation_to_swaps(&order);
            if swaps.is_empty() {
                s.prefs.show_toast(
                    ToastLevel::Info,
                    tr(
                        lang,
                        "调色板已按亮度顺序排列",
                        "Palette is already sorted by luminance",
                    ),
                );
                cx.notify();
                return;
            }
            let mut next = tab.doc.clone();
            for (a, b) in swaps {
                if let Err(err) =
                    color_lab::swap_palette_entries(&mut next, a as u8, b as u8, remap)
                {
                    s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                    cx.notify();
                    return;
                }
            }
            tab.push_edit(
                tr(
                    lang,
                    "按亮度重排调色板并重映射",
                    "Sort palette by luminance",
                ),
                next,
            );
            s.prefs.show_toast(
                ToastLevel::Success,
                match lang {
                    Lang::Zh => format!("已按亮度排列前 {addressable_limit} 个调色板项"),
                    Lang::En => format!("Sorted {addressable_limit} palette entries by luminance"),
                },
            );
            cx.notify();
        });
    }

    fn insert_text_line_after_active(&mut self, cx: &mut Context<Self>) {
        if self.text_lines.is_empty() {
            self.text_lines.push(String::new());
            self.text_active_line = 0;
        } else {
            let idx = self.text_active_line.min(self.text_lines.len() - 1);
            self.text_lines.insert(idx + 1, String::new());
            self.text_active_line = idx + 1;
        }
        self.text_line_input.update(cx, |i, cx| i.set_value("", cx));
        cx.notify();
    }

    fn delete_active_text_line(&mut self, cx: &mut Context<Self>) {
        if self.text_lines.len() <= 1 {
            self.text_lines = vec![String::new()];
            self.text_active_line = 0;
            self.text_line_input.update(cx, |i, cx| i.set_value("", cx));
            cx.notify();
            return;
        }
        let idx = self.text_active_line.min(self.text_lines.len() - 1);
        self.text_lines.remove(idx);
        self.text_active_line = idx.min(self.text_lines.len() - 1);
        let cur = self.text_lines[self.text_active_line].clone();
        self.text_line_input
            .update(cx, |i, cx| i.set_value(cur, cx));
        cx.notify();
    }

    fn select_text_line(&mut self, idx: usize, cx: &mut Context<Self>) {
        if idx >= self.text_lines.len() {
            return;
        }
        self.text_active_line = idx;
        let line = self.text_lines[idx].clone();
        self.text_line_input
            .update(cx, |i, cx| i.set_value(line, cx));
        cx.notify();
    }

    fn paste_full_text_from_clipboard(&mut self, cx: &mut Context<Self>) {
        let Some(clip) = cx.read_from_clipboard().and_then(|item| item.text()) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Info,
                    tr(s.prefs.lang, "剪贴板中没有文本内容", "Clipboard has no text"),
                );
                cx.notify();
            });
            return;
        };
        let lines = split_multiline_text(&clip);
        self.text_lines = if lines.is_empty() {
            vec![String::new()]
        } else {
            lines
        };
        self.text_active_line = 0;
        let first = self.text_lines[0].clone();
        self.text_line_input
            .update(cx, |i, cx| i.set_value(first, cx));
        let count = self.text_lines.len();
        self.store.update(cx, |s, cx| {
            s.prefs.show_toast(
                ToastLevel::Success,
                match s.prefs.lang {
                    Lang::Zh => format!("已粘贴剪贴板全文（共 {count} 行）"),
                    Lang::En => format!("Pasted full clipboard text ({count} lines)"),
                },
            );
            cx.notify();
        });
    }

    fn import_text_file(&mut self, cx: &mut Context<Self>) {
        let title = {
            let lang = self.store.read(cx).prefs.lang;
            tr(lang, "导入文本文件 (.txt)", "Import Text File (.txt)").to_string()
        };
        cx.spawn(async move |this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title(title)
                        .add_filter("Text", &["txt", "json", "md", "log"])
                        .pick_file()
                })
                .await;
            let Some(path) = path else {
                return;
            };
            let read_res = cx
                .background_executor()
                .spawn(async move { std::fs::read_to_string(&path) })
                .await;

            let _ = this.update(cx, |view, cx| match read_res {
                Ok(content) => {
                    let lines = split_multiline_text(&content);
                    view.text_lines = if lines.is_empty() {
                        vec![String::new()]
                    } else {
                        lines
                    };
                    view.text_active_line = 0;
                    let first = view.text_lines[0].clone();
                    view.text_line_input
                        .update(cx, |i, cx| i.set_value(first, cx));
                    let count = view.text_lines.len();
                    view.store.update(cx, |s, cx| {
                        s.prefs.show_toast(
                            ToastLevel::Success,
                            match s.prefs.lang {
                                Lang::Zh => format!("已导入文本文件（{count} 行）"),
                                Lang::En => format!("Imported text file ({count} lines)"),
                            },
                        );
                        cx.notify();
                    });
                }
                Err(err) => {
                    view.store.update(cx, |s, cx| {
                        s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                        cx.notify();
                    });
                }
            });
        })
        .detach();
    }

    fn apply_text_chunk_save(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        // Flush active line editor buffer before joining
        let active_val = self.text_line_input.read(cx).value().to_string();
        if self.text_lines.is_empty() {
            self.text_lines.push(active_val);
            self.text_active_line = 0;
        } else {
            let idx = self.text_active_line.min(self.text_lines.len() - 1);
            self.text_lines[idx] = active_val;
        }
        let keyword = self.text_keyword_input.read(cx).value().to_string();
        let full_text = join_multiline_text(&self.text_lines);
        let target_type = self.text_target_type;
        let itxt_comp = self.text_itxt_compressed;
        let lang_tag = self.text_lang_input.read(cx).value().trim().to_string();
        let trans_kw = self.text_trans_kw_input.read(cx).value().trim().to_string();

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            let Some(tab) = s.active_tab_mut() else {
                return;
            };
            let mut next = tab.doc.clone();
            let built_res = match target_type {
                ChunkType::TEXT => Ok(metadata::make_text_chunk(&mut next, &keyword, &full_text)),
                ChunkType::ZTXT => metadata::make_ztxt_chunk(&mut next, &keyword, &full_text),
                ChunkType::ITXT => metadata::make_itxt_chunk(
                    &mut next,
                    &keyword,
                    &full_text,
                    itxt_comp,
                    (!lang_tag.is_empty()).then_some(lang_tag.as_str()),
                    (!trans_kw.is_empty()).then_some(trans_kw.as_str()),
                ),
                _ => Ok(metadata::make_text_chunk(&mut next, &keyword, &full_text)),
            };

            match built_res {
                Ok(built) => {
                    if let Some(slot) = next.chunk_by_id_mut(chunk_id) {
                        slot.chunk_type = built.chunk_type;
                        slot.data = built.data;
                        slot.crc = compute_crc(&slot.chunk_type.0, &slot.data);
                        slot.crc_valid = true;
                        let tag = slot.chunk_type.display_string();
                        tab.push_edit(
                            match lang {
                                Lang::Zh => format!("保存 {tag} 文本数据块"),
                                Lang::En => format!("Save {tag} text chunk"),
                            },
                            next,
                        );
                        s.prefs.show_toast(
                            ToastLevel::Success,
                            match lang {
                                Lang::Zh => format!("已写入 {tag} 文本数据块并刷新 CRC"),
                                Lang::En => format!("Wrote {tag} text chunk and refreshed CRC"),
                            },
                        );
                    }
                }
                Err(err) => {
                    s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                }
            }
            cx.notify();
        });
    }

    fn apply_non_indexed_trns_save(&mut self, is_rgb: bool, max_val: u16, cx: &mut Context<Self>) {
        let count = if is_rgb { 3 } else { 1 };
        let mut vals = Vec::with_capacity(count);
        for inp in self.trns_raw_inputs.iter().take(count) {
            let raw = inp.read(cx).value().trim().to_string();
            let Ok(v) = raw.parse::<u16>() else {
                self.store.update(cx, |s, cx| {
                    s.prefs.show_toast(
                        ToastLevel::Error,
                        tr(
                            s.prefs.lang,
                            "请输入有效的非负整数样本值",
                            "Enter valid non-negative integer sample values",
                        ),
                    );
                    cx.notify();
                });
                return;
            };
            vals.push(v.min(max_val));
        }

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            let Some(tab) = s.active_tab_mut() else {
                return;
            };
            match color_lab::set_trns_raw16(&tab.doc, &vals) {
                Ok(next) => {
                    tab.push_edit(tr(lang, "更新 tRNS 透明色键", "Update tRNS key"), next);
                    s.prefs.show_toast(
                        ToastLevel::Success,
                        tr(lang, "已写入 tRNS 透明色键", "Updated tRNS transparency key"),
                    );
                }
                Err(err) => {
                    s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                }
            }
            cx.notify();
        });
    }

    fn apply_bkgd_raw16_save(&mut self, is_rgb: bool, max_val: u16, cx: &mut Context<Self>) {
        let count = if is_rgb { 3 } else { 1 };
        let mut vals = Vec::with_capacity(count);
        for inp in self.bkgd_raw_inputs.iter().take(count) {
            let raw = inp.read(cx).value().trim().to_string();
            let Ok(v) = raw.parse::<u16>() else {
                self.store.update(cx, |s, cx| {
                    s.prefs.show_toast(
                        ToastLevel::Error,
                        tr(
                            s.prefs.lang,
                            "请输入有效的整数背景色样本值",
                            "Enter valid integer background sample values",
                        ),
                    );
                    cx.notify();
                });
                return;
            };
            vals.push(v.min(max_val));
        }

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            let Some(tab) = s.active_tab_mut() else {
                return;
            };
            match color_lab::set_bkgd_raw16(&tab.doc, &vals) {
                Ok(next) => {
                    tab.push_edit(tr(lang, "更新 16-bit bKGD 背景色", "Update 16-bit bKGD"), next);
                    s.prefs.show_toast(
                        ToastLevel::Success,
                        tr(lang, "已写入原生 16-bit bKGD 数值", "Saved native 16-bit bKGD"),
                    );
                }
                Err(err) => {
                    s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                }
            }
            cx.notify();
        });
    }

    fn apply_chrm_save(&mut self, cx: &mut Context<Self>) {
        let mut parsed = [0u32; 8];
        for (idx, inp) in self.chrm_inputs.iter().enumerate() {
            let raw = inp.read(cx).value().to_string();
            let Some(val) = parse_chrm_coord(&raw) else {
                self.store.update(cx, |s, cx| {
                    s.prefs.show_toast(
                        ToastLevel::Error,
                        tr(
                            s.prefs.lang,
                            "cHRM 坐标格式无效（支持 0.31270 小数或 31270 整数）",
                            "Invalid cHRM coordinate (use decimal 0.31270 or integer 31270)",
                        ),
                    );
                    cx.notify();
                });
                return;
            };
            parsed[idx] = val;
        }
        let chrm = ChrmInfo {
            white_x: parsed[0],
            white_y: parsed[1],
            red_x: parsed[2],
            red_y: parsed[3],
            green_x: parsed[4],
            green_y: parsed[5],
            blue_x: parsed[6],
            blue_y: parsed[7],
        };

        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                let mut next = tab.doc.clone();
                color_lab::set_chrm(&mut next, chrm);
                tab.push_edit(tr(lang, "修改 cHRM 色度坐标", "Update cHRM chromaticities"), next);
                s.prefs.show_toast(
                    ToastLevel::Success,
                    tr(lang, "已保存 cHRM 32 字节色度数据", "Saved 32-byte cHRM chunk"),
                );
                cx.notify();
            }
        });
    }

    fn apply_phys_custom(&mut self, unit: u8, cx: &mut Context<Self>) {
        let rx = self.phys_x_input.read(cx).value().trim().to_string();
        let ry = self.phys_y_input.read(cx).value().trim().to_string();
        let (Ok(px_u), Ok(py_u)) = (rx.parse::<u32>(), ry.parse::<u32>()) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "请输入有效的正整数每单位像素值",
                        "Enter valid integer pixels-per-unit values",
                    ),
                );
                cx.notify();
            });
            return;
        };
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                let mut next = tab.doc.clone();
                color_lab::set_phys_raw(&mut next, px_u.max(1), py_u.max(1), unit);
                tab.push_edit(tr(lang, "修改自定义 pHYs 尺寸", "Set custom pHYs"), next);
                s.prefs.show_toast(
                    ToastLevel::Success,
                    match lang {
                        Lang::Zh => format!("已写入 pHYs ({px_u} × {py_u})"),
                        Lang::En => format!("Saved pHYs ({px_u} x {py_u})"),
                    },
                );
                cx.notify();
            }
        });
    }

    fn apply_time_fields(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        let y = self.time_inputs[0].read(cx).value().trim().parse::<u16>();
        let mo = self.time_inputs[1].read(cx).value().trim().parse::<u8>();
        let d = self.time_inputs[2].read(cx).value().trim().parse::<u8>();
        let h = self.time_inputs[3].read(cx).value().trim().parse::<u8>();
        let mi = self.time_inputs[4].read(cx).value().trim().parse::<u8>();
        let sec = self.time_inputs[5].read(cx).value().trim().parse::<u8>();

        let (Ok(y), Ok(mo), Ok(d), Ok(h), Ok(mi), Ok(sec)) = (y, mo, d, h, mi, sec) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "UTC 时间字段格式无效",
                        "Invalid UTC date/time fields",
                    ),
                );
                cx.notify();
            });
            return;
        };

        let yb = y.to_be_bytes();
        let data = vec![
            yb[0],
            yb[1],
            mo.clamp(1, 12),
            d.clamp(1, 31),
            h.min(23),
            mi.min(59),
            sec.min(60),
        ];
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                let mut next = tab.doc.clone();
                if next.replace_chunk_data(chunk_id, data, true).is_ok() {
                    tab.push_edit(tr(lang, "修改 tIME UTC 时间戳", "Update tIME UTC"), next);
                    s.prefs.show_toast(
                        ToastLevel::Success,
                        format!("{y:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC", mo.clamp(1, 12), d.clamp(1, 31), h.min(23), mi.min(59), sec.min(60)),
                    );
                    cx.notify();
                }
            }
        });
    }

    fn import_icc_file(&mut self, chunk_id: ChunkId, cx: &mut Context<Self>) {
        let title = {
            let lang = self.store.read(cx).prefs.lang;
            tr(lang, "导入 ICC 色彩配置文件 (.icc)", "Import ICC Profile (.icc)").to_string()
        };
        let store = self.store.clone();
        cx.spawn(async move |_this: WeakEntity<Self>, cx: &mut AsyncApp| {
            let path = cx
                .background_executor()
                .spawn(async move {
                    rfd::FileDialog::new()
                        .set_title(title)
                        .add_filter("ICC Profile", &["icc", "icm"])
                        .pick_file()
                })
                .await;
            let Some(path) = path else {
                return;
            };
            let profile_name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("ICC Profile")
                .to_string();
            let read_res = cx
                .background_executor()
                .spawn(async move { std::fs::read(&path) })
                .await;

            let _ = store.update(cx, |s, cx| {
                let lang = s.prefs.lang;
                match read_res {
                    Ok(raw_icc) if !raw_icc.is_empty() => {
                        if let Some(tab) = s.active_tab_mut() {
                            let payload = build_iccp_payload(&profile_name, &raw_icc);
                            let mut next = tab.doc.clone();
                            if next.replace_chunk_data(chunk_id, payload, true).is_ok() {
                                tab.push_edit(
                                    tr(lang, "导入替换 iCCP 色彩配置", "Import iCCP profile"),
                                    next,
                                );
                                s.prefs.show_toast(
                                    ToastLevel::Success,
                                    match lang {
                                        Lang::Zh => format!(
                                            "已导入 ICC 配置「{profile_name}」（{}）",
                                            format_bytes(raw_icc.len())
                                        ),
                                        Lang::En => format!(
                                            "Imported ICC profile '{profile_name}' ({})",
                                            format_bytes(raw_icc.len())
                                        ),
                                    },
                                );
                            }
                        }
                    }
                    Ok(_) => {
                        s.prefs.show_toast(
                            ToastLevel::Warning,
                            tr(lang, "所选 ICC 文件为空", "Selected ICC file is empty"),
                        );
                    }
                    Err(err) => {
                        s.prefs.show_toast(ToastLevel::Error, format!("{err}"));
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn apply_ihdr_dims_input(&mut self, chunk_id: ChunkId, base: IhdrInfo, cx: &mut Context<Self>) {
        let rw = self.ihdr_w_input.read(cx).value().trim().to_string();
        let rh = self.ihdr_h_input.read(cx).value().trim().to_string();
        let (Ok(w), Ok(h)) = (rw.parse::<u32>(), rh.parse::<u32>()) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "请输入有效的正整数宽度与高度",
                        "Enter valid positive integer width and height",
                    ),
                );
                cx.notify();
            });
            return;
        };
        let mut next_ihdr = base;
        next_ihdr.width = w.max(1);
        next_ihdr.height = h.max(1);
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                let mut next = tab.doc.clone();
                if next
                    .replace_chunk_data(chunk_id, next_ihdr.to_bytes().to_vec(), true)
                    .is_ok()
                {
                    tab.push_edit(
                        match lang {
                            Lang::Zh => {
                                format!("修改 IHDR 尺寸为 {}×{}", next_ihdr.width, next_ihdr.height)
                            }
                            Lang::En => {
                                format!("Set IHDR dims to {}x{}", next_ihdr.width, next_ihdr.height)
                            }
                        },
                        next,
                    );
                    cx.notify();
                }
            }
        });
    }

    fn apply_fctl_delay_inputs(&mut self, frame_idx: usize, cx: &mut Context<Self>) {
        let r_num = self.fctl_delay_num_input.read(cx).value().trim().to_string();
        let r_den = self.fctl_delay_den_input.read(cx).value().trim().to_string();
        let (Ok(num), Ok(den)) = (r_num.parse::<u16>(), r_den.parse::<u16>()) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "请输入有效的 u16 帧延迟分子/分母",
                        "Enter valid u16 delay numerator and denominator",
                    ),
                );
                cx.notify();
            });
            return;
        };
        self.store.update(cx, |s, cx| {
            let lang = s.prefs.lang;
            if let Some(tab) = s.active_tab_mut() {
                let mut next = tab.doc.clone();
                if apng::update_frame_delay(&mut next, frame_idx, num, den).is_ok() {
                    tab.push_edit(
                        match lang {
                            Lang::Zh => format!("修改第 {} 帧延迟为 {num}/{den}s", frame_idx + 1),
                            Lang::En => format!("Set frame #{} delay to {num}/{den}s", frame_idx + 1),
                        },
                        next,
                    );
                    cx.notify();
                }
            }
        });
    }

    fn step_hex_search_match(&mut self, delta: isize, cx: &mut Context<Self>) {
        let query = self.hex_search_input.read(cx).value().to_string();
        let (matches, cur_idx) = {
            let store = self.store.read(cx);
            let Some(modal) = store.prefs.chunk_editor_modal.as_ref() else {
                return;
            };
            let Some(chunk) = store
                .active_tab()
                .and_then(|t| t.doc.chunk_by_id(modal.chunk_id))
            else {
                return;
            };
            (find_hex_or_ascii_matches(&chunk.data, &query), self.hex_active_match_idx)
        };

        if matches.is_empty() {
            return;
        }
        let len = matches.len() as isize;
        let next_idx = ((cur_idx as isize + delta).rem_euclid(len)) as usize;
        self.hex_active_match_idx = next_idx;
        let (match_off, _) = matches[next_idx];
        let target_page = (match_off / HEX_BYTES_PER_PAGE) * HEX_BYTES_PER_PAGE;

        self.hex_offset_input
            .update(cx, |i, cx| i.set_value(format!("0x{match_off:X}"), cx));
        self.store.update(cx, |store, cx| {
            if let Some(modal) = store.prefs.chunk_editor_modal.as_mut() {
                modal.hex_page_offset = target_page;
                modal.hex_search_query = query;
            }
            cx.notify();
        });
    }

    fn jump_to_hex_offset_input(&mut self, cx: &mut Context<Self>) {
        let raw = self.hex_jump_input.read(cx).value().to_string();
        let Some(off) = parse_offset_input(&raw) else {
            self.store.update(cx, |s, cx| {
                s.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        s.prefs.lang,
                        "跳转偏移格式无效（支持十进制或 0x 十六进制）",
                        "Invalid jump offset (use decimal or 0x hex)",
                    ),
                );
                cx.notify();
            });
            return;
        };

        let clamped_off = {
            let store = self.store.read(cx);
            let total = store
                .prefs
                .chunk_editor_modal
                .as_ref()
                .and_then(|m| store.active_tab().and_then(|t| t.doc.chunk_by_id(m.chunk_id)))
                .map(|c| c.data.len())
                .unwrap_or(0);
            if total == 0 {
                0
            } else {
                off.min(total - 1)
            }
        };
        let page = (clamped_off / HEX_BYTES_PER_PAGE) * HEX_BYTES_PER_PAGE;
        self.hex_offset_input
            .update(cx, |i, cx| i.set_value(format!("0x{clamped_off:X}"), cx));
        self.store.update(cx, |s, cx| {
            if let Some(modal) = s.prefs.chunk_editor_modal.as_mut() {
                modal.hex_page_offset = page;
            }
            cx.notify();
        });
    }

    fn apply_hex_patch(&mut self, recalc_crc: bool, cx: &mut Context<Self>) {
        let off_raw = self.hex_offset_input.read(cx).value().to_string();
        let bytes_raw = self.hex_bytes_input.read(cx).value().to_string();

        self.store.update(cx, |store, cx| {
            let lang = store.prefs.lang;
            let Some(chunk_id) = store.prefs.chunk_editor_modal.as_ref().map(|m| m.chunk_id) else {
                return;
            };
            let Some(offset) = parse_offset_input(&off_raw) else {
                store.prefs.show_toast(
                    ToastLevel::Error,
                    tr(
                        lang,
                        "偏移量格式无效（支持十进制或 0x 十六进制）",
                        "Invalid byte offset (use decimal or 0x hex)",
                    ),
                );
                cx.notify();
                return;
            };

            let patch = match forensics::parse_hex_patch(&bytes_raw) {
                Ok(p) if !p.is_empty() => p,
                Ok(_) => {
                    store.prefs.show_toast(
                        ToastLevel::Warning,
                        tr(lang, "请输入要写入的十六进制字节", "Enter hex bytes to patch"),
                    );
                    cx.notify();
                    return;
                }
                Err(err) => {
                    store.prefs.show_toast(
                        ToastLevel::Error,
                        match lang {
                            Lang::Zh => format!("十六进制解析失败：{err}"),
                            Lang::En => format!("Hex parse error: {err}"),
                        },
                    );
                    cx.notify();
                    return;
                }
            };

            let Some(tab) = store.active_tab_mut() else {
                return;
            };
            let Some(chunk) = tab.doc.chunk_by_id(chunk_id).cloned() else {
                return;
            };
            if offset > chunk.data.len() {
                store.prefs.show_toast(
                    ToastLevel::Error,
                    match lang {
                        Lang::Zh => format!(
                            "偏移量 0x{offset:X} 超出数据块长度（当前 {} B）",
                            chunk.data.len()
                        ),
                        Lang::En => format!(
                            "Offset 0x{offset:X} exceeds chunk length ({} B)",
                            chunk.data.len()
                        ),
                    },
                );
                cx.notify();
                return;
            }

            let mut new_data = chunk.data.clone();
            let end = offset.saturating_add(patch.len());
            if end > new_data.len() {
                new_data.resize(end, 0);
            }
            new_data[offset..end].copy_from_slice(&patch);

            let mut new_doc = tab.doc.clone();
            if new_doc
                .replace_chunk_data(chunk.id, new_data, recalc_crc)
                .is_ok()
            {
                let tag = chunk.chunk_type.display_string();
                let label = match lang {
                    Lang::Zh => format!("Hex 写入 {tag} @0x{offset:X} ({} B)", patch.len()),
                    Lang::En => format!("Hex patch {tag} @0x{offset:X} ({} B)", patch.len()),
                };
                tab.push_edit(label, new_doc);
                let (level, msg) = if recalc_crc {
                    (
                        ToastLevel::Success,
                        match lang {
                            Lang::Zh => format!("已写入 {} 字节并重算 {tag} CRC", patch.len()),
                            Lang::En => {
                                format!("Patched {} byte(s) and recalculated {tag} CRC", patch.len())
                            }
                        },
                    )
                } else {
                    (
                        ToastLevel::Warning,
                        match lang {
                            Lang::Zh => format!("已原始写入 {} 字节（保留旧 CRC）", patch.len()),
                            Lang::En => {
                                format!("Raw patched {} byte(s) keeping original CRC", patch.len())
                            }
                        },
                    )
                };
                store.prefs.show_toast(level, msg);
            }
            cx.notify();
        });
    }

    // -----------------------------------------------------------------------
    // 1. Spacious Modal Header & Chunk Switcher Bar
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_modal_header(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        chunk_idx: usize,
        total_chunks: usize,
        chunk_offset: usize,
        active_tab: ChunkEditorModalTab,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let has_prev = chunk_idx > 0;
        let has_next = chunk_idx + 1 < total_chunks;
        let raw_chunk_bytes = doc.export_chunk_bytes(chunk_id).unwrap_or_default();
        let suggested_name = format!("{}_{:02}.chunk", chunk.chunk_type.display_string(), chunk_idx);

        let crc_badge = if chunk.crc_valid {
            pill_badge("CRC OK", theme.success_soft, theme.success)
        } else {
            pill_badge("CRC BAD", theme.danger_soft, theme.danger)
        };

        let tab_switcher = segmented_pill_container(theme)
            .child(
                segmented_pill_item(
                    "cem-tab-structured",
                    tr(lang, "结构化编辑", "Structured"),
                    active_tab == ChunkEditorModalTab::Structured,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                            m.tab = ChunkEditorModalTab::Structured;
                        }
                        cx.notify();
                    });
                })),
            )
            .child(
                segmented_pill_item(
                    "cem-tab-hex",
                    tr(lang, "16 字节 Hex", "16-Byte Hex"),
                    active_tab == ChunkEditorModalTab::Hex,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                            m.tab = ChunkEditorModalTab::Hex;
                        }
                        cx.notify();
                    });
                })),
            );

        let stepper = div()
            .flex()
            .items_center()
            .gap(px(2.0))
            .px(px(4.0))
            .py(px(2.0))
            .rounded(px(RADIUS_PILL))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border)
            .flex_shrink_0()
            .child(
                icon_only_button(
                    "cem-step-prev",
                    IconName::ChevronLeft,
                    14.0,
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .size(px(24.0))
                .when(!has_prev, |el| el.opacity(0.35))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if has_prev {
                        this.store.update(cx, |s, cx| {
                            s.step_chunk_editor_modal(-1);
                            cx.notify();
                        });
                    }
                })),
            )
            .child(
                div()
                    .px(px(6.0))
                    .font(mono_font())
                    .text_xs()
                    .text_color(theme.text_primary)
                    .whitespace_nowrap()
                    .child(format!("{} / {}", chunk_idx + 1, total_chunks)),
            )
            .child(
                icon_only_button(
                    "cem-step-next",
                    IconName::ChevronRight,
                    14.0,
                    ButtonVariant::Ghost,
                    false,
                    theme,
                )
                .size(px(24.0))
                .when(!has_next, |el| el.opacity(0.35))
                .on_click(cx.listener(move |this, _, _, cx| {
                    if has_next {
                        this.store.update(cx, |s, cx| {
                            s.step_chunk_editor_modal(1);
                            cx.notify();
                        });
                    }
                })),
            );

        let top_row = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(12.0))
            .w_full()
            .px(px(18.0))
            .py(px(12.0))
            .border_b_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .flex_1()
                    .min_w_0()
                    .child(chunk_tag_pill(&chunk.chunk_type, theme))
                    .child(
                        div()
                            .font(ui_font_semibold())
                            .text_size(px(14.5))
                            .line_height(px(19.0))
                            .text_color(theme.text_primary)
                            .min_w_0()
                            .truncate()
                            .child(chunk_plain_name(&chunk.chunk_type, lang)),
                    )
                    .child(crc_badge),
            )
            .child(tab_switcher)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .flex_shrink_0()
                    .child(stepper)
                    .child(
                        icon_only_button(
                            "cem-close-btn",
                            IconName::X,
                            15.0,
                            ButtonVariant::Ghost,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.close_modal(cx);
                        })),
                    ),
            );

        let meta_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(10.0))
            .w_full()
            .px(px(18.0))
            .py(px(7.0))
            .bg(theme.subcard_bg)
            .border_b_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(10.0))
                    .flex_1()
                    .min_w_0()
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .flex_shrink_0()
                            .child(format!(
                                "Offset 0x{chunk_offset:X} · {} ({} B) · CRC 0x{:08X}",
                                format_bytes(chunk.data.len()),
                                chunk.data.len(),
                                chunk.crc
                            )),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .flex_shrink_0()
                    .child(
                        compact_button_with_icon(
                            "cem-recalc-crc",
                            IconName::RefreshCw,
                            tr(lang, "重算 CRC", "Recalc CRC"),
                            if chunk.crc_valid {
                                ButtonVariant::Secondary
                            } else {
                                ButtonVariant::Success
                            },
                            false,
                            theme,
                        )
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if let Ok(new_crc) = next.recalc_chunk_crc(chunk_id) {
                                        tab.push_edit(
                                            tr(lang, "重算数据块 CRC", "Recalculate chunk CRC"),
                                            next,
                                        );
                                        s.prefs.show_toast(
                                            ToastLevel::Success,
                                            format!("CRC-32 → 0x{new_crc:08X}"),
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-export-raw-chunk",
                            IconName::Download,
                            tr(lang, "导出原始块", "Export Raw"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(25.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let title = tr(lang, "导出原始 PNG 数据块", "Export Raw PNG Chunk")
                                .to_string();
                            this.export_bytes_dialog(
                                title,
                                suggested_name.clone(),
                                raw_chunk_bytes.clone(),
                                "原始数据块",
                                "raw chunk",
                                cx,
                            );
                        })),
                    ),
            );

        div()
            .flex()
            .flex_col()
            .w_full()
            .flex_shrink_0()
            .child(top_row)
            .child(meta_bar)
    }

    // -----------------------------------------------------------------------
    // 2. Structured Editors Dispatcher
    // -----------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn render_structured_body(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        palette_indices: Option<&[u8]>,
        safety_mode: EditSafetyMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        match chunk.chunk_type {
            ChunkType::PLTE => {
                self.render_palette_studio(doc, chunk, palette_indices, lang, theme, cx)
            }
            ChunkType::TRNS => {
                let entries = color_lab::read_palette(doc, palette_indices);
                if entries.is_empty() {
                    self.render_non_indexed_trns_editor(doc, chunk, lang, theme, cx)
                } else {
                    self.render_palette_studio(doc, chunk, palette_indices, lang, theme, cx)
                }
            }
            ChunkType::TEXT | ChunkType::ZTXT | ChunkType::ITXT => {
                self.render_text_studio(chunk, lang, theme, cx)
            }
            ChunkType::IHDR => self.render_ihdr_editor(chunk, safety_mode, lang, theme, cx),
            ChunkType::CHRM => self.render_chrm_editor(chunk, lang, theme, cx),
            ChunkType::GAMA => self.render_gama_editor(chunk, lang, theme, cx),
            ChunkType::SRGB => self.render_srgb_editor(chunk, lang, theme, cx),
            ChunkType::BKGD => self.render_bkgd_editor(doc, chunk, lang, theme, cx),
            ChunkType::PHYS => self.render_phys_editor(doc, chunk, lang, theme, cx),
            ChunkType::TIME => self.render_time_editor(chunk, lang, theme, cx),
            ChunkType::ICCP => self.render_iccp_editor(doc, chunk, lang, theme, cx),
            ChunkType::EXIF => self.render_exif_editor(doc, chunk, lang, theme, cx),
            ChunkType::ACTL => self.render_actl_editor(doc, chunk, lang, theme, cx),
            ChunkType::FCTL => self.render_fctl_editor(doc, chunk, lang, theme, cx),
            ChunkType::FDAT => self.render_fdat_editor(doc, chunk, lang, theme, cx),
            _ => self.render_generic_chunk_editor(doc, chunk, lang, theme, cx),
        }
    }

    // -----------------------------------------------------------------------
    // 2.1 Palette Studio (PLTE & Indexed tRNS) + Non-Indexed tRNS Editor
    // -----------------------------------------------------------------------

    fn render_palette_studio(
        &self,
        doc: &PngDocument,
        _chunk: &PngChunk,
        palette_indices: Option<&[u8]>,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let entries = color_lab::read_palette(doc, palette_indices);
        if entries.is_empty() {
            return subcard_box(theme).child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "PLTE 数据块为空或不包含完整的 3 字节 RGB 条目。",
                        "PLTE chunk is empty or has no complete 3-byte RGB entries.",
                    )),
            );
        }

        let sel_idx = self
            .selected_palette_idx
            .filter(|&i| (i as usize) < entries.len())
            .unwrap_or(0);
        let sel_entry = entries[sel_idx as usize];
        let [r, g, b] = sel_entry.rgb;
        let alpha = sel_entry.alpha;
        let remap_pixels = self.palette_remap_pixels;

        // Left column (~444px): 16-column crisp swatch matrix
        let mut matrix_col = div().flex().flex_col().gap(px(3.0)).w_full();
        for (row_idx, row_entries) in entries.chunks(16).enumerate() {
            let mut row_el = div().flex().items_center().gap(px(2.5));
            for entry in row_entries {
                let idx = entry.index;
                let rgb_val = entry.rgb;
                let alpha_val = entry.alpha;
                let is_sel = idx == sel_idx;

                let cell = div()
                    .id(("cem-pal-cell", idx as u64))
                    .relative()
                    .size(px(23.0))
                    .rounded(px(5.0))
                    .overflow_hidden()
                    .border_1()
                    .border_color(if is_sel {
                        theme.accent
                    } else {
                        theme.border_strong
                    })
                    .when(is_sel, |el| el.border_2().shadow(theme.chip_shadow()))
                    .cursor_pointer()
                    .flex_shrink_0()
                    .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                        this.store.update(cx, |s, cx| {
                            if let Some(tab) = s.active_tab_mut() {
                                if *hovered {
                                    tab.set_hover_preview(HoverPreviewEffect::HighlightPalette(idx));
                                } else if tab.hover_preview
                                    == HoverPreviewEffect::HighlightPalette(idx)
                                {
                                    tab.clear_hover_preview();
                                }
                                cx.notify();
                            }
                        });
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_palette_index(idx, rgb_val, cx);
                    }))
                    .child(render_alpha_swatch(rgb_val, alpha_val, 23.0, 4.0, false, theme))
                    .when(is_sel, |el| {
                        el.child(
                            div()
                                .absolute()
                                .inset_0()
                                .flex()
                                .items_center()
                                .justify_center()
                                .bg(hexa_hsla(0x0F172A66))
                                .font(mono_font())
                                .font_weight(FontWeight::BOLD)
                                .text_size(px(9.0))
                                .text_color(theme.text_on_accent)
                                .child(format!("{idx}")),
                        )
                    });
                row_el = row_el.child(cell);
            }
            let row_label = format!("{:02X}", row_idx * 16);
            matrix_col = matrix_col.child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(
                        div()
                            .w(px(18.0))
                            .font(mono_font())
                            .text_size(px(9.5))
                            .text_color(theme.text_muted)
                            .flex_shrink_0()
                            .child(row_label),
                    )
                    .child(row_el),
            );
        }

        let all_hex_dump: String = entries
            .iter()
            .map(|e| {
                format!(
                    "#{:03}: {} (A={:3}, px={})",
                    e.index,
                    format_rgb_hex(e.rgb),
                    e.alpha,
                    e.pixel_count
                )
            })
            .collect::<Vec<_>>()
            .join("\n");

        let left_col = div()
            .w(px(452.0))
            .flex_shrink_0()
            .flex()
            .flex_col()
            .gap(px(10.0))
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(section_heading(
                        match lang {
                            Lang::Zh => format!("16 列调色板矩阵（{} 色）", entries.len()),
                            Lang::En => format!("16-Col Palette Matrix ({} colors)", entries.len()),
                        },
                        theme,
                    ))
                    .child(
                        compact_button(
                            "cem-pal-remap-mode",
                            if remap_pixels {
                                tr(lang, "无损重排像素", "Lossless Remap")
                            } else {
                                tr(lang, "创意换色", "Creative Recolor")
                            },
                            ButtonVariant::SoftAccent,
                            remap_pixels,
                            theme,
                        )
                        .h(px(24.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.palette_remap_pixels = !this.palette_remap_pixels;
                            cx.notify();
                        })),
                    ),
            )
            .child(
                div()
                    .id("cem-pal-matrix-scroll")
                    .w_full()
                    .max_h(px(420.0))
                    .overflow_y_scroll()
                    .track_scroll(&self.palette_scroll_handle)
                    .p(px(8.0))
                    .rounded(px(10.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(matrix_col),
            )
            .child(
                div()
                    .text_size(px(11.0))
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "悬停色块可在画布实时高亮对应像素，点击选中并在右侧微调。",
                        "Hover any swatch to highlight pixels on canvas; click to edit on the right.",
                    )),
            );

        // Right column (~330px): Large preview, Hex input, R/G/B/A sliders, swap, batch tools
        let make_rgb_slider = |id: &'static str,
                               state: &InlineSliderState,
                               label: &'static str,
                               ch_idx: usize,
                               val: u8,
                               accent: Hsla| {
            let store_live = self.store.clone();
            let store_commit = self.store.clone();
            let snap_live = self.pal_drag_snapshot.clone();
            let snap_commit = self.pal_drag_snapshot.clone();
            let base_rgb = sel_entry.rgb;

            render_inline_slider(
                id,
                state,
                label,
                format!("{val}"),
                0.0,
                255.0,
                Some(1.0),
                val as f32,
                Some(accent),
                theme,
                move |v, _window, cx| {
                    let byte = v.round().clamp(0.0, 255.0) as u8;
                    store_live.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            if snap_live.borrow().is_none() {
                                *snap_live.borrow_mut() = Some(tab.doc.clone());
                            }
                            let mut next = tab.doc.clone();
                            let mut next_rgb = base_rgb;
                            next_rgb[ch_idx] = byte;
                            if color_lab::set_palette_color(&mut next, sel_idx, next_rgb).is_ok() {
                                tab.apply_live_doc(next);
                                cx.notify();
                            }
                        }
                    });
                },
                move |v, _window, cx| {
                    let byte = v.round().clamp(0.0, 255.0) as u8;
                    let prev = snap_commit.borrow_mut().take();
                    store_commit.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            let mut next_rgb = base_rgb;
                            next_rgb[ch_idx] = byte;
                            if color_lab::set_palette_color(&mut next, sel_idx, next_rgb).is_ok() {
                                if let Some(orig) = prev {
                                    tab.doc = orig;
                                }
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => format!("修改调色板 #{sel_idx} 颜色"),
                                        Lang::En => format!("Edit palette #{sel_idx} RGB"),
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                },
            )
        };

        let store_a_live = self.store.clone();
        let store_a_commit = self.store.clone();
        let snap_a_live = self.pal_drag_snapshot.clone();
        let snap_a_commit = self.pal_drag_snapshot.clone();

        let alpha_slider = render_inline_slider(
            "cem-pal-a-slider",
            &self.pal_a_slider,
            tr(lang, "透明度 Alpha (tRNS)", "Alpha (tRNS)"),
            format!("{alpha}"),
            0.0,
            255.0,
            Some(1.0),
            alpha as f32,
            Some(theme.info),
            theme,
            move |v, _window, cx| {
                let byte = v.round().clamp(0.0, 255.0) as u8;
                store_a_live.update(cx, |s, cx| {
                    if let Some(tab) = s.active_tab_mut() {
                        if snap_a_live.borrow().is_none() {
                            *snap_a_live.borrow_mut() = Some(tab.doc.clone());
                        }
                        let mut next = tab.doc.clone();
                        if color_lab::set_palette_alpha(&mut next, sel_idx, byte).is_ok() {
                            tab.apply_live_doc(next);
                            cx.notify();
                        }
                    }
                });
            },
            move |v, _window, cx| {
                let byte = v.round().clamp(0.0, 255.0) as u8;
                let prev = snap_a_commit.borrow_mut().take();
                store_a_commit.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    if let Some(tab) = s.active_tab_mut() {
                        let mut next = tab.doc.clone();
                        if color_lab::set_palette_alpha(&mut next, sel_idx, byte).is_ok() {
                            if let Some(orig) = prev {
                                tab.doc = orig;
                            }
                            tab.push_edit(
                                match lang {
                                    Lang::Zh => format!("修改调色板 #{sel_idx} 透明度"),
                                    Lang::En => format!("Edit palette #{sel_idx} alpha"),
                                },
                                next,
                            );
                            cx.notify();
                        }
                    }
                });
            },
        );

        let right_col = div()
            .flex_1()
            .min_w_0()
            .flex()
            .flex_col()
            .gap(px(10.0))
            // Selected color header card
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(12.0))
                    .p(px(10.0))
                    .rounded(px(10.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(render_alpha_swatch(sel_entry.rgb, alpha, 48.0, 8.0, true, theme))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_size(px(13.5))
                                    .text_color(theme.text_primary)
                                    .child(format!(
                                        "{} #{sel_idx} · {}",
                                        tr(lang, "色槽", "Slot"),
                                        format_rgb_hex(sel_entry.rgb)
                                    )),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .child(format!(
                                        "RGB({r}, {g}, {b}) · A:{alpha} · {} px",
                                        sel_entry.pixel_count
                                    )),
                            ),
                    ),
            )
            // Hex input row
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .w_full()
                    .child(div().flex_1().min_w_0().child(self.pal_hex_input.clone()))
                    .child(
                        compact_button(
                            "cem-pal-apply-hex",
                            tr(lang, "应用 Hex", "Apply Hex"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_palette_hex_input(cx);
                        })),
                    ),
            )
            // Sliders
            .child(make_rgb_slider(
                "cem-pal-r-slider",
                &self.pal_r_slider,
                "Red (R)",
                0,
                r,
                theme.danger,
            ))
            .child(make_rgb_slider(
                "cem-pal-g-slider",
                &self.pal_g_slider,
                "Green (G)",
                1,
                g,
                theme.success,
            ))
            .child(make_rgb_slider(
                "cem-pal-b-slider",
                &self.pal_b_slider,
                "Blue (B)",
                2,
                b,
                theme.accent,
            ))
            .child(alpha_slider)
            // Quick alpha buttons
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        compact_button(
                            "cem-pal-set-transparent",
                            tr(lang, "设为全透明", "Set Transparent"),
                            ButtonVariant::Secondary,
                            alpha == 0,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if color_lab::set_palette_alpha(&mut next, sel_idx, 0).is_ok() {
                                        tab.push_edit(
                                            match lang {
                                                Lang::Zh => format!("将色槽 #{sel_idx} 设为全透明"),
                                                Lang::En => {
                                                    format!("Set slot #{sel_idx} transparent")
                                                }
                                            },
                                            next,
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    )
                    .child(
                        compact_button(
                            "cem-pal-set-opaque",
                            tr(lang, "恢复不透明", "Set Opaque"),
                            ButtonVariant::Secondary,
                            alpha == 255,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if color_lab::set_palette_alpha(&mut next, sel_idx, 255).is_ok()
                                    {
                                        tab.push_edit(
                                            match lang {
                                                Lang::Zh => format!("将色槽 #{sel_idx} 恢复不透明"),
                                                Lang::En => format!("Set slot #{sel_idx} opaque"),
                                            },
                                            next,
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    ),
            )
            .child(bento_divider(theme))
            // Swap with target index
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme.text_secondary)
                            .whitespace_nowrap()
                            .child(tr(lang, "目标槽位", "Swap with")),
                    )
                    .child(
                        div()
                            .w(px(76.0))
                            .flex_shrink_0()
                            .child(self.pal_swap_target_input.clone()),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-pal-swap-btn",
                            IconName::ArrowLeftRight,
                            tr(lang, "交换映射", "Swap & Remap"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_palette_swap_input(cx);
                        })),
                    ),
            )
            // Batch palette tools
            .child(
                div()
                    .flex()
                    .gap(px(6.0))
                    .w_full()
                    .child(
                        compact_button_with_icon(
                            "cem-pal-sort-luma",
                            IconName::Sparkles,
                            tr(lang, "按亮度排序并重映射", "Sort by Luma"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_palette_luma_sort(cx);
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-pal-copy-all",
                            IconName::FileText,
                            tr(lang, "复制全部色表 Hex", "Copy All Hex"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(all_hex_dump.clone()));
                            this.store.update(cx, |s, cx| {
                                s.prefs.show_toast(
                                    ToastLevel::Success,
                                    tr(
                                        s.prefs.lang,
                                        "已复制全部调色板 Hex 列表",
                                        "Copied full palette hex table",
                                    ),
                                );
                                cx.notify();
                            });
                        })),
                    ),
            );

        div()
            .flex()
            .flex_row()
            .gap(px(16.0))
            .w_full()
            .min_w_0()
            .child(left_col)
            .child(right_col)
    }

    fn render_non_indexed_trns_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let ihdr = doc.parse_ihdr();
        let bit_depth = ihdr.map(|h| h.bit_depth).unwrap_or(8);
        let color_type = ihdr.map(|h| h.color_type).unwrap_or(ColorType::Rgb);
        let max_val = bit_depth_max_sample(bit_depth);

        if matches!(color_type, ColorType::GrayscaleAlpha | ColorType::Rgba) {
            return subcard_box(theme)
                .child(section_heading(
                    tr(lang, "非索引透明色键 (tRNS)", "Non-Indexed Transparency (tRNS)"),
                    theme,
                ))
                .child(
                    div()
                        .text_xs()
                        .line_height(px(18.0))
                        .text_color(theme.warning)
                        .child(tr(
                            lang,
                            "当前图像色彩模式本身已包含 Alpha 通道，PNG 规范禁止携带 tRNS 块。",
                            "This image color type already has an alpha channel; PNG spec forbids tRNS here.",
                        )),
                );
        }

        let is_rgb = color_type == ColorType::Rgb || chunk.data.len() >= 6;
        let current_vals: [u16; 3] = if is_rgb && chunk.data.len() >= 6 {
            [
                u16::from_be_bytes([chunk.data[0], chunk.data[1]]),
                u16::from_be_bytes([chunk.data[2], chunk.data[3]]),
                u16::from_be_bytes([chunk.data[4], chunk.data[5]]),
            ]
        } else if chunk.data.len() >= 2 {
            let g = u16::from_be_bytes([chunk.data[0], chunk.data[1]]);
            [g, g, g]
        } else {
            [0, 0, 0]
        };

        let preview_rgb = if bit_depth == 16 {
            [
                (current_vals[0] >> 8) as u8,
                (current_vals[1] >> 8) as u8,
                (current_vals[2] >> 8) as u8,
            ]
        } else if max_val > 0 {
            let scale = |v: u16| -> u8 {
                ((v.min(max_val) as u32 * 255 + (max_val as u32 / 2)) / max_val as u32) as u8
            };
            [
                scale(current_vals[0]),
                scale(current_vals[1]),
                scale(current_vals[2]),
            ]
        } else {
            [0, 0, 0]
        };

        let channels: &[(&str, usize, Hsla)] = if is_rgb {
            &[
                ("R", 0, theme.danger),
                ("G", 1, theme.success),
                ("B", 2, theme.accent),
            ]
        } else {
            &[("Gray", 0, theme.accent)]
        };

        let mut editors_col = div().flex().flex_col().gap(px(10.0)).w_full();
        for &(ch_label, idx, accent) in channels {
            let cur = current_vals[idx].min(max_val);
            let store_commit = self.store.clone();
            let base_vals = current_vals;
            let count = if is_rgb { 3 } else { 1 };
            let inp_entity = self.trns_raw_inputs[idx].clone();

            let slider = render_inline_slider(
                ("cem-trns-raw-slider", idx as u64),
                &self.trns_raw_sliders[idx],
                format!("{ch_label} (0..={max_val})"),
                format!("{cur} (0x{cur:04X})"),
                0.0,
                max_val.max(1) as f32,
                Some(1.0),
                cur as f32,
                Some(accent),
                theme,
                move |v, _window, cx| {
                    let nv = v.round().clamp(0.0, max_val as f32) as u16;
                    inp_entity.update(cx, |i, cx| i.set_value(nv.to_string(), cx));
                },
                move |v, _window, cx| {
                    let nv = v.round().clamp(0.0, max_val as f32) as u16;
                    let mut next_vals = base_vals;
                    next_vals[idx] = nv;
                    store_commit.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            if let Ok(next_doc) =
                                color_lab::set_trns_raw16(&tab.doc, &next_vals[..count])
                            {
                                tab.push_edit(
                                    tr(lang, "修改 tRNS 透明色键", "Update tRNS key"),
                                    next_doc,
                                );
                                cx.notify();
                            }
                        }
                    });
                },
            );

            editors_col = editors_col.child(
                div()
                    .flex()
                    .items_end()
                    .gap(px(10.0))
                    .w_full()
                    .child(div().flex_1().min_w_0().child(slider))
                    .child(
                        div()
                            .w(px(110.0))
                            .flex_shrink_0()
                            .child(self.trns_raw_inputs[idx].clone()),
                    ),
            );
        }

        subcard_box(theme)
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .child(section_heading(
                        match lang {
                            Lang::Zh => format!(
                                "非索引透明色键 tRNS（{} · {}-bit）",
                                color_type_label(color_type, lang),
                                bit_depth
                            ),
                            Lang::En => format!(
                                "Non-Indexed Transparency Key ({} · {}-bit)",
                                color_type_label(color_type, lang),
                                bit_depth
                            ),
                        },
                        theme,
                    ))
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(render_alpha_swatch(preview_rgb, 255, 28.0, 6.0, true, theme))
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_xs()
                                    .text_color(theme.text_secondary)
                                    .child(format_rgb_hex(preview_rgb)),
                            ),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "与该样本值完全匹配的像素将被解码为全透明（支持 1/2/4/8/16-bit 原生精度）。",
                        "Pixels matching this exact native sample value decode as fully transparent (1..16-bit).",
                    )),
            )
            .child(editors_col)
            .child(
                div()
                    .flex()
                    .justify_end()
                    .pt(px(4.0))
                    .child(
                        rounded_button_with_icon(
                            "cem-trns-raw16-save",
                            IconName::Check,
                            tr(lang, "写入 tRNS 透明色键", "Save tRNS Key"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.apply_non_indexed_trns_save(is_rgb, max_val, cx);
                        })),
                    ),
            )
    }

    // -----------------------------------------------------------------------
    // 2.2 Multi-Line Text Studio (tEXt / zTXt / iTXt)
    // -----------------------------------------------------------------------

    fn render_text_studio(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let target_type = self.text_target_type;
        let full_text = join_multiline_text(&self.text_lines);
        let total_chars = full_text.chars().count();
        let total_utf8_bytes = full_text.len();
        let line_count = self.text_lines.len();
        let active_line = self.text_active_line.min(line_count.saturating_sub(1));
        let kw_cur = self.text_keyword_input.read(cx).value().to_string();

        // Detect AI Prompt metadata on current edited keyword & text
        let ai_info = {
            let mut probe_doc = PngDocument::new_empty();
            let probe_chunk = metadata::make_text_chunk(&mut probe_doc, &kw_cur, &full_text);
            probe_doc.chunks.push(probe_chunk);
            metadata::extract_ai_info(&probe_doc)
        };

        let ratio_str = if (chunk.chunk_type == ChunkType::ZTXT
            || (chunk.chunk_type == ChunkType::ITXT && self.text_itxt_compressed))
            && total_utf8_bytes > 0
        {
            let pct = (chunk.data.len() as f64 / total_utf8_bytes as f64) * 100.0;
            format!("{pct:.0}%")
        } else {
            "100%".to_string()
        };

        // Format switcher pills
        let format_pills = segmented_pill_container(theme)
            .child(
                segmented_pill_item(
                    "cem-text-fmt-text",
                    tr(lang, "tEXt (未压缩 Latin-1)", "tEXt (Plain Latin-1)"),
                    target_type == ChunkType::TEXT,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.text_target_type = ChunkType::TEXT;
                    this.text_itxt_compressed = false;
                    cx.notify();
                })),
            )
            .child(
                segmented_pill_item(
                    "cem-text-fmt-ztxt",
                    tr(lang, "zTXt (zlib 压缩)", "zTXt (zlib)"),
                    target_type == ChunkType::ZTXT,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.text_target_type = ChunkType::ZTXT;
                    this.text_itxt_compressed = true;
                    cx.notify();
                })),
            )
            .child(
                segmented_pill_item(
                    "cem-text-fmt-itxt",
                    tr(lang, "iTXt (UTF-8 国际化)", "iTXt (UTF-8)"),
                    target_type == ChunkType::ITXT,
                    theme,
                )
                .on_click(cx.listener(|this, _, _, cx| {
                    this.text_target_type = ChunkType::ITXT;
                    cx.notify();
                })),
            );

        // Metadata fields row
        let mut meta_row = div().flex().items_end().gap(px(10.0)).w_full().child(
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(4.0))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme.text_secondary)
                        .child(tr(lang, "关键词 Keyword", "Keyword")),
                )
                .child(self.text_keyword_input.clone()),
        );

        if target_type == ChunkType::ITXT {
            let is_comp = self.text_itxt_compressed;
            meta_row = meta_row
                .child(
                    div()
                        .w(px(120.0))
                        .flex_shrink_0()
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.text_secondary)
                                .child(tr(lang, "语言标签", "Language")),
                        )
                        .child(self.text_lang_input.clone()),
                )
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .text_xs()
                                .text_color(theme.text_secondary)
                                .child(tr(lang, "译名关键词", "Translated Keyword")),
                        )
                        .child(self.text_trans_kw_input.clone()),
                )
                .child(
                    compact_button(
                        "cem-itxt-comp-toggle",
                        if is_comp {
                            tr(lang, "zlib 压缩：开", "zlib: On")
                        } else {
                            tr(lang, "zlib 压缩：关", "zlib: Off")
                        },
                        ButtonVariant::SoftAccent,
                        is_comp,
                        theme,
                    )
                    .h(px(34.0))
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.text_itxt_compressed = !this.text_itxt_compressed;
                        cx.notify();
                    })),
                );
        }

        // Line toolbar
        let full_text_for_copy = full_text.clone();
        let full_text_for_export = full_text.clone();
        let export_txt_name = format!(
            "{}.txt",
            if kw_cur.trim().is_empty() {
                "chunk_text"
            } else {
                kw_cur.trim()
            }
        );

        let line_toolbar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(6.0))
            .w_full()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(
                        compact_button(
                            "cem-text-add-line",
                            tr(lang, "+ 新增行", "+ Add Line"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.insert_text_line_after_active(cx);
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-text-del-line",
                            IconName::Trash,
                            tr(lang, "删除当前行", "Delete Line"),
                            ButtonVariant::Danger,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.delete_active_text_line(cx);
                        })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .child(
                        compact_button_with_icon(
                            "cem-text-paste-all",
                            IconName::FileText,
                            tr(lang, "粘贴剪贴板全文", "Paste Full"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.paste_full_text_from_clipboard(cx);
                        })),
                    )
                    .child(
                        compact_button(
                            "cem-text-copy-all",
                            tr(lang, "复制全文", "Copy All"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            cx.write_to_clipboard(ClipboardItem::new_string(
                                full_text_for_copy.clone(),
                            ));
                            this.store.update(cx, |s, cx| {
                                s.prefs.show_toast(
                                    ToastLevel::Success,
                                    tr(s.prefs.lang, "已复制全文到剪贴板", "Copied full text"),
                                );
                                cx.notify();
                            });
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-text-import-txt",
                            IconName::FolderOpen,
                            tr(lang, "从 .txt 导入", "Import .txt"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.import_text_file(cx);
                        })),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-text-export-txt",
                            IconName::Download,
                            tr(lang, "导出 .txt", "Export .txt"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(26.0))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let title = tr(lang, "导出文本为 .txt", "Export Text to .txt").to_string();
                            this.export_bytes_dialog(
                                title,
                                export_txt_name.clone(),
                                full_text_for_export.as_bytes().to_vec(),
                                "文本文件",
                                "text file",
                                cx,
                            );
                        })),
                    ),
            );

        // Scrollable line-numbered multi-line viewer/selector
        let mut lines_list = div().flex().flex_col().gap(px(2.0)).w_full();
        for (idx, line) in self.text_lines.iter().enumerate() {
            let is_active = idx == active_line;
            let hover_bg = theme.surface_hover;
            let display_line = if line.is_empty() {
                " ".to_string()
            } else {
                line.clone()
            };
            lines_list = lines_list.child(
                div()
                    .id(("cem-text-line-row", idx as u64))
                    .flex()
                    .items_start()
                    .gap(px(8.0))
                    .w_full()
                    .px(px(8.0))
                    .py(px(3.5))
                    .rounded(px(6.0))
                    .bg(if is_active {
                        theme.accent_soft
                    } else {
                        theme.card_bg.opacity(0.0)
                    })
                    .border_1()
                    .border_color(if is_active {
                        theme.accent_border
                    } else {
                        theme.card_bg.opacity(0.0)
                    })
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.select_text_line(idx, cx);
                    }))
                    .child(
                        div()
                            .w(px(30.0))
                            .flex_shrink_0()
                            .font(mono_font())
                            .text_size(px(10.5))
                            .text_color(if is_active {
                                theme.accent
                            } else {
                                theme.text_muted
                            })
                            .child(format!("{:>3}", idx + 1)),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .font(mono_font())
                            .text_size(px(11.5))
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .child(display_line),
                    ),
            );
        }

        // Collapsible AI Prompt Quick View
        let ai_strip = ai_info.map(|ai| {
            let expanded = self.text_ai_expanded;
            let mut card = div()
                .flex()
                .flex_col()
                .gap(px(6.0))
                .w_full()
                .p(px(10.0))
                .rounded(px(10.0))
                .bg(theme.indigo_soft)
                .border_1()
                .border_color(theme.indigo.opacity(0.30))
                .child(
                    div()
                        .id("cem-text-ai-toggle")
                        .flex()
                        .items_center()
                        .justify_between()
                        .w_full()
                        .cursor_pointer()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.text_ai_expanded = !this.text_ai_expanded;
                            cx.notify();
                        }))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(6.0))
                                .child(icon(IconName::Sparkles, 14.0, theme.indigo))
                                .child(
                                    div()
                                        .font(ui_font_semibold())
                                        .text_xs()
                                        .text_color(theme.indigo)
                                        .child(tr(
                                            lang,
                                            "AI Prompt 结构化速览",
                                            "AI Prompt Quick View",
                                        )),
                                )
                                .child(pill_badge(
                                    ai.source.label(),
                                    theme.card_bg,
                                    theme.indigo,
                                )),
                        )
                        .child(icon(
                            if expanded {
                                IconName::ChevronDown
                            } else {
                                IconName::ChevronRight
                            },
                            14.0,
                            theme.indigo,
                        )),
                );

            if expanded {
                let mut pills = div().flex().flex_wrap().gap(px(5.0));
                if let Some(m) = ai.model {
                    pills = pills.child(pill_badge(format!("Model: {m}"), theme.card_bg, theme.text_primary));
                }
                if let Some(s) = ai.sampler {
                    pills = pills.child(pill_badge(format!("Sampler: {s}"), theme.card_bg, theme.text_primary));
                }
                if let Some(st) = ai.steps {
                    pills = pills.child(pill_badge(format!("Steps: {st}"), theme.card_bg, theme.text_primary));
                }
                if let Some(cfg) = ai.cfg_scale {
                    pills = pills.child(pill_badge(format!("CFG: {cfg}"), theme.card_bg, theme.text_primary));
                }
                if let Some(seed) = ai.seed {
                    pills = pills.child(pill_badge(format!("Seed: {seed}"), theme.card_bg, theme.text_primary));
                }
                card = card.child(pills);
                if let Some(pos) = ai.positive_prompt {
                    let preview: String = pos.chars().take(240).collect();
                    card = card.child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(16.0))
                            .text_color(theme.text_primary)
                            .child(format!("+ {preview}")),
                    );
                }
                if let Some(neg) = ai.negative_prompt {
                    let preview: String = neg.chars().take(160).collect();
                    card = card.child(
                        div()
                            .text_size(px(11.0))
                            .line_height(px(16.0))
                            .text_color(theme.text_secondary)
                            .child(format!("- {preview}")),
                    );
                }
            }
            card
        });

        div()
            .flex()
            .flex_col()
            .gap(px(10.0))
            .w_full()
            .min_w_0()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .flex_wrap()
                    .child(format_pills)
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.0))
                            .text_color(theme.text_muted)
                            .whitespace_nowrap()
                            .child(format!(
                                "{line_count} {} · {total_chars} {} · {} · {ratio_str}",
                                tr(lang, "行", "lines"),
                                tr(lang, "字符", "chars"),
                                format_bytes(total_utf8_bytes)
                            )),
                    ),
            )
            .child(meta_row)
            .child(line_toolbar)
            // Active line editor
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .child(pill_badge(
                        match lang {
                            Lang::Zh => format!("第 {} 行", active_line + 1),
                            Lang::En => format!("Line {}", active_line + 1),
                        },
                        theme.accent_soft,
                        theme.accent,
                    ))
                    .child(div().flex_1().min_w_0().child(self.text_line_input.clone())),
            )
            // Line-numbered multi-line scrollable canvas
            .child(
                div()
                    .id("cem-text-lines-scroll")
                    .w_full()
                    .h(px(210.0))
                    .overflow_y_scroll()
                    .track_scroll(&self.text_lines_scroll_handle)
                    .p(px(6.0))
                    .rounded(px(10.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .child(lines_list),
            )
            .when_some(ai_strip, |el, strip| el.child(strip))
            // Commit footer
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(10.0))
                    .pt(px(2.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(theme.text_muted)
                            .child(tr(
                                lang,
                                "点击任意行即可在上方编辑；按 Enter 可在当前行后新增一行。",
                                "Click any line to edit above; press Enter to insert a new line below.",
                            )),
                    )
                    .child(
                        rounded_button_with_icon(
                            "cem-text-save-btn",
                            IconName::Check,
                            tr(lang, "保存并写入数据块", "Save & Write Chunk"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.apply_text_chunk_save(chunk_id, cx);
                        })),
                    ),
            )
    }

    // -----------------------------------------------------------------------
    // 2.3 Critical & Color Metadata Studio
    // -----------------------------------------------------------------------

    fn render_ihdr_editor(
        &self,
        chunk: &PngChunk,
        safety_mode: EditSafetyMode,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let Ok(ihdr) = IhdrInfo::from_bytes(&chunk.data) else {
            return subcard_box(theme).child(
                div()
                    .text_xs()
                    .text_color(theme.danger)
                    .child(tr(
                        lang,
                        "IHDR 载荷长度异常（规范应为 13 字节），请切换至「16 字节 Hex」检视。",
                        "Malformed IHDR payload (expected 13 bytes); inspect in 16-Byte Hex.",
                    )),
            );
        };

        let is_free = safety_mode == EditSafetyMode::FreeExperiment;
        let stride = ihdr.scanline_byte_len(ihdr.width).saturating_add(1);
        let raw_idat_est = stride.saturating_mul(ihdr.height as usize);
        let interlace_str = match ihdr.interlace {
            0 => tr(lang, "0 · 无交错 (None)", "0 · None"),
            1 => tr(lang, "1 · Adam7 交错", "1 · Adam7"),
            _ => tr(lang, "非标准值", "Non-standard"),
        };

        let apply_ihdr = |store: &Entity<AppStore>,
                          chunk_id: ChunkId,
                          next: IhdrInfo,
                          desc_zh: &'static str,
                          desc_en: &'static str,
                          cx: &mut Context<Self>| {
            store.update(cx, |store, cx| {
                let lang = store.prefs.lang;
                let Some(tab) = store.active_tab_mut() else {
                    return;
                };
                let mut new_doc = tab.doc.clone();
                if new_doc
                    .replace_chunk_data(chunk_id, next.to_bytes().to_vec(), true)
                    .is_ok()
                {
                    tab.push_edit(tr(lang, desc_zh, desc_en), new_doc);
                    cx.notify();
                }
            });
        };

        let mut root = div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(metric_tile(
                        tr(lang, "宽度 Width", "Width"),
                        format!("{} px", ihdr.width),
                        theme.accent,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "高度 Height", "Height"),
                        format!("{} px", ihdr.height),
                        theme.accent,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "位深 Bit Depth", "Bit Depth"),
                        format!("{}-bit", ihdr.bit_depth),
                        theme.teal,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "行步长 Stride", "Scanline Stride"),
                        format!("{stride} B"),
                        theme.info,
                        theme,
                    )),
            )
            .child(
                subcard_box(theme)
                    .child(key_value_row(
                        tr(lang, "色彩模式 Color Type", "Color Type"),
                        format!(
                            "{} ({})",
                            color_type_label(ihdr.color_type, lang),
                            ihdr.color_type.as_u8()
                        ),
                        theme,
                    ))
                    .child(key_value_row(
                        tr(lang, "交错方式 Interlace", "Interlace"),
                        interlace_str,
                        theme,
                    ))
                    .child(key_value_row(
                        tr(lang, "压缩 / 滤波方法", "Compression / Filter"),
                        format!("{} / {}", ihdr.compression, ihdr.filter),
                        theme,
                    ))
                    .child(key_value_row(
                        tr(lang, "理论解压流大小", "Expected Raw IDAT"),
                        format!("{} ({raw_idat_est} B)", format_bytes(raw_idat_est)),
                        theme,
                    )),
            );

        if !is_free {
            root = root.child(
                subcard_box(theme)
                    .child(
                        div()
                            .text_xs()
                            .line_height(px(18.0))
                            .text_color(theme.text_secondary)
                            .child(tr(
                                lang,
                                "当前处于安全保护模式。解锁「自由实验」可直接修改 IHDR 宽高、位深、色彩模式与交错位进行结构实验。",
                                "Safe mode is active. Unlock Free Experiment to directly edit IHDR dimensions, bit depth, color type, and interlace.",
                            )),
                    )
                    .child(
                        rounded_button_with_icon(
                            "cem-ihdr-unlock",
                            IconName::Unlock,
                            tr(lang, "解锁自由实验模式", "Unlock Free Experiment"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                if let Some(tab) = s.active_tab_mut() {
                                    tab.safety_mode = EditSafetyMode::FreeExperiment;
                                    s.prefs.show_toast(
                                        ToastLevel::Warning,
                                        tr(
                                            s.prefs.lang,
                                            "已解锁自由实验模式，现可编辑 IHDR 字段",
                                            "Free Experiment unlocked; IHDR fields are now editable",
                                        ),
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            );
        } else {
            let store_bd = self.store.clone();
            let store_ct = self.store.clone();
            let store_int = self.store.clone();

            let mut bd_row = div().flex().gap(px(6.0)).w_full();
            for bd in [1u8, 2, 4, 8, 16] {
                let s = store_bd.clone();
                bd_row = bd_row.child(
                    compact_button(
                        ("cem-ihdr-bd", bd as u64),
                        format!("{bd}-bit"),
                        ButtonVariant::Secondary,
                        ihdr.bit_depth == bd,
                        theme,
                    )
                    .flex_1()
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let mut next = ihdr;
                        next.bit_depth = bd;
                        apply_ihdr(&s, chunk_id, next, "修改 IHDR 位深", "Change IHDR bit depth", cx);
                    })),
                );
            }

            let mut ct_row = div().flex().flex_wrap().gap(px(6.0)).w_full();
            for (ct_opt, lbl) in [
                (ColorType::Grayscale, "0 Gray"),
                (ColorType::Rgb, "2 RGB"),
                (ColorType::Indexed, "3 Indexed"),
                (ColorType::GrayscaleAlpha, "4 Gray+A"),
                (ColorType::Rgba, "6 RGBA"),
            ] {
                let s = store_ct.clone();
                ct_row = ct_row.child(
                    compact_button(
                        ("cem-ihdr-ct", ct_opt.as_u8() as u64),
                        lbl,
                        ButtonVariant::Secondary,
                        ihdr.color_type == ct_opt,
                        theme,
                    )
                    .on_click(cx.listener(move |_, _, _, cx| {
                        let mut next = ihdr;
                        next.color_type = ct_opt;
                        apply_ihdr(
                            &s,
                            chunk_id,
                            next,
                            "修改 IHDR 色彩模式",
                            "Change IHDR color type",
                            cx,
                        );
                    })),
                );
            }

            root = root.child(
                subcard_box(theme)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .child(
                                icon_label(
                                    IconName::Zap,
                                    tr(lang, "IHDR 自由实验编辑器", "IHDR Free Experiment Editor"),
                                    13.0,
                                    theme.warning,
                                )
                                .font(ui_font_semibold())
                                .text_xs(),
                            )
                            .child(
                                compact_button_with_icon(
                                    "cem-ihdr-lock",
                                    IconName::Lock,
                                    tr(lang, "恢复安全模式", "Lock Safe Mode"),
                                    ButtonVariant::Ghost,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        if let Some(tab) = s.active_tab_mut() {
                                            tab.safety_mode = EditSafetyMode::Guided;
                                            cx.notify();
                                        }
                                    });
                                })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_end()
                            .gap(px(8.0))
                            .w_full()
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child(tr(lang, "宽度 Width", "Width")),
                                    )
                                    .child(self.ihdr_w_input.clone()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child(tr(lang, "高度 Height", "Height")),
                                    )
                                    .child(self.ihdr_h_input.clone()),
                            )
                            .child(
                                rounded_button(
                                    "cem-ihdr-apply-dims",
                                    tr(lang, "写入尺寸", "Apply W×H"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.apply_ihdr_dims_input(chunk_id, ihdr, cx);
                                })),
                            ),
                    )
                    .child(bd_row)
                    .child(ct_row)
                    .child(
                        compact_button(
                            "cem-ihdr-interlace",
                            if ihdr.interlace == 0 {
                                tr(lang, "切换交错：无交错 → Adam7 (1)", "Interlace: None -> Adam7 (1)")
                            } else {
                                tr(lang, "切换交错：Adam7 → 无交错 (0)", "Interlace: Adam7 -> None (0)")
                            },
                            ButtonVariant::Secondary,
                            ihdr.interlace == 1,
                            theme,
                        )
                        .on_click(cx.listener(move |_, _, _, cx| {
                            let mut next = ihdr;
                            next.interlace = if ihdr.interlace == 0 { 1 } else { 0 };
                            apply_ihdr(
                                &store_int,
                                chunk_id,
                                next,
                                "切换 IHDR 交错方式",
                                "Toggle IHDR interlace",
                                cx,
                            );
                        })),
                    ),
            );
        }

        root
    }

    fn render_chrm_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chrm = ChrmInfo::from_bytes(&chunk.data).unwrap_or_else(|_| ChrmInfo::srgb_default());
        let is_valid = chunk.data.len() == 32;

        let make_pair_card = |title: &'static str,
                              accent: Hsla,
                              x_idx: usize,
                              y_idx: usize,
                              raw_x: u32,
                              raw_y: u32| {
            div()
                .flex_1()
                .min_w_0()
                .flex()
                .flex_col()
                .gap(px(8.0))
                .p(px(12.0))
                .rounded(px(10.0))
                .bg(theme.subcard_bg)
                .border_1()
                .border_color(theme.border_subtle)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap(px(6.0))
                        .child(
                            div()
                                .size(px(8.0))
                                .rounded(px(RADIUS_PILL))
                                .bg(accent)
                                .flex_shrink_0(),
                        )
                        .child(
                            div()
                                .font(ui_font_semibold())
                                .text_xs()
                                .text_color(theme.text_primary)
                                .child(title),
                        ),
                )
                .child(
                    div()
                        .flex()
                        .gap(px(8.0))
                        .w_full()
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(3.0))
                                .child(
                                    div()
                                        .font(mono_font())
                                        .text_size(px(10.5))
                                        .text_color(theme.text_muted)
                                        .child(format!("x ({raw_x})")),
                                )
                                .child(self.chrm_inputs[x_idx].clone()),
                        )
                        .child(
                            div()
                                .flex_1()
                                .min_w_0()
                                .flex()
                                .flex_col()
                                .gap(px(3.0))
                                .child(
                                    div()
                                        .font(mono_font())
                                        .text_size(px(10.5))
                                        .text_color(theme.text_muted)
                                        .child(format!("y ({raw_y})")),
                                )
                                .child(self.chrm_inputs[y_idx].clone()),
                        ),
                )
        };

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .child(section_heading(
                        tr(
                            lang,
                            "CIE 原色色度与白点坐标 (cHRM · 8 × uint32)",
                            "CIE Primary Chromaticities & White Point (cHRM)",
                        ),
                        theme,
                    ))
                    .child(pill_badge(
                        if is_valid {
                            "32 B OK"
                        } else {
                            tr(lang, "长度非 32 B", "Non-32B")
                        },
                        if is_valid {
                            theme.success_soft
                        } else {
                            theme.warning_soft
                        },
                        if is_valid {
                            theme.success
                        } else {
                            theme.warning
                        },
                    )),
            )
            .child(
                div()
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "支持直接输入 CIE 小数（如 0.31270）或 PNG 缩放整数（×100000，如 31270）。",
                        "Accepts CIE decimals (e.g. 0.31270) or scaled PNG integers (x100000, e.g. 31270).",
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(10.0))
                    .w_full()
                    .child(make_pair_card(
                        tr(lang, "白点 White Point", "White Point"),
                        theme.text_secondary,
                        0,
                        1,
                        chrm.white_x,
                        chrm.white_y,
                    ))
                    .child(make_pair_card(
                        tr(lang, "红原色 Red Primary", "Red Primary"),
                        theme.danger,
                        2,
                        3,
                        chrm.red_x,
                        chrm.red_y,
                    )),
            )
            .child(
                div()
                    .flex()
                    .gap(px(10.0))
                    .w_full()
                    .child(make_pair_card(
                        tr(lang, "绿原色 Green Primary", "Green Primary"),
                        theme.success,
                        4,
                        5,
                        chrm.green_x,
                        chrm.green_y,
                    ))
                    .child(make_pair_card(
                        tr(lang, "蓝原色 Blue Primary", "Blue Primary"),
                        theme.accent,
                        6,
                        7,
                        chrm.blue_x,
                        chrm.blue_y,
                    )),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(8.0))
                    .pt(px(4.0))
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .child(
                                compact_button_with_icon(
                                    "cem-chrm-srgb-preset",
                                    IconName::Sparkles,
                                    tr(lang, "应用 sRGB 标准色度", "Apply sRGB Default"),
                                    ButtonVariant::SoftAccent,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    let srgb = ChrmInfo::srgb_default();
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            color_lab::set_chrm(&mut next, srgb);
                                            tab.push_edit(
                                                tr(lang, "应用 sRGB 标准 cHRM 色度", "Apply sRGB cHRM"),
                                                next,
                                            );
                                            s.prefs.show_toast(
                                                ToastLevel::Success,
                                                tr(
                                                    lang,
                                                    "已填入并写入 sRGB / Rec.709 D65 标准色度",
                                                    "Applied standard sRGB / Rec.709 D65 chromaticities",
                                                ),
                                            );
                                            cx.notify();
                                        }
                                    });
                                })),
                            )
                            .child(
                                compact_button_with_icon(
                                    "cem-chrm-remove",
                                    IconName::Trash,
                                    tr(lang, "移除 cHRM", "Remove cHRM"),
                                    ButtonVariant::Danger,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(|this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            if color_lab::remove_chrm(&mut next) {
                                                tab.push_edit(
                                                    tr(lang, "移除 cHRM 数据块", "Remove cHRM"),
                                                    next,
                                                );
                                                s.close_chunk_editor_modal();
                                                s.prefs.show_toast(
                                                    ToastLevel::Success,
                                                    tr(lang, "已移除 cHRM 数据块", "Removed cHRM chunk"),
                                                );
                                                cx.notify();
                                            }
                                        }
                                    });
                                })),
                            ),
                    )
                    .child(
                        rounded_button_with_icon(
                            "cem-chrm-save",
                            IconName::Check,
                            tr(lang, "保存 cHRM", "Save cHRM"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_chrm_save(cx);
                        })),
                    ),
            )
    }

    fn render_gama_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let raw_u32 = if chunk.data.len() >= 4 {
            u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]])
        } else {
            45_455
        };
        let gamma = (raw_u32 as f32 / 100_000.0).clamp(0.05, 5.0);
        let inv_gamma = if gamma > 0.001 { 1.0 / gamma } else { 0.0 };

        let store_live = self.store.clone();
        let store_commit = self.store.clone();
        let snap_live = self.gamma_drag_snapshot.clone();
        let snap_commit = self.gamma_drag_snapshot.clone();

        let slider = render_inline_slider(
            "cem-gama-slider",
            &self.gamma_slider,
            tr(lang, "伽马值 (gAMA)", "Gamma (gAMA)"),
            format!("{gamma:.5}"),
            0.15,
            2.20,
            Some(0.005),
            gamma,
            Some(theme.warning),
            theme,
            move |val, _window, cx| {
                store_live.update(cx, |s, cx| {
                    if let Some(tab) = s.active_tab_mut() {
                        if snap_live.borrow().is_none() {
                            *snap_live.borrow_mut() = Some(tab.doc.clone());
                        }
                        let mut next = tab.doc.clone();
                        color_lab::set_gamma(&mut next, val);
                        tab.apply_live_doc(next);
                        cx.notify();
                    }
                });
            },
            move |val, _window, cx| {
                let prev = snap_commit.borrow_mut().take();
                store_commit.update(cx, |s, cx| {
                    let lang = s.prefs.lang;
                    if let Some(tab) = s.active_tab_mut() {
                        let mut next = tab.doc.clone();
                        color_lab::set_gamma(&mut next, val);
                        if let Some(orig) = prev {
                            tab.doc = orig;
                        }
                        tab.push_edit(
                            match lang {
                                Lang::Zh => format!("修改 gAMA 为 {val:.5}"),
                                Lang::En => format!("Set gAMA to {val:.5}"),
                            },
                            next,
                        );
                        cx.notify();
                    }
                });
            },
        );

        let presets = [
            ("sRGB 1/2.2", 1.0_f32 / 2.2),
            ("Mac 1/1.8", 1.0_f32 / 1.8),
            ("Linear 1.0", 1.0_f32),
            ("Dark 2.2", 2.2_f32),
        ];
        let mut preset_row = div().flex().gap(px(8.0)).w_full();
        for (idx, (lbl, val)) in presets.into_iter().enumerate() {
            let active = (gamma - val).abs() < 0.015;
            preset_row = preset_row.child(
                compact_button(
                    ("cem-gama-preset", idx as u64),
                    lbl,
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .flex_1()
                .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                    this.store.update(cx, |s, cx| {
                        if let Some(tab) = s.active_tab_mut() {
                            if *hovered {
                                tab.set_hover_preview(HoverPreviewEffect::OverrideGamma(val));
                            } else {
                                tab.clear_hover_preview();
                            }
                            cx.notify();
                        }
                    });
                }))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            color_lab::set_gamma(&mut next, val);
                            tab.push_edit(
                                match lang {
                                    Lang::Zh => format!("设置 gAMA 为 {lbl}"),
                                    Lang::En => format!("Set gAMA to {lbl}"),
                                },
                                next,
                            );
                            cx.notify();
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .gap(px(10.0))
                    .w_full()
                    .child(metric_tile(
                        tr(lang, "原始编码 uint32", "Raw uint32"),
                        format!("{raw_u32} (0x{raw_u32:08X})"),
                        theme.warning,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "等效显示 Gamma", "Display Gamma"),
                        format!("{gamma:.5} (1/{inv_gamma:.2})"),
                        theme.accent,
                        theme,
                    )),
            )
            .child(subcard_box(theme).child(slider).child(preset_row))
    }

    fn render_srgb_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let intent = chunk.data.first().copied().unwrap_or(0);
        let mut list = div().flex().flex_col().gap(px(8.0)).w_full();
        for i in 0u8..4 {
            let active = intent == i;
            let hover_bg = theme.surface_hover;
            list = list.child(
                div()
                    .id(("cem-srgb-card", i as u64))
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap(px(12.0))
                    .w_full()
                    .p(px(12.0))
                    .rounded(px(10.0))
                    .bg(if active {
                        theme.accent_soft
                    } else {
                        theme.subcard_bg
                    })
                    .border_1()
                    .border_color(if active {
                        theme.accent
                    } else {
                        theme.border_subtle
                    })
                    .cursor_pointer()
                    .hover(move |s| s.bg(hover_bg))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            if let Some(tab) = s.active_tab_mut() {
                                let mut next = tab.doc.clone();
                                color_lab::set_srgb(&mut next, i);
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => format!("设置 sRGB 渲染意图为 {i}"),
                                        Lang::En => format!("Set sRGB intent to {i}"),
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        });
                    }))
                    .child(
                        div()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .flex_1()
                            .min_w_0()
                            .child(
                                div()
                                    .font(ui_font_semibold())
                                    .text_xs()
                                    .text_color(if active {
                                        theme.accent
                                    } else {
                                        theme.text_primary
                                    })
                                    .child(srgb_intent_label(i, lang)),
                            )
                            .child(
                                div()
                                    .text_xs()
                                    .text_color(theme.text_secondary)
                                    .child(srgb_intent_desc(i, lang)),
                            ),
                    )
                    .when(active, |el| el.child(icon(IconName::Check, 16.0, theme.accent))),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(10.0))
            .w_full()
            .child(section_heading(
                tr(lang, "sRGB 渲染意图 (Rendering Intent)", "sRGB Rendering Intent"),
                theme,
            ))
            .child(list)
    }

    fn render_bkgd_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let ihdr = doc.parse_ihdr();
        let bit_depth = ihdr.map(|h| h.bit_depth).unwrap_or(8);
        let color_type = ihdr.map(|h| h.color_type).unwrap_or(ColorType::Rgba);
        let current_rgb = parse_bkgd_rgb_direct(doc, chunk).unwrap_or([255, 255, 255]);

        let swatches: [[u8; 3]; 10] = [
            [255, 255, 255],
            [251, 247, 240],
            [226, 232, 240],
            [148, 163, 184],
            [30, 36, 48],
            [15, 23, 42],
            [253, 232, 236],
            [37, 99, 235],
            [16, 185, 129],
            [245, 158, 11],
        ];
        let mut swatch_row = div().flex().flex_wrap().gap(px(8.0));
        for (i, sw) in swatches.into_iter().enumerate() {
            swatch_row = swatch_row.child(
                color_swatch_chip(("cem-bkgd-sw", i as u64), sw, current_rgb == sw, 28.0, theme)
                    .on_hover(cx.listener(move |this, hovered: &bool, _, cx| {
                        this.store.update(cx, |s, cx| {
                            if let Some(tab) = s.active_tab_mut() {
                                if *hovered {
                                    tab.set_hover_preview(HoverPreviewEffect::OverrideBkgd(sw));
                                } else {
                                    tab.clear_hover_preview();
                                }
                                cx.notify();
                            }
                        });
                    }))
                    .on_click(cx.listener(move |this, _, _, cx| {
                        this.store.update(cx, |s, cx| {
                            let lang = s.prefs.lang;
                            if let Some(tab) = s.active_tab_mut() {
                                let mut next = tab.doc.clone();
                                color_lab::set_bkgd_rgb(&mut next, sw);
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => format!("设置 bKGD 为 {}", format_rgb_hex(sw)),
                                        Lang::En => format!("Set bKGD to {}", format_rgb_hex(sw)),
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        });
                    })),
            );
        }

        let mut root = div().flex().flex_col().gap(px(12.0)).w_full().child(
            subcard_box(theme)
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .child(section_heading(
                            tr(lang, "默认背景色 (bKGD)", "Default Background Color (bKGD)"),
                            theme,
                        ))
                        .child(
                            div()
                                .flex()
                                .items_center()
                                .gap(px(8.0))
                                .child(render_alpha_swatch(current_rgb, 255, 24.0, 6.0, true, theme))
                                .child(
                                    div()
                                        .font(mono_font())
                                        .text_xs()
                                        .text_color(theme.text_primary)
                                        .child(format_rgb_hex(current_rgb)),
                                ),
                        ),
                )
                .child(swatch_row),
        );

        // Full 16-bit native sample editor when bit_depth == 16 (non-indexed)
        if bit_depth == 16 && color_type != ColorType::Indexed {
            let is_rgb = matches!(color_type, ColorType::Rgb | ColorType::Rgba);
            let mut row = div().flex().items_end().gap(px(8.0)).w_full();
            let labels: &[&str] = if is_rgb {
                &["R (0..=65535)", "G (0..=65535)", "B (0..=65535)"]
            } else {
                &["Gray (0..=65535)"]
            };
            for (idx, &lbl) in labels.iter().enumerate() {
                row = row.child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .flex()
                        .flex_col()
                        .gap(px(4.0))
                        .child(
                            div()
                                .font(mono_font())
                                .text_size(px(11.0))
                                .text_color(theme.text_secondary)
                                .child(lbl),
                        )
                        .child(self.bkgd_raw_inputs[idx].clone()),
                );
            }
            row = row.child(
                rounded_button_with_icon(
                    "cem-bkgd-raw16-save",
                    IconName::Check,
                    tr(lang, "写入 16-bit bKGD", "Save 16-bit bKGD"),
                    ButtonVariant::Primary,
                    false,
                    theme,
                )
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.apply_bkgd_raw16_save(is_rgb, u16::MAX, cx);
                })),
            );

            root = root.child(
                subcard_box(theme)
                    .child(section_heading(
                        tr(
                            lang,
                            "原生 16-bit 精度数值（set_bkgd_raw16）",
                            "Native 16-bit Sample Values",
                        ),
                        theme,
                    ))
                    .child(row),
            );
        } else {
            // Clean R/G/B nudge controls for 8-bit/sub-8-bit/indexed
            let make_nudge = |ch_idx: usize, name: &'static str, cur_val: u8| {
                let mut row = div().flex().items_center().gap(px(6.0)).w_full().child(
                    div()
                        .w(px(56.0))
                        .flex_shrink_0()
                        .font(mono_font())
                        .text_xs()
                        .text_color(theme.text_secondary)
                        .child(format!("{name}: {cur_val:3}")),
                );
                for delta in [-32i16, -8, -1, 1, 8, 32] {
                    let lbl = if delta > 0 {
                        format!("+{delta}")
                    } else {
                        format!("{delta}")
                    };
                    row = row.child(
                        compact_button(
                            ("cem-bkgd-nudge", (ch_idx as u64) * 200 + (delta + 64) as u64),
                            lbl,
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .font(mono_font())
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next_rgb = current_rgb;
                                    next_rgb[ch_idx] =
                                        (next_rgb[ch_idx] as i16 + delta).clamp(0, 255) as u8;
                                    let mut next = tab.doc.clone();
                                    color_lab::set_bkgd_rgb(&mut next, next_rgb);
                                    tab.push_edit(
                                        tr(lang, "微调 bKGD 背景色", "Adjust bKGD RGB"),
                                        next,
                                    );
                                    cx.notify();
                                }
                            });
                        })),
                    );
                }
                row
            };

            root = root.child(
                subcard_box(theme)
                    .child(make_nudge(0, "R", current_rgb[0]))
                    .child(make_nudge(1, "G", current_rgb[1]))
                    .child(make_nudge(2, "B", current_rgb[2])),
            );
        }

        root
    }

    fn render_phys_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (ppu_x, ppu_y, unit) = if chunk.data.len() >= 9 {
            (
                u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]]),
                u32::from_be_bytes([chunk.data[4], chunk.data[5], chunk.data[6], chunk.data[7]]),
                chunk.data[8],
            )
        } else {
            (3780, 3780, 1)
        };
        let dpi_x = (ppu_x as f32 * 0.0254).round() as u32;
        let dpi_y = (ppu_y as f32 * 0.0254).round() as u32;
        let print_cm = doc.parse_ihdr().and_then(|h| {
            if unit == 1 && ppu_x > 0 && ppu_y > 0 {
                let w = (h.width as f32 / ppu_x as f32) * 100.0;
                let ht = (h.height as f32 / ppu_y as f32) * 100.0;
                Some(format!("{w:.2} × {ht:.2} cm"))
            } else {
                None
            }
        });

        let mut dpi_row = div().flex().gap(px(6.0)).w_full();
        for dpi in [72u32, 96, 150, 300, 600] {
            let active = unit == 1 && dpi_x.abs_diff(dpi) <= 2 && dpi_y.abs_diff(dpi) <= 2;
            dpi_row = dpi_row.child(
                compact_button(
                    ("cem-phys-dpi", dpi as u64),
                    format!("{dpi} DPI"),
                    ButtonVariant::Secondary,
                    active,
                    theme,
                )
                .flex_1()
                .font(mono_font())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            color_lab::set_phys_dpi(&mut next, dpi as f32, dpi as f32);
                            tab.push_edit(
                                match lang {
                                    Lang::Zh => format!("设置打印密度为 {dpi} DPI"),
                                    Lang::En => format!("Set pHYs to {dpi} DPI"),
                                },
                                next,
                            );
                            cx.notify();
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(metric_tile(
                        tr(lang, "每单位像素 (X × Y)", "Pixels / Unit"),
                        format!("{ppu_x} × {ppu_y}"),
                        theme.accent,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "等效清晰度", "Effective DPI"),
                        if unit == 1 {
                            format!("{dpi_x} × {dpi_y} DPI")
                        } else {
                            tr(lang, "比例模式", "Aspect Ratio").to_string()
                        },
                        theme.teal,
                        theme,
                    ))
                    .when_some(print_cm, |el, cm| {
                        el.child(metric_tile(
                            tr(lang, "物理打印尺寸", "Print Size"),
                            cm,
                            theme.info,
                            theme,
                        ))
                    }),
            )
            .child(
                subcard_box(theme)
                    .child(section_heading(tr(lang, "DPI 快捷预设", "DPI Presets"), theme))
                    .child(dpi_row)
                    .child(
                        div()
                            .flex()
                            .gap(px(6.0))
                            .w_full()
                            .child(
                                compact_button(
                                    "cem-phys-unit-1",
                                    tr(lang, "单位：米 Meter (1)", "Unit: Meter (1)"),
                                    ButtonVariant::Secondary,
                                    unit == 1,
                                    theme,
                                )
                                .flex_1()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            color_lab::set_phys_raw(
                                                &mut next,
                                                ppu_x.max(1),
                                                ppu_y.max(1),
                                                1,
                                            );
                                            tab.push_edit(
                                                tr(lang, "切换 pHYs 单位为米", "Set pHYs Meter"),
                                                next,
                                            );
                                            cx.notify();
                                        }
                                    });
                                })),
                            )
                            .child(
                                compact_button(
                                    "cem-phys-unit-0",
                                    tr(lang, "单位：未知比例 Unknown (0)", "Unit: Unknown (0)"),
                                    ButtonVariant::Secondary,
                                    unit == 0,
                                    theme,
                                )
                                .flex_1()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            color_lab::set_phys_raw(
                                                &mut next,
                                                ppu_x.max(1),
                                                ppu_y.max(1),
                                                0,
                                            );
                                            tab.push_edit(
                                                tr(lang, "切换 pHYs 单位为未知", "Set pHYs Unknown"),
                                                next,
                                            );
                                            cx.notify();
                                        }
                                    });
                                })),
                            ),
                    )
                    .child(
                        div()
                            .flex()
                            .items_end()
                            .gap(px(8.0))
                            .w_full()
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child("PPU X"),
                                    )
                                    .child(self.phys_x_input.clone()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap(px(4.0))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child("PPU Y"),
                                    )
                                    .child(self.phys_y_input.clone()),
                            )
                            .child(
                                rounded_button(
                                    "cem-phys-apply-custom",
                                    tr(lang, "应用自定义", "Apply Custom"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.apply_phys_custom(unit, cx);
                                })),
                            ),
                    ),
            )
    }

    fn render_time_editor(
        &self,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let parsed = parse_time_chunk_direct(chunk);
        let iso = parsed
            .map(|(y, mo, d, h, mi, s)| {
                format!("{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{s:02} UTC")
            })
            .unwrap_or_else(|| tr(lang, "无效的 7 字节 tIME 数据", "Invalid 7-byte tIME").to_string());

        let field_labels = [
            tr(lang, "年 Year", "Year"),
            tr(lang, "月 Mon", "Month"),
            tr(lang, "日 Day", "Day"),
            tr(lang, "时 Hour", "Hour"),
            tr(lang, "分 Min", "Min"),
            tr(lang, "秒 Sec", "Sec"),
        ];

        let mut fields_row = div().flex().gap(px(8.0)).w_full();
        for (idx, lbl) in field_labels.into_iter().enumerate() {
            fields_row = fields_row.child(
                div()
                    .flex_1()
                    .min_w_0()
                    .flex()
                    .flex_col()
                    .gap(px(4.0))
                    .child(
                        div()
                            .text_size(px(11.0))
                            .text_color(theme.text_secondary)
                            .child(lbl),
                    )
                    .child(self.time_inputs[idx].clone()),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .px(px(14.0))
                    .py(px(12.0))
                    .rounded(px(10.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .font(mono_font())
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_size(px(16.0))
                    .text_color(theme.accent)
                    .child(iso),
            )
            .child(
                subcard_box(theme)
                    .child(fields_row)
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(8.0))
                            .pt(px(4.0))
                            .child(
                                compact_button_with_icon(
                                    "cem-time-now-utc",
                                    IconName::RefreshCw,
                                    tr(lang, "填入当前 UTC", "Fill Current UTC"),
                                    ButtonVariant::SoftAccent,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    let (y, mo, d, h, mi, sec) = utc_now_ymd_hms();
                                    let yb = y.to_be_bytes();
                                    let data = vec![yb[0], yb[1], mo, d, h, mi, sec];
                                    this.store.update(cx, |s, cx| {
                                        let lang = s.prefs.lang;
                                        if let Some(tab) = s.active_tab_mut() {
                                            let mut next = tab.doc.clone();
                                            if next.replace_chunk_data(chunk_id, data, true).is_ok()
                                            {
                                                tab.push_edit(
                                                    tr(
                                                        lang,
                                                        "将 tIME 设为当前 UTC",
                                                        "Set tIME to current UTC",
                                                    ),
                                                    next,
                                                );
                                                s.prefs.show_toast(
                                                    ToastLevel::Success,
                                                    format!(
                                                        "{y:04}-{mo:02}-{d:02} {h:02}:{mi:02}:{sec:02} UTC"
                                                    ),
                                                );
                                                cx.notify();
                                            }
                                        }
                                    });
                                })),
                            )
                            .child(
                                rounded_button_with_icon(
                                    "cem-time-save",
                                    IconName::Check,
                                    tr(lang, "写入时间戳", "Save Timestamp"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.apply_time_fields(chunk_id, cx);
                                })),
                            ),
                    ),
            )
    }

    fn render_iccp_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let chunk_id = chunk.id;
        let info = color_lab::read_iccp_info(doc);
        let chunk_data = chunk.data.clone();
        let suggested_icc = info
            .as_ref()
            .map(|(n, _)| format!("{}.icc", n.replace(' ', "_")))
            .unwrap_or_else(|| "profile.icc".to_string());

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                subcard_box(theme)
                    .child(section_heading(
                        tr(lang, "ICC 色彩配置文件 (iCCP)", "ICC Color Profile (iCCP)"),
                        theme,
                    ))
                    .when_some(info, |el, (name, raw_len)| {
                        el.child(key_value_row(tr(lang, "配置名称", "Profile Name"), name, theme))
                            .child(key_value_row(
                                tr(lang, "块内压缩体积", "Compressed Payload"),
                                format!("{} ({} B)", format_bytes(chunk.data.len()), chunk.data.len()),
                                theme,
                            ))
                            .child(key_value_row(
                                tr(lang, "解压后 ICC 体积", "Decompressed ICC Size"),
                                format!("{} ({raw_len} B)", format_bytes(raw_len)),
                                theme,
                            ))
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        rounded_button_with_icon(
                            "cem-iccp-import",
                            IconName::FolderOpen,
                            tr(lang, "导入 .icc", "Import .icc"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.import_icc_file(chunk_id, cx);
                        })),
                    )
                    .child(
                        rounded_button_with_icon(
                            "cem-iccp-export",
                            IconName::Download,
                            tr(lang, "导出 .icc", "Export .icc"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            match extract_iccp_profile_bytes(&chunk_data) {
                                Some(icc_bytes) => {
                                    let title = tr(lang, "导出 ICC 色彩配置文件", "Export ICC Profile")
                                        .to_string();
                                    this.export_bytes_dialog(
                                        title,
                                        suggested_icc.clone(),
                                        icc_bytes,
                                        "ICC 配置文件",
                                        "ICC profile",
                                        cx,
                                    );
                                }
                                None => {
                                    this.store.update(cx, |s, cx| {
                                        s.prefs.show_toast(
                                            ToastLevel::Error,
                                            tr(
                                                s.prefs.lang,
                                                "无法解压当前 iCCP 载荷",
                                                "Failed to decompress iCCP payload",
                                            ),
                                        );
                                        cx.notify();
                                    });
                                }
                            }
                        })),
                    )
                    .child(
                        rounded_button_with_icon(
                            "cem-iccp-strip",
                            IconName::Trash,
                            tr(lang, "剥离 iCCP", "Strip iCCP"),
                            ButtonVariant::Danger,
                            false,
                            theme,
                        )
                        .flex_1()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    if color_lab::remove_iccp(&mut next) {
                                        tab.push_edit(
                                            tr(lang, "剥离 iCCP 色彩配置", "Strip iCCP profile"),
                                            next,
                                        );
                                        s.close_chunk_editor_modal();
                                        s.prefs.show_toast(
                                            ToastLevel::Success,
                                            tr(lang, "已剥离 iCCP 数据块", "Stripped iCCP chunk"),
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    ),
            )
    }

    fn render_exif_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let exif_opt = metadata::parse_exif_info(doc);
        let raw_exif = chunk.data.clone();

        let mut tags_box = div().flex().flex_col().w_full();
        if let Some(ref exif) = exif_opt {
            if exif.tags.is_empty() {
                tags_box = tags_box.child(
                    div()
                        .text_xs()
                        .text_color(theme.text_muted)
                        .child(tr(lang, "未解析到可读 TIFF/EXIF 标签", "No readable EXIF tags parsed")),
                );
            } else {
                for (i, tag) in exif.tags.iter().enumerate() {
                    let is_last = i + 1 == exif.tags.len();
                    tags_box = tags_box.child(
                        div()
                            .flex()
                            .items_center()
                            .justify_between()
                            .gap(px(12.0))
                            .py(px(6.0))
                            .when(!is_last, |el| {
                                el.border_b_1().border_color(theme.border_subtle)
                            })
                            .child(
                                div()
                                    .flex()
                                    .items_center()
                                    .gap(px(8.0))
                                    .flex_shrink_0()
                                    .child(
                                        div()
                                            .font(mono_font())
                                            .text_size(px(11.0))
                                            .text_color(theme.text_muted)
                                            .child(format!("0x{:04X}", tag.tag_id)),
                                    )
                                    .child(
                                        div()
                                            .font(ui_font_medium())
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child(tag.name.clone()),
                                    ),
                            )
                            .child(
                                div()
                                    .font(mono_font())
                                    .text_xs()
                                    .text_color(theme.text_primary)
                                    .min_w_0()
                                    .truncate()
                                    .child(tag.value.clone()),
                            ),
                    );
                }
            }
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap(px(8.0))
                            .child(section_heading(
                                tr(lang, "EXIF 元数据摘要", "EXIF Metadata Summary"),
                                theme,
                            ))
                            .when(exif_opt.as_ref().is_some_and(|e| e.has_gps), |el| {
                                el.child(pill_badge(
                                    tr(lang, "含 GPS 位置信息", "Contains GPS"),
                                    theme.danger_soft,
                                    theme.danger,
                                ))
                            }),
                    )
                    .child(
                        compact_button_with_icon(
                            "cem-exif-export",
                            IconName::Download,
                            tr(lang, "导出 .exif", "Export .exif"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            let title = tr(lang, "导出 EXIF 原始数据", "Export Raw EXIF").to_string();
                            this.export_bytes_dialog(
                                title,
                                "metadata.exif".to_string(),
                                raw_exif.clone(),
                                "EXIF 数据",
                                "EXIF data",
                                cx,
                            );
                        })),
                    ),
            )
            .when_some(exif_opt, |el, exif| {
                el.child(
                    div()
                        .flex()
                        .gap(px(8.0))
                        .w_full()
                        .child(metric_tile(
                            tr(lang, "字节序 Byte Order", "Byte Order"),
                            exif.byte_order,
                            theme.accent,
                            theme,
                        ))
                        .child(metric_tile(
                            tr(lang, "原始大小", "Raw Size"),
                            format_bytes(exif.raw_len),
                            theme.info,
                            theme,
                        ))
                        .child(metric_tile(
                            tr(lang, "解析标签数", "Parsed Tags"),
                            format!("{}", exif.tags.len()),
                            theme.teal,
                            theme,
                        )),
                )
            })
            .child(subcard_box(theme).child(tags_box))
    }

    fn render_actl_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let (num_frames, num_plays, def_is_f0) = if let Some(anim) = apng::parse_apng_info(doc) {
            (anim.num_frames, anim.num_plays, anim.default_image_is_frame_0)
        } else if chunk.data.len() == 8 {
            (
                u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]]),
                u32::from_be_bytes([chunk.data[4], chunk.data[5], chunk.data[6], chunk.data[7]]),
                false,
            )
        } else {
            (0, 0, false)
        };

        let mut loop_row = div().flex().gap(px(8.0)).w_full();
        for (plays, lbl) in [
            (0u32, tr(lang, "0 · 无限循环", "0 · Infinite")),
            (1u32, tr(lang, "1 次", "1x")),
            (3u32, tr(lang, "3 次", "3x")),
            (5u32, tr(lang, "5 次", "5x")),
            (10u32, tr(lang, "10 次", "10x")),
        ] {
            loop_row = loop_row.child(
                compact_button(
                    ("cem-actl-loop", plays as u64),
                    lbl,
                    ButtonVariant::Secondary,
                    num_plays == plays,
                    theme,
                )
                .flex_1()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_loop_count(&mut next, plays).is_ok() {
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => format!("设置 APNG 循环次数为 {plays}"),
                                        Lang::En => format!("Set APNG loops to {plays}"),
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(metric_tile(
                        tr(lang, "声明总帧数", "Declared Frames"),
                        format!("{num_frames}"),
                        theme.accent,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "循环次数", "Loop Count"),
                        if num_plays == 0 {
                            tr(lang, "无限 (0)", "Infinite (0)").to_string()
                        } else {
                            format!("{num_plays}")
                        },
                        theme.teal,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "默认图为首帧", "Default is Frame 0"),
                        if def_is_f0 {
                            tr(lang, "是", "Yes")
                        } else {
                            tr(lang, "否", "No")
                        },
                        theme.info,
                        theme,
                    )),
            )
            .child(
                subcard_box(theme)
                    .child(section_heading(tr(lang, "循环次数设置 (num_plays)", "Loop Count (num_plays)"), theme))
                    .child(loop_row),
            )
    }

    fn render_fctl_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let anim = apng::parse_apng_info(doc);
        let frame_opt = anim
            .as_ref()
            .and_then(|a| a.frames.iter().find(|f| f.fctl_chunk_id == chunk.id).cloned())
            .or_else(|| parse_fctl_direct(chunk));

        let Some(frame) = frame_opt else {
            return subcard_box(theme).child(
                div()
                    .text_xs()
                    .text_color(theme.danger)
                    .child(tr(
                        lang,
                        "fcTL 长度异常（规范应为 26 字节）",
                        "Malformed fcTL payload (expected 26 bytes)",
                    )),
            );
        };

        let frame_idx = frame.frame_index;
        let cur_ms = frame.delay_ms();
        let cur_dispose = frame.dispose_op;
        let cur_blend = frame.blend_op;

        let mut delay_presets = div().flex().gap(px(6.0)).w_full();
        for (i, (lbl, target_ms)) in [
            ("-20ms", cur_ms.saturating_sub(20).max(10)),
            ("+20ms", cur_ms.saturating_add(20).min(5000)),
            ("50ms", 50),
            ("100ms", 100),
            ("200ms", 200),
        ]
        .into_iter()
        .enumerate()
        {
            delay_presets = delay_presets.child(
                compact_button(
                    ("cem-fctl-delay", i as u64),
                    lbl,
                    ButtonVariant::Secondary,
                    cur_ms == target_ms && !lbl.starts_with('-') && !lbl.starts_with('+'),
                    theme,
                )
                .flex_1()
                .font(mono_font())
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_frame_delay(&mut next, frame_idx, target_ms as u16, 1000)
                                .is_ok()
                            {
                                tab.push_edit(
                                    match lang {
                                        Lang::Zh => {
                                            format!("设置第 {} 帧延迟为 {target_ms}ms", frame_idx + 1)
                                        }
                                        Lang::En => {
                                            format!("Set frame #{} delay to {target_ms}ms", frame_idx + 1)
                                        }
                                    },
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        let mut dispose_row = div().flex().gap(px(6.0)).w_full();
        for op in [ApngDisposeOp::None, ApngDisposeOp::Background, ApngDisposeOp::Previous] {
            dispose_row = dispose_row.child(
                compact_button(
                    ("cem-fctl-dispose", op.as_u8() as u64),
                    tr(lang, op.label_zh(), op.label_en()),
                    ButtonVariant::Secondary,
                    cur_dispose == op,
                    theme,
                )
                .flex_1()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_frame_ops(&mut next, frame_idx, op, cur_blend).is_ok() {
                                tab.push_edit(
                                    tr(lang, "修改 APNG 清除方式", "Update APNG dispose_op"),
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        let mut blend_row = div().flex().gap(px(6.0)).w_full();
        for op in [ApngBlendOp::Source, ApngBlendOp::Over] {
            blend_row = blend_row.child(
                compact_button(
                    ("cem-fctl-blend", op.as_u8() as u64),
                    tr(lang, op.label_zh(), op.label_en()),
                    ButtonVariant::Secondary,
                    cur_blend == op,
                    theme,
                )
                .flex_1()
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.store.update(cx, |s, cx| {
                        let lang = s.prefs.lang;
                        if let Some(tab) = s.active_tab_mut() {
                            let mut next = tab.doc.clone();
                            if apng::update_frame_ops(&mut next, frame_idx, cur_dispose, op).is_ok()
                            {
                                tab.push_edit(
                                    tr(lang, "修改 APNG 混合方式", "Update APNG blend_op"),
                                    next,
                                );
                                cx.notify();
                            }
                        }
                    });
                })),
            );
        }

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .child(section_heading(
                        match lang {
                            Lang::Zh => format!("APNG 帧控制 · 第 {} 帧", frame_idx + 1),
                            Lang::En => format!("APNG Frame Control · Frame #{}", frame_idx + 1),
                        },
                        theme,
                    ))
                    .child(
                        compact_button_with_icon(
                            "cem-fctl-show-frame",
                            IconName::Eye,
                            tr(lang, "画布定位此帧", "Preview Frame"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                if let Some(tab) = s.active_tab_mut() {
                                    tab.apng_playing = false;
                                    tab.apng_frame_index = frame_idx;
                                    cx.notify();
                                }
                            });
                        })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(metric_tile(
                        tr(lang, "序列号", "Sequence"),
                        format!("{}", frame.sequence_number),
                        theme.accent,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "帧尺寸与偏移", "Bounds @ Offset"),
                        format!(
                            "{}×{} @ ({},{})",
                            frame.width, frame.height, frame.x_offset, frame.y_offset
                        ),
                        theme.info,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "停留时长", "Delay"),
                        format!("{}/{} s ({cur_ms} ms)", frame.delay_num, frame.delay_den),
                        theme.teal,
                        theme,
                    )),
            )
            .child(
                subcard_box(theme)
                    .child(section_heading(tr(lang, "帧延迟设置", "Frame Delay"), theme))
                    .child(delay_presets)
                    .child(
                        div()
                            .flex()
                            .items_end()
                            .gap(px(8.0))
                            .w_full()
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.0))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child("delay_num"),
                                    )
                                    .child(self.fctl_delay_num_input.clone()),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .flex()
                                    .flex_col()
                                    .gap(px(3.0))
                                    .child(
                                        div()
                                            .text_xs()
                                            .text_color(theme.text_secondary)
                                            .child("delay_den"),
                                    )
                                    .child(self.fctl_delay_den_input.clone()),
                            )
                            .child(
                                rounded_button(
                                    "cem-fctl-apply-delay",
                                    tr(lang, "应用分子/分母", "Apply Fraction"),
                                    ButtonVariant::Primary,
                                    false,
                                    theme,
                                )
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.apply_fctl_delay_inputs(frame_idx, cx);
                                })),
                            ),
                    ),
            )
            .child(
                subcard_box(theme)
                    .child(section_heading(tr(lang, "清除与混合模式", "Dispose & Blend Operations"), theme))
                    .child(dispose_row)
                    .child(blend_row),
            )
    }

    fn render_fdat_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let seq = (chunk.data.len() >= 4).then(|| {
            u32::from_be_bytes([chunk.data[0], chunk.data[1], chunk.data[2], chunk.data[3]])
        });
        let payload_len = chunk.data.len().saturating_sub(4);
        let owner_frame = apng::parse_apng_info(doc).and_then(|a| {
            a.frames
                .into_iter()
                .find(|f| f.data_chunk_ids.contains(&chunk.id))
        });

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                div()
                    .flex()
                    .gap(px(8.0))
                    .w_full()
                    .child(metric_tile(
                        tr(lang, "序列号 Sequence", "Sequence"),
                        seq.map(|v| v.to_string()).unwrap_or_else(|| "?".to_string()),
                        theme.accent,
                        theme,
                    ))
                    .child(metric_tile(
                        tr(lang, "压缩帧像素流", "Zlib Frame Data"),
                        format!("{} ({payload_len} B)", format_bytes(payload_len)),
                        theme.info,
                        theme,
                    )),
            )
            .when_some(owner_frame, |el, frame| {
                let fctl_id = frame.fctl_chunk_id;
                el.child(
                    subcard_box(theme)
                        .child(key_value_row(
                            tr(lang, "所属动画帧", "Parent Frame"),
                            format!(
                                "#{} · {}×{} · {} ms",
                                frame.frame_index + 1,
                                frame.width,
                                frame.height,
                                frame.delay_ms()
                            ),
                            theme,
                        ))
                        .child(
                            rounded_button_with_icon(
                                "cem-fdat-jump-fctl",
                                IconName::Layers,
                                tr(lang, "跳转到对应 fcTL 帧控制块", "Jump to Parent fcTL"),
                                ButtonVariant::SoftAccent,
                                false,
                                theme,
                            )
                            .on_click(cx.listener(move |this, _, _, cx| {
                                this.store.update(cx, |s, cx| {
                                    if let Some(tab) = s.active_tab_mut() {
                                        tab.selected_chunk_id = Some(fctl_id);
                                    }
                                    if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                                        m.chunk_id = fctl_id;
                                        m.hex_page_offset = 0;
                                    }
                                    cx.notify();
                                });
                            })),
                        ),
                )
            })
    }

    fn render_generic_chunk_editor(
        &self,
        doc: &PngDocument,
        chunk: &PngChunk,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let snippet = ascii_snippet(&chunk.data, 256);
        let idat_summary = if chunk.chunk_type == ChunkType::IDAT {
            let count = doc.chunks_of_type(ChunkType::IDAT).count();
            let total: usize = doc.chunks_of_type(ChunkType::IDAT).map(|c| c.data.len()).sum();
            Some((count, total))
        } else {
            None
        };

        div()
            .flex()
            .flex_col()
            .gap(px(12.0))
            .w_full()
            .child(
                subcard_box(theme)
                    .child(section_heading(
                        chunk_plain_name(&chunk.chunk_type, lang),
                        theme,
                    ))
                    .child(
                        div()
                            .text_xs()
                            .line_height(px(18.0))
                            .text_color(theme.text_secondary)
                            .child(chunk_plain_desc(&chunk.chunk_type, lang)),
                    )
                    .child(
                        div()
                            .flex()
                            .flex_wrap()
                            .gap(px(6.0))
                            .child(pill_badge(
                                if chunk.chunk_type.is_critical() {
                                    tr(lang, "关键块 Critical", "Critical")
                                } else {
                                    tr(lang, "辅助块 Ancillary", "Ancillary")
                                },
                                theme.slate_badge_bg,
                                theme.slate_badge_fg,
                            ))
                            .child(pill_badge(
                                if chunk.chunk_type.is_public() {
                                    tr(lang, "公共标准 Public", "Public")
                                } else {
                                    tr(lang, "私有扩展 Private", "Private")
                                },
                                theme.slate_badge_bg,
                                theme.slate_badge_fg,
                            ))
                            .child(pill_badge(
                                if chunk.chunk_type.is_safe_to_copy() {
                                    tr(lang, "安全复制 Safe-to-Copy", "Safe-to-Copy")
                                } else {
                                    tr(lang, "依赖图像 Unsafe-to-Copy", "Unsafe-to-Copy")
                                },
                                theme.slate_badge_bg,
                                theme.slate_badge_fg,
                            )),
                    )
                    .when_some(idat_summary, |el, (cnt, tot)| {
                        el.child(key_value_row(
                            tr(lang, "全部 IDAT 流统计", "Total IDAT Stream"),
                            format!("{cnt} chunks · {}", format_bytes(tot)),
                            theme,
                        ))
                    }),
            )
            .child(
                subcard_box(theme)
                    .child(section_heading(tr(lang, "ASCII 载荷速览", "ASCII Payload Preview"), theme))
                    .child(
                        div()
                            .font(mono_font())
                            .text_size(px(11.5))
                            .line_height(px(17.0))
                            .text_color(theme.text_secondary)
                            .child(if snippet.is_empty() {
                                tr(lang, "<空载荷 0 字节>", "<Empty 0-byte payload>").to_string()
                            } else {
                                snippet
                            }),
                    ),
            )
            .child(
                div().flex().justify_end().child(
                    rounded_button_with_icon(
                        "cem-generic-to-hex",
                        IconName::Code,
                        tr(lang, "切换至 16 字节 Hex 编辑", "Switch to 16-Byte Hex Editor"),
                        ButtonVariant::Primary,
                        false,
                        theme,
                    )
                    .on_click(cx.listener(|this, _, _, cx| {
                        this.store.update(cx, |s, cx| {
                            if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                                m.tab = ChunkEditorModalTab::Hex;
                            }
                            cx.notify();
                        });
                    })),
                ),
            )
    }

    // -----------------------------------------------------------------------
    // 3. Wide 16-Byte Hex Editor
    // -----------------------------------------------------------------------

    fn render_hex_body(
        &self,
        chunk: &PngChunk,
        page_offset: usize,
        search_query: &str,
        lang: Lang,
        theme: &ThemeColors,
        cx: &mut Context<Self>,
    ) -> Div {
        let total = chunk.data.len();
        let aligned_page = if total == 0 {
            0
        } else {
            let max_page = (total.saturating_sub(1) / HEX_BYTES_PER_PAGE) * HEX_BYTES_PER_PAGE;
            (page_offset / HEX_BYTES_PER_PAGE * HEX_BYTES_PER_PAGE).min(max_page)
        };
        let page_end = (aligned_page + HEX_BYTES_PER_PAGE).min(total);
        let has_prev = aligned_page > 0;
        let has_next = page_end < total;

        let matches = find_hex_or_ascii_matches(&chunk.data, search_query);
        let active_match_idx = if matches.is_empty() {
            0
        } else {
            self.hex_active_match_idx % matches.len()
        };
        let active_match_range = matches.get(active_match_idx).copied();

        let match_status = if search_query.trim().is_empty() {
            String::new()
        } else if matches.is_empty() {
            tr(lang, "0 匹配", "0 hits").to_string()
        } else {
            format!("{} / {}", active_match_idx + 1, matches.len())
        };

        // Top search + jump + pagination toolbar
        let search_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .flex_wrap()
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_1()
                    .min_w(px(260.0))
                    .child(icon(IconName::Search, 14.0, theme.text_muted))
                    .child(div().flex_1().min_w_0().child(self.hex_search_input.clone()))
                    .when(!match_status.is_empty(), |el| {
                        el.child(pill_badge(
                            match_status,
                            if matches.is_empty() {
                                theme.danger_soft
                            } else {
                                theme.warning_soft
                            },
                            if matches.is_empty() {
                                theme.danger
                            } else {
                                theme.warning
                            },
                        ))
                    })
                    .child(
                        compact_button(
                            "cem-hex-match-prev",
                            tr(lang, "上一个", "Prev"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(28.0))
                        .when(matches.is_empty(), |el| el.opacity(0.4))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.step_hex_search_match(-1, cx);
                        })),
                    )
                    .child(
                        compact_button(
                            "cem-hex-match-next",
                            tr(lang, "下一个", "Next"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(28.0))
                        .when(matches.is_empty(), |el| el.opacity(0.4))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.step_hex_search_match(1, cx);
                        })),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(5.0))
                    .flex_shrink_0()
                    .child(
                        div()
                            .w(px(92.0))
                            .flex_shrink_0()
                            .child(self.hex_jump_input.clone()),
                    )
                    .child(
                        compact_button(
                            "cem-hex-jump-go",
                            tr(lang, "跳转", "Jump"),
                            ButtonVariant::SoftAccent,
                            false,
                            theme,
                        )
                        .h(px(28.0))
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.jump_to_hex_offset_input(cx);
                        })),
                    ),
            );

        // Pagination info bar
        let paging_bar = div()
            .flex()
            .items_center()
            .justify_between()
            .gap(px(8.0))
            .w_full()
            .child(
                div()
                    .font(mono_font())
                    .text_size(px(11.0))
                    .text_color(theme.text_secondary)
                    .child(match lang {
                        Lang::Zh => format!(
                            "当前页 0x{aligned_page:06X}..0x{page_end:06X} / 共 {total} B · 每页 512 B (32 行 × 16 字节)"
                        ),
                        Lang::En => format!(
                            "Page 0x{aligned_page:06X}..0x{page_end:06X} / {total} B · 512 B/page (32 × 16 bytes)"
                        ),
                    }),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(4.0))
                    .flex_shrink_0()
                    .when(has_prev, |el| {
                        el.child(
                            compact_button(
                                "cem-hex-page-start",
                                "0x0",
                                ButtonVariant::Ghost,
                                false,
                                theme,
                            )
                            .h(px(24.0))
                            .font(mono_font())
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.store.update(cx, |s, cx| {
                                    if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                                        m.hex_page_offset = 0;
                                    }
                                    cx.notify();
                                });
                            })),
                        )
                    })
                    .child(
                        compact_button(
                            "cem-hex-page-prev",
                            tr(lang, "上一页", "Prev Page"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(24.0))
                        .when(!has_prev, |el| el.opacity(0.4))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if has_prev {
                                this.store.update(cx, |s, cx| {
                                    if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                                        m.hex_page_offset =
                                            aligned_page.saturating_sub(HEX_BYTES_PER_PAGE);
                                    }
                                    cx.notify();
                                });
                            }
                        })),
                    )
                    .child(
                        compact_button(
                            "cem-hex-page-next",
                            tr(lang, "下一页", "Next Page"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .h(px(24.0))
                        .when(!has_next, |el| el.opacity(0.4))
                        .on_click(cx.listener(move |this, _, _, cx| {
                            if has_next {
                                this.store.update(cx, |s, cx| {
                                    if let Some(m) = s.prefs.chunk_editor_modal.as_mut() {
                                        m.hex_page_offset = aligned_page + HEX_BYTES_PER_PAGE;
                                    }
                                    cx.notify();
                                });
                            }
                        })),
                    ),
            );

        // Helper: check highlight state of byte at `abs_off`
        // 0 = normal, 1 = match, 2 = active match
        let byte_match_level = |abs_off: usize| -> u8 {
            if active_match_range.is_some_and(|(s, l)| abs_off >= s && abs_off < s + l) {
                return 2;
            }
            for &(s, l) in &matches {
                if abs_off >= s && abs_off < s + l {
                    return 1;
                }
                if s > abs_off {
                    break;
                }
            }
            0
        };

        // 16-byte-per-row Hex + ASCII table
        let header_ruler = div()
            .flex()
            .items_center()
            .gap(px(10.0))
            .w_full()
            .px(px(8.0))
            .py(px(5.0))
            .border_b_1()
            .border_color(theme.border_subtle)
            .font(mono_font())
            .font_weight(FontWeight::SEMIBOLD)
            .text_size(px(10.5))
            .text_color(theme.text_muted)
            .whitespace_nowrap()
            .child(div().w(px(76.0)).flex_shrink_0().child("OFFSET"))
            .child(
                div()
                    .flex_1()
                    .child("00 01 02 03 04 05 06 07   08 09 0A 0B 0C 0D 0E 0F"),
            )
            .child(div().w(px(136.0)).flex_shrink_0().child("ASCII"));

        let mut rows_col = div().flex().flex_col().gap(px(1.0)).w_full();
        if total == 0 {
            rows_col = rows_col.child(
                div()
                    .p(px(16.0))
                    .text_xs()
                    .text_color(theme.text_muted)
                    .child(tr(
                        lang,
                        "当前数据块载荷为空（0 B），可在下方补丁器写入新字节。",
                        "Empty chunk payload (0 B). Use the patch bar below to append bytes.",
                    )),
            );
        } else {
            let page_slice = &chunk.data[aligned_page..page_end];
            for (r_idx, row_bytes) in page_slice.chunks(16).enumerate() {
                let row_off = aligned_page + r_idx * 16;
                let hover_bg = theme.surface_hover;

                let mut hex_cells = div().flex().items_center().gap(px(2.5)).flex_1();
                let mut ascii_cells = div().flex().items_center().w(px(136.0)).flex_shrink_0();

                for col in 0..16usize {
                    if col == 8 {
                        hex_cells = hex_cells.child(div().w(px(8.0)).flex_shrink_0());
                    }
                    if let Some(&b) = row_bytes.get(col) {
                        let abs_off = row_off + col;
                        let level = byte_match_level(abs_off);
                        let (cell_bg, cell_fg) = match level {
                            2 => (theme.accent, theme.text_on_accent),
                            1 => (theme.warning_soft, theme.warning),
                            _ => (theme.card_bg.opacity(0.0), theme.text_primary),
                        };
                        let ascii_ch = if (0x20..=0x7E).contains(&b) {
                            (b as char).to_string()
                        } else {
                            ".".to_string()
                        };
                        let ascii_fg = match level {
                            2 => theme.text_on_accent,
                            1 => theme.warning,
                            _ if (0x20..=0x7E).contains(&b) => theme.teal,
                            _ => theme.text_muted,
                        };

                        hex_cells = hex_cells.child(
                            div()
                                .id(("cem-hex-b", abs_off as u64))
                                .px(px(2.0))
                                .rounded(px(3.0))
                                .bg(cell_bg)
                                .text_color(cell_fg)
                                .cursor_pointer()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.hex_offset_input.update(cx, |i, cx| {
                                        i.set_value(format!("0x{abs_off:X}"), cx)
                                    });
                                }))
                                .child(format!("{b:02X}")),
                        );

                        ascii_cells = ascii_cells.child(
                            div()
                                .w(px(8.0))
                                .rounded(px(2.0))
                                .bg(cell_bg)
                                .text_color(ascii_fg)
                                .child(ascii_ch),
                        );
                    } else {
                        hex_cells = hex_cells.child(
                            div()
                                .px(px(2.0))
                                .text_color(theme.text_muted.opacity(0.25))
                                .child("  "),
                        );
                        ascii_cells = ascii_cells.child(div().w(px(8.0)));
                    }
                }

                rows_col = rows_col.child(
                    div()
                        .id(("cem-hex-row", row_off as u64))
                        .flex()
                        .items_center()
                        .gap(px(10.0))
                        .w_full()
                        .px(px(8.0))
                        .py(px(2.0))
                        .rounded(px(4.0))
                        .font(mono_font())
                        .text_size(px(11.0))
                        .line_height(px(15.5))
                        .whitespace_nowrap()
                        .hover(move |s| s.bg(hover_bg))
                        .child(
                            div()
                                .id(("cem-hex-off", row_off as u64))
                                .w(px(76.0))
                                .flex_shrink_0()
                                .text_color(theme.accent)
                                .cursor_pointer()
                                .on_click(cx.listener(move |this, _, _, cx| {
                                    this.hex_offset_input.update(cx, |i, cx| {
                                        i.set_value(format!("0x{row_off:X}"), cx)
                                    });
                                }))
                                .child(format!("0x{row_off:08X}")),
                        )
                        .child(hex_cells)
                        .child(ascii_cells),
                );
            }
        }

        // Bottom Patch Bar
        let chunk_id = chunk.id;
        let current_crc = chunk.crc;
        let patch_bar = div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .p(px(10.0))
            .rounded(px(10.0))
            .bg(theme.subcard_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .child(
                div()
                    .flex()
                    .items_end()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        div()
                            .w(px(120.0))
                            .flex_shrink_0()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .child(tr(lang, "写入偏移 Offset", "Patch Offset")),
                            )
                            .child(self.hex_offset_input.clone()),
                    )
                    .child(
                        div()
                            .flex_1()
                            .min_w_0()
                            .flex()
                            .flex_col()
                            .gap(px(3.0))
                            .child(
                                div()
                                    .text_size(px(11.0))
                                    .text_color(theme.text_secondary)
                                    .child(tr(lang, "十六进制字节 Hex Bytes", "Hex Bytes")),
                            )
                            .child(self.hex_bytes_input.clone()),
                    ),
            )
            .child(
                div()
                    .flex()
                    .items_center()
                    .gap(px(8.0))
                    .w_full()
                    .child(
                        rounded_button_with_icon(
                            "cem-hex-patch-recalc",
                            IconName::Check,
                            tr(lang, "写入并重算 CRC", "Patch + Recalc CRC"),
                            ButtonVariant::Primary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(30.0))
                        .text_xs()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_hex_patch(true, cx);
                        })),
                    )
                    .child(
                        rounded_button(
                            "cem-hex-patch-raw",
                            tr(lang, "原始写入 (保留旧 CRC)", "Raw Patch (Keep CRC)"),
                            ButtonVariant::Secondary,
                            false,
                            theme,
                        )
                        .flex_1()
                        .h(px(30.0))
                        .text_xs()
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.apply_hex_patch(false, cx);
                        })),
                    )
                    .child(
                        rounded_button_with_icon(
                            "cem-hex-corrupt-crc",
                            IconName::AlertTriangle,
                            tr(lang, "破坏 CRC (测试)", "Corrupt CRC (Test)"),
                            ButtonVariant::Danger,
                            false,
                            theme,
                        )
                        .h(px(30.0))
                        .text_xs()
                        .on_click(cx.listener(move |this, _, _, cx| {
                            this.store.update(cx, |s, cx| {
                                let lang = s.prefs.lang;
                                if let Some(tab) = s.active_tab_mut() {
                                    let mut next = tab.doc.clone();
                                    let bad_crc = current_crc ^ 0xFFFF_FFFF;
                                    if next.set_chunk_crc(chunk_id, bad_crc).is_ok() {
                                        tab.push_edit(
                                            tr(lang, "故意破坏数据块 CRC（测试）", "Corrupt chunk CRC (test)"),
                                            next,
                                        );
                                        s.prefs.show_toast(
                                            ToastLevel::Warning,
                                            format!("CRC → 0x{bad_crc:08X}"),
                                        );
                                        cx.notify();
                                    }
                                }
                            });
                        })),
                    ),
            );

        div()
            .flex()
            .flex_col()
            .gap(px(8.0))
            .w_full()
            .flex_1()
            .min_h_0()
            .child(search_bar)
            .child(paging_bar)
            .child(
                div()
                    .flex()
                    .flex_col()
                    .flex_1()
                    .min_h(px(220.0))
                    .w_full()
                    .rounded(px(10.0))
                    .bg(theme.subcard_bg)
                    .border_1()
                    .border_color(theme.border_subtle)
                    .overflow_hidden()
                    .child(header_ruler)
                    .child(
                        div()
                            .id("cem-hex-table-scroll")
                            .flex_1()
                            .min_h_0()
                            .w_full()
                            .overflow_y_scroll()
                            .track_scroll(&self.hex_scroll_handle)
                            .p(px(4.0))
                            .child(rows_col),
                    ),
            )
            .child(patch_bar)
    }
}

impl Render for ChunkEditorModalView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let snap = {
            let store = self.store.read(cx);
            let Some(modal) = store.prefs.chunk_editor_modal.clone() else {
                return div().into_any_element();
            };
            let Some(tab) = store.active_tab() else {
                return div().into_any_element();
            };
            let Some(chunk_idx) = tab.doc.chunk_index_by_id(modal.chunk_id) else {
                return div().into_any_element();
            };
            let chunk = tab.doc.chunks[chunk_idx].clone();
            let offsets = tab.doc.current_chunk_offsets();
            let chunk_offset = offsets.get(chunk_idx).copied().unwrap_or(8);
            let palette_indices = tab
                .mod_decode
                .as_ref()
                .and_then(|d| d.palette_indices.clone());
            (
                store.prefs.theme_colors(),
                store.prefs.lang,
                tab.id,
                tab.doc.clone(),
                chunk,
                chunk_idx,
                tab.doc.chunks.len(),
                chunk_offset,
                palette_indices,
                tab.safety_mode,
                modal,
            )
        };

        let (
            theme,
            lang,
            tab_id,
            doc,
            chunk,
            chunk_idx,
            total_chunks,
            chunk_offset,
            palette_indices,
            safety_mode,
            modal,
        ) = snap;

        self.sync_inputs_for_chunk(tab_id, &doc, &chunk, &modal.hex_search_query, theme, cx);

        let viewport_h = f32::from(window.viewport_size().height);
        let modal_h = if viewport_h > 0.0 {
            (viewport_h * 0.86).clamp(440.0, 660.0)
        } else {
            660.0
        };

        let header = self.render_modal_header(
            &doc,
            &chunk,
            chunk_idx,
            total_chunks,
            chunk_offset,
            modal.tab,
            lang,
            &theme,
            cx,
        );

        let body: AnyElement = match modal.tab {
            ChunkEditorModalTab::Structured => div()
                .id("cem-structured-body-scroll")
                .flex_1()
                .min_h_0()
                .w_full()
                .overflow_y_scroll()
                .track_scroll(&self.body_scroll_handle)
                .p(px(18.0))
                .child(self.render_structured_body(
                    &doc,
                    &chunk,
                    palette_indices.as_deref(),
                    safety_mode,
                    lang,
                    &theme,
                    cx,
                ))
                .into_any_element(),
            ChunkEditorModalTab::Hex => div()
                .flex()
                .flex_col()
                .flex_1()
                .min_h_0()
                .w_full()
                .p(px(16.0))
                .child(self.render_hex_body(
                    &chunk,
                    modal.hex_page_offset,
                    &modal.hex_search_query,
                    lang,
                    &theme,
                    cx,
                ))
                .into_any_element(),
        };

        let modal_card = div()
            .id("cem-modal-card")
            .w(px(840.0))
            .max_w_full()
            .h(px(modal_h))
            .max_h(px(modal_h))
            .rounded(px(RADIUS_CARD))
            .bg(theme.card_bg)
            .border_1()
            .border_color(theme.border_subtle)
            .shadow(theme.floating_shadow())
            .flex()
            .flex_col()
            .overflow_hidden()
            .occlude()
            .on_mouse_down(MouseButton::Left, |_, _, cx| {
                cx.stop_propagation();
            })
            .child(header)
            .child(body);

        div()
            .id("cem-modal-backdrop")
            .absolute()
            .inset_0()
            .flex()
            .items_center()
            .justify_center()
            .p(px(20.0))
            .bg(hexa_hsla(0x0F172A59))
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, _, cx| {
                    this.close_modal(cx);
                }),
            )
            .child(modal_card)
            .into_any_element()
    }
}

// ---------------------------------------------------------------------------
// Pure Helper Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hex_and_ascii_search_matches_sequences_and_strings() {
        let data = b"\x89PNG\r\n\x1a\nhello flag{png_123} FLAG{upper} \xCA\xFE\xBA\xBE";

        // Spaced hex sequence
        let png_sig = find_hex_or_ascii_matches(data, "89 50 4E 47");
        assert_eq!(png_sig, vec![(0, 4)]);

        // Prefixed hex sequence (even if all letters A-F)
        let cafe = find_hex_or_ascii_matches(data, "0xCAFE");
        assert_eq!(cafe, vec![(data.len() - 4, 2)]);

        // Compact hex with digits
        let crlf = find_hex_or_ascii_matches(data, "0D0A1A0A");
        assert_eq!(crlf, vec![(4, 4)]);

        // Case-sensitive ASCII hit
        let exact_flag = find_hex_or_ascii_matches(data, "flag{");
        assert_eq!(exact_flag, vec![(14, 5)]);

        // Case-insensitive fallback when exact case has no hit
        let ci_flag = find_hex_or_ascii_matches(data, "FlAg{");
        assert_eq!(ci_flag.len(), 2);

        // Empty query returns empty
        assert!(find_hex_or_ascii_matches(data, "   ").is_empty());
    }

    #[test]
    fn palette_luminance_sort_permutation_and_swaps_roundtrip() {
        let entries = vec![
            PaletteEntry {
                index: 0,
                rgb: [255, 255, 255], // brightest
                alpha: 255,
                pixel_count: 10,
            },
            PaletteEntry {
                index: 1,
                rgb: [0, 0, 0], // darkest
                alpha: 255,
                pixel_count: 20,
            },
            PaletteEntry {
                index: 2,
                rgb: [0, 200, 0], // bright green
                alpha: 255,
                pixel_count: 5,
            },
            PaletteEntry {
                index: 3,
                rgb: [0, 0, 200], // darker blue
                alpha: 255,
                pixel_count: 8,
            },
        ];

        let order = palette_luminance_sort_permutation(&entries);
        // Darkest -> brightest: black (1), blue (3), green (2), white (0)
        assert_eq!(order, vec![1, 3, 2, 0]);

        let swaps = permutation_to_swaps(&order);
        let mut simulated: Vec<usize> = (0..entries.len()).collect();
        for (a, b) in swaps {
            simulated.swap(a, b);
        }
        assert_eq!(simulated, order);
    }

    #[test]
    fn multiline_text_split_and_join_preserves_empty_lines_and_normalizes_crlf() {
        let raw = "first line\r\n\r\nthird line\rfourth line\n";
        let lines = split_multiline_text(raw);
        assert_eq!(
            lines,
            vec![
                "first line".to_string(),
                "".to_string(),
                "third line".to_string(),
                "fourth line".to_string(),
                "".to_string(),
            ]
        );
        assert_eq!(
            join_multiline_text(&lines),
            "first line\n\nthird line\nfourth line\n"
        );

        let empty = split_multiline_text("");
        assert_eq!(empty, vec!["".to_string()]);
        assert_eq!(join_multiline_text(&empty), "");
    }

    #[test]
    fn hex_rgb_and_chrm_coord_parsers_handle_common_formats() {
        assert_eq!(parse_hex_rgb("#3B82F6"), Some([0x3B, 0x82, 0xF6]));
        assert_eq!(parse_hex_rgb("00ff80"), Some([0x00, 0xFF, 0x80]));
        assert_eq!(parse_hex_rgb("#XYZ"), None);

        assert_eq!(parse_chrm_coord("0.31270"), Some(31_270));
        assert_eq!(parse_chrm_coord("31270"), Some(31_270));
        assert_eq!(parse_chrm_coord("-0.1"), None);
    }

    #[test]
    fn iccp_zlib_store_and_extract_roundtrip() {
        let fake_icc = b"FAKE_ICC_PROFILE_HEADER_0123456789_PAYLOAD".to_vec();
        let payload = build_iccp_payload("Display P3", &fake_icc);

        let mut doc = PngDocument::new_empty();
        let c = doc.make_chunk(ChunkType::ICCP, payload.clone());
        doc.chunks.push(c);

        let info = color_lab::read_iccp_info(&doc);
        assert_eq!(info, Some(("Display P3".to_string(), fake_icc.len())));

        let extracted = extract_iccp_profile_bytes(&payload).expect("extract ICC via PngDecoder");
        assert_eq!(extracted, fake_icc);
    }
}
