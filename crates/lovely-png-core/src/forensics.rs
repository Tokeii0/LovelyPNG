use crate::apng::{analyze_apng_forensics, parse_apng_info};
use crate::carving::{
    carve_pixel_buffer_signatures, scan_chunk_metadata_stego, scan_idat_unused_and_iend,
    CarvedKind, ChunkStegoKind,
};
use crate::decoder::decode_document;
use crate::parser::compute_crc;
use crate::scanline::inspect_scanlines;
use crate::types::{
    ColorType, CoreError, NativeSampleBuffer, PngChunk, PngDocument, PreviewOptions,
    RgbaImageBuffer, PNG_SIGNATURE,
};
use flate2::read::{DeflateDecoder, GzDecoder};
use flate2::{Decompress, FlushDecompress, Status};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::io::Read;

/// Per-filter histogram over PNG scanlines (`0=None, 1=Sub, 2=Up, 3=Average, 4=Paeth`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub struct FilterStats {
    pub counts: [usize; 5],
    pub total_rows: usize,
    pub dominant_filter: u8,
}

/// Bit-plane channel selection for steganography / forensic inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BitPlaneChannel {
    Red,
    Green,
    Blue,
    Alpha,
    CombinedRgb,
}

impl BitPlaneChannel {
    pub fn label_en(self) -> &'static str {
        match self {
            BitPlaneChannel::Red => "Red",
            BitPlaneChannel::Green => "Green",
            BitPlaneChannel::Blue => "Blue",
            BitPlaneChannel::Alpha => "Alpha",
            BitPlaneChannel::CombinedRgb => "RGB Combined",
        }
    }

    pub fn label_zh(self) -> &'static str {
        match self {
            BitPlaneChannel::Red => "红色通道 (R)",
            BitPlaneChannel::Green => "绿色通道 (G)",
            BitPlaneChannel::Blue => "蓝色通道 (B)",
            BitPlaneChannel::Alpha => "透明通道 (A)",
            BitPlaneChannel::CombinedRgb => "RGB 综合位平面",
        }
    }
}

/// Result of scanning a single LSB bit stream for hidden ASCII payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LsbFinding {
    pub channel_name: String,
    pub ascii_preview: String,
    pub printable_ratio: f32,
    pub suspicious: bool,
}

/// Forensic inspection report for hidden bytes appended after the `IEND` chunk.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TrailingDataReport {
    pub byte_len: usize,
    pub detected_format: String,
    pub ascii_preview: String,
    pub hex_preview: String,
}

/// Single 16-byte formatted row for the Hex Inspector & Byte Patcher.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HexRow {
    pub offset: usize,
    pub hex_bytes: String,
    pub ascii: String,
    pub raw_len: usize,
}

/// Pixel traversal order for `zsteg`-class deep LSB steganography analysis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ZstegScanOrder {
    /// Row-major: left-to-right, top-to-bottom (`xy`).
    Xy,
    /// Column-major: top-to-bottom, left-to-right (`yx`).
    Yx,
    /// Row-major bottom-up: left-to-right, bottom-to-top (`xY`).
    XyBottomUp,
    /// Column-major bottom-up: bottom-to-top, left-to-right (`Yx`).
    YxBottomUp,
    /// Row-major right-to-left: right-to-left, top-to-bottom (`Xy`).
    XyRightToLeft,
    /// Column-major bottom-up right-to-left: bottom-to-top, right-to-left (`YX`).
    YxRightToLeft,
}

impl ZstegScanOrder {
    pub fn label_zh(self) -> &'static str {
        match self {
            ZstegScanOrder::Xy => "逐行正序 (xy: 左→右, 上→下)",
            ZstegScanOrder::Yx => "逐列正序 (yx: 上→下, 左→右)",
            ZstegScanOrder::XyBottomUp => "逐行自底向上 (xY: 左→右, 下→上)",
            ZstegScanOrder::YxBottomUp => "逐列自底向上 (Yx: 下→上, 左→右)",
            ZstegScanOrder::XyRightToLeft => "逐行右向 (Xy: 右→左, 上→下)",
            ZstegScanOrder::YxRightToLeft => "逐列反向 (YX: 下→上, 右→左)",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            ZstegScanOrder::Xy => "Row-major L->R, T->B (xy)",
            ZstegScanOrder::Yx => "Col-major T->B, L->R (yx)",
            ZstegScanOrder::XyBottomUp => "Row-major L->R, B->T (xY)",
            ZstegScanOrder::YxBottomUp => "Col-major B->T, L->R (Yx)",
            ZstegScanOrder::XyRightToLeft => "Row-major R->L, T->B (Xy)",
            ZstegScanOrder::YxRightToLeft => "Col-major B->T, R->L (YX)",
        }
    }

    pub fn short_code(self) -> &'static str {
        match self {
            ZstegScanOrder::Xy => "xy",
            ZstegScanOrder::Yx => "yx",
            ZstegScanOrder::XyBottomUp => "xY",
            ZstegScanOrder::YxBottomUp => "Yx",
            ZstegScanOrder::XyRightToLeft => "Xy",
            ZstegScanOrder::YxRightToLeft => "YX",
        }
    }
}

/// Classification of a payload discovered inside an LSB bit stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ZstegPayloadKind {
    FlagText,
    ReadableText,
    ZipArchive,
    PngImage,
    GzipArchive,
    ZlibStream,
    Bzip2Archive,
}

impl ZstegPayloadKind {
    pub fn label_zh(self) -> &'static str {
        match self {
            ZstegPayloadKind::FlagText => "Flag / 关键文本",
            ZstegPayloadKind::ReadableText => "可读文本",
            ZstegPayloadKind::ZipArchive => "内嵌 ZIP 压缩包",
            ZstegPayloadKind::PngImage => "内嵌 PNG 图像",
            ZstegPayloadKind::GzipArchive => "内嵌 GZIP 压缩流",
            ZstegPayloadKind::ZlibStream => "内嵌 Zlib 压缩流",
            ZstegPayloadKind::Bzip2Archive => "内嵌 BZip2 压缩流",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            ZstegPayloadKind::FlagText => "Flag Text",
            ZstegPayloadKind::ReadableText => "Readable Text",
            ZstegPayloadKind::ZipArchive => "Embedded ZIP Archive",
            ZstegPayloadKind::PngImage => "Embedded PNG Image",
            ZstegPayloadKind::GzipArchive => "Embedded GZIP Archive",
            ZstegPayloadKind::ZlibStream => "Embedded Zlib Stream",
            ZstegPayloadKind::Bzip2Archive => "Embedded BZip2 Archive",
        }
    }
}

/// A single high-confidence steganography finding produced by `scan_zsteg_deep`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZstegFinding {
    pub label: String,
    pub scan_order: ZstegScanOrder,
    pub channel_spec: String,
    pub bit_spec: String,
    pub msb_first: bool,
    pub payload_kind: ZstegPayloadKind,
    pub preview: String,
    pub confidence: f32,
    pub carved_bytes: Option<Vec<u8>>,
    pub zip_entries: Vec<(String, Vec<u8>)>,
}

/// Configuration for Stegsolve-style custom bit-mask LSB extraction.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomLsbConfig {
    /// Per-channel bitmasks `[R, G, B, A]` where bit 0 = LSB .. bit 7 = MSB (low byte for 16-bit).
    pub channel_masks: [u8; 4],
    /// Per-channel high-byte bitmasks `[R, G, B, A]` for 16-bit channels (bits `8..=15`).
    #[serde(default)]
    pub channel_masks_high: [u8; 4],
    /// Order in which RGBA channels (`0=R, 1=G, 2=B, 3=A`) are visited per pixel.
    pub channel_order: [usize; 4],
    /// Number of entries in `channel_order` to visit (`1..=4`).
    pub channel_count: usize,
    /// Pixel scan order.
    pub scan_order: ZstegScanOrder,
    /// True packs MSB-first (and extracts higher bits first within each channel mask).
    pub msb_first: bool,
    /// True bitwise-inverts extracted bits before packing.
    pub invert: bool,
    /// Maximum number of output bytes to extract.
    pub max_bytes: usize,
}

impl Default for CustomLsbConfig {
    fn default() -> Self {
        Self {
            channel_masks: [0b0000_0001, 0b0000_0001, 0b0000_0001, 0],
            channel_masks_high: [0; 4],
            channel_order: [0, 1, 2, 3],
            channel_count: 3,
            scan_order: ZstegScanOrder::Xy,
            msb_first: true,
            invert: false,
            max_bytes: 4096,
        }
    }
}

impl CustomLsbConfig {
    /// Returns the combined 16-bit mask for channel `ch` (`0=R, 1=G, 2=B, 3=A`),
    /// merging `channel_masks[ch]` (bits `0..=7`) and `channel_masks_high[ch]` (bits `8..=15`).
    pub fn mask16(&self, ch: usize) -> u16 {
        if ch >= 4 {
            return 0;
        }
        (self.channel_masks[ch] as u16) | ((self.channel_masks_high[ch] as u16) << 8)
    }

    /// Enables or disables bit `bit` (`0..=15`) on channel `ch` (`0=R, 1=G, 2=B, 3=A`).
    pub fn set_bit(&mut self, ch: usize, bit: u8, enabled: bool) {
        if ch >= 4 || bit >= 16 {
            return;
        }
        let target = if bit < 8 {
            &mut self.channel_masks[ch]
        } else {
            &mut self.channel_masks_high[ch]
        };
        let mask = 1u8 << (bit & 7);
        if enabled {
            *target |= mask;
        } else {
            *target &= !mask;
        }
    }

    /// Returns whether bit `bit` (`0..=15`) is enabled on channel `ch` (`0=R, 1=G, 2=B, 3=A`).
    pub fn has_bit(&self, ch: usize, bit: u8) -> bool {
        if ch >= 4 || bit >= 16 {
            return false;
        }
        (self.mask16(ch) & (1u16 << bit)) != 0
    }
}

/// Output produced by `extract_custom_lsb`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomLsbResult {
    pub bytes: Vec<u8>,
    pub ascii_preview: String,
    pub hex_preview: String,
    pub detected_magic: Option<String>,
    pub zip_entries: Vec<(String, Vec<u8>)>,
}

// ---------------------------------------------------------------------------
// Scanline Filter Forensics & Heatmap
// ---------------------------------------------------------------------------

/// Vivid 5-color RGB palette for PNG scanline filter types `0..=4`.
pub fn filter_color_rgb(filter: u8) -> [u8; 3] {
    match filter {
        0 => [100, 116, 139], // 0 = None:    Slate Gray (#64748B)
        1 => [14, 165, 233],  // 1 = Sub:     Sky Blue (#0EA5E9)
        2 => [16, 185, 129],  // 2 = Up:      Emerald Green (#10B981)
        3 => [245, 158, 11],  // 3 = Average: Warm Amber (#F59E0B)
        4 => [244, 63, 94],   // 4 = Paeth:   Coral Rose (#F43F5E)
        _ => [217, 70, 239],  // Invalid:     Magenta (#D946EF)
    }
}

/// Human-readable PNG filter name.
pub fn filter_name(filter: u8) -> &'static str {
    match filter {
        0 => "None",
        1 => "Sub",
        2 => "Up",
        3 => "Average",
        4 => "Paeth",
        _ => "Invalid",
    }
}

/// Aggregates scanline filter statistics from the raw per-row filter bytes.
pub fn analyze_scanline_filters(raw_filters: &[u8]) -> FilterStats {
    let mut counts = [0usize; 5];
    for &f in raw_filters {
        if (f as usize) < 5 {
            counts[f as usize] += 1;
        }
    }

    let mut dominant_filter = 0u8;
    let mut best_count = 0usize;
    for (idx, &count) in counts.iter().enumerate() {
        if count > best_count {
            best_count = count;
            dominant_filter = idx as u8;
        }
    }

    FilterStats {
        counts,
        total_rows: raw_filters.len(),
        dominant_filter,
    }
}

/// Renders a 5-color row-by-row scanline filter heatmap blended over `base`.
///
/// Colors:
/// - `0 = None`: Slate Gray
/// - `1 = Sub`: Sky Blue
/// - `2 = Up`: Emerald Green
/// - `3 = Average`: Warm Amber
/// - `4 = Paeth`: Coral Rose
pub fn render_filter_heatmap(
    base: &RgbaImageBuffer,
    raw_filters: &[u8],
    blend_alpha: f32,
) -> RgbaImageBuffer {
    let alpha = blend_alpha.clamp(0.0, 1.0);
    let inv = 1.0 - alpha;
    let min_alpha_u8 = (alpha * 255.0).round().clamp(0.0, 255.0) as u8;

    let mut out = base.clone();
    if base.width == 0 || base.height == 0 || raw_filters.is_empty() {
        return out;
    }

    let w = base.width as usize;
    let h = base.height as usize;

    for y in 0..h {
        let filter_idx = if raw_filters.len() == h {
            y
        } else {
            (y.saturating_mul(raw_filters.len())) / h.max(1)
        };
        let filter = raw_filters[filter_idx.min(raw_filters.len() - 1)];
        let [or, og, ob] = filter_color_rgb(filter);

        let row_start = y.saturating_mul(w).saturating_mul(4);
        if row_start >= out.pixels.len() {
            break;
        }
        let row_end = row_start.saturating_add(w.saturating_mul(4)).min(out.pixels.len());
        for px in out.pixels[row_start..row_end].chunks_exact_mut(4) {
            px[0] = (px[0] as f32 * inv + or as f32 * alpha).round().clamp(0.0, 255.0) as u8;
            px[1] = (px[1] as f32 * inv + og as f32 * alpha).round().clamp(0.0, 255.0) as u8;
            px[2] = (px[2] as f32 * inv + ob as f32 * alpha).round().clamp(0.0, 255.0) as u8;
            px[3] = px[3].max(min_alpha_u8);
        }
    }

    out
}

// ---------------------------------------------------------------------------
// Bit-Plane Slicer & LSB Steganography Scanner
// ---------------------------------------------------------------------------

#[inline]
fn native_matches_dims(ns: &NativeSampleBuffer, w: usize, h: usize) -> bool {
    if ns.width as usize != w || ns.height as usize != h || w == 0 || h == 0 {
        return false;
    }
    let ch = ns.channels_per_pixel as usize;
    if ch == 0 || ch < ns.color_type.channels() {
        return false;
    }
    let Some(expected) = w.checked_mul(h).and_then(|px| px.checked_mul(ch)) else {
        return false;
    };
    ns.samples.len() >= expected
}

/// Reads `[R, G, B, A]` as 16-bit values for linear pixel index `lin` from a validated
/// 16-bit `NativeSampleBuffer`, falling back to `buf_alpha * 257` when the native color type
/// does not store an explicit alpha channel.
#[inline]
fn native_rgba16_at_linear(ns: &NativeSampleBuffer, lin: usize, buf_alpha: u8) -> [u16; 4] {
    let ch = ns.channels_per_pixel as usize;
    let base = lin * ch;
    let fallback_a = (buf_alpha as u16) * 257;
    match ns.color_type {
        ColorType::Grayscale => {
            let g = ns.samples[base];
            [g, g, g, fallback_a]
        }
        ColorType::GrayscaleAlpha => {
            let g = ns.samples[base];
            let a = ns.samples[base + 1];
            [g, g, g, a]
        }
        ColorType::Rgb => [
            ns.samples[base],
            ns.samples[base + 1],
            ns.samples[base + 2],
            fallback_a,
        ],
        ColorType::Rgba => [
            ns.samples[base],
            ns.samples[base + 1],
            ns.samples[base + 2],
            ns.samples[base + 3],
        ],
        ColorType::Indexed => {
            let v = ns.samples[base];
            [v, v, v, fallback_a]
        }
    }
}

/// Renders a single bit plane using exact native PNG sample depth when available:
/// - **16-bit (`ns.bit_depth == 16`)**: supports `bit: 0..=15` (`0..=7` = true low byte,
///   `8..=15` = high byte) across `Grayscale`, `GrayscaleAlpha`, `Rgb`, and `Rgba`.
/// - **1/2/4-bit (`ns.bit_depth < 8`)**: supports `bit: 0..ns.bit_depth` directly from raw
///   native samples (`Grayscale` raw sample bits, or `Indexed` raw palette-index bits for single
///   RGB channels and display RGBA for `CombinedRgb`).
/// - **8-bit or `native == None`**: renders bit `0..=7` from `buf` (identical to [`render_bit_plane`]).
pub fn render_bit_plane_native(
    buf: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    channel: BitPlaneChannel,
    bit: u8,
) -> RgbaImageBuffer {
    let mut pixels = vec![0u8; buf.pixels.len()];

    if let (Some(ns), Some((w, h))) = (native, effective_dims(buf)) {
        if native_matches_dims(ns, w, h) && ns.bit_depth == 16 {
            let shift = bit.min(15);
            let mask = 1u16 << shift;
            for (lin, (src, dst)) in buf
                .pixels
                .chunks_exact(4)
                .zip(pixels.chunks_exact_mut(4))
                .take(w * h)
                .enumerate()
            {
                let [r16, g16, b16, a16] = native_rgba16_at_linear(ns, lin, src[3]);
                match channel {
                    BitPlaneChannel::Red => {
                        let v = if (r16 & mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    BitPlaneChannel::Green => {
                        let v = if (g16 & mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    BitPlaneChannel::Blue => {
                        let v = if (b16 & mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    BitPlaneChannel::Alpha => {
                        let v = if (a16 & mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    BitPlaneChannel::CombinedRgb => {
                        let r = if (r16 & mask) != 0 { 255 } else { 0 };
                        let g = if (g16 & mask) != 0 { 255 } else { 0 };
                        let b = if (b16 & mask) != 0 { 255 } else { 0 };
                        dst.copy_from_slice(&[r, g, b, 255]);
                    }
                }
            }
            return RgbaImageBuffer {
                width: buf.width,
                height: buf.height,
                pixels,
            };
        }

        if native_matches_dims(ns, w, h) && ns.bit_depth > 0 && ns.bit_depth < 8 {
            let native_shift = bit.min(ns.bit_depth - 1);
            let native_mask = 1u16 << native_shift;
            let disp_mask = 1u8 << bit.min(7);
            let ch_stride = ns.channels_per_pixel as usize;
            for (lin, (src, dst)) in buf
                .pixels
                .chunks_exact(4)
                .zip(pixels.chunks_exact_mut(4))
                .take(w * h)
                .enumerate()
            {
                let raw = ns.samples[lin * ch_stride];
                match (ns.color_type, channel) {
                    (ColorType::Grayscale, BitPlaneChannel::Red | BitPlaneChannel::Green | BitPlaneChannel::Blue) => {
                        let v = if (raw & native_mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (ColorType::Grayscale, BitPlaneChannel::CombinedRgb) => {
                        let v = if (raw & native_mask) != 0 { 255 } else { 0 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (ColorType::Indexed, BitPlaneChannel::Red | BitPlaneChannel::Green | BitPlaneChannel::Blue) => {
                        let v = if (raw & native_mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (ColorType::Indexed, BitPlaneChannel::CombinedRgb) => {
                        let r = if (src[0] & disp_mask) != 0 { 255 } else { 0 };
                        let g = if (src[1] & disp_mask) != 0 { 255 } else { 0 };
                        let b = if (src[2] & disp_mask) != 0 { 255 } else { 0 };
                        dst.copy_from_slice(&[r, g, b, 255]);
                    }
                    (_, BitPlaneChannel::Alpha) => {
                        let v = if (src[3] & disp_mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (_, BitPlaneChannel::Red) => {
                        let v = if (src[0] & disp_mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (_, BitPlaneChannel::Green) => {
                        let v = if (src[1] & disp_mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (_, BitPlaneChannel::Blue) => {
                        let v = if (src[2] & disp_mask) != 0 { 255 } else { 12 };
                        dst.copy_from_slice(&[v, v, v, 255]);
                    }
                    (_, BitPlaneChannel::CombinedRgb) => {
                        let r = if (src[0] & disp_mask) != 0 { 255 } else { 0 };
                        let g = if (src[1] & disp_mask) != 0 { 255 } else { 0 };
                        let b = if (src[2] & disp_mask) != 0 { 255 } else { 0 };
                        dst.copy_from_slice(&[r, g, b, 255]);
                    }
                }
            }
            return RgbaImageBuffer {
                width: buf.width,
                height: buf.height,
                pixels,
            };
        }
    }

    let shift = bit.min(7);
    let mask = 1u8 << shift;

    for (src, dst) in buf
        .pixels
        .chunks_exact(4)
        .zip(pixels.chunks_exact_mut(4))
    {
        match channel {
            BitPlaneChannel::Red => {
                let v = if (src[0] & mask) != 0 { 255 } else { 12 };
                dst.copy_from_slice(&[v, v, v, 255]);
            }
            BitPlaneChannel::Green => {
                let v = if (src[1] & mask) != 0 { 255 } else { 12 };
                dst.copy_from_slice(&[v, v, v, 255]);
            }
            BitPlaneChannel::Blue => {
                let v = if (src[2] & mask) != 0 { 255 } else { 12 };
                dst.copy_from_slice(&[v, v, v, 255]);
            }
            BitPlaneChannel::Alpha => {
                let v = if (src[3] & mask) != 0 { 255 } else { 12 };
                dst.copy_from_slice(&[v, v, v, 255]);
            }
            BitPlaneChannel::CombinedRgb => {
                let r = if (src[0] & mask) != 0 { 255 } else { 0 };
                let g = if (src[1] & mask) != 0 { 255 } else { 0 };
                let b = if (src[2] & mask) != 0 { 255 } else { 0 };
                dst.copy_from_slice(&[r, g, b, 255]);
            }
        }
    }

    RgbaImageBuffer {
        width: buf.width,
        height: buf.height,
        pixels,
    }
}

/// Renders bit `0..=7` of the chosen channel as a crisp high-contrast visualization.
///
/// Single channels (`Red`, `Green`, `Blue`, `Alpha`) render as stark monochrome white/black
/// so LSB watermarks and hidden patterns stand out immediately; `CombinedRgb` renders each
/// RGB channel's selected bit independently.
pub fn render_bit_plane(
    base: &RgbaImageBuffer,
    channel: BitPlaneChannel,
    bit: u8,
) -> RgbaImageBuffer {
    render_bit_plane_native(base, None, channel, bit)
}

fn pack_bits_msb_first(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len() / 8);
    for chunk in bits.chunks_exact(8) {
        let mut byte = 0u8;
        for &b in chunk {
            byte = (byte << 1) | (b & 1);
        }
        out.push(byte);
    }
    out
}

fn pack_bits_lsb_first(bits: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bits.len() / 8);
    for chunk in bits.chunks_exact(8) {
        let mut byte = 0u8;
        for (i, &b) in chunk.iter().enumerate() {
            byte |= (b & 1) << i;
        }
        out.push(byte);
    }
    out
}

fn is_printable_ascii(b: u8) -> bool {
    (0x20..=0x7E).contains(&b)
}

fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b' ' | b'_' | b'-')
}

fn is_rare_noise_symbol(b: u8) -> bool {
    is_printable_ascii(b)
        && !b.is_ascii_alphanumeric()
        && !matches!(
            b,
            b' ' | b'_'
                | b'-'
                | b'.'
                | b','
                | b':'
                | b';'
                | b'!'
                | b'?'
                | b'/'
                | b'{'
                | b'}'
                | b'('
                | b')'
                | b'['
                | b']'
                | b'@'
                | b'#'
                | b'='
                | b'+'
                | b'\''
                | b'"'
        )
}

fn is_flag_inner_char(b: u8) -> bool {
    b.is_ascii_alphanumeric()
        || matches!(
            b,
            b'_' | b'-'
                | b'.'
                | b':'
                | b'/'
                | b'+'
                | b'='
                | b'!'
                | b'?'
                | b'@'
                | b'#'
                | b' '
                | b','
                | b'('
                | b')'
                | b'\''
        )
}

fn is_known_flag_prefix(prefix: &[u8]) -> bool {
    let lower: Vec<u8> = prefix.iter().map(|b| b.to_ascii_lowercase()).collect();
    matches!(
        lower.as_slice(),
        b"flag"
            | b"ctfshow"
            | b"ctf"
            | b"picoctf"
            | b"dasctf"
            | b"nssctf"
            | b"iscc"
            | b"hgame"
            | b"wmctf"
            | b"sctf"
            | b"xctf"
            | b"qwb"
            | b"actf"
            | b"moectf"
            | b"buuctf"
            | b"suctf"
            | b"key"
            | b"htb"
            | b"thm"
            | b"lovelypng"
    )
}

/// Searches `bytes` for a CTF flag pattern such as `ctfshow{...}` or `FLAG{...}`.
fn find_flag_substring(bytes: &[u8]) -> Option<(usize, String)> {
    for (brace_pos, &b) in bytes.iter().enumerate() {
        if b != b'{' || brace_pos < 3 {
            continue;
        }
        // Collect prefix immediately before '{'
        let mut prefix_start = brace_pos;
        while prefix_start > 0
            && brace_pos - prefix_start < 18
            && bytes[prefix_start - 1].is_ascii_alphanumeric()
        {
            prefix_start -= 1;
        }
        let prefix = &bytes[prefix_start..brace_pos];
        if prefix.len() < 3 || !prefix[0].is_ascii_alphabetic() {
            continue;
        }
        let prefix_letters = prefix.iter().filter(|c| c.is_ascii_alphabetic()).count();
        if prefix_letters < 3 {
            continue;
        }
        let known = is_known_flag_prefix(prefix);
        if !known && !prefix.iter().all(|c| c.is_ascii_alphabetic()) {
            continue;
        }

        // Collect body inside '{...}'
        let body_start = brace_pos + 1;
        let max_end = (body_start + 160).min(bytes.len());
        let mut pos = body_start;
        let mut closed = false;
        while pos < max_end {
            let ch = bytes[pos];
            if ch == b'}' {
                closed = true;
                break;
            }
            if !is_flag_inner_char(ch) {
                break;
            }
            pos += 1;
        }

        let inner = &bytes[body_start..pos];
        let mut seen = [false; 128];
        let mut distinct = 0usize;
        let mut alnum = 0usize;
        for &c in inner {
            if (c as usize) < 128 && !seen[c as usize] {
                seen[c as usize] = true;
                distinct += 1;
            }
            if c.is_ascii_alphanumeric() {
                alnum += 1;
            }
        }

        if closed {
            let valid = if known {
                inner.len() >= 3 && alnum >= 2
            } else {
                inner.len() >= 6 && alnum * 100 / inner.len() >= 70 && distinct >= 4
            };
            if valid {
                let full = &bytes[prefix_start..=pos];
                return Some((prefix_start, String::from_utf8_lossy(full).into_owned()));
            }
        } else if known && inner.len() >= 10 && alnum * 100 / inner.len() >= 75 && distinct >= 4 {
            let full = &bytes[prefix_start..pos];
            return Some((prefix_start, String::from_utf8_lossy(full).into_owned()));
        }
    }
    None
}

fn max_consistent_letter_run(slice: &[u8]) -> usize {
    let mut best = 0usize;
    let mut cur = 0usize;
    // 0 = none, 1 = all-upper, 2 = lower/title
    let mut mode = 0u8;

    for &b in slice {
        if b.is_ascii_uppercase() {
            match mode {
                0 | 1 => {
                    cur += 1;
                    mode = 1;
                }
                _ => {
                    cur = 1;
                    mode = 1;
                }
            }
        } else if b.is_ascii_lowercase() {
            match mode {
                0 => {
                    cur = 1;
                    mode = 2;
                }
                1 => {
                    if cur == 1 {
                        // TitleCase: single leading Upper followed by lower
                        cur = 2;
                    } else {
                        cur = 1;
                    }
                    mode = 2;
                }
                _ => {
                    cur += 1;
                }
            }
        } else {
            cur = 0;
            mode = 0;
        }
        if cur > best {
            best = cur;
        }
    }
    best
}

fn count_case_switches(slice: &[u8]) -> usize {
    let mut switches = 0usize;
    for w in slice.windows(2) {
        if w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase() {
            switches += 1;
        }
    }
    switches
}

fn is_pure_hex_token(slice: &[u8]) -> bool {
    if slice.len() < 8 {
        return false;
    }
    let has_upper = slice.iter().any(|b| matches!(b, b'A'..=b'F'));
    let has_lower = slice.iter().any(|b| matches!(b, b'a'..=b'f'));
    // Consistent case hex string (all lower or all upper hex digits)
    !(has_upper && has_lower) && slice.iter().all(|b| b.is_ascii_hexdigit())
}

struct TextRunAssessment {
    suspicious: bool,
    is_flag: bool,
    score: usize,
    confidence: f32,
    text: String,
    byte_offset: usize,
    byte_len: usize,
}

fn assess_ascii_run(
    slice: &[u8],
    start_offset: usize,
    bytes_after: &[u8],
) -> TextRunAssessment {
    let len = slice.len();
    if len < 6 {
        return TextRunAssessment {
            suspicious: false,
            is_flag: false,
            score: 0,
            confidence: 0.0,
            text: String::new(),
            byte_offset: start_offset,
            byte_len: 0,
        };
    }

    if let Some((rel_off, flag)) = find_flag_substring(slice) {
        let abs_off = start_offset + rel_off;
        let flag_len = flag.len();
        let bonus = if abs_off == 0 { 500 } else { 300 };
        return TextRunAssessment {
            suspicious: true,
            is_flag: true,
            score: bonus + flag_len * 4,
            confidence: if abs_off == 0 { 1.0 } else { 0.96 },
            text: flag,
            byte_offset: abs_off,
            byte_len: flag_len,
        };
    }

    let mut freq = [0u16; 128];
    let mut distinct = 0usize;
    let mut max_freq = 0usize;
    let mut alnum = 0usize;
    let mut word_chars = 0usize;
    let mut rare_sym = 0usize;

    for &b in slice {
        let idx = b as usize;
        if idx < 128 {
            if freq[idx] == 0 {
                distinct += 1;
            }
            freq[idx] = freq[idx].saturating_add(1);
            if freq[idx] as usize > max_freq {
                max_freq = freq[idx] as usize;
            }
        }
        if b.is_ascii_alphanumeric() {
            alnum += 1;
        }
        if is_word_char(b) {
            word_chars += 1;
        }
        if is_rare_noise_symbol(b) {
            rare_sym += 1;
        }
    }

    let alnum_pct = alnum * 100 / len;
    let word_pct = word_chars * 100 / len;
    let max_freq_pct = max_freq * 100 / len;
    let letter_run = max_consistent_letter_run(slice);
    let case_switches = count_case_switches(slice);
    let pure_hex = is_pure_hex_token(slice);

    let has_clean_terminator = start_offset == 0
        && (bytes_after.first() == Some(&0x00)
            || bytes_after.starts_with(&[0xFF, 0xFF])
            || bytes_after.starts_with(&[0x00, 0x00]));

    let mut same_adj = 0usize;
    let mut max_same_run = 1usize;
    let mut cur_same_run = 1usize;
    for pair in slice.windows(2) {
        if pair[0] == pair[1] {
            same_adj += 1;
            cur_same_run += 1;
            if cur_same_run > max_same_run {
                max_same_run = cur_same_run;
            }
        } else {
            cur_same_run = 1;
        }
    }
    let same_adj_pct = same_adj * 100 / len.max(1);
    let is_periodic_cycle = len >= 12
        && (2..=4usize).any(|period| {
            let matches = slice
                .iter()
                .skip(period)
                .zip(slice.iter())
                .filter(|(a, b)| a == b)
                .count();
            matches * 100 >= (len - period) * 80
        });
    let non_repetitive =
        max_freq_pct <= 55 && same_adj_pct <= 35 && max_same_run <= 5 && !is_periodic_cycle;

    let suspicious = if !non_repetitive || distinct < 4 {
        false
    } else if start_offset == 0 {
        let low_noise = rare_sym == 0 || (len >= 20 && rare_sym * 100 / len <= 5);
        let good_density = alnum_pct >= 70 || (word_pct >= 85 && alnum_pct >= 60);
        let structured = letter_run >= 3 || pure_hex;
        low_noise && good_density && structured && (len >= 12 || (len >= 8 && has_clean_terminator))
    } else {
        let low_noise = rare_sym == 0 || (len >= 24 && rare_sym * 100 / len <= 4);
        let good_density = word_pct >= 85 && alnum_pct >= 70;
        let structured = letter_run >= 4 || (len >= 16 && pure_hex && distinct >= 8);
        let natural_case = len >= 20 || case_switches * 4 <= len;
        len >= 12 && distinct >= 5 && max_freq_pct <= 50 && low_noise && good_density && structured && natural_case
    };

    let mut score = if suspicious {
        120 + len * 2 + distinct * 2 + letter_run * 4 + if start_offset == 0 { 48 } else { 0 }
    } else if distinct >= 4 && alnum >= 4 && rare_sym * 4 <= len {
        len + distinct + if start_offset == 0 { 8 } else { 0 }
    } else {
        0
    };
    if has_clean_terminator && suspicious {
        score += 24;
    }

    let confidence = if suspicious {
        let base = if start_offset == 0 { 0.86 } else { 0.72 };
        let len_boost = ((len.saturating_sub(12)) as f32 * 0.008).min(0.10);
        (base + len_boost).min(0.95)
    } else {
        0.0
    };

    let preview_end = len.min(160);
    let text = String::from_utf8_lossy(&slice[..preview_end]).into_owned();

    TextRunAssessment {
        suspicious,
        is_flag: false,
        score,
        confidence,
        text,
        byte_offset: start_offset,
        byte_len: len,
    }
}

/// Checks if `bytes` starts at offset 0 with clean valid multibyte UTF-8 text (e.g. CJK).
fn detect_leading_utf8_text(bytes: &[u8]) -> Option<(String, f32)> {
    let limit = bytes.len().min(256);
    let slice = &bytes[..limit];
    let end = slice
        .iter()
        .position(|&b| b == 0x00 || (b < 0x20 && !matches!(b, b'\n' | b'\r' | b'\t')) || b == 0x7F)
        .unwrap_or(limit);
    if end < 9 {
        return None;
    }

    let candidate = &slice[..end];
    let text = match std::str::from_utf8(candidate) {
        Ok(s) => s,
        Err(err) => {
            let valid_up_to = err.valid_up_to();
            if valid_up_to < 9 {
                return None;
            }
            std::str::from_utf8(&candidate[..valid_up_to]).ok()?
        }
    };

    let mut non_ascii_printable = 0usize;
    let mut total_chars = 0usize;
    let mut control_or_weird = 0usize;
    for ch in text.chars() {
        total_chars += 1;
        if ch.is_control() && !matches!(ch, '\n' | '\r' | '\t') {
            control_or_weird += 1;
        } else if !ch.is_ascii() {
            // Focus on CJK & common Unicode scripts to avoid random UTF-8 byte collisions
            if matches!(
                ch as u32,
                0x3000..=0x303F | 0x4E00..=0x9FFF | 0xFF00..=0xFFEF | 0x00C0..=0x024F
            ) {
                non_ascii_printable += 1;
            } else {
                control_or_weird += 1;
            }
        }
    }

    if control_or_weird == 0 && non_ascii_printable >= 4 && total_chars >= 4 {
        let trimmed = text.trim();
        if !trimmed.is_empty() {
            return Some((trimmed.chars().take(120).collect(), 0.88));
        }
    }
    None
}

struct StreamAnalysis {
    best_run: String,
    best_score: usize,
    printable_ratio: f32,
    suspicious: bool,
    fallback_preview: String,
}

fn analyze_lsb_bytes(bytes: &[u8]) -> StreamAnalysis {
    if bytes.is_empty() {
        return StreamAnalysis {
            best_run: String::new(),
            best_score: 0,
            printable_ratio: 0.0,
            suspicious: false,
            fallback_preview: String::new(),
        };
    }

    // Check leading window (or up to first NUL if leading C-string >= 8 printable bytes)
    let leading_window = &bytes[..bytes.len().min(64)];
    let leading_nul = leading_window.iter().position(|&b| b == 0);
    let ratio_slice = match leading_nul {
        Some(pos) if pos >= 8 => &leading_window[..pos],
        _ => leading_window,
    };
    let printable_in_window = ratio_slice
        .iter()
        .filter(|&&b| is_printable_ascii(b))
        .count();
    let printable_ratio = if ratio_slice.is_empty() {
        0.0
    } else {
        printable_in_window as f32 / ratio_slice.len() as f32
    };

    let fallback_preview: String = leading_window
        .iter()
        .map(|&b| if is_printable_ascii(b) { b as char } else { '.' })
        .collect();

    // Scan for best meaningful printable ASCII run using tightened anti-noise scoring
    let mut best_run = String::new();
    let mut best_score = 0usize;
    let mut suspicious = false;

    let mut start = 0usize;
    while start < bytes.len() {
        if !is_printable_ascii(bytes[start]) {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < bytes.len() && is_printable_ascii(bytes[end]) {
            end += 1;
        }
        let slice = &bytes[start..end];
        let after = &bytes[end..];
        let assessment = assess_ascii_run(slice, start, after);
        if (assessment.suspicious && !suspicious)
            || (assessment.suspicious == suspicious && assessment.score > best_score)
        {
            best_score = assessment.score;
            best_run = assessment.text;
            suspicious = assessment.suspicious;
        }
        start = end;
    }

    if !suspicious {
        if let Some((utf8_text, _)) = detect_leading_utf8_text(bytes) {
            best_run = utf8_text;
            best_score = 180;
            suspicious = true;
        }
    }

    StreamAnalysis {
        best_run,
        best_score,
        printable_ratio,
        suspicious,
        fallback_preview,
    }
}

fn scan_bit_stream(channel_name: &str, bits: &[u8]) -> LsbFinding {
    let msb_bytes = pack_bits_msb_first(bits);
    let lsb_bytes = pack_bits_lsb_first(bits);

    let msb = analyze_lsb_bytes(&msb_bytes);
    let lsb = analyze_lsb_bytes(&lsb_bytes);

    let chosen = if lsb.suspicious && !msb.suspicious {
        lsb
    } else if msb.suspicious && !lsb.suspicious {
        msb
    } else if lsb.best_score > msb.best_score {
        lsb
    } else {
        msb
    };

    let ascii_preview = if !chosen.best_run.is_empty() {
        chosen.best_run
    } else {
        chosen.fallback_preview
    };

    LsbFinding {
        channel_name: channel_name.to_string(),
        ascii_preview,
        printable_ratio: chosen.printable_ratio,
        suspicious: chosen.suspicious,
    }
}

/// Scans R, G, B, A, and interleaved RGB bit-plane 0 (LSB) streams in row-major order
/// for hidden ASCII strings or watermarks.
pub fn scan_lsb_stego(base: &RgbaImageBuffer) -> Vec<LsbFinding> {
    const MAX_BITS_PER_STREAM: usize = 32_768; // 4096 bytes per channel

    let pixel_count = base.pixels.len() / 4;
    let single_limit = pixel_count.min(MAX_BITS_PER_STREAM);
    let rgb_pixel_limit = pixel_count.min(MAX_BITS_PER_STREAM / 3);

    let mut r_bits = Vec::with_capacity(single_limit);
    let mut g_bits = Vec::with_capacity(single_limit);
    let mut b_bits = Vec::with_capacity(single_limit);
    let mut a_bits = Vec::with_capacity(single_limit);
    let mut rgb_bits = Vec::with_capacity(rgb_pixel_limit * 3);

    for (idx, px) in base.pixels.chunks_exact(4).take(single_limit).enumerate() {
        r_bits.push(px[0] & 1);
        g_bits.push(px[1] & 1);
        b_bits.push(px[2] & 1);
        a_bits.push(px[3] & 1);
        if idx < rgb_pixel_limit {
            rgb_bits.push(px[0] & 1);
            rgb_bits.push(px[1] & 1);
            rgb_bits.push(px[2] & 1);
        }
    }

    vec![
        scan_bit_stream("Red LSB", &r_bits),
        scan_bit_stream("Green LSB", &g_bits),
        scan_bit_stream("Blue LSB", &b_bits),
        scan_bit_stream("Alpha LSB", &a_bits),
        scan_bit_stream("RGB Interleaved LSB", &rgb_bits),
    ]
}

// ---------------------------------------------------------------------------
// zsteg-Class Deep LSB Engine, Custom Bit-Mask Extractor & Subtle-Diff Overlay
// ---------------------------------------------------------------------------

const ZSTEG_PREFIX_BYTES: usize = 4096;
const ZSTEG_MAX_CARVE_BYTES: usize = 2 * 1024 * 1024;
const ZSTEG_MAX_DECOMPRESSED_BYTES: usize = 4 * 1024 * 1024;
const ZSTEG_MAX_ZIP_ENTRIES: usize = 64;
const ZSTEG_MAX_FINDINGS: usize = 12;

fn effective_dims(img: &RgbaImageBuffer) -> Option<(usize, usize)> {
    let w = img.width as usize;
    let h = img.height as usize;
    if w == 0 || h == 0 {
        return None;
    }
    let valid_pixels = img.pixels.len() / 4;
    let eff_h = (valid_pixels / w).min(h);
    if eff_h == 0 {
        return None;
    }
    Some((w, eff_h))
}

fn visit_pixel_indices(
    w: usize,
    h: usize,
    order: ZstegScanOrder,
    mut visit: impl FnMut(usize) -> bool,
) {
    match order {
        ZstegScanOrder::Xy => {
            for y in 0..h {
                let row = y * w;
                for x in 0..w {
                    if !visit(row + x) {
                        return;
                    }
                }
            }
        }
        ZstegScanOrder::Yx => {
            for x in 0..w {
                for y in 0..h {
                    if !visit(y * w + x) {
                        return;
                    }
                }
            }
        }
        ZstegScanOrder::XyBottomUp => {
            for y in (0..h).rev() {
                let row = y * w;
                for x in 0..w {
                    if !visit(row + x) {
                        return;
                    }
                }
            }
        }
        ZstegScanOrder::YxBottomUp => {
            for x in 0..w {
                for y in (0..h).rev() {
                    if !visit(y * w + x) {
                        return;
                    }
                }
            }
        }
        ZstegScanOrder::XyRightToLeft => {
            for y in 0..h {
                let row = y * w;
                for x in (0..w).rev() {
                    if !visit(row + x) {
                        return;
                    }
                }
            }
        }
        ZstegScanOrder::YxRightToLeft => {
            for x in (0..w).rev() {
                for y in (0..h).rev() {
                    if !visit(y * w + x) {
                        return;
                    }
                }
            }
        }
    }
}

/// Extracts both MSB-first and LSB-first packed byte streams in a single pixel traversal.
fn extract_rgba_msb_lsb(
    img: &RgbaImageBuffer,
    order: ZstegScanOrder,
    channel_bits: &[(usize, &[u8])],
    max_bytes: usize,
) -> (Vec<u8>, Vec<u8>) {
    let Some((w, h)) = effective_dims(img) else {
        return (Vec::new(), Vec::new());
    };
    if max_bytes == 0 || channel_bits.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut msb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut lsb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut cur_msb = 0u8;
    let mut cur_lsb = 0u8;
    let mut bit_count = 0u8;
    let pixels = &img.pixels;

    visit_pixel_indices(w, h, order, |px_idx| {
        let base = px_idx * 4;
        for &(ch, bits) in channel_bits {
            let val = pixels[base + ch];
            for &shift in bits {
                let bit = (val >> shift) & 1;
                cur_msb = (cur_msb << 1) | bit;
                cur_lsb |= bit << bit_count;
                bit_count += 1;
                if bit_count == 8 {
                    msb_out.push(cur_msb);
                    lsb_out.push(cur_lsb);
                    cur_msb = 0;
                    cur_lsb = 0;
                    bit_count = 0;
                    if msb_out.len() >= max_bytes {
                        return false;
                    }
                }
            }
        }
        true
    });

    (msb_out, lsb_out)
}

/// Extracts a single packed byte stream with chosen bit-packing direction & inversion.
fn extract_rgba_single(
    img: &RgbaImageBuffer,
    order: ZstegScanOrder,
    channel_bits: &[(usize, &[u8])],
    msb_first: bool,
    invert: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let Some((w, h)) = effective_dims(img) else {
        return Vec::new();
    };
    if max_bytes == 0 || channel_bits.is_empty() {
        return Vec::new();
    }

    let mut out = Vec::with_capacity(max_bytes.min(65_536));
    let mut cur = 0u8;
    let mut bit_count = 0u8;
    let xor_bit = u8::from(invert);
    let pixels = &img.pixels;

    visit_pixel_indices(w, h, order, |px_idx| {
        let base = px_idx * 4;
        for &(ch, bits) in channel_bits {
            let val = pixels[base + ch];
            for &shift in bits {
                let bit = ((val >> shift) & 1) ^ xor_bit;
                if msb_first {
                    cur = (cur << 1) | bit;
                } else {
                    cur |= bit << bit_count;
                }
                bit_count += 1;
                if bit_count == 8 {
                    out.push(cur);
                    cur = 0;
                    bit_count = 0;
                    if out.len() >= max_bytes {
                        return false;
                    }
                }
            }
        }
        true
    });

    out
}

fn extract_palette_msb_lsb(
    indices: &[u8],
    w: usize,
    h: usize,
    order: ZstegScanOrder,
    bits: &[u8],
    max_bytes: usize,
) -> (Vec<u8>, Vec<u8>) {
    if max_bytes == 0 || bits.is_empty() || indices.len() < w.saturating_mul(h) {
        return (Vec::new(), Vec::new());
    }
    let mut msb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut lsb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut cur_msb = 0u8;
    let mut cur_lsb = 0u8;
    let mut bit_count = 0u8;

    visit_pixel_indices(w, h, order, |px_idx| {
        let val = indices[px_idx];
        for &shift in bits {
            let bit = (val >> shift) & 1;
            cur_msb = (cur_msb << 1) | bit;
            cur_lsb |= bit << bit_count;
            bit_count += 1;
            if bit_count == 8 {
                msb_out.push(cur_msb);
                lsb_out.push(cur_lsb);
                cur_msb = 0;
                cur_lsb = 0;
                bit_count = 0;
                if msb_out.len() >= max_bytes {
                    return false;
                }
            }
        }
        true
    });

    (msb_out, lsb_out)
}

fn extract_palette_single(
    indices: &[u8],
    dims: (usize, usize),
    order: ZstegScanOrder,
    bits: &[u8],
    msb_first: bool,
    invert: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let (w, h) = dims;
    if max_bytes == 0 || bits.is_empty() || indices.len() < w.saturating_mul(h) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(max_bytes.min(65_536));
    let mut cur = 0u8;
    let mut bit_count = 0u8;
    let xor_bit = u8::from(invert);

    visit_pixel_indices(w, h, order, |px_idx| {
        let val = indices[px_idx];
        for &shift in bits {
            let bit = ((val >> shift) & 1) ^ xor_bit;
            if msb_first {
                cur = (cur << 1) | bit;
            } else {
                cur |= bit << bit_count;
            }
            bit_count += 1;
            if bit_count == 8 {
                out.push(cur);
                cur = 0;
                bit_count = 0;
                if out.len() >= max_bytes {
                    return false;
                }
            }
        }
        true
    });

    out
}

fn extract_palette_raw_bytes(
    indices: &[u8],
    w: usize,
    h: usize,
    order: ZstegScanOrder,
    max_bytes: usize,
) -> Vec<u8> {
    if max_bytes == 0 || indices.len() < w.saturating_mul(h) {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(max_bytes.min(65_536));
    visit_pixel_indices(w, h, order, |px_idx| {
        out.push(indices[px_idx]);
        out.len() < max_bytes
    });
    out
}

/// Extracts both MSB-first and LSB-first packed byte streams directly from a validated
/// 16-bit `NativeSampleBuffer` (supporting any bit shifts in `0..=15`).
fn extract_native16_msb_lsb(
    ns: &NativeSampleBuffer,
    order: ZstegScanOrder,
    channel_bits: &[(usize, &[u8])],
    max_bytes: usize,
) -> (Vec<u8>, Vec<u8>) {
    let w = ns.width as usize;
    let h = ns.height as usize;
    if max_bytes == 0 || channel_bits.is_empty() || !native_matches_dims(ns, w, h) {
        return (Vec::new(), Vec::new());
    }

    let mut msb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut lsb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut cur_msb = 0u8;
    let mut cur_lsb = 0u8;
    let mut bit_count = 0u8;

    visit_pixel_indices(w, h, order, |px_idx| {
        let rgba16 = native_rgba16_at_linear(ns, px_idx, 255);
        for &(ch, bits) in channel_bits {
            if ch >= 4 {
                continue;
            }
            let val = rgba16[ch];
            for &shift in bits {
                if shift >= 16 {
                    continue;
                }
                let bit = ((val >> shift) & 1) as u8;
                cur_msb = (cur_msb << 1) | bit;
                cur_lsb |= bit << bit_count;
                bit_count += 1;
                if bit_count == 8 {
                    msb_out.push(cur_msb);
                    lsb_out.push(cur_lsb);
                    cur_msb = 0;
                    cur_lsb = 0;
                    bit_count = 0;
                    if msb_out.len() >= max_bytes {
                        return false;
                    }
                }
            }
        }
        true
    });

    (msb_out, lsb_out)
}

/// Extracts a single packed byte stream from a validated 16-bit `NativeSampleBuffer`.
fn extract_native16_single(
    ns: &NativeSampleBuffer,
    buf_opt: Option<&RgbaImageBuffer>,
    order: ZstegScanOrder,
    channel_bits: &[(usize, &[u8])],
    msb_first: bool,
    invert: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let w = ns.width as usize;
    let h = ns.height as usize;
    if max_bytes == 0 || channel_bits.is_empty() || !native_matches_dims(ns, w, h) {
        return Vec::new();
    }
    let buf_pixels = buf_opt
        .filter(|b| effective_dims(b) == Some((w, h)))
        .map(|b| b.pixels.as_slice());

    let mut out = Vec::with_capacity(max_bytes.min(65_536));
    let mut cur = 0u8;
    let mut bit_count = 0u8;
    let xor_bit = u8::from(invert);

    visit_pixel_indices(w, h, order, |px_idx| {
        let buf_a = buf_pixels
            .and_then(|p| p.get(px_idx * 4 + 3).copied())
            .unwrap_or(255);
        let rgba16 = native_rgba16_at_linear(ns, px_idx, buf_a);
        for &(ch, bits) in channel_bits {
            if ch >= 4 {
                continue;
            }
            let val = rgba16[ch];
            for &shift in bits {
                if shift >= 16 {
                    continue;
                }
                let bit = (((val >> shift) & 1) as u8) ^ xor_bit;
                if msb_first {
                    cur = (cur << 1) | bit;
                } else {
                    cur |= bit << bit_count;
                }
                bit_count += 1;
                if bit_count == 8 {
                    out.push(cur);
                    cur = 0;
                    bit_count = 0;
                    if out.len() >= max_bytes {
                        return false;
                    }
                }
            }
        }
        true
    });

    out
}

/// Extracts both MSB-first and LSB-first packed byte streams directly from a 1/2/4-bit
/// `NativeSampleBuffer` (`Grayscale` or `Indexed`, 1 sample per pixel).
fn extract_native_sub8_msb_lsb(
    ns: &NativeSampleBuffer,
    order: ZstegScanOrder,
    bits: &[u8],
    max_bytes: usize,
) -> (Vec<u8>, Vec<u8>) {
    let w = ns.width as usize;
    let h = ns.height as usize;
    if max_bytes == 0 || bits.is_empty() || !native_matches_dims(ns, w, h) {
        return (Vec::new(), Vec::new());
    }
    let ch_stride = ns.channels_per_pixel as usize;
    let mut msb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut lsb_out = Vec::with_capacity(max_bytes.min(ZSTEG_PREFIX_BYTES));
    let mut cur_msb = 0u8;
    let mut cur_lsb = 0u8;
    let mut bit_count = 0u8;

    visit_pixel_indices(w, h, order, |px_idx| {
        let val = ns.samples[px_idx * ch_stride];
        for &shift in bits {
            if shift >= ns.bit_depth {
                continue;
            }
            let bit = ((val >> shift) & 1) as u8;
            cur_msb = (cur_msb << 1) | bit;
            cur_lsb |= bit << bit_count;
            bit_count += 1;
            if bit_count == 8 {
                msb_out.push(cur_msb);
                lsb_out.push(cur_lsb);
                cur_msb = 0;
                cur_lsb = 0;
                bit_count = 0;
                if msb_out.len() >= max_bytes {
                    return false;
                }
            }
        }
        true
    });

    (msb_out, lsb_out)
}

/// Extracts a single packed byte stream directly from a 1/2/4-bit `NativeSampleBuffer`
/// (supports `Grayscale` native bits + display `Alpha`, or `Indexed` raw index bits).
fn extract_native_sub8_single(
    ns: &NativeSampleBuffer,
    buf_opt: Option<&RgbaImageBuffer>,
    order: ZstegScanOrder,
    channel_bits: &[(usize, &[u8])],
    msb_first: bool,
    invert: bool,
    max_bytes: usize,
) -> Vec<u8> {
    let w = ns.width as usize;
    let h = ns.height as usize;
    if max_bytes == 0 || channel_bits.is_empty() || !native_matches_dims(ns, w, h) {
        return Vec::new();
    }
    let ch_stride = ns.channels_per_pixel as usize;
    let buf_pixels = buf_opt
        .filter(|b| effective_dims(b) == Some((w, h)))
        .map(|b| b.pixels.as_slice());

    let mut out = Vec::with_capacity(max_bytes.min(65_536));
    let mut cur = 0u8;
    let mut bit_count = 0u8;
    let xor_bit = u8::from(invert);

    visit_pixel_indices(w, h, order, |px_idx| {
        let raw = ns.samples[px_idx * ch_stride];
        let buf_a = buf_pixels
            .and_then(|p| p.get(px_idx * 4 + 3).copied())
            .unwrap_or(255) as u16;
        for &(ch, bits) in channel_bits {
            let val = if ch == 3 { buf_a } else { raw };
            for &shift in bits {
                if shift >= 16 {
                    continue;
                }
                let bit = (((val >> shift) & 1) as u8) ^ xor_bit;
                if msb_first {
                    cur = (cur << 1) | bit;
                } else {
                    cur |= bit << bit_count;
                }
                bit_count += 1;
                if bit_count == 8 {
                    out.push(cur);
                    cur = 0;
                    bit_count = 0;
                    if out.len() >= max_bytes {
                        return false;
                    }
                }
            }
        }
        true
    });

    out
}

// ---------------------------------------------------------------------------
// ZIP / Archive / File Signature Carving inside LSB Streams
// ---------------------------------------------------------------------------

fn read_u16_le(data: &[u8], offset: usize) -> Option<u16> {
    let bytes: [u8; 2] = data.get(offset..offset + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32_le(data: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u32_be(data: &[u8], offset: usize) -> Option<u32> {
    let bytes: [u8; 4] = data.get(offset..offset + 4)?.try_into().ok()?;
    Some(u32::from_be_bytes(bytes))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Extracts Info-ZIP Unicode Path Extra Field (`0x7075`) UTF-8 filename when present.
fn extract_unicode_path_extra(extra: &[u8], raw_name: &[u8]) -> Option<String> {
    let mut pos = 0usize;
    while pos + 4 <= extra.len() {
        let header_id = read_u16_le(extra, pos)?;
        let data_size = read_u16_le(extra, pos + 2)? as usize;
        pos += 4;
        let field = extra.get(pos..pos.checked_add(data_size)?)?;
        pos += data_size;

        if header_id == 0x7075 && field.len() >= 5 && field[0] == 1 {
            let expected_crc = read_u32_le(field, 1)?;
            let utf8_name = &field[5..];
            if let Ok(s) = std::str::from_utf8(utf8_name) {
                if !s.is_empty() && crc32fast::hash(raw_name) == expected_crc {
                    return Some(s.to_string());
                }
            }
        }
    }
    None
}

fn decode_zip_filename(raw_name: &[u8], extra_primary: &[u8], extra_secondary: &[u8]) -> String {
    if let Some(u) = extract_unicode_path_extra(extra_primary, raw_name) {
        return u;
    }
    if let Some(u) = extract_unicode_path_extra(extra_secondary, raw_name) {
        return u;
    }
    if let Ok(s) = std::str::from_utf8(raw_name) {
        return s.to_string();
    }
    String::from_utf8_lossy(raw_name).into_owned()
}

fn decompress_zip_payload(method: u16, compressed: &[u8]) -> Option<Vec<u8>> {
    match method {
        0 => {
            if compressed.len() <= ZSTEG_MAX_DECOMPRESSED_BYTES {
                Some(compressed.to_vec())
            } else {
                None
            }
        }
        8 => {
            let mut dec = DeflateDecoder::new(compressed)
                .take((ZSTEG_MAX_DECOMPRESSED_BYTES + 1) as u64);
            let mut out = Vec::new();
            if dec.read_to_end(&mut out).is_ok() && out.len() <= ZSTEG_MAX_DECOMPRESSED_BYTES {
                Some(out)
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Inflates a raw Deflate stream with unknown compressed size (ZIP data-descriptor entries).
fn inflate_raw_deflate_streaming(input: &[u8]) -> Option<(Vec<u8>, usize)> {
    let mut decomp = Decompress::new(false);
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];

    loop {
        let prev_in = decomp.total_in() as usize;
        let prev_out = decomp.total_out() as usize;
        let status = decomp
            .decompress(&input[prev_in..], &mut buf, FlushDecompress::None)
            .ok()?;
        let produced = decomp.total_out() as usize - prev_out;
        if out.len() + produced > ZSTEG_MAX_DECOMPRESSED_BYTES {
            return None;
        }
        out.extend_from_slice(&buf[..produced]);

        match status {
            Status::StreamEnd => return Some((out, decomp.total_in() as usize)),
            Status::Ok => {
                if decomp.total_in() as usize == prev_in && produced == 0 {
                    return None;
                }
            }
            Status::BufError => {
                if decomp.total_in() as usize >= input.len() {
                    return None;
                }
            }
        }
    }
}

fn is_plausible_zip_lfh(data: &[u8], pos: usize) -> bool {
    let Some(slice) = data.get(pos..pos + 30) else {
        return false;
    };
    if !slice.starts_with(b"PK\x03\x04") {
        return false;
    }
    let version = read_u16_le(slice, 4).unwrap_or(u16::MAX);
    let method = read_u16_le(slice, 8).unwrap_or(u16::MAX);
    let fn_len = read_u16_le(slice, 26).unwrap_or(0) as usize;
    let ex_len = read_u16_le(slice, 28).unwrap_or(u16::MAX) as usize;
    version <= 63
        && matches!(method, 0 | 8 | 9 | 12 | 14)
        && (1..=512).contains(&fn_len)
        && ex_len <= 4096
}

/// Parses ZIP entries from `data` starting at `PK\x03\x04`, supporting Method 0 (Stored),
/// Method 8 (Deflate), Central Directory / Data Descriptors (`csize == 0`), and Info-ZIP
/// Unicode Path Extra Fields (`0x7075`). Returns `(entries, exact_archive_len)`.
fn parse_zip_archive(data: &[u8]) -> (Vec<(String, Vec<u8>)>, Option<usize>) {
    if !is_plausible_zip_lfh(data, 0) {
        return (Vec::new(), None);
    }

    // 1. Prefer Central Directory + EOCD when present (authoritative sizes for data descriptors)
    let mut search_from = 30usize;
    while search_from + 22 <= data.len() {
        let Some(rel) = find_subslice(&data[search_from..], b"PK\x05\x06") else {
            break;
        };
        let eocd_pos = search_from + rel;
        search_from = eocd_pos + 4;

        let Some(total_entries) = read_u16_le(data, eocd_pos + 10) else {
            continue;
        };
        let Some(cd_size) = read_u32_le(data, eocd_pos + 12) else {
            continue;
        };
        let Some(cd_offset) = read_u32_le(data, eocd_pos + 16) else {
            continue;
        };
        let Some(comment_len) = read_u16_le(data, eocd_pos + 20) else {
            continue;
        };

        let cd_start = cd_offset as usize;
        let cd_end = match cd_start.checked_add(cd_size as usize) {
            Some(end) if end <= eocd_pos => end,
            _ => continue,
        };
        if total_entries == 0 || !data[cd_start..cd_end].starts_with(b"PK\x01\x02") {
            continue;
        }

        let mut entries = Vec::new();
        let mut cd_pos = cd_start;
        while cd_pos + 46 <= cd_end && entries.len() < ZSTEG_MAX_ZIP_ENTRIES {
            if !data[cd_pos..].starts_with(b"PK\x01\x02") {
                break;
            }
            let method = read_u16_le(data, cd_pos + 10).unwrap_or(u16::MAX);
            let csize = read_u32_le(data, cd_pos + 20).unwrap_or(0) as usize;
            let fn_len = read_u16_le(data, cd_pos + 28).unwrap_or(0) as usize;
            let ex_len = read_u16_le(data, cd_pos + 30).unwrap_or(0) as usize;
            let cm_len = read_u16_le(data, cd_pos + 32).unwrap_or(0) as usize;
            let local_off = read_u32_le(data, cd_pos + 42).unwrap_or(u32::MAX) as usize;

            let Some(fn_end) = (cd_pos + 46).checked_add(fn_len) else {
                break;
            };
            let Some(ex_end) = fn_end.checked_add(ex_len) else {
                break;
            };
            let Some(next_cd) = ex_end.checked_add(cm_len) else {
                break;
            };
            if next_cd > cd_end {
                break;
            }

            let cd_name_raw = &data[cd_pos + 46..fn_end];
            let cd_extra = &data[fn_end..ex_end];
            cd_pos = next_cd;

            if local_off + 30 > data.len() || !data[local_off..].starts_with(b"PK\x03\x04") {
                continue;
            }
            let lfh_fn_len = read_u16_le(data, local_off + 26).unwrap_or(0) as usize;
            let lfh_ex_len = read_u16_le(data, local_off + 28).unwrap_or(0) as usize;
            let Some(lfh_fn_end) = (local_off + 30).checked_add(lfh_fn_len) else {
                continue;
            };
            let Some(payload_start) = lfh_fn_end.checked_add(lfh_ex_len) else {
                continue;
            };
            let Some(payload_end) = payload_start.checked_add(csize) else {
                continue;
            };
            if payload_end > data.len() {
                continue;
            }

            let lfh_extra = &data[lfh_fn_end..payload_start];
            let filename = decode_zip_filename(cd_name_raw, lfh_extra, cd_extra);
            if filename.ends_with('/') && csize == 0 {
                continue;
            }
            if let Some(content) = decompress_zip_payload(method, &data[payload_start..payload_end])
            {
                entries.push((filename, content));
            }
        }

        if !entries.is_empty() {
            let exact_len = (eocd_pos + 22 + comment_len as usize).min(data.len());
            return (entries, Some(exact_len));
        }
    }

    // 2. Fallback: walk sequential Local File Headers (PK\x03\x04)
    let mut entries = Vec::new();
    let mut cur = 0usize;
    while cur + 30 <= data.len()
        && data[cur..].starts_with(b"PK\x03\x04")
        && entries.len() < ZSTEG_MAX_ZIP_ENTRIES
    {
        let flags = read_u16_le(data, cur + 6).unwrap_or(0);
        let method = read_u16_le(data, cur + 8).unwrap_or(u16::MAX);
        let csize = read_u32_le(data, cur + 18).unwrap_or(0) as usize;
        let usize_hdr = read_u32_le(data, cur + 22).unwrap_or(0) as usize;
        let fn_len = read_u16_le(data, cur + 26).unwrap_or(0) as usize;
        let ex_len = read_u16_le(data, cur + 28).unwrap_or(0) as usize;

        let Some(fn_end) = (cur + 30).checked_add(fn_len) else {
            break;
        };
        let Some(payload_start) = fn_end.checked_add(ex_len) else {
            break;
        };
        if payload_start > data.len() {
            break;
        }

        let name_raw = &data[cur + 30..fn_end];
        let lfh_extra = &data[fn_end..payload_start];
        let filename = decode_zip_filename(name_raw, lfh_extra, &[]);

        if csize > 0 {
            let Some(payload_end) = payload_start.checked_add(csize) else {
                break;
            };
            if payload_end > data.len() {
                break;
            }
            if let Some(content) = decompress_zip_payload(method, &data[payload_start..payload_end])
            {
                if !(filename.ends_with('/') && content.is_empty()) {
                    entries.push((filename, content));
                }
            } else {
                break;
            }
            cur = payload_end;
            if (flags & 0x0008) != 0 {
                if data.get(cur..cur + 4) == Some(b"PK\x07\x08") {
                    cur = cur.saturating_add(16);
                } else {
                    cur = cur.saturating_add(12);
                }
            }
        } else if (flags & 0x0008) != 0 && method == 8 {
            let Some((content, consumed)) = inflate_raw_deflate_streaming(&data[payload_start..])
            else {
                break;
            };
            entries.push((filename, content));
            cur = payload_start + consumed;
            if data.get(cur..cur + 4) == Some(b"PK\x07\x08") {
                cur = cur.saturating_add(16);
            } else {
                cur = cur.saturating_add(12);
            }
        } else if usize_hdr == 0 {
            if !filename.ends_with('/') {
                entries.push((filename, Vec::new()));
            }
            cur = payload_start;
        } else {
            break;
        }
    }

    if entries.is_empty() {
        (Vec::new(), None)
    } else {
        (entries, Some(cur.min(data.len())))
    }
}

fn carve_embedded_png(data: &[u8]) -> Option<Vec<u8>> {
    const PNG_SIG: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    if data.len() < 33 || !data.starts_with(&PNG_SIG) {
        return None;
    }
    let ihdr_len = read_u32_be(data, 8)?;
    if ihdr_len != 13 || &data[12..16] != b"IHDR" {
        return None;
    }
    let w = read_u32_be(data, 16)?;
    let h = read_u32_be(data, 20)?;
    if w == 0 || h == 0 || w > 65_535 || h > 65_535 {
        return None;
    }

    let mut pos = 8usize;
    let mut saw_idat = false;
    while pos + 12 <= data.len() {
        let len = read_u32_be(data, pos)? as usize;
        let chunk_type = &data[pos + 4..pos + 8];
        if !chunk_type.iter().all(|b| b.is_ascii_alphabetic()) {
            break;
        }
        let next = pos.checked_add(12)?.checked_add(len)?;
        if next > data.len() {
            break;
        }
        if chunk_type == b"IDAT" {
            saw_idat = true;
        }
        pos = next;
        if chunk_type == b"IEND" {
            return Some(data[..pos].to_vec());
        }
    }
    if saw_idat {
        Some(data[..pos].to_vec())
    } else {
        None
    }
}

fn try_inflate_gzip(data: &[u8]) -> Option<(Vec<u8>, usize)> {
    if data.len() < 18 || !data.starts_with(&[0x1F, 0x8B, 0x08]) || (data[3] & 0xE0) != 0 {
        return None;
    }
    let mut cursor = std::io::Cursor::new(data);
    let mut out = Vec::new();
    {
        let mut dec =
            GzDecoder::new(&mut cursor).take((ZSTEG_MAX_DECOMPRESSED_BYTES + 1) as u64);
        if dec.read_to_end(&mut out).is_err() {
            return None;
        }
    }
    if out.is_empty() || out.len() > ZSTEG_MAX_DECOMPRESSED_BYTES {
        return None;
    }
    let consumed = (cursor.position() as usize).clamp(18, data.len());
    Some((out, consumed))
}

fn try_inflate_zlib(data: &[u8]) -> Option<(Vec<u8>, usize)> {
    if data.len() < 8 {
        return None;
    }
    let cmf = data[0];
    let flg = data[1];
    if (cmf & 0x0F) != 8 || (cmf >> 4) > 7 {
        return None;
    }
    if ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
        return None;
    }
    let mut decomp = Decompress::new(true);
    let mut out = Vec::new();
    let mut buf = [0u8; 8192];

    loop {
        let prev_in = decomp.total_in() as usize;
        let prev_out = decomp.total_out() as usize;
        let status = decomp
            .decompress(&data[prev_in..], &mut buf, FlushDecompress::None)
            .ok()?;
        let produced = decomp.total_out() as usize - prev_out;
        if out.len() + produced > ZSTEG_MAX_DECOMPRESSED_BYTES {
            return None;
        }
        out.extend_from_slice(&buf[..produced]);
        match status {
            Status::StreamEnd => {
                if out.len() >= 8 {
                    return Some((out, decomp.total_in() as usize));
                }
                return None;
            }
            Status::Ok => {
                if decomp.total_in() as usize == prev_in && produced == 0 {
                    return None;
                }
            }
            Status::BufError => return None,
        }
    }
}

fn is_bzip2_header(data: &[u8]) -> bool {
    data.len() >= 10
        && data.starts_with(b"BZh")
        && (b'1'..=b'9').contains(&data[3])
        && data[4..10] == [0x31, 0x41, 0x59, 0x26, 0x53, 0x59]
}

fn carve_bzip2_stream(data: &[u8]) -> Option<Vec<u8>> {
    if !is_bzip2_header(data) {
        return None;
    }
    // Look for BZip2 end-of-stream magic (48-bit 0x177245385090, byte-aligned fast check)
    const BZ2_EOS: [u8; 6] = [0x17, 0x72, 0x45, 0x38, 0x50, 0x90];
    let end = find_subslice(&data[10..], &BZ2_EOS)
        .map(|rel| (10 + rel + 10).min(data.len()))
        .unwrap_or(data.len());
    Some(data[..end].to_vec())
}

fn preview_decompressed_bytes(prefix_label: &str, bytes: &[u8]) -> String {
    if let Some((_, flag)) = find_flag_substring(bytes) {
        return format!("{prefix_label}: {flag}");
    }
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return format!("{prefix_label}: Embedded PNG ({} bytes)", bytes.len());
    }
    if let Ok(s) = std::str::from_utf8(bytes) {
        let trimmed = s.trim();
        let printable = trimmed
            .chars()
            .filter(|c| !c.is_control() || matches!(c, '\n' | '\r' | '\t'))
            .count();
        let total = trimmed.chars().count();
        if total > 0 && printable * 100 / total >= 85 {
            let short: String = trimmed.chars().take(120).collect();
            return format!("{prefix_label}: {short}");
        }
    }
    format!("{prefix_label} ({} bytes)", bytes.len())
}

fn sniff_magic_prefix(bytes: &[u8]) -> Option<(ZstegPayloadKind, usize)> {
    let head = &bytes[..bytes.len().min(64)];

    if let Some(pos) = find_subslice(head, b"PK\x03\x04") {
        if is_plausible_zip_lfh(bytes, pos) {
            return Some((ZstegPayloadKind::ZipArchive, pos));
        }
    }
    if let Some(pos) = find_subslice(head, &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        if bytes.get(pos + 12..pos + 16) == Some(b"IHDR") {
            return Some((ZstegPayloadKind::PngImage, pos));
        }
    }
    if let Some(pos) = find_subslice(head, &[0x1F, 0x8B, 0x08]) {
        if bytes.get(pos + 3).is_some_and(|&flg| (flg & 0xE0) == 0) {
            return Some((ZstegPayloadKind::GzipArchive, pos));
        }
    }
    if let Some(pos) = find_subslice(head, b"BZh") {
        if is_bzip2_header(&bytes[pos..]) {
            return Some((ZstegPayloadKind::Bzip2Archive, pos));
        }
    }
    if bytes.len() >= 12 {
        for pos in 0..bytes.len().min(16) {
            if matches!(
                bytes.get(pos..pos + 2),
                Some([0x78, 0x01 | 0x5E | 0x9C | 0xDA])
            ) && try_inflate_zlib(&bytes[pos..]).is_some()
            {
                return Some((ZstegPayloadKind::ZlibStream, pos));
            }
        }
    }
    None
}

struct ZstegStreamSpec<'a> {
    scan_order: ZstegScanOrder,
    channel_spec: &'a str,
    bit_spec: &'a str,
    msb_first: bool,
    invert: bool,
}

/// Internal rich `zsteg` hit retaining exact channel masks, bit shifts, and stream byte span
/// for Deep Search pixel pinpointing & binary walkthrough generation.
struct DetailedZstegFinding {
    finding: ZstegFinding,
    bit_depth: u8,
    channel_masks: [u8; 4],
    channel_masks_high: [u8; 4],
    channel_order: [usize; 4],
    channel_count: usize,
    channel_bits: Vec<(usize, Vec<u8>)>,
    invert: bool,
    is_palette_index: bool,
    payload_byte_offset: usize,
    payload_byte_len: usize,
    payload_sample: Vec<u8>,
}

fn channel_layout_from_bits(channel_bits: &[(usize, &[u8])]) -> ([u8; 4], [usize; 4], usize) {
    let mut masks = [0u8; 4];
    let mut order = [0usize, 1, 2, 3];
    let mut count = 0usize;
    for &(ch, shifts) in channel_bits {
        if ch < 4 && count < 4 {
            order[count] = ch;
            count += 1;
            for &s in shifts {
                if s < 8 {
                    masks[ch] |= 1u8 << s;
                }
            }
        }
    }
    let mut fill_idx = count;
    for ch in 0..4usize {
        if fill_idx >= 4 {
            break;
        }
        if !order[..count].contains(&ch) {
            order[fill_idx] = ch;
            fill_idx += 1;
        }
    }
    (masks, order, count)
}

fn make_zsteg_label(spec: &ZstegStreamSpec<'_>) -> String {
    let pack = if spec.msb_first { "msb" } else { "lsb" };
    let inv = if spec.invert { ",inv" } else { "" };
    format!(
        "{},{},{},{}{}",
        spec.bit_spec,
        spec.channel_spec.to_ascii_lowercase(),
        pack,
        spec.scan_order.short_code(),
        inv
    )
}

struct EvaluatedZstegHit {
    finding: ZstegFinding,
    payload_byte_offset: usize,
    payload_byte_len: usize,
    payload_sample: Vec<u8>,
}

fn evaluate_zsteg_stream(
    prefix_bytes: &[u8],
    spec: &ZstegStreamSpec<'_>,
    full_extractor: impl FnOnce() -> Vec<u8>,
) -> Option<EvaluatedZstegHit> {
    if prefix_bytes.is_empty() {
        return None;
    }

    // 1. Check archive / file signatures first (re-extracting full stream up to 2 MiB on hit)
    if let Some((magic_kind, offset)) = sniff_magic_prefix(prefix_bytes) {
        let full = full_extractor();
        let slice = full.get(offset..).unwrap_or(&[]);
        match magic_kind {
            ZstegPayloadKind::ZipArchive => {
                let (entries, exact_len) = parse_zip_archive(slice);
                if !entries.is_empty() {
                    let carved_len = exact_len.unwrap_or(slice.len());
                    let carved = slice[..carved_len].to_vec();
                    let sample = carved[..carved.len().min(64)].to_vec();
                    let first_preview = entries
                        .iter()
                        .find_map(|(name, data)| {
                            find_flag_substring(data).map(|(_, flag)| {
                                format!("ZIP [{name} ({}B)]: {flag}", data.len())
                            })
                        })
                        .unwrap_or_else(|| {
                            let (name, data) = &entries[0];
                            preview_decompressed_bytes(
                                &format!("ZIP [{name} ({}B)]", data.len()),
                                data,
                            )
                        });
                    return Some(EvaluatedZstegHit {
                        finding: ZstegFinding {
                            label: make_zsteg_label(spec),
                            scan_order: spec.scan_order,
                            channel_spec: spec.channel_spec.to_string(),
                            bit_spec: spec.bit_spec.to_string(),
                            msb_first: spec.msb_first,
                            payload_kind: ZstegPayloadKind::ZipArchive,
                            preview: first_preview,
                            confidence: if offset == 0 { 1.0 } else { 0.96 },
                            carved_bytes: Some(carved),
                            zip_entries: entries,
                        },
                        payload_byte_offset: offset,
                        payload_byte_len: carved_len,
                        payload_sample: sample,
                    });
                }
            }
            ZstegPayloadKind::PngImage => {
                if let Some(png_bytes) = carve_embedded_png(slice) {
                    let w = read_u32_be(&png_bytes, 16).unwrap_or(0);
                    let h = read_u32_be(&png_bytes, 20).unwrap_or(0);
                    let len = png_bytes.len();
                    let sample = png_bytes[..len.min(64)].to_vec();
                    return Some(EvaluatedZstegHit {
                        finding: ZstegFinding {
                            label: make_zsteg_label(spec),
                            scan_order: spec.scan_order,
                            channel_spec: spec.channel_spec.to_string(),
                            bit_spec: spec.bit_spec.to_string(),
                            msb_first: spec.msb_first,
                            payload_kind: ZstegPayloadKind::PngImage,
                            preview: format!("PNG {}x{} ({} bytes)", w, h, len),
                            confidence: if offset == 0 { 0.99 } else { 0.94 },
                            carved_bytes: Some(png_bytes),
                            zip_entries: Vec::new(),
                        },
                        payload_byte_offset: offset,
                        payload_byte_len: len,
                        payload_sample: sample,
                    });
                }
            }
            ZstegPayloadKind::GzipArchive => {
                if let Some((inflated, consumed)) = try_inflate_gzip(slice) {
                    let preview = preview_decompressed_bytes("GZIP", &inflated);
                    let carved = slice[..consumed].to_vec();
                    let sample = carved[..carved.len().min(64)].to_vec();
                    return Some(EvaluatedZstegHit {
                        finding: ZstegFinding {
                            label: make_zsteg_label(spec),
                            scan_order: spec.scan_order,
                            channel_spec: spec.channel_spec.to_string(),
                            bit_spec: spec.bit_spec.to_string(),
                            msb_first: spec.msb_first,
                            payload_kind: ZstegPayloadKind::GzipArchive,
                            preview,
                            confidence: if offset == 0 { 0.98 } else { 0.93 },
                            carved_bytes: Some(carved),
                            zip_entries: Vec::new(),
                        },
                        payload_byte_offset: offset,
                        payload_byte_len: consumed,
                        payload_sample: sample,
                    });
                }
            }
            ZstegPayloadKind::Bzip2Archive => {
                if let Some(bz_bytes) = carve_bzip2_stream(slice) {
                    let len = bz_bytes.len();
                    let sample = bz_bytes[..len.min(64)].to_vec();
                    return Some(EvaluatedZstegHit {
                        finding: ZstegFinding {
                            label: make_zsteg_label(spec),
                            scan_order: spec.scan_order,
                            channel_spec: spec.channel_spec.to_string(),
                            bit_spec: spec.bit_spec.to_string(),
                            msb_first: spec.msb_first,
                            payload_kind: ZstegPayloadKind::Bzip2Archive,
                            preview: format!("BZip2 stream ({} bytes)", len),
                            confidence: if offset == 0 { 0.96 } else { 0.91 },
                            carved_bytes: Some(bz_bytes),
                            zip_entries: Vec::new(),
                        },
                        payload_byte_offset: offset,
                        payload_byte_len: len,
                        payload_sample: sample,
                    });
                }
            }
            ZstegPayloadKind::ZlibStream => {
                if let Some((inflated, consumed)) = try_inflate_zlib(slice) {
                    let preview = preview_decompressed_bytes("Zlib", &inflated);
                    let carved = slice[..consumed].to_vec();
                    let sample = carved[..carved.len().min(64)].to_vec();
                    return Some(EvaluatedZstegHit {
                        finding: ZstegFinding {
                            label: make_zsteg_label(spec),
                            scan_order: spec.scan_order,
                            channel_spec: spec.channel_spec.to_string(),
                            bit_spec: spec.bit_spec.to_string(),
                            msb_first: spec.msb_first,
                            payload_kind: ZstegPayloadKind::ZlibStream,
                            preview,
                            confidence: if offset == 0 { 0.95 } else { 0.90 },
                            carved_bytes: Some(carved),
                            zip_entries: Vec::new(),
                        },
                        payload_byte_offset: offset,
                        payload_byte_len: consumed,
                        payload_sample: sample,
                    });
                }
            }
            ZstegPayloadKind::FlagText | ZstegPayloadKind::ReadableText => {}
        }
    }

    // 2. Scan for FlagText / ReadableText runs with anti-noise scoring
    let mut best_text: Option<TextRunAssessment> = None;
    let mut start = 0usize;
    while start < prefix_bytes.len() {
        if !is_printable_ascii(prefix_bytes[start]) {
            start += 1;
            continue;
        }
        let mut end = start;
        while end < prefix_bytes.len() && is_printable_ascii(prefix_bytes[end]) {
            end += 1;
        }
        let assessment = assess_ascii_run(&prefix_bytes[start..end], start, &prefix_bytes[end..]);
        if assessment.suspicious {
            let replace = match &best_text {
                None => true,
                Some(prev) => {
                    (assessment.is_flag && !prev.is_flag)
                        || (assessment.is_flag == prev.is_flag && assessment.score > prev.score)
                }
            };
            if replace {
                best_text = Some(assessment);
            }
        }
        start = end;
    }

    if let Some(hit) = best_text {
        let sample_end = (hit.byte_offset + hit.byte_len.min(64)).min(prefix_bytes.len());
        let sample = prefix_bytes
            .get(hit.byte_offset..sample_end)
            .unwrap_or(&[])
            .to_vec();
        return Some(EvaluatedZstegHit {
            finding: ZstegFinding {
                label: make_zsteg_label(spec),
                scan_order: spec.scan_order,
                channel_spec: spec.channel_spec.to_string(),
                bit_spec: spec.bit_spec.to_string(),
                msb_first: spec.msb_first,
                payload_kind: if hit.is_flag {
                    ZstegPayloadKind::FlagText
                } else {
                    ZstegPayloadKind::ReadableText
                },
                preview: hit.text,
                confidence: hit.confidence,
                carved_bytes: None,
                zip_entries: Vec::new(),
            },
            payload_byte_offset: hit.byte_offset,
            payload_byte_len: hit.byte_len,
            payload_sample: sample,
        });
    }

    // 3. Check leading valid UTF-8 multibyte text (e.g. hidden CJK message at offset 0)
    if let Some((utf8_text, conf)) = detect_leading_utf8_text(prefix_bytes) {
        let byte_len = utf8_text.len();
        let sample = prefix_bytes[..byte_len.min(64).min(prefix_bytes.len())].to_vec();
        return Some(EvaluatedZstegHit {
            finding: ZstegFinding {
                label: make_zsteg_label(spec),
                scan_order: spec.scan_order,
                channel_spec: spec.channel_spec.to_string(),
                bit_spec: spec.bit_spec.to_string(),
                msb_first: spec.msb_first,
                payload_kind: ZstegPayloadKind::ReadableText,
                preview: utf8_text,
                confidence: conf,
                carved_bytes: None,
                zip_entries: Vec::new(),
            },
            payload_byte_offset: 0,
            payload_byte_len: byte_len,
            payload_sample: sample,
        });
    }

    None
}

fn channel_letter(ch: usize) -> char {
    match ch {
        0 => 'R',
        1 => 'G',
        2 => 'B',
        3 => 'A',
        _ => '?',
    }
}

fn bits_from_mask(mask: u8, high_to_low: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if high_to_low {
        for bit in (0..8u8).rev() {
            if (mask & (1u8 << bit)) != 0 {
                out.push(bit);
            }
        }
    } else {
        for bit in 0..8u8 {
            if (mask & (1u8 << bit)) != 0 {
                out.push(bit);
            }
        }
    }
    out
}

fn bits_from_mask16(mask: u16, high_to_low: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if high_to_low {
        for bit in (0..16u8).rev() {
            if (mask & (1u16 << bit)) != 0 {
                out.push(bit);
            }
        }
    } else {
        for bit in 0..16u8 {
            if (mask & (1u16 << bit)) != 0 {
                out.push(bit);
            }
        }
    }
    out
}

fn format_bitmask_spec(channels: &[(usize, u8)], high_to_low: bool) -> String {
    if channels.is_empty() {
        return String::new();
    }
    let first_mask = channels[0].1;
    let all_same = channels.iter().all(|&(_, m)| m == first_mask);
    if all_same {
        let bits = bits_from_mask(first_mask, high_to_low);
        let list = bits
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join(",");
        format!("bits[{list}] (0x{first_mask:02X})")
    } else {
        let parts: Vec<String> = channels
            .iter()
            .map(|&(ch, m)| {
                let bits = bits_from_mask(m, high_to_low);
                let list = bits
                    .iter()
                    .map(u8::to_string)
                    .collect::<Vec<_>>()
                    .join(",");
                format!("{}:[{list}]", channel_letter(ch))
            })
            .collect();
        format!("mask({})", parts.join("+"))
    }
}

fn finding_rank_score(f: &ZstegFinding) -> i32 {
    let has_zip_flag = f.zip_entries.iter().any(|(_, d)| find_flag_substring(d).is_some());
    let base = match f.payload_kind {
        ZstegPayloadKind::ZipArchive if has_zip_flag => 1050,
        ZstegPayloadKind::FlagText => 1000,
        ZstegPayloadKind::ZipArchive => 940,
        ZstegPayloadKind::PngImage => 920,
        ZstegPayloadKind::GzipArchive => 880,
        ZstegPayloadKind::Bzip2Archive => 860,
        ZstegPayloadKind::ZlibStream => 840,
        ZstegPayloadKind::ReadableText => 500,
    };
    let simple_bonus = if f.bit_spec == "b1" { 15 } else { 0 };
    base + (f.confidence * 100.0) as i32 + simple_bonus
}

fn finding_dedup_key(f: &ZstegFinding) -> (ZstegPayloadKind, String) {
    let norm = match f.payload_kind {
        ZstegPayloadKind::ZipArchive => {
            let names: Vec<String> = f
                .zip_entries
                .iter()
                .map(|(n, d)| format!("{n}:{}", d.len()))
                .collect();
            format!("zip:{}", names.join("|"))
        }
        ZstegPayloadKind::PngImage
        | ZstegPayloadKind::GzipArchive
        | ZstegPayloadKind::Bzip2Archive
        | ZstegPayloadKind::ZlibStream => {
            let hash = f
                .carved_bytes
                .as_deref()
                .map(crc32fast::hash)
                .unwrap_or(0);
            format!("carved:{hash:08x}:{}", f.preview)
        }
        ZstegPayloadKind::FlagText | ZstegPayloadKind::ReadableText => f.preview.trim().to_string(),
    };
    (f.payload_kind, norm)
}

/// Performs a `zsteg`-class deep LSB steganography scan across multiple pixel scan orders,
/// channel permutations, bit depths, active sparse bitmasks (e.g. non-contiguous bits
/// `[4, 2, 1]`), palette indices, and embedded archive/image signatures (`ZIP`/`PNG`/`GZIP`/
/// `BZip2`/`Zlib`).
pub fn scan_zsteg_deep(
    img: &RgbaImageBuffer,
    palette_indices: Option<&[u8]>,
) -> Vec<ZstegFinding> {
    scan_zsteg_deep_detailed(img, palette_indices)
        .into_iter()
        .map(|d| d.finding)
        .collect()
}

fn scan_zsteg_deep_detailed(
    img: &RgbaImageBuffer,
    palette_indices: Option<&[u8]>,
) -> Vec<DetailedZstegFinding> {
    let Some((w, h)) = effective_dims(img) else {
        return Vec::new();
    };

    let mut raw_findings: Vec<DetailedZstegFinding> = Vec::new();

    // Detect if alpha channel is completely constant (saves redundant pure-alpha checks)
    let first_alpha = img.pixels.get(3).copied().unwrap_or(255);
    let alpha_constant = img.pixels.chunks_exact(4).all(|px| px[3] == first_alpha);

    let run_rgba_plan = |out: &mut Vec<DetailedZstegFinding>,
                         order: ZstegScanOrder,
                         channel_spec: &str,
                         bit_spec: &str,
                         channel_bits: &[(usize, &[u8])],
                         check_invert: bool| {
        let (msb_bytes, lsb_bytes) =
            extract_rgba_msb_lsb(img, order, channel_bits, ZSTEG_PREFIX_BYTES);
        let (channel_masks, channel_order, channel_count) = channel_layout_from_bits(channel_bits);
        let owned_plan: Vec<(usize, Vec<u8>)> = channel_bits
            .iter()
            .map(|&(ch, bits)| (ch, bits.to_vec()))
            .collect();

        for (msb_first, prefix) in [(true, &msb_bytes), (false, &lsb_bytes)] {
            let spec = ZstegStreamSpec {
                scan_order: order,
                channel_spec,
                bit_spec,
                msb_first,
                invert: false,
            };
            if let Some(hit) = evaluate_zsteg_stream(prefix, &spec, || {
                extract_rgba_single(
                    img,
                    order,
                    channel_bits,
                    msb_first,
                    false,
                    ZSTEG_MAX_CARVE_BYTES,
                )
            }) {
                out.push(DetailedZstegFinding {
                    finding: hit.finding,
                    bit_depth: 8,
                    channel_masks,
                    channel_masks_high: [0; 4],
                    channel_order,
                    channel_count,
                    channel_bits: owned_plan.clone(),
                    invert: false,
                    is_palette_index: false,
                    payload_byte_offset: hit.payload_byte_offset,
                    payload_byte_len: hit.payload_byte_len,
                    payload_sample: hit.payload_sample,
                });
            }

            if check_invert {
                let inv_prefix: Vec<u8> = prefix.iter().map(|&b| !b).collect();
                let inv_spec = ZstegStreamSpec {
                    scan_order: order,
                    channel_spec,
                    bit_spec,
                    msb_first,
                    invert: true,
                };
                if let Some(hit) = evaluate_zsteg_stream(&inv_prefix, &inv_spec, || {
                    extract_rgba_single(
                        img,
                        order,
                        channel_bits,
                        msb_first,
                        true,
                        ZSTEG_MAX_CARVE_BYTES,
                    )
                }) {
                    out.push(DetailedZstegFinding {
                        finding: hit.finding,
                        bit_depth: 8,
                        channel_masks,
                        channel_masks_high: [0; 4],
                        channel_order,
                        channel_count,
                        channel_bits: owned_plan.clone(),
                        invert: true,
                        is_palette_index: false,
                        payload_byte_offset: hit.payload_byte_offset,
                        payload_byte_len: hit.payload_byte_len,
                        payload_sample: hit.payload_sample,
                    });
                }
            }
        }
    };

    // 1. Standard b1 (bit 0) across primary scan orders & channel permutations
    const PRIMARY_ORDERS: [ZstegScanOrder; 4] = [
        ZstegScanOrder::Xy,
        ZstegScanOrder::Yx,
        ZstegScanOrder::XyBottomUp,
        ZstegScanOrder::YxBottomUp,
    ];
    const B1_CHANNELS: [(&str, &[usize], bool); 13] = [
        ("R", &[0], true),
        ("G", &[1], true),
        ("B", &[2], true),
        ("A", &[3], true),
        ("RG", &[0, 1], false),
        ("RB", &[0, 2], false),
        ("GB", &[1, 2], false),
        ("RGB", &[0, 1, 2], true),
        ("BGR", &[2, 1, 0], true),
        ("RGBA", &[0, 1, 2, 3], false),
        ("BGRA", &[2, 1, 0, 3], false),
        ("ABGR", &[3, 2, 1, 0], false),
        ("ABG", &[3, 2, 1], true),
    ];

    for &order in &PRIMARY_ORDERS {
        for &(ch_name, ch_list, check_inv) in &B1_CHANNELS {
            if alpha_constant && ch_list.contains(&3) {
                continue;
            }
            let plan: Vec<(usize, &[u8])> = ch_list.iter().map(|&c| (c, &[0u8][..])).collect();
            run_rgba_plan(&mut raw_findings, order, ch_name, "b1", &plan, check_inv);
        }
    }

    // Also cover right-to-left scan orders for core RGB/single channels
    const RTL_ORDERS: [ZstegScanOrder; 2] = [
        ZstegScanOrder::XyRightToLeft,
        ZstegScanOrder::YxRightToLeft,
    ];
    const CORE_CHANNELS: [(&str, &[usize]); 5] = [
        ("R", &[0]),
        ("G", &[1]),
        ("B", &[2]),
        ("RGB", &[0, 1, 2]),
        ("BGR", &[2, 1, 0]),
    ];
    for &order in &RTL_ORDERS {
        for &(ch_name, ch_list) in &CORE_CHANNELS {
            let plan: Vec<(usize, &[u8])> = ch_list.iter().map(|&c| (c, &[0u8][..])).collect();
            run_rgba_plan(&mut raw_findings, order, ch_name, "b1", &plan, false);
        }
    }

    // 2. Bit 1 (b1@bit1) on Xy & Yx
    const BIT1_CHANNELS: [(&str, &[usize]); 7] = [
        ("R", &[0]),
        ("G", &[1]),
        ("B", &[2]),
        ("RGB", &[0, 1, 2]),
        ("BGR", &[2, 1, 0]),
        ("RGBA", &[0, 1, 2, 3]),
        ("ABG", &[3, 2, 1]),
    ];
    for &order in &[ZstegScanOrder::Xy, ZstegScanOrder::Yx] {
        for &(ch_name, ch_list) in &BIT1_CHANNELS {
            if alpha_constant && ch_list.contains(&3) {
                continue;
            }
            let plan: Vec<(usize, &[u8])> = ch_list.iter().map(|&c| (c, &[1u8][..])).collect();
            run_rgba_plan(&mut raw_findings, order, ch_name, "b1@bit1", &plan, false);
        }
    }

    // 3. 2-bit LSB (b2: bits [1, 0] and [0, 1]) on core channels
    const B2_CHANNELS: [(&str, &[usize]); 6] = [
        ("R", &[0]),
        ("G", &[1]),
        ("B", &[2]),
        ("RGB", &[0, 1, 2]),
        ("BGR", &[2, 1, 0]),
        ("RGBA", &[0, 1, 2, 3]),
    ];
    for &order in &PRIMARY_ORDERS {
        for &(ch_name, ch_list) in &B2_CHANNELS {
            if alpha_constant && ch_list.contains(&3) {
                continue;
            }
            let plan_hi: Vec<(usize, &[u8])> =
                ch_list.iter().map(|&c| (c, &[1u8, 0u8][..])).collect();
            run_rgba_plan(&mut raw_findings, order, ch_name, "b2", &plan_hi, false);
        }
    }

    // 4. 4-bit nibble LSB (b4) on Xy / Yx
    for &order in &[ZstegScanOrder::Xy, ZstegScanOrder::Yx] {
        for &(ch_name, ch_list) in &[
            ("R", &[0][..]),
            ("G", &[1][..]),
            ("B", &[2][..]),
            ("RGB", &[0, 1, 2][..]),
        ] {
            let plan: Vec<(usize, &[u8])> = ch_list
                .iter()
                .map(|&c| (c, &[3u8, 2u8, 1u8, 0u8][..]))
                .collect();
            run_rgba_plan(&mut raw_findings, order, ch_name, "b4", &plan, false);
        }
    }

    // 5. Palette-index LSB & raw stream scanning (when indexed PNG indices are provided)
    if let Some(indices) = palette_indices {
        if indices.len() >= w.saturating_mul(h) {
            for &order in &PRIMARY_ORDERS {
                for &(bit_spec, bits) in &[("b1", &[0u8][..]), ("b2", &[1u8, 0u8][..])] {
                    let (msb_bytes, lsb_bytes) =
                        extract_palette_msb_lsb(indices, w, h, order, bits, ZSTEG_PREFIX_BYTES);
                    let mut mask = 0u8;
                    for &b in bits {
                        mask |= 1u8 << b;
                    }
                    for (msb_first, prefix) in [(true, &msb_bytes), (false, &lsb_bytes)] {
                        let spec = ZstegStreamSpec {
                            scan_order: order,
                            channel_spec: "PaletteIndex",
                            bit_spec,
                            msb_first,
                            invert: false,
                        };
                        if let Some(hit) = evaluate_zsteg_stream(prefix, &spec, || {
                            extract_palette_single(
                                indices,
                                (w, h),
                                order,
                                bits,
                                msb_first,
                                false,
                                ZSTEG_MAX_CARVE_BYTES,
                            )
                        }) {
                            raw_findings.push(DetailedZstegFinding {
                                finding: hit.finding,
                                bit_depth: 8,
                                channel_masks: [mask, 0, 0, 0],
                                channel_masks_high: [0; 4],
                                channel_order: [0, 1, 2, 3],
                                channel_count: 1,
                                channel_bits: vec![(0, bits.to_vec())],
                                invert: false,
                                is_palette_index: true,
                                payload_byte_offset: hit.payload_byte_offset,
                                payload_byte_len: hit.payload_byte_len,
                                payload_sample: hit.payload_sample,
                            });
                        }
                    }
                }
                let raw_prefix =
                    extract_palette_raw_bytes(indices, w, h, order, ZSTEG_PREFIX_BYTES);
                let raw_spec = ZstegStreamSpec {
                    scan_order: order,
                    channel_spec: "PaletteIndex",
                    bit_spec: "b8",
                    msb_first: true,
                    invert: false,
                };
                if let Some(hit) = evaluate_zsteg_stream(&raw_prefix, &raw_spec, || {
                    extract_palette_raw_bytes(indices, w, h, order, ZSTEG_MAX_CARVE_BYTES)
                }) {
                    raw_findings.push(DetailedZstegFinding {
                        finding: hit.finding,
                        bit_depth: 8,
                        channel_masks: [0xFF, 0, 0, 0],
                        channel_masks_high: [0; 4],
                        channel_order: [0, 1, 2, 3],
                        channel_count: 1,
                        channel_bits: vec![(0, vec![7, 6, 5, 4, 3, 2, 1, 0])],
                        invert: false,
                        is_palette_index: true,
                        payload_byte_offset: hit.payload_byte_offset,
                        payload_byte_len: hit.payload_byte_len,
                        payload_sample: hit.payload_sample,
                    });
                }
            }
        }
    }

    // 6. Active-Bitmask Auto-Detector (catches non-contiguous sparse masks like misc56's RG [4,2,1])
    let mut seen_masks: HashSet<(ZstegScanOrder, Vec<(usize, u8)>)> = HashSet::new();
    const SAMPLE_CHECKPOINTS: [usize; 3] = [64, 256, 2048];

    for &order in &PRIMARY_ORDERS {
        let mut first_px: Option<[u8; 4]> = None;
        let mut diff_masks = [0u8; 4];
        let mut sampled = 0usize;
        let mut checkpoint_masks: Vec<[u8; 4]> = Vec::new();
        let mut next_cp = 0usize;

        visit_pixel_indices(w, h, order, |px_idx| {
            let base = px_idx * 4;
            let px = [
                img.pixels[base],
                img.pixels[base + 1],
                img.pixels[base + 2],
                img.pixels[base + 3],
            ];
            match first_px {
                None => first_px = Some(px),
                Some(p0) => {
                    for c in 0..4 {
                        diff_masks[c] |= px[c] ^ p0[c];
                    }
                }
            }
            sampled += 1;
            if next_cp < SAMPLE_CHECKPOINTS.len() && sampled >= SAMPLE_CHECKPOINTS[next_cp] {
                checkpoint_masks.push(diff_masks);
                next_cp += 1;
            }
            sampled < 2048
        });
        if sampled > 1 && checkpoint_masks.last() != Some(&diff_masks) {
            checkpoint_masks.push(diff_masks);
        }

        for masks in checkpoint_masks {
            let sparse: Vec<(usize, u8)> = masks
                .iter()
                .enumerate()
                .filter_map(|(ch, &m)| {
                    let ones = m.count_ones();
                    if (1..=4).contains(&ones) {
                        Some((ch, m))
                    } else {
                        None
                    }
                })
                .collect();

            if sparse.is_empty() {
                continue;
            }

            // Build candidate channel orderings: forward, reversed, and individual multi-bit channels
            let mut candidates: Vec<Vec<(usize, u8)>> = Vec::new();
            let has_non_lsb0 = sparse.iter().any(|&(_, m)| m != 0x01);
            if has_non_lsb0 || sparse.len() >= 2 {
                candidates.push(sparse.clone());
                if sparse.len() >= 2 {
                    let mut rev = sparse.clone();
                    rev.reverse();
                    candidates.push(rev);
                }
            }
            for &(ch, m) in &sparse {
                if m != 0x01 && m.count_ones() >= 2 {
                    candidates.push(vec![(ch, m)]);
                }
            }

            for cand in candidates {
                // Skip trivial b1 single/standard masks already tested in Step 1 unless non-standard
                if !cand.iter().any(|&(_, m)| m != 0x01) {
                    let chs: Vec<usize> = cand.iter().map(|&(c, _)| c).collect();
                    let already_standard = B1_CHANNELS.iter().any(|&(_, std_chs, _)| std_chs == chs.as_slice());
                    if already_standard {
                        continue;
                    }
                }
                if !seen_masks.insert((order, cand.clone())) {
                    continue;
                }

                let ch_spec: String = cand.iter().map(|&(c, _)| channel_letter(c)).collect();
                for high_to_low in [true, false] {
                    let owned_bits: Vec<(usize, Vec<u8>)> = cand
                        .iter()
                        .map(|&(ch, m)| (ch, bits_from_mask(m, high_to_low)))
                        .collect();
                    // If every active channel has only 1 bit, low_to_high is identical to high_to_low
                    if !high_to_low && owned_bits.iter().all(|(_, b)| b.len() <= 1) {
                        continue;
                    }
                    let plan: Vec<(usize, &[u8])> = owned_bits
                        .iter()
                        .map(|(ch, b)| (*ch, b.as_slice()))
                        .collect();
                    let bit_spec = format_bitmask_spec(&cand, high_to_low);
                    run_rgba_plan(&mut raw_findings, order, &ch_spec, &bit_spec, &plan, false);
                }
            }
        }
    }

    // 7. Deduplicate & sort best-first (keeping top ZSTEG_MAX_FINDINGS)
    let mut best_by_key: HashMap<(ZstegPayloadKind, String), DetailedZstegFinding> = HashMap::new();
    for detailed in raw_findings {
        let key = finding_dedup_key(&detailed.finding);
        let new_rank = finding_rank_score(&detailed.finding);
        match best_by_key.get(&key) {
            Some(existing) if finding_rank_score(&existing.finding) >= new_rank => {}
            _ => {
                best_by_key.insert(key, detailed);
            }
        }
    }

    let mut results: Vec<DetailedZstegFinding> = best_by_key.into_values().collect();
    results.sort_by(|a, b| {
        finding_rank_score(&b.finding)
            .cmp(&finding_rank_score(&a.finding))
            .then_with(|| a.finding.label.cmp(&b.finding.label))
    });
    results.truncate(ZSTEG_MAX_FINDINGS);
    results
}

/// Stegsolve-style custom bit-mask LSB extractor supporting full native PNG bit depths:
/// - **16-bit**: extracts bits `0..=15` via `config.mask16(ch)` directly from `native`.
/// - **1/2/4-bit**: extracts raw native sample bits `0..ns.bit_depth` for `Grayscale` (and
///   single-channel `Indexed` palette index extraction) directly from `native`.
/// - **8-bit or `native == None`**: extracts bits `0..=7` from `buf` (`extract_custom_lsb`).
pub fn extract_custom_lsb_native(
    buf: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    config: &CustomLsbConfig,
) -> CustomLsbResult {
    let empty = CustomLsbResult {
        bytes: Vec::new(),
        ascii_preview: String::new(),
        hex_preview: String::new(),
        detected_magic: None,
        zip_entries: Vec::new(),
    };

    let count = config.channel_count.min(4);
    let max_bytes = config.max_bytes.min(ZSTEG_MAX_DECOMPRESSED_BYTES);
    let Some((w, h)) = effective_dims(buf) else {
        return empty;
    };
    if count == 0 || max_bytes == 0 {
        return empty;
    }

    let bytes = if let Some(ns) = native.filter(|n| native_matches_dims(n, w, h) && n.bit_depth == 16)
    {
        let mut owned_bits: Vec<(usize, Vec<u8>)> = Vec::with_capacity(count);
        for &ch in &config.channel_order[..count] {
            if ch >= 4 {
                continue;
            }
            let mask16 = config.mask16(ch);
            if mask16 == 0 {
                continue;
            }
            owned_bits.push((ch, bits_from_mask16(mask16, config.msb_first)));
        }
        if owned_bits.is_empty() {
            return empty;
        }
        let plan: Vec<(usize, &[u8])> = owned_bits
            .iter()
            .map(|(ch, bits)| (*ch, bits.as_slice()))
            .collect();
        extract_native16_single(
            ns,
            Some(buf),
            config.scan_order,
            &plan,
            config.msb_first,
            config.invert,
            max_bytes,
        )
    } else if let Some(ns) =
        native.filter(|n| native_matches_dims(n, w, h) && n.bit_depth > 0 && n.bit_depth < 8)
    {
        let valid_native_mask = ((1u16 << ns.bit_depth) - 1) as u8;
        let use_native_sub8 = match ns.color_type {
            ColorType::Grayscale => true,
            ColorType::Indexed => {
                // Single-channel extraction on channel 0 with bits within native index depth
                // extracts exact raw palette index bits; multi-channel RGB falls through to
                // display palette RGBA so palette-color stego works as expected.
                let active_chs: Vec<usize> = config.channel_order[..count]
                    .iter()
                    .copied()
                    .filter(|&c| c < 4 && config.channel_masks[c] != 0)
                    .collect();
                active_chs == [0] && (config.channel_masks[0] & !valid_native_mask) == 0
            }
            _ => false,
        };

        if use_native_sub8 {
            let mut owned_bits: Vec<(usize, Vec<u8>)> = Vec::with_capacity(count);
            for &ch in &config.channel_order[..count] {
                if ch >= 4 {
                    continue;
                }
                let eff_mask = if ch == 3 {
                    config.channel_masks[ch]
                } else {
                    config.channel_masks[ch] & valid_native_mask
                };
                if eff_mask == 0 {
                    continue;
                }
                owned_bits.push((ch, bits_from_mask(eff_mask, config.msb_first)));
            }
            if owned_bits.is_empty() {
                return empty;
            }
            let plan: Vec<(usize, &[u8])> = owned_bits
                .iter()
                .map(|(ch, bits)| (*ch, bits.as_slice()))
                .collect();
            extract_native_sub8_single(
                ns,
                Some(buf),
                config.scan_order,
                &plan,
                config.msb_first,
                config.invert,
                max_bytes,
            )
        } else {
            let mut owned_bits: Vec<(usize, Vec<u8>)> = Vec::with_capacity(count);
            for &ch in &config.channel_order[..count] {
                if ch >= 4 {
                    continue;
                }
                let mask = config.channel_masks[ch];
                if mask == 0 {
                    continue;
                }
                owned_bits.push((ch, bits_from_mask(mask, config.msb_first)));
            }
            if owned_bits.is_empty() {
                return empty;
            }
            let plan: Vec<(usize, &[u8])> = owned_bits
                .iter()
                .map(|(ch, bits)| (*ch, bits.as_slice()))
                .collect();
            extract_rgba_single(
                buf,
                config.scan_order,
                &plan,
                config.msb_first,
                config.invert,
                max_bytes,
            )
        }
    } else {
        let mut owned_bits: Vec<(usize, Vec<u8>)> = Vec::with_capacity(count);
        for &ch in &config.channel_order[..count] {
            if ch >= 4 {
                continue;
            }
            let mask = config.channel_masks[ch];
            if mask == 0 {
                continue;
            }
            owned_bits.push((ch, bits_from_mask(mask, config.msb_first)));
        }
        if owned_bits.is_empty() {
            return empty;
        }
        let plan: Vec<(usize, &[u8])> = owned_bits
            .iter()
            .map(|(ch, bits)| (*ch, bits.as_slice()))
            .collect();
        extract_rgba_single(
            buf,
            config.scan_order,
            &plan,
            config.msb_first,
            config.invert,
            max_bytes,
        )
    };

    let ascii_preview: String = bytes
        .iter()
        .take(256)
        .map(|&b| if is_printable_ascii(b) { b as char } else { '.' })
        .collect();

    let hex_preview: String = bytes
        .iter()
        .take(64)
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ");

    let mut zip_entries = Vec::new();
    let head = &bytes[..bytes.len().min(64)];
    let detected_magic = if let Some(pos) = find_subslice(head, b"PK\x03\x04") {
        if is_plausible_zip_lfh(&bytes, pos) {
            let (entries, _) = parse_zip_archive(&bytes[pos..]);
            zip_entries = entries;
            Some("ZIP Archive (PK)".to_string())
        } else {
            None
        }
    } else if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        Some("Embedded PNG Image".to_string())
    } else if bytes.starts_with(&[0x1F, 0x8B, 0x08]) {
        Some("GZIP Archive".to_string())
    } else if is_bzip2_header(&bytes) {
        Some("BZip2 Archive".to_string())
    } else if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        Some("Embedded JPEG Image".to_string())
    } else if bytes.starts_with(b"%PDF") {
        Some("Embedded PDF Document".to_string())
    } else if try_inflate_zlib(&bytes).is_some() {
        Some("Zlib Stream".to_string())
    } else if find_flag_substring(&bytes[..bytes.len().min(4096)]).is_some() {
        Some("Flag / ASCII Text".to_string())
    } else {
        None
    };

    CustomLsbResult {
        bytes,
        ascii_preview,
        hex_preview,
        detected_magic,
        zip_entries,
    }
}

/// Stegsolve-style custom bit-mask LSB extractor supporting arbitrary per-channel bitmasks
/// (`bit 0 = LSB .. bit 7 = MSB`), channel traversal order, pixel scan order, bit packing
/// direction, and inversion.
pub fn extract_custom_lsb(img: &RgbaImageBuffer, cfg: &CustomLsbConfig) -> CustomLsbResult {
    extract_custom_lsb_native(img, None, cfg)
}

/// Highlights pixels whose RGB differs subtly (`1..=24` per channel) from the image's dominant
/// background color (e.g. near-white palette stego such as CTFshow `misc55`) OR whose alpha is
/// semi-transparent (`1..=254`), amplifying tiny hidden differences into high-contrast colors.
pub fn render_subtle_diff_overlay(img: &RgbaImageBuffer) -> RgbaImageBuffer {
    let pixel_count = img.pixels.len() / 4;
    if img.width == 0 || img.height == 0 || pixel_count == 0 {
        return img.clone();
    }

    // Sample up to ~65,536 evenly spaced pixels to find the dominant background RGBA color
    let step = (pixel_count / 65_536).max(1);
    let mut counts: HashMap<[u8; 4], usize> = HashMap::new();
    for px in img.pixels.chunks_exact(4).step_by(step) {
        let key = [px[0], px[1], px[2], px[3]];
        *counts.entry(key).or_insert(0) += 1;
    }
    let dominant = counts
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map(|(rgba, _)| rgba)
        .unwrap_or([255, 255, 255, 255]);

    const SUBTLE_RGB_THRESHOLD: u8 = 24;
    let mut out_pixels = vec![0u8; img.pixels.len()];

    for (src, dst) in img
        .pixels
        .chunks_exact(4)
        .zip(out_pixels.chunks_exact_mut(4))
    {
        let dr = src[0].abs_diff(dominant[0]);
        let dg = src[1].abs_diff(dominant[1]);
        let db = src[2].abs_diff(dominant[2]);
        let max_rgb_diff = dr.max(dg).max(db);
        let semi_transparent = (1..=254).contains(&src[3]);

        if semi_transparent {
            // Vivid electric cyan/magenta highlight for semi-transparent alpha stego (e.g. a=254)
            let boost_r = if dr > 0 { 255 } else { 32 };
            let boost_g = if dg > 0 { 255 } else { 224 };
            let boost_b = if db > 0 || dr == 0 { 255 } else { 180 };
            dst.copy_from_slice(&[boost_r, boost_g, boost_b, 255]);
        } else if (1..=SUBTLE_RGB_THRESHOLD).contains(&max_rgb_diff) {
            // Map each non-zero subtle channel delta to an ultra-bright channel component so
            // all 7 combinations of 1-LSB R/G/B tweaks render as crisp distinct colors!
            let amp = |d: u8| -> u8 {
                if d == 0 {
                    28
                } else {
                    (205u16 + u16::from(d) * 2).min(255) as u8
                }
            };
            dst.copy_from_slice(&[amp(dr), amp(dg), amp(db), 255]);
        } else if max_rgb_diff == 0 && src[3] == dominant[3] {
            // Dominant background: dark neutral canvas for maximum contrast
            dst.copy_from_slice(&[16, 18, 24, 255]);
        } else {
            // Normal high-contrast visible artwork: dim grayscale silhouette for orientation
            let luma = ((u16::from(src[0]) * 77 + u16::from(src[1]) * 150 + u16::from(src[2]) * 29)
                >> 8) as u8;
            let muted = 24 + (luma / 4);
            dst.copy_from_slice(&[muted, muted, muted, 255]);
        }
    }

    RgbaImageBuffer {
        width: img.width,
        height: img.height,
        pixels: out_pixels,
    }
}

// ---------------------------------------------------------------------------
// Trailing Data Inspection
// ---------------------------------------------------------------------------

fn detect_trailing_format(data: &[u8]) -> String {
    if data.starts_with(b"PK\x03\x04") || data.starts_with(b"PK\x05\x06") {
        return "ZIP Archive (PK)".to_string();
    }
    if data.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return "Embedded PNG Image".to_string();
    }
    if data.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return "Embedded JPEG Image".to_string();
    }
    if data.starts_with(b"%PDF") {
        return "Embedded PDF Document".to_string();
    }
    if data.starts_with(b"GIF87a") || data.starts_with(b"GIF89a") {
        return "Embedded GIF Image".to_string();
    }
    if data.starts_with(b"Rar!") {
        return "RAR Archive".to_string();
    }
    if data.starts_with(&[0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C]) {
        return "7-Zip Archive".to_string();
    }
    if data.starts_with(&[0x1F, 0x8B]) {
        return "GZIP Archive".to_string();
    }
    if let Ok(s) = std::str::from_utf8(data) {
        let printable = s
            .chars()
            .filter(|c| !c.is_control() || matches!(c, '\n' | '\r' | '\t'))
            .count();
        let total = s.chars().count();
        if total > 0 && (printable * 100 / total) >= 80 {
            return "UTF-8 Text".to_string();
        }
    }
    "Unknown Binary".to_string()
}

/// Inspects hidden bytes appended after `IEND`, sniffing common file signatures.
pub fn inspect_trailing_data(doc: &PngDocument) -> Option<TrailingDataReport> {
    if doc.trailing_data.is_empty() {
        return None;
    }
    let data = &doc.trailing_data;
    let detected_format = detect_trailing_format(data);

    let ascii_preview: String = data
        .iter()
        .take(256)
        .map(|&b| if is_printable_ascii(b) { b as char } else { '.' })
        .collect();

    let hex_preview: String = data
        .iter()
        .take(64)
        .map(|b| format!("{b:02X}"))
        .collect::<Vec<_>>()
        .join(" ");

    Some(TrailingDataReport {
        byte_len: data.len(),
        detected_format,
        ascii_preview,
        hex_preview,
    })
}

// ---------------------------------------------------------------------------
// Hex Inspector & Byte Patch Engine
// ---------------------------------------------------------------------------

/// Formats `data` into 16-byte rows starting at `start_offset`, up to `max_rows` rows.
pub fn format_hex_dump(data: &[u8], max_rows: usize, start_offset: usize) -> Vec<HexRow> {
    if start_offset >= data.len() || max_rows == 0 {
        return Vec::new();
    }

    let mut rows = Vec::new();
    let slice = &data[start_offset..];

    for (row_idx, chunk) in slice.chunks(16).take(max_rows).enumerate() {
        let mut hex_bytes = String::with_capacity(49);
        let mut ascii = String::with_capacity(16);

        for (i, &b) in chunk.iter().enumerate() {
            if i == 8 {
                hex_bytes.push_str("  ");
            } else if i > 0 {
                hex_bytes.push(' ');
            }
            hex_bytes.push_str(&format!("{b:02X}"));
            ascii.push(if is_printable_ascii(b) { b as char } else { '.' });
        }

        rows.push(HexRow {
            offset: start_offset + row_idx * 16,
            hex_bytes,
            ascii,
            raw_len: chunk.len(),
        });
    }

    rows
}

/// Parses a user-entered hex patch string into raw bytes.
///
/// Accepts whitespace, commas, colons, dashes, and optional `0x` prefixes
/// (e.g. `"89 50 4E 47"`, `"0x89, 0x50"`, `"89504e47"`).
pub fn parse_hex_patch(hex_str: &str) -> Result<Vec<u8>, CoreError> {
    let mut digits = String::with_capacity(hex_str.len());
    let mut chars = hex_str.chars().peekable();

    while let Some(c) = chars.next() {
        if c.is_ascii_whitespace() || matches!(c, ',' | ':' | '-' | '_') {
            continue;
        }
        if c == '0' && matches!(chars.peek(), Some('x' | 'X')) {
            chars.next();
            continue;
        }
        if c.is_ascii_hexdigit() {
            digits.push(c);
        } else {
            return Err(CoreError::InvalidChunkData(format!(
                "Invalid character '{}' in hex input",
                c
            )));
        }
    }

    if !digits.len().is_multiple_of(2) {
        return Err(CoreError::InvalidChunkData(format!(
            "Hex input has odd number of hex digits ({})",
            digits.len()
        )));
    }

    let mut out = Vec::with_capacity(digits.len() / 2);
    let bytes = digits.as_bytes();
    for pair in bytes.chunks_exact(2) {
        let pair_str = std::str::from_utf8(pair)
            .map_err(|e| CoreError::InvalidChunkData(e.to_string()))?;
        let val = u8::from_str_radix(pair_str, 16)
            .map_err(|e| CoreError::InvalidChunkData(e.to_string()))?;
        out.push(val);
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// Unified Deep Search (深度搜索) Engine, Teaching Proof & Spotlight Renderer
// ---------------------------------------------------------------------------

fn default_bit_depth_8() -> u8 {
    8
}

/// Exact spatial & bit-plane coordinates of a pixel-level steganography payload.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelStegoLocation {
    pub image_width: u32,
    pub image_height: u32,
    pub scan_order: ZstegScanOrder,
    /// Native sample bit depth (`1`, `2`, `4`, `8`, or `16`). Defaults to `8`.
    #[serde(default = "default_bit_depth_8")]
    pub bit_depth: u8,
    /// Per-channel bitmasks `[R, G, B, A]`, where bit 0 = LSB .. bit 7 = MSB (low byte for 16-bit).
    pub channel_masks: [u8; 4],
    /// Per-channel high-byte bitmasks `[R, G, B, A]` for 16-bit channels (bits `8..=15`).
    #[serde(default)]
    pub channel_masks_high: [u8; 4],
    /// Order in which RGBA channels (`0=R, 1=G, 2=B, 3=A`) are visited per pixel.
    pub channel_order: [usize; 4],
    /// Number of active entries in `channel_order` (`1..=4`).
    pub channel_count: usize,
    pub msb_first: bool,
    pub start_pixel: (u32, u32),
    pub end_pixel: (u32, u32),
    /// Inclusive pixel bounding box `(min_x, min_y, max_x, max_y)`.
    pub bbox: (u32, u32, u32, u32),
    pub start_bit_index: usize,
    pub bit_count: usize,
    /// Exact count of unique pixels carrying the payload.
    pub pixel_count: usize,
    pub total_pixels: usize,
    pub payload_byte_len: usize,
    pub payload_byte_offset: usize,
}

impl PixelStegoLocation {
    /// Total number of extracted bits per visited pixel across the active channel masks.
    pub fn bits_per_pixel(&self) -> usize {
        let count = self.channel_count.min(4);
        let mut total = 0usize;
        for &ch in &self.channel_order[..count] {
            if ch < 4 {
                total += self.channel_masks[ch].count_ones() as usize
                    + self.channel_masks_high[ch].count_ones() as usize;
            }
        }
        total
    }

    /// Converts this discovered location into a ready-to-run [`CustomLsbConfig`] for the
    /// interactive Custom Bit-Mask LSB Extractor.
    pub fn to_custom_lsb_config(&self) -> CustomLsbConfig {
        let needed = self
            .payload_byte_offset
            .saturating_add(self.payload_byte_len)
            .clamp(4096, ZSTEG_MAX_CARVE_BYTES);
        CustomLsbConfig {
            channel_masks: self.channel_masks,
            channel_masks_high: self.channel_masks_high,
            channel_order: self.channel_order,
            channel_count: self.channel_count.clamp(1, 4),
            scan_order: self.scan_order,
            msb_first: self.msb_first,
            invert: false,
            max_bytes: needed,
        }
    }

    /// Percentage (`0.0..=100.0`) of image pixels carrying this steganography payload.
    pub fn coverage_percent(&self) -> f32 {
        if self.total_pixels == 0 {
            0.0
        } else {
            ((self.pixel_count as f32 * 100.0) / (self.total_pixels as f32)).clamp(0.0, 100.0)
        }
    }
}

/// One real-pixel channel sample showing exact decimal value, bitmask, and extracted bits
/// for interactive beginner binary walkthroughs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StegoBitSample {
    pub pixel: (u32, u32),
    /// `0=R, 1=G, 2=B, 3=A`
    pub channel_index: usize,
    pub channel_label_zh: String,
    pub channel_label_en: String,
    pub raw_value: u8,
    /// Bitmask of bits extracted from this channel byte for the current step.
    pub bit_mask: u8,
    /// Extracted bits in extraction order (e.g. `"0"` or `"101"`).
    pub extracted_bits: String,
}

/// One concrete, real-image teaching proof step explaining how hidden bytes or clues are
/// reconstructed from this exact PNG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StegoProofStep {
    pub title_zh: String,
    pub title_en: String,
    pub detail_zh: String,
    pub detail_en: String,
    pub bit_samples: Vec<StegoBitSample>,
    pub assembled_bits: Option<String>,
    pub result_byte_hex: Option<String>,
    pub result_char: Option<String>,
}

/// Top-level forensic category of a unified Deep Search finding.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DeepSearchCategory {
    PixelBits,
    ChunkSideChannel,
    UnusedIdatStream,
    IendTrailing,
    PixelBufferFile,
    ApngStego,
}

impl DeepSearchCategory {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::PixelBits => "像素位隐写",
            Self::ChunkSideChannel => "块侧信道隐写",
            Self::UnusedIdatStream => "未使用 IDAT 隐藏流",
            Self::IendTrailing => "IEND 文件尾隐藏数据",
            Self::PixelBufferFile => "像素缓冲内嵌文件",
            Self::ApngStego => "APNG 动画隐写",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::PixelBits => "Pixel Bit Stego",
            Self::ChunkSideChannel => "Chunk Side-Channel",
            Self::UnusedIdatStream => "Unused IDAT Stream",
            Self::IendTrailing => "IEND Trailing Data",
            Self::PixelBufferFile => "Pixel Buffer Carved",
            Self::ApngStego => "APNG Animation Stego",
        }
    }
}

/// Exact visualization and action target carried by a [`DeepSearchFinding`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum DeepSearchTarget {
    PixelRegion(PixelStegoLocation),
    ChunkStructure {
        chunk_indices: Vec<usize>,
        highlight_label_zh: String,
        highlight_label_en: String,
        file_offset: Option<usize>,
        byte_len: usize,
        preview_png_bytes: Option<Vec<u8>>,
    },
    PixelBufferCarved {
        layout_zh: String,
        layout_en: String,
        bbox: (u32, u32, u32, u32),
        preview_png_bytes: Option<Vec<u8>>,
    },
    ApngFlashFrames {
        frame_indices: Vec<usize>,
        normal_delay_ms: u32,
        outlier_delay_ms: Vec<(usize, u32)>,
    },
    ApngDelayText {
        frame_count: usize,
    },
    ApngOffsetPlot {
        frame_count: usize,
        min_x: u32,
        min_y: u32,
        max_x: u32,
        max_y: u32,
    },
}

/// Unified forensic finding returned by [`run_deep_search`], combining plain-language
/// location/explanation, beginner binary walkthrough proof steps, canvas spotlight target,
/// and ready-to-export/open artifacts.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeepSearchFinding {
    pub id: u64,
    pub category: DeepSearchCategory,
    /// Confidence score on `0.0..=100.0`.
    pub confidence: f32,
    pub headline_zh: String,
    pub headline_en: String,
    pub where_zh: String,
    pub where_en: String,
    pub method_zh: String,
    pub method_en: String,
    pub tech_spec: String,
    pub explain_zh: String,
    pub explain_en: String,
    pub preview_text: String,
    pub copy_text: Option<String>,
    pub proof_steps: Vec<StegoProofStep>,
    pub target: DeepSearchTarget,
    pub carved_bytes: Option<Vec<u8>>,
    pub carved_extension: Option<String>,
    pub zip_entries: Vec<(String, Vec<u8>)>,
    pub openable_png_bytes: Option<Vec<u8>>,
}

/// Complete report returned by [`run_deep_search`].
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DeepSearchReport {
    pub findings: Vec<DeepSearchFinding>,
    pub scanned_axes_zh: String,
    pub scanned_axes_en: String,
    pub unused_idat_stride_noise: Vec<(usize, String)>,
}

/// Visual mode for rendering a pixel-level steganography spotlight directly on canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StegoOverlayVisualMode {
    RegionSpotlight,
    BitPlaneXray,
    SubtleAmplify,
}

impl StegoOverlayVisualMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::RegionSpotlight => "区域聚光定位",
            Self::BitPlaneXray => "目标位平面透视",
            Self::SubtleAmplify => "微差放大显影",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::RegionSpotlight => "Region Spotlight",
            Self::BitPlaneXray => "Bit-Plane X-Ray",
            Self::SubtleAmplify => "Subtle Diff Amplify",
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Geometry, Formatting & Proof-Step Helpers
// ---------------------------------------------------------------------------

#[inline]
fn scan_index_to_pixel(idx: usize, w: usize, h: usize, order: ZstegScanOrder) -> (u32, u32) {
    match order {
        ZstegScanOrder::Xy => ((idx % w) as u32, (idx / w) as u32),
        ZstegScanOrder::Yx => ((idx / h) as u32, (idx % h) as u32),
        ZstegScanOrder::XyBottomUp => ((idx % w) as u32, (h - 1 - (idx / w)) as u32),
        ZstegScanOrder::YxBottomUp => ((idx / h) as u32, (h - 1 - (idx % h)) as u32),
        ZstegScanOrder::XyRightToLeft => ((w - 1 - (idx % w)) as u32, (idx / w) as u32),
        ZstegScanOrder::YxRightToLeft => ((w - 1 - (idx / h)) as u32, (h - 1 - (idx % h)) as u32),
    }
}

#[inline]
fn pixel_to_scan_index(x: usize, y: usize, w: usize, h: usize, order: ZstegScanOrder) -> usize {
    match order {
        ZstegScanOrder::Xy => y * w + x,
        ZstegScanOrder::Yx => x * h + y,
        ZstegScanOrder::XyBottomUp => (h - 1 - y) * w + x,
        ZstegScanOrder::YxBottomUp => x * h + (h - 1 - y),
        ZstegScanOrder::XyRightToLeft => y * w + (w - 1 - x),
        ZstegScanOrder::YxRightToLeft => (w - 1 - x) * h + (h - 1 - y),
    }
}

fn is_col_major_order(order: ZstegScanOrder) -> bool {
    matches!(
        order,
        ZstegScanOrder::Yx | ZstegScanOrder::YxBottomUp | ZstegScanOrder::YxRightToLeft
    )
}

fn compute_pixel_stego_location(
    w: usize,
    h: usize,
    detail: &DetailedZstegFinding,
) -> PixelStegoLocation {
    let total_pixels = w.saturating_mul(h);
    let bpp: usize = detail
        .channel_bits
        .iter()
        .map(|(_, shifts)| shifts.len())
        .sum::<usize>()
        .max(1);
    let start_bit_index = detail.payload_byte_offset.saturating_mul(8);
    let bit_count = detail.payload_byte_len.saturating_mul(8);

    let max_px = total_pixels.saturating_sub(1);
    let first_scan_px = (start_bit_index / bpp).min(max_px);
    let last_scan_px = if bit_count == 0 {
        first_scan_px
    } else {
        (start_bit_index.saturating_add(bit_count - 1) / bpp).min(max_px)
    };
    let pixel_count = if total_pixels == 0 {
        0
    } else {
        last_scan_px.saturating_sub(first_scan_px) + 1
    };

    let order = detail.finding.scan_order;
    let start_pixel = scan_index_to_pixel(first_scan_px, w, h, order);
    let end_pixel = scan_index_to_pixel(last_scan_px, w, h, order);

    let bbox = if is_col_major_order(order) {
        let min_x = start_pixel.0.min(end_pixel.0);
        let max_x = start_pixel.0.max(end_pixel.0);
        if start_pixel.0 == end_pixel.0 {
            let min_y = start_pixel.1.min(end_pixel.1);
            let max_y = start_pixel.1.max(end_pixel.1);
            (min_x, min_y, max_x, max_y)
        } else {
            (min_x, 0, max_x, (h.saturating_sub(1)) as u32)
        }
    } else {
        let min_y = start_pixel.1.min(end_pixel.1);
        let max_y = start_pixel.1.max(end_pixel.1);
        if start_pixel.1 == end_pixel.1 {
            let min_x = start_pixel.0.min(end_pixel.0);
            let max_x = start_pixel.0.max(end_pixel.0);
            (min_x, min_y, max_x, max_y)
        } else {
            (0, min_y, (w.saturating_sub(1)) as u32, max_y)
        }
    };

    PixelStegoLocation {
        image_width: w as u32,
        image_height: h as u32,
        scan_order: order,
        bit_depth: detail.bit_depth,
        channel_masks: detail.channel_masks,
        channel_masks_high: detail.channel_masks_high,
        channel_order: detail.channel_order,
        channel_count: detail.channel_count.clamp(1, 4),
        msb_first: detail.finding.msb_first,
        start_pixel,
        end_pixel,
        bbox,
        start_bit_index,
        bit_count,
        pixel_count,
        total_pixels,
        payload_byte_len: detail.payload_byte_len,
        payload_byte_offset: detail.payload_byte_offset,
    }
}

fn format_size_human(bytes: usize) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn format_hex_short(bytes: &[u8], max_bytes: usize) -> String {
    let take = bytes.len().min(max_bytes);
    let mut s = String::with_capacity(take * 3 + 4);
    for (i, &b) in bytes[..take].iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&format!("{b:02X}"));
    }
    if bytes.len() > take {
        s.push_str(" ...");
    }
    s
}

fn compute_chunk_file_offsets(doc: &PngDocument) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(doc.chunks.len());
    let mut pos = 8usize;
    for chunk in &doc.chunks {
        offsets.push(pos);
        pos = pos.saturating_add(chunk.total_disk_len());
    }
    offsets
}

fn png_dims_from_bytes(png: &[u8]) -> Option<(u32, u32)> {
    let doc = PngDocument::from_bytes(png).ok()?;
    let ihdr = doc.parse_ihdr()?;
    Some((ihdr.width, ihdr.height))
}

fn channel_label_zh_en(ch: usize, is_palette_index: bool) -> (&'static str, &'static str) {
    if is_palette_index {
        return ("索引(Idx)", "Idx");
    }
    match ch {
        0 => ("红(R)", "R"),
        1 => ("绿(G)", "G"),
        2 => ("蓝(B)", "B"),
        3 => ("透(A)", "A"),
        _ => ("?", "?"),
    }
}

fn describe_byte_char(payload: &[u8], idx: usize) -> String {
    let Some(&b) = payload.get(idx) else {
        return "?".to_string();
    };
    if payload.starts_with(b"PK\x03\x04") && idx < 4 {
        return match idx {
            0 => "'P' (ZIP)".to_string(),
            1 => "'K' (ZIP)".to_string(),
            2 => "0x03 (ZIP)".to_string(),
            _ => "0x04 (ZIP)".to_string(),
        };
    }
    if payload.starts_with(&PNG_SIGNATURE) && idx < 4 {
        return match idx {
            0 => "0x89 (PNG)".to_string(),
            1 => "'P' (PNG)".to_string(),
            2 => "'N' (PNG)".to_string(),
            _ => "'G' (PNG)".to_string(),
        };
    }
    if payload.starts_with(&[0x1F, 0x8B, 0x08]) && idx < 3 {
        return match idx {
            0 => "0x1F (GZIP)".to_string(),
            1 => "0x8B (GZIP)".to_string(),
            _ => "0x08 (Deflate)".to_string(),
        };
    }
    if payload.starts_with(b"BZh") && idx < 4 {
        return format!("'{}' (BZip2)", b as char);
    }
    if is_printable_ascii(b) {
        return format!("'{}'", b as char);
    }
    // Check if this byte belongs to a valid UTF-8 multibyte character in `payload`
    if let Ok(s) = std::str::from_utf8(payload) {
        let mut cursor = 0usize;
        for ch in s.chars() {
            let len = ch.len_utf8();
            if idx >= cursor && idx < cursor + len {
                return format!("UTF-8 '{ch}' ({}/{len})", idx - cursor + 1);
            }
            cursor += len;
        }
    }
    format!("0x{b:02X}")
}

fn build_pixel_proof_steps(
    img: &RgbaImageBuffer,
    palette_indices: Option<&[u8]>,
    detail: &DetailedZstegFinding,
    loc: &PixelStegoLocation,
) -> Vec<StegoProofStep> {
    let Some((w, h)) = effective_dims(img) else {
        return Vec::new();
    };
    let flat_slots: Vec<(usize, u8)> = detail
        .channel_bits
        .iter()
        .flat_map(|(ch, shifts)| shifts.iter().map(move |&s| (*ch, s)))
        .collect();
    if flat_slots.is_empty() {
        return Vec::new();
    }
    let bpp = flat_slots.len();
    let total_pixels = w.saturating_mul(h);
    let step_count = detail.payload_byte_len.min(4);
    let mut steps = Vec::with_capacity(step_count);

    for byte_i in 0..step_count {
        let byte_start_bit = (detail.payload_byte_offset + byte_i).saturating_mul(8);
        let mut bit_samples: Vec<StegoBitSample> = Vec::new();
        let mut assembled: u8 = 0;

        for k in 0..8usize {
            let global_bit = byte_start_bit + k;
            let scan_px_idx = global_bit / bpp;
            if scan_px_idx >= total_pixels {
                break;
            }
            let (ch, shift) = flat_slots[global_bit % bpp];
            let (px_x, px_y) = scan_index_to_pixel(scan_px_idx, w, h, loc.scan_order);
            let linear_idx = (px_y as usize) * w + (px_x as usize);
            let raw_val = if detail.is_palette_index {
                palette_indices
                    .and_then(|arr| arr.get(linear_idx).copied())
                    .unwrap_or(0)
            } else {
                img.pixels
                    .get(linear_idx * 4 + ch)
                    .copied()
                    .unwrap_or(0)
            };
            let raw_bit = (raw_val >> shift) & 1;
            let eff_bit = raw_bit ^ u8::from(detail.invert);
            if loc.msb_first {
                assembled = (assembled << 1) | eff_bit;
            } else {
                assembled |= eff_bit << k;
            }

            let bit_char = if eff_bit != 0 { '1' } else { '0' };
            let bit_mask = 1u8 << shift;
            if let Some(last) = bit_samples
                .last_mut()
                .filter(|s| s.pixel == (px_x, px_y) && s.channel_index == ch)
            {
                last.bit_mask |= bit_mask;
                last.extracted_bits.push(bit_char);
            } else {
                let (lbl_zh, lbl_en) = channel_label_zh_en(ch, detail.is_palette_index);
                bit_samples.push(StegoBitSample {
                    pixel: (px_x, px_y),
                    channel_index: ch,
                    channel_label_zh: lbl_zh.to_string(),
                    channel_label_en: lbl_en.to_string(),
                    raw_value: raw_val,
                    bit_mask,
                    extracted_bits: bit_char.to_string(),
                });
            }
        }

        if bit_samples.is_empty() {
            break;
        }

        let bits_str = format!("{assembled:08b}");
        let hex_str = format!("0x{assembled:02X}");
        let char_disp = describe_byte_char(&detail.payload_sample, byte_i);
        let first_px = bit_samples.first().map(|s| s.pixel).unwrap_or((0, 0));
        let last_px = bit_samples.last().map(|s| s.pixel).unwrap_or(first_px);

        let pack_note_zh = match (loc.msb_first, detail.invert) {
            (true, false) => "按高位优先依次拼得",
            (false, false) => "按低位优先反序拼得",
            (true, true) => "按位取反后依次拼得",
            (false, true) => "按位取反并低位优先拼得",
        };
        let pack_note_en = match (loc.msb_first, detail.invert) {
            (true, false) => "MSB-first ->",
            (false, false) => "LSB-first reversed ->",
            (true, true) => "Inverted MSB-first ->",
            (false, true) => "Inverted LSB-first ->",
        };

        let px_span_zh = if first_px == last_px {
            format!("像素 ({},{})", first_px.0, first_px.1)
        } else {
            format!(
                "像素 ({},{})..({},{})",
                first_px.0, first_px.1, last_px.0, last_px.1
            )
        };
        let px_span_en = if first_px == last_px {
            format!("pixel ({},{})", first_px.0, first_px.1)
        } else {
            format!(
                "pixels ({},{})..({},{})",
                first_px.0, first_px.1, last_px.0, last_px.1
            )
        };

        steps.push(StegoProofStep {
            title_zh: format!("第 {} 字节 → {char_disp} ({hex_str})", byte_i + 1),
            title_en: format!("Byte #{} → {char_disp} ({hex_str})", byte_i + 1),
            detail_zh: format!(
                "从{px_span_zh}抽取 8 位，{pack_note_zh} {bits_str} = {hex_str} ({char_disp})"
            ),
            detail_en: format!(
                "Extract 8 bits from {px_span_en}, {pack_note_en} {bits_str} = {hex_str} ({char_disp})"
            ),
            bit_samples,
            assembled_bits: Some(bits_str),
            result_byte_hex: Some(hex_str),
            result_char: Some(char_disp),
        });
    }

    steps
}

fn format_pixel_where(loc: &PixelStegoLocation) -> (String, String) {
    let cov = loc.coverage_percent();
    let cov_str = if cov < 0.01 {
        format!("{cov:.3}%")
    } else if cov < 1.0 {
        format!("{cov:.2}%")
    } else {
        format!("{cov:.1}%")
    };

    let (min_x, min_y, max_x, max_y) = loc.bbox;
    let (sx, sy) = loc.start_pixel;
    let (ex, ey) = loc.end_pixel;
    let h = loc.image_height;

    let (region_zh, region_en) = if is_col_major_order(loc.scan_order) {
        if min_x == max_x {
            let col = min_x + 1;
            match loc.scan_order {
                ZstegScanOrder::YxBottomUp if min_x == 0 => (
                    "左下角向上第 1 列".to_string(),
                    "Bottom-left column 1 (upward)".to_string(),
                ),
                ZstegScanOrder::YxBottomUp => (
                    format!("自底向上第 {col} 列"),
                    format!("Column {col} (bottom-up)"),
                ),
                _ if min_x == 0 => ("左侧第 1 列".to_string(), "Leftmost column 1".to_string()),
                _ => (format!("第 {col} 列"), format!("Column {col}")),
            }
        } else if loc.scan_order == ZstegScanOrder::YxBottomUp {
            (
                format!("左下起第 {}~{} 列 (自底向上)", min_x + 1, max_x + 1),
                format!("Columns {}–{} from bottom-left (upward)", min_x + 1, max_x + 1),
            )
        } else {
            (
                format!("第 {}~{} 列", min_x + 1, max_x + 1),
                format!("Columns {}–{}", min_x + 1, max_x + 1),
            )
        }
    } else if min_y == max_y {
        let row = min_y + 1;
        if min_y == 0 && min_x == 0 {
            ("左上角第 1 行".to_string(), "Top-left row 1".to_string())
        } else if h > 0 && min_y == h - 1 {
            (format!("底部第 {row} 行"), format!("Bottom row {row}"))
        } else {
            (format!("第 {row} 行"), format!("Row {row}"))
        }
    } else if min_y == 0 {
        (
            format!("顶部第 1~{} 行", max_y + 1),
            format!("Top rows 1–{}", max_y + 1),
        )
    } else {
        (
            format!("第 {}~{} 行", min_y + 1, max_y + 1),
            format!("Rows {}–{}", min_y + 1, max_y + 1),
        )
    };

    let where_zh = format!(
        "{region_zh} ({sx},{sy}) → ({ex},{ey})，共 {} 像素 (占全图 {cov_str})",
        loc.pixel_count
    );
    let where_en = format!(
        "{region_en} ({sx},{sy}) → ({ex},{ey}), {} pixels ({cov_str} of image)",
        loc.pixel_count
    );
    (where_zh, where_en)
}

fn format_pixel_method(detail: &DetailedZstegFinding) -> (String, String, String) {
    let order = detail.finding.scan_order;
    let scan_zh = match order {
        ZstegScanOrder::Xy => "从左到右逐行读取",
        ZstegScanOrder::Yx => "从上到下逐列读取",
        ZstegScanOrder::XyBottomUp => "自底向上逐行读取",
        ZstegScanOrder::YxBottomUp => "自底向上逐列读取",
        ZstegScanOrder::XyRightToLeft => "从右到左逐行读取",
        ZstegScanOrder::YxRightToLeft => "自底向上反向逐列读取",
    };
    let scan_en = match order {
        ZstegScanOrder::Xy => "left-to-right row scan",
        ZstegScanOrder::Yx => "top-to-bottom column scan",
        ZstegScanOrder::XyBottomUp => "bottom-up row scan",
        ZstegScanOrder::YxBottomUp => "bottom-up column scan",
        ZstegScanOrder::XyRightToLeft => "right-to-left row scan",
        ZstegScanOrder::YxRightToLeft => "bottom-up right-to-left column scan",
    };

    let ch_zh = if detail.is_palette_index {
        "调色板索引".to_string()
    } else if detail.finding.channel_spec == "Gray" {
        "灰度(Gray)通道".to_string()
    } else if detail.finding.channel_spec == "GrayA" {
        "灰度(Gray)、透明(A)通道".to_string()
    } else {
        detail
            .channel_bits
            .iter()
            .map(|&(ch, _)| match ch {
                0 => "红(R)",
                1 => "绿(G)",
                2 => "蓝(B)",
                3 => "透明(A)",
                _ => "?",
            })
            .collect::<Vec<_>>()
            .join("、")
            + "通道"
    };
    let ch_en = if detail.is_palette_index {
        "Palette Index".to_string()
    } else if detail.finding.channel_spec == "Gray" {
        "Grayscale channel".to_string()
    } else if detail.finding.channel_spec == "GrayA" {
        "Gray/A channels".to_string()
    } else {
        detail
            .channel_bits
            .iter()
            .map(|&(ch, _)| match ch {
                0 => "R",
                1 => "G",
                2 => "B",
                3 => "A",
                _ => "?",
            })
            .collect::<Vec<_>>()
            .join("/")
            + " channels"
    };

    let first_bits = detail
        .channel_bits
        .first()
        .map(|(_, b)| b.as_slice())
        .unwrap_or(&[]);
    let all_same_bits = detail
        .channel_bits
        .iter()
        .all(|(_, b)| b.as_slice() == first_bits);

    let (bits_zh, bits_en) = if detail.bit_depth == 16 && all_same_bits {
        match first_bits {
            [0] => (
                " 16-bit 低字节最低位 (Bit 0)".to_string(),
                "16-bit low-byte LSB (Bit 0)".to_string(),
            ),
            [1] => (
                " 16-bit 低字节第 1 位 (Bit 1)".to_string(),
                "16-bit low-byte Bit 1".to_string(),
            ),
            [1, 0] => (
                " 16-bit 低字节最低 2 位 (Bit 1,0)".to_string(),
                "16-bit low-byte lowest 2 bits".to_string(),
            ),
            [3, 2, 1, 0] => (
                " 16-bit 低字节低 4 位 (Bit 3..0)".to_string(),
                "16-bit low-byte low 4 bits".to_string(),
            ),
            [7, 6, 5, 4, 3, 2, 1, 0] => (
                " 16-bit 完整低字节 (Bit 7..0)".to_string(),
                "16-bit full low byte (Bits 7..0)".to_string(),
            ),
            bits => {
                let zh_list = bits.iter().map(u8::to_string).collect::<Vec<_>>().join("、");
                let en_list = bits.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
                (
                    format!(" 16-bit 第 {zh_list} 位"),
                    format!("16-bit bits [{en_list}]"),
                )
            }
        }
    } else if all_same_bits {
        match first_bits {
            [0] => ("最低位 (Bit 0)".to_string(), "LSB (Bit 0)".to_string()),
            [1] => ("第 1 位 (Bit 1)".to_string(), "Bit 1".to_string()),
            [1, 0] => ("最低 2 位 (Bit 1,0)".to_string(), "lowest 2 bits".to_string()),
            [3, 2, 1, 0] => ("低 4 位 (Bit 3..0)".to_string(), "low 4 bits".to_string()),
            [7, 6, 5, 4, 3, 2, 1, 0] => ("完整 8 位索引值".to_string(), "full 8-bit value".to_string()),
            bits => {
                let zh_list = bits.iter().map(u8::to_string).collect::<Vec<_>>().join("、");
                let en_list = bits.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
                (format!("第 {zh_list} 位"), format!("bits [{en_list}]"))
            }
        }
    } else {
        (
            format!("自定义位掩码 {}", detail.finding.bit_spec),
            format!("custom mask {}", detail.finding.bit_spec),
        )
    };

    let inv_zh = if detail.invert { " (位取反)" } else { "" };
    let inv_en = if detail.invert { " (inverted)" } else { "" };
    let pack = if detail.finding.msb_first { "msb" } else { "lsb" };
    let depth_prefix = if detail.bit_depth != 8 {
        format!("{}-bit · ", detail.bit_depth)
    } else {
        String::new()
    };
    let tech_spec = format!(
        "{depth_prefix}{} · {} · {} {}{}",
        order.short_code(),
        detail.finding.channel_spec,
        detail.finding.bit_spec,
        pack,
        if detail.invert { " inv" } else { "" }
    );

    (
        format!("{ch_zh}{bits_zh}{inv_zh} · {scan_zh}"),
        format!("{ch_en} {bits_en}{inv_en} · {scan_en}"),
        tech_spec,
    )
}

fn build_utf8_indexed_steps(
    items: &[(String, String, u8)],
    max_steps: usize,
) -> Vec<StegoProofStep> {
    let raw: Vec<u8> = items.iter().map(|(_, _, b)| *b).collect();
    let mut steps = Vec::new();
    let mut pos = 0usize;

    while pos < items.len() && steps.len() < max_steps {
        let b = raw[pos];
        // Skip leading NUL padding before text begins
        if steps.is_empty() && (b == 0x00 || b == 0xFF) {
            pos += 1;
            continue;
        }
        if is_printable_ascii(b) {
            let (ref src_zh, ref src_en, _) = items[pos];
            let hex = format!("0x{b:02X}");
            let ch = format!("'{}'", b as char);
            steps.push(StegoProofStep {
                title_zh: format!("{src_zh} → {ch}"),
                title_en: format!("{src_en} → {ch}"),
                detail_zh: format!("{src_zh} = {b} ({hex}) → ASCII 字符 {ch}"),
                detail_en: format!("{src_en} = {b} ({hex}) → ASCII char {ch}"),
                bit_samples: Vec::new(),
                assembled_bits: Some(format!("{b:08b}")),
                result_byte_hex: Some(hex),
                result_char: Some(ch),
            });
            pos += 1;
            continue;
        }
        // Try multi-byte UTF-8 character (2..=4 bytes)
        let mut matched_utf8 = false;
        for clen in 2..=4usize {
            if pos + clen <= raw.len() {
                if let Ok(s) = std::str::from_utf8(&raw[pos..pos + clen]) {
                    let mut chars = s.chars();
                    if let (Some(ch), None) = (chars.next(), chars.next()) {
                        let hex_list = raw[pos..pos + clen]
                            .iter()
                            .map(|v| format!("0x{v:02X}"))
                            .collect::<Vec<_>>()
                            .join(" ");
                        let dec_list = raw[pos..pos + clen]
                            .iter()
                            .map(u8::to_string)
                            .collect::<Vec<_>>()
                            .join(", ");
                        let (ref s0_zh, ref s0_en, _) = items[pos];
                        let (ref s1_zh, ref s1_en, _) = items[pos + clen - 1];
                        steps.push(StegoProofStep {
                            title_zh: format!("{s0_zh}..{s1_zh} → UTF-8 '{ch}'"),
                            title_en: format!("{s0_en}..{s1_en} → UTF-8 '{ch}'"),
                            detail_zh: format!(
                                "连续 {clen} 字节 [{dec_list}] ({hex_list}) → UTF-8 解码为 '{ch}'"
                            ),
                            detail_en: format!(
                                "Consecutive {clen} bytes [{dec_list}] ({hex_list}) → UTF-8 '{ch}'"
                            ),
                            bit_samples: Vec::new(),
                            assembled_bits: None,
                            result_byte_hex: Some(hex_list),
                            result_char: Some(format!("UTF-8 '{ch}'")),
                        });
                        pos += clen;
                        matched_utf8 = true;
                        break;
                    }
                }
            }
        }
        if !matched_utf8 {
            let (ref src_zh, ref src_en, _) = items[pos];
            let hex = format!("0x{b:02X}");
            steps.push(StegoProofStep {
                title_zh: format!("{src_zh} → {hex}"),
                title_en: format!("{src_en} → {hex}"),
                detail_zh: format!("{src_zh} = {b} ({hex})"),
                detail_en: format!("{src_en} = {b} ({hex})"),
                bit_samples: Vec::new(),
                assembled_bits: Some(format!("{b:08b}")),
                result_byte_hex: Some(hex.clone()),
                result_char: Some(hex),
            });
            pos += 1;
        }
    }

    steps
}

fn clean_copy_text_for(text: &str) -> Option<String> {
    if let Some((_, flag)) = find_flag_substring(text.as_bytes()) {
        return Some(flag);
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn collect_chunk_side_channel_findings(
    doc: &PngDocument,
    chunk_offsets: &[usize],
    out: &mut Vec<DeepSearchFinding>,
) {
    let chunk_findings = scan_chunk_metadata_stego(doc);
    if chunk_findings.is_empty() {
        return;
    }

    let idats: Vec<(usize, &PngChunk)> = doc
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.chunk_type.0.eq_ignore_ascii_case(b"IDAT"))
        .collect();

    for f in chunk_findings {
        let conf_100 = (f.confidence * 100.0).clamp(0.0, 100.0);
        let copy_text = clean_copy_text_for(&f.decoded_text);

        match f.kind {
            ChunkStegoKind::IdatLengthsAscii => {
                let carrying: Vec<(usize, usize, &PngChunk)> = idats
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, c))| (1..=255).contains(&c.data.len()))
                    .map(|(ord, &(idx, c))| (ord, idx, c))
                    .collect();
                let chunk_indices: Vec<usize> = carrying.iter().map(|&(_, idx, _)| idx).collect();
                let first_1 = chunk_indices.first().map(|&i| i + 1).unwrap_or(1);
                let last_1 = chunk_indices.last().map(|&i| i + 1).unwrap_or(first_1);
                let file_offset = chunk_indices.first().and_then(|&i| chunk_offsets.get(i).copied());

                let items: Vec<(String, String, u8)> = carrying
                    .iter()
                    .take(16)
                    .map(|&(ord, _, c)| {
                        (
                            format!("IDAT #{} 长度", ord + 1),
                            format!("IDAT #{} len", ord + 1),
                            c.data.len() as u8,
                        )
                    })
                    .collect();
                let proof_steps = build_utf8_indexed_steps(&items, 4);

                out.push(DeepSearchFinding {
                    id: 0,
                    category: DeepSearchCategory::ChunkSideChannel,
                    confidence: conf_100,
                    headline_zh: format!("{} 个 IDAT 块长度序列藏匿文本", chunk_indices.len()),
                    headline_en: format!("{} IDAT Chunk Lengths Hide Text", chunk_indices.len()),
                    where_zh: format!(
                        "第 {first_1}..={last_1} 号数据块中共 {} 个 IDAT 的长度头字段",
                        chunk_indices.len()
                    ),
                    where_en: format!(
                        "Length headers of {} IDAT chunks (blocks #{first_1}..={last_1})",
                        chunk_indices.len()
                    ),
                    method_zh: "每个 IDAT 块的字节长度 (1~255) 直接编码为 1 个 UTF-8 / ASCII 字节"
                        .to_string(),
                    method_en: "Each IDAT chunk byte length (1..=255) encodes 1 UTF-8 / ASCII byte"
                        .to_string(),
                    tech_spec: format!("IDAT Length Sequence · {} 块", chunk_indices.len()),
                    explain_zh: "PNG 解码器会把所有 IDAT 块拼接成一条连续压缩流，如何切分块大小完全不影响画面，因此可以把字符编码藏在每个 IDAT 的长度值里。".to_string(),
                    explain_en: "PNG decoders concatenate all IDAT chunks regardless of chunk boundaries, letting each IDAT chunk's length value secretly encode text bytes without changing the picture.".to_string(),
                    preview_text: f.decoded_text.clone(),
                    copy_text,
                    proof_steps,
                    target: DeepSearchTarget::ChunkStructure {
                        chunk_indices: chunk_indices.clone(),
                        highlight_label_zh: format!("IDAT 长度隐写 ({} 块)", chunk_indices.len()),
                        highlight_label_en: format!("IDAT Length Stego ({} chunks)", chunk_indices.len()),
                        file_offset,
                        byte_len: chunk_indices.len(),
                        preview_png_bytes: None,
                    },
                    carved_bytes: Some(f.decoded_text.into_bytes()),
                    carved_extension: Some("txt".to_string()),
                    zip_entries: Vec::new(),
                    openable_png_bytes: None,
                });
            }

            ChunkStegoKind::IdatCrcBytesAscii => {
                let bad_only = f.title_en.starts_with("Bad");
                let is_le = f.title_en.contains("Little-Endian");
                let carrying: Vec<(usize, usize, &PngChunk)> = idats
                    .iter()
                    .enumerate()
                    .filter(|(_, (_, c))| {
                        if bad_only {
                            !(c.crc_valid && c.crc == compute_crc(&c.chunk_type.0, &c.data))
                        } else {
                            true
                        }
                    })
                    .map(|(ord, &(idx, c))| (ord, idx, c))
                    .collect();
                let chunk_indices: Vec<usize> = carrying.iter().map(|&(_, idx, _)| idx).collect();
                let first_1 = chunk_indices.first().map(|&i| i + 1).unwrap_or(1);
                let last_1 = chunk_indices.last().map(|&i| i + 1).unwrap_or(first_1);
                let file_offset = chunk_indices.first().and_then(|&i| chunk_offsets.get(i).copied());
                let endian_code = if is_le { "LE" } else { "BE" };
                let endian_zh = if is_le { "小端" } else { "大端" };

                let mut accum_bytes: Vec<u8> = Vec::new();
                let mut proof_steps = Vec::new();
                for &(ord, _, c) in carrying.iter().take(4) {
                    let b4 = if is_le {
                        c.crc.to_le_bytes()
                    } else {
                        c.crc.to_be_bytes()
                    };
                    accum_bytes.extend_from_slice(&b4);
                    let hex_crc = format!("0x{:08X}", c.crc);
                    let chunk_preview = match std::str::from_utf8(&b4) {
                        Ok(s) if s.chars().all(|ch| !ch.is_control()) => format!("'{s}'"),
                        _ => {
                            // Show cumulative decoded UTF-8 prefix when multibyte chars straddle CRC boundaries
                            let lossy = String::from_utf8_lossy(&accum_bytes);
                            let clean: String = lossy
                                .chars()
                                .filter(|&ch| ch != '\u{FFFD}' && (!ch.is_control() || ch == ' '))
                                .take(12)
                                .collect();
                            if clean.is_empty() {
                                format_hex_short(&b4, 4)
                            } else {
                                format!("\"{clean}\"")
                            }
                        }
                    };
                    proof_steps.push(StegoProofStep {
                        title_zh: format!("IDAT #{} · CRC={hex_crc}", ord + 1),
                        title_en: format!("IDAT #{} · CRC={hex_crc}", ord + 1),
                        detail_zh: format!(
                            "IDAT #{} 校验码 {hex_crc} ({endian_zh}字节 [{}]) → {chunk_preview}",
                            ord + 1,
                            format_hex_short(&b4, 4)
                        ),
                        detail_en: format!(
                            "IDAT #{} checksum {hex_crc} ({endian_code} bytes [{}]) → {chunk_preview}",
                            ord + 1,
                            format_hex_short(&b4, 4)
                        ),
                        bit_samples: Vec::new(),
                        assembled_bits: None,
                        result_byte_hex: Some(hex_crc),
                        result_char: Some(chunk_preview),
                    });
                }

                out.push(DeepSearchFinding {
                    id: 0,
                    category: DeepSearchCategory::ChunkSideChannel,
                    confidence: conf_100,
                    headline_zh: format!("{} 个 IDAT 块校验码藏匿文本", chunk_indices.len()),
                    headline_en: format!("{} IDAT CRC-32 Checksums Hide Text", chunk_indices.len()),
                    where_zh: format!(
                        "第 {first_1}..={last_1} 号数据块中共 {} 个 IDAT 的 4 字节 CRC-32 字段",
                        chunk_indices.len()
                    ),
                    where_en: format!(
                        "4-byte CRC-32 fields of {} IDAT chunks (blocks #{first_1}..={last_1})",
                        chunk_indices.len()
                    ),
                    method_zh: format!("每块 4 字节 CRC-32 按{endian_zh}序直接拼出 UTF-8 / ASCII 文本"),
                    method_en: format!("4-byte CRC-32 per chunk concatenated in {endian_code} order"),
                    tech_spec: format!("IDAT CRC-32 {endian_code} · {} 块", chunk_indices.len()),
                    explain_zh: "每个 PNG 数据块末尾都有 4 字节 CRC-32 校验码。许多看图器会忽略 IDAT 校验失败，因此可将隐藏文字直接写入这些 CRC 字段（切勿修复覆盖 CRC）。".to_string(),
                    explain_en: "Each PNG chunk ends with a 4-byte CRC-32 checksum. Forgiving viewers still render IDAT chunks with mismatched CRCs, allowing text bytes to hide inside the CRC fields.".to_string(),
                    preview_text: f.decoded_text.clone(),
                    copy_text,
                    proof_steps,
                    target: DeepSearchTarget::ChunkStructure {
                        chunk_indices: chunk_indices.clone(),
                        highlight_label_zh: format!("IDAT CRC 隐写 ({} 块)", chunk_indices.len()),
                        highlight_label_en: format!("IDAT CRC Stego ({} chunks)", chunk_indices.len()),
                        file_offset,
                        byte_len: chunk_indices.len() * 4,
                        preview_png_bytes: None,
                    },
                    carved_bytes: Some(f.decoded_text.into_bytes()),
                    carved_extension: Some("txt".to_string()),
                    zip_entries: Vec::new(),
                    openable_png_bytes: None,
                });
            }

            ChunkStegoKind::IdatCrcValidityBits => {
                let ok_is_one = f.title_en.contains("OK=1");
                let msb_first = f.title_en.contains("MSB");
                let bit_offset = f
                    .title_en
                    .split("shift ")
                    .nth(1)
                    .and_then(|rest| rest.split(|c: char| !c.is_ascii_digit()).next())
                    .and_then(|num| num.parse::<usize>().ok())
                    .unwrap_or(0);

                let validity: Vec<bool> = idats
                    .iter()
                    .map(|(_, c)| c.crc_valid && c.crc == compute_crc(&c.chunk_type.0, &c.data))
                    .collect();
                let chunk_indices: Vec<usize> = idats.iter().map(|&(idx, _)| idx).collect();
                let first_1 = chunk_indices.first().map(|&i| i + 1).unwrap_or(1);
                let last_1 = chunk_indices.last().map(|&i| i + 1).unwrap_or(first_1);
                let file_offset = chunk_indices.first().and_then(|&i| chunk_offsets.get(i).copied());

                // Build up to 4 real-chunk 8-bit proof steps starting from the first meaningful byte
                let mut proof_steps = Vec::new();
                if bit_offset < validity.len() {
                    let slice = &validity[bit_offset..];
                    let mut byte_idx = 0usize;
                    for chunk8 in slice.chunks_exact(8) {
                        let mut byte = 0u8;
                        let mut raw_bits = String::with_capacity(8);
                        for (b_i, &is_ok) in chunk8.iter().enumerate() {
                            let bit = u8::from(if ok_is_one { is_ok } else { !is_ok });
                            raw_bits.push(if bit != 0 { '1' } else { '0' });
                            if msb_first {
                                byte = (byte << 1) | bit;
                            } else {
                                byte |= bit << b_i;
                            }
                        }
                        if proof_steps.is_empty() && (byte == 0x00 || byte == 0xFF) {
                            byte_idx += 1;
                            continue;
                        }
                        let start_ord = bit_offset + byte_idx * 8 + 1;
                        let end_ord = start_ord + 7;
                        let bits_str = format!("{byte:08b}");
                        let hex_str = format!("0x{byte:02X}");
                        let ch_disp = if is_printable_ascii(byte) {
                            format!("'{}'", byte as char)
                        } else {
                            hex_str.clone()
                        };
                        let status_str: String = chunk8
                            .iter()
                            .map(|&ok| if ok { "✓" } else { "✗" })
                            .collect();
                        proof_steps.push(StegoProofStep {
                            title_zh: format!("IDAT #{start_ord}..#{end_ord} → {ch_disp}"),
                            title_en: format!("IDAT #{start_ord}..#{end_ord} → {ch_disp}"),
                            detail_zh: format!(
                                "校验序列 [{status_str}] → {bits_str} = {hex_str} ({ch_disp})"
                            ),
                            detail_en: format!(
                                "CRC pass/fail [{status_str}] → {bits_str} = {hex_str} ({ch_disp})"
                            ),
                            bit_samples: Vec::new(),
                            assembled_bits: Some(bits_str),
                            result_byte_hex: Some(hex_str),
                            result_char: Some(ch_disp),
                        });
                        byte_idx += 1;
                        if proof_steps.len() >= 4 {
                            break;
                        }
                    }
                }

                let pol = if ok_is_one { "OK=1/BAD=0" } else { "OK=0/BAD=1" };
                let ord = if msb_first { "MSB" } else { "LSB" };

                out.push(DeepSearchFinding {
                    id: 0,
                    category: DeepSearchCategory::ChunkSideChannel,
                    confidence: conf_100,
                    headline_zh: format!("{} 个 IDAT 块 CRC 有效位拼出隐藏文本", chunk_indices.len()),
                    headline_en: format!("{} IDAT CRC Validity Bits Hide Text", chunk_indices.len()),
                    where_zh: format!(
                        "全部 {} 个 IDAT 块 (第 {first_1}..={last_1} 号块) 的 CRC 校验成败序列",
                        chunk_indices.len()
                    ),
                    where_en: format!(
                        "CRC validity sequence across {} IDAT chunks (blocks #{first_1}..={last_1})",
                        chunk_indices.len()
                    ),
                    method_zh: format!("每个 IDAT 校验成败作为 1 位 ({pol} · {ord} · 位偏移 {bit_offset})"),
                    method_en: format!("Each IDAT CRC pass/fail as 1 bit ({pol} · {ord} · shift {bit_offset})"),
                    tech_spec: format!("IDAT CRC Bits ({pol}, {ord}, shift {bit_offset}) · {} 块", chunk_indices.len()),
                    explain_zh: "每个 IDAT 块的 CRC 校验只有「正确 / 错误」两种结果，天然可以表示 0 或 1；每连续 8 个 IDAT 块拼成 1 字节，就能无痕隐藏一整段文字。".to_string(),
                    explain_en: "Every IDAT chunk's CRC check is either valid or invalid, encoding 1 bit per chunk. Grouping 8 consecutive IDAT chunks reconstructs hidden text bytes without modifying pixels.".to_string(),
                    preview_text: f.decoded_text.clone(),
                    copy_text,
                    proof_steps,
                    target: DeepSearchTarget::ChunkStructure {
                        chunk_indices: chunk_indices.clone(),
                        highlight_label_zh: format!("IDAT CRC 有效位 ({} 块)", chunk_indices.len()),
                        highlight_label_en: format!("IDAT CRC Validity Bits ({} chunks)", chunk_indices.len()),
                        file_offset,
                        byte_len: chunk_indices.len() / 8,
                        preview_png_bytes: None,
                    },
                    carved_bytes: Some(f.decoded_text.into_bytes()),
                    carved_extension: Some("txt".to_string()),
                    zip_entries: Vec::new(),
                    openable_png_bytes: None,
                });
            }
        }
    }
}

fn collect_unused_idat_findings(
    doc: &PngDocument,
    chunk_offsets: &[usize],
    out: &mut Vec<DeepSearchFinding>,
    stride_noise: &mut Vec<(usize, String)>,
) {
    let report = scan_idat_unused_and_iend(doc);
    if report.unused_bytes_len == 0 && report.iend_payload_len == 0 {
        return;
    }

    // Map IDAT stream positions -> (doc.chunks index, file offset)
    let mut idat_spans: Vec<(usize, usize, usize, usize)> = Vec::new(); // (idat_ord, chunk_idx, stream_start, stream_end)
    let mut total_idat_len = 0usize;
    let mut idat_ord = 0usize;
    for (idx, chunk) in doc.chunks.iter().enumerate() {
        if chunk.chunk_type.0.eq_ignore_ascii_case(b"IDAT") {
            let start = total_idat_len;
            total_idat_len += chunk.data.len();
            idat_spans.push((idat_ord, idx, start, total_idat_len));
            idat_ord += 1;
        }
    }

    let consumed_total = total_idat_len.saturating_sub(report.unused_bytes_len);
    let unused_chunk_indices: Vec<usize> = idat_spans
        .iter()
        .filter(|&&(_, _, _, end)| end > consumed_total)
        .map(|&(_, idx, _, _)| idx)
        .collect();
    let iend_chunk_idx = doc
        .chunks
        .iter()
        .rposition(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IEND"));

    let resolve_unused_file_offset = |unused_rel_off: usize| -> Option<usize> {
        let stream_pos = consumed_total.saturating_add(unused_rel_off);
        idat_spans
            .iter()
            .find(|&&(_, _, s, e)| stream_pos >= s && stream_pos < e)
            .and_then(|&(_, chunk_idx, s, _)| {
                chunk_offsets
                    .get(chunk_idx)
                    .map(|&c_off| c_off + 8 + (stream_pos - s))
            })
    };

    let mut covered_flags: HashSet<String> = HashSet::new();

    // 1. Non-empty IEND offset pointer (e.g. misc13: IEND payload 0x0DE1 = 3553)
    if let Some(file_off) = report.iend_offset_hint {
        let preview = report
            .iend_offset_preview
            .clone()
            .unwrap_or_else(|| format!("@0x{file_off:04X} ({file_off})"));
        let flag_from_preview = find_flag_substring(preview.as_bytes()).map(|(_, fl)| fl);
        let flag_from_stride = report
            .stride_hits
            .iter()
            .find_map(|(s, hit)| find_flag_substring(hit.as_bytes()).map(|(_, fl)| (*s, fl)));
        let found_flag = flag_from_preview
            .clone()
            .or_else(|| flag_from_stride.as_ref().map(|(_, fl)| fl.clone()));
        if let Some(ref fl) = found_flag {
            covered_flags.insert(fl.clone());
        }

        let mut chunk_indices = Vec::new();
        if let Some(i_idx) = iend_chunk_idx {
            chunk_indices.push(i_idx);
        }
        for &u_idx in &unused_chunk_indices {
            if !chunk_indices.contains(&u_idx) {
                chunk_indices.push(u_idx);
            }
        }

        let mut proof_steps = Vec::new();
        if let Some(iend) = iend_chunk_idx.and_then(|i| doc.chunks.get(i)) {
            let iend_hex = format_hex_short(&iend.data, 8);
            proof_steps.push(StegoProofStep {
                title_zh: format!("步骤 1 · 非空 IEND 块偏移值 0x{file_off:04X}"),
                title_en: format!("Step 1 · Non-empty IEND offset 0x{file_off:04X}"),
                detail_zh: format!(
                    "标准 IEND 长度应为 0，但此处包含 {} 字节 [{iend_hex}] → 大端整数 = {file_off} (0x{file_off:04X})",
                    iend.data.len()
                ),
                detail_en: format!(
                    "Standard IEND is 0 bytes, but here contains {} bytes [{iend_hex}] → big-endian offset {file_off} (0x{file_off:04X})",
                    iend.data.len()
                ),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: Some(format!("0x{file_off:04X}")),
                result_char: Some(format!("@{file_off}")),
            });
        }

        let raw_file = doc.to_bytes();
        if let Some(slice) = raw_file.get(file_off..raw_file.len().min(file_off + 16)) {
            let hex_at = format_hex_short(slice, 12);
            proof_steps.push(StegoProofStep {
                title_zh: format!("步骤 2 · 跳转文件偏移 0x{file_off:04X}"),
                title_en: format!("Step 2 · Seek to file offset 0x{file_off:04X}"),
                detail_zh: format!("偏移 {file_off} 处的原始字节：[{hex_at}]"),
                detail_en: format!("Raw bytes at offset {file_off}: [{hex_at}]"),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: Some(format_hex_short(slice, 4)),
                result_char: None,
            });
        }

        let stride_used = flag_from_stride.as_ref().map(|(s, _)| *s).unwrap_or(1);
        let decoded_disp = found_flag.clone().unwrap_or_else(|| preview.clone());
        proof_steps.push(StegoProofStep {
            title_zh: if stride_used > 1 {
                format!("步骤 3 · 步长 {stride_used} 隔字节提取文本")
            } else {
                "步骤 3 · 提取目标偏移处文本".to_string()
            },
            title_en: if stride_used > 1 {
                format!("Step 3 · Stride-{stride_used} byte extraction")
            } else {
                "Step 3 · Extract text at target offset".to_string()
            },
            detail_zh: format!("从偏移 {file_off} 提取得到：{decoded_disp}"),
            detail_en: format!("Extracted from offset {file_off}: {decoded_disp}"),
            bit_samples: Vec::new(),
            assembled_bits: None,
            result_byte_hex: None,
            result_char: Some(decoded_disp.chars().take(24).collect()),
        });

        let has_flag = found_flag.is_some();
        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::UnusedIdatStream,
            confidence: if has_flag { 98.5 } else { 88.0 },
            headline_zh: if has_flag {
                "非空 IEND 偏移指针藏匿 Flag".to_string()
            } else {
                "非空 IEND 块包含文件偏移线索".to_string()
            },
            headline_en: if has_flag {
                "Non-Empty IEND Offset Points to Hidden Flag".to_string()
            } else {
                "Non-Empty IEND Carries File Offset Hint".to_string()
            },
            where_zh: format!(
                "IEND 块负载 ({}B) 指向文件偏移 0x{file_off:04X} ({file_off})",
                report.iend_payload_len
            ),
            where_en: format!(
                "IEND payload ({}B) points to file offset 0x{file_off:04X} ({file_off})",
                report.iend_payload_len
            ),
            method_zh: if stride_used > 1 {
                format!("IEND 大端偏移指针 + 步长 {stride_used} 隔字节读取")
            } else {
                "IEND 大端文件偏移指针".to_string()
            },
            method_en: if stride_used > 1 {
                format!("IEND big-endian offset pointer + stride-{stride_used} read")
            } else {
                "IEND big-endian file offset pointer".to_string()
            },
            tech_spec: format!("IEND -> @0x{file_off:04X} · stride={stride_used}"),
            explain_zh: "PNG 规范要求 IEND 块长度为 0。此处把隐藏数据所在的文件偏移量写进 IEND，并把文字隔字节藏在主图 Zlib 流结束后的未使用 IDAT 字节中。".to_string(),
            explain_en: "PNG requires IEND to be 0 bytes. Here IEND stores a file offset pointing straight into unused post-zlib IDAT bytes carrying the hidden text.".to_string(),
            preview_text: found_flag.clone().unwrap_or(preview),
            copy_text: found_flag.or_else(|| report.iend_offset_preview.clone()),
            proof_steps,
            target: DeepSearchTarget::ChunkStructure {
                chunk_indices,
                highlight_label_zh: format!("IEND 指针 → 0x{file_off:04X}"),
                highlight_label_en: format!("IEND Pointer → 0x{file_off:04X}"),
                file_offset: Some(file_off),
                byte_len: report.unused_bytes_len.max(report.iend_payload_len),
                preview_png_bytes: None,
            },
            carved_bytes: None,
            carved_extension: Some("txt".to_string()),
            zip_entries: Vec::new(),
            openable_png_bytes: None,
        });
    }

    // 2. Structured artifacts carved from unused IDAT / non-empty IEND
    let has_structured_artifact = report
        .artifacts
        .iter()
        .any(|a| !matches!(a.kind, CarvedKind::RawBinary | CarvedKind::AsciiText));

    for art in &report.artifacts {
        // Avoid duplicating a RawBinary stride hit already covered by the IEND offset finding
        if matches!(art.kind, CarvedKind::RawBinary | CarvedKind::AsciiText)
            && find_flag_substring(art.preview.as_bytes())
                .is_some_and(|(_, fl)| covered_flags.contains(&fl))
        {
            continue;
        }

        let is_from_iend = art.source_en.contains("IEND");
        let chunk_indices = if is_from_iend {
            iend_chunk_idx.into_iter().collect()
        } else {
            unused_chunk_indices.clone()
        };
        let file_offset = if is_from_iend {
            iend_chunk_idx.and_then(|i| chunk_offsets.get(i).copied())
        } else {
            resolve_unused_file_offset(art.offset)
        };

        let png_dims = art.openable_png.as_deref().and_then(png_dims_from_bytes);
        let art_flag = find_flag_substring(art.preview.as_bytes())
            .or_else(|| find_flag_substring(&art.data))
            .map(|(_, fl)| fl);
        if let Some(ref fl) = art_flag {
            covered_flags.insert(fl.clone());
        }

        let zip_entries = if art.kind == CarvedKind::ZipArchive {
            parse_zip_archive(&art.data).0
        } else {
            Vec::new()
        };

        let (headline_zh, headline_en, confidence) = match (art.kind, png_dims, art_flag.is_some()) {
            (CarvedKind::ZlibStream, Some((pw, ph)), _) => (
                format!("IDAT 尾部隐藏 {pw}×{ph} 图片"),
                format!("Unused IDAT Hides {pw}×{ph} PNG Image"),
                98.0,
            ),
            (CarvedKind::Bzip2Archive, Some((pw, ph)), _) => (
                format!("IDAT 尾部 BZip2 藏匿 {pw}×{ph} 图片"),
                format!("Unused IDAT BZip2 Hides {pw}×{ph} Image"),
                98.0,
            ),
            (CarvedKind::GzipArchive, Some((pw, ph)), _) => (
                format!("IDAT 尾部 GZIP 藏匿 {pw}×{ph} 图片"),
                format!("Unused IDAT GZIP Hides {pw}×{ph} Image"),
                98.0,
            ),
            (CarvedKind::LzmaArchive, Some((pw, ph)), _) => (
                format!("IDAT 尾部 LZMA 藏匿 {pw}×{ph} 图片"),
                format!("Unused IDAT LZMA Hides {pw}×{ph} Image"),
                98.0,
            ),
            (CarvedKind::PngImage, Some((pw, ph)), _) => (
                format!("IDAT 尾部内嵌 {pw}×{ph} PNG 图片"),
                format!("Embedded {pw}×{ph} PNG in Unused IDAT"),
                98.0,
            ),
            (_, _, true) => (
                format!("IDAT 尾部{}藏匿 Flag 文本", art.kind.label_zh()),
                format!("Unused IDAT {} Hides Flag", art.kind.label_en()),
                98.0,
            ),
            (CarvedKind::RawBinary, _, _) => (
                format!("IDAT 尾部发现 {} 未使用字节", format_size_human(art.byte_len)),
                format!("{} Unused Post-Zlib IDAT Bytes", format_size_human(art.byte_len)),
                72.0,
            ),
            _ => (
                format!("IDAT 尾部发现{}", art.kind.label_zh()),
                format!("Unused IDAT {}", art.kind.label_en()),
                90.0,
            ),
        };

        let first_ord_1 = report.first_unused_idat_index.map(|i| i + 1).unwrap_or(1);
        let (where_zh, where_en) = if is_from_iend {
            (
                format!("非空 IEND 块内部 ({})", format_size_human(art.byte_len)),
                format!("Inside non-empty IEND chunk ({})", format_size_human(art.byte_len)),
            )
        } else {
            (
                format!(
                    "第 {first_ord_1} 个 IDAT 块末尾之后 (偏移 +{}，共 {})",
                    art.offset,
                    format_size_human(art.byte_len)
                ),
                format!(
                    "After IDAT #{first_ord_1} zlib end (offset +{}, {})",
                    art.offset,
                    format_size_human(art.byte_len)
                ),
            )
        };

        let magic_hex = format_hex_short(&art.data, 8);
        let off_hex = file_offset
            .map(|o| format!("0x{o:X}"))
            .unwrap_or_else(|| format!("+{}", art.offset));
        let proof_steps = vec![
            StegoProofStep {
                title_zh: "步骤 1 · 定位主图 Zlib 流终点".to_string(),
                title_en: "Step 1 · Locate primary zlib StreamEnd".to_string(),
                detail_zh: format!(
                    "主图 IDAT 流在 {consumed_total} 字节处已完整结束，但后面仍有 {} ({} 字节) 未被解码器读取的数据",
                    format_size_human(report.unused_bytes_len),
                    report.unused_bytes_len
                ),
                detail_en: format!(
                    "Primary IDAT zlib stream finished at {consumed_total} bytes, leaving {} ({} bytes) ignored by viewers",
                    format_size_human(report.unused_bytes_len),
                    report.unused_bytes_len
                ),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: None,
                result_char: Some(format!("+{}B", report.unused_bytes_len)),
            },
            StegoProofStep {
                title_zh: format!("步骤 2 · 识别隐藏数据魔数头 ({})", art.kind.label_zh()),
                title_en: format!("Step 2 · Identify header signature ({})", art.kind.label_en()),
                detail_zh: format!("在文件偏移 {off_hex} 检测到头部字节 [{magic_hex}]"),
                detail_en: format!("Detected header bytes [{magic_hex}] at file offset {off_hex}"),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: Some(format_hex_short(&art.data, 4)),
                result_char: Some(art.kind.extension().to_ascii_uppercase()),
            },
            StegoProofStep {
                title_zh: "步骤 3 · 自动解压与重建结果".to_string(),
                title_en: "Step 3 · Auto-decompress & reconstruct".to_string(),
                detail_zh: art.preview.clone(),
                detail_en: art.preview.clone(),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: None,
                result_char: png_dims
                    .map(|(pw, ph)| format!("{pw}×{ph} PNG"))
                    .or_else(|| art_flag.clone()),
            },
        ];

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::UnusedIdatStream,
            confidence,
            headline_zh,
            headline_en,
            where_zh,
            where_en,
            method_zh: {
                let kind_zh = art.kind.label_zh();
                let sep = if kind_zh
                    .as_bytes()
                    .first()
                    .is_some_and(u8::is_ascii_alphanumeric)
                {
                    " "
                } else {
                    ""
                };
                format!("主图 Zlib 流结束标记 (StreamEnd) 后的附加{sep}{kind_zh}")
            },
            method_en: format!(
                "{} appended after primary IDAT zlib StreamEnd",
                art.kind.label_en()
            ),
            tech_spec: format!(
                "Unused IDAT +{} · {} · {}",
                art.offset,
                art.kind.extension().to_ascii_uppercase(),
                format_size_human(art.byte_len)
            ),
            explain_zh: "PNG 解码器解压完主图 Zlib 流后会自动忽略 IDAT 中剩余的字节，因此往尾部塞入第二段 Zlib 图像或压缩包（BZip2/LZMA/GZIP）不会影响原图显示。".to_string(),
            explain_en: "PNG decoders stop inflating IDAT once the primary zlib stream ends, so extra IDAT bytes can silently carry a second image or compressed archive (BZip2/LZMA/GZIP).".to_string(),
            preview_text: art.preview.clone(),
            copy_text: art_flag.or_else(|| {
                matches!(art.kind, CarvedKind::AsciiText | CarvedKind::LzmaArchive)
                    .then(|| art.preview.clone())
            }),
            proof_steps,
            target: DeepSearchTarget::ChunkStructure {
                chunk_indices,
                highlight_label_zh: format!("未使用 IDAT ({})", art.kind.label_zh()),
                highlight_label_en: format!("Unused IDAT ({})", art.kind.label_en()),
                file_offset,
                byte_len: art.byte_len,
                preview_png_bytes: art.openable_png.clone(),
            },
            carved_bytes: Some(art.data.clone()),
            carved_extension: Some(art.kind.extension().to_string()),
            zip_entries,
            openable_png_bytes: art.openable_png.clone(),
        });
    }

    // 3. Stride hits: promote any uncovered flag hit; collapse noisy non-flag stride hits
    for (stride, text) in report.stride_hits {
        if let Some((_, fl)) = find_flag_substring(text.as_bytes()) {
            if covered_flags.insert(fl.clone()) {
                let file_off = resolve_unused_file_offset(0);
                out.push(DeepSearchFinding {
                    id: 0,
                    category: DeepSearchCategory::UnusedIdatStream,
                    confidence: 95.0,
                    headline_zh: format!("IDAT 未使用流步长 {stride} 藏匿 Flag"),
                    headline_en: format!("Unused IDAT Stride-{stride} Hides Flag"),
                    where_zh: format!(
                        "未使用 IDAT 字节流 ({}) 中每隔 {stride} 字节采样",
                        format_size_human(report.unused_bytes_len)
                    ),
                    where_en: format!(
                        "Every {stride} bytes inside unused IDAT stream ({})",
                        format_size_human(report.unused_bytes_len)
                    ),
                    method_zh: format!("按步长 stride={stride} 隔字节抽取可读 ASCII"),
                    method_en: format!("Stride-{stride} byte sampling for ASCII"),
                    tech_spec: format!("Unused IDAT · stride={stride}"),
                    explain_zh: "攻击者在未使用 IDAT 字节中将字符按固定间隔穿插写入，普通 strings 扫描无法直接看到，按对应步长隔字节读取即可还原。".to_string(),
                    explain_en: "Characters are interleaved at a fixed byte stride inside unused IDAT bytes so plain string scans miss them, while strided sampling recovers the flag.".to_string(),
                    preview_text: fl.clone(),
                    copy_text: Some(fl.clone()),
                    proof_steps: vec![StegoProofStep {
                        title_zh: format!("步长 {stride} 采样还原 Flag"),
                        title_en: format!("Stride-{stride} sampling recovers Flag"),
                        detail_zh: format!("在未使用 IDAT 数据中每隔 {stride} 字节取 1 字节 → {fl}"),
                        detail_en: format!("Sampling every {stride} bytes in unused IDAT → {fl}"),
                        bit_samples: Vec::new(),
                        assembled_bits: None,
                        result_byte_hex: None,
                        result_char: Some(fl),
                    }],
                    target: DeepSearchTarget::ChunkStructure {
                        chunk_indices: unused_chunk_indices.clone(),
                        highlight_label_zh: format!("未使用 IDAT (步长 {stride})"),
                        highlight_label_en: format!("Unused IDAT (stride {stride})"),
                        file_offset: file_off,
                        byte_len: report.unused_bytes_len,
                        preview_png_bytes: None,
                    },
                    carved_bytes: None,
                    carved_extension: Some("txt".to_string()),
                    zip_entries: Vec::new(),
                    openable_png_bytes: None,
                });
                continue;
            }
        }
        if has_structured_artifact || !covered_flags.is_empty() {
            stride_noise.push((stride, text));
        }
    }
}

fn collect_iend_trailing_findings(doc: &PngDocument, out: &mut Vec<DeepSearchFinding>) {
    let Some(trail) = inspect_trailing_data(doc) else {
        return;
    };

    let iend_idx = doc
        .chunks
        .iter()
        .rposition(|c| c.chunk_type.0.eq_ignore_ascii_case(b"IEND"));
    let file_offset: usize = 8 + doc
        .chunks
        .iter()
        .map(PngChunk::total_disk_len)
        .sum::<usize>();
    let data = &doc.trailing_data;

    let openable_png = carve_embedded_png(data).or_else(|| {
        data.windows(8)
            .position(|w| w == PNG_SIGNATURE)
            .and_then(|pos| carve_embedded_png(&data[pos..]))
    });
    let zip_entries = if data.starts_with(b"PK\x03\x04") {
        parse_zip_archive(data).0
    } else {
        Vec::new()
    };

    let found_flag = find_flag_substring(data)
        .map(|(_, fl)| fl)
        .or_else(|| {
            zip_entries
                .iter()
                .find_map(|(_, bytes)| find_flag_substring(bytes).map(|(_, fl)| fl))
        });

    let ext = match trail.detected_format.as_str() {
        "Embedded PNG Image" => "png",
        "ZIP Archive (PK)" => "zip",
        "GZIP Archive" => "gz",
        "Embedded JPEG Image" => "jpg",
        "Embedded PDF Document" => "pdf",
        "UTF-8 Text" => "txt",
        _ => "bin",
    };

    let (headline_zh, headline_en, confidence) = if found_flag.is_some() {
        (
            format!("IEND 文件尾附加数据藏匿 Flag ({})", trail.detected_format),
            format!("IEND Trailing Data Hides Flag ({})", trail.detected_format),
            97.0,
        )
    } else if let Some((pw, ph)) = openable_png.as_deref().and_then(png_dims_from_bytes) {
        (
            format!("IEND 文件尾附加 {pw}×{ph} 隐藏 PNG 图片"),
            format!("IEND Trailing Data Appends {pw}×{ph} PNG Image"),
            96.0,
        )
    } else if !zip_entries.is_empty() || trail.detected_format == "ZIP Archive (PK)" {
        (
            "IEND 文件尾附加 ZIP 压缩包 (图种)".to_string(),
            "IEND Trailing Data Appends ZIP Archive".to_string(),
            94.0,
        )
    } else if trail.detected_format == "UTF-8 Text" {
        (
            "IEND 文件尾附加隐藏文本".to_string(),
            "IEND Trailing Data Appends Hidden Text".to_string(),
            90.0,
        )
    } else {
        (
            format!("IEND 文件尾附加 {} 隐藏数据", format_size_human(trail.byte_len)),
            format!("IEND Trailing Data ({})", format_size_human(trail.byte_len)),
            if trail.detected_format == "Unknown Binary" {
                78.0
            } else {
                88.0
            },
        )
    };

    let preview_text = if let Some(ref fl) = found_flag {
        fl.clone()
    } else if !zip_entries.is_empty() {
        let names: Vec<String> = zip_entries
            .iter()
            .take(4)
            .map(|(n, d)| format!("{n} ({}B)", d.len()))
            .collect();
        format!("ZIP [{}]", names.join(", "))
    } else if trail.detected_format == "UTF-8 Text" {
        String::from_utf8_lossy(&data[..data.len().min(200)])
            .trim()
            .to_string()
    } else {
        format!("{} · {}", trail.detected_format, trail.ascii_preview)
    };

    let magic_hex = format_hex_short(data, 8);
    let proof_steps = vec![
        StegoProofStep {
            title_zh: format!("步骤 1 · IEND 结束块后仍有 {}", format_size_human(trail.byte_len)),
            title_en: format!("Step 1 · {} bytes appended after IEND", trail.byte_len),
            detail_zh: format!(
                "PNG 文件在偏移 0x{file_offset:X} ({file_offset}) 处已通过 IEND 结束，但文件末尾仍多出 {} 字节",
                trail.byte_len
            ),
            detail_en: format!(
                "PNG terminates at IEND offset 0x{file_offset:X} ({file_offset}), followed by {} trailing bytes",
                trail.byte_len
            ),
            bit_samples: Vec::new(),
            assembled_bits: None,
            result_byte_hex: Some(format!("0x{file_offset:X}")),
            result_char: Some(format!("+{}B", trail.byte_len)),
        },
        StegoProofStep {
            title_zh: format!("步骤 2 · 头部魔数识别：{}", trail.detected_format),
            title_en: format!("Step 2 · Signature sniff: {}", trail.detected_format),
            detail_zh: format!("附加数据前 8 字节：[{magic_hex}] → 识别为 {}", trail.detected_format),
            detail_en: format!("Leading bytes: [{magic_hex}] → identified as {}", trail.detected_format),
            bit_samples: Vec::new(),
            assembled_bits: None,
            result_byte_hex: Some(format_hex_short(data, 4)),
            result_char: Some(ext.to_ascii_uppercase()),
        },
        StegoProofStep {
            title_zh: "步骤 3 · 提取内容预览".to_string(),
            title_en: "Step 3 · Extracted payload preview".to_string(),
            detail_zh: preview_text.clone(),
            detail_en: preview_text.clone(),
            bit_samples: Vec::new(),
            assembled_bits: None,
            result_byte_hex: None,
            result_char: found_flag.clone(),
        },
    ];

    out.push(DeepSearchFinding {
        id: 0,
        category: DeepSearchCategory::IendTrailing,
        confidence,
        headline_zh,
        headline_en,
        where_zh: format!(
            "IEND 结束块之后的文件尾 (偏移 0x{file_offset:X}，共 {})",
            format_size_human(trail.byte_len)
        ),
        where_en: format!(
            "After IEND terminator at offset 0x{file_offset:X} ({})",
            format_size_human(trail.byte_len)
        ),
        method_zh: format!("文件尾直拼附加数据 · 识别格式：{}", trail.detected_format),
        method_en: format!("Appended trailing payload · detected {}", trail.detected_format),
        tech_spec: format!("IEND +{}B · {}", trail.byte_len, trail.detected_format),
        explain_zh: "PNG 规范规定解码器读到 IEND 结束块就立即停止，因此直接拼接在文件末尾的 ZIP、图片或文本完全不影响原图显示，是最经典的「图种」隐写。".to_string(),
        explain_en: "PNG viewers stop reading immediately after the IEND chunk, so any ZIP, image, or text appended at EOF stays invisible during normal viewing.".to_string(),
        preview_text: preview_text.clone(),
        copy_text: found_flag.or_else(|| {
            (trail.detected_format == "UTF-8 Text").then_some(preview_text)
        }),
        proof_steps,
        target: DeepSearchTarget::ChunkStructure {
            chunk_indices: iend_idx.into_iter().collect(),
            highlight_label_zh: format!("IEND 文件尾 (+{})", format_size_human(trail.byte_len)),
            highlight_label_en: format!("IEND Trailer (+{})", format_size_human(trail.byte_len)),
            file_offset: Some(file_offset),
            byte_len: trail.byte_len,
            preview_png_bytes: openable_png.clone(),
        },
        carved_bytes: Some(data.clone()),
        carved_extension: Some(ext.to_string()),
        zip_entries,
        openable_png_bytes: openable_png,
    });
}

fn collect_apng_findings(doc: &PngDocument, out: &mut Vec<DeepSearchFinding>) {
    let Some(rep) = analyze_apng_forensics(doc) else {
        return;
    };
    if !rep.has_any_finding() {
        return;
    }
    let anim = parse_apng_info(doc);

    // 1. Outlier flash frames (e.g. misc38)
    if !rep.outlier_flash_frames.is_empty() {
        let frame_indices: Vec<usize> = rep
            .outlier_flash_frames
            .iter()
            .map(|f| f.frame_index)
            .collect();
        let outlier_delay_ms: Vec<(usize, u32)> = rep
            .outlier_flash_frames
            .iter()
            .map(|f| (f.frame_index, f.delay_ms))
            .collect();
        let one_based_list = rep
            .outlier_flash_frames
            .iter()
            .map(|f| format!("#{}", f.frame_index + 1))
            .collect::<Vec<_>>()
            .join(", ");
        let min_flash = rep
            .outlier_flash_frames
            .iter()
            .map(|f| f.delay_ms)
            .min()
            .unwrap_or(0);

        let proof_steps: Vec<StegoProofStep> = rep
            .outlier_flash_frames
            .iter()
            .take(4)
            .map(|f| {
                let den = if f.delay_den == 0 { 100 } else { f.delay_den };
                StegoProofStep {
                    title_zh: format!("闪现帧 #{} · 仅停留 {}ms", f.frame_index + 1, f.delay_ms),
                    title_en: format!("Flash Frame #{} · {}ms only", f.frame_index + 1, f.delay_ms),
                    detail_zh: format!(
                        "帧 #{} 仅显示 {}ms (fcTL delay={}/{den}s)，远低于常规 {}ms",
                        f.frame_index + 1,
                        f.delay_ms,
                        f.delay_num,
                        rep.median_delay_ms
                    ),
                    detail_en: format!(
                        "Frame #{} stays only {}ms (fcTL delay={}/{den}s), far shorter than normal {}ms",
                        f.frame_index + 1,
                        f.delay_ms,
                        f.delay_num,
                        rep.median_delay_ms
                    ),
                    bit_samples: Vec::new(),
                    assembled_bits: None,
                    result_byte_hex: None,
                    result_char: Some(format!("#{} ({}ms)", f.frame_index + 1, f.delay_ms)),
                }
            })
            .collect();

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::ApngStego,
            confidence: 94.0,
            headline_zh: format!(
                "APNG 发现 {} 个超短闪现帧",
                rep.outlier_flash_frames.len()
            ),
            headline_en: format!(
                "APNG Contains {} Ultra-Short Flash Frames",
                rep.outlier_flash_frames.len()
            ),
            where_zh: format!("共 {} 帧动画中的第 {one_based_list} 帧", rep.frame_count),
            where_en: format!("Frames {one_based_list} out of {} APNG frames", rep.frame_count),
            method_zh: format!(
                "常规帧停留 {}ms，异常帧仅闪现 {}ms（点击可逐帧定格查看）",
                rep.median_delay_ms, min_flash
            ),
            method_en: format!(
                "Normal frames {}ms vs flash frames {}ms (click to step through)",
                rep.median_delay_ms, min_flash
            ),
            tech_spec: format!(
                "APNG fcTL delay · {} 帧异常 / {} 帧",
                rep.outlier_flash_frames.len(),
                rep.frame_count
            ),
            explain_zh: format!(
                "正常播放时每帧停留约 {}ms，但第 {one_based_list} 帧仅闪现极短时间（人眼几乎察觉不到），常用于藏匿分段 Flag 画面。",
                rep.median_delay_ms
            ),
            explain_en: format!(
                "Normal frames display for ~{}ms, while frames {one_based_list} flash far too briefly for the eye to notice — commonly hiding split flag frames.",
                rep.median_delay_ms
            ),
            preview_text: format!(
                "超短闪现帧：{one_based_list}（{}ms vs 常规 {}ms）",
                min_flash, rep.median_delay_ms
            ),
            copy_text: None,
            proof_steps,
            target: DeepSearchTarget::ApngFlashFrames {
                frame_indices,
                normal_delay_ms: rep.median_delay_ms,
                outlier_delay_ms,
            },
            carved_bytes: None,
            carved_extension: None,
            zip_entries: Vec::new(),
            openable_png_bytes: None,
        });
    }

    // 2. Delay numeric ASCII/UTF-8 or binary/Morse stego (e.g. misc40)
    if let Some(ref decoded_text) = rep.decoded_delay_num_ascii {
        let copy_text = clean_copy_text_for(decoded_text);
        let has_flag = find_flag_substring(decoded_text.as_bytes()).is_some();

        let proof_steps = if let Some(ref a) = anim {
            // Determine whether delay_num or delay_den carries the bytes
            let nums_match = a.frames.iter().all(|f| f.delay_num <= 255)
                && a.frames
                    .iter()
                    .map(|f| f.delay_num as u8)
                    .collect::<Vec<_>>()
                    .windows(4)
                    .any(|w| {
                        let sample = decoded_text.as_bytes();
                        sample.len() >= 4 && w == &sample[..4]
                    });
            let items: Vec<(String, String, u8)> = a
                .frames
                .iter()
                .filter_map(|f| {
                    let v = if nums_match { f.delay_num } else { f.delay_num.min(f.delay_den) };
                    let field = if nums_match { "delay_num" } else { "delay" };
                    (v <= 255).then(|| {
                        (
                            format!("帧 #{} {field}", f.frame_index + 1),
                            format!("Frame #{} {field}", f.frame_index + 1),
                            v as u8,
                        )
                    })
                })
                .take(16)
                .collect();
            build_utf8_indexed_steps(&items, 4)
        } else {
            Vec::new()
        };

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::ApngStego,
            confidence: if has_flag { 98.0 } else { 89.0 },
            headline_zh: if has_flag {
                "APNG 帧延迟数值藏匿 Flag 文本".to_string()
            } else {
                "APNG 帧延迟数值藏匿隐藏文本".to_string()
            },
            headline_en: if has_flag {
                "APNG Frame Delays Hide Flag Text".to_string()
            } else {
                "APNG Frame Delays Hide Text".to_string()
            },
            where_zh: format!("全部 {} 个 fcTL 块的帧延迟 (delay_num) 字段", rep.frame_count),
            where_en: format!("fcTL delay_num fields across all {} frames", rep.frame_count),
            method_zh: "每帧延迟数值直接对应 1 个 ASCII / UTF-8 字节".to_string(),
            method_en: "Each frame's delay integer maps directly to 1 ASCII / UTF-8 byte".to_string(),
            tech_spec: format!("APNG fcTL delay_num · {} 帧", rep.frame_count),
            explain_zh: "APNG 每帧的 fcTL 控制块都包含 16 位延迟数值。把延迟值直接设成字符编码（如 99='c'），动画仍照常播放，却把整段文本藏在时间轴元数据里。".to_string(),
            explain_en: "Every APNG fcTL header stores a 16-bit frame delay. Encoding ASCII/UTF-8 byte values (e.g. 99='c') directly into those delays hides a full message inside animation timing.".to_string(),
            preview_text: decoded_text.clone(),
            copy_text,
            proof_steps,
            target: DeepSearchTarget::ApngDelayText {
                frame_count: rep.frame_count,
            },
            carved_bytes: Some(decoded_text.as_bytes().to_vec()),
            carved_extension: Some("txt".to_string()),
            zip_entries: Vec::new(),
            openable_png_bytes: None,
        });
    } else if let Some(ref hint) = rep.delay_binary_hint {
        let copy_text = clean_copy_text_for(hint);
        let has_flag = find_flag_substring(hint.as_bytes()).is_some();
        let proof_steps: Vec<StegoProofStep> = anim
            .as_ref()
            .map(|a| {
                a.frames
                    .iter()
                    .take(4)
                    .map(|f| StegoProofStep {
                        title_zh: format!("帧 #{} · 延迟 {}ms", f.frame_index + 1, f.delay_ms()),
                        title_en: format!("Frame #{} · delay {}ms", f.frame_index + 1, f.delay_ms()),
                        detail_zh: format!(
                            "fcTL delay={}/{} ({}ms) 参与二进制 / 摩斯码序列编码",
                            f.delay_num,
                            f.delay_den,
                            f.delay_ms()
                        ),
                        detail_en: format!(
                            "fcTL delay={}/{} ({}ms) encodes a binary / Morse symbol",
                            f.delay_num,
                            f.delay_den,
                            f.delay_ms()
                        ),
                        bit_samples: Vec::new(),
                        assembled_bits: None,
                        result_byte_hex: None,
                        result_char: Some(format!("{}ms", f.delay_ms())),
                    })
                    .collect()
            })
            .unwrap_or_default();

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::ApngStego,
            confidence: if has_flag { 96.0 } else { 86.0 },
            headline_zh: "APNG 帧延迟节奏藏匿编码文本".to_string(),
            headline_en: "APNG Frame Delay Cadence Hides Encoded Text".to_string(),
            where_zh: format!("全部 {} 帧 fcTL 延迟时长序列", rep.frame_count),
            where_en: format!("fcTL delay duration sequence across {} frames", rep.frame_count),
            method_zh: "长短帧延迟交替编码为二进制位流或摩斯电码".to_string(),
            method_en: "Alternating short/long delays encode binary bits or Morse code".to_string(),
            tech_spec: format!("APNG fcTL delay bits · {} 帧", rep.frame_count),
            explain_zh: "利用 APNG 帧间极小的长短停顿差异代表 0/1 或点划，肉眼看动画几乎无异常，解码延迟序列即可读出隐藏内容。".to_string(),
            explain_en: "Subtle short/long frame delay pairs represent 0/1 bits or Morse dots/dashes, hiding text in plain sight along the animation timeline.".to_string(),
            preview_text: hint.clone(),
            copy_text,
            proof_steps,
            target: DeepSearchTarget::ApngDelayText {
                frame_count: rep.frame_count,
            },
            carved_bytes: Some(hint.as_bytes().to_vec()),
            carved_extension: Some("txt".to_string()),
            zip_entries: Vec::new(),
            openable_png_bytes: None,
        });
    }

    // 3. Varying (x_offset, y_offset) scatter plot (e.g. misc47)
    if rep.has_varying_offsets {
        let (min_x, min_y, max_x, max_y) = rep.offset_bounds.unwrap_or((0, 0, 0, 0));
        let proof_steps: Vec<StegoProofStep> = rep
            .offset_points
            .iter()
            .enumerate()
            .filter(|&(i, &(x, y))| !(i == 0 && x == 0 && y == 0 && rep.offset_points.len() > 4))
            .take(4)
            .map(|(i, &(x, y))| StegoProofStep {
                title_zh: format!("帧 #{} · 坐标 ({x}, {y})", i + 1),
                title_en: format!("Frame #{} · Offset ({x}, {y})", i + 1),
                detail_zh: format!("fcTL 贴图偏移 x_offset={x}, y_offset={y} 作为散点图上的一个亮像素点"),
                detail_en: format!("fcTL sub-frame offset x={x}, y={y} plots one bright point"),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: None,
                result_char: Some(format!("({x},{y})")),
            })
            .collect();

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::ApngStego,
            confidence: 92.5,
            headline_zh: "APNG 帧偏移坐标拼出隐藏文字".to_string(),
            headline_en: "APNG Frame Offsets Plot Hidden Graphic".to_string(),
            where_zh: format!(
                "全部 {} 帧的贴图位置偏移 ({min_x},{min_y}) → ({max_x},{max_y})",
                rep.frame_count
            ),
            where_en: format!(
                "Sub-frame offsets across all {} frames ({min_x},{min_y}) → ({max_x},{max_y})",
                rep.frame_count
            ),
            method_zh: "提取所有 fcTL 块的 (x_offset, y_offset) 绘制 2D 坐标散点图".to_string(),
            method_en: "Plot all fcTL (x_offset, y_offset) coordinates onto a 2D scatter canvas"
                .to_string(),
            tech_spec: format!("fcTL (x,y) · {} 帧", rep.frame_count),
            explain_zh: "APNG 每帧可在 fcTL 中指定贴图坐标 (x, y)。当几百个子帧的坐标在画布上形成规律点阵时，把所有坐标点绘制出来就会显出隐藏文字或 Flag。".to_string(),
            explain_en: "Each APNG fcTL chunk specifies an (x, y) paste position. Plotting all sub-frame coordinates together reveals the hidden text or flag shape.".to_string(),
            preview_text: format!(
                "{} 个帧坐标点，范围 ({min_x},{min_y})→({max_x},{max_y})（在画布查看坐标散点图）",
                rep.frame_count
            ),
            copy_text: None,
            proof_steps,
            target: DeepSearchTarget::ApngOffsetPlot {
                frame_count: rep.frame_count,
                min_x,
                min_y,
                max_x,
                max_y,
            },
            carved_bytes: None,
            carved_extension: None,
            zip_entries: Vec::new(),
            openable_png_bytes: None,
        });
    }
}

struct PixelDedupState {
    seen_flags: HashSet<String>,
    seen_carved_crc: HashSet<u32>,
    seen_previews: HashSet<String>,
}

impl PixelDedupState {
    fn new() -> Self {
        Self {
            seen_flags: HashSet::new(),
            seen_carved_crc: HashSet::new(),
            seen_previews: HashSet::new(),
        }
    }
}

fn is_monotonic_ramp(bytes: &[u8]) -> bool {
    if bytes.len() < 6 {
        return false;
    }
    let mut deltas: HashMap<u8, usize> = HashMap::new();
    let pairs = bytes.len() - 1;
    for w in bytes.windows(2) {
        let d = w[1].wrapping_sub(w[0]);
        *deltas.entry(d).or_insert(0) += 1;
    }
    let max_same_delta = deltas.into_values().max().unwrap_or(0);
    max_same_delta * 100 >= pairs * 75
}

fn build_native16_proof_steps(
    ns: &NativeSampleBuffer,
    buf_opt: Option<&RgbaImageBuffer>,
    detail: &DetailedZstegFinding,
    loc: &PixelStegoLocation,
) -> Vec<StegoProofStep> {
    let w = ns.width as usize;
    let h = ns.height as usize;
    if !native_matches_dims(ns, w, h) {
        return Vec::new();
    }
    let flat_slots: Vec<(usize, u8)> = detail
        .channel_bits
        .iter()
        .flat_map(|(ch, shifts)| shifts.iter().map(move |&s| (*ch, s)))
        .collect();
    if flat_slots.is_empty() {
        return Vec::new();
    }
    let bpp = flat_slots.len();
    let total_pixels = w.saturating_mul(h);
    let step_count = detail.payload_byte_len.min(4);
    let buf_pixels = buf_opt
        .filter(|b| effective_dims(b) == Some((w, h)))
        .map(|b| b.pixels.as_slice());
    let is_gray = matches!(ns.color_type, ColorType::Grayscale | ColorType::GrayscaleAlpha);
    let mut steps = Vec::with_capacity(step_count);

    for byte_i in 0..step_count {
        let byte_start_bit = (detail.payload_byte_offset + byte_i).saturating_mul(8);
        let mut bit_samples: Vec<StegoBitSample> = Vec::new();
        let mut assembled: u8 = 0;
        let mut first_val16: Option<u16> = None;

        for k in 0..8usize {
            let global_bit = byte_start_bit + k;
            let scan_px_idx = global_bit / bpp;
            if scan_px_idx >= total_pixels {
                break;
            }
            let (ch, shift) = flat_slots[global_bit % bpp];
            if ch >= 4 || shift >= 16 {
                break;
            }
            let (px_x, px_y) = scan_index_to_pixel(scan_px_idx, w, h, loc.scan_order);
            let linear_idx = (px_y as usize) * w + (px_x as usize);
            let buf_a = buf_pixels
                .and_then(|p| p.get(linear_idx * 4 + 3).copied())
                .unwrap_or(255);
            let val16 = native_rgba16_at_linear(ns, linear_idx, buf_a)[ch];
            if first_val16.is_none() {
                first_val16 = Some(val16);
            }
            let raw_bit = ((val16 >> shift) & 1) as u8;
            let eff_bit = raw_bit ^ u8::from(detail.invert);
            if loc.msb_first {
                assembled = (assembled << 1) | eff_bit;
            } else {
                assembled |= eff_bit << k;
            }

            let raw_byte = if shift < 8 {
                (val16 & 0xFF) as u8
            } else {
                (val16 >> 8) as u8
            };
            let bit_char = if eff_bit != 0 { '1' } else { '0' };
            let bit_mask = 1u8 << (shift & 7);
            if let Some(last) = bit_samples
                .last_mut()
                .filter(|s| s.pixel == (px_x, px_y) && s.channel_index == ch)
            {
                last.bit_mask |= bit_mask;
                last.extracted_bits.push(bit_char);
            } else {
                let (lbl_zh, lbl_en) = if is_gray && ch == 0 {
                    if shift < 8 {
                        ("灰(Gray)低字节", "Gray low")
                    } else {
                        ("灰(Gray)高字节", "Gray high")
                    }
                } else {
                    match (ch, shift < 8) {
                        (0, true) => ("红(R)低字节", "R low"),
                        (1, true) => ("绿(G)低字节", "G low"),
                        (2, true) => ("蓝(B)低字节", "B low"),
                        (3, true) => ("透(A)低字节", "A low"),
                        (0, false) => ("红(R)高字节", "R high"),
                        (1, false) => ("绿(G)高字节", "G high"),
                        (2, false) => ("蓝(B)高字节", "B high"),
                        (3, false) => ("透(A)高字节", "A high"),
                        _ => ("?", "?"),
                    }
                };
                bit_samples.push(StegoBitSample {
                    pixel: (px_x, px_y),
                    channel_index: ch,
                    channel_label_zh: lbl_zh.to_string(),
                    channel_label_en: lbl_en.to_string(),
                    raw_value: raw_byte,
                    bit_mask,
                    extracted_bits: bit_char.to_string(),
                });
            }
        }

        if bit_samples.is_empty() {
            break;
        }

        let bits_str = format!("{assembled:08b}");
        let hex_str = format!("0x{assembled:02X}");
        let char_disp = describe_byte_char(&detail.payload_sample, byte_i);
        let first_px = bit_samples.first().map(|s| s.pixel).unwrap_or((0, 0));
        let last_px = bit_samples.last().map(|s| s.pixel).unwrap_or(first_px);
        let sample16_note_zh = first_val16
            .map(|v| format!("（首样本 0x{v:04X}，低字节 0x{:02X}）", v & 0xFF))
            .unwrap_or_default();
        let sample16_note_en = first_val16
            .map(|v| format!(" (first sample 0x{v:04X}, low byte 0x{:02X})", v & 0xFF))
            .unwrap_or_default();

        let pack_note_zh = match (loc.msb_first, detail.invert) {
            (true, false) => "按高位优先依次拼得",
            (false, false) => "按低位优先反序拼得",
            (true, true) => "按位取反后依次拼得",
            (false, true) => "按位取反并低位优先拼得",
        };
        let pack_note_en = match (loc.msb_first, detail.invert) {
            (true, false) => "MSB-first ->",
            (false, false) => "LSB-first reversed ->",
            (true, true) => "Inverted MSB-first ->",
            (false, true) => "Inverted LSB-first ->",
        };

        let px_span_zh = if first_px == last_px {
            format!("像素 ({},{})", first_px.0, first_px.1)
        } else {
            format!(
                "像素 ({},{})..({},{})",
                first_px.0, first_px.1, last_px.0, last_px.1
            )
        };
        let px_span_en = if first_px == last_px {
            format!("pixel ({},{})", first_px.0, first_px.1)
        } else {
            format!(
                "pixels ({},{})..({},{})",
                first_px.0, first_px.1, last_px.0, last_px.1
            )
        };

        steps.push(StegoProofStep {
            title_zh: format!("第 {} 字节 → {char_disp} ({hex_str})", byte_i + 1),
            title_en: format!("Byte #{} → {char_disp} ({hex_str})", byte_i + 1),
            detail_zh: format!(
                "从{px_span_zh}的 16-bit 低字节抽取 8 位{sample16_note_zh}，{pack_note_zh} {bits_str} = {hex_str} ({char_disp})"
            ),
            detail_en: format!(
                "Extract 8 bits from 16-bit low byte at {px_span_en}{sample16_note_en}, {pack_note_en} {bits_str} = {hex_str} ({char_disp})"
            ),
            bit_samples,
            assembled_bits: Some(bits_str),
            result_byte_hex: Some(hex_str),
            result_char: Some(char_disp),
        });
    }

    steps
}

fn build_native_sub8_proof_steps(
    ns: &NativeSampleBuffer,
    detail: &DetailedZstegFinding,
    loc: &PixelStegoLocation,
) -> Vec<StegoProofStep> {
    let w = ns.width as usize;
    let h = ns.height as usize;
    if !native_matches_dims(ns, w, h) {
        return Vec::new();
    }
    let flat_slots: Vec<(usize, u8)> = detail
        .channel_bits
        .iter()
        .flat_map(|(ch, shifts)| shifts.iter().map(move |&s| (*ch, s)))
        .collect();
    if flat_slots.is_empty() {
        return Vec::new();
    }
    let bpp = flat_slots.len();
    let total_pixels = w.saturating_mul(h);
    let ch_stride = ns.channels_per_pixel as usize;
    let step_count = detail.payload_byte_len.min(4);
    let mut steps = Vec::with_capacity(step_count);

    for byte_i in 0..step_count {
        let byte_start_bit = (detail.payload_byte_offset + byte_i).saturating_mul(8);
        let mut bit_samples: Vec<StegoBitSample> = Vec::new();
        let mut assembled: u8 = 0;

        for k in 0..8usize {
            let global_bit = byte_start_bit + k;
            let scan_px_idx = global_bit / bpp;
            if scan_px_idx >= total_pixels {
                break;
            }
            let (ch, shift) = flat_slots[global_bit % bpp];
            if shift >= ns.bit_depth {
                break;
            }
            let (px_x, px_y) = scan_index_to_pixel(scan_px_idx, w, h, loc.scan_order);
            let linear_idx = (px_y as usize) * w + (px_x as usize);
            let raw_val = ns.samples[linear_idx * ch_stride] as u8;
            let raw_bit = (raw_val >> shift) & 1;
            let eff_bit = raw_bit ^ u8::from(detail.invert);
            if loc.msb_first {
                assembled = (assembled << 1) | eff_bit;
            } else {
                assembled |= eff_bit << k;
            }

            let bit_char = if eff_bit != 0 { '1' } else { '0' };
            let bit_mask = 1u8 << shift;
            if let Some(last) = bit_samples
                .last_mut()
                .filter(|s| s.pixel == (px_x, px_y) && s.channel_index == ch)
            {
                last.bit_mask |= bit_mask;
                last.extracted_bits.push(bit_char);
            } else {
                let (lbl_zh, lbl_en) = if ns.color_type == ColorType::Indexed {
                    ("索引(Idx)", "Idx")
                } else {
                    ("灰度(Gray)", "Gray")
                };
                bit_samples.push(StegoBitSample {
                    pixel: (px_x, px_y),
                    channel_index: ch,
                    channel_label_zh: lbl_zh.to_string(),
                    channel_label_en: lbl_en.to_string(),
                    raw_value: raw_val,
                    bit_mask,
                    extracted_bits: bit_char.to_string(),
                });
            }
        }

        if bit_samples.is_empty() {
            break;
        }

        let bits_str = format!("{assembled:08b}");
        let hex_str = format!("0x{assembled:02X}");
        let char_disp = describe_byte_char(&detail.payload_sample, byte_i);
        let first_px = bit_samples.first().map(|s| s.pixel).unwrap_or((0, 0));
        let last_px = bit_samples.last().map(|s| s.pixel).unwrap_or(first_px);
        let pack_note_zh = if loc.msb_first {
            "按高位优先依次拼得"
        } else {
            "按低位优先反序拼得"
        };
        let pack_note_en = if loc.msb_first {
            "MSB-first ->"
        } else {
            "LSB-first reversed ->"
        };
        let px_span_zh = if first_px == last_px {
            format!("像素 ({},{})", first_px.0, first_px.1)
        } else {
            format!(
                "像素 ({},{})..({},{})",
                first_px.0, first_px.1, last_px.0, last_px.1
            )
        };
        let px_span_en = if first_px == last_px {
            format!("pixel ({},{})", first_px.0, first_px.1)
        } else {
            format!(
                "pixels ({},{})..({},{})",
                first_px.0, first_px.1, last_px.0, last_px.1
            )
        };

        steps.push(StegoProofStep {
            title_zh: format!("第 {} 字节 → {char_disp} ({hex_str})", byte_i + 1),
            title_en: format!("Byte #{} → {char_disp} ({hex_str})", byte_i + 1),
            detail_zh: format!(
                "从{px_span_zh}的 {}-bit 原始采样抽取 8 位，{pack_note_zh} {bits_str} = {hex_str} ({char_disp})",
                ns.bit_depth
            ),
            detail_en: format!(
                "Extract 8 bits from {}-bit native samples at {px_span_en}, {pack_note_en} {bits_str} = {hex_str} ({char_disp})",
                ns.bit_depth
            ),
            bit_samples,
            assembled_bits: Some(bits_str),
            result_byte_hex: Some(hex_str),
            result_char: Some(char_disp),
        });
    }

    steps
}

fn collect_native_16bit_findings(
    ns: &NativeSampleBuffer,
    decoded: Option<&RgbaImageBuffer>,
    dedup: &mut PixelDedupState,
    out: &mut Vec<DeepSearchFinding>,
) {
    if ns.bit_depth != 16 {
        return;
    }
    let w = ns.width as usize;
    let h = ns.height as usize;
    if !native_matches_dims(ns, w, h) {
        return;
    }

    // Fast skip when low bytes are all identical (e.g. all 0x00) or exact mirrors of high bytes (hi * 257)
    let first_low = (ns.samples[0] & 0xFF) as u8;
    let mut all_low_const = true;
    let mut all_mirrored = true;
    for &s in &ns.samples {
        let lo = (s & 0xFF) as u8;
        let hi = (s >> 8) as u8;
        if lo != first_low {
            all_low_const = false;
        }
        if lo != hi {
            all_mirrored = false;
        }
        if !all_low_const && !all_mirrored {
            break;
        }
    }
    if all_low_const || all_mirrored {
        return;
    }

    // Check if alpha channel is constant (for GA / RGBA)
    let alpha_constant = match ns.color_type {
        ColorType::GrayscaleAlpha => {
            let a0 = ns.samples[1];
            ns.samples.chunks_exact(2).all(|px| px[1] == a0)
        }
        ColorType::Rgba => {
            let a0 = ns.samples[3];
            ns.samples.chunks_exact(4).all(|px| px[3] == a0)
        }
        _ => true,
    };

    let channel_combos: Vec<(&str, &[usize], bool)> = match ns.color_type {
        ColorType::Grayscale | ColorType::Indexed => vec![("Gray", &[0usize][..], true)],
        ColorType::GrayscaleAlpha => {
            let mut v = vec![("Gray", &[0usize][..], true)];
            if !alpha_constant {
                v.push(("A", &[3usize][..], false));
                v.push(("GrayA", &[0usize, 3usize][..], false));
            }
            v
        }
        ColorType::Rgb => vec![
            ("R", &[0usize][..], true),
            ("G", &[1usize][..], true),
            ("B", &[2usize][..], true),
            ("RGB", &[0usize, 1, 2][..], true),
            ("BGR", &[2usize, 1, 0][..], false),
        ],
        ColorType::Rgba => {
            let mut v = vec![
                ("R", &[0usize][..], true),
                ("G", &[1usize][..], true),
                ("B", &[2usize][..], true),
                ("RGB", &[0usize, 1, 2][..], true),
                ("BGR", &[2usize, 1, 0][..], false),
            ];
            if !alpha_constant {
                v.push(("A", &[3usize][..], false));
                v.push(("RGBA", &[0usize, 1, 2, 3][..], false));
            }
            v
        }
    };

    let mut raw_findings: Vec<DetailedZstegFinding> = Vec::new();
    let run_16_plan = |hits_out: &mut Vec<DetailedZstegFinding>,
                       order: ZstegScanOrder,
                       channel_spec: &str,
                       bit_spec: &str,
                       channel_bits: &[(usize, &[u8])],
                       check_invert: bool,
                       filter_monotonic: bool| {
        let (msb_bytes, lsb_bytes) =
            extract_native16_msb_lsb(ns, order, channel_bits, ZSTEG_PREFIX_BYTES);
        let (channel_masks, channel_order, channel_count) = channel_layout_from_bits(channel_bits);
        let owned_plan: Vec<(usize, Vec<u8>)> = channel_bits
            .iter()
            .map(|&(ch, bits)| (ch, bits.to_vec()))
            .collect();

        for (msb_first, prefix) in [(true, &msb_bytes), (false, &lsb_bytes)] {
            if filter_monotonic && !msb_first {
                // Full low-byte extraction only uses MSB-first natural byte order
                continue;
            }
            let spec = ZstegStreamSpec {
                scan_order: order,
                channel_spec,
                bit_spec,
                msb_first,
                invert: false,
            };
            if let Some(hit) = evaluate_zsteg_stream(prefix, &spec, || {
                extract_native16_single(
                    ns,
                    decoded,
                    order,
                    channel_bits,
                    msb_first,
                    false,
                    ZSTEG_MAX_CARVE_BYTES,
                )
            }) {
                if filter_monotonic
                    && hit.finding.payload_kind == ZstegPayloadKind::ReadableText
                    && is_monotonic_ramp(hit.finding.preview.as_bytes())
                {
                    continue;
                }
                hits_out.push(DetailedZstegFinding {
                    finding: hit.finding,
                    bit_depth: 16,
                    channel_masks,
                    channel_masks_high: [0; 4],
                    channel_order,
                    channel_count,
                    channel_bits: owned_plan.clone(),
                    invert: false,
                    is_palette_index: false,
                    payload_byte_offset: hit.payload_byte_offset,
                    payload_byte_len: hit.payload_byte_len,
                    payload_sample: hit.payload_sample,
                });
            }

            if check_invert {
                let inv_prefix: Vec<u8> = prefix.iter().map(|&b| !b).collect();
                let inv_spec = ZstegStreamSpec {
                    scan_order: order,
                    channel_spec,
                    bit_spec,
                    msb_first,
                    invert: true,
                };
                if let Some(hit) = evaluate_zsteg_stream(&inv_prefix, &inv_spec, || {
                    extract_native16_single(
                        ns,
                        decoded,
                        order,
                        channel_bits,
                        msb_first,
                        true,
                        ZSTEG_MAX_CARVE_BYTES,
                    )
                }) {
                    hits_out.push(DetailedZstegFinding {
                        finding: hit.finding,
                        bit_depth: 16,
                        channel_masks,
                        channel_masks_high: [0; 4],
                        channel_order,
                        channel_count,
                        channel_bits: owned_plan.clone(),
                        invert: true,
                        is_palette_index: false,
                        payload_byte_offset: hit.payload_byte_offset,
                        payload_byte_len: hit.payload_byte_len,
                        payload_sample: hit.payload_sample,
                    });
                }
            }
        }
    };

    const ORDERS_16: [ZstegScanOrder; 3] = [
        ZstegScanOrder::Xy,
        ZstegScanOrder::Yx,
        ZstegScanOrder::YxBottomUp,
    ];

    // 1. Low-byte Bit 0 (16-bit LSB) across Xy, Yx, YxBottomUp
    for &order in &ORDERS_16 {
        for &(ch_name, ch_list, check_inv) in &channel_combos {
            let plan: Vec<(usize, &[u8])> = ch_list.iter().map(|&c| (c, &[0u8][..])).collect();
            run_16_plan(&mut raw_findings, order, ch_name, "b1", &plan, check_inv, false);
        }
    }

    // 2. Low-byte Bit 1, b2 (bits 1..0), b4 (bits 3..0), and full low-byte b8 (bits 7..0) on Xy & Yx
    for &order in &[ZstegScanOrder::Xy, ZstegScanOrder::Yx] {
        for &(ch_name, ch_list, _) in &channel_combos {
            if ch_name == "BGR" {
                continue;
            }
            let p_bit1: Vec<(usize, &[u8])> = ch_list.iter().map(|&c| (c, &[1u8][..])).collect();
            run_16_plan(&mut raw_findings, order, ch_name, "b1@bit1", &p_bit1, false, false);

            let p_b2: Vec<(usize, &[u8])> = ch_list.iter().map(|&c| (c, &[1u8, 0][..])).collect();
            run_16_plan(&mut raw_findings, order, ch_name, "b2", &p_b2, false, false);

            let p_b4: Vec<(usize, &[u8])> =
                ch_list.iter().map(|&c| (c, &[3u8, 2, 1, 0][..])).collect();
            run_16_plan(&mut raw_findings, order, ch_name, "b4", &p_b4, false, false);

            let p_b8: Vec<(usize, &[u8])> = ch_list
                .iter()
                .map(|&c| (c, &[7u8, 6, 5, 4, 3, 2, 1, 0][..]))
                .collect();
            run_16_plan(&mut raw_findings, order, ch_name, "b8low", &p_b8, false, true);
        }
    }

    if raw_findings.is_empty() {
        return;
    }

    // Deduplicate & rank best-first
    let mut best_by_key: HashMap<(ZstegPayloadKind, String), DetailedZstegFinding> = HashMap::new();
    for detailed in raw_findings {
        let key = finding_dedup_key(&detailed.finding);
        let new_rank = finding_rank_score(&detailed.finding);
        match best_by_key.get(&key) {
            Some(existing) if finding_rank_score(&existing.finding) >= new_rank => {}
            _ => {
                best_by_key.insert(key, detailed);
            }
        }
    }
    let mut sorted: Vec<DetailedZstegFinding> = best_by_key.into_values().collect();
    sorted.sort_by(|a, b| {
        finding_rank_score(&b.finding)
            .cmp(&finding_rank_score(&a.finding))
            .then_with(|| a.finding.label.cmp(&b.finding.label))
    });

    let mut emitted = 0usize;
    for detail in sorted {
        if emitted >= 4 {
            break;
        }
        let flag_opt = find_flag_substring(detail.finding.preview.as_bytes())
            .map(|(_, fl)| fl)
            .or_else(|| {
                detail
                    .finding
                    .zip_entries
                    .iter()
                    .find_map(|(_, bytes)| find_flag_substring(bytes).map(|(_, fl)| fl))
            });
        if let Some(ref fl) = flag_opt {
            if !dedup.seen_flags.insert(fl.clone()) {
                continue;
            }
        }
        if let Some(ref carved) = detail.finding.carved_bytes {
            let h32 = crc32fast::hash(carved);
            if !dedup.seen_carved_crc.insert(h32) {
                continue;
            }
        }
        let trimmed_preview = detail.finding.preview.trim().to_string();
        if detail.finding.payload_kind == ZstegPayloadKind::ReadableText
            && (dedup.seen_flags.iter().any(|fl| fl.contains(&trimmed_preview))
                || !dedup.seen_previews.insert(trimmed_preview))
        {
            continue;
        }

        let loc = compute_pixel_stego_location(w, h, &detail);
        let (where_zh, where_en) = format_pixel_where(&loc);
        let (method_zh, method_en, tech_spec) = format_pixel_method(&detail);
        let proof_steps = build_native16_proof_steps(ns, decoded, &detail, &loc);

        let openable_png_bytes = match detail.finding.payload_kind {
            ZstegPayloadKind::PngImage => detail
                .finding
                .carved_bytes
                .clone()
                .filter(|b| PngDocument::from_bytes(b).is_ok()),
            ZstegPayloadKind::ZipArchive => detail.finding.zip_entries.iter().find_map(|(_, b)| {
                if b.starts_with(&PNG_SIGNATURE) && PngDocument::from_bytes(b).is_ok() {
                    Some(b.clone())
                } else {
                    None
                }
            }),
            ZstegPayloadKind::GzipArchive => detail
                .finding
                .carved_bytes
                .as_deref()
                .and_then(try_inflate_gzip)
                .and_then(|(inflated, _)| carve_embedded_png(&inflated)),
            ZstegPayloadKind::ZlibStream => detail
                .finding
                .carved_bytes
                .as_deref()
                .and_then(try_inflate_zlib)
                .and_then(|(inflated, _)| carve_embedded_png(&inflated)),
            _ => None,
        };

        let (headline_zh, headline_en, carved_ext) = match detail.finding.payload_kind {
            ZstegPayloadKind::FlagText => (
                "16-bit 低字节藏匿 Flag 文本".to_string(),
                "16-bit Low Byte Hides Flag Text".to_string(),
                Some("txt".to_string()),
            ),
            ZstegPayloadKind::ReadableText => (
                "16-bit 低字节藏匿可读文本".to_string(),
                "16-bit Low Byte Hides Readable Text".to_string(),
                Some("txt".to_string()),
            ),
            ZstegPayloadKind::ZipArchive => {
                if flag_opt.is_some() {
                    (
                        "16-bit 低字节藏匿 ZIP 压缩包 (含 Flag)".to_string(),
                        "16-bit Low Byte Hides ZIP Archive (with Flag)".to_string(),
                        Some("zip".to_string()),
                    )
                } else {
                    (
                        "16-bit 低字节藏匿 ZIP 压缩包".to_string(),
                        "16-bit Low Byte Hides ZIP Archive".to_string(),
                        Some("zip".to_string()),
                    )
                }
            }
            ZstegPayloadKind::PngImage => {
                let dims_suffix = openable_png_bytes
                    .as_deref()
                    .and_then(png_dims_from_bytes)
                    .map(|(pw, ph)| format!(" {pw}×{ph}"))
                    .unwrap_or_default();
                (
                    format!("16-bit 低字节内嵌{dims_suffix} PNG 图片"),
                    format!("16-bit Low Byte Hides{dims_suffix} PNG Image"),
                    Some("png".to_string()),
                )
            }
            ZstegPayloadKind::GzipArchive => (
                "16-bit 低字节藏匿 GZIP 压缩流".to_string(),
                "16-bit Low Byte Hides GZIP Stream".to_string(),
                Some("gz".to_string()),
            ),
            ZstegPayloadKind::Bzip2Archive => (
                "16-bit 低字节藏匿 BZip2 压缩流".to_string(),
                "16-bit Low Byte Hides BZip2 Stream".to_string(),
                Some("bz2".to_string()),
            ),
            ZstegPayloadKind::ZlibStream => (
                "16-bit 低字节藏匿 Zlib 压缩流".to_string(),
                "16-bit Low Byte Hides Zlib Stream".to_string(),
                Some("zlib".to_string()),
            ),
        };

        let copy_text = flag_opt.or_else(|| {
            matches!(
                detail.finding.payload_kind,
                ZstegPayloadKind::FlagText | ZstegPayloadKind::ReadableText
            )
            .then(|| detail.finding.preview.clone())
        });

        let mut confidence = (detail.finding.confidence * 100.0).clamp(0.0, 100.0);
        if detail.finding.payload_kind == ZstegPayloadKind::ZipArchive
            && detail
                .finding
                .zip_entries
                .iter()
                .any(|(_, b)| find_flag_substring(b).is_some())
        {
            confidence = 100.0;
        }

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::PixelBits,
            confidence,
            headline_zh,
            headline_en,
            where_zh,
            where_en,
            method_zh,
            method_en,
            tech_spec,
            explain_zh: "16-bit PNG 每个颜色通道有 65536 级精度，把秘密藏在低字节 (Bit 0..7) 中，人眼和普通 8-bit 看图软件完全察觉不到。".to_string(),
            explain_en: "16-bit PNG stores 65,536 levels per color channel. Hiding data in the low byte (Bits 0..7) is invisible to human eyes and standard 8-bit image viewers.".to_string(),
            preview_text: detail.finding.preview,
            copy_text,
            proof_steps,
            target: DeepSearchTarget::PixelRegion(loc),
            carved_bytes: detail.finding.carved_bytes,
            carved_extension: carved_ext,
            zip_entries: detail.finding.zip_entries,
            openable_png_bytes,
        });
        emitted += 1;
    }
}

fn collect_native_sub8bit_findings(
    ns: &NativeSampleBuffer,
    dedup: &mut PixelDedupState,
    out: &mut Vec<DeepSearchFinding>,
) {
    if ns.bit_depth == 0 || ns.bit_depth >= 8 {
        return;
    }
    if !matches!(ns.color_type, ColorType::Grayscale | ColorType::Indexed) {
        return;
    }
    let w = ns.width as usize;
    let h = ns.height as usize;
    if !native_matches_dims(ns, w, h) {
        return;
    }

    let is_indexed = ns.color_type == ColorType::Indexed;
    let channel_spec = if is_indexed { "PaletteIndex" } else { "Gray" };
    let mut bit_plans: Vec<(&str, &[u8])> = vec![("b1", &[0u8][..])];
    if ns.bit_depth >= 2 {
        bit_plans.push(("b2", &[1u8, 0][..]));
    }
    if ns.bit_depth >= 4 {
        bit_plans.push(("b4", &[3u8, 2, 1, 0][..]));
    }

    const SUB8_ORDERS: [ZstegScanOrder; 3] = [
        ZstegScanOrder::Xy,
        ZstegScanOrder::Yx,
        ZstegScanOrder::YxBottomUp,
    ];

    let mut raw_findings: Vec<DetailedZstegFinding> = Vec::new();
    for &order in &SUB8_ORDERS {
        for &(bit_spec, bits) in &bit_plans {
            let (msb_bytes, lsb_bytes) =
                extract_native_sub8_msb_lsb(ns, order, bits, ZSTEG_PREFIX_BYTES);
            let mut mask = 0u8;
            for &b in bits {
                mask |= 1u8 << b;
            }
            for (msb_first, prefix) in [(true, &msb_bytes), (false, &lsb_bytes)] {
                let spec = ZstegStreamSpec {
                    scan_order: order,
                    channel_spec,
                    bit_spec,
                    msb_first,
                    invert: false,
                };
                let plan_single = [(0usize, bits)];
                if let Some(hit) = evaluate_zsteg_stream(prefix, &spec, || {
                    extract_native_sub8_single(
                        ns,
                        None,
                        order,
                        &plan_single,
                        msb_first,
                        false,
                        ZSTEG_MAX_CARVE_BYTES,
                    )
                }) {
                    raw_findings.push(DetailedZstegFinding {
                        finding: hit.finding,
                        bit_depth: ns.bit_depth,
                        channel_masks: [mask, 0, 0, 0],
                        channel_masks_high: [0; 4],
                        channel_order: [0, 1, 2, 3],
                        channel_count: 1,
                        channel_bits: vec![(0, bits.to_vec())],
                        invert: false,
                        is_palette_index: is_indexed,
                        payload_byte_offset: hit.payload_byte_offset,
                        payload_byte_len: hit.payload_byte_len,
                        payload_sample: hit.payload_sample,
                    });
                }
            }
        }
    }

    if raw_findings.is_empty() {
        return;
    }

    let mut best_by_key: HashMap<(ZstegPayloadKind, String), DetailedZstegFinding> = HashMap::new();
    for detailed in raw_findings {
        let key = finding_dedup_key(&detailed.finding);
        let new_rank = finding_rank_score(&detailed.finding);
        match best_by_key.get(&key) {
            Some(existing) if finding_rank_score(&existing.finding) >= new_rank => {}
            _ => {
                best_by_key.insert(key, detailed);
            }
        }
    }
    let mut sorted: Vec<DetailedZstegFinding> = best_by_key.into_values().collect();
    sorted.sort_by(|a, b| {
        finding_rank_score(&b.finding)
            .cmp(&finding_rank_score(&a.finding))
            .then_with(|| a.finding.label.cmp(&b.finding.label))
    });

    let mut emitted = 0usize;
    for detail in sorted {
        if emitted >= 3 {
            break;
        }
        let flag_opt = find_flag_substring(detail.finding.preview.as_bytes())
            .map(|(_, fl)| fl)
            .or_else(|| {
                detail
                    .finding
                    .zip_entries
                    .iter()
                    .find_map(|(_, bytes)| find_flag_substring(bytes).map(|(_, fl)| fl))
            });
        if let Some(ref fl) = flag_opt {
            if !dedup.seen_flags.insert(fl.clone()) {
                continue;
            }
        }
        if let Some(ref carved) = detail.finding.carved_bytes {
            let h32 = crc32fast::hash(carved);
            if !dedup.seen_carved_crc.insert(h32) {
                continue;
            }
        }
        let trimmed_preview = detail.finding.preview.trim().to_string();
        if detail.finding.payload_kind == ZstegPayloadKind::ReadableText
            && (dedup.seen_flags.iter().any(|fl| fl.contains(&trimmed_preview))
                || !dedup.seen_previews.insert(trimmed_preview))
        {
            continue;
        }

        let loc = compute_pixel_stego_location(w, h, &detail);
        let (where_zh, where_en) = format_pixel_where(&loc);
        let (method_zh, method_en, tech_spec) = format_pixel_method(&detail);
        let proof_steps = build_native_sub8_proof_steps(ns, &detail, &loc);
        let bd = ns.bit_depth;

        let openable_png_bytes = match detail.finding.payload_kind {
            ZstegPayloadKind::PngImage => detail
                .finding
                .carved_bytes
                .clone()
                .filter(|b| PngDocument::from_bytes(b).is_ok()),
            ZstegPayloadKind::ZipArchive => detail.finding.zip_entries.iter().find_map(|(_, b)| {
                if b.starts_with(&PNG_SIGNATURE) && PngDocument::from_bytes(b).is_ok() {
                    Some(b.clone())
                } else {
                    None
                }
            }),
            _ => None,
        };

        let (headline_zh, headline_en, carved_ext) = match detail.finding.payload_kind {
            ZstegPayloadKind::FlagText => (
                format!("{bd}-bit 原生像素位藏匿 Flag 文本"),
                format!("{bd}-bit Native Pixel Bits Hide Flag Text"),
                Some("txt".to_string()),
            ),
            ZstegPayloadKind::ReadableText => (
                format!("{bd}-bit 原生像素位藏匿可读文本"),
                format!("{bd}-bit Native Pixel Bits Hide Readable Text"),
                Some("txt".to_string()),
            ),
            ZstegPayloadKind::ZipArchive => (
                format!("{bd}-bit 原生像素位藏匿 ZIP 压缩包"),
                format!("{bd}-bit Native Pixel Bits Hide ZIP Archive"),
                Some("zip".to_string()),
            ),
            ZstegPayloadKind::PngImage => (
                format!("{bd}-bit 原生像素位内嵌 PNG 图片"),
                format!("{bd}-bit Native Pixel Bits Hide PNG Image"),
                Some("png".to_string()),
            ),
            ZstegPayloadKind::GzipArchive => (
                format!("{bd}-bit 原生像素位藏匿 GZIP 压缩流"),
                format!("{bd}-bit Native Pixel Bits Hide GZIP Stream"),
                Some("gz".to_string()),
            ),
            ZstegPayloadKind::Bzip2Archive => (
                format!("{bd}-bit 原生像素位藏匿 BZip2 压缩流"),
                format!("{bd}-bit Native Pixel Bits Hide BZip2 Stream"),
                Some("bz2".to_string()),
            ),
            ZstegPayloadKind::ZlibStream => (
                format!("{bd}-bit 原生像素位藏匿 Zlib 压缩流"),
                format!("{bd}-bit Native Pixel Bits Hide Zlib Stream"),
                Some("zlib".to_string()),
            ),
        };

        let (explain_zh, explain_en) = if is_indexed {
            (
                format!("{bd}-bit 索引色 PNG 每个像素仅占 {bd} 位调色板编号，把编号的低位替换成 0/1 比特流即可在有限色表中隐蔽藏匿数据。"),
                format!("A {bd}-bit indexed PNG stores a {bd}-bit palette index per pixel; replacing its low bits hides a payload bitstream within the palette table."),
            )
        } else {
            (
                format!("{bd}-bit 灰度 PNG 直接按 {bd} 位原始亮度采样存储像素，从原始位平面依次抽取低位比特即可还原隐藏数据。"),
                format!("A {bd}-bit grayscale PNG stores raw {bd}-bit sample values per pixel; extracting low bits from the native sample plane recovers the hidden stream."),
            )
        };

        let copy_text = flag_opt.or_else(|| {
            matches!(
                detail.finding.payload_kind,
                ZstegPayloadKind::FlagText | ZstegPayloadKind::ReadableText
            )
            .then(|| detail.finding.preview.clone())
        });

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::PixelBits,
            confidence: (detail.finding.confidence * 100.0).clamp(0.0, 100.0),
            headline_zh,
            headline_en,
            where_zh,
            where_en,
            method_zh,
            method_en,
            tech_spec,
            explain_zh,
            explain_en,
            preview_text: detail.finding.preview,
            copy_text,
            proof_steps,
            target: DeepSearchTarget::PixelRegion(loc),
            carved_bytes: detail.finding.carved_bytes,
            carved_extension: carved_ext,
            zip_entries: detail.finding.zip_entries,
            openable_png_bytes,
        });
        emitted += 1;
    }
}

fn collect_scanline_padding_findings(
    doc: &PngDocument,
    chunk_offsets: &[usize],
    out: &mut Vec<DeepSearchFinding>,
) {
    let Some(ihdr) = doc.parse_ihdr() else {
        return;
    };
    if ihdr.bit_depth == 0 || ihdr.bit_depth >= 8 {
        return;
    }
    let Ok(rep) = inspect_scanlines(doc) else {
        return;
    };
    if rep.nonzero_padding_rows == 0 {
        return;
    }

    let rows_with_padding = rep.rows.iter().filter(|r| r.padding_bit_count > 0).count();
    let mut distinct_pad_counts: Vec<u8> = rep
        .rows
        .iter()
        .filter(|r| r.padding_bit_count > 0)
        .map(|r| r.padding_bit_count)
        .collect();
    distinct_pad_counts.sort_unstable();
    distinct_pad_counts.dedup();
    let pad_bits_desc_zh = if distinct_pad_counts.len() == 1 {
        format!("{} 位", distinct_pad_counts[0])
    } else {
        distinct_pad_counts
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join("/")
            + " 位"
    };
    let pad_bits_desc_en = if distinct_pad_counts.len() == 1 {
        format!("{} bit(s)", distinct_pad_counts[0])
    } else {
        distinct_pad_counts
            .iter()
            .map(u8::to_string)
            .collect::<Vec<_>>()
            .join("/")
            + " bits"
    };

    // Check MSB-first preview from ScanlineReport, plus LSB-first fallback if MSB preview is empty
    let mut decoded_text = rep.padding_ascii_preview.clone();
    let mut packed_bytes = rep.padding_bitstream_bytes.clone();
    let mut bit_order_zh = "MSB 顺序";
    let mut bit_order_en = "MSB-first";

    if decoded_text.is_empty() {
        let mut pad_bits_all = Vec::new();
        for row in &rep.rows {
            if row.padding_bit_count > 0 {
                for shift in (0..row.padding_bit_count).rev() {
                    pad_bits_all.push((row.trailing_padding_bits >> shift) & 1);
                }
            }
        }
        let lsb_bytes = pack_bits_lsb_first(&pad_bits_all);
        let lsb_analysis = analyze_lsb_bytes(&lsb_bytes);
        if lsb_analysis.suspicious && !lsb_analysis.best_run.is_empty() {
            decoded_text = lsb_analysis.best_run;
            packed_bytes = lsb_bytes;
            bit_order_zh = "LSB 顺序";
            bit_order_en = "LSB-first";
        }
    }

    let flag_opt = find_flag_substring(decoded_text.as_bytes())
        .or_else(|| find_flag_substring(&packed_bytes))
        .map(|(_, fl)| fl);

    let zip_entries = if packed_bytes.starts_with(b"PK\x03\x04") {
        parse_zip_archive(&packed_bytes).0
    } else {
        Vec::new()
    };
    let openable_png_bytes = carve_embedded_png(&packed_bytes)
        .filter(|b| PngDocument::from_bytes(b).is_ok());

    let idat_indices: Vec<usize> = doc
        .chunks
        .iter()
        .enumerate()
        .filter(|(_, c)| c.chunk_type == crate::types::ChunkType::IDAT)
        .map(|(idx, _)| idx)
        .collect();
    let first_idat_offset = idat_indices
        .first()
        .and_then(|&i| chunk_offsets.get(i).copied());

    // Build concrete row-by-row proof steps (up to 4 non-zero padding rows + 1 summary step)
    let mut proof_steps: Vec<StegoProofStep> = Vec::new();
    for row in rep
        .rows
        .iter()
        .filter(|r| r.padding_bit_count > 0 && r.trailing_padding_bits != 0)
        .take(4)
    {
        let last_byte = row.unfiltered_bytes.last().copied().unwrap_or(0);
        let pad_cnt = row.padding_bit_count as usize;
        let pad_val = row.trailing_padding_bits;
        let pad_bits_str = format!("{pad_val:0width$b}", width = pad_cnt);
        let byte_bits_str = format!("{last_byte:08b}");
        let row_label_zh = match row.pass {
            Some(p) => format!("Pass {p} 第 {} 行 (总行 #{})", row.pass_row + 1, row.row_index + 1),
            None => format!("第 {} 行 (y={})", row.pass_row + 1, row.pass_row),
        };
        let row_label_en = match row.pass {
            Some(p) => format!("Pass {p} Row #{} (scanline #{})", row.pass_row + 1, row.row_index + 1),
            None => format!("Row #{} (y={})", row.pass_row + 1, row.pass_row),
        };
        proof_steps.push(StegoProofStep {
            title_zh: format!("{row_label_zh} · 尾字节 0x{last_byte:02X} → 填充位 {pad_bits_str}"),
            title_en: format!("{row_label_en} · Tail byte 0x{last_byte:02X} → pad {pad_bits_str}"),
            detail_zh: format!(
                "未滤波扫描行尾字节 0x{last_byte:02X} ({byte_bits_str}) 的低 {pad_cnt} 位本应为 0，实测为 {pad_bits_str} (0x{pad_val:X})"
            ),
            detail_en: format!(
                "Unfiltered scanline tail byte 0x{last_byte:02X} ({byte_bits_str}) low {pad_cnt} padding bit(s) should be 0, found {pad_bits_str} (0x{pad_val:X})"
            ),
            bit_samples: Vec::new(),
            assembled_bits: Some(pad_bits_str.clone()),
            result_byte_hex: Some(format!("0x{last_byte:02X}")),
            result_char: Some(format!("pad={pad_bits_str}")),
        });
    }

    if !packed_bytes.is_empty() {
        let hex_short = format_hex_short(&packed_bytes, 16);
        let summary_char = flag_opt
            .clone()
            .or_else(|| (!decoded_text.is_empty()).then(|| decoded_text.chars().take(24).collect()));
        let detail_zh = if !decoded_text.is_empty() {
            format!(
                "按{bit_order_zh}拼接全部填充位共 {} 字节 [{hex_short}] → {}",
                packed_bytes.len(),
                decoded_text
            )
        } else {
            format!(
                "按{bit_order_zh}拼接全部填充位共 {} 字节 [{hex_short}]",
                packed_bytes.len()
            )
        };
        let detail_en = if !decoded_text.is_empty() {
            format!(
                "Concatenating all padding bits ({bit_order_en}) yields {} bytes [{hex_short}] → {}",
                packed_bytes.len(),
                decoded_text
            )
        } else {
            format!(
                "Concatenating all padding bits ({bit_order_en}) yields {} bytes [{hex_short}]",
                packed_bytes.len()
            )
        };
        proof_steps.push(StegoProofStep {
            title_zh: format!("汇总 · 拼接 {} 条非零行尾填充位", rep.nonzero_padding_rows),
            title_en: format!("Summary · Pack {} non-zero padding rows", rep.nonzero_padding_rows),
            detail_zh,
            detail_en,
            bit_samples: Vec::new(),
            assembled_bits: None,
            result_byte_hex: Some(format_hex_short(&packed_bytes, 4)),
            result_char: summary_char,
        });
    }

    let preview_text = if let Some(ref fl) = flag_opt {
        fl.clone()
    } else if !decoded_text.is_empty() {
        decoded_text.clone()
    } else {
        format!("Hex: {}", format_hex_short(&packed_bytes, 32))
    };

    let copy_text = flag_opt
        .clone()
        .or_else(|| (!decoded_text.is_empty()).then(|| decoded_text.clone()));

    let confidence = if flag_opt.is_some() {
        98.0
    } else if !decoded_text.is_empty() || openable_png_bytes.is_some() || !zip_entries.is_empty() {
        93.0
    } else {
        86.0
    };

    let carved_extension = if openable_png_bytes.is_some() {
        Some("png".to_string())
    } else if !zip_entries.is_empty() {
        Some("zip".to_string())
    } else if !decoded_text.is_empty() {
        Some("txt".to_string())
    } else {
        Some("bin".to_string())
    };

    out.push(DeepSearchFinding {
        id: 0,
        category: DeepSearchCategory::PixelBits,
        confidence,
        headline_zh: "非 8-bit 扫描行尾填充位藏匿数据".to_string(),
        headline_en: "Sub-8-bit Scanline Trailing Padding Bits Hide Data".to_string(),
        where_zh: format!(
            "共 {} / {} 条 {}-bit 扫描行尾含非零填充位（每行 {} 未使用尾位）",
            rep.nonzero_padding_rows, rows_with_padding, rep.bit_depth, pad_bits_desc_zh
        ),
        where_en: format!(
            "{} / {} {}-bit scanlines have non-zero trailing padding ({} unused/row)",
            rep.nonzero_padding_rows, rows_with_padding, rep.bit_depth, pad_bits_desc_en
        ),
        method_zh: format!(
            "{}-bit 扫描行每行末尾 {} 填充区（{bit_order_zh}拼接）",
            rep.bit_depth, pad_bits_desc_zh
        ),
        method_en: format!(
            "{}-bit scanline trailing {} padding region ({bit_order_en})",
            rep.bit_depth, pad_bits_desc_en
        ),
        tech_spec: format!(
            "{}-bit Scanline Padding · {} rows · {} B",
            rep.bit_depth,
            rep.nonzero_padding_rows,
            packed_bytes.len()
        ),
        explain_zh: "在 1/2/4-bit PNG 中，每条扫描行最后一个字节里未填满像素的低位属于填充位，规范要求置 0 且看图软件会直接忽略它们，因此把秘密写进这些尾位不会改变任何可见像素。".to_string(),
        explain_en: "In 1/2/4-bit PNGs, unused low bits at the end of each scanline's final byte are padding bits ignored by image viewers, allowing hidden data without altering any visible pixel.".to_string(),
        preview_text,
        copy_text,
        proof_steps,
        target: DeepSearchTarget::ChunkStructure {
            chunk_indices: idat_indices,
            highlight_label_zh: format!("扫描行尾填充位 ({} 行)", rep.nonzero_padding_rows),
            highlight_label_en: format!("Scanline Padding Bits ({} rows)", rep.nonzero_padding_rows),
            file_offset: first_idat_offset,
            byte_len: packed_bytes.len(),
            preview_png_bytes: openable_png_bytes.clone(),
        },
        carved_bytes: (!packed_bytes.is_empty()).then_some(packed_bytes),
        carved_extension,
        zip_entries,
        openable_png_bytes,
    });
}

fn collect_pixel_bits_findings(
    doc: &PngDocument,
    buf: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    dedup: &mut PixelDedupState,
    out: &mut Vec<DeepSearchFinding>,
) {
    let Some((w, h)) = effective_dims(buf) else {
        return;
    };

    // Recover palette indices for indexed PNGs (preferring native samples to avoid re-decoding)
    let palette_indices = if let Some(ns) = native.filter(|n| {
        n.color_type == ColorType::Indexed && native_matches_dims(n, w, h)
    }) {
        Some(ns.samples.iter().take(w * h).map(|&v| v as u8).collect::<Vec<u8>>())
    } else if doc
        .parse_ihdr()
        .is_some_and(|ih| ih.color_type == ColorType::Indexed)
        && (w as u64).saturating_mul(h as u64) <= 4_000_000
    {
        decode_document(doc, &PreviewOptions::default())
            .ok()
            .and_then(|d| d.palette_indices)
    } else {
        None
    };

    let detailed_hits = scan_zsteg_deep_detailed(buf, palette_indices.as_deref());
    if detailed_hits.is_empty() {
        return;
    }

    let mut emitted_pixel = 0usize;

    for detail in detailed_hits {
        if emitted_pixel >= 6 {
            break;
        }

        let flag_opt = find_flag_substring(detail.finding.preview.as_bytes())
            .map(|(_, fl)| fl)
            .or_else(|| {
                detail
                    .finding
                    .zip_entries
                    .iter()
                    .find_map(|(_, bytes)| find_flag_substring(bytes).map(|(_, fl)| fl))
            });

        // Deduplicate near-identical pixel hits sharing the same flag or carved binary hash
        if let Some(ref fl) = flag_opt {
            if !dedup.seen_flags.insert(fl.clone()) {
                continue;
            }
        }
        if let Some(ref carved) = detail.finding.carved_bytes {
            let h32 = crc32fast::hash(carved);
            if !dedup.seen_carved_crc.insert(h32) {
                continue;
            }
        }
        // If we already found a high-confidence flag, skip weaker ReadableText fragments that are substrings of it
        let trimmed_preview = detail.finding.preview.trim().to_string();
        if detail.finding.payload_kind == ZstegPayloadKind::ReadableText
            && (dedup
                .seen_flags
                .iter()
                .any(|fl| fl.contains(&trimmed_preview))
                || !dedup.seen_previews.insert(trimmed_preview))
        {
            continue;
        }

        let loc = compute_pixel_stego_location(w, h, &detail);
        let (where_zh, where_en) = format_pixel_where(&loc);
        let (method_zh, method_en, tech_spec) = format_pixel_method(&detail);
        let proof_steps = build_pixel_proof_steps(buf, palette_indices.as_deref(), &detail, &loc);

        // Determine openable PNG (direct PNG, or inside ZIP/GZIP/Zlib)
        let openable_png_bytes = match detail.finding.payload_kind {
            ZstegPayloadKind::PngImage => detail
                .finding
                .carved_bytes
                .clone()
                .filter(|b| PngDocument::from_bytes(b).is_ok()),
            ZstegPayloadKind::ZipArchive => detail.finding.zip_entries.iter().find_map(|(_, b)| {
                if b.starts_with(&PNG_SIGNATURE) && PngDocument::from_bytes(b).is_ok() {
                    Some(b.clone())
                } else {
                    None
                }
            }),
            ZstegPayloadKind::GzipArchive => detail
                .finding
                .carved_bytes
                .as_deref()
                .and_then(try_inflate_gzip)
                .and_then(|(inflated, _)| carve_embedded_png(&inflated)),
            ZstegPayloadKind::ZlibStream => detail
                .finding
                .carved_bytes
                .as_deref()
                .and_then(try_inflate_zlib)
                .and_then(|(inflated, _)| carve_embedded_png(&inflated)),
            _ => None,
        };

        let (headline_zh, headline_en, carved_ext) = match detail.finding.payload_kind {
            ZstegPayloadKind::FlagText => (
                "像素低位藏匿 Flag 文本".to_string(),
                "Pixel Bits Hide Flag Text".to_string(),
                Some("txt".to_string()),
            ),
            ZstegPayloadKind::ReadableText => (
                "像素低位藏匿可读文本".to_string(),
                "Pixel Bits Hide Readable Text".to_string(),
                Some("txt".to_string()),
            ),
            ZstegPayloadKind::ZipArchive => {
                if flag_opt.is_some() {
                    (
                        "像素低位藏匿 ZIP 压缩包 (含 Flag)".to_string(),
                        "Pixel Bits Hide ZIP Archive (with Flag)".to_string(),
                        Some("zip".to_string()),
                    )
                } else {
                    (
                        "像素低位藏匿 ZIP 压缩包".to_string(),
                        "Pixel Bits Hide ZIP Archive".to_string(),
                        Some("zip".to_string()),
                    )
                }
            }
            ZstegPayloadKind::PngImage => {
                let dims_suffix = openable_png_bytes
                    .as_deref()
                    .and_then(png_dims_from_bytes)
                    .map(|(pw, ph)| format!(" {pw}×{ph}"))
                    .unwrap_or_default();
                (
                    format!("像素低位内嵌{dims_suffix} PNG 图片"),
                    format!("Pixel Bits Hide{dims_suffix} PNG Image"),
                    Some("png".to_string()),
                )
            }
            ZstegPayloadKind::GzipArchive => (
                "像素低位藏匿 GZIP 压缩流".to_string(),
                "Pixel Bits Hide GZIP Stream".to_string(),
                Some("gz".to_string()),
            ),
            ZstegPayloadKind::Bzip2Archive => (
                "像素低位藏匿 BZip2 压缩流".to_string(),
                "Pixel Bits Hide BZip2 Stream".to_string(),
                Some("bz2".to_string()),
            ),
            ZstegPayloadKind::ZlibStream => (
                "像素低位藏匿 Zlib 压缩流".to_string(),
                "Pixel Bits Hide Zlib Stream".to_string(),
                Some("zlib".to_string()),
            ),
        };

        let explain_zh = if detail.is_palette_index {
            "索引图每个像素存的是调色板编号，把编号的最低位替换成 0/1 比特流，搭配相近颜色的调色板项就能肉眼无感地藏匿数据。".to_string()
        } else if detail.channel_masks.iter().any(|&m| m != 0 && m != 1) {
            "把隐藏数据的二进制位拆散写进像素颜色通道的特定比特位中（微小数值变化人眼难以分辨），按对应通道与位掩码顺序重新抽取即可完整还原。".to_string()
        } else {
            "每个像素颜色通道的最低位 (Bit 0) 只会令亮度变化 ±1（满分 255），人眼几乎完全看不出差别，但把这些 0/1 串起来就能藏进文字甚至完整文件。".to_string()
        };
        let explain_en = if detail.is_palette_index {
            "Indexed PNG pixels store palette numbers; replacing their low bits with a payload bitstream hides data invisibly when nearby palette colors match.".to_string()
        } else if detail.channel_masks.iter().any(|&m| m != 0 && m != 1) {
            "Payload bits are scattered into specific bit positions of pixel color channels; re-extracting those exact masks and scan order reconstructs the hidden data.".to_string()
        } else {
            "Flipping the least-significant bit (Bit 0) shifts a channel by only ±1 out of 255 — invisible to the human eye — yet concatenating those bits can store text or entire files.".to_string()
        };

        let copy_text = flag_opt.or_else(|| {
            matches!(
                detail.finding.payload_kind,
                ZstegPayloadKind::FlagText | ZstegPayloadKind::ReadableText
            )
            .then(|| detail.finding.preview.clone())
        });

        let mut confidence = (detail.finding.confidence * 100.0).clamp(0.0, 100.0);
        if detail.finding.payload_kind == ZstegPayloadKind::ZipArchive
            && detail
                .finding
                .zip_entries
                .iter()
                .any(|(_, b)| find_flag_substring(b).is_some())
        {
            confidence = 100.0;
        }

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::PixelBits,
            confidence,
            headline_zh,
            headline_en,
            where_zh,
            where_en,
            method_zh,
            method_en,
            tech_spec,
            explain_zh,
            explain_en,
            preview_text: detail.finding.preview,
            copy_text,
            proof_steps,
            target: DeepSearchTarget::PixelRegion(loc),
            carved_bytes: detail.finding.carved_bytes,
            carved_extension: carved_ext,
            zip_entries: detail.finding.zip_entries,
            openable_png_bytes,
        });
        emitted_pixel += 1;
    }
}

fn parse_pixel_buffer_layout_meta(source_zh: &str, source_en: &str) -> (String, String, bool, bool) {
    let extract_paren = |s: &str| -> String {
        if let Some(open) = s.find('(') {
            if let Some(close) = s.rfind(')') {
                if close > open {
                    return s[open + 1..close].to_string();
                }
            }
        }
        s.to_string()
    };
    let layout_zh = extract_paren(source_zh);
    let layout_en = extract_paren(source_en);
    let bottom_up = layout_en.contains("bottom-up");
    let pad4 = layout_en.contains("padded");
    (layout_zh, layout_en, bottom_up, pad4)
}

fn compute_pixel_buffer_bbox(
    w: usize,
    h: usize,
    bottom_up: bool,
    pad4: bool,
    byte_offset: usize,
    byte_len: usize,
) -> (u32, u32, u32, u32) {
    if w == 0 || h == 0 {
        return (0, 0, 0, 0);
    }
    let row_bytes = w.saturating_mul(3);
    let pad = if pad4 {
        (4 - (row_bytes % 4)) % 4
    } else {
        0
    };
    let stride = (row_bytes + pad).max(1);
    let start_b = byte_offset;
    let end_b = byte_offset.saturating_add(byte_len.saturating_sub(1));

    let start_row_i = (start_b / stride).min(h - 1);
    let end_row_i = (end_b / stride).min(h - 1);
    let start_x = ((start_b % stride) / 3).min(w - 1);
    let end_x = ((end_b % stride) / 3).min(w - 1);

    let sy = if bottom_up { h - 1 - start_row_i } else { start_row_i };
    let ey = if bottom_up { h - 1 - end_row_i } else { end_row_i };
    let min_y = sy.min(ey) as u32;
    let max_y = sy.max(ey) as u32;
    let (min_x, max_x) = if start_row_i == end_row_i {
        (start_x.min(end_x) as u32, start_x.max(end_x) as u32)
    } else {
        (0, (w - 1) as u32)
    };
    (min_x, min_y, max_x, max_y)
}

fn collect_pixel_buffer_findings(buf: &RgbaImageBuffer, out: &mut Vec<DeepSearchFinding>) {
    let Some((w, h)) = effective_dims(buf) else {
        return;
    };
    let carved = carve_pixel_buffer_signatures(buf);
    if carved.is_empty() {
        return;
    }

    for art in carved.into_iter().take(6) {
        let (layout_zh, layout_en, bottom_up, pad4) =
            parse_pixel_buffer_layout_meta(&art.source_zh, &art.source_en);
        let bbox = compute_pixel_buffer_bbox(w, h, bottom_up, pad4, art.offset, art.byte_len);
        let png_dims = art.openable_png.as_deref().and_then(png_dims_from_bytes);
        let art_flag = find_flag_substring(art.preview.as_bytes())
            .or_else(|| find_flag_substring(&art.data))
            .map(|(_, fl)| fl);

        let zip_entries = if art.kind == CarvedKind::ZipArchive {
            parse_zip_archive(&art.data).0
        } else {
            Vec::new()
        };

        let (headline_zh, headline_en, confidence) = match (png_dims, art_flag.is_some()) {
            (Some((pw, ph)), _) => (
                format!("像素缓冲区藏匿 {pw}×{ph} 隐藏图片 ({})", art.kind.label_zh()),
                format!("Pixel Buffer Hides {pw}×{ph} Image ({})", art.kind.label_en()),
                98.0,
            ),
            (_, true) => (
                "像素缓冲区藏匿 Flag 文本".to_string(),
                "Pixel Buffer Hides Flag Text".to_string(),
                97.0,
            ),
            _ => (
                format!("像素缓冲区发现{}", art.kind.label_zh()),
                format!("Pixel Buffer Contains {}", art.kind.label_en()),
                92.0,
            ),
        };

        let magic_hex = format_hex_short(&art.data, 8);
        let proof_steps = vec![
            StegoProofStep {
                title_zh: format!("步骤 1 · 按「{layout_zh}」展开像素字节"),
                title_en: format!("Step 1 · Flatten pixels as {layout_en}"),
                detail_zh: format!(
                    "将解码像素按 {layout_zh} 顺序读取，在画面第 {}~{} 行区域（缓冲偏移 +{}）发现完整文件头",
                    bbox.1 + 1,
                    bbox.3 + 1,
                    art.offset
                ),
                detail_en: format!(
                    "Reading pixels in {layout_en} order locates a file header in rows {}–{} (buffer offset +{})",
                    bbox.1 + 1,
                    bbox.3 + 1,
                    art.offset
                ),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: None,
                result_char: Some(format!("Y:{}..{}", bbox.1, bbox.3)),
            },
            StegoProofStep {
                title_zh: format!("步骤 2 · 头部魔数验证 ({})", art.kind.label_zh()),
                title_en: format!("Step 2 · Verify header magic ({})", art.kind.label_en()),
                detail_zh: format!("原始像素字节构成头部 [{magic_hex}]，总长 {}", format_size_human(art.byte_len)),
                detail_en: format!("Raw pixel bytes form header [{magic_hex}], length {}", format_size_human(art.byte_len)),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: Some(format_hex_short(&art.data, 4)),
                result_char: Some(art.kind.extension().to_ascii_uppercase()),
            },
            StegoProofStep {
                title_zh: "步骤 3 · 提取还原结果".to_string(),
                title_en: "Step 3 · Extracted artifact".to_string(),
                detail_zh: art.preview.clone(),
                detail_en: art.preview.clone(),
                bit_samples: Vec::new(),
                assembled_bits: None,
                result_byte_hex: None,
                result_char: png_dims
                    .map(|(pw, ph)| format!("{pw}×{ph} PNG"))
                    .or_else(|| art_flag.clone()),
            },
        ];

        out.push(DeepSearchFinding {
            id: 0,
            category: DeepSearchCategory::PixelBufferFile,
            confidence,
            headline_zh,
            headline_en,
            where_zh: format!(
                "画面第 {}~{} 行像素区 ({},{}) → ({},{})，共 {}",
                bbox.1 + 1,
                bbox.3 + 1,
                bbox.0,
                bbox.1,
                bbox.2,
                bbox.3,
                format_size_human(art.byte_len)
            ),
            where_en: format!(
                "Image rows {}–{} ({},{}) → ({},{}), {}",
                bbox.1 + 1,
                bbox.3 + 1,
                bbox.0,
                bbox.1,
                bbox.2,
                bbox.3,
                format_size_human(art.byte_len)
            ),
            method_zh: format!("像素按 {layout_zh} 原始字节序直嵌 {}", art.kind.label_zh()),
            method_en: format!("Raw {layout_en} pixel bytes embed {}", art.kind.label_en()),
            tech_spec: format!(
                "{layout_en} · +{} · {}",
                art.offset,
                art.kind.extension().to_ascii_uppercase()
            ),
            explain_zh: "将隐藏文件的原始字节直接当作 RGB/BGR 像素颜色写进图像（常见于 24 位 BMP 转 PNG），画面上呈现噪点或色块，按对应像素顺序还原即可直接提取原文件。".to_string(),
            explain_en: "Raw file bytes are written verbatim as RGB/BGR pixel color bytes (common in 24-bit BMP-to-PNG challenges). Re-ordering the pixel buffer recovers the embedded file cleanly.".to_string(),
            preview_text: art.preview,
            copy_text: art_flag,
            proof_steps,
            target: DeepSearchTarget::PixelBufferCarved {
                layout_zh,
                layout_en,
                bbox,
                preview_png_bytes: art.openable_png.clone(),
            },
            carved_bytes: Some(art.data),
            carved_extension: Some(art.kind.extension().to_string()),
            zip_entries,
            openable_png_bytes: art.openable_png,
        });
    }
}

fn deep_finding_priority_tier(f: &DeepSearchFinding) -> u8 {
    let has_flag = f
        .copy_text
        .as_deref()
        .is_some_and(|s| find_flag_substring(s.as_bytes()).is_some());
    if has_flag {
        5
    } else if f.openable_png_bytes.is_some() || !f.zip_entries.is_empty() {
        4
    } else if matches!(f.category, DeepSearchCategory::ApngStego) {
        3
    } else if f.carved_bytes.is_some() {
        2
    } else {
        1
    }
}

/// Runs the unified **深度搜索 (Deep Search)** steganography engine across all forensic axes,
/// including full native 1/2/4/8/16-bit depth inspection:
/// 1. Chunk metadata side-channels (`IDAT` lengths, `IDAT` CRC-32 bytes, `IDAT` CRC validity bits)
/// 2. Unused post-zlib `IDAT` streams & non-empty `IEND` pointers/payloads
/// 3. `IEND` trailing appended data
/// 4. APNG animation forensics (flash frames, `fcTL` delay text/bits, `(x, y)` coordinate scatter)
/// 5. 1/2/4-bit scanline trailing padding-bit steganography (via [`inspect_scanlines`])
/// 6. Native 16-bit low-byte (`Bit 0..7`) & 1/2/4-bit native sample LSB search (when `native` is `Some`)
/// 7. Deep 8-bit pixel bit-plane / LSB / sparse-bitmask / palette-index & pixel-buffer carving (when `decoded` is `Some`)
///
/// Deduplicates overlapping hits, ranks high-confidence flags and carved artifacts first,
/// assigns stable 1-based finding IDs, and builds concrete real-image `StegoProofStep` walkthroughs.
pub fn run_deep_search_native(
    doc: &PngDocument,
    decoded: Option<&RgbaImageBuffer>,
    native: Option<&NativeSampleBuffer>,
) -> DeepSearchReport {
    let mut findings: Vec<DeepSearchFinding> = Vec::new();
    let mut unused_idat_stride_noise: Vec<(usize, String)> = Vec::new();
    let chunk_offsets = compute_chunk_file_offsets(doc);
    let mut pixel_dedup = PixelDedupState::new();

    // 1. Chunk metadata side-channels (misc42, misc43, misc44)
    collect_chunk_side_channel_findings(doc, &chunk_offsets, &mut findings);

    // 2. Unused IDAT post-zlib streams & non-empty IEND (misc12, misc13, misc16, misc17)
    collect_unused_idat_findings(doc, &chunk_offsets, &mut findings, &mut unused_idat_stride_noise);

    // 3. IEND trailing appended data (forensics_lab, polyglot ZIP/PNG)
    collect_iend_trailing_findings(doc, &mut findings);

    // 4. APNG animation stego (misc38, misc40, misc47)
    collect_apng_findings(doc, &mut findings);

    // 5. Sub-8-bit (1/2/4-bit) scanline trailing padding-bit stego
    collect_scanline_padding_findings(doc, &chunk_offsets, &mut findings);

    // 6. Native 16-bit low-byte & 1/2/4-bit native sample LSB stego
    if let Some(ns) = native {
        if ns.bit_depth == 16 {
            collect_native_16bit_findings(ns, decoded, &mut pixel_dedup, &mut findings);
        } else if ns.bit_depth < 8 {
            collect_native_sub8bit_findings(ns, &mut pixel_dedup, &mut findings);
        }
    }

    // 7. 8-bit pixel-domain bit-plane/LSB & raw pixel-buffer carving (misc45, misc53-56)
    if let Some(buf) = decoded {
        collect_pixel_bits_findings(doc, buf, native, &mut pixel_dedup, &mut findings);
        collect_pixel_buffer_findings(buf, &mut findings);
    }

    // Sort best-first by confidence descending, then priority tier, then headline
    findings.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| deep_finding_priority_tier(b).cmp(&deep_finding_priority_tier(a)))
            .then_with(|| a.headline_en.cmp(&b.headline_en))
    });

    // Assign stable 1-based IDs
    for (idx, finding) in findings.iter_mut().enumerate() {
        finding.id = (idx + 1) as u64;
    }

    let (scanned_axes_zh, scanned_axes_en) = if let Some(ns) = native.filter(|n| n.bit_depth != 8) {
        (
            format!(
                "已扫描 {}-bit 原生位平面、扫描行尾填充位、像素缓冲区、PNG 数据块侧信道、未使用 IDAT、文件尾与 APNG 帧特征",
                ns.bit_depth
            ),
            format!(
                "Scanned {}-bit native bit-planes, scanline padding bits, pixel buffers, PNG chunk side-channels, unused IDAT, EOF trailer & APNG headers",
                ns.bit_depth
            ),
        )
    } else if decoded.is_some() {
        (
            "已扫描像素位平面、扫描行尾填充位、像素缓冲区、PNG 数据块侧信道、未使用 IDAT、文件尾与 APNG 帧特征"
                .to_string(),
            "Scanned pixel bit-planes, scanline padding bits, pixel buffers, PNG chunk side-channels, unused IDAT, EOF trailer & APNG headers"
                .to_string(),
        )
    } else {
        (
            "已扫描 PNG 数据块侧信道、扫描行尾填充位、未使用 IDAT、文件尾与 APNG 帧特征（像素解码不可用）"
                .to_string(),
            "Scanned PNG chunk side-channels, scanline padding bits, unused IDAT, EOF trailer & APNG headers (pixel decode unavailable)"
                .to_string(),
        )
    };

    DeepSearchReport {
        findings,
        scanned_axes_zh,
        scanned_axes_en,
        unused_idat_stride_noise,
    }
}

/// Runs the unified **深度搜索 (Deep Search)** steganography engine (backward-compatible wrapper
/// delegating to [`run_deep_search_native`] with `native = None`).
pub fn run_deep_search(
    doc: &PngDocument,
    decoded: Option<&RgbaImageBuffer>,
) -> DeepSearchReport {
    run_deep_search_native(doc, decoded, None)
}

/// Renders an in-image spotlight overlay for a discovered [`PixelStegoLocation`] with native
/// bit-depth support (so `BitPlaneXray` renders exact 16-bit low-byte or 1/2/4-bit bit planes
/// when `native` is supplied).
pub fn render_stego_spotlight_overlay_native(
    buf: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    loc: &PixelStegoLocation,
    mode: StegoOverlayVisualMode,
) -> RgbaImageBuffer {
    match mode {
        StegoOverlayVisualMode::SubtleAmplify => render_subtle_diff_overlay(buf),
        StegoOverlayVisualMode::RegionSpotlight => render_region_spotlight(buf, loc),
        StegoOverlayVisualMode::BitPlaneXray => render_bitplane_mask_xray_native(buf, native, loc),
    }
}

/// Renders an in-image spotlight overlay for a discovered [`PixelStegoLocation`]:
/// - [`StegoOverlayVisualMode::RegionSpotlight`]: dims non-carrying pixels toward deep slate,
///   highlights exact carrying pixels in vivid sky-cyan, and adds a soft 3px halo for ultra-thin
///   strips (`<= 6px` wide/tall) so 1-row / 1-column payloads stay clearly visible at any zoom.
/// - [`StegoOverlayVisualMode::BitPlaneXray`]: extracts the exact `loc.channel_masks` bits across
///   the whole image into a crisp charcoal-to-cyan/white X-ray map.
/// - [`StegoOverlayVisualMode::SubtleAmplify`]: delegates to [`render_subtle_diff_overlay`].
pub fn render_stego_spotlight_overlay(
    buf: &RgbaImageBuffer,
    loc: &PixelStegoLocation,
    mode: StegoOverlayVisualMode,
) -> RgbaImageBuffer {
    render_stego_spotlight_overlay_native(buf, None, loc, mode)
}

fn render_region_spotlight(
    buf: &RgbaImageBuffer,
    loc: &PixelStegoLocation,
) -> RgbaImageBuffer {
    let Some((w, h)) = effective_dims(buf) else {
        return buf.clone();
    };
    let total_pixels = w * h;
    let bpp = loc.bits_per_pixel().max(1);
    let first_scan = (loc.start_bit_index / bpp).min(total_pixels - 1);
    let last_scan = if loc.bit_count == 0 {
        first_scan
    } else {
        (loc.start_bit_index.saturating_add(loc.bit_count - 1) / bpp).min(total_pixels - 1)
    };

    let bbox_w = loc.bbox.2.saturating_sub(loc.bbox.0).saturating_add(1);
    let bbox_h = loc.bbox.3.saturating_sub(loc.bbox.1).saturating_add(1);
    let needs_halo = bbox_w <= 6 || bbox_h <= 6;

    // Optional Chebyshev distance map (0=carrying, 1..=3=halo, 255=outside) for thin strips
    let mut halo_dist: Vec<u8> = if needs_halo {
        vec![255u8; total_pixels]
    } else {
        Vec::new()
    };

    if needs_halo {
        for scan_idx in first_scan..=last_scan {
            let (cx, cy) = scan_index_to_pixel(scan_idx, w, h, loc.scan_order);
            let cx_i = cx as isize;
            let cy_i = cy as isize;
            let y0 = (cy_i - 3).max(0) as usize;
            let y1 = (cy_i + 3).min((h - 1) as isize) as usize;
            let x0 = (cx_i - 3).max(0) as usize;
            let x1 = (cx_i + 3).min((w - 1) as isize) as usize;
            for ny in y0..=y1 {
                let dy = ny.abs_diff(cy as usize) as u8;
                let row = ny * w;
                for nx in x0..=x1 {
                    let dx = nx.abs_diff(cx as usize) as u8;
                    let d = dx.max(dy);
                    let cell = &mut halo_dist[row + nx];
                    if d < *cell {
                        *cell = d;
                    }
                }
            }
        }
    }

    const VEIL: [f32; 3] = [14.0, 22.0, 38.0];
    const HIGHLIGHT: [f32; 3] = [14.0, 165.0, 233.0];
    const HALO_COLOR: [f32; 3] = [56.0, 189.0, 248.0];

    let mut out_pixels = vec![0u8; buf.pixels.len()];

    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let lin = row + x;
            let off = lin * 4;
            let r = buf.pixels[off] as f32;
            let g = buf.pixels[off + 1] as f32;
            let b = buf.pixels[off + 2] as f32;

            let is_carrying = if needs_halo {
                halo_dist[lin] == 0
            } else {
                let s_idx = pixel_to_scan_index(x, y, w, h, loc.scan_order);
                s_idx >= first_scan && s_idx <= last_scan
            };

            let (or, og, ob) = if is_carrying {
                (
                    r * 0.65 + HIGHLIGHT[0] * 0.35,
                    g * 0.65 + HIGHLIGHT[1] * 0.35,
                    b * 0.65 + HIGHLIGHT[2] * 0.35,
                )
            } else {
                let dr = r * 0.38 + VEIL[0] * 0.62;
                let dg = g * 0.38 + VEIL[1] * 0.62;
                let db = b * 0.38 + VEIL[2] * 0.62;
                if needs_halo {
                    let glow = match halo_dist[lin] {
                        1 => 0.60,
                        2 => 0.34,
                        3 => 0.16,
                        _ => 0.0,
                    };
                    if glow > 0.0 {
                        let inv = 1.0 - glow;
                        (
                            dr * inv + HALO_COLOR[0] * glow,
                            dg * inv + HALO_COLOR[1] * glow,
                            db * inv + HALO_COLOR[2] * glow,
                        )
                    } else {
                        (dr, dg, db)
                    }
                } else {
                    (dr, dg, db)
                }
            };

            out_pixels[off] = or.round().clamp(0.0, 255.0) as u8;
            out_pixels[off + 1] = og.round().clamp(0.0, 255.0) as u8;
            out_pixels[off + 2] = ob.round().clamp(0.0, 255.0) as u8;
            out_pixels[off + 3] = 255;
        }
    }

    RgbaImageBuffer {
        width: buf.width,
        height: buf.height,
        pixels: out_pixels,
    }
}

fn render_bitplane_mask_xray_native(
    buf: &RgbaImageBuffer,
    native: Option<&NativeSampleBuffer>,
    loc: &PixelStegoLocation,
) -> RgbaImageBuffer {
    let Some((w, h)) = effective_dims(buf) else {
        return buf.clone();
    };

    let count = loc.channel_count.clamp(1, 4);
    let use_native_16 = (loc.bit_depth == 16 || loc.channel_masks_high != [0; 4])
        && native.is_some_and(|ns| ns.bit_depth == 16 && native_matches_dims(ns, w, h));
    let use_native_sub8 = loc.bit_depth > 0
        && loc.bit_depth < 8
        && native.is_some_and(|ns| {
            ns.bit_depth == loc.bit_depth
                && matches!(ns.color_type, ColorType::Grayscale | ColorType::Indexed)
                && native_matches_dims(ns, w, h)
        });

    let mut active_slots: Vec<(usize, Vec<u8>)> = Vec::with_capacity(count);
    for &ch in &loc.channel_order[..count] {
        if ch >= 4 {
            continue;
        }
        if use_native_16 {
            let mask16 =
                (loc.channel_masks[ch] as u16) | ((loc.channel_masks_high[ch] as u16) << 8);
            if mask16 != 0 {
                active_slots.push((ch, bits_from_mask16(mask16, true)));
            }
        } else if loc.channel_masks[ch] != 0 {
            active_slots.push((ch, bits_from_mask(loc.channel_masks[ch], true)));
        }
    }
    if active_slots.is_empty() {
        active_slots.push((0, vec![0]));
        active_slots.push((1, vec![0]));
        active_slots.push((2, vec![0]));
    }

    let total_bits: usize = active_slots.iter().map(|(_, b)| b.len()).sum::<usize>().max(1);
    let mut out_pixels = vec![0u8; buf.pixels.len()];

    for lin in 0..(w * h) {
        let off = lin * 4;
        let mut packed: u32 = 0;
        let mut set_bits: u32 = 0;

        if use_native_16 {
            let ns = native.unwrap();
            let rgba16 = native_rgba16_at_linear(ns, lin, buf.pixels[off + 3]);
            for (ch, shifts) in &active_slots {
                let val = rgba16[*ch];
                for &shift in shifts {
                    let bit = u32::from((val >> shift) & 1);
                    if total_bits <= 16 {
                        packed = (packed << 1) | bit;
                    }
                    set_bits += bit;
                }
            }
        } else if use_native_sub8 {
            let ns = native.unwrap();
            let raw = ns.samples[lin * ns.channels_per_pixel as usize];
            for (ch, shifts) in &active_slots {
                let val = if *ch == 3 {
                    u16::from(buf.pixels[off + 3])
                } else {
                    raw
                };
                for &shift in shifts {
                    let bit = u32::from((val >> shift) & 1);
                    if total_bits <= 16 {
                        packed = (packed << 1) | bit;
                    }
                    set_bits += bit;
                }
            }
        } else {
            for (ch, shifts) in &active_slots {
                let val = buf.pixels[off + *ch];
                for &shift in shifts {
                    let bit = u32::from((val >> shift) & 1);
                    if total_bits <= 16 {
                        packed = (packed << 1) | bit;
                    }
                    set_bits += bit;
                }
            }
        }

        let ratio = if total_bits <= 16 {
            let max_val = (1u32 << total_bits) - 1;
            packed as f32 / max_val.max(1) as f32
        } else {
            set_bits as f32 / total_bits as f32
        };

        let px = if ratio <= 0.0 {
            [12, 18, 30, 255]
        } else if ratio >= 1.0 {
            [240, 248, 255, 255]
        } else {
            let r = (14.0 + ratio * 150.0).round().clamp(0.0, 255.0) as u8;
            let g = (152.0 + ratio * 84.0).round().clamp(0.0, 255.0) as u8;
            let b = (226.0 + ratio * 29.0).round().clamp(0.0, 255.0) as u8;
            [r, g, b, 255]
        };
        out_pixels[off..off + 4].copy_from_slice(&px);
    }

    RgbaImageBuffer {
        width: buf.width,
        height: buf.height,
        pixels: out_pixels,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filter_stats_and_heatmap_work() {
        let filters = vec![0, 1, 2, 2, 2, 3, 4, 4];
        let stats = analyze_scanline_filters(&filters);
        assert_eq!(stats.total_rows, 8);
        assert_eq!(stats.counts, [1, 1, 3, 1, 2]);
        assert_eq!(stats.dominant_filter, 2);

        let base = RgbaImageBuffer::new_transparent(4, 8);
        let heatmap = render_filter_heatmap(&base, &filters, 1.0);
        assert_eq!(heatmap.get_pixel(0, 0).unwrap()[..3], filter_color_rgb(0));
        assert_eq!(heatmap.get_pixel(0, 1).unwrap()[..3], filter_color_rgb(1));
        assert_eq!(heatmap.get_pixel(0, 2).unwrap()[..3], filter_color_rgb(2));
        assert_eq!(heatmap.get_pixel(0, 5).unwrap()[..3], filter_color_rgb(3));
        assert_eq!(heatmap.get_pixel(0, 6).unwrap()[..3], filter_color_rgb(4));
    }

    #[test]
    fn bit_plane_and_lsb_stego_detect_embedded_watermark() {
        let mut img = RgbaImageBuffer::new_transparent(64, 16);
        // Set opaque mid-gray base with even channel values
        for px in img.pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&[120, 120, 120, 254]);
        }

        // Embed message in Red LSB (MSB-first per byte)
        let secret = b"LOVELYPNG-SECRET-LSB-WATERMARK-2026\0";
        let mut bit_idx = 0usize;
        for &byte in secret {
            for shift in (0..8).rev() {
                let bit = (byte >> shift) & 1;
                img.pixels[bit_idx * 4] = (img.pixels[bit_idx * 4] & !1) | bit;
                bit_idx += 1;
            }
        }

        // Verify bit-plane 0 rendering reflects embedded MSB bits of 'L' (0x4C = 0b0100_1100)
        let bp0 = render_bit_plane(&img, BitPlaneChannel::Red, 0);
        assert_eq!(bp0.get_pixel(0, 0).unwrap(), [12, 12, 12, 255]); // bit 7 = 0
        assert_eq!(bp0.get_pixel(1, 0).unwrap(), [255, 255, 255, 255]); // bit 6 = 1

        // Verify LSB scanner detects the watermark in Red channel
        let findings = scan_lsb_stego(&img);
        let red = findings.iter().find(|f| f.channel_name == "Red LSB").unwrap();
        assert!(red.suspicious);
        assert!(
            red.ascii_preview
                .contains("LOVELYPNG-SECRET-LSB-WATERMARK-2026"),
            "Unexpected preview: {}",
            red.ascii_preview
        );

        let green = findings
            .iter()
            .find(|f| f.channel_name == "Green LSB")
            .unwrap();
        assert!(!green.suspicious);
    }

    #[test]
    fn trailing_data_sniffs_formats() {
        let mut doc = PngDocument::new_empty();
        assert!(inspect_trailing_data(&doc).is_none());

        doc.trailing_data = b"PK\x03\x04LOVELYPNG_HIDDEN_TRAILER".to_vec();
        let rep = inspect_trailing_data(&doc).unwrap();
        assert_eq!(rep.detected_format, "ZIP Archive (PK)");
        assert_eq!(rep.byte_len, doc.trailing_data.len());
        assert!(rep.ascii_preview.contains("LOVELYPNG_HIDDEN_TRAILER"));
        assert!(rep.hex_preview.starts_with("50 4B 03 04"));

        doc.trailing_data = b"Hello hidden UTF-8 note!".to_vec();
        assert_eq!(
            inspect_trailing_data(&doc).unwrap().detected_format,
            "UTF-8 Text"
        );
    }

    #[test]
    fn hex_dump_and_patch_roundtrip() {
        let sample = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRabcd";
        let rows = format_hex_dump(sample, 10, 0);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].offset, 0);
        assert_eq!(rows[0].raw_len, 16);
        assert!(rows[0].hex_bytes.starts_with("89 50 4E 47"));
        assert_eq!(rows[1].offset, 16);
        assert_eq!(rows[1].raw_len, 4);
        assert_eq!(rows[1].ascii, "abcd");

        let parsed = parse_hex_patch("0x89, 0x50 4e:47\n0d0a").unwrap();
        assert_eq!(parsed, vec![0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A]);
        assert!(parse_hex_patch("89 5").is_err());
        assert!(parse_hex_patch("ZZ").is_err());
    }

    #[test]
    fn forensics_lab_sample_triggers_filter_lsb_and_trailing_detectors() {
        let doc = crate::samples::generate_sample_png("forensics_lab").unwrap();
        let dec = crate::decoder::decode_document(&doc, &crate::types::PreviewOptions::default())
            .unwrap();

        let stats = analyze_scanline_filters(&dec.raw_scanline_filters);
        assert_eq!(stats.total_rows, 256);
        for c in stats.counts {
            assert!(c > 0, "Expected all 5 filter bands present in forensics_lab");
        }

        let heatmap = render_filter_heatmap(&dec.image, &dec.raw_scanline_filters, 0.55);
        assert_eq!(heatmap.width, dec.image.width);
        assert_eq!(heatmap.height, dec.image.height);
        assert_ne!(heatmap.pixels, dec.image.pixels);

        let findings = scan_lsb_stego(&dec.image);
        let red = findings.iter().find(|f| f.channel_name == "Red LSB").unwrap();
        assert!(red.suspicious, "Red LSB should be flagged suspicious on forensics_lab");
        assert!(
            red.ascii_preview
                .contains("LOVELYPNG-SECRET-LSB-WATERMARK-2026"),
            "Unexpected Red LSB preview: {}",
            red.ascii_preview
        );

        let trail = inspect_trailing_data(&doc).expect("forensics_lab has trailing data");
        assert_eq!(trail.detected_format, "ZIP Archive (PK)");
        assert!(trail.ascii_preview.contains("LOVELYPNG_HIDDEN_TRAILER"));
    }

    #[test]
    fn render_filter_heatmap_does_not_panic_on_short_pixel_buffer() {
        let malformed = RgbaImageBuffer {
            width: 10,
            height: 10,
            pixels: vec![0u8; 16], // intentionally shorter than 10*10*4
        };
        let filters = vec![1u8; 10];
        let out = render_filter_heatmap(&malformed, &filters, 0.5);
        assert_eq!(out.pixels.len(), 16);
    }

    fn embed_bits_in_order(
        img: &mut RgbaImageBuffer,
        order: ZstegScanOrder,
        channel_bits: &[(usize, &[u8])],
        payload: &[u8],
        msb_first: bool,
    ) {
        let mut bits = Vec::with_capacity(payload.len() * 8);
        for &byte in payload {
            if msb_first {
                for s in (0..8).rev() {
                    bits.push((byte >> s) & 1);
                }
            } else {
                for s in 0..8 {
                    bits.push((byte >> s) & 1);
                }
            }
        }
        let w = img.width as usize;
        let h = img.height as usize;
        let mut bit_idx = 0usize;
        visit_pixel_indices(w, h, order, |px_idx| {
            let base = px_idx * 4;
            for &(ch, shifts) in channel_bits {
                for &shift in shifts {
                    if bit_idx >= bits.len() {
                        return false;
                    }
                    let mask = 1u8 << shift;
                    if bits[bit_idx] != 0 {
                        img.pixels[base + ch] |= mask;
                    } else {
                        img.pixels[base + ch] &= !mask;
                    }
                    bit_idx += 1;
                }
            }
            bit_idx < bits.len()
        });
    }

    fn build_minimal_zip(
        raw_name: &[u8],
        unicode_name: Option<&str>,
        payload: &[u8],
        deflate: bool,
        use_data_descriptor: bool,
    ) -> Vec<u8> {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        let crc = crc32fast::hash(payload);
        let compressed = if deflate {
            let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
            enc.write_all(payload).unwrap();
            enc.finish().unwrap()
        } else {
            payload.to_vec()
        };
        let method: u16 = if deflate { 8 } else { 0 };
        let flags: u16 = if use_data_descriptor { 0x0008 } else { 0 };

        let mut extra = Vec::new();
        if let Some(u) = unicode_name {
            let u_bytes = u.as_bytes();
            let field_len = (5 + u_bytes.len()) as u16;
            extra.extend_from_slice(&0x7075u16.to_le_bytes());
            extra.extend_from_slice(&field_len.to_le_bytes());
            extra.push(1);
            extra.extend_from_slice(&crc32fast::hash(raw_name).to_le_bytes());
            extra.extend_from_slice(u_bytes);
        }

        let mut zip = Vec::new();
        // Local File Header
        zip.extend_from_slice(b"PK\x03\x04");
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&flags.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        if use_data_descriptor {
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
            zip.extend_from_slice(&0u32.to_le_bytes());
        } else {
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        }
        zip.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        zip.extend_from_slice(raw_name);
        zip.extend_from_slice(&extra);
        zip.extend_from_slice(&compressed);

        if use_data_descriptor {
            zip.extend_from_slice(b"PK\x07\x08");
            zip.extend_from_slice(&crc.to_le_bytes());
            zip.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        }

        let cd_offset = zip.len() as u32;
        // Central Directory Header
        zip.extend_from_slice(b"PK\x01\x02");
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&20u16.to_le_bytes());
        zip.extend_from_slice(&flags.to_le_bytes());
        zip.extend_from_slice(&method.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&crc.to_le_bytes());
        zip.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        zip.extend_from_slice(&(raw_name.len() as u16).to_le_bytes());
        zip.extend_from_slice(&(extra.len() as u16).to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes());
        zip.extend_from_slice(&0u32.to_le_bytes()); // local header offset
        zip.extend_from_slice(raw_name);
        zip.extend_from_slice(&extra);
        let cd_size = zip.len() as u32 - cd_offset;

        // End of Central Directory
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&1u16.to_le_bytes());
        zip.extend_from_slice(&cd_size.to_le_bytes());
        zip.extend_from_slice(&cd_offset.to_le_bytes());
        zip.extend_from_slice(&0u16.to_le_bytes());

        zip
    }

    #[test]
    fn scan_lsb_stego_rejects_random_noise_and_misc44_false_positive() {
        // Direct check on misc44-style noise byte pattern
        let mut noisy_stream = vec![0x91u8; 512];
        noisy_stream[120..130].copy_from_slice(b")l!7~X^f5f");
        noisy_stream[260..269].copy_from_slice(b"fY <\\`Qie");
        let analysis = analyze_lsb_bytes(&noisy_stream);
        assert!(
            !analysis.suspicious,
            "Random symbol-heavy noise run must not be flagged suspicious (got '{}')",
            analysis.best_run
        );

        // Deterministic PRNG noise image (256x128 RGBA)
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut pixels = vec![0u8; 256 * 128 * 4];
        for b in &mut pixels {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (state >> 56) as u8;
        }
        let noise_img = RgbaImageBuffer {
            width: 256,
            height: 128,
            pixels,
        };

        let basic = scan_lsb_stego(&noise_img);
        for f in &basic {
            assert!(
                !f.suspicious,
                "Unexpected false positive in scan_lsb_stego ({}): '{}'",
                f.channel_name, f.ascii_preview
            );
        }

        let deep = scan_zsteg_deep(&noise_img, None);
        assert!(
            deep.is_empty(),
            "Expected 0 false positives from scan_zsteg_deep on PRNG noise, got {:?}",
            deep.iter().map(|d| (&d.label, &d.preview)).collect::<Vec<_>>()
        );

        // Real clean English sentence >= 12 chars MUST still be detected
        let mut clean_img = RgbaImageBuffer {
            width: 64,
            height: 16,
            pixels: vec![200u8; 64 * 16 * 4],
        };
        embed_bits_in_order(
            &mut clean_img,
            ZstegScanOrder::Xy,
            &[(0, &[0])],
            b"Hidden secret English sentence inside LSB\0",
            true,
        );
        let findings = scan_lsb_stego(&clean_img);
        let red = findings.iter().find(|f| f.channel_name == "Red LSB").unwrap();
        assert!(red.suspicious);
        assert!(red.ascii_preview.contains("Hidden secret English sentence"));
    }

    #[test]
    fn zsteg_deep_detects_yx_abg_and_non_contiguous_active_bitmask() {
        // 1. Column-major Yx + ABG (misc54 pattern)
        let mut img_yx = RgbaImageBuffer {
            width: 64,
            height: 32,
            pixels: vec![255u8; 64 * 32 * 4],
        };
        let flag_yx = b"ctfshow{yx_abg_column_major_test_54}\xff\xff\xff\xff";
        embed_bits_in_order(
            &mut img_yx,
            ZstegScanOrder::Yx,
            &[(3, &[0]), (2, &[0]), (1, &[0])],
            flag_yx,
            true,
        );
        let hits_yx = scan_zsteg_deep(&img_yx, None);
        let found_yx = hits_yx
            .iter()
            .find(|h| h.preview.contains("ctfshow{yx_abg_column_major_test_54}"))
            .expect("must detect Yx ABG flag");
        assert_eq!(found_yx.scan_order, ZstegScanOrder::Yx);
        assert_eq!(found_yx.channel_spec, "ABG");
        assert_eq!(found_yx.payload_kind, ZstegPayloadKind::FlagText);
        assert!(found_yx.msb_first);

        // 2. Non-contiguous active bitmask [4, 2, 1] (0b0001_0110) on RG (misc56 pattern)
        let mut img_mask = RgbaImageBuffer {
            width: 128,
            height: 32,
            pixels: vec![255u8; 128 * 32 * 4],
        };
        let flag_mask = b"ctfshow{non_contiguous_bits_421_test_56}\xff\xff\xff\xff";
        embed_bits_in_order(
            &mut img_mask,
            ZstegScanOrder::Xy,
            &[(0, &[4, 2, 1]), (1, &[4, 2, 1])],
            flag_mask,
            true,
        );
        let hits_mask = scan_zsteg_deep(&img_mask, None);
        let found_mask = hits_mask
            .iter()
            .find(|h| h.preview.contains("ctfshow{non_contiguous_bits_421_test_56}"))
            .expect("must auto-detect non-contiguous bitmask [4,2,1] on RG");
        assert_eq!(found_mask.scan_order, ZstegScanOrder::Xy);
        assert_eq!(found_mask.channel_spec, "RG");
        assert_eq!(found_mask.payload_kind, ZstegPayloadKind::FlagText);
        assert!(found_mask.bit_spec.contains("4,2,1"));

        // Verify extract_custom_lsb reproduces exact result on [4, 2, 1]
        let custom = extract_custom_lsb(
            &img_mask,
            &CustomLsbConfig {
                channel_masks: [0b0001_0110, 0b0001_0110, 0, 0],
                channel_masks_high: [0; 4],
                channel_order: [0, 1, 2, 3],
                channel_count: 2,
                scan_order: ZstegScanOrder::Xy,
                msb_first: true,
                invert: false,
                max_bytes: 128,
            },
        );
        assert!(custom
            .ascii_preview
            .starts_with("ctfshow{non_contiguous_bits_421_test_56}"));
        assert_eq!(custom.detected_magic.as_deref(), Some("Flag / ASCII Text"));
    }

    #[test]
    fn zsteg_deep_extracts_embedded_zip_with_unicode_name_and_data_descriptor() {
        // 1. Deflate ZIP with Info-ZIP 0x7075 Unicode name '旗子' embedded in YxBottomUp RGB (misc55 pattern)
        let zip_bytes = build_minimal_zip(
            b"\xc6\xec\xd7\xd3",
            Some("旗子"),
            b"ctfshow{embedded_zip_bottom_up_yx_55}",
            true,
            false,
        );
        let mut img = RgbaImageBuffer {
            width: 128,
            height: 64,
            pixels: vec![255u8; 128 * 64 * 4],
        };
        embed_bits_in_order(
            &mut img,
            ZstegScanOrder::YxBottomUp,
            &[(0, &[0]), (1, &[0]), (2, &[0])],
            &zip_bytes,
            true,
        );

        let hits = scan_zsteg_deep(&img, None);
        let zip_hit = hits
            .iter()
            .find(|h| h.payload_kind == ZstegPayloadKind::ZipArchive)
            .expect("must carve embedded ZIP from YxBottomUp RGB");
        assert_eq!(zip_hit.scan_order, ZstegScanOrder::YxBottomUp);
        assert_eq!(zip_hit.channel_spec, "RGB");
        assert_eq!(zip_hit.zip_entries.len(), 1);
        assert_eq!(zip_hit.zip_entries[0].0, "旗子");
        assert_eq!(
            zip_hit.zip_entries[0].1,
            b"ctfshow{embedded_zip_bottom_up_yx_55}"
        );
        assert!(zip_hit.preview.contains("旗子"));
        assert!(zip_hit
            .preview
            .contains("ctfshow{embedded_zip_bottom_up_yx_55}"));
        assert_eq!(zip_hit.carved_bytes.as_deref(), Some(zip_bytes.as_slice()));

        // Verify extract_custom_lsb also unpacks ZIP entries
        let custom = extract_custom_lsb(
            &img,
            &CustomLsbConfig {
                channel_masks: [1, 1, 1, 0],
                channel_masks_high: [0; 4],
                channel_order: [0, 1, 2, 3],
                channel_count: 3,
                scan_order: ZstegScanOrder::YxBottomUp,
                msb_first: true,
                invert: false,
                max_bytes: 2048,
            },
        );
        assert_eq!(custom.detected_magic.as_deref(), Some("ZIP Archive (PK)"));
        assert_eq!(custom.zip_entries.len(), 1);
        assert_eq!(custom.zip_entries[0].0, "旗子");

        // 2. Data-descriptor ZIP (csize=0 in LFH) both with CD and truncated without CD
        let dd_zip = build_minimal_zip(
            b"secret.txt",
            None,
            b"FLAG{DATA_DESCRIPTOR_ZIP_OK}",
            true,
            true,
        );
        let (entries_cd, exact_len) = parse_zip_archive(&dd_zip);
        assert_eq!(entries_cd.len(), 1);
        assert_eq!(entries_cd[0].0, "secret.txt");
        assert_eq!(entries_cd[0].1, b"FLAG{DATA_DESCRIPTOR_ZIP_OK}");
        assert_eq!(exact_len, Some(dd_zip.len()));

        // Truncate off Central Directory to exercise streaming raw-deflate LFH fallback
        let cd_pos = find_subslice(&dd_zip, b"PK\x01\x02").unwrap();
        let (entries_no_cd, _) = parse_zip_archive(&dd_zip[..cd_pos]);
        assert_eq!(entries_no_cd.len(), 1);
        assert_eq!(entries_no_cd[0].1, b"FLAG{DATA_DESCRIPTOR_ZIP_OK}");
    }

    #[test]
    fn zsteg_deep_detects_embedded_png_gzip_and_palette_indices() {
        // 1. Embedded PNG inside Red LSB
        let inner_png_doc = crate::decoder::build_png_document_from_rgba(
            2,
            2,
            &[255u8; 2 * 2 * 4],
            6,
            Some(0),
        )
        .unwrap();
        let inner_png_bytes = inner_png_doc.to_bytes();
        let mut host = RgbaImageBuffer {
            width: 128,
            height: 32,
            pixels: vec![128u8; 128 * 32 * 4],
        };
        embed_bits_in_order(
            &mut host,
            ZstegScanOrder::Xy,
            &[(0, &[0])],
            &inner_png_bytes,
            true,
        );
        let png_hits = scan_zsteg_deep(&host, None);
        let png_hit = png_hits
            .iter()
            .find(|h| h.payload_kind == ZstegPayloadKind::PngImage)
            .expect("must detect embedded PNG inside Red LSB");
        assert_eq!(png_hit.carved_bytes.as_deref(), Some(inner_png_bytes.as_slice()));

        // 2. Embedded GZIP inside Green LSB & Zlib inside Blue LSB
        {
            use flate2::write::{GzEncoder, ZlibEncoder};
            use flate2::Compression;
            use std::io::Write;

            let mut gz_enc = GzEncoder::new(Vec::new(), Compression::default());
            gz_enc.write_all(b"FLAG{GZIP_IN_GREEN_LSB_2026}").unwrap();
            let gz_bytes = gz_enc.finish().unwrap();

            let mut zl_enc = ZlibEncoder::new(Vec::new(), Compression::default());
            zl_enc.write_all(b"FLAG{ZLIB_IN_BLUE_LSB_2026}").unwrap();
            let zl_bytes = zl_enc.finish().unwrap();

            let mut host2 = RgbaImageBuffer {
                width: 128,
                height: 32,
                pixels: vec![128u8; 128 * 32 * 4],
            };
            embed_bits_in_order(
                &mut host2,
                ZstegScanOrder::Xy,
                &[(1, &[0])],
                &gz_bytes,
                true,
            );
            embed_bits_in_order(
                &mut host2,
                ZstegScanOrder::Xy,
                &[(2, &[0])],
                &zl_bytes,
                true,
            );

            let hits2 = scan_zsteg_deep(&host2, None);
            let gz_hit = hits2
                .iter()
                .find(|h| h.payload_kind == ZstegPayloadKind::GzipArchive)
                .expect("must detect embedded GZIP in Green LSB");
            assert!(gz_hit.preview.contains("FLAG{GZIP_IN_GREEN_LSB_2026}"));
            assert!(gz_hit.carved_bytes.as_deref().is_some_and(|b| b.starts_with(&[0x1F, 0x8B, 0x08])));

            let zl_hit = hits2
                .iter()
                .find(|h| h.payload_kind == ZstegPayloadKind::ZlibStream)
                .expect("must detect embedded Zlib in Blue LSB");
            assert!(zl_hit.preview.contains("FLAG{ZLIB_IN_BLUE_LSB_2026}"));
        }

        // 3. Inverted bits custom LSB extraction & Palette index LSB detection
        {
            let mut inv_img = RgbaImageBuffer {
                width: 64,
                height: 16,
                pixels: vec![200u8; 64 * 16 * 4],
            };
            let inverted_flag: Vec<u8> = b"FLAG{INVERTED_LSB_CUSTOM}\0"
                .iter()
                .map(|&b| !b)
                .collect();
            embed_bits_in_order(
                &mut inv_img,
                ZstegScanOrder::Xy,
                &[(0, &[0])],
                &inverted_flag,
                true,
            );
            let custom_inv = extract_custom_lsb(
                &inv_img,
                &CustomLsbConfig {
                    channel_masks: [1, 0, 0, 0],
                    channel_masks_high: [0; 4],
                    channel_order: [0, 1, 2, 3],
                    channel_count: 1,
                    scan_order: ZstegScanOrder::Xy,
                    msb_first: true,
                    invert: true,
                    max_bytes: 64,
                },
            );
            assert!(custom_inv.ascii_preview.starts_with("FLAG{INVERTED_LSB_CUSTOM}"));
        }

        let w = 64usize;
        let h = 16usize;
        let blank = RgbaImageBuffer {
            width: w as u32,
            height: h as u32,
            pixels: vec![200u8; w * h * 4],
        };
        let secret = b"FLAG{PALETTE_INDEX_STEGO_2026}\0";
        let mut indices = vec![0u8; w * h];
        let mut idx = 0usize;
        for &byte in secret {
            for s in (0..8).rev() {
                indices[idx] = 2 | ((byte >> s) & 1);
                idx += 1;
            }
        }
        let pal_hits = scan_zsteg_deep(&blank, Some(&indices));
        let pal_hit = pal_hits
            .iter()
            .find(|h| h.channel_spec == "PaletteIndex")
            .expect("must detect PaletteIndex LSB flag");
        assert_eq!(pal_hit.payload_kind, ZstegPayloadKind::FlagText);
        assert!(pal_hit.preview.contains("FLAG{PALETTE_INDEX_STEGO_2026}"));
    }

    #[test]
    fn subtle_diff_overlay_amplifies_near_white_and_semi_transparent_pixels() {
        let mut img = RgbaImageBuffer {
            width: 16,
            height: 8,
            pixels: vec![255u8; 16 * 8 * 4], // dominant white background
        };
        // Set 3 distinct near-white subtle-diff pixels (misc55 style)
        img.pixels[0..4].copy_from_slice(&[254, 255, 255, 255]); // R-1
        img.pixels[4..8].copy_from_slice(&[255, 254, 255, 255]); // G-1
        img.pixels[8..12].copy_from_slice(&[255, 255, 254, 255]); // B-1
        // Set 1 semi-transparent alpha pixel (misc54 style)
        img.pixels[12..16].copy_from_slice(&[255, 255, 255, 254]);
        // Set 1 normal black artwork pixel
        img.pixels[16..20].copy_from_slice(&[0, 0, 0, 255]);

        let overlay = render_subtle_diff_overlay(&img);
        let p_dom = overlay.get_pixel(15, 7).unwrap();
        let p_r = overlay.get_pixel(0, 0).unwrap();
        let p_g = overlay.get_pixel(1, 0).unwrap();
        let p_b = overlay.get_pixel(2, 0).unwrap();
        let p_a = overlay.get_pixel(3, 0).unwrap();
        let p_art = overlay.get_pixel(4, 0).unwrap();

        // Dominant background is dark neutral
        assert_eq!(p_dom, [16, 18, 24, 255]);
        // Each subtle RGB tweak maps to a bright, distinct color
        assert!(p_r[0] >= 200 && p_r[1] < 50 && p_r[2] < 50);
        assert!(p_g[1] >= 200 && p_g[0] < 50 && p_g[2] < 50);
        assert!(p_b[2] >= 200 && p_b[0] < 50 && p_b[1] < 50);
        assert_ne!(p_r, p_g);
        assert_ne!(p_g, p_b);
        // Semi-transparent pixel gets vivid highlight
        assert!(p_a[1] >= 200 && p_a[2] >= 200);
        // Normal artwork stays dimmed grayscale silhouette
        assert_eq!(p_art[0], p_art[1]);
        assert_eq!(p_art[1], p_art[2]);
        assert!(p_art[0] < 100);

        // Verify ZstegScanOrder labels & short codes
        for order in [
            ZstegScanOrder::Xy,
            ZstegScanOrder::Yx,
            ZstegScanOrder::XyBottomUp,
            ZstegScanOrder::YxBottomUp,
            ZstegScanOrder::XyRightToLeft,
            ZstegScanOrder::YxRightToLeft,
        ] {
            assert!(!order.label_zh().is_empty());
            assert!(!order.label_en().is_empty());
            assert_eq!(order.short_code().len(), 2);
        }
    }

    #[test]
    fn zsteg_verifies_real_ctfshow_misc53_54_55_56_and_misc44_fp_when_present() {
        let base = std::path::Path::new(r"E:\LovelyPNG\ctf_challenges\ctfshow");
        if !base.exists() {
            return;
        }

        let decode_png_bytes = |raw: &[u8]| {
            let doc = PngDocument::from_bytes(raw).expect("parse ctfshow png");
            crate::decoder::decode_document(&doc, &crate::types::PreviewOptions::default())
                .expect("decode ctfshow png")
        };

        // 1. misc53.png: b1,rgb,msb,xy
        let p53 = base.join("misc53.png");
        if p53.exists() {
            let dec = decode_png_bytes(&std::fs::read(&p53).unwrap());
            let basic = scan_lsb_stego(&dec.image);
            let rgb = basic
                .iter()
                .find(|f| f.channel_name == "RGB Interleaved LSB")
                .unwrap();
            assert!(rgb.suspicious);
            assert!(rgb
                .ascii_preview
                .contains("ctfshow{69830d5a3a3b5006f7b11193e9bc22a2}"));

            let deep = scan_zsteg_deep(&dec.image, dec.palette_indices.as_deref());
            assert!(
                !deep.is_empty()
                    && deep[0].payload_kind == ZstegPayloadKind::FlagText
                    && deep[0]
                        .preview
                        .contains("ctfshow{69830d5a3a3b5006f7b11193e9bc22a2}"),
                "misc53 zsteg #1 mismatch: {:?}",
                deep.iter().map(|f| (&f.label, &f.preview)).collect::<Vec<_>>()
            );
        }

        // 2. misc54.png: b1,abg,msb,yx
        let p54 = base.join("misc54.png");
        if p54.exists() {
            let dec = decode_png_bytes(&std::fs::read(&p54).unwrap());
            let deep = scan_zsteg_deep(&dec.image, dec.palette_indices.as_deref());
            let hit = deep.first().expect("misc54 must return top finding");
            assert!(
                hit.preview
                    .contains("ctfshow{b1f8ab24b8ca223d0affbf372ba0e4fa}"),
                "misc54 #1 mismatch: {:?}",
                deep.iter().map(|f| (&f.label, &f.preview)).collect::<Vec<_>>()
            );
            assert_eq!(hit.scan_order, ZstegScanOrder::Yx);
            assert_eq!(hit.channel_spec, "ABG");
            assert_eq!(hit.payload_kind, ZstegPayloadKind::FlagText);
        }

        // 3. misc55.png: Indexed bottom-up col-major Yx b1,rgb,msb -> ZIP containing '旗子'
        let p55 = base.join("misc55.png");
        if p55.exists() {
            let dec = decode_png_bytes(&std::fs::read(&p55).unwrap());
            let deep = scan_zsteg_deep(&dec.image, dec.palette_indices.as_deref());
            let hit = deep.first().expect("misc55 must return top finding");
            assert_eq!(
                hit.payload_kind,
                ZstegPayloadKind::ZipArchive,
                "misc55 #1 mismatch: {:?}",
                deep.iter().map(|f| (&f.label, &f.preview)).collect::<Vec<_>>()
            );
            assert_eq!(hit.scan_order, ZstegScanOrder::YxBottomUp);
            assert_eq!(hit.channel_spec, "RGB");
            assert!(hit
                .carved_bytes
                .as_deref()
                .is_some_and(|b| b.starts_with(b"PK\x03\x04")));
            let (entry_name, entry_data) = hit
                .zip_entries
                .iter()
                .find(|(name, _)| name == "旗子")
                .expect("misc55 ZIP must decode Info-ZIP UTF-8 entry '旗子'");
            assert_eq!(entry_name, "旗子");
            assert_eq!(
                std::str::from_utf8(entry_data).unwrap(),
                "ctfshow{daf256838e19a19d9e7b0a69642ad5ee}"
            );

            // Subtle-diff overlay highlights the near-white palette stego pixels
            let overlay = render_subtle_diff_overlay(&dec.image);
            let vivid_count = overlay
                .pixels
                .chunks_exact(4)
                .filter(|px| px[0] >= 200 || px[1] >= 200 || px[2] >= 200)
                .count();
            assert!(
                vivid_count >= 500,
                "Expected subtle-diff overlay to highlight misc55 near-white pixels, got {vivid_count}"
            );
        }

        // 4. misc56.png: RGB xy active non-contiguous bits [4,2,1] mask 0b00010110 on R,G
        let p56 = base.join("misc56.png");
        if p56.exists() {
            let dec = decode_png_bytes(&std::fs::read(&p56).unwrap());
            let deep = scan_zsteg_deep(&dec.image, dec.palette_indices.as_deref());
            let hit = deep.first().expect("misc56 must return top finding");
            assert!(
                hit.preview
                    .contains("ctfshow{1b30c28a5fca6cec5886b1d2cc8b1263}"),
                "misc56 #1 mismatch: {:?}",
                deep.iter().map(|f| (&f.label, &f.preview)).collect::<Vec<_>>()
            );
            assert_eq!(hit.scan_order, ZstegScanOrder::Xy);
            assert_eq!(hit.channel_spec, "RG");
            assert_eq!(hit.payload_kind, ZstegPayloadKind::FlagText);

            let custom = extract_custom_lsb(
                &dec.image,
                &CustomLsbConfig {
                    channel_masks: [0b0001_0110, 0b0001_0110, 0, 0],
                    channel_masks_high: [0; 4],
                    channel_order: [0, 1, 2, 3],
                    channel_count: 2,
                    scan_order: ZstegScanOrder::Xy,
                    msb_first: true,
                    invert: false,
                    max_bytes: 64,
                },
            );
            assert!(custom
                .ascii_preview
                .starts_with("ctfshow{1b30c28a5fca6cec5886b1d2cc8b1263}"));
        }

        // 5. misc44.zip -> misc44.png: ZERO false positives on random noise
        let p44_zip = base.join("misc44.zip");
        if p44_zip.exists() {
            let zip_raw = std::fs::read(&p44_zip).unwrap();
            let (entries, _) = parse_zip_archive(&zip_raw);
            if let Some((_, png_raw)) = entries.iter().find(|(n, _)| n.ends_with(".png")) {
                let dec = decode_png_bytes(png_raw);
                let basic = scan_lsb_stego(&dec.image);
                for f in &basic {
                    assert!(
                        !f.suspicious,
                        "misc44 false positive in scan_lsb_stego ({}): '{}'",
                        f.channel_name, f.ascii_preview
                    );
                }
                let deep = scan_zsteg_deep(&dec.image, dec.palette_indices.as_deref());
                assert!(
                    deep.is_empty(),
                    "misc44 false positive(s) in scan_zsteg_deep: {:?}",
                    deep.iter().map(|f| (&f.label, &f.preview)).collect::<Vec<_>>()
                );
            }
        }
    }

    #[test]
    fn scan_index_bijection_matches_visit_pixel_indices_for_all_orders() {
        let (w, h) = (7usize, 5usize);
        for order in [
            ZstegScanOrder::Xy,
            ZstegScanOrder::Yx,
            ZstegScanOrder::XyBottomUp,
            ZstegScanOrder::YxBottomUp,
            ZstegScanOrder::XyRightToLeft,
            ZstegScanOrder::YxRightToLeft,
        ] {
            let mut visited = Vec::with_capacity(w * h);
            visit_pixel_indices(w, h, order, |px_idx| {
                visited.push(((px_idx % w) as u32, (px_idx / w) as u32));
                true
            });
            assert_eq!(visited.len(), w * h);
            for (k, &expected_xy) in visited.iter().enumerate() {
                assert_eq!(
                    scan_index_to_pixel(k, w, h, order),
                    expected_xy,
                    "order {order:?} scan_index_to_pixel({k}) mismatch"
                );
                assert_eq!(
                    pixel_to_scan_index(expected_xy.0 as usize, expected_xy.1 as usize, w, h, order),
                    k,
                    "order {order:?} pixel_to_scan_index({expected_xy:?}) mismatch"
                );
            }
        }
    }

    #[test]
    fn deep_search_pinpoints_synthetic_lsb_offset_sparse_bitmask_and_proof_steps() {
        use crate::decoder::build_png_document_from_rgba;

        // 1. Standard RGB LSB with a non-zero 4-byte prefix before the flag
        let mut img = RgbaImageBuffer {
            width: 160,
            height: 24,
            pixels: vec![240u8; 160 * 24 * 4],
        };
        let mut payload = vec![0x00, 0xFF, 0x01, 0xFE]; // 4-byte non-printable prefix
        let flag = b"ctfshow{deep_search_offset_exact_53}";
        payload.extend_from_slice(flag);
        payload.push(0x00);
        embed_bits_in_order(
            &mut img,
            ZstegScanOrder::Xy,
            &[(0, &[0]), (1, &[0]), (2, &[0])],
            &payload,
            true,
        );
        let doc = build_png_document_from_rgba(img.width, img.height, &img.pixels, 6, Some(0))
            .unwrap();
        let report = run_deep_search(&doc, Some(&img));
        assert!(!report.findings.is_empty());
        let top = &report.findings[0];
        assert_eq!(top.id, 1);
        assert_eq!(top.category, DeepSearchCategory::PixelBits);
        assert_eq!(
            top.copy_text.as_deref(),
            Some("ctfshow{deep_search_offset_exact_53}")
        );

        let DeepSearchTarget::PixelRegion(ref loc) = top.target else {
            panic!("expected PixelRegion target, got {:?}", top.target);
        };
        assert_eq!(loc.payload_byte_offset, 4);
        assert_eq!(loc.payload_byte_len, flag.len());
        assert_eq!(loc.start_bit_index, 32);
        assert_eq!(loc.bit_count, flag.len() * 8);
        assert_eq!(loc.start_pixel, (10, 0)); // bit 32 / 3 = pixel 10
        let last_px = (32 + flag.len() * 8 - 1) / 3;
        assert_eq!(loc.end_pixel, (last_px as u32, 0));
        assert_eq!(loc.bbox, (10, 0, last_px as u32, 0));
        assert_eq!(loc.pixel_count, last_px - 10 + 1);
        assert!(loc.coverage_percent() > 0.0 && loc.coverage_percent() < 5.0);

        // Proof steps must literally reconstruct 'c', 't', 'f', 's' from real image pixels
        assert_eq!(top.proof_steps.len(), 4);
        let expected_bytes = [b'c', b't', b'f', b's'];
        for (step, &exp_b) in top.proof_steps.iter().zip(expected_bytes.iter()) {
            assert!(!step.bit_samples.is_empty());
            let concat_bits: String = step
                .bit_samples
                .iter()
                .map(|s| s.extracted_bits.as_str())
                .collect();
            assert_eq!(concat_bits, format!("{exp_b:08b}"));
            assert_eq!(step.assembled_bits.as_deref(), Some(concat_bits.as_str()));
            assert_eq!(
                step.result_byte_hex.as_deref(),
                Some(format!("0x{exp_b:02X}").as_str())
            );
            assert_eq!(
                step.result_char.as_deref(),
                Some(format!("'{}'", exp_b as char).as_str())
            );
            // Verify each StegoBitSample raw_value matches the actual pixel in `img`
            for sample in &step.bit_samples {
                let px = img.get_pixel(sample.pixel.0, sample.pixel.1).unwrap();
                assert_eq!(px[sample.channel_index], sample.raw_value);
            }
        }

        // to_custom_lsb_config must reproduce the flag via extract_custom_lsb
        let custom_res = extract_custom_lsb(&img, &loc.to_custom_lsb_config());
        assert!(custom_res
            .ascii_preview
            .contains("ctfshow{deep_search_offset_exact_53}"));

        // 2. Sparse bitmask [4, 2, 1] on RG (misc56 style)
        let mut mask_img = RgbaImageBuffer {
            width: 128,
            height: 24,
            pixels: vec![255u8; 128 * 24 * 4],
        };
        let flag56 = b"ctfshow{sparse_mask_421_proof_ok}\xff\xff";
        embed_bits_in_order(
            &mut mask_img,
            ZstegScanOrder::Xy,
            &[(0, &[4, 2, 1]), (1, &[4, 2, 1])],
            flag56,
            true,
        );
        let doc56 = build_png_document_from_rgba(
            mask_img.width,
            mask_img.height,
            &mask_img.pixels,
            6,
            Some(0),
        )
        .unwrap();
        let rep56 = run_deep_search(&doc56, Some(&mask_img));
        let top56 = rep56.findings.first().expect("sparse bitmask hit");
        assert_eq!(
            top56.copy_text.as_deref(),
            Some("ctfshow{sparse_mask_421_proof_ok}")
        );
        let DeepSearchTarget::PixelRegion(ref loc56) = top56.target else {
            panic!("expected PixelRegion");
        };
        assert_eq!(loc56.channel_masks, [0b0001_0110, 0b0001_0110, 0, 0]);
        assert_eq!(loc56.start_pixel, (0, 0));
        assert_eq!(top56.proof_steps.len(), 4);
        assert_eq!(top56.proof_steps[0].result_char.as_deref(), Some("'c'"));
        assert_eq!(top56.proof_steps[1].result_char.as_deref(), Some("'t'"));
        assert_eq!(top56.proof_steps[2].result_char.as_deref(), Some("'f'"));
        assert_eq!(top56.proof_steps[3].result_char.as_deref(), Some("'s'"));
        let custom56 = extract_custom_lsb(&mask_img, &loc56.to_custom_lsb_config());
        assert!(custom56
            .ascii_preview
            .starts_with("ctfshow{sparse_mask_421_proof_ok}"));
    }

    #[test]
    fn deep_search_detects_chunk_crc_unused_idat_trailing_apng_and_clean_samples() {
        use crate::decoder::build_png_document_from_rgba;
        use crate::samples::generate_sample_png;
        use crate::types::ChunkType;

        // 1. Built-in forensics_lab sample finds BOTH Red LSB watermark AND IEND trailing ZIP
        let fl_doc = generate_sample_png("forensics_lab").unwrap();
        let fl_dec = decode_document(&fl_doc, &PreviewOptions::default()).unwrap();
        let fl_rep = run_deep_search(&fl_doc, Some(&fl_dec.image));
        assert!(
            fl_rep
                .findings
                .iter()
                .any(|f| f.category == DeepSearchCategory::PixelBits
                    && f.preview_text.contains("LOVELYPNG-SECRET-LSB-WATERMARK-2026")),
            "forensics_lab must detect Red LSB watermark"
        );
        assert!(
            fl_rep
                .findings
                .iter()
                .any(|f| f.category == DeepSearchCategory::IendTrailing
                    && f.preview_text.contains("LOVELYPNG_HIDDEN_TRAILER")),
            "forensics_lab must detect IEND trailing payload"
        );

        // 2. Clean built-in samples must yield ZERO false positives
        for clean_id in ["studio_demo", "pixel_palette", "ai_artwork", "bouncing_apng"] {
            let doc = generate_sample_png(clean_id).unwrap();
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep = run_deep_search(&doc, Some(&dec.image));
            assert!(
                rep.findings.is_empty(),
                "clean sample '{clean_id}' produced unexpected findings: {:?}",
                rep.findings.iter().map(|f| (&f.category, &f.headline_en, &f.preview_text)).collect::<Vec<_>>()
            );
        }

        // 3. Synthetic Chunk CRC side-channel stego (misc43 style)
        let mut crc_pixels = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..64u32 {
                crc_pixels.push(((x * 37 + y * 17) ^ (x * y)) as u8);
                crc_pixels.push(((x * 13 + y * 53) & 0xFF) as u8);
                crc_pixels.push((((x + 3) * 29 + y * 7) & 0xFF) as u8);
                crc_pixels.push(255);
            }
        }
        let mut crc_doc = build_png_document_from_rgba(64, 64, &crc_pixels, 6, Some(0)).unwrap();
        crc_doc.split_idat_chunks(32).unwrap();
        let msg = b"ctfshow{synthetic_crc_deep_test}"; // 32 bytes = 8 IDAT CRCs
        let idat_ids: Vec<_> = crc_doc
            .chunks_of_type(ChunkType::IDAT)
            .map(|c| c.id)
            .collect();
        for (i, ch4) in msg.chunks_exact(4).enumerate() {
            crc_doc
                .set_chunk_crc(idat_ids[i], u32::from_be_bytes([ch4[0], ch4[1], ch4[2], ch4[3]]))
                .unwrap();
        }
        let crc_rep = run_deep_search(&crc_doc, None);
        let crc_hit = crc_rep
            .findings
            .iter()
            .find(|f| f.category == DeepSearchCategory::ChunkSideChannel)
            .expect("must detect IDAT CRC side-channel");
        assert_eq!(
            crc_hit.copy_text.as_deref(),
            Some("ctfshow{synthetic_crc_deep_test}")
        );
        assert!(!crc_hit.proof_steps.is_empty());
        let DeepSearchTarget::ChunkStructure {
            ref chunk_indices, ..
        } = crc_hit.target
        else {
            panic!("expected ChunkStructure target");
        };
        assert_eq!(chunk_indices.len(), 8);

        // 4. Synthetic Unused IDAT hidden PNG (misc12 style)
        let mut cover = build_png_document_from_rgba(16, 16, &vec![40u8; 16 * 16 * 4], 6, Some(0))
            .unwrap();
        let secret = build_png_document_from_rgba(16, 16, &vec![200u8; 16 * 16 * 4], 6, Some(0))
            .unwrap();
        let secret_idat = secret.first_chunk(ChunkType::IDAT).unwrap().data.clone();
        cover.insert_chunk(2, ChunkType::IDAT, secret_idat).unwrap();
        let idat_rep = run_deep_search(&cover, None);
        let idat_hit = idat_rep
            .findings
            .iter()
            .find(|f| f.category == DeepSearchCategory::UnusedIdatStream)
            .expect("must detect unused IDAT hidden PNG");
        assert!(idat_hit.openable_png_bytes.is_some());
        assert!(idat_hit.headline_zh.contains("16×16"));
        assert!(!idat_hit.method_zh.contains("流 流"));
        assert_eq!(
            idat_hit.method_zh,
            "主图 Zlib 流结束标记 (StreamEnd) 后的附加隐藏 Zlib 数据流"
        );
        assert_eq!(idat_hit.proof_steps.len(), 3);
        let DeepSearchTarget::ChunkStructure {
            ref preview_png_bytes,
            ref chunk_indices,
            file_offset,
            ..
        } = idat_hit.target
        else {
            panic!("expected ChunkStructure target");
        };
        assert!(preview_png_bytes.is_some());
        assert!(!chunk_indices.is_empty());
        assert!(file_offset.is_some());

        // 5. Synthetic APNG with flash frames AND varying offsets
        let mut apng_doc = generate_sample_png("bouncing_apng").unwrap();
        // Make frame #3 (0-based index 2) a 1ms flash frame while others stay 100ms
        crate::apng::update_frame_delay(&mut apng_doc, 2, 1, 1000).unwrap();
        // Give 16 frames varying offsets by duplicating frames if needed -> test flash first
        let apng_rep = run_deep_search(&apng_doc, None);
        let flash_hit = apng_rep
            .findings
            .iter()
            .find(|f| matches!(f.target, DeepSearchTarget::ApngFlashFrames { .. }))
            .expect("must detect synthetic APNG flash frame");
        assert!(flash_hit.where_zh.contains("#3"));
        assert!(!flash_hit.proof_steps.is_empty());
        if let DeepSearchTarget::ApngFlashFrames {
            ref frame_indices,
            normal_delay_ms,
            ..
        } = flash_hit.target
        {
            assert_eq!(frame_indices, &vec![2]);
            assert!(normal_delay_ms >= 50);
        }
    }

    #[test]
    fn spotlight_overlay_renders_region_halo_bitplane_xray_and_subtle_amplify() {
        let mut img = RgbaImageBuffer {
            width: 64,
            height: 32,
            pixels: vec![255u8; 64 * 32 * 4],
        };
        // Embed a 1-row LSB strip along row 0 (pixels 0..24)
        for x in 0..24u32 {
            let v = if x % 2 == 0 { 254 } else { 255 };
            img.set_pixel(x, 0, [v, 255, 255, 255]);
        }
        let loc = PixelStegoLocation {
            image_width: 64,
            image_height: 32,
            scan_order: ZstegScanOrder::Xy,
            bit_depth: 8,
            channel_masks: [0x01, 0, 0, 0],
            channel_masks_high: [0; 4],
            channel_order: [0, 1, 2, 3],
            channel_count: 1,
            msb_first: true,
            start_pixel: (0, 0),
            end_pixel: (23, 0),
            bbox: (0, 0, 23, 0),
            start_bit_index: 0,
            bit_count: 24,
            pixel_count: 24,
            total_pixels: 64 * 32,
            payload_byte_len: 3,
            payload_byte_offset: 0,
        };

        // 1. RegionSpotlight: carrying pixel is bright cyan-tinted, halo row (y=1) glows, far background (y=20) is dimmed slate
        let spot = render_stego_spotlight_overlay(&img, &loc, StegoOverlayVisualMode::RegionSpotlight);
        let p_carry = spot.get_pixel(5, 0).unwrap();
        let p_halo = spot.get_pixel(5, 1).unwrap();
        let p_bg = spot.get_pixel(5, 20).unwrap();
        assert!(p_carry[2] > 230 && p_carry[1] > 200, "carrying pixel should be bright cyan-tinted: {p_carry:?}");
        assert!(p_halo[2] > p_bg[2] + 40, "thin-strip 3px halo must visibly glow above background: halo={p_halo:?}, bg={p_bg:?}");
        assert!(p_bg[0] < 130 && p_bg[1] < 130 && p_bg[2] < 140, "background must be dimmed: {p_bg:?}");

        // 2. BitPlaneXray: even R=254 (bit 0 = 0) -> dark charcoal, odd R=255 (bit 0 = 1) -> crisp white
        let xray = render_stego_spotlight_overlay(&img, &loc, StegoOverlayVisualMode::BitPlaneXray);
        assert_eq!(xray.get_pixel(0, 0).unwrap(), [12, 18, 30, 255]);
        assert_eq!(xray.get_pixel(1, 0).unwrap(), [240, 248, 255, 255]);

        // 3. SubtleAmplify delegates directly to render_subtle_diff_overlay
        let subtle = render_stego_spotlight_overlay(&img, &loc, StegoOverlayVisualMode::SubtleAmplify);
        assert_eq!(subtle, render_subtle_diff_overlay(&img));
    }

    #[test]
    fn deep_search_verifies_real_ctfshow_challenges_read_only_when_present() {
        let base = std::path::Path::new(r"E:\LovelyPNG\ctf_challenges\ctfshow");
        if !base.exists() {
            return;
        }

        let load_zip_png = |zip_name: &str| -> Option<Vec<u8>> {
            let p = base.join(zip_name);
            if !p.exists() {
                return None;
            }
            let raw = std::fs::read(&p).ok()?;
            let (entries, _) = parse_zip_archive(&raw);
            entries
                .into_iter()
                .find(|(n, _)| n.to_ascii_lowercase().ends_with(".png"))
                .map(|(_, data)| data)
        };

        // 1. misc12 (unused IDAT hidden 900x150 PNG)
        if let Some(png12) = load_zip_png("misc12.zip") {
            let doc = PngDocument::from_bytes(&png12).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep
                .findings
                .iter()
                .find(|f| f.category == DeepSearchCategory::UnusedIdatStream && f.openable_png_bytes.is_some())
                .expect("misc12 must find hidden openable PNG");
            assert!(hit.headline_zh.contains("900×150"));
            assert!(!hit.method_zh.contains("流 流"));
            assert_eq!(hit.proof_steps.len(), 3);
        }

        // 2. misc13 (non-empty IEND offset pointer + stride-2 flag)
        if let Some(png13) = load_zip_png("misc13.zip") {
            let doc = PngDocument::from_bytes(&png13).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep.findings.first().expect("misc13 top finding");
            assert_eq!(hit.category, DeepSearchCategory::UnusedIdatStream);
            assert_eq!(
                hit.copy_text.as_deref(),
                Some("ctfshow{ae6e3ea48f518b7e42d7de6f412f839a}")
            );
            assert!(hit.proof_steps.len() >= 3);
        }

        // 3. misc17 (unused IDAT BZip2 -> 900x150 PNG)
        if let Some(png17) = load_zip_png("misc17.zip") {
            let doc = PngDocument::from_bytes(&png17).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep
                .findings
                .iter()
                .find(|f| f.category == DeepSearchCategory::UnusedIdatStream && f.openable_png_bytes.is_some())
                .expect("misc17 must find BZip2 openable PNG");
            assert!(hit.headline_zh.contains("900×150"));
        }

        // 4. misc38 (APNG flash frames #9, #17, #36, #40)
        if let Some(png38) = load_zip_png("misc38.zip") {
            let doc = PngDocument::from_bytes(&png38).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep
                .findings
                .iter()
                .find(|f| matches!(f.target, DeepSearchTarget::ApngFlashFrames { .. }))
                .expect("misc38 must detect APNG flash frames");
            assert!(hit.where_zh.contains("#9") && hit.where_zh.contains("#40"));
            assert_eq!(hit.proof_steps.len(), 4);
            for step in &hit.proof_steps {
                if let Some(rc) = step.result_char.as_deref() {
                    assert!(
                        !rc.trim_start().starts_with('→'),
                        "proof step result_char must not duplicate leading arrow: {rc:?}"
                    );
                }
            }
        }

        // 5. misc40 (APNG fcTL delay_num text)
        if let Some(png40) = load_zip_png("misc40.zip") {
            let doc = PngDocument::from_bytes(&png40).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep
                .findings
                .iter()
                .find(|f| matches!(f.target, DeepSearchTarget::ApngDelayText { .. }))
                .expect("misc40 must detect APNG delay text");
            assert_eq!(
                hit.copy_text.as_deref(),
                Some("ctfshow{95ca0297dff0f6b1bdaca394a6fcb95b}")
            );
            assert!(!hit.proof_steps.is_empty());
        }

        // 6. misc43 (IDAT CRC-32 BE side-channel)
        if let Some(png43) = load_zip_png("misc43.zip") {
            let doc = PngDocument::from_bytes(&png43).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep.findings.first().expect("misc43 top finding");
            assert_eq!(hit.category, DeepSearchCategory::ChunkSideChannel);
            assert_eq!(
                hit.copy_text.as_deref(),
                Some("ctfshow{6eb2589ffff5e390fe6b87504dbc0892}")
            );
            assert_eq!(hit.proof_steps.len(), 4);
            for step in &hit.proof_steps {
                if let Some(rc) = step.result_char.as_deref() {
                    assert!(
                        !rc.trim_start().starts_with('→'),
                        "proof step result_char must not duplicate leading arrow: {rc:?}"
                    );
                }
            }
        }

        // 7. misc45 (pixel-buffer BMP GZIP -> 900x150 PNG)
        if let Some(png45) = load_zip_png("misc45.zip") {
            let doc = PngDocument::from_bytes(&png45).unwrap();
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep = run_deep_search(&doc, Some(&dec.image));
            let hit = rep
                .findings
                .iter()
                .find(|f| f.category == DeepSearchCategory::PixelBufferFile)
                .expect("misc45 must detect pixel-buffer carved GZIP PNG");
            assert!(hit.openable_png_bytes.is_some());
            assert!(matches!(
                hit.target,
                DeepSearchTarget::PixelBufferCarved {
                    preview_png_bytes: Some(_),
                    ..
                }
            ));
        }

        // 8. misc47 (APNG varying offsets scatter plot)
        if let Some(png47) = load_zip_png("misc47.zip") {
            let doc = PngDocument::from_bytes(&png47).unwrap();
            let rep = run_deep_search(&doc, None);
            let hit = rep
                .findings
                .iter()
                .find(|f| matches!(f.target, DeepSearchTarget::ApngOffsetPlot { .. }))
                .expect("misc47 must detect APNG offset plot");
            if let DeepSearchTarget::ApngOffsetPlot { frame_count, .. } = hit.target {
                assert_eq!(frame_count, 563);
            }
            assert_eq!(hit.proof_steps.len(), 4);
            for step in &hit.proof_steps {
                if let Some(rc) = step.result_char.as_deref() {
                    assert!(
                        !rc.trim_start().starts_with('→'),
                        "proof step result_char must not duplicate leading arrow: {rc:?}"
                    );
                }
            }
        }

        // 9. misc53, misc54, misc55, misc56 (exact PixelStegoLocation + real-pixel binary proof!)
        for (fname, expected_flag, expected_order, expected_first_chars) in [
            (
                "misc53.png",
                "ctfshow{69830d5a3a3b5006f7b11193e9bc22a2}",
                ZstegScanOrder::Xy,
                ["'c'", "'t'", "'f'", "'s'"],
            ),
            (
                "misc54.png",
                "ctfshow{b1f8ab24b8ca223d0affbf372ba0e4fa}",
                ZstegScanOrder::Yx,
                ["'c'", "'t'", "'f'", "'s'"],
            ),
            (
                "misc55.png",
                "ctfshow{daf256838e19a19d9e7b0a69642ad5ee}",
                ZstegScanOrder::YxBottomUp,
                ["'P' (ZIP)", "'K' (ZIP)", "0x03 (ZIP)", "0x04 (ZIP)"],
            ),
            (
                "misc56.png",
                "ctfshow{1b30c28a5fca6cec5886b1d2cc8b1263}",
                ZstegScanOrder::Xy,
                ["'c'", "'t'", "'f'", "'s'"],
            ),
        ] {
            let p = base.join(fname);
            if !p.exists() {
                continue;
            }
            let raw = std::fs::read(&p).unwrap();
            let doc = PngDocument::from_bytes(&raw).unwrap();
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep = run_deep_search(&doc, Some(&dec.image));
            let top = rep.findings.first().unwrap_or_else(|| panic!("{fname}: no finding"));
            assert_eq!(top.category, DeepSearchCategory::PixelBits, "{fname}");
            assert_eq!(top.copy_text.as_deref(), Some(expected_flag), "{fname}");

            let DeepSearchTarget::PixelRegion(ref loc) = top.target else {
                panic!("{fname}: expected PixelRegion target");
            };
            assert_eq!(loc.scan_order, expected_order, "{fname} scan_order");
            assert!(loc.pixel_count > 0 && loc.pixel_count <= loc.total_pixels);
            assert_eq!(top.proof_steps.len(), 4, "{fname} proof steps");
            for (step, &exp_ch) in top.proof_steps.iter().zip(expected_first_chars.iter()) {
                assert_eq!(
                    step.result_char.as_deref(),
                    Some(exp_ch),
                    "{fname} proof step mismatch: {step:?}"
                );
                assert!(!step.bit_samples.is_empty(), "{fname} bit_samples empty");
                // Confirm every StegoBitSample raw_value matches the real decoded image pixel
                for s in &step.bit_samples {
                    let px = dec.image.get_pixel(s.pixel.0, s.pixel.1).unwrap();
                    assert_eq!(px[s.channel_index], s.raw_value, "{fname} raw_value mismatch");
                }
            }
            if fname == "misc55.png" {
                assert_eq!(loc.start_pixel.1, dec.image.height - 1, "misc55 starts at bottom-left");
            }
            // Confirm spotlight overlay renders cleanly in all 3 modes
            for mode in [
                StegoOverlayVisualMode::RegionSpotlight,
                StegoOverlayVisualMode::BitPlaneXray,
                StegoOverlayVisualMode::SubtleAmplify,
            ] {
                let ov = render_stego_spotlight_overlay(&dec.image, loc, mode);
                assert_eq!((ov.width, ov.height), (dec.image.width, dec.image.height));
            }
        }
    }

    #[test]
    fn deep_search_polish_no_double_arrow_dup_stream_or_exclamations() {
        use crate::{build_png_document_from_rgba, ChunkType};

        // 1. Multibyte UTF-8 straddling 4-byte IDAT CRC boundary (misc43 style)
        let mut pixels = Vec::with_capacity(64 * 64 * 4);
        for y in 0..64u32 {
            for x in 0..64u32 {
                pixels.push(((x * 29 + y * 13) ^ (x * y)) as u8);
                pixels.push(((x * 11 + y * 47) & 0xFF) as u8);
                pixels.push((((x + 5) * 19 + y * 7) & 0xFF) as u8);
                pixels.push(255);
            }
        }
        let mut crc_doc = build_png_document_from_rgba(64, 64, &pixels, 6, Some(0)).unwrap();
        crc_doc.split_idat_chunks(32).unwrap();
        // "哇" = E5 93 87 (3 bytes), so first 4 bytes are E5 93 87 E5 (straddles UTF-8 boundary)
        let utf8_msg = "哇哇ctfshow{utf8_crc_polish_test_ok}".as_bytes();
        let idat_ids: Vec<_> = crc_doc
            .chunks_of_type(ChunkType::IDAT)
            .map(|c| c.id)
            .collect();
        for (i, ch4) in utf8_msg.chunks_exact(4).enumerate() {
            crc_doc
                .set_chunk_crc(idat_ids[i], u32::from_be_bytes([ch4[0], ch4[1], ch4[2], ch4[3]]))
                .unwrap();
        }
        let crc_rep = run_deep_search(&crc_doc, None);
        let crc_hit = crc_rep
            .findings
            .iter()
            .find(|f| f.category == DeepSearchCategory::ChunkSideChannel)
            .expect("must detect multibyte UTF-8 IDAT CRC side-channel");
        assert!(!crc_hit.proof_steps.is_empty());
        assert_eq!(crc_hit.proof_steps[0].result_char.as_deref(), Some("\"哇\""));
        assert!(crc_hit.proof_steps[0].detail_zh.contains("→ \"哇\""));
        for step in &crc_hit.proof_steps {
            if let Some(rc) = step.result_char.as_deref() {
                assert!(
                    !rc.trim_start().starts_with('→'),
                    "result_char must not start with arrow: {rc:?}"
                );
            }
        }

        // 2. Verify no exclamation marks in Deep Search copy (LSB + CRC)
        let mut lsb_img = RgbaImageBuffer {
            width: 128,
            height: 24,
            pixels: vec![120u8; 128 * 24 * 4],
        };
        embed_bits_in_order(
            &mut lsb_img,
            ZstegScanOrder::Xy,
            &[(0, &[0]), (1, &[0]), (2, &[0])],
            b"ctfshow{no_exclamation_in_explain_text}\0",
            true,
        );
        let lsb_doc = build_png_document_from_rgba(
            lsb_img.width,
            lsb_img.height,
            &lsb_img.pixels,
            6,
            Some(0),
        )
        .unwrap();
        let lsb_rep = run_deep_search(&lsb_doc, Some(&lsb_img));
        assert!(!lsb_rep.findings.is_empty());
        for f in lsb_rep.findings.iter().chain(crc_rep.findings.iter()) {
            for field in [
                &f.headline_zh,
                &f.headline_en,
                &f.where_zh,
                &f.where_en,
                &f.method_zh,
                &f.method_en,
                &f.explain_zh,
                &f.explain_en,
            ] {
                assert!(
                    !field.contains('!') && !field.contains('！'),
                    "unexpected exclamation mark in user-facing string: {field:?}"
                );
            }
        }
    }

    fn build_synthetic_raw_png(
        ihdr: crate::types::IhdrInfo,
        raw_scanlines: &[u8],
        plte: Option<&[u8]>,
    ) -> PngDocument {
        use crate::types::ChunkType;
        use flate2::write::ZlibEncoder;
        use flate2::Compression;
        use std::io::Write;

        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw_scanlines).unwrap();
        let idat = enc.finish().unwrap();

        let mut doc = PngDocument::new_empty();
        let mut idx = 0;
        doc.insert_chunk(idx, ChunkType::IHDR, ihdr.to_bytes().to_vec())
            .unwrap();
        idx += 1;
        if let Some(pal) = plte {
            doc.insert_chunk(idx, ChunkType::PLTE, pal.to_vec())
                .unwrap();
            idx += 1;
        }
        doc.insert_chunk(idx, ChunkType::IDAT, idat).unwrap();
        idx += 1;
        doc.insert_chunk(idx, ChunkType::IEND, Vec::new()).unwrap();
        doc
    }

    fn assert_finding_has_no_exclamations(f: &DeepSearchFinding) {
        for field in [
            &f.headline_zh,
            &f.headline_en,
            &f.where_zh,
            &f.where_en,
            &f.method_zh,
            &f.method_en,
            &f.explain_zh,
            &f.explain_en,
        ] {
            assert!(
                !field.contains('!') && !field.contains('！'),
                "unexpected exclamation mark in finding field: {field:?}"
            );
        }
        for step in &f.proof_steps {
            for field in [&step.title_zh, &step.title_en, &step.detail_zh, &step.detail_en] {
                assert!(
                    !field.contains('!') && !field.contains('！'),
                    "unexpected exclamation mark in proof step: {field:?}"
                );
            }
        }
    }

    #[test]
    fn native_16bit_low_byte_bit_plane_custom_extract_deep_search_and_xray() {
        use crate::types::IhdrInfo;

        let w = 64u32;
        let h = 16u32;
        let ihdr = IhdrInfo {
            width: w,
            height: h,
            bit_depth: 16,
            color_type: ColorType::Rgb,
            compression: 0,
            filter: 0,
            interlace: 0,
        };

        // Hide ctfshow flag exclusively in 16-bit Red low-byte Bit 0 (high byte stays constant 0x80!)
        let flag = b"ctfshow{16bit_low_byte_lsb_secret}\0";
        let mut flag_bits = Vec::with_capacity(flag.len() * 8);
        for &b in flag {
            for shift in (0..8).rev() {
                flag_bits.push((b >> shift) & 1);
            }
        }

        let mut raw = Vec::new();
        for y in 0..h {
            raw.push(0); // Filter None
            for x in 0..w {
                let px_idx = (y * w + x) as usize;
                let r_lo = flag_bits.get(px_idx).copied().unwrap_or(0);
                // High byte is always 0x80 (even -> Bit 8 = 0 everywhere!)
                let r16: u16 = (0x80u16 << 8) | u16::from(r_lo);
                let g16: u16 = 0x6000;
                let b16: u16 = 0x4000;
                raw.extend_from_slice(&r16.to_be_bytes());
                raw.extend_from_slice(&g16.to_be_bytes());
                raw.extend_from_slice(&b16.to_be_bytes());
            }
        }

        let doc = build_synthetic_raw_png(ihdr, &raw, None);
        let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let ns = dec
            .native_samples
            .as_ref()
            .expect("16-bit decode must populate native_samples");
        assert_eq!(ns.bit_depth, 16);

        // 1. render_bit_plane_native(..., bit 0) reveals exact low-byte signal while bit 8 is completely clean
        let bp0 = render_bit_plane_native(&dec.image, Some(ns), BitPlaneChannel::Red, 0);
        let bp8 = render_bit_plane_native(&dec.image, Some(ns), BitPlaneChannel::Red, 8);
        let bp15 = render_bit_plane_native(&dec.image, Some(ns), BitPlaneChannel::Red, 15);
        // 'c' = 0x63 = 0b0110_0011 -> pixel 0 is 0 (12), pixel 1 is 1 (255), pixel 2 is 1 (255)
        assert_eq!(bp0.get_pixel(0, 0).unwrap(), [12, 12, 12, 255]);
        assert_eq!(bp0.get_pixel(1, 0).unwrap(), [255, 255, 255, 255]);
        assert_eq!(bp0.get_pixel(2, 0).unwrap(), [255, 255, 255, 255]);
        // High byte is 0x80 everywhere: bit 8 = 0 (clean uniform dark), bit 15 = 1 (clean uniform white)
        for x in 0..16u32 {
            assert_eq!(bp8.get_pixel(x, 0).unwrap(), [12, 12, 12, 255]);
            assert_eq!(bp15.get_pixel(x, 0).unwrap(), [255, 255, 255, 255]);
        }

        // 2. CustomLsbConfig 16-bit helpers & extract_custom_lsb_native
        let mut cfg = CustomLsbConfig {
            channel_masks: [0; 4],
            channel_masks_high: [0; 4],
            channel_order: [0, 1, 2, 3],
            channel_count: 1,
            scan_order: ZstegScanOrder::Xy,
            msb_first: true,
            invert: false,
            max_bytes: 64,
        };
        cfg.set_bit(0, 0, true);
        assert!(cfg.has_bit(0, 0));
        assert!(!cfg.has_bit(0, 8));
        assert_eq!(cfg.mask16(0), 0x0001);
        let res_lo = extract_custom_lsb_native(&dec.image, Some(ns), &cfg);
        assert!(res_lo
            .ascii_preview
            .starts_with("ctfshow{16bit_low_byte_lsb_secret}"));

        // Switching to bit 8 (high-byte LSB) yields all zeros
        cfg.set_bit(0, 0, false);
        cfg.set_bit(0, 8, true);
        assert_eq!(cfg.mask16(0), 0x0100);
        assert!(cfg.has_bit(0, 8));
        let res_hi = extract_custom_lsb_native(&dec.image, Some(ns), &cfg);
        assert!(res_hi.bytes.iter().all(|&b| b == 0));

        // 3. run_deep_search (8-bit only) misses the low-byte secret; run_deep_search_native finds it
        let rep_8 = run_deep_search(&doc, Some(&dec.image));
        assert!(
            rep_8.findings.is_empty(),
            "8-bit deep search must not see 16-bit low-byte stego"
        );

        let rep_16 = run_deep_search_native(&doc, Some(&dec.image), Some(ns));
        let top = rep_16
            .findings
            .first()
            .expect("run_deep_search_native must detect 16-bit low-byte flag");
        assert_eq!(top.category, DeepSearchCategory::PixelBits);
        assert_eq!(
            top.copy_text.as_deref(),
            Some("ctfshow{16bit_low_byte_lsb_secret}")
        );
        assert!(top.explain_zh.contains("65536"));
        assert_finding_has_no_exclamations(top);

        let DeepSearchTarget::PixelRegion(ref loc) = top.target else {
            panic!("expected PixelRegion target for 16-bit finding");
        };
        assert_eq!(loc.bit_depth, 16);
        assert_eq!(loc.channel_masks, [1, 0, 0, 0]);
        assert_eq!(loc.channel_masks_high, [0; 4]);
        assert_eq!(top.proof_steps.len(), 4);
        assert_eq!(top.proof_steps[0].result_char.as_deref(), Some("'c'"));
        assert_eq!(top.proof_steps[1].result_char.as_deref(), Some("'t'"));
        assert_eq!(top.proof_steps[2].result_char.as_deref(), Some("'f'"));
        assert_eq!(top.proof_steps[3].result_char.as_deref(), Some("'s'"));

        // 4. to_custom_lsb_config & BitPlaneXray overlay reproduce the exact 16-bit signal
        let replay = extract_custom_lsb_native(&dec.image, Some(ns), &loc.to_custom_lsb_config());
        assert!(replay
            .ascii_preview
            .starts_with("ctfshow{16bit_low_byte_lsb_secret}"));

        let xray = render_stego_spotlight_overlay_native(
            &dec.image,
            Some(ns),
            loc,
            StegoOverlayVisualMode::BitPlaneXray,
        );
        assert_eq!(xray.get_pixel(0, 0).unwrap(), [12, 18, 30, 255]); // bit 0 = 0
        assert_eq!(xray.get_pixel(1, 0).unwrap(), [240, 248, 255, 255]); // bit 0 = 1
    }

    #[test]
    fn sub8bit_scanline_padding_stego_detected_for_1bit_and_4bit_with_proof_steps() {
        use crate::types::IhdrInfo;

        // 1. 1-bit Grayscale PNG, width=5 -> 3 trailing padding bits per row
        // Hide "ctfshow{pad1}" (13 bytes = 104 bits -> needs ceil(104/3) = 35 rows)
        {
            let msg = b"ctfshow{pad1}";
            let mut bits = Vec::new();
            for &b in msg {
                for s in (0..8).rev() {
                    bits.push((b >> s) & 1);
                }
            }
            let h = 40u32;
            let ihdr = IhdrInfo {
                width: 5,
                height: h,
                bit_depth: 1,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let mut raw = Vec::new();
            let mut bit_pos = 0usize;
            for _y in 0..h {
                raw.push(0); // Filter None
                let mut pad = 0u8;
                for _ in 0..3 {
                    let b = bits.get(bit_pos).copied().unwrap_or(0);
                    pad = (pad << 1) | b;
                    bit_pos += 1;
                }
                // Top 5 bits = visible pixels (10101), bottom 3 bits = hidden padding
                raw.push(0b1010_1000 | pad);
            }

            let doc = build_synthetic_raw_png(ihdr, &raw, None);
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            let hit = rep
                .findings
                .iter()
                .find(|f| f.headline_zh == "非 8-bit 扫描行尾填充位藏匿数据")
                .expect("must detect 1-bit scanline trailing padding-bit stego");
            assert_eq!(hit.copy_text.as_deref(), Some("ctfshow{pad1}"));
            assert!(hit.where_zh.contains("3 位"));
            assert!(hit.proof_steps.len() >= 4);
            assert_finding_has_no_exclamations(hit);
        }

        // 2. 4-bit Indexed PNG, width=3 -> 4 trailing padding bits per row (nibble/row)
        // Hide "ctfshow{pad4_nibble}" (20 bytes = 40 nibbles = 40 rows)
        {
            let msg = b"ctfshow{pad4_nibble}";
            let h = (msg.len() * 2) as u32;
            let ihdr = IhdrInfo {
                width: 3,
                height: h,
                bit_depth: 4,
                color_type: ColorType::Indexed,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let plte = [0u8, 0, 0, 255, 255, 255, 120, 180, 240, 240, 120, 80];
            let mut raw = Vec::new();
            for (row_idx, nibble) in msg
                .iter()
                .flat_map(|&b| [(b >> 4) & 0x0F, b & 0x0F])
                .enumerate()
            {
                raw.push(0); // Filter None
                let b0 = ((row_idx as u8 & 1) << 4) | 0x02; // pixels 0 & 1
                let b1 = 0x30 | nibble; // pixel 2 = 3, trailing 4-bit pad = nibble
                raw.push(b0);
                raw.push(b1);
            }

            let doc = build_synthetic_raw_png(ihdr, &raw, Some(&plte));
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            let hit = rep
                .findings
                .iter()
                .find(|f| f.headline_zh == "非 8-bit 扫描行尾填充位藏匿数据")
                .expect("must detect 4-bit scanline trailing padding-bit stego");
            assert_eq!(hit.copy_text.as_deref(), Some("ctfshow{pad4_nibble}"));
            assert!(hit.where_zh.contains("4 位"));
            assert!(hit.proof_steps.len() >= 4);
            assert_finding_has_no_exclamations(hit);
        }
    }

    #[test]
    fn native_sub8bit_bitplane_extraction_and_deep_search_work() {
        use crate::types::IhdrInfo;

        // 4-bit Grayscale PNG hiding flag in native bit 0
        let w = 64u32;
        let h = 8u32;
        let flag = b"ctfshow{gray4_native_lsb}\0";
        let mut bits = Vec::new();
        for &b in flag {
            for s in (0..8).rev() {
                bits.push((b >> s) & 1);
            }
        }
        let ihdr = IhdrInfo {
            width: w,
            height: h,
            bit_depth: 4,
            color_type: ColorType::Grayscale,
            compression: 0,
            filter: 0,
            interlace: 0,
        };
        let mut raw = Vec::new();
        for y in 0..h {
            raw.push(0);
            for x_pair in 0..(w / 2) {
                let p0 = (y * w + x_pair * 2) as usize;
                let p1 = p0 + 1;
                let s0 = 0b1010 | bits.get(p0).copied().unwrap_or(0);
                let s1 = 0b1010 | bits.get(p1).copied().unwrap_or(0);
                raw.push((s0 << 4) | s1);
            }
        }
        let doc = build_synthetic_raw_png(ihdr, &raw, None);
        let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
        let ns = dec.native_samples.as_ref().unwrap();

        // Bit 0 reflects embedded flag, bit 3 is constant 1 (0b1010)
        let bp0 = render_bit_plane_native(&dec.image, Some(ns), BitPlaneChannel::Red, 0);
        let bp3 = render_bit_plane_native(&dec.image, Some(ns), BitPlaneChannel::Red, 3);
        assert_eq!(bp0.get_pixel(0, 0).unwrap(), [12, 12, 12, 255]); // 'c' MSB = 0
        assert_eq!(bp0.get_pixel(1, 0).unwrap(), [255, 255, 255, 255]); // 'c' bit 6 = 1
        assert_eq!(bp3.get_pixel(0, 0).unwrap(), [255, 255, 255, 255]);

        let rep = run_deep_search_native(&doc, Some(&dec.image), Some(ns));
        let top = rep.findings.first().expect("must find 4-bit native LSB flag");
        assert_eq!(top.copy_text.as_deref(), Some("ctfshow{gray4_native_lsb}"));
        let DeepSearchTarget::PixelRegion(ref loc) = top.target else {
            panic!("expected PixelRegion");
        };
        assert_eq!(loc.bit_depth, 4);
        assert_finding_has_no_exclamations(top);

        let extracted = extract_custom_lsb_native(&dec.image, Some(ns), &loc.to_custom_lsb_config());
        assert!(extracted
            .ascii_preview
            .starts_with("ctfshow{gray4_native_lsb}"));
    }

    #[test]
    fn clean_1_2_4_8_16bit_synthetic_pngs_produce_zero_false_positives() {
        use crate::samples::generate_sample_png;
        use crate::types::IhdrInfo;

        // 1. Clean 1-bit Grayscale (odd width=13 with zeroed trailing padding bits)
        {
            let ihdr = IhdrInfo {
                width: 13,
                height: 24,
                bit_depth: 1,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let mut raw = Vec::new();
            for y in 0..24u32 {
                raw.push(0);
                let byte0 = if y % 2 == 0 { 0xAA } else { 0x55 };
                let byte1 = if y % 2 == 0 { 0xA8 } else { 0x50 }; // low 3 padding bits strictly 0
                raw.push(byte0);
                raw.push(byte1);
            }
            let doc = build_synthetic_raw_png(ihdr, &raw, None);
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            assert!(
                rep.findings.is_empty(),
                "clean 1-bit PNG produced false positive(s): {:?}",
                rep.findings.iter().map(|f| (&f.headline_en, &f.preview_text)).collect::<Vec<_>>()
            );
        }

        // 2. Clean 2-bit Grayscale (width=11 -> 2 trailing padding bits, all 0)
        {
            let ihdr = IhdrInfo {
                width: 11,
                height: 24,
                bit_depth: 2,
                color_type: ColorType::Grayscale,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let mut raw = Vec::new();
            for y in 0..24u32 {
                raw.push(0);
                raw.push(0x1B ^ ((y & 1) as u8 * 0x55));
                raw.push(0xE4);
                raw.push(0xD8); // low 2 padding bits = 00
            }
            let doc = build_synthetic_raw_png(ihdr, &raw, None);
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            assert!(
                rep.findings.is_empty(),
                "clean 2-bit PNG produced false positive(s): {:?}",
                rep.findings.iter().map(|f| (&f.headline_en, &f.preview_text)).collect::<Vec<_>>()
            );
        }

        // 3. Clean 4-bit Indexed (width=15 -> 4 trailing padding bits, all 0)
        {
            let ihdr = IhdrInfo {
                width: 15,
                height: 24,
                bit_depth: 4,
                color_type: ColorType::Indexed,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            let mut plte = Vec::new();
            for i in 0..16u8 {
                plte.extend_from_slice(&[i * 16, 255 - i * 16, i.wrapping_mul(37)]);
            }
            let mut raw = Vec::new();
            for y in 0..24u32 {
                raw.push(0);
                for x_pair in 0..7u32 {
                    let i0 = ((x_pair * 2 + y) & 0x0F) as u8;
                    let i1 = ((x_pair * 2 + 1 + y) & 0x0F) as u8;
                    raw.push((i0 << 4) | i1);
                }
                let last_px = ((14 + y) & 0x0F) as u8;
                raw.push(last_px << 4); // low 4 padding bits strictly 0
            }
            let doc = build_synthetic_raw_png(ihdr, &raw, Some(&plte));
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            assert!(
                rep.findings.is_empty(),
                "clean 4-bit PNG produced false positive(s): {:?}",
                rep.findings.iter().map(|f| (&f.headline_en, &f.preview_text)).collect::<Vec<_>>()
            );
        }

        // 4. Clean 16-bit RGBA linear gradient & PRNG noise (both must have 0 false positives)
        {
            let w = 256u32;
            let h = 16u32;
            let ihdr = IhdrInfo {
                width: w,
                height: h,
                bit_depth: 16,
                color_type: ColorType::Rgba,
                compression: 0,
                filter: 0,
                interlace: 0,
            };
            // Smooth 16-bit ramp where low byte traverses 0..=255 (including 65..=90 'A'..'Z')!
            let mut raw = Vec::new();
            for y in 0..h {
                raw.push(0);
                for x in 0..w {
                    let r = ((y * 256) + x) as u16;
                    let g = (x * 257) as u16;
                    let b = ((255 - x) * 257) as u16;
                    let a = 0xFFFFu16;
                    raw.extend_from_slice(&r.to_be_bytes());
                    raw.extend_from_slice(&g.to_be_bytes());
                    raw.extend_from_slice(&b.to_be_bytes());
                    raw.extend_from_slice(&a.to_be_bytes());
                }
            }
            let doc = build_synthetic_raw_png(ihdr, &raw, None);
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            assert!(
                rep.findings.is_empty(),
                "clean 16-bit gradient PNG produced false positive(s): {:?}",
                rep.findings.iter().map(|f| (&f.headline_en, &f.preview_text)).collect::<Vec<_>>()
            );
        }

        // 5. Built-in clean samples via run_deep_search_native
        for clean_id in ["studio_demo", "pixel_palette", "ai_artwork", "bouncing_apng"] {
            let doc = generate_sample_png(clean_id).unwrap();
            let dec = decode_document(&doc, &PreviewOptions::default()).unwrap();
            let rep =
                run_deep_search_native(&doc, Some(&dec.image), dec.native_samples.as_ref());
            assert!(
                rep.findings.is_empty(),
                "clean sample '{clean_id}' produced false positive(s): {:?}",
                rep.findings.iter().map(|f| (&f.headline_en, &f.preview_text)).collect::<Vec<_>>()
            );
        }
    }
}
