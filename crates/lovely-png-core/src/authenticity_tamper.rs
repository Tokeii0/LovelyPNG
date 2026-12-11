use crate::similarity::{
    compute_image_similarity, render_similarity_diff_image, resize_rgba_bilinear,
    SimilarityAlignMode, SimilarityDiffVisualMode,
};
use crate::types::{CoreError, RgbaImageBuffer};
use image::codecs::jpeg::JpegEncoder;
use image::{ExtendedColorType, ImageFormat};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, VecDeque};
use std::f32::consts::PI;

/// Default JPEG re-compression quality for Error Level Analysis (`50..=98`).
pub const DEFAULT_ELA_QUALITY: u8 = 90;
/// Default visual amplification scale for Error Level Analysis (`1.0..=40.0`).
pub const DEFAULT_ELA_SCALE: f32 = 15.0;

const MAX_ELA_WORK_DIM: u32 = 1600;
const MAX_GHOST_WORK_DIM: u32 = 384;
const MAX_COPY_MOVE_WORK_DIM: u32 = 384;
const GHOST_PROBE_QUALITIES: [u8; 5] = [65, 75, 82, 88, 94];

// ---------------------------------------------------------------------------
// Shared Public Data Types
// ---------------------------------------------------------------------------

/// Localized suspicious region reported by ELA or JPEG Block-Grid / Ghost forensics,
/// expressed in original image pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TamperRegion {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Normalized region anomaly intensity (`0.0..=1.0`).
    pub score: f32,
    pub label_zh: String,
    pub label_en: String,
}

/// Output of Error Level Analysis (`analyze_ela`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ElaReport {
    pub quality: u8,
    pub scale: f32,
    pub mean_error: f32,
    pub std_error: f32,
    pub p95_error: f32,
    pub max_error: f32,
    /// Normalized ELA anomaly score (`0.0..=100.0`).
    pub anomaly_score: f32,
    pub grid_w: usize,
    pub grid_h: usize,
    /// Row-major `grid_w * grid_h` edge-weighted local ELA z-scores.
    pub grid_z_scores: Vec<f32>,
    /// Detected anomalous ELA hotspots in original image pixel coordinates.
    pub hotspot_rects: Vec<TamperRegion>,
    pub summary_zh: String,
    pub summary_en: String,
}

/// Output of JPEG 8x8 block-grid alignment and multi-quality Ghost analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlockGridReport {
    /// Strength of periodic 8x8 JPEG block-boundary artifacts (`0.0..=100.0`).
    pub blockiness_score: f32,
    /// Raw ratio of dominant boundary excess energy over non-boundary phases (`>= 0.0`).
    pub blockiness_ratio: f32,
    /// Detected 8x8 block-grid crop offset `(offset_x, offset_y)` in `0..8`.
    /// Uncropped standard JPEG aligns at `(0, 0)`.
    pub dominant_offset: (u8, u8),
    /// True when strong 8x8 JPEG blocking is present with a non-zero grid offset,
    /// indicating probable cropping after JPEG compression.
    pub is_cropped_grid: bool,
    /// Spatial double-compression divergence score (`0.0..=100.0`) across probe qualities.
    pub ghost_variance_score: f32,
    pub tile_grid_w: usize,
    pub tile_grid_h: usize,
    /// Row-major `tile_grid_w * tile_grid_h` combined tile anomaly intensities (`0.0..=1.0`).
    pub tile_anomaly_scores: Vec<f32>,
    /// Regions exhibiting local 8x8 phase mismatch or JPEG ghost divergence.
    pub suspicious_regions: Vec<TamperRegion>,
    /// Combined block-grid and double-compression anomaly score (`0.0..=100.0`).
    pub anomaly_score: f32,
    pub summary_zh: String,
    pub summary_en: String,
}

/// A validated copy-move cloned patch pair in original image pixel coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyMoveMatch {
    pub src_x: u32,
    pub src_y: u32,
    pub dst_x: u32,
    pub dst_y: u32,
    pub width: u32,
    pub height: u32,
    pub block_count: usize,
    /// Patch similarity percentage (`0.0..=100.0`) derived from verified RGB RMSE.
    pub similarity: f32,
}

/// Output of Copy-Move clone detection (`detect_copy_move`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CopyMoveReport {
    pub matches: Vec<CopyMoveMatch>,
    pub total_cloned_blocks: usize,
    /// Overall clone tampering score (`0.0..=100.0`).
    pub anomaly_score: f32,
    pub work_dims: (u32, u32),
    pub summary_zh: String,
    pub summary_en: String,
}

/// Forensic comparison between the main image and an embedded EXIF IFD1 JPEG thumbnail.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExifThumbnailReport {
    pub thumb_width: u32,
    pub thumb_height: u32,
    /// Best-matching clockwise rotation applied to the thumbnail (`0`, `90`, `180`, or `270`).
    pub best_rotation_deg: u16,
    /// Best-orientation structural similarity (`0.0..=1.0`).
    pub ssim: f32,
    /// Best-orientation 64-bit pHash Hamming distance (`0..=64`).
    pub phash_distance: u32,
    /// Best-orientation PSNR in dB (`None` if lossless identical).
    pub psnr_db: Option<f32>,
    /// True when even the best rotation yields `ssim < 0.72` or `phash_distance > 14`.
    pub mismatch_detected: bool,
    /// Normalized thumbnail-mismatch anomaly score (`0.0..=100.0`).
    pub anomaly_score: f32,
    /// Decoded EXIF thumbnail rotated to `best_rotation_deg`.
    pub thumbnail_rgba: RgbaImageBuffer,
    /// Amplified pixel-difference visualization aligned to the best orientation.
    pub diff_rgba: RgbaImageBuffer,
    pub summary_zh: String,
    pub summary_en: String,
}

// ---------------------------------------------------------------------------
// Internal Pixel & JPEG Utilities
// ---------------------------------------------------------------------------

#[inline]
fn is_valid_buffer(img: &RgbaImageBuffer) -> bool {
    if img.width == 0 || img.height == 0 {
        return false;
    }
    let expected = (img.width as usize)
        .saturating_mul(img.height as usize)
        .saturating_mul(4);
    img.pixels.len() >= expected
}

#[inline]
fn cap_dims(w: u32, h: u32, max_dim: u32) -> (u32, u32) {
    if w <= max_dim && h <= max_dim {
        return (w, h);
    }
    if w >= h {
        let new_h = (((h as u64) * (max_dim as u64)) / (w as u64)).max(1) as u32;
        (max_dim, new_h)
    } else {
        let new_w = (((w as u64) * (max_dim as u64)) / (h as u64)).max(1) as u32;
        (new_w, max_dim)
    }
}

/// Extracts an RGB8 byte buffer from an RGBA8 image, compositing translucent pixels
/// over a neutral gray matte (`128`) so JPEG re-encoding never introduces spurious alpha noise.
fn rgba_to_rgb_bytes(img: &RgbaImageBuffer) -> Vec<u8> {
    let pixel_count = (img.width as usize).saturating_mul(img.height as usize);
    let mut rgb = Vec::with_capacity(pixel_count.saturating_mul(3));
    for px in img.pixels[..pixel_count * 4].chunks_exact(4) {
        let a = px[3];
        if a == 255 {
            rgb.push(px[0]);
            rgb.push(px[1]);
            rgb.push(px[2]);
        } else {
            let af = a as u16;
            let inv = 255u16 - af;
            rgb.push(((px[0] as u16 * af + 128 * inv + 127) / 255) as u8);
            rgb.push(((px[1] as u16 * af + 128 * inv + 127) / 255) as u8);
            rgb.push(((px[2] as u16 * af + 128 * inv + 127) / 255) as u8);
        }
    }
    rgb
}

/// Pure-Rust JPEG encode + decode roundtrip at the given quality (`1..=100`).
/// Returns decoded RGB8 bytes of length `width * height * 3`.
fn jpeg_roundtrip_rgb(rgb: &[u8], width: u32, height: u32, quality: u8) -> Result<Vec<u8>, CoreError> {
    let mut encoded = Vec::with_capacity((rgb.len() / 4).max(1024));
    let mut encoder = JpegEncoder::new_with_quality(&mut encoded, quality);
    encoder
        .encode(rgb, width, height, ExtendedColorType::Rgb8)
        .map_err(|e| CoreError::CompressionFailed(format!("JPEG encode failed: {e}")))?;

    let decoded = image::load_from_memory_with_format(&encoded, ImageFormat::Jpeg)
        .map_err(|e| CoreError::DecompressionFailed(format!("JPEG decode failed: {e}")))?;
    let rgb_img = decoded.to_rgb8();
    if rgb_img.width() != width || rgb_img.height() != height {
        return Err(CoreError::InvalidChunkData(format!(
            "JPEG roundtrip dimension mismatch: expected {}x{}, got {}x{}",
            width,
            height,
            rgb_img.width(),
            rgb_img.height()
        )));
    }
    Ok(rgb_img.into_raw())
}

#[inline]
fn rgb_luminance(r: u8, g: u8, b: u8) -> f32 {
    0.299 * (r as f32) + 0.587 * (g as f32) + 0.114 * (b as f32)
}

#[inline]
fn lerp_rgb(c0: [u8; 3], c1: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    [
        ((c0[0] as f32) * inv + (c1[0] as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((c0[1] as f32) * inv + (c1[1] as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
        ((c0[2] as f32) * inv + (c1[2] as f32) * t)
            .round()
            .clamp(0.0, 255.0) as u8,
    ]
}

/// Forensic heatmap palette: Deep Navy -> Teal -> Amber -> Coral Red.
#[inline]
fn forensic_heatmap_rgb(t: f32) -> [u8; 3] {
    const DEEP_NAVY: [u8; 3] = [10, 18, 38];
    const TEAL: [u8; 3] = [14, 148, 166];
    const AMBER: [u8; 3] = [245, 166, 35];
    const CORAL_RED: [u8; 3] = [244, 63, 94];

    let v = t.clamp(0.0, 1.0);
    if v < 0.32 {
        lerp_rgb(DEEP_NAVY, TEAL, v / 0.32)
    } else if v < 0.68 {
        lerp_rgb(TEAL, AMBER, (v - 0.32) / 0.36)
    } else {
        lerp_rgb(AMBER, CORAL_RED, (v - 0.68) / 0.32)
    }
}

fn median_f32(values: &[f32]) -> f32 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let mid = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[mid]
    } else {
        0.5 * (sorted[mid - 1] + sorted[mid])
    }
}

/// Computes `(median, mad)` where `mad = median(|x - median|)`.
fn median_and_mad(values: &[f32]) -> (f32, f32) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let med = median_f32(values);
    let devs: Vec<f32> = values.iter().map(|v| (v - med).abs()).collect();
    let mad = median_f32(&devs);
    (med, mad)
}

/// Groups 8-connected anomalous grid cells (`scores[idx] >= threshold`) into merged
/// `TamperRegion` rectangles mapped back to original image dimensions.
#[allow(clippy::too_many_arguments)]
fn cluster_grid_regions(
    scores: &[f32],
    grid_w: usize,
    grid_h: usize,
    threshold: f32,
    orig_w: u32,
    orig_h: u32,
    max_regions: usize,
    label_zh: &str,
    label_en: &str,
) -> Vec<TamperRegion> {
    if grid_w == 0 || grid_h == 0 || scores.len() < grid_w * grid_h || orig_w == 0 || orig_h == 0 {
        return Vec::new();
    }

    let mut visited = vec![false; grid_w * grid_h];
    let mut regions = Vec::new();
    let mut queue = VecDeque::new();

    for sy in 0..grid_h {
        for sx in 0..grid_w {
            let start = sy * grid_w + sx;
            if visited[start] || scores[start] < threshold {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push_back((sx, sy));

            let mut min_gx = sx;
            let mut max_gx = sx;
            let mut min_gy = sy;
            let mut max_gy = sy;
            let mut peak = scores[start];
            let mut sum = 0.0_f32;
            let mut count = 0usize;

            while let Some((cx, cy)) = queue.pop_front() {
                let s = scores[cy * grid_w + cx];
                if s > peak {
                    peak = s;
                }
                sum += s;
                count += 1;
                min_gx = min_gx.min(cx);
                max_gx = max_gx.max(cx);
                min_gy = min_gy.min(cy);
                max_gy = max_gy.max(cy);

                let ny0 = cy.saturating_sub(1);
                let ny1 = (cy + 1).min(grid_h - 1);
                let nx0 = cx.saturating_sub(1);
                let nx1 = (cx + 1).min(grid_w - 1);
                for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        let nidx = ny * grid_w + nx;
                        if !visited[nidx] && scores[nidx] >= threshold {
                            visited[nidx] = true;
                            queue.push_back((nx, ny));
                        }
                    }
                }
            }

            let x0 = ((min_gx as u64 * orig_w as u64) / grid_w as u64) as u32;
            let y0 = ((min_gy as u64 * orig_h as u64) / grid_h as u64) as u32;
            let x1 = ((((max_gx + 1) as u64) * orig_w as u64) / grid_w as u64)
                .min(orig_w as u64) as u32;
            let y1 = ((((max_gy + 1) as u64) * orig_h as u64) / grid_h as u64)
                .min(orig_h as u64) as u32;

            let rw = x1.saturating_sub(x0).max(1);
            let rh = y1.saturating_sub(y0).max(1);
            let mean_score = if count > 0 { sum / count as f32 } else { peak };
            let combined = (0.65 * peak + 0.35 * mean_score).clamp(0.0, 1.0);

            regions.push(TamperRegion {
                x: x0,
                y: y0,
                width: rw,
                height: rh,
                score: combined,
                label_zh: label_zh.to_string(),
                label_en: label_en.to_string(),
            });
        }
    }

    regions.sort_by(|a, b| b.score.total_cmp(&a.score));
    regions.truncate(max_regions);
    regions
}

/// Samples a row-major `grid_w x grid_h` scalar field bilinearly at image pixel `(x, y)`.
#[inline]
fn sample_grid_bilinear(
    grid: &[f32],
    grid_w: usize,
    grid_h: usize,
    x: usize,
    y: usize,
    img_w: usize,
    img_h: usize,
) -> f32 {
    if grid_w == 0 || grid_h == 0 || grid.len() < grid_w * grid_h || img_w == 0 || img_h == 0 {
        return 0.0;
    }
    let gx = (((x as f32) + 0.5) * (grid_w as f32) / (img_w as f32) - 0.5)
        .clamp(0.0, (grid_w - 1) as f32);
    let gy = (((y as f32) + 0.5) * (grid_h as f32) / (img_h as f32) - 0.5)
        .clamp(0.0, (grid_h - 1) as f32);
    let x0 = gx.floor() as usize;
    let y0 = gy.floor() as usize;
    let x1 = (x0 + 1).min(grid_w - 1);
    let y1 = (y0 + 1).min(grid_h - 1);
    let fx = gx - x0 as f32;
    let fy = gy - y0 as f32;

    let v00 = grid[y0 * grid_w + x0];
    let v10 = grid[y0 * grid_w + x1];
    let v01 = grid[y1 * grid_w + x0];
    let v11 = grid[y1 * grid_w + x1];
    let top = v00 * (1.0 - fx) + v10 * fx;
    let bot = v01 * (1.0 - fx) + v11 * fx;
    top * (1.0 - fy) + bot * fy
}

#[inline]
fn blend_pixel(buf: &mut RgbaImageBuffer, x: i32, y: i32, color: [u8; 3], alpha: f32) {
    if x < 0 || y < 0 || x >= buf.width as i32 || y >= buf.height as i32 || alpha <= 0.0 {
        return;
    }
    let a = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - a;
    let off = ((y as usize) * (buf.width as usize) + (x as usize)) * 4;
    if off + 4 <= buf.pixels.len() {
        buf.pixels[off] = ((buf.pixels[off] as f32) * inv + (color[0] as f32) * a)
            .round()
            .clamp(0.0, 255.0) as u8;
        buf.pixels[off + 1] = ((buf.pixels[off + 1] as f32) * inv + (color[1] as f32) * a)
            .round()
            .clamp(0.0, 255.0) as u8;
        buf.pixels[off + 2] = ((buf.pixels[off + 2] as f32) * inv + (color[2] as f32) * a)
            .round()
            .clamp(0.0, 255.0) as u8;
        buf.pixels[off + 3] = 255;
    }
}

fn draw_rect_outline(
    buf: &mut RgbaImageBuffer,
    rect: (u32, u32, u32, u32),
    thickness: u32,
    color: [u8; 3],
    alpha: f32,
) {
    let (x, y, w, h) = rect;
    if w == 0 || h == 0 || buf.width == 0 || buf.height == 0 {
        return;
    }
    let x0 = x.min(buf.width.saturating_sub(1));
    let y0 = y.min(buf.height.saturating_sub(1));
    let x1 = x.saturating_add(w).min(buf.width).saturating_sub(1);
    let y1 = y.saturating_add(h).min(buf.height).saturating_sub(1);
    let t = thickness.max(1);

    for dt in 0..t {
        let top_y = y0.saturating_add(dt).min(y1);
        let bot_y = y1.saturating_sub(dt).max(y0);
        for px in x0..=x1 {
            blend_pixel(buf, px as i32, top_y as i32, color, alpha);
            if bot_y != top_y {
                blend_pixel(buf, px as i32, bot_y as i32, color, alpha);
            }
        }

        let left_x = x0.saturating_add(dt).min(x1);
        let right_x = x1.saturating_sub(dt).max(x0);
        for py in y0.saturating_add(t)..=y1.saturating_sub(t) {
            blend_pixel(buf, left_x as i32, py as i32, color, alpha);
            if right_x != left_x {
                blend_pixel(buf, right_x as i32, py as i32, color, alpha);
            }
        }
    }
}

fn fill_rect_tint(
    buf: &mut RgbaImageBuffer,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    color: [u8; 3],
    alpha: f32,
) {
    let x0 = x.min(buf.width);
    let y0 = y.min(buf.height);
    let x1 = x.saturating_add(w).min(buf.width);
    let y1 = y.saturating_add(h).min(buf.height);
    for py in y0..y1 {
        for px in x0..x1 {
            blend_pixel(buf, px as i32, py as i32, color, alpha);
        }
    }
}

/// Anti-aliased Xiaolin Wu line with gradient color from `c0` to `c1`.
fn draw_aa_line_gradient(
    buf: &mut RgbaImageBuffer,
    p0: (f32, f32),
    p1: (f32, f32),
    c0: [u8; 3],
    c1: [u8; 3],
    alpha: f32,
) {
    let (mut x0, mut y0) = p0;
    let (mut x1, mut y1) = p1;
    let steep = (y1 - y0).abs() > (x1 - x0).abs();
    let mut swapped = false;
    if steep {
        std::mem::swap(&mut x0, &mut y0);
        std::mem::swap(&mut x1, &mut y1);
    }
    if x0 > x1 {
        std::mem::swap(&mut x0, &mut x1);
        std::mem::swap(&mut y0, &mut y1);
        swapped = true;
    }

    let dx = x1 - x0;
    let dy = y1 - y0;
    let gradient = if dx.abs() < 1e-4 { 1.0 } else { dy / dx };

    let x_start = x0.round() as i32;
    let x_end = x1.round() as i32;
    let span = (x_end - x_start).max(1) as f32;
    let mut intery = y0 + gradient * ((x_start as f32) - x0);

    for px in x_start..=x_end {
        let mut t = ((px - x_start) as f32 / span).clamp(0.0, 1.0);
        if swapped {
            t = 1.0 - t;
        }
        let col = lerp_rgb(c0, c1, t);
        let y_int = intery.floor() as i32;
        let frac = intery - (y_int as f32);
        let w0 = (1.0 - frac) * alpha;
        let w1 = frac * alpha;

        if steep {
            blend_pixel(buf, y_int, px, col, w0);
            blend_pixel(buf, y_int + 1, px, col, w1);
        } else {
            blend_pixel(buf, px, y_int, col, w0);
            blend_pixel(buf, px, y_int + 1, col, w1);
        }
        intery += gradient;
    }
}

fn draw_filled_circle_marker(
    buf: &mut RgbaImageBuffer,
    cx: f32,
    cy: f32,
    radius: f32,
    fill: [u8; 3],
    outline: [u8; 3],
) {
    let outer = radius + 1.5;
    let r_ceil = outer.ceil() as i32;
    let icx = cx.round() as i32;
    let icy = cy.round() as i32;

    for dy in -r_ceil..=r_ceil {
        for dx in -r_ceil..=r_ceil {
            let px = icx + dx;
            let py = icy + dy;
            let dist = ((px as f32 - cx).hypot(py as f32 - cy)).max(0.0);
            if dist <= radius {
                let cov = (radius + 0.5 - dist).clamp(0.0, 1.0);
                blend_pixel(buf, px, py, fill, cov);
            } else if dist <= outer {
                let cov = (outer + 0.5 - dist).clamp(0.0, 1.0);
                blend_pixel(buf, px, py, outline, cov * 0.92);
            }
        }
    }
}

// ===========================================================================
// 1. ELA (Error Level Analysis) Engine
// ===========================================================================

fn compute_ela_error_plane(
    img: &RgbaImageBuffer,
    quality: u8,
) -> Result<(u32, u32, Vec<u8>, Vec<f32>), CoreError> {
    let (work_w, work_h) = cap_dims(img.width, img.height, MAX_ELA_WORK_DIM);
    let owned_work;
    let work = if work_w == img.width && work_h == img.height {
        img
    } else {
        owned_work = resize_rgba_bilinear(img, work_w, work_h);
        &owned_work
    };

    let orig_rgb = rgba_to_rgb_bytes(work);
    let reencoded_rgb = jpeg_roundtrip_rgb(&orig_rgb, work_w, work_h, quality)?;
    let pixel_count = (work_w as usize).saturating_mul(work_h as usize);
    let mut err_plane = Vec::with_capacity(pixel_count);

    for i in 0..pixel_count {
        let o = i * 3;
        let dr = orig_rgb[o].abs_diff(reencoded_rgb[o]) as f32;
        let dg = orig_rgb[o + 1].abs_diff(reencoded_rgb[o + 1]) as f32;
        let db = orig_rgb[o + 2].abs_diff(reencoded_rgb[o + 2]) as f32;
        err_plane.push((dr + dg + db) / 3.0);
    }

    Ok((work_w, work_h, orig_rgb, err_plane))
}

/// Runs Error Level Analysis (ELA) on an RGBA8 image by re-compressing to JPEG at `quality`
/// (`50..=98`, default `90`), computing per-pixel RGB absolute error statistics, and locating
/// spatially anomalous hotspots via edge-gradient-weighted local z-scores.
pub fn analyze_ela(img: &RgbaImageBuffer, quality: u8, scale: f32) -> ElaReport {
    let q = quality.clamp(50, 98);
    let sc = if scale.is_finite() {
        scale.clamp(1.0, 40.0)
    } else {
        DEFAULT_ELA_SCALE
    };

    if !is_valid_buffer(img) {
        return ElaReport {
            quality: q,
            scale: sc,
            mean_error: 0.0,
            std_error: 0.0,
            p95_error: 0.0,
            max_error: 0.0,
            anomaly_score: 0.0,
            grid_w: 0,
            grid_h: 0,
            grid_z_scores: Vec::new(),
            hotspot_rects: Vec::new(),
            summary_zh: "图像尺寸为空，无法执行误差级别分析 (ELA)。".to_string(),
            summary_en: "Empty image buffer; unable to run Error Level Analysis (ELA).".to_string(),
        };
    }

    let (work_w, work_h, orig_rgb, err_plane) = match compute_ela_error_plane(img, q) {
        Ok(res) => res,
        Err(_) => {
            return ElaReport {
                quality: q,
                scale: sc,
                mean_error: 0.0,
                std_error: 0.0,
                p95_error: 0.0,
                max_error: 0.0,
                anomaly_score: 0.0,
                grid_w: 0,
                grid_h: 0,
                grid_z_scores: Vec::new(),
                hotspot_rects: Vec::new(),
                summary_zh: "JPEG 重压缩探针初始化失败，未生成 ELA 异常结论。".to_string(),
                summary_en: "JPEG recompression probe failed; no ELA anomalies reported."
                    .to_string(),
            };
        }
    };

    let w = work_w as usize;
    let h = work_h as usize;
    let n = err_plane.len();

    // Global error statistics + exact O(N) 1024-bin histogram for p95
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut max_err = 0.0_f32;
    let mut hist = [0u64; 1024];

    for &e in &err_plane {
        let ef = e as f64;
        sum += ef;
        sum_sq += ef * ef;
        if e > max_err {
            max_err = e;
        }
        let bin = ((e * 4.0).round() as usize).min(1023);
        hist[bin] += 1;
    }

    let mean_error = if n > 0 { (sum / n as f64) as f32 } else { 0.0 };
    let var = if n > 0 {
        (sum_sq / n as f64 - (mean_error as f64) * (mean_error as f64)).max(0.0)
    } else {
        0.0
    };
    let std_error = var.sqrt() as f32;

    let target_95 = ((n as f64) * 0.95).ceil() as u64;
    let mut acc = 0u64;
    let mut p95_error = max_err;
    for (bin, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc >= target_95 {
            p95_error = (bin as f32) * 0.25;
            break;
        }
    }

    // Precompute luminance plane for edge-gradient weighting
    let mut lum = vec![0.0_f32; n];
    for (i, dst) in lum.iter_mut().enumerate() {
        let o = i * 3;
        *dst = rgb_luminance(orig_rgb[o], orig_rgb[o + 1], orig_rgb[o + 2]);
    }

    // Spatial grid (8..=16 cells per axis when image permits)
    let grid_w = if w >= 64 { (w / 16).clamp(8, 16) } else { (w / 8).clamp(1, 8) };
    let grid_h = if h >= 64 { (h / 16).clamp(8, 16) } else { (h / 8).clamp(1, 8) };
    let cell_count = grid_w * grid_h;

    let mut cell_mean_err = vec![0.0_f32; cell_count];
    let mut cell_weighted_err = vec![0.0_f32; cell_count];
    let mut cell_lum_var = vec![0.0_f32; cell_count];

    for gy in 0..grid_h {
        let y0 = (gy * h) / grid_h;
        let y1 = (((gy + 1) * h) / grid_h).max(y0 + 1).min(h);
        for gx in 0..grid_w {
            let x0 = (gx * w) / grid_w;
            let x1 = (((gx + 1) * w) / grid_w).max(x0 + 1).min(w);

            let mut s_err = 0.0_f64;
            let mut s_werr = 0.0_f64;
            let mut s_lum = 0.0_f64;
            let mut s_lum2 = 0.0_f64;
            let mut cnt = 0usize;

            for y in y0..y1 {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                for x in x0..x1 {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let idx = y * w + x;

                    let gx_lum = (lum[y * w + xp] - lum[y * w + xm]).abs();
                    let gy_lum = (lum[yp * w + x] - lum[ym * w + x]).abs();
                    let grad = gx_lum + gy_lum;

                    let e = err_plane[idx];
                    // Dampen pure high-contrast natural edges/text so they do not masquerade as splices
                    let edge_weight = 1.0 / (1.0 + (grad / 48.0).min(3.5));
                    s_err += e as f64;
                    s_werr += (e * edge_weight) as f64;

                    let lv = lum[idx] as f64;
                    s_lum += lv;
                    s_lum2 += lv * lv;
                    cnt += 1;
                }
            }

            let cidx = gy * grid_w + gx;
            if cnt > 0 {
                let cf = cnt as f64;
                cell_mean_err[cidx] = (s_err / cf) as f32;
                cell_weighted_err[cidx] = (s_werr / cf) as f32;
                let mu = s_lum / cf;
                cell_lum_var[cidx] = (s_lum2 / cf - mu * mu).max(0.0) as f32;
            }
        }
    }

    // Build baseline from non-flat cells (ignoring pure solid borders), falling back to all cells
    let non_flat_vals: Vec<f32> = (0..cell_count)
        .filter(|&i| cell_lum_var[i] >= 12.0 || cell_mean_err[i] >= 0.4)
        .map(|i| cell_weighted_err[i])
        .collect();
    let baseline_slice: &[f32] = if non_flat_vals.len() >= 4 {
        &non_flat_vals
    } else {
        &cell_weighted_err
    };

    let (median_werr, mad_werr) = median_and_mad(baseline_slice);
    let robust_sigma = (1.4826 * mad_werr).max(0.30);

    let mut grid_z_scores = vec![0.0_f32; cell_count];
    let mut normalized_hotspot_grid = vec![0.0_f32; cell_count];
    let mut hotspot_cell_count = 0usize;
    let mut max_z = 0.0_f32;
    let mut max_ratio = 1.0_f32;

    for i in 0..cell_count {
        // Ignore pure flat borders with virtually zero ELA residual
        if cell_mean_err[i] < 1.15 || cell_lum_var[i] < 8.0 {
            continue;
        }
        let delta = (cell_weighted_err[i] - median_werr).max(0.0);
        let abs_gate = (delta / 1.1).clamp(0.0, 1.0);
        let z = (delta / robust_sigma) * abs_gate;
        grid_z_scores[i] = z;

        let ratio = cell_weighted_err[i] / median_werr.max(0.25);
        if z > max_z {
            max_z = z;
        }
        if ratio > max_ratio {
            max_ratio = ratio;
        }

        if z >= 2.8 && ratio >= 1.45 && cell_mean_err[i] >= 1.6 {
            hotspot_cell_count += 1;
            normalized_hotspot_grid[i] = ((z - 2.0) / 6.0).clamp(0.25, 1.0);
        }
    }

    let hotspot_fraction = if cell_count > 0 {
        hotspot_cell_count as f32 / cell_count as f32
    } else {
        0.0
    };

    // If >65% of cells are bright, that indicates globally noisy texture rather than local splice
    let hotspot_rects = if hotspot_cell_count > 0 && hotspot_fraction <= 0.65 {
        cluster_grid_regions(
            &normalized_hotspot_grid,
            grid_w,
            grid_h,
            0.25,
            img.width,
            img.height,
            8,
            "ELA 高误差热点",
            "ELA High-Error Hotspot",
        )
    } else {
        Vec::new()
    };

    let anomaly_score = if hotspot_rects.is_empty() {
        // Mild baseline score when no localized hotspot cluster exists
        ((max_z - 1.5).max(0.0) * 6.5).clamp(0.0, 22.0)
    } else {
        let z_term = ((max_z - 2.4) * 11.5).clamp(0.0, 62.0);
        let ratio_term = ((max_ratio - 1.4) * 14.0).clamp(0.0, 28.0);
        let area_penalty = if hotspot_fraction > 0.45 {
            1.0 - ((hotspot_fraction - 0.45) / 0.25).clamp(0.0, 0.5)
        } else {
            1.0
        };
        ((24.0 + z_term + ratio_term) * area_penalty).clamp(0.0, 98.0)
    };

    let (summary_zh, summary_en) = if anomaly_score >= 55.0 && !hotspot_rects.is_empty() {
        (
            format!(
                "在 Q={} 重压缩探针下检出 {} 处显著 ELA 高误差热点（全局均值 {:.2}，峰值局部 Z={:.1}），局部压缩历史与周边背景存在明显断层，疑似后期拼接或局部重绘。",
                q,
                hotspot_rects.len(),
                mean_error,
                max_z
            ),
            format!(
                "Detected {} prominent ELA high-error hotspot(s) at Q={} (mean error {:.2}, peak local Z={:.1}), indicating inconsistent local compression history consistent with splicing or local editing.",
                hotspot_rects.len(),
                q,
                mean_error,
                max_z
            ),
        )
    } else if !hotspot_rects.is_empty() || anomaly_score >= 28.0 {
        (
            format!(
                "Q={} 重压缩分析发现 {} 处中度 ELA 误差偏高区域（均值 {:.2}，95 分位 {:.2}），建议结合原图边缘与 JPEG 块网格视图进一步核验。",
                q,
                hotspot_rects.len(),
                mean_error,
                p95_error
            ),
            format!(
                "ELA at Q={} found {} moderate error-level anomaly region(s) (mean {:.2}, p95 {:.2}). Cross-check against natural edges and the JPEG block-grid view.",
                q,
                hotspot_rects.len(),
                mean_error,
                p95_error
            ),
        )
    } else {
        (
            format!(
                "Q={} 重压缩下全图误差分布较均匀（均值 {:.2}，标准差 {:.2}），未发现明显的局部拼接高误差热点。",
                q, mean_error, std_error
            ),
            format!(
                "Error levels are spatially consistent at Q={} (mean {:.2}, std {:.2}) with no distinct localized splicing hotspots.",
                q, mean_error, std_error
            ),
        )
    };

    ElaReport {
        quality: q,
        scale: sc,
        mean_error,
        std_error,
        p95_error,
        max_error: max_err,
        anomaly_score,
        grid_w,
        grid_h,
        grid_z_scores,
        hotspot_rects,
        summary_zh,
        summary_en,
    }
}

/// Renders an interactive ELA forensic heatmap (`Deep Navy -> Teal -> Amber -> Coral Red`)
/// matching the input image's dimensions. Inputs exceeding `1600px` are processed on a downscaled
/// working buffer for `<120ms` interactive responsiveness and bilinearly upscaled back.
pub fn render_ela_overlay(img: &RgbaImageBuffer, quality: u8, scale: f32) -> RgbaImageBuffer {
    if !is_valid_buffer(img) {
        return RgbaImageBuffer::new_transparent(img.width, img.height);
    }
    let q = quality.clamp(50, 98);
    let sc = if scale.is_finite() {
        scale.clamp(1.0, 40.0)
    } else {
        DEFAULT_ELA_SCALE
    };

    let (work_w, work_h, _orig_rgb, err_plane) = match compute_ela_error_plane(img, q) {
        Ok(res) => res,
        Err(_) => return RgbaImageBuffer::new_transparent(img.width, img.height),
    };

    let pixel_count = (work_w as usize).saturating_mul(work_h as usize);
    let mut pixels = vec![0u8; pixel_count.saturating_mul(4)];
    for (i, &e) in err_plane.iter().enumerate() {
        let norm = ((e * sc) / 255.0).clamp(0.0, 1.0);
        // Subtle gamma curve lifts faint forensic differences without saturating highlights
        let mapped = norm.powf(0.82);
        let rgb = forensic_heatmap_rgb(mapped);
        let off = i * 4;
        pixels[off] = rgb[0];
        pixels[off + 1] = rgb[1];
        pixels[off + 2] = rgb[2];
        pixels[off + 3] = 255;
    }

    let work_overlay = RgbaImageBuffer {
        width: work_w,
        height: work_h,
        pixels,
    };

    if work_w == img.width && work_h == img.height {
        work_overlay
    } else {
        resize_rgba_bilinear(&work_overlay, img.width, img.height)
    }
}

// ===========================================================================
// 2. JPEG 8x8 Block Grid & Double-Compression Ghost Detector
// ===========================================================================

struct PhaseStats {
    h_mean: [f32; 8],
    v_mean: [f32; 8],
    ox: u8,
    oy: u8,
    h_ratio: f32,
    v_ratio: f32,
    h_peak: f32,
    v_peak: f32,
}

/// Computes 8-phase 2nd-order cross-boundary discontinuity statistics over a sub-rectangle
/// `[x0..x1, y0..y1]` of a luminance plane `lum` of dimensions `(w, h)`.
///
/// Phase index `p = (8 - ((pos + 1) % 8)) % 8` corresponds directly to the crop offset
/// applied to an originally `(0, 0)`-aligned JPEG 8x8 grid.
fn compute_phase_stats_rect(
    lum: &[f32],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
) -> PhaseStats {
    let mut h_sum = [0.0_f64; 8];
    let mut h_cnt = [0u64; 8];
    let mut v_sum = [0.0_f64; 8];
    let mut v_cnt = [0u64; 8];

    // Horizontal cross-boundary discontinuity between x and x+1 (requires x-1 and x+2)
    let hx0 = x0.max(1);
    let hx1 = x1.min(w.saturating_sub(2));
    for y in y0..y1.min(h) {
        let row = y * w;
        for x in hx0..hx1 {
            let ym1 = lum[row + x - 1];
            let y0v = lum[row + x];
            let y1v = lum[row + x + 1];
            let y2v = lum[row + x + 2];

            let d_left = (y0v - ym1).abs();
            let d_cross = (y1v - y0v).abs();
            let d_right = (y2v - y1v).abs();

            // Skip strong natural edges (> 45 luma) so periodic JPEG blocking stands out cleanly
            if d_cross > 45.0 || d_left > 45.0 || d_right > 45.0 {
                continue;
            }
            let excess = (d_cross - 0.5 * (d_left + d_right)).clamp(0.0, 24.0);
            let phase = (8 - ((x + 1) % 8)) % 8;
            h_sum[phase] += excess as f64;
            h_cnt[phase] += 1;
        }
    }

    // Vertical cross-boundary discontinuity between y and y+1 (requires y-1 and y+2)
    let vy0 = y0.max(1);
    let vy1 = y1.min(h.saturating_sub(2));
    for y in vy0..vy1 {
        let phase = (8 - ((y + 1) % 8)) % 8;
        let row_m1 = (y - 1) * w;
        let row_0 = y * w;
        let row_1 = (y + 1) * w;
        let row_2 = (y + 2) * w;
        for x in x0..x1.min(w) {
            let ym1 = lum[row_m1 + x];
            let y0v = lum[row_0 + x];
            let y1v = lum[row_1 + x];
            let y2v = lum[row_2 + x];

            let d_top = (y0v - ym1).abs();
            let d_cross = (y1v - y0v).abs();
            let d_bot = (y2v - y1v).abs();

            if d_cross > 45.0 || d_top > 45.0 || d_bot > 45.0 {
                continue;
            }
            let excess = (d_cross - 0.5 * (d_top + d_bot)).clamp(0.0, 24.0);
            v_sum[phase] += excess as f64;
            v_cnt[phase] += 1;
        }
    }

    let mut h_mean = [0.0_f32; 8];
    let mut v_mean = [0.0_f32; 8];
    for p in 0..8 {
        if h_cnt[p] > 0 {
            h_mean[p] = (h_sum[p] / h_cnt[p] as f64) as f32;
        }
        if v_cnt[p] > 0 {
            v_mean[p] = (v_sum[p] / v_cnt[p] as f64) as f32;
        }
    }

    let (ox, h_peak, h_ratio) = best_phase_and_ratio(&h_mean);
    let (oy, v_peak, v_ratio) = best_phase_and_ratio(&v_mean);

    PhaseStats {
        h_mean,
        v_mean,
        ox,
        oy,
        h_ratio,
        v_ratio,
        h_peak,
        v_peak,
    }
}

fn best_phase_and_ratio(means: &[f32; 8]) -> (u8, f32, f32) {
    let mut best_p = 0usize;
    let mut best_v = means[0];
    for (p, &v) in means.iter().enumerate().skip(1) {
        if v > best_v {
            best_v = v;
            best_p = p;
        }
    }
    let other_sum: f32 = means
        .iter()
        .enumerate()
        .filter(|&(p, _)| p != best_p)
        .map(|(_, &v)| v)
        .sum();
    let other_mean = other_sum / 7.0;
    let ratio = if best_v < 0.025 {
        1.0
    } else {
        best_v / other_mean.max(0.015)
    };
    (best_p as u8, best_v, ratio)
}

#[inline]
fn ratio_at_phase(means: &[f32; 8], phase: u8) -> f32 {
    let p = (phase as usize) % 8;
    let v = means[p];
    if v < 0.02 {
        return 1.0;
    }
    let other_sum: f32 = means
        .iter()
        .enumerate()
        .filter(|&(idx, _)| idx != p)
        .map(|(_, &val)| val)
        .sum();
    v / (other_sum / 7.0).max(0.015)
}

/// Runs multi-quality JPEG Ghost probing (`Q = [65, 75, 82, 88, 94]`) on a `<= 384px` copy
/// and returns `(ghost_variance_score, per_tile_ghost_scores)` aligned to `tile_grid_w x tile_grid_h`.
fn compute_jpeg_ghost_tiles(
    img: &RgbaImageBuffer,
    tile_grid_w: usize,
    tile_grid_h: usize,
) -> (f32, Vec<f32>) {
    let tile_count = tile_grid_w * tile_grid_h;
    if tile_count == 0 || !is_valid_buffer(img) {
        return (0.0, Vec::new());
    }

    let (work_w, work_h) = cap_dims(img.width, img.height, MAX_GHOST_WORK_DIM);
    let owned;
    let work = if work_w == img.width && work_h == img.height {
        img
    } else {
        owned = resize_rgba_bilinear(img, work_w, work_h);
        &owned
    };

    let orig_rgb = rgba_to_rgb_bytes(work);
    let ww = work_w as usize;
    let wh = work_h as usize;

    let mut tile_err_by_q = vec![vec![0.0_f32; tile_count]; GHOST_PROBE_QUALITIES.len()];
    let mut global_med_by_q = [0.0_f32; GHOST_PROBE_QUALITIES.len()];

    for (qi, &q) in GHOST_PROBE_QUALITIES.iter().enumerate() {
        let Ok(re_rgb) = jpeg_roundtrip_rgb(&orig_rgb, work_w, work_h, q) else {
            return (0.0, vec![0.0; tile_count]);
        };

        for ty in 0..tile_grid_h {
            let y0 = (ty * wh) / tile_grid_h;
            let y1 = (((ty + 1) * wh) / tile_grid_h).max(y0 + 1).min(wh);
            for tx in 0..tile_grid_w {
                let x0 = (tx * ww) / tile_grid_w;
                let x1 = (((tx + 1) * ww) / tile_grid_w).max(x0 + 1).min(ww);

                let mut sum = 0.0_f64;
                let mut cnt = 0usize;
                for y in y0..y1 {
                    let row = y * ww * 3;
                    for x in x0..x1 {
                        let o = row + x * 3;
                        let dr = orig_rgb[o].abs_diff(re_rgb[o]) as f64;
                        let dg = orig_rgb[o + 1].abs_diff(re_rgb[o + 1]) as f64;
                        let db = orig_rgb[o + 2].abs_diff(re_rgb[o + 2]) as f64;
                        sum += (dr + dg + db) / 3.0;
                        cnt += 1;
                    }
                }
                tile_err_by_q[qi][ty * tile_grid_w + tx] =
                    if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
            }
        }

        let non_zero: Vec<f32> = tile_err_by_q[qi]
            .iter()
            .copied()
            .filter(|&v| v >= 0.35)
            .collect();
        global_med_by_q[qi] = if non_zero.len() >= 4 {
            median_f32(&non_zero)
        } else {
            median_f32(&tile_err_by_q[qi])
        };
    }

    // For each tile, compute normalized relative-error curve across qualities.
    // Single-compression authentic tiles keep a flat ratio curve across Q;
    // double-compressed / spliced tiles exhibit sharp dips/peaks at distinct Q levels.
    let mut tile_curve_dev = vec![0.0_f32; tile_count];
    let mut active_devs = Vec::with_capacity(tile_count);

    for t in 0..tile_count {
        let max_raw = (0..GHOST_PROBE_QUALITIES.len())
            .map(|qi| tile_err_by_q[qi][t])
            .fold(0.0_f32, f32::max);
        // Skip completely flat tiles with negligible quantization response
        if max_raw < 1.1 {
            continue;
        }

        let mut ratios = [1.0_f32; GHOST_PROBE_QUALITIES.len()];
        let mut r_sum = 0.0_f32;
        for qi in 0..GHOST_PROBE_QUALITIES.len() {
            let denom = global_med_by_q[qi].max(0.4);
            ratios[qi] = tile_err_by_q[qi][t] / denom;
            r_sum += ratios[qi];
        }
        let r_mean = (r_sum / GHOST_PROBE_QUALITIES.len() as f32).max(0.15);

        let mut min_n = f32::MAX;
        let mut max_n = f32::MIN;
        for &r in &ratios {
            let nr = r / r_mean;
            min_n = min_n.min(nr);
            max_n = max_n.max(nr);
        }
        let spread = (max_n - min_n).max(0.0);
        tile_curve_dev[t] = spread;
        active_devs.push(spread);
    }

    if active_devs.len() < 4 {
        return (0.0, vec![0.0; tile_count]);
    }

    let (med_dev, mad_dev) = median_and_mad(&active_devs);
    let sigma = (1.4826 * mad_dev).max(0.08);

    let mut tile_ghost_scores = vec![0.0_f32; tile_count];
    let mut peak_z = 0.0_f32;
    let mut peak_spread = 0.0_f32;
    let mut high_tiles = 0usize;

    for t in 0..tile_count {
        let dev = tile_curve_dev[t];
        if dev <= 0.0 {
            continue;
        }
        let delta = (dev - med_dev).max(0.0);
        let z = delta / sigma;
        if z > peak_z {
            peak_z = z;
        }
        if dev > peak_spread {
            peak_spread = dev;
        }
        if z >= 2.5 && dev >= 0.32 {
            high_tiles += 1;
            tile_ghost_scores[t] = ((z - 1.8) / 5.5).clamp(0.25, 1.0);
        } else if z >= 1.6 && dev >= 0.24 {
            tile_ghost_scores[t] = ((z - 1.4) / 6.0).clamp(0.0, 0.45);
        }
    }

    let ghost_variance_score = if high_tiles == 0 {
        ((peak_z - 1.5).max(0.0) * 8.0).clamp(0.0, 22.0)
    } else {
        let z_part = ((peak_z - 2.0) * 14.0).clamp(0.0, 60.0);
        let spread_part = ((peak_spread - 0.25) * 45.0).clamp(0.0, 35.0);
        (20.0 + z_part + spread_part).clamp(0.0, 98.0)
    };

    (ghost_variance_score, tile_ghost_scores)
}

/// Analyzes an RGBA8 image for 8x8 JPEG block-boundary artifacts, shifted/cropped block grids,
/// local tile grid phase mismatches, and multi-quality double-compression JPEG Ghosts.
pub fn analyze_jpeg_block_grid(img: &RgbaImageBuffer) -> BlockGridReport {
    if !is_valid_buffer(img) || img.width < 16 || img.height < 16 {
        return BlockGridReport {
            blockiness_score: 0.0,
            blockiness_ratio: 1.0,
            dominant_offset: (0, 0),
            is_cropped_grid: false,
            ghost_variance_score: 0.0,
            tile_grid_w: 0,
            tile_grid_h: 0,
            tile_anomaly_scores: Vec::new(),
            suspicious_regions: Vec::new(),
            anomaly_score: 0.0,
            summary_zh: "图像尺寸过小，无法进行 8×8 JPEG 块网格与重压缩幽灵检测。".to_string(),
            summary_en: "Image dimensions are too small for 8x8 JPEG block-grid and ghost analysis."
                .to_string(),
        };
    }

    let w = img.width as usize;
    let h = img.height as usize;

    // Preserve native pixel phase for exact 8x8 boundary detection (do NOT resample here!)
    let mut lum = vec![0.0_f32; w * h];
    for (i, px) in img.pixels[..w * h * 4].chunks_exact(4).enumerate() {
        lum[i] = rgb_luminance(px[0], px[1], px[2]);
    }

    let global = compute_phase_stats_rect(&lum, w, h, 0, 0, w, h);

    // Only accept a non-zero phase offset on an axis that actually exhibits clear 8x8 blocking
    let strong_h = global.h_ratio >= 1.18 && global.h_peak >= 0.05;
    let strong_v = global.v_ratio >= 1.18 && global.v_peak >= 0.05;
    let ox = if strong_h { global.ox } else { 0 };
    let oy = if strong_v { global.oy } else { 0 };
    let dominant_offset = (ox, oy);

    let blockiness_ratio = if strong_h && strong_v {
        0.5 * (global.h_ratio + global.v_ratio)
    } else {
        global.h_ratio.max(global.v_ratio)
    };
    let peak_energy = global.h_peak.max(global.v_peak);
    let blockiness_score = if peak_energy < 0.04 {
        0.0
    } else {
        ((blockiness_ratio - 1.06) * 58.0).clamp(0.0, 100.0)
    };

    let is_cropped_grid = blockiness_score >= 12.0 && dominant_offset != (0, 0);

    // Tile grid for local phase mismatch & ghost probing
    let tile_size = if w.min(h) >= 256 { 64 } else { 32 };
    let tile_grid_w = (w / tile_size).clamp(2, 16);
    let tile_grid_h = (h / tile_size).clamp(2, 16);
    let tile_count = tile_grid_w * tile_grid_h;

    let mut tile_grid_mismatch = vec![0.0_f32; tile_count];
    let mut grid_mismatch_tiles = 0usize;

    if blockiness_score >= 16.0 {
        for ty in 0..tile_grid_h {
            let y0 = (ty * h) / tile_grid_h;
            let y1 = (((ty + 1) * h) / tile_grid_h).max(y0 + 1).min(h);
            for tx in 0..tile_grid_w {
                let x0 = (tx * w) / tile_grid_w;
                let x1 = (((tx + 1) * w) / tile_grid_w).max(x0 + 1).min(w);
                let local = compute_phase_stats_rect(&lum, w, h, x0, y0, x1, y1);

                let local_strong_h = local.h_ratio >= 1.38 && local.h_peak >= 0.08;
                let local_strong_v = local.v_ratio >= 1.38 && local.v_peak >= 0.08;

                let mut score = 0.0_f32;
                // Case A: Tile has a strong 8x8 grid at a DIFFERENT phase from global grid
                if (local_strong_h && strong_h && local.ox != ox)
                    || (local_strong_v && strong_v && local.oy != oy)
                {
                    let mismatch_ratio = local.h_ratio.max(local.v_ratio);
                    score = ((mismatch_ratio - 1.2) * 0.9).clamp(0.45, 1.0);
                } else if blockiness_ratio >= 1.55 {
                    // Case B: Strong global JPEG grid disappears completely in a textured tile
                    let at_global_h = ratio_at_phase(&local.h_mean, ox);
                    let at_global_v = ratio_at_phase(&local.v_mean, oy);
                    let local_at_global = 0.5 * (at_global_h + at_global_v);
                    if local_at_global < 1.08 && local.h_peak.max(local.v_peak) >= 0.06 {
                        score = ((blockiness_ratio - local_at_global) * 0.45).clamp(0.35, 0.85);
                    }
                }

                let idx = ty * tile_grid_w + tx;
                tile_grid_mismatch[idx] = score;
                if score >= 0.45 {
                    grid_mismatch_tiles += 1;
                }
            }
        }
    }

    // Multi-quality JPEG Ghost probing
    let (ghost_variance_score, tile_ghost_scores) =
        compute_jpeg_ghost_tiles(img, tile_grid_w, tile_grid_h);

    let mut tile_anomaly_scores = vec![0.0_f32; tile_count];
    for i in 0..tile_count {
        let gm = tile_grid_mismatch[i];
        let gh = tile_ghost_scores.get(i).copied().unwrap_or(0.0);
        tile_anomaly_scores[i] = gm.max(gh).clamp(0.0, 1.0);
    }

    let anomaly_tile_frac = tile_anomaly_scores.iter().filter(|&&v| v >= 0.45).count() as f32
        / tile_count.max(1) as f32;

    let suspicious_regions = if anomaly_tile_frac <= 0.65 {
        cluster_grid_regions(
            &tile_anomaly_scores,
            tile_grid_w,
            tile_grid_h,
            0.45,
            img.width,
            img.height,
            8,
            "块网格或重压缩幽灵异常",
            "Block-Grid / JPEG Ghost Anomaly",
        )
    } else {
        Vec::new()
    };

    let crop_component = if is_cropped_grid {
        (38.0 + (blockiness_score - 12.0) * 0.45).clamp(38.0, 72.0)
    } else {
        0.0
    };
    let mismatch_component = if grid_mismatch_tiles > 0 && anomaly_tile_frac <= 0.65 {
        let peak_gm = tile_grid_mismatch.iter().copied().fold(0.0_f32, f32::max);
        (28.0 + peak_gm * 55.0).clamp(0.0, 88.0)
    } else {
        0.0
    };
    let ghost_component = ghost_variance_score * 0.85;

    let mut anomaly_score = crop_component.max(mismatch_component).max(ghost_component);
    // Boost when multiple independent block/ghost signals corroborate each other
    let signals_firing = usize::from(is_cropped_grid)
        + usize::from(grid_mismatch_tiles > 0 && anomaly_tile_frac <= 0.65)
        + usize::from(ghost_variance_score >= 40.0);
    if signals_firing >= 2 {
        anomaly_score = (anomaly_score + 14.0).min(98.0);
    }
    anomaly_score = anomaly_score.clamp(0.0, 100.0);

    let (summary_zh, summary_en) = if is_cropped_grid && !suspicious_regions.is_empty() {
        (
            format!(
                "检测到明显偏移的 8×8 JPEG 块网格（相位偏移 ({}, {})，块效应 {:.1}）且存在 {} 处局部网格/幽灵异常区域，强烈提示图像经历过 JPEG 保存后的裁剪与局部拼接。",
                ox,
                oy,
                blockiness_score,
                suspicious_regions.len()
            ),
            format!(
                "Detected a shifted 8x8 JPEG block grid (offset ({}, {}), strength {:.1}) alongside {} localized grid/ghost anomaly region(s), strongly indicating post-JPEG cropping and local splicing.",
                ox,
                oy,
                blockiness_score,
                suspicious_regions.len()
            ),
        )
    } else if is_cropped_grid {
        (
            format!(
                "检测到明显的 8×8 JPEG 块网格相位偏移 ({}, {})（块效应强度 {:.1}），说明图像在 JPEG 压缩后大概率被裁剪过。",
                ox, oy, blockiness_score
            ),
            format!(
                "Detected a shifted 8x8 JPEG block grid at offset ({}, {}) (strength {:.1}), indicating probable cropping after prior JPEG compression.",
                ox, oy, blockiness_score
            ),
        )
    } else if !suspicious_regions.is_empty() || ghost_variance_score >= 42.0 {
        (
            format!(
                "在多质量重压缩幽灵探测与局部块网格比对中发现 {} 处可疑区域（幽灵差异分 {:.1}），局部区域可能源自不同压缩质量的拼贴素材。",
                suspicious_regions.len(),
                ghost_variance_score
            ),
            format!(
                "Multi-quality JPEG ghost and local block-grid probing identified {} suspicious region(s) (ghost variance {:.1}), suggesting mixed compression histories from pasted content.",
                suspicious_regions.len(),
                ghost_variance_score
            ),
        )
    } else if blockiness_score >= 15.0 {
        (
            format!(
                "检测到标准 (0, 0) 对齐的 8×8 JPEG 块网格（强度 {:.1}），各区域重压缩幽灵曲线一致，未见明显裁剪偏移或局部错位拼接。",
                blockiness_score
            ),
            format!(
                "Detected a standard (0, 0)-aligned 8x8 JPEG block grid (strength {:.1}) with consistent ghost response and no sign of cropping shift or grid-mismatched splicing.",
                blockiness_score
            ),
        )
    } else {
        (
            "未检出明显的 8×8 JPEG 块边界痕迹或局部双压缩幽灵差异，图像更符合无损原生导出或极高质量保存特征。".to_string(),
            "No prominent 8x8 JPEG block-grid artifacts or localized double-compression ghosts were detected, consistent with lossless or very high-quality output.".to_string(),
        )
    };

    BlockGridReport {
        blockiness_score,
        blockiness_ratio,
        dominant_offset,
        is_cropped_grid,
        ghost_variance_score,
        tile_grid_w,
        tile_grid_h,
        tile_anomaly_scores,
        suspicious_regions,
        anomaly_score,
        summary_zh,
        summary_en,
    }
}

/// Renders a visual overlay highlighting local 8x8 JPEG block-grid phase mismatches,
/// JPEG ghost anomaly tiles, and the detected dominant 8x8 grid alignment.
pub fn render_block_grid_overlay(
    img: &RgbaImageBuffer,
    report: &BlockGridReport,
) -> RgbaImageBuffer {
    if !is_valid_buffer(img) {
        return RgbaImageBuffer::new_transparent(img.width, img.height);
    }

    let (work_w, work_h) = cap_dims(img.width, img.height, MAX_ELA_WORK_DIM);
    let owned;
    let work = if work_w == img.width && work_h == img.height {
        img
    } else {
        owned = resize_rgba_bilinear(img, work_w, work_h);
        &owned
    };

    let w = work.width as usize;
    let h = work.height as usize;
    let mut out = RgbaImageBuffer::new_transparent(work.width, work.height);

    let show_grid_lines = report.blockiness_score >= 12.0 && work_w == img.width && work_h == img.height;
    let ox = report.dominant_offset.0 as usize;
    let oy = report.dominant_offset.1 as usize;
    let grid_line_color = if report.is_cropped_grid {
        [245u8, 158, 11] // Amber for shifted/cropped 8x8 grid
    } else {
        [14u8, 165, 233] // Teal-cyan for standard (0,0) 8x8 grid
    };

    for y in 0..h {
        let on_h_grid = show_grid_lines && (y + oy).is_multiple_of(8);
        for x in 0..w {
            let off = (y * w + x) * 4;
            let lum = rgb_luminance(work.pixels[off], work.pixels[off + 1], work.pixels[off + 2]);
            let base = [
                (12.0 + lum * 0.34).round().clamp(0.0, 255.0) as u8,
                (16.0 + lum * 0.36).round().clamp(0.0, 255.0) as u8,
                (26.0 + lum * 0.42).round().clamp(0.0, 255.0) as u8,
            ];

            let tile_val = sample_grid_bilinear(
                &report.tile_anomaly_scores,
                report.tile_grid_w,
                report.tile_grid_h,
                x,
                y,
                w,
                h,
            )
            .clamp(0.0, 1.0);

            let mut rgb = if tile_val < 0.12 {
                base
            } else {
                let heat = forensic_heatmap_rgb(tile_val);
                let alpha = (0.28 + 0.62 * tile_val).clamp(0.0, 0.90);
                lerp_rgb(base, heat, alpha)
            };

            let on_v_grid = show_grid_lines && (x + ox).is_multiple_of(8);
            if on_h_grid || on_v_grid {
                rgb = lerp_rgb(rgb, grid_line_color, 0.22);
            }

            out.pixels[off] = rgb[0];
            out.pixels[off + 1] = rgb[1];
            out.pixels[off + 2] = rgb[2];
            out.pixels[off + 3] = 255;
        }
    }

    let sx = work.width as f32 / img.width.max(1) as f32;
    let sy = work.height as f32 / img.height.max(1) as f32;
    let thickness = (work.width.min(work.height) / 240).clamp(2, 4);
    for region in &report.suspicious_regions {
        let rx = (region.x as f32 * sx).round() as u32;
        let ry = (region.y as f32 * sy).round() as u32;
        let rw = (region.width as f32 * sx).round().max(2.0) as u32;
        let rh = (region.height as f32 * sy).round().max(2.0) as u32;
        draw_rect_outline(&mut out, (rx, ry, rw, rh), thickness, [244, 63, 94], 0.95);
    }

    if work_w == img.width && work_h == img.height {
        out
    } else {
        resize_rgba_bilinear(&out, img.width, img.height)
    }
}

// ===========================================================================
// 3. Copy-Move Clone Detector
// ===========================================================================

#[derive(Clone, Copy)]
struct BlockFeatures {
    x: u16,
    y: u16,
    /// `[dc_luma_mean, cb_mean, cr_mean, ac_01, ac_10, ac_11, ac_02, ac_20, ac_12, ac_21]`
    raw: [f32; 10],
}

#[derive(Clone, Copy)]
struct SortedBlockEntry {
    idx: usize,
    key: [i16; 10],
}

#[derive(Clone, Copy)]
struct CandidatePair {
    x1: u16,
    y1: u16,
    x2: u16,
    y2: u16,
    dx: i32,
    dy: i32,
    rmse: f32,
}

fn precompute_dct16_basis() -> [[f32; 16]; 4] {
    let mut cos_tbl = [[0.0_f32; 16]; 4];
    for (k, row) in cos_tbl.iter_mut().enumerate() {
        let alpha = if k == 0 {
            (1.0_f32 / 16.0).sqrt()
        } else {
            (2.0_f32 / 16.0).sqrt()
        };
        for (n, entry) in row.iter_mut().enumerate() {
            let angle = PI * ((2 * n + 1) as f32) * (k as f32) / 32.0;
            *entry = alpha * angle.cos();
        }
    }
    cos_tbl
}

#[inline]
fn patch_rgb_sad_subsampled(
    work: &RgbaImageBuffer,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    block_size: usize,
) -> u32 {
    let w = work.width as usize;
    let mut sad = 0u32;
    let mut dy = 1usize;
    while dy < block_size {
        let row1 = ((y1 + dy) * w + x1) * 4;
        let row2 = ((y2 + dy) * w + x2) * 4;
        let mut dx = 1usize;
        while dx < block_size {
            let o1 = row1 + dx * 4;
            let o2 = row2 + dx * 4;
            sad += work.pixels[o1].abs_diff(work.pixels[o2]) as u32
                + work.pixels[o1 + 1].abs_diff(work.pixels[o2 + 1]) as u32
                + work.pixels[o1 + 2].abs_diff(work.pixels[o2 + 2]) as u32;
            dx += 4;
        }
        dy += 4;
    }
    sad
}

/// Refines `(x2, y2)` within `[-2, +2]` pixels using a fast sub-sampled search so clones
/// pasted at arbitrary non-stride-aligned pixel offsets lock onto their exact shift vector.
fn refine_patch_alignment(
    work: &RgbaImageBuffer,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    block_size: usize,
) -> (usize, usize, f32) {
    let max_x = (work.width as usize).saturating_sub(block_size);
    let max_y = (work.height as usize).saturating_sub(block_size);

    let mut best_x = x2;
    let mut best_y = y2;
    let mut best_sad = patch_rgb_sad_subsampled(work, x1, y1, x2, y2, block_size);

    // Coarse 2px step around (x2, y2)
    for oy in [-2i32, 0, 2] {
        for ox in [-2i32, 0, 2] {
            if ox == 0 && oy == 0 {
                continue;
            }
            let nx = x2 as i32 + ox;
            let ny = y2 as i32 + oy;
            if nx < 0 || ny < 0 || (nx as usize) > max_x || (ny as usize) > max_y {
                continue;
            }
            let sad = patch_rgb_sad_subsampled(work, x1, y1, nx as usize, ny as usize, block_size);
            if sad < best_sad {
                best_sad = sad;
                best_x = nx as usize;
                best_y = ny as usize;
            }
        }
    }

    // Fine 1px step around coarse optimum
    let cx = best_x;
    let cy = best_y;
    for oy in [-1i32, 0, 1] {
        for ox in [-1i32, 0, 1] {
            if ox == 0 && oy == 0 {
                continue;
            }
            let nx = cx as i32 + ox;
            let ny = cy as i32 + oy;
            if nx < 0 || ny < 0 || (nx as usize) > max_x || (ny as usize) > max_y {
                continue;
            }
            let sad = patch_rgb_sad_subsampled(work, x1, y1, nx as usize, ny as usize, block_size);
            if sad < best_sad {
                best_sad = sad;
                best_x = nx as usize;
                best_y = ny as usize;
            }
        }
    }

    // Quick early-out before full 16x16 RMSE (16 pixels * 3 channels = 48 samples)
    if (best_sad as f32) / 48.0 > 18.0 {
        return (best_x, best_y, 99.0);
    }

    let rmse = patch_rgb_rmse(work, x1, y1, best_x, best_y, block_size);
    (best_x, best_y, rmse)
}

#[inline]
fn patch_rgb_rmse(
    work: &RgbaImageBuffer,
    x1: usize,
    y1: usize,
    x2: usize,
    y2: usize,
    block_size: usize,
) -> f32 {
    let w = work.width as usize;
    let mut sum_sq = 0u64;
    for dy in 0..block_size {
        let row1 = ((y1 + dy) * w + x1) * 4;
        let row2 = ((y2 + dy) * w + x2) * 4;
        for dx in 0..block_size {
            let o1 = row1 + dx * 4;
            let o2 = row2 + dx * 4;
            let dr = work.pixels[o1].abs_diff(work.pixels[o2]) as u64;
            let dg = work.pixels[o1 + 1].abs_diff(work.pixels[o2 + 1]) as u64;
            let db = work.pixels[o1 + 2].abs_diff(work.pixels[o2 + 2]) as u64;
            sum_sq += dr * dr + dg * dg + db * db;
        }
    }
    let samples = (block_size * block_size * 3) as f64;
    ((sum_sq as f64) / samples).sqrt() as f32
}

#[inline]
fn rect_iou(a: (u32, u32, u32, u32), b: (u32, u32, u32, u32)) -> f32 {
    let (ax, ay, aw, ah) = a;
    let (bx, by, bw, bh) = b;
    let x0 = ax.max(bx);
    let y0 = ay.max(by);
    let x1 = ax.saturating_add(aw).min(bx.saturating_add(bw));
    let y1 = ay.saturating_add(ah).min(by.saturating_add(bh));
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = (x1 - x0) as f64 * (y1 - y0) as f64;
    let area_a = aw as f64 * ah as f64;
    let area_b = bw as f64 * bh as f64;
    let union = (area_a + area_b - inter).max(1.0);
    (inter / union) as f32
}

/// Detects cloned (copy-move) textured regions within an RGBA8 image.
///
/// Automatically downscales inputs larger than `384px` longest edge for `<150ms` execution,
/// rejects flat/gradient blocks via variance, detrended variance, and edge-energy thresholds,
/// matches compact quantized 2D DCT + chroma block descriptors in lexicographical neighborhoods,
/// and validates coherent shift clusters (`>= 4` spatially connected blocks, RGB RMSE `< 12.0`).
pub fn detect_copy_move(img: &RgbaImageBuffer) -> CopyMoveReport {
    if !is_valid_buffer(img) || img.width < 40 || img.height < 40 {
        return CopyMoveReport {
            matches: Vec::new(),
            total_cloned_blocks: 0,
            anomaly_score: 0.0,
            work_dims: (img.width, img.height),
            summary_zh: "图像尺寸过小，未执行复制移动克隆检测。".to_string(),
            summary_en: "Image is too small for copy-move clone detection.".to_string(),
        };
    }

    const BLOCK: usize = 16;
    const STRIDE: usize = 5;
    const NEIGHBOR_K: usize = 12;
    const MIN_SPATIAL_DIST_SQ: i32 = 24 * 24;
    const MAX_PATCH_RMSE: f32 = 12.0;
    const MIN_CLUSTER_BLOCKS: usize = 4;

    let (work_w, work_h) = cap_dims(img.width, img.height, MAX_COPY_MOVE_WORK_DIM);
    let owned;
    let work = if work_w == img.width && work_h == img.height {
        img
    } else {
        owned = resize_rgba_bilinear(img, work_w, work_h);
        &owned
    };

    let w = work.width as usize;
    let h = work.height as usize;
    if w < BLOCK + 24 && h < BLOCK + 24 {
        return CopyMoveReport {
            matches: Vec::new(),
            total_cloned_blocks: 0,
            anomaly_score: 0.0,
            work_dims: (work_w, work_h),
            summary_zh: "图像有效区域过窄，未检出复制移动克隆区域。".to_string(),
            summary_en: "Working area is too narrow to verify copy-move clones.".to_string(),
        };
    }

    // Precompute luminance & chroma planes
    let n = w * h;
    let mut y_plane = vec![0.0_f32; n];
    let mut cb_plane = vec![0.0_f32; n];
    let mut cr_plane = vec![0.0_f32; n];
    for (i, px) in work.pixels[..n * 4].chunks_exact(4).enumerate() {
        let r = px[0] as f32;
        let g = px[1] as f32;
        let b = px[2] as f32;
        y_plane[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        cb_plane[i] = -0.168736 * r - 0.331264 * g + 0.5 * b + 128.0;
        cr_plane[i] = 0.5 * r - 0.418688 * g - 0.081312 * b + 128.0;
    }

    let cos_tbl = precompute_dct16_basis();
    let mut blocks: Vec<BlockFeatures> = Vec::new();
    let mut row_dct = [[0.0_f32; 4]; BLOCK];

    let grid_cols = (w.saturating_sub(BLOCK)) / STRIDE + 1;
    let grid_rows = (h.saturating_sub(BLOCK)) / STRIDE + 1;
    let mut textured_grid = vec![false; grid_cols * grid_rows];

    let mut gy = 0usize;
    let mut by = 0usize;
    while by + BLOCK <= h {
        let mut gx = 0usize;
        let mut bx = 0usize;
        while bx + BLOCK <= w {
            let mut sum_y = 0.0_f32;
            let mut sum_y2 = 0.0_f32;
            let mut sum_cb = 0.0_f32;
            let mut sum_cr = 0.0_f32;
            let mut edge_sum = 0.0_f32;
            let mut left_sum = 0.0_f32;
            let mut right_sum = 0.0_f32;
            let mut top_sum = 0.0_f32;
            let mut bot_sum = 0.0_f32;

            for dy in 0..BLOCK {
                let row_off = (by + dy) * w + bx;
                let next_row_off = (by + dy + 1).min(h - 1) * w + bx;
                for dx in 0..BLOCK {
                    let yv = y_plane[row_off + dx];
                    sum_y += yv;
                    sum_y2 += yv * yv;
                    sum_cb += cb_plane[row_off + dx];
                    sum_cr += cr_plane[row_off + dx];

                    if dx < 8 {
                        left_sum += yv;
                    } else {
                        right_sum += yv;
                    }
                    if dy < 8 {
                        top_sum += yv;
                    } else {
                        bot_sum += yv;
                    }

                    if dx + 1 < BLOCK && dy + 1 < BLOCK {
                        edge_sum += (y_plane[row_off + dx + 1] - yv).abs()
                            + (y_plane[next_row_off + dx] - yv).abs();
                    }
                }
            }

            let inv_b2 = 1.0 / ((BLOCK * BLOCK) as f32);
            let mean_y = sum_y * inv_b2;
            let var_y = (sum_y2 * inv_b2 - mean_y * mean_y).max(0.0);
            let edge_energy = edge_sum / (((BLOCK - 1) * (BLOCK - 1)) as f32);

            if var_y >= 45.0 && edge_energy >= 3.5 {
                // Reject smooth linear gradients by measuring plane-detrended residual variance
                let slope_x = (right_sum - left_sum) / (128.0 * 8.0);
                let slope_y = (bot_sum - top_sum) / (128.0 * 8.0);
                let mut detrend_sq = 0.0_f32;
                for dy in 0..BLOCK {
                    let row_off = (by + dy) * w + bx;
                    let cy = dy as f32 - 7.5;
                    for dx in 0..BLOCK {
                        let cx = dx as f32 - 7.5;
                        let pred = mean_y + slope_x * cx + slope_y * cy;
                        let diff = y_plane[row_off + dx] - pred;
                        detrend_sq += diff * diff;
                    }
                }
                let detrended_var = detrend_sq * inv_b2;

                if detrended_var >= 25.0 {
                    textured_grid[gy * grid_cols + gx] = true;

                    // Separable 2D DCT-II low-frequency 4x4 projection
                    for (dy, dct_row) in row_dct.iter_mut().enumerate() {
                        let row_off = (by + dy) * w + bx;
                        for (u, dst_coeff) in dct_row.iter_mut().enumerate() {
                            let basis = &cos_tbl[u];
                            let mut acc = 0.0_f32;
                            for dx in 0..BLOCK {
                                acc += y_plane[row_off + dx] * basis[dx];
                            }
                            *dst_coeff = acc;
                        }
                    }

                    // 7 low-frequency AC zig-zag coefficients (DC = mean_y * 16)
                    const AC_ZIGZAG: [(usize, usize); 7] = [
                        (0, 1),
                        (1, 0),
                        (1, 1),
                        (0, 2),
                        (2, 0),
                        (1, 2),
                        (2, 1),
                    ];
                    let mut raw = [0.0_f32; 10];
                    // Place the 3 most shift-invariant channels (Y mean, Cb mean, Cr mean) first
                    raw[0] = mean_y;
                    raw[1] = sum_cb * inv_b2;
                    raw[2] = sum_cr * inv_b2;
                    for (fi, &(v, u)) in AC_ZIGZAG.iter().enumerate() {
                        let basis = &cos_tbl[v];
                        let mut acc = 0.0_f32;
                        for (dy, row) in row_dct.iter().enumerate() {
                            acc += row[u] * basis[dy];
                        }
                        raw[3 + fi] = acc;
                    }

                    blocks.push(BlockFeatures {
                        x: bx as u16,
                        y: by as u16,
                        raw,
                    });
                }
            }

            bx += STRIDE;
            gx += 1;
        }
        by += STRIDE;
        gy += 1;
    }

    if blocks.len() < MIN_CLUSTER_BLOCKS * 2 {
        return CopyMoveReport {
            matches: Vec::new(),
            total_cloned_blocks: 0,
            anomaly_score: 0.0,
            work_dims: (work_w, work_h),
            summary_zh: "图像中纹理区块较少或分布平缓，未检出复制移动克隆痕迹。".to_string(),
            summary_en: "Too few textured regions for clone matching; no copy-move cloning detected."
                .to_string(),
        };
    }

    // Two-pass half-bin-shifted quantization guarantees matching blocks within half a bin
    // collide in at least one pass even when a clone sits at a non-stride-aligned offset.
    const Q_STEPS: [f32; 10] = [10.0, 10.0, 10.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0, 48.0];
    let mut candidates = Vec::new();
    let mut seen_pairs: HashMap<(u16, u16, u16, u16), usize> = HashMap::new();
    let mut sorted_entries = Vec::with_capacity(blocks.len());

    for &half_shift in &[0.0_f32, 0.5_f32] {
        sorted_entries.clear();
        for (idx, b) in blocks.iter().enumerate() {
            let mut key = [0i16; 10];
            for k in 0..10 {
                key[k] = (b.raw[k] / Q_STEPS[k] + half_shift)
                    .floor()
                    .clamp(-32000.0, 32000.0) as i16;
            }
            sorted_entries.push(SortedBlockEntry { idx, key });
        }
        sorted_entries.sort_unstable_by(|a, b| a.key.cmp(&b.key));

        let len = sorted_entries.len();
        for i in 0..len {
            let ei = sorted_entries[i];
            let bi = blocks[ei.idx];
            let j_end = (i + 1 + NEIGHBOR_K).min(len);
            for ej in &sorted_entries[i + 1..j_end] {
                let mut l1 = 0i32;
                for k in 0..10 {
                    l1 += (ei.key[k] as i32 - ej.key[k] as i32).abs();
                }
                if l1 > 16 {
                    continue;
                }

                let bj = blocks[ej.idx];
                // Canonicalize pair ordering so shift vector always points forward
                let (x1, y1, x2, y2) = if bi.x < bj.x || (bi.x == bj.x && bi.y < bj.y) {
                    (bi.x, bi.y, bj.x, bj.y)
                } else {
                    (bj.x, bj.y, bi.x, bi.y)
                };

                let dx = x2 as i32 - x1 as i32;
                let dy = y2 as i32 - y1 as i32;
                if dx * dx + dy * dy < MIN_SPATIAL_DIST_SQ {
                    continue;
                }

                let (rx2, ry2, rmse) = refine_patch_alignment(
                    work,
                    x1 as usize,
                    y1 as usize,
                    x2 as usize,
                    y2 as usize,
                    BLOCK,
                );
                let rdx = rx2 as i32 - x1 as i32;
                let rdy = ry2 as i32 - y1 as i32;
                if rdx * rdx + rdy * rdy < MIN_SPATIAL_DIST_SQ || rmse >= MAX_PATCH_RMSE {
                    continue;
                }

                let pair_key = (x1, y1, rx2 as u16, ry2 as u16);
                if seen_pairs.insert(pair_key, candidates.len()).is_none() {
                    candidates.push(CandidatePair {
                        x1,
                        y1,
                        x2: rx2 as u16,
                        y2: ry2 as u16,
                        dx: rdx,
                        dy: rdy,
                        rmse,
                    });
                }
            }
        }
    }

    if candidates.len() < MIN_CLUSTER_BLOCKS {
        return CopyMoveReport {
            matches: Vec::new(),
            total_cloned_blocks: 0,
            anomaly_score: 0.0,
            work_dims: (work_w, work_h),
            summary_zh: "未检出成片一致位移的复制移动克隆区域。".to_string(),
            summary_en: "No coherent copy-move cloned regions were detected.".to_string(),
        };
    }

    // Group candidate pairs into quantized shift buckets (bin size 2px) and merge +/-1 neighbor bins
    // so shift tolerance of +/-2px never splits across bucket boundaries.
    let mut buckets: HashMap<(i32, i32), Vec<usize>> = HashMap::new();
    for (idx, c) in candidates.iter().enumerate() {
        let key = (c.dx.div_euclid(2), c.dy.div_euclid(2));
        buckets.entry(key).or_default().push(idx);
    }

    let mut sorted_keys: Vec<((i32, i32), usize)> = buckets
        .iter()
        .map(|(&k, v)| (k, v.len()))
        .collect();
    sorted_keys.sort_unstable_by(|a, b| b.1.cmp(&a.1));

    let mut used_candidate = vec![false; candidates.len()];
    let mut raw_matches: Vec<CopyMoveMatch> = Vec::new();
    let scale_x = img.width as f32 / work_w as f32;
    let scale_y = img.height as f32 / work_h as f32;

    for (center_key, _) in sorted_keys {
        // Collect all unused candidates in the 3x3 neighborhood of center_key (within +/-2px of anchor)
        let mut cluster_indices = Vec::new();
        for oy in -1..=1 {
            for ox in -1..=1 {
                if let Some(list) = buckets.get(&(center_key.0 + ox, center_key.1 + oy)) {
                    for &ci in list {
                        if !used_candidate[ci] {
                            cluster_indices.push(ci);
                        }
                    }
                }
            }
        }
        if cluster_indices.len() < MIN_CLUSTER_BLOCKS {
            continue;
        }

        // Compute median shift of cluster and filter strictly within +/-2px tolerance
        let mut dxs: Vec<i32> = cluster_indices.iter().map(|&i| candidates[i].dx).collect();
        let mut dys: Vec<i32> = cluster_indices.iter().map(|&i| candidates[i].dy).collect();
        dxs.sort_unstable();
        dys.sort_unstable();
        let med_dx = dxs[dxs.len() / 2];
        let med_dy = dys[dys.len() / 2];

        let mut aligned: Vec<usize> = cluster_indices
            .into_iter()
            .filter(|&i| {
                (candidates[i].dx - med_dx).abs() <= 2 && (candidates[i].dy - med_dy).abs() <= 2
            })
            .collect();
        if aligned.len() < MIN_CLUSTER_BLOCKS {
            continue;
        }

        // Deduplicate by source block coordinate (keep lowest RMSE)
        aligned.sort_by(|&a, &b| {
            candidates[a]
                .rmse
                .total_cmp(&candidates[b].rmse)
        });
        let mut unique_src: HashMap<(u16, u16), usize> = HashMap::new();
        for &ci in &aligned {
            let key = (candidates[ci].x1, candidates[ci].y1);
            unique_src.entry(key).or_insert(ci);
        }
        if unique_src.len() < MIN_CLUSTER_BLOCKS {
            continue;
        }

        // Partition source blocks into spatially connected components (within 2 * STRIDE = 12px)
        let nodes: Vec<usize> = unique_src.values().copied().collect();
        let mut visited = vec![false; nodes.len()];
        let mut queue = VecDeque::new();
        let link_dist = (STRIDE * 2) as i32;

        for start in 0..nodes.len() {
            if visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push_back(start);
            let mut comp = Vec::new();

            while let Some(u) = queue.pop_front() {
                comp.push(nodes[u]);
                let cu = candidates[nodes[u]];
                for v in 0..nodes.len() {
                    if visited[v] {
                        continue;
                    }
                    let cv = candidates[nodes[v]];
                    if (cu.x1 as i32 - cv.x1 as i32).abs() <= link_dist
                        && (cu.y1 as i32 - cv.y1 as i32).abs() <= link_dist
                    {
                        visited[v] = true;
                        queue.push_back(v);
                    }
                }
            }

            if comp.len() < MIN_CLUSTER_BLOCKS {
                continue;
            }

            // Expand validated component via exact-shift region growing on textured stride grid
            // so the merged clone bounding box recovers the full cloned region cleanly.
            let mut grown_visited = vec![false; grid_cols * grid_rows];
            let mut grow_q = VecDeque::new();
            let mut grown_blocks: Vec<(u32, u32, u32, u32, f32)> = Vec::new();
            for &ci in &comp {
                let c = candidates[ci];
                let gx = (c.x1 as usize) / STRIDE;
                let gy = (c.y1 as usize) / STRIDE;
                if gx < grid_cols && gy < grid_rows {
                    let gidx = gy * grid_cols + gx;
                    if !grown_visited[gidx] {
                        grown_visited[gidx] = true;
                        grow_q.push_back((gx, gy));
                        grown_blocks.push((
                            c.x1 as u32,
                            c.y1 as u32,
                            c.x2 as u32,
                            c.y2 as u32,
                            c.rmse,
                        ));
                    }
                }
            }

            let max_bx = w.saturating_sub(BLOCK);
            let max_by = h.saturating_sub(BLOCK);
            while let Some((gx, gy)) = grow_q.pop_front() {
                let ny0 = gy.saturating_sub(1);
                let ny1 = (gy + 1).min(grid_rows.saturating_sub(1));
                let nx0 = gx.saturating_sub(1);
                let nx1 = (gx + 1).min(grid_cols.saturating_sub(1));
                for ny in ny0..=ny1 {
                    for nx in nx0..=nx1 {
                        let nidx = ny * grid_cols + nx;
                        if grown_visited[nidx] || !textured_grid[nidx] {
                            continue;
                        }
                        let sx = nx * STRIDE;
                        let sy = ny * STRIDE;
                        let tx = sx as i32 + med_dx;
                        let ty = sy as i32 + med_dy;
                        if tx < 0 || ty < 0 || (tx as usize) > max_bx || (ty as usize) > max_by {
                            continue;
                        }
                        let rmse = patch_rgb_rmse(work, sx, sy, tx as usize, ty as usize, BLOCK);
                        if rmse < MAX_PATCH_RMSE {
                            grown_visited[nidx] = true;
                            grow_q.push_back((nx, ny));
                            grown_blocks.push((sx as u32, sy as u32, tx as u32, ty as u32, rmse));
                        }
                    }
                }
            }

            let mut min_sx = u32::MAX;
            let mut min_sy = u32::MAX;
            let mut max_sx = 0u32;
            let mut max_sy = 0u32;
            let mut min_dx = u32::MAX;
            let mut min_dy = u32::MAX;
            let mut max_dx = 0u32;
            let mut max_dy = 0u32;
            let mut rmse_sum = 0.0_f32;

            for &(sx, sy, dx_pos, dy_pos, rmse) in &grown_blocks {
                min_sx = min_sx.min(sx);
                min_sy = min_sy.min(sy);
                max_sx = max_sx.max(sx + BLOCK as u32);
                max_sy = max_sy.max(sy + BLOCK as u32);

                min_dx = min_dx.min(dx_pos);
                min_dy = min_dy.min(dy_pos);
                max_dx = max_dx.max(dx_pos + BLOCK as u32);
                max_dy = max_dy.max(dy_pos + BLOCK as u32);

                rmse_sum += rmse;
            }

            let block_count = grown_blocks.len();
            let mean_rmse = rmse_sum / block_count.max(1) as f32;
            if block_count < MIN_CLUSTER_BLOCKS || mean_rmse >= MAX_PATCH_RMSE {
                continue;
            }

            let sw_w = max_sx.saturating_sub(min_sx);
            let sw_h = max_sy.saturating_sub(min_sy);
            let dw_w = max_dx.saturating_sub(min_dx);
            let dw_h = max_dy.saturating_sub(min_dy);
            let box_w = sw_w.max(dw_w);
            let box_h = sw_h.max(dw_h);

            // Reject self-overlapping periodic matches where source and destination largely coincide
            if rect_iou((min_sx, min_sy, box_w, box_h), (min_dx, min_dy, box_w, box_h)) > 0.35 {
                continue;
            }

            for &ci in &comp {
                used_candidate[ci] = true;
            }

            let orig_src_x = ((min_sx as f32) * scale_x).round() as u32;
            let orig_src_y = ((min_sy as f32) * scale_y).round() as u32;
            let orig_dst_x = ((min_dx as f32) * scale_x).round() as u32;
            let orig_dst_y = ((min_dy as f32) * scale_y).round() as u32;
            let orig_w_box = ((box_w as f32) * scale_x)
                .round()
                .max(1.0)
                .min(img.width.saturating_sub(orig_src_x.max(orig_dst_x)).max(1) as f32)
                as u32;
            let orig_h_box = ((box_h as f32) * scale_y)
                .round()
                .max(1.0)
                .min(img.height.saturating_sub(orig_src_y.max(orig_dst_y)).max(1) as f32)
                as u32;

            let similarity = (100.0 * (1.0 - mean_rmse / 48.0)).clamp(0.0, 100.0);

            raw_matches.push(CopyMoveMatch {
                src_x: orig_src_x,
                src_y: orig_src_y,
                dst_x: orig_dst_x,
                dst_y: orig_dst_y,
                width: orig_w_box,
                height: orig_h_box,
                block_count,
                similarity,
            });
        }
    }

    // Sort by composite strength favoring high-similarity coherent clones over loose coincidences
    raw_matches.sort_by(|a, b| {
        let sa = (a.similarity / 100.0).powi(4) * (a.block_count as f32).sqrt();
        let sb = (b.similarity / 100.0).powi(4) * (b.block_count as f32).sqrt();
        sb.total_cmp(&sa)
            .then_with(|| b.block_count.cmp(&a.block_count))
    });

    let mut matches: Vec<CopyMoveMatch> = Vec::new();
    for m in raw_matches {
        let overlaps_existing = matches.iter().any(|e| {
            let direct = rect_iou(
                (m.src_x, m.src_y, m.width, m.height),
                (e.src_x, e.src_y, e.width, e.height),
            ) > 0.45
                && rect_iou(
                    (m.dst_x, m.dst_y, m.width, m.height),
                    (e.dst_x, e.dst_y, e.width, e.height),
                ) > 0.45;
            let swapped = rect_iou(
                (m.src_x, m.src_y, m.width, m.height),
                (e.dst_x, e.dst_y, e.width, e.height),
            ) > 0.45
                && rect_iou(
                    (m.dst_x, m.dst_y, m.width, m.height),
                    (e.src_x, e.src_y, e.width, e.height),
                ) > 0.45;
            direct || swapped
        });
        if !overlaps_existing {
            matches.push(m);
            if matches.len() >= 10 {
                break;
            }
        }
    }

    let total_cloned_blocks: usize = matches.iter().map(|m| m.block_count).sum();
    let anomaly_score = if matches.is_empty() {
        0.0
    } else {
        let best_sim = matches
            .iter()
            .map(|m| m.similarity)
            .fold(0.0_f32, f32::max);
        let block_factor = ((total_cloned_blocks as f32).sqrt() * 14.0).clamp(0.0, 50.0);
        let sim_factor = ((best_sim - 70.0).max(0.0) * 1.1).clamp(0.0, 32.0);
        (26.0 + block_factor + sim_factor).clamp(0.0, 99.0)
    };

    let (summary_zh, summary_en) = if !matches.is_empty() {
        let top = &matches[0];
        (
            format!(
                "检出 {} 组高度一致的复制移动克隆区域（共 {} 个验证区块，最高相似度 {:.1}%），主要克隆对位于 ({}, {}) 与 ({}, {}) 附近。",
                matches.len(),
                total_cloned_blocks,
                top.similarity,
                top.src_x,
                top.src_y,
                top.dst_x,
                top.dst_y
            ),
            format!(
                "Detected {} coherent copy-move clone pair(s) ({} verified blocks, peak similarity {:.1}%), led by matching regions near ({}, {}) and ({}, {}).",
                matches.len(),
                total_cloned_blocks,
                top.similarity,
                top.src_x,
                top.src_y,
                top.dst_x,
                top.dst_y
            ),
        )
    } else {
        (
            "全图纹理区块比对未发现成片一致位移的复制移动克隆区域。".to_string(),
            "Block-level texture matching found no coherent copy-move cloned regions.".to_string(),
        )
    };

    CopyMoveReport {
        matches,
        total_cloned_blocks,
        anomaly_score,
        work_dims: (work_w, work_h),
        summary_zh,
        summary_en,
    }
}

/// Renders a dimmed copy of `base` annotated with bright amber (`src`) and coral (`dst`)
/// bounding boxes, anti-aliased connecting lines, and center markers for each detected clone pair.
pub fn render_copy_move_overlay(
    base: &RgbaImageBuffer,
    report: &CopyMoveReport,
) -> RgbaImageBuffer {
    if !is_valid_buffer(base) {
        return RgbaImageBuffer::new_transparent(base.width, base.height);
    }

    let w = base.width as usize;
    let h = base.height as usize;
    let mut out = RgbaImageBuffer::new_transparent(base.width, base.height);

    // Dimmed original background so clone boxes and connectors pop cleanly
    for i in 0..(w * h) {
        let off = i * 4;
        let r = base.pixels[off] as f32;
        let g = base.pixels[off + 1] as f32;
        let b = base.pixels[off + 2] as f32;
        let lum = 0.299 * r + 0.587 * g + 0.114 * b;
        out.pixels[off] = (10.0 + r * 0.28 + lum * 0.10).round().clamp(0.0, 255.0) as u8;
        out.pixels[off + 1] = (14.0 + g * 0.28 + lum * 0.11).round().clamp(0.0, 255.0) as u8;
        out.pixels[off + 2] = (22.0 + b * 0.28 + lum * 0.13).round().clamp(0.0, 255.0) as u8;
        out.pixels[off + 3] = 255;
    }

    const SRC_AMBER: [u8; 3] = [245, 158, 11];
    const DST_CORAL: [u8; 3] = [244, 63, 94];
    const DARK_RING: [u8; 3] = [15, 23, 42];

    let thickness = (base.width.min(base.height) / 220).clamp(2, 5);
    let marker_radius = (base.width.min(base.height) as f32 / 90.0).clamp(3.5, 7.5);

    for m in &report.matches {
        // Restore partial original detail inside both matched patches so user can visually verify them
        for (rx, ry) in [(m.src_x, m.src_y), (m.dst_x, m.dst_y)] {
            let x0 = rx.min(base.width);
            let y0 = ry.min(base.height);
            let x1 = rx.saturating_add(m.width).min(base.width);
            let y1 = ry.saturating_add(m.height).min(base.height);
            for py in y0..y1 {
                for px in x0..x1 {
                    let off = (py as usize * w + px as usize) * 4;
                    out.pixels[off] = ((base.pixels[off] as f32) * 0.80).round() as u8;
                    out.pixels[off + 1] = ((base.pixels[off + 1] as f32) * 0.80).round() as u8;
                    out.pixels[off + 2] = ((base.pixels[off + 2] as f32) * 0.80).round() as u8;
                }
            }
        }

        fill_rect_tint(&mut out, m.src_x, m.src_y, m.width, m.height, SRC_AMBER, 0.18);
        fill_rect_tint(&mut out, m.dst_x, m.dst_y, m.width, m.height, DST_CORAL, 0.18);

        draw_rect_outline(
            &mut out,
            (m.src_x, m.src_y, m.width, m.height),
            thickness,
            SRC_AMBER,
            0.96,
        );
        draw_rect_outline(
            &mut out,
            (m.dst_x, m.dst_y, m.width, m.height),
            thickness,
            DST_CORAL,
            0.96,
        );

        let scx = m.src_x as f32 + (m.width as f32) * 0.5;
        let scy = m.src_y as f32 + (m.height as f32) * 0.5;
        let dcx = m.dst_x as f32 + (m.width as f32) * 0.5;
        let dcy = m.dst_y as f32 + (m.height as f32) * 0.5;

        // Draw subtle dark casing then bright anti-aliased connecting line
        draw_aa_line_gradient(
            &mut out,
            (scx, scy + 1.0),
            (dcx, dcy + 1.0),
            DARK_RING,
            DARK_RING,
            0.65,
        );
        draw_aa_line_gradient(&mut out, (scx, scy), (dcx, dcy), SRC_AMBER, DST_CORAL, 0.96);
        draw_aa_line_gradient(
            &mut out,
            (scx, scy - 0.8),
            (dcx, dcy - 0.8),
            SRC_AMBER,
            DST_CORAL,
            0.55,
        );

        draw_filled_circle_marker(&mut out, scx, scy, marker_radius, SRC_AMBER, DARK_RING);
        draw_filled_circle_marker(&mut out, dcx, dcy, marker_radius, DST_CORAL, DARK_RING);
    }

    out
}

// ===========================================================================
// 4. EXIF IFD1 Embedded Thumbnail vs Main Image Forensic Comparison
// ===========================================================================

fn rotate_rgba_cw(src: &RgbaImageBuffer, deg: u16) -> RgbaImageBuffer {
    if !is_valid_buffer(src) {
        return RgbaImageBuffer::new_transparent(0, 0);
    }
    let sw = src.width as usize;
    let sh = src.height as usize;
    match deg % 360 {
        0 => src.clone(),
        90 => {
            let mut out = RgbaImageBuffer::new_transparent(src.height, src.width);
            let dw = out.width as usize;
            for y in 0..sh {
                for x in 0..sw {
                    let s_off = (y * sw + x) * 4;
                    let nx = sh - 1 - y;
                    let ny = x;
                    let d_off = (ny * dw + nx) * 4;
                    out.pixels[d_off..d_off + 4].copy_from_slice(&src.pixels[s_off..s_off + 4]);
                }
            }
            out
        }
        180 => {
            let mut out = RgbaImageBuffer::new_transparent(src.width, src.height);
            for y in 0..sh {
                for x in 0..sw {
                    let s_off = (y * sw + x) * 4;
                    let nx = sw - 1 - x;
                    let ny = sh - 1 - y;
                    let d_off = (ny * sw + nx) * 4;
                    out.pixels[d_off..d_off + 4].copy_from_slice(&src.pixels[s_off..s_off + 4]);
                }
            }
            out
        }
        270 => {
            let mut out = RgbaImageBuffer::new_transparent(src.height, src.width);
            let dw = out.width as usize;
            for y in 0..sh {
                for x in 0..sw {
                    let s_off = (y * sw + x) * 4;
                    let nx = y;
                    let ny = sw - 1 - x;
                    let d_off = (ny * dw + nx) * 4;
                    out.pixels[d_off..d_off + 4].copy_from_slice(&src.pixels[s_off..s_off + 4]);
                }
            }
            out
        }
        _ => src.clone(),
    }
}

/// Compares `main_image` against an embedded EXIF IFD1 JPEG thumbnail (`thumbnail_jpeg`).
///
/// Tests `0°`, `90°`, `180°`, and `270°` thumbnail rotations so standard camera EXIF orientation
/// tags never cause false positives. Flags `mismatch_detected = true` when even the best-aligned
/// orientation has `ssim < 0.72` or `phash_distance > 14`.
pub fn compare_exif_thumbnail(
    main_image: &RgbaImageBuffer,
    thumbnail_jpeg: &[u8],
) -> Result<ExifThumbnailReport, CoreError> {
    if !is_valid_buffer(main_image) {
        return Err(CoreError::InvalidChunkData(
            "Main image buffer is empty or truncated".to_string(),
        ));
    }
    if thumbnail_jpeg.is_empty() {
        return Err(CoreError::EmptyInput);
    }

    let decoded = image::load_from_memory(thumbnail_jpeg)
        .or_else(|_| image::load_from_memory_with_format(thumbnail_jpeg, ImageFormat::Jpeg))
        .map_err(|e| CoreError::DecompressionFailed(format!("EXIF thumbnail decode failed: {e}")))?;
    let thumb_rgba8 = decoded.to_rgba8();
    let thumb_width = thumb_rgba8.width();
    let thumb_height = thumb_rgba8.height();
    if thumb_width == 0 || thumb_height == 0 {
        return Err(CoreError::InvalidChunkData(
            "Decoded EXIF thumbnail has zero dimensions".to_string(),
        ));
    }
    let thumb_base = RgbaImageBuffer {
        width: thumb_width,
        height: thumb_height,
        pixels: thumb_rgba8.into_raw(),
    };

    let main_area = (main_image.width as u64).saturating_mul(main_image.height as u64);
    let thumb_area = (thumb_width as u64).saturating_mul(thumb_height as u64);
    let align_mode = if thumb_area <= main_area {
        SimilarityAlignMode::ResizeToB
    } else {
        SimilarityAlignMode::ResizeToA
    };

    let mut best_deg = 0u16;
    let mut best_thumb = thumb_base.clone();
    let mut best_report = compute_image_similarity(main_image, &best_thumb, align_mode);
    let mut best_rank = best_report.ssim * 100.0 - (best_report.phash_distance as f32) * 1.5;

    for deg in [90u16, 180u16, 270u16] {
        let rotated = rotate_rgba_cw(&thumb_base, deg);
        let rep = compute_image_similarity(main_image, &rotated, align_mode);
        let rank = rep.ssim * 100.0 - (rep.phash_distance as f32) * 1.5;
        if rank > best_rank {
            best_rank = rank;
            best_deg = deg;
            best_thumb = rotated;
            best_report = rep;
        }
    }

    let ssim = best_report.ssim;
    let phash_distance = best_report.phash_distance;
    let psnr_db = best_report.psnr_db;
    let mismatch_detected = ssim < 0.72 || phash_distance > 14;

    // Render an amplified diff map at a comfortable inspection resolution (256..=512px longest edge)
    let disp_max = best_thumb.width.max(best_thumb.height).clamp(256, 512);
    let (disp_w, disp_h) = if best_thumb.width >= best_thumb.height {
        let h = (((best_thumb.height as u64) * (disp_max as u64)) / (best_thumb.width.max(1) as u64))
            .max(1) as u32;
        (disp_max, h)
    } else {
        let w = (((best_thumb.width as u64) * (disp_max as u64)) / (best_thumb.height.max(1) as u64))
            .max(1) as u32;
        (w, disp_max)
    };
    let disp_main = resize_rgba_bilinear(main_image, disp_w, disp_h);
    let disp_thumb = resize_rgba_bilinear(&best_thumb, disp_w, disp_h);
    let disp_report =
        compute_image_similarity(&disp_main, &disp_thumb, SimilarityAlignMode::ResizeToA);
    let diff_rgba = render_similarity_diff_image(
        &disp_main,
        &disp_thumb,
        &disp_report,
        SimilarityDiffVisualMode::PixelDiffAmplified,
    );

    let anomaly_score = if mismatch_detected {
        let ssim_gap = ((0.72 - ssim).max(0.0) / 0.72) * 35.0;
        let phash_gap = ((phash_distance.saturating_sub(14) as f32) / 20.0).min(1.0) * 30.0;
        (65.0 + ssim_gap.max(phash_gap) + 0.3 * ssim_gap.min(phash_gap)).clamp(65.0, 100.0)
    } else {
        let mild = ((1.0 - ssim) * 45.0) + (phash_distance as f32 * 0.8);
        mild.clamp(0.0, 24.0)
    };

    let (summary_zh, summary_en) = if mismatch_detected {
        (
            format!(
                "EXIF IFD1 嵌入缩略图 ({}×{}) 与主图内容存在显著不一致（最佳旋转 {}° 下 SSIM={:.3}，pHash 汉明距={}），这是典型的后期篡改或局部修改后未刷新缩略图的强力证据。",
                thumb_width, thumb_height, best_deg, ssim, phash_distance
            ),
            format!(
                "EXIF IFD1 embedded thumbnail ({}x{}) strongly disagrees with the main image (best rotation {} deg: SSIM={:.3}, pHash distance={}), a high-confidence indicator of post-capture tampering without regenerating the thumbnail.",
                thumb_width, thumb_height, best_deg, ssim, phash_distance
            ),
        )
    } else if best_deg != 0 {
        (
            format!(
                "EXIF IFD1 缩略图 ({}×{}) 在顺时针旋转 {}° 后与主图高度一致（SSIM={:.3}，pHash 汉明距={}），属于正常的相机方向标记差异，未发现内容篡改迹象。",
                thumb_width, thumb_height, best_deg, ssim, phash_distance
            ),
            format!(
                "EXIF IFD1 thumbnail ({}x{}) closely matches the main image after {} deg clockwise rotation (SSIM={:.3}, pHash distance={}), consistent with normal camera orientation metadata rather than tampering.",
                thumb_width, thumb_height, best_deg, ssim, phash_distance
            ),
        )
    } else {
        (
            format!(
                "EXIF IFD1 缩略图 ({}×{}) 与主图画面内容一致（SSIM={:.3}，pHash 汉明距={}），未检出缩略图与主图不符的篡改痕迹。",
                thumb_width, thumb_height, ssim, phash_distance
            ),
            format!(
                "EXIF IFD1 thumbnail ({}x{}) matches the main image content (SSIM={:.3}, pHash distance={}) with no thumbnail mismatch tampering detected.",
                thumb_width, thumb_height, ssim, phash_distance
            ),
        )
    };

    Ok(ExifThumbnailReport {
        thumb_width,
        thumb_height,
        best_rotation_deg: best_deg,
        ssim,
        phash_distance,
        psnr_db,
        mismatch_detected,
        anomaly_score,
        thumbnail_rgba: best_thumb,
        diff_rgba,
        summary_zh,
        summary_en,
    })
}

// ===========================================================================
// Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG (xorshift64) for reproducible synthetic texture tests.
    struct XorShift64(u64);
    impl XorShift64 {
        fn next_u32(&mut self) -> u32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            (x & 0xFFFF_FFFF) as u32
        }
        fn next_f32(&mut self) -> f32 {
            (self.next_u32() as f32) / (u32::MAX as f32)
        }
    }

    fn make_textured_scene(w: u32, h: u32, seed: u64) -> RgbaImageBuffer {
        let mut rng = XorShift64(seed);
        let mut buf = RgbaImageBuffer::new_transparent(w, h);
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32;
                let fy = y as f32;
                let wave1 = (fx * 0.09 + fy * 0.05).sin() * 42.0;
                let wave2 = (fx * 0.21 - fy * 0.17).cos() * 28.0;
                let fine = (fx * 0.55 + fy * 0.43).sin() * 14.0;
                let grain = (rng.next_f32() - 0.5) * 26.0;

                let r = (128.0 + wave1 + fine + grain).clamp(0.0, 255.0) as u8;
                let g = (122.0 + wave2 - fine * 0.6 + grain * 0.9).clamp(0.0, 255.0) as u8;
                let b = (132.0 - wave1 * 0.5 + wave2 * 0.7 + grain).clamp(0.0, 255.0) as u8;
                buf.set_pixel(x, y, [r, g, b, 255]);
            }
        }
        buf
    }

    fn jpeg_roundtrip_rgba(img: &RgbaImageBuffer, quality: u8) -> RgbaImageBuffer {
        let rgb = rgba_to_rgb_bytes(img);
        let decoded = jpeg_roundtrip_rgb(&rgb, img.width, img.height, quality).unwrap();
        let mut out = RgbaImageBuffer::new_transparent(img.width, img.height);
        for i in 0..(img.width as usize * img.height as usize) {
            out.pixels[i * 4] = decoded[i * 3];
            out.pixels[i * 4 + 1] = decoded[i * 3 + 1];
            out.pixels[i * 4 + 2] = decoded[i * 3 + 2];
            out.pixels[i * 4 + 3] = 255;
        }
        out
    }

    fn encode_rgba_as_jpeg_bytes(img: &RgbaImageBuffer, quality: u8) -> Vec<u8> {
        let rgb = rgba_to_rgb_bytes(img);
        let mut bytes = Vec::new();
        let mut enc = JpegEncoder::new_with_quality(&mut bytes, quality);
        enc.encode(&rgb, img.width, img.height, ExtendedColorType::Rgb8)
            .unwrap();
        bytes
    }

    #[test]
    fn ela_detects_spliced_uncompressed_patch_and_renders_overlay() {
        // 1. Authentic background compressed at JPEG Q68
        let raw_bg = make_textured_scene(256, 256, 0x1234_5678_9ABC_DEF0);
        let clean_jpeg = jpeg_roundtrip_rgba(&raw_bg, 68);
        let clean_report = analyze_ela(&clean_jpeg, DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE);

        // 2. Splice a fresh high-frequency uncompressed 64x64 patch into the center
        let mut spliced = clean_jpeg.clone();
        let mut rng = XorShift64(0xCAFE_BABE_1111_2222);
        for y in 96..160u32 {
            for x in 96..160u32 {
                let checker = if ((x * 3 + y * 5) & 1) == 0 { 28.0 } else { -28.0 };
                let jitter = (rng.next_f32() - 0.5) * 60.0;
                let r = (128.0 + checker + jitter).clamp(0.0, 255.0) as u8;
                let g = (124.0 - checker + jitter * 0.8).clamp(0.0, 255.0) as u8;
                let b = (130.0 + checker * 0.7 - jitter).clamp(0.0, 255.0) as u8;
                spliced.set_pixel(x, y, [r, g, b, 255]);
            }
        }

        let spliced_report = analyze_ela(&spliced, DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE);
        assert!(
            !spliced_report.hotspot_rects.is_empty(),
            "expected ELA hotspot for spliced patch, got report: {spliced_report:?}"
        );
        assert!(
            spliced_report.anomaly_score > clean_report.anomaly_score + 20.0,
            "spliced anomaly ({}) should significantly exceed clean anomaly ({})",
            spliced_report.anomaly_score,
            clean_report.anomaly_score
        );
        // Verify at least one hotspot overlaps the center spliced region [96..160, 96..160]
        let hits_splice = spliced_report.hotspot_rects.iter().any(|r| {
            r.x < 160 && r.x + r.width > 96 && r.y < 160 && r.y + r.height > 96
        });
        assert!(hits_splice, "hotspot did not overlap spliced patch: {:?}", spliced_report.hotspot_rects);

        // Verify overlay dimensions and valid opaque pixels
        let overlay = render_ela_overlay(&spliced, DEFAULT_ELA_QUALITY, DEFAULT_ELA_SCALE);
        assert_eq!((overlay.width, overlay.height), (256, 256));
        assert_eq!(overlay.pixels.len(), 256 * 256 * 4);
        assert!(!spliced_report.summary_zh.contains('!') && !spliced_report.summary_zh.contains('！'));
    }

    #[test]
    fn block_grid_detects_shifted_jpeg_crop_and_stays_clean_on_uncropped() {
        let base = make_textured_scene(256, 256, 0xA1B2_C3D4_E5F6_0718);
        let uncropped_jpg = jpeg_roundtrip_rgba(&base, 65);

        let clean_rep = analyze_jpeg_block_grid(&uncropped_jpg);
        assert!(
            clean_rep.blockiness_score >= 15.0,
            "expected clear 8x8 JPEG blockiness, got {:?}",
            clean_rep
        );
        assert_eq!(clean_rep.dominant_offset, (0, 0));
        assert!(!clean_rep.is_cropped_grid);

        // Crop by (3, 5) pixels from the top-left so 8x8 JPEG grid shifts to (3, 5)
        let crop_x = 3u32;
        let crop_y = 5u32;
        let cw = 240u32;
        let ch = 240u32;
        let mut cropped = RgbaImageBuffer::new_transparent(cw, ch);
        for y in 0..ch {
            for x in 0..cw {
                let px = uncropped_jpg.get_pixel(x + crop_x, y + crop_y).unwrap();
                cropped.set_pixel(x, y, px);
            }
        }

        let shifted_rep = analyze_jpeg_block_grid(&cropped);
        assert_eq!(
            shifted_rep.dominant_offset,
            (3, 5),
            "expected detected crop offset (3, 5), got {:?}",
            shifted_rep
        );
        assert!(shifted_rep.is_cropped_grid);
        assert!(shifted_rep.anomaly_score >= 35.0);
        assert!(!shifted_rep.summary_zh.contains('!') && !shifted_rep.summary_zh.contains('！'));

        let overlay = render_block_grid_overlay(&cropped, &shifted_rep);
        assert_eq!((overlay.width, overlay.height), (cw, ch));

        // Smooth linear gradient PNG (never JPEG-compressed) must not trigger false crop detection
        let mut grad = RgbaImageBuffer::new_transparent(192, 192);
        for y in 0..192u32 {
            for x in 0..192u32 {
                grad.set_pixel(x, y, [(x + 20) as u8, (y + 20) as u8, ((x + y) / 2) as u8, 255]);
            }
        }
        let grad_rep = analyze_jpeg_block_grid(&grad);
        assert!(!grad_rep.is_cropped_grid);
        assert!(grad_rep.anomaly_score < 20.0);
    }

    /// Builds a realistic non-repeating textured scene (distinct color/shape regions + unique noise)
    /// so unmodified scenes have no globally repeating periodic wave artifacts.
    fn make_non_periodic_scene(w: u32, h: u32, seed: u64) -> RgbaImageBuffer {
        let mut rng = XorShift64(seed);
        let mut buf = RgbaImageBuffer::new_transparent(w, h);
        let wf = w.max(1) as f32;
        let hf = h.max(1) as f32;
        for y in 0..h {
            let ny = y as f32 / hf;
            for x in 0..w {
                let nx = x as f32 / wf;
                // Spatially varying non-repeating macro lighting + multi-center organic blobs
                let d1 = ((nx - 0.25).powi(2) + (ny - 0.30).powi(2)).sqrt();
                let d2 = ((nx - 0.72).powi(2) + (ny - 0.65).powi(2)).sqrt();
                let d3 = ((nx - 0.60).powi(2) + (ny - 0.22).powi(2)).sqrt();
                let blob1 = (-d1 * d1 * 18.0).exp() * 95.0;
                let blob2 = (-d2 * d2 * 14.0).exp() * 85.0;
                let blob3 = (-d3 * d3 * 24.0).exp() * 75.0;
                // Unique high-frequency non-repeating pixel texture
                let n1 = (rng.next_f32() - 0.5) * 70.0;
                let n2 = (rng.next_f32() - 0.5) * 70.0;
                let n3 = (rng.next_f32() - 0.5) * 70.0;

                let r = (55.0 + nx * 110.0 + blob1 - blob2 * 0.4 + n1).clamp(0.0, 255.0) as u8;
                let g = (50.0 + ny * 105.0 + blob2 + blob3 * 0.5 + n2).clamp(0.0, 255.0) as u8;
                let b = (145.0 - nx * 70.0 + blob3 - blob1 * 0.3 + n3).clamp(0.0, 255.0) as u8;
                buf.set_pixel(x, y, [r, g, b, 255]);
            }
        }
        buf
    }

    #[test]
    fn copy_move_detects_cloned_texture_and_has_zero_false_positives_on_flat_and_gradient() {
        // 1. Flat uniform image -> zero false positives
        let mut flat = RgbaImageBuffer::new_transparent(256, 256);
        for px in flat.pixels.chunks_exact_mut(4) {
            px.copy_from_slice(&[110, 145, 190, 255]);
        }
        let flat_rep = detect_copy_move(&flat);
        assert!(flat_rep.matches.is_empty(), "flat image produced false positive: {flat_rep:?}");
        assert_eq!(flat_rep.anomaly_score, 0.0);

        // 2. Smooth 2D color gradient -> zero false positives
        let mut gradient = RgbaImageBuffer::new_transparent(256, 256);
        for y in 0..256u32 {
            for x in 0..256u32 {
                gradient.set_pixel(x, y, [x as u8, y as u8, ((x + y) / 2) as u8, 255]);
            }
        }
        let grad_rep = detect_copy_move(&gradient);
        assert!(
            grad_rep.matches.is_empty(),
            "smooth gradient produced false positive: {grad_rep:?}"
        );
        assert_eq!(grad_rep.anomaly_score, 0.0);

        // 3. Unmodified non-periodic textured scene -> zero false positives
        let mut img = make_non_periodic_scene(256, 256, 0x9988_7766_5544_3322);
        let clean_rep = detect_copy_move(&img);
        assert!(
            clean_rep.matches.is_empty(),
            "clean non-periodic scene produced false positive: {clean_rep:?}"
        );

        // 4. Deliberate 52x52 cloned patch copied from (28, 36) to (156, 140)
        let src_x = 28u32;
        let src_y = 36u32;
        let dst_x = 156u32;
        let dst_y = 140u32;
        let patch_w = 52u32;
        let patch_h = 52u32;
        for dy in 0..patch_h {
            for dx in 0..patch_w {
                let px = img.get_pixel(src_x + dx, src_y + dy).unwrap();
                img.set_pixel(dst_x + dx, dst_y + dy, px);
            }
        }

        let clone_rep = detect_copy_move(&img);
        assert!(
            !clone_rep.matches.is_empty(),
            "failed to detect synthetic copy-move clone: {clone_rep:?}"
        );
        assert!(clone_rep.anomaly_score >= 45.0);
        let top = &clone_rep.matches[0];
        assert!(top.block_count >= 4);
        assert!(top.similarity >= 95.0, "expected >=95% similarity for exact clone, got {:?}", top);
        assert!((top.src_x as i32 - src_x as i32).abs() <= 14);
        assert!((top.src_y as i32 - src_y as i32).abs() <= 14);
        assert!((top.dst_x as i32 - dst_x as i32).abs() <= 14);
        assert!((top.dst_y as i32 - dst_y as i32).abs() <= 14);
        assert!(!clone_rep.summary_zh.contains('!') && !clone_rep.summary_zh.contains('！'));

        // Verify overlay rendering preserves dimensions and annotates pixels
        let overlay = render_copy_move_overlay(&img, &clone_rep);
        assert_eq!((overlay.width, overlay.height), (256, 256));
        assert_ne!(overlay.pixels, img.pixels);
    }

    #[test]
    fn exif_thumbnail_detects_tampering_and_handles_90_180_270_rotations_without_false_positive() {
        // Build a distinctive asymmetric scene (so 0/90/180/270 orientations are all distinct)
        let mut main_img = RgbaImageBuffer::new_transparent(320, 240);
        for y in 0..240u32 {
            for x in 0..320u32 {
                let mut r = (30 + (x * 200) / 320) as u8;
                let mut g = (40 + (y * 180) / 240) as u8;
                let mut b = (200 - (x * 140) / 320) as u8;
                // Bright sun circle in top-left quadrant
                let dx = x as i32 - 70;
                let dy = y as i32 - 55;
                if dx * dx + dy * dy < 32 * 32 {
                    r = 250;
                    g = 220;
                    b = 70;
                }
                // Dark mountain block in bottom-right
                if x > 180 && y > 130 {
                    r = 35;
                    g = 52;
                    b = 68;
                }
                main_img.set_pixel(x, y, [r, g, b, 255]);
            }
        }

        // Authentic EXIF thumbnail downscaled to 160x120
        let thumb_0 = resize_rgba_bilinear(&main_img, 160, 120);
        let thumb_0_bytes = encode_rgba_as_jpeg_bytes(&thumb_0, 85);

        let ok_rep = compare_exif_thumbnail(&main_img, &thumb_0_bytes).unwrap();
        assert!(!ok_rep.mismatch_detected, "authentic thumbnail falsely flagged: {ok_rep:?}");
        assert_eq!(ok_rep.best_rotation_deg, 0);
        assert!(ok_rep.ssim > 0.90);
        assert!(ok_rep.phash_distance <= 6);

        // Camera stored thumbnail rotated 270 deg CW relative to oriented main image ->
        // rotating thumbnail 90 deg CW aligns it back to main_img with NO false positive!
        let thumb_pre_rotated = rotate_rgba_cw(&thumb_0, 270);
        let thumb_rot_bytes = encode_rgba_as_jpeg_bytes(&thumb_pre_rotated, 85);
        let rot_rep = compare_exif_thumbnail(&main_img, &thumb_rot_bytes).unwrap();
        assert!(
            !rot_rep.mismatch_detected,
            "rotated EXIF thumbnail falsely flagged as tampering: {rot_rep:?}"
        );
        assert_eq!(rot_rep.best_rotation_deg, 90);
        assert!(rot_rep.ssim > 0.90);

        // Deliberately altered main image vs original thumbnail -> MUST detect tampering!
        let mut tampered_main = main_img.clone();
        // Paint a huge contrasting forged banner & replace large portions of the scene
        for y in 20..220u32 {
            for x in 30..290u32 {
                let stripe = if ((x / 16) + (y / 16)) % 2 == 0 {
                    [235u8, 40, 85, 255]
                } else {
                    [20u8, 215, 195, 255]
                };
                tampered_main.set_pixel(x, y, stripe);
            }
        }

        let tamper_rep = compare_exif_thumbnail(&tampered_main, &thumb_0_bytes).unwrap();
        assert!(
            tamper_rep.mismatch_detected,
            "expected EXIF thumbnail mismatch to be detected: {tamper_rep:?}"
        );
        assert!(tamper_rep.anomaly_score >= 65.0);
        assert!(tamper_rep.ssim < 0.72 || tamper_rep.phash_distance > 14);
        assert!(tamper_rep.diff_rgba.width >= 256);
        assert!(!tamper_rep.summary_zh.contains('!') && !tamper_rep.summary_zh.contains('！'));
    }

    #[test]
    fn block_grid_detects_spliced_phase_mismatch_and_handles_edge_cases() {
        // Splice a (3, 4)-shifted Q62 JPEG patch inside an uncropped (0, 0) Q62 JPEG background
        let base = make_textured_scene(256, 256, 0x55AA_33CC_77EE_1199);
        let bg_jpg = jpeg_roundtrip_rgba(&base, 62);
        let donor_scene = make_textured_scene(256, 256, 0xDEAD_BEEF_4242_1337);
        let donor_jpg = jpeg_roundtrip_rgba(&donor_scene, 62);

        let mut spliced = bg_jpg.clone();
        for y in 64..192u32 {
            for x in 64..192u32 {
                let px = donor_jpg.get_pixel(x + 3, y + 4).unwrap();
                spliced.set_pixel(x, y, px);
            }
        }
        let rep = analyze_jpeg_block_grid(&spliced);
        assert!(
            !rep.suspicious_regions.is_empty() || rep.anomaly_score >= 25.0,
            "expected grid-phase splice detection, got: {rep:?}"
        );

        // Edge cases: empty / tiny images & invalid JPEG bytes must never panic
        let empty = RgbaImageBuffer::new_transparent(0, 0);
        assert_eq!(analyze_ela(&empty, 90, 15.0).anomaly_score, 0.0);
        assert_eq!(render_ela_overlay(&empty, 90, 15.0).width, 0);
        assert_eq!(analyze_jpeg_block_grid(&empty).anomaly_score, 0.0);
        assert_eq!(detect_copy_move(&empty).anomaly_score, 0.0);
        assert!(compare_exif_thumbnail(&empty, b"not a jpeg").is_err());
        assert!(compare_exif_thumbnail(&bg_jpg, b"").is_err());
        assert!(compare_exif_thumbnail(&bg_jpg, b"corrupt_bytes_123").is_err());
    }

    #[test]
    fn copy_move_scales_coordinates_back_on_large_images() {
        // 640x480 (> 384px working cap) with a 100x100 cloned patch from (60, 50) to (420, 300)
        let mut big = make_non_periodic_scene(640, 480, 0x1020_3040_5060_7080);
        for dy in 0..100u32 {
            for dx in 0..100u32 {
                let px = big.get_pixel(60 + dx, 50 + dy).unwrap();
                big.set_pixel(420 + dx, 300 + dy, px);
            }
        }
        let rep = detect_copy_move(&big);
        assert_eq!(rep.work_dims.0, 384);
        assert!(!rep.matches.is_empty(), "expected clone detection on downscaled 640x480 image");
        let top = &rep.matches[0];
        assert!((top.src_x as i32 - 60).abs() <= 24);
        assert!((top.src_y as i32 - 50).abs() <= 24);
        assert!((top.dst_x as i32 - 420).abs() <= 24);
        assert!((top.dst_y as i32 - 300).abs() <= 24);

        let overlay = render_copy_move_overlay(&big, &rep);
        assert_eq!((overlay.width, overlay.height), (640, 480));
    }
}
