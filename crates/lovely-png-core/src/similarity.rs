use crate::decoder::encode_rgba_to_png_chunks;
use crate::types::{CoreError, PngDocument, RgbaImageBuffer};
use serde::{Deserialize, Serialize};
use std::f64::consts::PI;

const MAX_ALIGN_DIM: u32 = 4096;
const MAX_SSIM_WORK_DIM: u32 = 1024;
const SSIM_C1: f64 = 6.5025; // (0.01 * 255)^2
const SSIM_C2: f64 = 58.5225; // (0.03 * 255)^2

/// Strategy used to align two images with differing dimensions before pixel-level comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SimilarityAlignMode {
    #[default]
    ResizeToA,
    ResizeToB,
    CenterCrop,
}

impl SimilarityAlignMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::ResizeToA => "对齐图 A",
            Self::ResizeToB => "对齐图 B",
            Self::CenterCrop => "居中裁切",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::ResizeToA => "Fit to A",
            Self::ResizeToB => "Fit to B",
            Self::CenterCrop => "Center Crop",
        }
    }
}

/// Visual rendering mode for the generated similarity difference heatmap.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SimilarityDiffVisualMode {
    #[default]
    PixelDiffAmplified,
    SsimStructureMap,
}

impl SimilarityDiffVisualMode {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::PixelDiffAmplified => "像素差异放大",
            Self::SsimStructureMap => "局部 SSIM 差异",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::PixelDiffAmplified => "Amplified Pixel Diff",
            Self::SsimStructureMap => "Local SSIM Map",
        }
    }
}

/// High-level human-readable similarity verdict derived from calibrated multi-metric scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SimilarityVerdict {
    Identical,
    NearlyIdentical,
    HighSimilarity,
    ModerateSimilarity,
    Different,
}

impl SimilarityVerdict {
    pub fn label_zh(self) -> &'static str {
        match self {
            Self::Identical => "完全一致",
            Self::NearlyIdentical => "极度相似",
            Self::HighSimilarity => "高度相似 · 局部改动",
            Self::ModerateSimilarity => "中度相似 · 明显差异",
            Self::Different => "明显不同",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            Self::Identical => "Pixel-Identical",
            Self::NearlyIdentical => "Nearly Identical",
            Self::HighSimilarity => "High · Local Edits",
            Self::ModerateSimilarity => "Moderate Difference",
            Self::Different => "Clearly Different",
        }
    }
}

/// Full multi-dimensional similarity report between two RGBA8 images.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimilarityReport {
    pub dims_a: (u32, u32),
    pub dims_b: (u32, u32),
    pub aligned_dims: (u32, u32),
    pub dims_matched: bool,
    pub align_mode: SimilarityAlignMode,
    pub verdict: SimilarityVerdict,
    pub overall_score: f32,

    // Structural Similarity (SSIM)
    pub ssim: f32,
    pub ssim_pct: f32,
    pub ssim_grid_w: usize,
    pub ssim_grid_h: usize,
    pub ssim_tile_scores: Vec<f32>,

    // Perceptual Hashes (computed on original A & B, resolution-independent)
    pub phash_a: u64,
    pub phash_b: u64,
    pub phash_distance: u32,
    pub phash_similarity_pct: f32,
    pub dhash_a: u64,
    pub dhash_b: u64,
    pub dhash_distance: u32,
    pub dhash_similarity_pct: f32,

    // Pixel Fidelity (PSNR / MSE / MAE / Per-Channel)
    pub psnr_db: Option<f32>,
    pub mse: f32,
    pub mae: f32,
    pub total_pixels: usize,
    pub diff_pixel_count: usize,
    pub diff_pixel_pct: f32,
    pub channel_mae: [f32; 4],
    pub channel_max_delta: [u8; 4],
    pub pixel_exact_identical: bool,

    // Color Histogram Similarity (computed on original A & B, resolution-independent)
    pub histogram_bhattacharyya_pct: f32,
    pub histogram_cosine_pct: f32,
    pub color_similarity_pct: f32,

    // Beginner-friendly plain-language summaries
    pub summary_zh: String,
    pub summary_en: String,
}

/// Fast bilinear resampling for RGBA8 buffers.
///
/// Safely handles `0x0`, `1x1`, and arbitrary aspect ratios; returns an exact clone when
/// dimensions already match.
pub fn resize_rgba_bilinear(
    src: &RgbaImageBuffer,
    target_w: u32,
    target_h: u32,
) -> RgbaImageBuffer {
    if target_w == 0 || target_h == 0 || src.width == 0 || src.height == 0 {
        return RgbaImageBuffer::new_transparent(target_w, target_h);
    }
    if src.width == target_w && src.height == target_h {
        return src.clone();
    }

    let sw = src.width as usize;
    let sh = src.height as usize;
    let tw = target_w as usize;
    let th = target_h as usize;
    let expected_src = sw.saturating_mul(sh).saturating_mul(4);
    if src.pixels.len() < expected_src {
        return RgbaImageBuffer::new_transparent(target_w, target_h);
    }

    let scale_x = sw as f32 / tw as f32;
    let scale_y = sh as f32 / th as f32;
    let max_sx = (sw - 1) as f32;
    let max_sy = (sh - 1) as f32;

    let mut x_map = Vec::with_capacity(tw);
    for tx in 0..tw {
        let sx = (((tx as f32) + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
        let x0 = sx.floor() as usize;
        let x1 = (x0 + 1).min(sw - 1);
        let fx = sx - (x0 as f32);
        x_map.push((x0 * 4, x1 * 4, fx));
    }

    let mut out = vec![0u8; tw.saturating_mul(th).saturating_mul(4)];
    let row_stride = sw * 4;

    for ty in 0..th {
        let sy = (((ty as f32) + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - (y0 as f32);
        let inv_fy = 1.0 - fy;

        let row0 = &src.pixels[y0 * row_stride..(y0 + 1) * row_stride];
        let row1 = &src.pixels[y1 * row_stride..(y1 + 1) * row_stride];
        let out_row = &mut out[ty * tw * 4..(ty + 1) * tw * 4];

        for (tx, &(x0_off, x1_off, fx)) in x_map.iter().enumerate() {
            let inv_fx = 1.0 - fx;
            let w00 = inv_fx * inv_fy;
            let w10 = fx * inv_fy;
            let w01 = inv_fx * fy;
            let w11 = fx * fy;
            let dst_off = tx * 4;

            for c in 0..4 {
                let v = (row0[x0_off + c] as f32) * w00
                    + (row0[x1_off + c] as f32) * w10
                    + (row1[x0_off + c] as f32) * w01
                    + (row1[x1_off + c] as f32) * w11;
                out_row[dst_off + c] = v.round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    RgbaImageBuffer {
        width: target_w,
        height: target_h,
        pixels: out,
    }
}

/// Center-crops an RGBA8 buffer to `(crop_w, crop_h)` clamped to the source bounds.
pub fn center_crop_rgba(src: &RgbaImageBuffer, crop_w: u32, crop_h: u32) -> RgbaImageBuffer {
    let out_w = crop_w.min(src.width);
    let out_h = crop_h.min(src.height);
    if out_w == 0 || out_h == 0 {
        return RgbaImageBuffer::new_transparent(out_w, out_h);
    }
    if out_w == src.width && out_h == src.height {
        return src.clone();
    }

    let sw = src.width as usize;
    let sh = src.height as usize;
    if src.pixels.len() < sw.saturating_mul(sh).saturating_mul(4) {
        return RgbaImageBuffer::new_transparent(out_w, out_h);
    }

    let x_off = ((src.width - out_w) / 2) as usize;
    let y_off = ((src.height - out_h) / 2) as usize;
    let ow = out_w as usize;
    let oh = out_h as usize;

    let mut out = vec![0u8; ow.saturating_mul(oh).saturating_mul(4)];
    let src_row_bytes = sw * 4;
    let dst_row_bytes = ow * 4;
    let x_byte_off = x_off * 4;

    for y in 0..oh {
        let src_start = (y_off + y) * src_row_bytes + x_byte_off;
        let dst_start = y * dst_row_bytes;
        out[dst_start..dst_start + dst_row_bytes]
            .copy_from_slice(&src.pixels[src_start..src_start + dst_row_bytes]);
    }

    RgbaImageBuffer {
        width: out_w,
        height: out_h,
        pixels: out,
    }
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

/// Aligns a pair of RGBA8 images according to `mode`, capping gigantic inputs safely at `4096x4096`.
///
/// When both inputs already share the same dimensions (within `4096x4096`), both are cloned
/// directly without resampling.
pub fn align_image_pair(
    a: &RgbaImageBuffer,
    b: &RgbaImageBuffer,
    mode: SimilarityAlignMode,
) -> (RgbaImageBuffer, RgbaImageBuffer) {
    if a.width == 0 || a.height == 0 || b.width == 0 || b.height == 0 {
        return (
            RgbaImageBuffer::new_transparent(0, 0),
            RgbaImageBuffer::new_transparent(0, 0),
        );
    }

    if a.width == b.width && a.height == b.height {
        let (tw, th) = cap_dims(a.width, a.height, MAX_ALIGN_DIM);
        if tw == a.width && th == a.height {
            return (a.clone(), b.clone());
        }
        return (
            resize_rgba_bilinear(a, tw, th),
            resize_rgba_bilinear(b, tw, th),
        );
    }

    match mode {
        SimilarityAlignMode::ResizeToA => {
            let (tw, th) = cap_dims(a.width, a.height, MAX_ALIGN_DIM);
            (
                resize_rgba_bilinear(a, tw, th),
                resize_rgba_bilinear(b, tw, th),
            )
        }
        SimilarityAlignMode::ResizeToB => {
            let (tw, th) = cap_dims(b.width, b.height, MAX_ALIGN_DIM);
            (
                resize_rgba_bilinear(a, tw, th),
                resize_rgba_bilinear(b, tw, th),
            )
        }
        SimilarityAlignMode::CenterCrop => {
            let cw = a.width.min(b.width);
            let ch = a.height.min(b.height);
            let ca = center_crop_rgba(a, cw, ch);
            let cb = center_crop_rgba(b, cw, ch);
            let (tw, th) = cap_dims(cw, ch, MAX_ALIGN_DIM);
            if tw == cw && th == ch {
                (ca, cb)
            } else {
                (
                    resize_rgba_bilinear(&ca, tw, th),
                    resize_rgba_bilinear(&cb, tw, th),
                )
            }
        }
    }
}

#[inline]
fn rgba_luminance(r: u8, g: u8, b: u8, a: u8) -> f64 {
    let lum = 0.299 * (r as f64) + 0.587 * (g as f64) + 0.114 * (b as f64);
    if a == 255 {
        lum
    } else {
        lum * ((a as f64) / 255.0)
    }
}

/// Resamples image luminance to `dst_w x dst_h` using area averaging when downscaling
/// and bilinear interpolation when upscaling, ensuring strong resolution invariance.
fn resample_luminance(img: &RgbaImageBuffer, dst_w: usize, dst_h: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; dst_w * dst_h];
    if img.width == 0 || img.height == 0 || dst_w == 0 || dst_h == 0 {
        return out;
    }
    let sw = img.width as usize;
    let sh = img.height as usize;
    if img.pixels.len() < sw.saturating_mul(sh).saturating_mul(4) {
        return out;
    }

    if sw >= dst_w && sh >= dst_h {
        // Box/area-average downsampling
        for dy in 0..dst_h {
            let y0 = (dy * sh) / dst_h;
            let y1 = (((dy + 1) * sh) / dst_h).max(y0 + 1).min(sh);
            for dx in 0..dst_w {
                let x0 = (dx * sw) / dst_w;
                let x1 = (((dx + 1) * sw) / dst_w).max(x0 + 1).min(sw);
                let mut sum = 0.0_f64;
                let mut count = 0usize;
                for sy in y0..y1 {
                    let row_off = sy * sw * 4;
                    for sx in x0..x1 {
                        let off = row_off + sx * 4;
                        sum += rgba_luminance(
                            img.pixels[off],
                            img.pixels[off + 1],
                            img.pixels[off + 2],
                            img.pixels[off + 3],
                        );
                        count += 1;
                    }
                }
                out[dy * dst_w + dx] = if count > 0 { sum / (count as f64) } else { 0.0 };
            }
        }
    } else {
        // Bilinear fallback when either axis is upscaled
        let scale_x = sw as f64 / dst_w as f64;
        let scale_y = sh as f64 / dst_h as f64;
        let max_sx = (sw - 1) as f64;
        let max_sy = (sh - 1) as f64;

        let lum_at = |x: usize, y: usize| -> f64 {
            let off = (y * sw + x) * 4;
            rgba_luminance(
                img.pixels[off],
                img.pixels[off + 1],
                img.pixels[off + 2],
                img.pixels[off + 3],
            )
        };

        for dy in 0..dst_h {
            let sy = (((dy as f64) + 0.5) * scale_y - 0.5).clamp(0.0, max_sy);
            let y0 = sy.floor() as usize;
            let y1 = (y0 + 1).min(sh - 1);
            let fy = sy - (y0 as f64);
            for dx in 0..dst_w {
                let sx = (((dx as f64) + 0.5) * scale_x - 0.5).clamp(0.0, max_sx);
                let x0 = sx.floor() as usize;
                let x1 = (x0 + 1).min(sw - 1);
                let fx = sx - (x0 as f64);

                let v00 = lum_at(x0, y0);
                let v10 = lum_at(x1, y0);
                let v01 = lum_at(x0, y1);
                let v11 = lum_at(x1, y1);
                out[dy * dst_w + dx] = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy)
                    + (v01 * (1.0 - fx) + v11 * fx) * fy;
            }
        }
    }

    out
}

/// Computes a 64-bit DCT perceptual hash (`pHash`) on the image luminance.
///
/// Resamples luminance to `32x32`, computes the separable 2D Type-II DCT low-frequency `8x8`
/// block, uses the midpoint luminance for the DC bit (`0`), and thresholds the 63 AC coefficients
/// against their median.
pub fn compute_phash(img: &RgbaImageBuffer) -> u64 {
    if img.width == 0 || img.height == 0 {
        return 0;
    }

    const N: usize = 32;
    const K: usize = 8;

    let grid = resample_luminance(img, N, N);

    // Precompute normalized Type-II DCT basis for frequencies k in 0..8
    let mut cos_tbl = [[0.0_f64; N]; K];
    for (k, row) in cos_tbl.iter_mut().enumerate() {
        let alpha = if k == 0 {
            (1.0 / (N as f64)).sqrt()
        } else {
            (2.0 / (N as f64)).sqrt()
        };
        for (n, entry) in row.iter_mut().enumerate() {
            let angle = PI * ((2 * n + 1) as f64) * (k as f64) / ((2 * N) as f64);
            *entry = alpha * angle.cos();
        }
    }

    // 1D DCT along rows, keeping only first 8 horizontal frequencies: temp[y][u]
    let mut temp = [[0.0_f64; K]; N];
    for y in 0..N {
        let src_row = &grid[y * N..(y + 1) * N];
        for u in 0..K {
            let basis = &cos_tbl[u];
            let mut sum = 0.0_f64;
            for x in 0..N {
                sum += src_row[x] * basis[x];
            }
            temp[y][u] = sum;
        }
    }

    // 1D DCT along columns for those 8 columns, keeping first 8 vertical frequencies: dct[v][u]
    let mut low = [0.0_f64; K * K];
    for v in 0..K {
        let basis = &cos_tbl[v];
        for u in 0..K {
            let mut sum = 0.0_f64;
            for (y, row) in temp.iter().enumerate() {
                sum += row[u] * basis[y];
            }
            low[v * K + u] = sum;
        }
    }

    // Compute median of the 63 AC low-frequency coefficients (excluding DC at index 0)
    let mut ac_sorted = [0.0_f64; K * K - 1];
    ac_sorted.copy_from_slice(&low[1..]);
    ac_sorted.sort_by(|a, b| a.total_cmp(b));
    let ac_median = ac_sorted[ac_sorted.len() / 2];

    let mut hash = 0u64;
    // Bit 0 encodes whether global mean luminance (DC / 32) exceeds midpoint 127.5
    if (low[0] / (N as f64)) > 127.5 {
        hash |= 1u64;
    }
    for (idx, &val) in low.iter().enumerate().skip(1) {
        if val > ac_median {
            hash |= 1u64 << idx;
        }
    }
    hash
}

/// Computes a 64-bit gradient difference hash (`dHash`) on a `9x8` resampled luminance grid.
pub fn compute_dhash(img: &RgbaImageBuffer) -> u64 {
    if img.width == 0 || img.height == 0 {
        return 0;
    }
    let grid = resample_luminance(img, 9, 8);
    let mut hash = 0u64;
    for y in 0..8usize {
        let row_off = y * 9;
        for x in 0..8usize {
            if grid[row_off + x] > grid[row_off + x + 1] {
                hash |= 1u64 << (y * 8 + x);
            }
        }
    }
    hash
}

struct ColorHistograms {
    per_channel_rgb: [f64; 48], // 3 channels * 16 bins
    alpha_bins: [f64; 16],
    has_non_opaque: bool,
    joint_rgb: Vec<f64>, // 8 * 8 * 8 = 512 bins
}

fn build_color_histograms(img: &RgbaImageBuffer) -> ColorHistograms {
    let mut rgb_counts = [0u64; 48];
    let mut alpha_counts = [0u64; 16];
    let mut joint_counts = vec![0u64; 512];
    let mut has_non_opaque = false;

    let pixel_count = (img.width as usize).saturating_mul(img.height as usize);
    let usable = (img.pixels.len() / 4).min(pixel_count);

    for px in img.pixels[..usable * 4].chunks_exact(4) {
        let r = px[0] as usize;
        let g = px[1] as usize;
        let b = px[2] as usize;
        let a = px[3] as usize;

        if a < 255 {
            has_non_opaque = true;
        }

        rgb_counts[r >> 4] += 1;
        rgb_counts[16 + (g >> 4)] += 1;
        rgb_counts[32 + (b >> 4)] += 1;
        alpha_counts[a >> 4] += 1;

        let j_idx = ((r >> 5) << 6) | ((g >> 5) << 3) | (b >> 5);
        joint_counts[j_idx] += 1;
    }

    let mut per_channel_rgb = [0.0_f64; 48];
    let mut alpha_bins = [0.0_f64; 16];
    let mut joint_rgb = vec![0.0_f64; 512];

    if usable > 0 {
        let inv_n = 1.0 / (usable as f64);
        let inv_rgb = 1.0 / (3.0 * (usable as f64));
        for i in 0..48 {
            per_channel_rgb[i] = (rgb_counts[i] as f64) * inv_rgb;
        }
        for i in 0..16 {
            alpha_bins[i] = (alpha_counts[i] as f64) * inv_n;
        }
        for i in 0..512 {
            joint_rgb[i] = (joint_counts[i] as f64) * inv_n;
        }
    }

    ColorHistograms {
        per_channel_rgb,
        alpha_bins,
        has_non_opaque,
        joint_rgb,
    }
}

fn bhattacharyya_and_cosine(p: &[f64], q: &[f64]) -> (f64, f64) {
    let mut bc = 0.0_f64;
    let mut dot = 0.0_f64;
    let mut norm_p = 0.0_f64;
    let mut norm_q = 0.0_f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        bc += (pi * qi).sqrt();
        dot += pi * qi;
        norm_p += pi * pi;
        norm_q += qi * qi;
    }
    let cos = if norm_p > 0.0 && norm_q > 0.0 {
        dot / (norm_p.sqrt() * norm_q.sqrt())
    } else if norm_p == 0.0 && norm_q == 0.0 {
        1.0
    } else {
        0.0
    };
    (bc.clamp(0.0, 1.0), cos.clamp(0.0, 1.0))
}

fn compute_color_histogram_similarity(a: &RgbaImageBuffer, b: &RgbaImageBuffer) -> (f32, f32, f32) {
    let empty_a = a.width == 0 || a.height == 0;
    let empty_b = b.width == 0 || b.height == 0;
    if empty_a && empty_b {
        return (100.0, 100.0, 100.0);
    }
    if empty_a || empty_b {
        return (0.0, 0.0, 0.0);
    }

    let ha = build_color_histograms(a);
    let hb = build_color_histograms(b);

    let (bc_rgb_ch, cos_rgb_ch) = bhattacharyya_and_cosine(&ha.per_channel_rgb, &hb.per_channel_rgb);
    let (bc_joint, cos_joint) = bhattacharyya_and_cosine(&ha.joint_rgb, &hb.joint_rgb);

    let (bc_ch, cos_ch) = if ha.has_non_opaque || hb.has_non_opaque {
        let (bc_a, cos_a) = bhattacharyya_and_cosine(&ha.alpha_bins, &hb.alpha_bins);
        (0.75 * bc_rgb_ch + 0.25 * bc_a, 0.75 * cos_rgb_ch + 0.25 * cos_a)
    } else {
        (bc_rgb_ch, cos_rgb_ch)
    };

    let bc_pct = ((0.5 * bc_ch + 0.5 * bc_joint).clamp(0.0, 1.0) * 100.0) as f32;
    let cos_pct = ((0.5 * cos_ch + 0.5 * cos_joint).clamp(0.0, 1.0) * 100.0) as f32;
    let avg_pct = (0.5 * (bc_pct + cos_pct)).clamp(0.0, 100.0);
    (bc_pct, cos_pct, avg_pct)
}

#[inline]
fn ssim_from_moments(
    sum_x: f64,
    sum_y: f64,
    sum_x2: f64,
    sum_y2: f64,
    sum_xy: f64,
    n: f64,
) -> f64 {
    if n <= 0.0 {
        return 1.0;
    }
    let mu_x = sum_x / n;
    let mu_y = sum_y / n;
    let var_x = (sum_x2 / n - mu_x * mu_x).max(0.0);
    let var_y = (sum_y2 / n - mu_y * mu_y).max(0.0);
    let cov_xy = sum_xy / n - mu_x * mu_y;

    let num = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov_xy + SSIM_C2);
    let den = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2);
    if den <= 0.0 {
        1.0
    } else {
        (num / den).clamp(-1.0, 1.0)
    }
}

/// Computes tiled SSIM across a `<= 32x32` spatial grid on luminance + RGB (and Alpha when
/// transparency is present), returning `(mean_ssim, grid_w, grid_h, tile_scores)`.
fn compute_tiled_ssim(
    aligned_a: &RgbaImageBuffer,
    aligned_b: &RgbaImageBuffer,
) -> (f32, usize, usize, Vec<f32>) {
    if aligned_a.width == 0 || aligned_a.height == 0 {
        return (1.0, 0, 0, Vec::new());
    }

    let (work_w, work_h) = cap_dims(aligned_a.width, aligned_a.height, MAX_SSIM_WORK_DIM);
    let (tmp_a, tmp_b);
    let (buf_a, buf_b) = if work_w == aligned_a.width && work_h == aligned_a.height {
        (aligned_a, aligned_b)
    } else {
        tmp_a = resize_rgba_bilinear(aligned_a, work_w, work_h);
        tmp_b = resize_rgba_bilinear(aligned_b, work_w, work_h);
        (&tmp_a, &tmp_b)
    };

    let w = buf_a.width as usize;
    let h = buf_a.height as usize;
    let grid_w = (w / 8).clamp(1, 32);
    let grid_h = (h / 8).clamp(1, 32);

    let mut tile_scores = Vec::with_capacity(grid_w * grid_h);
    let mut sum_ssim = 0.0_f64;

    for gy in 0..grid_h {
        let y0 = (gy * h) / grid_h;
        let y1 = (((gy + 1) * h) / grid_h).max(y0 + 1).min(h);
        for gx in 0..grid_w {
            let x0 = (gx * w) / grid_w;
            let x1 = (((gx + 1) * w) / grid_w).max(x0 + 1).min(w);

            // Accumulate moments for [Y, R, G, B, A]
            let mut sx = [0.0_f64; 5];
            let mut sy = [0.0_f64; 5];
            let mut sx2 = [0.0_f64; 5];
            let mut sy2 = [0.0_f64; 5];
            let mut sxy = [0.0_f64; 5];
            let mut count = 0usize;
            let mut tile_exact = true;
            let mut has_alpha_diff_or_trans = false;

            for y in y0..y1 {
                let row_off = y * w * 4;
                for x in x0..x1 {
                    let off = row_off + x * 4;
                    let ra = buf_a.pixels[off];
                    let ga = buf_a.pixels[off + 1];
                    let ba = buf_a.pixels[off + 2];
                    let aa = buf_a.pixels[off + 3];

                    let rb = buf_b.pixels[off];
                    let gb = buf_b.pixels[off + 1];
                    let bb = buf_b.pixels[off + 2];
                    let ab = buf_b.pixels[off + 3];

                    if ra != rb || ga != gb || ba != bb || aa != ab {
                        tile_exact = false;
                    }
                    if aa < 255 || ab < 255 {
                        has_alpha_diff_or_trans = true;
                    }

                    let la = rgba_luminance(ra, ga, ba, aa);
                    let lb = rgba_luminance(rb, gb, bb, ab);
                    let va = [la, ra as f64, ga as f64, ba as f64, aa as f64];
                    let vb = [lb, rb as f64, gb as f64, bb as f64, ab as f64];

                    for c in 0..5 {
                        sx[c] += va[c];
                        sy[c] += vb[c];
                        sx2[c] += va[c] * va[c];
                        sy2[c] += vb[c] * vb[c];
                        sxy[c] += va[c] * vb[c];
                    }
                    count += 1;
                }
            }

            let tile_ssim_raw = if tile_exact {
                1.0_f64
            } else {
                let n = count as f64;
                let s_y = ssim_from_moments(sx[0], sy[0], sx2[0], sy2[0], sxy[0], n);
                let s_r = ssim_from_moments(sx[1], sy[1], sx2[1], sy2[1], sxy[1], n);
                let s_g = ssim_from_moments(sx[2], sy[2], sx2[2], sy2[2], sxy[2], n);
                let s_b = ssim_from_moments(sx[3], sy[3], sx2[3], sy2[3], sxy[3], n);
                if has_alpha_diff_or_trans {
                    let s_a = ssim_from_moments(sx[4], sy[4], sx2[4], sy2[4], sxy[4], n);
                    0.35 * s_y + 0.175 * s_r + 0.175 * s_g + 0.175 * s_b + 0.125 * s_a
                } else {
                    0.40 * s_y + 0.20 * s_r + 0.20 * s_g + 0.20 * s_b
                }
            }
            .clamp(-1.0, 1.0);

            sum_ssim += tile_ssim_raw;
            tile_scores.push(tile_ssim_raw.clamp(0.0, 1.0) as f32);
        }
    }

    let mean_ssim = if tile_scores.is_empty() {
        1.0_f32
    } else {
        (sum_ssim / (tile_scores.len() as f64)).clamp(0.0, 1.0) as f32
    };

    (mean_ssim, grid_w, grid_h, tile_scores)
}

#[allow(clippy::too_many_arguments)]
fn build_summaries(
    verdict: SimilarityVerdict,
    dims_matched: bool,
    dims_a: (u32, u32),
    dims_b: (u32, u32),
    align_mode: SimilarityAlignMode,
    overall_score: f32,
    ssim_pct: f32,
    diff_pixel_count: usize,
    diff_pixel_pct: f32,
    channel_max_delta: [u8; 4],
    phash_similarity_pct: f32,
) -> (String, String) {
    let max_delta = channel_max_delta.into_iter().max().unwrap_or(0);

    match verdict {
        SimilarityVerdict::Identical => (
            format!(
                "两张图片尺寸均为 {}×{}，所有像素的 RGBA 通道数值完全一致，没有任何视觉或位级差异。",
                dims_a.0, dims_a.1
            ),
            format!(
                "Both images measure {}x{} and match across every RGBA pixel with zero visual or bit-level difference.",
                dims_a.0, dims_a.1
            ),
        ),
        SimilarityVerdict::NearlyIdentical => {
            if !dims_matched {
                (
                    format!(
                        "两张图片原始尺寸不同（{}×{} 与 {}×{}），按「{}」对齐后综合相似度为 {:.2}%，视觉内容高度一致，可能是缩放或重新导出版本。",
                        dims_a.0,
                        dims_a.1,
                        dims_b.0,
                        dims_b.1,
                        align_mode.label_zh(),
                        overall_score
                    ),
                    format!(
                        "The two images have different dimensions ({}x{} vs {}x{}). After aligning with {}, overall similarity is {:.2}%, indicating a likely resized or re-exported copy.",
                        dims_a.0,
                        dims_a.1,
                        dims_b.0,
                        dims_b.1,
                        align_mode.label_en(),
                        overall_score
                    ),
                )
            } else if max_delta <= 4 {
                (
                    format!(
                        "两张图片肉眼几乎无法区分（综合相似度 {:.2}%），仅存在 {} 个像素的极微弱数值波动（最大通道差 {}），常见于无损重编码、轻微抖动或 LSB 隐写修改。",
                        overall_score, diff_pixel_count, max_delta
                    ),
                    format!(
                        "The two images are virtually indistinguishable to the eye ({:.2}% overall). Only {} pixels differ with a tiny maximum channel delta of {}, typical of subtle dithering or LSB modifications.",
                        overall_score, diff_pixel_count, max_delta
                    ),
                )
            } else {
                (
                    format!(
                        "两张图片整体极度接近（综合相似度 {:.2}%，SSIM {:.2}%），有 {} 个像素（{:.2}%）存在细微变化，可切换差异热力图定位具体位置。",
                        overall_score, ssim_pct, diff_pixel_count, diff_pixel_pct
                    ),
                    format!(
                        "The images are nearly identical ({:.2}% overall, {:.2}% SSIM), with {} pixels ({:.2}%) showing minor differences visible in the diff heatmap.",
                        overall_score, ssim_pct, diff_pixel_count, diff_pixel_pct
                    ),
                )
            }
        }
        SimilarityVerdict::HighSimilarity => {
            if !dims_matched {
                (
                    format!(
                        "两张图片内容高度相似（综合 {:.2}%，感知哈希 {:.1}%），原始分辨率分别为 {}×{} 与 {}×{}，按「{}」对齐后可见重采样或局部微调差异。",
                        overall_score,
                        phash_similarity_pct,
                        dims_a.0,
                        dims_a.1,
                        dims_b.0,
                        dims_b.1,
                        align_mode.label_zh()
                    ),
                    format!(
                        "The images share strong visual similarity ({:.2}% overall, {:.1}% pHash) across different resolutions ({}x{} vs {}x{}), with resampling or local differences after {}.",
                        overall_score,
                        phash_similarity_pct,
                        dims_a.0,
                        dims_a.1,
                        dims_b.0,
                        dims_b.1,
                        align_mode.label_en()
                    ),
                )
            } else {
                (
                    format!(
                        "两张图片主体画面一致（综合相似度 {:.2}%，SSIM {:.2}%），但在局部区域存在明显改动（差异像素占比 {:.2}%），建议结合局部 SSIM 差异图查看编辑范围。",
                        overall_score, ssim_pct, diff_pixel_pct
                    ),
                    format!(
                        "Both images share the same primary scene ({:.2}% overall, {:.2}% SSIM) with localized edits affecting {:.2}% of pixels. Inspect the Local SSIM Map to pinpoint edited regions.",
                        overall_score, ssim_pct, diff_pixel_pct
                    ),
                )
            }
        }
        SimilarityVerdict::ModerateSimilarity => (
            format!(
                "两张图片保留了部分相似结构或色调（综合相似度 {:.2}%，SSIM {:.2}%），但整体已产生较大改动，差异像素占比 {:.2}%。",
                overall_score, ssim_pct, diff_pixel_pct
            ),
            format!(
                "The images retain some shared structure or palette ({:.2}% overall, {:.2}% SSIM), but show substantial differences across {:.2}% of pixels.",
                overall_score, ssim_pct, diff_pixel_pct
            ),
        ),
        SimilarityVerdict::Different => (
            format!(
                "两张图片在结构、纹理与像素分布上明显不同（综合相似度 {:.2}%，SSIM {:.2}%，感知哈希 {:.1}%），大概率并非同一张画面或经历了剧烈反色/重绘。",
                overall_score, ssim_pct, phash_similarity_pct
            ),
            format!(
                "The images differ substantially in structure, texture, and pixel distribution ({:.2}% overall, {:.2}% SSIM, {:.1}% pHash), indicating different content or heavy transformation.",
                overall_score, ssim_pct, phash_similarity_pct
            ),
        ),
    }
}

/// Computes a comprehensive multi-metric similarity report between two RGBA8 images.
///
/// - Perceptual hashes (`pHash`, `dHash`) and color histograms are computed on the original inputs
///   for resolution independence.
/// - Pixel fidelity (`PSNR`, `MSE`, `MAE`, per-channel deltas) and tiled `SSIM` are computed on
///   the aligned image pair.
pub fn compute_image_similarity(
    a: &RgbaImageBuffer,
    b: &RgbaImageBuffer,
    mode: SimilarityAlignMode,
) -> SimilarityReport {
    let dims_a = (a.width, a.height);
    let dims_b = (b.width, b.height);
    let dims_matched = dims_a == dims_b;

    // 1. Resolution-independent perceptual hashes on ORIGINAL A & B
    let phash_a = compute_phash(a);
    let phash_b = compute_phash(b);
    let phash_distance = (phash_a ^ phash_b).count_ones();
    let phash_similarity_pct = (((64 - phash_distance) as f64 / 64.0) * 100.0) as f32;

    let dhash_a = compute_dhash(a);
    let dhash_b = compute_dhash(b);
    let dhash_distance = (dhash_a ^ dhash_b).count_ones();
    let dhash_similarity_pct = (((64 - dhash_distance) as f64 / 64.0) * 100.0) as f32;

    // 2. Resolution-independent color histogram similarity on ORIGINAL A & B
    let (histogram_bhattacharyya_pct, histogram_cosine_pct, color_similarity_pct) =
        compute_color_histogram_similarity(a, b);

    // 3. Align image pair
    let (aligned_a, aligned_b) = align_image_pair(a, b, mode);
    let aligned_dims = (aligned_a.width, aligned_a.height);

    // 4. Exact pixel fidelity metrics on full aligned buffers
    let total_pixels = (aligned_a.width as usize).saturating_mul(aligned_a.height as usize);
    let usable_pixels = (aligned_a.pixels.len() / 4)
        .min(aligned_b.pixels.len() / 4)
        .min(total_pixels);

    let mut diff_pixel_count = 0usize;
    let mut sum_abs = [0u64; 4];
    let mut sum_sq = 0u64;
    let mut channel_max_delta = [0u8; 4];

    for (pa, pb) in aligned_a.pixels[..usable_pixels * 4]
        .chunks_exact(4)
        .zip(aligned_b.pixels[..usable_pixels * 4].chunks_exact(4))
    {
        let d0 = pa[0].abs_diff(pb[0]);
        let d1 = pa[1].abs_diff(pb[1]);
        let d2 = pa[2].abs_diff(pb[2]);
        let d3 = pa[3].abs_diff(pb[3]);

        if (d0 | d1 | d2 | d3) != 0 {
            diff_pixel_count += 1;
            if d0 > channel_max_delta[0] {
                channel_max_delta[0] = d0;
            }
            if d1 > channel_max_delta[1] {
                channel_max_delta[1] = d1;
            }
            if d2 > channel_max_delta[2] {
                channel_max_delta[2] = d2;
            }
            if d3 > channel_max_delta[3] {
                channel_max_delta[3] = d3;
            }

            let d0u = d0 as u64;
            let d1u = d1 as u64;
            let d2u = d2 as u64;
            let d3u = d3 as u64;
            sum_abs[0] += d0u;
            sum_abs[1] += d1u;
            sum_abs[2] += d2u;
            sum_abs[3] += d3u;
            sum_sq += d0u * d0u + d1u * d1u + d2u * d2u + d3u * d3u;
        }
    }

    let (mse, mae, channel_mae, diff_pixel_pct, psnr_db) = if usable_pixels == 0 {
        (0.0_f32, 0.0_f32, [0.0_f32; 4], 0.0_f32, None)
    } else {
        let px_f = usable_pixels as f64;
        let samples_f = px_f * 4.0;
        let mse_f64 = (sum_sq as f64) / samples_f;
        let ch_mae = [
            (sum_abs[0] as f64 / px_f) as f32,
            (sum_abs[1] as f64 / px_f) as f32,
            (sum_abs[2] as f64 / px_f) as f32,
            (sum_abs[3] as f64 / px_f) as f32,
        ];
        let mae_f32 = ((sum_abs[0] + sum_abs[1] + sum_abs[2] + sum_abs[3]) as f64 / samples_f) as f32;
        let diff_pct = ((diff_pixel_count as f64 / px_f) * 100.0).clamp(0.0, 100.0) as f32;
        let psnr = if sum_sq == 0 {
            None
        } else {
            let db = 10.0 * ((255.0_f64 * 255.0_f64) / mse_f64).log10();
            Some(db.max(0.0) as f32)
        };
        (mse_f64 as f32, mae_f32, ch_mae, diff_pct, psnr)
    };

    let pixel_exact_identical = dims_matched && diff_pixel_count == 0;

    // 5. Tiled SSIM
    let (ssim, ssim_grid_w, ssim_grid_h, ssim_tile_scores) =
        compute_tiled_ssim(&aligned_a, &aligned_b);
    let ssim_pct = (ssim * 100.0).clamp(0.0, 100.0);

    // 6. Calibrated composite score & verdict
    let (overall_score, verdict) = if pixel_exact_identical {
        (100.0_f32, SimilarityVerdict::Identical)
    } else {
        let phash_dhash_avg = 0.5 * (phash_similarity_pct + dhash_similarity_pct);
        let psnr_norm_pct = match psnr_db {
            None => 100.0_f32,
            Some(db) => (((db - 10.0) / 40.0) * 100.0).clamp(0.0, 100.0),
        };
        let raw_score = 0.45 * ssim_pct
            + 0.25 * phash_dhash_avg
            + 0.15 * color_similarity_pct
            + 0.15 * psnr_norm_pct;
        let score = if diff_pixel_count > 0 || !dims_matched {
            raw_score.clamp(0.0, 99.94)
        } else {
            raw_score.clamp(0.0, 100.0)
        };

        let verdict = if score >= 95.0 {
            SimilarityVerdict::NearlyIdentical
        } else if score >= 80.0 {
            SimilarityVerdict::HighSimilarity
        } else if score >= 55.0 {
            SimilarityVerdict::ModerateSimilarity
        } else {
            SimilarityVerdict::Different
        };
        (score, verdict)
    };

    let (summary_zh, summary_en) = build_summaries(
        verdict,
        dims_matched,
        dims_a,
        dims_b,
        mode,
        overall_score,
        ssim_pct,
        diff_pixel_count,
        diff_pixel_pct,
        channel_max_delta,
        phash_similarity_pct,
    );

    SimilarityReport {
        dims_a,
        dims_b,
        aligned_dims,
        dims_matched,
        align_mode: mode,
        verdict,
        overall_score,
        ssim,
        ssim_pct,
        ssim_grid_w,
        ssim_grid_h,
        ssim_tile_scores,
        phash_a,
        phash_b,
        phash_distance,
        phash_similarity_pct,
        dhash_a,
        dhash_b,
        dhash_distance,
        dhash_similarity_pct,
        psnr_db,
        mse,
        mae,
        total_pixels: usable_pixels,
        diff_pixel_count,
        diff_pixel_pct,
        channel_mae,
        channel_max_delta,
        pixel_exact_identical,
        histogram_bhattacharyya_pct,
        histogram_cosine_pct,
        color_similarity_pct,
        summary_zh,
        summary_en,
    }
}

#[inline]
fn lerp_rgb(c0: [u8; 3], c1: [u8; 3], t: f32) -> [u8; 3] {
    let t = t.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    [
        ((c0[0] as f32) * inv + (c1[0] as f32) * t).round().clamp(0.0, 255.0) as u8,
        ((c0[1] as f32) * inv + (c1[1] as f32) * t).round().clamp(0.0, 255.0) as u8,
        ((c0[2] as f32) * inv + (c1[2] as f32) * t).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn dimmed_slate_base(pa: [u8; 4], pb: [u8; 4]) -> [u8; 3] {
    let lum_a = rgba_luminance(pa[0], pa[1], pa[2], pa[3]) as f32;
    let lum_b = rgba_luminance(pb[0], pb[1], pb[2], pb[3]) as f32;
    let lum = 0.5 * (lum_a + lum_b);
    [
        (14.0 + lum * 0.34).round().clamp(0.0, 255.0) as u8,
        (18.0 + lum * 0.36).round().clamp(0.0, 255.0) as u8,
        (26.0 + lum * 0.40).round().clamp(0.0, 255.0) as u8,
    ]
}

#[inline]
fn sample_ssim_grid_bilinear(
    scores: &[f32],
    grid_w: usize,
    grid_h: usize,
    x: usize,
    y: usize,
    img_w: usize,
    img_h: usize,
) -> f32 {
    if grid_w == 0 || grid_h == 0 || scores.len() < grid_w * grid_h || img_w == 0 || img_h == 0 {
        return 1.0;
    }
    let gx = (((x as f32) + 0.5) * (grid_w as f32) / (img_w as f32) - 0.5)
        .clamp(0.0, (grid_w - 1) as f32);
    let gy = (((y as f32) + 0.5) * (grid_h as f32) / (img_h as f32) - 0.5)
        .clamp(0.0, (grid_h - 1) as f32);

    let x0 = gx.floor() as usize;
    let y0 = gy.floor() as usize;
    let x1 = (x0 + 1).min(grid_w - 1);
    let y1 = (y0 + 1).min(grid_h - 1);
    let fx = gx - (x0 as f32);
    let fy = gy - (y0 as f32);

    let s00 = scores[y0 * grid_w + x0];
    let s10 = scores[y0 * grid_w + x1];
    let s01 = scores[y1 * grid_w + x0];
    let s11 = scores[y1 * grid_w + x1];

    let top = s00 * (1.0 - fx) + s10 * fx;
    let bot = s01 * (1.0 - fx) + s11 * fx;
    (top * (1.0 - fy) + bot * fy).clamp(0.0, 1.0)
}

/// Renders a visual difference heatmap comparing `a` and `b` using the alignment mode and
/// structural SSIM grid stored in `report`.
pub fn render_similarity_diff_image(
    a: &RgbaImageBuffer,
    b: &RgbaImageBuffer,
    report: &SimilarityReport,
    mode: SimilarityDiffVisualMode,
) -> RgbaImageBuffer {
    let (aligned_a, aligned_b) = align_image_pair(a, b, report.align_mode);
    let w = aligned_a.width as usize;
    let h = aligned_a.height as usize;
    if w == 0 || h == 0 {
        return RgbaImageBuffer::new_transparent(0, 0);
    }

    let mut out = vec![0u8; w.saturating_mul(h).saturating_mul(4)];
    const ELECTRIC_CYAN: [u8; 3] = [14, 165, 233];
    const WARM_AMBER_LIGHT: [u8; 3] = [251, 191, 36];
    const WARM_AMBER: [u8; 3] = [245, 158, 11];
    const VIVID_CORAL: [u8; 3] = [244, 63, 94];
    const DEEP_CRIMSON: [u8; 3] = [190, 18, 60];

    match mode {
        SimilarityDiffVisualMode::PixelDiffAmplified => {
            for idx in 0..(w * h) {
                let off = idx * 4;
                let pa = [
                    aligned_a.pixels[off],
                    aligned_a.pixels[off + 1],
                    aligned_a.pixels[off + 2],
                    aligned_a.pixels[off + 3],
                ];
                let pb = [
                    aligned_b.pixels[off],
                    aligned_b.pixels[off + 1],
                    aligned_b.pixels[off + 2],
                    aligned_b.pixels[off + 3],
                ];
                let max_d = pa[0]
                    .abs_diff(pb[0])
                    .max(pa[1].abs_diff(pb[1]))
                    .max(pa[2].abs_diff(pb[2]))
                    .max(pa[3].abs_diff(pb[3]));

                let rgb = if max_d == 0 {
                    dimmed_slate_base(pa, pb)
                } else if max_d <= 4 {
                    ELECTRIC_CYAN
                } else if max_d <= 32 {
                    let t = ((max_d - 5) as f32) / 27.0;
                    lerp_rgb(WARM_AMBER_LIGHT, WARM_AMBER, t)
                } else {
                    let t = ((max_d - 33) as f32) / 222.0;
                    lerp_rgb(VIVID_CORAL, DEEP_CRIMSON, t * 0.45)
                };

                out[off] = rgb[0];
                out[off + 1] = rgb[1];
                out[off + 2] = rgb[2];
                out[off + 3] = 255;
            }
        }
        SimilarityDiffVisualMode::SsimStructureMap => {
            let gw = report.ssim_grid_w;
            let gh = report.ssim_grid_h;
            let scores = &report.ssim_tile_scores;

            for y in 0..h {
                for x in 0..w {
                    let off = (y * w + x) * 4;
                    let pa = [
                        aligned_a.pixels[off],
                        aligned_a.pixels[off + 1],
                        aligned_a.pixels[off + 2],
                        aligned_a.pixels[off + 3],
                    ];
                    let pb = [
                        aligned_b.pixels[off],
                        aligned_b.pixels[off + 1],
                        aligned_b.pixels[off + 2],
                        aligned_b.pixels[off + 3],
                    ];
                    let base = dimmed_slate_base(pa, pb);
                    let ssim_val = sample_ssim_grid_bilinear(scores, gw, gh, x, y, w, h);
                    let diff = (1.0 - ssim_val).clamp(0.0, 1.0);

                    let rgb = if diff < 0.05 {
                        base
                    } else if diff <= 0.35 {
                        let t = (diff - 0.05) / 0.30;
                        let overlay = lerp_rgb(ELECTRIC_CYAN, WARM_AMBER, t);
                        let alpha = 0.40 + 0.45 * t;
                        lerp_rgb(base, overlay, alpha)
                    } else {
                        let t = ((diff - 0.35) / 0.65).clamp(0.0, 1.0);
                        let overlay = lerp_rgb(VIVID_CORAL, DEEP_CRIMSON, t);
                        let alpha = 0.85 + 0.13 * t;
                        lerp_rgb(base, overlay, alpha)
                    };

                    out[off] = rgb[0];
                    out[off + 1] = rgb[1];
                    out[off + 2] = rgb[2];
                    out[off + 3] = 255;
                }
            }
        }
    }

    RgbaImageBuffer {
        width: aligned_a.width,
        height: aligned_a.height,
        pixels: out,
    }
}

/// Encodes an RGBA8 image buffer into a standalone, spec-valid PNG byte stream.
pub fn encode_rgba_to_png_bytes(img: &RgbaImageBuffer) -> Result<Vec<u8>, CoreError> {
    if img.width == 0 || img.height == 0 {
        return Err(CoreError::InvalidIhdr(format!(
            "Cannot encode empty image ({}x{}) to PNG",
            img.width, img.height
        )));
    }
    let chunks = encode_rgba_to_png_chunks(img.width, img.height, &img.pixels, 6, None)?;
    let mut doc = PngDocument::new_empty();
    for (ct, data) in chunks {
        let idx = doc.chunks.len();
        doc.insert_chunk(idx, ct, data)?;
    }
    Ok(doc.to_bytes())
}

/// Formats a clean, clipboard-ready similarity analysis report in Chinese or English.
pub fn format_similarity_report_text(
    report: &SimilarityReport,
    name_a: &str,
    name_b: &str,
    is_zh: bool,
) -> String {
    let psnr_str = match report.psnr_db {
        None => {
            if is_zh {
                "∞ dB (无损一致)".to_string()
            } else {
                "∞ dB (Lossless)".to_string()
            }
        }
        Some(db) => format!("{db:.2} dB"),
    };

    if is_zh {
        format!(
            "=== LovelyPNG 图像相似度分析报告 ===\n\
             图片 A：{name_a} ({wa}×{ha})\n\
             图片 B：{name_b} ({wb}×{hb})\n\
             对齐方式：{align} -> {aw}×{ah}（尺寸一致：{matched}）\n\
             综合结论：{verdict}（综合评分 {overall:.2}%）\n\
             \n\
             [结构相似度 SSIM]\n\
             - SSIM：{ssim:.4}（{ssim_pct:.2}%，网格 {gw}×{gh}）\n\
             \n\
             [感知指纹（与分辨率无关）]\n\
             - pHash：A=0x{pa:016X} / B=0x{pb:016X} | 汉明距离 {pd}/64 | 相似度 {ps:.2}%\n\
             - dHash：A=0x{da:016X} / B=0x{db:016X} | 汉明距离 {dd}/64 | 相似度 {ds:.2}%\n\
             \n\
             [像素保真度]\n\
             - PSNR：{psnr_str}\n\
             - MSE：{mse:.4} | MAE：{mae:.4}\n\
             - 差异像素：{diff_cnt} / {total_px}（{diff_pct:.2}%）\n\
             - 分通道 MAE [R, G, B, A]：[{mr:.3}, {mg:.3}, {mb:.3}, {ma:.3}]\n\
             - 分通道最大差值 [R, G, B, A]：[{dr}, {dg}, {db_c}, {da_c}]\n\
             \n\
             [色彩直方图相似度（与分辨率无关）]\n\
             - 巴氏系数：{bh:.2}% | 余弦相似度：{cos:.2}% | 综合色彩：{col:.2}%\n\
             \n\
             [通俗解读]\n\
             {summary}",
            wa = report.dims_a.0,
            ha = report.dims_a.1,
            wb = report.dims_b.0,
            hb = report.dims_b.1,
            align = report.align_mode.label_zh(),
            aw = report.aligned_dims.0,
            ah = report.aligned_dims.1,
            matched = if report.dims_matched { "是" } else { "否" },
            verdict = report.verdict.label_zh(),
            overall = report.overall_score,
            ssim = report.ssim,
            ssim_pct = report.ssim_pct,
            gw = report.ssim_grid_w,
            gh = report.ssim_grid_h,
            pa = report.phash_a,
            pb = report.phash_b,
            pd = report.phash_distance,
            ps = report.phash_similarity_pct,
            da = report.dhash_a,
            db = report.dhash_b,
            dd = report.dhash_distance,
            ds = report.dhash_similarity_pct,
            mse = report.mse,
            mae = report.mae,
            diff_cnt = report.diff_pixel_count,
            total_px = report.total_pixels,
            diff_pct = report.diff_pixel_pct,
            mr = report.channel_mae[0],
            mg = report.channel_mae[1],
            mb = report.channel_mae[2],
            ma = report.channel_mae[3],
            dr = report.channel_max_delta[0],
            dg = report.channel_max_delta[1],
            db_c = report.channel_max_delta[2],
            da_c = report.channel_max_delta[3],
            bh = report.histogram_bhattacharyya_pct,
            cos = report.histogram_cosine_pct,
            col = report.color_similarity_pct,
            summary = report.summary_zh,
        )
    } else {
        format!(
            "=== LovelyPNG Image Similarity Report ===\n\
             Image A: {name_a} ({wa}x{ha})\n\
             Image B: {name_b} ({wb}x{hb})\n\
             Alignment: {align} -> {aw}x{ah} (Matched dims: {matched})\n\
             Verdict: {verdict} (Overall Score: {overall:.2}%)\n\
             \n\
             [Structural Similarity (SSIM)]\n\
             - SSIM: {ssim:.4} ({ssim_pct:.2}%, grid {gw}x{gh})\n\
             \n\
             [Perceptual Hashes (Resolution-Independent)]\n\
             - pHash: A=0x{pa:016X} / B=0x{pb:016X} | Hamming {pd}/64 | Similarity {ps:.2}%\n\
             - dHash: A=0x{da:016X} / B=0x{db:016X} | Hamming {dd}/64 | Similarity {ds:.2}%\n\
             \n\
             [Pixel Fidelity]\n\
             - PSNR: {psnr_str}\n\
             - MSE: {mse:.4} | MAE: {mae:.4}\n\
             - Different Pixels: {diff_cnt} / {total_px} ({diff_pct:.2}%)\n\
             - Channel MAE [R, G, B, A]: [{mr:.3}, {mg:.3}, {mb:.3}, {ma:.3}]\n\
             - Channel Max Delta [R, G, B, A]: [{dr}, {dg}, {db_c}, {da_c}]\n\
             \n\
             [Color Histogram Similarity (Resolution-Independent)]\n\
             - Bhattacharyya: {bh:.2}% | Cosine: {cos:.2}% | Combined Color: {col:.2}%\n\
             \n\
             [Summary]\n\
             {summary}",
            wa = report.dims_a.0,
            ha = report.dims_a.1,
            wb = report.dims_b.0,
            hb = report.dims_b.1,
            align = report.align_mode.label_en(),
            aw = report.aligned_dims.0,
            ah = report.aligned_dims.1,
            matched = if report.dims_matched { "Yes" } else { "No" },
            verdict = report.verdict.label_en(),
            overall = report.overall_score,
            ssim = report.ssim,
            ssim_pct = report.ssim_pct,
            gw = report.ssim_grid_w,
            gh = report.ssim_grid_h,
            pa = report.phash_a,
            pb = report.phash_b,
            pd = report.phash_distance,
            ps = report.phash_similarity_pct,
            da = report.dhash_a,
            db = report.dhash_b,
            dd = report.dhash_distance,
            ds = report.dhash_similarity_pct,
            mse = report.mse,
            mae = report.mae,
            diff_cnt = report.diff_pixel_count,
            total_px = report.total_pixels,
            diff_pct = report.diff_pixel_pct,
            mr = report.channel_mae[0],
            mg = report.channel_mae[1],
            mb = report.channel_mae[2],
            ma = report.channel_mae[3],
            dr = report.channel_max_delta[0],
            dg = report.channel_max_delta[1],
            db_c = report.channel_max_delta[2],
            da_c = report.channel_max_delta[3],
            bh = report.histogram_bhattacharyya_pct,
            cos = report.histogram_cosine_pct,
            col = report.color_similarity_pct,
            summary = report.summary_en,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_document;
    use crate::types::PreviewOptions;

    /// Generates a rich, asymmetric synthetic RGBA scene with gradients, geometric shapes,
    /// and varied color regions so perceptual hashes, SSIM, and histograms are all meaningful.
    fn make_rich_test_image(width: u32, height: u32) -> RgbaImageBuffer {
        let mut pixels = Vec::with_capacity((width as usize) * (height as usize) * 4);
        let wf = width.max(1) as f32;
        let hf = height.max(1) as f32;

        for y in 0..height {
            let ny = y as f32 / hf;
            for x in 0..width {
                let nx = x as f32 / wf;
                // Warm sky-to-ocean gradient with asymmetric sun disc & mountain ridge
                let mut r = 24.0 + nx * 120.0 + (1.0 - ny) * 60.0;
                let mut g = 40.0 + ny * 110.0 + ((nx * 6.0).sin() * 22.0);
                let mut b = 90.0 + (1.0 - nx) * 120.0;

                // Bright sun disc in top-left quadrant
                let dx = nx - 0.25;
                let dy = ny - 0.28;
                if dx * dx + dy * dy < 0.022 {
                    r = 250.0;
                    g = 210.0;
                    b = 85.0;
                }

                // Dark foreground silhouette ridge on lower-right
                let ridge = 0.62 + 0.14 * (nx * 4.5 + 0.4).sin() - 0.18 * nx;
                if ny > ridge {
                    r = 22.0 + nx * 35.0;
                    g = 32.0 + ny * 28.0;
                    b = 48.0 + (1.0 - ny) * 30.0;
                }

                // Checker accent bar in bottom-left
                if nx < 0.35 && ny > 0.78 {
                    let tile = (((nx * 24.0) as u32) + ((ny * 24.0) as u32)) % 2;
                    if tile == 0 {
                        r = 230.0;
                        g = 75.0;
                        b = 60.0;
                    } else {
                        r = 30.0;
                        g = 175.0;
                        b = 190.0;
                    }
                }

                pixels.push(r.round().clamp(0.0, 255.0) as u8);
                pixels.push(g.round().clamp(0.0, 255.0) as u8);
                pixels.push(b.round().clamp(0.0, 255.0) as u8);
                pixels.push(255);
            }
        }

        RgbaImageBuffer {
            width,
            height,
            pixels,
        }
    }

    #[test]
    fn identical_images_report_perfect_scores() {
        let img = make_rich_test_image(128, 128);
        let report = compute_image_similarity(&img, &img, SimilarityAlignMode::ResizeToA);

        assert!(report.dims_matched);
        assert!(report.pixel_exact_identical);
        assert_eq!(report.verdict, SimilarityVerdict::Identical);
        assert_eq!(report.overall_score, 100.0);
        assert_eq!(report.ssim, 1.0);
        assert_eq!(report.ssim_pct, 100.0);
        assert!(report.psnr_db.is_none());
        assert_eq!(report.mse, 0.0);
        assert_eq!(report.mae, 0.0);
        assert_eq!(report.diff_pixel_count, 0);
        assert_eq!(report.diff_pixel_pct, 0.0);
        assert_eq!(report.channel_mae, [0.0; 4]);
        assert_eq!(report.channel_max_delta, [0; 4]);
        assert_eq!(report.phash_distance, 0);
        assert_eq!(report.phash_similarity_pct, 100.0);
        assert_eq!(report.dhash_distance, 0);
        assert_eq!(report.dhash_similarity_pct, 100.0);
        assert!((report.color_similarity_pct - 100.0).abs() < 1e-3);
        assert!(!report.summary_zh.contains('!'));
        assert!(!report.summary_zh.contains('！'));
        assert!(!report.summary_en.contains('!'));

        // JSON serialization must succeed cleanly with no NaN/Infinity issues
        let json = serde_json::to_string(&report).expect("SimilarityReport JSON serialize");
        let parsed: SimilarityReport = serde_json::from_str(&json).expect("JSON deserialize");
        assert_eq!(parsed, report);
    }

    #[test]
    fn tiny_lsb_modification_detected_and_highlighted_exactly() {
        let base = make_rich_test_image(128, 128);
        let mut tweaked = base.clone();

        let coords: [(u32, u32); 10] = [
            (5, 5),
            (12, 18),
            (30, 40),
            (50, 60),
            (64, 64),
            (72, 20),
            (85, 90),
            (100, 15),
            (110, 110),
            (120, 125),
        ];

        for &(x, y) in &coords {
            let mut px = tweaked.get_pixel(x, y).unwrap();
            px[0] = if px[0] < 255 { px[0] + 1 } else { px[0] - 1 };
            tweaked.set_pixel(x, y, px);
        }

        let report = compute_image_similarity(&base, &tweaked, SimilarityAlignMode::ResizeToA);
        assert!(!report.pixel_exact_identical);
        assert_eq!(report.verdict, SimilarityVerdict::NearlyIdentical);
        assert!(report.overall_score > 99.0 && report.overall_score < 100.0);
        assert_eq!(report.diff_pixel_count, 10);
        assert_eq!(report.channel_max_delta, [1, 0, 0, 0]);
        assert!(report.psnr_db.is_some());
        assert!(report.psnr_db.unwrap() > 80.0);

        // Amplified pixel diff must highlight those exact 10 pixels in electric cyan [14, 165, 233]
        let diff_img = render_similarity_diff_image(
            &base,
            &tweaked,
            &report,
            SimilarityDiffVisualMode::PixelDiffAmplified,
        );
        assert_eq!((diff_img.width, diff_img.height), (128, 128));

        let mut cyan_count = 0usize;
        for y in 0..128 {
            for x in 0..128 {
                let px = diff_img.get_pixel(x, y).unwrap();
                let is_tweaked = coords.contains(&(x, y));
                if is_tweaked {
                    assert_eq!(px, [14, 165, 233, 255], "expected cyan at ({x}, {y})");
                    cyan_count += 1;
                } else {
                    assert_ne!(px, [14, 165, 233, 255], "unexpected cyan at ({x}, {y})");
                }
            }
        }
        assert_eq!(cyan_count, 10);
    }

    #[test]
    fn resized_copy_across_all_three_align_modes() {
        let large = make_rich_test_image(256, 256);
        let small = resize_rgba_bilinear(&large, 128, 128);

        let r_to_a = compute_image_similarity(&large, &small, SimilarityAlignMode::ResizeToA);
        assert!(!r_to_a.dims_matched);
        assert!(!r_to_a.pixel_exact_identical);
        assert_eq!(r_to_a.dims_a, (256, 256));
        assert_eq!(r_to_a.dims_b, (128, 128));
        assert_eq!(r_to_a.aligned_dims, (256, 256));
        assert!(
            r_to_a.phash_similarity_pct >= 90.0,
            "expected pHash >= 90%, got {}",
            r_to_a.phash_similarity_pct
        );
        assert!(
            r_to_a.ssim_pct >= 88.0,
            "expected ResizeToA SSIM >= 88%, got {}",
            r_to_a.ssim_pct
        );

        let r_to_b = compute_image_similarity(&large, &small, SimilarityAlignMode::ResizeToB);
        assert_eq!(r_to_b.aligned_dims, (128, 128));
        assert!(
            r_to_b.phash_similarity_pct >= 90.0,
            "expected pHash >= 90%, got {}",
            r_to_b.phash_similarity_pct
        );
        assert!(
            r_to_b.ssim_pct >= 95.0,
            "expected ResizeToB SSIM >= 95%, got {}",
            r_to_b.ssim_pct
        );

        let r_crop = compute_image_similarity(&large, &small, SimilarityAlignMode::CenterCrop);
        assert_eq!(r_crop.aligned_dims, (128, 128));
        assert_eq!(r_crop.phash_a, r_to_a.phash_a);
        assert_eq!(r_crop.phash_b, r_to_a.phash_b);
        assert!(r_crop.phash_similarity_pct >= 90.0);
    }

    #[test]
    fn inverted_image_is_different_and_ssim_map_png_roundtrips() {
        let orig = make_rich_test_image(128, 128);
        let mut inverted = orig.clone();
        for px in inverted.pixels.chunks_exact_mut(4) {
            px[0] = 255 - px[0];
            px[1] = 255 - px[1];
            px[2] = 255 - px[2];
        }

        let report = compute_image_similarity(&orig, &inverted, SimilarityAlignMode::ResizeToA);
        assert!(!report.pixel_exact_identical);
        assert_eq!(report.verdict, SimilarityVerdict::Different);
        assert!(
            report.overall_score < 55.0,
            "expected inverted score < 55, got {}",
            report.overall_score
        );
        assert!(report.ssim_pct < 30.0);
        assert!(report.phash_similarity_pct < 25.0);

        let ssim_map = render_similarity_diff_image(
            &orig,
            &inverted,
            &report,
            SimilarityDiffVisualMode::SsimStructureMap,
        );
        assert_eq!((ssim_map.width, ssim_map.height), (128, 128));

        // Encode to standalone PNG bytes and verify full round-trip through PngDocument & decoder
        let png_bytes = encode_rgba_to_png_bytes(&ssim_map).expect("encode diff heatmap PNG");
        let parsed_doc = PngDocument::from_bytes(&png_bytes).expect("parse encoded PNG");
        assert!(parsed_doc.signature_valid);
        assert!(parsed_doc.chunks.iter().all(|c| c.crc_valid));
        let decoded = decode_document(&parsed_doc, &PreviewOptions::default())
            .expect("decode encoded diff heatmap PNG");
        assert_eq!(decoded.image, ssim_map);

        // Verify clipboard reports contain no exclamation marks in either locale
        let zh = format_similarity_report_text(&report, "a.png", "b.png", true);
        let en = format_similarity_report_text(&report, "a.png", "b.png", false);
        assert!(zh.contains("a.png") && zh.contains("b.png"));
        assert!(en.contains("a.png") && en.contains("b.png"));
        assert!(!zh.contains('!') && !zh.contains('！'));
        assert!(!en.contains('!') && !en.contains('！'));
    }

    #[test]
    fn edge_cases_1x1_and_enum_labels() {
        let one_a = RgbaImageBuffer::from_raw(1, 1, vec![10, 20, 30, 255]).unwrap();
        let one_b = RgbaImageBuffer::from_raw(1, 1, vec![200, 210, 220, 255]).unwrap();
        let resized = resize_rgba_bilinear(&one_a, 8, 8);
        assert_eq!((resized.width, resized.height), (8, 8));
        assert_eq!(resized.get_pixel(4, 4), Some([10, 20, 30, 255]));

        let rep = compute_image_similarity(&one_a, &one_b, SimilarityAlignMode::ResizeToA);
        assert_eq!(rep.total_pixels, 1);
        assert_eq!(rep.diff_pixel_count, 1);
        assert_eq!(rep.channel_max_delta, [190, 190, 190, 0]);

        // Verify all enum label methods return non-empty strings without exclamation marks
        for mode in [
            SimilarityAlignMode::ResizeToA,
            SimilarityAlignMode::ResizeToB,
            SimilarityAlignMode::CenterCrop,
        ] {
            assert!(!mode.label_zh().is_empty() && !mode.label_en().is_empty());
        }
        for vis in [
            SimilarityDiffVisualMode::PixelDiffAmplified,
            SimilarityDiffVisualMode::SsimStructureMap,
        ] {
            assert!(!vis.label_zh().is_empty() && !vis.label_en().is_empty());
        }
        for v in [
            SimilarityVerdict::Identical,
            SimilarityVerdict::NearlyIdentical,
            SimilarityVerdict::HighSimilarity,
            SimilarityVerdict::ModerateSimilarity,
            SimilarityVerdict::Different,
        ] {
            assert!(!v.label_zh().is_empty() && !v.label_en().is_empty());
        }
    }
}
