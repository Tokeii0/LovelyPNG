#![allow(dead_code)]

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use flate2::read::DeflateDecoder;
use image::imageops::{self, FilterType};
use image::{ImageBuffer, Rgb, RgbImage};
use lovely_png_core::RgbaImageBuffer;
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

// ---------------------------------------------------------------------------
// Verified ONNX Runtime & Hugging Face Model Catalog Constants
// ---------------------------------------------------------------------------

pub const ORT_RUNTIME_VERSION: &str = "1.31.1";
pub const ORT_RUNTIME_ZIP_URL: &str =
    "https://github.com/microsoft/onnxruntime/releases/download/v1.31.1/onnxruntime-win-x64-1.31.1.zip";
pub const ORT_RUNTIME_ZIP_ENTRY: &str = "onnxruntime-win-x64-1.31.1/lib/onnxruntime.dll";

pub const HF_OFFICIAL_BASE: &str = "https://huggingface.co";
pub const HF_CN_MIRROR_BASE: &str = "https://hf-mirror.com";

const DEFAULT_INPUT_IMAGE_SIZE: u32 = 224;
const COMMUNITY_FORENSICS_INPUT_SIZE: u32 = 384;
const COMMUNITY_FORENSICS_SHORTEST_EDGE: u32 = 440;
const TTA_MULTI_CROP_MIN_DIM: u32 = 320;
const MIN_VALID_DLL_BYTES: u64 = 100 * 1024;
const MIN_VALID_MODEL_BYTES: u64 = 1024 * 1024;
const MAX_DOWNLOAD_BYTES: u64 = 512 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Public Model Presets, Metadata, Progress & Inference Output Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AiModelPreset {
    SmogyInt8,
    DeepfakeV2Int8,
    CommunityForensicsViT,
    Custom,
    #[default]
    #[serde(other)]
    DistilledInt8,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AiModelMeta {
    pub id: &'static str,
    pub name: &'static str,
    pub approx_mb: f32,
    pub size_bytes: u64,
    pub license: &'static str,
    pub desc_zh: &'static str,
    pub desc_en: &'static str,
    pub repo: Option<&'static str>,
    pub remote_file: Option<&'static str>,
    pub local_filename: Option<&'static str>,
    pub ai_logit_index: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownloadStage {
    RuntimeProbe,
    RuntimeDownload,
    RuntimeExtract,
    ModelDownload,
    Completed,
}

impl DownloadStage {
    pub fn label_zh(self) -> &'static str {
        match self {
            DownloadStage::RuntimeProbe => "正在探测 ONNX Runtime 索引…",
            DownloadStage::RuntimeDownload => "正在下载 ONNX Runtime (6.2 MB)…",
            DownloadStage::RuntimeExtract => "正在解压并校验 onnxruntime.dll…",
            DownloadStage::ModelDownload => "正在下载 AI 识别模型…",
            DownloadStage::Completed => "模型与推理引擎已就绪",
        }
    }

    pub fn label_en(self) -> &'static str {
        match self {
            DownloadStage::RuntimeProbe => "Probing ONNX Runtime archive index…",
            DownloadStage::RuntimeDownload => "Downloading ONNX Runtime (6.2 MB)…",
            DownloadStage::RuntimeExtract => "Extracting & verifying onnxruntime.dll…",
            DownloadStage::ModelDownload => "Downloading AI detector model…",
            DownloadStage::Completed => "Runtime and model ready",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxInferenceOutput {
    pub model_id: String,
    pub model_name: String,
    pub ai_probability: f32,
    pub real_probability: f32,
    pub tta_crops: usize,
    pub inference_ms: u64,
}

impl From<OnnxInferenceOutput> for lovely_png_core::NeuralModelResult {
    fn from(out: OnnxInferenceOutput) -> Self {
        Self {
            model_id: out.model_id,
            model_name: out.model_name,
            ai_probability: out.ai_probability,
            real_probability: out.real_probability,
            tta_crops: out.tta_crops,
            inference_ms: out.inference_ms,
        }
    }
}

pub fn preset_meta(preset: AiModelPreset) -> AiModelMeta {
    match preset {
        AiModelPreset::DistilledInt8 => AiModelMeta {
            id: "distilled_int8",
            name: "AI Image Detect Distilled (INT8)",
            approx_mb: 14.6,
            size_bytes: 15_258_532,
            license: "MIT",
            desc_zh: "轻量级 ViT 蒸馏模型（14.6 MB，MIT 开源），CPU 推理极快，适合日常快速筛查。",
            desc_en: "Lightweight distilled ViT detector (14.6 MB, MIT). Fast CPU inference for quick screening.",
            repo: Some("onnx-community/ai-image-detect-distilled-ONNX"),
            remote_file: Some("onnx/model_int8.onnx"),
            local_filename: Some("ai_distilled_int8.onnx"),
            ai_logit_index: 0,
        },
        AiModelPreset::SmogyInt8 => AiModelMeta {
            id: "smogy_int8",
            name: "SMOGY AI Detector (INT8)",
            approx_mb: 88.9,
            size_bytes: 93_195_226,
            license: "CC-BY-NC-4.0",
            desc_zh: "高精度 Swin 检测模型（88.9 MB，CC-BY-NC-4.0），覆盖 SDXL / Flux / Midjourney / DALL-E 与实拍图。",
            desc_en: "High-accuracy Swin detector (88.9 MB, CC-BY-NC-4.0) covering SDXL, Flux, Midjourney, DALL-E, and real photos.",
            repo: Some("onnx-community/SMOGY-Ai-images-detector-ONNX"),
            remote_file: Some("onnx/model_int8.onnx"),
            local_filename: Some("ai_smogy_int8.onnx"),
            ai_logit_index: 0,
        },
        AiModelPreset::DeepfakeV2Int8 => AiModelMeta {
            id: "deepfake_v2_int8",
            name: "Deepfake Detector v2 (INT8 · 83 MB)",
            approx_mb: 83.3,
            size_bytes: 87_333_629,
            license: "Apache-2.0",
            desc_zh: "专注人脸深度伪造与换脸检测（ViT-Base INT8，Apache-2.0，97.1% 召回率）",
            desc_en: "Face deepfake and face-swap detector (ViT-Base INT8, Apache-2.0, 97.1% recall).",
            repo: Some("onnx-community/Deep-Fake-Detector-v2-Model-ONNX"),
            remote_file: Some("onnx/model_int8.onnx"),
            local_filename: Some("deepfake_v2_int8.onnx"),
            ai_logit_index: 1,
        },
        AiModelPreset::CommunityForensicsViT => AiModelMeta {
            id: "community_forensics_vit",
            name: "CommunityForensics CVPR25 (FP32 · 83 MB)",
            approx_mb: 83.4,
            size_bytes: 87_442_080,
            license: "MIT",
            desc_zh: "CVPR 2025 通用深度伪造与跨模型取证（覆盖 4,803 种生成器，MIT）",
            desc_en: "CVPR 2025 general deepfake and cross-generator forensics (4,803 generators, MIT).",
            repo: Some("buildborderless/CommunityForensics-DeepfakeDet-ViT"),
            remote_file: Some("onnx/model.onnx"),
            local_filename: Some("community_forensics_vit.onnx"),
            ai_logit_index: 0,
        },
        AiModelPreset::Custom => AiModelMeta {
            id: "custom_onnx",
            name: "Custom Local ONNX",
            approx_mb: 0.0,
            size_bytes: 0,
            license: "User-Provided",
            desc_zh: "加载本地自定义 224×224 图像分类 .onnx 模型，可自由指定 AI 类别 logit 索引。",
            desc_en: "Load a local custom 224x224 image-classification .onnx model with configurable AI logit index.",
            repo: None,
            remote_file: None,
            local_filename: None,
            ai_logit_index: 0,
        },
    }
}

pub fn model_download_url(preset: AiModelPreset, use_cn_mirror: bool) -> Option<String> {
    let meta = preset_meta(preset);
    let repo = meta.repo?;
    let file = meta.remote_file?;
    let base = if use_cn_mirror {
        HF_CN_MIRROR_BASE
    } else {
        HF_OFFICIAL_BASE
    };
    Some(format!("{base}/{repo}/resolve/main/{file}"))
}

// ---------------------------------------------------------------------------
// Local Storage Paths & Installation Checks
// ---------------------------------------------------------------------------

pub fn models_dir() -> PathBuf {
    if let Ok(appdata) = std::env::var("APPDATA") {
        let trimmed = appdata.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join("LovelyPNG").join("models");
        }
    }
    if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
        let trimmed = home.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed).join(".lovely-png").join("models");
        }
    }
    std::env::temp_dir().join("LovelyPNG").join("models")
}

pub fn runtime_dll_path() -> PathBuf {
    models_dir().join("onnxruntime.dll")
}

pub fn model_file_path(preset: AiModelPreset, custom_path: Option<&Path>) -> Option<PathBuf> {
    match preset {
        AiModelPreset::Custom => custom_path
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf),
        AiModelPreset::DistilledInt8
        | AiModelPreset::SmogyInt8
        | AiModelPreset::DeepfakeV2Int8
        | AiModelPreset::CommunityForensicsViT => {
            preset_meta(preset).local_filename.map(|f| models_dir().join(f))
        }
    }
}

pub fn is_runtime_installed() -> bool {
    let path = runtime_dll_path();
    let Ok(meta) = fs::metadata(&path) else {
        return false;
    };
    if !meta.is_file() || meta.len() < MIN_VALID_DLL_BYTES {
        return false;
    }
    let Ok(mut file) = File::open(&path) else {
        return false;
    };
    let mut magic = [0u8; 2];
    file.read_exact(&mut magic).is_ok() && &magic == b"MZ"
}

pub fn is_model_installed(preset: AiModelPreset, custom_path: Option<&Path>) -> bool {
    let Some(path) = model_file_path(preset, custom_path) else {
        return false;
    };
    let Ok(meta) = fs::metadata(&path) else {
        return false;
    };
    if !meta.is_file() {
        return false;
    }
    match preset {
        AiModelPreset::Custom => meta.len() > 0,
        AiModelPreset::DistilledInt8
        | AiModelPreset::SmogyInt8
        | AiModelPreset::DeepfakeV2Int8
        | AiModelPreset::CommunityForensicsViT => {
            meta.len() >= MIN_VALID_MODEL_BYTES
        }
    }
}

pub fn delete_cached_model(preset: AiModelPreset) -> Result<(), String> {
    if preset == AiModelPreset::Custom {
        return Err("Custom local models are managed by the user and will not be deleted.".into());
    }
    let Some(path) = model_file_path(preset, None) else {
        return Ok(());
    };
    evict_cached_session_for_path(&path);
    if path.exists() {
        fs::remove_file(&path)
            .map_err(|err| format!("Failed to delete cached model {}: {err}", path.display()))?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Preprocessing, Multi-Crop TTA & Numerically Stable Softmax
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq)]
struct PreprocessConfig {
    input_size: u32,
    /// When `Some(edge)`, the primary view preserves aspect ratio by resizing the shortest edge
    /// to `edge` (at least `input_size`) and then center-cropping to `input_size x input_size`.
    /// When `None`, the primary view directly resizes to `input_size x input_size`.
    resize_shortest_edge: Option<u32>,
    resize_filter: FilterType,
    mean: [f32; 3],
    std: [f32; 3],
}

fn preprocess_config(preset: AiModelPreset) -> PreprocessConfig {
    match preset {
        AiModelPreset::DistilledInt8 | AiModelPreset::DeepfakeV2Int8 => PreprocessConfig {
            input_size: DEFAULT_INPUT_IMAGE_SIZE,
            resize_shortest_edge: None,
            resize_filter: FilterType::Triangle,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        },
        AiModelPreset::SmogyInt8 | AiModelPreset::Custom => PreprocessConfig {
            input_size: DEFAULT_INPUT_IMAGE_SIZE,
            resize_shortest_edge: None,
            resize_filter: FilterType::CatmullRom,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
        },
        AiModelPreset::CommunityForensicsViT => PreprocessConfig {
            input_size: COMMUNITY_FORENSICS_INPUT_SIZE,
            resize_shortest_edge: Some(COMMUNITY_FORENSICS_SHORTEST_EDGE),
            resize_filter: FilterType::CatmullRom,
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.261_302_6, 0.275_777_1],
        },
    }
}

fn rgba_buffer_to_rgb_image(img: &RgbaImageBuffer) -> Result<RgbImage, String> {
    if img.width == 0 || img.height == 0 {
        return Err("Input image has zero width or height.".to_string());
    }
    let pixel_count = (img.width as usize)
        .checked_mul(img.height as usize)
        .ok_or_else(|| "Image dimensions overflow pixel buffer size.".to_string())?;
    let expected_rgba = pixel_count
        .checked_mul(4)
        .ok_or_else(|| "Image dimensions overflow RGBA buffer size.".to_string())?;
    if img.pixels.len() < expected_rgba {
        return Err(format!(
            "RGBA pixel buffer too short: expected at least {expected_rgba} bytes, got {}.",
            img.pixels.len()
        ));
    }

    let mut rgb_bytes = Vec::with_capacity(pixel_count * 3);
    for px in img.pixels[..expected_rgba].chunks_exact(4) {
        rgb_bytes.push(px[0]);
        rgb_bytes.push(px[1]);
        rgb_bytes.push(px[2]);
    }
    ImageBuffer::<Rgb<u8>, Vec<u8>>::from_raw(img.width, img.height, rgb_bytes)
        .ok_or_else(|| "Failed to build RGB image buffer for ONNX preprocessing.".to_string())
}

fn crop_and_resize(
    rgb: &RgbImage,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    target_size: u32,
    filter: FilterType,
) -> RgbImage {
    let sub = imageops::crop_imm(rgb, x, y, w, h).to_image();
    imageops::resize(&sub, target_size, target_size, filter)
}

/// Resizes `rgb` while preserving aspect ratio so its shortest edge equals `shortest_edge`
/// (clamped to at least `crop_size`), then extracts a centered `crop_size x crop_size` crop.
fn resize_shortest_edge_and_center_crop(
    rgb: &RgbImage,
    shortest_edge: u32,
    crop_size: u32,
    filter: FilterType,
) -> RgbImage {
    let (w, h) = rgb.dimensions();
    let target_short = shortest_edge.max(crop_size);

    // Bound extreme aspect ratios before upscaling so pathological banner images do not allocate
    // huge intermediate buffers when only the central square is cropped.
    let (src_w, src_h, cropped_storage);
    let src: &RgbImage = if w > h.saturating_mul(8) {
        let keep_w = h.saturating_mul(8).max(1);
        let x0 = (w - keep_w) / 2;
        cropped_storage = imageops::crop_imm(rgb, x0, 0, keep_w, h).to_image();
        src_w = keep_w;
        src_h = h;
        &cropped_storage
    } else if h > w.saturating_mul(8) {
        let keep_h = w.saturating_mul(8).max(1);
        let y0 = (h - keep_h) / 2;
        cropped_storage = imageops::crop_imm(rgb, 0, y0, w, keep_h).to_image();
        src_w = w;
        src_h = keep_h;
        &cropped_storage
    } else {
        src_w = w;
        src_h = h;
        rgb
    };

    let (new_w, new_h) = if src_w <= src_h {
        let scaled_h =
            ((f64::from(src_h) * f64::from(target_short)) / f64::from(src_w.max(1))).round() as u32;
        (target_short, scaled_h.max(target_short))
    } else {
        let scaled_w =
            ((f64::from(src_w) * f64::from(target_short)) / f64::from(src_h.max(1))).round() as u32;
        (scaled_w.max(target_short), target_short)
    };

    let resized = imageops::resize(src, new_w, new_h, filter);
    let crop_x = (new_w - crop_size) / 2;
    let crop_y = (new_h - crop_size) / 2;
    imageops::crop_imm(&resized, crop_x, crop_y, crop_size, crop_size).to_image()
}

fn build_primary_view(rgb: &RgbImage, cfg: PreprocessConfig) -> RgbImage {
    match cfg.resize_shortest_edge {
        Some(shortest_edge) => {
            resize_shortest_edge_and_center_crop(rgb, shortest_edge, cfg.input_size, cfg.resize_filter)
        }
        None => imageops::resize(rgb, cfg.input_size, cfg.input_size, cfg.resize_filter),
    }
}

/// Generates deterministic `input_size x input_size` RGB views according to the Multi-Crop TTA policy:
/// - `!tta_enabled`: 1 primary view (direct resize or aspect-preserving shortest-edge + center crop)
/// - `tta_enabled && min(w, h) >= multi_crop_min_dim`: 5 views (primary view + center
///   `min_dim×min_dim` + 3 strategic corner/quadrant crops)
/// - `tta_enabled && min(w, h) < multi_crop_min_dim`: 2 views (primary view + horizontal flip)
fn generate_tta_views(rgb: &RgbImage, tta_enabled: bool, cfg: PreprocessConfig) -> Vec<RgbImage> {
    let side = cfg.input_size;
    let filter = cfg.resize_filter;
    let primary = build_primary_view(rgb, cfg);
    if !tta_enabled {
        return vec![primary];
    }

    let (w, h) = rgb.dimensions();
    let min_dim = w.min(h);
    let multi_crop_min_dim = TTA_MULTI_CROP_MIN_DIM.max(side.saturating_add(side / 3));
    if min_dim >= multi_crop_min_dim {
        let center_x = (w - min_dim) / 2;
        let center_y = (h - min_dim) / 2;
        let center_square = crop_and_resize(rgb, center_x, center_y, min_dim, min_dim, side, filter);

        let sub_side = ((min_dim * 2) / 3).max(side).min(min_dim);
        let top_left = crop_and_resize(rgb, 0, 0, sub_side, sub_side, side, filter);
        let top_right = crop_and_resize(rgb, w - sub_side, 0, sub_side, sub_side, side, filter);
        let bottom_center = crop_and_resize(
            rgb,
            (w - sub_side) / 2,
            h - sub_side,
            sub_side,
            sub_side,
            side,
            filter,
        );

        vec![primary, center_square, top_left, top_right, bottom_center]
    } else {
        let flipped = imageops::flip_horizontal(&primary);
        vec![primary, flipped]
    }
}

/// Converts a `cfg.input_size x cfg.input_size` RGB8 image to an NCHW `f32` tensor
/// (`[1, 3, H, W]`) normalized with `(pixel / 255.0 - mean) / std`.
fn rgb_to_nchw_tensor(img: &RgbImage, cfg: PreprocessConfig) -> Vec<f32> {
    let side = cfg.input_size as usize;
    debug_assert_eq!(img.dimensions(), (cfg.input_size, cfg.input_size));
    let plane_len = side * side;
    let mut tensor = vec![0.0f32; 3 * plane_len];

    let (plane_r, rest) = tensor.split_at_mut(plane_len);
    let (plane_g, plane_b) = rest.split_at_mut(plane_len);

    let inv_255 = 1.0f32 / 255.0f32;
    for (idx, px) in img.pixels().enumerate() {
        plane_r[idx] = (px[0] as f32 * inv_255 - cfg.mean[0]) / cfg.std[0];
        plane_g[idx] = (px[1] as f32 * inv_255 - cfg.mean[1]) / cfg.std[1];
        plane_b[idx] = (px[2] as f32 * inv_255 - cfg.mean[2]) / cfg.std[2];
    }
    tensor
}

/// Builds per-view NCHW `f32` tensors and returns their logical `[N, 3, H, W]` shape
/// alongside the per-crop `[1, 3, H, W]` tensor buffers.
fn build_tta_nchw_tensors(
    rgb: &RgbImage,
    tta_enabled: bool,
    cfg: PreprocessConfig,
) -> ([usize; 4], Vec<Vec<f32>>) {
    let views = generate_tta_views(rgb, tta_enabled, cfg);
    let side = cfg.input_size as usize;
    let shape = [views.len(), 3, side, side];
    let tensors = views
        .iter()
        .map(|view| rgb_to_nchw_tensor(view, cfg))
        .collect();
    (shape, tensors)
}

/// Numerically stable softmax over `logits` computed in `f64` and returned as `f32`.
fn softmax(logits: &[f32]) -> Result<Vec<f32>, String> {
    if logits.is_empty() {
        return Err("Model produced empty logits tensor.".to_string());
    }
    if logits.iter().any(|v| !v.is_finite()) {
        return Err("Model produced non-finite (NaN/Inf) logits.".to_string());
    }

    let max_val = logits
        .iter()
        .copied()
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);

    let mut exps = Vec::with_capacity(logits.len());
    let mut sum = 0.0f64;
    for &v in logits {
        let e = (f64::from(v) - max_val).exp();
        sum += e;
        exps.push(e);
    }
    if !sum.is_finite() || sum <= 0.0 {
        return Err("Softmax normalization sum underflowed or became non-finite.".to_string());
    }

    Ok(exps.into_iter().map(|e| (e / sum) as f32).collect())
}

fn extract_ai_real_probs(logits: &[f32], ai_logit_index: usize) -> Result<(f32, f32), String> {
    if logits.is_empty() {
        return Err("Model returned empty output logits.".to_string());
    }
    if logits.len() == 1 {
        if ai_logit_index != 0 {
            return Err(format!(
                "Configured AI logit index {ai_logit_index} is out of bounds for 1-logit output."
            ));
        }
        let x = f64::from(logits[0]);
        if !x.is_finite() {
            return Err("Model produced non-finite single logit.".to_string());
        }
        let ai = if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        } as f32;
        let ai = ai.clamp(0.0, 1.0);
        return Ok((ai, (1.0 - ai).clamp(0.0, 1.0)));
    }

    if ai_logit_index >= logits.len() {
        return Err(format!(
            "Configured AI logit index {ai_logit_index} is out of bounds for {}-class output.",
            logits.len()
        ));
    }

    let probs = softmax(logits)?;
    let ai_prob = probs[ai_logit_index].clamp(0.0, 1.0);
    let real_prob = if probs.len() == 2 {
        probs[1 - ai_logit_index].clamp(0.0, 1.0)
    } else {
        (1.0 - ai_prob).clamp(0.0, 1.0)
    };
    Ok((ai_prob, real_prob))
}

// ---------------------------------------------------------------------------
// Cached ONNX Runtime Environment & Session (ort 2.0.0-rc.15 load-dynamic)
// ---------------------------------------------------------------------------

struct CachedSession {
    model_path: PathBuf,
    input_name: String,
    session: Session,
}

struct CachedOnnxRuntime {
    // Field drop order is top-to-bottom in Rust: drop `session` BEFORE `env`!
    session: Option<CachedSession>,
    env: Environment,
    dll_path: PathBuf,
}

static ONNX_RUNTIME_CACHE: OnceLock<Mutex<Option<CachedOnnxRuntime>>> = OnceLock::new();

fn evict_cached_session_for_path(model_path: &Path) {
    if let Some(lock) = ONNX_RUNTIME_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            if let Some(rt) = guard.as_mut() {
                if rt
                    .session
                    .as_ref()
                    .is_some_and(|s| s.model_path == model_path)
                {
                    rt.session = None;
                }
            }
        }
    }
}

fn load_or_reuse_session<'a>(
    cache_slot: &'a mut Option<CachedOnnxRuntime>,
    dll_path: &Path,
    model_path: &Path,
) -> Result<&'a mut CachedSession, String> {
    let need_new_env = cache_slot
        .as_ref()
        .is_none_or(|rt| rt.dll_path != dll_path);
    if need_new_env {
        // Drop previous session & env cleanly before loading a different DLL path.
        *cache_slot = None;
        let env = ort::init_from(dll_path)
            .map_err(|err| {
                format!(
                    "Failed to load ONNX Runtime library from {}: {err}",
                    dll_path.display()
                )
            })?
            .build()
            .map_err(|err| format!("Failed to initialize ONNX Runtime environment: {err}"))?;
        *cache_slot = Some(CachedOnnxRuntime {
            session: None,
            env,
            dll_path: dll_path.to_path_buf(),
        });
    }

    let rt = cache_slot
        .as_mut()
        .ok_or_else(|| "Internal error: ONNX Runtime cache unexpectedly empty.".to_string())?;

    let need_new_session = rt
        .session
        .as_ref()
        .is_none_or(|s| s.model_path != model_path);
    if need_new_session {
        // Drop existing session before constructing the replacement to minimize peak RAM.
        rt.session = None;
        let session = Session::builder(&rt.env)
            .map_err(|err| format!("Failed to create ONNX SessionBuilder: {err}"))?
            .with_intra_threads(4)
            .map_err(|err| format!("Failed to configure ONNX intra-op threads: {err}"))?
            .commit_from_file(model_path)
            .map_err(|err| {
                format!(
                    "Failed to load ONNX model from {}: {err}",
                    model_path.display()
                )
            })?;

        let input_name = session
            .inputs()
            .first()
            .map(|input| input.name().to_string())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "pixel_values".to_string());

        rt.session = Some(CachedSession {
            model_path: model_path.to_path_buf(),
            input_name,
            session,
        });
    }

    rt.session
        .as_mut()
        .ok_or_else(|| "Internal error: cached ONNX session unavailable.".to_string())
}

pub fn run_onnx_ai_inference(
    img: &RgbaImageBuffer,
    preset: AiModelPreset,
    custom_path: Option<&Path>,
    custom_ai_logit_index: usize,
    tta_enabled: bool,
) -> Result<OnnxInferenceOutput, String> {
    let dll_path = runtime_dll_path();
    if !is_runtime_installed() {
        return Err(format!(
            "ONNX Runtime DLL is not installed at {}. Please download the runtime first.",
            dll_path.display()
        ));
    }

    let model_path = model_file_path(preset, custom_path).ok_or_else(|| {
        "No ONNX model path configured. Select a preset or pick a local .onnx file.".to_string()
    })?;
    if !is_model_installed(preset, custom_path) {
        return Err(format!(
            "ONNX model is not installed at {}. Please download or select a valid .onnx file.",
            model_path.display()
        ));
    }

    let meta = preset_meta(preset);
    let ai_logit_index = match preset {
        AiModelPreset::Custom => custom_ai_logit_index,
        AiModelPreset::DistilledInt8
        | AiModelPreset::SmogyInt8
        | AiModelPreset::DeepfakeV2Int8
        | AiModelPreset::CommunityForensicsViT => meta.ai_logit_index,
    };
    let cfg = preprocess_config(preset);

    let start = Instant::now();
    let rgb = rgba_buffer_to_rgb_image(img)?;
    let ([tta_crops, _channels, side, _width], tensors) =
        build_tta_nchw_tensors(&rgb, tta_enabled, cfg);

    let cache = ONNX_RUNTIME_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache
        .lock()
        .map_err(|_| "ONNX Runtime inference mutex was poisoned.".to_string())?;
    let cached = load_or_reuse_session(&mut guard, &dll_path, &model_path)?;

    let mut ai_prob_sum = 0.0f64;
    let mut real_prob_sum = 0.0f64;

    for chw_vec in tensors {
        let input_tensor = Tensor::from_array(([1usize, 3, side, side], chw_vec))
            .map_err(|err| format!("Failed to construct ONNX input tensor: {err}"))?;
        let input_name = cached.input_name.as_str();
        let outputs = cached
            .session
            .run(ort::inputs![input_name => input_tensor])
            .map_err(|err| format!("ONNX inference execution failed: {err}"))?;

        if outputs.len() == 0 {
            return Err("ONNX model returned zero output tensors.".to_string());
        }
        let (_shape, logits_slice) = outputs[0]
            .try_extract_tensor::<f32>()
            .map_err(|err| format!("Failed to extract f32 logits tensor from ONNX output: {err}"))?;

        let (ai_p, real_p) = extract_ai_real_probs(logits_slice, ai_logit_index)?;
        ai_prob_sum += f64::from(ai_p);
        real_prob_sum += f64::from(real_p);
    }

    let denom = tta_crops.max(1) as f64;
    let ai_probability = (ai_prob_sum / denom).clamp(0.0, 1.0) as f32;
    let real_probability = (real_prob_sum / denom).clamp(0.0, 1.0) as f32;
    let inference_ms = start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;

    let model_name = match preset {
        AiModelPreset::Custom => model_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| format!("Custom ({n})"))
            .unwrap_or_else(|| meta.name.to_string()),
        _ => meta.name.to_string(),
    };

    Ok(OnnxInferenceOutput {
        model_id: meta.id.to_string(),
        model_name,
        ai_probability,
        real_probability,
        tta_crops,
        inference_ms,
    })
}

// ---------------------------------------------------------------------------
// Minimal Pure-Rust ZIP EOCD + Central Directory + Local File Header Parser
// (Supports HTTP 206 Range extraction without any external `zip` crate)
// ---------------------------------------------------------------------------

const ZIP_LOCAL_HEADER_SIG: u32 = 0x0403_4b50;
const ZIP_CENTRAL_DIR_SIG: u32 = 0x0201_4b50;
const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_METHOD_STORED: u16 = 0;
const ZIP_METHOD_DEFLATE: u16 = 8;

#[derive(Debug, Clone, PartialEq, Eq)]
struct ZipEocd {
    cd_size: u64,
    cd_offset: u64,
    total_entries: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ZipEntryInfo {
    name: String,
    compression_method: u16,
    crc32: u32,
    compressed_size: u64,
    uncompressed_size: u64,
    local_header_offset: u64,
    filename_len: u16,
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

#[inline]
fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn parse_zip_eocd(tail: &[u8]) -> Result<ZipEocd, String> {
    if tail.len() < 22 {
        return Err("ZIP tail buffer is too short to contain EOCD.".to_string());
    }
    let max_back = (22 + 65_535).min(tail.len());
    let min_pos = tail.len() - max_back;
    let start_pos = tail.len() - 22;

    for pos in (min_pos..=start_pos).rev() {
        if read_u32_le(tail, pos) == Some(ZIP_EOCD_SIG) {
            let comment_len = read_u16_le(tail, pos + 20).unwrap_or(0) as usize;
            if pos + 22 + comment_len == tail.len() {
                let total_entries = read_u16_le(tail, pos + 10).unwrap_or(0) as u64;
                let cd_size = read_u32_le(tail, pos + 12).unwrap_or(0) as u64;
                let cd_offset = read_u32_le(tail, pos + 16).unwrap_or(0) as u64;
                return Ok(ZipEocd {
                    cd_size,
                    cd_offset,
                    total_entries,
                });
            }
        }
    }

    Err("Could not locate ZIP End-of-Central-Directory (EOCD) record.".to_string())
}

fn parse_central_directory_for_entry(
    cd_bytes: &[u8],
    target_name: &str,
) -> Result<ZipEntryInfo, String> {
    let target_norm = target_name.replace('\\', "/");
    let mut pos = 0usize;

    while pos + 46 <= cd_bytes.len() {
        let sig = read_u32_le(cd_bytes, pos).unwrap_or(0);
        if sig != ZIP_CENTRAL_DIR_SIG {
            break;
        }
        let compression_method = read_u16_le(cd_bytes, pos + 10)
            .ok_or_else(|| "Truncated ZIP central directory compression method.".to_string())?;
        let crc32 = read_u32_le(cd_bytes, pos + 16)
            .ok_or_else(|| "Truncated ZIP central directory CRC32.".to_string())?;
        let mut compressed_size = read_u32_le(cd_bytes, pos + 20)
            .ok_or_else(|| "Truncated ZIP central directory compressed size.".to_string())?
            as u64;
        let mut uncompressed_size = read_u32_le(cd_bytes, pos + 24)
            .ok_or_else(|| "Truncated ZIP central directory uncompressed size.".to_string())?
            as u64;
        let fname_len = read_u16_le(cd_bytes, pos + 28)
            .ok_or_else(|| "Truncated ZIP central directory filename length.".to_string())?;
        let extra_len = read_u16_le(cd_bytes, pos + 30)
            .ok_or_else(|| "Truncated ZIP central directory extra length.".to_string())?
            as usize;
        let comment_len = read_u16_le(cd_bytes, pos + 32)
            .ok_or_else(|| "Truncated ZIP central directory comment length.".to_string())?
            as usize;
        let mut local_header_offset = read_u32_le(cd_bytes, pos + 42)
            .ok_or_else(|| "Truncated ZIP central directory local header offset.".to_string())?
            as u64;

        let name_start = pos + 46;
        let name_end = name_start + fname_len as usize;
        let extra_end = name_end + extra_len;
        let next_pos = extra_end + comment_len;
        if next_pos > cd_bytes.len() {
            return Err("Truncated ZIP central directory entry.".to_string());
        }

        // Apply ZIP64 extended information extra field (0x0001) if any 32-bit field is sentinel.
        if uncompressed_size == 0xFFFF_FFFF
            || compressed_size == 0xFFFF_FFFF
            || local_header_offset == 0xFFFF_FFFF
        {
            let extra = &cd_bytes[name_end..extra_end];
            let mut epos = 0usize;
            while epos + 4 <= extra.len() {
                let tag = read_u16_le(extra, epos).unwrap_or(0);
                let sz = read_u16_le(extra, epos + 2).unwrap_or(0) as usize;
                let data_start = epos + 4;
                let data_end = (data_start + sz).min(extra.len());
                if tag == 0x0001 {
                    let mut zoff = data_start;
                    if uncompressed_size == 0xFFFF_FFFF && zoff + 8 <= data_end {
                        uncompressed_size = read_u64_le(extra, zoff).unwrap_or(uncompressed_size);
                        zoff += 8;
                    }
                    if compressed_size == 0xFFFF_FFFF && zoff + 8 <= data_end {
                        compressed_size = read_u64_le(extra, zoff).unwrap_or(compressed_size);
                        zoff += 8;
                    }
                    if local_header_offset == 0xFFFF_FFFF && zoff + 8 <= data_end {
                        local_header_offset =
                            read_u64_le(extra, zoff).unwrap_or(local_header_offset);
                    }
                    break;
                }
                epos = data_end;
            }
        }

        let name = String::from_utf8_lossy(&cd_bytes[name_start..name_end]).replace('\\', "/");
        if name == target_norm {
            return Ok(ZipEntryInfo {
                name,
                compression_method,
                crc32,
                compressed_size,
                uncompressed_size,
                local_header_offset,
                filename_len: fname_len,
            });
        }

        pos = next_pos;
    }

    Err(format!("ZIP archive does not contain entry `{target_name}`."))
}

fn parse_local_header_data_offset(local_bytes: &[u8]) -> Result<usize, String> {
    if local_bytes.len() < 30 {
        return Err("ZIP local file header is truncated (< 30 bytes).".to_string());
    }
    if read_u32_le(local_bytes, 0) != Some(ZIP_LOCAL_HEADER_SIG) {
        return Err("Invalid ZIP local file header signature.".to_string());
    }
    let fname_len = read_u16_le(local_bytes, 26).unwrap_or(0) as usize;
    let extra_len = read_u16_le(local_bytes, 28).unwrap_or(0) as usize;
    Ok(30 + fname_len + extra_len)
}

fn extract_entry_from_local_slice(
    local_bytes: &[u8],
    entry: &ZipEntryInfo,
) -> Result<Vec<u8>, String> {
    let data_start = parse_local_header_data_offset(local_bytes)?;
    let comp_len = usize::try_from(entry.compressed_size)
        .map_err(|_| "ZIP entry compressed size exceeds addressable memory.".to_string())?;
    let data_end = data_start
        .checked_add(comp_len)
        .ok_or_else(|| "ZIP entry payload range overflow.".to_string())?;
    if data_end > local_bytes.len() {
        return Err(format!(
            "ZIP entry payload truncated: need {data_end} bytes, got {}.",
            local_bytes.len()
        ));
    }

    let expected = usize::try_from(entry.uncompressed_size)
        .ok()
        .filter(|&n| (n as u64) <= MAX_DOWNLOAD_BYTES)
        .ok_or_else(|| "ZIP entry uncompressed size exceeds safety limit.".to_string())?;

    let compressed = &local_bytes[data_start..data_end];
    let out = match entry.compression_method {
        ZIP_METHOD_STORED => compressed.to_vec(),
        ZIP_METHOD_DEFLATE => {
            let mut decoded = Vec::with_capacity(expected);
            let mut decoder = DeflateDecoder::new(compressed);
            decoder
                .read_to_end(&mut decoded)
                .map_err(|err| format!("Failed to inflate `{}` from ZIP: {err}", entry.name))?;
            decoded
        }
        other => {
            return Err(format!(
                "Unsupported ZIP compression method {other} for `{}`.",
                entry.name
            ));
        }
    };

    if out.len() as u64 != entry.uncompressed_size {
        return Err(format!(
            "Extracted `{}` size mismatch: expected {} bytes, got {}.",
            entry.name,
            entry.uncompressed_size,
            out.len()
        ));
    }

    Ok(out)
}

fn extract_entry_from_zip_file(zip_path: &Path, target_name: &str) -> Result<Vec<u8>, String> {
    let mut file = File::open(zip_path)
        .map_err(|err| format!("Failed to open downloaded ZIP {}: {err}", zip_path.display()))?;
    let total_len = file
        .metadata()
        .map_err(|err| format!("Failed to stat downloaded ZIP: {err}"))?
        .len();
    if total_len < 22 {
        return Err("Downloaded ZIP file is too small to be valid.".to_string());
    }

    let tail_len = total_len.min(65_557);
    let tail_start = total_len - tail_len;
    file.seek(SeekFrom::Start(tail_start))
        .map_err(|err| format!("Failed to seek ZIP tail: {err}"))?;
    let mut tail = vec![0u8; tail_len as usize];
    file.read_exact(&mut tail)
        .map_err(|err| format!("Failed to read ZIP tail: {err}"))?;

    let eocd = parse_zip_eocd(&tail)?;
    if eocd.cd_size > 16 * 1024 * 1024 {
        return Err("ZIP central directory exceeds safety limit.".to_string());
    }
    let cd_bytes = if eocd.cd_offset >= tail_start
        && (eocd.cd_offset - tail_start) + eocd.cd_size <= tail.len() as u64
    {
        let rel = (eocd.cd_offset - tail_start) as usize;
        tail[rel..rel + eocd.cd_size as usize].to_vec()
    } else {
        file.seek(SeekFrom::Start(eocd.cd_offset))
            .map_err(|err| format!("Failed to seek ZIP central directory: {err}"))?;
        let mut buf = vec![0u8; eocd.cd_size as usize];
        file.read_exact(&mut buf)
            .map_err(|err| format!("Failed to read ZIP central directory: {err}"))?;
        buf
    };

    let entry = parse_central_directory_for_entry(&cd_bytes, target_name)?;
    if entry.compressed_size > MAX_DOWNLOAD_BYTES || entry.uncompressed_size > MAX_DOWNLOAD_BYTES {
        return Err("ZIP entry size exceeds safety limit.".to_string());
    }
    file.seek(SeekFrom::Start(entry.local_header_offset))
        .map_err(|err| format!("Failed to seek ZIP local header: {err}"))?;
    let mut fixed_hdr = [0u8; 30];
    file.read_exact(&mut fixed_hdr)
        .map_err(|err| format!("Failed to read ZIP local header: {err}"))?;
    let data_offset = parse_local_header_data_offset(&fixed_hdr)?;
    let total_local_len = data_offset
        .checked_add(entry.compressed_size as usize)
        .ok_or_else(|| "ZIP entry size overflow.".to_string())?;

    file.seek(SeekFrom::Start(entry.local_header_offset))
        .map_err(|err| format!("Failed to re-seek ZIP local header: {err}"))?;
    let mut local_buf = vec![0u8; total_local_len];
    file.read_exact(&mut local_buf)
        .map_err(|err| format!("Failed to read ZIP entry payload: {err}"))?;

    extract_entry_from_local_slice(&local_buf, &entry)
}

/// Parses total resource length `N` from an HTTP `Content-Range` header such as
/// `"bytes 0-0/82929944"`.
fn parse_content_range_total(header: &str) -> Option<u64> {
    let (_, total_part) = header.trim().rsplit_once('/')?;
    let total_str = total_part.trim();
    if total_str == "*" {
        return None;
    }
    total_str.parse::<u64>().ok()
}

// ---------------------------------------------------------------------------
// URL & Proxy Helpers (Shared with WinHTTP Downloader)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
struct ParsedUrl {
    is_https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> Result<ParsedUrl, String> {
    let trimmed = url.trim();
    let (is_https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("Unsupported URL scheme: {trimmed}"));
    };

    let (authority, path_and_query) = match rest.find(['/', '?', '#']) {
        Some(idx) => {
            let path_part = &rest[idx..];
            let without_fragment = path_part.split('#').next().unwrap_or("/");
            let normalized = if without_fragment.starts_with('/') {
                without_fragment.to_string()
            } else {
                format!("/{without_fragment}")
            };
            (&rest[..idx], normalized)
        }
        None => (rest, "/".to_string()),
    };

    if authority.is_empty() {
        return Err("URL is missing a host name.".to_string());
    }

    let default_port = if is_https { 443 } else { 80 };
    let (host, port) = if let Some(bracket_rest) = authority.strip_prefix('[') {
        let end = bracket_rest
            .find(']')
            .ok_or_else(|| "Invalid IPv6 host in URL.".to_string())?;
        let host = bracket_rest[..end].to_string();
        let after = &bracket_rest[end + 1..];
        let port = if let Some(port_str) = after.strip_prefix(':') {
            port_str
                .parse::<u16>()
                .map_err(|_| "Invalid port number in URL.".to_string())?
        } else if after.is_empty() {
            default_port
        } else {
            return Err("Invalid host authority in URL.".to_string());
        };
        (host, port)
    } else if let Some((h, port_str)) = authority.rsplit_once(':') {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| "Invalid port number in URL.".to_string())?;
        (h.to_string(), port)
    } else {
        (authority.to_string(), default_port)
    };

    if host.is_empty() {
        return Err("URL is missing a host name.".to_string());
    }

    Ok(ParsedUrl {
        is_https,
        host,
        port,
        path_and_query,
    })
}

fn normalize_winhttp_proxy(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("socks") {
        return None;
    }

    let without_scheme = if lower.starts_with("https://") {
        &trimmed[8..]
    } else if lower.starts_with("http://") {
        &trimmed[7..]
    } else {
        trimmed
    };

    let without_creds = without_scheme
        .rsplit_once('@')
        .map_or(without_scheme, |(_, host)| host);
    let host_port = without_creds.split('/').next().unwrap_or("").trim();
    if host_port.is_empty() {
        None
    } else {
        Some(host_port.to_string())
    }
}

fn resolve_env_proxy() -> Option<(String, Option<String>)> {
    let candidates = ["HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy"];
    let proxy = candidates
        .iter()
        .find_map(|key| std::env::var(key).ok().and_then(|v| normalize_winhttp_proxy(&v)))?;

    let bypass = std::env::var("NO_PROXY")
        .or_else(|_| std::env::var("no_proxy"))
        .ok()
        .map(|raw| {
            raw.split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
                .join(";")
        })
        .filter(|s| !s.is_empty());

    Some((proxy, bypass))
}

fn atomic_replace_file(tmp_path: &Path, dst_path: &Path) -> Result<(), String> {
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Failed to create directory {}: {err}",
                parent.display()
            )
        })?;
    }
    if dst_path.exists() {
        let _ = fs::remove_file(dst_path);
    }
    fs::rename(tmp_path, dst_path).map_err(|err| {
        let _ = fs::remove_file(tmp_path);
        format!(
            "Failed to finalize downloaded file to {}: {err}",
            dst_path.display()
        )
    })
}

fn write_atomic_bytes(dst_path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Failed to create models directory {}: {err}",
                parent.display()
            )
        })?;
    }
    let tmp_name = format!(
        "{}.tmp.{}",
        dst_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("download.bin"),
        std::process::id()
    );
    let tmp_path = dst_path.with_file_name(tmp_name);
    {
        let mut f = File::create(&tmp_path).map_err(|err| {
            format!("Failed to create temporary file {}: {err}", tmp_path.display())
        })?;
        f.write_all(bytes)
            .and_then(|()| f.flush())
            .map_err(|err| {
                let _ = fs::remove_file(&tmp_path);
                format!("Failed to write temporary file {}: {err}", tmp_path.display())
            })?;
    }
    atomic_replace_file(&tmp_path, dst_path)
}

// ---------------------------------------------------------------------------
// Native Windows WinHTTP Downloader (Proxy-Aware + Redirect-Always + Range)
// ---------------------------------------------------------------------------

#[cfg(windows)]
mod winhttp_dl {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::ptr;

    use windows::Win32::Networking::WinHttp::{
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
        WINHTTP_ACCESS_TYPE_NAMED_PROXY, WINHTTP_ADDREQ_FLAG_ADD, WINHTTP_ADDREQ_FLAG_REPLACE,
        WINHTTP_FLAG_SECURE, WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2,
        WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3, WINHTTP_OPEN_REQUEST_FLAGS,
        WINHTTP_OPTION_REDIRECT_POLICY, WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS,
        WINHTTP_OPTION_SECURE_PROTOCOLS, WINHTTP_OPTION_URL, WINHTTP_QUERY_CONTENT_LENGTH,
        WINHTTP_QUERY_CUSTOM, WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
        WinHttpAddRequestHeaders, WinHttpCloseHandle, WinHttpConnect, WinHttpOpen,
        WinHttpOpenRequest, WinHttpQueryHeaders, WinHttpQueryOption, WinHttpReadData,
        WinHttpReceiveResponse, WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts,
    };
    use windows::core::{Error as WinError, PCWSTR};

    use super::{parse_content_range_total, parse_http_url, resolve_env_proxy};

    struct WinHttpHandle(*mut c_void);

    impl WinHttpHandle {
        fn new(raw: *mut c_void, err_context: &str) -> Result<Self, String> {
            if raw.is_null() {
                Err(format_winhttp_error(err_context, &WinError::from_win32()))
            } else {
                Ok(Self(raw))
            }
        }

        fn as_raw(&self) -> *mut c_void {
            self.0
        }
    }

    impl Drop for WinHttpHandle {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    fn to_wide_null(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    fn to_wide_no_null(s: &str) -> Vec<u16> {
        s.encode_utf16().collect()
    }

    fn format_winhttp_error(context: &str, err: &WinError) -> String {
        let code = err.code().0 as u32 & 0xFFFF;
        let reason = match code {
            12002 => "network request timed out",
            12007 => "could not resolve remote host name (check network or DNS)",
            12029 => "could not connect to remote server (check network or proxy)",
            12030 => "connection was reset by the remote server",
            12038 | 12044 | 12045 | 12175 => "secure TLS handshake failed",
            12152 => "received an invalid response from the server",
            12178 => "system proxy auto-configuration failed",
            _ => "",
        };

        if reason.is_empty() {
            format!("{context}: {}", err.message())
        } else {
            format!("{context}: {reason} (code {code}).")
        }
    }

    fn open_session(receive_timeout_ms: i32) -> Result<WinHttpHandle, String> {
        let user_agent = to_wide_null(concat!("LovelyPNG/", env!("CARGO_PKG_VERSION")));

        let handle = unsafe {
            let mut raw = ptr::null_mut();

            if let Some((proxy, bypass)) = resolve_env_proxy() {
                let proxy_w = to_wide_null(&proxy);
                let bypass_w = bypass.as_deref().map(to_wide_null);
                let bypass_ptr = bypass_w
                    .as_ref()
                    .map_or(PCWSTR::null(), |v| PCWSTR(v.as_ptr()));
                raw = WinHttpOpen(
                    PCWSTR(user_agent.as_ptr()),
                    WINHTTP_ACCESS_TYPE_NAMED_PROXY,
                    PCWSTR(proxy_w.as_ptr()),
                    bypass_ptr,
                    0,
                );
            }

            if raw.is_null() {
                raw = WinHttpOpen(
                    PCWSTR(user_agent.as_ptr()),
                    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    0,
                );
            }

            if raw.is_null() {
                raw = WinHttpOpen(
                    PCWSTR(user_agent.as_ptr()),
                    WINHTTP_ACCESS_TYPE_DEFAULT_PROXY,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    0,
                );
            }

            WinHttpHandle::new(raw, "Failed to initialize Windows HTTP session")?
        };

        unsafe {
            let _ = WinHttpSetTimeouts(handle.as_raw(), 15_000, 20_000, 30_000, receive_timeout_ms);

            let tls_12_13: u32 =
                WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2 | WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_3;
            let tls_12_only: u32 = WINHTTP_FLAG_SECURE_PROTOCOL_TLS1_2;
            if WinHttpSetOption(
                Some(handle.as_raw().cast_const()),
                WINHTTP_OPTION_SECURE_PROTOCOLS,
                Some(&tls_12_13.to_ne_bytes()),
            )
            .is_err()
            {
                let _ = WinHttpSetOption(
                    Some(handle.as_raw().cast_const()),
                    WINHTTP_OPTION_SECURE_PROTOCOLS,
                    Some(&tls_12_only.to_ne_bytes()),
                );
            }
        }

        Ok(handle)
    }

    fn query_status_code(request: &WinHttpHandle) -> Result<u32, String> {
        let mut status: u32 = 0;
        let mut len: u32 = size_of::<u32>() as u32;
        let mut index: u32 = 0;
        unsafe {
            WinHttpQueryHeaders(
                request.as_raw(),
                WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                PCWSTR::null(),
                Some((&mut status as *mut u32).cast()),
                &mut len,
                &mut index,
            )
            .map_err(|err| format_winhttp_error("Failed to read HTTP status code", &err))?;
        }
        Ok(status)
    }

    fn query_content_length(request: &WinHttpHandle) -> Option<u64> {
        let mut buf = [0u16; 32];
        let mut byte_len: u32 = (buf.len() * size_of::<u16>()) as u32;
        let mut index: u32 = 0;
        unsafe {
            WinHttpQueryHeaders(
                request.as_raw(),
                WINHTTP_QUERY_CONTENT_LENGTH,
                PCWSTR::null(),
                Some(buf.as_mut_ptr().cast()),
                &mut byte_len,
                &mut index,
            )
            .ok()?;
        }
        let u16_len = (byte_len as usize) / size_of::<u16>();
        let text = String::from_utf16_lossy(&buf[..u16_len.min(buf.len())]);
        text.trim().parse::<u64>().ok()
    }

    fn query_custom_header(request: &WinHttpHandle, header_name: &str) -> Option<String> {
        let name_w = to_wide_null(header_name);
        let mut buf = [0u16; 128];
        let mut byte_len: u32 = (buf.len() * size_of::<u16>()) as u32;
        let mut index: u32 = 0;
        unsafe {
            WinHttpQueryHeaders(
                request.as_raw(),
                WINHTTP_QUERY_CUSTOM,
                PCWSTR(name_w.as_ptr()),
                Some(buf.as_mut_ptr().cast()),
                &mut byte_len,
                &mut index,
            )
            .ok()?;
        }
        let u16_len = (byte_len as usize) / size_of::<u16>();
        let text = String::from_utf16_lossy(&buf[..u16_len.min(buf.len())]);
        let trimmed = text.trim();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed.to_string())
        }
    }

    fn query_final_url(request: &WinHttpHandle) -> Option<String> {
        let mut byte_len: u32 = 0;
        unsafe {
            let _ = WinHttpQueryOption(
                request.as_raw(),
                WINHTTP_OPTION_URL,
                None,
                &mut byte_len,
            );
            if byte_len == 0 || byte_len > 16_384 {
                return None;
            }
            let mut buf = vec![0u16; (byte_len as usize).div_ceil(2) + 1];
            WinHttpQueryOption(
                request.as_raw(),
                WINHTTP_OPTION_URL,
                Some(buf.as_mut_ptr().cast()),
                &mut byte_len,
            )
            .ok()?;
            let u16_len = (byte_len as usize) / 2;
            let slice = &buf[..u16_len.min(buf.len())];
            let trimmed = match slice.iter().position(|&c| c == 0) {
                Some(n) => &slice[..n],
                None => slice,
            };
            let s = String::from_utf16_lossy(trimmed);
            if s.starts_with("http://") || s.starts_with("https://") {
                Some(s)
            } else {
                None
            }
        }
    }

    pub(super) struct HttpResponseMeta {
        pub status: u32,
        pub content_length: Option<u64>,
        pub content_range_total: Option<u64>,
        pub final_url: Option<String>,
    }

    pub(super) enum StreamControl {
        Continue,
        StopEarly,
    }

    pub(super) enum StreamEvent<'a> {
        Headers(&'a HttpResponseMeta),
        Chunk(&'a [u8]),
    }

    /// Executes an HTTP/HTTPS GET request via WinHTTP with `WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS`
    /// (ensuring `301/302/307/308` redirects across GitHub CDN & `hf-mirror.com` work cleanly).
    pub(super) fn get_streaming<F>(
        url: &str,
        extra_headers: &[&str],
        receive_timeout_ms: i32,
        mut on_event: F,
    ) -> Result<HttpResponseMeta, String>
    where
        F: FnMut(StreamEvent<'_>) -> Result<StreamControl, String>,
    {
        let parsed = parse_http_url(url)?;
        let session = open_session(receive_timeout_ms)?;

        let host_w = to_wide_null(&parsed.host);
        let connect = unsafe {
            WinHttpHandle::new(
                WinHttpConnect(session.as_raw(), PCWSTR(host_w.as_ptr()), parsed.port, 0),
                "Failed to connect to remote host",
            )?
        };

        let verb_w = to_wide_null("GET");
        let path_w = to_wide_null(&parsed.path_and_query);
        let flags = if parsed.is_https {
            WINHTTP_FLAG_SECURE
        } else {
            WINHTTP_OPEN_REQUEST_FLAGS(0)
        };

        let request = unsafe {
            WinHttpHandle::new(
                WinHttpOpenRequest(
                    connect.as_raw(),
                    PCWSTR(verb_w.as_ptr()),
                    PCWSTR(path_w.as_ptr()),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    ptr::null(),
                    flags,
                ),
                "Failed to open HTTP request",
            )?
        };

        unsafe {
            let redirect_policy: u32 = WINHTTP_OPTION_REDIRECT_POLICY_ALWAYS;
            let _ = WinHttpSetOption(
                Some(request.as_raw().cast_const()),
                WINHTTP_OPTION_REDIRECT_POLICY,
                Some(&redirect_policy.to_ne_bytes()),
            );

            for header in extra_headers {
                let header_w = to_wide_no_null(header);
                let _ = WinHttpAddRequestHeaders(
                    request.as_raw(),
                    &header_w,
                    WINHTTP_ADDREQ_FLAG_ADD | WINHTTP_ADDREQ_FLAG_REPLACE,
                );
            }

            WinHttpSendRequest(request.as_raw(), None, None, 0, 0, 0)
                .map_err(|err| format_winhttp_error("Failed to send download request", &err))?;

            WinHttpReceiveResponse(request.as_raw(), ptr::null_mut())
                .map_err(|err| format_winhttp_error("Failed to receive download response", &err))?;
        }

        let content_range_total = query_custom_header(&request, "Content-Range")
            .and_then(|h| parse_content_range_total(&h));
        let meta = HttpResponseMeta {
            status: query_status_code(&request)?,
            content_length: query_content_length(&request),
            content_range_total,
            final_url: query_final_url(&request),
        };
        if matches!(on_event(StreamEvent::Headers(&meta))?, StreamControl::StopEarly) {
            return Ok(meta);
        }

        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let mut bytes_read: u32 = 0;
            unsafe {
                WinHttpReadData(
                    request.as_raw(),
                    buf.as_mut_ptr().cast(),
                    buf.len() as u32,
                    &mut bytes_read,
                )
                .map_err(|err| format_winhttp_error("Failed while reading download stream", &err))?;
            }
            if bytes_read == 0 {
                break;
            }
            if matches!(
                on_event(StreamEvent::Chunk(&buf[..bytes_read as usize]))?,
                StreamControl::StopEarly
            ) {
                break;
            }
        }

        Ok(meta)
    }

    pub(super) fn get_range_bytes<F>(
        url: &str,
        start: u64,
        end: u64,
        max_bytes: usize,
        mut on_chunk_progress: F,
    ) -> Result<(HttpResponseMeta, Vec<u8>), String>
    where
        F: FnMut(u64, Option<u64>),
    {
        let range_hdr = format!("Range: bytes={start}-{end}");
        let headers = [range_hdr.as_str(), "Accept-Encoding: identity"];
        let mut out = Vec::with_capacity((end.saturating_sub(start) + 1).min(max_bytes as u64) as usize);
        let mut expected_total = Some(end.saturating_sub(start) + 1);

        let meta = get_streaming(url, &headers, 120_000, |event| match event {
            StreamEvent::Headers(m) => {
                if m.status == 206 {
                    if let Some(cl) = m.content_length {
                        expected_total = Some(cl);
                    }
                    on_chunk_progress(0, expected_total);
                    Ok(StreamControl::Continue)
                } else {
                    Ok(StreamControl::StopEarly)
                }
            }
            StreamEvent::Chunk(chunk) => {
                if out.len().saturating_add(chunk.len()) > max_bytes {
                    return Err("Range response exceeded safety size limit.".to_string());
                }
                out.extend_from_slice(chunk);
                on_chunk_progress(out.len() as u64, expected_total);
                Ok(StreamControl::Continue)
            }
        })?;

        Ok((meta, out))
    }
}

// ---------------------------------------------------------------------------
// Public Runtime (HTTP 206 Range -> 6.18 MB) + Model Downloader
// ---------------------------------------------------------------------------

#[cfg(windows)]
fn download_runtime_dll(on_progress: &impl Fn(DownloadStage, u64, Option<u64>)) -> Result<(), String> {
    use winhttp_dl::{StreamControl, StreamEvent};

    on_progress(DownloadStage::RuntimeProbe, 0, None);

    // Step 1: Probe with `Range: bytes=0-0` to resolve final redirect URL + exact total length N.
    let probe_headers = ["Range: bytes=0-0", "Accept-Encoding: identity"];
    let probe_meta = winhttp_dl::get_streaming(
        ORT_RUNTIME_ZIP_URL,
        &probe_headers,
        30_000,
        |event| match event {
            StreamEvent::Headers(_) => Ok(StreamControl::StopEarly),
            StreamEvent::Chunk(_) => Ok(StreamControl::StopEarly),
        },
    )?;

    let effective_url = probe_meta
        .final_url
        .as_deref()
        .unwrap_or(ORT_RUNTIME_ZIP_URL);

    let dll_bytes = if probe_meta.status == 206 {
        if let Some(total_len) = probe_meta.content_range_total {
            match download_runtime_via_range(effective_url, total_len, on_progress) {
                Ok(bytes) => bytes,
                Err(_) => download_runtime_via_full_zip(ORT_RUNTIME_ZIP_URL, on_progress)?,
            }
        } else {
            download_runtime_via_full_zip(ORT_RUNTIME_ZIP_URL, on_progress)?
        }
    } else if probe_meta.status == 200 {
        download_runtime_via_full_zip(ORT_RUNTIME_ZIP_URL, on_progress)?
    } else {
        return Err(format!(
            "Failed to download ONNX Runtime archive (HTTP {}).",
            probe_meta.status
        ));
    };

    if dll_bytes.len() < MIN_VALID_DLL_BYTES as usize || !dll_bytes.starts_with(b"MZ") {
        return Err(
            "Extracted onnxruntime.dll failed integrity check (invalid Windows PE header)."
                .to_string(),
        );
    }

    let dll_path = runtime_dll_path();
    write_atomic_bytes(&dll_path, &dll_bytes)?;
    Ok(())
}

#[cfg(windows)]
fn download_runtime_via_range(
    url: &str,
    total_len: u64,
    on_progress: &impl Fn(DownloadStage, u64, Option<u64>),
) -> Result<Vec<u8>, String> {
    if !(22..=MAX_DOWNLOAD_BYTES).contains(&total_len) {
        return Err("Unexpected ONNX Runtime ZIP archive length.".to_string());
    }

    // Step 2: Fetch last 64 KiB for ZIP EOCD + Central Directory.
    let tail_start = total_len.saturating_sub(65_536);
    let (tail_meta, tail_bytes) =
        winhttp_dl::get_range_bytes(url, tail_start, total_len - 1, 256 * 1024, |_, _| {})?;
    if tail_meta.status != 206 {
        return Err(format!(
            "Range request for ZIP tail returned HTTP {}.",
            tail_meta.status
        ));
    }

    let eocd = parse_zip_eocd(&tail_bytes)?;
    let cd_bytes = if eocd.cd_offset >= tail_start
        && (eocd.cd_offset - tail_start) + eocd.cd_size <= tail_bytes.len() as u64
    {
        let rel = (eocd.cd_offset - tail_start) as usize;
        tail_bytes[rel..rel + eocd.cd_size as usize].to_vec()
    } else {
        if eocd.cd_size > 16 * 1024 * 1024 {
            return Err("ZIP central directory exceeds safety limit.".to_string());
        }
        let cd_end = eocd.cd_offset + eocd.cd_size - 1;
        let (cd_meta, cd_buf) =
            winhttp_dl::get_range_bytes(url, eocd.cd_offset, cd_end, 16 * 1024 * 1024, |_, _| {})?;
        if cd_meta.status != 206 {
            return Err(format!(
                "Range request for ZIP central directory returned HTTP {}.",
                cd_meta.status
            ));
        }
        cd_buf
    };

    // Step 3: Locate `onnxruntime-win-x64-1.31.1/lib/onnxruntime.dll`.
    let entry = parse_central_directory_for_entry(&cd_bytes, ORT_RUNTIME_ZIP_ENTRY)?;
    if entry.compressed_size > MAX_DOWNLOAD_BYTES || entry.uncompressed_size > MAX_DOWNLOAD_BYTES {
        return Err("ONNX Runtime DLL entry size exceeds safety limit.".to_string());
    }

    // Step 4: Range-fetch local header + compressed payload (~6.18 MB instead of 79 MB!).
    let margin = 30u64 + u64::from(entry.filename_len) + 1024;
    let range_end = entry
        .local_header_offset
        .saturating_add(margin)
        .saturating_add(entry.compressed_size)
        .saturating_sub(1)
        .min(total_len - 1);

    let max_fetch = (entry.compressed_size as usize).saturating_add(256 * 1024);
    let (entry_meta, mut local_buf) = winhttp_dl::get_range_bytes(
        url,
        entry.local_header_offset,
        range_end,
        max_fetch,
        |downloaded, total| {
            on_progress(DownloadStage::RuntimeDownload, downloaded, total);
        },
    )?;
    if entry_meta.status != 206 {
        return Err(format!(
            "Range request for onnxruntime.dll entry returned HTTP {}.",
            entry_meta.status
        ));
    }

    // If local extra field exceeded our 1 KiB speculative margin, fetch the exact missing tail.
    let exact_data_start = parse_local_header_data_offset(&local_buf)?;
    let exact_needed = exact_data_start + entry.compressed_size as usize;
    if exact_needed > local_buf.len() {
        let extra_start = entry.local_header_offset + local_buf.len() as u64;
        let extra_end = (entry.local_header_offset + exact_needed as u64 - 1).min(total_len - 1);
        let (rem_meta, rem_buf) =
            winhttp_dl::get_range_bytes(url, extra_start, extra_end, 1024 * 1024, |_, _| {})?;
        if rem_meta.status != 206 {
            return Err("Failed to fetch remaining local header bytes.".to_string());
        }
        local_buf.extend_from_slice(&rem_buf);
    }

    on_progress(
        DownloadStage::RuntimeExtract,
        entry.uncompressed_size,
        Some(entry.uncompressed_size),
    );
    extract_entry_from_local_slice(&local_buf, &entry)
}

#[cfg(windows)]
fn download_runtime_via_full_zip(
    url: &str,
    on_progress: &impl Fn(DownloadStage, u64, Option<u64>),
) -> Result<Vec<u8>, String> {
    let dir = models_dir();
    fs::create_dir_all(&dir)
        .map_err(|err| format!("Failed to create models directory {}: {err}", dir.display()))?;
    let tmp_zip = dir.join(format!("onnxruntime-win-x64.tmp.{}.zip", std::process::id()));

    let stream_res = stream_url_to_file(url, &tmp_zip, |downloaded, total| {
        on_progress(DownloadStage::RuntimeDownload, downloaded, total);
    });
    if let Err(err) = stream_res {
        let _ = fs::remove_file(&tmp_zip);
        return Err(err);
    }

    on_progress(DownloadStage::RuntimeExtract, 0, None);
    let extracted = extract_entry_from_zip_file(&tmp_zip, ORT_RUNTIME_ZIP_ENTRY);
    let _ = fs::remove_file(&tmp_zip);
    extracted
}

#[cfg(windows)]
fn stream_url_to_file(
    url: &str,
    dst_tmp_path: &Path,
    on_bytes: impl Fn(u64, Option<u64>),
) -> Result<u64, String> {
    use winhttp_dl::{StreamControl, StreamEvent};

    let mut file = File::create(dst_tmp_path).map_err(|err| {
        format!(
            "Failed to create temporary download file {}: {err}",
            dst_tmp_path.display()
        )
    })?;

    let mut downloaded = 0u64;
    let mut total_expected: Option<u64> = None;

    let headers = ["Accept-Encoding: identity"];
    let meta = winhttp_dl::get_streaming(url, &headers, 180_000, |event| match event {
        StreamEvent::Headers(m) => {
            if m.status != 200 && m.status != 206 {
                return Err(format!("Download failed with HTTP status {}.", m.status));
            }
            total_expected = m.content_length;
            on_bytes(0, total_expected);
            Ok(StreamControl::Continue)
        }
        StreamEvent::Chunk(chunk) => {
            downloaded = downloaded.saturating_add(chunk.len() as u64);
            if downloaded > MAX_DOWNLOAD_BYTES {
                return Err("Downloaded file exceeded maximum allowed safety size.".to_string());
            }
            file.write_all(chunk)
                .map_err(|err| format!("Failed writing downloaded bytes to disk: {err}"))?;
            on_bytes(downloaded, total_expected);
            Ok(StreamControl::Continue)
        }
    })?;

    if meta.status != 200 && meta.status != 206 {
        return Err(format!("Download failed with HTTP status {}.", meta.status));
    }
    file.flush()
        .map_err(|err| format!("Failed to flush downloaded file: {err}"))?;
    Ok(downloaded)
}

#[cfg(windows)]
pub fn download_runtime_and_model(
    preset: AiModelPreset,
    use_cn_mirror: bool,
    custom_path: Option<&Path>,
    on_progress: impl Fn(DownloadStage, u64, Option<u64>),
) -> Result<(), String> {
    let dir = models_dir();
    fs::create_dir_all(&dir)
        .map_err(|err| format!("Failed to create models directory {}: {err}", dir.display()))?;

    if !is_runtime_installed() {
        download_runtime_dll(&on_progress)?;
    }

    if preset == AiModelPreset::Custom {
        if let Some(path) = custom_path {
            if !is_model_installed(AiModelPreset::Custom, Some(path)) {
                return Err(format!(
                    "Custom ONNX model file does not exist or is empty: {}",
                    path.display()
                ));
            }
        }
        on_progress(DownloadStage::Completed, 1, Some(1));
        return Ok(());
    }

    if !is_model_installed(preset, None) {
        let url = model_download_url(preset, use_cn_mirror)
            .ok_or_else(|| "Selected model preset does not have a download URL.".to_string())?;
        let dst_path = model_file_path(preset, None)
            .ok_or_else(|| "Selected model preset does not have a local filename.".to_string())?;
        let tmp_path = dst_path.with_file_name(format!(
            "{}.tmp.{}",
            dst_path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("model.onnx"),
            std::process::id()
        ));

        let size_res = stream_url_to_file(&url, &tmp_path, |downloaded, total| {
            on_progress(DownloadStage::ModelDownload, downloaded, total);
        });
        let downloaded_len = match size_res {
            Ok(len) => len,
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(err);
            }
        };

        if downloaded_len < MIN_VALID_MODEL_BYTES {
            let _ = fs::remove_file(&tmp_path);
            return Err(format!(
                "Downloaded model file is unexpectedly small ({downloaded_len} bytes); please retry."
            ));
        }

        evict_cached_session_for_path(&dst_path);
        atomic_replace_file(&tmp_path, &dst_path)?;
    }

    on_progress(DownloadStage::Completed, 1, Some(1));
    Ok(())
}

#[cfg(not(windows))]
pub fn download_runtime_and_model(
    _preset: AiModelPreset,
    _use_cn_mirror: bool,
    _custom_path: Option<&Path>,
    _on_progress: impl Fn(DownloadStage, u64, Option<u64>),
) -> Result<(), String> {
    Err("Built-in ONNX Runtime & model downloads are currently supported on Windows only.".into())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::Compression;
    use flate2::write::DeflateEncoder;

    fn build_synthetic_deflate_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut archive = Vec::new();
        let mut central_dir = Vec::new();

        for (name, payload) in entries {
            let local_offset = archive.len() as u32;

            let mut encoder = DeflateEncoder::new(Vec::new(), Compression::default());
            encoder.write_all(payload).unwrap();
            let compressed = encoder.finish().unwrap();

            let name_bytes = name.as_bytes();
            let crc = 0x1234_5678u32;

            // Local file header (30 bytes + name)
            archive.extend_from_slice(&ZIP_LOCAL_HEADER_SIG.to_le_bytes());
            archive.extend_from_slice(&20u16.to_le_bytes()); // version needed
            archive.extend_from_slice(&0u16.to_le_bytes()); // flags
            archive.extend_from_slice(&ZIP_METHOD_DEFLATE.to_le_bytes());
            archive.extend_from_slice(&0u16.to_le_bytes()); // mod time
            archive.extend_from_slice(&0u16.to_le_bytes()); // mod date
            archive.extend_from_slice(&crc.to_le_bytes());
            archive.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            archive.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            archive.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            archive.extend_from_slice(&0u16.to_le_bytes()); // extra len
            archive.extend_from_slice(name_bytes);
            archive.extend_from_slice(&compressed);

            // Central directory header (46 bytes + name)
            central_dir.extend_from_slice(&ZIP_CENTRAL_DIR_SIG.to_le_bytes());
            central_dir.extend_from_slice(&20u16.to_le_bytes()); // version made by
            central_dir.extend_from_slice(&20u16.to_le_bytes()); // version needed
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // flags
            central_dir.extend_from_slice(&ZIP_METHOD_DEFLATE.to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod time
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // mod date
            central_dir.extend_from_slice(&crc.to_le_bytes());
            central_dir.extend_from_slice(&(compressed.len() as u32).to_le_bytes());
            central_dir.extend_from_slice(&(payload.len() as u32).to_le_bytes());
            central_dir.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // extra len
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // comment len
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // disk number
            central_dir.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            central_dir.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            central_dir.extend_from_slice(&local_offset.to_le_bytes());
            central_dir.extend_from_slice(name_bytes);
        }

        let cd_offset = archive.len() as u32;
        let cd_size = central_dir.len() as u32;
        archive.extend_from_slice(&central_dir);

        // End of Central Directory (22 bytes)
        let count = entries.len() as u16;
        archive.extend_from_slice(&ZIP_EOCD_SIG.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes()); // disk number
        archive.extend_from_slice(&0u16.to_le_bytes()); // cd start disk
        archive.extend_from_slice(&count.to_le_bytes());
        archive.extend_from_slice(&count.to_le_bytes());
        archive.extend_from_slice(&cd_size.to_le_bytes());
        archive.extend_from_slice(&cd_offset.to_le_bytes());
        archive.extend_from_slice(&0u16.to_le_bytes()); // comment len

        archive
    }

    #[test]
    fn model_catalog_urls_logit_indices_and_preprocessing_tensors() {
        let distilled = preset_meta(AiModelPreset::DistilledInt8);
        assert_eq!(distilled.id, "distilled_int8");
        assert_eq!(distilled.ai_logit_index, 0);
        assert_eq!(distilled.license, "MIT");
        assert_eq!(distilled.size_bytes, 15_258_532);
        assert_eq!(
            model_download_url(AiModelPreset::DistilledInt8, false).as_deref(),
            Some(
                "https://huggingface.co/onnx-community/ai-image-detect-distilled-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );
        assert_eq!(
            model_download_url(AiModelPreset::DistilledInt8, true).as_deref(),
            Some(
                "https://hf-mirror.com/onnx-community/ai-image-detect-distilled-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );

        let smogy = preset_meta(AiModelPreset::SmogyInt8);
        assert_eq!(smogy.id, "smogy_int8");
        assert_eq!(smogy.ai_logit_index, 0);
        assert_eq!(smogy.license, "CC-BY-NC-4.0");
        assert_eq!(smogy.size_bytes, 93_195_226);
        assert_eq!(
            model_download_url(AiModelPreset::SmogyInt8, false).as_deref(),
            Some(
                "https://huggingface.co/onnx-community/SMOGY-Ai-images-detector-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );
        assert_eq!(
            model_download_url(AiModelPreset::SmogyInt8, true).as_deref(),
            Some(
                "https://hf-mirror.com/onnx-community/SMOGY-Ai-images-detector-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );

        let deepfake_v2 = preset_meta(AiModelPreset::DeepfakeV2Int8);
        assert_eq!(deepfake_v2.id, "deepfake_v2_int8");
        assert_eq!(deepfake_v2.name, "Deepfake Detector v2 (INT8 · 83 MB)");
        assert_eq!(deepfake_v2.ai_logit_index, 1);
        assert_eq!(deepfake_v2.license, "Apache-2.0");
        assert_eq!(deepfake_v2.size_bytes, 87_333_629);
        assert!((deepfake_v2.approx_mb - 83.3).abs() < 1e-4);
        assert_eq!(deepfake_v2.local_filename, Some("deepfake_v2_int8.onnx"));
        assert_eq!(
            model_download_url(AiModelPreset::DeepfakeV2Int8, false).as_deref(),
            Some(
                "https://huggingface.co/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );
        assert_eq!(
            model_download_url(AiModelPreset::DeepfakeV2Int8, true).as_deref(),
            Some(
                "https://hf-mirror.com/onnx-community/Deep-Fake-Detector-v2-Model-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );

        let cf_vit = preset_meta(AiModelPreset::CommunityForensicsViT);
        assert_eq!(cf_vit.id, "community_forensics_vit");
        assert_eq!(cf_vit.name, "CommunityForensics CVPR25 (FP32 · 83 MB)");
        assert_eq!(cf_vit.ai_logit_index, 0);
        assert_eq!(cf_vit.license, "MIT");
        assert_eq!(cf_vit.size_bytes, 87_442_080);
        assert!((cf_vit.approx_mb - 83.4).abs() < 1e-4);
        assert_eq!(cf_vit.local_filename, Some("community_forensics_vit.onnx"));
        assert_eq!(
            model_download_url(AiModelPreset::CommunityForensicsViT, false).as_deref(),
            Some(
                "https://huggingface.co/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model.onnx"
            )
        );
        assert_eq!(
            model_download_url(AiModelPreset::CommunityForensicsViT, true).as_deref(),
            Some(
                "https://hf-mirror.com/buildborderless/CommunityForensics-DeepfakeDet-ViT/resolve/main/onnx/model.onnx"
            )
        );

        let custom = preset_meta(AiModelPreset::Custom);
        assert_eq!(custom.id, "custom_onnx");
        assert_eq!(custom.ai_logit_index, 0);
        assert_eq!(model_download_url(AiModelPreset::Custom, false), None);

        // Verify PreprocessConfig for all 5 presets
        let cfg_distilled = preprocess_config(AiModelPreset::DistilledInt8);
        assert_eq!(cfg_distilled.input_size, 224);
        assert_eq!(cfg_distilled.resize_shortest_edge, None);
        assert_eq!(cfg_distilled.resize_filter, FilterType::Triangle);
        assert_eq!(cfg_distilled.mean, [0.5, 0.5, 0.5]);
        assert_eq!(cfg_distilled.std, [0.5, 0.5, 0.5]);

        let cfg_deepfake = preprocess_config(AiModelPreset::DeepfakeV2Int8);
        assert_eq!(cfg_deepfake, cfg_distilled);

        let cfg_smogy = preprocess_config(AiModelPreset::SmogyInt8);
        assert_eq!(cfg_smogy.input_size, 224);
        assert_eq!(cfg_smogy.resize_shortest_edge, None);
        assert_eq!(cfg_smogy.resize_filter, FilterType::CatmullRom);
        assert_eq!(cfg_smogy.mean, [0.485, 0.456, 0.406]);
        assert_eq!(cfg_smogy.std, [0.229, 0.224, 0.225]);
        assert_eq!(preprocess_config(AiModelPreset::Custom), cfg_smogy);

        let cfg_cf = preprocess_config(AiModelPreset::CommunityForensicsViT);
        assert_eq!(cfg_cf.input_size, 384);
        assert_eq!(cfg_cf.resize_shortest_edge, Some(440));
        assert_eq!(cfg_cf.resize_filter, FilterType::CatmullRom);
        assert_eq!(cfg_cf.mean, [0.48145466, 0.4578275, 0.40821073]);
        assert_eq!(cfg_cf.std, [0.26862954, 0.261_302_6, 0.275_777_1]);

        // Verify exact tensor normalization: [0.5, 0.5, 0.5], ImageNet, and CLIP 384x384
        let mut img224 = RgbImage::new(224, 224);
        for px in img224.pixels_mut() {
            *px = Rgb([255, 128, 0]);
        }
        let plane224 = 224 * 224;

        let t_distilled = rgb_to_nchw_tensor(&img224, cfg_distilled);
        assert_eq!(t_distilled.len(), 3 * plane224);
        assert!((t_distilled[0] - 1.0).abs() < 1e-5); // (1.0 - 0.5) / 0.5
        assert!((t_distilled[plane224] - ((128.0 / 255.0 - 0.5) / 0.5)).abs() < 1e-5);
        assert!((t_distilled[2 * plane224] - (-1.0)).abs() < 1e-5); // (0.0 - 0.5) / 0.5

        let t_deepfake = rgb_to_nchw_tensor(&img224, cfg_deepfake);
        assert_eq!(t_deepfake, t_distilled);

        let t_smogy = rgb_to_nchw_tensor(&img224, cfg_smogy);
        assert_eq!(t_smogy.len(), 3 * plane224);
        assert!((t_smogy[0] - ((1.0 - 0.485) / 0.229)).abs() < 1e-5);
        assert!((t_smogy[plane224] - ((128.0 / 255.0 - 0.456) / 0.224)).abs() < 1e-5);
        assert!((t_smogy[2 * plane224] - ((0.0 - 0.406) / 0.225)).abs() < 1e-5);

        let mut img384 = RgbImage::new(384, 384);
        for px in img384.pixels_mut() {
            *px = Rgb([255, 128, 0]);
        }
        let plane384 = 384 * 384;
        let t_cf = rgb_to_nchw_tensor(&img384, cfg_cf);
        assert_eq!(t_cf.len(), 3 * plane384);
        assert!((t_cf[0] - ((1.0 - 0.48145466) / 0.26862954)).abs() < 1e-5);
        assert!((t_cf[plane384] - ((128.0 / 255.0 - 0.4578275) / 0.261_302_6)).abs() < 1e-5);
        assert!((t_cf[2 * plane384] - ((0.0 - 0.40821073) / 0.275_777_1)).abs() < 1e-5);

        // Verify serde backwards-compatibility & roundtrip for all 5 presets
        for preset in [
            AiModelPreset::DistilledInt8,
            AiModelPreset::SmogyInt8,
            AiModelPreset::DeepfakeV2Int8,
            AiModelPreset::CommunityForensicsViT,
            AiModelPreset::Custom,
        ] {
            let encoded = serde_json::to_string(&preset).unwrap();
            let decoded: AiModelPreset = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, preset);
        }
        let fallback: AiModelPreset = serde_json::from_str("\"FutureUnknownPreset\"").unwrap();
        assert_eq!(fallback, AiModelPreset::DistilledInt8);
    }

    #[test]
    fn softmax_is_numerically_stable_for_extreme_and_multiclass_logits() {
        // Extreme positive logits would overflow naive exp()
        let extreme = softmax(&[1000.0, 1000.0]).unwrap();
        assert!((extreme[0] - 0.5).abs() < 1e-6);
        assert!((extreme[1] - 0.5).abs() < 1e-6);

        // Extreme negative logits
        let neg = softmax(&[-1000.0, -999.0]).unwrap();
        assert!((neg[0] + neg[1] - 1.0).abs() < 1e-6);
        assert!(neg[1] > neg[0]);

        // Multi-class softmax
        let mc = softmax(&[2.0, 1.0, 0.1]).unwrap();
        assert_eq!(mc.len(), 3);
        let sum: f32 = mc.iter().sum();
        assert!((sum - 1.0).abs() < 1e-6);
        assert!(mc[0] > mc[1] && mc[1] > mc[2]);

        // 2-logit extraction with ai_logit_index=0 (DistilledInt8 / SmogyInt8: [ai, real])
        let (ai0, real0) = extract_ai_real_probs(&[3.0, -1.0], 0).unwrap();
        assert!(ai0 > 0.95 && real0 < 0.05);
        assert!((ai0 + real0 - 1.0).abs() < 1e-6);

        // 2-logit extraction with ai_logit_index=1 (DeepfakeV2Int8: [real, fake])
        let (ai1_real_high, real1_real_high) = extract_ai_real_probs(&[3.0, -1.0], 1).unwrap();
        assert!(ai1_real_high < 0.05 && real1_real_high > 0.95);
        assert!((ai1_real_high + real1_real_high - 1.0).abs() < 1e-6);

        let (ai1_fake_high, real1_fake_high) = extract_ai_real_probs(&[-1.5, 2.5], 1).unwrap();
        assert!(ai1_fake_high > 0.98 && real1_fake_high < 0.02);
        assert!((ai1_fake_high + real1_fake_high - 1.0).abs() < 1e-6);

        // 1-logit sigmoid extraction (CommunityForensicsViT: [logit] with ai_logit_index=0)
        let (ai_sig0, real_sig0) = extract_ai_real_probs(&[0.0], 0).unwrap();
        assert!((ai_sig0 - 0.5).abs() < 1e-6);
        assert!((real_sig0 - 0.5).abs() < 1e-6);

        let (ai_sig_pos, real_sig_pos) = extract_ai_real_probs(&[4.0], 0).unwrap();
        assert!(ai_sig_pos > 0.98 && real_sig_pos < 0.02);
        assert!((ai_sig_pos + real_sig_pos - 1.0).abs() < 1e-6);

        let (ai_sig_neg, real_sig_neg) = extract_ai_real_probs(&[-4.0], 0).unwrap();
        assert!(ai_sig_neg < 0.02 && real_sig_neg > 0.98);
        assert!((ai_sig_neg + real_sig_neg - 1.0).abs() < 1e-6);

        let (ai_sig_hi, real_sig_hi) = extract_ai_real_probs(&[100.0], 0).unwrap();
        assert!((ai_sig_hi - 1.0).abs() < 1e-6 && real_sig_hi.abs() < 1e-6);

        let (ai_sig_lo, real_sig_lo) = extract_ai_real_probs(&[-100.0], 0).unwrap();
        assert!(ai_sig_lo.abs() < 1e-6 && (real_sig_lo - 1.0).abs() < 1e-6);

        // Invalid inputs
        assert!(softmax(&[]).is_err());
        assert!(softmax(&[f32::NAN, 1.0]).is_err());
        assert!(extract_ai_real_probs(&[1.0, 2.0], 2).is_err());
        assert!(extract_ai_real_probs(&[1.0], 1).is_err());
    }

    #[test]
    fn tta_view_generator_and_tensor_builder_produce_expected_shapes() {
        let large = RgbImage::from_fn(512, 512, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        });
        let small = RgbImage::from_fn(200, 200, |x, y| Rgb([x as u8, y as u8, 128]));

        // DeepfakeV2Int8 (224x224)
        let cfg_df = preprocess_config(AiModelPreset::DeepfakeV2Int8);
        let (shape_df_single, tensors_df_single) = build_tta_nchw_tensors(&large, false, cfg_df);
        assert_eq!(shape_df_single, [1, 3, 224, 224]);
        assert_eq!(tensors_df_single.len(), 1);
        assert_eq!(tensors_df_single[0].len(), 3 * 224 * 224);

        let (shape_df_tta, tensors_df_tta) = build_tta_nchw_tensors(&large, true, cfg_df);
        assert_eq!(shape_df_tta, [5, 3, 224, 224]);
        assert_eq!(tensors_df_tta.len(), 5);
        for t in &tensors_df_tta {
            assert_eq!(t.len(), 3 * 224 * 224);
        }
        // Top-left and top-right crops should differ on non-uniform gradient image
        assert_ne!(tensors_df_tta[2], tensors_df_tta[3]);

        let (shape_df_small, tensors_df_small) = build_tta_nchw_tensors(&small, true, cfg_df);
        assert_eq!(shape_df_small, [2, 3, 224, 224]);
        assert_eq!(tensors_df_small.len(), 2);
        assert_ne!(tensors_df_small[0], tensors_df_small[1]);

        // CommunityForensicsViT (384x384, shortest_edge=440 + center crop)
        let cfg_cf = preprocess_config(AiModelPreset::CommunityForensicsViT);
        let (shape_cf_single, tensors_cf_single) = build_tta_nchw_tensors(&large, false, cfg_cf);
        assert_eq!(shape_cf_single, [1, 3, 384, 384]);
        assert_eq!(tensors_cf_single.len(), 1);
        assert_eq!(tensors_cf_single[0].len(), 3 * 384 * 384);

        let (shape_cf_tta, tensors_cf_tta) = build_tta_nchw_tensors(&large, true, cfg_cf);
        assert_eq!(shape_cf_tta, [5, 3, 384, 384]);
        assert_eq!(tensors_cf_tta.len(), 5);
        for t in &tensors_cf_tta {
            assert_eq!(t.len(), 3 * 384 * 384);
        }
        assert_ne!(tensors_cf_tta[2], tensors_cf_tta[3]);

        // Image smaller than 384 multi-crop threshold (512) -> 2 views (primary + horizontal flip)
        let medium = RgbImage::from_fn(400, 400, |x, y| {
            Rgb([(x % 256) as u8, (y % 256) as u8, 64])
        });
        let (shape_cf_med, tensors_cf_med) = build_tta_nchw_tensors(&medium, true, cfg_cf);
        assert_eq!(shape_cf_med, [2, 3, 384, 384]);
        assert_eq!(tensors_cf_med.len(), 2);
        assert_ne!(tensors_cf_med[0], tensors_cf_med[1]);

        // Aspect-preserving shortest-edge resize (440) + center crop (384x384):
        // On an 880x440 image where the middle 440x440 region is pure green and the left/right
        // 220px bands are pure red, resizing shortest edge -> 440 yields 880x440 and center-cropping
        // 384x384 yields pure green (no red bands squashed in).
        let wide = RgbImage::from_fn(880, 440, |x, _y| {
            if (220..660).contains(&x) {
                Rgb([0, 255, 0])
            } else {
                Rgb([255, 0, 0])
            }
        });
        let cf_views = generate_tta_views(&wide, false, cfg_cf);
        assert_eq!(cf_views.len(), 1);
        assert_eq!(cf_views[0].dimensions(), (384, 384));
        assert_eq!(*cf_views[0].get_pixel(0, 0), Rgb([0, 255, 0]));
        assert_eq!(*cf_views[0].get_pixel(383, 383), Rgb([0, 255, 0]));
    }

    #[test]
    fn zip_eocd_central_dir_range_parser_extracts_onnxruntime_dll() {
        let mut fake_dll = b"MZ\x90\x00FAKE_ONNXRUNTIME_PE_BINARY_PAYLOAD_".to_vec();
        for i in 0..4096u32 {
            fake_dll.push((i % 251) as u8);
        }
        let dummy_pdb = vec![0xABu8; 8192];

        let zip_bytes = build_synthetic_deflate_zip(&[
            ("onnxruntime-win-x64-1.31.1/lib/onnxruntime.pdb", &dummy_pdb),
            (ORT_RUNTIME_ZIP_ENTRY, &fake_dll),
            ("onnxruntime-win-x64-1.31.1/README.md", b"hello"),
        ]);

        // Simulate Step 2: reading only the tail window
        let tail_start = zip_bytes.len().saturating_sub(65_536);
        let tail_slice = &zip_bytes[tail_start..];
        let eocd = parse_zip_eocd(tail_slice).expect("should parse EOCD");
        assert_eq!(eocd.total_entries, 3);

        let cd_rel = (eocd.cd_offset as usize) - tail_start;
        let cd_slice = &tail_slice[cd_rel..cd_rel + eocd.cd_size as usize];

        // Simulate Step 3: locate `onnxruntime.dll` entry
        let entry = parse_central_directory_for_entry(cd_slice, ORT_RUNTIME_ZIP_ENTRY)
            .expect("should locate onnxruntime.dll");
        assert_eq!(entry.compression_method, ZIP_METHOD_DEFLATE);
        assert_eq!(entry.uncompressed_size, fake_dll.len() as u64);

        // Simulate Step 4: Range-fetch local header + compressed bytes only
        let start = entry.local_header_offset as usize;
        let end = (start + 30 + entry.filename_len as usize + 64 + entry.compressed_size as usize)
            .min(zip_bytes.len());
        let extracted = extract_entry_from_local_slice(&zip_bytes[start..end], &entry)
            .expect("should inflate entry");
        assert_eq!(extracted, fake_dll);
        assert!(extracted.starts_with(b"MZ"));

        // Verify Content-Range parser helper
        assert_eq!(
            parse_content_range_total("bytes 0-0/82929944"),
            Some(82_929_944)
        );
        assert_eq!(parse_content_range_total("bytes 0-10/*"), None);

        // Also verify full-ZIP file fallback extractor
        let tmp_zip = std::env::temp_dir().join(format!(
            "lovely_png_test_ort_{}.zip",
            std::process::id()
        ));
        fs::write(&tmp_zip, &zip_bytes).unwrap();
        let extracted_fallback =
            extract_entry_from_zip_file(&tmp_zip, ORT_RUNTIME_ZIP_ENTRY).unwrap();
        let _ = fs::remove_file(&tmp_zip);
        assert_eq!(extracted_fallback, fake_dll);
    }

    #[test]
    fn rgba_buffer_conversion_and_proxy_url_helpers_work() {
        let mut rgba = RgbaImageBuffer::new_transparent(4, 3);
        rgba.set_pixel(2, 1, [10, 20, 30, 255]);
        let rgb = rgba_buffer_to_rgb_image(&rgba).unwrap();
        assert_eq!(rgb.dimensions(), (4, 3));
        assert_eq!(*rgb.get_pixel(2, 1), Rgb([10, 20, 30]));

        assert_eq!(
            normalize_winhttp_proxy("http://127.0.0.1:7890/").as_deref(),
            Some("127.0.0.1:7890")
        );
        assert_eq!(normalize_winhttp_proxy("socks5://127.0.0.1:1080"), None);

        let parsed = parse_http_url(
            "https://hf-mirror.com/onnx-community/SMOGY-Ai-images-detector-ONNX/resolve/main/onnx/model_int8.onnx",
        )
        .unwrap();
        assert!(parsed.is_https);
        assert_eq!(parsed.host, "hf-mirror.com");
        assert_eq!(parsed.port, 443);
        assert_eq!(
            parsed.path_and_query,
            "/onnx-community/SMOGY-Ai-images-detector-ONNX/resolve/main/onnx/model_int8.onnx"
        );
    }
}
