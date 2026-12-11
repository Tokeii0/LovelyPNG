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
const FRONTIER_2026_LOGIT_BIAS: f32 = -0.740_335_8_f32;
const TTA_MULTI_CROP_MIN_DIM: u32 = 320;
const MIN_VALID_DLL_BYTES: u64 = 100 * 1024;
const MIN_VALID_MODEL_BYTES: u64 = 1024 * 1024;
const MAX_DOWNLOAD_BYTES: u64 = 512 * 1024 * 1024;

// Ultra-Lightweight OpenCV YuNet Face Detector (227.1 KB, MIT)
pub const YUNET_REPO: &str = "opencv/face_detection_yunet";
pub const YUNET_REMOTE_FILE: &str = "face_detection_yunet_2023mar.onnx";
pub const YUNET_LOCAL_FILENAME: &str = "yunet_face_2023mar.onnx";
pub const YUNET_SIZE_BYTES: u64 = 232_589;
pub const YUNET_GITHUB_FALLBACK_URL: &str =
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx";
const MIN_VALID_YUNET_BYTES: u64 = 100 * 1024;
const YUNET_INPUT_SIZE: u32 = 640;
const YUNET_SCORE_THRESHOLD: f32 = 0.60;
const YUNET_NMS_IOU_THRESHOLD: f32 = 0.30;
const YUNET_TOP_K_BEFORE_NMS: usize = 5000;
const YUNET_MAX_FACES: usize = 5;
const YUNET_MIN_FACE_DIM_PX: u32 = 24;
const MAX_ENSEMBLE_FACES: usize = 3;
const FACE_CONTEXT_EXPANSION_RATIO: f32 = 1.55;
const LOCAL_GRID_LARGE_DIM_THRESHOLD: u32 = 900;
const FACE_TILE_OVERLAP_IOU_THRESHOLD: f32 = 0.15;

// ---------------------------------------------------------------------------
// Public Model Presets, Metadata, Progress & Inference Output Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum AiModelPreset {
    Frontier2026Fp16,
    AiDeepfakeReal3Class,
    SmogyInt8,
    DeepfakeV2Int8,
    CommunityForensicsViT,
    Custom,
    #[default]
    #[serde(other)]
    DistilledInt8,
}

pub const BUILTIN_PRESETS: [AiModelPreset; 6] = [
    AiModelPreset::Frontier2026Fp16,
    AiModelPreset::DeepfakeV2Int8,
    AiModelPreset::AiDeepfakeReal3Class,
    AiModelPreset::CommunityForensicsViT,
    AiModelPreset::DistilledInt8,
    AiModelPreset::SmogyInt8,
];

pub const RECOMMENDED_ENSEMBLE_PRESETS: [AiModelPreset; 2] = [
    AiModelPreset::Frontier2026Fp16,
    AiModelPreset::DeepfakeV2Int8,
];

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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct YunetFaceBox {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub score: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawThreeClassProbs {
    pub artificial: f32,
    pub deepfake: f32,
    pub real: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawTilePrediction {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub is_face: bool,
    pub fake_prob: f32,
    pub three_class: Option<RawThreeClassProbs>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RawFacePrediction {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub detect_score: f32,
    pub fake_prob: f32,
    pub three_class: Option<RawThreeClassProbs>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawBalancedModelRun {
    pub preset: AiModelPreset,
    pub model_id: String,
    pub model_name: String,
    pub global_ai_prob: f32,
    pub face_predictions: Vec<RawFacePrediction>,
    pub local_tiles: Vec<RawTilePrediction>,
    pub face_max_prob: Option<f32>,
    pub local_max_prob: f32,
    pub background_median_prob: f32,
    pub three_class_global: Option<RawThreeClassProbs>,
    pub three_class_face: Option<RawThreeClassProbs>,
    pub tta_views: usize,
    pub inference_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawEnsembleRunOutput {
    pub face_detector_used: bool,
    pub detected_faces: Vec<YunetFaceBox>,
    pub model_runs: Vec<RawBalancedModelRun>,
    pub total_inference_ms: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnsembleBundleProgress {
    pub step_index: usize,
    pub total_steps: usize,
    pub item_label_zh: &'static str,
    pub item_label_en: &'static str,
    pub stage: DownloadStage,
    pub item_downloaded_bytes: u64,
    pub item_total_bytes: Option<u64>,
}

pub fn preset_meta(preset: AiModelPreset) -> AiModelMeta {
    match preset {
        AiModelPreset::Frontier2026Fp16 => AiModelMeta {
            id: "frontier_2026_fp16",
            name: "Frontier 2026 FLUX.2 (FP16 · 42 MB)",
            approx_mb: 41.8,
            size_bytes: 43_778_110,
            license: "MIT",
            desc_zh: "2026 前沿模型取证（专克 FLUX.2 / Seedream / MJ7 / 抗压缩，MIT）",
            desc_en: "2026 frontier AI forensics (FLUX.2 / Seedream / MJ7, compression-robust, MIT).",
            repo: Some("Thermostatic/community-forensics-frontier-detector-2026-08"),
            remote_file: Some("community_forensics_frontier_fp16.onnx"),
            local_filename: Some("community_forensics_frontier_fp16.onnx"),
            ai_logit_index: 0,
        },
        AiModelPreset::AiDeepfakeReal3Class => AiModelMeta {
            id: "ai_deepfake_real_3class",
            name: "AI / 换脸 / 实拍 三分类 (INT8 · 83 MB)",
            approx_mb: 83.3,
            size_bytes: 87_346_871,
            license: "Apache-2.0",
            desc_zh: "三分类区分纯 AI 生成、局部换脸 Deepfake 与真实实拍（Apache-2.0）",
            desc_en: "3-class classifier separating AI-generated, Deepfake face-swap, and real photos (Apache-2.0).",
            repo: Some("prithivMLmods/AI-vs-Deepfake-vs-Real-ONNX"),
            remote_file: Some("onnx/model_int8.onnx"),
            local_filename: Some("ai_deepfake_real_3class_int8.onnx"),
            ai_logit_index: 0,
        },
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

pub fn yunet_download_url(use_cn_mirror: bool) -> String {
    let base = if use_cn_mirror {
        HF_CN_MIRROR_BASE
    } else {
        HF_OFFICIAL_BASE
    };
    format!("{base}/{YUNET_REPO}/resolve/main/{YUNET_REMOTE_FILE}")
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

pub fn yunet_model_path() -> PathBuf {
    models_dir().join(YUNET_LOCAL_FILENAME)
}

pub fn is_yunet_cached() -> bool {
    let path = yunet_model_path();
    let Ok(meta) = fs::metadata(&path) else {
        return false;
    };
    meta.is_file() && meta.len() >= MIN_VALID_YUNET_BYTES
}

pub fn model_file_path(preset: AiModelPreset, custom_path: Option<&Path>) -> Option<PathBuf> {
    match preset {
        AiModelPreset::Custom => custom_path
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf),
        AiModelPreset::Frontier2026Fp16
        | AiModelPreset::AiDeepfakeReal3Class
        | AiModelPreset::DistilledInt8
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
        AiModelPreset::Frontier2026Fp16
        | AiModelPreset::AiDeepfakeReal3Class
        | AiModelPreset::DistilledInt8
        | AiModelPreset::SmogyInt8
        | AiModelPreset::DeepfakeV2Int8
        | AiModelPreset::CommunityForensicsViT => meta.len() >= MIN_VALID_MODEL_BYTES,
    }
}

pub fn cached_runnable_presets(custom_path: Option<&Path>) -> Vec<AiModelPreset> {
    let mut runnable: Vec<AiModelPreset> = BUILTIN_PRESETS
        .iter()
        .copied()
        .filter(|&preset| is_model_installed(preset, None))
        .collect();
    if custom_path.is_some() && is_model_installed(AiModelPreset::Custom, custom_path) {
        runnable.push(AiModelPreset::Custom);
    }
    runnable
}

pub fn is_recommended_ensemble_ready() -> bool {
    is_runtime_installed()
        && is_yunet_cached()
        && RECOMMENDED_ENSEMBLE_PRESETS
            .iter()
            .all(|&preset| is_model_installed(preset, None))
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
    /// Optional additive logit calibration bias applied to single-logit sigmoid heads
    /// (`p_ai = sigmoid(raw_logit + logit_bias)`). Zero for uncalibrated/softmax models.
    logit_bias: f32,
}

fn preprocess_config(preset: AiModelPreset) -> PreprocessConfig {
    match preset {
        AiModelPreset::Frontier2026Fp16 => PreprocessConfig {
            input_size: COMMUNITY_FORENSICS_INPUT_SIZE,
            resize_shortest_edge: Some(COMMUNITY_FORENSICS_SHORTEST_EDGE),
            resize_filter: FilterType::CatmullRom,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            logit_bias: FRONTIER_2026_LOGIT_BIAS,
        },
        AiModelPreset::DistilledInt8
        | AiModelPreset::DeepfakeV2Int8
        | AiModelPreset::AiDeepfakeReal3Class => PreprocessConfig {
            input_size: DEFAULT_INPUT_IMAGE_SIZE,
            resize_shortest_edge: None,
            resize_filter: FilterType::Triangle,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            logit_bias: 0.0,
        },
        AiModelPreset::SmogyInt8 | AiModelPreset::Custom => PreprocessConfig {
            input_size: DEFAULT_INPUT_IMAGE_SIZE,
            resize_shortest_edge: None,
            resize_filter: FilterType::CatmullRom,
            mean: [0.485, 0.456, 0.406],
            std: [0.229, 0.224, 0.225],
            logit_bias: 0.0,
        },
        AiModelPreset::CommunityForensicsViT => PreprocessConfig {
            input_size: COMMUNITY_FORENSICS_INPUT_SIZE,
            resize_shortest_edge: Some(COMMUNITY_FORENSICS_SHORTEST_EDGE),
            resize_filter: FilterType::CatmullRom,
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.261_302_6, 0.275_777_1],
            logit_bias: 0.0,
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
    extract_ai_real_probs_with_bias(logits, ai_logit_index, 0.0)
}

fn extract_ai_real_probs_with_bias(
    logits: &[f32],
    ai_logit_index: usize,
    logit_bias: f32,
) -> Result<(f32, f32), String> {
    if logits.is_empty() {
        return Err("Model returned empty output logits.".to_string());
    }
    if logits.len() == 1 {
        if ai_logit_index != 0 {
            return Err(format!(
                "Configured AI logit index {ai_logit_index} is out of bounds for 1-logit output."
            ));
        }
        let x = f64::from(logits[0]) + f64::from(logit_bias);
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

fn decode_model_logits(
    logits: &[f32],
    preset: AiModelPreset,
    custom_ai_logit_index: usize,
) -> Result<(f32, f32, Option<RawThreeClassProbs>), String> {
    if preset == AiModelPreset::AiDeepfakeReal3Class {
        if logits.len() != 3 {
            return Err(format!(
                "AI/Deepfake/Real 3-class model expected 3 logits, got {}.",
                logits.len()
            ));
        }
        let probs = softmax(logits)?;
        let artificial = probs[0].clamp(0.0, 1.0);
        let deepfake = probs[1].clamp(0.0, 1.0);
        let real = probs[2].clamp(0.0, 1.0);
        let ai_prob = (artificial + deepfake).clamp(0.0, 1.0);
        return Ok((
            ai_prob,
            real,
            Some(RawThreeClassProbs {
                artificial,
                deepfake,
                real,
            }),
        ));
    }

    let cfg = preprocess_config(preset);
    let ai_logit_index = match preset {
        AiModelPreset::Custom => custom_ai_logit_index,
        _ => preset_meta(preset).ai_logit_index,
    };
    let (ai_prob, real_prob) =
        extract_ai_real_probs_with_bias(logits, ai_logit_index, cfg.logit_bias)?;
    Ok((ai_prob, real_prob, None))
}

// ---------------------------------------------------------------------------
// OpenCV YuNet Face Detector Preprocessing, 12-Output Decoding & Ensemble Geometry
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CropRect {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

#[derive(Debug, Clone, Copy)]
struct RawYunetCandidate {
    x1: f32,
    y1: f32,
    bw: f32,
    bh: f32,
    score: f32,
}

struct YunetStrideOutputs<'a> {
    stride: usize,
    cls: &'a [f32],
    obj: &'a [f32],
    bbox: &'a [f32],
}

/// Builds YuNet's exact static `[1, 3, 640, 640]` input tensor:
/// aspect-ratio-preserving resize (`scale = min(640/w, 640/h)`), bottom/right zero-padding,
/// NCHW **BGR** channel order (`ch0=B, ch1=G, ch2=R`), raw `0.0..=255.0` `f32`.
fn build_yunet_bgr_tensor(rgb: &RgbImage) -> (Vec<f32>, f32, u32, u32) {
    let (orig_w, orig_h) = rgb.dimensions();
    let side = YUNET_INPUT_SIZE;
    let scale = (side as f32 / orig_w.max(1) as f32).min(side as f32 / orig_h.max(1) as f32);
    let rw = ((orig_w as f32 * scale).round() as u32).clamp(1, side);
    let rh = ((orig_h as f32 * scale).round() as u32).clamp(1, side);

    let resized = imageops::resize(rgb, rw, rh, FilterType::Triangle);

    let side_usize = side as usize;
    let plane_len = side_usize * side_usize;
    let mut tensor = vec![0.0f32; 3 * plane_len];
    let (plane_b, rest) = tensor.split_at_mut(plane_len);
    let (plane_g, plane_r) = rest.split_at_mut(plane_len);

    for y in 0..rh {
        let row_off = (y as usize) * side_usize;
        for x in 0..rw {
            let px = resized.get_pixel(x, y);
            let idx = row_off + (x as usize);
            plane_b[idx] = f32::from(px[2]);
            plane_g[idx] = f32::from(px[1]);
            plane_r[idx] = f32::from(px[0]);
        }
    }

    (tensor, scale, rw, rh)
}

fn candidate_iou_f32(a: &RawYunetCandidate, b: &RawYunetCandidate) -> f32 {
    let ax2 = a.x1 + a.bw;
    let ay2 = a.y1 + a.bh;
    let bx2 = b.x1 + b.bw;
    let by2 = b.y1 + b.bh;
    let ix1 = a.x1.max(b.x1);
    let iy1 = a.y1.max(b.y1);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = (ix2 - ix1).max(0.0);
    let ih = (iy2 - iy1).max(0.0);
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = a.bw.max(0.0) * a.bh.max(0.0);
    let area_b = b.bw.max(0.0) * b.bh.max(0.0);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Decodes OpenCV YuNet multi-stride outputs (`strides = [8, 16, 32]`), runs greedy NMS,
/// maps surviving detections back to original pixel coordinates via `/ scale`, filters
/// out tiny boxes (`< 24px`), and keeps the top 5 largest/highest-confidence faces.
fn decode_yunet_outputs(
    stride_outputs: &[YunetStrideOutputs<'_>],
    orig_w: u32,
    orig_h: u32,
    scale: f32,
    score_threshold: f32,
    nms_iou_threshold: f32,
) -> Result<Vec<YunetFaceBox>, String> {
    if orig_w == 0 || orig_h == 0 || !scale.is_finite() || scale <= 0.0 {
        return Err("Invalid image dimensions or scale for YuNet decoding.".to_string());
    }

    let side = YUNET_INPUT_SIZE as usize;
    let mut candidates = Vec::new();

    for layer in stride_outputs {
        if layer.stride == 0 || !side.is_multiple_of(layer.stride) {
            return Err(format!("Unsupported YuNet feature-map stride {}.", layer.stride));
        }
        let cols = side / layer.stride;
        let rows = cols;
        let cells = rows * cols;
        if layer.cls.len() < cells || layer.obj.len() < cells || layer.bbox.len() < cells * 4 {
            return Err(format!(
                "YuNet stride-{} outputs truncated: expected at least {} cells.",
                layer.stride, cells
            ));
        }

        let s = layer.stride as f32;
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                let cls_raw = layer.cls[idx];
                let obj_raw = layer.obj[idx];
                if !cls_raw.is_finite() || !obj_raw.is_finite() {
                    continue;
                }
                let score = (cls_raw.clamp(0.0, 1.0) * obj_raw.clamp(0.0, 1.0)).sqrt();
                if !score.is_finite() || score < score_threshold {
                    continue;
                }

                let b_off = idx * 4;
                let dx = layer.bbox[b_off];
                let dy = layer.bbox[b_off + 1];
                let dw = layer.bbox[b_off + 2];
                let dh = layer.bbox[b_off + 3];
                if !dx.is_finite() || !dy.is_finite() || !dw.is_finite() || !dh.is_finite() {
                    continue;
                }

                let cx = (c as f32 + dx) * s;
                let cy = (r as f32 + dy) * s;
                let bw = dw.clamp(-10.0, 10.0).exp() * s;
                let bh = dh.clamp(-10.0, 10.0).exp() * s;
                let x1 = cx - bw * 0.5;
                let y1 = cy - bh * 0.5;
                if bw <= 0.0 || bh <= 0.0 {
                    continue;
                }

                candidates.push(RawYunetCandidate {
                    x1,
                    y1,
                    bw,
                    bh,
                    score,
                });
            }
        }
    }

    candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
    if candidates.len() > YUNET_TOP_K_BEFORE_NMS {
        candidates.truncate(YUNET_TOP_K_BEFORE_NMS);
    }

    let mut kept: Vec<RawYunetCandidate> = Vec::new();
    'outer: for cand in candidates {
        for prev in &kept {
            if candidate_iou_f32(prev, &cand) > nms_iou_threshold {
                continue 'outer;
            }
        }
        kept.push(cand);
    }

    let max_w_f = orig_w as f32;
    let max_h_f = orig_h as f32;
    let mut faces: Vec<YunetFaceBox> = Vec::new();
    for cand in kept {
        let x1 = (cand.x1 / scale).clamp(0.0, max_w_f);
        let y1 = (cand.y1 / scale).clamp(0.0, max_h_f);
        let x2 = ((cand.x1 + cand.bw) / scale).clamp(0.0, max_w_f);
        let y2 = ((cand.y1 + cand.bh) / scale).clamp(0.0, max_h_f);

        let x_u32 = (x1.round() as u32).min(orig_w.saturating_sub(1));
        let y_u32 = (y1.round() as u32).min(orig_h.saturating_sub(1));
        let x2_u32 = (x2.round() as u32).min(orig_w);
        let y2_u32 = (y2.round() as u32).min(orig_h);
        let width = x2_u32.saturating_sub(x_u32);
        let height = y2_u32.saturating_sub(y_u32);

        if width < YUNET_MIN_FACE_DIM_PX || height < YUNET_MIN_FACE_DIM_PX {
            continue;
        }
        faces.push(YunetFaceBox {
            x: x_u32,
            y: y_u32,
            width,
            height,
            score: cand.score.clamp(0.0, 1.0),
        });
    }

    // Prioritize prominent foreground faces (size * confidence) so background bystanders do not
    // crowd out the primary subject in group photos.
    faces.sort_by(|a, b| {
        let rank_a = a.score * ((a.width as f32) * (a.height as f32)).sqrt();
        let rank_b = b.score * ((b.width as f32) * (b.height as f32)).sqrt();
        rank_b
            .total_cmp(&rank_a)
            .then_with(|| b.score.total_cmp(&a.score))
    });
    if faces.len() > YUNET_MAX_FACES {
        faces.truncate(YUNET_MAX_FACES);
    }

    Ok(faces)
}

/// Computes an expanded 1.55x squared context crop centered on `face`, clamped cleanly inside
/// `(0..img_w, 0..img_h)` so the detector inspects both the face and the hairline/jawline seam.
fn compute_expanded_face_crop(face: &YunetFaceBox, img_w: u32, img_h: u32) -> CropRect {
    if img_w == 0 || img_h == 0 {
        return CropRect {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
    }

    let base_side = (face.width.max(face.height) as f32).max(1.0);
    let expanded = (base_side * FACE_CONTEXT_EXPANSION_RATIO).round() as u32;
    let side = expanded.clamp(1, img_w.min(img_h));

    let cx = face.x as f32 + face.width as f32 * 0.5;
    let cy = face.y as f32 + face.height as f32 * 0.5;
    let half = side as f32 * 0.5;

    let max_x = img_w.saturating_sub(side);
    let max_y = img_h.saturating_sub(side);
    let x = ((cx - half).round().max(0.0) as u32).min(max_x);
    let y = ((cy - half).round().max(0.0) as u32).min(max_y);

    CropRect {
        x,
        y,
        width: side,
        height: side,
    }
}

fn rect_iou_u32(a: CropRect, b: CropRect) -> f32 {
    let ax2 = a.x.saturating_add(a.width);
    let ay2 = a.y.saturating_add(a.height);
    let bx2 = b.x.saturating_add(b.width);
    let by2 = b.y.saturating_add(b.height);
    let ix1 = a.x.max(b.x);
    let iy1 = a.y.max(b.y);
    let ix2 = ax2.min(bx2);
    let iy2 = ay2.min(by2);
    let iw = ix2.saturating_sub(ix1) as f64;
    let ih = iy2.saturating_sub(iy1) as f64;
    let inter = iw * ih;
    if inter <= 0.0 {
        return 0.0;
    }
    let area_a = (a.width as f64) * (a.height as f64);
    let area_b = (b.width as f64) * (b.height as f64);
    let union = area_a + area_b - inter;
    if union <= 0.0 {
        0.0
    } else {
        (inter / union) as f32
    }
}

fn tile_overlaps_face(tile: CropRect, face: &YunetFaceBox) -> bool {
    let face_rect = CropRect {
        x: face.x,
        y: face.y,
        width: face.width,
        height: face.height,
    };
    if rect_iou_u32(tile, face_rect) > FACE_TILE_OVERLAP_IOU_THRESHOLD {
        return true;
    }
    let fcx = face.x as f32 + face.width as f32 * 0.5;
    let fcy = face.y as f32 + face.height as f32 * 0.5;
    let tx1 = tile.x as f32;
    let ty1 = tile.y as f32;
    let tx2 = tile.x.saturating_add(tile.width) as f32;
    let ty2 = tile.y.saturating_add(tile.height) as f32;
    fcx >= tx1 && fcx <= tx2 && fcy >= ty1 && fcy <= ty2
}

/// Builds the fast local scan grid:
/// - `2x2` overlapping 55% tiles for normal images (`max(w, h) < 900`)
/// - 6 strategic tiles from a `3x3` overlapping grid (`40%` width/height) when `w >= 900 || h >= 900`:
///   top-left, top-center (portrait zone), top-right, center, bottom-left, bottom-right.
///
/// Each tile is tagged `is_face = true` if it overlaps any detected face (`IoU > 0.15` or contains
/// the face center).
fn build_local_scan_tiles(
    img_w: u32,
    img_h: u32,
    faces: &[YunetFaceBox],
) -> Vec<(CropRect, bool)> {
    if img_w == 0 || img_h == 0 {
        return Vec::new();
    }

    let raw_rects: Vec<CropRect> =
        if img_w >= LOCAL_GRID_LARGE_DIM_THRESHOLD || img_h >= LOCAL_GRID_LARGE_DIM_THRESHOLD {
            let tw = ((img_w as f32 * 0.40).round() as u32).clamp(1, img_w);
            let th = ((img_h as f32 * 0.40).round() as u32).clamp(1, img_h);
            let x_mid = img_w.saturating_sub(tw) / 2;
            let x_end = img_w.saturating_sub(tw);
            let y_mid = img_h.saturating_sub(th) / 2;
            let y_end = img_h.saturating_sub(th);
            vec![
                CropRect { x: 0, y: 0, width: tw, height: th },
                CropRect { x: x_mid, y: 0, width: tw, height: th },
                CropRect { x: x_end, y: 0, width: tw, height: th },
                CropRect { x: x_mid, y: y_mid, width: tw, height: th },
                CropRect { x: 0, y: y_end, width: tw, height: th },
                CropRect { x: x_end, y: y_end, width: tw, height: th },
            ]
        } else {
            let tw = ((img_w as f32 * 0.55).round() as u32).clamp(1, img_w);
            let th = ((img_h as f32 * 0.55).round() as u32).clamp(1, img_h);
            let x_end = img_w.saturating_sub(tw);
            let y_end = img_h.saturating_sub(th);
            vec![
                CropRect { x: 0, y: 0, width: tw, height: th },
                CropRect { x: x_end, y: 0, width: tw, height: th },
                CropRect { x: 0, y: y_end, width: tw, height: th },
                CropRect { x: x_end, y: y_end, width: tw, height: th },
            ]
        };

    let mut tiles: Vec<(CropRect, bool)> = Vec::with_capacity(raw_rects.len());
    for rect in raw_rects {
        if tiles.iter().any(|(existing, _)| *existing == rect) {
            continue;
        }
        let is_face = faces.iter().any(|face| tile_overlaps_face(rect, face));
        tiles.push((rect, is_face));
    }
    tiles
}

fn compute_median_f32(values: &[f32]) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f32::total_cmp);
    let mid = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        Some((sorted[mid - 1] + sorted[mid]) * 0.5)
    } else {
        Some(sorted[mid])
    }
}

// ---------------------------------------------------------------------------
// Cached ONNX Runtime Environment & Sessions (ort 2.0.0-rc.15 load-dynamic)
// ---------------------------------------------------------------------------

struct CachedOrtEnv {
    dll_path: PathBuf,
    env: Environment,
}

struct CachedSession {
    model_path: PathBuf,
    input_name: String,
    supports_dynamic_batch: bool,
    // Field drop order is top-to-bottom in Rust: drop `session` BEFORE `_env`!
    session: Session,
    _env: Environment,
}

struct CachedYunetSession {
    model_path: PathBuf,
    input_name: String,
    // Drop `session` BEFORE `_env`!
    session: Session,
    _env: Environment,
}

static ORT_ENV_CACHE: OnceLock<Mutex<Option<CachedOrtEnv>>> = OnceLock::new();
static CLASSIFIER_SESSION_CACHE: OnceLock<Mutex<Option<CachedSession>>> = OnceLock::new();
static YUNET_SESSION_CACHE: OnceLock<Mutex<Option<CachedYunetSession>>> = OnceLock::new();

fn get_or_init_ort_env(dll_path: &Path) -> Result<Environment, String> {
    let lock = ORT_ENV_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = lock
        .lock()
        .map_err(|_| "ONNX Runtime environment mutex was poisoned.".to_string())?;
    if let Some(cached) = guard.as_ref() {
        // ONNX Runtime allows only one Environment per process; reuse the initialized handle.
        let _ = &cached.dll_path;
        return Ok(cached.env.clone());
    }
    let env = ort::init_from(dll_path)
        .map_err(|err| {
            format!(
                "Failed to load ONNX Runtime library from {}: {err}",
                dll_path.display()
            )
        })?
        .build()
        .map_err(|err| format!("Failed to initialize ONNX Runtime environment: {err}"))?;
    let cloned = env.clone();
    *guard = Some(CachedOrtEnv {
        dll_path: dll_path.to_path_buf(),
        env,
    });
    Ok(cloned)
}

fn evict_cached_session_for_path(model_path: &Path) {
    if let Some(lock) = CLASSIFIER_SESSION_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            if guard.as_ref().is_some_and(|s| s.model_path == model_path) {
                *guard = None;
            }
        }
    }
    if let Some(lock) = YUNET_SESSION_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            if guard.as_ref().is_some_and(|s| s.model_path == model_path) {
                *guard = None;
            }
        }
    }
}

fn evict_cached_yunet_session() {
    if let Some(lock) = YUNET_SESSION_CACHE.get() {
        if let Ok(mut guard) = lock.lock() {
            *guard = None;
        }
    }
}

fn load_or_reuse_classifier_session<'a>(
    cache_slot: &'a mut Option<CachedSession>,
    env: &Environment,
    model_path: &Path,
) -> Result<&'a mut CachedSession, String> {
    let need_new_session = cache_slot
        .as_ref()
        .is_none_or(|s| s.model_path != model_path);
    if need_new_session {
        // Drop existing session before constructing the replacement to minimize peak RAM.
        *cache_slot = None;
        let session = Session::builder(env)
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

        *cache_slot = Some(CachedSession {
            model_path: model_path.to_path_buf(),
            input_name,
            supports_dynamic_batch: true,
            session,
            _env: env.clone(),
        });
    }

    cache_slot
        .as_mut()
        .ok_or_else(|| "Internal error: cached ONNX session unavailable.".to_string())
}

fn load_or_reuse_yunet_session<'a>(
    cache_slot: &'a mut Option<CachedYunetSession>,
    env: &Environment,
    model_path: &Path,
) -> Result<&'a mut CachedYunetSession, String> {
    let need_new_session = cache_slot
        .as_ref()
        .is_none_or(|s| s.model_path != model_path);
    if need_new_session {
        *cache_slot = None;
        let session = Session::builder(env)
            .map_err(|err| format!("Failed to create YuNet SessionBuilder: {err}"))?
            .with_intra_threads(4)
            .map_err(|err| format!("Failed to configure YuNet intra-op threads: {err}"))?
            .commit_from_file(model_path)
            .map_err(|err| {
                format!(
                    "Failed to load YuNet face detector from {}: {err}",
                    model_path.display()
                )
            })?;

        let input_name = session
            .inputs()
            .first()
            .map(|input| input.name().to_string())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| "input".to_string());

        *cache_slot = Some(CachedYunetSession {
            model_path: model_path.to_path_buf(),
            input_name,
            session,
            _env: env.clone(),
        });
    }

    cache_slot
        .as_mut()
        .ok_or_else(|| "Internal error: cached YuNet session unavailable.".to_string())
}

fn extract_named_f32<'a>(
    outputs: &'a ort::session::SessionOutputs<'_>,
    name: &str,
) -> Result<&'a [f32], String> {
    let val = outputs
        .get(name)
        .ok_or_else(|| format!("YuNet ONNX output is missing expected tensor `{name}`."))?;
    let (_shape, slice) = val
        .try_extract_tensor::<f32>()
        .map_err(|err| format!("Failed to extract YuNet `{name}` f32 tensor: {err}"))?;
    Ok(slice)
}

fn detect_faces_yunet_rgb(rgb: &RgbImage, dll_path: &Path) -> Result<Vec<YunetFaceBox>, String> {
    let yunet_path = yunet_model_path();
    if !is_yunet_cached() {
        return Err(format!(
            "YuNet face detector model is not cached at {}.",
            yunet_path.display()
        ));
    }

    let (orig_w, orig_h) = rgb.dimensions();
    let (bgr_tensor, scale, _rw, _rh) = build_yunet_bgr_tensor(rgb);
    let side = YUNET_INPUT_SIZE as usize;

    let env = get_or_init_ort_env(dll_path)?;
    let cache = YUNET_SESSION_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache
        .lock()
        .map_err(|_| "YuNet face detector mutex was poisoned.".to_string())?;
    let cached = load_or_reuse_yunet_session(&mut guard, &env, &yunet_path)?;

    let input_tensor = Tensor::from_array(([1usize, 3, side, side], bgr_tensor))
        .map_err(|err| format!("Failed to construct YuNet input tensor: {err}"))?;
    let input_name = cached.input_name.as_str();
    let outputs = cached
        .session
        .run(ort::inputs![input_name => input_tensor])
        .map_err(|err| format!("YuNet face detection inference failed: {err}"))?;

    let cls_8 = extract_named_f32(&outputs, "cls_8")?;
    let obj_8 = extract_named_f32(&outputs, "obj_8")?;
    let bbox_8 = extract_named_f32(&outputs, "bbox_8")?;
    let cls_16 = extract_named_f32(&outputs, "cls_16")?;
    let obj_16 = extract_named_f32(&outputs, "obj_16")?;
    let bbox_16 = extract_named_f32(&outputs, "bbox_16")?;
    let cls_32 = extract_named_f32(&outputs, "cls_32")?;
    let obj_32 = extract_named_f32(&outputs, "obj_32")?;
    let bbox_32 = extract_named_f32(&outputs, "bbox_32")?;

    let layers = [
        YunetStrideOutputs {
            stride: 8,
            cls: cls_8,
            obj: obj_8,
            bbox: bbox_8,
        },
        YunetStrideOutputs {
            stride: 16,
            cls: cls_16,
            obj: obj_16,
            bbox: bbox_16,
        },
        YunetStrideOutputs {
            stride: 32,
            cls: cls_32,
            obj: obj_32,
            bbox: bbox_32,
        },
    ];

    decode_yunet_outputs(
        &layers,
        orig_w,
        orig_h,
        scale,
        YUNET_SCORE_THRESHOLD,
        YUNET_NMS_IOU_THRESHOLD,
    )
}

pub fn detect_faces_yunet(rgba: &RgbaImageBuffer) -> Result<Vec<YunetFaceBox>, String> {
    let dll_path = runtime_dll_path();
    if !is_runtime_installed() {
        return Err(format!(
            "ONNX Runtime DLL is not installed at {}. Please download the runtime first.",
            dll_path.display()
        ));
    }
    let rgb = rgba_buffer_to_rgb_image(rgba)?;
    detect_faces_yunet_rgb(&rgb, &dll_path)
}

type DecodedViewScore = (f32, f32, Option<RawThreeClassProbs>);

fn run_single_view(
    cached: &mut CachedSession,
    chw_vec: &[f32],
    side: usize,
    preset: AiModelPreset,
    custom_ai_logit_index: usize,
) -> Result<DecodedViewScore, String> {
    let input_tensor = Tensor::from_array(([1usize, 3, side, side], chw_vec.to_vec()))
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

    decode_model_logits(logits_slice, preset, custom_ai_logit_index)
}

fn run_classifier_batch(
    cached: &mut CachedSession,
    views: &[Vec<f32>],
    side: usize,
    preset: AiModelPreset,
    custom_ai_logit_index: usize,
) -> Result<Vec<DecodedViewScore>, String> {
    if views.is_empty() {
        return Ok(Vec::new());
    }

    let expected_len = 3 * side * side;
    let max_chunk = if side >= 384 { 4 } else { 6 };
    let mut results = Vec::with_capacity(views.len());

    for chunk in views.chunks(max_chunk) {
        if chunk.len() == 1 || !cached.supports_dynamic_batch {
            for view in chunk {
                results.push(run_single_view(
                    cached,
                    view,
                    side,
                    preset,
                    custom_ai_logit_index,
                )?);
            }
            continue;
        }

        let batch = chunk.len();
        let mut batched_buf = Vec::with_capacity(batch * expected_len);
        for view in chunk {
            batched_buf.extend_from_slice(view);
        }

        let batched_outcome: Result<Vec<DecodedViewScore>, String> = (|| {
            let input_tensor = Tensor::from_array(([batch, 3, side, side], batched_buf))
                .map_err(|err| format!("Failed to construct batched ONNX tensor: {err}"))?;
            let input_name = cached.input_name.as_str();
            let outputs = cached
                .session
                .run(ort::inputs![input_name => input_tensor])
                .map_err(|err| format!("Batched ONNX execution failed: {err}"))?;
            if outputs.len() == 0 {
                return Err("ONNX model returned zero output tensors.".to_string());
            }
            let (shape, logits_slice) = outputs[0].try_extract_tensor::<f32>().map_err(|err| {
                format!("Failed to extract batched f32 logits tensor: {err}")
            })?;
            if shape.first().copied() != Some(batch as i64)
                || logits_slice.is_empty()
                || !logits_slice.len().is_multiple_of(batch)
            {
                return Err(format!(
                    "Unexpected batched output shape {:?} for batch size {batch}.",
                    shape
                ));
            }
            let stride = logits_slice.len() / batch;
            let mut decoded = Vec::with_capacity(batch);
            for i in 0..batch {
                let row = &logits_slice[i * stride..(i + 1) * stride];
                decoded.push(decode_model_logits(row, preset, custom_ai_logit_index)?);
            }
            Ok(decoded)
        })();

        match batched_outcome {
            Ok(decoded) => results.extend(decoded),
            Err(_) => {
                // Gracefully fall back to batch=1 for static-batch custom/legacy ONNX exports.
                cached.supports_dynamic_batch = false;
                for view in chunk {
                    results.push(run_single_view(
                        cached,
                        view,
                        side,
                        preset,
                        custom_ai_logit_index,
                    )?);
                }
            }
        }
    }

    Ok(results)
}

fn resolve_model_display_name(preset: AiModelPreset, model_path: &Path) -> String {
    let meta = preset_meta(preset);
    match preset {
        AiModelPreset::Custom => model_path
            .file_name()
            .and_then(|n| n.to_str())
            .map(|n| format!("Custom ({n})"))
            .unwrap_or_else(|| meta.name.to_string()),
        _ => meta.name.to_string(),
    }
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
    let cfg = preprocess_config(preset);

    let start = Instant::now();
    let rgb = rgba_buffer_to_rgb_image(img)?;
    let ([tta_crops, _channels, side, _width], tensors) =
        build_tta_nchw_tensors(&rgb, tta_enabled, cfg);

    let env = get_or_init_ort_env(&dll_path)?;
    let cache = CLASSIFIER_SESSION_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cache
        .lock()
        .map_err(|_| "ONNX Runtime inference mutex was poisoned.".to_string())?;
    let cached = load_or_reuse_classifier_session(&mut guard, &env, &model_path)?;

    let decoded = run_classifier_batch(cached, &tensors, side, preset, custom_ai_logit_index)?;

    let mut ai_prob_sum = 0.0f64;
    let mut real_prob_sum = 0.0f64;
    for (ai_p, real_p, _) in &decoded {
        ai_prob_sum += f64::from(*ai_p);
        real_prob_sum += f64::from(*real_p);
    }

    let denom = tta_crops.max(1) as f64;
    let ai_probability = (ai_prob_sum / denom).clamp(0.0, 1.0) as f32;
    let real_probability = (real_prob_sum / denom).clamp(0.0, 1.0) as f32;
    let inference_ms = start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
    let model_name = resolve_model_display_name(preset, &model_path);

    Ok(OnnxInferenceOutput {
        model_id: meta.id.to_string(),
        model_name,
        ai_probability,
        real_probability,
        tta_crops,
        inference_ms,
    })
}

pub fn run_balanced_ensemble_inference<F>(
    rgba: &RgbaImageBuffer,
    presets: &[AiModelPreset],
    custom_model_path: Option<&Path>,
    custom_ai_logit_index: usize,
    use_tta: bool,
    use_face_detector: bool,
    mut on_step: F,
) -> Result<RawEnsembleRunOutput, String>
where
    F: FnMut(usize, usize, &str),
{
    let dll_path = runtime_dll_path();
    if !is_runtime_installed() {
        return Err(format!(
            "ONNX Runtime DLL is not installed at {}. Please download the runtime first.",
            dll_path.display()
        ));
    }

    let mut runnable: Vec<(AiModelPreset, PathBuf)> = Vec::new();
    for &preset in presets {
        if runnable.iter().any(|(existing, _)| *existing == preset) {
            continue;
        }
        if !is_model_installed(preset, custom_model_path) {
            continue;
        }
        if let Some(path) = model_file_path(preset, custom_model_path) {
            runnable.push((preset, path));
        }
    }
    if runnable.is_empty() {
        return Err(
            "No cached ONNX models available for ensemble inference. Please download at least one model first."
                .to_string(),
        );
    }

    let total_start = Instant::now();
    let rgb = rgba_buffer_to_rgb_image(rgba)?;
    let (img_w, img_h) = rgb.dimensions();

    // Step 1: Optional OpenCV YuNet face detection (top 3 faces -> 1.55x expanded context crops).
    let (face_detector_used, detected_faces) = if use_face_detector && is_yunet_cached() {
        match detect_faces_yunet_rgb(&rgb, &dll_path) {
            Ok(faces) => (true, faces.into_iter().take(MAX_ENSEMBLE_FACES).collect()),
            Err(_) => (false, Vec::new()),
        }
    } else {
        (false, Vec::new())
    };
    let face_crops: Vec<CropRect> = detected_faces
        .iter()
        .map(|face| compute_expanded_face_crop(face, img_w, img_h))
        .collect();

    // Step 2: Fast local scan grid tagged with face vs background overlap.
    let grid_tiles = build_local_scan_tiles(img_w, img_h, &detected_faces);

    // Step 3: Run each cached model cleanly in small ORT batches.
    let env = get_or_init_ort_env(&dll_path)?;
    let total_models = runnable.len();
    let mut model_runs = Vec::with_capacity(total_models);

    for (model_idx, (preset, model_path)) in runnable.into_iter().enumerate() {
        let meta = preset_meta(preset);
        let model_name = resolve_model_display_name(preset, &model_path);
        on_step(model_idx, total_models, &model_name);

        let model_start = Instant::now();
        let cfg = preprocess_config(preset);
        let side = cfg.input_size as usize;

        let mut all_tensors: Vec<Vec<f32>> =
            Vec::with_capacity(2 + face_crops.len() + grid_tiles.len());

        // Global view (+ compact horizontal-flip TTA when `use_tta` is enabled)
        let primary_global = build_primary_view(&rgb, cfg);
        all_tensors.push(rgb_to_nchw_tensor(&primary_global, cfg));
        let n_global = if use_tta {
            let flipped = imageops::flip_horizontal(&primary_global);
            all_tensors.push(rgb_to_nchw_tensor(&flipped, cfg));
            2
        } else {
            1
        };

        // Expanded 1.55x face context crops (already squared -> preserve full blending border)
        for crop in &face_crops {
            let view = crop_and_resize(
                &rgb,
                crop.x,
                crop.y,
                crop.width,
                crop.height,
                cfg.input_size,
                cfg.resize_filter,
            );
            all_tensors.push(rgb_to_nchw_tensor(&view, cfg));
        }
        let n_faces = face_crops.len();

        // Local grid tiles
        for (tile_rect, _) in &grid_tiles {
            let sub = imageops::crop_imm(
                &rgb,
                tile_rect.x,
                tile_rect.y,
                tile_rect.width,
                tile_rect.height,
            )
            .to_image();
            let view = build_primary_view(&sub, cfg);
            all_tensors.push(rgb_to_nchw_tensor(&view, cfg));
        }
        let n_tiles = grid_tiles.len();

        let decoded = {
            let cache = CLASSIFIER_SESSION_CACHE.get_or_init(|| Mutex::new(None));
            let mut guard = cache
                .lock()
                .map_err(|_| "ONNX Runtime inference mutex was poisoned.".to_string())?;
            let cached = load_or_reuse_classifier_session(&mut guard, &env, &model_path)?;
            run_classifier_batch(cached, &all_tensors, side, preset, custom_ai_logit_index)?
        };

        let global_slice = &decoded[..n_global];
        let face_slice = &decoded[n_global..n_global + n_faces];
        let tile_slice = &decoded[n_global + n_faces..n_global + n_faces + n_tiles];

        let global_ai_prob = (global_slice
            .iter()
            .map(|(ai, _, _)| f64::from(*ai))
            .sum::<f64>()
            / global_slice.len().max(1) as f64)
            .clamp(0.0, 1.0) as f32;

        let three_class_global = if preset == AiModelPreset::AiDeepfakeReal3Class {
            let mut art_sum = 0.0f64;
            let mut df_sum = 0.0f64;
            let mut real_sum = 0.0f64;
            let mut count = 0usize;
            for (_, _, tc) in global_slice {
                if let Some(p) = tc {
                    art_sum += f64::from(p.artificial);
                    df_sum += f64::from(p.deepfake);
                    real_sum += f64::from(p.real);
                    count += 1;
                }
            }
            if count > 0 {
                let d = count as f64;
                Some(RawThreeClassProbs {
                    artificial: (art_sum / d).clamp(0.0, 1.0) as f32,
                    deepfake: (df_sum / d).clamp(0.0, 1.0) as f32,
                    real: (real_sum / d).clamp(0.0, 1.0) as f32,
                })
            } else {
                None
            }
        } else {
            None
        };

        let mut face_predictions = Vec::with_capacity(n_faces);
        for (face, (ai_p, _, tc)) in detected_faces.iter().zip(face_slice.iter()) {
            face_predictions.push(RawFacePrediction {
                x: face.x,
                y: face.y,
                width: face.width,
                height: face.height,
                detect_score: face.score,
                fake_prob: ai_p.clamp(0.0, 1.0),
                three_class: *tc,
            });
        }

        let face_max_prob = face_predictions
            .iter()
            .map(|f| f.fake_prob)
            .reduce(f32::max);

        let three_class_face = if preset == AiModelPreset::AiDeepfakeReal3Class {
            face_predictions
                .iter()
                .max_by(|a, b| a.fake_prob.total_cmp(&b.fake_prob))
                .and_then(|top| top.three_class)
        } else {
            None
        };

        let mut local_tiles = Vec::with_capacity(n_tiles);
        for ((rect, is_face), (ai_p, _, tc)) in grid_tiles.iter().zip(tile_slice.iter()) {
            local_tiles.push(RawTilePrediction {
                x: rect.x,
                y: rect.y,
                width: rect.width,
                height: rect.height,
                is_face: *is_face,
                fake_prob: ai_p.clamp(0.0, 1.0),
                three_class: *tc,
            });
        }

        let tile_max_prob = local_tiles
            .iter()
            .map(|t| t.fake_prob)
            .fold(0.0f32, f32::max);
        let local_max_prob = face_max_prob
            .unwrap_or(0.0)
            .max(tile_max_prob)
            .clamp(0.0, 1.0);

        let bg_probs: Vec<f32> = local_tiles
            .iter()
            .filter(|t| !t.is_face)
            .map(|t| t.fake_prob)
            .collect();
        let background_median_prob = compute_median_f32(&bg_probs)
            .or_else(|| {
                let all_tile_probs: Vec<f32> = local_tiles.iter().map(|t| t.fake_prob).collect();
                compute_median_f32(&all_tile_probs)
            })
            .unwrap_or(global_ai_prob)
            .clamp(0.0, 1.0);

        let inference_ms = model_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;
        model_runs.push(RawBalancedModelRun {
            preset,
            model_id: meta.id.to_string(),
            model_name,
            global_ai_prob,
            face_predictions,
            local_tiles,
            face_max_prob,
            local_max_prob,
            background_median_prob,
            three_class_global,
            three_class_face,
            tta_views: n_global + n_faces + n_tiles,
            inference_ms,
        });
    }

    on_step(total_models, total_models, "");
    let total_inference_ms = total_start.elapsed().as_millis().min(u128::from(u64::MAX)) as u64;

    Ok(RawEnsembleRunOutput {
        face_detector_used,
        detected_faces,
        model_runs,
        total_inference_ms,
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
fn download_runtime_dll(
    on_progress: &mut impl FnMut(DownloadStage, u64, Option<u64>),
) -> Result<(), String> {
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
    on_progress: &mut impl FnMut(DownloadStage, u64, Option<u64>),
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
    on_progress: &mut impl FnMut(DownloadStage, u64, Option<u64>),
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
    mut on_bytes: impl FnMut(u64, Option<u64>),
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
fn download_with_url_fallbacks<F>(
    urls: &[String],
    dst_path: &Path,
    min_valid_bytes: u64,
    mut on_bytes: F,
) -> Result<u64, String>
where
    F: FnMut(u64, Option<u64>),
{
    if let Some(parent) = dst_path.parent() {
        fs::create_dir_all(parent).map_err(|err| {
            format!(
                "Failed to create models directory {}: {err}",
                parent.display()
            )
        })?;
    }

    let tmp_path = dst_path.with_file_name(format!(
        "{}.tmp.{}",
        dst_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model.onnx"),
        std::process::id()
    ));

    let mut last_err = "No download URL candidates configured.".to_string();
    for url in urls {
        let _ = fs::remove_file(&tmp_path);
        match stream_url_to_file(url, &tmp_path, &mut on_bytes) {
            Ok(downloaded_len) if downloaded_len >= min_valid_bytes => {
                evict_cached_session_for_path(dst_path);
                atomic_replace_file(&tmp_path, dst_path)?;
                return Ok(downloaded_len);
            }
            Ok(downloaded_len) => {
                let _ = fs::remove_file(&tmp_path);
                last_err = format!(
                    "Downloaded model file is unexpectedly small ({downloaded_len} bytes); please retry."
                );
            }
            Err(err) => {
                let _ = fs::remove_file(&tmp_path);
                last_err = err;
            }
        }
    }

    Err(last_err)
}

#[cfg(windows)]
fn download_single_preset_file<F>(
    preset: AiModelPreset,
    use_cn_mirror: bool,
    on_bytes: F,
) -> Result<(), String>
where
    F: FnMut(u64, Option<u64>),
{
    if is_model_installed(preset, None) {
        return Ok(());
    }
    let primary = model_download_url(preset, use_cn_mirror)
        .ok_or_else(|| "Selected model preset does not have a download URL.".to_string())?;
    let fallback = model_download_url(preset, !use_cn_mirror);
    let dst_path = model_file_path(preset, None)
        .ok_or_else(|| "Selected model preset does not have a local filename.".to_string())?;

    let mut urls = vec![primary];
    if let Some(alt) = fallback {
        if alt != urls[0] {
            urls.push(alt);
        }
    }
    let _ = download_with_url_fallbacks(&urls, &dst_path, MIN_VALID_MODEL_BYTES, on_bytes)?;
    Ok(())
}

#[cfg(windows)]
pub fn ensure_yunet_downloaded<F>(
    use_cn_mirror: bool,
    mut on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(u64, Option<u64>),
{
    let dst_path = yunet_model_path();
    if is_yunet_cached() {
        on_progress(YUNET_SIZE_BYTES, Some(YUNET_SIZE_BYTES));
        return Ok(dst_path);
    }

    let primary = yunet_download_url(use_cn_mirror);
    let alternate = yunet_download_url(!use_cn_mirror);
    let urls = vec![primary, alternate, YUNET_GITHUB_FALLBACK_URL.to_string()];

    evict_cached_yunet_session();
    let _ = download_with_url_fallbacks(&urls, &dst_path, MIN_VALID_YUNET_BYTES, on_progress)?;
    Ok(dst_path)
}

#[cfg(not(windows))]
pub fn ensure_yunet_downloaded<F>(
    _use_cn_mirror: bool,
    _on_progress: F,
) -> Result<PathBuf, String>
where
    F: FnMut(u64, Option<u64>),
{
    Err("Built-in YuNet face detector downloads are currently supported on Windows only.".into())
}

#[cfg(windows)]
pub fn download_runtime_and_model(
    preset: AiModelPreset,
    use_cn_mirror: bool,
    custom_path: Option<&Path>,
    mut on_progress: impl Fn(DownloadStage, u64, Option<u64>),
) -> Result<(), String> {
    let dir = models_dir();
    fs::create_dir_all(&dir)
        .map_err(|err| format!("Failed to create models directory {}: {err}", dir.display()))?;

    if !is_runtime_installed() {
        download_runtime_dll(&mut on_progress)?;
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
        download_single_preset_file(preset, use_cn_mirror, |downloaded, total| {
            on_progress(DownloadStage::ModelDownload, downloaded, total);
        })?;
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

/// Downloads the recommended balanced ensemble stack (`onnxruntime.dll` + OpenCV YuNet 227 KB +
/// `Frontier2026Fp16` 41.8 MB + `DeepfakeV2Int8` 83.3 MB), skipping any components already cached.
#[cfg(windows)]
pub fn download_recommended_ensemble_bundle<F>(
    use_cn_mirror: bool,
    mut on_progress: F,
) -> Result<(), String>
where
    F: FnMut(EnsembleBundleProgress),
{
    let dir = models_dir();
    fs::create_dir_all(&dir)
        .map_err(|err| format!("Failed to create models directory {}: {err}", dir.display()))?;

    let total_steps = 2 + RECOMMENDED_ENSEMBLE_PRESETS.len();

    if !is_runtime_installed() {
        let mut rt_progress = |stage: DownloadStage, dl: u64, tot: Option<u64>| {
            on_progress(EnsembleBundleProgress {
                step_index: 0,
                total_steps,
                item_label_zh: "ONNX Runtime 推理引擎 (6.2 MB)",
                item_label_en: "ONNX Runtime Engine (6.2 MB)",
                stage,
                item_downloaded_bytes: dl,
                item_total_bytes: tot,
            });
        };
        download_runtime_dll(&mut rt_progress)?;
    }

    if !is_yunet_cached() {
        let _ = ensure_yunet_downloaded(use_cn_mirror, |dl, tot| {
            on_progress(EnsembleBundleProgress {
                step_index: 1,
                total_steps,
                item_label_zh: "OpenCV YuNet 人脸定位模型 (227 KB)",
                item_label_en: "OpenCV YuNet Face Detector (227 KB)",
                stage: DownloadStage::ModelDownload,
                item_downloaded_bytes: dl,
                item_total_bytes: tot.or(Some(YUNET_SIZE_BYTES)),
            });
        })?;
    }

    for (offset, &preset) in RECOMMENDED_ENSEMBLE_PRESETS.iter().enumerate() {
        if is_model_installed(preset, None) {
            continue;
        }
        let meta = preset_meta(preset);
        let step_index = 2 + offset;
        download_single_preset_file(preset, use_cn_mirror, |dl, tot| {
            on_progress(EnsembleBundleProgress {
                step_index,
                total_steps,
                item_label_zh: meta.name,
                item_label_en: meta.name,
                stage: DownloadStage::ModelDownload,
                item_downloaded_bytes: dl,
                item_total_bytes: tot.or(Some(meta.size_bytes)),
            });
        })?;
    }

    on_progress(EnsembleBundleProgress {
        step_index: total_steps,
        total_steps,
        item_label_zh: "联合复核模型组已就绪",
        item_label_en: "Ensemble bundle ready",
        stage: DownloadStage::Completed,
        item_downloaded_bytes: 1,
        item_total_bytes: Some(1),
    });
    Ok(())
}

#[cfg(not(windows))]
pub fn download_recommended_ensemble_bundle<F>(
    _use_cn_mirror: bool,
    _on_progress: F,
) -> Result<(), String>
where
    F: FnMut(EnsembleBundleProgress),
{
    Err("Built-in ONNX ensemble bundle downloads are currently supported on Windows only.".into())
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

        let frontier = preset_meta(AiModelPreset::Frontier2026Fp16);
        assert_eq!(frontier.id, "frontier_2026_fp16");
        assert_eq!(frontier.name, "Frontier 2026 FLUX.2 (FP16 · 42 MB)");
        assert_eq!(frontier.ai_logit_index, 0);
        assert_eq!(frontier.license, "MIT");
        assert_eq!(frontier.size_bytes, 43_778_110);
        assert!((frontier.approx_mb - 41.8).abs() < 1e-4);
        assert_eq!(
            frontier.local_filename,
            Some("community_forensics_frontier_fp16.onnx")
        );
        assert_eq!(
            model_download_url(AiModelPreset::Frontier2026Fp16, false).as_deref(),
            Some(
                "https://huggingface.co/Thermostatic/community-forensics-frontier-detector-2026-08/resolve/main/community_forensics_frontier_fp16.onnx"
            )
        );
        assert_eq!(
            model_download_url(AiModelPreset::Frontier2026Fp16, true).as_deref(),
            Some(
                "https://hf-mirror.com/Thermostatic/community-forensics-frontier-detector-2026-08/resolve/main/community_forensics_frontier_fp16.onnx"
            )
        );

        let three_class = preset_meta(AiModelPreset::AiDeepfakeReal3Class);
        assert_eq!(three_class.id, "ai_deepfake_real_3class");
        assert_eq!(three_class.name, "AI / 换脸 / 实拍 三分类 (INT8 · 83 MB)");
        assert_eq!(three_class.ai_logit_index, 0);
        assert_eq!(three_class.license, "Apache-2.0");
        assert_eq!(three_class.size_bytes, 87_346_871);
        assert!((three_class.approx_mb - 83.3).abs() < 1e-4);
        assert_eq!(
            three_class.local_filename,
            Some("ai_deepfake_real_3class_int8.onnx")
        );
        assert_eq!(
            model_download_url(AiModelPreset::AiDeepfakeReal3Class, false).as_deref(),
            Some(
                "https://huggingface.co/prithivMLmods/AI-vs-Deepfake-vs-Real-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );
        assert_eq!(
            model_download_url(AiModelPreset::AiDeepfakeReal3Class, true).as_deref(),
            Some(
                "https://hf-mirror.com/prithivMLmods/AI-vs-Deepfake-vs-Real-ONNX/resolve/main/onnx/model_int8.onnx"
            )
        );

        assert_eq!(
            yunet_download_url(false),
            "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
        );
        assert_eq!(
            yunet_download_url(true),
            "https://hf-mirror.com/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"
        );
        assert_eq!(
            BUILTIN_PRESETS,
            [
                AiModelPreset::Frontier2026Fp16,
                AiModelPreset::DeepfakeV2Int8,
                AiModelPreset::AiDeepfakeReal3Class,
                AiModelPreset::CommunityForensicsViT,
                AiModelPreset::DistilledInt8,
                AiModelPreset::SmogyInt8,
            ]
        );

        let custom = preset_meta(AiModelPreset::Custom);
        assert_eq!(custom.id, "custom_onnx");
        assert_eq!(custom.ai_logit_index, 0);
        assert_eq!(model_download_url(AiModelPreset::Custom, false), None);

        // Verify PreprocessConfig for all 7 presets
        let cfg_frontier = preprocess_config(AiModelPreset::Frontier2026Fp16);
        assert_eq!(cfg_frontier.input_size, 384);
        assert_eq!(cfg_frontier.resize_shortest_edge, Some(440));
        assert_eq!(cfg_frontier.resize_filter, FilterType::CatmullRom);
        assert_eq!(cfg_frontier.mean, [0.485, 0.456, 0.406]);
        assert_eq!(cfg_frontier.std, [0.229, 0.224, 0.225]);
        assert!((cfg_frontier.logit_bias - (-0.740_335_8_f32)).abs() < 1e-7);

        let cfg_distilled = preprocess_config(AiModelPreset::DistilledInt8);
        assert_eq!(cfg_distilled.input_size, 224);
        assert_eq!(cfg_distilled.resize_shortest_edge, None);
        assert_eq!(cfg_distilled.resize_filter, FilterType::Triangle);
        assert_eq!(cfg_distilled.mean, [0.5, 0.5, 0.5]);
        assert_eq!(cfg_distilled.std, [0.5, 0.5, 0.5]);
        assert_eq!(cfg_distilled.logit_bias, 0.0);

        let cfg_deepfake = preprocess_config(AiModelPreset::DeepfakeV2Int8);
        assert_eq!(cfg_deepfake, cfg_distilled);
        let cfg_three_class = preprocess_config(AiModelPreset::AiDeepfakeReal3Class);
        assert_eq!(cfg_three_class, cfg_distilled);

        let cfg_smogy = preprocess_config(AiModelPreset::SmogyInt8);
        assert_eq!(cfg_smogy.input_size, 224);
        assert_eq!(cfg_smogy.resize_shortest_edge, None);
        assert_eq!(cfg_smogy.resize_filter, FilterType::CatmullRom);
        assert_eq!(cfg_smogy.mean, [0.485, 0.456, 0.406]);
        assert_eq!(cfg_smogy.std, [0.229, 0.224, 0.225]);
        assert_eq!(cfg_smogy.logit_bias, 0.0);
        assert_eq!(preprocess_config(AiModelPreset::Custom), cfg_smogy);

        let cfg_cf = preprocess_config(AiModelPreset::CommunityForensicsViT);
        assert_eq!(cfg_cf.input_size, 384);
        assert_eq!(cfg_cf.resize_shortest_edge, Some(440));
        assert_eq!(cfg_cf.resize_filter, FilterType::CatmullRom);
        assert_eq!(cfg_cf.mean, [0.48145466, 0.4578275, 0.40821073]);
        assert_eq!(cfg_cf.std, [0.26862954, 0.261_302_6, 0.275_777_1]);
        assert_eq!(cfg_cf.logit_bias, 0.0);

        // Verify exact tensor normalization: [0.5, 0.5, 0.5], ImageNet (224 & 384), and CLIP 384x384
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
        let t_three = rgb_to_nchw_tensor(&img224, cfg_three_class);
        assert_eq!(t_three, t_distilled);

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
        let t_frontier = rgb_to_nchw_tensor(&img384, cfg_frontier);
        assert_eq!(t_frontier.len(), 3 * plane384);
        assert!((t_frontier[0] - ((1.0 - 0.485) / 0.229)).abs() < 1e-5);
        assert!((t_frontier[plane384] - ((128.0 / 255.0 - 0.456) / 0.224)).abs() < 1e-5);
        assert!((t_frontier[2 * plane384] - ((0.0 - 0.406) / 0.225)).abs() < 1e-5);

        let t_cf = rgb_to_nchw_tensor(&img384, cfg_cf);
        assert_eq!(t_cf.len(), 3 * plane384);
        assert!((t_cf[0] - ((1.0 - 0.48145466) / 0.26862954)).abs() < 1e-5);
        assert!((t_cf[plane384] - ((128.0 / 255.0 - 0.4578275) / 0.261_302_6)).abs() < 1e-5);
        assert!((t_cf[2 * plane384] - ((0.0 - 0.40821073) / 0.275_777_1)).abs() < 1e-5);

        // Verify serde backwards-compatibility & roundtrip for all 7 presets
        for preset in [
            AiModelPreset::Frontier2026Fp16,
            AiModelPreset::AiDeepfakeReal3Class,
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

    #[test]
    fn frontier_calibrated_bias_and_three_class_decoder_work() {
        // Frontier2026Fp16: p_ai = sigmoid(raw_logit - 0.740_335_8)
        let (ai_mid, real_mid, tc_mid) =
            decode_model_logits(&[0.740_335_8], AiModelPreset::Frontier2026Fp16, 0).unwrap();
        assert!((ai_mid - 0.5).abs() < 1e-5);
        assert!((real_mid - 0.5).abs() < 1e-5);
        assert!(tc_mid.is_none());

        // Frozen calibration threshold raw_logit = 1.359375 -> p_ai ~= 0.65
        let (ai_thresh, real_thresh, _) =
            decode_model_logits(&[1.359_375], AiModelPreset::Frontier2026Fp16, 0).unwrap();
        assert!((ai_thresh - 0.65).abs() < 1e-3);
        assert!((ai_thresh + real_thresh - 1.0).abs() < 1e-5);

        // Raw logit 0.0 shifts downward due to negative bias (~0.3229)
        let (ai_zero, real_zero, _) =
            decode_model_logits(&[0.0], AiModelPreset::Frontier2026Fp16, 0).unwrap();
        assert!((ai_zero - 0.322_930_7).abs() < 1e-4);
        assert!((ai_zero + real_zero - 1.0).abs() < 1e-5);

        // AiDeepfakeReal3Class: 0=Artificial, 1=Deepfake, 2=Real -> p_ai = p[0] + p[1], p_real = p[2]
        let (ai_art, real_art, tc_art) =
            decode_model_logits(&[3.0, 1.0, -2.0], AiModelPreset::AiDeepfakeReal3Class, 0).unwrap();
        let tc_art = tc_art.expect("3-class probs must be populated");
        assert!(tc_art.artificial > tc_art.deepfake && tc_art.deepfake > tc_art.real);
        assert!((ai_art - (tc_art.artificial + tc_art.deepfake)).abs() < 1e-6);
        assert!((real_art - tc_art.real).abs() < 1e-6);
        assert!((ai_art + real_art - 1.0).abs() < 1e-5);

        let (ai_df, real_df, tc_df) =
            decode_model_logits(&[-1.0, 4.0, -2.0], AiModelPreset::AiDeepfakeReal3Class, 0)
                .unwrap();
        let tc_df = tc_df.expect("3-class probs must be populated");
        assert!(tc_df.deepfake > 0.98);
        assert!(ai_df > 0.99 && real_df < 0.01);

        let (ai_real, real_real, tc_real) =
            decode_model_logits(&[-2.0, -1.0, 4.0], AiModelPreset::AiDeepfakeReal3Class, 0)
                .unwrap();
        let tc_real = tc_real.expect("3-class probs must be populated");
        assert!(tc_real.real > 0.98);
        assert!(ai_real < 0.02 && real_real > 0.98);

        assert!(decode_model_logits(&[1.0, 2.0], AiModelPreset::AiDeepfakeReal3Class, 0).is_err());
    }

    #[test]
    fn yunet_bgr_letterbox_tensor_builder_matches_spec() {
        let side = YUNET_INPUT_SIZE as usize;
        let plane = side * side;

        // Landscape 1280x640 -> scale=0.5, rw=640, rh=320, bottom 320 rows zero-padded.
        let landscape = RgbImage::from_pixel(1280, 640, Rgb([10, 80, 220]));
        let (tensor, scale, rw, rh) = build_yunet_bgr_tensor(&landscape);
        assert!((scale - 0.5).abs() < 1e-6);
        assert_eq!((rw, rh), (640, 320));
        assert_eq!(tensor.len(), 3 * plane);

        // Active top-left pixel (x=0, y=0): BGR raw 0..255 (ch0=B=220, ch1=G=80, ch2=R=10)
        assert!((tensor[0] - 220.0).abs() < 1e-4);
        assert!((tensor[plane] - 80.0).abs() < 1e-4);
        assert!((tensor[2 * plane] - 10.0).abs() < 1e-4);

        // Active bottom-right pixel of resized content (x=639, y=319)
        let active_idx = 319 * side + 639;
        assert!((tensor[active_idx] - 220.0).abs() < 1e-4);
        assert!((tensor[plane + active_idx] - 80.0).abs() < 1e-4);
        assert!((tensor[2 * plane + active_idx] - 10.0).abs() < 1e-4);

        // Zero-padded bottom region (x=100, y=320 and y=639)
        for pad_y in [320usize, 639] {
            let pad_idx = pad_y * side + 100;
            assert_eq!(tensor[pad_idx], 0.0);
            assert_eq!(tensor[plane + pad_idx], 0.0);
            assert_eq!(tensor[2 * plane + pad_idx], 0.0);
        }

        // Portrait 400x800 -> scale=0.8, rw=320, rh=640, right 320 columns zero-padded.
        let portrait = RgbImage::from_pixel(400, 800, Rgb([255, 100, 50]));
        let (p_tensor, p_scale, p_rw, p_rh) = build_yunet_bgr_tensor(&portrait);
        assert!((p_scale - 0.8).abs() < 1e-6);
        assert_eq!((p_rw, p_rh), (320, 640));

        let p_active = 500 * side + 319;
        assert!((p_tensor[p_active] - 50.0).abs() < 1e-4); // B
        assert!((p_tensor[plane + p_active] - 100.0).abs() < 1e-4); // G
        assert!((p_tensor[2 * plane + p_active] - 255.0).abs() < 1e-4); // R

        let p_pad = 500 * side + 320;
        assert_eq!(p_tensor[p_pad], 0.0);
        assert_eq!(p_tensor[plane + p_pad], 0.0);
        assert_eq!(p_tensor[2 * plane + p_pad], 0.0);
    }

    #[test]
    fn yunet_12_output_synthetic_decoder_and_nms_math() {
        let mut cls_8 = vec![0.0f32; 6400];
        let mut obj_8 = vec![0.0f32; 6400];
        let mut bbox_8 = vec![0.0f32; 6400 * 4];

        let mut cls_16 = vec![0.0f32; 1600];
        let mut obj_16 = vec![0.0f32; 1600];
        let mut bbox_16 = vec![0.0f32; 1600 * 4];

        let mut cls_32 = vec![0.0f32; 400];
        let mut obj_32 = vec![0.0f32; 400];
        let mut bbox_32 = vec![0.0f32; 400 * 4];

        // 1) High-confidence face on stride 16 (40x40 grid):
        //    cell (r=10, c=15), dx=0.5, dy=0.5 -> cx=248, cy=168; bw=96, bh=112 -> x1=200, y1=112.
        let idx16 = 10 * 40 + 15;
        cls_16[idx16] = 0.95;
        obj_16[idx16] = 0.90; // score = sqrt(0.855) ~= 0.92466
        bbox_16[idx16 * 4] = 0.5;
        bbox_16[idx16 * 4 + 1] = 0.5;
        bbox_16[idx16 * 4 + 2] = 6.0_f32.ln();
        bbox_16[idx16 * 4 + 3] = 7.0_f32.ln();

        // 2) Lower-confidence overlapping duplicate on stride 8 (80x80 grid) at nearly same box -> NMS suppresses.
        let idx8_dup = 21 * 80 + 31;
        cls_8[idx8_dup] = 0.80;
        obj_8[idx8_dup] = 0.80; // score = 0.80 < 0.92466
        bbox_8[idx8_dup * 4] = 0.0; // cx = 248
        bbox_8[idx8_dup * 4 + 1] = 0.0; // cy = 168
        bbox_8[idx8_dup * 4 + 2] = 12.0_f32.ln(); // bw = 96
        bbox_8[idx8_dup * 4 + 3] = 14.0_f32.ln(); // bh = 112

        // 3) Below-threshold candidate on stride 8 (score = sqrt(0.30) ~= 0.5477 < 0.60) -> skipped.
        let idx8_low = 5 * 80 + 5;
        cls_8[idx8_low] = 0.50;
        obj_8[idx8_low] = 0.60;
        bbox_8[idx8_low * 4 + 2] = 5.0_f32.ln();
        bbox_8[idx8_low * 4 + 3] = 5.0_f32.ln();

        // 4) Tiny face on stride 8 (bw = 8px in 640-space -> 16px in orig space < 24px) -> filtered.
        let idx8_tiny = 60 * 80 + 10;
        cls_8[idx8_tiny] = 0.99;
        obj_8[idx8_tiny] = 0.99;
        bbox_8[idx8_tiny * 4 + 2] = 0.0; // exp(0) * 8 = 8px -> 16px orig < 24px
        bbox_8[idx8_tiny * 4 + 3] = 0.0;

        // 5) Distinct second face on stride 32 (20x20 grid):
        //    cell (r=12, c=14), dx=0.0, dy=0.0 -> cx=448, cy=384; bw=64, bh=64 -> x1=416, y1=352.
        let idx32 = 12 * 20 + 14;
        cls_32[idx32] = 0.81;
        obj_32[idx32] = 1.00; // score = 0.90
        bbox_32[idx32 * 4 + 2] = 2.0_f32.ln();
        bbox_32[idx32 * 4 + 3] = 2.0_f32.ln();

        let layers = [
            YunetStrideOutputs {
                stride: 8,
                cls: &cls_8,
                obj: &obj_8,
                bbox: &bbox_8,
            },
            YunetStrideOutputs {
                stride: 16,
                cls: &cls_16,
                obj: &obj_16,
                bbox: &bbox_16,
            },
            YunetStrideOutputs {
                stride: 32,
                cls: &cls_32,
                obj: &obj_32,
                bbox: &bbox_32,
            },
        ];

        // Map back with scale=0.5 onto 1280x960 image
        let faces = decode_yunet_outputs(
            &layers,
            1280,
            960,
            0.5,
            YUNET_SCORE_THRESHOLD,
            YUNET_NMS_IOU_THRESHOLD,
        )
        .unwrap();
        assert_eq!(faces.len(), 2);

        // First face is the larger & higher-confidence stride-16 face: (400, 224, 192, 224)
        assert_eq!(faces[0].x, 400);
        assert_eq!(faces[0].y, 224);
        assert_eq!(faces[0].width, 192);
        assert_eq!(faces[0].height, 224);
        assert!((faces[0].score - (0.95_f32 * 0.90).sqrt()).abs() < 1e-5);

        // Second face is the stride-32 face: (832, 704, 128, 128)
        assert_eq!(faces[1].x, 832);
        assert_eq!(faces[1].y, 704);
        assert_eq!(faces[1].width, 128);
        assert_eq!(faces[1].height, 128);
        assert!((faces[1].score - 0.90).abs() < 1e-5);

        // Verify top-5 cap when 7 distinct faces exist
        let mut cls_many = vec![0.0f32; 400];
        let mut obj_many = vec![0.0f32; 400];
        let mut bbox_many = vec![0.0f32; 400 * 4];
        for i in 0..7usize {
            let r = 2 + (i / 3) * 6;
            let c = 2 + (i % 3) * 6;
            let idx = r * 20 + c;
            cls_many[idx] = 0.90;
            obj_many[idx] = 0.90;
            bbox_many[idx * 4 + 2] = (1.5 + i as f32 * 0.1).ln();
            bbox_many[idx * 4 + 3] = (1.5 + i as f32 * 0.1).ln();
        }
        let many_layers = [YunetStrideOutputs {
            stride: 32,
            cls: &cls_many,
            obj: &obj_many,
            bbox: &bbox_many,
        }];
        let top_faces = decode_yunet_outputs(
            &many_layers,
            640,
            640,
            1.0,
            YUNET_SCORE_THRESHOLD,
            YUNET_NMS_IOU_THRESHOLD,
        )
        .unwrap();
        assert_eq!(top_faces.len(), YUNET_MAX_FACES);
    }

    #[test]
    fn expanded_face_crop_and_local_scan_grid_tagging() {
        // 1) Centered face (400, 300, 100, 120) on 1000x1000 -> side = round(120 * 1.55) = 186
        let center_face = YunetFaceBox {
            x: 400,
            y: 300,
            width: 100,
            height: 120,
            score: 0.95,
        };
        let crop = compute_expanded_face_crop(&center_face, 1000, 1000);
        assert_eq!(crop.width, 186);
        assert_eq!(crop.height, 186);
        assert_eq!(crop.x, 357);
        assert_eq!(crop.y, 267);
        assert!(crop.x <= center_face.x && crop.x + crop.width >= center_face.x + center_face.width);
        assert!(crop.y <= center_face.y && crop.y + crop.height >= center_face.y + center_face.height);

        // 2) Edge-clamped top-left face
        let tl_face = YunetFaceBox {
            x: 5,
            y: 5,
            width: 100,
            height: 100,
            score: 0.90,
        };
        let tl_crop = compute_expanded_face_crop(&tl_face, 1000, 1000);
        assert_eq!(tl_crop, CropRect { x: 0, y: 0, width: 155, height: 155 });

        // 3) Edge-clamped bottom-right face
        let br_face = YunetFaceBox {
            x: 890,
            y: 890,
            width: 100,
            height: 100,
            score: 0.90,
        };
        let br_crop = compute_expanded_face_crop(&br_face, 1000, 1000);
        assert_eq!(br_crop.x + br_crop.width, 1000);
        assert_eq!(br_crop.y + br_crop.height, 1000);
        assert_eq!(br_crop.width, 155);
        assert_eq!(br_crop.height, 155);

        // 4) Narrow image clamps square side cleanly inside shortest image dimension
        let narrow_face = YunetFaceBox {
            x: 20,
            y: 300,
            width: 160,
            height: 180,
            score: 0.91,
        };
        let narrow_crop = compute_expanded_face_crop(&narrow_face, 200, 800);
        assert_eq!(narrow_crop.width, 200);
        assert_eq!(narrow_crop.height, 200);
        assert_eq!(narrow_crop.x, 0);
        assert!(narrow_crop.y + narrow_crop.height <= 800);

        // 5) Normal image (< 900px) -> 2x2 overlapping 55% tiles
        let normal_tiles = build_local_scan_tiles(600, 400, &[]);
        assert_eq!(normal_tiles.len(), 4);
        assert!(normal_tiles.iter().all(|(r, is_face)| {
            r.width == 330 && r.height == 220 && !*is_face
        }));

        // 6) Large image (>= 900px) -> 6 strategic 3x3 tiles + face-vs-background tagging
        let portrait_face = YunetFaceBox {
            x: 500,
            y: 80,
            width: 200,
            height: 220,
            score: 0.96,
        };
        let large_tiles = build_local_scan_tiles(1200, 1000, &[portrait_face]);
        assert_eq!(large_tiles.len(), 6);
        assert!(large_tiles.iter().all(|(r, _)| r.width == 480 && r.height == 400));
        // Top-center portrait tile (index 1) must be tagged as face; bottom corners (4, 5) must be background.
        assert!(large_tiles[1].1);
        assert!(!large_tiles[4].1);
        assert!(!large_tiles[5].1);

        // IoU > 0.15 triggers face tag even when face center lies slightly outside the tile
        let left_tile = CropRect { x: 0, y: 0, width: 200, height: 200 };
        let straddling_face = YunetFaceBox {
            x: 110,
            y: 20,
            width: 200,
            height: 160,
            score: 0.88,
        };
        assert!(tile_overlaps_face(left_tile, &straddling_face));

        // Median helper
        assert_eq!(compute_median_f32(&[]), None);
        assert_eq!(compute_median_f32(&[0.9, 0.1, 0.5]), Some(0.5));
        assert!((compute_median_f32(&[0.8, 0.2, 0.6, 0.4]).unwrap() - 0.5).abs() < 1e-6);
    }
}
